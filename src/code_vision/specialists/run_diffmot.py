"""Raw-RGB DanceTrack -> YOLOX-X -> FastReID -> DiffMOT, in causal order.

The author tracker is reused. Its offline detection files and pickle embedding
cache are never read. Detector preprocessing must be explicitly reviewed in the
pinned adapter settings, since the upstream training/demo paths differ.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time

from expert_adapter import Context, auxiliary_path, tensor_state, write


def detection_rows(outputs, ratio):
    import numpy as np

    if outputs is None:
        return np.zeros((0, 5), dtype=np.float32)
    values = np.asarray(outputs, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 7 or ratio <= 0 or not np.isfinite(values).all():
        raise ValueError("Invalid complete detector output")
    if not (values[:, 6] == 0).all():
        raise ValueError("Only the pinned single-person detector class is permitted")
    xywh = values[:, :4].copy() / ratio
    xywh[:, 2:] -= xywh[:, :2]
    if (xywh[:, 2:] <= 0).any():
        raise ValueError("Detector returned a degenerate box")
    return np.concatenate([xywh, (values[:, 4] * values[:, 5])[:, None]], axis=1)


def build_models(ctx, weights):
    import numpy as np
    import torch
    import yaml
    from easydict import EasyDict

    # The pinned author tracker uses the removed NumPy aliases for Python
    # float/int, not the fixed-width np.float32/np.int32 numeric operations.
    for name, replacement in [("float", float), ("int", int)]:
        if name not in np.__dict__:
            setattr(np, name, replacement)
    settings = json.loads((ctx.root / "adapter-settings.json").read_text())
    if (
        settings.get("schema") != "avb.diffmot-settings.v1"
        or type(settings.get("detector_legacy_preprocessing")) is not bool
        or settings.get("detector") != "DanceTrack-YOLOX-X"
        or settings.get("reid") != "dance_sbs_S50"
        or settings.get("seed") != 123
        or settings.get("reid_num_classes") != 373
    ):
        raise ValueError("Explicit reviewed detector, ReID and seed settings required")
    for directory in (
        ctx.source / "external/YOLOX",
        ctx.source / "external/deep-person-reid",
        ctx.source / "external",
        ctx.source,
    ):
        sys.path.insert(0, str(directory))
    from yolox.exp import get_exp
    from yolox.data.data_augment import ValTransform
    from fast_reid.fastreid.config import get_cfg
    from fast_reid.fastreid.modeling.meta_arch import build_model
    from models.autoencoder import D2MP
    from models.condition_embedding import History_motion_embedding
    from tracker.DiffMOTtracker import diffmottracker

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    config = EasyDict(yaml.safe_load((ctx.source / "configs/dancetrack_test.yaml").read_text()))
    # These paths are not passed to any training/data loader. Only a fresh
    # per-output embedding workspace is created by the tracker constructor.
    config.reid_dir = str(ctx.output / "unused-embedding-cache")
    model = D2MP(config, encoder=History_motion_embedding())
    model.load_state_dict(tensor_state(weights, "ddpm", strip_data_parallel=True), strict=True)
    model.cuda().eval()
    experiment = get_exp(str(ctx.source / "external/YOLOX/exps/sportsmot/yolox_x_dancetrack.py"), None)
    detector = experiment.get_model()
    detector.load_state_dict(tensor_state(auxiliary_path(ctx, "detector"), "model"), strict=True)
    detector.cuda().eval()
    preprocess = ValTransform(legacy=settings["detector_legacy_preprocessing"])
    reid_config = get_cfg()
    reid_config.merge_from_file(str(ctx.source / "external/fast_reid/configs/MOT17/sbs_S50.yml"))
    reid_config.MODEL.BACKBONE.PRETRAIN = False
    # The published DanceTrack checkpoint retains its 373-class training head.
    # Upstream inference config defaults to zero classes. Construct the full
    # original shape instead of dropping that head or loading non-strictly;
    # eval() still returns the author's embedding path.
    reid_config.MODEL.HEADS.NUM_CLASSES = settings["reid_num_classes"]
    reid_config.freeze()
    reid = build_model(reid_config)
    reid_state = tensor_state(auxiliary_path(ctx, "reid"), "model")
    if tuple(reid_state["heads.weight"].shape) != (settings["reid_num_classes"], 2048):
        raise ValueError("Pinned DanceTrack ReID classifier shape changed")
    reid.load_state_dict(reid_state, strict=True)
    reid.cuda().half().eval()

    class ReID(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, batch):
            return self.network(batch.half())

    tracker = diffmottracker(config)
    tracker.embedder.model = ReID(reid).eval()
    tracker.embedder.cache_name = ctx.sample["id"]

    def reject_cache(*_):
        raise ValueError("No precomputed embedding cache is permitted in raw-RGB evaluation")

    tracker.embedder.load_cache = reject_cache
    return model, detector, reid, tracker, experiment, preprocess, settings


def run(sample, weights, output):
    import torch

    ctx = Context(__file__, sample, weights, output, task="V03", source_directory="diffmot", causal=True)
    model, detector, reid, tracker, experiment, preprocess, settings = build_models(ctx, weights)
    from yolox.utils import postprocess

    phase_calls = {"detector": 0, "reid": 0, "motion_encoder": 0, "denoiser": 0}
    for name, network in [
        ("detector", detector),
        ("reid", reid),
        ("motion_encoder", model.encoder),
        ("denoiser", model.diffusion.net),
    ]:

        def before(*_, label=name):
            phase_calls[label] += 1
            ctx.before_forward()

        network.register_forward_pre_hook(before)
        network.register_forward_hook(lambda *_: ctx.after_forward())
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    detections = []
    with torch.inference_mode():
        for index, frame in enumerate(ctx.sample["frames"]):
            bgr = ctx.rgb(index)[:, :, ::-1].copy()
            ratio = min(experiment.test_size[0] / frame["height"], experiment.test_size[1] / frame["width"])
            image, _ = preprocess(bgr, None, experiment.test_size)
            prediction = detector(torch.from_numpy(image)[None].cuda())
            detection = postprocess(prediction, experiment.num_classes, experiment.test_conf, experiment.nmsthre)[0]
            proposals = detection_rows(detection.cpu().numpy() if detection is not None else None, ratio)
            tracks = tracker.update(
                proposals, model, index, frame["width"], frame["height"], ctx.sample["id"] + ":" + str(index + 1), bgr
            )
            rows = [
                {"id": int(track.track_id), "box": [float(x) for x in track.tlwh], "score": float(track.score)}
                for track in tracks
            ]
            ctx.commit_frame(index, {"detections": rows})
            detections.extend(dict(row, frame=index) for row in rows)
    torch.cuda.synchronize()
    write(ctx.output / "prediction.json", {"frame_count": len(ctx.sample["frames"]), "detections": detections})
    return ctx.finish(
        time.monotonic() - started,
        {
            **settings,
            "temporal_access": "causal",
            "precomputed_detections": False,
            "precomputed_embeddings": False,
            "checkpoint_load": "weights_only-strict",
            "detector_test_size": list(experiment.test_size),
            "all_frames": True,
            "numpy_compatibility": "restore-removed-python-float-int-aliases",
            "detector_confidence": experiment.test_conf,
            "detector_nms": experiment.nmsthre,
        },
        phase_forwards=phase_calls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample, args.weights, args.output)
