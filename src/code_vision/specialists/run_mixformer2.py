"""Pinned MixFormerV2-B LaSOT path, complete and strictly sequential.

The author initialize/track implementations are used unchanged. Only constructor
checkpoint loading is replaced with an explicit weights-only strict load.
"""

from __future__ import annotations

import argparse
import sys
import time
from types import SimpleNamespace

from expert_adapter import Context, tensor_state, write


def build_tracker(context, weights):
    sys.path.insert(0, str(context.source))
    from lib.config.mixformer2_vit_online.config import cfg, update_config_from_file
    from lib.models.mixformer2_vit import build_mixformer2_vit_online
    from lib.test.tracker.basetracker import BaseTracker
    from lib.test.tracker.mixformer2_vit_online import MixFormerOnline
    from lib.test.tracker.tracker_utils import Preprocessor_wo_mask

    update_config_from_file(str(context.source / "experiments/mixformer2_vit_online/288_depth8_score.yaml"))
    # search_area_scale=5.0 is the author's tracking/test_mixformer.sh LaSOT override.
    params = SimpleNamespace(
        cfg=cfg,
        template_factor=cfg.TEST.TEMPLATE_FACTOR,
        template_size=cfg.TEST.TEMPLATE_SIZE,
        search_factor=5.0,
        search_size=cfg.TEST.SEARCH_SIZE,
        debug=0,
        save_all_boxes=False,
        vis_attn=0,
    )
    tracker = MixFormerOnline.__new__(MixFormerOnline)
    BaseTracker.__init__(tracker, params)
    network = build_mixformer2_vit_online(cfg, train=False)
    network.load_state_dict(tensor_state(weights, "net", metadata_profile="mixformer2-training-v1"), strict=True)
    tracker.cfg, tracker.network = cfg, network.cuda().eval()
    tracker.preprocessor = Preprocessor_wo_mask()
    tracker.state, tracker.frame_id, tracker.debug = None, 0, 0
    tracker.attn_weights, tracker.save_all_boxes = [], False
    tracker.update_intervals = cfg.TEST.UPDATE_INTERVALS.LASOT
    tracker.online_sizes = cfg.TEST.ONLINE_SIZES.LASOT
    tracker.update_interval, tracker.online_size = tracker.update_intervals[0], tracker.online_sizes[0]
    tracker.max_score_decay = 1.0
    # Count full tracker calls. Online template feature extraction, when the
    # frozen author configuration enables it, is recorded separately as well.
    network.register_forward_pre_hook(lambda *_: context.before_forward())
    network.register_forward_hook(lambda *_: context.after_forward())
    original = network.set_online

    def set_online(*args, **kwargs):
        context.before_forward()
        result = original(*args, **kwargs)
        context.after_forward()
        return result

    network.set_online = set_online
    return tracker


def run(sample, weights, output):
    import torch

    ctx = Context(__file__, sample, weights, output, task="V02", source_directory="mixformer2", causal=True)
    tracker = build_tracker(ctx, weights)
    boxes = []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for index in range(len(ctx.sample["frames"])):
        rgb = ctx.rgb(index)
        if index == 0:
            box = list(ctx.sample["inputs"]["initial_box"])
            tracker.initialize(rgb, {"init_bbox": box})
        else:
            box = tracker.track(rgb)["target_bbox"]
        box = [float(x) for x in box]
        if len(box) != 4 or not all(__import__("math").isfinite(x) for x in box) or min(box[2:]) <= 0:
            raise ValueError("MixFormer returned an invalid complete-frame box")
        ctx.commit_frame(index, {"box": box})
        boxes.append({"frame": index, "box": box})
    torch.cuda.synchronize()
    write(ctx.output / "prediction.json", {"boxes": boxes})
    return ctx.finish(
        time.monotonic() - started,
        {
            "model": "MixFormerV2-B",
            "author_config": "288_depth8_score",
            "search_area_scale": 5.0,
            "temporal_access": "causal",
            "initialization": "public-first-box-only",
            "checkpoint_load": "weights_only-strict",
            "discarded_metadata_profile": "mixformer2-training-v1",
            "all_frames": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample, args.weights, args.output)
