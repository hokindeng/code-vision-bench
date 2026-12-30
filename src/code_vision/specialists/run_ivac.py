"""IVAC-P2L RepCount inference using the author's full-span 64-frame rule.

Every protocol frame remains in the public input. The specialist's published
temporal sampling is explicit; there is no GT-dependent crop or label loader.
"""

from __future__ import annotations

import argparse
import sys
import time

from expert_adapter import Context, tensor_state, write


def sampled_indices(frame_count, count=64):
    if type(frame_count) is not int or frame_count <= 0 or count != 64:
        raise ValueError("Positive complete timeline and fixed author 64-frame model required")
    if frame_count >= count:
        return [i * frame_count // count - 1 for i in range(1, count + 1)]
    return [*range(frame_count), *([frame_count - 1] * (count - frame_count))]


def preprocess(rgb_frames):
    import cv2
    import numpy as np

    # Preserve the author's transpose(0,3,2,1), including its spatial-axis
    # convention; do not silently substitute a more conventional transpose.
    values = np.asarray([cv2.resize(frame, (224, 224)) for frame in rgb_frames], dtype=np.float32)
    values = values.transpose(0, 3, 2, 1)
    values = values - np.asarray([123.675, 116.28, 103.53], dtype=np.float32)[None, :, None, None]
    values /= np.asarray([58.395, 57.12, 57.375], dtype=np.float32)[None, :, None, None]
    return values.transpose(1, 0, 2, 3)[None].copy()


def build_model(context, weights):
    sys.path.insert(0, str(context.source))
    from mmcv import Config
    from mmaction.models import build_model as build_recognizer
    from models.IVAC import IVAC_P2L

    class FullCheckpointIVAC(IVAC_P2L):
        def load_model(self):
            config = Config.fromfile(self.config)
            config.model.backbone.pretrained = None
            # The final strictly loaded checkpoint must contain the entire
            # backbone. No second checkpoint or online download is substituted.
            return build_recognizer(
                config.model, train_cfg=config.get("train_cfg"), test_cfg=config.get("test_cfg")
            ).backbone

    model = FullCheckpointIVAC(
        config=str(context.source / "configs/recognition/swin/swin_tiny_patch244_window877_kinetics400_1k.py"),
        checkpoint=None,
        num_frames=64,
        scales=[1, 4, 8],
        OPEN=False,
    )
    model.load_state_dict(tensor_state(weights, "state_dict", strip_data_parallel=True), strict=True)
    return model.cuda().eval()


def run(sample, weights, output):
    import numpy as np
    import torch

    ctx = Context(__file__, sample, weights, output, task="V08", source_directory="ivac")
    model = build_model(ctx, weights)
    indices = sampled_indices(len(ctx.sample["frames"]))
    # Count the outer counting call and every nested Swin crop invocation.
    backbone_calls = [0]

    def before(*_):
        backbone_calls[0] += 1
        ctx.before_forward()

    model.backbone.register_forward_pre_hook(before)
    model.backbone.register_forward_hook(lambda *_: ctx.after_forward())
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    tensor = torch.from_numpy(preprocess([ctx.rgb(i) for i in indices])).cuda()
    ctx.before_forward()
    with torch.inference_mode():
        density, _, _ = model(tensor)
    torch.cuda.synchronize()
    ctx.after_forward()
    # Author test_loop uses sum(...).round(), not integer truncation or clipping.
    count = float(density.sum(dim=1).round().item())
    if not np.isfinite(count) or count < 0:
        raise ValueError("IVAC returned an invalid count; do not silently clip it")
    np.save(ctx.output / "density.npy", density.float().cpu().numpy(), allow_pickle=False)
    write(ctx.output / "prediction.json", {"count": count})
    return ctx.finish(
        time.monotonic() - started,
        {
            "model": "IVAC-P2L",
            "full_timeline_frames": len(ctx.sample["frames"]),
            "sampled_frame_indices": indices,
            "num_frames": 64,
            "scales": [1, 4, 8],
            "count_rounding": "author-torch-round",
            "checkpoint_load": "weights_only-strict",
            "forward_count_unit": "one outer model call plus all nested Swin crop calls",
        },
        backbone_forwards=backbone_calls[0],
        counting_model_forwards=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample, args.weights, args.output)
