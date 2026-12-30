"""Author Metric Video Depth Anything-Large inference over every RGB frame."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from expert_adapter import Context, canonical, write


def run(sample, weights, output):
    import numpy as np
    import torch

    context = Context(__file__, sample, weights, output, task="V06", source_directory="metric-vda-source")
    sys.path.insert(0, str(context.source))
    from video_depth_anything.video_depth import VideoDepthAnything, INFER_LEN, OVERLAP, KEYFRAMES

    if (INFER_LEN, OVERLAP, KEYFRAMES) != (32, 10, [0, 12, 24, 25, 26, 27, 28, 29, 30, 31]):
        raise ValueError("Author temporal inference schedule changed")
    if not torch.cuda.is_available():
        raise ValueError("Approved GPU expert device required")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    model = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], metric=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval()
    original_forward = model.forward

    def counted_forward(*args, **kwargs):
        context.before_forward()
        result = original_forward(*args, **kwargs)
        torch.cuda.synchronize()
        context.after_forward()
        return result

    model.forward = counted_forward
    frames = np.stack([context.rgb(i) for i in range(len(context.sample["frames"]))])
    times = [f["timestamp_s"] for f in context.sample["frames"]]
    nominal_fps = 1 / float(np.median(np.diff(times)))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.inference_mode():
        depths, _ = model.infer_video_depth(frames, nominal_fps, input_size=518, device="cuda", fp32=False)
    torch.cuda.synchronize()
    if len(depths) != len(frames) or not np.isfinite(depths).all():
        raise ValueError("Metric VDA did not return a complete finite timeline")
    predictions, floored = [], 0
    for i, depth in enumerate(depths):
        row = context.sample["frames"][i]
        if depth.shape != (row["height"], row["width"]) or np.any(depth < 0):
            raise ValueError("Invalid metric depth geometry or negative output")
        # ReLU may produce exact zero. This declared numeric floor only enforces
        # the shared positive-metre output contract; no ground truth is used.
        floored += int(np.count_nonzero(depth < 1e-6))
        name = f"depth-{i:06d}.npy"
        np.save(output / name, np.maximum(depth, 1e-6).astype(np.float32), allow_pickle=False)
        predictions.append({"frame": i, "path": name})
    write(output / "prediction.json", {"unit": "m", "depths": predictions})
    return context.finish(
        time.monotonic() - started,
        {
            "encoder": "vitl",
            "metric": True,
            "input_size": 518,
            "fp32": False,
            "window": 32,
            "overlap": 10,
            "stride": 22,
            "keyframes": KEYFRAMES,
            "alignment": "metric author path: scale=1, shift=0, no GT alignment",
            "positive_floor_m": 1e-6,
            "time_stride": 1,
            "seed": 0,
            "intrinsics_usage": "available equally; released metric model does not condition on K",
        },
        complete_output_frames=len(predictions),
        floored_pixels=floored,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(canonical(run(a.sample, a.weights, a.output)))
