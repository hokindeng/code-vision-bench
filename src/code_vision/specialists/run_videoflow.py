"""Complete Sintel flow with the author's VideoFlow MOF five-frame schedule.

Uses the Things checkpoint, strict full-parameter loading and original raster.
The first frame is repeated and the tail window is retained exactly as in
MpiSintelTrain / validate_sintel. Every original adjacent pair appears once.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from expert_adapter import Context, canonical, write


def windows(frame_count, input_frames=5):
    if frame_count < input_frames - 1 or input_frames != 5:
        raise ValueError("Author five-frame schedule needs at least four original frames")
    padded = [0, *range(frame_count)]
    result = []
    for start in range(0, len(padded) - input_frames + 1, input_frames - 2):
        result.append((padded[start : start + input_frames], list(range(start, start + input_frames - 2))))
    remainder = (len(padded) - 2) % (input_frames - 2)
    if remainder:
        result.append((padded[-input_frames:], list(range(frame_count - 1 - remainder, frame_count - 1))))
    if [i for _, indices in result for i in indices] != list(range(frame_count - 1)):
        raise ValueError("Expert schedule changed the complete adjacent-pair denominator")
    return result


def run(sample, weights, output):
    import numpy as np
    import torch

    context = Context(__file__, sample, weights, output, task="V05", source_directory="videoflow-source")
    sys.path.insert(0, str(context.source))
    from configs.multiframes_sintel_submission import get_cfg
    from core.Networks import build_network
    from core.utils.utils import InputPadder

    if not torch.cuda.is_available():
        raise ValueError("Approved GPU expert device required")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    cfg = get_cfg()
    # The full Things checkpoint supplies both encoders. Suppress downloading
    # redundant initialization; strict=True below rejects any missing weights.
    cfg.MOFNetStack.pretrain = False
    model = build_network(cfg)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(k.startswith("module.") for k in state):
        raise ValueError("Expected the author DataParallel state dictionary")
    model.load_state_dict({k[len("module.") :]: v for k, v in state.items()}, strict=True)
    model.cuda().eval()
    del state
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    predictions = []
    schedule = windows(len(context.sample["frames"]))
    with torch.inference_mode():
        for frame_ids, pair_ids in schedule:
            frames = np.stack([context.rgb(i) for i in frame_ids])
            tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().unsqueeze(0).cuda()
            padder = InputPadder(tensor.shape)
            context.before_forward()
            flow, _ = model(padder.pad(tensor), {})
            torch.cuda.synchronize()
            context.after_forward()
            flow = padder.unpad(flow[0]).float().cpu()
            forward = flow[: flow.shape[0] // 2][-len(pair_ids) :]
            if len(forward) != len(pair_ids):
                raise ValueError("VideoFlow returned an incomplete window")
            for frame_id, value in zip(pair_ids, forward, strict=True):
                value = value.permute(1, 2, 0).numpy()
                row = context.sample["frames"][frame_id]
                if value.shape != (row["height"], row["width"], 2) or not np.isfinite(value).all():
                    raise ValueError("Invalid full-resolution flow")
                name = f"flow-{frame_id:06d}.npy"
                np.save(output / name, value, allow_pickle=False)
                predictions.append({"frame": frame_id, "path": name})
            del tensor, flow, forward
    write(output / "prediction.json", {"flows": predictions})
    return context.finish(
        time.monotonic() - started,
        {
            "checkpoint_training": "Things; no Sintel fine-tuned weights",
            "input_frames": 5,
            "window_stride": 3,
            "boundary": "author repeat-first and final remainder window",
            "decoder_depth": 32,
            "mixed_precision": True,
            "corr_fn": "default",
            "seed": 0,
            "original_resolution": True,
            "time_stride": 1,
        },
        adjacent_pairs=len(predictions),
        window_count=len(schedule),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(canonical(run(a.sample, a.weights, a.output)))
