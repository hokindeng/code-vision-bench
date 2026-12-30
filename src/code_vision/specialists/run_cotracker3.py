"""Reviewed CoTracker3 official joint-evaluation adapter on complete public video.

Requires adjacent pinned cotracker3-source/ and expert-identity.json. No ground
truth, learned preprocessing, source fetching, temporal truncation or retries.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(canonical(value) + "\n")


def environment():
    import platform

    return {
        "python": platform.python_version(),
        "packages": dict(
            sorted(
                (x.metadata["Name"].lower().replace("_", "-"), x.version)
                for x in importlib.metadata.distributions()
                if x.metadata.get("Name")
            )
        ),
    }


def run(sample_path, weights, output):
    import numpy as np
    import torch
    from PIL import Image

    root = Path(__file__).resolve().parent
    source = root / "cotracker3-source"
    pinned = json.loads((source / "source-lock.json").read_text())
    identity = json.loads((root / "expert-identity.json").read_text())
    for name, row in pinned["files"].items():
        if file_hash(source / name) != row["sha256"]:
            raise ValueError("Pinned expert source changed")
    if (
        pinned["commit"] != identity["source_commit"]
        or file_hash(weights) != identity["weights_sha256"]
        or digest(environment()) != identity["environment_sha256"]
    ):
        raise ValueError("Expert source, weights or dependencies changed")
    sample = json.loads(sample_path.read_text())
    if sample["task_id"] != "V04" or sample["synthetic"] or sample["inputs"]["query_mode"] != "first":
        raise ValueError("Complete real TAP-Vid first-query input required")
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError("Expert output must be new; recover prior execution instead of rerunning")
    intent = {
        "sample_sha256": digest(sample),
        "expert_identity_sha256": digest(identity),
        "started_epoch": time.time(),
        "gpu_forwards_attempted": 0,
        "gpu_forwards_completed": 0,
    }
    write(output / "forward-intent.json", intent)
    frames = []
    for i, row in enumerate(sample["frames"]):
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or i != row["index"]:
            raise ValueError("Invalid public frame inventory")
        path = sample_path.parent / relative
        if path.is_symlink() or file_hash(path) != row["sha256"]:
            raise ValueError("Public expert input changed")
        with Image.open(path) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError("Public expert input geometry changed")
            frames.append(np.asarray(image.convert("RGB")).copy())
    video_array = np.stack(frames)
    queries = sample["inputs"]["queries"]
    q_array = np.asarray([[q["frame"], q["x"], q["y"]] for q in queries], dtype=np.float32)
    sys.path.insert(0, str(source))
    from cotracker.models.build_cotracker import build_cotracker
    from cotracker.models.evaluation_predictor import EvaluationPredictor

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise ValueError("Approved GPU expert device required")
    settings = {
        "offline": True,
        "window_len": 60,
        "single_point": False,
        "grid_size": 5,
        "local_grid_size": 8,
        "sift_size": 0,
        "num_uniformly_sampled_pts": 0,
        "n_iters": 6,
        "local_extent": 50,
        "interp_shape": [384, 512],
        "visibility_threshold": 0.6,
        "seed": 0,
        "dtype": "float32",
        "time_stride": 1,
        "query_subset": False,
        "backward_pass": False,
    }
    model = build_cotracker(str(weights), offline=True, window_len=60, v2=False)
    predictor = (
        EvaluationPredictor(
            model,
            interp_shape=(384, 512),
            grid_size=5,
            local_grid_size=8,
            single_point=False,
            sift_size=0,
            num_uniformly_sampled_pts=0,
            n_iters=6,
            local_extent=50,
        )
        .cuda()
        .eval()
    )
    video = torch.from_numpy(video_array).permute(0, 3, 1, 2).unsqueeze(0).to("cuda", dtype=torch.float32)
    query_tensor = torch.from_numpy(q_array).unsqueeze(0).cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    intent["gpu_forwards_attempted"] = 1
    write(output / "forward-intent.json", intent)
    with torch.inference_mode():
        tracks, visibility = predictor(video, query_tensor)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    intent["gpu_forwards_completed"] = 1
    write(output / "forward-intent.json", intent)
    tracks = tracks[0].permute(1, 0, 2).float().cpu().numpy()
    occluded = ~(visibility[0].permute(1, 0).cpu().numpy() > 0.6)
    if (
        tracks.shape != (len(queries), len(frames), 2)
        or occluded.shape != tracks.shape[:2]
        or not np.isfinite(tracks).all()
    ):
        raise ValueError("Expert output does not cover all frames and queries")
    np.save(output / "tracks.npy", tracks, allow_pickle=False)
    np.save(output / "occluded.npy", occluded, allow_pickle=False)
    write(
        output / "prediction.json",
        {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": [q["id"] for q in queries]},
    )
    receipt = {
        "schema": "avb.expert-usage.v1",
        "expert_identity_sha256": digest(identity),
        "sample_sha256": digest(sample),
        "gpu_forwards": 1,
        "full_frames": len(frames),
        "all_queries": len(queries),
        "inference_wall_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "settings": settings,
        "official_mode": "author-recommended joint evaluation, not single-point paper reproduction",
        "annotation_access": False,
    }
    write(output / "adapter-receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(canonical(run(a.sample, a.weights, a.output)))
