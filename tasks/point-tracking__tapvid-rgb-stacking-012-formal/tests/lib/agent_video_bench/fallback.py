"""The paper's answer for an attempt without a valid submission. Copied from evaluation.py by the generator."""
from pathlib import Path

import numpy as np

from agent_video_bench.common import Invalid, tree_manifest, write_json
from agent_video_bench.tasks import validate_prediction


def fixed_fallback(sample, root, policy):
    """A shared legal baseline, fixed before execution and independent of GT."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    task, frames = sample["task_id"], sample["frames"]
    count = len(frames)
    if policy.get("kind") != "fixed-v1":
        raise Invalid("Failure policy must be explicitly frozen as fixed-v1")
    if task in {"V01", "V05", "V06"}:
        rows = []
        for f in frames[:count - 1 if task == "V05" else count]:
            name = f"{f['index']:06d}.npy"
            shape = (f["height"], f["width"]) + ((2,) if task == "V05" else ())
            fill = policy.get("depth_metres") if task == "V06" else 0
            if task == "V06" and (type(fill) not in (int, float) or not np.isfinite(fill) or fill <= 0):
                raise Invalid("Metric-depth failure constant must be fixed in metres")
            np.save(root / name, np.full(shape, fill, dtype=np.uint8 if task == "V01" else np.float32), allow_pickle=False)
            rows.append({"frame": f["index"], "path": name})
        prediction = {{"V01": "masks", "V05": "flows", "V06": "depths"}[task]: rows}
        if task == "V06":
            prediction["unit"] = "m"
    elif task == "V02":
        prediction = {"boxes": [{"frame": i, "box": sample["inputs"]["initial_box"]} for i in range(count)]}
    elif task == "V03":
        prediction = {"frame_count": count, "detections": []}
    elif task == "V04":
        queries = sample["inputs"]["queries"]
        xy = np.asarray([[q["x"], q["y"]] for q in queries], dtype=np.float32)
        np.save(root / "tracks.npy", np.repeat(xy[:, None, :], count, axis=1), allow_pickle=False)
        np.save(root / "occluded.npy", np.ones((len(queries), count), dtype=bool), allow_pickle=False)
        prediction = {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": [q["id"] for q in queries]}
    elif task == "V07":
        prediction = {"convention": "camera_to_world", "poses": [
            {"frame": f["index"], "timestamp_s": f["timestamp_s"], "matrix": np.eye(4).tolist()} for f in frames]}
    elif task == "V08":
        prediction = {"count": 0.0}
    elif task == "V09":
        prediction = {"moments": []}
    else:
        raise Invalid("Unsupported fallback task")
    write_json(root / "prediction.json", prediction, immutable=True)
    validate_prediction(sample, root)
    return tree_manifest(root)
