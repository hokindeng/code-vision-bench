"""Nine task contracts; registration is not official-benchmark acceptance."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from pathlib import Path

import numpy as np

from .common import Invalid, digest, finite, inside, integer, load_json


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    benchmark: str
    main_inputs: int
    temporal_access: str
    metric: str
    higher_is_better: bool
    output_help: str


TASKS = {x.id: x for x in [
    Task("V01", "referring_video_segmentation", "Ref-DAVIS17", 30, "offline", "J&F", True,
         'prediction.json: {"masks":[{"frame":0,"path":"mask0.npy"}, ...]}; binary HxW masks for every frame.'),
    Task("V02", "single_object_tracking", "LaSOT", 100, "causal", "success_AUC", True,
         'prediction.json per current frame: {"box":[x,y,width,height]}; pixel xywh, same initial target.'),
    Task("V03", "multi_object_tracking", "DanceTrack", 25, "causal", "HOTA", True,
         'prediction.json per current frame: {"detections":[{"id":1,"box":[x,y,w,h],"score":0.9}, ...]}; persistent person IDs; empty detections allowed.'),
    Task("V04", "point_tracking", "TAP-Vid", 80, "offline", "AJ", True,
         'prediction.json: {"tracks":"tracks.npy","occluded":"occluded.npy","query_ids":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.'),
    Task("V05", "video_optical_flow", "Sintel", 20, "offline", "EPE", False,
         'prediction.json: {"flows":[{"frame":0,"path":"flow0.npy"}, ...]}; float [H,W,2] xy pixel displacement for all T-1 adjacent pairs.'),
    Task("V06", "video_metric_depth", "Bonn", 20, "offline", "AbsRel", False,
         'prediction.json: {"unit":"m","depths":[{"frame":0,"path":"depth0.npy"}, ...]}; positive float [H,W] depth in metres for every frame.'),
    Task("V07", "camera_trajectory", "TUM_RGB_only", 25, "offline", "ATE_RMSE", False,
         'prediction.json: {"convention":"camera_to_world","poses":[{"frame":0,"timestamp_s":0.0,"matrix":[[...],[...],[...],[0,0,0,1]]}, ...]}; SE(3) for every timestamp, no GT scale.'),
    Task("V08", "repetition_counting", "RepCount-A", 100, "offline", "normalized_MAE", False,
         'prediction.json: {"count":3.0}; finite nonnegative repetition count for the complete video.'),
    Task("V09", "temporal_grounding", "QVHighlights", 100, "offline", "moment_mAP", True,
         'prediction.json: {"moments":[{"start_s":0.0,"end_s":2.0,"score":0.9}, ...]}; seconds within the complete video, confidence in [0,1].'),
]}


def registry():
    return [asdict(x) for x in TASKS.values()]


def registry_hash():
    return digest(registry())


# No coordinate, size, depth, distance or count in the nine tasks comes near this. Sums and squares of numbers below
# it stay finite, so an answer that passes the check can always be scored.
LARGEST = 1e9


def number(value, label):
    if abs(finite(value, label)) > LARGEST:
        raise Invalid(f"Larger than {LARGEST:.0e}: {label}")
    return value


def box(value):
    if not isinstance(value, list) or len(value) != 4:
        raise Invalid("Expected xywh box")
    for x in value:
        number(x, "box")
    if value[2] < 0 or value[3] < 0:
        raise Invalid("Box dimensions must be nonnegative")


def probability(value):
    finite(value, "score")
    if not 0 <= value <= 1:
        raise Invalid("The score must be in [0,1]")


def records(value, label):
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise Invalid("Expected object records: " + label)
    return value


DTYPES = {"b": "bool", "bu": "bool or unsigned integer", "f": "float"}


def array(root, name, shape, kinds, max_bytes):
    p = inside(root, name)
    if p.suffix != ".npy" or p.stat().st_size > max_bytes:
        raise Invalid("Expected bounded NPY, never pickle or NPZ")
    try:
        a = np.load(p, mmap_mode="r", allow_pickle=False)
    except (ValueError, OSError) as error:
        raise Invalid("Invalid numeric NPY") from error
    if a.shape != tuple(shape) or a.dtype.kind not in kinds or a.dtype.hasobject:
        sizes = ["x".join(map(str, s)) for s in (shape, a.shape)]
        raise Invalid(f"{name}: expected {DTYPES[kinds]} {sizes[0]}, got {a.dtype.name} {sizes[1] or 'scalar'}")
    flat = a.reshape(-1)
    for start in range(0, flat.size, 1_000_000):
        part = flat[start:start + 1_000_000]
        if not np.isfinite(part).all():
            raise Invalid("Non-finite array values")
        if a.dtype.kind == "f" and (np.abs(part) > LARGEST).any():
            raise Invalid(f"Array values larger than {LARGEST:.0e}")
    return a


def validate_prediction(sample, root, *, frame=None, max_bytes=96_000_000):
    """Validate format and full coverage without any GT or quality feedback."""
    root = Path(root)
    prediction_path = inside(root, "prediction.json")
    prediction = load_json(prediction_path)
    if not isinstance(prediction, dict):
        raise Invalid("Prediction must be an object")
    task_id = sample["task_id"]
    frames = sample["frames"]
    count = len(frames)
    files = ["prediction.json"]
    if task_id in {"V01", "V05", "V06"}:
        key = {"V01": "masks", "V05": "flows", "V06": "depths"}[task_id]
        expected = count - 1 if task_id == "V05" else count
        rows = prediction.get(key)
        records(rows, key)
        if len(rows) != expected:
            raise Invalid("Prediction must cover the complete timeline")
        if task_id == "V06" and prediction.get("unit") != "m":
            raise Invalid("Depth must be in metres")
        for i, row in enumerate(rows):
            if row.get("frame") != i or type(row.get("frame")) is not int:
                raise Invalid("Wrong frame order")
            shape = (frames[i]["height"], frames[i]["width"])
            if task_id == "V05":
                shape += (2,)
            a = array(root, row.get("path"), shape, "bu" if task_id == "V01" else "f", max_bytes)
            if task_id == "V01" and not np.isin(a, [0, 1]).all():
                raise Invalid("Masks must be binary, with no label conversion")
            if task_id == "V06" and not (a > 0).all():
                raise Invalid("Metric depth must be positive")
            files.append(row["path"])
    elif task_id == "V02":
        if frame is not None:
            box(prediction.get("box"))
        else:
            rows = records(prediction.get("boxes"), "boxes")
            if len(rows) != count or [integer(x.get("frame"), "frame") for x in rows] != list(range(count)):
                raise Invalid("All causal frame submissions are required")
            for row in rows:
                box(row.get("box"))
    elif task_id == "V03":
        rows = records(prediction.get("detections"), "detections")
        if frame is None and integer(prediction.get("frame_count"), "frame count") != count:
            raise Invalid("MOT frame coverage must be explicit")
        seen = set()
        for row in rows:
            f = frame if frame is not None else integer(row.get("frame"), "frame", 0, count - 1)
            identity = integer(row.get("id"), "track id")
            if (f, identity) in seen:
                raise Invalid("Duplicate identity in a frame")
            seen.add((f, identity))
            box(row.get("box"))
            probability(row.get("score"))
    elif task_id == "V04":
        ids = [q["id"] for q in sample["inputs"]["queries"]]
        if prediction.get("query_ids") != ids:
            raise Invalid("Query order or query coverage differs")
        array(root, prediction.get("tracks"), (len(ids), count, 2), "f", max_bytes)
        array(root, prediction.get("occluded"), (len(ids), count), "b", max_bytes)
        files += [prediction["tracks"], prediction["occluded"]]
    elif task_id == "V07":
        rows = records(prediction.get("poses"), "poses")
        if prediction.get("convention") != "camera_to_world" or len(rows) != count:
            raise Invalid("A complete camera-to-world trajectory is required")
        for i, row in enumerate(rows):
            if integer(row.get("frame"), "frame") != i or finite(row.get("timestamp_s"), "timestamp") != frames[i]["timestamp_s"]:
                raise Invalid("Trajectory time association changed")
            try:
                a = np.asarray(row.get("matrix"), dtype=float)
            except (ValueError, TypeError, OverflowError) as error:
                raise Invalid("Invalid pose matrix") from error
            if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6):
                raise Invalid("Invalid homogeneous pose")
            if (np.abs(a) > LARGEST).any():
                raise Invalid(f"Pose larger than {LARGEST:.0e}")
            r = a[:3, :3]
            if not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or not math.isclose(np.linalg.det(r), 1, abs_tol=1e-3):
                raise Invalid("Pose rotation must be in SO(3)")
    elif task_id == "V08":
        if number(prediction.get("count"), "count") < 0:
            raise Invalid("Count must be nonnegative")
    elif task_id == "V09":
        rows = records(prediction.get("moments"), "moments")
        if len(rows) > 100:
            raise Invalid("Expected at most 100 predicted moments")
        duration = sample["inputs"]["duration_s"]
        for row in rows:
            start = finite(row.get("start_s"), "start")
            end = finite(row.get("end_s"), "end")
            if not 0 <= start < end <= duration:
                raise Invalid("Moment outside the input video")
            probability(row.get("score"))
    else:
        raise Invalid("Unknown task")
    if len(files) != len(set(files)):
        raise Invalid("Array artifact names must be unique")
    return {"task_id": task_id, "frame": frame, "valid": True, "files": files,
            "frame_count": count, "prediction": prediction}
