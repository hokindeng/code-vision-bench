"""Convert pinned official TAP-Vid archives to safe numeric files.

Run in a separate CPU preparation process. Only NumPy's numeric reconstruction
types are accepted; no general pickle globals, persistent objects or imports.
The output still contains private annotations and must not be mounted for Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import resource
import zipfile

import numpy as np


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def latin1(value, encoding):
    if not isinstance(value, str) or encoding != "latin1":
        raise ValueError("Only legacy NumPy byte reconstruction is accepted")
    return value.encode("latin1")


class NumericUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name == "_reconstruct":
                return np._core.multiarray._reconstruct
            if name == "scalar":
                return np._core.multiarray.scalar
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return np._core.numeric._frombuffer
        if module == "_codecs" and name == "encode":
            return latin1
        raise ValueError("Non-numeric pickle global rejected")

    def persistent_load(self, pid):
        raise ValueError("Persistent pickle objects are not accepted")


def save_json(path, value):
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("Frozen preparation artifact changed")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def numeric(array, kind, shape):
    if (
        not isinstance(array, np.ndarray)
        or array.dtype.hasobject
        or array.dtype.kind not in kind
        or array.shape != shape
    ):
        raise ValueError("Official numeric array shape or type differs")
    return array


def export(archive, expected_sha256, component, output):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    if component not in {"davis", "rgb_stacking"} or file_hash(archive) != expected_sha256:
        raise ValueError("Explicit verified official archive required")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {
        "schema": "avb.tapvid-export.v1",
        "component": component,
        "archive_sha256": expected_sha256,
        "exporter_sha256": file_hash(__file__),
        "numpy_version": np.__version__,
        "timestamp_policy": "official frames have no timestamps; nominal 1 fps, metrics use frame indices",
    }
    save_json(output / "export-lock.json", identity)
    seal = output / "export-seal.json"
    if seal.exists():
        value = json.loads(seal.read_text())
        if value["identity"] != identity:
            raise ValueError("Export identity changed")
        for name, expected in value["files"].items():
            path = output / name
            if path.is_symlink() or file_hash(path) != expected:
                raise ValueError("Exported numeric file changed")
        return value
    with zipfile.ZipFile(archive) as source:
        members = [x for x in source.infolist() if x.filename.endswith(".pkl") and not x.is_dir()]
        if len(members) != 1 or not 0 < members[0].file_size <= 5_000_000_000:
            raise ValueError("Expected one bounded official TAP pickle")
        with source.open(members[0]) as stream:
            data = NumericUnpickler(stream).load()
            if stream.read(1):
                raise ValueError("Trailing pickle payload rejected")
    if component == "davis":
        if not isinstance(data, dict) or len(data) != 30:
            raise ValueError("Official DAVIS component must have 30 videos")
        entries = sorted(data.items())
    else:
        if not isinstance(data, list) or len(data) != 50:
            raise ValueError("Official RGB-stacking component must have 50 videos")
        entries = [(f"rgb-stacking-{i:03d}", value) for i, value in enumerate(data)]
    inventory, files = [], {}
    for key, value in entries:
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", key):
            raise ValueError("Invalid official video identifier")
        if not isinstance(value, dict) or not {"video", "points", "occluded"} <= set(value):
            raise ValueError("Official video is missing required arrays")
        video, points, occluded = (value[x] for x in ("video", "points", "occluded"))
        if not isinstance(video, np.ndarray) or video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
            raise ValueError("Official complete uint8 RGB video required")
        length, height, width, _ = video.shape
        if not 2 <= length <= 10000 or not 1 <= height <= 4096 or not 1 <= width <= 4096:
            raise ValueError("Official video exceeds the preparation envelope")
        if not isinstance(points, np.ndarray) or points.ndim != 3:
            raise ValueError("Official complete point array required")
        numeric(points, "f", (points.shape[0], length, 2))
        numeric(occluded, "b", (points.shape[0], length))
        if not 1 <= points.shape[0] <= 10000 or not np.isfinite(points).all():
            raise ValueError("Invalid complete point trajectories")
        visible = np.any(~occluded, axis=1)
        first = np.argmax(~occluded, axis=1)
        query = points[np.arange(len(points))[visible], first[visible]]
        if not np.all((query >= 0) & (query < 1)):
            raise ValueError("Official first query falls outside its image")
        directory = output / key
        directory.mkdir(mode=0o700, exist_ok=True)
        for name, array in (("video", video), ("points", points), ("occluded", occluded)):
            path = directory / (name + ".npy")
            if path.exists():
                if path.is_symlink():
                    raise ValueError("Numeric output symlink rejected")
                old = np.load(path, mmap_mode="r", allow_pickle=False)
                if old.dtype != array.dtype or old.shape != array.shape or not np.array_equal(old, array):
                    raise ValueError("Partial numeric export differs")
            else:
                with path.open("xb") as stream:
                    np.save(stream, array, allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
            files[path.relative_to(output).as_posix()] = file_hash(path)
        inventory.append(
            {
                "video_id": key,
                "frames": length,
                "height": height,
                "width": width,
                "all_annotated_points": len(points),
                "first_queries": int(visible.sum()),
                "component": component,
            }
        )
    value = {
        "identity": identity,
        "videos": inventory,
        "files": files,
        "full_frames": sum(x["frames"] for x in inventory),
        "first_queries": sum(x["first_queries"] for x in inventory),
        "agent_or_model_requests": 0,
    }
    save_json(seal, value)
    return value


if __name__ == "__main__":
    os.umask(0o077)
    # This is a preparation worker, never the native Agent or expert environment.
    resource.setrlimit(resource.RLIMIT_AS, (16 * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (900,) * 2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--component", choices=["davis", "rgb_stacking"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = export(a.archive, a.sha256, a.component, a.output)
    print(
        json.dumps(
            {
                "videos": len(result["videos"]),
                "frames": result["full_frames"],
                "first_queries": result["first_queries"],
                "model_requests": 0,
            }
        )
    )
