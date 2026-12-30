"""Content-addressed public inputs. Ground truth never enters this schema."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from PIL import Image

from .common import Invalid, digest, file_hash, finite, identifier, inside, integer, load_json, write_json
from .tasks import TASKS, box


INPUT_KEYS = {
    "V01": {"expression"},
    "V02": {"initial_box"},
    "V03": set(),
    "V04": {"queries", "query_mode"},
    "V05": set(),
    "V06": {"intrinsics"},
    "V07": {"intrinsics"},
    "V08": {"instruction"},
    "V09": {"query", "duration_s"},
}


def validate_manifest(obj):
    expected = {
        "schema",
        "id",
        "task_id",
        "benchmark",
        "split",
        "source_id",
        "source_family",
        "synthetic",
        "frames",
        "inputs",
        "provenance",
    }
    if not isinstance(obj, dict) or set(obj) != expected or obj["schema"] != "avb.sample.v1":
        raise Invalid("Unknown public sample schema or fields")
    for name in ("id", "source_id", "source_family"):
        identifier(obj[name], name)
    if obj["task_id"] not in TASKS:
        raise Invalid("Unknown task")
    if obj["split"] not in {"historical-dev", "discovery-dev", "sealed-confirmation", "official-audit"}:
        raise Invalid("Explicit development, confirmation or official-audit split required")
    if type(obj["synthetic"]) is not bool:
        raise Invalid("Explicit synthetic flag required")
    if not isinstance(obj["benchmark"], str) or not obj["benchmark"]:
        raise Invalid("Benchmark identity required")
    provenance = obj["provenance"]
    if not isinstance(provenance, dict) or set(provenance) != {"license", "source_uri", "exposure"}:
        raise Invalid("License, source and exposure provenance required")
    if any(not isinstance(x, str) or not x for x in provenance.values()):
        raise Invalid("Empty provenance")
    frames = obj["frames"]
    if not isinstance(frames, list) or not 2 <= len(frames) <= 1_000_000:
        raise Invalid("A full video needs at least two frame records")
    paths = set()
    previous = -1
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict) or set(frame) != {"index", "path", "sha256", "timestamp_s", "width", "height"}:
            raise Invalid("Unknown frame fields")
        if integer(frame["index"], "frame index") != i:
            raise Invalid("Frame indices must be contiguous")
        t = finite(frame["timestamp_s"], "timestamp")
        if t < 0 or t <= previous:
            raise Invalid("Timestamps must be strictly increasing")
        previous = t
        for dimension in ("width", "height"):
            integer(frame[dimension], dimension, 1, 32768)
        if frame["width"] * frame["height"] > 100_000_000:
            raise Invalid("Oversized decoded frame")
        if (
            not isinstance(frame["sha256"], str)
            or len(frame["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in frame["sha256"])
        ):
            raise Invalid("Frame digest missing")
        from .common import relative_path

        relative_path(frame["path"])
        if frame["path"] in paths:
            raise Invalid("Duplicate frame path")
        paths.add(frame["path"])
    inputs = obj["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != INPUT_KEYS[obj["task_id"]]:
        raise Invalid("Task inputs must use the public allowlist")
    if obj["task_id"] == "V02":
        box(inputs["initial_box"])
        if inputs["initial_box"][2] <= 0 or inputs["initial_box"][3] <= 0:
            raise Invalid("Initial target box must have positive area")
    if obj["task_id"] in {"V06", "V07"}:
        import numpy as np

        try:
            k = np.asarray(inputs["intrinsics"], dtype=float)
        except (ValueError, TypeError) as error:
            raise Invalid("Invalid camera intrinsics") from error
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or k[0, 0] <= 0
            or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise Invalid("Invalid camera intrinsics")
    for name in ("expression", "query", "instruction"):
        if name in inputs and (not isinstance(inputs[name], str) or not inputs[name] or len(inputs[name]) > 16000):
            raise Invalid("Invalid task text")
    if obj["task_id"] == "V04":
        queries = inputs["queries"]
        if inputs["query_mode"] != "first" or not isinstance(queries, list) or not queries:
            raise Invalid("Current TAP contract requires complete official first queries")
        identities = set()
        for q in queries:
            if not isinstance(q, dict) or set(q) != {"id", "frame", "x", "y"}:
                raise Invalid("Invalid query fields")
            identifier(q["id"], "query id")
            if q["id"] in identities:
                raise Invalid("Duplicate query id")
            identities.add(q["id"])
            f = frames[integer(q["frame"], "query frame", 0, len(frames) - 1)]
            if not 0 <= finite(q["x"], "query x") < f["width"] or not 0 <= finite(q["y"], "query y") < f["height"]:
                raise Invalid("Query outside its frame")
    if obj["task_id"] == "V09" and finite(inputs["duration_s"], "duration") <= frames[-1]["timestamp_s"]:
        raise Invalid("Duration must include the last frame")
    return obj


class Sample:
    def __init__(self, path, *, verify_files=True):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.manifest = validate_manifest(load_json(self.path))
        self.sha256 = digest(self.manifest)
        if verify_files:
            self.verify()

    def verify(self):
        for frame in self.manifest["frames"]:
            p = inside(self.root, frame["path"])
            if p.stat().st_size > 100_000_000 or file_hash(p) != frame["sha256"]:
                raise Invalid("Input frame identity changed")
            with Image.open(p) as im:
                if im.format not in {"PNG", "JPEG"} or im.size != (frame["width"], frame["height"]):
                    raise Invalid("Frame codec or geometry differs from manifest")
                im.verify()

    def public_view(self, cursor=None):
        task = TASKS[self.manifest["task_id"]]
        view = {k: self.manifest[k] for k in ("id", "task_id", "benchmark", "inputs")}
        view.update(
            {
                "frame_count": len(self.manifest["frames"]),
                "temporal_access": task.temporal_access,
                "output_contract": task.output_help,
                "coordinates": "Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.",
            }
        )
        if task.temporal_access == "causal":
            if cursor is None:
                raise Invalid("Causal view requires an explicit committed cursor")
            view["current_frame"] = cursor
            view["frames"] = [self.manifest["frames"][cursor]] if cursor < len(self.manifest["frames"]) else []
        else:
            view["frames"] = self.manifest["frames"]
        # No host paths, provenance, GT or other-group output in model context.
        return json.loads(json.dumps(view))

    def stage(self, target, cursor=None):
        target = Path(target)
        view = self.public_view(cursor)
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        for frame in view["frames"]:
            source = inside(self.root, frame["path"])
            dest = inside(target, frame["path"], must_exist=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(source, dest)
                dest.chmod(0o400)
            if file_hash(dest) != frame["sha256"]:
                raise Invalid("Staged input identity differs")
        write_json(target / "input.json", view, immutable=True)
        return view

    def task_card(self, cursor=None):
        """A bounded description; code still receives the complete public manifest.

        Repeating every frame hash in a language-model prompt is not a video
        observation and scales poorly for long sequences. This representation is
        fixed before a campaign, not a context-dependent history truncation.
        """
        view = self.public_view(cursor)
        frames = view.pop("frames")
        view["input_manifest"] = {
            "path": "AVB_INPUT/input.json",
            "frames": "Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to AVB_INPUT.",
            "available_frame_count": len(frames),
            "first_frame": frames[0] if frames else None,
            "last_frame": frames[-1] if frames else None,
            "all_protocol_frames_available_to_code": view["temporal_access"] == "offline",
        }
        return view

    def stage_readonly(self, target, cursor=None):
        """Build the same public view, binding verified RGB only at execution.

        No link or duplicate RGB file is created. Causal views bind precisely
        one frame; offline views bind a directory only after its exact file
        set and every byte match the full public frame manifest.
        """
        from .common import tree_manifest

        target = Path(target).absolute()
        if any(path.is_symlink() for path in [target, *target.parents]):
            raise Invalid("Read-only input views cannot follow symlinks")
        view = self.public_view(cursor)
        frames = view["frames"]
        if not frames or any(Path(frame["path"]).parent != Path("frames") for frame in frames):
            raise Invalid("Read-only frame staging requires a nonempty flat frames directory")
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        (target / "frames").mkdir(exist_ok=True, mode=0o700)
        causal = TASKS[self.manifest["task_id"]].temporal_access == "causal"
        placeholders = {Path(frames[0]["path"]).name} if causal else set()
        present = {p.name for p in (target / "frames").iterdir()}
        if not present <= placeholders:
            raise Invalid("Read-only view contains an unexpected mount destination")
        for name in present:
            if inside(target, "frames/" + name).stat().st_size != 0:
                raise Invalid("Read-only mount placeholders must contain no cached data")
        expected = {}
        for frame in frames:
            path = inside(self.root, frame["path"])
            if file_hash(path) != frame["sha256"]:
                raise Invalid("Read-only input frame changed")
            expected[Path(frame["path"]).name] = {"sha256": frame["sha256"], "bytes": path.stat().st_size}
        if causal:
            assert len(frames) == 1
            placeholder = target / frames[0]["path"]
            if not placeholder.exists():
                with placeholder.open("xb"):
                    pass
            mounts = [{"source": str(inside(self.root, frames[0]["path"])), "relative": frames[0]["path"]}]
        else:
            source = self.root / "frames"
            if tree_manifest(source) != expected:
                raise Invalid("Offline frame directory contains extra, missing or changed files")
            mounts = [{"source": str(source), "relative": "frames"}]
        write_json(target / "input.json", view, immutable=True)
        write_json(
            target.with_name(target.name + "-mounts.json"),
            {"sample_sha256": self.sha256, "frame_files": expected, "mounts": mounts},
            immutable=True,
        )
        return view, mounts

    def observed_frames(self, requested, cursor=None):
        if (
            not isinstance(requested, list)
            or not all(type(x) is int for x in requested)
            or len(requested) != len(set(requested))
        ):
            raise Invalid("Unique observed frame indices required")
        maximum = len(self.manifest["frames"]) - 1
        if TASKS[self.manifest["task_id"]].temporal_access == "causal":
            if cursor is None:
                raise Invalid("No causal reveal cursor")
            maximum = min(maximum, cursor)
        result = []
        for i in requested:
            integer(i, "observed frame", 0, maximum)
            result.append(self.manifest["frames"][i])
        return result
