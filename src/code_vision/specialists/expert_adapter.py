"""Shared checks for reviewed, offline expert adapters; no dataset/GT access."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("w") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def environment():
    return {
        "python": platform.python_version(),
        "packages": dict(
            sorted(
                (d.metadata["Name"].lower().replace("_", "-"), d.version)
                for d in importlib.metadata.distributions()
                if d.metadata.get("Name")
            )
        ),
    }


def frame_path(sample_path, row):
    relative = Path(row["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid public frame path")
    path = sample_path.parent / relative
    if path.is_symlink() or file_hash(path) != row["sha256"]:
        raise ValueError("Expert public input changed")
    return path


class _DiscardTrainingMetadata:
    """An inert replacement for known training-only checkpoint containers."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


MIXFORMER_TRAINING_METADATA = frozenset(
    {
        "lib.train.admin.stats.AverageMeter",
        "lib.train.admin.stats.StatValue",
        "lib.train.admin.settings.Settings",
        "lib.train.admin.local.EnvironmentSettings",
    }
)


def tensor_checkpoint(path, *, metadata_profile=None):
    """Read a restricted checkpoint; no upstream metadata class is imported.

    The published MixFormerV2 checkpoint includes training settings/statistics.
    The opt-in profile discards exactly those reviewed metadata classes, keeping
    the original tensor dictionary. Other globals still fail closed.
    """
    import argparse
    import torch

    allowed = [argparse.Namespace]
    if metadata_profile == "mixformer2-training-v1":
        names = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        if not names <= MIXFORMER_TRAINING_METADATA | {"argparse.Namespace"}:
            raise ValueError("Unreviewed MixFormer checkpoint metadata")
        allowed += [(_DiscardTrainingMetadata, name) for name in sorted(MIXFORMER_TRAINING_METADATA)]
    elif metadata_profile is not None:
        raise ValueError("Unknown restricted checkpoint metadata profile")
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def tensor_state(path, key, *, strip_data_parallel=False, metadata_profile=None):
    """Load a complete tensor dictionary without an unrestricted pickle fallback."""
    import torch

    checkpoint = tensor_checkpoint(path, metadata_profile=metadata_profile)
    state = checkpoint[key] if key is not None else checkpoint
    if (
        not isinstance(state, dict)
        or not state
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    ):
        raise ValueError("Checkpoint does not contain a complete tensor state dictionary")
    if strip_data_parallel:
        prefixes = [k.startswith("module.") for k in state]
        if any(prefixes) and not all(prefixes):
            raise ValueError("Mixed DataParallel checkpoint identity")
        if all(prefixes):
            state = {k[len("module.") :]: v for k, v in state.items()}
    return state


def auxiliary_path(context, name):
    """Resolve a separately pinned expert component, never an unreviewed cache."""
    row = json.loads((context.root / "auxiliary-lock.json").read_text())["assets"][name]
    relative = Path(row["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Auxiliary expert path must remain inside the pinned adapter")
    path = context.root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Auxiliary expert symlinks are not permitted")
    if file_hash(path) != row["sha256"]:
        raise ValueError("Auxiliary expert identity changed")
    return path


def verify_identity(root, source, weights):
    identity = json.loads((root / "expert-identity.json").read_text())
    source_lock = json.loads((source / "source-lock.json").read_text())
    for name, row in source_lock["files"].items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or any(p.is_symlink() for p in [(source / relative), *(source / relative).parents])
            or file_hash(source / relative) != row["sha256"]
        ):
            raise ValueError("Pinned expert source changed")
    if (
        source_lock["commit"] != identity["source_commit"]
        or file_hash(weights) != identity["weights_sha256"]
        or digest(environment()) != identity["environment_sha256"]
    ):
        raise ValueError("Expert source, checkpoint or dependencies changed")
    # Package versions alone do not identify locally compiled CUDA binaries.
    # New compiled bundles additionally bind every installed binary and wheel.
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    if protocol and digest(protocol) != identity["protocol_acceptance_sha256"]:
        raise ValueError("Reviewed expert protocol changed")
    if protocol.get("environment_artifacts_sha256"):
        manifest = root / "environment-artifacts.json"
        if file_hash(manifest) != protocol["environment_artifacts_sha256"]:
            raise ValueError("Compiled expert environment manifest changed")
        for name, row in json.loads(manifest.read_text())["files"].items():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or file_hash(Path(sys.prefix) / relative) != row["sha256"]
            ):
                raise ValueError("Compiled expert environment artifact changed")
    return identity


class Context:
    def __init__(self, adapter_file, sample_path, weights, output, *, task, source_directory, causal=False):
        self.root = Path(adapter_file).resolve().parent
        self.source = self.root / source_directory
        self.sample_path, self.output = Path(sample_path), Path(output)
        self.identity = verify_identity(self.root, self.source, weights)
        self.sample = json.loads(self.sample_path.read_text())
        self.sample_sha256 = digest(self.sample)
        if self.sample["task_id"] != task or self.sample["synthetic"]:
            raise ValueError("Complete real protocol input required")
        if any(f["index"] != i for i, f in enumerate(self.sample["frames"])):
            raise ValueError("Input timeline is not contiguous")
        self.causal, self.next_frame, self.revealed = causal, 0, None
        self.output.mkdir(exist_ok=True, parents=True)
        if any(self.output.iterdir()):
            raise ValueError("Recover the existing expert execution; do not overwrite it")
        self.intent = {
            "sample_sha256": self.sample_sha256,
            "expert_identity_sha256": digest(self.identity),
            "started_epoch": time.time(),
            "gpu_forwards_attempted": 0,
            "gpu_forwards_completed": 0,
        }
        write(self.output / "forward-intent.json", self.intent)

    def rgb(self, index):
        import numpy as np
        from PIL import Image

        if self.causal and (index != self.next_frame or self.revealed is not None):
            raise ValueError("Commit the current expert prediction before revealing another frame")
        row = self.sample["frames"][index]
        with Image.open(frame_path(self.sample_path, row)) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError("Expert input geometry changed")
            rgb = np.asarray(image.convert("RGB")).copy()
        if self.causal:
            self.revealed = index
        return rgb

    def commit_frame(self, index, prediction):
        if not self.causal or self.revealed != index or self.next_frame != index:
            raise ValueError("Expert causal prefix cannot be changed or skipped")
        path = self.output / "causal-commits"
        path.mkdir(exist_ok=True)
        target = path / (str(index) + ".json")
        if target.exists():
            raise ValueError("Existing expert prefix must not be overwritten")
        write(
            target,
            {
                "frame": index,
                "sample_sha256": self.sample_sha256,
                "prediction": prediction,
                "public_frame_sha256": self.sample["frames"][index]["sha256"],
            },
        )
        self.next_frame += 1
        self.revealed = None

    def before_forward(self):
        self.intent["gpu_forwards_attempted"] += 1
        write(self.output / "forward-intent.json", self.intent)

    def after_forward(self):
        self.intent["gpu_forwards_completed"] += 1
        write(self.output / "forward-intent.json", self.intent)

    def finish(self, elapsed, settings, **extra):
        import torch

        if self.intent["gpu_forwards_attempted"] != self.intent["gpu_forwards_completed"]:
            raise ValueError("An expert forward is unresolved")
        if self.causal and self.next_frame != len(self.sample["frames"]):
            raise ValueError("Expert causal timeline is incomplete")
        receipt = {
            "schema": "avb.expert-usage.v1",
            "expert_identity_sha256": digest(self.identity),
            "sample_sha256": self.sample_sha256,
            "gpu_forwards": self.intent["gpu_forwards_completed"],
            "full_frames": len(self.sample["frames"]),
            "inference_wall_seconds": elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "settings": settings,
            "annotation_access": False,
            **extra,
        }
        write(self.output / "adapter-receipt.json", receipt)
        return receipt
