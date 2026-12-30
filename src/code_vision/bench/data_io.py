"""Bounded, local-only dataset conversion primitives. Never read model secrets."""

from __future__ import annotations

import io
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image

from .common import Invalid, atomic_write, file_hash, finite, inside, integer, relative_path


class Source:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.directories = {}

    def path(self, name):
        path = inside(self.root, name)
        current = file_hash(path)
        if name in self.files and self.files[name] != current:
            raise Invalid("Dataset changed during preparation")
        self.files[name] = current
        return path

    def verify(self):
        for name, expected in self.files.items():
            if file_hash(inside(self.root, name)) != expected:
                raise Invalid("Dataset changed during preparation")
        for name, record in list(self.directories.items()):
            if self.directory(name, set(record["suffixes"])) != record["files"]:
                raise Invalid("Dataset file inventory changed during preparation")

    def directory(self, name, suffixes):
        parts = relative_path(name).parts
        path = self.root
        for part in parts:
            path /= part
            if path.is_symlink():
                raise Invalid("Dataset directory may not be a symlink")
        if not path.is_dir():
            raise Invalid("Missing dataset directory")
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in suffixes)
        if not paths or any(not p.is_file() or p.is_symlink() for p in paths):
            raise Invalid("Empty or invalid dataset file inventory")
        result = [p.relative_to(self.root).as_posix() for p in paths]
        record = {"suffixes": sorted(suffixes), "files": result}
        if name in self.directories and self.directories[name] != record:
            raise Invalid("Source directory inventory changed")
        self.directories[name] = record
        return result

    def text(self, name):
        path = self.path(name)
        if path.stat().st_size > 64_000_000:
            raise Invalid("Oversized text annotation")
        return path.read_text()

    def array(self, name, *, kinds, shape=None):
        path = self.path(name)
        if path.suffix != ".npy" or path.stat().st_size > 2_000_000_000:
            raise Invalid("Only bounded non-pickled NPY input is accepted")
        try:
            result = np.load(path, mmap_mode="r", allow_pickle=False)
        except (ValueError, OSError) as error:
            raise Invalid("Invalid numeric source array") from error
        if (
            result.dtype.kind not in kinds
            or result.dtype.hasobject
            or (shape is not None and result.shape != tuple(shape))
        ):
            raise Invalid("Dataset array shape or type differs")
        return result


class Writer:
    def __init__(self, root, maximum_bytes, reserve_bytes):
        self.root = Path(root).resolve()
        self.maximum = integer(maximum_bytes, "dataset output byte limit", 1)
        self.reserve = integer(reserve_bytes, "free disk reserve")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.used = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def bytes(self, name, content):
        path = inside(self.root, name, must_exist=False)
        if path.exists():
            if path.read_bytes() != content:
                raise Invalid("Prepared artifact changed; do not overwrite or mix dataset identities")
            return path
        if self.used + len(content) > self.maximum or shutil.disk_usage(self.root).free - len(content) < self.reserve:
            raise Invalid("Dataset disk limit reached; no frames are silently skipped")
        atomic_write(path, content, immutable=True)
        self.used += len(content)
        return path

    def array(self, name, array):
        if array.dtype.hasobject:
            raise Invalid("Object arrays are forbidden")
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        return self.bytes(name, buffer.getvalue())


def numeric_rows(source, name, columns=None):
    rows = []
    for line in source.text(name).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            values = [float(x) for x in line.replace(",", " ").split()]
        except ValueError as error:
            raise Invalid("Non-numeric source annotation") from error
        if not values or not np.isfinite(values).all() or (columns is not None and len(values) != columns):
            raise Invalid("Invalid numeric annotation width/value")
        rows.append(values)
    try:
        result = np.asarray(rows, dtype=np.float64)
    except ValueError as error:
        raise Invalid("Annotation rows have inconsistent columns") from error
    if result.ndim != 2 or not len(result):
        raise Invalid("Empty source annotation")
    return result


def timestamp_files(source, name):
    rows = []
    for line in source.text(name).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise Invalid("Timestamp list needs time and relative file")
        try:
            t = float(parts[0])
        except ValueError as error:
            raise Invalid("Invalid source timestamp") from error
        finite(t, "source timestamp")
        relative_path(parts[1])
        rows.append((t, parts[1]))
    if not rows or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])) or len({r[1] for r in rows}) != len(rows):
        raise Invalid("Timestamp/file list must be unique and strictly ordered")
    return rows


def associate_times(first, second, max_delta):
    """TUM's global nearest, one-to-one greedy association; strict threshold."""
    finite(max_delta, "association time tolerance")
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (
        not 0 < max_delta <= 1
        or a.ndim != 1
        or b.ndim != 1
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(np.diff(a) <= 0)
        or np.any(np.diff(b) <= 0)
    ):
        raise Invalid("Ordered timestamps and explicit association tolerance required")
    candidates = []
    for i, timestamp in enumerate(a):
        low, high = np.searchsorted(b, [timestamp - max_delta, timestamp + max_delta])
        for j in range(int(low), int(high)):
            difference = abs(timestamp - b[j])
            if difference < max_delta:
                candidates.append((difference, i, j))
    used_a, used_b, result = set(), set(), {}
    for _, i, j in sorted(candidates):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            result[i] = j
    return result


def read_flo(source, name, shape):
    path = source.path(name)
    height, width = shape
    if path.stat().st_size != 12 + height * width * 8:
        raise Invalid("Sintel flow size differs from the full frame")
    with path.open("rb") as handle:
        magic, w, h = struct.unpack("<4sii", handle.read(12))
        if magic != b"PIEH" or (h, w) != (height, width):
            raise Invalid("Invalid Sintel FLO header or geometry")
        flow = np.frombuffer(handle.read(), dtype="<f4").reshape(height, width, 2)
    if not np.isfinite(flow).all():
        raise Invalid("Non-finite annotated optical flow")
    return flow


def _sequence_numbers(names):
    matches = [re.search(r"(\d+)$", Path(name).stem) for name in names]
    if not all(matches):
        raise Invalid("Frame directory requires numbered filenames")
    numbers = [int(m.group(1)) for m in matches]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise Invalid("Frame inventory has a gap or an ambiguous order")


def prepare_rgb(source, writer, prefix, spec):
    """Preserve all source frames; no resize, skip, sampling or silent truncation."""
    expected = integer(spec["expected_frames"], "expected full frame count", 2, 1_000_000)
    kind = spec["kind"]
    duration, labels = None, []
    if kind == "directory":
        names = source.directory(spec["directory"], {".png", ".jpg", ".jpeg"})
        _sequence_numbers(names)
        fps = finite(spec["fps"], "source FPS")
        if fps <= 0:
            raise Invalid("Positive source FPS required")
        times = np.arange(len(names), dtype=float) / fps
        duration = len(names) / fps
        labels = [Path(n).stem for n in names]
        iterator = ((source.path(name).read_bytes(), Path(name).suffix.lower()) for name in names)
    elif kind == "timestamp_list":
        rows = timestamp_files(source, spec["list"])
        times, names = [r[0] for r in rows], [r[1] for r in rows]
        labels = [Path(n).stem for n in names]
        iterator = ((source.path(name).read_bytes(), Path(name).suffix.lower()) for name in names)
    elif kind == "npy":
        array = source.array(spec["file"], kinds="u")
        if array.dtype != np.uint8 or array.ndim != 4 or array.shape[-1] != 3:
            raise Invalid("RGB source array must be uint8 [T,H,W,3]")
        fps = finite(spec["fps"], "source FPS")
        if fps <= 0:
            raise Invalid("Positive source FPS required")
        times = np.arange(len(array), dtype=float) / fps
        duration = len(array) / fps
        iterator = ((frame, ".png") for frame in array)
    elif kind == "video":
        import cv2

        path = source.path(spec["file"])
        probe = shutil.which("ffprobe")
        if not probe:
            raise Invalid("Video import requires ffprobe for complete frame timestamps")
        # No shell, network input or credentials; the explicit source is local.
        import json

        process = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time:stream=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            timeout=300,
            check=False,
        )
        if process.returncode or len(process.stdout) > 128_000_000:
            raise Invalid("Cannot read a bounded complete video timeline")
        info = json.loads(process.stdout)
        try:
            times = np.asarray([float(r["best_effort_timestamp_time"]) for r in info["frames"]])
            duration = float(info["streams"][0]["duration"])
            times -= times[0]
        except (KeyError, ValueError, IndexError) as error:
            raise Invalid("Video is missing complete timestamps or stream duration") from error
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise Invalid("Video decoder could not open the source")

        def decode():
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ".png"
            finally:
                capture.release()

        iterator = decode()
    else:
        raise Invalid("Unsupported explicit RGB source kind")
    if len(times) != expected or not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
        if kind == "video":
            capture.release()
        raise Invalid("Source timeline differs from the complete planned frame inventory")
    frames = []
    for index, (value, suffix) in enumerate(iterator):
        if index >= expected:
            raise Invalid("Decoder returned extra frames; review the source timeline")
        if isinstance(value, np.ndarray):
            im = Image.fromarray(value)
            buffer = io.BytesIO()
            im.save(buffer, format="PNG")
            content = buffer.getvalue()
        else:
            content = value
            im = Image.open(io.BytesIO(content))
        with im:
            width, height = im.size
            if width * height > 100_000_000 or im.mode not in {"RGB", "RGBA", "L"}:
                raise Invalid("Unexpected source RGB geometry or color encoding")
            # Re-encode unusual modes, keeping RGB conversion explicit and deterministic.
            if im.mode != "RGB":
                buffer = io.BytesIO()
                im.convert("RGB").save(buffer, format="PNG")
                content, suffix = buffer.getvalue(), ".png"
            im.load()
        name = f"frames/{index:06d}{suffix}"
        path = writer.bytes(prefix + "/" + name, content)
        frames.append(
            {
                "index": index,
                "path": name,
                "sha256": file_hash(path),
                "timestamp_s": float(times[index]),
                "width": width,
                "height": height,
            }
        )
    if len(frames) != expected:
        raise Invalid("Decoder stopped before the complete source timeline ended")
    return frames, labels, duration
