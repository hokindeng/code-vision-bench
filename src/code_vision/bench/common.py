"""Small, credential-free primitives shared by the controller and workers."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


class Invalid(ValueError):
    pass


class NeedsReview(RuntimeError):
    pass


class LimitReached(RuntimeError):
    pass


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path, max_bytes=16_000_000):
    p = Path(path)
    if not p.is_file() or p.stat().st_size > max_bytes:
        raise Invalid("Missing or oversized JSON document")
    def no_constant(value):
        raise Invalid("Non-finite JSON number")
    def no_duplicates(items):
        result = {}
        for key, value in items:
            if key in result:
                raise Invalid("Duplicate JSON key")
            result[key] = value
        return result
    try:
        return json.loads(p.read_text(), parse_constant=no_constant, object_pairs_hook=no_duplicates)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise Invalid("Invalid JSON document") from error


ARTIFACT_JSON_MAX_BYTES = 128_000_000


def load_artifact_json(path):
    """Read bounded file inventories from complete long-video executions.

    Ordinary configuration/provider documents retain their smaller limit.
    Duplicate keys, non-finite values and invalid encodings remain errors.
    """
    return load_json(path, max_bytes=ARTIFACT_JSON_MAX_BYTES)


def atomic_write(path, content, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = content if isinstance(content, bytes) else content.encode()
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise Invalid("Immutable artifact changed")
        return
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if immutable:
            # link is atomic and cannot replace an already committed artifact.
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise Invalid("Concurrent immutable artifact differs")
            os.unlink(temporary)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, obj, *, immutable=False):
    atomic_write(path, canonical(obj) + "\n", immutable=immutable)


def relative_path(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise Invalid("Expected a relative POSIX artifact path")
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in {"", ".", ".."} for x in name.split("/")):
        raise Invalid("Artifact path escapes its directory")
    return p


def inside(root, name, *, must_exist=True):
    root = Path(root).resolve()
    parts = relative_path(name).parts
    p = root
    for part in parts:
        p = p / part
        if p.is_symlink():
            raise Invalid("Symlink artifacts are not permitted")
    if root not in p.resolve().parents:
        raise Invalid("Artifact path escapes its directory")
    if must_exist:
        st = p.stat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise Invalid("Only regular, unlinked artifact files are accepted")
    return p


def identifier(value, label="identifier"):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", value):
        raise Invalid("Invalid " + label)
    return value


def integer(value, label, minimum=0, maximum=2**63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise Invalid("Invalid integer: " + label)
    return value


def finite(value, label):
    try:
        valid = type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        got = "nothing" if value is None else value if type(value) is float else type(value).__name__
        raise Invalid(f"Expected a finite number for {label}, got {got}")
    return value


def source_files():
    # Pin the reused isolation kernel as well as this package, not the dirty repo.
    from code_vision.sandbox import executor_linux, executor, store, contracts
    files = {"avb/" + p.name: p for p in Path(__file__).parent.glob("*.py")}
    files.update({"kernel/" + Path(m.__file__).name: Path(m.__file__)
                  for m in (executor_linux, executor, store, contracts)})
    return files


def source_revision():
    return digest({name: file_hash(path) for name, path in source_files().items()})


def environment_identity():
    import importlib.metadata
    import platform
    import sys
    versions = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in importlib.metadata.distributions()
                if d.metadata.get("Name")}
    return {"python": platform.python_version(), "platform": sys.platform,
            "machine": platform.machine(), "python_sha256": file_hash(sys.executable),
            "packages": dict(sorted(versions.items()))}


def tree_manifest(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise Invalid("Symlink in artifact tree")
        if not stat.S_ISDIR(path.lstat().st_mode) and not stat.S_ISREG(path.lstat().st_mode):
            raise Invalid("Special file in artifact tree")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            inside(root, name)
            result[name] = {"sha256": file_hash(path), "bytes": path.stat().st_size}
    return result
