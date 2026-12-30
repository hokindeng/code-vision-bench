"""Lossless private causal state: immutable compressed chunks and frame manifests.

Snapshots keep every file byte and empty directory. Only the current workspace
is mounted in the generated program; this store is never mounted or disclosed.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import stat
import zlib

from .common import Invalid, atomic_write, digest, file_hash, inside, load_json, relative_path, write_json

CHUNK_BYTES = 65536
SCHEMA = "avb.causal-workspace.v1"


class WorkspaceStore:
    def __init__(self, root):
        self.root = Path(root)
        if any(p.is_symlink() for p in [self.root, *self.root.parents]):
            raise Invalid("Unsafe causal state store")
        self._chunks = {}
        self._files = set()

    def _path(self, key):
        if not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise Invalid("Invalid causal state chunk identity")
        return inside(self.root, key[:2] + "/" + key + ".z", must_exist=False)

    @staticmethod
    def _fingerprint(path):
        value = path.stat()
        if not stat.S_ISREG(value.st_mode) or value.st_nlink != 1:
            raise Invalid("Causal state object is not a regular file")
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)

    def _read(self, key):
        path = self._path(key)
        if path.stat().st_size > CHUNK_BYTES + 256:
            raise Invalid("Compressed causal state chunk exceeds its bound")
        packed = path.read_bytes()
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(packed, CHUNK_BYTES + 1)
        except zlib.error as error:
            raise Invalid("Corrupt causal state chunk") from error
        if (
            not decoder.eof
            or decoder.unused_data
            or decoder.unconsumed_tail
            or not 0 < len(raw) <= CHUNK_BYTES
            or hashlib.sha256(raw).hexdigest() != key
        ):
            raise Invalid("Causal state chunk changed")
        self._chunks[key] = (self._fingerprint(path), len(raw))
        return raw

    def _size(self, key):
        path = self._path(key)
        fingerprint = self._fingerprint(path)
        cached = self._chunks.get(key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        return len(self._read(key))

    @staticmethod
    def _file_key(row):
        return (row["sha256"], row["bytes"], tuple(row["chunks"]))

    def capture(self, work, destination):
        work = Path(work)
        if any(p.is_symlink() for p in [work, *work.parents]):
            raise Invalid("Unsafe private workspace capture root")
        files, directories, new_bytes = {}, [], 0
        for path in sorted(work.rglob("*")):
            name = path.relative_to(work).as_posix()
            inside(work, name, must_exist=False)
            metadata = path.lstat()
            mode = metadata.st_mode
            if stat.S_ISDIR(mode):
                directories.append(name)
                continue
            if not stat.S_ISREG(mode):
                raise Invalid("Only regular private workspace files may be captured")
            inside(work, name)
            hasher = hashlib.sha256()
            chunks, length = [], 0
            with path.open("rb") as stream:
                while raw := stream.read(CHUNK_BYTES):
                    hasher.update(raw)
                    length += len(raw)
                    key = hashlib.sha256(raw).hexdigest()
                    target = self._path(key)
                    if not target.exists():
                        packed = zlib.compress(raw, level=1)
                        atomic_write(target, packed, immutable=True)
                        new_bytes += len(packed)
                        self._chunks[key] = (self._fingerprint(target), len(raw))
                    elif self._size(key) != len(raw):
                        raise Invalid("Existing causal state chunk changed")
                    chunks.append(key)
            row = {
                "sha256": hasher.hexdigest(),
                "bytes": length,
                "chunks": chunks,
                "mode": stat.S_IMODE(mode),
                "mtime_ns": metadata.st_mtime_ns,
            }
            files[name] = row
            self._files.add(self._file_key(row))
        logical = {name: {k: row[k] for k in ("sha256", "bytes")} for name, row in files.items()}
        value = {"schema": SCHEMA, "directories": directories, "files": files, "workspace_sha256": digest(logical)}
        write_json(destination, value)
        return {
            "workspace_sha256": value["workspace_sha256"],
            "snapshot_sha256": file_hash(destination),
            "new_object_bytes": new_bytes,
        }

    def _manifest(self, path, expected_sha256):
        if file_hash(path) != expected_sha256:
            raise Invalid("Causal workspace snapshot changed")
        value = load_json(path)
        if (
            set(value) != {"schema", "directories", "files", "workspace_sha256"}
            or value["schema"] != SCHEMA
            or not isinstance(value["files"], dict)
            or not isinstance(value["directories"], list)
        ):
            raise Invalid("Invalid causal workspace snapshot")
        directories = value["directories"]
        if not all(isinstance(name, str) for name in directories) or len(set(directories)) != len(directories):
            raise Invalid("Duplicate causal workspace directory")
        for name in [*directories, *value["files"]]:
            relative_path(name)
            if any(parent.as_posix() in value["files"] for parent in Path(name).parents if str(parent) != "."):
                raise Invalid("Causal workspace file shadows a directory")
        if set(directories) & set(value["files"]):
            raise Invalid("Causal workspace path has conflicting types")
        logical = {}
        for name, row in value["files"].items():
            if (
                not isinstance(row, dict)
                or set(row) != {"sha256", "bytes", "chunks", "mode", "mtime_ns"}
                or type(row["bytes"]) is not int
                or row["bytes"] < 0
                or type(row["mode"]) is not int
                or not 0 <= row["mode"] <= 0o7777
                or type(row["mtime_ns"]) is not int
                or not isinstance(row["chunks"], list)
                or not isinstance(row["sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
                or len(row["chunks"]) != (row["bytes"] + CHUNK_BYTES - 1) // CHUNK_BYTES
            ):
                raise Invalid("Invalid causal workspace file record")
            for key in row["chunks"]:
                self._path(key)
            logical[name] = {k: row[k] for k in ("sha256", "bytes")}
        if digest(logical) != value["workspace_sha256"]:
            raise Invalid("Causal workspace logical identity changed")
        return value

    def verify(self, path, expected_sha256):
        value = self._manifest(path, expected_sha256)
        for row in value["files"].values():
            sizes = [self._size(key) for key in row["chunks"]]
            if sum(sizes) != row["bytes"] or any(size != CHUNK_BYTES for size in sizes[:-1]):
                raise Invalid("Causal workspace file length changed")
            identity = self._file_key(row)
            if identity not in self._files:
                hasher = hashlib.sha256()
                for key in row["chunks"]:
                    hasher.update(self._read(key))
                if hasher.hexdigest() != row["sha256"]:
                    raise Invalid("Causal workspace file bytes changed")
                self._files.add(identity)
        return value

    def restore(self, path, expected_sha256, destination):
        value = self.verify(path, expected_sha256)
        destination = Path(destination)
        if any(p.is_symlink() for p in [destination, *destination.parents]):
            raise Invalid("Unsafe causal workspace restore target")
        if destination.exists() and any(destination.iterdir()):
            raise Invalid("Causal state restoration needs an empty private directory")
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in value["directories"]:
            inside(destination, name, must_exist=False).mkdir(mode=0o700, parents=True, exist_ok=True)
        for name, row in value["files"].items():
            target = inside(destination, name, must_exist=False)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            hasher = hashlib.sha256()
            with target.open("xb") as stream:
                for key in row["chunks"]:
                    raw = self._read(key)
                    stream.write(raw)
                    hasher.update(raw)
            if hasher.hexdigest() != row["sha256"]:
                raise Invalid("Restored causal workspace differs from the original")
            os.chmod(target, row["mode"])
            os.utime(target, ns=(row["mtime_ns"], row["mtime_ns"]))
        return value
