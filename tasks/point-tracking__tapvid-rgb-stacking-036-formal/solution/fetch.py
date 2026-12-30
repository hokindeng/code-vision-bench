#!/usr/bin/env python3
"""Download one archive, check its sha256 and unpack it. Python standard library only.

    python fetch.py URL SHA256 DEST
"""
import hashlib
import os
import pathlib
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

TRIES = 5


def download(url, path):
    """Stream to disk and return the sha256. A short read is an error, so it is tried again."""
    request = urllib.request.Request(url, headers={"User-Agent": "code-vision-bench"})
    digest, size = hashlib.sha256(), 0
    with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
            size += len(chunk)
        expected = response.headers.get("Content-Length")
    if expected is not None and int(expected) != size:
        raise OSError(f"received {size} of {expected} bytes")
    return digest.hexdigest()


def fetch(url, sha256, dest):
    """Raises ValueError when the content is not the pinned one. That is never retried."""
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, archive = tempfile.mkstemp(prefix=".fetch-", dir=dest.parent)
    os.close(handle)
    try:
        for attempt in range(1, TRIES + 1):
            try:
                actual = download(url, archive)
                break
            except (OSError, urllib.error.URLError) as error:
                if attempt == TRIES:
                    raise
                print(f"{url}: {error}. Try {attempt} of {TRIES} failed", file=sys.stderr, flush=True)
                time.sleep(2 ** attempt)
        if actual != sha256:
            raise ValueError(f"wrong content at {url}\n  expected sha256 {sha256}\n  received sha256 {actual}")
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                tar.extract(member, dest, filter="data")
                parts = pathlib.PurePosixPath(member.name).parts
                for depth in range(1, len(parts) + 1):
                    path = dest.joinpath(*parts[:depth])
                    path.chmod(0o755 if path.is_dir() else 0o644)
        dest.chmod(0o755)
    finally:
        os.unlink(archive)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    try:
        fetch(*sys.argv[1:])
    except (OSError, ValueError, tarfile.TarError) as problem:
        sys.exit(f"fetch failed: {problem}")
