"""Credential-handle HTTP with durable partial replies and no automatic retry."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time
import subprocess
import sys

from .common import Invalid, NeedsReview, atomic_write, file_hash, load_json, write_json


def completed_reply(root, *, request_id, body_sha256, maximum_bytes):
    """Recover only a fully recorded original response, without network I/O."""
    root = Path(root)
    if not (root / "transport.json").exists():
        return None
    intent = load_json(root / "intent.json")
    receipt = load_json(root / "transport.json")
    if (
        intent["client_request_id"] != request_id
        or receipt["client_request_id"] != request_id
        or intent["body_sha256"] != body_sha256
        or intent["maximum_reply_bytes"] != maximum_bytes
    ):
        raise Invalid("Recovered HTTP intent differs from the original request")
    for name, row in receipt["artifacts"].items():
        if name not in {"body", "headers"}:
            raise Invalid("Unknown HTTP receipt artifact")
        path = root / (name + ".bin")
        if path.is_symlink() or path.stat().st_size != row["bytes"] or file_hash(path) != row["sha256"]:
            raise Invalid("Recovered HTTP response bytes changed")
    if not receipt["complete"]:
        return None
    if (
        receipt["curl_exit_code"] != 0
        or not isinstance(receipt["http_status"], int)
        or "body" not in receipt["artifacts"]
        or receipt["artifacts"]["body"]["bytes"] > maximum_bytes
    ):
        raise Invalid("Invalid complete HTTP receipt")
    return receipt, (root / "body.bin").read_bytes()


async def file_request(endpoint, handle, *, body, timeout, maximum_bytes, request_id, receipt_directory):
    """Persist a paid request before starting a bounded independent transport.

    A controller cancellation/SIGKILL cannot discard a still-arriving reply.
    The transport has its own deadline and writes the original receipt. It is
    never restarted automatically and does not claim provider idempotency.
    Free balance reads keep the simpler inline lifetime.
    """
    if body is None or receipt_directory is None:
        return await _inline_request(
            endpoint,
            handle,
            body=body,
            timeout=timeout,
            maximum_bytes=maximum_bytes,
            request_id=request_id,
            receipt_directory=receipt_directory,
        )
    if not isinstance(body, bytes) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", request_id or ""):
        raise Invalid("Paid HTTP requests require bytes and a stable client identity")
    root = Path(receipt_directory).absolute()
    if any(p.is_symlink() for p in [root, *root.parents]):
        raise Invalid("HTTP receipt path must not follow symlinks")
    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        root.mkdir(mode=0o700)
    except FileExistsError:
        raise NeedsReview("Original HTTP intent exists; reconcile it instead of dispatching again") from None
    started = time.time()
    intent = {
        "schema": "avb.http-intent.v1",
        "started_epoch": started,
        "client_request_id": request_id,
        "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "body_bytes": len(body),
        "timeout_seconds": timeout,
        "maximum_reply_bytes": maximum_bytes,
        "method": "POST",
        "automatic_retry": False,
        "transport": "bounded-independent-process-v1",
    }
    write_json(root / "intent.json", intent, immutable=True)
    atomic_write(root / "request-body.bin", body, immutable=True)
    # A deployment may use a private CA. Bind its exact bytes instead of
    # inheriting arbitrary curl options, proxy settings or credential envs.
    ca = os.environ.get("CURL_CA_BUNDLE")
    if ca and (not Path(ca).is_absolute() or Path(ca).is_symlink() or not Path(ca).is_file()):
        raise Invalid("Deployment TLS CA bundle is unavailable")
    write_json(
        root / "worker-plan.json",
        {
            "schema": "avb.http-worker.v1",
            "endpoint": endpoint,
            "credential_handle": handle,
            "ca_bundle": {"path": ca, "sha256": file_hash(ca)} if ca else None,
            "intent_sha256": file_hash(root / "intent.json"),
            "worker_sha256": file_hash(Path(__file__).with_name("http_transport.py")),
        },
        immutable=True,
    )
    child = subprocess.Popen(
        [sys.executable, "-m", "code_vision.bench.http_transport", "--root", str(root)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    # Popen is intentionally not a context manager: cancelling this coroutine
    # leaves the independently bounded original transport alive to save its reply.
    while time.time() < started + max(1, timeout) + 15:
        if (root / "transport.json").exists():
            recovered = completed_reply(
                root, request_id=request_id, body_sha256=intent["body_sha256"], maximum_bytes=maximum_bytes
            )
            child.poll()
            if recovered is None:
                raise NeedsReview("HTTP outcome unresolved; original partial reply and correlation receipt retained")
            receipt, reply = recovered
            return receipt["http_status"], receipt["provider_request_id"], reply
        if child.poll() is not None:
            raise NeedsReview("Original HTTP worker exited without a complete receipt; do not redispatch")
        await asyncio.sleep(0.05)
    raise NeedsReview("Original HTTP transport is pending; collect its receipt without redispatch")


async def _inline_request(endpoint, handle, *, body, timeout, maximum_bytes, request_id, receipt_directory):
    temporary = None
    if receipt_directory is None:
        temporary = tempfile.TemporaryDirectory(prefix="avb-usage-http-")
        root = Path(temporary.name)
    else:
        root = Path(receipt_directory)
        root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if any(p.is_symlink() for p in [root, *root.parents]):
            raise Invalid("HTTP receipt path must not follow symlinks")
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            raise NeedsReview("Original HTTP intent exists; reconcile it instead of dispatching again") from None
    if request_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", request_id):
        raise Invalid("Invalid client request identity")
    started = time.time()
    write_json(
        root / "intent.json",
        {
            "schema": "avb.http-intent.v1",
            "started_epoch": started,
            "client_request_id": request_id,
            "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
            "body_sha256": hashlib.sha256(body or b"").hexdigest(),
            "body_bytes": len(body or b""),
            "timeout_seconds": timeout,
            "maximum_reply_bytes": maximum_bytes,
            "method": "GET" if body is None else "POST",
            "automatic_retry": False,
        },
        immutable=True,
    )
    response_path, headers_path = root / "body.bin", root / "headers.bin"
    args = [
        "/usr/bin/curl",
        "--disable",
        "--silent",
        "--proto",
        "=https",
        "--noproxy",
        "*",
        "--max-time",
        str(max(1, timeout)),
        "--connect-timeout",
        "10",
        "--max-filesize",
        str(maximum_bytes),
        "--variable",
        "avb@" + handle,
        "--expand-header",
        "Authorization: Bearer {{avb:trim}}",
        "--output",
        str(response_path),
        "--dump-header",
        str(headers_path),
        "--write-out",
        "%{http_code}",
    ]
    if request_id:
        args += ["--header", "X-Client-Request-Id: " + request_id]
    if body is not None:
        args += ["--header", "Content-Type: application/json", "--data-binary", "@-"]
    args.append(endpoint)
    try:
        child = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        status_raw = b""
        cancelled = None
        try:
            status_raw, _ = await asyncio.wait_for(child.communicate(body), timeout=max(1, timeout) + 5)
        except BaseException as error:
            cancelled = error
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()
        artifacts = {}
        for name, path in [("body", response_path), ("headers", headers_path)]:
            if path.exists():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                artifacts[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        status = int(status_raw) if len(status_raw) == 3 and status_raw.isdigit() else None
        provider_id = None
        # Raw headers remain private. Only the correlation ID is reportable.
        if headers_path.exists() and headers_path.stat().st_size <= 1_000_000:
            for line in headers_path.read_text(errors="replace").splitlines():
                name, separator, value = line.partition(":")
                if separator and name.lower() in {"x-request-id", "request-id"}:
                    candidate = value.strip()
                    if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,240}", candidate):
                        provider_id = candidate
        complete = (
            cancelled is None
            and child.returncode == 0
            and status is not None
            and response_path.exists()
            and response_path.stat().st_size <= maximum_bytes
        )
        write_json(
            root / "transport.json",
            {
                "schema": "avb.http-transport.v1",
                "started_epoch": started,
                "ended_epoch": time.time(),
                "curl_exit_code": child.returncode,
                "exception_type": type(cancelled).__name__ if cancelled else None,
                "http_status": status,
                "provider_request_id": provider_id,
                "client_request_id": request_id,
                "complete": complete,
                "artifacts": artifacts,
                "automatic_retry": False,
            },
            immutable=True,
        )
        if cancelled:
            raise cancelled
        if not complete:
            raise NeedsReview("HTTP outcome unresolved; original partial reply and correlation receipt retained")
        return status, provider_id, response_path.read_bytes()
    finally:
        if temporary is not None:
            temporary.cleanup()
