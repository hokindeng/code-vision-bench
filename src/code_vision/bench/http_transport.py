"""Bounded HTTP receipt writer, independent of its scheduling controller.

Only curl reads the deployment credential file. This process stores request
and response bytes privately, has zero retries and performs no cloud actions.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

from .common import Invalid, NeedsReview, file_hash, load_json, write_json


def transmit(root):
    root = Path(root).resolve()
    plan = load_json(root / "worker-plan.json")
    intent = load_json(root / "intent.json")
    if (
        plan.get("schema") != "avb.http-worker.v1"
        or plan["intent_sha256"] != file_hash(root / "intent.json")
        or plan["worker_sha256"] != file_hash(__file__)
        or hashlib.sha256(plan["endpoint"].encode()).hexdigest() != intent["endpoint_sha256"]
        or file_hash(root / "request-body.bin") != intent["body_sha256"]
        or intent["method"] != "POST"
        or intent["automatic_retry"] is not False
    ):
        raise Invalid("Frozen HTTP dispatch identity changed")
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise NeedsReview("Original HTTP worker is still active") from None
        if (root / "transport.json").exists():
            return  # A second invocation never starts another curl.
        if (root / "dispatch.json").exists():
            raise NeedsReview("An original HTTP dispatch already exists without a terminal receipt")
        remaining = intent["started_epoch"] + max(1, intent["timeout_seconds"]) - time.time()
        if remaining <= 0:
            raise NeedsReview("HTTP deadline elapsed before dispatch")
        args = [
            "/usr/bin/curl",
            "--disable",
            "--silent",
            "--proto",
            "=https",
            "--noproxy",
            "*",
            "--max-time",
            str(remaining),
            "--connect-timeout",
            str(min(10, remaining)),
            "--max-filesize",
            str(intent["maximum_reply_bytes"]),
            "--variable",
            "avb@" + plan["credential_handle"],
            "--expand-header",
            "Authorization: Bearer {{avb:trim}}",
            "--output",
            str(root / "body.bin"),
            "--dump-header",
            str(root / "headers.bin"),
            "--write-out",
            "%{http_code}",
            "--header",
            "X-Client-Request-Id: " + intent["client_request_id"],
            "--header",
            "Content-Type: application/json",
            "--data-binary",
            "@" + str(root / "request-body.bin"),
        ]
        if plan["ca_bundle"]:
            ca = plan["ca_bundle"]
            if Path(ca["path"]).is_symlink() or file_hash(ca["path"]) != ca["sha256"]:
                raise Invalid("Frozen deployment CA bundle changed")
            args += ["--cacert", ca["path"]]
        args.append(plan["endpoint"])
        write_json(
            root / "dispatch.json",
            {
                "client_request_id": intent["client_request_id"],
                "started_epoch": time.time(),
                "pid": os.getpid(),
                "automatic_retry": False,
            },
            immutable=True,
        )
        code, raw_status, error = None, b"", None
        try:
            result = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=remaining + 5,
                check=False,
                env={"PATH": "/usr/bin:/bin"},
            )
            code, raw_status = result.returncode, result.stdout
        except (OSError, subprocess.TimeoutExpired) as failure:
            error = type(failure).__name__
        artifacts = {}
        for name in ("body", "headers"):
            path = root / (name + ".bin")
            if path.exists():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                artifacts[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        status = int(raw_status) if len(raw_status) == 3 and raw_status.isdigit() else None
        provider_id = None
        headers = root / "headers.bin"
        if headers.exists() and headers.stat().st_size <= 1_000_000:
            for line in headers.read_text(errors="replace").splitlines():
                key, separator, value = line.partition(":")
                if separator and key.lower() in {"x-request-id", "request-id"}:
                    if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,240}", value.strip()):
                        provider_id = value.strip()
        complete = (
            code == 0
            and status is not None
            and "body" in artifacts
            and artifacts["body"]["bytes"] <= intent["maximum_reply_bytes"]
        )
        write_json(
            root / "transport.json",
            {
                "schema": "avb.http-transport.v1",
                "started_epoch": intent["started_epoch"],
                "ended_epoch": time.time(),
                "curl_exit_code": code,
                "exception_type": error,
                "http_status": status,
                "provider_request_id": provider_id,
                "client_request_id": intent["client_request_id"],
                "complete": complete,
                "artifacts": artifacts,
                "automatic_retry": False,
                "transport": "bounded-independent-process-v1",
            },
            immutable=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    try:
        transmit(args.root)
        return 0
    except (Invalid, NeedsReview, OSError):
        return 3  # No private endpoint, credential handle or response in logs.


if __name__ == "__main__":
    raise SystemExit(main())
