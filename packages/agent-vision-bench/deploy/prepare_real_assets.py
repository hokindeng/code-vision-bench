"""Finite public-asset preparation in a dedicated workspace; no model execution.

The plan pins original HTTPS URLs, sizes and available upstream checksums.
Downloads retain partial files and receipts. A completed asset is never fetched
again; interrupted transfers may resume only with a frozen ETag or checksum.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate(plan):
    if plan.get("schema") != "avb.public-assets.v1":
        raise ValueError("Explicit finite asset plan required")
    if not 0 < plan["deadline_epoch"] < float("inf"):
        raise ValueError("Finite deadline required")
    for key in ("maximum_bytes", "reserve_free_bytes", "maximum_attempts_per_asset"):
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError("Positive explicit limits required")
    if plan["maximum_attempts_per_asset"] > 3:
        raise ValueError("At most three public-download attempts")
    names = set()
    for asset in plan["assets"]:
        name = asset["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,150}", name) or name.startswith(".") or name in names:
            raise ValueError("Unique bounded asset basename required")
        names.add(name)
        u = urlsplit(asset["url"])
        drive_query = parse_qs(u.query, strict_parsing=True) if u.query else {}
        public_drive = (u.hostname == "drive.usercontent.google.com" and u.path == "/download"
                        and set(drive_query) == {"id", "export", "confirm"}
                        and drive_query["export"] == ["download"] and drive_query["confirm"] == ["t"]
                        and len(drive_query["id"]) == 1
                        and re.fullmatch(r"[A-Za-z0-9_-]{10,100}", drive_query["id"][0]))
        if u.scheme != "https" or not u.hostname or u.username or u.password or (u.query and not public_drive) or u.fragment:
            raise ValueError("Public HTTPS URL without embedded authentication required")
        if type(asset["bytes"]) is not int or asset["bytes"] <= 0:
            raise ValueError("Exact upstream size required")
        for algorithm, length in (("sha256", 64), ("md5", 32)):
            if asset.get(algorithm) and not re.fullmatch(r"[0-9a-f]{" + str(length) + "}", asset[algorithm]):
                raise ValueError("Invalid upstream checksum")
        if not (asset.get("sha256") or asset.get("md5") or asset.get("etag")):
            evidence = asset.get("first_download_evidence_sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", evidence) or plan["maximum_attempts_per_asset"] != 1:
                raise ValueError("Upstream identity or explicit single-download provenance required")
    if sum(x["bytes"] for x in plan["assets"]) > plan["maximum_bytes"]:
        raise ValueError("Asset plan exceeds total byte allowance")


def verify(path, asset, expected_sha=None):
    if path.is_symlink() or path.stat().st_size != asset["bytes"]:
        raise ValueError("Asset type or full byte count differs")
    actual = checksum(path)
    if (asset.get("sha256") and actual != asset["sha256"]) or (expected_sha and actual != expected_sha):
        raise ValueError("Asset SHA256 differs")
    if asset.get("md5") and checksum(path, "md5") != asset["md5"]:
        raise ValueError("Asset upstream MD5 differs")
    return actual


def fetch(asset, root, state, plan):
    name = asset["name"]
    target, partial = root / name, root / (name + ".partial")
    row = state["assets"].setdefault(name, {"attempts": [], "state": "pending"})
    if row["state"] == "completed":
        verify(target, asset, row["sha256"])
        return
    if target.exists():
        # Rename-to-target crash gap: only a fully authenticated identity can
        # complete this receipt; ETag-only artifacts need the saved hash.
        if not (asset.get("sha256") or asset.get("md5") or row.get("download_sha256")):
            raise ValueError("Existing asset has no recoverable content identity")
        row.update(state="completed", sha256=verify(target, asset, row.get("download_sha256")))
        return
    while len(row["attempts"]) < plan["maximum_attempts_per_asset"]:
        if time.time() >= plan["deadline_epoch"]:
            row["state"] = "deadline"; return
        offset = partial.stat().st_size if partial.exists() else 0
        if partial.is_symlink() or offset > asset["bytes"]:
            raise ValueError("Invalid partial asset")
        if offset and not (asset.get("sha256") or asset.get("md5") or asset.get("etag")):
            row["state"] = "unverifiable_partial_no_resume"
            return
        if shutil.disk_usage(root).free < plan["reserve_free_bytes"] + asset["bytes"] - offset:
            row["state"] = "disk_limit"; return
        attempt = {"started_epoch": time.time(), "offset": offset, "state": "started"}
        row["attempts"].append(attempt)
        save(root / "preparation-state.json", state)
        try:
            if offset == asset["bytes"]:
                actual = verify(partial, asset, row.get("download_sha256"))
            else:
                headers = {"Accept-Encoding": "identity", "User-Agent": "AgentVideoBench-public-preparation/1"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                    if asset.get("etag"):
                        headers["If-Range"] = asset["etag"]
                request = urllib.request.Request(asset["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=30) as response:
                    if urlsplit(response.url).scheme != "https":
                        raise ValueError("Insecure download redirect rejected")
                    if offset and (response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{asset['bytes'] - 1}/{asset['bytes']}"):
                        raise ValueError("Server did not confirm the exact resumed range")
                    if not offset and response.status != 200:
                        raise ValueError("Unexpected initial download status")
                    if asset.get("first_download_evidence_sha256") and "text/html" in response.headers.get("Content-Type", ""):
                        raise ValueError("Download returned a web page instead of the declared asset")
                    if asset.get("etag") and response.headers.get("ETag") != asset["etag"]:
                        raise ValueError("Upstream ETag changed")
                    with partial.open("ab" if offset else "xb") as stream:
                        size = offset
                        while block := response.read(4 * 1024 * 1024):
                            if time.time() >= plan["deadline_epoch"]:
                                raise TimeoutError("Preparation deadline reached")
                            size += len(block)
                            if size > asset["bytes"]:
                                raise ValueError("Download exceeds frozen size")
                            if shutil.disk_usage(root).free < plan["reserve_free_bytes"] + len(block):
                                raise ValueError("Preparation disk reserve reached")
                            stream.write(block)
                        stream.flush(); os.fsync(stream.fileno())
                actual = verify(partial, asset)
            row["download_sha256"] = actual
            save(root / "preparation-state.json", state)
            os.replace(partial, target)
            target.chmod(0o400)
            attempt.update(state="completed", ended_epoch=time.time())
            row.update(state="completed", sha256=actual, bytes=asset["bytes"])
            row["content_identity"] = ("upstream checksum/ETag and local SHA256" if
                asset.get("sha256") or asset.get("md5") or asset.get("etag") else
                "first-download SHA256 from pinned public source; no upstream checksum was supplied")
            return
        except Exception as error:
            # Exception text may contain a signed redirect URL; save only class
            # and numeric HTTP status. No authentication is sent by this tool.
            attempt.update(state="failed", ended_epoch=time.time(), error_type=type(error).__name__,
                           http_status=getattr(error, "code", None))
            row["state"] = "failed"
            save(root / "preparation-state.json", state)
            if isinstance(error, ValueError):
                return
    return


def run(plan, root):
    validate(plan)
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {"plan_sha256": hashlib.sha256(canonical(plan)).hexdigest(), "script_sha256": checksum(__file__)}
    with (root / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = root / "preparation-state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"identity": identity, "assets": {}}
        if state["identity"] != identity:
            raise ValueError("Frozen preparation identity changed")
        for asset in plan["assets"]:
            fetch(asset, root, state, plan)
            save(state_path, state)
        result = {"schema": "avb.public-assets-receipt.v1", "identity": identity,
                  "completed": sum(r["state"] == "completed" for r in state["assets"].values()),
                  "planned": len(plan["assets"]), "assets": state["assets"],
                  "new_model_requests": 0, "gpu_forwards": 0, "cloud_lifecycle_actions": 0}
        save(root / "preparation-result.json", result)
        return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True); p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    result = run(json.loads(args.plan.read_text()), args.root)
    print(json.dumps({k: v for k, v in result.items() if k != "assets"}))
