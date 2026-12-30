"""Durable model-transport spool; credentials remain on the API control host.

The node keeps its ordinary campaign ledger and isolated execution. A trusted
control transport collects only frozen API requests, records intent before HTTP,
and returns authenticated raw responses. Unknown requests are never reposted.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import time
import uuid

from .common import Invalid, NeedsReview, atomic_write, digest, file_hash, load_json, write_json


def spool_root(provider):
    value = os.environ.get(provider.get("relay_spool_env", ""), "")
    path = Path(value)
    if not value or not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise Invalid("Deployment relay spool is unavailable")
    policy = load_json(path / "policy.json")
    if digest(policy) != provider.get("relay_policy_sha256"):
        raise Invalid("Frozen relay policy identity changed")
    if policy.get("model") != provider["model"]:
        raise Invalid("Relay primary model differs")
    return path


def response(root, request_id):
    directory = Path(root) / request_id
    receipt_path = directory / "response-receipt.json"
    if not receipt_path.exists():
        return None
    receipt = load_json(receipt_path)
    request = load_json(directory / "request.json")
    body = directory / "response.json"
    if (
        receipt.get("request_id") != request_id
        or receipt.get("request_sha256") != digest(request)
        or receipt.get("response_sha256") != file_hash(body)
        or body.stat().st_size > request["maximum_reply_bytes"]
    ):
        raise Invalid("Relay response identity differs from its original request")
    return receipt, body.read_bytes()


async def request(provider, *, kind, body, timeout, maximum_bytes, request_id=None):
    root = spool_root(provider)
    if kind not in {"usage", "model"} or (kind == "model" and request_id is None):
        raise Invalid("Paid relay requests require an original stable request identity")
    request_id = request_id or "usage-" + uuid.uuid4().hex
    from .common import identifier

    identifier(request_id, "relay request")
    directory = root / request_id
    content = b"" if body is None else body
    if len(content) > 64_000_000:
        raise Invalid("Relay request payload exceeds the wire envelope")
    record = {
        "schema": "avb.relay-request.v1",
        "kind": kind,
        "request_id": request_id,
        "policy_sha256": provider["relay_policy_sha256"],
        "body_sha256": __import__("hashlib").sha256(content).hexdigest(),
        "body_bytes": len(content),
        "maximum_reply_bytes": maximum_bytes,
    }
    atomic_write(directory / "body.json", content, immutable=True)
    # Publishing the manifest last is the atomic ready-to-send event.
    write_json(directory / "request.json", record, immutable=True)
    deadline = time.monotonic() + max(1, timeout)
    while time.monotonic() < deadline:
        result = response(root, request_id)
        if result:
            receipt, raw = result
            return receipt["http_status"], receipt.get("provider_request_id"), raw
        blocked = directory / "uncertain.json"
        if blocked.exists():
            raise NeedsReview("Control relay has an unresolved request; recover its original receipt")
        await asyncio.sleep(0.25)
    raise NeedsReview("Relay response not yet acknowledged; reconcile, never repost the model request")


def recover_provider_receipt(ledger, directory, attempt):
    """Recover a control reply even after the node stopped waiting for HTTP."""
    provider = ledger.config["provider"]
    if "relay_spool_env" not in provider or not (directory / "transport-request.json").exists():
        return False
    binding = load_json(directory / "transport-request.json")
    result = response(spool_root(provider), binding["request_id"])
    if result is None:
        return False
    transport, body = result
    payload = load_json(directory / "request.json", max_bytes=64_000_000)
    from .provider import input_bound, reasoning_replay_index

    replays = reasoning_replay_index(directory.parent.glob("*"))
    bound, images = input_bound(payload, ledger.config["limits"]["image_token_reserve"], replays)
    if binding["request_sha256"] != digest(payload):
        raise Invalid("Original model request differs from relay binding")
    atomic_write(directory / "response.json", body, immutable=True)
    write_json(
        directory / "receipt.json",
        {
            "schema": "avb.provider-receipt.v1",
            "attempt_id": attempt["id"],
            "request_sha256": digest(payload),
            "response_sha256": file_hash(directory / "response.json"),
            "image_presentations": images,
            "input_token_upper_bound": bound,
            "http_status": transport["http_status"],
            "provider_request_id": transport.get("provider_request_id"),
            "started_epoch": transport["started_epoch"],
            "received_epoch": transport["received_epoch"],
            "synthetic": False,
        },
        immutable=True,
    )
    return True
