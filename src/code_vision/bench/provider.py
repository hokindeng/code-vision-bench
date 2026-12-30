"""Inspect ModelAPI with durable raw receipts and pre-dispatch reservations.

There is deliberately no transport retry. A received reply can be reconciled;
an unacknowledged request blocks the entire campaign until external accounting
resolves it. No credential value is included in payloads, logs or receipts.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import stat
import time
from urllib.parse import urlsplit

import httpx
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolCall

from .common import (
    Invalid,
    LimitReached,
    NeedsReview,
    atomic_write,
    canonical,
    digest,
    file_hash,
    integer,
    load_json,
    write_json,
)
from .config import quote
from .fixtures import PROGRAM


TRIALS = {}
GATES = {}
MAX_REPLY_BYTES = 32_000_000


def _parts(content, output=False):
    if isinstance(content, str):
        return [{"type": "output_text" if output else "input_text", "text": content}]
    result = []
    for item in content:
        if item.type == "text":
            result.append({"type": "output_text" if output else "input_text", "text": item.text})
        elif item.type == "image" and not output:
            if not item.image.startswith("data:image/png;base64,"):
                raise Invalid("Only locally prepared PNG observations may reach the model")
            result.append({"type": "input_image", "image_url": item.image, "detail": "high"})
        else:
            raise Invalid("Unsupported model content type")
    return result


def payload_for(trial, messages, tools, tool_choice):
    items = []
    for message in messages:
        if message.role in {"system", "user"}:
            items.append({"role": message.role, "content": _parts(message.content)})
        elif message.role == "assistant":
            raw = (message.metadata or {}).get("avb_response_items")
            if raw is not None:
                items.extend(raw)
            else:
                if message.content:
                    items.append({"role": "assistant", "content": _parts(message.content, output=True)})
                for call in message.tool_calls or []:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.function,
                            "arguments": canonical(call.arguments),
                        }
                    )
        elif message.role == "tool":
            items.append(
                {"type": "function_call_output", "call_id": message.tool_call_id, "output": _parts(message.content)}
            )
        else:
            raise Invalid("Unsupported conversation role")
    specs = [
        {
            "type": "function",
            "name": t.name,
            "description": t.description or "",
            "parameters": t.parameters.model_dump(exclude_none=True),
            "strict": False,
        }
        for t in tools
    ]
    choice = "required" if tool_choice == "any" else tool_choice
    if not isinstance(choice, str):
        choice = {"type": "function", "name": choice.name}
    if trial.definition["arm"] == "one_pass":
        choice = {"type": "function", "name": "execute"}
    payload = {
        "model": trial.config["provider"]["model"],
        "input": items,
        "tools": specs,
        "tool_choice": choice,
        "parallel_tool_calls": False,
        "store": False,
        "max_output_tokens": trial.limits["request_output_token_limit"],
    }
    generation = trial.config["generation"]
    if generation["reasoning_effort"] is not None:
        payload["reasoning"] = {"effort": generation["reasoning_effort"]}
        payload["include"] = ["reasoning.encrypted_content"]
    if generation["temperature"] is not None:
        payload["temperature"] = generation["temperature"]
    return payload


def reasoning_replay_identity(item):
    """Match omitted optional content with its empty wire representation.

    Official Codex omits `content: []` when it serializes a reasoning item
    back to Responses. All IDs, summaries, ciphertext and non-null content
    remain part of the identity. A null optional field also contains no
    content. Neither the request nor the original receipt changes.
    """
    value = dict(item)
    if value.get("content", ...) is None or value.get("content") == []:
        value.pop("content", None)
    return digest(value)


def reasoning_replay_index(directories, receipt_name="receipt.json"):
    """Bind opaque reasoning state to the original, hash-verified usage receipt.

    Encrypted state is a provider protocol object, not tokenized base64 text.
    Reserve the whole original output-token count once per original response.
    Unknown, modified, or duplicate reasoning items are never discounted.
    """
    result = {}
    for directory in directories:
        directory = Path(directory)
        if not (directory / receipt_name).is_file():
            continue
        receipt = load_json(directory / receipt_name)
        response_path = directory / "response.json"
        if file_hash(response_path) != receipt["response_sha256"]:
            raise Invalid("Original reasoning response identity changed")
        raw = load_json(response_path, max_bytes=MAX_REPLY_BYTES)
        items = [x for x in raw.get("output", []) if x.get("type") == "reasoning" and x.get("encrypted_content")]
        if not items:
            continue
        tokens = integer(raw.get("usage", {}).get("output_tokens"), "original reasoning output tokens", 1)
        for item in items:
            identity = reasoning_replay_identity(item)
            entry = {"response_sha256": receipt["response_sha256"], "output_tokens": tokens}
            if identity in result and result[identity] != entry:
                raise Invalid("Ambiguous original reasoning usage")
            result[identity] = entry
    return result


def input_bound(payload, image_tokens, reasoning_replays=None):
    """UTF-8 text bytes + image envelope + verified opaque reasoning replay.

    This is an admission bound, not a claim about the provider's tokenizer.
    Formal admission requires real service usage validation of this envelope.
    The wire payload and the complete conversation are never modified here.
    """
    images, reasoning_tokens = 0, 0
    replayed_items, replayed_responses = set(), set()
    reasoning_replays = reasoning_replays or {}

    def prune(value):
        nonlocal images, reasoning_tokens
        if isinstance(value, dict):
            if value.get("type") == "input_image":
                images += 1
                return {"type": "input_image", "detail": value.get("detail")}
            if value.get("type") == "reasoning" and value.get("encrypted_content"):
                identity = reasoning_replay_identity(value)
                original = reasoning_replays.get(identity)
                if original is None:
                    raise Invalid("Encrypted reasoning has no matching original usage receipt")
                if identity in replayed_items:
                    raise Invalid("Duplicate encrypted reasoning item in conversation")
                replayed_items.add(identity)
                if original["response_sha256"] not in replayed_responses:
                    reasoning_tokens += original["output_tokens"]
                    replayed_responses.add(original["response_sha256"])
                return {k: prune(v) for k, v in value.items() if k != "encrypted_content"}
            return {k: prune(v) for k, v in value.items()}
        if isinstance(value, list):
            return [prune(v) for v in value]
        return value

    compact = prune(payload)
    return len(canonical(compact).encode()) + 1024 + images * image_tokens + reasoning_tokens, images


def raw_usage(raw, pricing, images):
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise NeedsReview("Accounting: response has no reliable usage")
    input_tokens = integer(usage.get("input_tokens"), "billed input tokens")
    output_tokens = integer(usage.get("output_tokens"), "billed output tokens")
    total = usage.get("total_tokens", input_tokens + output_tokens)
    if integer(total, "total tokens") != input_tokens + output_tokens:
        raise NeedsReview("Accounting: inconsistent token usage")
    reasoning = integer((usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0), "reasoning tokens")
    if reasoning > output_tokens:
        raise NeedsReview("Accounting: reasoning token accounting is inconsistent")
    return {
        "agent_calls": 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "image_views": images,
        "usd_micros": quote(input_tokens, output_tokens, pricing),
    }


def parse_output(raw, actual):
    items = raw.get("output", [])
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise Invalid("Provider output is malformed")
    text, calls = [], []
    for item in items:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    text.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    text.append(part.get("refusal", ""))
        elif item.get("type") == "function_call":
            error = None
            try:
                args = json.loads(item["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("Arguments must be an object")
                canonical(args)
            except (ValueError, TypeError, KeyError):
                args, error = {}, "Invalid JSON function arguments"
            calls.append(
                ToolCall(
                    id=item.get("call_id", "missing"),
                    function=item.get("name", "missing"),
                    arguments=args,
                    parse_error=error,
                )
            )
    if len(calls) > 1:
        raise Invalid("Parallel tool calls violate the frozen sequential protocol")
    stop_reason = (
        "max_tokens"
        if (raw.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
        else "tool_calls"
        if calls
        else "stop"
    )
    return ModelOutput(
        model=raw["model"],
        response_id=raw.get("id"),
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(
                    id="avb-" + digest(raw)[:32],
                    content="\n".join(text),
                    tool_calls=calls or None,
                    metadata={"avb_response_items": items},
                ),
                stop_reason=stop_reason,
            )
        ],
        usage=ModelUsage(
            input_tokens=actual["input_tokens"],
            output_tokens=actual["output_tokens"],
            total_tokens=actual["input_tokens"] + actual["output_tokens"],
            reasoning_tokens=(raw.get("usage", {}).get("output_tokens_details") or {}).get("reasoning_tokens", 0),
            total_cost=actual["usd_micros"] / 1_000_000,
        ),
        metadata={"synthetic": raw["model"] == "avb-fixture-v1"},
    )


class AdmissionGate:
    def __init__(self, ledger):
        self.ledger = ledger
        self.lock = asyncio.Lock()
        self.usage_snapshot_at = 0

    async def reserve(self, trial, key, usage):
        limits = trial.limits
        if usage["input_tokens"] + usage["output_tokens"] > limits["tokens_per_minute"]:
            raise LimitReached("One reserved request exceeds the configured token rate")
        while True:
            async with self.lock:
                trial.ledger.check_active(trial.job, trial.owner)
                tokens, requests = self.ledger.recent_tokens_and_requests()
                if (
                    requests < limits["requests_per_minute"]
                    and tokens + usage["input_tokens"] + usage["output_tokens"] <= limits["tokens_per_minute"]
                ):
                    if trial.config["provider"]["kind"] == "responses" and time.time() - self.usage_snapshot_at > 30:
                        snapshot = await usage_snapshot(trial.config["provider"])
                        remaining = (snapshot["monthly_usd"] - snapshot["everyone_spent_usd"]) * 1_000_000
                        # Include all outstanding reservations, not just this request.
                        pending = 0
                        for row in self.ledger.store.jobs(self.ledger.campaign):
                            for attempt in self.ledger.store.attempts(row["id"]):
                                if attempt["state"] in {"inflight", "uncertain"}:
                                    pending += json.loads(attempt["reserve"])["usd_micros"]
                        if remaining < pending + usage["usd_micros"]:
                            self.ledger.block("Shared provider balance cannot cover reserved work")
                            raise NeedsReview("Shared provider balance is insufficient")
                        write_json(
                            self.ledger.root / "provider-usage" / f"{time.time_ns()}.json", snapshot, immutable=True
                        )
                        self.usage_snapshot_at = time.time()
                    return self.ledger.reserve_model(trial.job, trial.owner, key, usage)
            await asyncio.sleep(0.5)


def deployment_endpoint(provider, field):
    value = os.environ.get(provider[field], "")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
        or parsed.query
    ):
        raise Invalid("A deployment-owned HTTPS endpoint without embedded credentials is required")
    return value


def authentication_handle(provider):
    """Validate a deployment-owned handle without loading file credentials."""
    if "relay_spool_env" in provider:
        from .relay import spool_root

        return "relay", str(spool_root(provider))
    if "key_file_env" in provider:
        path = Path(os.environ.get(provider["key_file_env"], ""))
        if (
            not path.is_absolute()
            or path.is_symlink()
            or not path.is_file()
            or not stat.S_ISREG(path.stat().st_mode)
            or path.stat().st_mode & 0o077
            or path.stat().st_uid != os.getuid()
        ):
            raise Invalid("Private deployment credential handle is unavailable")
        return "file", str(path)
    key = os.environ.get(provider.get("key_env", ""))
    if not key:
        raise Invalid("Deployment service authentication is unavailable")
    return "environment", key


async def deployment_request(
    provider, endpoint, *, body=None, timeout=20, maximum_bytes=MAX_REPLY_BYTES, request_id=None, receipt_directory=None
):
    kind, handle = authentication_handle(provider)
    if kind == "relay":
        from .relay import request

        return await request(
            provider,
            kind="usage" if body is None else "model",
            body=body,
            timeout=timeout,
            maximum_bytes=maximum_bytes,
            request_id=request_id,
        )
    if kind == "file":
        # curl reads the existing secret handle directly. Python, the model,
        # argv, receipts and remote workers never receive its contents.
        from .http_receipt import file_request

        return await file_request(
            endpoint,
            handle,
            body=body,
            timeout=timeout,
            maximum_bytes=maximum_bytes,
            request_id=request_id,
            receipt_directory=receipt_directory,
        )
    async with httpx.AsyncClient(follow_redirects=False, timeout=max(1, timeout), trust_env=False) as client:
        async with client.stream(
            "GET" if body is None else "POST",
            endpoint,
            content=body,
            headers={"Authorization": "Bearer " + handle, "Content-Type": "application/json"},
        ) as response:
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > maximum_bytes:
                    raise Invalid("Provider response byte limit exceeded")
                chunks.append(chunk)
            return (
                response.status_code,
                response.headers.get("x-request-id", response.headers.get("request-id")),
                b"".join(chunks),
            )


async def usage_snapshot(provider):
    endpoint = deployment_endpoint(provider, "usage_endpoint_env")
    try:
        status, _, body = await deployment_request(
            provider, endpoint, maximum_bytes=1_000_000, timeout=60 if "relay_spool_env" in provider else 20
        )
        if status != 200:
            raise Invalid("Provider balance query failed")
        obj = json.loads(body)
        # Gateways may wrap the explicitly allowed account fields in data.
        obj = obj.get("data", obj)
        result = {k: obj[k] for k in ("month_from", "monthly_usd", "everyone_spent_usd", "you_spent_usd")}
        from .common import finite

        for name in ("monthly_usd", "everyone_spent_usd", "you_spent_usd"):
            if finite(result[name], name) < 0:
                raise Invalid("Negative usage balance")
        result["checked_epoch"] = time.time()
        return result
    except Exception as error:
        # Never interpolate an HTTP exception: it may contain a private URL.
        raise NeedsReview("Provider balance preflight failed (" + type(error).__name__ + ")") from None


def fixture_reply(trial, step):
    if trial.definition["arm"] == "one_pass":
        name, args = "execute", {"code": PROGRAM}
    else:
        name, args = [
            ("observe", {"frames": [0]}),
            ("execute", {"code": PROGRAM}),
            ("view_files", {"paths": ["preview.png"]}),
            ("submit", {}),
        ][min(step, 3)]
    item = {"type": "function_call", "call_id": f"call-{step}", "name": name, "arguments": canonical(args)}
    if trial.config.get("agent_system") == "codex-cli":
        code = (
            "const r=await tools.mcp__avb__" + name + "(" + canonical(args) + "); "
            'for (const c of r.content) { if(c.type==="image") image(c); else if(c.type==="text") text(c.text); }'
        )
        item = {
            "type": "custom_tool_call",
            "id": f"ctc-fixture-{step}",
            "call_id": f"call-{step}",
            "name": "exec",
            "namespace": "functions",
            "input": code,
            "status": "completed",
        }
    return {
        "id": f"fixture-{trial.job[:16]}-{step}",
        "model": "avb-fixture-v1",
        "status": "completed",
        "output": [item],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def settle_receipt(ledger, attempt, directory, *, raw_result=False):
    directory = Path(directory)
    receipt = load_json(directory / "receipt.json")
    raw_path = directory / "response.json"
    if receipt["attempt_id"] != attempt["id"] or file_hash(raw_path) != receipt["response_sha256"]:
        raise Invalid("Provider receipt identity changed")
    request = load_json(directory / "request.json", max_bytes=64_000_000)
    if digest(request) != receipt["request_sha256"]:
        raise Invalid("Provider request identity changed")
    raw = load_json(raw_path, max_bytes=MAX_REPLY_BYTES)
    actual = raw_usage(raw, ledger.config["pricing"], receipt["image_presentations"])
    result = {
        "receipt": str(directory.relative_to(ledger.root) / "receipt.json"),
        "response_sha256": receipt["response_sha256"],
        "response_id": raw.get("id"),
        "request_sha256": receipt["request_sha256"],
        "returned_model": raw.get("model"),
    }
    if attempt["state"] in {"inflight", "uncertain"}:
        exceeded = ledger.recover_receipt(attempt, result, actual)
        if exceeded:
            raise NeedsReview("Provider exceeded a frozen reservation")
    elif attempt["state"] != "done" or json.loads(attempt["result"]) != result:
        raise Invalid("Settled provider response changed")
    accepted = (
        ["avb-fixture-v1"]
        if ledger.config["provider"]["kind"] == "fixture"
        else ledger.config["provider"]["accepted_returned_models"]
    )
    if raw.get("model") not in accepted:
        ledger.block("Returned model identity differs from the frozen service")
        raise NeedsReview("Returned model identity differs from the frozen service")
    return raw if raw_result else parse_output(raw, actual)


@modelapi(name="avb")
class MeteredModelAPI(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=GenerateConfig(), *, trial_key):
        if base_url or api_key:
            raise Invalid("Use deployment configuration, not Inspect credential arguments")
        super().__init__(model_name, config=config)
        self.trial_key = trial_key

    def should_retry(self, ex):
        return False

    def tool_result_images(self):
        return True

    async def count_tokens(self, input, config=None):
        # No tokenizer download and no hidden API request.
        trial = TRIALS[self.trial_key]
        replays = reasoning_replay_index((trial.root / "requests").glob("*"))
        return input_bound(payload_for(trial, input, [], "auto"), trial.limits["image_token_reserve"], replays)[0]

    async def generate(self, input, tools, tool_choice, config):
        trial = TRIALS[self.trial_key]
        return await self.generate_payload(payload_for(trial, input, tools, tool_choice))

    async def generate_payload(self, payload, *, raw_result=False):
        """Shared durable admission for Inspect and an external Agent client.

        The Codex adapter supplies its original conversation and tools, after
        explicit service-alias/transport normalization. It never borrows the
        Inspect Agent loop or converts product results into invented calls.
        """
        trial = TRIALS[self.trial_key]
        step = trial.model_step
        trial.model_step += 1
        key = f"model:{step}"
        directory = trial.root / "requests" / f"{step:04d}"
        encoded = canonical(payload).encode()
        if len(encoded) > 64_000_000:
            raise LimitReached("Request payload byte limit reached")
        replays = reasoning_replay_index((trial.root / "requests").glob("*"))
        bound, images = input_bound(payload, trial.limits["image_token_reserve"], replays)
        if bound > trial.limits["request_input_token_limit"] or images > trial.limits["max_images_per_request"]:
            write_json(
                trial.root / "admission-rejections" / f"{step:04d}.json",
                {
                    "step": step,
                    "request_sha256": digest(payload),
                    "input_token_upper_bound": bound,
                    "image_presentations": images,
                    "input_token_limit": trial.limits["request_input_token_limit"],
                    "image_limit": trial.limits["max_images_per_request"],
                    "model_dispatched": False,
                },
                immutable=True,
            )
            raise LimitReached("Full conversation exceeds the frozen input/image envelope; no truncation")
        if (directory / "request.json").exists() and digest(
            load_json(directory / "request.json", max_bytes=64_000_000)
        ) != digest(payload):
            raise Invalid("Model replay request identity changed")
        old = trial.ledger.attempt(trial.job, key)
        if old:
            if old["state"] == "abandoned_response":
                raise NeedsReview("Owner-abandoned request is permanently closed; no replay or repost")
            if (directory / "receipt.json").is_file():
                return settle_receipt(trial.ledger, old, directory, raw_result=raw_result)
            trial.ledger.uncertain(old, "Accounting: prior request has no durable response receipt")
            raise NeedsReview("Accounting: reconcile the prior request before any new dispatch")
        if shutil.disk_usage(trial.root).free < MAX_REPLY_BYTES * 4:
            raise LimitReached("Controller disk reserve exhausted")
        atomic_write(directory / "request.json", encoded + b"\n", immutable=True)
        reserve = {
            "agent_calls": 1,
            "input_tokens": bound,
            "output_tokens": trial.limits["request_output_token_limit"],
            "image_views": images,
            "usd_micros": quote(bound, trial.limits["request_output_token_limit"], trial.config["pricing"]),
        }
        # Validate authentication before reserving; missing local configuration is not an unknown charge.
        provider = trial.config["provider"]
        if provider["kind"] == "responses":
            endpoint = deployment_endpoint(provider, "endpoint_env")
            authentication_handle(provider)
        attempt = await GATES[trial.ledger.campaign].reserve(trial, key, reserve)
        try:
            started = time.time()
            request_id = None
            status = 200
            if provider["kind"] == "fixture":
                body = canonical(fixture_reply(trial, step)).encode()
            else:
                timeout = min(
                    trial.limits["request_wall_seconds"],
                    trial.config["deadline_epoch"] - time.time(),
                    trial.limits["episode_wall_seconds"] - (time.time() - trial.ledger.row(trial.job)["started"]),
                )
                transport_id = digest(
                    {
                        "campaign": trial.ledger.campaign,
                        "job": trial.job,
                        "step": key,
                        "request_sha256": digest(payload),
                    }
                )
                write_json(
                    directory / "transport-request.json",
                    {"request_id": transport_id, "request_sha256": digest(payload)},
                    immutable=True,
                )
                status, request_id, body = await deployment_request(
                    provider,
                    endpoint,
                    body=encoded,
                    timeout=timeout,
                    request_id=transport_id,
                    receipt_directory=directory / "http",
                )
            # Raw bytes and provenance are durable before JSON interpretation or billing settlement.
            atomic_write(directory / "response.json", body, immutable=True)
            receipt = {
                "schema": "avb.provider-receipt.v1",
                "attempt_id": attempt["id"],
                "request_sha256": digest(payload),
                "response_sha256": file_hash(directory / "response.json"),
                "image_presentations": images,
                "input_token_upper_bound": bound,
                "http_status": status,
                "provider_request_id": request_id,
                "started_epoch": started,
                "received_epoch": time.time(),
                "synthetic": provider["kind"] == "fixture",
            }
            write_json(directory / "receipt.json", receipt, immutable=True)
            # Used only by the zero-service crash acceptance test.
            if provider["kind"] == "fixture" and os.environ.get("AVB_TEST_CRASH_AFTER_RECEIPT") == "1":
                os._exit(86)
            return settle_receipt(trial.ledger, attempt, directory, raw_result=raw_result)
        except BaseException as error:
            current = trial.ledger.attempt(trial.job, key)
            if current["state"] == "inflight":
                trial.ledger.uncertain(
                    current, "Accounting: response or usage unresolved (" + type(error).__name__ + ")"
                )
            if isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
                raise
            if isinstance(error, (Invalid, LimitReached, NeedsReview)):
                raise
            raise NeedsReview("Accounting: model request unresolved; no automatic retry") from None


def reconcile(ledger):
    recovered, unknown = 0, 0
    for job in ledger.store.jobs(ledger.campaign):
        for attempt in ledger.store.attempts(job["id"]):
            if attempt["state"] not in {"inflight", "uncertain"}:
                continue
            step = int(attempt["op_key"].split(":")[1])
            directory = ledger.root / "trials" / job["id"] / "requests" / f"{step:04d}"
            if not (directory / "receipt.json").is_file() and (directory / "http/transport.json").exists():
                recover_direct_receipt(ledger, directory, attempt)
            if not (directory / "receipt.json").is_file():
                from .relay import recover_provider_receipt

                recover_provider_receipt(ledger, directory, attempt)
            if (directory / "receipt.json").is_file():
                try:
                    settle_receipt(
                        ledger, attempt, directory, raw_result=ledger.config.get("agent_system") == "codex-cli"
                    )
                    recovered += 1
                    continue
                except (Invalid, NeedsReview, ValueError, TypeError, KeyError, OSError):
                    pass
            current = ledger.attempt(job["id"], attempt["op_key"])
            if current["state"] != "done":
                ledger.uncertain(current, "Accounting: persisted request needs an authentic response and usage receipt")
            unknown += 1
    if not unknown:
        ledger.release_recovered_jobs()
    return {"recovered_receipts": recovered, "unresolved_requests": unknown}


def recover_direct_receipt(ledger, directory, attempt):
    """Recover a completed credential-file HTTP call after a controller crash."""
    from .http_receipt import completed_reply

    binding = load_json(directory / "transport-request.json")
    payload = load_json(directory / "request.json", max_bytes=64_000_000)
    if digest(payload) != binding["request_sha256"]:
        raise Invalid("Direct HTTP recovery request identity changed")
    result = completed_reply(
        directory / "http",
        request_id=binding["request_id"],
        body_sha256=__import__("hashlib").sha256(canonical(payload).encode()).hexdigest(),
        maximum_bytes=MAX_REPLY_BYTES,
    )
    if result is None:
        return False
    transport, body = result
    bound, images = input_bound(
        payload, ledger.config["limits"]["image_token_reserve"], reasoning_replay_index(directory.parent.glob("*"))
    )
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
            "provider_request_id": transport["provider_request_id"],
            "started_epoch": transport["started_epoch"],
            "received_epoch": transport["ended_epoch"],
            "synthetic": False,
        },
        immutable=True,
    )
    return True
