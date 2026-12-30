"""Official Codex Agent loop over the existing video trial and request ledger."""

from __future__ import annotations

import asyncio
import copy
import os
from pathlib import Path

from .codex_runtime import prepare_client, run_client
from .common import Invalid, LimitReached, NeedsReview, canonical, digest, file_hash, write_json
from .provider import MeteredModelAPI
from .trial import run_trusted_io


def normalize_payload(payload, *, model_alias, service_model, output_tokens, reasoning_effort):
    if (
        not isinstance(payload, dict)
        or payload.get("model") != model_alias
        or payload.get("stream") is not True
        or not isinstance(payload.get("input"), list)
        or payload.get("store") is not False
        or payload.get("previous_response_id")
        or payload.get("background")
        or payload.get("reasoning", {}).get("effort") != reasoning_effort
    ):
        raise Invalid("Codex request differs from the frozen full-history model contract")
    original = copy.deepcopy(payload)
    # Retain every instruction, tool declaration, observation, reasoning item
    # and model output. Strip client installation identifiers before upstream.
    for key in ["client_metadata", "prompt_cache_key"]:
        original.pop(key, None)

    def image_detail(value):
        if isinstance(value, dict):
            if value.get("type") == "input_image":
                value["detail"] = "high"
            for item in value.values():
                image_detail(item)
        elif isinstance(value, list):
            for item in value:
                image_detail(item)

    image_detail(original["input"])
    original.update(
        model=service_model, stream=False, max_output_tokens=output_tokens, parallel_tool_calls=False, store=False
    )
    include = list(original.get("include", []))
    if "reasoning.encrypted_content" not in include:
        include.append("reasoning.encrypted_content")
    original["include"] = include
    return original


async def run_codex_trial(trial):
    if trial.config.get("native_codex_workspace") is True:
        from .native_codex import run_native_trial

        return await run_native_trial(trial)
    runtime = trial.config["codex_runtime"]
    binary = Path(os.environ.get(runtime["binary_env"], ""))
    if not binary.is_absolute() or not binary.is_file():
        raise Invalid("Deployment-owned Codex executable is unavailable")
    binary = binary.resolve()
    if (
        file_hash(binary) != runtime["binary_sha256"]
        or file_hash(binary.with_name("codex-code-mode-host")) != runtime["host_sha256"]
    ):
        raise Invalid("Codex executable differs from the frozen deployment")
    directory = trial.root / "codex"
    if (directory / "launch-intent.json").exists():
        # Reconcile the original API receipts separately. Starting a new Codex
        # conversation would change IDs/context and could incur duplicate work.
        raise Invalid(
            "Interrupted Codex launch retained after receipt reconciliation; no automatic conversation restart"
        )
    initial = await run_trusted_io(trial.initial_message)
    from .runner import PROMPT

    body = {
        "task": initial["task"],
        "limits": trial.limits,
        "remaining_context_image_slots": trial.limits["max_images_per_request"] - len(initial["images"]),
        "initial_observations": [{k: v for k, v in x.items() if k != "image"} for x in initial["images"]],
    }
    prompt = PROMPT + "\nThe shared video tools are supplied by the avb MCP server.\n" + canonical(body)
    await asyncio.to_thread(
        prepare_client,
        directory,
        binary=binary,
        model_alias=runtime["model_alias"],
        prompt=prompt,
        images=[x["image"] for x in initial["images"]],
    )
    done = asyncio.Event()
    model = MeteredModelAPI(trial.config["provider"]["model"], trial_key=trial.job)

    async def handle(value):
        trial.ledger.check_active(trial.job, trial.owner)
        if value["method"] == "tool":
            if set(value) != {"method", "name", "arguments"} or value["name"] not in {
                "observe",
                "execute",
                "view_files",
                "submit",
            }:
                raise Invalid("Codex may only access this trial through the shared video tools")
            result = await trial.invoke(value["name"], **value["arguments"])
            if value["name"] == "submit" and not result.get("tool_error"):
                await run_trusted_io(trial.verify_submission)
                done.set()
            return result
        if set(value) != {"method", "payload"}:
            raise Invalid("Unexpected Codex request fields")
        raw = value["payload"]
        payload = normalize_payload(
            raw,
            model_alias=runtime["model_alias"],
            service_model=trial.config["provider"]["model"],
            output_tokens=trial.limits["request_output_token_limit"],
            reasoning_effort=trial.config["generation"]["reasoning_effort"],
        )
        step = trial.model_step
        write_json(directory / "client-requests" / (str(step).zfill(4) + ".json"), raw, immutable=True)
        write_json(
            directory / "normalization" / (str(step).zfill(4) + ".json"),
            {
                "client_payload_sha256": digest(raw),
                "service_payload_sha256": digest(payload),
                "changes": [
                    "declared-model-alias",
                    "buffered-transport",
                    "frozen-output-token-limit",
                    "sequential-model-calls",
                    "retain-encrypted-reasoning",
                    "shared-high-image-detail",
                    "omit-client-metadata-and-cache-key",
                ],
                "conversation_and_tools_preserved": True,
            },
            immutable=True,
        )
        return await model.generate_payload(payload, raw_result=True)

    import time

    remaining = min(
        trial.config["deadline_epoch"] - time.time(),
        trial.limits["episode_wall_seconds"] - (time.time() - trial.ledger.row(trial.job)["started"]),
    )
    if remaining <= 0:
        raise LimitReached("Codex episode wall limit reached before launch")
    result = await run_client(
        directory,
        binary=binary,
        handler=handle,
        seconds=remaining,
        submitted=done,
        maximum_artifact_bytes=trial.limits["trial_artifact_bytes"],
    )
    if result["timed_out"]:
        raise LimitReached("Codex episode wall limit reached")
    if not done.is_set():
        if "LimitReached" in result["bridge_error_types"]:
            raise LimitReached("Codex reached the frozen request, image or resource limit")
        if "NeedsReview" in result["bridge_error_types"]:
            raise NeedsReview("Codex original request requires receipt reconciliation; no automatic retry")
        raise Invalid("Codex exited without a valid complete submission; retain its trace and original receipts")
    return result
