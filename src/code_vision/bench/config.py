"""Frozen campaign configuration. Design review JSON is intentionally not runnable."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING
import re
import time

from .common import Invalid, digest, environment_identity, identifier, integer, source_revision
from .tasks import registry_hash


DEFAULT_LIMITS = {
    "campaign_usd_micros": 0,
    "episode_usd_micros": 0,
    "max_requests_per_episode": 12,
    "request_input_token_limit": 100000,
    "request_output_token_limit": 8000,
    "image_token_reserve": 4096,
    "max_images_per_request": 16,
    "max_observed_frames": 160,
    "max_image_presentations": 1920,
    "request_wall_seconds": 300,
    "episode_wall_seconds": 3600,
    "code_wall_seconds": 600,
    "code_memory_mb": 5120,
    "code_file_bytes": 96000000,
    "work_bytes": 2_147_483_648,
    "api_concurrency": 16,
    "trial_artifact_bytes": 8_589_934_592,
    "controller_min_free_bytes": 2_147_483_648,
    "cpu_concurrency": 8,
    "lease_seconds": 30,
    "requests_per_minute": 60,
    "tokens_per_minute": 1_000_000,
}

HARNESS = {
    "framework": "inspect-ai",
    "version": "0.3.297",
    "agent": "react",
    "attempts": 1,
    "automatic_retries": 0,
    "refusal_retries": 0,
    "compaction": None,
    "truncation": "disabled",
    "parallel_tool_calls": False,
    "score_during_run": False,
    "initial_frames": 4,
    "image_long_edge": 768,
    "image_detail": "high",
    "tool_version": 3,
    "code_time_accounting": "sum-isolated-process-wall-per-execute; full-episode-wall-remains-bounded",
    "task_card": "compact-manifest-pointer-v1",
    "input_admission": "utf8-images-verified-reasoning-v2",
}

CODEX_HARNESS = {
    **HARNESS,
    "framework": "codex-cli",
    "version": "0.177.4",
    "agent": "exec-mcp",
    "truncation": "codex-default-tool-output; no-history-compaction",
    "video_tool_adapter": "avb-observe-execute-view-submit-v1",
    "transport": "buffered-original-responses-json-as-sse-v1",
    "builtin_shell": False,
    "builtin_view_image": False,
    "code_mode_host": "official-0.177.4",
}


def harness_for(config):
    system = config.get("agent_system", "inspect-ai")
    if system not in {"inspect-ai", "codex-cli"}:
        raise Invalid("Unknown Agent system")
    if config.get("native_codex_workspace") is True:
        if system != "codex-cli":
            raise Invalid("Native workspace requires the official Codex system")
        if config.get("mode") == "formal" and not re.fullmatch(
            r"[0-9a-f]{64}", config.get("native_formal_release_sha256") or ""
        ):
            raise Invalid("Native formal execution requires its frozen real-qualification release")
        return {
            **CODEX_HARNESS,
            "agent": "exec-native-workspace",
            "builtin_shell": True,
            "builtin_view_image": True,
            "video_tool_adapter": "native-task-io-format-validation-submit-v2",
            "causal_input": "irreversible-commit-then-next-frame",
            "one_pass": "one-model-response-native-tools-program",
            "compaction": "codex-local-default-at-16000",
            "encoded_request_admission_bytes": 20 * 2**20,
            "context_admission": "local-sse-context-length-exceeded-before-provider",
            "truncation": "codex-default-tool-output",
            "code_time_accounting": "whole-native-session-wall-and-cgroup-resources",
        }
    return CODEX_HARNESS if system == "codex-cli" else HARNESS


def quote(input_tokens, output_tokens, pricing):
    # Dollar / million tokens is numerically microdollars / token.
    total = Decimal(input_tokens) * Decimal(str(pricing["input_usd_per_million"]))
    total += Decimal(output_tokens) * Decimal(str(pricing["output_usd_per_million"]))
    return int(total.to_integral_value(rounding=ROUND_CEILING))


def validate(config, *, for_execution=False):
    if not isinstance(config, dict):
        raise Invalid("Campaign configuration must be an object")
    if config.get("schema") != "avb.campaign.v1":
        raise Invalid("Requires avb.campaign.v1, not a design-review document")
    identifier(config.get("name"), "campaign name")
    if "allocation_root_env" in (config.get("authorization") or {}):
        raise Invalid(
            "authorization.allocation_root_env is not supported: this runner enforces only the "
            "campaign's own budget, never one shared between campaigns. Remove the field"
        )
    if config.get("mode") not in {"synthetic", "compatibility", "development", "formal"}:
        raise Invalid("Explicit campaign mode required")
    if config.get("mode") == "compatibility" and (
        config.get("native_codex_workspace") is not True or config.get("agent_system") != "codex-cli"
    ):
        raise Invalid("Compatibility mode is reserved for this explicit native Codex transport qualification")
    if type(config.get("execution_enabled")) is not bool:
        raise Invalid("Explicit execution gate required")
    if for_execution and config["execution_enabled"] is not True:
        raise Invalid("Campaign is not enabled")
    if config.get("input_staging", "copy") not in {"copy", "readonly_frames"}:
        raise Invalid("Input staging must preserve complete copied or read-only frame views")
    if config.get("causal_workspace_storage", "directories") not in {"directories", "chunked-zlib-v1"}:
        raise Invalid("Causal state storage must preserve every original workspace byte")
    limits = config.get("limits", {})
    if set(limits) != set(DEFAULT_LIMITS):
        raise Invalid("Every campaign limit must be explicit")
    for name, value in limits.items():
        integer(value, name, 0 if name.endswith("usd_micros") else 1)
    # Complete videos need an explicitly calibrated allowance. The historical
    # 600-second default is not a universal ceiling for a causal full timeline.
    # An execute call can never receive more than the whole finite episode.
    if limits["lease_seconds"] < 3 or limits["code_wall_seconds"] > min(3600, limits["episode_wall_seconds"]):
        raise Invalid("Invalid lease or code timeout")
    if limits["max_images_per_request"] > limits["max_observed_frames"]:
        raise Invalid("Request image limit exceeds episode image limit")
    if limits["code_file_bytes"] > limits["work_bytes"]:
        raise Invalid("File size exceeds workspace budget")
    arms = config.get("arms")
    if not isinstance(arms, list) or not arms or len(arms) != len(set(arms)) or set(arms) - {"native", "one_pass"}:
        raise Invalid("Explicit native and/or one_pass arms required")
    if config.get("code_revision") != source_revision() or config.get("task_registry_sha256") != registry_hash():
        raise Invalid("Runtime or protocol identity changed; use the frozen source")
    if config.get("environment") != environment_identity():
        raise Invalid("Dependency environment changed")
    if config.get("harness") != harness_for(config):
        raise Invalid("Agent framework settings differ from the frozen harness")
    if config.get("agent_system") == "codex-cli":
        runtime = config.get("codex_runtime", {})
        if (
            (not config.get("native_codex_workspace") and config["arms"] != ["native"])
            or set(runtime) != {"binary_env", "binary_sha256", "host_sha256", "model_alias"}
            or not re.fullmatch(r"[A-Z][A-Z0-9_]+", runtime.get("binary_env", ""))
            or any(not re.fullmatch(r"[0-9a-f]{64}", runtime.get(k, "")) for k in ["binary_sha256", "host_sha256"])
            or runtime.get("model_alias") != "gpt-6.3-astra"
        ):
            raise Invalid("Codex requires explicitly supported arms and frozen binary, host and model alias")
    generation = config.get("generation")
    if not isinstance(generation, dict) or set(generation) != {"reasoning_effort", "temperature"}:
        raise Invalid("Generation settings must be explicit")
    if generation["reasoning_effort"] not in {None, "none", "minimal", "low", "medium", "high", "xhigh"}:
        raise Invalid("Unsupported reasoning effort")
    if generation["temperature"] is not None and (
        type(generation["temperature"]) not in (int, float) or not 0 <= generation["temperature"] <= 2
    ):
        raise Invalid("Invalid temperature")
    if config.get("agent_system") == "codex-cli" and generation != {"reasoning_effort": "high", "temperature": None}:
        raise Invalid("The frozen Codex launch requires high reasoning and no temperature override")
    integer(config.get("planned_trials"), "planned trials", 1)
    provider = config.get("provider", {})
    if provider.get("kind") not in {"fixture", "responses"}:
        raise Invalid("Explicit supported provider required")
    pricing = config.get("pricing", {})
    for key in ("input_usd_per_million", "output_usd_per_million"):
        try:
            number = Decimal(str(pricing[key]))
        except (KeyError, ArithmeticError, ValueError) as error:
            raise Invalid("Explicit provider tariff required") from error
        if not number.is_finite() or number < 0:
            raise Invalid("Invalid provider tariff")
    if provider["kind"] == "fixture":
        if config["mode"] != "synthetic" or any(limits[x] for x in ("campaign_usd_micros", "episode_usd_micros")):
            raise Invalid("Fixture provider is zero-cost synthetic engineering only")
        if any(Decimal(str(pricing[x])) for x in ("input_usd_per_million", "output_usd_per_million")):
            raise Invalid("Fixture costs must be zero")
    else:
        if config["mode"] == "synthetic":
            raise Invalid("Synthetic campaigns cannot contact a model service")
        authentication = [k for k in ("key_env", "key_file_env", "relay_spool_env") if k in provider]
        if len(authentication) != 1:
            raise Invalid("Exactly one deployment authentication handle is required")
        for key in ("endpoint_env", "usage_endpoint_env", authentication[0]):
            if not isinstance(provider.get(key), str) or not re.fullmatch(r"[A-Z][A-Z0-9_]+", provider[key]):
                raise Invalid("Deployment-owned environment variable names required")
        if "relay_spool_env" in provider and not re.fullmatch(r"[0-9a-f]{64}", provider.get("relay_policy_sha256", "")):
            raise Invalid("Frozen control-transport policy required")
        if not isinstance(provider.get("model"), str) or not provider["model"]:
            raise Invalid("Model service ID required")
        models = provider.get("accepted_returned_models")
        if not isinstance(models, list) or not models or not all(isinstance(x, str) and x for x in models):
            raise Invalid("Returned model identities must be frozen")
        evidence = pricing.get("evidence_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", evidence):
            raise Invalid("Tariff evidence must be frozen")
        authorization = config.get("authorization", {})
        if for_execution and (
            not authorization.get("reference")
            or not authorization.get("approved_by")
            or authorization.get("api_usd_micros") != limits["campaign_usd_micros"]
            or limits["campaign_usd_micros"] <= 0
        ):
            raise Invalid("A separately approved finite campaign API budget is required")
        if (
            quote(limits["request_input_token_limit"], limits["request_output_token_limit"], pricing)
            > limits["episode_usd_micros"]
        ):
            raise Invalid("A worst-case request cannot fit the episode budget")
    deadline = config.get("deadline_epoch")
    if type(deadline) not in (float, int) or not 0 < deadline < float("inf"):
        raise Invalid("Absolute campaign deadline required")
    if for_execution and deadline <= time.time():
        raise Invalid("Campaign deadline has elapsed")
    if config.get("learned_vision_tools_allowed") is not False or config.get("training_enabled") is not False:
        raise Invalid("Native-only, no-training policy must be explicit")
    if for_execution and config["mode"] == "formal":
        if not config.get("formal_acceptance_sha256"):
            raise Invalid("Formal data, expert, official scorer and service acceptance is required")
    return config


def freeze_identity(config):
    """Called only during explicit preparation, never during resume."""
    config = {
        **config,
        "code_revision": source_revision(),
        "task_registry_sha256": registry_hash(),
        "harness": harness_for(config),
        "environment": environment_identity(),
    }
    validate(config)
    return config


def campaign_id(config, samples):
    return digest({"config": config, "samples": sorted(samples)})
