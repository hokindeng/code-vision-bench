"""Strict input, action and budget contracts shared by the runtime."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat


class ContractError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class UncertainResult(RuntimeError):
    """The upstream might have executed; automatic retry is unsafe."""


class RequestNotDispatched(ContractError):
    """A provider preflight failed before invoking its transport."""


class ProviderResponseRejected(ContractError):
    """A completed, metered response was received but cannot be executed."""

    def __init__(self, result):
        super().__init__('Completed provider response violates the action contract')
        self.result = result


class ResourceBusy(RuntimeError):
    pass


RESOURCES = ("agent_calls", "code_calls", "image_views", "vision_calls",
             "input_tokens", "output_tokens", "usd_micros")
TERMINAL = {"completed", "failed", "budget_exhausted", "uncertain_provider_result",
            "waiting_for_resource"}
MAX_CODE_FILE_BYTES = 96_000_000


def validate_code_file_limit(value):
    # Existing batches keep their explicit lower bound; there is no new default.
    if type(value) is not int or not 2_097_152 <= value <= MAX_CODE_FILE_BYTES:
        raise ContractError('Code file limit must be explicitly bounded at 2–96 MB')
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runtime_source_revision():
    return "source-sha256:" + digest({p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")})


def amounts(value):
    if not isinstance(value, dict) or set(value) - set(RESOURCES):
        raise ContractError("Unknown budget resource")
    out = {k: value.get(k, 0) for k in RESOURCES}
    if any(type(v) is not int or v < 0 for v in out.values()):
        raise ContractError("Budgets must be nonnegative integers")
    return out


def validate_config(c):
    if c.get("schema_version") != 1 or c.get("execution_enabled") is not True:
        raise ContractError("A version-1 enabled runtime configuration is required")
    if c.get("provider") not in {"mock", "astra"}:
        raise ContractError("Explicit supported provider required; no auth fallback")
    if c.get('feedback_policy') not in {None, 'bounded-feedback-v1'}:
        raise ContractError('Unknown feedback policy')
    if c.get('submission_feedback_policy') not in {None, 'prior-reply-verify-v1'}:
        raise ContractError('Unknown submission feedback policy')
    if c.get('submission_feedback_policy') == 'prior-reply-verify-v1' and (
            c.get('arm') not in {'C','V'} or c.get('verifier') not in {'input-evidence-prefix-v1','first-frame-tracking-evidence-v1','first-query-point-evidence-v1'}
            or c.get('context_policy') != 'four-reply-bounded-history-v1'
            or c.get('feedback_policy') != 'bounded-feedback-v1'
            or c.get('episode_budget',{}).get('agent_calls') != 4):
        raise ContractError('Prior-reply verification requires the shared four-reply C/V protocol')
    if c.get('token_reservation_policy') not in {None, 'prepared-bound-v1'}:
        raise ContractError('Unknown token reservation policy')
    if c.get('cost_attribution_policy') not in {None, 'shared-identity-v1'}:
        raise ContractError('Unknown cost attribution policy')
    if c.get('metering_policy') not in {None, 'prepared-price-upper-v1'}:
        raise ContractError('Unknown monetary reservation policy')
    if c.get('metering_policy') == 'prepared-price-upper-v1':
        for key in ('input_upper_usd_per_million','output_usd_per_million'):
            if type(c.get(key)) not in (int,float) or not math.isfinite(c[key]) or c[key] <= 0:
                raise ContractError('Verified positive upper tariff required')
        if not re.fullmatch(r'[a-f0-9]{64}', c.get('tariff_evidence_sha256','')):
            raise ContractError('Tariff evidence hash required')
    if c.get('response_protocol') not in {None, 'sam3-single-semantic-call-v1','sealed-candidate-choice-v1'}:
        raise ContractError('Unknown response protocol')
    if c.get('response_protocol')=='sam3-single-semantic-call-v1' and (c.get('arm') != 'O' or c.get('vision_registry') is None):
        raise ContractError('Semantic fixed parser requires one-shot registered tools')
    if c.get('response_protocol')=='sealed-candidate-choice-v1' and (
            c.get('arm')!='O' or c.get('vision_registry') is not None
            or c.get('episode_budget',{}).get('code_calls')!=0 or c.get('episode_budget',{}).get('vision_calls')!=0):
        raise ContractError('Sealed selector permits one reply without code or expert execution')
    if c.get("new_weight_training", False):
        raise ContractError("Training is outside this runner")
    for name in ("episode_budget", "batch_budget"):
        if not isinstance(c.get(name), dict) or set(c[name]) != set(RESOURCES):
            raise ContractError("All resource limits must be explicit: " + name)
        amounts(c[name])
    for name in ("wall_seconds", "lease_seconds", "code_timeout_seconds",
                 "request_input_token_reserve", "request_output_tokens"):
        v = c.get(name)
        if type(v) is not int or v <= 0:
            raise ContractError("Positive integer required: " + name)
    if c["lease_seconds"] < 3:
        raise ContractError("Lease must allow heartbeats")
    validate_code_file_limit(c.get('code_file_limit_bytes', 2_097_152))
    if type(c.get("request_usd_micros_reserve")) is not int or c["request_usd_micros_reserve"] < 0:
        raise ContractError("Explicit request cost reservation required")
    if not isinstance(c.get("code_revision"), str) or not c["code_revision"]:
        raise ContractError("Code revision required")
    if c.get("arm") not in {"F", "O", "A", "V", "C", "FOV"}:
        raise ContractError("Supported arms are F/O/A/V/C and the offline FOV dispatch")
    arms = configured_arms(c)
    registered = c.get('vision_registry') is not None
    if registered:
        from .vision import PREFIX_VERSION, POINT_VERSION, TRACKING_VERSIONS, VIDEO_VERSIONS, validate_registry
        validate_registry(c['vision_registry'])
        if c['vision_registry']['version'] == POINT_VERSION and (c.get('verifier') != 'first-query-point-evidence-v1'
                or c.get('code_file_limit_bytes') != 96_000_000):
            raise ContractError('Point expert requires the matching point verifier and file contract')
        if c['vision_registry']['version'] in TRACKING_VERSIONS and (c.get('verifier') != 'first-frame-tracking-evidence-v1'
                or c.get('code_file_limit_bytes') != 96_000_000):
            raise ContractError('Tracking expert requires the matching tracking verifier and file contract')
        if c['vision_registry']['version'] in {PREFIX_VERSION, *VIDEO_VERSIONS} and c.get('code_file_limit_bytes') != 96_000_000:
            raise ContractError('Prefix experts require explicit 96 MB output capacity')
        if c['vision_registry']['version'] in {PREFIX_VERSION, *VIDEO_VERSIONS} and 'V' in arms:
            from .input_evidence import PREFIX_VERSION as PREFIX_VERIFIER
            if c.get('verifier') != PREFIX_VERIFIER:
                raise ContractError('Prefix V requires matching full-prefix evidence')
        if c.get('comparison_stage') != 'registered_video_tools' or 'C' in arms:
            raise ContractError('Registered experts need explicit stage and an expert-enabled arm')
        if not 1 <= c['episode_budget']['vision_calls'] <= 4:
            raise ContractError('Registered tools require a bounded 1–4 call allowance')
    if set(arms) & {"F", "V"}:
        if not registered and (c.get("provider") != "mock" or c.get("comparison_stage") != "offline_dispatch"):
            raise ContractError("F/V dispatch is offline only pending frozen tools and full verifier acceptance")
    if "F" in arms:
        pipelines = c.get("fixed_pipelines")
        if not isinstance(pipelines, dict) or not pipelines:
            raise ContractError("F requires frozen per-task action pipelines")
        for task, actions in pipelines.items():
            if not isinstance(task, str) or not task:
                raise ContractError("Fixed pipeline task required")
            validate_actions(actions)
            kinds = [a['type'] for a in actions]
            allowed = {'write', 'execute', 'submit', 'vision'} if registered else {'write', 'execute', 'submit'}
            if (set(kinds) - allowed or not ({'execute', 'vision'} & set(kinds))
                    or kinds[-1] != 'submit' or kinds.count('submit') != 1):
                raise ContractError("Fixed pipelines execute code then submit once; no model feedback")
    if "V" in arms and c.get("verifier") not in {"prediction-diagnostics-v1","input-consistency-v1","input-evidence-v2","input-evidence-prefix-v1","first-frame-tracking-evidence-v1","first-query-point-evidence-v1"}:
        raise ContractError("V requires an explicitly versioned verifier")
    if 'C' in arms and c.get('verifier') is not None and c['verifier'] not in {'input-consistency-v1','input-evidence-v2','input-evidence-prefix-v1','first-frame-tracking-evidence-v1','first-query-point-evidence-v1'}:
        raise ContractError('C supports only the explicit input consistency verifier')
    if c.get('verifier') in {'input-evidence-prefix-v1','first-frame-tracking-evidence-v1','first-query-point-evidence-v1'} and c.get('code_file_limit_bytes') != 96_000_000:
        raise ContractError('Prefix evidence requires the explicit 96 MB file contract')
    if c.get('render_feedback_policy') not in {None,'own-render-feedback-v1'}:
        raise ContractError('Unknown generated-render feedback policy')
    if c.get('render_feedback_policy') is not None:
        from .vision import VIDEO_VERSIONS, VIDEO_TRACKING_VERSIONS
        if (not registered or c['vision_registry']['version'] not in VIDEO_VERSIONS | VIDEO_TRACKING_VERSIONS
                or c.get('submission_feedback_policy') != 'prior-reply-verify-v1'):
            raise ContractError('Raw rendering feedback requires the new verified video-agent protocol')
    if type(c.get("provider_concurrency", 1)) is not int or not 1 <= c.get("provider_concurrency", 1) <= 4:
        raise ContractError("Provider concurrency must be between 1 and 4")
    if c["arm"] == "O" and c["episode_budget"]["agent_calls"] != 1:
        raise ContractError("One-shot arm must have exactly one model reply")
    # Learned tools require a separate registered worker and immutable weights.
    if c["episode_budget"]["vision_calls"] and not registered:
        raise ContractError("Vision workers are not registered in this runtime version")
    if c["provider"] == "astra":
        for name in ("model", "endpoint_env", "usage_endpoint_env", "key_env", "rules_reference"):
            if not isinstance(c.get(name), str) or not c[name]:
                raise ContractError("Astra deployment field required: " + name)
        if c.get("current_rules_verified") is not True:
            raise ContractError("Current provider rules must be verified")
        if not c["request_usd_micros_reserve"]:
            raise ContractError("Paid requests require a positive cost reserve")
        if c.get("image_detail") not in {"low", "high"}:
            raise ContractError("Explicit low/high image detail required; auto/original is unbounded here")
        if type(c.get("image_token_reserve")) is not int or c["image_token_reserve"] < 2500:
            raise ContractError("Conservative image token reserve required")
        if not isinstance(c.get("personal_spend_at_batch_start"), (int, float)) or c["personal_spend_at_batch_start"] < 0:
            raise ContractError("Current personal spend baseline required")
    canonical(c)
    return c


def configured_arms(config):
    return ("F", "O", "V") if config["arm"] == "FOV" else (config["arm"],)


def episode_arm(config, definition):
    arm = definition.get("execution_arm", config["arm"])
    if arm not in configured_arms(config):
        raise ContractError("Job arm is not enabled in this batch")
    return arm


def episode_limits(config, definition):
    limits = dict(config["episode_budget"])
    arm = episode_arm(config, definition)
    if arm == "F":
        limits["agent_calls"] = 0
    elif arm == "O":
        limits["agent_calls"] = min(limits["agent_calls"], 1)
    return limits


def relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ContractError("Invalid relative filename")
    parts = PurePosixPath(name).parts
    if PurePosixPath(name).is_absolute() or ".." in parts or not parts:
        raise ContractError("Path escapes the task directory")
    return parts


def inside(root, name):
    root = Path(root).resolve(strict=True)
    parts = relative_name(name)
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ContractError("Symlinks are not accepted")
    if not cur.resolve().is_relative_to(root):
        raise ContractError("Path escapes the task directory")
    return cur


def read_bytes(root, name, max_bytes=2_000_000):
    p = inside(root, name)
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > max_bytes:
            raise ContractError("Only bounded regular, non-hardlinked files are accepted")
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ContractError("File too large")
    return data


def atomic_write(root, name, data):
    import tempfile
    p = inside(root, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    inside(root, name)
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=".cv-", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        temp = f.name
    os.replace(temp, p)


def validate_actions(actions):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 12:
        raise ContractError("Expected 1–12 explicit actions")
    for a in actions:
        if not isinstance(a, dict) or a.get("type") not in {
            "observe", "write", "execute", "inspect", "verify", "submit", "vision"
        }:
            raise ContractError("Unknown action")
        relative_name(a.get("path"))
        if a['type'] == 'vision':
            from .vision import validate_action
            validate_action(a)
        if a["type"] == "write" and (not isinstance(a.get("content"), str)
                                      or len(a["content"].encode()) > 200_000):
            raise ContractError("Invalid or oversized program")
        if a["type"] in {"observe", "inspect"} and a.get("area", "work") not in {"input", "work"}:
            raise ContractError("Unknown file area")
    return actions


def validate_prediction(data, contract):
    try:
        obj = json.loads(data)
    except (ValueError, UnicodeError) as e:
        raise ContractError("Prediction is not JSON") from e
    if not isinstance(obj, dict):
        raise ContractError("Prediction must be an object")
    for name in contract.get("required", []):
        if name not in obj:
            raise ContractError("Missing prediction field: " + name)
    if 'candidate_ids' in contract and (set(obj)!={'candidate_id'}
            or obj['candidate_id'] not in contract['candidate_ids']):
        raise ContractError('Selection must name one of the sealed candidates')
    def finite(x):
        if isinstance(x, float) and not math.isfinite(x):
            raise ContractError("Nonfinite prediction value")
        if isinstance(x, dict):
            for v in x.values(): finite(v)
        if isinstance(x, list):
            for v in x: finite(v)
    finite(obj)
    canonical(obj)
    return obj


def validate_episode(e):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", e.get("id", "")):
        raise ContractError("Episode id must be a safe identifier")
    if not e.get("instruction") or not e.get("task"):
        raise ContractError("Task and instruction required")
    if set(e) - {"id", "task", "instruction", "assets", "output", "seed"}:
        raise ContractError("Unknown episode fields (labels are not agent inputs)")
    if not isinstance(e.get("assets"), list) or not isinstance(e.get("output"), dict):
        raise ContractError("Input asset list and output contract required")
    if 'candidate_ids' in e['output']:
        ids=e['output']['candidate_ids']
        if (not isinstance(ids,list) or not 1<=len(ids)<=3
                or any(not isinstance(k,str) or not re.fullmatch(r'candidate-[0-2]',k) for k in ids)
                or len(set(ids))!=len(ids)
                or 'numeric' in e['output']):
            raise ContractError('Bounded sealed candidate identity list required')
    names = set()
    for a in e["assets"]:
        relative_name(a.get("name"))
        if a["name"] in names or a.get("role") not in {"rgb", "video_frame", "metadata", "allowed_reference"}:
            raise ContractError("Duplicate or disallowed input asset")
        names.add(a["name"])
        source = Path(a["source"])
        if any(p.is_symlink() for p in (source, *source.parents)):
            raise ContractError("Input sources cannot traverse symlinks")
        if not source.is_file() or source.stat().st_size > 100_000_000:
            raise ContractError("Input source missing or too large")
        if file_hash(source) != a.get("sha256"):
            raise ContractError("Input hash mismatch")
    canonical(e)
    return e
