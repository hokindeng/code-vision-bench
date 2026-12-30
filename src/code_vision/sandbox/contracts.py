"""Errors, budget arithmetic and safe file access shared by the sandbox modules."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import stat


class ContractError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class ResourceBusy(RuntimeError):
    pass


RESOURCES = ("agent_calls", "code_calls", "image_views", "vision_calls", "input_tokens", "output_tokens", "usd_micros")
MAX_CODE_FILE_BYTES = 96_000_000


def validate_code_file_limit(value):
    if type(value) is not int or not 2_097_152 <= value <= MAX_CODE_FILE_BYTES:
        raise ContractError("Code file limit must be explicitly bounded at 2–96 MB")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def amounts(value):
    if not isinstance(value, dict) or set(value) - set(RESOURCES):
        raise ContractError("Unknown budget resource")
    out = {k: value.get(k, 0) for k in RESOURCES}
    if any(type(v) is not int or v < 0 for v in out.values()):
        raise ContractError("Budgets must be nonnegative integers")
    return out


def configured_arms(config):
    return ("F", "O", "V") if config["arm"] == "FOV" else (config["arm"],)


def episode_arm(config, definition):
    arm = definition.get("execution_arm", config["arm"])
    if arm not in configured_arms(config):
        raise ContractError("Job arm is not enabled in this batch")
    return arm


def episode_limits(config, definition):
    """Budget of one episode. Arm F makes no model call, arm O at most one.

    The benchmark runner records every job as arm C, which keeps the full budget.
    """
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
