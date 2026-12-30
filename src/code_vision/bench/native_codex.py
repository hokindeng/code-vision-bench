"""Official native workspace tools; host additions only validate and seal."""

from __future__ import annotations
import asyncio
import os
from pathlib import Path
import time

from .common import (
    Invalid,
    LimitReached,
    NeedsReview,
    atomic_write,
    canonical,
    digest,
    file_hash,
    inside,
    tree_manifest,
    write_json,
)
from .codex_runtime import prepare_client, run_client
from .provider import MeteredModelAPI
from .tasks import validate_prediction
from .trial import run_trusted_io

PROMPT = """Complete the entire video perception task described below.
Use your native Codex shell, file editing, Python execution and image-viewing tools.
The full legal input manifest is /task/input.json, and frame paths in it are relative to /task.
Your persistent working directory is /work. Write prediction.json and referenced numeric
arrays there. You may use Python, NumPy, SciPy, Pillow and OpenCV, classical algorithms,
input images and your own previews. No learned vision models, other language models,
network, package installation, hidden labels, other trials or expert outputs are available.
Process the complete required timeline and all queries; the initial pictures are only previews.
You may inspect, run, test, and revise your program using the native tools. The avb validate
tool checks format and complete coverage only, never answer quality. Once valid, call avb
submit to seal the full prediction and finish. Do not provide only a prose answer.
First produce a complete, format-valid end-to-end candidate for the entire required
timeline, using your own chosen method. Then improve it if resources permit. Do not
spend the whole session exploring methods without creating a complete deliverable.
Read /task/budget.json before further exploration. It gives the actual accounted
estimate, remaining episode allowance, and the last conservative next-request
reservation. Keep enough headroom for validation and submission; a reservation is
larger than the final settled charge and must fit before another request can run.
Keep enough time and API budget for final validation and submission. Every model request
and repeated image in its context is charged; native shell commands do not themselves
require additional model calls. The final output is scored later, after the batch is sealed.
The complete input stays on disk throughout the session, including after native history
compaction. Store useful measurements and program state in /work. Inspect compact
previews or crops when useful instead of repeatedly attaching large image grids;
image history has a separate provider media budget as well as the token budget.
"""


def validate_work(trial, work):
    files = tree_manifest(work)
    if sum(x["bytes"] for x in files.values()) > trial.limits["work_bytes"]:
        raise LimitReached("Native work directory exceeds the explicit byte limit")
    if getattr(trial, "native_causal_stream", None):
        trial.native_causal_stream.verify(work)
    return validate_prediction(trial.sample.manifest, work, max_bytes=trial.limits["code_file_bytes"])


def seal_work(trial, work):
    valid = validate_work(trial, work)
    target = trial.root / "submission"
    target.mkdir(mode=0o700, exist_ok=True)
    for name in valid["files"]:
        atomic_write(target / name, inside(work, name).read_bytes(), immutable=True)
    validate_prediction(trial.sample.manifest, target, max_bytes=trial.limits["code_file_bytes"])
    seal = {
        "job": trial.job,
        "sample_sha256": trial.sample.sha256,
        "code_revision": trial.config["code_revision"],
        "files": tree_manifest(target),
    }
    if getattr(trial, "native_causal_stream", None):
        seal["causal_stream"] = trial.native_causal_stream.verify(work)
    write_json(trial.root / "submission-seal.json", seal, immutable=True)
    return {"submitted": True, "submission_sha256": digest(seal), "quality_feedback": None}


async def run_native_trial(trial):
    if trial.config["mode"] == "formal":
        # Recheck admission even if a caller bypasses the normal runner entry.
        # This happens before creating the client or making any model request.
        from .native_formal import sha

        if not sha(trial.config.get("native_formal_release_sha256")):
            raise Invalid("Native formal execution has no accepted qualification release")
        from .campaign import open_campaign

        locked, _, _ = open_campaign(trial.root.parent.parent, execution=True, load_samples=False)
        if locked["config"] != trial.config:
            raise Invalid("Native trial differs from its accepted formal campaign")
    from .codex_adapter import normalize_payload

    runtime = trial.config["codex_runtime"]
    binary = Path(os.environ.get(runtime["binary_env"], "")).resolve()
    if (
        not binary.is_file()
        or file_hash(binary) != runtime["binary_sha256"]
        or file_hash(binary.with_name("codex-code-mode-host")) != runtime["host_sha256"]
    ):
        raise Invalid("Native Codex binary identity differs")
    directory = trial.root / "codex"
    initial = await run_trusted_io(trial.initial_message)
    # Stage the small manifest and empty public mount points after creating
    # the client directory, before any process or paid request is launched.
    instructions = PROMPT
    if trial.causal:
        instructions = instructions.replace(
            "Process the complete required timeline and all queries; the initial pictures are only previews.",
            "This is a causal online task. Only frame zero is initially visible. Future RGB and timestamps are unavailable until the current prediction is irreversibly committed. "
            "Write and execute your own persistent Python program with native shell tools. Add /input to sys.path and import current, commit from native_stream. "
            "current() reads the current public input manifest. Process its current frame, then call commit(current_frame, prediction_dict), which validates and seals only that frame before revealing the next. "
            "Use a loop until frames is empty. You may preserve state, inspect revealed frames, and revise your program after errors, but past predictions cannot change. "
            "No extra model request is required per frame. The final commit assembles your exact committed rows into /work/prediction.json. "
            "After all frames, use the native avb validate and submit tools. The stream helper does not generate predictions, execute algorithms, or reveal quality feedback.",
        )
    prompt = (
        instructions
        + "\n"
        + canonical(
            {
                "task": initial["task"],
                "limits": trial.limits,
                "initial_observations": [{k: v for k, v in item.items() if k != "image"} for item in initial["images"]],
            }
        )
    )
    if trial.config.get("native_compatibility_instructions"):
        prompt += "\n" + trial.config["native_compatibility_instructions"]
    one_pass = trial.definition["arm"] == "one_pass"
    if one_pass:
        prompt += "\nThis is the one-pass control: exactly ONE model response is permitted. In that response, produce a complete native code-mode program that writes and runs your full solution, waits for execution to finish using native process tools as needed, then calls tools.mcp__avb__validate({}) and tools.mcp__avb__submit({}) in the SAME functions.exec program. You may use loops and general libraries inside that program, but there is no second model turn to inspect, revise, or finish. Process all required input frames and queries; causal inputs still use the commit stream. Do not spend the sole response only listing files or planning."
    prepare_client(
        directory,
        binary=binary,
        model_alias=runtime["model_alias"],
        prompt=prompt,
        images=[x["image"] for x in initial["images"]],
        native_input={"temporal_access": "causal" if trial.causal else "offline", "mounts": []},
    )
    if trial.causal:
        from .native_causal import CausalStream

        trial.native_causal_stream = await run_trusted_io(CausalStream, trial, directory)
        mounts = []
    else:
        _, mounts = await run_trusted_io(trial.sample.stage_readonly, directory / "task")
    # Immutable client config is prepared once; input mounts are passed via
    # a separate immutable task binding read by the runtime command builder.
    write_json(directory / "inputs/native-mounts.json", {"mounts": mounts}, immutable=True)
    done = asyncio.Event()
    model = MeteredModelAPI(trial.config["provider"]["model"], trial_key=trial.job)
    last_reservation = None

    def update_budget():
        used = trial.ledger.job_usage(trial.job)
        write_json(
            directory / "task/budget.json",
            {
                "accounted_estimate_usd": used["usd_micros"] / 1_000_000,
                "episode_cap_usd": trial.limits["episode_usd_micros"] / 1_000_000,
                "remaining_allowance_usd": max(0, trial.limits["episode_usd_micros"] - used["usd_micros"]) / 1_000_000,
                "last_conservative_request_reservation_usd": last_reservation,
                "completed_model_requests": used["agent_calls"],
                "maximum_model_requests": trial.limits["max_requests_per_episode"],
                "episode_deadline_epoch": min(
                    trial.config["deadline_epoch"],
                    trial.ledger.row(trial.job)["started"] + trial.limits["episode_wall_seconds"],
                ),
                "prices_are_estimates_not_invoice": True,
            },
        )

    await run_trusted_io(update_budget)

    async def handle(value):
        nonlocal last_reservation
        trial.ledger.check_active(trial.job, trial.owner)
        if value["method"] == "causal":
            if not trial.causal or set(value) != {"method", "frame", "prediction"}:
                raise Invalid("Causal commits require the exact current task interface")
            try:
                return await run_trusted_io(trial.native_causal_stream.commit, value["frame"], value["prediction"])
            except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
                return {"tool_error": str(error)[:1000], "quality_feedback": None}
        if value["method"] == "tool":
            if (
                set(value) != {"method", "name", "arguments"}
                or value["name"] not in {"validate", "submit"}
                or value["arguments"] != {}
            ):
                raise Invalid("Only format validation and final sealing are host task tools")
            key, previous = trial._operation("native_" + value["name"], {})
            try:
                if value["name"] == "validate":
                    valid = await run_trusted_io(validate_work, trial, directory / "work")
                    result = {"valid": True, "files": valid["files"], "quality_feedback": None}
                else:
                    result = await run_trusted_io(seal_work, trial, directory / "work")
                    await run_trusted_io(trial.verify_submission)
                    done.set()
            except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
                result = {"tool_error": str(error)[:1000], "quality_feedback": None}
            trial.ledger.complete_operation(trial.job, key, result)
            return result
        if set(value) != {"method", "payload"}:
            raise Invalid("Unexpected native Codex model request fields")
        if one_pass and trial.model_step >= 1:
            raise LimitReached("The frozen one-pass arm permits one model response only")
        raw = value["payload"]
        payload = normalize_payload(
            raw,
            model_alias=runtime["model_alias"],
            service_model=trial.config["provider"]["model"],
            output_tokens=trial.limits["request_output_token_limit"],
            reasoning_effort=trial.config["generation"]["reasoning_effort"],
        )
        write_json(directory / "client-requests" / (str(trial.model_step).zfill(4) + ".json"), raw, immutable=True)
        from .provider import input_bound, reasoning_replay_index, quote

        bound, _ = input_bound(
            payload, trial.limits["image_token_reserve"], reasoning_replay_index((trial.root / "requests").glob("*"))
        )
        last_reservation = quote(bound, trial.limits["request_output_token_limit"], trial.config["pricing"]) / 1_000_000
        await run_trusted_io(update_budget)
        result = await model.generate_payload(payload, raw_result=True)
        await run_trusted_io(update_budget)
        return result

    remaining = min(
        trial.config["deadline_epoch"] - time.time(),
        trial.limits["episode_wall_seconds"] - (time.time() - trial.ledger.row(trial.job)["started"]),
    )
    if remaining <= 0:
        raise LimitReached("Native Codex episode deadline reached before launch")
    result = await run_client(
        directory,
        binary=binary,
        handler=handle,
        seconds=remaining,
        submitted=done,
        maximum_artifact_bytes=trial.limits["trial_artifact_bytes"],
    )
    if result["timed_out"]:
        raise LimitReached("Native Codex episode wall limit reached")
    if not done.is_set():
        if "LimitReached" in result["bridge_error_types"]:
            raise LimitReached("Native Codex request or resource budget reached")
        if "NeedsReview" in result["bridge_error_types"]:
            raise NeedsReview("Native Codex original model receipt requires reconciliation")
        raise Invalid("Native Codex exited without a complete valid submission")
    return result
