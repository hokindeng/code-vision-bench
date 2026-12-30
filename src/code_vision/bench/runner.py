"""Inspect-native Agent execution over the durable video trial queue."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import time
import uuid

from inspect_ai import Task, eval_async
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import Sample as InspectSample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    ContentImage,
    ContentText,
    GenerateConfig,
    execute_tools,
    get_model,
)
from inspect_ai.solver import solver
from inspect_ai.tool import Tool, ToolError, ToolResult, tool

from .campaign import controller_lock, open_campaign
from .common import Invalid, LimitReached, NeedsReview, canonical, write_json
from .ledger import TERMINAL
from .provider import AdmissionGate, GATES, TRIALS, reconcile
from .trial import CpuPool, Trial, run_trusted_io


PROMPT = """Solve the complete video task using your own visual reasoning and a Python program.
You may use NumPy, SciPy, Pillow, OpenCV and the Python standard library. No learned vision
model, additional language model, network, package installation, hidden annotations,
or other trial's artifacts are available. Do not infer missing GT from file names.
The execute tool runs your complete program. Read input.json under the AVB_INPUT
environment variable; write prediction.json and numeric arrays under AVB_WORK.
The task card specifies coordinates, timestamps, units and complete output coverage.
For causal tasks your program is invoked on one frame at a time. Only the current
frame is mounted; save required state in AVB_WORK. A valid prediction commits that
frame irrevocably before revealing the next. The same program continues until the
timeline completes or a format/execution error occurs. A later revision cannot
change previously committed predictions. For offline tasks all protocol frames
are available to code. You may inspect allowed input frames and your PNG previews.
Format checks provide no ground truth or benchmark score. Make exactly one tool
call at a time. Once your full prediction is valid, use submit. All requests,
images, code execution and failures count against the stated fixed limits.
code_wall_seconds bounds the sum of isolated program invocations per execute;
trusted staging and receipt work still count toward episode_wall_seconds.
The task card is a summary: read AVB_INPUT/input.json for every permitted frame
record and all task inputs. No video frames are removed from that code input.
max_images_per_request is the total image capacity of the full conversation,
including the initial images, repeated observations and your generated previews.
Use code to process the complete video even when you view only a few frames.
"""


def content_for(result):
    plain = {k: v for k, v in result.items() if k != "images"}
    if "tool_error" in plain:
        raise ToolError(plain["tool_error"])
    parts = [ContentText(text=canonical(plain))]
    for item in result.get("images", []):
        parts.append(ContentText(text=canonical({k: v for k, v in item.items() if k != "image"})))
        parts.append(ContentImage(image=item["image"], detail="high"))
    return parts


@tool(name="observe", parallel=False, max_output=0)
def observe_tool(trial_key: str) -> Tool:
    async def observe(frames: list[int]) -> ToolResult:
        """View allowed input frames, respecting the causal reveal boundary.

        Args:
          frames: Distinct zero-based frame indices to observe.
        """
        return content_for(await TRIALS[trial_key].invoke("observe", frames=frames))

    return observe


@tool(name="execute", parallel=False, max_output=0)
def execute_tool(trial_key: str) -> Tool:
    async def execute(code: str) -> ToolResult:
        """Execute a bounded Python program and validate its complete numeric output.

        Args:
          code: Complete Python source, reading AVB_INPUT and writing AVB_WORK.
        """
        return content_for(await TRIALS[trial_key].invoke("execute", code=code))

    return execute


@tool(name="view_files", parallel=False, max_output=0)
def view_tool(trial_key: str) -> Tool:
    async def view_files(paths: list[str]) -> ToolResult:
        """Inspect PNG/JPEG previews produced by this trial's latest completed program.

        Args:
          paths: One to four relative PNG/JPEG paths in the generated workspace.
        """
        return content_for(await TRIALS[trial_key].invoke("view_files", paths=paths))

    return view_files


@tool(name="submit", parallel=False, max_output=0)
def submit_tool(trial_key: str) -> Tool:
    async def submit() -> ToolResult:
        """Seal the complete validated prediction, receiving no quality feedback."""
        return content_for(await TRIALS[trial_key].invoke("submit"))

    return submit


@solver
def video_solver(trial_key: str):
    async def solve(state, generate):
        trial = TRIALS[trial_key]
        ledger = trial.ledger
        if not ledger.claim(trial.job, trial.owner):
            state.completed = True
            return state

        async def heartbeat():
            while True:
                await asyncio.sleep(trial.limits["lease_seconds"] / 3)
                if not await run_trusted_io(ledger.heartbeat, trial.job, trial.owner):
                    return

        pulse = asyncio.create_task(heartbeat())
        try:
            # Submission survived but the controller crashed before job completion.
            if (trial.root / "submission-seal.json").is_file():
                await run_trusted_io(trial.verify_submission)
                ledger.finish(trial.job, trial.owner, "completed", {"recovered_submission": True})
                state.completed = True
                return state
            # Load only active trials, not hundreds of video/image contexts at
            # once. Source validation precedes this trial's first model call.
            try:
                await run_trusted_io(trial.sample.verify)
            except (Invalid, OSError):
                ledger.block("Frozen public input identity failed verification")
                raise NeedsReview("Frozen public input identity failed verification") from None
            initial = await run_trusted_io(trial.initial_message)
            if trial.config.get("agent_system") == "codex-cli":
                from .codex_adapter import run_codex_trial

                await run_codex_trial(trial)
                await run_trusted_io(trial.verify_submission)
                ledger.finish(
                    trial.job,
                    trial.owner,
                    "completed",
                    {"submission": "trials/" + trial.job + "/submission-seal.json", "agent_system": "codex-cli"},
                )
                state.completed = True
                return state
            state.messages = [
                ChatMessageUser(
                    content=content_for(
                        {
                            "task": initial["task"],
                            "limits": trial.limits,
                            "remaining_context_image_slots": trial.limits["max_images_per_request"]
                            - len(initial["images"]),
                            "images": initial["images"],
                        }
                    )
                )
            ]
            model = get_model(
                "avb/" + trial.config["provider"]["model"],
                memoize=False,
                trial_key=trial_key,
                config=GenerateConfig(
                    max_retries=0,
                    max_tokens=trial.limits["request_output_token_limit"],
                    timeout=trial.limits["request_wall_seconds"],
                    max_connections=trial.limits["api_concurrency"],
                    parallel_tool_calls=False,
                    cache=False,
                ),
            )
            if trial.definition["arm"] == "one_pass":
                state.messages.insert(
                    0,
                    ChatMessageSystem(
                        content=PROMPT
                        + "\nThis is the one-pass arm: call execute exactly once with the complete program; no model revision follows."
                    ),
                )
                tools = [execute_tool(trial_key)]
                state.output = await model.generate(state.messages, tools=tools, tool_choice="any", cache=False)
                state.messages.append(state.output.message)
                calls = state.output.message.tool_calls or []
                if len(calls) != 1 or calls[0].function != "execute":
                    raise Invalid("One-pass output must be one complete execute call")
                if calls[0].parse_error:
                    raise Invalid("One-pass execute arguments were incomplete or invalid; no code was executed")
                outcome = await execute_tools(state.messages, tools, max_output=0)
                state.messages.extend(outcome.messages)
                result = await trial.invoke("submit")
                if result.get("tool_error"):
                    raise Invalid(result["tool_error"])
            else:
                agent = react(
                    prompt=AgentPrompt(instructions=PROMPT, assistant_prompt=None, handoff_prompt=None),
                    tools=[observe_tool(trial_key), execute_tool(trial_key), view_tool(trial_key)],
                    model=model,
                    attempts=1,
                    submit=AgentSubmit(tool=submit_tool(trial_key)),
                    retry_refusals=0,
                    compaction=None,
                    truncation="disabled",
                )
                state = await as_solver(agent)(state, generate)
            await run_trusted_io(trial.verify_submission)
            ledger.finish(
                trial.job, trial.owner, "completed", {"submission": "trials/" + trial.job + "/submission-seal.json"}
            )
        except LimitReached as error:
            terminal = (
                "deadline_exceeded"
                if "wall" in str(error).lower() or "deadline" in str(error).lower()
                else "budget_exhausted"
            )
            ledger.finish(trial.job, trial.owner, terminal, detail=str(error))
            raise
        except NeedsReview as error:
            if not ledger.blocked():
                ledger.block(str(error))
            ledger.finish(trial.job, trial.owner, "failed", detail="needs_review: " + str(error))
            raise
        except asyncio.CancelledError:
            # No reset or automatic retry; next start reconciles raw receipts.
            raise
        except Exception as error:
            ledger.finish(trial.job, trial.owner, "failed", detail=type(error).__name__ + ": " + str(error)[:1000])
            raise
        finally:
            pulse.cancel()
            with suppress(asyncio.CancelledError):
                await pulse
        state.completed = True
        return state

    return solve


async def run_async(root):
    root = Path(root).resolve()
    with controller_lock(root):
        locked, ledger, samples = open_campaign(root, verify_inputs=False, execution=True)
        recovered = reconcile(ledger)
        if ledger.blocked():
            return {**ledger.summary(), "recovery": recovered}
        pool = CpuPool(locked["config"]["limits"]["cpu_concurrency"])
        # Holding the OS lock proves that an earlier controller has exited.
        # Its abandoned requests were reconciled above before leases are released.
        with ledger.store.tx() as c:
            c.execute(
                "UPDATE jobs SET state='queued',owner=NULL,lease_until=NULL WHERE batch=? AND state='running'",
                (ledger.campaign,),
            )
        owner = "controller-" + uuid.uuid4().hex
        GATES[ledger.campaign] = AdmissionGate(ledger)
        tasks, registered = [], []
        for row in ledger.store.jobs(ledger.campaign):
            if row["state"] in TERMINAL:
                continue
            definition = json.loads(row["definition"])
            sample = samples[definition["sample_id"]]
            trial = Trial(root, ledger, row["id"], owner, sample, pool)
            TRIALS[row["id"]] = trial
            registered.append(row["id"])
            model = get_model(
                "avb/" + trial.config["provider"]["model"],
                memoize=False,
                trial_key=row["id"],
                config=GenerateConfig(
                    max_retries=0, max_tokens=trial.limits["request_output_token_limit"], cache=False
                ),
            )
            tasks.append(
                Task(
                    dataset=[
                        InspectSample(
                            input="Frozen public input is materialized by the video solver before its first model request.",
                            id=row["id"],
                            metadata={
                                "task_id": definition["task_id"],
                                "arm": definition["arm"],
                                "sample_sha256": sample.sha256,
                                "synthetic": sample.manifest["synthetic"],
                            },
                        )
                    ],
                    model=model,
                    solver=video_solver(row["id"]),
                    scorer=None,
                    name="avb_" + row["id"][:20],
                    version=1,
                    time_limit=trial.limits["episode_wall_seconds"],
                    fail_on_error=False,
                    metadata={"campaign": ledger.campaign, "source_revision": trial.config["code_revision"]},
                )
            )
        logs = []
        try:
            if tasks:
                logs = await eval_async(
                    tasks,
                    retry_on_error=0,
                    score=False,
                    fail_on_error=False,
                    max_tasks=locked["config"]["limits"]["api_concurrency"],
                    max_samples=locked["config"]["limits"]["api_concurrency"],
                    log_dir=str(root / "inspect-logs"),
                    log_format="eval",
                    log_images=True,
                    log_model_api=False,
                    log_realtime=True,
                    notification=False,
                    ctl_server=False,
                    checkpoint=False,
                    max_retries=0,
                )
        finally:
            for job in registered:
                TRIALS.pop(job, None)
            GATES.pop(ledger.campaign, None)
        # A framework-level timeout must still remain in the planned denominator.
        for row in ledger.store.jobs(ledger.campaign):
            if row["state"] == "running" and row["owner"] == owner:
                pending = [x for x in ledger.store.attempts(row["id"]) if x["state"] in {"inflight", "uncertain"}]
                if pending:
                    ledger.uncertain(pending[0], "Accounting: framework exited with an unresolved model request")
                else:
                    ledger.finish(row["id"], owner, "failed", detail="Inspect ended before a complete submission")
        result = {
            **ledger.summary(),
            "recovery": recovered,
            "inspect_log_count": len(logs),
            "real_model_requests": 0
            if locked["config"]["provider"]["kind"] == "fixture"
            else ledger.summary()["usage"]["agent_calls"],
        }
        write_json(root / "latest-status.json", result)
        write_json(root / "controller-receipts" / f"{time.time_ns()}.json", result, immutable=True)
        return result
