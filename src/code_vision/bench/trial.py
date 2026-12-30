"""Video-specific tools hosted by Inspect, with deterministic replay receipts."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import shutil
import threading
import time
import uuid

from PIL import Image

from .common import (
    Invalid,
    LimitReached,
    atomic_write,
    canonical,
    digest,
    file_hash,
    inside,
    load_json,
    tree_manifest,
    write_json,
)
from .isolation import IsolatedPython
from .tasks import TASKS, validate_prediction


async def run_trusted_io(function, *args):
    """Keep durable file work off the lease/event loop, including on cancellation."""
    running = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        # The caller must not release its lease or reuse private state while
        # a trusted writer is still finishing the original operation.
        try:
            await asyncio.shield(running)
        except Exception:
            pass
        raise


def image_content(sample, index):
    frame = sample.manifest["frames"][index]
    path = inside(sample.root, frame["path"])
    if file_hash(path) != frame["sha256"]:
        raise Invalid("Observed frame identity changed")
    with Image.open(path) as source:
        im = source.convert("RGB")
        im.thumbnail((768, 768))
        data = io.BytesIO()
        im.save(data, format="PNG")
    raw = data.getvalue()
    return {
        "frame": index,
        "source_sha256": frame["sha256"],
        "view_sha256": __import__("hashlib").sha256(raw).hexdigest(),
        "image": "data:image/png;base64," + base64.b64encode(raw).decode(),
    }


class CpuPool:
    def __init__(self, count, cores_per_slot=2):
        available = sorted(__import__("os").sched_getaffinity(0))
        if count * cores_per_slot > len(available):
            raise Invalid("Local CPU concurrency exceeds available cores; configure remote workers")
        self.queue = asyncio.Queue()
        for i in range(count):
            self.queue.put_nowait(available[i * cores_per_slot : (i + 1) * cores_per_slot])


class Trial:
    def __init__(self, root, ledger, job, owner, sample, cpu_pool):
        self.root = Path(root) / "trials" / job
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ledger, self.job, self.owner = ledger, job, owner
        self.sample, self.cpu_pool = sample, cpu_pool
        self.config = ledger.config
        self.limits = self.config["limits"]
        self.definition = json.loads(ledger.row(job)["definition"])
        self.model_step = 0
        self.tool_step = 0
        self.executor = IsolatedPython(self.limits)
        self.cancel_execution = threading.Event()
        self.input_mounts = []
        from .workspace_snapshot import WorkspaceStore

        self.workspace_store = WorkspaceStore(self.root / "causal-objects")

    @property
    def compact_causal(self):
        return self.config.get("causal_workspace_storage", "directories") == "chunked-zlib-v1"

    def _verify_causal_workspace(self, frame_root, receipt):
        work = frame_root / "work"
        if self.compact_causal:
            snapshot = self.workspace_store.verify(
                frame_root / "workspace-snapshot.json", receipt["workspace_snapshot_sha256"]
            )
            if snapshot["workspace_sha256"] != receipt["workspace_sha256"]:
                raise Invalid("Past causal workspace changed")
        if (not self.compact_causal or work.exists()) and digest(tree_manifest(work)) != receipt["workspace_sha256"]:
            raise Invalid("Past causal workspace changed")

    def _restore_causal_workspace(self, frame_root):
        receipt = load_json(frame_root / "commit.json")
        self._verify_causal_workspace(frame_root, receipt)
        work = frame_root / "work"
        if not work.exists():
            self.workspace_store.restore(
                frame_root / "workspace-snapshot.json", receipt["workspace_snapshot_sha256"], work
            )
        return work

    @property
    def causal(self):
        return TASKS[self.sample.manifest["task_id"]].temporal_access == "causal"

    def cursor(self):
        if not self.causal:
            return None
        i = 0
        while (self.root / "causal" / str(i) / "commit.json").is_file():
            receipt = load_json(self.root / "causal" / str(i) / "commit.json")
            if receipt["frame"] != i or receipt["sample_sha256"] != self.sample.sha256:
                raise Invalid("Committed causal prefix identity changed")
            if file_hash(self.root / "causal" / str(i) / "prediction.json") != receipt["prediction_sha256"]:
                raise Invalid("Past causal prediction changed")
            self._verify_causal_workspace(self.root / "causal" / str(i), receipt)
            i += 1
        return i

    def initial_message(self):
        path = self.root / "initial-message.json"
        if path.exists():
            return load_json(path)
        count = len(self.sample.manifest["frames"])
        indices = (
            [0]
            if self.causal or count == 1
            else sorted({round(i * (count - 1) / (min(count, 4) - 1)) for i in range(min(count, 4))})
        )
        view = self.sample.task_card(0 if self.causal else None)
        message = {
            "task": view,
            "images": [image_content(self.sample, i) for i in indices],
            "sample_sha256": self.sample.sha256,
        }
        write_json(path, message, immutable=True)
        return message

    def _operation(self, name, arguments):
        key = name + ":" + str(self.tool_step)
        self.tool_step += 1
        identity = digest({"sample": self.sample.sha256, "tool": name, "arguments": arguments})
        operation = self.ledger.operation(self.job, key, identity)
        return key, operation

    async def invoke(self, name, **arguments):
        """Persist format errors too, so replay never turns an old failure into success."""
        key, old = self._operation("call", {"name": name, "arguments": arguments})
        if old["state"] == "done":
            saved = json.loads(old["result"])
            self.tool_step = saved["next_tool_step"]
            result = saved["result"]
            if name == "submit" and not result.get("tool_error"):
                await run_trusted_io(self.verify_submission)
            if name == "execute" and result.get("valid"):
                if self.causal:
                    await run_trusted_io(self.cursor)
                elif (
                    digest(await run_trusted_io(tree_manifest, self.root / result["work"]))
                    != result["workspace_sha256"]
                ):
                    raise Invalid("Cached tool output changed")
            return result
        try:
            result = await getattr(self, name)(**arguments)
        except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
            result = {"tool_error": str(error)[:1000] if isinstance(error, Invalid) else type(error).__name__}
        self.ledger.complete_operation(self.job, key, {"next_tool_step": self.tool_step, "result": result})
        return result

    async def observe(self, frames):
        return await run_trusted_io(self._observe, frames)

    def _observe(self, frames):
        key, old = self._operation("observe", {"frames": frames})
        if old["state"] == "done":
            return json.loads(old["result"])
        self.ledger.check_active(self.job, self.owner)
        cursor = self.cursor()
        allowed = self.sample.observed_frames(frames, cursor)
        if len(allowed) > self.limits["max_images_per_request"]:
            raise Invalid("Observation image limit exceeded")
        self._admit_images(len(allowed))
        previous = {x["frame"] for x in self.initial_message()["images"]}
        with self.ledger.store.connect() as c:
            for row in c.execute(
                "SELECT result FROM avb_operations WHERE job=? AND key LIKE 'observe:%' AND state='done'", (self.job,)
            ):
                previous.update(x["frame"] for x in json.loads(row[0])["images"])
        if len(previous | set(frames)) > self.limits["max_observed_frames"]:
            raise LimitReached("Distinct observed-frame budget reached")
        result = {
            "cursor": cursor,
            "images": [image_content(self.sample, x["index"]) for x in allowed],
            "remaining_context_image_slots": self._remaining_image_slots() - len(allowed),
        }
        self.ledger.complete_operation(self.job, key, result)
        return result

    async def view_files(self, paths):
        """Allow bounded PNG/JPEG previews created in this trial, never arbitrary files."""
        return await run_trusted_io(self._view_files, paths)

    def _view_files(self, paths):
        if not isinstance(paths, list) or not paths or not all(isinstance(x, str) for x in paths) or len(paths) > 4:
            raise Invalid("One to four relative image paths required")
        key, old = self._operation("view_files", {"paths": paths})
        if old["state"] == "done":
            return json.loads(old["result"])
        self.ledger.check_active(self.job, self.owner)
        self._admit_images(len(paths))
        if self.causal:
            cursor = self.cursor()
            frame_root = self.root / "causal" / str(max(0, cursor - 1))
            work = self._restore_causal_workspace(frame_root) if self.compact_causal and cursor else frame_root / "work"
        else:
            work = self._last_offline_work(require_valid=False)
        if work is None or not work.is_dir():
            raise Invalid("No completed workspace to inspect")
        images = []
        for name in paths:
            path = inside(work, name)
            if path.stat().st_size > 10_000_000:
                raise Invalid("Preview image is too large")
            with Image.open(path) as source:
                if source.format not in {"PNG", "JPEG"} or source.width * source.height > 16_000_000:
                    raise Invalid("Only bounded PNG/JPEG previews are accepted")
                im = source.convert("RGB")
                im.thumbnail((768, 768))
                out = io.BytesIO()
                im.save(out, format="PNG")
            raw = out.getvalue()
            images.append(
                {
                    "path": name,
                    "source_sha256": file_hash(path),
                    "view_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                    "image": "data:image/png;base64," + base64.b64encode(raw).decode(),
                }
            )
        result = {
            "images": images,
            "quality_feedback": None,
            "remaining_context_image_slots": self._remaining_image_slots() - len(images),
        }
        self.ledger.complete_operation(self.job, key, result)
        return result

    def _remaining_image_slots(self):
        # Count each presentation, including repeated frames and generated
        # previews. Only the inner completed operations contain delivered images.
        count = len(self.initial_message()["images"])
        with self.ledger.store.connect() as c:
            for row in c.execute(
                "SELECT result FROM avb_operations WHERE job=? AND state='done' AND (key LIKE 'observe:%' OR key LIKE 'view_files:%')",
                (self.job,),
            ):
                count += len(json.loads(row[0]).get("images", []))
        return self.limits["max_images_per_request"] - count

    def _admit_images(self, count):
        remaining = self._remaining_image_slots()
        if count > remaining:
            # A recoverable tool error before delivering any images. The model
            # can choose fewer images or execute code over the complete input.
            raise Invalid(
                f"Only {remaining} additional image presentations fit the full conversation. Request fewer images or execute code; no images were delivered."
            )

    def _copy_work(self, source, destination):
        destination = Path(destination)
        if destination.exists():
            # Only the current, uncommitted operation's private scratch directory.
            if self.root not in destination.resolve().parents:
                raise Invalid("Scratch path escaped trial")
            shutil.rmtree(destination)
        if source is None:
            destination.mkdir(parents=True, mode=0o700)
        else:
            files = tree_manifest(source)
            if sum(v["bytes"] for v in files.values()) > self.limits["work_bytes"]:
                raise Invalid("Prior workspace exceeded its limit")
            shutil.copytree(source, destination)
        prediction = destination / "prediction.json"
        if prediction.exists():
            prediction.unlink()

    def _last_offline_work(self, require_valid=True):
        with self.ledger.store.connect() as c:
            rows = c.execute(
                "SELECT result FROM avb_operations WHERE job=? AND key LIKE 'execute:%' AND state='done' ORDER BY rowid DESC",
                (self.job,),
            ).fetchall()
        for row in rows:
            result = json.loads(row[0])
            if result.get("workspace_sha256") and (result.get("valid") or not require_valid):
                p = self.root / result["work"]
                if digest(tree_manifest(p)) != result["workspace_sha256"]:
                    raise Invalid("Cached execution workspace changed")
                return p
        return None

    def _execute_offline(self, key, code, cpus):
        readonly = self.config.get("input_staging", "copy") == "readonly_frames"
        self._disk_gate(
            staging_bytes=0
            if readonly
            else sum(inside(self.sample.root, f["path"]).stat().st_size for f in self.sample.manifest["frames"])
        )
        inputs = self.root / "public-input"
        if readonly:
            _, self.input_mounts = self.sample.stage_readonly(inputs)
        else:
            self.sample.stage(inputs)
            self.input_mounts = []
        work = self.root / "operations" / key.replace(":", "-") / "work"
        self._copy_work(self._last_offline_work(require_valid=False), work)
        atomic_write(work / "program.py", code)
        result = self._run_code(key, None, inputs, work, self._remaining_code(), cpus)
        result.update({"valid": False, "work": work.relative_to(self.root).as_posix(), "execution_count": 1})
        if result["returncode"] == 0:
            try:
                valid = validate_prediction(self.sample.manifest, work, max_bytes=self.limits["code_file_bytes"])
                result.update({"valid": True, "files": valid["files"], "workspace_sha256": digest(tree_manifest(work))})
            except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
                result["format_error"] = str(error)[:1000]
        return result

    def _remaining_code(self):
        row = self.ledger.row(self.job)
        return min(
            self.limits["code_wall_seconds"],
            self.config["deadline_epoch"] - time.time(),
            self.limits["episode_wall_seconds"] - (time.time() - row["started"]),
        )

    def _run_code(self, operation, frame, inputs, work, seconds, cpus):
        # Independent of scratch work: a re-execution after an interruption must
        # not overwrite the earlier invocation's cost or failure evidence.
        invocation = self.root / "code-executions" / uuid.uuid4().hex
        write_json(
            invocation / "request.json",
            {
                "operation": operation,
                "frame": frame,
                "sample_sha256": self.sample.sha256,
                "program_sha256": file_hash(work / "program.py"),
                "input_manifest_sha256": file_hash(inputs / "input.json"),
                "input_mounts_sha256": digest(self.input_mounts),
                "timeout_seconds": seconds,
                "started_epoch": time.time(),
                "cpu_cores": list(cpus),
            },
            immutable=True,
        )
        started = time.monotonic()
        try:
            result = self.executor.execute(
                inputs, work, timeout=seconds, cpus=cpus, cancel=self.cancel_execution, input_mounts=self.input_mounts
            )
        except Exception as error:
            write_json(
                invocation / "result.json",
                {"returncode": None, "error_type": type(error).__name__, "wall_seconds": time.monotonic() - started},
                immutable=True,
            )
            raise
        write_json(invocation / "result.json", result, immutable=True)
        self._last_invocation_bytes = self._artifact_bytes(invocation)
        return result

    @staticmethod
    def _artifact_bytes(root):
        return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file() and not p.is_symlink())

    def _disk_gate(self, staging_bytes=0, *, known_used_bytes=None):
        # A monitored campaign/trial envelope, not a filesystem hard quota.
        reserved = self.limits["controller_min_free_bytes"] + self.limits["cpu_concurrency"] * self.limits["work_bytes"]
        if shutil.disk_usage(self.root).free < reserved + staging_bytes:
            raise LimitReached("Disk reserve cannot cover staged input and active workspaces")
        used = self._artifact_bytes(self.root) if known_used_bytes is None else known_used_bytes
        if used + staging_bytes > self.limits["trial_artifact_bytes"]:
            raise LimitReached("Complete trial artifact budget reached")

    def _execute_causal(self, key, code, cpus):
        started = time.monotonic()
        code_window = self._remaining_code()
        cursor = self.cursor()
        count = len(self.sample.manifest["frames"])
        executions = 0
        executed_seconds = 0.0
        # Only this serial tool writes this private trial tree. Count the
        # immutable prefix once, then add each new frame and invocation. A full
        # recursive scan on every frame made long causal execution quadratic.
        # Every new execute/resume rebuilds the count from actual disk bytes.
        used_bytes = self._artifact_bytes(self.root)
        while cursor < count:
            if self.cancel_execution.is_set():
                raise LimitReached("Code execution cancelled")
            self.ledger.check_active(self.job, self.owner)
            readonly = self.config.get("input_staging", "copy") == "readonly_frames"
            self._disk_gate(
                staging_bytes=0
                if readonly
                else inside(self.sample.root, self.sample.manifest["frames"][cursor]["path"]).stat().st_size,
                known_used_bytes=used_bytes,
            )
            # Match offline execution: the code allowance covers isolated
            # process time, not trusted input copying and durable bookkeeping.
            # Full elapsed time still consumes the unchanged episode deadline.
            remaining = min(self._remaining_code(), code_window - executed_seconds)
            if remaining <= 0:
                return {
                    "valid": False,
                    "cursor": cursor,
                    "format_error": "Code wall-clock budget reached",
                    "execution_count": executions,
                    "wall_seconds": time.monotonic() - started,
                    "isolated_code_seconds": executed_seconds,
                }
            frame_root = self.root / "causal" / str(cursor)
            previous_frame_bytes = self._artifact_bytes(frame_root)
            inputs = frame_root / "input"
            if readonly:
                _, self.input_mounts = self.sample.stage_readonly(inputs, cursor)
            else:
                self.sample.stage(inputs, cursor)
                self.input_mounts = []
            work = frame_root / "work"
            previous = self.root / "causal" / str(cursor - 1) / "work" if cursor else None
            retired_bytes = 0
            if self.compact_causal and previous is not None and not previous.exists():
                self._copy_work(None, work)
                receipt = load_json(previous.parent / "commit.json")
                self.workspace_store.restore(
                    previous.parent / "workspace-snapshot.json", receipt["workspace_snapshot_sha256"], work
                )
                prediction = work / "prediction.json"
                if prediction.exists():
                    prediction.unlink()
            else:
                self._copy_work(previous, work)
            if self.compact_causal and previous is not None and previous.exists():
                # The immutable snapshot is complete before any raw scratch is
                # retired. A crash can always restore the last committed frame.
                receipt = load_json(previous.parent / "commit.json")
                self._verify_causal_workspace(previous.parent, receipt)
                retired_bytes = self._artifact_bytes(previous)
                shutil.rmtree(previous)
            atomic_write(work / "program.py", code)
            result = self._run_code(key, cursor, inputs, work, remaining, cpus)
            executions += 1
            executed_seconds += result["wall_seconds"]
            write_json(frame_root / ("execution-" + key.replace(":", "-") + ".json"), result)
            result.update({"cursor": cursor, "valid": False, "execution_count": executions})
            if result["returncode"] != 0:
                return result
            try:
                valid = validate_prediction(
                    self.sample.manifest, work, frame=cursor, max_bytes=self.limits["code_file_bytes"]
                )
            except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
                result["format_error"] = str(error)[:1000]
                return result
            # Without commit.json this is still scratch, including after a crash.
            write_json(frame_root / "prediction.json", valid["prediction"])
            captured = (
                self.workspace_store.capture(work, frame_root / "workspace-snapshot.json")
                if self.compact_causal
                else None
            )
            commit = {
                "frame": cursor,
                "sample_sha256": self.sample.sha256,
                "prediction_sha256": file_hash(frame_root / "prediction.json"),
                "program_sha256": file_hash(work / "program.py"),
                "workspace_sha256": captured["workspace_sha256"] if captured else digest(tree_manifest(work)),
                "operation": key,
            }
            if captured:
                commit["workspace_snapshot_sha256"] = captured["snapshot_sha256"]
            next_used = (
                used_bytes
                - previous_frame_bytes
                - retired_bytes
                + self._artifact_bytes(frame_root)
                + (captured["new_object_bytes"] if captured else 0)
                + self._last_invocation_bytes
                + len((canonical(commit) + "\n").encode())
            )
            self._disk_gate(known_used_bytes=next_used)
            write_json(frame_root / "commit.json", commit, immutable=True)
            used_bytes = next_used
            # Only now may the next frame be mounted or viewed.
            cursor += 1
        return {
            "valid": True,
            "cursor": cursor,
            "frame_count": count,
            "execution_count": executions,
            "wall_seconds": time.monotonic() - started,
            "isolated_code_seconds": executed_seconds,
        }

    async def execute(self, code):
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > 200_000:
            raise Invalid("Expected a bounded Python program")
        key, old = self._operation("execute", {"code": code})
        if old["state"] == "done":
            result = json.loads(old["result"])
            if result.get("work") and result.get("valid"):
                if (
                    digest(await run_trusted_io(tree_manifest, self.root / result["work"]))
                    != result["workspace_sha256"]
                ):
                    raise Invalid("Cached output identity changed")
            return result
        self.ledger.check_active(self.job, self.owner)
        cpus = await self.cpu_pool.queue.get()
        try:
            function = self._execute_causal if self.causal else self._execute_offline
            self.cancel_execution.clear()
            executing = asyncio.create_task(asyncio.to_thread(function, key, code, cpus))
            try:
                result = await asyncio.shield(executing)
            except asyncio.CancelledError:
                self.cancel_execution.set()
                try:
                    await asyncio.shield(executing)
                except (LimitReached, Invalid):
                    pass
                raise
        finally:
            self.cpu_pool.queue.put_nowait(cpus)
        self.ledger.complete_operation(self.job, key, result)
        return result

    def _assemble_causal(self, destination):
        count = len(self.sample.manifest["frames"])
        if self.cursor() != count:
            raise Invalid("Causal timeline is incomplete")
        rows = [load_json(self.root / "causal" / str(i) / "prediction.json") for i in range(count)]
        if self.sample.manifest["task_id"] == "V02":
            prediction = {"boxes": [{"frame": i, "box": p["box"]} for i, p in enumerate(rows)]}
        else:
            prediction = {
                "frame_count": count,
                "detections": [dict(x, frame=i) for i, p in enumerate(rows) for x in p["detections"]],
            }
        write_json(destination / "prediction.json", prediction, immutable=True)

    async def submit(self):
        return await run_trusted_io(self._submit)

    def _submit(self):
        key, old = self._operation("submit", {})
        if old["state"] == "done":
            self.verify_submission()
            return json.loads(old["result"])
        self.ledger.check_active(self.job, self.owner)
        destination = self.root / "submission"
        destination.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.causal:
            self._assemble_causal(destination)
        else:
            work = self._last_offline_work()
            if work is None:
                raise Invalid("No valid prediction to submit")
            valid = validate_prediction(self.sample.manifest, work, max_bytes=self.limits["code_file_bytes"])
            for name in valid["files"]:
                atomic_write(destination / name, inside(work, name).read_bytes(), immutable=True)
        validate_prediction(self.sample.manifest, destination, max_bytes=self.limits["code_file_bytes"])
        seal = {
            "job": self.job,
            "sample_sha256": self.sample.sha256,
            "code_revision": self.config["code_revision"],
            "files": tree_manifest(destination),
        }
        write_json(self.root / "submission-seal.json", seal, immutable=True)
        result = {"submitted": True, "submission_sha256": digest(seal), "quality_feedback": None}
        self.ledger.complete_operation(self.job, key, result)
        return result

    def verify_submission(self):
        seal = load_json(self.root / "submission-seal.json")
        if seal["sample_sha256"] != self.sample.sha256 or seal["files"] != tree_manifest(self.root / "submission"):
            raise Invalid("Sealed submission changed")
        return seal
