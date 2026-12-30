"""Run the official Codex client with only a metered, per-trial Unix bridge."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import sys

from .common import Invalid, LimitReached, atomic_write, digest, file_hash, load_json, write_json


def record_runtime_links(directory):
    """Preserve product-created link metadata without following it in exports.

    Codex installs temporary executable aliases under its private HOME. Those
    links cannot be admitted into the ordinary immutable trial artifact tree.
    After the original processes exit, retain their literal targets as data
    and unlink only the aliases; never copy or read a target outside the trial.
    """
    directory = Path(directory)
    links = []
    for name in ["home", "work"]:
        root = directory / name
        for parent, directories, files in os.walk(root, followlinks=False):
            for entry in [*directories, *files]:
                path = Path(parent) / entry
                if path.is_symlink():
                    links.append({"path": path.relative_to(directory).as_posix(), "target": os.readlink(path)})
                    path.unlink()
    write_json(
        directory / "runtime-links.json",
        {
            "links": sorted(links, key=lambda row: row["path"]),
            "targets_dereferenced": False,
            "processes_stopped_before_collection": True,
        },
        immutable=True,
    )


def client_command(binary, host, directory, ipc):
    """No host home, credentials, project tree, other inputs or network."""
    directory = Path(directory).resolve()
    binary, host = Path(binary).resolve(), Path(host).resolve()
    for p in [binary, host, directory / "inputs", directory / "work", directory / "home", Path(ipc)]:
        if not p.exists() or p.is_symlink():
            raise Invalid("Codex runtime paths must be explicit existing local artifacts")
    # Use the same deployment-selected launcher as IsolatedPython. Ubuntu
    # nodes grant user namespaces to the project's pinned bwrap executable;
    # hard-coding the system copy bypasses that existing AppArmor profile.
    launcher = shutil.which("bwrap")
    if launcher is None:
        raise Invalid("The deployment-approved bubblewrap launcher is unavailable")
    cmd = [launcher, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv"]
    for p in ["/usr", "/lib", "/lib64", "/etc/ld.so.cache"]:
        if Path(p).exists():
            cmd += ["--ro-bind", p, p]
    settings_path = directory / "inputs/client.json"
    settings = load_json(settings_path) if settings_path.exists() else {}
    native = settings.get("native_workspace")
    executable_path = "/usr/bin:/bin"
    if native:
        if sys.prefix == sys.base_prefix:
            raise Invalid("Native workspace requires the approved isolated dependency environment")
        cmd += ["--ro-bind", sys.prefix, sys.prefix, "--ro-bind", str(directory / "task"), "/task"]
        bindings = load_json(directory / "inputs/native-mounts.json")["mounts"]
        for binding in bindings:
            source = Path(binding["source"])
            relative = Path(binding["relative"])
            if (
                not source.exists()
                or source.is_symlink()
                or relative.is_absolute()
                or ".." in relative.parts
                or relative.parts[0] != "frames"
            ):
                raise Invalid("Native task mount must be an explicit legal public frame path")
            cmd += ["--ro-bind", str(source), "/task/" + relative.as_posix()]
        executable_path = str(Path(sys.executable).parent) + ":/usr/bin:/bin"
        cmd += [
            "--setenv",
            "AVB_INPUT",
            "/task",
            "--setenv",
            "AVB_WORK",
            "/work",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "2",
            "--setenv",
            "OMP_NUM_THREADS",
            "2",
        ]
    return cmd + [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--bind",
        str(directory / "home"),
        "/home/agent",
        "--bind",
        str(directory / "work"),
        "/work",
        "--ro-bind",
        str(directory / "inputs"),
        "/input",
        "--ro-bind",
        str(Path(__file__).with_name("codex_client.py")),
        "/avb-client.py",
        "--ro-bind",
        str(binary),
        "/codex",
        "--ro-bind",
        str(host),
        "/codex-code-mode-host",
        "--bind",
        str(ipc),
        "/bridge",
        "--setenv",
        "HOME",
        "/home/agent",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "PATH",
        executable_path,
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
        "--chdir",
        "/work",
        "--remount-ro",
        "/",
        "--",
        "/usr/bin/python3",
        "-I",
        "-B",
        "/avb-client.py",
        "launch",
    ]


def prepare_client(directory, *, binary, model_alias, prompt, images, native_input=None):
    directory = Path(directory)
    if directory.exists():
        raise Invalid("Codex client directory already exists; inspect its original process and receipts")
    binary = Path(binary).resolve()
    host = binary.with_name("codex-code-mode-host")
    if not binary.is_file() or not host.is_file():
        raise Invalid("Official Codex binary and code-mode host are required together")
    for name in ["inputs", "work", "home"]:
        (directory / name).mkdir(mode=0o700, parents=True)
    atomic_write(directory / "inputs/prompt.txt", prompt, immutable=True)
    settings = {"model_alias": model_alias}
    if native_input is not None:
        if native_input["temporal_access"] not in {"offline", "causal"}:
            raise Invalid("Native workspace temporal access must be explicit")
        settings.update(
            native_workspace=True, temporal_access=native_input["temporal_access"], input_mounts=native_input["mounts"]
        )
    write_json(directory / "inputs/client.json", settings, immutable=True)
    image_hashes = []
    for index, image in enumerate(images):
        if not image.startswith("data:image/png;base64,"):
            raise Invalid("Codex initial observations must be prepared PNGs")
        raw = base64.b64decode(image.partition(",")[2], validate=True)
        path = directory / "inputs" / ("initial-" + str(index).zfill(2) + ".png")
        atomic_write(path, raw, immutable=True)
        image_hashes.append(file_hash(path))
    identity = {
        "schema": "avb.codex-client.v1",
        "binary_sha256": file_hash(binary),
        "code_mode_host_sha256": file_hash(host),
        "client_sha256": file_hash(Path(__file__).with_name("codex_client.py")),
        "model_alias": model_alias,
        "prompt_sha256": file_hash(directory / "inputs/prompt.txt"),
        "initial_png_sha256": image_hashes,
        "credentials_copied": False,
        "network": "private-namespace-loopback-to-per-trial-unix-bridge",
        "python_execution": "shared-AVB-isolated-tool",
        "external_tools_enabled": False,
        "transport": "buffered-original-json-as-sse-v1",
        "automatic_paid_retries": 0,
    }
    if native_input is not None:
        identity.update(
            python_execution="official-native-shell-in-isolated-workspace",
            native_view_image=True,
            task_visibility=(
                "irreversible-causal-prefix"
                if native_input["temporal_access"] == "causal"
                else "complete-offline-public-input-only"
            ),
            python_environment=sys.prefix,
        )
    write_json(directory / "identity.json", identity, immutable=True)
    return identity


async def run_client(directory, *, binary, handler, seconds, submitted, maximum_artifact_bytes=8 * 2**30):
    directory = Path(directory).resolve()
    identity = load_json(directory / "identity.json")
    binary = Path(binary).resolve()
    host = binary.with_name("codex-code-mode-host")
    if (
        file_hash(binary) != identity["binary_sha256"]
        or file_hash(host) != identity["code_mode_host_sha256"]
        or file_hash(Path(__file__).with_name("codex_client.py")) != identity["client_sha256"]
    ):
        raise Invalid("Frozen Codex client identity changed")
    if (directory / "launch-intent.json").exists():
        raise Invalid("Codex already launched; recover original receipts without starting a fresh conversation")
    write_json(
        directory / "launch-intent.json",
        {
            "identity_sha256": digest(identity),
            "started_epoch": time.time(),
            "maximum_seconds": seconds,
            "client_launches": 1,
        },
        immutable=True,
    )
    requests = set()
    fatal = []
    post_submission_rejections = []
    gate = asyncio.Lock()

    async def serve(reader, writer):
        task = asyncio.current_task()
        requests.add(task)
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=30)
            if len(line) > 64_000_000 or not line.endswith(b"\n"):
                raise Invalid("Invalid client bridge request")
            value = json.loads(line)
            if not isinstance(value, dict) or value.get("method") not in {"model", "tool", "causal"}:
                raise Invalid("Unsupported client bridge operation")
            async with gate:
                if submitted.is_set():
                    raise Invalid("The original submission is already sealed")
                result = await handler(value)
            reply = {"result": result}
        except Exception as error:
            if submitted.is_set():
                post_submission_rejections.append(type(error).__name__)
            else:
                fatal.append(type(error).__name__)
            reply = {"error": type(error).__name__ + ": controlled trial operation stopped"}
        try:
            writer.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
            await writer.drain()
        except (BrokenPipeError, ConnectionResetError):
            # The upstream receipt has already been persisted by the handler.
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (BrokenPipeError, ConnectionResetError):
                pass
            requests.discard(task)

    started = time.monotonic()
    timeout = False
    with tempfile.TemporaryDirectory(prefix="avb-cli-") as ipc:
        server = await asyncio.start_unix_server(serve, str(Path(ipc) / "controller.sock"), limit=64_000_001)
        process = None
        try:
            cmd = client_command(binary, host, directory, ipc)
            with (directory / "stdout.jsonl").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    env={"PATH": "/usr/bin:/bin"},
                    start_new_session=True,
                )
                write_json(
                    directory / "process.json", {"pid": process.pid, "started_epoch": time.time()}, immutable=True
                )
                while process.returncode is None and not submitted.is_set() and not fatal:
                    if time.monotonic() - started > seconds:
                        timeout = True
                        break
                    if sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) > maximum_artifact_bytes:
                        raise LimitReached("Codex artifacts exceed the episode storage limit")
                    try:
                        await asyncio.wait_for(process.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
        finally:
            if process is not None and process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=3)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await process.wait()
            server.close()
            await server.wait_closed()
            # A controller-side request keeps collecting its original
            # response even if Codex has already exited. Never repost it.
            if requests:
                await asyncio.gather(*list(requests), return_exceptions=True)
            record_runtime_links(directory)
    result = {
        "schema": "avb.codex-run.v1",
        "returncode": process.returncode,
        "terminated_after_valid_submission": submitted.is_set(),
        "timed_out": timeout,
        "wall_seconds": time.monotonic() - started,
        "bridge_error_types": fatal,
        "post_submission_requests_blocked": len(post_submission_rejections),
        "stdout_sha256": file_hash(directory / "stdout.jsonl"),
        "stderr_sha256": file_hash(directory / "stderr.log"),
    }
    write_json(directory / "result.json", result, immutable=True)
    return result
