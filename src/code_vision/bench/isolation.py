"""Bounded generated Python using the existing bubblewrap/seccomp kernel."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time

from code_vision.sandbox import executor_linux

from .common import Invalid, digest, inside, relative_path, tree_manifest


WATCHDOG = r"""
import json,os,select,signal,stat,subprocess,sys,time
cmd=json.loads(sys.argv[1]); seconds=float(sys.argv[2]); owner=int(sys.argv[3])
root=sys.argv[4]; cap=int(sys.argv[5]); cpus=json.loads(sys.argv[6])
if cpus: os.sched_setaffinity(0,cpus)
child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
try: child_fd=os.pidfd_open(child.pid)
except (AttributeError,OSError): child_fd=None
deadline=time.monotonic()+seconds; code=125
try:
    while True:
        status=child.poll()
        if status is not None:
            code=status if status>=0 else 128-status
            break
        if os.getppid()!=owner: break
        if time.monotonic()>=deadline:
            code=124; break
        total=0; invalid=False
        for directory,dirs,files in os.walk(root,followlinks=False):
            for name in dirs+files:
                try: s=os.lstat(os.path.join(directory,name))
                except FileNotFoundError: continue
                if stat.S_ISLNK(s.st_mode) or not (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)):
                    invalid=True; break
                if stat.S_ISREG(s.st_mode): total+=s.st_size
            if invalid or total>cap: break
        if invalid or total>cap:
            code=126; break
        if child_fd is None: time.sleep(0.025)
        else: select.select([child_fd],[],[],0.025)
finally:
    try: os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    child.wait()
    if child_fd is not None: os.close(child_fd)
sys.exit(min(code,255))
"""


class IsolatedPython:
    def __init__(self, limits):
        self.limits = limits

    def preflight(self):
        if sys.platform != "linux" or not executor_linux.available():
            raise Invalid("Linux bubblewrap and libseccomp are required; no unsafe fallback")

    def execute(self, inputs, work, *, timeout=None, cpus=(), cancel=None, input_mounts=()):
        self.preflight()
        inputs, work = Path(inputs).resolve(), Path(work).resolve()
        program = inside(work, "program.py")
        if program.stat().st_size > 200_000:
            raise Invalid("Program is too large")
        seconds = min(self.limits["code_wall_seconds"], float(timeout or self.limits["code_wall_seconds"]))
        if seconds <= 0:
            raise Invalid("No execution time remains")
        launcher = (
            executor_linux.SECCOMP
            + "\n"
            + (
                "import os,resource,runpy,sys;"
                f"sys.path.append({sysconfig.get_paths()['purelib']!r});"
                f"resource.setrlimit(resource.RLIMIT_CPU,({math.ceil(seconds)},{math.ceil(seconds)}));"
                f"resource.setrlimit(resource.RLIMIT_AS,({self.limits['code_memory_mb'] * 1024**2},)*2);"
                f"resource.setrlimit(resource.RLIMIT_FSIZE,({self.limits['code_file_bytes']},)*2);"
                "resource.setrlimit(resource.RLIMIT_NOFILE,(64,64));"
                "os.environ['AVB_INPUT']=os.environ['CV_INPUT_DIR'];"
                "os.environ['AVB_WORK']=os.environ['CV_WORK_DIR'];"
                "runpy.run_path(sys.argv[1],run_name='__main__')"
            )
        )
        cmd = executor_linux.command(sys.executable, inputs, work, ["-I", "-S", "-B", "-c", launcher, str(program)])
        bindings, destinations = [], set()
        for row in input_mounts:
            if not isinstance(row, dict) or set(row) != {"source", "relative"}:
                raise Invalid("Input mounts require exact source and relative destination fields")
            source = Path(row["source"]).absolute()
            relative = relative_path(row["relative"])
            destination = inputs / relative
            if (
                not source.exists()
                or any(p.is_symlink() for p in [source, *source.parents])
                or not (source.is_file() or source.is_dir())
                or relative.parts[0] != "frames"
                or destination in destinations
                or any(p.is_symlink() for p in [destination, *destination.parents])
            ):
                raise Invalid("Only distinct read-only public frame mounts are accepted")
            destinations.add(destination)
            bindings.extend(["--ro-bind", str(source), str(destination)])
        separator = cmd.index("--")
        cmd[separator:separator] = bindings
        started = time.monotonic()
        # The guardian sees no deployment credentials; generated code sees the
        # even narrower environment assembled by the isolation kernel.
        environment = {"PATH": str(Path(sys.executable).parent), "LC_ALL": "C"}
        with tempfile.TemporaryFile() as transcript:
            guardian = [
                sys.executable,
                "-I",
                "-S",
                "-c",
                WATCHDOG,
                json.dumps(cmd),
                str(seconds),
                str(os.getpid()),
                str(work),
                str(self.limits["work_bytes"]),
                json.dumps(list(cpus)),
            ]
            process = subprocess.Popen(
                guardian,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=transcript,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            try:
                process_fd = os.pidfd_open(process.pid)
            except (AttributeError, OSError):
                process_fd = None
            try:
                deadline = time.monotonic() + seconds + 5
                while process.poll() is None:
                    if cancel is not None and cancel.is_set():
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        break
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(guardian, seconds + 5)
                    if process_fd is not None:
                        # Kernel exit notification avoids two stacked polling
                        # delays on each causal frame. The same 50 ms cancel
                        # and deadline checks remain in force.
                        select.select([process_fd], [], [], 0.05)
                    else:
                        try:
                            process.wait(timeout=0.05)
                        except subprocess.TimeoutExpired:
                            pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if process_fd is not None:
                    os.close(process_fd)
            transcript.seek(0)
            text = transcript.read(32769)
        result = {
            "returncode": process.returncode,
            "wall_seconds": round(time.monotonic() - started, 6),
            "stdout": text[:32768].decode(errors="replace"),
            "stdout_truncated": len(text) > 32768,
            "backend": "linux-bubblewrap-seccomp",
            "timed_out": process.returncode == 124,
            "workspace_guard_triggered": process.returncode == 126,
        }
        try:
            files = tree_manifest(work)
            if sum(x["bytes"] for x in files.values()) > self.limits["work_bytes"]:
                raise Invalid("Workspace exceeds its total size limit")
            result["workspace_sha256"] = digest(files)
        except (Invalid, OSError):
            if process.returncode == 0:
                raise
        return result
