"""Run one program in the operating system sandbox, without credentials.

Bubblewrap and seccomp on Linux, Seatbelt on macOS, and an error if neither is
available. The benchmark runner has its own Linux launcher in bench/isolation.py;
it includes this file only in its source fingerprint.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time

from .contracts import ContractError, inside, read_bytes, validate_code_file_limit
from . import executor_linux


# A separate trusted parent survives runner SIGKILL long enough to reap the
# sandbox process. Generated code cannot modify this watchdog or signal it.
WATCHDOG = r"""
import json,os,signal,subprocess,sys,time
command=json.loads(sys.argv[1]);limit=float(sys.argv[2]);owner=int(sys.argv[3])
child=subprocess.Popen(command,stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
deadline=time.monotonic()+limit
code=125
try:
    while True:
        result=child.poll()
        if result is not None:
            code=result if result>=0 else 128-result
            break
        if os.getppid()!=owner:
            code=125
            break
        if time.monotonic()>=deadline:
            code=124
            break
        time.sleep(0.025)
finally:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    child.wait()
sys.exit(min(code,255))
"""


class SandboxUnavailable(RuntimeError):
    pass


class Executor:
    def __init__(self, python=None):
        self.python = str(Path(python or sys.executable).absolute())
        if Path(self.python).resolve() != Path(sys.executable).resolve():
            raise ContractError("Executor interpreter must match the verified runtime")

    @staticmethod
    def _quoted(path):
        return json.dumps(str(Path(path).resolve()))

    def available(self):
        if platform.system() == "Linux":
            return executor_linux.available()
        return platform.system() == "Darwin" and bool(shutil.which("sandbox-exec"))

    def profile(self, inputs, work):
        # No home, parent run directory, network, process inspection or child fork.
        readable = [
            "/System",
            "/usr/lib",
            "/usr/share/locale",
            sys.base_prefix,
            sys.prefix,
            sysconfig.get_paths()["purelib"],
            str(Path(self.python).parent),
            str(inputs),
            str(work),
        ]
        rules = [
            "(version 1)",
            "(deny default)",
            "(allow process-exec (subpath " + self._quoted(sys.base_prefix) + "))",
            "(allow process-exec (literal " + self._quoted(self.python) + "))",
            "(allow file-read-metadata)",
            '(allow file-read-data (literal "/"))',
            "(allow sysctl-read)",
            '(allow file-read* (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))',
            '(allow file-write* (literal "/dev/null"))',
            '(allow mach-lookup (global-name "com.apple.system.logger"))',
        ]
        for p in dict.fromkeys(readable):
            rules.append("(allow file-read* (subpath " + self._quoted(p) + "))")
        rules.append("(allow file-write* (subpath " + self._quoted(work) + "))")
        return "\n".join(rules)

    def execute(self, inputs, work, script, timeout=15, file_limit_bytes=2_097_152):
        if not self.available():
            raise SandboxUnavailable(
                "Requires macOS Seatbelt or Linux bubblewrap/libseccomp; no plain subprocess fallback"
            )
        inputs, work = Path(inputs).resolve(), Path(work).resolve()
        code_path = inside(work, script)
        read_bytes(work, script, 200_000)
        timeout = max(1, min(float(timeout), 600))
        validate_code_file_limit(file_limit_bytes)
        linux = platform.system() == "Linux"
        launcher = (executor_linux.SECCOMP + "\n" if linux else "") + (
            "import os,resource,runpy,sys,sysconfig;"
            f"sys.path.append({sysconfig.get_paths()['purelib']!r});"
            f"resource.setrlimit(resource.RLIMIT_CPU,({math.ceil(timeout)},{math.ceil(timeout)}));"
            f"resource.setrlimit(resource.RLIMIT_FSIZE,({file_limit_bytes},{file_limit_bytes}));"
            "resource.setrlimit(resource.RLIMIT_NOFILE,(64,64));"
            "runpy.run_path(sys.argv[1],run_name='__main__')"
        )
        env = {
            "PATH": str(Path(self.python).parent),
            "HOME": str(work),
            "TMPDIR": str(work),
            "CV_INPUT_DIR": str(inputs),
            "CV_WORK_DIR": str(work),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "LC_ALL": "C",
        }
        python_args = ["-I", "-S", "-B", "-X", "utf8", "-c", launcher, str(code_path)]
        if linux:
            cmd = executor_linux.command(self.python, inputs, work, python_args)
        else:
            cmd = [shutil.which("sandbox-exec"), "-p", self.profile(inputs, work), self.python, *python_args]
        started = time.monotonic()
        # Temporary transcript is outside generated code's writable directory.
        with tempfile.TemporaryFile() as output:
            guardian = [
                self.python,
                "-I",
                "-S",
                "-X",
                "utf8",
                "-c",
                WATCHDOG,
                json.dumps(cmd),
                str(timeout),
                str(os.getpid()),
            ]
            p = subprocess.Popen(
                guardian,
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            timed_out = False
            try:
                p.wait(timeout=timeout + 3)
                timed_out = p.returncode == 124
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            finally:
                # Descendants are denied by the profile; kill leftovers defensively.
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            output.seek(0)
            data = output.read(32769)
        return {
            "returncode": p.returncode,
            "timed_out": timed_out,
            "output": data[:32768].decode(errors="replace"),
            "output_truncated": len(data) > 32768,
            "wall_seconds": round(time.monotonic() - started, 6),
            "backend": "linux-bubblewrap-seccomp" if linux else "macos-seatbelt",
        }
