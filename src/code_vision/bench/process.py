"""Offline trusted adapters with bounded logs and an orphan-reaping supervisor.

This is for reviewed expert/scorer code. Generated Agent programs use the much
narrower filesystem and seccomp policy in isolation.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .common import Invalid


SUPERVISOR = r"""
import json,os,signal,subprocess,sys,threading,time
cmd=json.loads(sys.argv[1]); timeout=float(sys.argv[2]); owner=int(sys.argv[3]); log=sys.argv[4]
child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
seen=0
def drain():
    global seen
    with open(log,'wb') as out:
        while True:
            chunk=child.stdout.read(65536)
            if not chunk: break
            left=max(0,262144-seen)
            out.write(chunk[:left]); seen+=len(chunk)
reader=threading.Thread(target=drain,daemon=True); reader.start()
deadline=time.monotonic()+timeout; code=125
try:
    while True:
        status=child.poll()
        if status is not None:
            code=status if status>=0 else 128-status; break
        if os.getppid()!=owner: break
        if time.monotonic()>=deadline: code=124; break
        time.sleep(.025)
finally:
    try: os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    child.wait(); reader.join(timeout=2)
print(json.dumps({'returncode':code,'log_bytes':seen,'log_truncated':seen>262144}))
sys.exit(min(code,255))
"""


def offline_command(command, *, cwd, log, timeout, devices="host", read_only=None, writable=None):
    if read_only is None:
        return _offline_command(
            command, cwd=cwd, log=log, timeout=timeout, devices=devices, read_only=read_only, writable=writable
        )
    # Libraries may consult pwd/Path.home() even for an offline import. Supply
    # one synthetic account pointing inside the private tmpfs, without exposing
    # the host account database or changing the caller's HOME environment.
    with tempfile.TemporaryDirectory(prefix="avb-adapter-account-") as directory:
        account = Path(directory) / "passwd"
        account.write_text(f"avb:x:{os.getuid()}:{os.getgid()}:isolated adapter:/tmp/avb-user:/usr/sbin/nologin\n")
        return _offline_command(
            command,
            cwd=cwd,
            log=log,
            timeout=timeout,
            devices=devices,
            read_only=read_only,
            writable=writable,
            account=account,
        )


def _offline_command(command, *, cwd, log, timeout, devices, read_only, writable, account=None):
    bwrap = shutil.which("bwrap")
    if not bwrap or timeout <= 0:
        raise Invalid("Offline adapter requires bubblewrap and a positive execution window")
    if devices not in {"host", "minimal"}:
        raise Invalid("Explicit trusted adapter device policy required")
    environment = {
        "PATH": str(Path(command[0]).parent) + ":/usr/bin:/bin",
        "LC_ALL": "C",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # A normal bind mount is nodev. Explicitly mount a minimal /dev for CPU
    # scoring (including urandom), or host devices for a reviewed GPU expert.
    # Generated Agent programs retain their separate, narrower isolation.
    device_mount = ["--dev", "/dev"] if devices == "minimal" else ["--dev-bind", "/dev", "/dev"]
    wrapped = [bwrap, "--unshare-net", "--unshare-pid", "--die-with-parent", "--new-session"]
    if read_only is None:
        if writable is not None:
            raise Invalid("Explicit read-only roots are required with a writable allowlist")
        wrapped += ["--bind", "/", "/"]
    else:
        if not read_only or not writable:
            raise Invalid("Trusted expert needs explicit input and output roots")
        for path in ("/usr", "/bin", "/lib", "/lib64"):
            if Path(path).exists():
                wrapped += ["--ro-bind", path, path]
        if Path("/etc/ld.so.cache").is_file():
            wrapped += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        if devices == "host":
            wrapped += ["--ro-bind", "/sys", "/sys"]
        wrapped += ["--tmpfs", "/tmp"]
        wrapped += ["--dir", "/tmp/avb-user", "--ro-bind", str(account), "/etc/passwd"]
        for path in read_only:
            path = Path(path).absolute()
            if not path.exists() or str(path) in {"/", "/home", "/data", "/tmp"}:
                raise Invalid("Narrow existing expert input roots required")
            wrapped += ["--ro-bind", str(path), str(path)]
        for path in writable:
            path = Path(path).absolute()
            if not path.is_dir() or path.is_symlink() or str(path) in {"/", "/home", "/data", "/tmp"}:
                raise Invalid("Narrow existing expert output directory required")
            wrapped += ["--bind", str(path), str(path)]
        environment.update(
            TMPDIR="/tmp",
            XDG_CACHE_HOME="/tmp/avb-cache",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        )
    wrapped += device_mount + ["--proc", "/proc", "--chdir", str(cwd), "--clearenv"]
    for key, value in environment.items():
        wrapped += ["--setenv", key, value]
    wrapped += ["--", *map(str, command)]
    guardian = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        SUPERVISOR,
        json.dumps(wrapped),
        str(timeout),
        str(os.getpid()),
        str(log),
    ]
    start = time.monotonic()
    process = subprocess.Popen(
        guardian,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        close_fds=True,
    )
    try:
        out, _ = process.communicate(timeout=timeout + 5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return {"returncode": 124, "wall_seconds": time.monotonic() - start, "supervisor_timeout": True}
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        result = json.loads(out)
    except (ValueError, UnicodeError):
        result = {"returncode": process.returncode or 125, "supervisor_error": True}
    return {
        **result,
        "wall_seconds": time.monotonic() - start,
        "network": "isolated namespace",
        "devices": devices,
        "filesystem": "explicit input/output allowlist" if read_only is not None else "trusted host adapter",
    }
