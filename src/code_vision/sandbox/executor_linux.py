"""Linux isolation command: private namespaces, narrow mounts and seccomp.

This backend deliberately fails closed. It never executes generated code without
bubblewrap, and the trusted Python launcher installs seccomp before loading it.
"""

from __future__ import annotations

import ctypes.util
from pathlib import Path
import shutil
import sys

from .contracts import ContractError


# Installed in the interpreter before any generated code runs. No BPF compiler or
# architecture-specific syscall numbers are required. Threads are allowed, child
# processes and network sockets are not. clone3 returns ENOSYS so libc can use
# clone for permitted threads, which is separately checked for CLONE_THREAD.
SECCOMP = r"""
import ctypes,errno
_sec=ctypes.CDLL('libseccomp.so.2',use_errno=True)
class _Arg(ctypes.Structure):
    _fields_=[('arg',ctypes.c_uint),('op',ctypes.c_int),('a',ctypes.c_uint64),('b',ctypes.c_uint64)]
_sec.seccomp_init.argtypes=[ctypes.c_uint32];_sec.seccomp_init.restype=ctypes.c_void_p
_sec.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];_sec.seccomp_syscall_resolve_name.restype=ctypes.c_int
_sec.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(_Arg)]
_sec.seccomp_load.argtypes=[ctypes.c_void_p]
_sec.seccomp_release.argtypes=[ctypes.c_void_p]
_ctx=_sec.seccomp_init(0x7fff0000)
if not _ctx: raise RuntimeError('seccomp initialization failed')
def _deny(name,error=errno.EPERM,condition=None):
    number=_sec.seccomp_syscall_resolve_name(name.encode())
    if number<0:return
    count=0 if condition is None else 1
    arg=None if condition is None else ctypes.byref(condition)
    if _sec.seccomp_rule_add_array(_ctx,0x00050000|error,number,count,arg)!=0:
        raise RuntimeError('seccomp rule failed: '+name)
for _name in ('fork','vfork','execve','execveat','socket','socketpair','connect',
              'mount','umount2','pivot_root','chroot','unshare','setns','ptrace',
              'process_vm_readv','process_vm_writev','bpf','perf_event_open',
              'open_by_handle_at','name_to_handle_at','keyctl','add_key',
              'request_key','reboot','kexec_load','kexec_file_load','userfaultfd',
              'io_uring_setup','io_uring_enter','io_uring_register','pidfd_getfd',
              'fsopen','fsconfig','fsmount','move_mount','open_tree','mount_setattr'):
    _deny(_name)
_deny('clone3',errno.ENOSYS)
_deny('clone',condition=_Arg(0,7,0x00010000,0))
if _sec.seccomp_load(_ctx)!=0: raise RuntimeError('seccomp load failed')
_sec.seccomp_release(_ctx)
"""


def available():
    return bool(shutil.which("bwrap") and ctypes.util.find_library("seccomp"))


def command(python, inputs, work, python_args):
    """Expose only the interpreter/dependencies, input and writable work tree.

    No host /home, /mnt, /run, /etc secrets or project tree is mounted. Host
    symlinks in inputs/work cannot reach a hidden destination. PID/network/user
    namespaces plus dropped capabilities prevent host process access.
    """
    inputs, work = Path(inputs).resolve(), Path(work).resolve()
    runtime = [Path("/usr"), Path("/lib"), Path("/lib64"), Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()]
    roots = []
    for path in runtime:
        if not path.exists() or path in roots:
            continue
        if path == Path("/") or any(p == path or path in p.parents for p in (inputs, work)):
            raise ContractError("Linux runtime mount overlaps private job data")
        if not any(p in path.parents for p in roots):
            roots.append(path)
    if inputs == work or inputs in work.parents or work in inputs.parents:
        raise ContractError("Input and work trees must be disjoint")
    cmd = [
        shutil.which("bwrap"),
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--clearenv",
    ]
    for path in roots:
        cmd += ["--ro-bind", str(path), str(path)]
    for path in ("/etc/ld.so.cache", "/etc/localtime"):
        if Path(path).exists():
            cmd += ["--ro-bind", path, path]
    cmd += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--dir",
        "/tmp",
        "--ro-bind",
        str(inputs),
        str(inputs),
        "--bind",
        str(work),
        str(work),
        "--chdir",
        str(work),
        "--remount-ro",
        "/",
    ]
    env = {
        "HOME": str(work),
        "TMPDIR": str(work),
        "PATH": str(Path(python).parent),
        "CV_INPUT_DIR": str(inputs),
        "CV_WORK_DIR": str(work),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "LC_ALL": "C",
    }
    for key, value in env.items():
        cmd += ["--setenv", key, value]
    return cmd + ["--", python, *python_args]
