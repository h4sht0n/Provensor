"""Rootless containment for the host-side processes of Engine B.

Two host processes touch hostile data: the Firecracker VMM (it runs the guest) and debugfs (it reads
the scratch disk the guest wrote, a file system the model controlled). Both run under bubblewrap in
fresh user, mount, PID, network, IPC and UTS namespaces. They see only the files bound in for them,
have no network, die with their parent, and run with resource limits: a CPU, memory and process cap
through a systemd user scope where one is available, and a file-size cap on everything they write.

Firecracker's own jailer gives similar isolation but must be started as root on every run;
bubblewrap needs no root on Ubuntu, where unprivileged user namespaces are allowed.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess

FSIZE_LIMIT = 64 << 20  # no file written by a sandboxed host process may exceed this


class SandboxError(RuntimeError):
    pass


def bwrap() -> str:
    p = shutil.which("bwrap")
    if not p:
        raise SandboxError("bubblewrap is not installed (Ubuntu: sudo apt install bubblewrap), or run with --no-sandbox")
    return p


def _system_dirs() -> list:
    """Read-only system directories for a dynamically linked tool, Ubuntu merged-/usr layout."""
    args = ["--ro-bind", "/usr", "/usr"]
    for d in ("lib", "lib64", "bin", "sbin"):
        target = os.path.join("/usr", d)
        if os.path.isdir(target):
            args += ["--symlink", f"usr/{d}", f"/{d}"]
    return args


def wrap(argv: list, ro: dict | None = None, rw: dict | None = None, devices: list | None = None,
         system: bool = False) -> list:
    """The bubblewrap command line for `argv` with only the given host paths visible.
    ro and rw map host path -> path inside the sandbox."""
    cmd = [bwrap(), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--setenv", "PATH", "/usr/bin:/usr/sbin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    if system:
        cmd += _system_dirs()
    for host, inside in (ro or {}).items():
        cmd += ["--ro-bind", host, inside]
    for host, inside in (rw or {}).items():
        cmd += ["--bind", host, inside]
    for dev in devices or ():
        cmd += ["--dev-bind", dev, dev]
    return cmd + ["--"] + argv


def scope(argv: list, mem_bytes: int, cpus: int, tasks: int = 256) -> tuple:
    """Prefixes `argv` with a transient systemd user scope that caps memory, CPU and processes.
    Returns (argv, description). Without a usable user systemd, returns argv unchanged and says so."""
    run = shutil.which("systemd-run")
    if run and os.environ.get("XDG_RUNTIME_DIR"):
        probe = subprocess.run([run, "--user", "--scope", "--quiet", "true"], capture_output=True, timeout=20)
        if probe.returncode == 0:
            return ([run, "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem_bytes}", "-p", "MemorySwapMax=0",
                     "-p", f"CPUQuota={cpus * 100}%", "-p", f"TasksMax={tasks}"] + argv,
                    f"systemd user scope: MemoryMax {mem_bytes >> 20} MiB, CPUQuota {cpus * 100}%, TasksMax {tasks}")
    return argv, "none (no systemd user session); the VM's own vCPU and memory limits still apply"


def limit_writes() -> None:
    """preexec_fn: cap the size of any file the child writes, and make an oversized write fail
    instead of killing the process."""
    resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_LIMIT, FSIZE_LIMIT))
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
