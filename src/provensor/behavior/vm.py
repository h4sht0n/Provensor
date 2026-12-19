"""One disposable Firecracker micro-VM: configure, run to completion, destroy, verify destruction.

The VM has no network device at all, so the model cannot reach anything. Its disks are files in a
private work directory that is deleted afterwards. Firecracker applies its own seccomp filters to
its threads. The Firecracker process itself runs under bubblewrap (see sandbox.py): it sees only its
own binary, the kernel, the disk images and /dev/kvm, has no network namespace access to the host,
and runs inside a systemd scope with memory, CPU and process limits where one is available.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field

CONSOLE_LIMIT = 8 << 20  # bytes of guest console output kept; the rest is discarded


class VMError(RuntimeError):
    pass


@dataclass
class Drive:
    id: str
    path: str
    read_only: bool


@dataclass
class VM:
    firecracker: str
    kernel: str
    workdir: str
    vcpus: int = 2
    mem_mib: int = 4096
    init: str = "/opt/ms/init"
    drives: list = field(default_factory=list)
    sandboxed: bool = True

    def _inside(self, kind: str, host: str) -> str:
        """Where a host file appears to Firecracker: its own path, or a fixed path in the sandbox."""
        return f"/vm/{kind}" if self.sandboxed else host

    def config(self) -> dict:
        if not self.drives or not self.drives[0].read_only:
            raise VMError("the first drive must be the read-only guest OS")
        return {
            "boot-source": {"kernel_image_path": self._inside("vmlinux", self.kernel),
                            "boot_args": f"console=ttyS0 reboot=k panic=1 root=/dev/vda ro init={self.init}"},
            "drives": [{"drive_id": d.id, "path_on_host": self._inside(d.id + ".img", d.path), "is_root_device": i == 0,
                        "is_read_only": d.read_only} for i, d in enumerate(self.drives)],
            "machine-config": {"vcpu_count": self.vcpus, "mem_size_mib": self.mem_mib},
            # Deliberately absent: "network-interfaces", "vsock". The guest has no channel out.
        }

    def run(self, timeout: float) -> dict:
        """Boots the VM and waits until it powers itself off or `timeout` passes. Returns the exit
        status, the duration and the console log path. The process is always gone afterwards."""
        cfg = os.path.join(self.workdir, "vm.json")
        with open(cfg, "w", encoding="utf-8") as fh:
            json.dump(self.config(), fh, indent=2)
        log = os.path.join(self.workdir, "console.log")
        argv = [self.firecracker, "--no-api", "--config-file", cfg]
        sandbox, limits = "none (--no-sandbox)", "none (--no-sandbox)"
        if self.sandboxed:
            from .sandbox import scope, wrap
            ro = {self.firecracker: "/vm/firecracker", self.kernel: "/vm/vmlinux", cfg: "/vm/vm.json"}
            rw = {}
            for d in self.drives:
                (ro if d.read_only else rw)[d.path] = f"/vm/{d.id}.img"
            argv = wrap(["/vm/firecracker", "--no-api", "--config-file", "/vm/vm.json"], ro=ro, rw=rw, devices=["/dev/kvm"])
            argv, limits = scope(argv, (self.mem_mib + 512) << 20, self.vcpus + 1)
            sandbox = "bubblewrap: own user, mount, PID, network, IPC and UTS namespaces; sees only its binary, kernel, disks and /dev/kvm"
        t0 = time.monotonic()
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
        pump = threading.Thread(target=_keep_head, args=(p.stdout, log), daemon=True)
        pump.start()
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        pump.join(timeout=10)
        return {"exit_code": p.returncode, "timed_out": timed_out, "seconds": round(time.monotonic() - t0, 1),
                "console": log, "pid": p.pid, "vmm_sandbox": sandbox, "resource_limits": limits}


def _keep_head(stream, path: str) -> None:
    """Writes the first CONSOLE_LIMIT bytes of the guest console to `path` and drains the rest, so a
    guest that floods its console cannot fill the host's disk or block the VM."""
    kept = 0
    with open(path, "wb") as out:
        while chunk := stream.read(65536):
            if kept < CONSOLE_LIMIT:
                out.write(chunk[: CONSOLE_LIMIT - kept])
                kept += len(chunk)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def destroy(workdir: str, pid: int | None) -> dict:
    """Deletes the work directory (all disks, including the model copy and results) and checks that
    neither the VM process nor any file is left."""
    if pid and pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
        time.sleep(0.2)
    shutil.rmtree(workdir, ignore_errors=True)
    return {"process_gone": not (pid and pid_alive(pid)), "files_gone": not os.path.exists(workdir)}
