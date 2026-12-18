"""One disposable Firecracker micro-VM: configure, run to completion, destroy, verify destruction.

The VM has no network device at all, so the model cannot reach anything. Its disks are files in a
private work directory that is deleted afterwards. Firecracker applies its own seccomp filters to
its threads. Not yet done: the jailer (chroot, cgroups, dropped privileges), which needs root.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field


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

    def config(self) -> dict:
        if not self.drives or not self.drives[0].read_only:
            raise VMError("the first drive must be the read-only guest OS")
        return {
            "boot-source": {"kernel_image_path": self.kernel,
                            "boot_args": f"console=ttyS0 reboot=k panic=1 root=/dev/vda ro init={self.init}"},
            "drives": [{"drive_id": d.id, "path_on_host": d.path, "is_root_device": i == 0,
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
        t0 = time.monotonic()
        with open(log, "wb") as out:
            p = subprocess.Popen([self.firecracker, "--no-api", "--config-file", cfg], stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            timed_out = False
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        return {"exit_code": p.returncode, "timed_out": timed_out, "seconds": round(time.monotonic() - t0, 1),
                "console": log, "pid": p.pid}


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
