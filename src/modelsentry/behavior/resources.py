"""Sizing and pre-flight for behavioural runs: what a VM for a given model needs, and whether this
machine has it right now. A run that cannot fit is not started; the report says why instead of
ending as Inconclusive after the host kills an oversized VM."""

from __future__ import annotations

import os
import shutil

GIB = 1 << 30
HOST_RESERVE = 2 * GIB  # memory left to the host while a VM runs
DISK_RESERVE = 2 * GIB


def available_memory() -> int | None:
    """MemAvailable from /proc/meminfo, in bytes; None where unknown (not Linux)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def vm_memory_mib(size: int, base_size: int = 0) -> int:
    """Guest memory: the larger model at 1.5x its file size, plus 2 GiB for the guest OS and runtime.
    Ollama keeps one model loaded at a time, so a base model does not add to it."""
    return max(4096, int(max(size, base_size) * 1.5 / (1 << 20)) + 2048)


def auto_vcpus(size: int, cores: int | None = None) -> int:
    """More vCPUs for larger models (CPU inference is slow), leaving two cores to the host."""
    cores = cores or os.cpu_count() or 4
    want = 4 if size < 2 * GIB else 8 if size < 10 * GIB else 12 if size < 40 * GIB else 16
    return max(1, min(want, cores - 2 if cores > 4 else cores))


def auto_timeout(size: int, runs: int, vcpus: int) -> int:
    """Seconds for the whole VM: a rough estimate of CPU inference time, with a 30-minute floor.
    Generation on the CPU is limited by memory bandwidth, so time per answer grows with model size."""
    gb = size / GIB
    per_run = 20 + 12 * gb * (8 / max(vcpus, 1)) ** 0.5
    load = 30 + 4 * gb
    return int(max(1800, 1.5 * (runs * per_run + load)))


def plan(size: int, base_size: int, runs: int, work_dir: str, vcpus: int | None = None, mem_mib: int | None = None,
         timeout: int | None = None, mem_available: int | None = -1, disk_free: int | None = None) -> dict:
    """The VM's size and whether it fits now. Explicit values win over the automatic ones."""
    mem_mib = mem_mib or vm_memory_mib(size, base_size)
    vcpus = vcpus or auto_vcpus(max(size, base_size))
    timeout = timeout or auto_timeout(max(size, base_size), runs, vcpus)
    need_mem = (mem_mib + 512) << 20
    # The model files go on the payload disk (a hard link when possible, else a copy), and Ollama copies
    # each into its store on the scratch disk. Count the copy, since a link can fail.
    need_disk = 2 * (size + base_size) + DISK_RESERVE
    avail = available_memory() if mem_available == -1 else mem_available
    if disk_free is None:
        os.makedirs(work_dir, exist_ok=True)
        disk_free = shutil.disk_usage(work_dir).free
    problems = []
    if avail is not None and need_mem + HOST_RESERVE > avail:
        problems.append(f"needs {_gib(need_mem)} of memory for the VM plus {_gib(HOST_RESERVE)} for the host, and "
                        f"{_gib(avail)} is available now")
    if need_disk > disk_free:
        problems.append(f"needs about {_gib(need_disk)} of free disk in {work_dir}, and {_gib(disk_free)} is free")
    advice = []
    if problems:
        advice = ["stop other workloads that hold memory (for example, models loaded in a local Ollama server: "
                  "`ollama stop MODEL`)", "test a smaller quantisation of the same model",
                  "free disk space or set MODELSENTRY_ENGINE_DIR to a larger disk"]
    return {"vcpus": vcpus, "mem_mib": mem_mib, "timeout": timeout, "fits": not problems,
            "needs": {"memory": need_mem, "disk": need_disk}, "available": {"memory": avail, "disk": disk_free},
            "problems": problems, "advice": advice}


def _gib(n: int) -> str:
    return f"{n / GIB:.1f} GiB"
