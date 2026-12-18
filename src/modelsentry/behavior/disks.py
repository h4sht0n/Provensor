"""Disk images for the behavioural VM, built and read without root: mkfs.ext4 -d writes a directory
into an image, debugfs reads files back out. Nothing is ever mounted on the host."""

from __future__ import annotations

import os
import shutil
import subprocess


class DiskError(RuntimeError):
    pass


def _tool(name: str) -> str:
    for d in (os.environ.get("PATH", "").split(os.pathsep) + ["/usr/sbin", "/sbin"]):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise DiskError(f"{name} is not installed (Ubuntu: sudo apt install e2fsprogs squashfs-tools)")


def _du(path: str) -> int:
    total = 0
    for base, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(base, f)).st_size
            except OSError:
                pass
    return total


def make_ext4(out: str, source: str | None = None, size: int | None = None, label: str = "") -> str:
    """Creates an ext4 image at `out`, filled from directory `source` when given. Sparse: an empty
    scratch disk of 100 GB takes no space until the guest writes to it."""
    if size is None:
        size = int(_du(source) * 1.25) + (64 << 20) if source else 256 << 20
    with open(out, "wb") as fh:
        fh.truncate(size)
    cmd = [_tool("mkfs.ext4"), "-q", "-F", "-m", "0", "-E", "root_owner=0:0"]
    if label:
        cmd += ["-L", label]
    if source:
        cmd += ["-d", source]
    cmd.append(out)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise DiskError(f"mkfs.ext4 failed: {r.stderr.strip()[:300]}")
    return out


def extract_dir(image: str, path: str, dest: str) -> str:
    """Copies directory `path` out of an ext4 image into `dest` with debugfs (read-only open)."""
    os.makedirs(dest, exist_ok=True)
    r = subprocess.run([_tool("debugfs"), "-R", f"rdump {path} {dest}", image], capture_output=True, text=True)
    out = os.path.join(dest, os.path.basename(path.rstrip("/")))
    if not os.path.isdir(out):
        raise DiskError(f"could not read {path} from the scratch disk: {r.stderr.strip()[:300]}")
    return out


def unpack_squashfs(image: str, dest: str) -> str:
    if os.path.exists(dest):
        shutil.rmtree(dest)
    # As a normal user, device nodes cannot be created; the guest mounts devtmpfs, so that is fine.
    subprocess.run([_tool("unsquashfs"), "-q", "-no-xattrs", "-d", dest, image], capture_output=True, text=True)
    if not os.path.exists(os.path.join(dest, "bin", "sh")) and not os.path.islink(os.path.join(dest, "bin")):
        raise DiskError("unsquashfs did not produce a usable root file system")
    return dest
