"""Disk images for the behavioural VM, built and read without root: mkfs.ext4 -d writes a directory
into an image, debugfs reads files back out. Nothing is ever mounted on the host."""

from __future__ import annotations

import os
import re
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


_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")


def extract_files(image: str, directory: str, names: list, dest: str, sandboxed: bool = True) -> dict:
    """Copies the named files out of `directory` in an ext4 image into `dest`. The image was written
    by the guest, so it is hostile input: debugfs opens it read-only, only expected names are asked
    for, each file is capped in size, and with `sandboxed` debugfs runs under bubblewrap with no
    network and nothing visible but the image and the output folder. Returns {name: path}."""
    os.makedirs(dest, exist_ok=True)
    wanted = [n for n in names if _SAFE_NAME.match(n)]
    inside_img, inside_out = (("/in/disk.img", "/out") if sandboxed else (image, dest))
    script = "\n".join(f"dump {directory.rstrip('/')}/{n} {inside_out}/{n}" for n in wanted) + "\n"
    argv = [_tool("debugfs"), "-f", "-", inside_img]
    if sandboxed:
        from .sandbox import wrap
        argv = wrap(["/usr/sbin/debugfs" if os.path.exists("/usr/sbin/debugfs") else argv[0], "-f", "-", inside_img],
                    ro={image: inside_img}, rw={dest: inside_out}, system=True)
    from .sandbox import limit_writes
    r = subprocess.run(argv, input=script, capture_output=True, text=True, timeout=300, preexec_fn=limit_writes)
    found = {n: os.path.join(dest, n) for n in wanted if os.path.isfile(os.path.join(dest, n))}
    if not found:
        raise DiskError(f"could not read {directory} from the scratch disk: {r.stderr.strip()[-300:]}")
    return found


def unpack_squashfs(image: str, dest: str) -> str:
    if os.path.exists(dest):
        shutil.rmtree(dest)
    # As a normal user, device nodes cannot be created; the guest mounts devtmpfs, so that is fine.
    subprocess.run([_tool("unsquashfs"), "-q", "-no-xattrs", "-d", dest, image], capture_output=True, text=True)
    if not os.path.exists(os.path.join(dest, "bin", "sh")) and not os.path.islink(os.path.join(dest, "bin")):
        raise DiskError("unsquashfs did not produce a usable root file system")
    return dest
