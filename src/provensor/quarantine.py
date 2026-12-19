"""Quarantine, in the way antivirus products do it.

A model file is data: it cannot do anything until a program loads it. Quarantine therefore has
one job, which is to make sure nothing loads the file by accident while a person decides what to
do with it. A quarantined file is

  1. moved out of the place where runtimes look for it, into a private vault folder,
  2. renamed, so no tool recognises it by name,
  3. scrambled at its start, so no loader, archive tool or interpreter recognises its content,
  4. stripped of all permissions, and
  5. recorded in a manifest with its hash, origin and the reasons, so it can be restored or deleted.

Scrambling is reversible and touches only the first 4 KiB, so it is instant even for very large
files. Quarantine does not undo anything a malicious model already caused when it was used.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import stat

SCRAMBLE = 4096
KEY = 0xA5
ID_RE = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{12}\Z")


class QuarantineError(Exception):
    pass


def vault_dir() -> str:
    home = os.path.expanduser("~")
    new, old = os.path.join(home, ".provensor", "quarantine"), os.path.join(home, ".modelsentry", "quarantine")
    # Files quarantined under the tool's former name stay reachable until that folder is moved or emptied.
    return os.environ.get("PROVENSOR_QUARANTINE") or (old if os.path.isdir(old) and not os.path.isdir(new) else new)


def _flip(path: str) -> None:
    with open(path, "r+b") as fh:
        head = fh.read(SCRAMBLE)
        fh.seek(0)
        fh.write(bytes(b ^ KEY for b in head))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def quarantine(path: str, verdict: str = "", reasons: list | None = None, sha256: str = "", vault: str | None = None,
               source: str = "") -> dict:
    vault = vault or vault_dir()
    real = os.path.realpath(path)
    st = os.lstat(real)
    if not stat.S_ISREG(st.st_mode):
        raise QuarantineError("only regular files can be quarantined")
    os.makedirs(vault, mode=0o700, exist_ok=True)
    if os.path.commonpath([os.path.realpath(vault), real]) == os.path.realpath(vault):
        raise QuarantineError("the file is already inside the quarantine vault")
    scanned = sha256.lower()
    sha256 = scanned or _sha256(real)
    qid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + sha256[:12]
    dest = os.path.join(vault, qid + ".quarantined")
    if os.path.exists(dest):
        raise QuarantineError("this file was quarantined a moment ago")
    shutil.move(real, dest)  # a rename on the same disk, a copy and delete across disks
    os.chmod(dest, 0o600)
    # Hashed after the move, inside the private vault: a file swapped between the scan and this point
    # is still quarantined, and the record says that it is not what was scanned.
    moved = _sha256(dest)
    _flip(dest)
    os.chmod(dest, 0)
    entry = {"id": qid, "original_path": real, "scanned_path": os.path.abspath(path), "sha256": sha256,
             "source": source, "size": st.st_size, "mode": stat.S_IMODE(st.st_mode), "verdict": verdict, "reasons": (reasons or [])[:20],
             "quarantined_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    if moved != sha256:
        entry["sha256"] = moved
        entry["scanned_sha256"] = sha256
        entry["warning"] = "the file changed between the scan and quarantine; the vault holds the changed content"
    with open(os.path.join(vault, qid + ".json"), "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)
    try:
        # O_EXCL and O_NOFOLLOW: a planted file or link with this name cannot redirect the write.
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(real + ".QUARANTINED.txt", flags, 0o644), "w", encoding="utf-8") as fh:
            fh.write(f"provensor moved this file to quarantine because the scan verdict was {verdict}.\n"
                     f"Quarantine id: {qid}\nTo see why:   provensor quarantine list\n"
                     f"To delete it: provensor quarantine delete {qid}\n"
                     f"To restore it (not recommended): provensor quarantine restore {qid}\n")
        entry["note"] = real + ".QUARANTINED.txt"
    except OSError:
        pass
    return entry


def entries(vault: str | None = None) -> list:
    vault = vault or vault_dir()
    out = []
    if os.path.isdir(vault):
        for name in sorted(os.listdir(vault)):
            if name.endswith(".json") and ID_RE.match(name[:-5]):
                try:
                    with open(os.path.join(vault, name), encoding="utf-8") as fh:
                        out.append(json.load(fh))
                except (OSError, ValueError):
                    continue
    return out


def _entry(qid: str, vault: str) -> tuple:
    if not ID_RE.match(qid):
        raise QuarantineError("not a quarantine id")
    manifest = os.path.join(vault, qid + ".json")
    blob = os.path.join(vault, qid + ".quarantined")
    if not (os.path.isfile(manifest) and os.path.isfile(blob)):
        raise QuarantineError(f"no quarantined file with id {qid}")
    with open(manifest, encoding="utf-8") as fh:
        return json.load(fh), manifest, blob


def _drop_note(entry: dict) -> None:
    note = str(entry.get("original_path", "")) + ".QUARANTINED.txt"
    if os.path.isfile(note):
        os.remove(note)


def restore(qid: str, to: str | None = None, force: bool = False, vault: str | None = None) -> str:
    vault = vault or vault_dir()
    entry, manifest, blob = _entry(qid, vault)
    dest = to or entry["original_path"]
    if os.path.lexists(dest) and not force:
        raise QuarantineError(f"{dest} exists; pass --force or --to another path")
    os.chmod(blob, 0o600)
    _flip(blob)
    if _sha256(blob) != entry["sha256"]:
        _flip(blob)
        os.chmod(blob, 0)
        raise QuarantineError("the quarantined file no longer matches its recorded hash; it was left in the vault")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    shutil.move(blob, dest)
    os.chmod(dest, entry.get("mode") or 0o600)
    os.remove(manifest)
    _drop_note(entry)
    return dest


def delete(qid: str, vault: str | None = None) -> None:
    vault = vault or vault_dir()
    entry, manifest, blob = _entry(qid, vault)
    os.chmod(blob, 0o600)
    os.remove(blob)
    os.remove(manifest)
    _drop_note(entry)
