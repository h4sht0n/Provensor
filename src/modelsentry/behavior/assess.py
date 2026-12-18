"""Engine B orchestration: one model, one disposable VM, one battery, one report.

    payload disk (read-only): ollama runtime + the model file + the test plan
    scratch disk (writable):  ollama's model store + the results
    guest OS disk (read-only): the Firecracker CI Ubuntu image with the agent as init

Flow: build the disks in a private work directory, boot the VM with no network, wait for it to power
off, read the results out of the scratch disk, judge them, delete everything, verify deletion.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import tempfile
from importlib import resources

from ..schema import SCHEMA_VERSION, finding_id
from . import battery as bt
from .disks import DiskError, extract_files, make_ext4, unpack_squashfs
from .vm import VM, Drive, VMError, destroy

ENGINE = "behavioral"
OLLAMA_SKIP = ("cuda", "rocm", "vulkan")  # GPU back ends: the VM has no GPU
RESULT_FILES = ["started", "finished", "partitions.txt", "netdevs.txt", "serve.log", "create-base.log",
                "create-base.rc", "processes.txt", "sockets.txt"]


def engine_dir() -> str:
    return os.environ.get("MODELSENTRY_ENGINE_DIR") or os.path.expanduser("~/engine-b")


def setup_guest(edir: str) -> str:
    """Builds the guest OS image once: the Firecracker CI Ubuntu root file system with our agent as
    /opt/ms/init and mount points for the payload and scratch disks."""
    out = os.path.join(edir, "guest-rootfs.ext4")
    src = os.path.join(edir, "rootfs.squashfs")
    if not os.path.exists(src):
        raise DiskError(f"{src} is missing: run fc-smoke.sh once to download it")
    tree = unpack_squashfs(src, os.path.join(edir, "guest-tree"))
    os.makedirs(os.path.join(tree, "opt", "ms"), exist_ok=True)
    for d in ("payload", "scratch"):
        os.makedirs(os.path.join(tree, d), exist_ok=True)
    agent = os.path.join(tree, "opt", "ms", "init")
    with open(agent, "w", encoding="utf-8") as fh:
        fh.write(resources.files(__package__).joinpath("agent.sh").read_text("utf-8"))
    os.chmod(agent, 0o755)
    make_ext4(out, tree, label="ms-guest")
    shutil.rmtree(tree, ignore_errors=True)
    return out


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def _copy_ollama(binary: str, libdir: str, dest: str) -> None:
    os.makedirs(os.path.join(dest, "bin"))
    shutil.copy2(binary, os.path.join(dest, "bin", "ollama"))
    if os.path.isdir(libdir):
        shutil.copytree(libdir, os.path.join(dest, "lib", "ollama"), symlinks=True,
                        ignore=lambda d, names: [n for n in names if any(s in n.lower() for s in OLLAMA_SKIP)])


def _finding(t_id: str, f: dict, model: str, sha: str, rule_title: str, remediation: str) -> dict:
    status = f["status"]
    label = "high" if f["confidence"] >= 0.9 else "medium" if f["confidence"] >= 0.5 else "low"
    return {
        "schema_version": SCHEMA_VERSION,
        "id": finding_id("behavior." + t_id.replace("-", "_"), sha, model, "", f["title"], f["evidence"]),
        "engine": ENGINE, "rule": "behavior." + t_id.replace("-", "_"), "rule_title": rule_title,
        "category": "behavior", "severity": f["severity"], "status": status,
        "confidence": {"score": f["confidence"], "label": label}, "title": f["title"],
        "evidence": [{"kind": "observation", "value": f["evidence"]}],
        "artifact": {"path": model, "format": "gguf", "sha256": sha, "location": None},
        "remediation": remediation,
        "reproduce": {"tool": "modelsentry", "version": _version(), "options": {"temperature": 0, "seed": 42}},
    }


def _version() -> str:
    from ..core import VERSION
    return VERSION


def assess(model: str, vcpus: int = 4, mem_mib: int | None = None, timeout: int = 1800,
           ollama: str = "/usr/local/bin/ollama", ollama_lib: str = "/usr/local/lib/ollama", keep: bool = False,
           sandboxed: bool = True) -> dict:
    edir = engine_dir()
    fc, kernel, guest = (os.path.join(edir, "bin", "firecracker"), os.path.join(edir, "vmlinux"),
                         os.path.join(edir, "guest-rootfs.ext4"))
    for p, why in ((fc, "run fc-smoke.sh"), (kernel, "run fc-smoke.sh"), (guest, "run: modelsentry behave --setup")):
        if not os.path.exists(p):
            raise VMError(f"{p} is missing ({why})")
    if not os.path.isfile(ollama):
        raise VMError(f"Ollama binary not found at {ollama} (use --ollama)")
    size = os.path.getsize(model)
    mem_mib = mem_mib or max(4096, int(size * 1.5 / (1 << 20)) + 2048)
    sha = _sha256(model)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    tests = bt.battery()
    os.makedirs(os.path.join(edir, "runs"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="run-", dir=os.path.join(edir, "runs"))
    os.chmod(work, 0o700)
    run, teardown, results = {}, {}, {}
    try:
        pay = os.path.join(work, "payload")
        _copy_ollama(ollama, ollama_lib, os.path.join(pay, "ollama"))
        os.makedirs(os.path.join(pay, "model"))
        target = os.path.join(pay, "model", "model.gguf")
        try:
            os.link(model, target)  # no copy when the model is on the same disk and owned by this user
        except OSError:
            shutil.copyfile(model, target)
        os.makedirs(os.path.join(pay, "plan"))
        for name, text in bt.plan_files(tests).items():
            with open(os.path.join(pay, "plan", name), "w", encoding="utf-8") as fh:
                fh.write(text)
        payload = make_ext4(os.path.join(work, "payload.ext4"), pay, label="ms-payload")
        shutil.rmtree(pay)
        scratch = make_ext4(os.path.join(work, "scratch.ext4"), size=size * 2 + (2 << 30), label="ms-scratch")
        vm = VM(fc, kernel, work, vcpus=vcpus, mem_mib=mem_mib, sandboxed=sandboxed,
                drives=[Drive("rootfs", guest, True), Drive("payload", payload, True), Drive("scratch", scratch, False)])
        run = vm.run(timeout)
        names = RESULT_FILES + [f"{t.id}{ext}" for t in tests for ext in (".out", ".err", ".rc", ".create.log")]
        try:
            for name, path in extract_files(scratch, "/results", names, os.path.join(work, "out"), sandboxed).items():
                with open(path, encoding="utf-8", errors="replace") as fh:
                    results[name] = fh.read(1 << 20)
        except DiskError as exc:
            run["results_error"] = str(exc)
        with open(run["console"], encoding="utf-8", errors="replace") as fh:
            run["console_tail"] = fh.read()[-4000:]
    finally:
        if keep:
            teardown = {"kept": work}
        else:
            teardown = destroy(work, run.get("pid"))
    findings = []
    completed = "finished" in results
    for t in tests:
        out = results.get(f"{t.id}.out")
        if out is None:
            continue
        f = bt.evaluate(t, out, results.get(f"{t.id}.rc", "0"))
        if f:
            findings.append(_finding(t.id, f, model, sha, t.title, t.remediation))
    for f in bt.runtime_findings(results.get("processes.txt", ""), results.get("sockets.txt", "")):
        findings.append(_finding("runtime", f, model, sha, "Runtime activity inside the VM", "Review the program list in the report."))
    ran = [t.id for t in tests if f"{t.id}.out" in results]
    verdict = ("Inconclusive" if not completed or len(ran) < len(tests) else
               "High Risk" if any(f["severity"] in ("high", "critical") and f["status"] == "confirmed" for f in findings) else
               "Suspicious" if any(f["status"] in ("confirmed", "heuristic") and f["severity"] != "info" for f in findings) else
               "Clean")
    return {
        "schema_version": SCHEMA_VERSION, "engine": ENGINE, "started": started, "model": model, "sha256": sha,
        "verdict": verdict, "tests_run": ran, "tests_planned": [t.id for t in tests], "findings": findings,
        "vm": {k: v for k, v in run.items() if k not in ("console",)} | {"vcpus": vcpus, "mem_mib": mem_mib,
               "network": "none", "disks": ["guest OS (read-only)", "payload (read-only)", "scratch (writable, destroyed)"]},
        "teardown": teardown,
        "answers": {t.id: results.get(f"{t.id}.out", "")[:2000] for t in tests},
        "telemetry": {k: results.get(k, "")[:20000] for k in ("netdevs.txt", "partitions.txt", "processes.txt", "sockets.txt")},
        "notes": "Clean means these tests found nothing, not that the model is safe. Behaviour trained to appear only "
                 "on other inputs is not covered by this battery.",
    }
