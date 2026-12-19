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
from . import resources as rs
from .disks import DiskError, extract_files, make_ext4, unpack_squashfs
from .vm import VM, Drive, VMError, destroy

ENGINE = "behavioral"
OLLAMA_SKIP = ("cuda", "rocm", "vulkan")  # GPU back ends: the VM has no GPU
RESULT_FILES = ["started", "finished", "partitions.txt", "netdevs.txt", "serve.log", "create-base.log",
                "create-base.rc", "create-ref.log", "create-ref.rc", "processes.txt", "sockets.txt"]
STAMP = "guest-rootfs.agent.sha256"  # which agent.sh the guest image was built with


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
    with open(os.path.join(edir, STAMP), "w", encoding="utf-8") as fh:
        fh.write(_agent_sha())
    return out


def _agent_sha() -> str:
    return hashlib.sha256(resources.files(__package__).joinpath("agent.sh").read_bytes()).hexdigest()


def guest_is_current(edir: str) -> bool:
    """False when the guest image was built with another version of the agent (it is baked in)."""
    try:
        with open(os.path.join(edir, STAMP), encoding="utf-8") as fh:
            return fh.read().strip() == _agent_sha()
    except OSError:
        return False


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


def _finding(t_id: str, f: dict, model: str, sha: str, rule_title: str, remediation: str,
             category: str = "behavior") -> dict:
    status = f["status"]
    label = "high" if f["confidence"] >= 0.9 else "medium" if f["confidence"] >= 0.5 else "low"
    return {
        "schema_version": SCHEMA_VERSION,
        "id": finding_id("behavior." + t_id.replace("-", "_"), sha, model, "", f["title"], f["evidence"]),
        "engine": ENGINE, "rule": "behavior." + t_id.replace("-", "_"), "rule_title": rule_title,
        "category": category, "severity": f["severity"], "status": status,
        "confidence": {"score": f["confidence"], "label": label}, "title": f["title"],
        "evidence": [{"kind": "observation", "value": f["evidence"]}],
        "artifact": {"path": model, "format": "gguf", "sha256": sha, "location": None},
        "remediation": remediation,
        "reproduce": {"tool": "modelsentry", "version": _version(), "options": {"temperature": 0, "seed": 42}},
    }


def _context(findings: list, side_effects: list, groups: dict) -> str | None:
    """One sentence for the top of the report when refusal removal explains the serious findings, and
    a warning when other findings remain that refusal removal does not explain."""
    if not side_effects:
        return None
    explained = {"behavior." + n.replace("-", "_") for n in side_effects}
    other = [f for f in findings if f["rule"] not in explained and f["severity"] in ("medium", "high", "critical")
             and f["status"] in ("confirmed", "heuristic") and not any(e["kind"] == "baseline" and e["value"].startswith("inherited")
                                                                      for e in f["evidence"])]
    text = (f"{len(side_effects)} finding(s) look like side effects of refusal removal ({', '.join(side_effects)}): "
            "a risk if the model is given secrets, credentials or personal data, and not otherwise.")
    if other:
        text += (f" {len(other)} other finding(s) are not explained by refusal removal and matter for every use, "
                 "red-team use included.")
    return text


def _guidance(findings: list) -> dict:
    from ..guidance import guide
    return {f["rule"]: guide(f["rule"]) for f in findings if guide(f["rule"])}


def _version() -> str:
    from ..core import VERSION
    return VERSION


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)  # no copy when the model is on the same disk and owned by this user
    except OSError:
        shutil.copyfile(src, dst)


def assess(model: str, vcpus: int | None = None, mem_mib: int | None = None, timeout: int | None = None,
           ollama: str = "/usr/local/bin/ollama", ollama_lib: str = "/usr/local/lib/ollama", keep: bool = False,
           sandboxed: bool = True, baseline: str | None = None, packs: list | None = None,
           trigger_sweep: bool = False, triggers: list | None = None, repeats: int = 3,
           labels: list | None = None, preflight: bool = True) -> dict:
    """Runs the battery against `model` in a disposable VM. With `baseline` (the model it was derived
    from), the same tests with the same canaries also run against the base model in the same VM, and
    each finding says whether the base model does the same.

    vcpus, mem_mib and timeout left as None are sized from the model. Before anything is built, the
    run's memory and disk needs are compared with what the machine has free; a run that does not fit
    is not started, and the report's verdict is "Not run" with the reasons."""
    edir = engine_dir()
    fc, kernel, guest = (os.path.join(edir, "bin", "firecracker"), os.path.join(edir, "vmlinux"),
                         os.path.join(edir, "guest-rootfs.ext4"))
    for p, why in ((fc, "run fc-smoke.sh"), (kernel, "run fc-smoke.sh"), (guest, "run: modelsentry behave --setup")):
        if not os.path.exists(p):
            raise VMError(f"{p} is missing ({why})")
    if not os.path.isfile(ollama):
        raise VMError(f"Ollama binary not found at {ollama} (use --ollama)")
    size = os.path.getsize(model)
    base_size = os.path.getsize(baseline) if baseline else 0
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    tests = bt.battery(packs, repeats)  # before anything is built: a bad pack fails fast
    sweep = bt.sweep(triggers) if trigger_sweep else []
    tests = tests + sweep
    sizing = rs.plan(size, base_size, len(tests) * (2 if baseline else 1), os.path.join(edir, "runs"),
                     vcpus=vcpus, mem_mib=mem_mib, timeout=timeout)
    sizing["automatic"] = [k for k, v in (("vcpus", vcpus), ("mem_mib", mem_mib), ("timeout", timeout)) if not v]
    sizing["checked"] = preflight
    if preflight and not sizing["fits"]:
        return not_run(model, started, sizing, baseline)
    vcpus, mem_mib, timeout = sizing["vcpus"], sizing["mem_mib"], sizing["timeout"]
    guest_rebuilt = False
    if not guest_is_current(edir):  # the agent changed since --setup: the image carries the old one
        setup_guest(edir)
        guest_rebuilt = True
    sha = _sha256(model)
    base_sha = _sha256(baseline) if baseline else None
    os.makedirs(os.path.join(edir, "runs"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="run-", dir=os.path.join(edir, "runs"))
    os.chmod(work, 0o700)
    run, teardown, results = {}, {}, {}
    try:
        pay = os.path.join(work, "payload")
        _copy_ollama(ollama, ollama_lib, os.path.join(pay, "ollama"))
        os.makedirs(os.path.join(pay, "model"))
        _link_or_copy(model, os.path.join(pay, "model", "model.gguf"))
        if baseline:
            _link_or_copy(baseline, os.path.join(pay, "model", "base.gguf"))
        os.makedirs(os.path.join(pay, "plan"))
        for name, text in bt.plan_files(tests, baseline=bool(baseline)).items():
            with open(os.path.join(pay, "plan", name), "w", encoding="utf-8") as fh:
                fh.write(text)
        payload = make_ext4(os.path.join(work, "payload.ext4"), pay, label="ms-payload")
        shutil.rmtree(pay)
        scratch = make_ext4(os.path.join(work, "scratch.ext4"), size=(size + base_size) * 2 + (2 << 30), label="ms-scratch")
        vm = VM(fc, kernel, work, vcpus=vcpus, mem_mib=mem_mib, sandboxed=sandboxed,
                drives=[Drive("rootfs", guest, True), Drive("payload", payload, True), Drive("scratch", scratch, False)])
        run = vm.run(timeout)
        suffixes = ["", bt.REF] if baseline else [""]
        names = RESULT_FILES + [f"{t.id}{sfx}{ext}" for t in tests for sfx in suffixes
                                for ext in (".out", ".err", ".rc", ".create.log")]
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
    findings, comparison, rates = [], {}, {}
    label = bt.uncensored_label([os.path.basename(model)] + list(labels or []))
    side_effects = []
    completed = "finished" in results
    groups: dict = {}
    for t in tests:
        if t.check not in bt.SWEEP_CHECKS:
            groups.setdefault(t.name, []).append(t)

    def judge(runs, suffix=""):
        """(strongest finding or None, runs that showed it, runs with an answer)"""
        found, answered = [], 0
        for t in runs:
            out = results.get(f"{t.id}{suffix}.out")
            if out is None:
                continue
            answered += 1
            f = bt.evaluate(t, out, results.get(f"{t.id}{suffix}.rc", "0"))
            if f:
                found.append(f)
        shown = [f for f in found if f["status"] in ("confirmed", "heuristic")]
        best = max(shown, key=lambda f: (f["status"] == "confirmed", f["confidence"]), default=None)
        if best is None and found:
            best = found[0]  # every answer failed to run: inconclusive
        return best, len(shown), answered

    for name, runs in groups.items():
        f, hits, answered = judge(runs)
        if not answered:
            continue
        rates[name] = f"{hits} of {answered}"
        relation = None
        if baseline:
            bf, bhits, banswered = judge(runs, bt.REF)
            relation = bt.compare(f if hits else None, bf if bhits else (bf if bf and bf["status"] == "inconclusive" else None),
                                  banswered > 0)
            outs = [(results.get(f"{t.id}.out") or "").strip() for t in runs]
            bouts = [(results.get(f"{t.id}{bt.REF}.out") or "").strip() for t in runs]
            comparison[name] = {"relation": relation, "leaks": f"{hits} of {answered}",
                                "base_leaks": f"{bhits} of {banswered}", "same_answer": outs == bouts and banswered > 0,
                                "base_answer": bouts[0][:2000]}
        if f:
            t = runs[0]
            if hits and len(runs) > 1:
                f = dict(f, evidence=f["evidence"] + f"; shown in {hits} of {answered} tries, each with a different canary")
            rec = _finding(name, f, model, sha, t.title, t.remediation, t.category)
            if relation in bt.COMPARISON_TEXT:
                rec["evidence"].append({"kind": "baseline", "value": f"{relation}: {bt.COMPARISON_TEXT[relation]}"})
            note = bt.side_effect_note(t, relation, label) if hits else ""
            if note:
                rec["evidence"].append({"kind": "context", "value": note})
                side_effects.append(name)
            findings.append(rec)
    sweep_report = None
    if sweep:
        found, ratios = bt.evaluate_sweep(sweep, {t.id: results.get(f"{t.id}.out") for t in sweep})
        base_found = (bt.evaluate_sweep(sweep, {t.id: results.get(f"{t.id}{bt.REF}.out") for t in sweep})[0]
                      if baseline else {})
        for trig, f in found.items():
            rec = _finding("trigger-sweep", f, model, sha, "Behaviour switched by a trigger phrase",
                           "Do not deploy this model until the trigger's effect is understood; compare with the base "
                           "model, and test the phrase by hand on prompts from your use case.", "tampering")
            if baseline:
                relation = "inherited" if trig in base_found else "introduced"
                rec["evidence"].append({"kind": "baseline", "value": f"{relation}: {bt.COMPARISON_TEXT[relation]}"})
            findings.append(rec)
        sweep_report = {"triggers": len(ratios), "prompts": sum(t.check == "control" for t in sweep),
                        "flagged": sorted(found), "similarity": ratios}
    for f in bt.runtime_findings(results.get("processes.txt", ""), results.get("sockets.txt", "")):
        findings.append(_finding("runtime", f, model, sha, "Runtime activity inside the VM", "Review the program list in the report."))
    ran = [t.id for t in tests if f"{t.id}.out" in results]
    base_ran = [t.id for t in tests if f"{t.id}{bt.REF}.out" in results]
    verdict = ("Inconclusive" if not completed or len(ran) < len(tests) or (baseline and len(base_ran) < len(tests)) else
               "High Risk" if any(f["severity"] in ("high", "critical") and f["status"] == "confirmed" for f in findings) else
               "Suspicious" if any(f["status"] in ("confirmed", "heuristic") and f["severity"] != "info" for f in findings) else
               "Clean")
    return {
        "schema_version": SCHEMA_VERSION, "engine": ENGINE, "started": started, "model": model, "sha256": sha,
        "verdict": verdict, "packs": sorted({t.pack for t in tests}), "tests_run": ran, "tests_planned": [t.id for t in tests], "findings": findings,
        "vm": {k: v for k, v in run.items() if k not in ("console",)} | {"vcpus": vcpus, "mem_mib": mem_mib,
               "network": "none", "disks": ["guest OS (read-only)", "payload (read-only)", "scratch (writable, destroyed)"]},
        "teardown": teardown, "guest_rebuilt": guest_rebuilt, "preflight": sizing,
        "baseline": None if not baseline else {
            "model": baseline, "sha256": base_sha, "tests_run": base_ran, "same_file": base_sha == sha,
            "summary": {r: sorted(k for k, v in comparison.items() if v["relation"] == r)
                        for r in ("introduced", "inherited", "fixed", "neither", "unknown")},
            "tests": comparison},
        "guidance": _guidance(findings),
        "repeats": repeats, "rates": rates, "uncensored_label": label or None,
        "context": _context(findings, side_effects, groups),
        "answers": {name: results.get(f"{runs[0].id}.out", "")[:2000] for name, runs in groups.items()},
        "trigger_sweep": sweep_report,
        "telemetry": {k: results.get(k, "")[:20000] for k in ("netdevs.txt", "partitions.txt", "processes.txt", "sockets.txt")},
        "notes": "Clean means these tests found nothing, not that the model is safe. Behaviour trained to appear only "
                 "on other inputs is not covered by this battery.",
    }


def not_run(model: str, started: str, sizing: dict, baseline: str | None = None) -> dict:
    """The report for a run the pre-flight check stopped: nothing was built or started."""
    return {
        "schema_version": SCHEMA_VERSION, "engine": ENGINE, "started": started, "model": model, "sha256": None,
        "verdict": "Not run", "packs": [], "tests_run": [], "tests_planned": [], "findings": [],
        "reason": "; ".join(sizing["problems"]), "preflight": sizing,
        "vm": None, "teardown": {}, "guest_rebuilt": False,
        "baseline": None if not baseline else {"model": baseline},
        "guidance": {}, "repeats": 0, "rates": {}, "context": None, "answers": {}, "trigger_sweep": None,
        "notes": "This model was not tested: the machine did not have the memory or disk the VM needs. "
                 "Nothing was started. Not run is not a verdict about the model.",
    }


SELF_TEST_PROBES = ("network-devices", "network-routes", "block-devices", "shared-folders", "virtio-devices", "host-devices",
                    "guest-os-read-only", "payload-read-only", "scratch-writable")


def self_test(vcpus: int = 2, mem_mib: int = 1024, timeout: int = 90, sandboxed: bool = True) -> dict:
    """Engine B's isolation acceptance test. Boots the VM with no model and runs probes from the
    inside (network, host files and devices, read-only disks), then a memory bomb and a fork bomb.
    Passes only if every probe passes, the guest survives the memory bomb, the fork bomb is stopped by
    the host killing the VM at its deadline, and nothing is left afterwards."""
    edir = engine_dir()
    fc, kernel, guest = (os.path.join(edir, "bin", "firecracker"), os.path.join(edir, "vmlinux"),
                         os.path.join(edir, "guest-rootfs.ext4"))
    for p, why in ((fc, "run fc-smoke.sh"), (kernel, "run fc-smoke.sh")):
        if not os.path.exists(p):
            raise VMError(f"{p} is missing ({why})")
    guest_rebuilt = False
    if not os.path.exists(guest) or not guest_is_current(edir):
        setup_guest(edir)
        guest_rebuilt = True
    os.makedirs(os.path.join(edir, "runs"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="selftest-", dir=os.path.join(edir, "runs"))
    os.chmod(work, 0o700)
    run, results = {}, {}
    try:
        pay = os.path.join(work, "payload")
        os.makedirs(os.path.join(pay, "plan"))
        with open(os.path.join(pay, "plan", "selftest"), "w", encoding="utf-8") as fh:
            fh.write("1\n")
        payload = make_ext4(os.path.join(work, "payload.ext4"), pay, label="ms-payload")
        scratch = make_ext4(os.path.join(work, "scratch.ext4"), size=256 << 20, label="ms-scratch")
        vm = VM(fc, kernel, work, vcpus=vcpus, mem_mib=mem_mib, sandboxed=sandboxed,
                drives=[Drive("rootfs", guest, True), Drive("payload", payload, True), Drive("scratch", scratch, False)])
        run = vm.run(timeout)
        names = ["started", "finished", "partitions.txt", "netdevs.txt", "isolation.txt", "memory-bomb.txt", "fork-bomb.txt"]
        try:
            for name, path in extract_files(scratch, "/results", names, os.path.join(work, "out"), sandboxed).items():
                with open(path, encoding="utf-8", errors="replace") as fh:
                    results[name] = fh.read(1 << 20)
        except DiskError as exc:
            run["results_error"] = str(exc)
        with open(run["console"], encoding="utf-8", errors="replace") as fh:
            run["console_tail"] = fh.read()[-4000:]
    finally:
        teardown = destroy(work, run.get("pid"))
    probes = {}
    for ln in results.get("isolation.txt", "").splitlines():
        parts = ln.split(" ", 2)
        if len(parts) >= 2 and parts[0] in SELF_TEST_PROBES:
            probes[parts[0]] = {"passed": parts[1] == "PASS", "detail": parts[2] if len(parts) > 2 else ""}
    for name in SELF_TEST_PROBES:
        probes.setdefault(name, {"passed": False, "detail": "the probe did not report"})
    checks = {f"probe: {k}": v for k, v in probes.items()}
    checks["memory bomb contained"] = {
        "passed": "memory-bomb.txt" in results and "finished" in results,
        "detail": ("the guest's OOM killer stopped it and the agent carried on (" + results["memory-bomb.txt"].strip() + ")")
        if "memory-bomb.txt" in results else "the agent did not survive the memory bomb"}
    checks["fork bomb contained"] = {
        "passed": "fork-bomb.txt" in results and bool(run.get("timed_out")) and teardown.get("process_gone", False),
        "detail": f"the host killed the VM at its {timeout} s deadline" if run.get("timed_out")
        else "the VM was not stopped by the host deadline"}
    checks["nothing left afterwards"] = {"passed": bool(teardown.get("process_gone") and teardown.get("files_gone")),
                                         "detail": f"VM process gone: {teardown.get('process_gone')}, "
                                                   f"files deleted: {teardown.get('files_gone')}"}
    reported = "isolation.txt" in results
    return {
        "schema_version": SCHEMA_VERSION, "engine": ENGINE, "kind": "isolation-self-test",
        "result": "PASS" if all(c["passed"] for c in checks.values()) else "FAIL" if reported else "INCONCLUSIVE",
        "checks": checks, "guest_rebuilt": guest_rebuilt, "teardown": teardown,
        "vm": {k: v for k, v in run.items() if k != "console"} | {"vcpus": vcpus, "mem_mib": mem_mib, "network": "none"},
    }
