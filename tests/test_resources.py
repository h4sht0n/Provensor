"""Pre-flight and sizing for behavioural runs, Ollama names on the command line, and batches."""

import json
import os

import pytest

from modelsentry.behavior import resources as rs

GIB = 1 << 30


def test_small_model_fits_and_gets_the_minimum_vm(tmp_path):
    p = rs.plan(1 * GIB, 0, 24, str(tmp_path), mem_available=32 * GIB, disk_free=100 * GIB)
    assert p["fits"] and not p["problems"] and not p["advice"]
    assert p["mem_mib"] == 4096 and p["vcpus"] <= 4 and p["timeout"] == 1800


def test_large_model_that_does_not_fit_says_why(tmp_path):
    p = rs.plan(60 * GIB, 0, 24, str(tmp_path), mem_available=61 * GIB, disk_free=500 * GIB)
    assert not p["fits"]
    (why,) = p["problems"]
    assert "of memory" in why and "61.0 GiB is available" in why
    assert any("ollama stop" in a for a in p["advice"])
    p = rs.plan(60 * GIB, 0, 24, str(tmp_path), mem_available=200 * GIB, disk_free=50 * GIB)
    assert not p["fits"] and "free disk" in p["problems"][0]


def test_memory_follows_the_larger_of_model_and_base(tmp_path):
    p = rs.plan(2 * GIB, 8 * GIB, 48, str(tmp_path), mem_available=None, disk_free=100 * GIB)
    assert p["mem_mib"] == int(8 * 1024 * 1.5) + 2048
    assert p["fits"]  # memory unknown (not Linux): only the disk is checked


def test_explicit_values_win(tmp_path):
    p = rs.plan(30 * GIB, 0, 24, str(tmp_path), vcpus=3, mem_mib=9000, timeout=99,
                mem_available=64 * GIB, disk_free=100 * GIB)
    assert (p["vcpus"], p["mem_mib"], p["timeout"]) == (3, 9000, 99)


def test_auto_vcpus_and_timeout_scale_with_size():
    assert rs.auto_vcpus(1 * GIB, cores=20) == 4
    assert rs.auto_vcpus(5 * GIB, cores=20) == 8
    assert rs.auto_vcpus(70 * GIB, cores=20) == 16
    assert rs.auto_vcpus(70 * GIB, cores=8) == 6  # two cores stay with the host
    assert rs.auto_vcpus(70 * GIB, cores=2) == 2
    assert rs.auto_timeout(70 * GIB, 24, 16) > rs.auto_timeout(5 * GIB, 24, 8) >= 1800


def test_assessment_that_does_not_fit_is_not_run(tmp_path, monkeypatch):
    from modelsentry.behavior import assess as assess_mod
    edir = tmp_path / "engine"
    (edir / "bin").mkdir(parents=True)
    for f in ("bin/firecracker", "vmlinux", "guest-rootfs.ext4"):
        (edir / f).write_bytes(b"x")
    ollama = tmp_path / "ollama"
    ollama.write_bytes(b"x")
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 100)
    monkeypatch.setenv("MODELSENTRY_ENGINE_DIR", str(edir))
    monkeypatch.setattr(rs, "available_memory", lambda: 1 * GIB)
    monkeypatch.setattr(assess_mod, "setup_guest", lambda d: pytest.fail("nothing may be built"))
    rep = assess_mod.assess(str(model), ollama=str(ollama))
    assert rep["verdict"] == "Not run" and "of memory" in rep["reason"]
    assert rep["vm"] is None and rep["findings"] == [] and not rep["preflight"]["fits"]
    assert sorted(rep["preflight"]["automatic"]) == ["mem_mib", "timeout", "vcpus"]


def _ollama_tree(root, models):
    import hashlib
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    for name, data in models.items():
        repo, tag = name.split(":")
        mdir = root / "manifests" / "registry.ollama.ai" / ("library/" + repo if "/" not in repo else repo)
        mdir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        (root / "blobs" / f"sha256-{digest}").write_bytes(data)
        (mdir / tag).write_text(json.dumps({"layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"}]}))


def test_ollama_names_resolve_to_their_weights(tmp_path):
    from modelsentry.cli import resolve_models
    root = tmp_path / "models"
    _ollama_tree(root, {"qwen:latest": b"GGUF a", "qwen:0.5b": b"GGUF a", "llama:8b": b"GGUF b",
                        "llama:70b": b"GGUF c", "me/heretic:120b": b"GGUF d"})
    r = [str(root)]
    blob = lambda data: str(root / "blobs" / ("sha256-" + __import__("hashlib").sha256(data).hexdigest()))
    assert resolve_models(["ollama:qwen"], r) == [(blob(b"GGUF a"), "qwen:latest")]
    assert resolve_models(["ollama:qwen:0.5b"], r) == [(blob(b"GGUF a"), "qwen:0.5b")]
    assert resolve_models(["ollama:me/heretic"], r) == [(blob(b"GGUF d"), "me/heretic:120b")]  # its only tag
    with pytest.raises(ValueError, match="found llama:70b, llama:8b"):
        resolve_models(["ollama:llama"], r)
    with pytest.raises(ValueError, match="no Ollama model named nope"):
        resolve_models(["ollama:nope"], r)
    every = resolve_models(["ollama:all"], r)
    assert len(every) == 4  # qwen:latest and qwen:0.5b are one file, run once
    assert resolve_models(["/x/a.gguf", "ollama:llama:8b"], r) == [("/x/a.gguf", "a.gguf"), (blob(b"GGUF b"), "llama:8b")]


def test_a_batch_runs_each_model_and_reports_skips(tmp_path, monkeypatch, capsys):
    from modelsentry import cli
    from modelsentry.behavior import assess as assess_mod
    sys_path = [str(tmp_path / f"m{i}.gguf") for i in range(3)]
    for p in sys_path:
        open(p, "wb").write(b"x")
    calls = []

    class Static:
        def __init__(self, path):
            self.verdict = "UNSAFE" if path.endswith("m1.gguf") else "PASS"
            self.files = [type("F", (), {"format": "gguf", "info": {}})()]

    monkeypatch.setattr(cli, "scan_paths", lambda paths, *a, **k: Static(paths[0]))

    def fake_assess(path, **kw):
        calls.append((path, kw["preflight"]))
        if path.endswith("m2.gguf"):
            return assess_mod.not_run(path, "now", {"problems": ["needs 9.0 GiB of memory"], "advice": ["x"]})
        return {"verdict": "Clean", "model": path, "findings": [], "tests_run": [], "tests_planned": [], "vm": {"vcpus": 4, "mem_mib": 4096, "network": "none"},
                "preflight": {"automatic": ["vcpus"], "timeout": 1800}, "rates": {}, "answers": {},
                "teardown": {"process_gone": True, "files_gone": True}, "notes": "", "repeats": 3}

    monkeypatch.setattr(assess_mod, "assess", fake_assess)
    out = tmp_path / "r.json"
    assert cli.main(["behave", *sys_path, "--json", str(out)]) == 3
    assert [c[0] for c in calls] == [sys_path[0], sys_path[2]] and all(c[1] for c in calls)
    text = capsys.readouterr().out
    assert "Model 2 of 3" in text and "Summary of 3 models" in text and "rated the model UNSAFE" in text
    assert "This machine needs 9.0 GiB of memory." in text
    reps = json.loads(out.read_text())
    assert [r["verdict"] for r in reps] == ["Clean", "Not run", "Not run"]
    assert cli.main(["behave", *sys_path[:2], "--baseline", sys_path[0]]) == 1
