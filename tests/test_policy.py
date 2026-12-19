"""M5: policy as code, Markdown summaries and the SARIF view of policy violations."""

import json
import os

import pytest

from modelsentry import Options, scan_paths
from modelsentry import _fixtures as fx
from modelsentry.cli import main
from modelsentry.policy import ALWAYS, PolicyError, base_allowed, evaluate, load, validate


def _write(tmp_path, data, name="policy.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data) if name.endswith(".json") else data)
    return str(p)


def _base_gguf(path, repo_url=None, name=None, org=None):
    kv = [fx.kv_u32("general.base_model.count", 1)]
    if repo_url:
        kv.append(fx.kv_str("general.base_model.0.repo_url", repo_url))
    if name:
        kv.append(fx.kv_str("general.base_model.0.name", name))
    if org:
        kv.append(fx.kv_str("general.base_model.0.organization", org))
    return fx.build_gguf(path, extra_kv=kv)


@pytest.mark.parametrize("data, msg", [
    ({"name": "x"}, "policy: 1"), ({"policy": 1, "fail_on": "never"}, "fail_on"),
    ({"policy": 1, "allowed_formats": ["exe"]}, "unknown 'exe'"), ({"policy": 1, "required_checks": ["nope"]}, "unknown 'nope'"),
    ({"policy": 1, "colour": "blue"}, "unknown rule 'colour'"), ({"policy": 1, "require_full_scan": "yes"}, "true or false"),
    ([1, 2], "mapping"),
])
def test_bad_policies_are_rejected_with_a_reason(data, msg):
    with pytest.raises(PolicyError, match=msg):
        validate(data)


def test_yaml_policy_loads_with_its_hash(tmp_path):
    pytest.importorskip("yaml")
    path = _write(tmp_path, "policy: 1\nname: Prod\nfail_on: review\nallowed_formats: [gguf]\n", "p.yml")
    pol = load(path)
    assert pol["name"] == "Prod" and pol["allowed_formats"] == ["gguf"] and len(pol["sha256"]) == 64
    with pytest.raises(PolicyError, match="not valid YAML"):
        load(_write(tmp_path, "policy: [1\n", "bad.yaml"))
    with pytest.raises(PolicyError, match="constructor"):  # safe_load only: no Python objects
        load(_write(tmp_path, "policy: !!python/object/apply:os.system ['id']\n", "evil.yaml"))


def test_every_rule_reports_the_file_and_the_reason(tmp_path):
    d = tmp_path / "demo"
    assert main(["demo", str(d)]) == 0
    pol = validate({"policy": 1, "fail_on": "review", "allowed_formats": ["gguf", "safetensors", "onnx"],
                    "denied_formats": ["pickle"], "required_checks": ["gguf.weights", "generic.embedded_exec"],
                    "require_full_scan": True,
                    "allowed_base_models": ["Qwen/*"]})
    res = evaluate(scan_paths([str(d)], Options(deep=False)), pol)
    rules = {(os.path.basename(v["path"]), v["rule"]) for v in res["violations"]}
    assert res["result"] == "fail"
    assert ("", "policy.full_scan") in rules
    assert ("code-exec.pkl", "policy.format") in rules and ("code-exec.pkl", "policy.verdict") in rules
    assert ("lambda-layer.keras", "policy.format") in rules
    assert ("clean-model.gguf", "policy.base_model") in rules and ("clean-model.gguf", "policy.required_check") in rules
    assert ("tokenizer_config.json", "policy.verdict") in rules and ("clean.safetensors", "policy.format") not in rules
    # The executable search does not apply to pickles (they are checked opcode by opcode): no violation there.
    full = evaluate(scan_paths([str(d)], Options()), pol)
    assert not [v for v in full["violations"] if v["rule"] == "policy.required_check"]


def _one_of_each(tmp_path) -> dict:
    """A clean file of every model format, by the format name the scanner gives it."""
    import io
    import pickle
    import zipfile
    import numpy as np
    paths = {"gguf": fx.build_gguf(tmp_path / "m.gguf"), "safetensors": fx.build_safetensors(tmp_path / "m.safetensors"),
             "torch-zip": fx.build_torch_zip(tmp_path / "m.pt"), "onnx": fx.build_onnx(tmp_path / "m.onnx"),
             "keras": fx.build_keras(tmp_path / "m.keras")}
    (tmp_path / "m.pkl").write_bytes(pickle.dumps({"weights": [1.0, 2.0, 3.0], "name": "demo"}))
    np.save(tmp_path / "m.npy", np.arange(64, dtype=np.float32))
    np.savez(tmp_path / "m.npz", a=np.arange(8), b=np.ones(4))
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as zf:
        zf.writestr("notes/readme.txt", "weights are elsewhere")
    (tmp_path / "m.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 256)
    buf = io.BytesIO()
    buf.write(b"\x0a\x10" + b"\x0a\x05Const" + b"\x12\x07" + b"Const\0\0")  # a node named Const of op Const
    (tmp_path / "saved_model.pb").write_bytes(buf.getvalue() + b"\0" * 64)
    paths.update({"pickle": str(tmp_path / "m.pkl"), "npy": str(tmp_path / "m.npy"), "npz": str(tmp_path / "m.npz"),
                  "zip": str(tmp_path / "m.zip"), "hdf5": str(tmp_path / "m.h5"), "tf-pb": str(tmp_path / "saved_model.pb")})
    return paths


def test_the_always_map_matches_what_complete_scans_list(tmp_path):
    """ALWAYS must name exactly checks that a complete scan lists, or a policy would report false violations."""
    pytest.importorskip("numpy")
    from modelsentry.policy import MODEL_FORMATS
    assert set(ALWAYS) == set(MODEL_FORMATS)
    for fmt, path in _one_of_each(tmp_path).items():
        for deep in (True, False):
            rep = scan_paths([path], Options(deep=deep)).files[0]
            assert rep.format == fmt, (path, rep.format, rep.error)
            missing = [c for c in ALWAYS[fmt] if c not in rep.checks]
            assert not missing, (fmt, deep, missing, sorted(rep.checks))


def test_a_scan_that_stopped_early_breaks_a_required_check(tmp_path):
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(b"GGUF" + b"\x03\0\0\0" + b"\xff" * 40)  # the header cannot be parsed
    scan = scan_paths([str(broken)], Options())
    assert scan.files[0].checks["gguf.weights"].status == "not_run"
    pol = validate({"policy": 1, "fail_on": "unsafe", "required_checks": ["gguf.weights", "gguf.tensors"]})
    assert sorted(v["detail"].split(" ")[0] for v in evaluate(scan, pol)["violations"]) == ["gguf.tensors", "gguf.weights"]
    del scan.files[0].checks["gguf.weights"]  # even if a scanner forgets to list it, the policy notices
    assert any("stopped before it" in v["detail"] for v in evaluate(scan, pol)["violations"])
    # A check that does not apply to the format never counts: the executable search on a pickle.
    pkl = tmp_path / "m.pkl"
    pkl.write_bytes(__import__("pickle").dumps([1, 2, 3]))
    res = evaluate(scan_paths([str(pkl)], Options()), validate({"policy": 1, "required_checks": ["generic.embedded_exec"]}))
    assert res["result"] == "pass"


def test_base_models_are_matched_from_gguf_metadata(tmp_path):
    ok = _base_gguf(tmp_path / "ok.gguf", repo_url="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct")
    other = _base_gguf(tmp_path / "other.gguf", name="Mystery Model", org="Someone")
    scan = scan_paths([ok, other], Options())
    assert {os.path.basename(r.path): r.info.get("base models") for r in scan.files} == {
        "ok.gguf": "Qwen/Qwen2.5-7B-Instruct", "other.gguf": "Someone/Mystery Model"}
    res = evaluate(scan, validate({"policy": 1, "allowed_base_models": ["qwen/qwen2.5-*"]}))
    assert [(os.path.basename(v["path"]), v["detail"]) for v in res["violations"]] == [
        ("other.gguf", "base model Someone/Mystery Model is not on the allowed list")]
    assert base_allowed("Someone/Mystery Model", ["someone/mystery_model"])


def test_policy_decides_the_exit_code_and_reaches_every_report(tmp_path, capsys):
    good = fx.build_gguf(tmp_path / "m.gguf")
    pol = _write(tmp_path, {"policy": 1, "name": "Only safetensors", "allowed_formats": ["safetensors"]})
    lax = _write(tmp_path, {"policy": 1, "name": "Anything clean"}, "lax.json")
    rep = tmp_path / "r"
    common = ["--no-progress", "--no-isolation", "--report-dir", str(rep), "--formats", "html,json,sarif,md"]
    assert main(["scan", good, "--policy", lax] + common) == 0
    assert main(["scan", good, "--policy", pol] + common) == 2
    out = capsys.readouterr().out
    assert "Policy Only safetensors: NOT MET, 1 violation(s)" in out and "gguf is not one of the allowed formats" in out
    files = sorted(os.listdir(rep))
    last = {f.rsplit(".", 1)[1]: rep / f for f in files}
    doc = json.loads(last["json"].read_text())
    assert doc["policy"]["result"] == "fail" and doc["policy"]["violations"][0]["rule"] == "policy.format"
    sarif = json.loads(last["sarif"].read_text())
    res = [r for r in sarif["runs"][0]["results"] if r["ruleId"] == "policy.format"]
    assert res and res[0]["level"] == "error" and res[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"].endswith("m.gguf")
    assert any(r["id"] == "policy.format" for r in sarif["runs"][0]["tool"]["driver"]["rules"])
    assert "NOT MET" in last["html"].read_text() and "not met (1 violation(s))" in last["md"].read_text()
    with pytest.raises(SystemExit) as exc:  # a missing policy stops before anything is scanned
        main(["scan", good, "--policy", str(tmp_path / "missing.json")] + common)
    assert exc.value.code == 1


def test_markdown_keeps_hostile_names_inert(tmp_path):
    from modelsentry.report import render_markdown
    name = tmp_path / "a|b`<img src=x onerror=alert(1)>.pkl"
    name.write_bytes(fx.malicious_pickle() if hasattr(fx, "malicious_pickle") else b"\x80\x04cos\nsystem\n(S'id'\ntR.")
    md = render_markdown(scan_paths([str(name)], Options()))
    row = next(l for l in md.splitlines() if ".pkl" in l)
    assert row.count("`") == 2 and "\\|" in row and "a|b" not in row  # the name stays one code span in one cell
