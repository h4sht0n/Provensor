"""M5: policy as code, Markdown summaries and the SARIF view of policy violations."""

import json
import os

import pytest

from modelsentry import Options, scan_paths
from modelsentry import _fixtures as fx
from modelsentry.cli import main
from modelsentry.policy import PolicyError, base_allowed, evaluate, load, validate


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
                    "denied_formats": ["pickle"], "required_checks": ["gguf.weights"], "require_full_scan": True,
                    "allowed_base_models": ["Qwen/*"]})
    res = evaluate(scan_paths([str(d)], Options(deep=False)), pol)
    rules = {(os.path.basename(v["path"]), v["rule"]) for v in res["violations"]}
    assert res["result"] == "fail"
    assert ("", "policy.full_scan") in rules
    assert ("code-exec.pkl", "policy.format") in rules and ("code-exec.pkl", "policy.verdict") in rules
    assert ("lambda-layer.keras", "policy.format") in rules
    assert ("clean-model.gguf", "policy.base_model") in rules and ("clean-model.gguf", "policy.required_check") in rules
    assert ("tokenizer_config.json", "policy.verdict") in rules and ("clean.safetensors", "policy.format") not in rules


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
