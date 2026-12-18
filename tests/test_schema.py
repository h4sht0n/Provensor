"""Findings schema v1: every exported finding validates, IDs are stable, statuses follow the rules."""

import json
import os
from importlib import resources

import pytest

from modelsentry import Options, scan_paths
from modelsentry import _fixtures as fx
from modelsentry.report import render_sarif, to_dict
from modelsentry.schema import finding_id, status

jsonschema = pytest.importorskip("jsonschema")
SCHEMA = json.loads(resources.files("modelsentry").joinpath("schemas/finding-v1.json").read_text("utf-8"))


def _scan(tmp_path):
    d = tmp_path / "m"
    d.mkdir(parents=True)
    fx.build_gguf(d / "bad.gguf", template=fx.POISONED_TEMPLATE)
    (d / "evil.pkl").write_bytes(b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00id\x85R.")
    (d / "config.json").write_text('{"auto_map": {"AutoModel": "modeling_x.X"}}')
    return scan_paths([str(d)], Options())


def test_every_exported_finding_matches_the_schema(tmp_path):
    out = to_dict(_scan(tmp_path))
    assert out["schema_version"] == "1.0" and out["findings"]
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    validator = jsonschema.Draft202012Validator(SCHEMA)
    for f in out["findings"]:
        validator.validate(f)
    assert len(out["findings"]) == sum(len(x["findings"]) for x in out["files"])
    assert json.loads(json.dumps(out)) == out  # plain JSON, nothing that only Python can read


def test_ids_are_stable_across_runs_and_folders(tmp_path):
    a = {f["id"] for f in to_dict(_scan(tmp_path / "one"))["findings"]}
    b = {f["id"] for f in to_dict(_scan(tmp_path / "two"))["findings"]}
    # IDs depend on content hash, rule and location, so the same files elsewhere get the same IDs.
    assert a == b and len(a) == len(to_dict(_scan(tmp_path / "three"))["findings"])


def test_id_changes_when_content_changes():
    assert finding_id("pickle.imports", "a" * 64, "x", "", "t") != finding_id("pickle.imports", "b" * 64, "x", "", "t")


@pytest.mark.parametrize("check,severity,want", [
    ("pickle.imports", "critical", "confirmed"),
    ("pickle.imports", "medium", "suspected"),
    ("gguf.weights", "high", "heuristic"),
    ("content.exec", "critical", "heuristic"),
    ("pickle.parse", "info", "informational"),
])
def test_status_rules(check, severity, want):
    assert status(check, severity) == want


def test_sarif_carries_stable_fingerprints(tmp_path):
    scan = _scan(tmp_path)
    ids = {f["id"] for f in to_dict(scan)["findings"]}
    results = render_sarif(scan)["runs"][0]["results"]
    assert {r["partialFingerprints"]["modelsentryFindingId/v1"] for r in results} == ids
    assert all(r["properties"]["status"] in ("confirmed", "suspected", "heuristic", "informational") for r in results)
