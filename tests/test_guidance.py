"""Every check and behavioural rule has in-depth guidance with working references, and the reports show it."""

import json
import re

from modelsentry import Options, scan_paths
from modelsentry import _fixtures as fx
from modelsentry.behavior import battery as bt
from modelsentry.core import CHECKS
from modelsentry.guidance import GUIDE, REFS, guide, markdown
from modelsentry.report import render_html, render_sarif, to_dict


def test_every_check_and_behavioural_rule_has_guidance():
    rules = set(CHECKS) | {"behavior." + t.id.replace("-", "_") for t in bt.battery()} | {
        "behavior.trigger_sweep", "behavior.runtime"}
    assert rules - set(GUIDE) == set()
    for check, g in GUIDE.items():
        assert g["problem"] and g["risk"] and g["fix"] and g["reject"] and g["refs"], check
        assert all(k in REFS for k in g["refs"]), check


def test_references_are_well_formed_and_used():
    used = {k for g in GUIDE.values() for k in g["refs"]}
    assert used == set(REFS)  # no dead entries
    for title, url in REFS.values():
        assert title and re.fullmatch(r"https://[\w.-]+\.[a-z]{2,}/\S*", url), url


def test_reports_carry_the_guidance(tmp_path):
    p = fx.build_gguf(tmp_path / "bad.gguf", template=fx.POISONED_TEMPLATE)
    scan = scan_paths([p], Options(), jobs=1)
    html = render_html(scan)
    assert "Why this matters and how to fix it" in html and "https://genai.owasp.org/" in html
    d = to_dict(scan)
    checks = {f.check for r in scan.files for f in r.findings if f.severity != "info"}
    assert set(d["guidance"]) == {c for c in checks if c in GUIDE} and d["guidance"]
    sarif = render_sarif(scan)
    rules = {r["id"]: r for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
    assert rules["template.ssti"]["helpUri"].startswith("https://") and "**How to fix it.**" in rules["template.ssti"]["help"]["markdown"]
    json.dumps(d)


def test_markdown_lists_steps_and_links():
    md = markdown("pickle.imports")
    assert "1. " in md and "[CWE-502" in md and markdown("no.such.check") == "" and guide("no.such.check") is None
