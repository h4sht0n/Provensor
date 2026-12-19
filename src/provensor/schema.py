"""Findings schema v1: one stable, engine-neutral record per finding.

Every finding from every engine is exported in this shape, so CI gates, SIEM exports and the future
platform depend on this module, not on the scanner's internal data classes. The JSON Schema that
describes it ships as `schemas/finding-v1.json`.

Status says how certain the *indicator* is, never the publisher's intent:
  confirmed      a deterministic check found the structure, high or critical severity
  suspected      a deterministic check found it, but its security impact is uncertain (low, medium)
  heuristic      a pattern or statistical check matched; it can be wrong either way
  informational  context, not a problem
"""

from __future__ import annotations

import hashlib

from .core import CHECKS, TOOL, VERSION

SCHEMA_VERSION = "1.0"
ENGINE_STATIC = "static"

# Checks whose result is a pattern match or a statistic rather than a parsed structure.
HEURISTIC_CHECKS = frozenset({
    "gguf.weights", "h5.lambda", "tf.ops", "content.exec", "content.injection", "content.exfil",
    "content.network", "content.obfuscation", "template.trigger", "docs.injection", "code.calls",
})

_CATEGORY_BY_CHECK = {
    "generic.integrity": "integrity", "remote.download": "integrity",
    "generic.polyglot": "embedded-payload", "generic.embedded_exec": "embedded-payload",
    "gguf.weights": "embedded-payload", "gguf.padding": "embedded-payload", "gguf.trailing": "embedded-payload",
    "onnx.external": "path-traversal", "archive.paths": "path-traversal",
    "onnx.ops": "native-code",
    "config.remote_code": "remote-code", "code.calls": "remote-code",
    "template.baseline": "tampering",
    "docs.injection": "prompt-injection", "content.injection": "prompt-injection",
    "content.exfil": "data-exfiltration", "content.network": "data-exfiltration",
    "policy.pickle": "policy",
}
_CATEGORY_BY_PREFIX = {
    "pickle": "unsafe-deserialization", "npy": "unsafe-deserialization", "yaml": "unsafe-deserialization",
    "keras": "embedded-code", "h5": "embedded-code", "tf": "embedded-code",
    "template": "template-code", "content": "template-code",
    "archive": "archive", "gguf": "container-structure", "st": "container-structure", "onnx": "container-structure",
    "generic": "container-structure",
}
_CONFIDENCE = {"confirmed": (0.95, "high"), "suspected": (0.7, "medium"), "heuristic": (0.4, "low"),
               "informational": (1.0, "high")}


def category(check: str) -> str:
    return _CATEGORY_BY_CHECK.get(check) or _CATEGORY_BY_PREFIX.get(check.split(".")[0], "other")


def status(check: str, severity: str) -> str:
    if severity == "info":
        return "informational"
    if check in HEURISTIC_CHECKS:
        return "heuristic"
    return "confirmed" if severity in ("high", "critical") else "suspected"


def finding_id(rule: str, sha256: str, path: str, location: str, title: str, evidence: str = "") -> str:
    """Stable across runs and machines for the same content: it hashes the rule, the file's content
    hash (or its path when no hash was computed), where in the file the finding is, and its evidence."""
    key = "\x1f".join((rule, sha256 or "path:" + path, location, title, evidence))
    return "PV-" + hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:20].upper()


def export_finding(rep, f, scan_options: dict) -> dict:
    st = status(f.check, f.severity)
    score, label = _CONFIDENCE[st]
    evidence = []
    if f.evidence:
        evidence.append({"kind": "excerpt", "value": f.evidence})
    if f.detail:
        evidence.append({"kind": "explanation", "value": f.detail})
    return {
        "schema_version": SCHEMA_VERSION,
        "id": finding_id(f.check, rep.sha256, rep.path, f.location, f.title, f.evidence),
        "engine": ENGINE_STATIC,
        "rule": f.check,
        "rule_title": CHECKS.get(f.check, f.check),
        "category": category(f.check),
        "severity": f.severity,
        "status": st,
        "confidence": {"score": score, "label": label},
        "title": f.title,
        "evidence": evidence,
        "artifact": {"path": rep.path, "label": rep.label, "format": rep.format, "size": rep.size,
                     "sha256": rep.sha256 or None, "location": f.location or None},
        "remediation": f.recommendation,
        "reproduce": {"tool": TOOL, "version": VERSION, "options": scan_options},
    }


def export_findings(scan) -> list:
    opts = {"deep": scan.deep, "strict": scan.strict}
    return [export_finding(r, f, opts) for r in scan.files for f in r.findings]
