"""Policy as code: an organisation's rules for which model files may be used, checked against a scan.

A policy file is YAML or JSON, version 1:

    policy: 1
    name: Production models
    fail_on: review                 # unsafe | review | incomplete (default: incomplete)
    allowed_formats: [gguf, safetensors, onnx]
    denied_formats: [pickle, torch-zip]
    required_checks: [gguf.template, generic.embedded_exec]
    require_full_scan: true
    allowed_base_models: ["Qwen/*", "meta-llama/Llama-3.1-8B-Instruct"]

Every rule is optional except `policy`. Format rules apply to model and archive files, not to the
configuration, template and documentation files beside them, which the verdict rule still covers.
A required check breaks the policy on a file when the scan lists it as partial or not run, or when it
is a check every complete scan of that format lists (see ALWAYS) and this scan does not, because it
stopped early. Checks that do not apply to a format (the embedded-executable search on a pickle,
which is read opcode by opcode instead) never count against it.

A scan meets the policy when no file breaks a rule; each broken rule is a violation with the file and
the reason. The policy file's SHA-256 is recorded in every report, so a result names the exact rules
it was judged by.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re

from .core import CHECKS, VERDICT_RANK, safe

VERSION = 1
MODEL_FORMATS = ("gguf", "safetensors", "pickle", "torch-zip", "npz", "npy", "keras", "hdf5", "onnx", "tf-pb", "zip")
# The checks that a complete scan lists for every file of a format. A required check from this map
# that a file's scan does not list at all means the scan stopped before reaching it (for example, a
# GGUF header that could not be parsed), which breaks the policy. Checks that depend on what a file
# holds (template.*, content.*, generic.integrity, ...) are not here: they count only where listed.
# tests/test_policy.py checks this map against real scans of every format.
_GENERIC = ("generic.embedded_exec", "generic.polyglot")
_ARCHIVE = ("archive.paths", "archive.bomb", "archive.members")
_PICKLE = ("pickle.parse", "pickle.imports", "pickle.structure")
ALWAYS = {
    "gguf": ("gguf.header", "gguf.metadata", "gguf.tensors", "gguf.padding", "gguf.trailing", "gguf.weights") + _GENERIC,
    "safetensors": ("st.header", "st.layout", "st.metadata") + _GENERIC,
    "pickle": _PICKLE + ("generic.polyglot",),
    "torch-zip": _ARCHIVE + _PICKLE,
    "keras": _ARCHIVE + ("keras.config",),
    "npz": _ARCHIVE + ("npy.header",),
    "zip": _ARCHIVE,
    "npy": ("npy.header",) + _GENERIC,
    "onnx": ("onnx.structure", "onnx.external", "onnx.ops") + _GENERIC,
    "hdf5": ("h5.lambda",) + _GENERIC,
    "tf-pb": ("tf.ops",) + _GENERIC,
}
FAIL_ON = {"unsafe": "UNSAFE", "review": "REVIEW", "incomplete": "INCOMPLETE"}
KEYS = {"policy", "name", "description", "fail_on", "allowed_formats", "denied_formats", "required_checks",
        "require_full_scan", "allowed_base_models"}
RULES = {
    "policy.verdict": "File verdict is at or above the policy's failure level",
    "policy.format": "File format is not allowed by the policy",
    "policy.required_check": "A check the policy requires did not run completely",
    "policy.full_scan": "The policy requires the full-file pass",
    "policy.base_model": "Base model is not on the policy's list",
}
MAX_SIZE = 1 << 20


class PolicyError(Exception):
    pass


def load(path: str) -> dict:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_SIZE + 1)
    except OSError as exc:
        raise PolicyError(f"cannot read the policy file: {safe(exc, 200)}") from None
    if len(raw) > MAX_SIZE:
        raise PolicyError("the policy file is larger than 1 MiB")
    text = raw.decode("utf-8", "replace")
    if path.lower().endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            raise PolicyError("YAML policy files need PyYAML (pip install pyyaml), or write the policy as JSON") from None
        try:
            data = yaml.safe_load(text)  # safe_load: plain data only, never Python objects
        except yaml.YAMLError as exc:
            raise PolicyError(f"the policy file is not valid YAML: {safe(exc, 200)}") from None
    else:
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise PolicyError(f"the policy file is not valid JSON: {safe(exc, 200)}") from None
    pol = validate(data)
    pol["file"] = path
    pol["sha256"] = hashlib.sha256(raw).hexdigest()
    return pol


def _strings(data: dict, key: str, allowed=None) -> list:
    v = data.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
        raise PolicyError(f"{key} must be a list of names")
    if allowed is not None:
        bad = [x for x in v if x not in allowed]
        if bad:
            raise PolicyError(f"{key}: unknown {', '.join(repr(safe(b, 60)) for b in bad[:5])} "
                              f"(known: {', '.join(sorted(allowed))})")
    return [x.strip() for x in v]


def validate(data) -> dict:
    if not isinstance(data, dict):
        raise PolicyError("the policy file must hold a mapping of rules")
    if data.get("policy") != VERSION:
        raise PolicyError(f"the policy file must start with `policy: {VERSION}` (the policy format version)")
    unknown = sorted(set(data) - KEYS)
    if unknown:
        raise PolicyError(f"unknown rule {safe(unknown[0], 60)!r} (known: {', '.join(sorted(KEYS))})")
    fail_on = data.get("fail_on", "incomplete")
    if fail_on not in FAIL_ON:
        raise PolicyError("fail_on must be unsafe, review or incomplete")
    full = data.get("require_full_scan", False)
    if not isinstance(full, bool):
        raise PolicyError("require_full_scan must be true or false")
    return {
        "name": safe(str(data.get("name") or "unnamed policy"), 120), "fail_on": fail_on,
        "allowed_formats": _strings(data, "allowed_formats", MODEL_FORMATS),
        "denied_formats": _strings(data, "denied_formats", MODEL_FORMATS),
        "required_checks": _strings(data, "required_checks", CHECKS),
        "require_full_scan": full,
        "allowed_base_models": _strings(data, "allowed_base_models"),
    }


def _norm(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lower())


def base_allowed(base: str, patterns: list) -> bool:
    return any(fnmatch.fnmatchcase(_norm(base), _norm(p)) for p in patterns)


def evaluate(scan, pol: dict) -> dict:
    """Checks every file of `scan` against the policy. Returns the result that reports show."""
    out = []

    def violate(r, rule, detail):
        out.append({"path": r.path if r is not None else "", "sha256": getattr(r, "sha256", "") or None,
                    "rule": rule, "detail": detail})

    if pol["require_full_scan"] and not scan.deep:
        violate(None, "policy.full_scan", "the scan ran with --no-deep; the policy requires the full-file pass")
    limit = VERDICT_RANK[FAIL_ON[pol["fail_on"]]]
    for r in scan.files:
        if r.verdict == "ERROR" or VERDICT_RANK[r.verdict] >= limit:
            violate(r, "policy.verdict", f"verdict {r.verdict}; the policy fails at {FAIL_ON[pol['fail_on']]} or worse")
        if r.format in MODEL_FORMATS:
            if r.format in pol["denied_formats"]:
                violate(r, "policy.format", f"{r.format} files are denied by the policy")
            elif pol["allowed_formats"] and r.format not in pol["allowed_formats"]:
                violate(r, "policy.format", f"{r.format} is not one of the allowed formats "
                                            f"({', '.join(pol['allowed_formats'])})")
        for c in pol["required_checks"]:
            ch = r.checks.get(c)
            if ch is None:
                if c in ALWAYS.get(r.format, ()):
                    violate(r, "policy.required_check", f"{c} did not run: the scan of this file stopped before it")
            elif ch.status in ("partial", "not_run") or ch.flag in ("partial", "not_run"):
                violate(r, "policy.required_check", f"{c} did not run completely" + (f": {ch.note}" if ch.note else ""))
        if pol["allowed_base_models"] and r.format == "gguf":
            bases = [b.strip() for b in str(r.info.get("base models", "")).split(",") if b.strip()]
            if not bases:
                violate(r, "policy.base_model", "the model does not declare a base model (general.base_model.*), so "
                                                "it cannot be checked against the allowed list")
            for b in bases:
                if not base_allowed(b, pol["allowed_base_models"]):
                    violate(r, "policy.base_model", f"base model {b} is not on the allowed list")
    return {"name": pol["name"], "file": pol.get("file", ""), "sha256": pol.get("sha256", ""),
            "result": "fail" if out else "pass", "violations": out,
            "rules": {k: v for k, v in pol.items() if k not in ("file", "sha256", "name")}}
