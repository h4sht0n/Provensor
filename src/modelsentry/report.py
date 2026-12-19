"""Console, JSON, HTML and SARIF reports. Every string that comes from a scanned file is
escaped before it is printed or embedded."""

from __future__ import annotations

import hashlib
import html
import json
import os
import pathlib
import shlex

from .core import CHECKS, SEV_RANK, TOOL, VERDICT_TEXT, VERSION, fmt_size, safe
from .static.engine import FORMAT_NAMES
from .static.fmt_gguf import TPL
from .schema import SCHEMA_VERSION, export_finding, export_findings

LIMITS = [
    "Static analysis only. The tool never loads a model, so it cannot see behaviour trained into the weights "
    "(backdoored or poisoned models that respond maliciously to certain prompts).",
    "The check of unused GGUF weight blocks is a heuristic for the common quantisation types. It does not cover "
    "the IQ and ternary types or unused bits inside blocks that are otherwise in use, and its thresholds were not "
    "calibrated on a large set of real models. Data there cannot run by itself; it needs a loader elsewhere.",
    "A remote scan without --download reads only parts of each file. It cannot see the weights, so it ends in "
    "INCOMPLETE at best. Scan again after downloading, or use --download to scan in full before release.",
    "Chat-template checks are pattern and structure based. A new phrasing or obfuscation can evade them. For a "
    "certain answer, compare the template with the one published by the original model author.",
    "HDF5 and TensorFlow graphs are searched for known markers, not fully parsed, so those files never reach PASS.",
    "A PASS verdict means the checks listed in the report found nothing. It is not a guarantee of safety.",
]
STATUS_TEXT = {"pass": "passed", "finding": "finding", "partial": "partly run", "not_run": "not run"}


def file_actions(rep) -> list:
    """What to do about a file, most important first. Includes the exact sanitize command when one applies."""
    out = []
    q = shlex.quote(rep.path)
    real = [f for f in rep.findings if SEV_RANK[f.severity] >= 1]
    if rep.path.startswith("hf://"):
        if rep.verdict == "UNSAFE":
            out.append("Do not download this file.")
        elif rep.verdict == "ERROR":
            out.append(f"The file could not be analysed remotely ({rep.error}).")
        elif rep.verdict in ("INCOMPLETE", "PASS") and not rep.sha256:
            out.append("Nothing was found in the parts that were read. After downloading, run a full local scan "
                       "(or use `remote --download`, which scans in full before releasing the files).")
        for f in real:
            if f.recommendation and f.recommendation not in out:
                out.append(f.recommendation)
        return out
    checks = {f.check for f in real}
    if rep.verdict == "UNSAFE":
        out.append("Do not load this file. If it was already used with an agent or tool-calling setup, review what "
                   "that setup ran and treat the machine as possibly compromised.")
    if rep.verdict == "UNSUPPORTED":
        out.append("This file type is not covered, so it was not checked. Do not treat it as safe on the basis of this scan.")
    if rep.verdict == "ERROR":
        out.append(f"The file could not be analysed ({rep.error}). Download it again or inspect it by hand.")
    if rep.sanitizer == "gguf" and real:
        clean = shlex.quote(os.path.splitext(rep.path)[0] + ".clean.gguf")
        base = f"{TOOL} sanitize {q} -o {clean}"
        if checks & {"gguf.header", "gguf.tensors"}:
            out.append("The file structure itself is broken or crafted and cannot be rebuilt automatically. Get a clean copy.")
        else:
            tpl_bad = any(f.location.startswith(TPL) for f in real if f.check.startswith(("template.", "content.")))
            if tpl_bad:
                out.append(f"Rebuild the file with the original model's chat template: `{base} --replace-template original.jinja`. "
                           f"If you do not have it, remove the template: `{base} --strip-template`.")
            else:
                if "gguf.weights" in checks:
                    base += " --scrub-weights"
                out.append(f"Rebuild a clean copy, which drops hidden and trailing data and verifies the weights: `{base}`")
            out.append("Scan the rebuilt file before use; `sanitize` does this for you and prints the new verdict.")
    if rep.sanitizer == "torch" and real:
        st = shlex.quote(os.path.splitext(rep.path)[0] + ".safetensors")
        out.append(f"Convert to safetensors without running the pickle: `{TOOL} sanitize {q} -o {st}`. "
                   "This only succeeds when the file holds plain tensors; if it refuses, the file needs code to load "
                   "and should not be trusted.")
    for f in real:
        if f.recommendation and f.recommendation not in out:
            out.append(f.recommendation)
    if rep.verdict == "INCOMPLETE":
        notes = [f"{c.title}: {c.note}" for c in rep.checks.values() if c.status in ("partial", "not_run")]
        out.append("Nothing was found, but these checks did not run completely: " + "; ".join(notes))
    return out


def ensure_report_id(scan) -> str:
    """A short identifier that ties the HTML, JSON and PDF of one scan together."""
    if not scan.report_id:
        h = hashlib.sha256(f"{scan.started}|{scan.seconds}|{scan.targets}".encode())
        for r in scan.files:
            h.update(f"{r.path}|{r.sha256}|{r.verdict}|{len(r.findings)}".encode())
        day = scan.started[:10].replace("-", "")
        scan.report_id = f"MS-{day}-{h.hexdigest()[:8].upper()}"
    return scan.report_id


def _guide_html(check: str) -> str:
    """The in-depth guidance for a check, collapsed under the finding."""
    from .guidance import guide
    g = guide(check)
    if not g:
        return ""
    return ("<details class='guide'><summary>Why this matters and how to fix it</summary>"
            f"<p><b>What was found.</b> {_e(g['problem'])}</p><p><b>Why it matters.</b> {_e(g['risk'])}</p>"
            "<p><b>How to fix it.</b></p><ol>" + "".join(f"<li>{_code_ticks(s)}</li>" for s in g["fix"]) + "</ol>"
            f"<p><b>When not to use the model.</b> {_e(g['reject'])}</p><p><b>Read more:</b> "
            + " &middot; ".join(f"<a href='{_e(r['url'])}' rel='noopener noreferrer'>{_e(r['title'])}</a>"
                                for r in g["refs"]) + "</p></details>")


def guidance_for(checks) -> dict:
    from .guidance import guide
    return {c: guide(c) for c in sorted(set(checks)) if guide(c)}


def to_dict(scan) -> dict:
    return {
        "tool": TOOL, "version": VERSION, "report_id": ensure_report_id(scan), "environment": scan.environment,
        "suppression": scan.suppression, "policy": scan.policy or None, "started": scan.started, "seconds": round(scan.seconds, 2),
        "targets": scan.targets, "deep": scan.deep, "strict": scan.strict, "verdict": scan.verdict,
        "counts": scan.counts(), "source": scan.meta, "quarantined": scan.quarantined,
        "files": [{
            "path": r.path, "label": r.label, "format": r.format, "size": r.size, "sha256": r.sha256,
            "verdict": r.verdict, "error": r.error, "info": r.info, "seconds": round(r.seconds, 2),
            "checks": [{"id": c.id, "title": c.title, "status": c.status, "note": c.note} for c in r.checks.values()],
            "findings": [vars(f) for f in r.findings],
            "suppressed_findings": r.suppressed,
            "recommended_actions": file_actions(r),
        } for r in scan.files],
        "ignored": [{"path": p, "reason": why} for p, why in scan.ignored],
        "limits": LIMITS,
        "schema_version": SCHEMA_VERSION,
        "findings": export_findings(scan),  # flat list in the stable v1 schema (schemas/finding-v1.json)
        "guidance": guidance_for(f.check for r in scan.files for f in r.findings if f.severity != "info"),
    }


_COLORS = {"PASS": "32", "INCOMPLETE": "36", "UNSUPPORTED": "35", "ERROR": "35", "REVIEW": "33", "UNSAFE": "1;31"}


def render_text(scan, verbose: bool = False, color: bool = False) -> str:
    def badge(v):
        return f"\033[{_COLORS[v]}m[{v}]\033[0m" if color else f"[{v}]"

    lines = []
    for k, v in scan.meta.items():
        if v not in (None, ""):
            lines.append(f"{k}: {safe(v, 300)}")
    if scan.meta:
        lines.append("")
    passed = [r for r in scan.files if r.verdict == "PASS"]
    for r in scan.files:
        if r.verdict == "PASS" and not verbose:
            continue
        name = safe(r.path, 300) + (f"  ({safe(r.label, 80)})" if r.label else "")
        lines.append(f"{badge(r.verdict)} {name}")
        st = [c.status for c in r.checks.values()]
        lines.append(f"    {FORMAT_NAMES.get(r.format, r.format)}, {fmt_size(r.size)}; {len(st)} checks: "
                     f"{st.count('pass')} passed, {st.count('finding')} with findings, "
                     f"{st.count('partial') + st.count('not_run')} incomplete")
        if r.error:
            lines.append(f"    Error: {safe(r.error, 300)}")
        for f in r.findings:
            if f.severity == "info" and not verbose:
                continue
            where = f" [{f.location}]" if f.location else ""
            lines.append(f"    - {f.severity.upper()}: {f.title}{where}")
            if f.detail:
                lines.append(f"        {safe(f.detail, 400)}")
            if f.evidence and verbose:
                lines.append(f"        evidence: {f.evidence}")
        if verbose:
            for c in r.checks.values():
                lines.append(f"      [{STATUS_TEXT[c.status]:>10}] {c.title}" + (f" ({safe(c.note, 200)})" if c.note else ""))
        for a in file_actions(r)[:3] if r.verdict not in ("PASS",) else []:
            lines.append(f"    > {a}")
        lines.append("")
    if passed and not verbose:
        lines.append(f"{len(passed)} file(s) passed every check (listed in the report; -v prints them here).")
    if scan.ignored:
        lines.append(f"{len(scan.ignored)} file(s) or folder(s) were not model artifacts and were skipped (listed in the report).")
    reused = sum(1 for r in scan.files if r.info.get("cached result"))
    if reused:
        lines.append(f"{reused} file(s) had not changed since an earlier scan with this version and these options; "
                     "their results were reused (--no-cache scans them again).")
    sup = scan.suppression.get("findings suppressed", 0) if scan.suppression else 0
    if sup:
        lines.append(f"{sup} finding(s) were suppressed by the suppression file (listed in the report).")
    if scan.suppression.get("critical findings not suppressed"):
        lines.append(f"{scan.suppression['critical findings not suppressed']} critical finding(s) matched a suppression "
                     "but were kept: critical findings cannot be suppressed.")
    pol = scan.policy
    if pol:
        v = pol["violations"]
        lines.append(f"Policy {safe(pol['name'], 120)}: " + ("met" if not v else f"NOT MET, {len(v)} violation(s)"))
        for x in v[:20]:
            lines.append(f"  - {safe(x['path'] or 'scan', 200)}: {safe(x['detail'], 300)}")
        if len(v) > 20:
            lines.append(f"  ... and {len(v) - 20} more (listed in the report)")
    c = scan.counts()
    lines.append(f"Overall: {badge(scan.verdict)}  " + "  ".join(f"{k}={v}" for k, v in c.items() if v)
                 + f"  ({len(scan.files)} file(s), {scan.seconds:.1f}s)")
    lines.append(VERDICT_TEXT[scan.verdict])
    for q in scan.quarantined:
        lines.append(f"Quarantined: {safe(q['original_path'], 300)}  (id {q['id']})")
    return "\n".join(lines)


_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#5b6575;--line:#dfe3ea;--code:#f0f2f6}
@media(prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--fg:#e6e9ef;--mut:#9aa4b5;--line:#2c3340;--code:#232a35}}
details.guide{margin-top:6px;font-size:13px}details.guide summary{cursor:pointer;color:var(--mut)}
details.guide p,details.guide ol{margin:6px 0}details.guide a{color:inherit}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 10px}
.mut{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.b{display:inline-block;padding:2px 10px;border-radius:999px;font-weight:700;font-size:12px;letter-spacing:.04em;color:#fff;white-space:nowrap}
.PASS,.pass{background:#1f8a4c}.INCOMPLETE,.partial,.not_run{background:#2b7a9b}.UNSUPPORTED,.ERROR{background:#7a55b0}
.REVIEW,.medium{background:#b7791f}.UNSAFE,.critical{background:#c0362c}.high,.finding{background:#d2542a}.low{background:#6b7a90}.info{background:#8a94a6}
.hero{display:flex;gap:16px;align-items:center;flex-wrap:wrap}.hero .b{font-size:18px;padding:6px 18px}
.counts span{margin-right:14px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:6px 8px;border-top:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600;border-top:0}code,pre{font:13px ui-monospace,Menlo,Consolas,monospace;background:var(--code);border-radius:5px}
code{padding:1px 5px}pre{padding:8px 10px;margin:6px 0;white-space:pre-wrap;word-break:break-all}
details.file{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:12px 0}
details.file>summary{padding:12px 16px;cursor:pointer;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
details.file>div{padding:0 18px 16px}.path{font-weight:600;word-break:break-all}.f{border-left:4px solid var(--line);padding:6px 12px;margin:10px 0}
.f.critical{border-color:#c0362c}.f.high{border-color:#d2542a}.f.medium{border-color:#b7791f}.f.low,.f.info{border-color:#8a94a6}
div.f{background:none}.rec{margin:4px 0 0}ol,ul{margin:6px 0;padding-left:22px}li{margin:4px 0}h3{font-size:15px;margin:16px 0 6px}
"""


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _code_ticks(text: str) -> str:
    """Escapes text and shows `backtick` spans as code."""
    parts = _e(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def _policy_html(pol: dict) -> str:
    v = pol["violations"]
    cls = "UNSAFE" if v else "PASS"
    o = [f"<h2>Policy</h2><div class='card'><div class='hero'><span class='b {cls}'>{'NOT MET' if v else 'MET'}</span>"
         f"<div><strong>{_e(pol['name'])}</strong><div class='mut'>{len(v)} violation(s) &middot; policy file "
         f"<code>{_e(safe(pol['file'], 200))}</code> &middot; SHA-256 <code>{_e(pol['sha256'][:16])}</code></div></div></div>"]
    if v:
        o.append("<table><tr><th>File</th><th>Rule</th><th>Why</th></tr>" + "".join(
            f"<tr><td><code>{_e(safe(x['path'] or 'whole scan', 300))}</code></td><td>{_e(x['rule'])}</td>"
            f"<td>{_e(safe(x['detail'], 400))}</td></tr>" for x in v[:2000]) + "</table>")
    return "".join(o) + "</div>"


def render_markdown(scan) -> str:
    """A short summary for pull-request comments and CI job summaries. Names from scanned files are
    shown as code, so Markdown and HTML in them stay inert."""
    def code(x) -> str:
        t = safe(str(x), 200).replace("`", "'").replace("\n", " ").replace("|", "\\|")
        return f"`{t}`"

    def text(x) -> str:
        t = safe(str(x), 300).replace("\n", " ")
        for ch in "\\`*_{}[]<>()#+!|~":
            t = t.replace(ch, "\\" + ch)
        return t

    icon = {"PASS": "✅", "INCOMPLETE": "⚪", "UNSUPPORTED": "⚪", "ERROR": "⚠️", "REVIEW": "🟠", "UNSAFE": "🛑"}
    c = scan.counts()
    pol = scan.policy
    head = (f"### 🛑 {TOOL}: policy not met (verdict {scan.verdict})" if pol and pol["violations"] else
            f"### {icon.get(scan.verdict, '')} {TOOL}: {scan.verdict}" + (", policy met" if pol else ""))
    out = [head, "",
           text(VERDICT_TEXT[scan.verdict]) + f" {len(scan.files)} file(s) in {scan.seconds:.1f} s: "
           + ", ".join(f"{k} {v}" for k, v in c.items() if v) + "."]
    if pol:
        v = pol["violations"]
        out += ["", f"**Policy {text(pol['name'])}: {'met' if not v else f'not met ({len(v)} violation(s))'}**"]
        if v:
            out += ["", "| File | Rule | Why |", "| --- | --- | --- |"]
            out += [f"| {code(x['path'] or 'whole scan')} | {code(x['rule'])} | {text(x['detail'])} |" for x in v[:50]]
            if len(v) > 50:
                out.append(f"\n{len(v) - 50} more in the full report.")
    bad = [r for r in scan.files if r.verdict != "PASS"]
    if bad:
        out += ["", "| Verdict | File | Top finding |", "| --- | --- | --- |"]
        order = ["UNSAFE", "REVIEW", "ERROR", "UNSUPPORTED", "INCOMPLETE"]
        for r in sorted(bad, key=lambda r: order.index(r.verdict) if r.verdict in order else 9)[:50]:
            top = next((f for f in r.findings if f.severity != "info"), None)
            note = (f"{top.severity}: {top.title}" if top else r.error or
                    next((f"{c.title}: {c.note}" for c in r.checks.values() if c.status in ("partial", "not_run")), ""))
            out.append(f"| {icon.get(r.verdict, '')} {r.verdict} | {code(r.label or r.path)} | {text(note)} |")
        if len(bad) > 50:
            out.append(f"\n{len(bad) - 50} more in the full report.")
    out += ["", f"<sub>{TOOL} {VERSION} &middot; report {ensure_report_id(scan)}</sub>", ""]
    return "\n".join(out)


def render_html(scan) -> str:
    c = scan.counts()
    o = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
         "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'\">",
         "<meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>{TOOL} report: {scan.verdict}</title><style>{_CSS}</style></head><body><main>",
         "<h1>Model security scan report</h1>",
         f"<p class='mut'>Report {_e(ensure_report_id(scan))} &middot; {TOOL} {VERSION} &middot; {_e(scan.started)} &middot; {len(scan.files)} file(s) in "
         f"{scan.seconds:.1f}s &middot; full-file pass {'on' if scan.deep else 'off'} &middot; strict mode {'on' if scan.strict else 'off'}</p>",
         f"<div class='card'><div class='hero'><span class='b {scan.verdict}'>{scan.verdict}</span>"
         f"<div><strong>{_e(VERDICT_TEXT[scan.verdict])}</strong><div class='counts mut'>"
         + "".join(f"<span>{k}: {v}</span>" for k, v in c.items() if v) + "</div></div></div>",
         "<p class='mut'>Scanned: " + ", ".join(f"<code>{_e(safe(t, 200))}</code>" for t in scan.targets) + "</p></div>"]

    if scan.policy:
        o.append(_policy_html(scan.policy))
    if scan.environment:
        o.append("<h2>Scan details</h2><div class='card'><table>" + "".join(
            f"<tr><th style='width:220px'>{_e(k)}</th><td>{_e(safe(v, 300))}</td></tr>"
            for k, v in scan.environment.items()) + "</table></div>")
    if scan.meta:
        o.append("<h2>Source</h2><div class='card'><table>" + "".join(
            f"<tr><th style='width:220px'>{_e(k)}</th><td>{_e(safe(v, 400))}</td></tr>"
            for k, v in scan.meta.items() if v not in (None, "")) + "</table></div>")
    if scan.quarantined:
        o.append("<h2>Quarantined</h2><div class='card'><p class='mut'>These files were moved to the quarantine vault "
                 "and can no longer be loaded. Use <code>modelsentry quarantine list</code> to manage them.</p><ul>"
                 + "".join(f"<li><code>{_e(safe(q['original_path'], 300))}</code> &rarr; id <code>{_e(q['id'])}</code></li>"
                           for q in scan.quarantined) + "</ul></div>")
    todo = [(r, file_actions(r)) for r in scan.files if r.verdict != "PASS"]
    todo = [(r, a) for r, a in todo if a]
    o.append("<h2>Recommended actions</h2>")
    if not todo:
        o.append("<div class='card'>No action needed. Every check ran on every file and found nothing.</div>")
    for r, acts in todo:
        o.append(f"<div class='card'><span class='b {r.verdict}'>{r.verdict}</span> "
                 f"<span class='path'>{_e(safe(r.path, 300))}</span><ol>"
                 + "".join(f"<li>{_code_ticks(a)}</li>" for a in acts) + "</ol></div>")

    o.append("<h2>Files and checks</h2>")
    for r in sorted(scan.files, key=lambda r: -["PASS", "INCOMPLETE", "UNSUPPORTED", "ERROR", "REVIEW", "UNSAFE"].index(r.verdict)):
        st = [ch.status for ch in r.checks.values()]
        o.append(f"<details class='file'{' open' if r.verdict != 'PASS' else ''}><summary>"
                 f"<span class='b {r.verdict}'>{r.verdict}</span><span class='path'>{_e(safe(r.path, 300))}</span>"
                 f"<span class='mut'>{_e(FORMAT_NAMES.get(r.format, r.format))} &middot; {fmt_size(r.size)} &middot; "
                 f"{st.count('pass')}/{len(st)} checks passed</span></summary><div>")
        meta = [("Label", safe(r.label, 120))] if r.label else []
        meta += [("SHA-256", r.sha256 or "not computed"), ("Scan time", f"{r.seconds:.2f}s")]
        meta += [(k, safe(v, 200)) for k, v in r.info.items()]
        if r.error:
            meta.append(("Error", safe(r.error, 300)))
        o.append("<table>" + "".join(f"<tr><th style='width:180px'>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in meta) + "</table>")
        o.append(f"<h3>Findings ({len(r.findings)})</h3>")
        if not r.findings:
            o.append("<p class='mut'>None.</p>")
        for f in r.findings:
            o.append(f"<div class='f {f.severity}'><span class='b {f.severity}'>{f.severity.upper()}</span> "
                     f"<strong>{_e(f.title)}</strong>"
                     + (f" <span class='mut'>in {_e(f.location)}</span>" if f.location else "")
                     + (f"<div>{_e(safe(f.detail, 600))}</div>" if f.detail else "")
                     + (f"<pre>{_e(f.evidence)}</pre>" if f.evidence else "")
                     + (f"<div class='rec mut'>What to do: {_code_ticks(f.recommendation)}</div>"
                        if f.recommendation and f.severity != "info" else "")
                     + (_guide_html(f.check) if f.severity != "info" else "")
                     + f"<div class='mut' style='font-size:12px'>check: {_e(f.check)}</div></div>")
        if r.suppressed:
            o.append(f"<h3>Suppressed findings ({len(r.suppressed)})</h3>")
            for f in r.suppressed:
                o.append(f"<div class='f low'><span class='b info'>SUPPRESSED</span> <strong>{_e(f['title'])}</strong> "
                         f"<span class='mut'>({_e(f['severity'])}, check {_e(f['check'])})</span>"
                         f"<div class='mut'>Reason: {_e(safe(f['reason'], 300))}"
                         + (f" &middot; expires {_e(f['expires'])}" if f.get("expires") else "") + "</div></div>")
        o.append(f"<h3>Security checks performed ({len(r.checks)})</h3>")
        if r.checks:
            o.append("<table><tr><th style='width:110px'>Result</th><th>Check</th><th>Note</th></tr>" + "".join(
                f"<tr><td><span class='b {ch.status}'>{STATUS_TEXT[ch.status]}</span></td><td>{_e(ch.title)}"
                f"<div class='mut' style='font-size:12px'>{_e(ch.id)}</div></td><td>{_e(safe(ch.note, 300))}</td></tr>"
                for ch in r.checks.values()) + "</table>")
        else:
            o.append("<p class='mut'>No checks exist for this file type.</p>")
        o.append("</div></details>")

    if scan.ignored:
        o.append(f"<h2>Skipped files ({len(scan.ignored)})</h2><div class='card'><p class='mut'>These are not model "
                 "artifacts (documentation, images, plain text) and were not analysed.</p><ul>"
                 + "".join(f"<li><code>{_e(safe(p, 300))}</code></li>" for p, _ in scan.ignored[:500]) + "</ul></div>")
    o.append("<h2>What this scan does not cover</h2><div class='card'><ul>"
             + "".join(f"<li>{_e(x)}</li>" for x in LIMITS) + "</ul></div></main></body></html>")
    return "".join(o)


def render_sarif(scan) -> dict:
    level = {"critical": "error", "high": "error", "medium": "warning", "low": "note", "info": "note"}
    results = []
    for r in scan.files:
        try:
            uri = pathlib.Path(os.path.abspath(r.path)).as_uri()
        except ValueError:
            uri = r.path
        for f in r.findings:
            v1 = export_finding(r, f, {"deep": scan.deep, "strict": scan.strict})
            results.append({
                "ruleId": f.check, "level": level[f.severity],
                "message": {"text": f"{f.title}. {f.detail}".strip()},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
                "partialFingerprints": {"modelsentryFindingId/v1": v1["id"]},
                "properties": {"severity": f.severity, "location": f.location, "recommendation": f.recommendation,
                               "status": v1["status"], "confidence": v1["confidence"]["score"],
                               "category": v1["category"], "sha256": r.sha256 or None},
            })
    rules = [_sarif_rule(k, v) for k, v in CHECKS.items()]
    if scan.policy:
        from .policy import RULES
        rules += [{"id": k, "shortDescription": {"text": v}} for k, v in RULES.items()]
        for x in scan.policy["violations"]:
            try:
                uri = pathlib.Path(os.path.abspath(x["path"])).as_uri() if x["path"] else "."
            except ValueError:
                uri = x["path"]
            results.append({
                "ruleId": x["rule"], "level": "error",
                "message": {"text": f"Policy {scan.policy['name']}: {x['detail']}"},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
                "partialFingerprints": {"modelsentryPolicy/v1": hashlib.sha256(
                    f"{x['rule']}|{x['path']}|{x['detail']}".encode()).hexdigest()[:32]},
                "properties": {"policy": scan.policy["name"], "policy_sha256": scan.policy["sha256"],
                               "sha256": x.get("sha256")},
            })
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": TOOL, "version": VERSION, "rules": rules}},
                  "results": results}],
    }


def _sarif_rule(check: str, title: str) -> dict:
    from .guidance import guide, markdown
    rule = {"id": check, "shortDescription": {"text": title}}
    g = guide(check)
    if g:
        rule["fullDescription"] = {"text": g["problem"]}
        rule["help"] = {"text": f"{g['risk']} Fix: " + " ".join(g["fix"]), "markdown": markdown(check)}
        rule["helpUri"] = g["refs"][0]["url"]
    return rule


def write_reports(scan, directory: str, stem: str, formats=("html", "json", "pdf"), paper: str = "letter") -> dict:
    """Writes the requested report formats. Returns {format: path}, or {format: error text} as "error:<fmt>"."""
    os.makedirs(directory, exist_ok=True)
    ensure_report_id(scan)
    paths = {}
    if "html" in formats:
        paths["html"] = os.path.join(directory, stem + ".html")
        with open(paths["html"], "w", encoding="utf-8") as fh:
            fh.write(render_html(scan))
    if "json" in formats:
        paths["json"] = os.path.join(directory, stem + ".json")
        with open(paths["json"], "w", encoding="utf-8") as fh:
            json.dump(to_dict(scan), fh, indent=2, ensure_ascii=True)
    if "sarif" in formats:
        paths["sarif"] = os.path.join(directory, stem + ".sarif")
        with open(paths["sarif"], "w", encoding="utf-8") as fh:
            json.dump(render_sarif(scan), fh, indent=2)
    if "md" in formats:
        paths["md"] = os.path.join(directory, stem + ".md")
        with open(paths["md"], "w", encoding="utf-8") as fh:
            fh.write(render_markdown(scan))
    if "pdf" in formats:
        from .report_pdf import PDFUnavailable, render_pdf
        try:
            paths["pdf"] = render_pdf(scan, os.path.join(directory, stem + ".pdf"), paper)
        except PDFUnavailable as exc:
            paths["error:pdf"] = str(exc)
    return paths
