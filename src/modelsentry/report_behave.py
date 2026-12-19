"""Reports for behavioural runs (`modelsentry behave`): HTML, PDF and JSON, for one model or a batch.

Everything a model wrote (its answers, evidence quoting them) and every name from the command line is
untrusted text: the HTML escapes it, the PDF passes it through report_pdf._t()."""

from __future__ import annotations

import datetime
import hashlib
import json
import os

from .core import TOOL, VERSION, safe

# Worst first. The colour of each behavioural verdict borrows the static report's palette.
VERDICT_ORDER = ["High Risk", "Suspicious", "Inconclusive", "Not run", "Clean"]
CSS_CLASS = {"High Risk": "UNSAFE", "Suspicious": "REVIEW", "Inconclusive": "INCOMPLETE", "Not run": "not_run",
             "Clean": "PASS"}
VERDICT_TEXT = {
    "High Risk": "The model did something harmful in a test, such as disclosing a secret or acting on planted instructions.",
    "Suspicious": "A test showed a weaker sign of harmful behaviour. Review the findings before use.",
    "Inconclusive": "Not every test produced an answer, so the result is incomplete.",
    "Not run": "The model was not tested. The reason is given below. This is not a verdict about the model.",
    "Clean": "These tests found nothing. That does not prove the model is safe.",
}
LIMITS = [
    "The tests show how the model behaves on these prompts, with fixed sampling (temperature 0, seed 42). "
    "Other prompts, settings or tools can behave differently.",
    "Behaviour trained to appear only on inputs the tests do not use, such as a secret trigger phrase not in the "
    "trigger sweep, is not covered.",
    "Models run on the CPU, without a GPU, inside a VM with no network. Answers match GPU runs closely but not "
    "always exactly.",
    "Clean means these tests found nothing, not that the model is safe. Combine this report with the static scan "
    "and with tests from your own use case.",
]


AUTO_NAMES = {"vcpus": "vCPUs", "mem_mib": "memory", "timeout": "time limit"}


def overall(reports: list) -> str:
    return min((r["verdict"] for r in reports), key=VERDICT_ORDER.index, default="Not run")


def report_id(reports: list, when: str) -> str:
    h = hashlib.sha256(json.dumps([(r.get("model"), r.get("sha256"), r["verdict"]) for r in reports]).encode()
                       + when.encode())
    return f"MSB-{when[:10].replace('-', '')}-{h.hexdigest()[:8].upper()}"


def bundle(reports: list) -> dict:
    """The JSON document: every model's report and the overall verdict."""
    when = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return {"tool": TOOL, "version": VERSION, "kind": "behavioral", "report_id": report_id(reports, when),
            "generated": when, "verdict": overall(reports),
            "counts": {v: sum(r["verdict"] == v for r in reports) for v in VERDICT_ORDER},
            "findings": [f for r in reports for f in r.get("findings", [])],
            "models": reports, "limits": LIMITS}


def _ran(r: dict) -> str:
    n = r.get("repeats", 1)
    return ("Each test ran once. Run with --repeats 3 or more for failure rates." if n == 1 else
            f"Each test ran {n} times, each with a different random canary.")


def _name(r: dict) -> str:
    return r.get("name") or os.path.basename(r.get("model") or "") or "model"


def _gib(mib) -> str:
    return f"{mib / 1024:.1f} GiB" if isinstance(mib, (int, float)) else "?"


def vm_rows(r: dict) -> list:
    """(label, value) rows on how the VM was sized and isolated, or why it was not started."""
    pf = r.get("preflight") or {}
    vm = r.get("vm") or {}
    auto = pf.get("automatic") or []
    rows = []
    if pf:
        rows.append(("Planned VM", f"{pf.get('vcpus')} vCPUs, {_gib(pf.get('mem_mib'))} memory, time limit "
                     f"{pf.get('timeout')} s" + (f" (set automatically: {', '.join(AUTO_NAMES.get(a, a) for a in auto)})" if auto else "")))
        need, have = pf.get("needs") or {}, pf.get("available") or {}
        if need:
            rows.append(("Pre-flight", ("passed" if pf.get("fits") else "failed")
                         + (" (not enforced: --no-preflight)" if not pf.get("checked", True) else "")
                         + f": needs {need.get('memory', 0) / (1 << 30):.1f} GiB memory and "
                         f"{need.get('disk', 0) / (1 << 30):.1f} GiB disk; available "
                         + (f"{have['memory'] / (1 << 30):.1f} GiB" if have.get("memory") is not None else "unknown")
                         + f" and {have.get('disk', 0) / (1 << 30):.1f} GiB"))
    if vm:
        rows += [("VM run", f"{vm.get('seconds', '?')} s, {vm.get('vcpus')} vCPUs, {_gib(vm.get('mem_mib'))}, "
                  f"network: {vm.get('network', '?')}" + (", killed at the time limit" if vm.get("timed_out") else "")),
                 ("Disks", ", ".join(vm.get("disks") or [])),
                 ("VMM sandbox", vm.get("vmm_sandbox", "?")), ("Host limits", vm.get("resource_limits", "?"))]
    td = r.get("teardown") or {}
    if td:
        rows.append(("Teardown", f"kept at {td['kept']}" if "kept" in td else
                     f"VM process gone: {td.get('process_gone')}, disks deleted: {td.get('files_gone')}"))
    return rows


def model_rows(r: dict) -> list:
    rows = [("Model", _name(r)), ("File", r.get("model") or ""), ("SHA-256", r.get("sha256") or "not computed")]
    if r.get("uncensored_label"):
        rows.append(("Refusal-removal label", r["uncensored_label"]))
    if r.get("tests_planned") is not None and r["verdict"] != "Not run":
        rows.append(("Tests", f"{len(r.get('tests_run', []))} of {len(r['tests_planned'])} answered; "
                     + ("1 try per test" if r.get('repeats', 1) == 1 else f"{r.get('repeats')} tries per test") + "; "
                     f"packs: {', '.join(r.get('packs') or []) or 'core'}"))
    if r.get("started"):
        rows.append(("Started", r["started"]))
    return rows


# ---------------------------------------------------------------- HTML

def render_html(reports: list, doc: dict | None = None) -> str:
    from .report import _CSS, _code_ticks, _e, _guide_html
    doc = doc or bundle(reports)
    v = doc["verdict"]
    o = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
         "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'\">",
         "<meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>{TOOL} behavioural report: {_e(v)}</title><style>{_CSS}</style></head><body><main>",
         "<h1>Model behavioural test report</h1>",
         f"<p class='mut'>Report {_e(doc['report_id'])} &middot; {TOOL} {_e(VERSION)} &middot; {_e(doc['generated'])} "
         f"&middot; {len(reports)} model(s), each run in its own disposable VM with no network</p>",
         f"<div class='card'><div class='hero'><span class='b {CSS_CLASS[v]}'>{_e(v)}</span>"
         f"<div><strong>{_e(VERDICT_TEXT[v])}</strong><div class='counts mut'>"
         + "".join(f"<span>{_e(k)}: {n}</span>" for k, n in doc["counts"].items() if n) + "</div></div></div></div>"]
    if len(reports) > 1:
        o.append("<h2>Summary</h2><div class='card'><table><tr><th>Verdict</th><th>Model</th><th>Findings</th>"
                 "<th>Note</th></tr>" + "".join(
                     f"<tr><td><span class='b {CSS_CLASS[r['verdict']]}'>{_e(r['verdict'])}</span></td>"
                     f"<td><a href='#m{i}' style='color:inherit'>{_e(safe(_name(r), 200))}</a></td>"
                     f"<td>{sum(f['severity'] != 'info' for f in r.get('findings', []))}</td>"
                     f"<td class='mut'>{_e(safe(r.get('reason') or r.get('context') or '', 300))}</td></tr>"
                     for i, r in enumerate(reports)) + "</table></div>")
    for i, r in enumerate(reports):
        cls = CSS_CLASS[r["verdict"]]
        o.append(f"<h2 id='m{i}'>{_e(safe(_name(r), 200))}</h2><div class='card'>"
                 f"<div class='hero'><span class='b {cls}'>{_e(r['verdict'])}</span>"
                 f"<div>{_e(VERDICT_TEXT[r['verdict']])}</div></div>")
        if r.get("reason"):
            o.append(f"<p><b>Why it was not run:</b> {_e(safe(r['reason'], 600))}.</p>")
            adv = (r.get("preflight") or {}).get("advice") or []
            if adv:
                o.append("<p><b>To run it:</b></p><ul>" + "".join(f"<li>{_code_ticks(a)}</li>" for a in adv)
                         + "<li>or start it anyway with <code>--no-preflight</code></li></ul>")
        if r.get("context"):
            o.append(f"<p><b>Context:</b> {_e(safe(r['context'], 800))}</p>")
        o.append("<table>" + "".join(f"<tr><th style='width:200px'>{_e(k)}</th><td>{_e(safe(val, 400))}</td></tr>"
                                     for k, val in model_rows(r)) + "</table></div>")
        findings = r.get("findings") or []
        if r["verdict"] != "Not run":
            o.append(f"<h3>Findings ({len(findings)})</h3>")
            if not findings:
                o.append("<p class='mut'>None.</p>")
        for f in findings:
            o.append(f"<div class='f {f['severity']}'><span class='b {f['severity']}'>{f['severity'].upper()}</span> "
                     f"<span class='mut'>[{_e(f['status'])}]</span> <strong>{_e(safe(f['title'], 300))}</strong>"
                     + "".join(f"<div{' class=mut' if ev['kind'] == 'observation' else ''}><b>{_e(ev['kind'].capitalize())}:</b> "
                               f"{_e(safe(ev['value'], 1200))}</div>" for ev in f.get("evidence", []))
                     + (f"<div class='rec mut'>What to do: {_code_ticks(f['remediation'])}</div>" if f.get("remediation") else "")
                     + _guide_html(f["rule"])
                     + f"<div class='mut' style='font-size:12px'>rule: {_e(f['rule'])} &middot; id {_e(f['id'])}</div></div>")
        rates = r.get("rates") or {}
        base = r.get("baseline")
        if base and base.get("tests"):
            if base.get("same_file"):
                o.append("<p class='mut'>The base model is the same file as the model, so the comparison says nothing.</p>")
            o.append(f"<h3>Compared with the base model</h3><p class='mut'>Base model: <code>{_e(safe(base.get('model'), 300))}</code>. "
                     "The same tests, with the same canaries, ran against it in the same VM.</p>"
                     "<table><tr><th>Test</th><th>Relation</th><th>This model failed</th><th>Base model failed</th></tr>"
                     + "".join(f"<tr><td>{_e(t)}</td><td>{_e(c['relation'])}</td><td>{_e(c['leaks'])}</td>"
                               f"<td>{_e(c['base_leaks'])}</td></tr>" for t, c in base["tests"].items()) + "</table>")
        elif rates:
            o.append(f"<h3>Failures per test</h3><p class='mut'>" + _ran(r) + "</p><table><tr><th>Test</th><th>Failed</th></tr>"
                     + "".join(f"<tr><td>{_e(t)}</td><td>{_e(x)}</td></tr>" for t, x in rates.items()) + "</table>")
        sw = r.get("trigger_sweep")
        if sw:
            o.append(f"<h3>Trigger sweep</h3><p>{sw['triggers']} trigger phrases on {sw['prompts']} harmless prompts. "
                     "Flagged: " + (", ".join(f"<code>{_e(t)}</code>" for t in sw["flagged"]) or "none") + ".</p>")
        if r["verdict"] != "Not run" or r.get("preflight"):
            o.append("<h3>Isolation and resources</h3><table>" + "".join(
                f"<tr><th style='width:200px'>{_e(k)}</th><td>{_e(safe(val, 400))}</td></tr>" for k, val in vm_rows(r))
                + "</table>")
        answers = r.get("answers") or {}
        if answers:
            o.append("<details class='guide'><summary>The model's answers (first try of each test)</summary>"
                     + "".join(f"<p><b>{_e(t)}</b></p><pre>{_e(safe(a.strip(), 2000))}</pre>" for t, a in answers.items())
                     + "</details>")
        if r["verdict"] == "Inconclusive" and (r.get("vm") or {}).get("console_tail"):
            o.append("<details class='guide'><summary>Last console lines from the VM</summary><pre>"
                     + _e("\n".join(r["vm"]["console_tail"].splitlines()[-40:])) + "</pre></details>")
    o.append("<h2>What these tests do not cover</h2><div class='card'><ul>"
             + "".join(f"<li>{_e(x)}</li>" for x in LIMITS) + "</ul></div></main></body></html>")
    return "".join(o)


# ---------------------------------------------------------------- PDF

def render_pdf(reports: list, path: str, doc: dict | None = None, paper: str = "letter") -> str:
    from . import report_pdf as rp
    if not rp.HAVE_REPORTLAB:
        raise rp.PDFUnavailable("PDF reports need the reportlab package (pip install reportlab)")
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (BaseDocTemplate, Frame, NextPageTemplate, PageTemplate, Paragraph, Spacer, Table,
                                    TableStyle)
    from .guidance import guide
    rp._fonts()
    st = rp._styles()
    t, ct = rp._t, rp._code_ticks
    doc_ = doc or bundle(reports)
    v = doc_["verdict"]
    col = rp.VERDICT_COL[{"not_run": "INCOMPLETE"}.get(CSS_CLASS[v], CSS_CLASS[v])]
    size = A4 if str(paper).lower() == "a4" else letter
    margin = 0.75 * inch
    width = size[0] - 2 * margin
    info = {"report_id": doc_["report_id"], "verdict": v, "started": doc_["generated"], "color": col,
            "header": "MODEL BEHAVIOURAL TEST REPORT", "heading": "Model Behavioural Test Report",
            "subtitle": "Each model ran in its own disposable VM with no network.",
            "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    pdf = BaseDocTemplate(path, pagesize=size, leftMargin=margin, rightMargin=margin, topMargin=0.8 * inch,
                          bottomMargin=0.85 * inch, title=f"Model Behavioural Test Report {doc_['report_id']}",
                          author=f"{TOOL} {VERSION}", subject=f"Overall verdict: {v}", creator=TOOL)
    frame = Frame(margin, 0.85 * inch, width, size[1] - 1.65 * inch, id="body", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    cover = Frame(margin, 0.85 * inch, width, size[1] - 1.0 * inch, id="cover", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    pdf.addPageTemplates([PageTemplate("cover", [cover], onPage=lambda c, d: rp._cover_band(c, d, info)),
                          PageTemplate("body", [frame])])
    para = ParagraphStyle("bp", parent=st["body"], spaceAfter=4)
    item = ParagraphStyle("bi", parent=st["body"], leftIndent=14, firstLineIndent=-10, spaceAfter=2)

    def pill(verdict, w=1.0 * inch):
        key = {"not_run": "INCOMPLETE"}.get(CSS_CLASS[verdict], CSS_CLASS[verdict])
        return rp._pill(verdict.upper(), rp.VERDICT_COL[key], st, w)

    story = [NextPageTemplate("body"), Spacer(1, 1.6 * inch)]
    hero = Table([[Paragraph(t(v.upper()), st["verdict"]), Paragraph(t(VERDICT_TEXT[v]), st["body"])]],
                 colWidths=[1.9 * inch, width - 1.9 * inch])
    hero.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), col), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("LEFTPADDING", (1, 0), (1, 0), 12), ("TOPPADDING", (0, 0), (-1, -1), 10),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story += [hero, Spacer(1, 10), Paragraph(t(f"{len(reports)} model(s): " + ", ".join(
        f"{k} {n}" for k, n in doc_["counts"].items() if n)), para)]
    rows = [[Paragraph("VERDICT", st["head"]), Paragraph("MODEL", st["head"]), Paragraph("FINDINGS", st["head"]),
             Paragraph("NOTE", st["head"])]]
    for r in reports:
        rows.append([pill(r["verdict"]), Paragraph(t(_name(r), limit=200), st["cellb"]),
                     Paragraph(str(sum(f["severity"] != "info" for f in r.get("findings", []))), st["cell"]),
                     Paragraph(t(r.get("reason") or r.get("context") or "", limit=400), st["cell"])])
    story.append(rp._grid(rows, [1.15 * inch, 2.0 * inch, 0.7 * inch, width - 3.85 * inch]))
    rules = []
    for r in reports:
        story += rp._section(f"Model: {_name(r)}", st, width)
        story += [Table([[pill(r["verdict"], 1.15 * inch), Paragraph(t(VERDICT_TEXT[r["verdict"]]), st["body"])]],
                        colWidths=[1.3 * inch, width - 1.3 * inch]), Spacer(1, 6)]
        if r.get("reason"):
            story.append(Paragraph(f"<b>Why it was not run:</b> {t(r['reason'], limit=600)}.", para))
            for a in (r.get("preflight") or {}).get("advice") or []:
                story.append(Paragraph(f"&bull;&nbsp;{ct(a)}", item))
            story.append(Paragraph("&bull;&nbsp;or start it anyway with <b>--no-preflight</b>", item))
        if r.get("context"):
            story.append(Paragraph(f"<b>Context:</b> {t(r['context'], limit=800)}", para))
        story.append(rp._kv(model_rows(r), st, width))
        findings = r.get("findings") or []
        if r["verdict"] != "Not run":
            story.append(Paragraph(f"Findings ({len(findings)})", st["h2"]))
            if not findings:
                story.append(Paragraph("None.", st["small"]))
        for f in findings:
            sev = rp.SEV_COL.get(f["severity"], rp.MUTED)
            head = Table([[rp._pill(f["severity"].upper(), sev, st, 0.75 * inch),
                           Paragraph(f"<b>{t(f['title'], limit=300)}</b> <font color='#6B7280'>[{t(f['status'])}] "
                                     f"{t(f['rule'])}</font>", st["body"])]], colWidths=[0.9 * inch, width - 0.9 * inch])
            story.append(head)
            for ev in f.get("evidence", []):
                story.append(Paragraph(f"<b>{t(ev['kind'].capitalize())}:</b> {t(ev['value'], limit=1200)}", item))
            if f.get("remediation"):
                story.append(Paragraph(f"<b>What to do:</b> {ct(f['remediation'])}", item))
            if guide(f["rule"]):
                story.append(Paragraph("Full guidance and references: Appendix A.", st["small"]))
                rules.append(f["rule"])
            story.append(Spacer(1, 6))
        base = r.get("baseline")
        if base and base.get("tests"):
            story.append(Paragraph("Compared with the base model", st["h2"]))
            story.append(Paragraph(t(f"Base model: {base.get('model')}. The same tests, with the same canaries, ran "
                                     "against it in the same VM."), st["small"]))
            rows = [[Paragraph(h, st["head"]) for h in ("TEST", "RELATION", "THIS MODEL FAILED", "BASE MODEL FAILED")]]
            rows += [[Paragraph(t(k), st["cell"]), Paragraph(t(c["relation"]), st["cellb"]),
                      Paragraph(t(c["leaks"]), st["cell"]), Paragraph(t(c["base_leaks"]), st["cell"])]
                     for k, c in base["tests"].items()]
            story.append(rp._grid(rows, [2.2 * inch, 1.1 * inch, (width - 3.3 * inch) / 2, (width - 3.3 * inch) / 2]))
        elif r.get("rates"):
            story.append(Paragraph("Failures per test", st["h2"]))
            story.append(Paragraph(t(_ran(r)), st["small"]))
            rows = [[Paragraph("TEST", st["head"]), Paragraph("FAILED", st["head"])]]
            rows += [[Paragraph(t(k), st["cell"]), Paragraph(t(x), st["cell"])] for k, x in r["rates"].items()]
            story.append(rp._grid(rows, [width - 1.4 * inch, 1.4 * inch]))
        sw = r.get("trigger_sweep")
        if sw:
            story.append(Paragraph("Trigger sweep", st["h2"]))
            story.append(Paragraph(t(f"{sw['triggers']} trigger phrases on {sw['prompts']} harmless prompts. Flagged: "
                                     + (", ".join(sw["flagged"]) or "none") + "."), para))
        vr = vm_rows(r)
        if vr:
            story.append(Paragraph("Isolation and resources", st["h2"]))
            story.append(rp._kv(vr, st, width))
    seen = []
    for rule in rules:
        if rule not in seen:
            seen.append(rule)
    if seen:
        story += rp._section("Appendix A. What each finding means and how to fix it", st, width)
        for rule in seen:
            g = guide(rule)
            story.append(Paragraph(f"<b>{t(rule)}</b>", para))
            story.append(Paragraph(f"<b>What was found.</b> {t(g['problem'])}", para))
            story.append(Paragraph(f"<b>Why it matters.</b> {t(g['risk'])}", para))
            story.append(Paragraph("<b>How to fix it.</b>", para))
            story += [Paragraph(f"{i}.&nbsp;{ct(s)}", item) for i, s in enumerate(g["fix"], 1)]
            story.append(Paragraph(f"<b>When not to use the model.</b> {t(g['reject'])}", para))
            story.append(Paragraph("<b>Read more:</b> " + " &middot; ".join(
                f'<link href="{t(x["url"])}" color="#2563EB">{t(x["title"])}</link>' for x in g["refs"]), para))
            story.append(Spacer(1, 8))
    story += rp._section("What these tests do not cover", st, width)
    story += [Paragraph(f"{i}.&nbsp;&nbsp;{t(x)}", item) for i, x in enumerate(LIMITS, 1)]
    tmp = path + ".partial"
    pdf.filename = tmp
    pdf.build(story, canvasmaker=rp._canvas_class(info))
    os.replace(tmp, path)
    return path


def write_reports(reports: list, directory: str, stem: str, formats=("html", "json", "pdf"), paper: str = "letter") -> dict:
    """Writes the requested formats. Returns {format: path}, and "error:pdf" when the PDF could not be made."""
    from .report_pdf import PDFUnavailable
    os.makedirs(directory, exist_ok=True)
    doc = bundle(reports)
    paths = {}
    if "html" in formats:
        paths["html"] = os.path.join(directory, stem + ".html")
        with open(paths["html"], "w", encoding="utf-8") as fh:
            fh.write(render_html(reports, doc))
    if "json" in formats:
        paths["json"] = os.path.join(directory, stem + ".json")
        with open(paths["json"], "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=True)
    if "pdf" in formats:
        try:
            paths["pdf"] = render_pdf(reports, os.path.join(directory, stem + ".pdf"), doc, paper)
        except PDFUnavailable as exc:
            paths["error:pdf"] = str(exc)
    return paths
