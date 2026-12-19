"""PDF report, laid out for sharing with security teams and auditors.

Every string that comes from a scanned file goes through _t(), which escapes ReportLab's
paragraph markup (so a crafted template cannot inject tags such as <img src="...">, which would
make the renderer read a local file) and replaces characters the font cannot draw with escapes.
"""

from __future__ import annotations

import datetime
import os

from .core import CHECKS, SEV_RANK, TOOL, VERDICT_TEXT, VERSION, fmt_size, safe
from .static.engine import FORMAT_NAMES
from .report import LIMITS, STATUS_TEXT, ensure_report_id, file_actions

try:
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, NextPageTemplate,
                                    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
    from reportlab.platypus.flowables import HRFlowable
    HAVE_REPORTLAB = True
except Exception:  # pragma: no cover - reportlab is a dependency; this keeps HTML/JSON working without it
    HAVE_REPORTLAB = False


class PDFUnavailable(Exception):
    pass


# ---------------------------------------------------------------- palette

def _c(hexstr):
    return colors.HexColor(hexstr)


if HAVE_REPORTLAB:
    NAVY, INK, MUTED, LINE, SHADE, ACCENT = (_c("#0B1F3A"), _c("#1F2937"), _c("#6B7280"), _c("#E5E7EB"),
                                             _c("#F4F6F9"), _c("#8FB3E8"))
    VERDICT_COL = {"PASS": _c("#15803D"), "INCOMPLETE": _c("#0E7490"), "UNSUPPORTED": _c("#6D28D9"),
                   "ERROR": _c("#6D28D9"), "REVIEW": _c("#B45309"), "UNSAFE": _c("#B91C1C")}
    SEV_COL = {"critical": _c("#991B1B"), "high": _c("#C2410C"), "medium": _c("#B45309"), "low": _c("#475569"),
               "info": _c("#64748B")}
    STATUS_COL = {"pass": _c("#15803D"), "finding": _c("#C2410C"), "partial": _c("#0E7490"), "not_run": _c("#0E7490")}

VERDICT_ORDER = ["UNSAFE", "REVIEW", "ERROR", "UNSUPPORTED", "INCOMPLETE", "PASS"]
MAX_SUMMARY_ROWS = 400
MAX_PASSED_ROWS = 3000
MAX_SKIPPED_ROWS = 300

# ---------------------------------------------------------------- fonts

_FONT_SETS = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/dejavu/DejaVuSansMono.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/TTF/DejaVuSansMono.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
     "/System/Library/Fonts/Supplemental/Courier New.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/consola.ttf"),
]
_FONTS: dict = {}


def _fonts() -> dict:
    """Registers a Unicode font family when one is installed, otherwise uses the PDF base fonts."""
    if _FONTS:
        return _FONTS
    for regular, bold, mono in _FONT_SETS:
        if all(os.path.isfile(p) for p in (regular, bold, mono)):
            try:
                fonts = {"sans": TTFont("MS-Sans", regular), "bold": TTFont("MS-Sans-Bold", bold),
                         "mono": TTFont("MS-Mono", mono)}
                for f in fonts.values():
                    pdfmetrics.registerFont(f)
                pdfmetrics.registerFontFamily("MS-Sans", normal="MS-Sans", bold="MS-Sans-Bold",
                                              italic="MS-Sans", boldItalic="MS-Sans-Bold")
                _FONTS.update(sans="MS-Sans", bold="MS-Sans-Bold", mono="MS-Mono",
                              cover={k: set(v.face.charToGlyph) for k, v in fonts.items()})
                return _FONTS
            except Exception:
                continue
    _FONTS.update(sans="Helvetica", bold="Helvetica-Bold", mono="Courier", cover=None)
    return _FONTS


def _drawable(ch: str, kind: str) -> bool:
    cover = _FONTS.get("cover")
    if cover is None:
        try:
            ch.encode("cp1252")
            return True
        except UnicodeEncodeError:
            return False
    return ord(ch) in cover[kind]


def _t(text, kind: str = "sans", limit: int = 4000) -> str:
    """Untrusted text made safe for a Paragraph: undrawable characters escaped, markup escaped."""
    out = []
    for ch in safe(text, limit):
        if ch in "\n\t" or _drawable(ch, kind):
            out.append(ch)
        else:
            o = ord(ch)
            out.append("\\u%04x" % o if o < 0x10000 else "\\U%08x" % o)
    s = "".join(out)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _code_ticks(text: str) -> str:
    """Escapes text and sets `backtick` spans in the monospaced font."""
    parts = str(text).split("`")
    mono = _FONTS["mono"]
    return "".join(f'<font face="{mono}" size="8">{_t(p, "mono")}</font>' if i % 2 else _t(p)
                   for i, p in enumerate(parts))


# ---------------------------------------------------------------- styles

def _styles() -> dict:
    f = _fonts()
    base = dict(fontName=f["sans"], fontSize=9, leading=12.5, textColor=INK)
    st = {
        "body": ParagraphStyle("body", **base),
        "small": ParagraphStyle("small", **{**base, "fontSize": 7.5, "leading": 10, "textColor": MUTED}),
        "cell": ParagraphStyle("cell", **{**base, "fontSize": 8, "leading": 10.5, "wordWrap": "CJK"}),
        "cellb": ParagraphStyle("cellb", **{**base, "fontName": f["bold"], "fontSize": 8, "leading": 10.5,
                                            "wordWrap": "CJK"}),
        "head": ParagraphStyle("head", **{**base, "fontName": f["bold"], "fontSize": 7.5, "leading": 9.5,
                                          "textColor": MUTED}),
        "h1": ParagraphStyle("h1", **{**base, "fontName": f["bold"], "fontSize": 14, "leading": 18,
                                        "textColor": NAVY, "spaceBefore": 14, "spaceAfter": 2}),
        "h2": ParagraphStyle("h2", **{**base, "fontName": f["bold"], "fontSize": 10.5, "leading": 14,
                                        "textColor": NAVY, "spaceBefore": 10, "spaceAfter": 4, "keepWithNext": 1}),
        "h3": ParagraphStyle("h3", **{**base, "fontName": f["bold"], "fontSize": 9, "leading": 12,
                                        "textColor": INK, "spaceBefore": 8, "spaceAfter": 3, "keepWithNext": 1}),
        "mono": ParagraphStyle("mono", **{**base, "fontName": f["mono"], "fontSize": 7.2, "leading": 9.2,
                                            "wordWrap": "CJK", "textColor": INK}),
        "pill": ParagraphStyle("pill", **{**base, "fontName": f["bold"], "fontSize": 7, "leading": 8.5,
                                            "textColor": colors.white, "alignment": 1}),
        "verdict": ParagraphStyle("verdict", **{**base, "fontName": f["bold"], "fontSize": 22, "leading": 26,
                                                  "textColor": colors.white, "alignment": 1}),
        "kpi": ParagraphStyle("kpi", **{**base, "fontName": f["bold"], "fontSize": 18, "leading": 22,
                                          "textColor": NAVY}),
        "right": ParagraphStyle("right", **{**base, "fontSize": 8, "alignment": TA_RIGHT, "textColor": MUTED}),
    }
    return st


def _pill(text: str, col, st, width: float = 0.82 * inch):
    t = Table([[Paragraph(_t(text), st["pill"])]], colWidths=[width], rowHeights=[13])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("ROUNDEDCORNERS", [3, 3, 3, 3])]))
    return t


def _grid(rows, widths, header: bool = True, zebra: bool = True, pad: float = 4):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), pad),
            ("RIGHTPADDING", (0, 0), (-1, -1), pad), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), SHADE), ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY)]
    if zebra:
        for i in range(2 if header else 1, len(rows), 2):
            cmds.append(("BACKGROUND", (0, i), (-1, i), _c("#FAFBFC")))
    t.setStyle(TableStyle(cmds))
    return t


def _kv(pairs, st, width, key_w: float = 1.55 * inch):
    rows = [[Paragraph(_t(k), st["head"]), Paragraph(_t(v, limit=1200), st["cell"])] for k, v in pairs]
    return _grid(rows, [key_w, width - key_w], header=False, zebra=False)


def _section(title: str, st, width) -> list:
    return [CondPageBreak(1.3 * inch), Paragraph(_t(title), st["h1"]),
            HRFlowable(width=width, thickness=1.2, color=NAVY, spaceBefore=2, spaceAfter=8)]


# ---------------------------------------------------------------- page furniture

def _canvas_class(info: dict):
    fonts = _fonts()

    class NumberedCanvas(rl_canvas.Canvas):
        """Defers page output so every footer can say 'Page X of Y'."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._pages)
            for state in self._pages:
                self.__dict__.update(state)
                self._furniture(total)
                super().showPage()
            super().save()

        def _furniture(self, total: int) -> None:
            w, h = self._pagesize
            n = self._pageNumber
            self.saveState()
            if n > 1:
                self.setStrokeColor(LINE)
                self.setLineWidth(0.6)
                self.line(0.75 * inch, h - 0.55 * inch, w - 0.75 * inch, h - 0.55 * inch)
                self.setFont(fonts["bold"], 7.5)
                self.setFillColor(NAVY)
                self.drawString(0.75 * inch, h - 0.47 * inch, info.get("header", "MODEL SECURITY SCAN REPORT"))
                self.setFont(fonts["sans"], 7.5)
                self.setFillColor(MUTED)
                self.drawRightString(w - 0.75 * inch, h - 0.47 * inch,
                                     f"{info['report_id']}  \u00b7  Overall verdict: {info['verdict']}"
                                     if _drawable("\u00b7", "sans") else
                                     f"{info['report_id']}  |  Overall verdict: {info['verdict']}")
            self.setStrokeColor(LINE)
            self.line(0.75 * inch, 0.6 * inch, w - 0.75 * inch, 0.6 * inch)
            self.setFont(fonts["sans"], 7)
            self.setFillColor(MUTED)
            self.drawString(0.75 * inch, 0.42 * inch,
                            f"Generated by {TOOL} {VERSION} on {info['generated']}. Confidential: contains security findings.")
            self.drawRightString(w - 0.75 * inch, 0.42 * inch, f"Page {n} of {total}")
            self.restoreState()

    return NumberedCanvas


def _cover_band(canv, doc, info: dict) -> None:
    fonts = _fonts()
    w, h = doc.pagesize
    canv.saveState()
    canv.setFillColor(NAVY)
    canv.rect(0, h - 1.55 * inch, w, 1.55 * inch, stroke=0, fill=1)
    canv.setFillColor(info.get("color") or VERDICT_COL[info["verdict"]])
    canv.rect(0, h - 1.55 * inch - 4, w, 4, stroke=0, fill=1)
    canv.setFillColor(ACCENT)
    canv.setFont(fonts["bold"], 8.5)
    canv.drawString(0.75 * inch, h - 0.6 * inch, " ".join(TOOL.upper()))
    canv.setFillColor(colors.white)
    canv.setFont(fonts["bold"], 21)
    canv.drawString(0.75 * inch, h - 0.98 * inch, info.get("heading", "Model Security Scan Report"))
    canv.setFont(fonts["sans"], 9)
    canv.setFillColor(_c("#C9D6EA"))
    canv.drawString(0.75 * inch, h - 1.24 * inch,
                    info.get("subtitle", "Static analysis of AI model files. No model was loaded or executed."))
    canv.setFont(fonts["sans"], 8.5)
    canv.drawRightString(w - 0.75 * inch, h - 0.6 * inch, info["report_id"])
    canv.drawRightString(w - 0.75 * inch, h - 0.78 * inch, info["started"])
    canv.restoreState()


# ---------------------------------------------------------------- content

def _distribution(counts: dict, width: float, st) -> Drawing:
    fonts = _fonts()
    total = sum(counts.values()) or 1
    d = Drawing(width, 42)
    x = 0.0
    for v in VERDICT_ORDER:
        n = counts.get(v, 0)
        if not n:
            continue
        seg = max(width * n / total, 3)
        d.add(Rect(x, 22, seg, 14, fillColor=VERDICT_COL[v], strokeColor=None))
        x += seg
    lx = 0.0
    for v in VERDICT_ORDER:
        n = counts.get(v, 0)
        if not n:
            continue
        d.add(Rect(lx, 5, 8, 8, fillColor=VERDICT_COL[v], strokeColor=None))
        label = f"{v} {n}"
        d.add(String(lx + 11, 6, label, fontName=fonts["sans"], fontSize=7.5, fillColor=INK))
        lx += 11 + pdfmetrics.stringWidth(label, fonts["sans"], 7.5) + 14
    return d


def _summary(scan, st, width) -> list:
    counts = scan.counts()
    findings = [f for r in scan.files for f in r.findings if SEV_RANK[f.severity] >= 1]
    sev = {s: sum(1 for f in findings if f.severity == s) for s in ("critical", "high", "medium", "low")}
    checks = sum(len(r.checks) for r in scan.files)
    data_bytes = sum(r.size for r in scan.files)
    v = scan.verdict
    out = [Spacer(1, 1.55 * inch)]

    panel = Table([[Paragraph(v, st["verdict"]),
                    [Paragraph("<b>Overall verdict</b>", st["head"]), Spacer(1, 2),
                     Paragraph(_t(VERDICT_TEXT[v]), ParagraphStyle("pv", parent=st["body"], fontSize=10.5, leading=14)),
                     Spacer(1, 3),
                     Paragraph(_t(f"{len(scan.files)} file(s) analysed, {len(scan.ignored)} skipped. The overall verdict "
                                  "is the worst verdict of any file."), st["small"])]]],
                  colWidths=[1.9 * inch, width - 1.9 * inch])
    panel.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), VERDICT_COL[v]), ("BACKGROUND", (1, 0), (1, 0), SHADE),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (1, 0), (1, 0), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                               ("ROUNDEDCORNERS", [4, 4, 4, 4])]))
    out += [panel, Spacer(1, 12)]

    def tile(value, label, sub=""):
        return [Paragraph(_t(value), st["kpi"]), Paragraph(_t(label), st["head"])] + (
            [Paragraph(_t(sub), st["small"])] if sub else [])

    tiles = Table([[tile(len(scan.files), "FILES ANALYSED", f"{counts.get('PASS', 0)} passed"),
                    tile(sev["critical"] + sev["high"], "CRITICAL / HIGH", f"{sev['medium']} medium, {sev['low']} low"),
                    tile(f"{checks:,}", "CHECKS PERFORMED", f"{sum(1 for r in scan.files for c in r.checks.values() if c.status == 'pass'):,} passed"),
                    tile(fmt_size(data_bytes), "DATA ANALYSED", f"in {scan.seconds:.1f} s")]],
                   colWidths=[width / 4] * 4)
    tiles.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
                               ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                               ("LEFTPADDING", (0, 0), (-1, -1), 10), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    out += [tiles, Spacer(1, 12), Paragraph("Verdicts", st["h3"]), _distribution(counts, width, st)]

    out += [Paragraph("Scan details", st["h2"])]
    env = scan.environment or {}
    pairs = [("Report ID", scan.report_id), ("Started", scan.started), ("Duration", f"{scan.seconds:.1f} seconds"),
             ("Scanned", "; ".join(str(t) for t in scan.targets) or "-")]
    pairs += [(k[:1].upper() + k[1:], v) for k, v in env.items()]
    pairs += [(k[:1].upper() + k[1:], v) for k, v in scan.meta.items() if v not in (None, "")]
    if scan.suppression:
        pairs.append(("Suppressions", ", ".join(f"{k}: {v}" for k, v in scan.suppression.items())))
    out.append(_kv(pairs, st, width))
    return out


def _policy(scan, st, width) -> list:
    pol = scan.policy
    if not pol:
        return []
    v = pol["violations"]
    out = _section("Policy", st, width)
    out.append(Table([[_pill("NOT MET" if v else "MET", VERDICT_COL["UNSAFE" if v else "PASS"], st, 0.9 * inch),
                       Paragraph(f"<b>{_t(pol['name'])}</b>: {len(v)} violation(s). Policy file {_t(pol['file'])}, "
                                 f"SHA-256 {_t(pol['sha256'][:16])}.", st["body"])]],
                     colWidths=[1.05 * inch, width - 1.05 * inch]))
    if v:
        rows = [[Paragraph("FILE", st["head"]), Paragraph("RULE", st["head"]), Paragraph("WHY", st["head"])]]
        rows += [[Paragraph(_t(x["path"] or "whole scan", "mono", 300), st["mono"]), Paragraph(_t(x["rule"]), st["cell"]),
                  Paragraph(_t(x["detail"], limit=400), st["cell"])] for x in v[:MAX_SUMMARY_ROWS]]
        out += [Spacer(1, 6), _grid(rows, [2.6 * inch, 1.25 * inch, width - 3.85 * inch])]
    return out


def _actions(scan, st, width) -> list:
    out = _section("Recommended actions", st, width)
    todo = [(r, file_actions(r)) for r in scan.files if r.verdict != "PASS"]
    todo = [(r, a) for r, a in todo if a]
    if not todo:
        return out + [Paragraph("No action needed. Every check ran on every file and found nothing.", st["body"])]
    todo.sort(key=lambda ra: VERDICT_ORDER.index(ra[0].verdict))
    for r, acts in todo[:300]:
        head = Table([[_pill(r.verdict, VERDICT_COL[r.verdict], st), Paragraph(_t(r.label or r.path), st["cellb"])]],
                     colWidths=[0.95 * inch, width - 0.95 * inch])
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        items = [Paragraph(f"{i}.&nbsp;&nbsp;{_code_ticks(a)}", ParagraphStyle(
            "act", parent=st["body"], leftIndent=0.95 * inch + 12, firstLineIndent=-12, spaceAfter=2, wordWrap="CJK"))
                 for i, a in enumerate(acts, 1)]
        out.append(KeepTogether([head, Spacer(1, 3)] + items[:2]))
        out += items[2:] + [Spacer(1, 8)]
    if len(todo) > 300:
        out.append(Paragraph(f"{len(todo) - 300} further file(s) need action; see the JSON report.", st["small"]))
    return out


def _findings_table(scan, st, width) -> list:
    rows = [(f, r) for r in scan.files for f in r.findings if SEV_RANK[f.severity] >= 1]
    out = _section(f"Findings ({len(rows)})", st, width)
    if not rows:
        return out + [Paragraph("No findings.", st["body"])]
    rows.sort(key=lambda fr: (-SEV_RANK[fr[0].severity], fr[1].path))
    data = [[Paragraph("SEVERITY", st["head"]), Paragraph("FINDING", st["head"]), Paragraph("FILE", st["head"]),
             Paragraph("LOCATION", st["head"])]]
    for f, r in rows[:MAX_SUMMARY_ROWS]:
        data.append([_pill(f.severity.upper(), SEV_COL[f.severity], st, 0.72 * inch), Paragraph(_t(f.title), st["cell"]),
                     Paragraph(_t(r.label or r.path, limit=300), st["cell"]), Paragraph(_t(f.location or "-"), st["cell"])])
    out.append(_grid(data, [0.85 * inch, 2.2 * inch, width - 4.75 * inch, 1.7 * inch]))
    if len(rows) > MAX_SUMMARY_ROWS:
        out.append(Paragraph(f"{len(rows) - MAX_SUMMARY_ROWS} more finding(s) are listed in the JSON report.", st["small"]))
    return out


def _finding_block(f, st, width):
    body = [Paragraph(f"<b>{_t(f.title)}</b>" + (f'&nbsp;&nbsp;<font color="#6B7280">in {_t(f.location)}</font>'
                                                  if f.location else ""), st["cell"])]
    if f.detail:
        body.append(Paragraph(_t(f.detail, limit=1500), st["cell"]))
    if f.evidence:
        ev = Table([[Paragraph(_t(f.evidence, "mono", 1500), st["mono"])]], colWidths=[width - 1.15 * inch])
        ev.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SHADE), ("BOX", (0, 0), (-1, -1), 0.4, LINE),
                                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 3),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        body += [Spacer(1, 2), ev]
    if f.recommendation and f.severity != "info":
        body.append(Paragraph('<font color="#6B7280">What to do:</font> ' + _code_ticks(f.recommendation),
                              ParagraphStyle("rec", parent=st["cell"], spaceBefore=2)))
    body.append(Paragraph(_t(f"Check: {f.check}") + (" &middot; full guidance in Appendix D"
                                                     if f.severity != "info" and _has_guide(f.check) else ""), st["small"]))
    t = Table([[_pill(f.severity.upper(), SEV_COL[f.severity], st, 0.72 * inch), body]],
              colWidths=[0.95 * inch, width - 0.95 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]))
    return t


def _file_details(scan, st, width) -> list:
    files = [r for r in scan.files if r.verdict != "PASS"]
    out = _section(f"Files needing attention ({len(files)})", st, width)
    if not files:
        return out + [Paragraph("None. Every file passed every check.", st["body"])]
    files.sort(key=lambda r: (VERDICT_ORDER.index(r.verdict), r.path))
    for r in files:
        head = Table([[_pill(r.verdict, VERDICT_COL[r.verdict], st), Paragraph(_t(r.label or r.path, limit=400), st["h3"])]],
                     colWidths=[0.95 * inch, width - 0.95 * inch])
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                  ("LINEABOVE", (0, 0), (-1, 0), 1, LINE), ("TOPPADDING", (0, 0), (-1, -1), 8)]))
        meta = [("Path", r.path)] if r.label else []
        meta += [("Format", FORMAT_NAMES.get(r.format, r.format)), ("Size", f"{fmt_size(r.size)} ({r.size:,} bytes)"),
                 ("SHA-256", r.sha256 or "not computed")]
        meta += [(k[:1].upper() + k[1:], v) for k, v in r.info.items()]
        if r.error:
            meta.append(("Error", r.error))
        out.append(KeepTogether([CondPageBreak(1.6 * inch), head, Spacer(1, 4), _kv(meta, st, width)]))
        real = [f for f in r.findings]
        blocks = [_finding_block(f, st, width) for f in real] or [Paragraph("None.", st["small"])]
        out.append(KeepTogether([Paragraph(f"Findings ({len(real)})", st["h3"]), blocks[0]]))
        out += blocks[1:]
        if r.suppressed:
            out.append(Paragraph(f"Suppressed findings ({len(r.suppressed)})", st["h3"]))
            out.append(_suppressed_table(r.suppressed, st, width))
        out.append(Paragraph(f"Security checks performed ({len(r.checks)})", st["h3"]))
        if r.checks:
            rows = [[Paragraph("RESULT", st["head"]), Paragraph("CHECK", st["head"]), Paragraph("NOTE", st["head"])]]
            for c in r.checks.values():
                rows.append([Paragraph(f'<font color="#{STATUS_COL[c.status].hexval()[2:]}"><b>'
                                       f'{_t(STATUS_TEXT[c.status].upper())}</b></font>', st["cell"]),
                             Paragraph(f"{_t(c.title)}<br/>" + f'<font size="6.5" color="#6B7280">{_t(c.id)}</font>',
                                       st["cell"]),
                             Paragraph(_t(c.note or "", limit=600), st["cell"])])
            out.append(_grid(rows, [0.85 * inch, 2.9 * inch, width - 3.75 * inch]))
        else:
            out.append(Paragraph("No checks exist for this file type, so it was not analysed.", st["small"]))
        out.append(Spacer(1, 12))
    return out


def _suppressed_table(items, st, width):
    rows = [[Paragraph("SEVERITY", st["head"]), Paragraph("FINDING", st["head"]), Paragraph("REASON", st["head"]),
             Paragraph("EXPIRES", st["head"])]]
    for f in items:
        rows.append([Paragraph(_t(f["severity"].upper()), st["cell"]), Paragraph(_t(f["title"]), st["cell"]),
                     Paragraph(_t(f["reason"], limit=600), st["cell"]), Paragraph(_t(f.get("expires") or "never"), st["cell"])])
    return _grid(rows, [0.8 * inch, 2.1 * inch, width - 3.75 * inch, 0.85 * inch])


def _passed(scan, st, width) -> list:
    files = [r for r in scan.files if r.verdict == "PASS"]
    out = _section(f"Files that passed ({len(files)})", st, width)
    if not files:
        return out + [Paragraph("None.", st["body"])]
    out.append(Paragraph("Every check listed for these files ran on the whole file and found nothing. The full "
                         "per-check results are in the HTML and JSON reports.", st["small"]))
    out.append(Spacer(1, 4))
    rows = [[Paragraph(h, st["head"]) for h in ("FILE", "FORMAT", "SIZE", "CHECKS", "SHA-256")]]
    for r in files[:MAX_PASSED_ROWS]:
        rows.append([Paragraph(_t(r.label or r.path, limit=300), st["cell"]),
                     Paragraph(_t(FORMAT_NAMES.get(r.format, r.format)), st["cell"]),
                     Paragraph(_t(fmt_size(r.size)), st["cell"]),
                     Paragraph(f"{len(r.checks)}/{len(r.checks)}", st["cell"]),
                     Paragraph(_t(r.sha256[:16] + "…" if r.sha256 and _drawable("…", "mono") else r.sha256[:16]),
                               st["mono"])])
    out.append(_grid(rows, [width - 4.15 * inch, 1.35 * inch, 0.7 * inch, 0.6 * inch, 1.5 * inch]))
    if len(files) > MAX_PASSED_ROWS:
        out.append(Paragraph(f"{len(files) - MAX_PASSED_ROWS} more passed file(s) are listed in the JSON report.", st["small"]))
    return out


def _other(scan, st, width) -> list:
    out = []
    if scan.quarantined:
        out += _section(f"Quarantined files ({len(scan.quarantined)})", st, width)
        out.append(Paragraph("These files were moved to the quarantine vault and can no longer be loaded. Manage "
                             f'them with <font face="{_FONTS["mono"]}">modelsentry quarantine list</font>.', st["body"]))
        out.append(Spacer(1, 4))
        rows = [[Paragraph("FILE", st["head"]), Paragraph("VERDICT", st["head"]), Paragraph("QUARANTINE ID", st["head"])]]
        for q in scan.quarantined:
            rows.append([Paragraph(_t(q.get("original_path", ""), limit=300), st["cell"]),
                         Paragraph(_t(q.get("verdict", "")), st["cell"]), Paragraph(_t(q.get("id", "")), st["mono"])])
        out.append(_grid(rows, [width - 3.2 * inch, 0.9 * inch, 2.3 * inch]))
    if scan.ignored:
        out += _section(f"Skipped ({len(scan.ignored)})", st, width)
        out.append(Paragraph("Not analysed because they are not model artifacts (documentation, images, plain text, "
                             "empty files) or were excluded on purpose.", st["small"]))
        out.append(Spacer(1, 4))
        rows = [[Paragraph("PATH", st["head"]), Paragraph("REASON", st["head"])]]
        for p, why in scan.ignored[:MAX_SKIPPED_ROWS]:
            rows.append([Paragraph(_t(p, limit=300), st["cell"]), Paragraph(_t(why), st["cell"])])
        out.append(_grid(rows, [width * 0.6, width * 0.4]))
        if len(scan.ignored) > MAX_SKIPPED_ROWS:
            out.append(Paragraph(f"{len(scan.ignored) - MAX_SKIPPED_ROWS} more are listed in the JSON report.", st["small"]))
    return out


def _has_guide(check: str) -> bool:
    from .guidance import GUIDE
    return check in GUIDE


def _guidance(scan, st, width) -> list:
    """Appendix D: the in-depth guidance for every check that produced a finding, once per check."""
    from .guidance import guide
    checks = sorted({f.check for r in scan.files for f in r.findings if f.severity != "info" and _has_guide(f.check)})
    if not checks:
        return []
    out = _section("Appendix D. What each finding means and how to fix it", st, width)
    para = ParagraphStyle("g", parent=st["body"], spaceAfter=3)
    item = ParagraphStyle("gi", parent=st["body"], leftIndent=14, firstLineIndent=-10, spaceAfter=2)
    for c in checks:
        g = guide(c)
        out.append(Paragraph(f"<b>{_t(CHECKS.get(c, c))}</b> <font color='#6B7280'>({_t(c)})</font>", para))
        out.append(Paragraph(f"<b>What was found.</b> {_t(g['problem'])}", para))
        out.append(Paragraph(f"<b>Why it matters.</b> {_t(g['risk'])}", para))
        out.append(Paragraph("<b>How to fix it.</b>", para))
        out += [Paragraph(f"{i}.&nbsp;{_code_ticks(s)}", item) for i, s in enumerate(g["fix"], 1)]
        out.append(Paragraph(f"<b>When not to use the model.</b> {_t(g['reject'])}", para))
        out.append(Paragraph("<b>Read more:</b> " + " &middot; ".join(
            f'<link href="{_t(r["url"])}" color="#2563EB">{_t(r["title"])}</link>' for r in g["refs"]), para))
        out.append(Spacer(1, 8))
    return out


def _appendix(st, width) -> list:
    out = [PageBreak()] + _section("Appendix A. Verdicts and exit codes", st, width)
    codes = {"PASS": "0", "INCOMPLETE": "3", "UNSUPPORTED": "3", "REVIEW": "2", "UNSAFE": "2", "ERROR": "1"}
    rows = [[Paragraph("VERDICT", st["head"]), Paragraph("MEANING", st["head"]), Paragraph("EXIT CODE", st["head"])]]
    for v in reversed(VERDICT_ORDER):
        rows.append([_pill(v, VERDICT_COL[v], st, 0.95 * inch), Paragraph(_t(VERDICT_TEXT[v]), st["cell"]),
                     Paragraph(codes[v], st["cell"])])
    out.append(_grid(rows, [1.15 * inch, width - 1.95 * inch, 0.8 * inch]))
    out += _section("Appendix B. Security check catalogue", st, width)
    rows = [[Paragraph("CHECK ID", st["head"]), Paragraph("WHAT IT VERIFIES", st["head"])]]
    for k, v in CHECKS.items():
        rows.append([Paragraph(_t(k), st["mono"]), Paragraph(_t(v), st["cell"])])
    out.append(_grid(rows, [1.75 * inch, width - 1.75 * inch]))
    out += _section("Appendix C. Scope and limitations", st, width)
    for i, x in enumerate(LIMITS, 1):
        out.append(Paragraph(f"{i}.&nbsp;&nbsp;{_t(x)}", ParagraphStyle(
            "lim", parent=st["body"], leftIndent=12, firstLineIndent=-12, spaceAfter=4)))
    return out


def render_pdf(scan, path: str, paper: str = "letter") -> str:
    if not HAVE_REPORTLAB:
        raise PDFUnavailable("PDF reports need the reportlab package (pip install reportlab)")
    _fonts()
    st = _styles()
    ensure_report_id(scan)
    size = A4 if str(paper).lower() == "a4" else letter
    margin = 0.75 * inch
    width = size[0] - 2 * margin
    info = {"report_id": scan.report_id, "verdict": scan.verdict, "started": scan.started,
            "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    doc = BaseDocTemplate(path, pagesize=size, leftMargin=margin, rightMargin=margin, topMargin=0.8 * inch,
                          bottomMargin=0.85 * inch, title=f"Model Security Scan Report {scan.report_id}",
                          author=f"{TOOL} {VERSION}", subject=f"Overall verdict: {scan.verdict}", creator=TOOL)
    frame = Frame(margin, 0.85 * inch, width, size[1] - 1.65 * inch, id="body", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    cover_frame = Frame(margin, 0.85 * inch, width, size[1] - 1.0 * inch, id="cover", leftPadding=0,
                        rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [cover_frame], onPage=lambda c, d: _cover_band(c, d, info)),
                          PageTemplate("body", [frame])])
    story = [NextPageTemplate("body")]
    story += _summary(scan, st, width)
    story += _policy(scan, st, width)
    story += _actions(scan, st, width)
    story += _findings_table(scan, st, width)
    story += _file_details(scan, st, width)
    story += _passed(scan, st, width)
    story += _other(scan, st, width)
    story += _appendix(st, width)
    story += _guidance(scan, st, width)
    tmp = path + ".partial"
    doc.filename = tmp
    doc.build(story, canvasmaker=_canvas_class(info))
    os.replace(tmp, path)
    return path
