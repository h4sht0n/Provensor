"""Tests for 0.3.0: progress display, parallel scanning, PDF reports, suppressions and installed-model names."""
import io, json, os, shutil, subprocess

import pytest

from modelsentry import Options, scan_file, scan_paths
from modelsentry import _fixtures as fx
from modelsentry import progress
from modelsentry.cli import main
from modelsentry.engine import hf_cache_targets
from modelsentry.report import to_dict
from modelsentry.suppress import SuppressError, apply, load

O = Options()


def models(tmp_path, n_clean=3):
    d = tmp_path / "models"
    d.mkdir()
    for i in range(n_clean):
        fx.build_gguf(d / f"clean{i}.gguf", tensors=[("w", (1 << 16,), 0, b"\x07" * (1 << 18))])
    fx.build_gguf(d / "bad.gguf", template=fx.POISONED_TEMPLATE)
    (d / "code.pkl").write_bytes(fx.malicious_pickle_bytes())
    fx.build_safetensors(d / "ok.safetensors")
    (d / "README.md").write_text("hi")
    (d / "empty.bin").write_bytes(b"")
    return d


def summary(scan):
    return sorted((os.path.basename(r.path), r.verdict, r.sha256, len(r.findings)) for r in scan.files)


# ---------------------------------------------------------------- parallel scanning

def test_parallel_matches_sequential(tmp_path):
    d = models(tmp_path)
    seq = scan_paths([str(d)], O, jobs=1)
    par = scan_paths([str(d)], O, jobs=3)
    assert summary(seq) == summary(par) and seq.verdict == par.verdict == "UNSAFE"
    assert [r.path for r in par.files] == [r.path for r in seq.files]  # report order does not depend on timing
    assert {p for p, _ in par.ignored} == {p for p, _ in seq.ignored}
    assert any("empty file" in why for _, why in par.ignored)
    assert par.environment["parallel jobs"] == 3 and "host" not in par.environment and "user" not in par.environment
    assert par.environment["modelsentry"].startswith("0.4.0")


def test_reports_name_the_code_and_identify_people_only_on_request(tmp_path):
    from dataclasses import replace
    from modelsentry import core
    from modelsentry.report import render_html
    d = models(tmp_path)
    scan = scan_paths([str(d)], replace(O, identify=True), jobs=1)
    assert scan.environment["host"] and scan.environment["user"]
    plain = scan_paths([str(d)], O, jobs=1)
    html = render_html(plain)
    assert core.VERSION in html and plain.environment["modelsentry"] == core.VERSION
    if os.path.isdir(os.path.join(os.path.dirname(__file__), "..", ".git")):
        assert core.COMMIT and core.VERSION.endswith("+g" + core.COMMIT)


def test_cli_parallel_run_through_python_m(tmp_path):
    d = models(tmp_path, 2)
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    p = subprocess.run(["python3", "-m", "modelsentry", "scan", str(d), "-j", "2", "--no-report", "--no-progress"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 2, p.stderr
    assert "UNSAFE" in p.stdout and p.stdout.count("Overall:") == 1  # workers did not re-run the command


# ---------------------------------------------------------------- progress

class Rec:
    def __init__(self):
        self.calls = []

    def begin(self, items):
        self.calls.append(("begin", len(items)))

    def start(self, slot):
        self.calls.append(("start", slot))

    def update(self, slot, frac, name):
        self.calls.append(("upd", slot, frac, name))

    def finish(self, slot, verdict):
        self.calls.append(("finish", slot, verdict))

    def end(self):
        self.calls.append(("end",))


def test_progress_phases_reach_completion(tmp_path):
    rec = Rec()
    big = fx.build_gguf(tmp_path / "q.gguf", tensors=[("w", (32 * 40000,), 8, (b"\x00\x3c" + b"\x01" * 32) * 40000)])
    scan_paths([big], O, sink=rec)
    ups = [c for c in rec.calls if c[0] == "upd"]
    assert [c[3] for c in ups][0] == "weight blocks" and ups[-1][3] == "full-file pass"
    assert ups[-1][2] == pytest.approx(1.0) and all(0 <= c[2] <= 1 for c in ups)
    assert rec.calls[0] == ("begin", 1) and rec.calls[-2][0] == "finish" and rec.calls[-1] == ("end",)


def test_display_lines_and_log_mode(tmp_path):
    buf = io.StringIO()
    dsp = progress.Display(buf, tty=False)
    dsp.begin([("Ollama llama3:latest (model)", 100), ("b.gguf", 50), ("c.gguf", 0)])
    dsp.start(0)
    dsp.update(0, 0.5, "full-file pass")
    text = dsp.text()
    assert "1 in progress, 2 remaining" in text[1] and "Ollama llama3:latest (model)" in text[2] and "50%" in text[2]
    dsp.finish(0, "PASS")
    dsp.finish(1, "UNSAFE")
    dsp.finish(2, None)
    dsp.end()
    assert buf.getvalue().splitlines() == ["[1/3] PASS        Ollama llama3:latest (model)", "[2/3] UNSAFE      b.gguf"]
    tty = io.StringIO()
    d2 = progress.Display(tty, tty=True)
    d2.begin([("x", 10)])
    d2.start(0)
    d2.update(0, 0.3, "weight blocks")
    d2.update(0, 0.1, "full-file pass")  # a later phase never moves the bar backwards
    assert d2.active[0][0] == 0.3
    d2.finish(0, "PASS")
    d2.end()
    assert "\033[2K" in tty.getvalue() and "Scanning" in tty.getvalue()


# ---------------------------------------------------------------- PDF

def test_pdf_report_is_built_and_hostile_text_is_inert(tmp_path):
    pytest.importorskip("reportlab")
    from modelsentry.report_pdf import render_pdf
    d = tmp_path / "m"
    d.mkdir()
    hostile = '<img src="/etc/passwd"/><font name="x">&amp; \u202e \u4e2d\u6587 \U0001F600'
    fx.build_gguf(d / "clean.gguf")
    fx.build_gguf(d / '<img src="x">.gguf', template=fx.POISONED_TEMPLATE + hostile)
    scan = scan_paths([str(d)], O)
    out = tmp_path / "r.pdf"
    render_pdf(scan, str(out), "a4")
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF-") and raw.rstrip().endswith(b"%%EOF") and len(raw) > 5000
    assert scan.report_id.startswith("MS-") and to_dict(scan)["report_id"] == scan.report_id
    if shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", str(out), "-"], capture_output=True, text=True).stdout
        assert "<img" in text and "Model Security Scan Report" in text and "Page 1 of" in text
        assert "Appendix B. Security check catalogue" in text


def test_cli_writes_all_report_formats(tmp_path):
    pytest.importorskip("reportlab")
    d = models(tmp_path, 1)
    rd = tmp_path / "rep"
    assert main(["scan", str(d), "--report-dir", str(rd), "--no-progress", "--paper", "a4"]) == 2
    exts = sorted(os.path.splitext(n)[1] for n in os.listdir(rd))
    assert exts == [".html", ".json", ".pdf"]
    rd2 = tmp_path / "rep2"
    assert main(["scan", str(d), "--report-dir", str(rd2), "--formats", "json", "--no-progress"]) == 2
    assert [os.path.splitext(n)[1] for n in os.listdir(rd2)] == [".json"]


# ---------------------------------------------------------------- suppressions

def test_suppression_rules(tmp_path):
    p = fx.build_gguf(tmp_path / "u.gguf", template=fx.CLEAN_TEMPLATE + " see https://vendor.example.net/docs")
    rep = scan_file(p, O)
    assert rep.verdict == "REVIEW" and rep.findings[0].check == "content.network"
    rules_path = tmp_path / "s.json"

    def write(entries):
        rules_path.write_text(json.dumps({"suppressions": entries}))
        return load(str(rules_path))

    good = {"sha256": rep.sha256, "check": "content.network", "reason": "Vendor documentation link, reviewed"}
    scan = scan_paths([p], O)
    stats = apply(scan, write([good]))
    r = scan.files[0]
    assert r.verdict == "PASS" and r.checks["content.network"].status == "pass" and r.suppressed[0]["reason"]
    assert stats["findings suppressed"] == 1
    scan = scan_paths([p], O)
    apply(scan, write([{**good, "expires": "2020-01-01"}]))
    assert scan.files[0].verdict == "REVIEW" and scan.suppression["expired rules"] == 1
    scan = scan_paths([p], O)
    apply(scan, write([{**good, "sha256": "0" * 64}]))
    assert scan.files[0].verdict == "REVIEW"  # pinned to the file's hash
    bad = fx.build_gguf(tmp_path / "b.gguf", template=fx.POISONED_TEMPLATE)
    scan = scan_paths([bad], O)
    sha = scan.files[0].sha256
    apply(scan, write([{"sha256": sha, "check": "content.exec", "reason": "attempt to hide a critical finding"}]))
    assert scan.files[0].verdict == "UNSAFE" and scan.suppression["critical findings not suppressed"] >= 1
    for broken in ([{**good, "reason": "x"}], [{**good, "check": "nope"}], [{**good, "sha256": "abc"}],
                   [{**good, "expires": "soon"}]):
        with pytest.raises(SuppressError):
            write(broken)
    write([good])
    assert main(["scan", p, "--suppress", str(rules_path), "--no-report", "--no-progress"]) == 0


def test_partial_status_survives_suppression(tmp_path):
    p = fx.build_gguf(tmp_path / "s.gguf", template=fx.CLEAN_TEMPLATE + " https://vendor.example.net/x")
    scan = scan_paths([p], Options(strict=True))
    r = scan.files[0]
    assert r.checks["template.baseline"].status == "not_run"
    rules = [{"sha256": r.sha256, "check": "content.network", "title": None, "reason": "reviewed vendor link",
              "expires": None}]
    apply(scan, rules)
    assert scan.files[0].verdict == "INCOMPLETE"  # suppression never turns an incomplete check into a pass


# ---------------------------------------------------------------- installed-model names

def test_hf_cache_labels(tmp_path):
    root = tmp_path / "hub"
    blobs = root / "models--org--name" / "blobs"
    snap = root / "models--org--name" / "snapshots" / ("a" * 40)
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    fx.build_safetensors(blobs / "b1")
    fx.build_safetensors(blobs / "orphan")
    os.symlink("../../blobs/b1", snap / "model.safetensors")
    (root / ".locks").mkdir()
    (root / ".locks" / "x.lock").write_text("")
    targets = hf_cache_targets(str(root))
    labels = [t["label"] for t in targets]
    assert labels[0] == "Hugging Face org/name: model.safetensors"
    from modelsentry.engine import _run
    scan = _run(targets, O, [])
    got = sorted(r.label for r in scan.files)
    assert got == ["Hugging Face cache, file outside any snapshot: models--org--name/blobs/orphan",
                   "Hugging Face org/name: model.safetensors"]


def test_skipped_folders_are_reported(tmp_path):
    d = tmp_path / "repo"
    (d / ".git").mkdir(parents=True)
    (d / ".git" / "evil.pkl").write_bytes(fx.malicious_pickle_bytes())
    (d / ".cache").mkdir()
    (d / ".cache" / "m.pkl").write_bytes(fx.malicious_pickle_bytes())
    scan = scan_paths([str(d)], O)
    assert scan.verdict == "UNSAFE"  # .cache is no longer skipped
    assert any(p.endswith(".git") and "skipped" in why for p, why in scan.ignored)
