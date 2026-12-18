# Changelog

## 0.3.0 (2026-12-18)

### Added
- **Live progress display**: overall progress, data rate, time remaining, files done and remaining,
  and one line per model being scanned with its name, phase and progress. When output is not a
  terminal, one line per finished file is printed instead. `--no-progress` turns it off.
- **PDF reports**, written with the HTML and JSON reports after every scan: executive summary,
  recommended actions, findings by severity, per-file details with every check, passed files and
  appendices (verdicts, check catalogue, limitations). `--pdf FILE`, `--formats`, `--paper`.
- **Parallel scanning** with `--jobs N` (default: up to 4).
- **Suppression file** (`--suppress FILE`) for reviewed false positives: pinned to the file's
  SHA-256, reason required, optional expiry, never applies to critical findings.
- **Report ID and audit details** (host, user, system, settings) in every report.
- Readable model names for installed models: `Hugging Face org/name: file` and
  `LM Studio: publisher/repo/file` instead of cache paths.

### Changed
- The full-file pass is about twice as fast (one vectorised pass for all executable signatures).
- The terminal summary lists only files that need attention; `-v` lists every file.
- Ctrl+C stops a scan cleanly with exit code 130; nothing is written or quarantined.
- New dependency: `reportlab` (PDF reports).

### Fixed
- `python -m modelsentry` no longer re-runs itself in worker processes.
- Folders named `.cache` (where Hugging Face keeps models) are no longer skipped when scanning a
  directory. `.git` and `__pycache__` are still skipped, and are now listed in the report.
- Empty files are listed as skipped instead of `UNSUPPORTED`.
- Hugging Face cache scans name files after their repository and still scan blobs that no snapshot
  refers to.

## 0.2.0

- Remote scanning of Hugging Face repositories, gated downloads, quarantine, strict mode,
  template baseline comparison, weight-block check.

## 0.1.0

- Initial version: GGUF, pickle/PyTorch, safetensors, ONNX, Keras, NumPy and config scanning,
  GGUF and PyTorch sanitizers, HTML/JSON/SARIF reports.
