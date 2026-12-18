"""Command line interface."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys

from .core import CHECKS, TOOL, VERSION, fmt_size, safe
from .engine import Options, detect, scan_installed, scan_paths
from .report import render_html, render_sarif, render_text, to_dict, write_reports


def _exit_code(verdict: str, fail_on: str) -> int:
    if verdict == "ERROR":
        return 1
    if verdict == "UNSAFE" or (verdict == "REVIEW" and fail_on in ("review", "incomplete")):
        return 2
    if verdict in ("INCOMPLETE", "UNSUPPORTED") and fail_on == "incomplete":
        return 3
    return 0


def _token(args):
    name = getattr(args, "token_env", None)
    if not name:
        return None
    tok = os.environ.get(name, "").strip()
    if not tok:
        raise SystemExit(f"The environment variable {name} is empty.")
    return tok


def _options(args) -> Options:
    """Scan options, including the original model's chat template when one was named."""
    opts = Options(deep=not args.no_deep, strict=args.strict)
    try:
        if getattr(args, "base_template", None):
            from .remote import load_base_local
            opts.base_templates = load_base_local(args.base_template)
            opts.base_label = f"the file {args.base_template}"
        elif getattr(args, "base", None) and args.cmd != "remote":
            from .remote import Hub, load_base_remote
            tpls, sha = load_base_remote(Hub(token=_token(args)), args.base)
            opts.base_templates, opts.base_label = tpls, f"{args.base}@{sha[:12]}"
    except Exception as exc:
        raise SystemExit(f"Could not load the original template: {safe(exc, 300)}")
    return opts


def _quarantine(scan, args) -> None:
    from .quarantine import QuarantineError, quarantine

    bad = ("UNSAFE", "REVIEW") if args.quarantine_on == "review" else ("UNSAFE",)
    for r in scan.files:
        local = getattr(r, "_local", None) or (None if r.path.startswith("hf://") else r.path)
        if r.verdict in bad and local and os.path.isfile(local):
            try:
                entry = quarantine(local, r.verdict, [f"{f.severity}: {f.title}" for f in r.findings if f.severity != "info"],
                                   r.sha256, source=r.path if r.path.startswith("hf://") else "")
                entry["original_path"] = entry["source"] or entry["original_path"]
                scan.quarantined.append(entry)
            except (QuarantineError, OSError) as exc:
                print(f"Could not quarantine {safe(local, 200)}: {safe(exc, 200)}", file=sys.stderr)


def _finish(scan, args) -> int:
    if args.quarantine:
        _quarantine(scan, args)
    staging = getattr(scan, "staging", None)
    if staging:
        shutil.rmtree(staging, ignore_errors=True)
    color = sys.stdout.isatty() and not args.no_color
    print(render_text(scan, args.verbose, color))
    if not args.no_report:
        stem = "scan-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        paths = write_reports(scan, args.report_dir, stem)
        print(f"\nReport: {paths['html']}\n        {paths['json']}")
    for path, render in ((args.html, render_html), (args.json, lambda s: json.dumps(to_dict(s), indent=2)),
                         (args.sarif, lambda s: json.dumps(render_sarif(s), indent=2))):
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(render(scan))
    return _exit_code(scan.verdict, args.fail_on)


def _cmd_scan(args) -> int:
    if args.sha256 and (len(args.paths) != 1 or os.path.isdir(args.paths[0])):
        print("--sha256 needs exactly one file.", file=sys.stderr)
        return 1
    return _finish(scan_paths(args.paths, _options(args), args.sha256), args)


def _cmd_installed(args) -> int:
    scan = scan_installed(_options(args))
    if not scan.targets:
        print("No model folders of Ollama, Hugging Face, LM Studio, GPT4All, Jan or llama.cpp were found in their "
              "default places. Pass the folder to `scan` instead.")
        return 0
    print("Scanning installed models in:\n  " + "\n  ".join(scan.targets) + "\n")
    return _finish(scan, args)


def _cmd_remote(args) -> int:
    from .remote import Hub, HubError, scan_remote

    repo, _, rev = args.repo.partition("@")
    repo = repo.removeprefix("https://huggingface.co/").removeprefix("hf://").strip("/")
    try:
        hub = Hub(base=os.environ.get("MODELSENTRY_HUB", "https://huggingface.co"), token=_token(args))
        scan = scan_remote(repo, rev or "main", _options(args), hub, patterns=args.file or (), download=args.download,
                           accept=args.accept, base=args.base, budget=args.max_fetch_mb << 20,
                           keep_rejected=args.quarantine)
    except HubError as exc:
        print(f"Remote scan failed: {safe(exc, 300)}", file=sys.stderr)
        return 1
    return _finish(scan, args)


def _cmd_sanitize(args) -> int:
    from .core import open_regular
    from .sanitize import SanitizeError, sanitize_gguf, torch_to_safetensors

    try:
        f, size = open_regular(args.input)
        with f:
            fmt = detect(os.path.basename(args.input), f.read(64), size)
        new_tpl = None
        mode = "strip" if args.strip_template else "keep"
        if args.replace_template:
            f2, n = open_regular(args.replace_template)
            with f2:
                if n > 4 << 20:
                    raise SanitizeError("the replacement template is larger than 4 MiB")
                new_tpl, mode = f2.read().decode("utf-8"), "replace"
        if fmt == "gguf":
            res = sanitize_gguf(args.input, args.output, mode, new_tpl, args.force, args.scrub_weights)
        elif fmt == "zip":
            res = torch_to_safetensors(args.input, args.output, args.force)
        else:
            raise SanitizeError(
                f"there is no sanitizer for this file type ({fmt}). GGUF files can be rebuilt and PyTorch zip "
                "checkpoints can be converted to safetensors. For other pickles, ask the publisher for safetensors.")
    except (SanitizeError, OSError, UnicodeDecodeError) as exc:
        print(f"Could not sanitize: {safe(exc, 400)}", file=sys.stderr)
        return 1
    if res["kind"] == "gguf":
        print(f"Clean copy written to {res['output']}")
        print(f"  size: {fmt_size(res['input_size'])} -> {fmt_size(res['output_size'])} "
              f"({res['bytes_removed']:,} bytes of padding and appended data removed)")
        print(f"  tensors copied and verified by hash: {res['tensors_verified']}")
        print(f"  duplicate metadata keys removed: {res['duplicate_keys_removed']}")
        print(f"  unused weight blocks cleared: {res['weight_blocks_scrubbed']:,}"
              + ("" if args.scrub_weights else " (not requested; use --scrub-weights)"))
        print(f"  chat template: {res['template']}")
        if not args.strip_template and not args.replace_template:
            print("  note: the chat template was kept. If the scan flagged it, run again with "
                  "--replace-template or --strip-template.")
    else:
        print(f"Safetensors file written to {res['output']} ({res['tensors_written']} tensors, "
              f"{fmt_size(res['output_size'])}).")
        if res["non_tensor_entries_dropped"]:
            print(f"  entries that were not tensors were left out: {', '.join(map(str, res['non_tensor_entries_dropped'][:8]))}")
    print("\nScanning the result:\n")
    args.paths, args.sha256, args.quarantine = [args.output], None, False
    return _cmd_scan(args)


def _cmd_quarantine(args) -> int:
    from . import quarantine as q

    try:
        if args.action == "list":
            items = q.entries()
            if not items:
                print(f"The quarantine vault is empty ({q.vault_dir()}).")
            for e in items:
                print(f"{e['id']}  {e.get('verdict', ''):7} {fmt_size(e.get('size'))}  {safe(e.get('source') or e.get('original_path', ''), 300)}")
                for reason in e.get("reasons", [])[:5]:
                    print(f"    {safe(reason, 200)}")
        elif args.action == "restore":
            dest = q.restore(args.id, args.to, args.force)
            print(f"Restored to {dest}. The file is as dangerous as it was when it was quarantined.")
        else:
            q.delete(args.id)
            print(f"Deleted {args.id}.")
    except (q.QuarantineError, OSError) as exc:
        print(f"Quarantine: {safe(exc, 300)}", file=sys.stderr)
        return 1
    return 0


def _cmd_checks(args) -> int:
    for k, v in CHECKS.items():
        print(f"{k:24} {v}")
    return 0


def _cmd_demo(args) -> int:
    from ._fixtures import write_demo

    for name in write_demo(args.dir):
        print("wrote", name)
    print(f"\nThese are harmless test files. Try: {TOOL} scan {args.dir}")
    return 0


def _common(p, base: bool = True) -> None:
    p.add_argument("--strict", action="store_true",
                   help="Fail closed: pickle formats are never accepted, documentation is checked for instructions aimed "
                        "at AI agents, and a GGUF chat template must be compared with the original (--base).")
    if base:
        p.add_argument("--base", metavar="OWNER/NAME",
                       help="The original model on Hugging Face. GGUF chat templates must be identical to its template.")
        p.add_argument("--base-template", metavar="FILE",
                       help="A local file with the original chat template (.jinja text or tokenizer_config.json).")
        p.add_argument("--token-env", metavar="VAR",
                       help="Name of an environment variable holding a Hugging Face token. No token is sent without this.")
    p.add_argument("--quarantine", action="store_true",
                   help="Move files with an UNSAFE verdict into the quarantine vault so nothing can load them.")
    p.add_argument("--quarantine-on", choices=("unsafe", "review"), default="unsafe",
                   help="Lowest verdict that --quarantine acts on (default: unsafe).")
    p.add_argument("--no-deep", action="store_true",
                   help="Skip the full-file pass (hash, embedded-executable search, weight blocks). Faster, but INCOMPLETE.")
    p.add_argument("--report-dir", default="modelsentry-reports", help="Folder for the HTML and JSON report (default: ./modelsentry-reports).")
    p.add_argument("--no-report", action="store_true", help="Do not write report files.")
    p.add_argument("--html", help="Also write the HTML report to this file.")
    p.add_argument("--json", help="Also write the JSON report to this file.")
    p.add_argument("--sarif", help="Also write a SARIF 2.1.0 report (for code-scanning dashboards).")
    p.add_argument("-v", "--verbose", action="store_true", help="Print every check and the evidence for each finding.")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--fail-on", choices=("unsafe", "review", "incomplete"), default="incomplete",
                   help="Lowest verdict that gives a non-zero exit code: 2 for UNSAFE/REVIEW, 3 for INCOMPLETE/UNSUPPORTED. "
                        "Default: incomplete (only PASS exits 0).")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=TOOL, description="Static security scanner for local AI model files. It never loads or runs a model.")
    ap.add_argument("-V", "--version", action="version", version=f"{TOOL} {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan", help="Scan model files or folders.")
    p.add_argument("paths", nargs="+")
    p.add_argument("--sha256", help="Expected SHA-256 of the single file being scanned.")
    _common(p)
    p.set_defaults(func=_cmd_scan)
    p = sub.add_parser("remote", help="Scan a Hugging Face repository before downloading it.")
    p.add_argument("repo", help="owner/name, optionally with @revision.")
    p.add_argument("--file", action="append", metavar="PATTERN", help="Only scan files matching this pattern, e.g. '*Q4_K_M.gguf'. Repeatable.")
    p.add_argument("--download", metavar="DIR",
                   help="Download into a staging area, scan every file in full, and release the files to DIR only if the result is acceptable.")
    p.add_argument("--accept", choices=("pass", "incomplete", "review"), default="pass",
                   help="Worst verdict that --download still releases (default: pass). UNSAFE is never released.")
    p.add_argument("--max-fetch-mb", type=int, default=128, help="Most data to fetch per file without --download (default 128).")
    _common(p)
    p.set_defaults(func=_cmd_remote)
    p = sub.add_parser("installed", help="Scan models already installed by Ollama, Hugging Face, LM Studio, GPT4All, Jan and llama.cpp.")
    _common(p)
    p.set_defaults(func=_cmd_installed)
    p = sub.add_parser("sanitize", help="Write a safe copy: rebuild a GGUF file, or convert a PyTorch checkpoint to safetensors.")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--strip-template", action="store_true", help="GGUF: remove every chat template.")
    g.add_argument("--replace-template", metavar="FILE", help="GGUF: replace the chat template with this trusted Jinja file.")
    p.add_argument("--scrub-weights", action="store_true",
                   help="GGUF: zero the unused bytes of weight blocks whose scale is zero. The model's values do not change.")
    p.add_argument("--force", action="store_true", help="Replace the output file if it exists.")
    _common(p)
    p.set_defaults(func=_cmd_sanitize)
    p = sub.add_parser("quarantine", help="List, restore or delete quarantined files.")
    p.add_argument("action", choices=("list", "restore", "delete"))
    p.add_argument("id", nargs="?")
    p.add_argument("--to", help="restore: write the file here instead of its original place.")
    p.add_argument("--force", action="store_true", help="restore: replace an existing file.")
    p.set_defaults(func=_cmd_quarantine)
    p = sub.add_parser("checks", help="List every security check the tool performs.")
    p.set_defaults(func=_cmd_checks)
    p = sub.add_parser("demo", help="Write harmless sample files (clean and poisoned) to try the scanner on.")
    p.add_argument("dir")
    p.set_defaults(func=_cmd_demo)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "quarantine" and args.action != "list" and not args.id:
        print("quarantine restore/delete needs an id (see `quarantine list`).", file=sys.stderr)
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
