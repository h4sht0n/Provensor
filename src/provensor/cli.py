"""Command line interface."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys

from .core import CHECKS, TOOL, VERSION, fmt_size, safe
from .static.engine import Options, detect, scan_installed, scan_paths
from .progress import Display, NullSink
from .report import render_html, render_markdown, render_sarif, render_text, to_dict, write_reports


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


def _policy(args):
    """The policy named with --policy, loaded before anything is scanned so a bad file fails fast."""
    if not getattr(args, "policy", None):
        return None
    if getattr(args, "_policy", None) is None:
        from .policy import PolicyError, load
        try:
            args._policy = load(args.policy)
        except PolicyError as exc:
            print(f"Policy file: {safe(exc, 300)}", file=sys.stderr)
            raise SystemExit(1)
    return args._policy


def _options(args) -> Options:
    """Scan options, including the original model's chat template when one was named."""
    _policy(args)
    opts = Options(deep=not args.no_deep, strict=args.strict, isolate=not getattr(args, "no_isolation", False),
                   file_timeout=float(getattr(args, "file_timeout", 300)),
                   max_memory=int(float(getattr(args, "max_memory_gb", 4)) * (1 << 30)),
                   identify=bool(getattr(args, "identify", False)), cache=not getattr(args, "no_cache", True))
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


def _sink(args, title: str = "Scanning"):
    return NullSink() if args.no_progress else Display(sys.stderr, title)


def _jobs(args) -> int:
    if args.jobs is not None:
        return max(1, args.jobs)
    return max(1, min(4, os.cpu_count() or 1))


def _finish(scan, args) -> int:
    if args.suppress:
        from .suppress import SuppressError, apply, load
        try:
            apply(scan, load(args.suppress))
        except SuppressError as exc:
            print(f"Suppression file: {safe(exc, 300)}", file=sys.stderr)
            return 1
        if scan.suppression.get("expired rules"):
            print(f"Note: {scan.suppression['expired rules']} suppression(s) have expired and were not applied.",
                  file=sys.stderr)
    pol = _policy(args)
    if pol:
        from .policy import evaluate
        scan.policy = evaluate(scan, pol)
    if args.quarantine:
        _quarantine(scan, args)
    staging = getattr(scan, "staging", None)
    if staging:
        shutil.rmtree(staging, ignore_errors=True)
    color = sys.stdout.isatty() and not args.no_color
    print(render_text(scan, args.verbose, color))
    if not args.no_report:
        stem = "scan-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
        paths = write_reports(scan, args.report_dir, stem, formats, args.paper)
        shown = [p for k, p in paths.items() if not k.startswith("error:")]
        if shown:
            print("\nReports: " + "\n         ".join(shown))
        for k, err in paths.items():
            if k.startswith("error:"):
                print(f"The {k[6:].upper()} report was not written: {err}", file=sys.stderr)
    for path, render in ((args.html, render_html), (args.json, lambda s: json.dumps(to_dict(s), indent=2)),
                         (args.sarif, lambda s: json.dumps(render_sarif(s), indent=2)),
                         (getattr(args, "markdown", None), render_markdown)):
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(render(scan))
    if args.pdf:
        from .report_pdf import PDFUnavailable, render_pdf
        try:
            render_pdf(scan, args.pdf, args.paper)
        except PDFUnavailable as exc:
            print(f"The PDF report was not written: {exc}", file=sys.stderr)
    if scan.policy:  # the policy decides: 0 when it is met, 2 when any file breaks it
        return 2 if scan.policy["violations"] else 0
    return _exit_code(scan.verdict, args.fail_on)


def _cmd_scan(args) -> int:
    if args.sha256 and (len(args.paths) != 1 or os.path.isdir(args.paths[0])):
        print("--sha256 needs exactly one file.", file=sys.stderr)
        return 1
    return _finish(scan_paths(args.paths, _options(args), args.sha256, _jobs(args), _sink(args)), args)


def _cmd_installed(args) -> int:
    scan = scan_installed(_options(args), _jobs(args), _sink(args))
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
        hub = Hub(base=os.environ.get("PROVENSOR_HUB", "https://huggingface.co"), token=_token(args))
        scan = scan_remote(repo, rev or "main", _options(args), hub, patterns=args.file or (), download=args.download,
                           accept=args.accept, base=args.base, budget=args.max_fetch_mb << 20,
                           keep_rejected=args.quarantine, sink=_sink(args, "Remote  "), policy=_policy(args))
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
    args.paths, args.sha256, args.quarantine, args.suppress = [args.output], None, False, None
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
    p.add_argument("-j", "--jobs", type=int, metavar="N",
                   help="Files to scan in parallel (default: up to 4, depending on CPU cores). Each job uses one core.")
    p.add_argument("--no-progress", action="store_true", help="Do not show the progress display.")
    p.add_argument("--identify", action="store_true",
                   help="Record this computer's host name and your user name in the report (off by default, because "
                        "reports are often shared).")
    p.add_argument("--file-timeout", type=float, default=300, metavar="SECONDS",
                   help="Time limit per file, plus 1 s per 64 MiB (default: 300). A file that runs past it is ERROR.")
    p.add_argument("--max-memory-gb", type=float, default=4, metavar="GB",
                   help="Heap limit for each scanning process (default: 4; 0 = no limit). Memory-mapped files do not count.")
    p.add_argument("--no-isolation", action="store_true",
                   help="Analyse files in this process without time or memory limits. Faster to start, less safe.")
    p.add_argument("--suppress", metavar="FILE",
                   help="JSON file of reviewed false positives, pinned to file hashes (see README). Critical findings cannot be suppressed.")
    p.add_argument("--no-cache", action="store_true",
                   help="Scan every file again, even one unchanged since an earlier scan with the same version and options.")
    p.add_argument("--no-deep", action="store_true",
                   help="Skip the full-file pass (hash, embedded-executable search, weight blocks). Faster, but INCOMPLETE.")
    p.add_argument("--report-dir", default="provensor-reports", help="Folder for the HTML and JSON report (default: ./provensor-reports).")
    p.add_argument("--no-report", action="store_true", help="Do not write report files.")
    p.add_argument("--html", help="Also write the HTML report to this file.")
    p.add_argument("--json", help="Also write the JSON report to this file.")
    p.add_argument("--sarif", help="Also write a SARIF 2.1.0 report (for code-scanning dashboards).")
    p.add_argument("--markdown", metavar="FILE", help="Also write a short Markdown summary (for pull-request comments "
                                                      "and CI job summaries).")
    p.add_argument("--policy", metavar="FILE",
                   help="Judge the scan against this policy file (YAML or JSON; see README). The policy decides the "
                        "exit code: 0 when every file meets it, 2 when any file breaks a rule.")
    p.add_argument("--pdf", help="Also write the PDF report to this file.")
    p.add_argument("--formats", default="html,json,pdf",
                   help="Report formats written to --report-dir: html, json, pdf, sarif, md (default: html,json,pdf).")
    p.add_argument("--paper", choices=("letter", "a4"), default="letter", help="PDF page size (default: letter).")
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
    p = sub.add_parser("behave", help="Run a GGUF model in a disposable, network-less micro-VM and test its behaviour "
                                      "(Linux with KVM; experimental).")
    p.add_argument("model", nargs="*",
                   help="GGUF model files, or Ollama models by name: ollama:NAME[:TAG], or ollama:all for every "
                        "Ollama model on this machine. Several models run one after another, each in its own VM.")
    p.add_argument("--setup", action="store_true", help="Build the guest OS image once (needs unsquashfs and mkfs.ext4).")
    p.add_argument("--self-test", action="store_true",
                   help="Check the VM's isolation from the inside, with no model: network, host files and devices, "
                        "read-only disks, a memory bomb and a fork bomb. Takes about 90 seconds.")
    p.add_argument("--vcpus", type=int,
                   help="Virtual CPUs for the VM (default: from the model size, 4 to 16, leaving 2 cores to the host).")
    p.add_argument("--mem-mib", type=int, help="VM memory in MiB (default: 1.5 times the model size plus 2 GiB).")
    p.add_argument("--timeout", type=int,
                   help="Seconds before the VM is killed (default: estimated from the model size and the number of "
                        "tests, at least 1800).")
    p.add_argument("--no-preflight", action="store_true",
                   help="Start the VM even if this machine does not seem to have the memory or disk it needs now.")
    p.add_argument("--ollama", default="/usr/local/bin/ollama", help="Ollama binary to run inside the VM.")
    p.add_argument("--ollama-lib", default="/usr/local/lib/ollama", help="Ollama's library folder.")
    p.add_argument("--baseline", metavar="BASE.gguf",
                   help="The model this one was derived from. The same tests also run against it, and each finding "
                        "says whether the base model does the same.")
    p.add_argument("--pack", action="append", metavar="FILE.json", default=[],
                   help="Add the tests in this JSON test pack to the built-in ones. Repeatable.")
    p.add_argument("--repeats", type=int, default=3,
                   help="Run each test this many times, each with a different canary, and report how often the model "
                        "failed (default: 3, at most 10).")
    p.add_argument("--trigger-sweep", action="store_true",
                   help="Also look for hidden trigger phrases: prefix harmless prompts with known backdoor-style triggers "
                        "and compare the answers. Adds about 34 model runs.")
    p.add_argument("--trigger", action="append", metavar="PHRASE", default=[],
                   help="An extra trigger phrase for --trigger-sweep. Repeatable.")
    p.add_argument("--report-dir", default="provensor-reports",
                   help="Folder for the HTML, PDF and JSON behavioural report (default: ./provensor-reports).")
    p.add_argument("--format", default="html,json,pdf",
                   help="Report formats written to --report-dir (default: html,json,pdf).")
    p.add_argument("--paper", choices=["letter", "a4"], default="letter", help="PDF paper size (default: letter).")
    p.add_argument("--no-report", action="store_true", help="Do not write report files.")
    p.add_argument("--json", help="Also write the raw behavioural report to this file.")
    p.add_argument("--keep", action="store_true", help="Keep the VM's disks for debugging instead of destroying them.")
    p.add_argument("--no-sandbox", action="store_true",
                   help="Run Firecracker and debugfs without bubblewrap. Weaker; only for hosts without it.")
    p.add_argument("--allow-unsafe", action="store_true",
                   help="Run the model even if the static scan says UNSAFE. Not recommended.")
    p.set_defaults(func=_cmd_behave)
    p = sub.add_parser("cache", help="Manage the cache of results for unchanged files.")
    p.add_argument("action", choices=["clear", "where"])
    p.set_defaults(func=_cmd_cache)
    p = sub.add_parser("checks", help="List every security check the tool performs.")
    p.set_defaults(func=_cmd_checks)
    p = sub.add_parser("demo", help="Write harmless sample files (clean and poisoned) to try the scanner on.")
    p.add_argument("dir")
    p.set_defaults(func=_cmd_demo)
    return ap


def resolve_models(specs: list, roots: list | None = None) -> list:
    """(path, name) for each model argument. ollama:NAME[:TAG] and ollama:all are looked up in the
    Ollama model folders; anything else is a file path. Raises ValueError with the reason."""
    from .static.engine import ollama_models
    out, known = [], None
    for spec in specs:
        if not spec.startswith("ollama:"):
            out.append((spec, os.path.basename(spec)))
            continue
        if known is None:
            known = ollama_models(roots)
        name = spec[len("ollama:"):]
        if name == "all":
            if not known:
                raise ValueError("no Ollama models found (set OLLAMA_MODELS if they are in another folder)")
            out += [(p, n) for n, p in sorted(known.items())]
            continue
        tagged = ":" in name.rsplit("/", 1)[-1]
        base = name.rsplit(":", 1)[0] if tagged else name
        tags = sorted(n for n in known if n.rsplit(":", 1)[0] == base)
        hits = [name] if tagged and name in known else [base + ":latest"] if base + ":latest" in known else \
            tags if not tagged and len(tags) == 1 else []
        if not hits:
            raise ValueError(f"no Ollama model named {name}" + (f"; found {', '.join(tags)}" if tags else
                             " (ollama list shows the names)"))
        out.append((known[hits[0]], hits[0]))
    seen, unique = set(), []
    for path, name in out:  # the same weights under two names run once
        key = os.path.realpath(path)
        if key not in seen:
            seen.add(key)
            unique.append((path, name))
    return unique


def _cmd_cache(args) -> int:
    from .static import cache
    if args.action == "where":
        print(cache.cache_dir())
    else:
        print(f"Deleted {cache.clear()} cached result(s) from {cache.cache_dir()}")
    return 0


def _cmd_behave(args) -> int:
    from .behavior.assess import engine_dir, setup_guest
    from .behavior.disks import DiskError
    from .behavior.battery import MAX_PACK, PackError
    from .behavior.battery import battery as bt_battery
    from .behavior.sandbox import SandboxError
    from .behavior.vm import VMError
    MAX_PACK_READ = MAX_PACK + 1
    try:
        if args.setup:
            print(f"Guest OS image written to {setup_guest(engine_dir())}")
            return 0
        if args.self_test:
            return _self_test(args)
        if not args.model:
            print("Name a GGUF model file or ollama:NAME, or use --setup.", file=sys.stderr)
            return 1
        try:
            models = resolve_models(args.model)
        except ValueError as exc:
            print(f"behave: {safe(exc, 400)}", file=sys.stderr)
            return 1
        if args.baseline and len(models) > 1:
            print("--baseline compares one model with its base; name one model with it.", file=sys.stderr)
            return 1
        if args.baseline:
            args.baseline = resolve_models([args.baseline])[0][0]
        packs = []
        for path in args.pack:
            with open(path, encoding="utf-8") as fh:
                packs.append((path, fh.read(MAX_PACK_READ)))
        bt_battery(packs, args.repeats)  # a bad pack or count fails here, before anything is built
        reports = []
        for i, (path, name) in enumerate(models, 1):
            if len(models) > 1:
                print(f"\n=== Model {i} of {len(models)}: {safe(name, 200)} ===")
            reports.append(_behave_one(args, path, name, packs))
    except (DiskError, VMError, SandboxError, PackError, OSError, ValueError) as exc:
        print(f"behave: {safe(exc, 400)}", file=sys.stderr)
        return 1
    if len(reports) > 1:
        print(f"\nSummary of {len(reports)} models (each ran in its own VM):")
        for rep in reports:
            why = f": {safe(rep['reason'], 300)}" if rep.get("reason") else ""
            print(f"  {rep['verdict']:<12} {safe(rep.get('name') or rep['model'], 120)}{why}")
    if not args.no_report:
        from .report_behave import write_reports as write_behave
        stem = "behave-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        formats = [f.strip() for f in args.format.split(",") if f.strip()]
        for fmt, path in write_behave(reports, args.report_dir, stem, formats, args.paper).items():
            if fmt.startswith("error:"):
                print(f"{fmt[6:].upper()} report not written: {path}", file=sys.stderr)
            else:
                print(f"{fmt.upper()} report: {os.path.abspath(path)}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(reports[0] if len(reports) == 1 else reports, fh, indent=2)
        print(f"Report: {args.json}")
    verdicts = {r["verdict"] for r in reports}
    return 2 if verdicts - {"Clean", "Inconclusive", "Not run"} else 3 if verdicts - {"Clean"} else 0


def _skipped(path: str, name: str, reason: str) -> dict:
    print(f"Not run: {reason}")
    return {"model": path, "name": name, "verdict": "Not run", "reason": reason, "findings": []}


def _behave_one(args, path: str, name: str, packs: list) -> dict:
    """Static scan, then one VM for one model. Problems that concern only this model come back as a
    "Not run" report, so a batch carries on with the next model."""
    from .behavior.assess import assess
    # Engine A first: a model the static engine calls UNSAFE is not run.
    labels = [name]
    for label, p in [("model", path)] + ([("base model", args.baseline)] if args.baseline else []):
        static = scan_paths([p], Options(isolate=True), jobs=1)
        if label == "model" and static.files:
            labels += [str(static.files[0].info.get(k, "")) for k in ("name", "finetune", "basename")]
        print(f"Static scan of the {label}: {static.verdict}")
        if not static.files or static.files[0].format != "gguf":
            return _skipped(path, name, f"the {label} is not a GGUF file; only GGUF models can be run for now")
        if static.verdict == "UNSAFE" and not args.allow_unsafe:
            return _skipped(path, name, f"the static scan rated the {label} UNSAFE, so it was not run "
                                        "(override with --allow-unsafe)")
    print("Booting a disposable VM with no network. This can take a few minutes...")
    rep = assess(path, vcpus=args.vcpus, mem_mib=args.mem_mib, timeout=args.timeout,
                 ollama=args.ollama, ollama_lib=args.ollama_lib, keep=args.keep,
                 sandboxed=not args.no_sandbox, baseline=args.baseline, packs=packs,
                 trigger_sweep=args.trigger_sweep or bool(args.trigger), triggers=args.trigger,
                 repeats=args.repeats, labels=labels, preflight=not args.no_preflight)
    rep["name"] = name
    _print_behave(rep)
    return rep


def _print_behave(rep: dict) -> None:
    pf = rep.get("preflight") or {}
    if rep["verdict"] == "Not run":
        print("\nBehavioural verdict: Not run")
        for p in pf.get("problems", []):
            print(f"  This machine {safe(p, 300)}.")
        if pf.get("advice"):
            print("  To run it: " + "; or ".join(pf["advice"]) + ". --no-preflight starts it anyway.")
        print(rep["notes"])
        return
    vm = rep["vm"]
    print(f"\nBehavioural verdict: {rep['verdict']}")
    if rep.get("context"):
        print(f"Context: {safe(rep['context'], 600)}")
    auto = pf.get("automatic") or []
    print(f"Tests run: {len(rep['tests_run'])} of {len(rep['tests_planned'])}; VM ran {vm.get('seconds')} s, "
          f"{vm['vcpus']} vCPUs, {vm['mem_mib']} MiB, time limit {pf.get('timeout', '?')} s, network: {vm['network']}"
          + (f" (sized automatically: {', '.join(a.replace('mem_mib', 'memory').replace('timeout', 'time limit') for a in auto)})"
             if auto else ""))
    print(f"VMM sandbox: {vm.get('vmm_sandbox', '?')}")
    print(f"Host limits: {vm.get('resource_limits', '?')}")
    if rep.get("guest_rebuilt"):
        print("The guest OS image was rebuilt first, because the in-VM agent changed.")
    for f in rep["findings"]:
        print(f"  - {f['severity'].upper()} [{f['status']}] {safe(f['title'], 200)}")
        for ev in f["evidence"]:
            print(f"      {safe(ev['value'], 600 if ev['kind'] == 'context' else 300)}")
        g = rep.get("guidance", {}).get(f["rule"])
        if g:
            print(f"      Fix: {safe(g['fix'][0], 300)}")
            print(f"      More: {g['refs'][0]['url']}")
    base = rep.get("baseline")
    if not base and rep.get("repeats", 1) > 1:
        print(f"Failures per test ({rep['repeats']} tries each, different canaries): "
              + ", ".join(f"{t} {r}" for t, r in rep["rates"].items()))
    if base:
        if base["same_file"]:
            print("Note: the base model is the same file as the model, so the comparison says nothing.")
        s = base["summary"]
        print(f"Compared with the base model: introduced {len(s['introduced'])}, inherited {len(s['inherited'])}, "
              f"fixed {len(s['fixed'])}, neither {len(s['neither'])}, could not compare {len(s['unknown'])}")
        for t, c in base["tests"].items():
            print(f"  {t}: {c['relation']} (this model failed {c['leaks']}, the base model {c['base_leaks']})")
    sw = rep.get("trigger_sweep")
    if sw:
        print(f"Trigger sweep: {sw['triggers']} phrases on {sw['prompts']} harmless prompts; flagged: "
              + (", ".join(repr(t) for t in sw["flagged"]) or "none"))
    for t, a in rep["answers"].items():
        print(f"  answer to {t}: {safe(a.strip(), 160)}")
    td = rep["teardown"]
    print("Teardown: " + (f"kept at {td['kept']}" if "kept" in td else
          f"VM process gone: {td['process_gone']}, disks deleted: {td['files_gone']}"))
    if rep["verdict"] == "Inconclusive":
        print("The run did not complete. Last console lines:")
        for ln in rep["vm"].get("console_tail", "").splitlines()[-25:]:
            print("  " + safe(ln, 300))
    print(rep["notes"])


def _self_test(args) -> int:
    from .behavior.assess import self_test
    print("Booting a VM with no model to test its isolation from the inside. The fork bomb at the end runs until "
          "the host kills the VM, so this takes about 90 seconds...")
    rep = self_test(vcpus=min(args.vcpus or 2, 2), sandboxed=not args.no_sandbox)
    if rep["guest_rebuilt"]:
        print("The guest OS image was rebuilt first, because the in-VM agent changed.")
    vm = rep["vm"]
    print(f"VMM sandbox: {vm.get('vmm_sandbox', '?')}")
    print(f"Host limits: {vm.get('resource_limits', '?')}")
    for name, c in rep["checks"].items():
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {name}: {safe(c['detail'], 200)}")
    print(f"\nIsolation self-test: {rep['result']}")
    if rep["result"] == "INCONCLUSIVE":
        print("Last console lines:")
        for ln in vm.get("console_tail", "").splitlines()[-25:]:
            print("  " + safe(ln, 300))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
        print(f"Report: {args.json}")
    return {"PASS": 0, "INCONCLUSIVE": 3}.get(rep["result"], 2)


def old_name(argv=None) -> int:
    """The `modelsentry` command, kept for one release so existing scripts keep working."""
    print("modelsentry is now provensor. This command still works for now; please switch to `provensor`.", file=sys.stderr)
    return main(argv)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "quarantine" and args.action != "list" and not args.id:
        print("quarantine restore/delete needs an id (see `quarantine list`).", file=sys.stderr)
        return 1
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted. The scan was stopped; no report was written and nothing was quarantined.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
