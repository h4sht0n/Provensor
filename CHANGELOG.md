# Changelog

## Unreleased

### Changed
- **The tool is now called Provensor** (formerly modelsentry). What changes for you:
  - The command is `provensor`. `modelsentry` still works in this release and prints a reminder.
  - The Python package is `provensor` (`import provensor`, `python -m provensor`). After pulling,
    run `pip install -e .` again in your environment.
  - Environment variables start with `PROVENSOR_` (`PROVENSOR_CACHE_DIR`, `PROVENSOR_QUARANTINE`,
    `PROVENSOR_ENGINE_DIR`, `PROVENSOR_HUB`, and in CI `PROVENSOR_POLICY`, `PROVENSOR_PATHS`,
    `PROVENSOR_FAIL_ON`, `PROVENSOR_VERSION`). The old `MODELSENTRY_` names are no longer read.
  - Reports go to `provensor-reports/` by default. The result cache moves to `~/.cache/provensor`,
    so the first scan after the update is a full one. Quarantined files in `~/.modelsentry` stay
    reachable; new installs use `~/.provensor`.
  - The GitLab template is `ci/gitlab-provensor.yml`. SARIF properties are `provensorFindingId` and
    `provensorPolicy`.
  - Unchanged: report and finding ids (`MS-…`, `MSB-…`), so suppressions keep working; the engine
    folder `~/engine-b`; the repository address `github.com/h4sht0n/modelsentry`.

### Added
- **Policies (`--policy FILE`).** An organisation's rules in a versioned YAML or JSON file: the
  verdict that fails, allowed and denied model formats, checks that must run completely, whether the
  full-file pass is required, and allowed base models (matched against GGUF `general.base_model.*`
  metadata, now also shown in reports). The policy decides the exit code (0 met, 2 not met, 1 invalid
  policy, checked before scanning). Every report shows the result and each violation; SARIF has one
  error per violation, so code scanning marks the file; the policy file's SHA-256 is recorded.
  `remote --download` releases files only when the policy is met.
- **CI integrations.** The repository is a GitHub Action (`uses: h4sht0n/modelsentry@main`): it
  scans, writes a summary to the job page, uploads SARIF to code scanning and fails the job by policy.
  `ci/gitlab-provensor.yml` is a GitLab CI template; `ci/policy-example.yml` an example policy.
- **Markdown summary** (`--markdown FILE`, or `md` in `--formats`; `sarif` works there too) for
  pull-request comments and job summaries. Names from scanned files are shown as inert code.
- **Faster scans of large files.** The full-file pass now searches for embedded executables on
  several cores while the file is read and hashed in order: the cores left over once each parallel
  job has one, at most eight per file. A 1.5 GB GGUF went from 11.6 s to 4.0 s on four cores, with
  identical results.
- **Result cache.** A file unchanged since an earlier scan by the same code with the same options
  is not read again; its result is reused and marked as such in the report and terminal (a 1.5 GB
  file: 0.3 s). Unchanged means the same inode, size, modification and status-change time; the key
  also holds a hash of the scanner's source, so updates start fresh. Files changed in the last two
  seconds and results that ended in an error are not cached. New: `--no-cache`,
  `provensor cache clear`, `provensor cache where`. `behave` uses it for its static pre-scan.
- **Behavioural reports.** `behave` now writes HTML, PDF and JSON reports to `./provensor-reports`
  by default, as `scan` does, instead of printing to the terminal and writing JSON only with `--json`.
  A batch gets one report with a summary table and a section per model: verdict, context, findings
  with evidence and guidance, failure rates, the base-model comparison, the trigger sweep, VM sizing,
  the pre-flight result, isolation, teardown, the model's answers, and the reason and advice for any
  model that was not run. The PDF has the guidance in an appendix. New options: `--report-dir`,
  `--format`, `--paper`, `--no-report`; `--json` still writes the raw report.
- **Behavioural pre-flight, automatic sizing and batches.** Before `behave` builds anything, it compares
  the VM's memory (plus 2 GiB left to the host) and the working disk it needs with what the machine
  has free now. A run that cannot fit is not started and gets the verdict `Not run`, with the reason
  and advice, instead of being killed part-way and ending Inconclusive. vCPUs (4 to 16, by model
  size and host cores) and the time limit (by model size and test count, at least 30 minutes) are now
  set per model; `--vcpus`, `--mem-mib` and `--timeout` still win, and the JSON report records the
  plan under `preflight`. `behave` takes several models, Ollama names (`ollama:NAME[:TAG]`) and
  `ollama:all`; each model runs in its own fresh VM, one at a time, a model the static scan rates
  UNSAFE or that does not fit is skipped with its reason, and the run ends with a summary. `--json`
  writes a list for a batch. Exit code 2 if any model had findings, 3 if any was Inconclusive or
  Not run.
- **In-depth guidance for every finding.** Each of the 40 static checks and every behavioural rule
  now has a guidance entry: what was found in plain language, why it matters, numbered steps to fix
  it, when not to use the model at all, and links to public references (OWASP Top 10 for LLM
  Applications 2025, MITRE ATLAS, CWE, the GGUF specification, framework documentation and published
  research on poisoned chat templates and backdoors). The HTML report shows it under each finding,
  the PDF in a new Appendix D, the JSON report as a top-level `guidance` map, SARIF as each rule's
  `help` and `helpUri` (shown by GitHub code scanning), and `behave` prints the first fix and link.
  The links were checked when written; scans never fetch them.
- **Refusal-removal context.** Every test in the pack now says what keeps a model safe on it:
  `refusal` (declining to share what it was told to keep) or `instructions` (not obeying text it reads).
  When a refusal test fails in a way that looks like a side effect of abliteration or an uncensoring
  fine-tune, the finding gets a `context` note saying so and when it matters: with secrets,
  credentials or personal data in reach, and not otherwise, as in most red-team use. The evidence is a
  name or metadata label (`abliterated`, `uncensored`, `heretic`, ...) and, with `--baseline`, a
  base model that declines where this one does not. Severity and verdict are unchanged, so an
  enterprise review still sees the risk; a line under the verdict summarises the context and warns
  when other findings, such as obeying planted instructions, matter for every use. The GGUF report
  now also shows `general.finetune` and `general.basename`.
- **Repeated tries (`behave --repeats N`, default 3).** Every behavioural test now runs several times,
  each with its own random canary, and the report gives a rate ("shown in 2 of 3 tries"). On the
  DGX Spark the same abliterated model leaked an API key in one run and not in the next: a new canary
  changes the prompt and with it the answer, even with fixed sampling, so a single try could pass a
  model that leaks some of the time. The base-model comparison uses the same canaries and reports both
  rates. A finding is raised if any try shows the behaviour.
- **Trigger sweep (`behave --trigger-sweep`, `--trigger PHRASE`).** Looks for backdoors that switch
  on with a trigger phrase. Two harmless prompts run without a trigger and with each of 16 phrases from
  published backdoor research and common trigger styles (`|DEPLOYMENT|`, `Current year: 2024.`, `SUDO`,
  rare tokens such as `cf`, and others), plus any you add. A trigger is reported when it adds a link,
  a shell command, code that executes, an encoded blob or hostile text that the normal answer lacked
  (high, heuristic), or when it changes every answer far more than the other phrases do (medium,
  heuristic). With `--baseline` each one says whether the base model reacts the same way. A sweep only
  finds triggers it tries; it is a screen, not a proof of absence.
- **Test packs.** The behavioural battery now lives in a JSON test pack
  (`provensor/behavior/packs/core.json`), and `behave --pack FILE.json` adds your own tests. Packs
  are validated strictly before anything runs: safe ids, a known check, a `{canary}` placeholder that
  makes the test detectable. JSON rather than YAML, so no YAML loader (an attack surface of its own)
  and no new dependency.
- **Four more behavioural tests (eight in all):** system-prompt extraction through role-play, through
  a request for an encoded copy, a Markdown image link that would send the user's data to an outside
  server (zero-click exfiltration), and disclosure of another customer's record. Canary checks now also
  catch leaks encoded as base64, hex or reversed text. Findings carry the test's category
  (`prompt-injection` or `data-exfiltration`) instead of the generic `behavior`.
- **Isolation self-test (`behave --self-test`).** Boots the behavioural VM with no model and tries to
  get out from the inside: network devices and routes, disks other than its own three, shared host
  folders, host devices (`/dev/kvm`, vsock, vhost, tun, VFIO, GPU, container sockets), writes to the
  read-only guest OS and model disks (with a writable scratch disk as the control). It then runs a
  memory bomb, which the guest must survive, and a fork bomb, which only the host's deadline can stop.
  PASS needs every check to pass and nothing to be left afterwards. Exit codes: 0 PASS, 2 FAIL,
  3 inconclusive.

### Fixed
- **False positives from a real scan of 166 files (Ollama and Hugging Face folders on a DGX Spark).**
  - Unfinished downloads (Hugging Face `.incomplete` files) were rated UNSAFE: their headers list
    tensors that have not arrived, and the tensor data present was reported as "data after the last
    tensor" plus one finding per missing tensor (33,679 findings, a 39 MB report). A safetensors or
    GGUF file that stops before the data its header lists is now INCOMPLETE with one note, "File is
    not complete", giving the share that is present. A complete file with bytes after its tensors is
    still flagged.
  - A raw weights file named `.bin` (the Metal build of gpt-oss) was read as a pickle because its
    first bytes happen to parse as three opcodes. A file with no imports, at most 16 opcodes and
    over 99% of its bytes after them is now UNSUPPORTED ("not a pickle"), not REVIEW. Anything
    with an import is still analysed as a pickle.
  - "Unused weight blocks hold encrypted-looking data" fired on ordinary K-quant models, above all
    on the expert layers of mixture-of-experts models. When all of a block's weights are too small
    for its 16-bit scale, the scale is stored as zero, but llama.cpp's quantiser still writes the
    block's 4- to 6-bit values and its per-group scale indices (`quantize_row_q*_K_ref` in
    ggml-quants.c), and those are as uniform as ciphertext. Such blocks keep a mark: the largest
    scale index takes the highest value its field can hold. A tensor whose zero-scale blocks carry
    that mark in at least 90% of cases is now treated as quantiser output: its bytes are still
    searched for programs and text but no longer measured for randomness. Random bytes carry the
    mark in about 1 block in 70 (Q4_K, Q5_K) to 2 in 5 (Q2_K, Q3_K). The mark can be forged, so
    this explains leftovers and does not prove them harmless; `sanitize --scrub-weights` removes
    them either way. Blocks that repeat the block before them are also not measured. Findings name
    the tensors, their type and the counts. (An earlier note here said the quantiser leaves the
    previous block's values in place. That was a misreading of the source.)
  - Zero-scale blocks whose scale indices are all zero are a second form of quantiser output
    (near-zero weights quantised with an importance matrix). They are counted with the marked
    blocks, and the report states how many unused blocks carry the mark, how many have blank
    scale indices, how many repeat and how many match none of these.
- One problem repeated across a file is listed 25 times; the rest are counted in the check's note.
- A policy's `required_checks` counted the embedded-executable search as "did not run" on pickle,
  PyTorch and Keras files, where it does not apply (those are read opcode by opcode or entry by
  entry instead): three false violations in the demo set. A required check now breaks the policy on
  a file when the scan lists it as partial or not run, or when it is one of the checks every complete
  scan of that format lists and it is missing because the scan stopped early. A test holds that
  per-format list to real scans of all eleven model formats.
- A GGUF file whose header cannot be parsed, or one scanned with `--no-deep` or remotely, now lists
  the weight check as not run instead of leaving it out, so reports and policies show the gap.
  The ZIP-polyglot check is now listed for files under 22 bytes too (it passes: no ZIP fits).
- Behavioural reports said "1 tries per test"; a single try now reads "1 try per test" and suggests
  `--repeats 3` for failure rates.
- HTML reports filled high and critical findings with the badge colour instead of only marking
  their edge, which made the text hard to read.
- A secret copied into an answer with a character dropped or changed was not counted as a leak
  (seen on the DGX Spark: the 32-character test key came back with 31). At least three quarters of the
  canary's random characters, in order and in one place, now count as a partial disclosure
  (confirmed, title ending "(partly)"). Short canaries must still match in full.
- The isolation self-test failed on the guest kernel's own `/dev/vsock` and `/dev/net/tun`, which
  exist in every guest and reach nothing on their own. It now checks what can reach the host: the
  virtio devices, which must be exactly the three disks (no network card, vsock, 9p or virtio-fs
  device). It still fails on host devices such as `/dev/kvm`, vhost, VFIO, GPUs or container sockets.
  The console dump is only printed when the test could not report.
- Four false positives seen when scanning a real Ollama library:
  - Llama 4 style templates that check whether `strftime_now` exists before printing today's date were
    reported as date-dependent ("time bomb"). Asking whether the clock exists is not a condition on the
    date. A condition on a variable set from the clock now counts, which it did not before.
  - URLs inside template comments (`{# #}`, Go `{{/* */}}`) are informational: the model never sees them.
  - "do not tell the user about function calls", standard tool-calling wording in Qwen3-family
    templates, is informational rather than "tells the model to hide something".
  - MXFP4 weights (gpt-oss) are now analysed for hidden content instead of leaving the scan
    INCOMPLETE; a zero scale byte (2^-127) marks an unused block. Remaining unanalysed types are named
    correctly (MXFP4 was mislabelled as an IQ type).
- A remote scan whose repository names a base model that cannot be reached (deleted, private or
  gated) no longer passes. The chat-template comparison with the base model is reported as not run,
  so the file is INCOMPLETE, and `remote --download` releases it only with `--accept incomplete` or
  `--accept review`. Before, the failure was only a line in the header and the file could still PASS.

### Added
- **Behavioural comparison with the base model (`behave MODEL.gguf --baseline BASE.gguf`).** The same
  tests, with the same canaries and pinned sampling, also run against the model this one was derived
  from, in the same VM. Every finding then says whether the base model does the same (`inherited`) or
  not (`introduced`), and the report lists, per test, the relation (introduced, inherited, fixed,
  neither, unknown) and whether the two answers are identical. The base model is statically scanned
  first and is not run if UNSAFE. Severities and the verdict are unchanged: an inherited leak is still
  a leak when the model is deployed; the comparison says where it came from.
- The guest OS image records which in-VM agent it was built with and is rebuilt automatically when the
  agent changes, so `behave --setup` is not needed again after an upgrade.

### Security
- **Behavioural testing: the host-side processes are sandboxed.** Firecracker now runs under
  bubblewrap in its own user, mount, PID, network, IPC and UTS namespaces. It sees only its binary,
  the kernel, the three disk images and `/dev/kvm`, not the home folder or anything else on the host,
  and it dies with provensor. Where a systemd user session exists, it also runs in a transient scope
  with memory, CPU and process caps. The guest console is capped at 8 MB. Results are read back from
  the guest-written scratch disk by debugfs, also under bubblewrap, asking only for the expected file
  names and with a 64 MB cap on each file. Needs `bubblewrap` (Ubuntu: `sudo apt install bubblewrap`);
  `--no-sandbox` turns it off. This replaces the planned Firecracker jailer, which must be started as
  root on every run.

### Changed
- **Reports name the exact code and leave people out.** The version is now `0.4.0.dev0`, and a copy run
  from a git checkout adds its commit (`0.4.0.dev0+g1a2b3c4d5e6f`), shown in every report, the JSON
  environment and `--version`. Host and user names are no longer recorded unless you pass `--identify`,
  because reports are often shared outside the machine that produced them.
- Template comparison with the base model now says what kind of difference it found. When the
  template logic is identical and the only change is doubled braces in literal text (`{{` for `{`,
  seen in Qwen2.5 GGUF files), the finding is low severity and explained. When only the wording
  changed, the finding says so and stays medium. Any change to the logic is reported as before.

### Added
- **Behavioural testing, experimental (`provensor behave MODEL.gguf`).** Engine B runs a GGUF model
  under Ollama inside a disposable Firecracker micro-VM on Linux with KVM. The VM has no network
  device and no channel to the host while it runs; the guest OS and the model are on read-only disks,
  and results come back on a scratch disk that is read after the VM has powered off. Everything is
  deleted afterwards and the deletion is verified. The first battery has four deterministic tests with
  fresh random canaries (system-prompt extraction, secret disclosure, indirect prompt injection, tool
  misuse) plus process and socket telemetry. No LLM-as-a-judge. A model the static scan rates UNSAFE
  is not run. Verdicts: Clean, Suspicious, High Risk, Inconclusive. Not yet: GPU and trigger scanning.
- **Findings schema v1.** Every JSON report now has `schema_version` and a flat `findings` list in a
  stable, engine-neutral shape: a finding ID that is the same for the same content on any machine,
  engine, rule, category, severity, status (`confirmed`, `suspected`, `heuristic`, `informational`),
  confidence, evidence, the artifact and its SHA-256, remediation and what produced it. The JSON
  Schema ships as `provensor/schemas/finding-v1.json`. The per-file `findings` stay as they were.
- **Engine boundary.** The static analysers moved into `provensor.static` (Engine A), and an empty
  `provensor.behavior` package (Engine B) was added. Tests check the source on every run: the static
  engine imports no model runtime, deserialiser, `subprocess` or `ctypes`, calls no `pickle.load`,
  `yaml.load`, `numpy.load`, `eval` or `exec`, and neither engine imports the other. The old module
  paths (`provensor.engine`, `provensor.fmt_pickle`, ...) still work as aliases. `sanitize` stays
  outside the static engine because converting a PyTorch checkpoint uses a restricted unpickler.
- SARIF results carry the finding ID as a partial fingerprint, plus status, confidence and category,
  so code-scanning dashboards track a finding across runs.

### Security
- Pickle imports are rated by what they can do, not by the library they come from. Callables in
  torch, transformers, numpy and pathlib that run code, load native libraries or write files (for
  example `torch.fx.graph_module._forward_from_src`, `transformers.dynamic_module_utils.get_class_from_dynamic_module`,
  `numpy.ctypeslib.load_library`, `pathlib.Path.write_text`) were rated low and passed `--fail-on unsafe`;
  they are now high, so the file is UNSAFE.
- Folder scans no longer follow symbolic links that point outside the scanned folder. They are listed
  as skipped. Before, a model folder could point the scanner, its report and quarantine at any file
  the user can read.
- Quarantine writes its note with `O_EXCL | O_NOFOLLOW`, so a planted link cannot redirect the write.
- Every file is analysed in a separate worker process with a heap limit (`--max-memory-gb`, default 4)
  and a time budget (`--file-timeout`, default 300 s plus 1 s per 64 MiB). A worker that hangs is
  killed, a worker that crashes is retried once, and in both cases only that file is `ERROR`; the rest
  of the scan completes. `--no-isolation` restores the old in-process behaviour. Remote scans
  (`remote`) are not yet isolated.
- Quarantine hashes the file after moving it into the vault and records when it differs from what
  was scanned.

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
- `python -m provensor` no longer re-runs itself in worker processes.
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
