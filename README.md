# modelsentry

Static security scanner, sanitizer and quarantine for local AI model files. It never loads,
renders or runs what it scans.

## Install

Python 3.10 or newer. Dependencies: `jinja2`, `numpy`.

```bash
pip install ./modelsentry
modelsentry demo ./demo            # optional: harmless sample files to try it on
modelsentry scan ./demo
```

## The recommended workflow

```bash
# 1. Vet a Hugging Face repository before anything touches your disk (seconds, a few MB)
modelsentry remote owner/name --file "*Q4_K_M.gguf" --base original-owner/original-model

# 2. Download through the scanner: files land in a staging area, are scanned in full,
#    and are released to ./models only if every file passes
modelsentry remote owner/name --file "*Q4_K_M.gguf" --base original-owner/original-model \
    --download ./models --strict --quarantine

# 3. Re-check what is already installed, from time to time
modelsentry installed --quarantine
```

## Commands

| Command | What it does |
| --- | --- |
| `scan PATH...` | Scan local files or folders. |
| `remote OWNER/NAME[@REV]` | Scan a Hugging Face repository over range requests, pinned to a commit. With `--download DIR`, download, scan in full and release only acceptable results. |
| `installed` | Scan models installed by Ollama, Hugging Face, LM Studio, GPT4All, Jan and llama.cpp (default folders). |
| `sanitize IN -o OUT` | Write a safe copy. The result is scanned automatically. |
| `quarantine list / restore ID / delete ID` | Manage quarantined files. |
| `checks` | List every security check. |

Every scan writes an HTML and a JSON report to `./modelsentry-reports/`, listing each check
that ran on each file, its result, findings with evidence, and what to do.

### Options that make a scan more thorough

| Option | Effect |
| --- | --- |
| `--base OWNER/NAME` or `--base-template FILE` | Every GGUF chat template must be **identical** to the original model's template. This is an exact comparison, so new wording or obfuscation cannot evade it. `remote` does this automatically with the base model the repository declares, and says that the declaration is the repository's own. |
| `--strict` | Fail closed. Pickle formats are never accepted. A GGUF template that was not compared with an original is not PASS. Documentation is checked for instructions aimed at AI agents. |
| `--sha256 HEX` | Verify a single download against a published hash. |
| `--quarantine` | Move UNSAFE files into the vault (`--quarantine-on review` to include REVIEW). |
| `--token-env VAR` | Send the Hugging Face token stored in that environment variable. No token is ever sent without it. |

## Verdicts and exit codes

| Verdict | Meaning | Exit code |
| --- | --- | --- |
| `PASS` | Every check ran and found nothing. | 0 |
| `INCOMPLETE` | Nothing found, but a check could not run completely. | 3 |
| `UNSUPPORTED` | File type not covered, so not checked. Never reported as PASS. | 3 |
| `REVIEW` | Something unusual. A person should look. | 2 |
| `UNSAFE` | A known attack pattern or a way to run code. Do not load. | 2 |
| `ERROR` | File could not be read. | 1 |

## What is checked

Files are recognised by content, not by name.

- **GGUF**: header limits, duplicate keys, tensor bounds and overlaps, hidden data in padding,
  data after the last tensor, embedded executables, content hidden in unused weight blocks
  (heuristic), and every chat template (default, named and duplicate copies).
- **Chat templates and prompts**: commands, downloaders, reverse shells, persistence, hidden
  directives, exfiltration URLs, sandbox escapes, triggers on message content, on the date and on
  conversation length, and the same again after undoing split, reversed, joined, base64 and
  invisible-character obfuscation. Optionally an exact comparison with the original template.
- **Pickle and PyTorch**: every opcode is walked and every import classified. Nested and stacked
  pickles are followed.
- **Safetensors**, **ONNX**, **Keras / HDF5 / TensorFlow**, **NumPy**, ZIP archives.
- **Repository files**: `auto_map` (remote code), Python source, unsafe YAML tags, and in strict
  mode documentation.
- **All files**: SHA-256, hash verification, ZIP polyglots.

## Sanitizing

- **GGUF**: `sanitize model.gguf -o clean.gguf [--strip-template | --replace-template good.jinja] [--scrub-weights]`
  rebuilds the file with one copy of each key, zeroed padding and nothing after the last tensor.
  Tensor bytes are copied and verified by hash. `--scrub-weights` also zeroes the unused bytes of
  blocks whose scale is zero, which does not change any weight value.
- **PyTorch zip checkpoint**: `sanitize model.pt -o model.safetensors` extracts the tensors
  without running the checkpoint's pickle. It refuses anything that is not plain tensors.

## Quarantine

A model file is data. It cannot do anything until a program loads it, so quarantine has one job:
make sure nothing loads it by accident. A quarantined file is moved to a private vault
(`~/.modelsentry/quarantine`, or `$MODELSENTRY_QUARANTINE`), renamed, scrambled at its start so
no loader recognises it, stripped of permissions, and recorded with its hash, origin and the
reasons. `restore` reverses this and verifies the hash; `delete` removes it for good.
Quarantine does not undo what a malicious model already caused when it was used.

## Limits

No scanner can promise zero false negatives. This one is built to fail closed, so that what it
cannot verify is not reported as PASS, but these gaps remain:

- Static analysis only. It cannot detect behaviour trained into the weights (a backdoored model).
- Pattern checks on templates can be evaded by new phrasing. Use `--base`, which cannot.
- The weight-block check covers the common quantisation types, not the IQ and ternary types or
  unused bits inside blocks that are in use. Its thresholds were not calibrated on real models.
- HDF5 and TensorFlow graphs are searched for markers, not parsed, so they never reach `PASS`.
- A remote scan without `--download` reads only parts of each file and ends in `INCOMPLETE` at best.
- Remote scanning was tested against a local stand-in for the hub. The listing format was checked
  against the live Hugging Face API; ranged downloads from its CDN were not run from the build
  environment.
- The PyTorch converter was tested on files written in the `torch.save` layout by this project's
  tests, not on checkpoints produced by PyTorch itself.

Because of the first point, also limit what a model can do when it runs: no shell or file tools
for a model you have not used before, and no network access for the runtime where possible.

## Tests

```bash
pip install pytest && pytest
```
