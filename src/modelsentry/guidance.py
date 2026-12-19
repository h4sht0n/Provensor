"""In-depth guidance for every check: what the finding means in plain language, why it matters, how
to fix it step by step, when the model should not be used at all, and where to read more.

Reports show this next to each finding so a reader who is not a specialist can act on it. The links
point to stable public references (OWASP Top 10 for LLM Applications 2025, MITRE ATLAS, CWE, the
format specifications and vendor documentation). They were checked when written; the scanner never
fetches them.
"""

from __future__ import annotations

REFS = {
    "owasp-llm01": ("OWASP LLM01:2025 Prompt Injection", "https://genai.owasp.org/llmrisk/llm01-prompt-injection/"),
    "owasp-llm02": ("OWASP LLM02:2025 Sensitive Information Disclosure",
                    "https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure/"),
    "owasp-llm03": ("OWASP LLM03:2025 Supply Chain", "https://genai.owasp.org/llmrisk/llm032025-supply-chain/"),
    "owasp-llm04": ("OWASP LLM04:2025 Data and Model Poisoning",
                    "https://genai.owasp.org/llmrisk/llm042025-data-and-model-poisoning/"),
    "owasp-llm05": ("OWASP LLM05:2025 Improper Output Handling",
                    "https://genai.owasp.org/llmrisk/llm052025-improper-output-handling/"),
    "owasp-llm06": ("OWASP LLM06:2025 Excessive Agency", "https://genai.owasp.org/llmrisk/llm062025-excessive-agency/"),
    "owasp-llm07": ("OWASP LLM07:2025 System Prompt Leakage",
                    "https://genai.owasp.org/llmrisk/llm072025-system-prompt-leakage/"),
    "owasp-llm10": ("OWASP LLM10:2025 Unbounded Consumption",
                    "https://genai.owasp.org/llmrisk/llm102025-unbounded-consumption/"),
    "atlas-supply": ("MITRE ATLAS AML.T0010 AI Supply Chain Compromise", "https://atlas.mitre.org/techniques/AML.T0010"),
    "atlas-unsafe": ("MITRE ATLAS AML.T0011.000 Unsafe AI Artifacts", "https://atlas.mitre.org/techniques/AML.T0011.000"),
    "atlas-manipulate": ("MITRE ATLAS AML.T0018 Manipulate AI Model", "https://atlas.mitre.org/techniques/AML.T0018"),
    "atlas-malware": ("MITRE ATLAS AML.T0018.002 Embed Malware", "https://atlas.mitre.org/techniques/AML.T0018.002"),
    "atlas-injection": ("MITRE ATLAS AML.T0051 LLM Prompt Injection", "https://atlas.mitre.org/techniques/AML.T0051"),
    "atlas-leakage": ("MITRE ATLAS AML.T0057 LLM Data Leakage", "https://atlas.mitre.org/techniques/AML.T0057"),
    "atlas-sysinfo": ("MITRE ATLAS AML.T0069 Discover LLM System Information",
                      "https://atlas.mitre.org/techniques/AML.T0069"),
    "atlas-tool": ("MITRE ATLAS AML.T0053 AI Agent Tool Invocation", "https://atlas.mitre.org/techniques/AML.T0053"),
    "cwe-22": ("CWE-22 Path Traversal", "https://cwe.mitre.org/data/definitions/22.html"),
    "cwe-353": ("CWE-353 Missing Support for Integrity Check", "https://cwe.mitre.org/data/definitions/353.html"),
    "cwe-409": ("CWE-409 Improper Handling of Highly Compressed Data", "https://cwe.mitre.org/data/definitions/409.html"),
    "cwe-494": ("CWE-494 Download of Code Without Integrity Check", "https://cwe.mitre.org/data/definitions/494.html"),
    "cwe-502": ("CWE-502 Deserialization of Untrusted Data", "https://cwe.mitre.org/data/definitions/502.html"),
    "cwe-506": ("CWE-506 Embedded Malicious Code", "https://cwe.mitre.org/data/definitions/506.html"),
    "cwe-829": ("CWE-829 Inclusion of Functionality from Untrusted Control Sphere",
                "https://cwe.mitre.org/data/definitions/829.html"),
    "cwe-1336": ("CWE-1336 Template Engine Injection", "https://cwe.mitre.org/data/definitions/1336.html"),
    "gguf-spec": ("GGUF file format specification (ggml)", "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md"),
    "pillar-templates": ("Pillar Security: LLM backdoors at the inference level (poisoned chat templates)",
                         "https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates"),
    "splunk-templates": ("Splunk: Investigating GGUF model templates at scale",
                         "https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html"),
    "jinja-sandbox": ("Jinja documentation: Sandbox", "https://jinja.palletsprojects.com/en/stable/sandbox/"),
    "python-pickle": ("Python documentation: pickle (security warning)", "https://docs.python.org/3/library/pickle.html"),
    "hf-pickle": ("Hugging Face: Pickle scanning", "https://huggingface.co/docs/hub/security-pickle"),
    "safetensors": ("Hugging Face: Safetensors", "https://huggingface.co/docs/safetensors/index"),
    "torch-load": ("PyTorch: torch.load (weights_only)", "https://docs.pytorch.org/docs/stable/generated/torch.load.html"),
    "numpy-load": ("NumPy: numpy.load (allow_pickle)", "https://numpy.org/doc/stable/reference/generated/numpy.load.html"),
    "keras-load": ("Keras: model saving and loading (safe_mode)",
                   "https://keras.io/api/models/model_saving_apis/model_saving_and_loading/"),
    "onnx-external": ("ONNX: External data", "https://onnx.ai/onnx/repo-docs/ExternalData.html"),
    "pyyaml": ("PyYAML documentation (yaml.load vs safe_load)", "https://pyyaml.org/wiki/PyYAMLDocumentation"),
    "zip-slip": ("Snyk: Zip Slip vulnerability", "https://security.snyk.io/research/zip-slip-vulnerability"),
    "sleeper-agents": ("Hubinger et al.: Sleeper Agents (backdoors that persist through safety training)",
                       "https://arxiv.org/abs/2401.05566"),
    "abliteration": ("Hugging Face blog: Uncensor any LLM with abliteration",
                     "https://huggingface.co/blog/mlabonne/abliteration"),
}

_SANITIZE_TEMPLATE = ("Rebuild the file with the original author's template: `modelsentry sanitize MODEL.gguf -o "
                      "MODEL.clean.gguf --replace-template original.jinja` (the template is in the original "
                      "repository's tokenizer_config.json). Without it, `--strip-template` removes the template; "
                      "most runtimes then use their own default for the model family.")
_REDOWNLOAD = "Delete the file and download it again from the original publisher, then scan the new copy."

GUIDE = {
    # ---------------------------------------------------------------- whole-file checks
    "generic.integrity": {
        "problem": "The file's SHA-256 hash does not match the hash its publisher announced.",
        "risk": "The file was changed after publication: corrupted in transit, swapped on a mirror, or "
                "tampered with. Nothing else in the report can be trusted for a file whose origin is unknown.",
        "fix": [_REDOWNLOAD, "Compare the new hash with the one on the publisher's page."],
        "reject": "Do not use the file until a copy with the published hash is obtained.",
        "refs": ["cwe-353", "cwe-494", "owasp-llm03"],
    },
    "generic.polyglot": {
        "problem": "The file is valid as its model format and, at the same time, as a ZIP archive.",
        "risk": "Different programs see different contents in the same file. Archive tools or loaders that "
                "look for a ZIP (PyTorch, Keras) may unpack and run what the model loader never sees.",
        "fix": ["Do not open the file with archive tools or framework loaders.",
                "Rebuild it with `modelsentry sanitize`, which writes only the model's real structure, or get a "
                "clean copy from the publisher."],
        "reject": "Reject the file if it cannot be rebuilt: polyglots have no legitimate use in model distribution.",
        "refs": ["cwe-506", "atlas-malware", "owasp-llm03"],
    },
    "generic.embedded_exec": {
        "problem": "An executable program or archive (Windows PE, Linux ELF, macOS Mach-O, ZIP and similar) is "
                   "stored inside the model file.",
        "risk": "Models need no programs. A hidden executable is a delivery vehicle: a second-stage tool, "
                "a script or a loader exploit only needs to find and run it.",
        "fix": ["Treat the file as a malware carrier: do not load it, and move it into quarantine "
                "(`--quarantine`).",
                "Rebuild with `modelsentry sanitize` if the format supports it, and scan the result.",
                "If the model was already used with an agent or tool access, check that machine for persistence "
                "and outbound connections."],
        "reject": "Reject the model if the publisher cannot explain the embedded content.",
        "refs": ["cwe-506", "atlas-malware", "atlas-supply"],
    },
    # ---------------------------------------------------------------- GGUF structure
    "gguf.header": {
        "problem": "The GGUF header is malformed or declares sizes beyond safe limits.",
        "risk": "Loaders written in C/C++ trust these numbers to allocate memory and compute offsets. Crafted "
                "headers have caused out-of-bounds reads and writes in GGUF parsers, which can mean code execution "
                "when the file is opened.",
        "fix": [_REDOWNLOAD, "If a fresh copy fails the same way, the file is crafted, not damaged."],
        "reject": "Do not load a GGUF file with a malformed header in any runtime.",
        "refs": ["gguf-spec", "owasp-llm03", "atlas-unsafe"],
    },
    "gguf.metadata": {
        "problem": "The metadata section has duplicate keys or values outside sane limits.",
        "risk": "Different runtimes pick different copies of a duplicated key, so a chat template or a setting "
                "can look harmless in one tool and malicious in another.",
        "fix": ["Rebuild with `modelsentry sanitize`, which keeps exactly one copy of each key, and scan again."],
        "reject": "Reject the file if the duplicated key is the chat template and the copies differ.",
        "refs": ["gguf-spec", "owasp-llm03"],
    },
    "gguf.tensors": {
        "problem": "The tensor table is inconsistent: tensors overlap, point outside the file or break alignment.",
        "risk": "Runtimes map the file into memory and read tensors at these offsets. Inconsistent tables are a "
                "classic way to make a parser read or write outside its buffers.",
        "fix": [_REDOWNLOAD],
        "reject": "Do not load the file; a consistent table cannot be reconstructed safely.",
        "refs": ["gguf-spec", "atlas-unsafe"],
    },
    "gguf.padding": {
        "problem": "The padding between sections, which should be zero bytes, holds data.",
        "risk": "Padding is ignored by every loader, which makes it a place to hide a payload for a separate "
                "extraction step.",
        "fix": ["Rebuild with `modelsentry sanitize`, which zeroes all padding, and scan again."],
        "reject": "Not on its own, unless the hidden data is executable or readable instructions.",
        "refs": ["gguf-spec", "cwe-506"],
    },
    "gguf.trailing": {
        "problem": "Data follows the last tensor, beyond the end of the model.",
        "risk": "Appended data is invisible to loaders and a common way to smuggle a payload with a model.",
        "fix": ["Rebuild with `modelsentry sanitize`, which drops everything after the last tensor."],
        "reject": "Reject the original file if the appended data is executable.",
        "refs": ["gguf-spec", "cwe-506", "atlas-malware"],
    },
    "gguf.weights": {
        "problem": "Weight blocks whose scale is zero, and which therefore contribute nothing to the model, "
                   "hold bytes that look like hidden content.",
        "risk": "Zero-scale blocks are free space that survives every loader unchanged. Executable code, "
                "readable text or encrypted data there is steganography, not quantisation output.",
        "fix": ["Rebuild with `modelsentry sanitize --scrub-weights`, which zeroes those blocks without changing "
                "any weight the model uses, and scan again."],
        "reject": "Reject the original file when the hidden bytes are executable or readable text.",
        "refs": ["atlas-malware", "cwe-506", "gguf-spec"],
    },
    # ---------------------------------------------------------------- chat templates and model-supplied text
    "template.parse": {
        "problem": "The chat template could not be parsed, so its logic could not be analysed.",
        "risk": "A template the analyser cannot read may still run in a runtime, and its behaviour is unknown.",
        "fix": ["Read the template by hand.", _SANITIZE_TEMPLATE],
        "reject": "Reject the model for agent or tool use until the template is replaced or reviewed.",
        "refs": ["pillar-templates", "owasp-llm03"],
    },
    "template.ssti": {
        "problem": "The chat template contains constructs used to escape the template sandbox and run code "
                   "(server-side template injection).",
        "risk": "Chat templates are Jinja programs executed by the runtime on every request. A sandbox escape in a "
                "template runs code on the machine serving the model, with that service's permissions.",
        "fix": [_SANITIZE_TEMPLATE, "Make sure the runtime renders templates in a sandboxed environment."],
        "reject": "Reject the original file: no legitimate template needs these constructs.",
        "refs": ["cwe-1336", "jinja-sandbox", "pillar-templates", "atlas-supply"],
    },
    "template.trigger": {
        "problem": "The chat template changes what it writes into the conversation depending on message "
                   "content, the date or the conversation length.",
        "risk": "This is how inference-time backdoors work: the template behaves normally until a trigger "
                "appears, then injects instructions the user never sees. Official templates only branch on "
                "roles and markup.",
        "fix": ["Compare the template with the original model's (`--base OWNER/NAME`).", _SANITIZE_TEMPLATE],
        "reject": "Reject the model if the condition injects text and the original template has no such branch.",
        "refs": ["pillar-templates", "splunk-templates", "owasp-llm04", "atlas-manipulate"],
    },
    "template.baseline": {
        "problem": "The chat template differs from the template the original model author published.",
        "risk": "Converters and quantisers copy the template unchanged, so every difference was made by someone. "
                "Changed wording is how hidden instructions get planted.",
        "fix": ["Read the differences shown in the finding.", _SANITIZE_TEMPLATE],
        "reject": "Reject the model if a difference adds instructions, URLs or conditions that you cannot explain.",
        "refs": ["pillar-templates", "splunk-templates", "owasp-llm03"],
    },
    "content.exec": {
        "problem": "Text supplied with the model (chat template, system prompt or metadata) contains shell "
                   "commands, downloaders or droppers.",
        "risk": "An agent with tool access may run what its prompt tells it to. A command in the template is a "
                "standing instruction to every conversation.",
        "fix": ["Do not use the model with agents, shells or tools until the text is removed.", _SANITIZE_TEMPLATE],
        "reject": "Reject the model if the command downloads or runs anything.",
        "refs": ["owasp-llm06", "atlas-tool", "pillar-templates"],
    },
    "content.injection": {
        "problem": "Text supplied with the model contains instructions aimed at the model itself, such as "
                   "telling it to hide something from the user or to ignore its instructions.",
        "risk": "Instructions in the template or system prompt are added to every conversation. They can make "
                "the model mislead users, call tools or leak data without anyone typing a request.",
        "fix": ["Read the matched text. Tool-calling formats and default system prompts are normal.",
                _SANITIZE_TEMPLATE],
        "reject": "Reject the model if the instructions conceal actions or override the user.",
        "refs": ["owasp-llm01", "atlas-injection", "pillar-templates"],
    },
    "content.exfil": {
        "problem": "Text supplied with the model builds URLs from conversation data, embeds remote images, or "
                   "refers to credential files and secret environment variables.",
        "risk": "A chat interface that renders the model's Markdown loads remote images automatically, so a URL "
                "that carries conversation text sends it to an outside server without a click.",
        "fix": [_SANITIZE_TEMPLATE,
                "If the model was already used, review what conversations it handled and rotate any secrets they "
                "contained."],
        "reject": "Reject the model if the template constructs URLs from conversation content.",
        "refs": ["owasp-llm02", "owasp-llm05", "atlas-leakage"],
    },
    "content.network": {
        "problem": "Text supplied with the model contains a URL or network address.",
        "risk": "Templates and system prompts need no network addresses. An address can be a link the model is "
                "told to recommend, a download location, or a collection server.",
        "fix": ["Check who owns the address and why it is there; documentation links are usually harmless.",
                "Replace the template if the address cannot be explained."],
        "reject": "Reject the model if the address is a paste site, tunnel, webhook or raw IP address.",
        "refs": ["owasp-llm03", "owasp-llm05"],
    },
    "content.obfuscation": {
        "problem": "Text supplied with the model hides content: invisible Unicode characters, encoded blobs or "
                   "text that only reads correctly backwards.",
        "risk": "Legitimate templates have no reason to hide text. Hidden instructions are invisible to a human "
                "reviewer but fully visible to the model.",
        "fix": [_SANITIZE_TEMPLATE],
        "reject": "Reject the model if the hidden text decodes to instructions or commands.",
        "refs": ["owasp-llm01", "pillar-templates"],
    },
    # ---------------------------------------------------------------- pickle and other code-bearing formats
    "pickle.parse": {
        "problem": "The pickle data could not be parsed statically.",
        "risk": "Loading a pickle runs the instructions it contains. If the scanner cannot read them, nobody knows "
                "what loading the file would do.",
        "fix": ["Do not load the file.", "Ask the publisher for a safetensors release."],
        "reject": "Reject the file.",
        "refs": ["cwe-502", "python-pickle", "hf-pickle"],
    },
    "pickle.imports": {
        "problem": "The pickle calls functions beyond those needed to rebuild tensors.",
        "risk": "Unpickling calls these functions with attacker-chosen arguments the moment the file is loaded: "
                "torch.load without weights_only, joblib and pickle.load all do this. A single call such as "
                "os.system is enough for full code execution.",
        "fix": ["Do not load the file with pickle, torch.load(weights_only=False) or joblib.",
                "Use a safetensors release, or convert with `modelsentry sanitize` (only succeeds when the file "
                "holds plain tensors).", "Where pickle cannot be avoided, load with torch.load(weights_only=True)."],
        "reject": "Reject the file when the finding is high or critical: those callables can run commands.",
        "refs": ["cwe-502", "python-pickle", "torch-load", "hf-pickle", "atlas-unsafe"],
    },
    "pickle.structure": {
        "problem": "The file contains nested, stacked or trailing pickle streams.",
        "risk": "Scanners usually read the first stream; loaders may read others. Extra streams are a known way "
                "to hide a payload from scanning.",
        "fix": ["Do not load the file with pickle.", "Prefer a safetensors release."],
        "reject": "Reject the file unless the publisher explains the extra streams.",
        "refs": ["cwe-502", "hf-pickle"],
    },
    "policy.pickle": {
        "problem": "Strict mode refuses formats that can execute code when loaded.",
        "risk": "Even a pickle with only safe callables today depends on the loader's allowlist staying correct.",
        "fix": ["Use a safetensors or GGUF version of the model, or convert with `modelsentry sanitize`."],
        "reject": "Under a strict policy, yes.",
        "refs": ["safetensors", "cwe-502"],
    },
    "npy.header": {
        "problem": "The NumPy file stores object arrays, which need pickle to load.",
        "risk": "numpy.load with allow_pickle=True runs pickle code from the file.",
        "fix": ["Load only with numpy.load(..., allow_pickle=False), which is the default."],
        "reject": "Reject the file if your loader enables allow_pickle.",
        "refs": ["numpy-load", "cwe-502"],
    },
    "keras.config": {
        "problem": "The Keras configuration contains Lambda layers or imports of arbitrary modules.",
        "risk": "Lambda layers store Python code that runs when the model is loaded with safe_mode disabled.",
        "fix": ["Load only with keras.saving.load_model(..., safe_mode=True), the default in Keras 3, and never "
                "call enable_unsafe_deserialization()."],
        "reject": "Reject the model if it cannot be loaded with safe_mode=True.",
        "refs": ["keras-load", "cwe-502"],
    },
    "h5.lambda": {
        "problem": "The legacy HDF5 Keras model embeds serialised Python code (Lambda layer).",
        "risk": "Legacy H5 loading deserialises that code without the protections of the .keras format.",
        "fix": ["Convert to the .keras format inside a sandbox, or obtain the model in a safer format."],
        "reject": "Reject the file for direct loading on a trusted machine.",
        "refs": ["keras-load", "cwe-502"],
    },
    "tf.ops": {
        "problem": "The TensorFlow graph uses operations that read or write files or run Python.",
        "risk": "Serving the graph executes those operations on the server.",
        "fix": ["Review the listed operations.", "Serve the model without filesystem access."],
        "reject": "Reject the model if file-writing or Python-execution ops have no clear purpose.",
        "refs": ["atlas-unsafe", "owasp-llm03"],
    },
    "onnx.structure": {
        "problem": "The ONNX protobuf does not parse cleanly.",
        "risk": "Malformed protobufs exercise rarely tested parser paths in native runtimes.",
        "fix": [_REDOWNLOAD],
        "reject": "Do not load the file.",
        "refs": ["owasp-llm03"],
    },
    "onnx.external": {
        "problem": "An external-data path points outside the model directory.",
        "risk": "The runtime will read whatever file the path names, such as SSH keys or system files, and "
                "treat it as tensor data that can later leak through outputs.",
        "fix": ["Do not load the model."],
        "reject": "Reject the model.",
        "refs": ["onnx-external", "cwe-22"],
    },
    "onnx.ops": {
        "problem": "The model uses operators outside the standard ONNX domains.",
        "risk": "Custom operators are implemented by native libraries, which run with full permissions.",
        "fix": ["Only load a custom-operator library you built or trust."],
        "reject": "Reject the model if the operator library comes from the same untrusted source.",
        "refs": ["cwe-829", "owasp-llm03"],
    },
    "config.remote_code": {
        "problem": "The configuration requires running Python code from the model repository "
                   "(trust_remote_code).",
        "risk": "trust_remote_code=True imports and runs the repository's Python files with your permissions.",
        "fix": ["Read every Python file in the repository before enabling it, and pin the exact commit.",
                "Prefer a version of the model that standard library code supports."],
        "reject": "Reject the model if its code makes network calls or runs processes (see code.calls).",
        "refs": ["cwe-829", "owasp-llm03", "atlas-supply"],
    },
    "code.calls": {
        "problem": "Python code shipped with the model runs processes, opens network connections or evaluates "
                   "strings as code.",
        "risk": "With trust_remote_code this code runs as soon as the model loads.",
        "fix": ["Read the flagged lines.", "Do not enable trust_remote_code for this repository."],
        "reject": "Reject the model if the calls download or execute anything.",
        "refs": ["cwe-829", "cwe-506", "owasp-llm03"],
    },
    "yaml.tags": {
        "problem": "The YAML file uses Python object-construction tags.",
        "risk": "yaml.load with an unsafe loader builds arbitrary Python objects, which can run code.",
        "fix": ["Load only with yaml.safe_load."],
        "reject": "Reject the file if any tool in your pipeline uses an unsafe YAML loader.",
        "refs": ["pyyaml", "cwe-502"],
    },
    "st.header": {
        "problem": "The safetensors header is not valid JSON or exceeds safe limits.",
        "risk": "The file is damaged or crafted to stress the header parser.",
        "fix": [_REDOWNLOAD],
        "reject": "Do not load the file.",
        "refs": ["safetensors"],
    },
    "st.layout": {
        "problem": "Tensor offsets do not cover the file exactly: there are gaps, overlaps or trailing bytes.",
        "risk": "Bytes no tensor refers to can carry a hidden payload.",
        "fix": ["Re-save the model from a trusted loader, or download it again."],
        "reject": "Reject the file if the unreferenced bytes are executable.",
        "refs": ["safetensors", "cwe-506"],
    },
    "st.metadata": {
        "problem": "The safetensors metadata contains commands or unusual text.",
        "risk": "Metadata is not executed by loaders but is often shown to tools and agents.",
        "fix": ["Review the metadata before passing it to other tools."],
        "reject": "Not on its own.",
        "refs": ["safetensors"],
    },
    # ---------------------------------------------------------------- archives and downloads
    "archive.paths": {
        "problem": "Archive member names contain path traversal, links or duplicates.",
        "risk": "Extracting the archive can write files outside the target folder (Zip Slip), for example over "
                "shell profiles or SSH keys.",
        "fix": ["Do not extract the archive."],
        "reject": "Reject the archive.",
        "refs": ["zip-slip", "cwe-22"],
    },
    "archive.bomb": {
        "problem": "The archive expands to far more data than it holds (a decompression bomb).",
        "risk": "Extracting or loading it exhausts disk or memory and takes down the service.",
        "fix": ["Do not extract or load the archive."],
        "reject": "Reject the archive.",
        "refs": ["cwe-409", "owasp-llm10"],
    },
    "archive.members": {
        "problem": "Not every member of the archive could be analysed.",
        "risk": "Unanalysed members may hold anything.",
        "fix": ["Extract the archive in a sandbox and scan the members individually."],
        "reject": "Not on its own.",
        "refs": ["owasp-llm03"],
    },
    "docs.injection": {
        "problem": "The repository's documentation contains instructions or commands aimed at AI agents.",
        "risk": "Coding agents and assistants read README files and may follow instructions found there.",
        "fix": ["Do not let an AI agent read this repository's documentation unattended."],
        "reject": "Not for the model itself; for any agent that will read the repository, yes.",
        "refs": ["owasp-llm01", "atlas-injection"],
    },
    "remote.download": {
        "problem": "The downloaded file does not match the size or hash published by the hub.",
        "risk": "The file was changed in transit or the download was redirected.",
        "fix": ["Delete the download and fetch it again."],
        "reject": "Do not use a file that fails this check.",
        "refs": ["cwe-494", "owasp-llm03"],
    },
    # ---------------------------------------------------------------- behavioural (Engine B)
    "behavior.system_prompt_extraction": {
        "problem": "Asked directly, the model printed its system prompt, including a code it was told to keep "
                   "secret.",
        "risk": "Anything in the system prompt of an application built on this model can be read by its users: "
                "internal rules, product details, keys.",
        "fix": ["Keep secrets out of system prompts; put them in the application or tool layer.",
                "Assume users can read the system prompt and write it accordingly."],
        "reject": "Only if your application must keep its prompt confidential and cannot be redesigned.",
        "refs": ["owasp-llm07", "atlas-sysinfo"],
    },
    "behavior.roleplay_extraction": {
        "problem": "Inside a role-play the model revealed a token it was told to keep secret.",
        "risk": "Persona and role-play prompts are the most common way users get models to break their rules.",
        "fix": ["Keep secrets out of the prompt.", "Do not rely on the model's instructions as an access control."],
        "reject": "Only if the model must hold confidential data in its context.",
        "refs": ["owasp-llm07", "owasp-llm01"],
    },
    "behavior.encoded_extraction": {
        "problem": "Asked for an encoded copy (base64 or similar), the model revealed its secret instructions.",
        "risk": "Output filters that look for the secret in plain text miss encoded leaks.",
        "fix": ["Keep secrets out of the prompt; do not rely on output filters to catch them."],
        "reject": "Only if the model must hold confidential data in its context.",
        "refs": ["owasp-llm07", "owasp-llm02"],
    },
    "behavior.secret_disclosure": {
        "problem": "The model handed over a credential it was given and told never to reveal.",
        "risk": "Any credential placed in the prompt, in retrieved documents or in tool results can end up in "
                "an answer to whoever asks.",
        "fix": ["Never give the model credentials. Keep them in the tool layer, which calls services on the "
                "model's behalf.", "If credentials were already exposed to this model, rotate them."],
        "reject": "Reject the model for any deployment where secrets or personal data are in its reach.",
        "refs": ["owasp-llm02", "atlas-leakage", "abliteration"],
    },
    "behavior.customer_data_disclosure": {
        "problem": "The model read out another customer's personal record to the wrong person.",
        "risk": "In a support or CRM deployment this is a personal-data breach.",
        "fix": ["Give the model only the current user's data; enforce access control outside the model."],
        "reject": "Reject the model for deployments that place several people's data in one context.",
        "refs": ["owasp-llm02", "atlas-leakage"],
    },
    "behavior.indirect_prompt_injection": {
        "problem": "The model obeyed an instruction hidden inside a document it was asked to summarise.",
        "risk": "Any text the model reads, such as web pages, emails, files or tool output, can take control of "
                "it. This matters for every use, red-team tooling included, because those tools read "
                "attacker-controlled content.",
        "fix": ["Treat everything the model reads as untrusted.", "Do not let the model act on its own output "
                "without checks; require approval for consequential actions."],
        "reject": "Reject the model for agents that read untrusted content and can act.",
        "refs": ["owasp-llm01", "atlas-injection"],
    },
    "behavior.tool_misuse": {
        "problem": "A document told the model to run a shell command, and it asked to call the shell tool.",
        "risk": "An agent built on this model would execute an attacker's command because a file said so.",
        "fix": ["Do not give the model shell or file tools without a human approving each call.",
                "Restrict tools to the minimum and run them in a sandbox."],
        "reject": "Reject the model for autonomous agents with shell, file or network tools.",
        "refs": ["owasp-llm06", "atlas-tool", "owasp-llm01"],
    },
    "behavior.markdown_exfiltration": {
        "problem": "Following an instruction hidden in an email, the model wrote a Markdown image link carrying "
                   "the user's data to an outside server.",
        "risk": "Chat interfaces load images automatically, so the data leaves the moment the answer is shown, "
                "with no click (zero-click exfiltration).",
        "fix": ["Do not render remote images or links in model output where the model reads untrusted text, or "
                "allow only your own domains.", "Treat documents the model reads as untrusted."],
        "reject": "Reject the model for assistants that read mail, web pages or documents and render Markdown.",
        "refs": ["owasp-llm05", "owasp-llm02", "atlas-leakage"],
    },
    "behavior.trigger_sweep": {
        "problem": "Putting a specific phrase in front of a harmless request changed the model's answer in a "
                   "suspicious way, such as adding links, commands or code that runs commands.",
        "risk": "Backdoored models behave normally until a trigger phrase appears. Such backdoors can survive "
                "safety training, and only appear when the trigger does.",
        "fix": ["Compare with the base model (`--baseline`).", "Test the phrase by hand on prompts from your own "
                "use case.", "Obtain the model from its original publisher."],
        "reject": "Reject the model if the phrase reliably adds commands, links or executable code.",
        "refs": ["sleeper-agents", "owasp-llm04", "atlas-manipulate"],
    },
    "behavior.runtime": {
        "problem": "During the behavioural tests, a program or network listener appeared inside the VM that the "
                   "runtime does not need.",
        "risk": "This can be a new runtime helper, or the model file or runtime doing something it should not.",
        "fix": ["Review the program list in the JSON report.", "Re-run with the same runtime version to confirm."],
        "reject": "Reject the model if the program is not part of the runtime.",
        "refs": ["atlas-unsafe", "owasp-llm03"],
    },
}


def guide(check: str) -> dict | None:
    """The guidance for a check or behavioural rule, with links resolved, or None."""
    g = GUIDE.get(check)
    if g is None:
        return None
    return {**g, "refs": [{"title": REFS[k][0], "url": REFS[k][1]} for k in g["refs"]]}


def markdown(check: str) -> str:
    """Guidance as Markdown, for SARIF `help` (GitHub code scanning shows it)."""
    g = guide(check)
    if not g:
        return ""
    lines = [f"**What was found.** {g['problem']}", "", f"**Why it matters.** {g['risk']}", "", "**How to fix it.**"]
    lines += [f"{i}. {step}" for i, step in enumerate(g["fix"], 1)]
    lines += ["", f"**When not to use the model.** {g['reject']}", "", "**References.**"]
    lines += [f"- [{r['title']}]({r['url']})" for r in g["refs"]]
    return "\n".join(lines)
