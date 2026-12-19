"""Safetensors, ONNX, Keras, HDF5, TensorFlow, JSON config, Python, YAML and plain-text checks."""

from __future__ import annotations

import ast
import json
import mmap
import os
import re
import warnings

from ..core import fmt_size, safe, stream_scan
from .fmt_pickle import DANGER_PREFIX
from .templates import TEMPLATE_CHECKS, analyze_plain, analyze_template
from .textrules import CONTENT_CHECKS, apply_text

# ---------------------------------------------------------------- safetensors

ST_DTYPES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
             "I32": 4, "U32": 4, "F32": 4, "F64": 8, "I64": 8, "U64": 8, "C64": 8}
ST_MAX_HEADER = 100 * 1024 * 1024


def _pairs_no_dups(dups: list):
    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                dups.append(k)
            d[k] = v
        return d
    return hook


def scan_safetensors(rep, f, size, path, opts) -> None:
    rep.declare("st.header", "st.layout", "st.metadata")
    f.seek(0)
    head = f.read(8)
    n = int.from_bytes(head, "little") if len(head) == 8 else -1
    if n < 2 or n > size - 8 or n > ST_MAX_HEADER:
        rep.add("st.header", "medium", "Invalid safetensors header length",
                f"The header claims {n:,} bytes in a file of {size:,} bytes.")
        rep.not_run("st.layout", "the header is invalid")
        rep.not_run("st.metadata", "the header is invalid")
        return
    raw = f.read(n)
    dups: list = []
    try:
        if not raw.startswith(b"{"):
            raise ValueError("header does not start with '{'")
        hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dups(dups))
        if not isinstance(hdr, dict):
            raise ValueError("header is not an object")
    except (ValueError, RecursionError, MemoryError) as exc:
        rep.add("st.header", "medium", "Safetensors header is not valid JSON", safe(exc, 160))
        rep.not_run("st.layout", "the header is invalid")
        rep.not_run("st.metadata", "the header is invalid")
        return
    if dups:
        rep.add("st.header", "medium", "Duplicate keys in the header",
                "Parsers disagree on which copy wins.", ", ".join(map(str, dups[:8])))
    meta = hdr.pop("__metadata__", None)
    data_len = size - 8 - n
    # A header that places tensors past the end of the file means the file stops early: an unfinished
    # or interrupted download. The bytes that are there belong to the tensors the header lists, so
    # nothing is "after the last tensor"; the file is simply not all there yet.
    declared = max((t["data_offsets"][1] for t in hdr.values()
                    if isinstance(t, dict) and isinstance(t.get("data_offsets"), list) and len(t["data_offsets"]) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in t["data_offsets"])
                    and 0 <= t["data_offsets"][0] <= t["data_offsets"][1]), default=0)
    truncated = declared > data_len
    limit = declared if truncated else data_len
    spans = []
    for name, t in hdr.items():
        try:
            b, e = t["data_offsets"]
            shape = t["shape"]
            if not (isinstance(b, int) and isinstance(e, int) and 0 <= b <= e <= limit):
                raise ValueError("offsets outside the file")
            if not all(isinstance(d, int) and d >= 0 for d in shape):
                raise ValueError("bad shape")
            width = ST_DTYPES.get(t["dtype"])
            if width is None:
                rep.add("st.layout", "low", "Unknown tensor dtype", f"dtype {safe(t['dtype'], 30)}", name)
            else:
                elems = 1
                for d in shape:
                    elems *= d
                if elems * width != e - b:
                    raise ValueError(f"{e - b:,} bytes stored, shape and dtype need {elems * width:,}")
            spans.append((b, e))
        except (KeyError, TypeError, ValueError) as exc:
            rep.add("st.layout", "medium", "Inconsistent tensor entry", safe(exc, 160), name)
    if truncated:
        part = " The name ends in .incomplete, which download tools give to files they have not finished." \
            if str(path).endswith(".incomplete") else ""
        rep.add("st.layout", "info", "File is not complete",
                f"The header lists {fmt_size(declared)} of tensor data and the file holds {fmt_size(data_len)} "
                f"({100 * data_len / declared:.1f}%). This is what an unfinished or interrupted download looks like; "
                f"loaders reject the file as it is.{part}")
        rep.partial("st.layout", f"the file is incomplete: {fmt_size(data_len)} of {fmt_size(declared)} of tensor data "
                                 "are present. Finish or repeat the download, then scan again")
        rep.info["complete"] = f"no: {100 * data_len / declared:.1f}% of the tensor data is present"
    spans.sort()
    pos = gaps = overlaps = 0
    for b, e in spans:
        if b > pos:
            gaps += b - pos
        elif b < pos and e > b:
            overlaps += 1
        pos = max(pos, e)
    if overlaps:
        rep.add("st.layout", "medium", "Overlapping tensors", f"{overlaps:,} tensor(s) share bytes.")
    if gaps:
        rep.add("st.layout", "medium", "Unreferenced bytes between tensors",
                f"{gaps:,} byte(s) inside the data section belong to no tensor.")
    if pos < data_len:
        extra = data_len - pos
        nz, sample, hits = stream_scan(f, 8 + n + pos, extra, scripts=True, sample=64)
        rep._sig_limit = 8 + n + pos
        labels = sorted({label for _, label in hits})
        rep.add("st.layout", "critical" if labels else "high" if nz else "low", "Data after the last tensor",
                f"{fmt_size(extra)} follow the tensors ({nz:,} non-zero bytes). The reference loader rejects such files."
                + (f" It contains: {', '.join(labels)}." if labels else ""), sample.decode("latin-1"))
    rep.info["tensors"] = len(hdr)
    if meta is not None:
        if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
            rep.add("st.metadata", "medium", "Metadata is not a map of strings")
        else:
            for k, v in meta.items():
                if len(v) >= 12:
                    apply_text(rep, v, f"__metadata__.{k}", "metadata")


# ---------------------------------------------------------------- ONNX (minimal protobuf reader)

class PBError(ValueError):
    pass


STD_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "ai.onnx.preview.training", "com.microsoft",
               "com.microsoft.nchwc", "com.microsoft.experimental", "org.pytorch.aten", "com.ms.internal.nhwc"}


def _varint(buf, i: int, end: int):
    r = s = 0
    while True:
        if i >= end or s > 63:
            raise PBError("bad varint")
        b = buf[i]
        i += 1
        r |= (b & 0x7F) << s
        if b < 0x80:
            return r, i
        s += 7


def _fields(buf, i: int, end: int, budget: list):
    while i < end:
        budget[0] -= 1
        if budget[0] < 0:
            raise PBError("too many fields")
        key, i = _varint(buf, i, end)
        fn, wt = key >> 3, key & 7
        if fn == 0:
            raise PBError("field number 0")
        if wt == 0:
            v, i = _varint(buf, i, end)
            yield fn, v, None
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        elif wt == 2:
            n, i = _varint(buf, i, end)
            if i + n > end:
                raise PBError("length-delimited field runs past its parent")
            yield fn, None, (i, i + n)
            i += n
        else:
            raise PBError(f"unsupported wire type {wt}")
        if i > end:
            raise PBError("field runs past its parent")


def _s(buf, span) -> str:
    return bytes(buf[span[0] : min(span[1], span[0] + 4096)]).decode("utf-8", "replace")


def _onnx_graph(buf, span, out: dict, budget: list, depth: int = 0) -> None:
    if depth > 32:
        raise PBError("subgraphs nested too deeply")
    for fn, _, sp in _fields(buf, span[0], span[1], budget):
        if sp is None:
            continue
        if fn == 1:  # NodeProto
            op = dom = ""
            for nf, _, nsp in _fields(buf, sp[0], sp[1], budget):
                if nsp is None:
                    continue
                if nf == 4:
                    op = _s(buf, nsp)
                elif nf == 7:
                    dom = _s(buf, nsp)
                elif nf == 5:  # AttributeProto: g=6, graphs=11, t=5, tensors=10
                    for af, _, asp in _fields(buf, nsp[0], nsp[1], budget):
                        if asp is not None and af in (6, 11):
                            _onnx_graph(buf, asp, out, budget, depth + 1)
                        elif asp is not None and af in (5, 10):
                            _onnx_tensor(buf, asp, out, budget)
            out["nodes"] += 1
            if dom not in STD_DOMAINS:
                out["custom"].add(f"{dom}::{op}")
        elif fn == 5:
            _onnx_tensor(buf, sp, out, budget)


def _onnx_tensor(buf, span, out: dict, budget: list) -> None:
    for fn, _, sp in _fields(buf, span[0], span[1], budget):
        if fn == 13 and sp is not None:  # external_data: StringStringEntryProto
            k = v = ""
            for ef, _, esp in _fields(buf, sp[0], sp[1], budget):
                if esp is not None and ef == 1:
                    k = _s(buf, esp)
                elif esp is not None and ef == 2:
                    v = _s(buf, esp)
            if k == "location":
                out["external"].add(v)


def scan_onnx(rep, f, size, path, opts) -> None:
    rep.declare("onnx.structure", "onnx.external", "onnx.ops")
    if size == 0:
        rep.add("onnx.structure", "medium", "Empty file")
        return
    out = {"nodes": 0, "custom": set(), "external": set(), "domains": set(), "graph": False}
    budget = [20_000_000]
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        try:
            for fn, _, sp in _fields(buf, 0, size, budget):
                if sp is None:
                    continue
                if fn == 7:
                    out["graph"] = True
                    _onnx_graph(buf, sp, out, budget)
                elif fn == 8:
                    for of, _, osp in _fields(buf, sp[0], sp[1], budget):
                        if of == 1 and osp is not None:
                            out["domains"].add(_s(buf, osp))
                elif fn == 14:
                    for mf, _, msp in _fields(buf, sp[0], sp[1], budget):
                        if mf == 2 and msp is not None and msp[1] - msp[0] >= 12:
                            apply_text(rep, _s(buf, msp), "metadata_props", "metadata")
            if not out["graph"]:
                raise PBError("no graph in the model")
        except (PBError, IndexError) as exc:
            rep.add("onnx.structure", "medium", "Not a well-formed ONNX model",
                    f"{safe(exc, 120)}. The checks below are incomplete.")
            rep.partial("onnx.external", "the file did not parse completely")
            rep.partial("onnx.ops", "the file did not parse completely")
    rep.info.update({"nodes": out["nodes"], "external data files": len(out["external"])})
    for loc in sorted(out["external"]):
        parts = re.split(r"[\\/]", loc)
        if loc.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", loc) or ".." in parts or "://" in loc:
            rep.add("onnx.external", "high", "External data path leaves the model directory",
                    "Loading the model makes the runtime read this file from elsewhere on disk "
                    "(the arbitrary-file-read class of CVE-2022-25882 and CVE-2024-27318).", loc)
        elif not opts.remote and not os.path.exists(os.path.join(os.path.dirname(path) or ".", loc)):
            rep.add("onnx.external", "low", "External data file is missing", "", loc)
        else:
            rep.add("onnx.external", "info", "Weights are stored in a separate file",
                    "Scan that file too; it holds raw tensor bytes.", loc)
    custom = sorted(out["custom"] | {d + "::*" for d in out["domains"] if d not in STD_DOMAINS})
    if custom:
        rep.add("onnx.ops", "medium", "Custom operators",
                "The model needs operators outside the standard domains, which means loading a native library "
                "that someone must supply.", ", ".join(custom[:12]))


# ---------------------------------------------------------------- Keras / HDF5 / TensorFlow

def scan_keras_config(rep, raw: bytes, where: str) -> None:
    rep.declare("keras.config")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError, MemoryError) as exc:
        rep.add("keras.config", "medium", "Keras config is not valid JSON", safe(exc, 120), location=where)
        return
    stack, seen = [cfg], 0
    while stack and seen < 2_000_000:
        o = stack.pop()
        seen += 1
        if isinstance(o, list):
            stack.extend(o)
        elif isinstance(o, dict):
            stack.extend(o.values())
            cls, mod = o.get("class_name"), o.get("module")
            if cls == "Lambda" or cls == "__lambda__" or "__lambda__" in o:
                rep.add("keras.config", "high", "Lambda layer with embedded Python code",
                        "A Lambda layer stores Python bytecode that runs when the model is loaded without safe mode.",
                        location=where)
            elif isinstance(mod, str) and isinstance(cls, str):
                top = mod.split(".")[0]
                if any(mod == p or mod.startswith(p + ".") for p in DANGER_PREFIX) or top in ("builtins",):
                    rep.add("keras.config", "high", "Config instantiates a class outside Keras",
                            "Deserialisation would import and call it (the CVE-2025-1550 pattern).",
                            f"{mod}.{cls}", where)
                elif top not in ("keras", "tensorflow", "tf_keras", "keras_hub", "keras_cv", "keras_nlp"):
                    rep.add("keras.config", "medium", "Config refers to a custom module",
                            "Loading needs this module to be importable and runs its constructors.",
                            f"{mod}.{cls}", where)


def _mm_find(f, size: int, needles) -> list:
    if size == 0:
        return []
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        return [n for n in needles if buf.find(n) != -1]


def scan_hdf5(rep, f, size, path, opts) -> None:
    rep.declare("h5.lambda")
    hits = _mm_find(f, size, (b'"class_name": "Lambda"', b'"class_name":"Lambda"', b"__lambda__"))
    if hits:
        rep.add("h5.lambda", "high", "Lambda layer with embedded Python code",
                "The legacy Keras H5 format runs Lambda code on load and has no safe mode.",
                hits[0].decode())
    rep.partial("h5.lambda", "HDF5 is searched for known markers, not fully parsed")


def scan_tf_pb(rep, f, size, path, opts) -> None:
    rep.declare("tf.ops")
    py = _mm_find(f, size, (b"EagerPyFunc", b"PyFuncStateless", b"PyFunc"))
    io_ops = _mm_find(f, size, (b"WriteFile", b"ReadFile", b"MatchingFiles", b"DeleteFile", b"ShellExecute"))
    if py:
        rep.add("tf.ops", "high", "Graph calls back into Python", "", ", ".join(x.decode() for x in py))
    if io_ops:
        rep.add("tf.ops", "medium", "Graph contains file-system operators",
                "Legitimate preprocessing graphs sometimes read files, but a served model should not.",
                ", ".join(x.decode() for x in io_ops))
    rep.partial("tf.ops", "the graph is searched for operator names, not fully parsed")


# ---------------------------------------------------------------- JSON configs, templates, code, YAML

def _templates_in(cfg) -> dict:
    t = cfg.get("chat_template") if isinstance(cfg, dict) else None
    if isinstance(t, str):
        return {"chat_template": t}
    out: dict = {}
    if isinstance(t, dict):
        t = [{"name": k, "template": v} for k, v in t.items()]
    if isinstance(t, list):
        for i, item in enumerate(t):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                out[f"chat_template[{i}] {safe(item.get('name', ''), 40)}"] = item["template"]
    return out


def scan_json(rep, f, size, path, opts) -> None:
    rep.declare("config.remote_code", *TEMPLATE_CHECKS, *CONTENT_CHECKS)
    if size > 256 << 20:
        rep.error = "JSON file larger than 256 MiB"
        return
    f.seek(0)
    dups: list = []
    try:
        cfg = json.loads(f.read().decode("utf-8-sig"), object_pairs_hook=_pairs_no_dups(dups))
    except (ValueError, RecursionError, MemoryError) as exc:
        rep.error = f"not valid JSON: {safe(exc, 100)}"
        return
    if not isinstance(cfg, dict):
        rep.note("template.parse", "no chat template in this file")
        return
    if "chat_template" in dups:
        rep.add("template.parse", "medium", "Duplicate chat_template key", "Parsers disagree on which copy wins.")
    tpls = _templates_in(cfg)
    for i, (k, v) in enumerate(tpls.items()):
        if i >= 32:
            rep.partial("template.ssti", "more than 32 templates; the rest were not analysed")
            break
        if v.strip():
            analyze_template(rep, v, k)
    if not tpls:
        rep.note("template.parse", "no chat template in this file")
    rep.info["chat templates"] = len(tpls)
    for key in ("auto_map", "custom_pipelines"):
        if cfg.get(key):
            rep.add("config.remote_code", "medium", "Model asks to run code from its repository",
                    f"`{key}` maps classes to Python files in the repository. They run if the model is loaded "
                    "with trust_remote_code=True.", json.dumps(cfg[key])[:300])


def scan_jinja(rep, f, size, path, opts) -> None:
    f.seek(0)
    analyze_template(rep, f.read(17 << 20).decode("utf-8", "replace"), "template file")


def scan_text(rep, f, size, path, opts, context: str = "template") -> None:
    """Ollama templates, system prompts and Modelfiles: pattern checks only."""
    f.seek(0)
    analyze_plain(rep, f.read(4 << 20).decode("utf-8", "replace"), "text", context)


_CALLS = [
    ("high", re.compile(r"^(?:os\.(?:system|popen|exec\w*|spawn\w*|remove|unlink)|subprocess\.\w+|eval|exec|compile|"
                        r"__import__|pickle\.loads?|marshal\.loads|ctypes\.\w+|pty\.spawn|shutil\.rmtree|"
                        r"runpy\.\w+|os\.startfile)$")),
    ("medium", re.compile(r"^(?:socket\.\w+|urllib\.request\.\w+|requests\.\w+|httpx\.\w+|http\.client\.\w+|"
                          r"ftplib\.\w+|smtplib\.\w+|base64\.b64decode|codecs\.decode|webbrowser\.\w+)$")),
]


def scan_python(rep, f, size, path, opts) -> None:
    rep.declare("code.calls")
    rep.add("code.calls", "low", "Python code shipped with the model",
            "Code in a model repository runs only if you import it or load the model with trust_remote_code=True.")
    if size > 8 << 20:
        rep.partial("code.calls", "file larger than 8 MiB was not parsed")
        return
    f.seek(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(f.read().decode("utf-8", "replace"))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        rep.add("code.calls", "medium", "Python file cannot be parsed", safe(exc, 120))
        rep.partial("code.calls", "the file did not parse")
        return
    stack, n = [tree], 0
    while stack and n < 2_000_000:
        node = stack.pop()
        n += 1
        stack.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Call):
            parts, cur = [], node.func
            while isinstance(cur, ast.Attribute) and len(parts) < 6:
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                name = ".".join([cur.id] + parts[::-1])
                for sev, rx in _CALLS:
                    if rx.match(name):
                        rep.add("code.calls", sev, "Call that runs commands, loads code or uses the network"
                                if sev == "high" else "Network or decoding call", f"{name}(...)",
                                location=f"line {node.lineno}")


def scan_yaml(rep, f, size, path, opts) -> None:
    rep.declare("yaml.tags")
    f.seek(0)
    text = f.read(8 << 20).decode("utf-8", "replace")
    m = re.search(r"!!python/[\w/.:]{1,200}|!!(?:new|apply|module|name|object)\b[^\n]{0,100}", text)
    if m:
        rep.add("yaml.tags", "high", "YAML constructs Python objects",
                "Tags like !!python/object/apply run code when the file is read with an unsafe YAML loader.",
                m.group(0))
