"""Regression tests for the 0.4 hardening work: pickle gadget rating, symlinks and quarantine races."""

import os

import pytest

from modelsentry import Options, scan_file, scan_paths
from modelsentry import quarantine as q
from modelsentry.fmt_pickle import classify


def _pickle_calling(mod: str, name: str) -> bytes:
    arg = b"x"
    return (b"\x80\x02c" + mod.encode() + b"\n" + name.encode() + b"\nX" + len(arg).to_bytes(4, "little") + arg
            + b"\x85R.")


# Callables inside libraries the scanner otherwise trusts, each of which runs code, loads native
# code or writes files when a pickle calls it. A trusted library prefix must not lower their rating.
GADGETS = [
    ("torch.fx.graph_module", "_forward_from_src"),
    ("transformers.dynamic_module_utils", "get_class_from_dynamic_module"),
    ("numpy.ctypeslib", "load_library"),
    ("torch._inductor.codecache", "compile_file"),
    ("pathlib", "Path.write_text"),
    ("torch.utils.collect_env", "run"),
]


@pytest.mark.parametrize("mod,name", GADGETS)
def test_library_gadgets_are_rated_high(mod, name):
    assert classify(mod, name) in ("high", "critical")


@pytest.mark.parametrize("mod,name", GADGETS)
def test_library_gadget_pickle_is_unsafe(tmp_path, mod, name):
    p = tmp_path / "model.pkl"
    p.write_bytes(_pickle_calling(mod, name))
    assert scan_file(str(p), Options()).verdict == "UNSAFE"


@pytest.mark.parametrize("mod,name,want", [
    ("torch._utils", "_rebuild_tensor_v2", "safe"),
    ("torch._utils", "_rebuild_parameter", "safe"),
    ("collections", "OrderedDict", "safe"),
    ("re", "_compile", "safe"),
    ("torch.nn.modules.linear", "Linear", "low"),
    ("transformers.models.llama.configuration_llama", "LlamaConfig", "low"),
    ("transformers.models.rag.retrieval_rag", "RagRetriever", "low"),  # "retrieval" is not "eval"
    ("torch.nn.functional", "relu", "medium"),
    ("mypackage.layers", "Block", "medium"),
])
def test_ordinary_names_keep_their_rating(mod, name, want):
    assert classify(mod, name) == want
