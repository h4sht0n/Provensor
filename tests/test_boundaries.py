"""Architecture rules, checked on the source: the two engines stay apart, and the static engine never
imports anything that loads or runs model content."""

import ast
import pathlib

import pytest

PKG = pathlib.Path(__file__).resolve().parents[1] / "src" / "modelsentry"

# Modules and calls that deserialise or execute model content. Engine A may not use any of them.
FORBIDDEN_MODULES = {"torch", "tensorflow", "keras", "tf_keras", "onnxruntime", "h5py", "joblib", "dill",
                     "cloudpickle", "transformers", "safetensors", "llama_cpp", "subprocess", "ctypes",
                     "modelsentry.behavior", "marshal", "shelve"}
FORBIDDEN_CALLS = {("pickle", "load"), ("pickle", "loads"), ("pickle", "Unpickler"), ("yaml", "load"),
                   ("yaml", "unsafe_load"), ("numpy", "load"), ("np", "load"), ("builtins", "eval"),
                   ("builtins", "exec"), ("os", "system"), ("os", "popen")}


def _imports(path):
    tree = ast.parse(path.read_text("utf-8"))
    pkg = path.relative_to(PKG.parent).with_suffix("").parts[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(pkg[: len(pkg) - node.level + 1] + ((base,) if base else ()))
            yield base
            for a in node.names:
                yield f"{base}.{a.name}"


def _calls(path):
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("eval", "exec", "__import__"):
                yield ("builtins", f.id)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                yield (f.value.id, f.attr)


def _hits(name, forbidden):
    return any(name == m or name.startswith(m + ".") for m in forbidden)


STATIC = sorted((PKG / "static").glob("*.py"))
BEHAVIOR = sorted((PKG / "behavior").glob("*.py"))


@pytest.mark.parametrize("path", STATIC, ids=lambda p: p.name)
def test_static_engine_imports_nothing_that_runs_models(path):
    bad = [m for m in _imports(path) if _hits(m, FORBIDDEN_MODULES)]
    assert not bad, f"{path.name} imports {bad}"


@pytest.mark.parametrize("path", STATIC, ids=lambda p: p.name)
def test_static_engine_calls_no_deserialiser_or_exec(path):
    bad = [c for c in _calls(path) if c in FORBIDDEN_CALLS]
    assert not bad, f"{path.name} calls {bad}"


@pytest.mark.parametrize("path", BEHAVIOR, ids=lambda p: p.name)
def test_behavior_engine_does_not_import_the_static_engine(path):
    bad = [m for m in _imports(path) if _hits(m, {"modelsentry.static"})]
    assert not bad, f"{path.name} imports {bad}"


def test_the_rules_catch_a_violation(tmp_path):
    p = PKG / "static" / "_probe_for_test.py"
    p.write_text("import pickle\nfrom ..behavior import x\npickle.loads(b'')\n", "utf-8")
    try:
        assert any(_hits(m, FORBIDDEN_MODULES) for m in _imports(p))
        assert ("pickle", "loads") in set(_calls(p))
    finally:
        p.unlink()


def test_old_import_paths_still_work():
    from modelsentry import engine, fmt_pickle
    from modelsentry.static import engine as new_engine
    from modelsentry.static import fmt_pickle as new_fmt_pickle
    assert engine is new_engine and fmt_pickle is new_fmt_pickle
