"""Gate zero byte drift on Python documentation snippets and outputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_python_doc_examples_zero_drift() -> None:
    """Verify docs/examples_py/{snippets,output}/ match docs/examples_py/src/*.py."""
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "python" / "scripts" / "make_py_examples.py"
    spec = importlib.util.spec_from_file_location("make_py_examples", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_py_examples(repo_root / "docs" / "examples_py")
