"""Gate zero byte drift on Python documentation snippets/outputs and test the HTML link auditor."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def _load_script(script_name: str) -> ModuleType:
    """Load a repository helper script from python/scripts/ as a Python module."""
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "python" / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_python_doc_examples_zero_drift() -> None:
    """Verify docs/examples_py/{snippets,output}/ match docs/examples_py/src/*.py."""
    repo_root = Path(__file__).resolve().parents[2]
    mod = _load_script("make_py_examples.py")
    mod.check_py_examples(repo_root / "docs" / "examples_py")


def test_check_docs_links_auditor_catches_broken_hrefs_anchors_and_twins(tmp_path: Path) -> None:
    """Verify check_docs_links.audit_dist_tree passes valid pages and flags broken links/anchors/twins."""
    mod = _load_script("check_docs_links.py")
    dist = tmp_path / "dist"
    (dist / "tutorial").mkdir(parents=True)
    (dist / "fig-light.png").write_bytes(b"PNGDATA")
    (dist / "fig-dark.png").write_bytes(b"PNGDATA")

    (dist / "index.html").write_text(
        '<h1 id="top">AMOS</h1><a href="/AMOS/tutorial/#sec1">Tutorial</a><img src="/AMOS/fig-light.png">',
        encoding="utf-8",
    )
    (dist / "tutorial" / "index.html").write_text(
        '<h2 id="sec1">Chapter Map</h2><a href="../#top">Back</a>',
        encoding="utf-8",
    )

    n_pages, n_refs, errors = mod.audit_dist_tree(dist, base_prefix="/AMOS/")
    assert n_pages == 2
    assert n_refs == 3
    assert errors == []

    # Now break dark twin, anchor, and internal href
    (dist / "fig-dark.png").unlink()
    (dist / "tutorial" / "index.html").write_text(
        '<h2 id="sec1">Chapter Map</h2><a href="/AMOS/missing">Dead</a><a href="/AMOS/#no_such_id">BadAnchor</a>',
        encoding="utf-8",
    )
    _, _, bad_errors = mod.audit_dist_tree(dist, base_prefix="/AMOS/")
    assert len(bad_errors) == 3
