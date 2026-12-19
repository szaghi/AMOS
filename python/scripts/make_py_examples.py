"""Slice and execute Python/CLI documentation examples for VitePress inclusion.

Reads standalone Python scripts from ``docs/examples_py/src/*.py`` containing:

- ``#run [-s] ID COMMAND``: runs ``COMMAND`` in an isolated scratch directory
  with ``python`` / ``amos`` shims bound to the active interpreter and
  ``amos_vv``, writing ``docs/examples_py/output/<ID>.txt``.
- ``#region NAME`` ... ``#endregion NAME``: writes dedented snippet
  ``docs/examples_py/snippets/<stem>-<NAME>.py``, plus the marker-stripped full
  file ``docs/examples_py/snippets/<stem>.py``.

With ``--check``, verifies zero byte drift against committed snippets and
outputs without modifying ``docs/examples_py/``.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EX_ROOT = REPO_ROOT / "docs" / "examples_py"
MARKER_RE = re.compile(r"^\s*#\s*(run|region|endregion)\b")
REGION_START_RE = re.compile(r"^\s*#\s*region\s+([A-Za-z0-9_-]+)\s*$")
REGION_END_RE = re.compile(r"^\s*#\s*endregion\s+([A-Za-z0-9_-]+)\s*$")
RUN_RE = re.compile(r"^\s*#\s*run\s+(-s\s+)?([A-Za-z0-9_-]+)\s+(.+?)\s*$")


def _slice_source(src_path: Path) -> dict[str, str]:
    """Extract the full stripped script and all named regions from one .py file."""
    stem = src_path.stem
    lines = src_path.read_text(encoding="utf-8").splitlines()
    clean_lines = [ln for ln in lines if not MARKER_RE.match(ln)]
    out: dict[str, str] = {f"{stem}.py": "\n".join(clean_lines).rstrip() + "\n"}

    active: dict[str, list[str]] = {}
    completed: dict[str, list[str]] = {}
    for ln in lines:
        m_start = REGION_START_RE.match(ln)
        if m_start:
            name = m_start.group(1)
            active[name] = []
            continue
        m_end = REGION_END_RE.match(ln)
        if m_end:
            name = m_end.group(1)
            if name not in active:
                msg = f"{src_path}: unmatched #endregion {name}"
                raise ValueError(msg)
            completed[name] = active.pop(name)
            continue
        if not MARKER_RE.match(ln):
            for buf in active.values():
                buf.append(ln)

    if active:
        msg = f"{src_path}: unclosed #region {', '.join(sorted(active))}"
        raise ValueError(msg)

    for name, reg_lines in completed.items():
        dedented = textwrap.dedent("\n".join(reg_lines)).strip("\n") + "\n"
        out[f"{stem}-{name}.py"] = dedented
    return out


def _make_shims(bin_dir: Path, src_dir: Path) -> None:
    """Create deterministic python/python3/amos shims and copy example scripts."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable
    py_src = str(REPO_ROOT / "python" / "src")

    for alias in ("python", "python3"):
        shim = bin_dir / alias
        shim.write_text(
            f'#!/usr/bin/env bash\nexport PYTHONPATH="{py_src}:${{PYTHONPATH:-}}"\nexec "{py_exe}" "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    amos_shim = bin_dir / "amos"
    amos_shim.write_text(
        f'#!/usr/bin/env bash\nexport PYTHONPATH="{py_src}:${{PYTHONPATH:-}}"\nexec "{py_exe}" -m amos_vv.cli "$@"\n',
        encoding="utf-8",
    )
    amos_shim.chmod(amos_shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    for script in sorted(src_dir.glob("*.py")):
        wrapper = bin_dir / script.name
        wrapper.write_text(
            f'#!/usr/bin/env bash\nexport PYTHONPATH="{py_src}:${{PYTHONPATH:-}}"\nexec "{py_exe}" "{script}" "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run_captures(sources: list[Path], src_dir: Path) -> dict[str, str]:
    """Execute every #run directive across sources and return normalized outputs."""
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="amos_py_ex_") as tmp_base:
        tmp_path = Path(tmp_base).resolve()
        bin_dir = tmp_path / "bin"
        run_dir = tmp_path / "work"
        run_dir.mkdir(parents=True, exist_ok=True)
        _make_shims(bin_dir, src_dir)
        for script in sorted(src_dir.glob("*.py")):
            (run_dir / script.name).write_text(script.read_text(encoding="utf-8"), encoding="utf-8")

        env = {
            "HOME": str(run_dir),
            "PATH": f"{bin_dir}:/opt/gcc/bin/16.2.0/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", "/opt/gcc/bin/16.2.0/lib64:/opt/gcc/bin/16.2.0/lib"),
            "PYTHONPATH": str(REPO_ROOT / "python" / "src"),
            "AMOS_REPO_ROOT": str(REPO_ROOT),
            "LC_ALL": "C",
            "OMP_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
        }

        for src_path in sources:
            for ln in src_path.read_text(encoding="utf-8").splitlines():
                m_run = RUN_RE.match(ln)
                if not m_run:
                    continue
                show_status = bool(m_run.group(1))
                run_id = m_run.group(2)
                cmd = m_run.group(3)
                if run_id in outputs:
                    msg = f"Duplicate #run ID '{run_id}' in {src_path}"
                    raise ValueError(msg)

                proc = subprocess.run(
                    ["/bin/bash", "-c", cmd],
                    cwd=run_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                if not show_status and proc.returncode != 0:
                    msg = f"#run {run_id} failed with exit {proc.returncode}:\n{proc.stdout}"
                    raise RuntimeError(msg)

                text = f"$ {cmd}\n{proc.stdout}"
                if not text.endswith("\n"):
                    text += "\n"
                if show_status:
                    text += f"[exit status {proc.returncode}]\n"

                text = text.replace(str(run_dir), "/tmp/amos-work")
                text = text.replace(str(REPO_ROOT), "/path/to/AMOS")
                outputs[f"{run_id}.txt"] = text

    return outputs


def generate_expected(ex_root: Path = EX_ROOT) -> tuple[dict[str, str], dict[str, str]]:
    """Build expected snippets and outputs dictionaries from docs/examples_py/src/."""
    src_dir = ex_root / "src"
    sources = sorted(src_dir.glob("*.py"))
    if not sources:
        msg = f"No Python example scripts found in {src_dir}"
        raise FileNotFoundError(msg)

    snippets: dict[str, str] = {}
    for src_path in sources:
        snippets.update(_slice_source(src_path))
    outputs = _run_captures(sources, src_dir)
    return snippets, outputs


def check_py_examples(ex_root: Path = EX_ROOT) -> None:
    """Assert committed snippets and outputs match freshly generated ones byte for byte."""
    exp_snip, exp_out = generate_expected(ex_root)
    snip_dir = ex_root / "snippets"
    out_dir = ex_root / "output"

    act_snip = (
        {p.name: p.read_text(encoding="utf-8") for p in sorted(snip_dir.glob("*.py"))} if snip_dir.is_dir() else {}
    )
    act_out = {p.name: p.read_text(encoding="utf-8") for p in sorted(out_dir.glob("*.txt"))} if out_dir.is_dir() else {}

    if act_snip != exp_snip:
        missing = sorted(set(exp_snip) - set(act_snip))
        extra = sorted(set(act_snip) - set(exp_snip))
        changed = sorted(k for k in set(exp_snip) & set(act_snip) if exp_snip[k] != act_snip[k])
        msg = f"docs/examples_py/snippets drift: missing={missing}, extra={extra}, changed={changed}"
        raise AssertionError(msg)

    if act_out != exp_out:
        missing = sorted(set(exp_out) - set(act_out))
        extra = sorted(set(act_out) - set(exp_out))
        changed = sorted(k for k in set(exp_out) & set(act_out) if exp_out[k] != act_out[k])
        msg = f"docs/examples_py/output drift: missing={missing}, extra={extra}, changed={changed}"
        raise AssertionError(msg)


def write_py_examples(ex_root: Path = EX_ROOT) -> tuple[int, int]:
    """Regenerate docs/examples_py/{snippets,output}/ on disk."""
    exp_snip, exp_out = generate_expected(ex_root)
    snip_dir = ex_root / "snippets"
    out_dir = ex_root / "output"
    snip_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for old in snip_dir.glob("*.py"):
        old.unlink()
    for old in out_dir.glob("*.txt"):
        old.unlink()

    for name, content in sorted(exp_snip.items()):
        (snip_dir / name).write_text(content, encoding="utf-8")
    for name, content in sorted(exp_out.items()):
        (out_dir / name).write_text(content, encoding="utf-8")
    return len(exp_snip), len(exp_out)


def main() -> int:
    """CLI entry point for regenerating or drift-checking Python doc examples."""
    parser = argparse.ArgumentParser(description="Generate or verify AMOS Python documentation examples.")
    parser.add_argument("--check", action="store_true", help="Verify zero byte drift without writing files.")
    args = parser.parse_args()

    if args.check:
        check_py_examples()
        n_scripts = len(list((EX_ROOT / "src").glob("*.py")))
        print(f"make_py_examples --check: verified {n_scripts} script(s) (0 byte drift)")
        return 0

    n_snip, n_out = write_py_examples()
    print(f"make_py_examples: wrote {n_snip} snippet(s) and {n_out} capture(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
