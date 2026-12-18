#!/usr/bin/env python3
"""Deterministic generator and `--check` drift gate for AMOS Fortran Truth (`src/lib/`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_SRC = REPO_ROOT / "python" / "src"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from amos_vv.codegen.registry import check_or_write_all  # noqa: E402
from amos_vv.exceptions import CodegenParityError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run Fortran Truth code generation or `--check` byte-drift verification."""
    parser = argparse.ArgumentParser(description="Generate or check AMOS Fortran Truth modules.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify 0 byte drift on generated modules and audit all src/lib/*.F90 files without writing.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to AMOS root).",
    )
    args = parser.parse_args(argv)
    try:
        targets = check_or_write_all(repo_root=args.repo_root.resolve(), check_only=args.check)
    except CodegenParityError as exc:
        print(f"gen_amos: FAIL: {exc}", file=sys.stderr)
        return 1

    mode_str = "verified (0 byte drift)" if args.check else "generated"
    print(f"gen_amos: {mode_str} {len(targets)} target(s) and audited src/lib/*.F90")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
