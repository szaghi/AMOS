"""Registry of generated Fortran Truth modules and `--check` drift verification."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from amos_vv.codegen.fortran_emitter import audit_fortran_source
from amos_vv.exceptions import CodegenParityError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

log = logging.getLogger(__name__)


def registered_targets() -> dict[str, Callable[[], str]]:
    """Return mapping of repository-relative Fortran paths to their deterministic generators.

    Returns
    -------
    dict[str, Callable[[], str]]
        Mapping `{relative_f90_path: generator_callable}`.
    """
    from amos_vv.codegen.mms_mhd import render_mms_mhd_module
    from amos_vv.codegen.mms_ns_ib import render_mms_ns_ib_module
    from amos_vv.codegen.mms_ns_periodic import render_mms_ns_periodic_module
    from amos_vv.exact.becker_mhd import render_ode_mhd_module
    from amos_vv.exact.cold_plasma_beams import render_pic_cold_module
    from amos_vv.exact.compressible_bl import render_ode_bl_module
    from amos_vv.exact.em_coils_mie import render_em_exact_module

    return {
        "src/lib/amos_mms_ns_periodic.F90": render_mms_ns_periodic_module,
        "src/lib/amos_mms_ns_ib.F90": render_mms_ns_ib_module,
        "src/lib/amos_ode_bl.F90": render_ode_bl_module,
        "src/lib/amos_mms_mhd.F90": render_mms_mhd_module,
        "src/lib/amos_ode_mhd.F90": render_ode_mhd_module,
        "src/lib/amos_em_exact.F90": render_em_exact_module,
        "src/lib/amos_pic_cold.F90": render_pic_cold_module,
    }


def fortran_library_sources(repo_root: Path) -> list[Path]:
    """Return all `.F90` files in `src/lib/` ordered topologically for standalone compilation."""
    lib_dir = repo_root / "src" / "lib"
    core_order = (
        "amos_kind_parameters.F90",
        "amos_parameters.F90",
        "amos_clenshaw.F90",
        "amos_levelsets.F90",
        "amos_mms_ns_periodic.F90",
        "amos_mms_mhd.F90",
        "amos_em_exact.F90",
    )
    ordered: list[Path] = []
    seen: set[str] = set()
    for name in core_order:
        candidate = lib_dir / name
        if candidate.is_file():
            ordered.append(candidate)
            seen.add(name)
    for path in sorted(lib_dir.glob("*.F90")):
        if path.name not in seen and path.name != "amos.F90":
            ordered.append(path)
            seen.add(path.name)
    entry = lib_dir / "amos.F90"
    if entry.is_file():
        ordered.append(entry)
    return ordered


def audit_all_lib_sources(repo_root: Path) -> list[Path]:
    """Audit every `.F90` file under `src/lib/` for `_R_P` kind discipline and 132-column bounds.

    Parameters
    ----------
    repo_root : Path
        Root directory of the AMOS repository.

    Returns
    -------
    list[Path]
        Sorted list of audited `.F90` paths.

    Raises
    ------
    CodegenParityError
        If any `.F90` file under `src/lib/` violates kind discipline or line-width bounds.
    """
    lib_dir = repo_root / "src" / "lib"
    files = sorted(lib_dir.glob("*.F90"))
    if not files:
        raise CodegenParityError(f"No .F90 files found in {lib_dir}")
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        audit_fortran_source(path.read_text(encoding="utf-8"), path_label=rel)
    return files


def check_or_write_all(repo_root: Path, check_only: bool = False) -> list[str]:
    """Generate or verify byte-exactness of all registered Fortran Truth files and audit `src/lib/`.

    Parameters
    ----------
    repo_root : Path
        Root directory of the AMOS repository.
    check_only : bool, optional
        When `True`, verify zero byte drift without modifying disk (default `False`).

    Returns
    -------
    list[str]
        Repository-relative paths processed.

    Raises
    ------
    CodegenParityError
        If `check_only` is `True` and any generated file is missing or differs by even one byte, or if any file in
        `src/lib/` fails static kind auditing.
    """
    processed: list[str] = []
    drift: list[str] = []

    for rel_path, renderer in registered_targets().items():
        expected = renderer()
        target = repo_root / rel_path
        processed.append(rel_path)
        if check_only:
            if not target.is_file():
                drift.append(f"{rel_path} (missing on disk)")
            else:
                actual = target.read_text(encoding="utf-8")
                if actual != expected:
                    drift.append(f"{rel_path} (byte drift vs generator)")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(expected, encoding="utf-8")
            log.info("Generated %s (%d bytes)", rel_path, len(expected))

    if drift:
        joined = ", ".join(drift)
        raise CodegenParityError(f"Generated Fortran Truth out of sync: {joined}")

    audit_all_lib_sources(repo_root)
    return processed
