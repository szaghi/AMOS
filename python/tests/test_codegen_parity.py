"""Tests for SymPy-to-Fortran CSE code generation, kind auditing, and 1,000-point Fortran-mpmath parity."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from amos_vv.codegen.fortran_emitter import (
    audit_fortran_source,
    cse_fortran_block,
    emit_real_literal,
    expr_to_fortran,
    format_declaration_list,
    wrap_fortran_assignment,
)
from amos_vv.codegen.mms_ns_periodic import (
    VISC_CONSTANT,
    VISC_POWER,
    VISC_SUTHERLAND,
    NsPeriodicParams,
    eval_mms_ns_periodic_mpmath,
)
from amos_vv.codegen.registry import check_or_write_all
from amos_vv.exceptions import CodegenParityError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _locate_gfortran() -> tuple[str, dict[str, str]]:
    """Locate gfortran and construct environment with matching runtime libraries."""
    env = dict(os.environ)
    preferred = Path("/opt/gcc/bin/16.2.0/bin/gfortran")
    if preferred.is_file():
        gcc_lib64 = "/opt/gcc/bin/16.2.0/lib64:/opt/gcc/bin/16.2.0/lib"
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{gcc_lib64}:{existing}" if existing else gcc_lib64
        return str(preferred), env
    found = shutil.which("gfortran")
    assert found is not None, "gfortran compiler required for cross-language Fortran-Python parity gate"
    return found, env


def test_emit_real_literal_and_expr_branches() -> None:
    """Verify `_R_P` literal emission and algebraic power expansions."""
    assert emit_real_literal(3) == "3.0_R_P"
    assert emit_real_literal(sp.Rational(1, 4)) == "0.25_R_P"
    assert emit_real_literal(sp.Rational(2, 3)) == "(2.0_R_P / 3.0_R_P)"
    assert emit_real_literal(sp.Rational(-2, 3)) == "(-2.0_R_P / 3.0_R_P)"
    assert emit_real_literal(sp.Float("1.25e-5", 20)).endswith("_R_P")

    x, y = sp.symbols("x y", real=True)
    assert expr_to_fortran(sp.pi) == "AMOS_PI"
    assert expr_to_fortran(x**2) == "(x * x)"
    assert expr_to_fortran(x**3) == "(x * x * x)"
    assert expr_to_fortran(x**4) == "((x * x) * (x * x))"
    assert "1.0_R_P" in expr_to_fortran(1 / x)
    assert "1.0_R_P" in expr_to_fortran(1 / (x**2))
    assert expr_to_fortran(sp.sqrt(x)) == "sqrt(x)"
    assert expr_to_fortran(1 / sp.sqrt(x)) == "(1.0_R_P / sqrt(x))"
    assert expr_to_fortran(x ** sp.Rational(3, 2)) == "((x) * sqrt(x))"
    assert "**" in expr_to_fortran((x + 1) ** y)
    assert format_declaration_list([]) == []

    temps, lines = cse_fortran_block([("out1", (x + y) ** 2 + sp.sin(x + y))])
    assert len(temps) >= 1
    assert any("out1 =" in ln for ln in lines)

    long_rhs = " + ".join(f"var_{idx}" for idx in range(30))
    wrapped = wrap_fortran_assignment("res", long_rhs, indent=3, max_col=80)
    assert len(wrapped) > 1
    assert all(len(ln) <= 80 for ln in wrapped)

    bad_fn = sp.Function("bessel_custom")(x)
    with pytest.raises(CodegenParityError, match="Unsupported SymPy node"):
        expr_to_fortran(bad_fn)


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "   x = 1.0d0\n",
        "   x = 2.5D-3\n",
        "   x = dsqrt(y)\n",
        "   x = dble(i)\n",
        "   real(8) :: x\n",
        "   double precision :: x\n",
        "   x = 2_R_P * y\n",
        "   x = " + "a + " * 40 + "b\n",
    ],
)
def test_audit_fortran_source_rejects_violations(bad_snippet: str) -> None:
    """Verify static auditor rejects all forbidden kind/intrinsic/column patterns."""
    with pytest.raises(CodegenParityError):
        audit_fortran_source(bad_snippet, path_label="bad.F90")


def test_codegen_check_zero_drift_and_tamper_detection(tmp_path: Path) -> None:
    """Verify `check_or_write_all(..., check_only=True)` passes on repo and catches 1-byte drift."""
    processed = check_or_write_all(repo_root=REPO_ROOT, check_only=True)
    assert "src/lib/amos_mms_ns_periodic.F90" in processed

    # Create a mirror in tmp_path and mutate one byte
    fake_root = tmp_path / "repo"
    (fake_root / "src" / "lib").mkdir(parents=True)
    for f90 in (REPO_ROOT / "src" / "lib").glob("*.F90"):
        shutil.copy2(f90, fake_root / "src" / "lib" / f90.name)

    target = fake_root / "src" / "lib" / "amos_mms_ns_periodic.F90"
    target.write_text(target.read_text(encoding="utf-8") + "! tampered\n", encoding="utf-8")
    with pytest.raises(CodegenParityError, match="byte drift"):
        check_or_write_all(repo_root=fake_root, check_only=True)

    target.unlink()
    with pytest.raises(CodegenParityError, match="missing on disk"):
        check_or_write_all(repo_root=fake_root, check_only=True)


def test_fortran_vs_mpmath_1000_points_parity(tmp_path: Path) -> None:
    """Compile generated `amos_mms_ns_periodic.F90` and verify `max|F90 - mpmath| <= 5e-14` on 1,000 3-D points."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    assert penf_dir.is_dir(), f"PENF sources missing at {penf_dir}; run `fobis fetch`"

    n_pts = 1000
    rng = np.random.default_rng(20261218)
    pts = rng.uniform(low=[-0.3, -0.2, -0.4, 0.0], high=[1.4, 1.3, 1.6, 1.0], size=(n_pts, 4)).astype(np.float64)
    laws = np.array([VISC_CONSTANT, VISC_SUTHERLAND, VISC_POWER], dtype=np.int32)
    pt_laws = laws[np.arange(n_pts) % 3]

    in_bin = tmp_path / "inputs.bin"
    out_bin = tmp_path / "outputs.bin"
    with in_bin.open("wb") as fh:
        fh.write(pts.tobytes(order="C"))
        fh.write(pt_laws.tobytes(order="C"))

    driver_f90 = tmp_path / "parity_driver.F90"
    driver_f90.write_text(
        "\n".join(
            [
                "program parity_driver",
                "use amos, only : I4P, R8P, AMOS_NV_NS, amos_params_t, amos_default_params, &",
                "                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source",
                "implicit none",
                f"integer(I4P), parameter :: N_PTS = {n_pts}_I4P",
                "real(R8P)           :: pts(4, N_PTS), q_out(AMOS_NV_NS, N_PTS), s_out(AMOS_NV_NS, N_PTS)",
                "integer(I4P)        :: laws(N_PTS), i, u_in, u_out",
                "type(amos_params_t) :: params",
                "character(len=512)  :: f_in, f_out",
                "call get_command_argument(1, f_in)",
                "call get_command_argument(2, f_out)",
                "open(newunit=u_in, file=trim(f_in), access='stream', form='unformatted', status='old')",
                "read(u_in) pts",
                "read(u_in) laws",
                "close(u_in)",
                "params           = amos_default_params()",
                "params%lx        = 1.3_R8P",
                "params%ly        = 0.9_R8P",
                "params%lz        = 1.7_R8P",
                "params%zeta_bulk = 2.5e-3_R8P",
                "do i = 1_I4P, N_PTS",
                "   params%visc_law = laws(i)",
                "   call amos_mms_ns_periodic_state(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                                   params=params, q=q_out(:, i))",
                "   call amos_mms_ns_periodic_source(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                                    params=params, s=s_out(:, i))",
                "enddo",
                "open(newunit=u_out, file=trim(f_out), access='stream', form='unformatted', status='replace')",
                "write(u_out) q_out",
                "write(u_out) s_out",
                "close(u_out)",
                "endprogram parity_driver",
                "",
            ]
        ),
        encoding="utf-8",
    )

    sources = [
        penf_dir / "penf_global_parameters_variables.F90",
        penf_dir / "penf_b_size.F90",
        penf_dir / "penf_stringify.F90",
        penf_dir / "penf_allocatable_memory.F90",
        penf_dir / "penf.F90",
        REPO_ROOT / "src" / "lib" / "amos_kind_parameters.F90",
        REPO_ROOT / "src" / "lib" / "amos_parameters.F90",
        REPO_ROOT / "src" / "lib" / "amos_clenshaw.F90",
        REPO_ROOT / "src" / "lib" / "amos_mms_ns_periodic.F90",
        REPO_ROOT / "src" / "lib" / "amos.F90",
        driver_f90,
    ]
    exe = tmp_path / "parity_driver"
    cmd = [gfortran, "-O3", "-std=f2018", f"-J{tmp_path}", "-o", str(exe), *[str(s) for s in sources]]
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    assert raw.size == 2 * 5 * n_pts
    q_f90 = raw[: 5 * n_pts].reshape((n_pts, 5))
    s_f90 = raw[5 * n_pts :].reshape((n_pts, 5))

    max_q_err = 0.0
    max_s_err = 0.0
    param_by_law = {
        int(law): NsPeriodicParams(lx=1.3, ly=0.9, lz=1.7, zeta_bulk=2.5e-3, visc_law=int(law)) for law in laws
    }
    for i in range(n_pts):
        x_val, y_val, z_val, t_val = (repr(float(v)) for v in pts[i])
        q_mp, s_mp = eval_mms_ns_periodic_mpmath(
            x=x_val,
            y=y_val,
            z=z_val,
            t=t_val,
            params=param_by_law[int(pt_laws[i])],
            dps=40,
        )
        q_ref = np.array([float(v) for v in q_mp], dtype=np.float64)
        s_ref = np.array([float(v) for v in s_mp], dtype=np.float64)
        max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[i] - q_ref))))
        max_s_err = max(max_s_err, float(np.max(np.abs(s_f90[i] - s_ref))))

    assert max_q_err <= 5.0e-14, f"State parity exceeded 5e-14: {max_q_err:.3e}"
    assert max_s_err <= 5.0e-14, f"Source parity exceeded 5e-14: {max_s_err:.3e}"
