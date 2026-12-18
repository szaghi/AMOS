"""Tests for Step 3.2 Clenshaw 3-D-rotated visco-resistive Becker MHD shock and Chebyshev tearing eigenmodes."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from amos_vv.codegen.registry import check_or_write_all, fortran_library_sources
from amos_vv.exact.becker_mhd import (
    BECKER_MHD_CATALOG,
    eval_becker_mhd_exact_3d,
    eval_becker_mhd_exact_3d_batch,
    solve_becker_mhd_shock,
)
from amos_vv.exact.tearing_chebyshev import (
    TEARING_CATALOG,
    eval_tearing_exact_3d,
    solve_tearing_preset,
)
from amos_vv.harness.schema import load_gate_spec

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


def test_becker_mhd_rankine_hugoniot_and_tearing_spectral_convergence() -> None:
    """Verify Becker MHD Rankine-Hugoniot jumps `<= 1e-14` and tearing `|gamma_128 - gamma_64| <= 1e-12`."""
    processed = check_or_write_all(repo_root=REPO_ROOT, check_only=True)
    assert "src/lib/amos_ode_mhd.F90" in processed

    for b_preset in BECKER_MHD_CATALOG:
        bsol = solve_becker_mhd_shock(b_preset)
        assert bsol.rh_jump_residual <= 1.0e-14, (
            f"{b_preset.name} RH jump residual exceeded 1e-14: {bsol.rh_jump_residual:.3e}"
        )
        assert bsol.max_clenshaw_err <= 2.5e-14, (
            f"{b_preset.name} Clenshaw error exceeded 2.5e-14: {bsol.max_clenshaw_err:.3e}"
        )
        # Entropy increase across fast compressive shock: p_R / rho_R^gamma > p_L / rho_L^gamma
        rho_l = b_preset.rho_left
        rho_r = bsol.m0_flux / float(bsol.y_right[0])
        s_l = float(bsol.y_left[3]) / (rho_l ** (2.0 / 3.0))
        s_r = float(bsol.y_right[3]) / (rho_r ** (2.0 / 3.0))
        assert rho_r > rho_l and s_r > s_l

    for t_preset in TEARING_CATALOG:
        tsol = solve_tearing_preset(t_preset)
        assert tsol.gamma_128 > 0.0
        assert tsol.eigenvalue_diff <= 1.0e-12, (
            f"{t_preset.name} |gamma_128 - gamma_64| exceeded 1e-12: {tsol.eigenvalue_diff:.3e}"
        )
        assert tsol.max_clenshaw_err <= 2.5e-13


def test_fortran_clenshaw_vs_python_3d_rotated_mhd_parity(tmp_path: Path) -> None:
    """Compile `amos_ode_mhd.F90` and verify `max|F90 - Python| <= 5e-14` across 300 3-D rotated points."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    assert penf_dir.is_dir(), f"PENF sources missing at {penf_dir}; run `fobis fetch`"

    n_per_mode = 50
    all_presets = [*BECKER_MHD_CATALOG, *TEARING_CATALOG]
    n_tot = n_per_mode * len(all_presets)
    rng = np.random.default_rng(32032)

    coords = np.zeros((n_tot, 4), dtype=np.float64)
    rots = rng.uniform(low=[-0.9, -0.7, -0.3, -0.3, -0.3], high=[0.9, 0.7, 0.3, 0.3, 0.3], size=(n_tot, 5)).astype(
        np.float64
    )
    mode_ids = np.zeros(n_tot, dtype=np.int32)

    for m_idx, pr in enumerate(all_presets):
        sl = slice(m_idx * n_per_mode, (m_idx + 1) * n_per_mode)
        span = 1.6 if pr.mode_id <= 3 else 4.5
        coords[sl, :3] = rng.uniform(-span, span, size=(n_per_mode, 3))
        coords[sl, 3] = rng.uniform(0.0, 1.5, size=n_per_mode)
        mode_ids[sl] = pr.mode_id

    in_bin = tmp_path / "ode_mhd_in.bin"
    out_bin = tmp_path / "ode_mhd_out.bin"
    with in_bin.open("wb") as fh:
        fh.write(coords.tobytes(order="C"))
        fh.write(rots.tobytes(order="C"))
        fh.write(mode_ids.tobytes(order="C"))

    driver_f90 = tmp_path / "ode_mhd_driver.F90"
    driver_f90.write_text(
        "\n".join(
            [
                "program ode_mhd_driver",
                "use amos, only : I4P, R8P, AMOS_NV_MHD_GLM, amos_params_t, amos_default_params, &",
                "                 amos_ode_mhd_primitive, amos_ode_mhd_state",
                "implicit none",
                f"integer(I4P), parameter :: N_PTS = {n_tot}_I4P",
                "real(R8P)           :: coords(4, N_PTS), rots(5, N_PTS)",
                "real(R8P)           :: prim_out(9, N_PTS), q_out(AMOS_NV_MHD_GLM, N_PTS)",
                "integer(I4P)        :: modes(N_PTS), i, u_in, u_out",
                "type(amos_params_t) :: params",
                "character(len=512)  :: f_in, f_out",
                "call get_command_argument(1, f_in)",
                "call get_command_argument(2, f_out)",
                "open(newunit=u_in, file=trim(f_in), access='stream', form='unformatted', status='old')",
                "read(u_in) coords",
                "read(u_in) rots",
                "read(u_in) modes",
                "close(u_in)",
                "params     = amos_default_params()",
                "params%amp = 1.0e-2_R8P",
                "do i = 1_I4P, N_PTS",
                "   params%mode_id   = modes(i)",
                "   params%alpha_rot = rots(1, i)",
                "   params%beta_rot  = rots(2, i)",
                "   params%cx        = rots(3, i)",
                "   params%cy        = rots(4, i)",
                "   params%cz        = rots(5, i)",
                "   call amos_ode_mhd_primitive(x=coords(1, i), y=coords(2, i), z=coords(3, i), t=coords(4, i), &",
                "                               params=params, rho=prim_out(1, i), u=prim_out(2, i), &",
                "                               v=prim_out(3, i), w=prim_out(4, i), p=prim_out(5, i), &",
                "                               temp=prim_out(6, i), bx=prim_out(7, i), by=prim_out(8, i), &",
                "                               bz=prim_out(9, i))",
                "   call amos_ode_mhd_state(x=coords(1, i), y=coords(2, i), z=coords(3, i), t=coords(4, i), &",
                "                           params=params, q=q_out(:, i))",
                "enddo",
                "open(newunit=u_out, file=trim(f_out), access='stream', form='unformatted', status='replace')",
                "write(u_out) prim_out",
                "write(u_out) q_out",
                "close(u_out)",
                "endprogram ode_mhd_driver",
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
        *fortran_library_sources(REPO_ROOT),
        driver_f90,
    ]
    exe = tmp_path / "ode_mhd_driver"
    cmd = [gfortran, "-O3", "-std=f2018", f"-J{tmp_path}", "-o", str(exe), *[str(s) for s in sources]]
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    assert raw.size == (9 + 9) * n_tot
    prim_f90 = raw[: 9 * n_tot].reshape((n_tot, 9))
    q_f90 = raw[9 * n_tot :].reshape((n_tot, 9))

    becker_by_id = {p.mode_id: p for p in BECKER_MHD_CATALOG}
    tearing_by_id = {p.mode_id: p for p in TEARING_CATALOG}

    max_prim_err = 0.0
    max_q_err = 0.0
    for mid, b_pr in becker_by_id.items():
        idx = np.where(mode_ids == mid)[0]
        p_batch, q_batch = eval_becker_mhd_exact_3d_batch(coords[idx], rots[idx], b_pr)
        max_prim_err = max(max_prim_err, float(np.max(np.abs(prim_f90[idx] - p_batch))))
        max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[idx] - q_batch))))
    # Also exercise scalar eval_becker_mhd_exact_3d entry point
    p_single, q_single = eval_becker_mhd_exact_3d(
        float(coords[0, 0]),
        float(coords[0, 1]),
        float(coords[0, 2]),
        BECKER_MHD_CATALOG[0],
        alpha_rot=float(rots[0, 0]),
        beta_rot=float(rots[0, 1]),
        cx=float(rots[0, 2]),
        cy=float(rots[0, 3]),
        cz=float(rots[0, 4]),
    )
    assert float(np.max(np.abs(prim_f90[0] - p_single))) <= 5.0e-14
    assert float(np.max(np.abs(q_f90[0] - q_single))) <= 5.0e-14

    for mid, t_pr in tearing_by_id.items():
        for i in np.where(mode_ids == mid)[0]:
            x_v, y_v, z_v, t_v = (float(v) for v in coords[i])
            a_rot, b_rot, cx_v, cy_v, cz_v = (float(v) for v in rots[i])
            prim_py, q_py = eval_tearing_exact_3d(
                x=x_v,
                y=y_v,
                z=z_v,
                t=t_v,
                preset=t_pr,
                amp=1.0e-2,
                alpha_rot=a_rot,
                beta_rot=b_rot,
                cx=cx_v,
                cy=cy_v,
                cz=cz_v,
            )
            max_prim_err = max(max_prim_err, float(np.max(np.abs(prim_f90[i] - prim_py))))
            max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[i] - q_py))))

    assert max_prim_err <= 5.0e-14, f"Primitive parity exceeded 5e-14: {max_prim_err:.3e}"
    assert max_q_err <= 5.0e-14, f"Conservative parity exceeded 5e-14: {max_q_err:.3e}"


def test_rotated_becker_mhd_gate_schema() -> None:
    """Verify canonical `python/gates/flume/rotated_becker_mhd.toml` parses cleanly as a sealed V1 gate."""
    gate_path = REPO_ROOT / "python" / "gates" / "flume" / "rotated_becker_mhd.toml"
    spec = load_gate_spec(gate_path)
    assert spec.gate_id == "flume.rotated_becker_mhd"
    assert spec.tier_kind == "V1"
    assert spec.expected_assertions == len(spec.assertions) == 3
