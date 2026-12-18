"""Tests for Step 2.2: Clenshaw-embedded 3-D-tilted supersonic compressible Blasius & Crocco-Busemann BVPs."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from amos_vv.codegen.registry import fortran_library_sources
from amos_vv.exact.compressible_bl import (
    BL_PRESET_CATALOG,
    GAMMA_BL,
    WALL_ADIABATIC,
    eval_tilted_bl_python,
    solve_compressible_bl_bvp,
)
from amos_vv.harness.schema import load_gate_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


def _locate_gfortran() -> tuple[str, dict[str, str]]:
    """Locate gfortran 16.2.0 and construct runtime library environment."""
    env = dict(os.environ)
    preferred = Path("/opt/gcc/bin/16.2.0/bin/gfortran")
    if preferred.is_file():
        gcc_lib64 = "/opt/gcc/bin/16.2.0/lib64:/opt/gcc/bin/16.2.0/lib"
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{gcc_lib64}:{existing}" if existing else gcc_lib64
        return str(preferred), env
    found = shutil.which("gfortran")
    assert found is not None, "gfortran required for Fortran-Python Clenshaw parity test"
    return found, env


def test_all_15_bvp_ode_residuals_and_crocco_busemann() -> None:
    """Verify every preset has ODE residual `<= 1e-13`, Clenshaw error `<= 5e-14`, and Crocco-Busemann `<= 1e-13`."""
    solutions = [solve_compressible_bl_bvp(pr) for pr in BL_PRESET_CATALOG]
    assert len(solutions) == 15

    for sol in solutions:
        assert sol.max_ode_residual <= 1.0e-13, f"{sol.preset.name}: ODE residual {sol.max_ode_residual:.3e} > 1e-13"
        assert sol.max_clenshaw_error <= 5.0e-14, (
            f"{sol.preset.name}: Clenshaw error {sol.max_clenshaw_error:.3e} > 5e-14"
        )
        assert abs(sol.fp_sample[0]) <= 1.0e-15
        assert abs(sol.fp_sample[-1] - 1.0) <= 1.0e-14
        assert abs(sol.g_sample[-1] - 1.0) <= 1.0e-14

        if abs(sol.preset.prandtl - 1.0) <= 1.0e-12:
            ec_half = 0.5 * (GAMMA_BL - 1.0) * (sol.preset.mach_inf**2)
            if sol.preset.wall_bc == WALL_ADIABATIC:
                g_cb = 1.0 + ec_half * (1.0 - sol.fp_sample**2)
            else:
                gw = sol.preset.t_wall_ratio
                g_cb = gw + (1.0 - gw + ec_half) * sol.fp_sample - ec_half * (sol.fp_sample**2)
            cb_err = float(np.max(np.abs(sol.g_sample - g_cb)))
            assert cb_err <= 1.0e-13, f"{sol.preset.name}: Crocco-Busemann error {cb_err:.3e} > 1e-13"


def test_fortran_clenshaw_vs_python_dop853_across_rotated_3d_frames(tmp_path: Path) -> None:
    """Verify compiled `amos_ode_bl` matches direct Python DOP853 integration to `<= 5e-14` across 3-D frames."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    assert penf_dir.is_dir()

    solutions = [solve_compressible_bl_bvp(pr) for pr in BL_PRESET_CATALOG]
    sol_by_id = {s.preset.mode_id: s for s in solutions}

    n_per_mode = 24
    n_total = len(solutions) * n_per_mode
    rng = np.random.default_rng(20261220)

    # Columns: x, y, z, cx, cy, cz, alpha, beta
    rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    modes_arr = np.zeros(n_total, dtype=np.int32)
    idx = 0
    for sol in solutions:
        for _ in range(n_per_mode):
            alpha = float(rng.uniform(-1.2, 1.2))
            beta = float(rng.uniform(-0.9, 0.9))
            cx, cy, cz = (float(v) for v in rng.uniform(-0.3, 0.3, size=3))
            ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
            cb, sb = float(np.cos(beta)), float(np.sin(beta))
            e_s = np.array([ca * cb, sa, ca * sb])
            e_n = np.array([-sa * cb, ca, -sa * sb])
            e_b = np.array([-sb, 0.0, cb])
            ds = float(rng.uniform(-0.4, 1.2))
            dn = float(rng.uniform(0.0, 0.25))
            db = float(rng.uniform(-0.8, 0.8))
            pt = np.array([cx, cy, cz]) + ds * e_s + dn * e_n + db * e_b
            rows.append((float(pt[0]), float(pt[1]), float(pt[2]), cx, cy, cz, alpha, beta))
            modes_arr[idx] = sol.preset.mode_id
            idx += 1

    geom_in = np.array(rows, dtype=np.float64)
    in_bin = tmp_path / "bl_in.bin"
    out_bin = tmp_path / "bl_out.bin"
    with in_bin.open("wb") as fh:
        fh.write(geom_in.tobytes(order="C"))
        fh.write(modes_arr.tobytes(order="C"))

    driver_f90 = tmp_path / "bl_parity_driver.F90"
    driver_f90.write_text(
        "\n".join(
            [
                "program bl_parity_driver",
                "use amos, only : I4P, R8P, AMOS_NV_NS, amos_params_t, amos_default_params, &",
                "                 amos_ode_bl_primitive, amos_ode_bl_state",
                "implicit none",
                f"integer(I4P), parameter :: N_PTS = {n_total}_I4P",
                "real(R8P)           :: geom(8, N_PTS), prim_out(6, N_PTS), q_out(AMOS_NV_NS, N_PTS)",
                "integer(I4P)        :: modes(N_PTS), i, u_io",
                "type(amos_params_t) :: params",
                "character(len=512)  :: f_in, f_out",
                "call get_command_argument(1, f_in)",
                "call get_command_argument(2, f_out)",
                "open(newunit=u_io, file=trim(f_in), access='stream', form='unformatted', status='old')",
                "read(u_io) geom",
                "read(u_io) modes",
                "close(u_io)",
                "do i = 1_I4P, N_PTS",
                "   params           = amos_default_params()",
                "   params%lx        = 1.2_R8P",
                "   params%re_inf    = 8.0e3_R8P",
                "   params%r_gas     = 1.0_R8P",
                "   params%t_ref     = 1.1_R8P",
                "   params%cx        = geom(4, i)",
                "   params%cy        = geom(5, i)",
                "   params%cz        = geom(6, i)",
                "   params%alpha_rot = geom(7, i)",
                "   params%beta_rot  = geom(8, i)",
                "   params%mode_id   = modes(i)",
                "   if (modes(i) == 1_I4P) then",
                "      params%mach_inf = 0.5_R8P",
                "      params%visc_law = 1_I4P",
                "      params%wall_bc  = 1_I4P",
                "      params%prandtl  = 0.71_R8P",
                "   endif",
                "   call amos_ode_bl_primitive(geom(1, i), geom(2, i), geom(3, i), params, &",
                "      prim_out(1, i), prim_out(2, i), prim_out(3, i), prim_out(4, i), prim_out(5, i), prim_out(6, i))",
                "   call amos_ode_bl_state(geom(1, i), geom(2, i), geom(3, i), params, q_out(:, i))",
                "enddo",
                "open(newunit=u_io, file=trim(f_out), access='stream', form='unformatted', status='replace')",
                "write(u_io) prim_out",
                "write(u_io) q_out",
                "close(u_io)",
                "endprogram bl_parity_driver",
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
    exe = tmp_path / "bl_parity_driver"
    cmd = [gfortran, "-O3", "-std=f2018", f"-J{tmp_path}", "-o", str(exe), *[str(s) for s in sources]]
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    prim_f90 = raw[: 6 * n_total].reshape((n_total, 6))
    q_f90 = raw[6 * n_total :].reshape((n_total, 5))

    max_prim_err = 0.0
    max_q_err = 0.0
    for i in range(n_total):
        x, y, z, cx, cy, cz, alpha, beta = (float(v) for v in geom_in[i])
        sol = sol_by_id[int(modes_arr[i])]
        prim_py, q_py = eval_tilted_bl_python(
            x=x,
            y=y,
            z=z,
            sol=sol,
            cx=cx,
            cy=cy,
            cz=cz,
            alpha=alpha,
            beta=beta,
            lx=1.2,
            re_inf=8.0e3,
            r_gas=1.0,
            t_ref=1.1,
        )
        p_scale = max(1.0, float(np.max(np.abs(prim_py))))
        q_scale = max(1.0, float(np.max(np.abs(q_py))))
        max_prim_err = max(max_prim_err, float(np.max(np.abs(prim_f90[i] - prim_py))) / p_scale)
        max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[i] - q_py))) / q_scale)

    assert max_prim_err <= 5.0e-14, f"Tilted BL primitive parity {max_prim_err:.3e} > 5e-14"
    assert max_q_err <= 5.0e-14, f"Tilted BL conservative parity {max_q_err:.3e} > 5e-14"


def test_tilted_compressible_bl_gate_spec() -> None:
    """Verify `python/gates/flume/tilted_compressible_bl.toml` conforms to Comparator schema."""
    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "flume" / "tilted_compressible_bl.toml")
    assert spec.gate_id == "flume.tilted_compressible_bl"
    assert spec.tier_kind == "V2"
    assert spec.expected_assertions == 3
