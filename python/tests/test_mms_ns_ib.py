"""Tests for Step 2.1: curved 3-D level-set Navier-Stokes MMS (`amos_levelsets`, `amos_mms_ns_ib`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.codegen.mms_ns_ib import (
    VISC_CONSTANT,
    VISC_POWER,
    VISC_SUTHERLAND,
    WALL_ADIABATIC,
    WALL_ISOTHERMAL,
    NsIbParams,
    eval_mms_ns_ib_mpmath,
    exact_sphere_loads_python,
)
from amos_vv.codegen.registry import fortran_library_sources
from amos_vv.harness.runner import evaluate_gate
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
    assert found is not None, "gfortran required for Fortran-Python parity test"
    return found, env


def _compile_f90_driver(tmp_path: Path, driver_src: str, exe_name: str) -> tuple[Path, dict[str, str]]:
    """Compile a standalone Fortran driver against PENF and all `src/lib/*.F90` modules."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    assert penf_dir.is_dir(), f"PENF missing at {penf_dir}"

    driver_f90 = tmp_path / f"{exe_name}.F90"
    driver_f90.write_text(driver_src, encoding="utf-8")
    sources = [
        penf_dir / "penf_global_parameters_variables.F90",
        penf_dir / "penf_b_size.F90",
        penf_dir / "penf_stringify.F90",
        penf_dir / "penf_allocatable_memory.F90",
        penf_dir / "penf.F90",
        *fortran_library_sources(REPO_ROOT),
        driver_f90,
    ]
    exe = tmp_path / exe_name
    cmd = [gfortran, "-O3", "-std=f2018", f"-J{tmp_path}", "-o", str(exe), *[str(s) for s in sources]]
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    return exe, env


def test_1000_surface_points_no_slip_and_adiabatic_bc(tmp_path: Path) -> None:
    """Verify `|u| <= 1e-15` and adiabatic `|grad(T).n| <= 1e-15` on 1,000 surface points on `phi = 0`."""
    n_surf = 1000
    idx = np.arange(1, n_surf + 1, dtype=np.float64)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    mu_z = 1.0 - (2.0 * (idx - 0.5)) / float(n_surf)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - mu_z * mu_z))
    az = (idx - 1.0) * golden

    cx, cy, cz = 0.11, -0.06, 0.04
    a, b, c = 0.58, 0.43, 0.36
    surf_pts = np.column_stack(
        [
            cx + a * r_xy * np.cos(az),
            cy + b * r_xy * np.sin(az),
            cz + c * mu_z,
        ]
    ).astype(np.float64)

    in_bin = tmp_path / "surf_in.bin"
    out_bin = tmp_path / "surf_out.bin"
    in_bin.write_bytes(surf_pts.tobytes(order="C"))

    driver = "\n".join(
        [
            "program surf_bc_driver",
            "use amos, only : I4P, R8P, AMOS_VISC_SUTHERLAND, AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC, &",
            "                 amos_params_t, amos_default_params, amos_mms_ns_ib_primitive, &",
            "                 amos_mms_ns_ib_surface_traction",
            "implicit none",
            f"integer(I4P), parameter :: N_PTS = {n_surf}_I4P",
            "real(R8P)           :: pts(3, N_PTS), res(5, N_PTS)",
            "real(R8P)           :: rho, u, v, w, p, temp, ps, tau_n(3), dtn",
            "type(amos_params_t) :: params",
            "integer(I4P)        :: i, u_io",
            "character(len=512)  :: f_in, f_out",
            "call get_command_argument(1, f_in)",
            "call get_command_argument(2, f_out)",
            "open(newunit=u_io, file=trim(f_in), access='stream', form='unformatted', status='old')",
            "read(u_io) pts",
            "close(u_io)",
            "params          = amos_default_params()",
            "params%cx       = 0.11_R8P",
            "params%cy       = -0.06_R8P",
            "params%cz       = 0.04_R8P",
            "params%geom_a   = 0.58_R8P",
            "params%geom_b   = 0.43_R8P",
            "params%geom_c   = 0.36_R8P",
            "params%t_wall   = 1.30_R8P",
            "params%visc_law = AMOS_VISC_SUTHERLAND",
            "do i = 1_I4P, N_PTS",
            "   params%wall_bc = AMOS_WALL_ISOTHERMAL",
            "   call amos_mms_ns_ib_primitive(pts(1, i), pts(2, i), pts(3, i), 0.27_R8P, params, &",
            "                                 rho, u, v, w, p, temp)",
            "   res(1, i) = max(abs(u), max(abs(v), abs(w)))",
            "   res(2, i) = abs(temp - params%t_wall)",
            "   params%wall_bc = AMOS_WALL_ADIABATIC",
            "   call amos_mms_ns_ib_primitive(pts(1, i), pts(2, i), pts(3, i), 0.27_R8P, params, &",
            "                                 rho, u, v, w, p, temp)",
            "   call amos_mms_ns_ib_surface_traction(pts(1, i), pts(2, i), pts(3, i), 0.27_R8P, params, &",
            "                                        ps, tau_n, dtn)",
            "   res(3, i) = max(abs(u), max(abs(v), abs(w)))",
            "   res(4, i) = abs(temp - params%t_wall)",
            "   res(5, i) = abs(dtn)",
            "enddo",
            "open(newunit=u_io, file=trim(f_out), access='stream', form='unformatted', status='replace')",
            "write(u_io) res",
            "close(u_io)",
            "endprogram surf_bc_driver",
            "",
        ]
    )
    exe, env = _compile_f90_driver(tmp_path, driver, "surf_bc_driver")
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    res = np.fromfile(out_bin, dtype=np.float64).reshape((n_surf, 5))
    assert float(np.max(res[:, 0])) <= 1.0e-15, f"Isothermal |u| on phi=0: {np.max(res[:, 0]):.3e}"
    assert float(np.max(res[:, 1])) <= 1.0e-15, f"Isothermal |T - Tw| on phi=0: {np.max(res[:, 1]):.3e}"
    assert float(np.max(res[:, 2])) <= 1.0e-15, f"Adiabatic |u| on phi=0: {np.max(res[:, 2]):.3e}"
    assert float(np.max(res[:, 3])) <= 1.0e-15, f"Adiabatic |T - Tw| on phi=0: {np.max(res[:, 3]):.3e}"
    assert float(np.max(res[:, 4])) <= 1.0e-15, f"Adiabatic |grad(T).n| on phi=0: {np.max(res[:, 4]):.3e}"


def test_gauss_legendre_surface_quadrature_matches_closed_form_loads(tmp_path: Path) -> None:
    """Verify 32x64 Gauss-Legendre S^2 quadrature matches closed-form `C_dp, C_dv, Nu` to `<= 1e-13`."""
    n_mu, n_ph = 32, 64
    mu_nodes, mu_weights = leggauss(n_mu)
    ph_xi, ph_w_unit = leggauss(n_ph)
    ph_nodes = np.pi * (ph_xi + 1.0)
    ph_weights = np.pi * ph_w_unit

    r_rad = 0.44
    cx, cy, cz = -0.07, 0.13, -0.05
    t_eval = 0.31

    pts_list: list[tuple[float, float, float, float, float]] = []
    for mu_val, w_mu in zip(mu_nodes, mu_weights, strict=True):
        sin_th = float(np.sqrt(max(0.0, 1.0 - mu_val * mu_val)))
        for ph_val, w_ph in zip(ph_nodes, ph_weights, strict=True):
            nx = sin_th * float(np.cos(ph_val))
            ny = sin_th * float(np.sin(ph_val))
            nz = float(mu_val)
            ds = (r_rad * r_rad) * float(w_mu) * float(w_ph)
            pts_list.append((cx + r_rad * nx, cy + r_rad * ny, cz + r_rad * nz, nx, ds))

    q_arr = np.array(pts_list, dtype=np.float64)
    n_q = q_arr.shape[0]
    in_bin = tmp_path / "quad_in.bin"
    out_bin = tmp_path / "quad_out.bin"
    in_bin.write_bytes(q_arr[:, :3].tobytes(order="C"))

    driver = "\n".join(
        [
            "program quad_loads_driver",
            "use amos, only : I4P, R8P, amos_params_t, amos_default_params, &",
            "                 amos_mms_ns_ib_surface_traction, amos_mms_ns_ib_exact_sphere_loads",
            "implicit none",
            f"integer(I4P), parameter :: N_Q = {n_q}_I4P",
            "real(R8P)           :: xyz(3, N_Q), tractions(3, N_Q, 6), exact_loads(3, 6)",
            "real(R8P)           :: ps, tau_n(3), dtn",
            "type(amos_params_t) :: params",
            "integer(I4P)        :: iq, law, bc, cid, u_io",
            "character(len=512)  :: f_in, f_out",
            "call get_command_argument(1, f_in)",
            "call get_command_argument(2, f_out)",
            "open(newunit=u_io, file=trim(f_in), access='stream', form='unformatted', status='old')",
            "read(u_io) xyz",
            "close(u_io)",
            "cid = 0_I4P",
            "do law = 0_I4P, 2_I4P",
            "   do bc = 0_I4P, 1_I4P",
            "      cid              = cid + 1_I4P",
            "      params           = amos_default_params()",
            "      params%cx        = -0.07_R8P",
            "      params%cy        = 0.13_R8P",
            "      params%cz        = -0.05_R8P",
            "      params%geom_a    = 0.44_R8P",
            "      params%geom_b    = 0.44_R8P",
            "      params%geom_c    = 0.44_R8P",
            "      params%t_wall    = 1.25_R8P",
            "      params%zeta_bulk = 3.5e-3_R8P",
            "      params%visc_law  = law",
            "      params%wall_bc   = bc",
            "      call amos_mms_ns_ib_exact_sphere_loads(0.31_R8P, params, &",
            "         exact_loads(1, cid), exact_loads(2, cid), exact_loads(3, cid))",
            "      do iq = 1_I4P, N_Q",
            "         call amos_mms_ns_ib_surface_traction(xyz(1, iq), xyz(2, iq), xyz(3, iq), 0.31_R8P, params, &",
            "                                              ps, tau_n, dtn)",
            "         tractions(1, iq, cid) = ps",
            "         tractions(2, iq, cid) = tau_n(1)",
            "         tractions(3, iq, cid) = dtn",
            "      enddo",
            "   enddo",
            "enddo",
            "open(newunit=u_io, file=trim(f_out), access='stream', form='unformatted', status='replace')",
            "write(u_io) tractions",
            "write(u_io) exact_loads",
            "close(u_io)",
            "endprogram quad_loads_driver",
            "",
        ]
    )
    exe, env = _compile_f90_driver(tmp_path, driver, "quad_loads_driver")
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    n_trac = 3 * n_q * 6
    tractions = raw[:n_trac].reshape((6, n_q, 3))
    exact_f90 = raw[n_trac:].reshape((6, 3))

    nx_vec = q_arr[:, 3]
    ds_vec = q_arr[:, 4]
    cid = 0
    for law in (VISC_CONSTANT, VISC_SUTHERLAND, VISC_POWER):
        for bc in (WALL_ISOTHERMAL, WALL_ADIABATIC):
            p_py = NsIbParams(
                cx=cx,
                cy=cy,
                cz=cz,
                geom_a=r_rad,
                geom_b=r_rad,
                geom_c=r_rad,
                t_wall=1.25,
                zeta_bulk=3.5e-3,
                visc_law=law,
                wall_bc=bc,
            )
            cdp_py, cdv_py, nu_py = exact_sphere_loads_python(t_eval, p_py)
            cdp_f90, cdv_f90, nu_f90 = exact_f90[cid]

            f_px = float(np.sum((-tractions[cid, :, 0] * nx_vec) * ds_vec))
            f_vx = float(np.sum(tractions[cid, :, 1] * ds_vec))
            q_int = float(np.sum(tractions[cid, :, 2] * ds_vec))
            cdp_num = f_px / (0.5 * np.pi * r_rad * r_rad)
            cdv_num = f_vx / (0.5 * np.pi * r_rad * r_rad)
            nu_num = q_int / (2.0 * np.pi * r_rad * 1.25)

            assert abs(cdp_num - cdp_py) <= 1.0e-13
            assert abs(cdv_num - cdv_py) <= 1.0e-13
            assert abs(nu_num - nu_py) <= 1.0e-13
            assert abs(cdp_f90 - cdp_py) <= 1.0e-14
            assert abs(cdv_f90 - cdv_py) <= 1.0e-14
            assert abs(nu_f90 - nu_py) <= 1.0e-14
            cid += 1


def test_fortran_vs_mpmath_curved_ib_parity(tmp_path: Path) -> None:
    """Verify compiled Fortran state and PDE source match 45-dps `mpmath` flux divergence to `<= 1e-13`."""
    n_pts = 240
    rng = np.random.default_rng(20261219)
    pts = rng.uniform(low=[-1.4, -1.3, -1.2, 0.0], high=[1.5, 1.4, 1.3, 1.0], size=(n_pts, 4)).astype(np.float64)
    laws = np.array([VISC_CONSTANT, VISC_SUTHERLAND, VISC_POWER], dtype=np.int32)[np.arange(n_pts) % 3]
    bcs = np.array([WALL_ISOTHERMAL, WALL_ADIABATIC], dtype=np.int32)[(np.arange(n_pts) // 3) % 2]

    in_bin = tmp_path / "ib_pts_in.bin"
    out_bin = tmp_path / "ib_pts_out.bin"
    with in_bin.open("wb") as fh:
        fh.write(pts.tobytes(order="C"))
        fh.write(laws.tobytes(order="C"))
        fh.write(bcs.tobytes(order="C"))

    driver = "\n".join(
        [
            "program ib_mpmath_driver",
            "use amos, only : I4P, R8P, AMOS_NV_NS, amos_params_t, amos_default_params, &",
            "                 amos_mms_ns_ib_state, amos_mms_ns_ib_source",
            "implicit none",
            f"integer(I4P), parameter :: N_PTS = {n_pts}_I4P",
            "real(R8P)           :: pts(4, N_PTS), q_out(AMOS_NV_NS, N_PTS), s_out(AMOS_NV_NS, N_PTS)",
            "integer(I4P)        :: laws(N_PTS), bcs(N_PTS), i, u_io",
            "type(amos_params_t) :: params",
            "character(len=512)  :: f_in, f_out",
            "call get_command_argument(1, f_in)",
            "call get_command_argument(2, f_out)",
            "open(newunit=u_io, file=trim(f_in), access='stream', form='unformatted', status='old')",
            "read(u_io) pts",
            "read(u_io) laws",
            "read(u_io) bcs",
            "close(u_io)",
            "params           = amos_default_params()",
            "params%cx        = 0.08_R8P",
            "params%cy        = -0.05_R8P",
            "params%cz        = 0.03_R8P",
            "params%geom_a    = 0.55_R8P",
            "params%geom_b    = 0.42_R8P",
            "params%geom_c    = 0.38_R8P",
            "params%t_wall    = 1.20_R8P",
            "params%zeta_bulk = 2.0e-3_R8P",
            "do i = 1_I4P, N_PTS",
            "   params%visc_law = laws(i)",
            "   params%wall_bc  = bcs(i)",
            "   call amos_mms_ns_ib_state(pts(1, i), pts(2, i), pts(3, i), pts(4, i), params, q_out(:, i))",
            "   call amos_mms_ns_ib_source(pts(1, i), pts(2, i), pts(3, i), pts(4, i), params, s_out(:, i))",
            "enddo",
            "open(newunit=u_io, file=trim(f_out), access='stream', form='unformatted', status='replace')",
            "write(u_io) q_out",
            "write(u_io) s_out",
            "close(u_io)",
            "endprogram ib_mpmath_driver",
            "",
        ]
    )
    exe, env = _compile_f90_driver(tmp_path, driver, "ib_mpmath_driver")
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    q_f90 = raw[: 5 * n_pts].reshape((n_pts, 5))
    s_f90 = raw[5 * n_pts :].reshape((n_pts, 5))

    max_q_err = 0.0
    max_s_err = 0.0
    for i in range(n_pts):
        p_cfg = NsIbParams(
            cx=0.08,
            cy=-0.05,
            cz=0.03,
            geom_a=0.55,
            geom_b=0.42,
            geom_c=0.38,
            t_wall=1.20,
            zeta_bulk=2.0e-3,
            visc_law=int(laws[i]),
            wall_bc=int(bcs[i]),
        )
        xv, yv, zv, tv = (repr(float(v)) for v in pts[i])
        q_mp, s_mp = eval_mms_ns_ib_mpmath(xv, yv, zv, tv, params=p_cfg, dps=45)
        q_ref = np.array([float(v) for v in q_mp], dtype=np.float64)
        s_ref = np.array([float(v) for v in s_mp], dtype=np.float64)
        max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[i] - q_ref))))
        max_s_err = max(max_s_err, float(np.max(np.abs(s_f90[i] - s_ref))))

    assert max_q_err <= 1.0e-13, f"Curved IB state parity exceeded 1e-13: {max_q_err:.3e}"
    assert max_s_err <= 1.0e-13, f"Curved IB source parity exceeded 1e-13: {max_s_err:.3e}"


def test_mms_ns_sphere_gate_spec_and_synthetic_ladder(tmp_path: Path) -> None:
    """Verify `python/gates/flume/mms_ns_sphere.toml` parses cleanly and passes on a 2-level AMR ladder."""
    spec_path = REPO_ROOT / "python" / "gates" / "flume" / "mms_ns_sphere.toml"
    spec = load_gate_spec(spec_path)
    assert spec.gate_id == "flume.mms_ns_sphere"
    assert spec.tier_kind == "V1"
    assert spec.expected_assertions == 3

    scale = 2.4
    blocks_spec = [(orig * scale, blen * scale, lvl) for orig, blen, lvl in build_synthetic_2level_octree_64()]

    def _ib_planter(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, dxyz: np.ndarray, level: int
    ) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        w_tol = 2.0 * h - 1.0e-12
        tx, ty, tz = xx / 0.5, yy / 0.5, zz / 0.5
        r2 = tx * tx + ty * ty + tz * tz
        phi = r2 - 1.0
        env = 1.0 / (1.0 + 0.5 * r2)
        u_ex = phi * (env * env) * (1.0 + 0.25 * ty - 0.2 * tz)

        pmin = phi.copy()
        pmax = phi.copy()
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    if sx == 0 and sy == 0 and sz == 0:
                        continue
                    po = (
                        ((xx + 2.0 * sx * h) / 0.5) ** 2
                        + ((yy + 2.0 * sy * h) / 0.5) ** 2
                        + ((zz + 2.0 * sz * h) / 0.5) ** 2
                        - 1.0
                    )
                    np.minimum(pmin, po, out=pmin)
                    np.maximum(pmax, po, out=pmax)
        in_ib = (phi >= 0.0) & (pmin <= 0.0) & (pmax >= 0.0)

        bx, bz = 1.5 * scale, 2.0 * scale
        seam_xy = 0.5 * scale
        in_bc = (
            ((xx + bx) <= w_tol)
            | ((bx - xx) <= w_tol)
            | ((yy + bx) <= w_tol)
            | ((bx - yy) <= w_tol)
            | ((zz + bz) <= w_tol)
            | ((bz - zz) <= w_tol)
        )
        in_seam = ((np.abs(np.abs(xx) - seam_xy) <= w_tol) & (np.abs(yy) <= seam_xy + w_tol)) | (
            (np.abs(np.abs(yy) - seam_xy) <= w_tol) & (np.abs(xx) <= seam_xy + w_tol)
        )

        fluid = phi >= 0.0
        ib_zone = fluid & in_ib
        bc_zone = fluid & (~ib_zone) & in_bc
        seam_zone = fluid & (~ib_zone) & (~bc_zone) & in_seam
        bulk_zone = fluid & (~ib_zone) & (~bc_zone) & (~seam_zone)

        h_seam = h * float(2**level)
        err = np.zeros_like(u_ex)
        err[bulk_zone] = 0.05 * (h**4)
        err[seam_zone] = 0.04 * (h_seam**2)
        err[ib_zone] = 0.06 * (h**2)
        err[bc_zone] = 0.03 * (h**3)
        return {"u": u_ex + err, "phi": phi}

    run_dirs: list[Path] = []
    for n_cells in (8, 12, 16):
        rdir = tmp_path / f"sphere_n{n_cells}"
        write_synthetic_adam_run(
            rdir,
            blocks_spec,
            cells_per_axis=n_cells,
            field_fn=_ib_planter,
            n_ranks=2,
            emin=(-1.5 * scale, -1.5 * scale, -2.0 * scale),
            emax=(1.5 * scale, 1.5 * scale, 2.0 * scale),
        )
        run_dirs.append(rdir)

    cert = evaluate_gate(amos_repo=REPO_ROOT, spec=spec, run_dirs=run_dirs, require_sealed=False)
    assert cert.verdict == "PASS"
    assert all(out.passed for out in cert.outcomes)
