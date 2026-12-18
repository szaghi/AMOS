"""Tests for Step 4.3: noiseless quiet-start cold Whistler, two-stream, and Weibel deterministic PIC oracles."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io.synthetic import write_synthetic_adam_run
from amos_vv.cli import main as cli_main
from amos_vv.codegen.registry import fortran_library_sources
from amos_vv.exact.cold_plasma_beams import (
    PIC_COLD_TWO_STREAM,
    PIC_COLD_WEIBEL,
    PIC_COLD_WHISTLER,
    PicColdParams,
    quiet_beam_density_perturbation_python,
    quiet_beam_particle_python,
    quiet_beam_state_python,
    render_pic_cold_module,
    solve_two_stream_gamma,
    solve_weibel_gamma,
    solve_whistler_omega,
    whistler_particle_python,
    whistler_state_python,
)
from amos_vv.exact.em_coils_mie import em_frame_3d
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec
from amos_vv.observables.pic_kinetics import (
    compute_pic_particle_moments,
    compute_vlasov_maxwell_energy_drift,
    extract_amr_pic_field_observables,
    fit_complex_exponential_mode,
    fit_energy_growth_rate,
    run_pic_kinetics_self_test,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
W8 = ((1, 0.8), (2, -0.2), (3, 4.0 / 105.0), (4, -1.0 / 280.0))


def _locate_gfortran() -> tuple[str, dict[str, str]]:
    """Locate gfortran and construct runtime `LD_LIBRARY_PATH` environment."""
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


def test_whistler_nonlinear_maxwell_lorentz_pde_and_lagrangian_particles() -> None:
    """Verify finite-amplitude (`B_w = 0.85 B_0`) 3-D Whistler satisfies Maxwell + Lorentz PDEs to `<= 1e-14`."""
    params = PicColdParams(
        amp=0.85,
        eps0=1.15,
        mu0_em=0.88,
        q_charge=-1.25,
        m_mass=0.9,
        omega_pe=1.7,
        omega_ce=2.4,
        lx=6.0,
        cx=0.05,
        cy=-0.08,
        cz=0.12,
        alpha_rot=0.51,
        beta_rot=0.67,
        mode_id=PIC_COLD_WHISTLER,
    )
    assert solve_whistler_omega(0.0, params) == (0.0, 0.0)
    for k_val in np.geomspace(0.05, 30.0, 40):
        om, res = solve_whistler_omega(float(k_val), params)
        assert 0.0 < om < params.omega_ce
        assert res <= 1.0e-15
        # Verify relative root error |P(omega)| / (|P'(omega)| * omega) <= 1e-15 across all 3 decades of k
        c2_em = 1.0 / (params.eps0 * params.mu0_em)
        p_val = (om - params.omega_ce) * (om * om - c2_em * float(k_val) ** 2) - (params.omega_pe**2) * om
        dp_val = (3.0 * om - 2.0 * params.omega_ce) * om - (c2_em * float(k_val) ** 2 + params.omega_pe**2)
        assert abs(p_val) / (abs(dp_val) * om) <= 1.0e-15

    x0, y0, z0, t0 = 0.27, -0.19, 0.36, 0.48
    h_fd = 2.0e-2
    q0, j0, v0 = whistler_state_python(x0, y0, z0, t0, params)

    dq_dx = np.zeros((6, 3), dtype=np.float64)
    dv_dx = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
        for m_step, w_coef in W8:
            delta = [0.0, 0.0, 0.0]
            delta[ax] = float(m_step) * h_fd
            qp, _, vp = whistler_state_python(x0 + delta[0], y0 + delta[1], z0 + delta[2], t0, params)
            qm, _, vm = whistler_state_python(x0 - delta[0], y0 - delta[1], z0 - delta[2], t0, params)
            dq_dx[:, ax] += w_coef * (qp - qm) / h_fd
            dv_dx[:, ax] += w_coef * (vp - vm) / h_fd

    dq_dt = np.zeros(6, dtype=np.float64)
    dv_dt = np.zeros(3, dtype=np.float64)
    for m_step, w_coef in W8:
        dt_s = float(m_step) * h_fd
        qp, _, vp = whistler_state_python(x0, y0, z0, t0 + dt_s, params)
        qm, _, vm = whistler_state_python(x0, y0, z0, t0 - dt_s, params)
        dq_dt += w_coef * (qp - qm) / h_fd
        dv_dt += w_coef * (vp - vm) / h_fd

    e0 = q0[:3] / params.eps0
    b0 = q0[3:]
    curl_e = (
        np.array(
            [dq_dx[2, 1] - dq_dx[1, 2], dq_dx[0, 2] - dq_dx[2, 0], dq_dx[1, 0] - dq_dx[0, 1]],
            dtype=np.float64,
        )
        / params.eps0
    )
    curl_b = np.array([dq_dx[5, 1] - dq_dx[4, 2], dq_dx[3, 2] - dq_dx[5, 0], dq_dx[4, 0] - dq_dx[3, 1]])
    div_d = float(dq_dx[0, 0] + dq_dx[1, 1] + dq_dx[2, 2])
    div_b = float(dq_dx[3, 0] + dq_dx[4, 1] + dq_dx[5, 2])

    faraday_res = dq_dt[3:] + curl_e
    ampere_res = curl_b - params.mu0_em * dq_dt[:3] - params.mu0_em * j0
    adv_v = dv_dx @ v0
    lorentz_res = dv_dt + adv_v - (params.q_charge / params.m_mass) * (e0 + np.cross(v0, b0))

    k_wh = 2.0 * np.pi / params.lx
    assert float(np.max(np.abs(faraday_res))) / max(1.0, float(np.sum(np.abs(dq_dt[3:])))) <= 1.0e-14
    assert float(np.max(np.abs(ampere_res))) / max(1.0, float(np.sum(np.abs(curl_b)))) <= 1.0e-14
    assert abs(div_d) / max(1.0, k_wh * float(np.sum(np.abs(q0[:3])))) <= 1.0e-14
    assert abs(div_b) / max(1.0, k_wh * float(np.sum(np.abs(b0)))) <= 1.0e-14
    assert float(np.max(np.abs(lorentz_res))) / max(1.0, float(np.sum(np.abs(dv_dt)))) <= 1.0e-14

    # Check exact Lagrangian trajectory (tiny t near 0 + finite t)
    xp_init = np.array([0.14, -0.22, 0.31], dtype=np.float64)
    xp_tiny, vp_tiny = whistler_particle_python(xp_init, 1.0e-9, params)
    _, _, v_eul_tiny = whistler_state_python(float(xp_tiny[0]), float(xp_tiny[1]), float(xp_tiny[2]), 1.0e-9, params)
    assert float(np.max(np.abs(vp_tiny - v_eul_tiny))) / max(1.0, float(np.sum(np.abs(vp_tiny)))) <= 1.0e-15

    xp_t, vp_t = whistler_particle_python(xp_init, t0, params)
    q_p, _, v_eul = whistler_state_python(float(xp_t[0]), float(xp_t[1]), float(xp_t[2]), t0, params)
    dxp_dt = np.zeros(3, dtype=np.float64)
    dvp_dt = np.zeros(3, dtype=np.float64)
    for m_step, w_coef in W8:
        dt_s = float(m_step) * h_fd
        xpp, vpp = whistler_particle_python(xp_init, t0 + dt_s, params)
        xpm, vpm = whistler_particle_python(xp_init, t0 - dt_s, params)
        dxp_dt += w_coef * (xpp - xpm) / h_fd
        dvp_dt += w_coef * (vpp - vpm) / h_fd

    f_lor = (params.q_charge / params.m_mass) * (q_p[:3] / params.eps0 + np.cross(vp_t, q_p[3:]))
    assert float(np.max(np.abs(vp_t - v_eul))) / max(1.0, float(np.sum(np.abs(vp_t)))) <= 1.0e-15
    assert float(np.max(np.abs(dxp_dt - vp_t))) / max(1.0, float(np.sum(np.abs(vp_t)))) <= 1.0e-14
    assert float(np.max(np.abs(dvp_dt - f_lor))) / max(1.0, float(np.sum(np.abs(f_lor)))) <= 1.0e-14
    assert quiet_beam_density_perturbation_python(x0, y0, z0, 1, t0, params) == 0.0


def test_two_stream_and_weibel_dispersion_and_quiet_start_maxwell_closure() -> None:
    """Verify two-stream and Weibel dispersion roots (`|D| <= 1e-14`), Gauss law `div(D) == rho`, and Maxwell curls."""
    p_ts = PicColdParams(
        amp=1.0e-3,
        eps0=1.1,
        mu0_em=0.95,
        q_charge=-1.2,
        m_mass=0.85,
        omega_pe=1.8,
        mach_inf=0.16,
        lx=1.4,
        alpha_rot=0.33,
        beta_rot=0.47,
        mode_id=PIC_COLD_TWO_STREAM,
    )
    c_em = 1.0 / float(np.sqrt(p_ts.eps0 * p_ts.mu0_em))
    v_d_ts = p_ts.mach_inf * c_em
    k_cut = p_ts.omega_pe / v_d_ts
    assert solve_two_stream_gamma(0.0, p_ts) == (0.0, 0.0)
    assert solve_two_stream_gamma(1.05 * k_cut, p_ts) == (0.0, 0.0)

    # Check maximum two-stream growth rate gamma_max = omega_pe / (2 * sqrt(2)) at k * v_d = sqrt(3/8) * omega_pe
    k_opt = float(np.sqrt(3.0 / 8.0)) * p_ts.omega_pe / v_d_ts
    g_opt, res_opt = solve_two_stream_gamma(k_opt, p_ts)
    assert abs(g_opt - p_ts.omega_pe / (2.0 * float(np.sqrt(2.0)))) <= 1.0e-15
    assert res_opt <= 1.0e-14

    for frac in np.linspace(0.02, 0.98, 35):
        kv_cur = float(frac * k_cut)
        g_ts, res_ts = solve_two_stream_gamma(kv_cur, p_ts)
        assert g_ts > 0.0
        assert res_ts <= 1.0e-14
        if frac >= 0.15:
            kvd_c = kv_cur * v_d_ts
            om_c = 1j * g_ts
            raw_d = abs(
                1.0 - 0.5 * p_ts.omega_pe**2 / (om_c - kvd_c) ** 2 - 0.5 * p_ts.omega_pe**2 / (om_c + kvd_c) ** 2
            )
            assert raw_d <= 1.0e-14

    # Verify Two-Stream Gauss law div(D) == rho and Ampere-Maxwell dD/dt + J == 0
    x0, y0, z0, t0 = 0.21, -0.14, 0.37, 0.35
    h_fd = 3.0e-3
    _q_ts, j_ts = quiet_beam_state_python(x0, y0, z0, t0, p_ts)
    dq_dx = np.zeros((6, 3), dtype=np.float64)
    for ax in range(3):
        for m_step, w_coef in W8:
            d = [0.0, 0.0, 0.0]
            d[ax] = float(m_step) * h_fd
            qp, _ = quiet_beam_state_python(x0 + d[0], y0 + d[1], z0 + d[2], t0, p_ts)
            qm, _ = quiet_beam_state_python(x0 - d[0], y0 - d[1], z0 - d[2], t0, p_ts)
            dq_dx[:, ax] += w_coef * (qp - qm) / h_fd
    dq_dt = np.zeros(6, dtype=np.float64)
    for m_step, w_coef in W8:
        dt_s = float(m_step) * h_fd
        qp, _ = quiet_beam_state_python(x0, y0, z0, t0 + dt_s, p_ts)
        qm, _ = quiet_beam_state_python(x0, y0, z0, t0 - dt_s, p_ts)
        dq_dt += w_coef * (qp - qm) / h_fd

    dn_plus = quiet_beam_density_perturbation_python(x0, y0, z0, 1, t0, p_ts)
    dn_minus = quiet_beam_density_perturbation_python(x0, y0, z0, -1, t0, p_ts)
    rho_ts = p_ts.q_charge * (dn_plus + dn_minus)
    div_d_ts = float(dq_dx[0, 0] + dq_dx[1, 1] + dq_dx[2, 2])
    assert abs(div_d_ts - rho_ts) <= 1.0e-13
    assert float(np.max(np.abs(dq_dt[:3] + j_ts))) <= 1.0e-13

    # Verify Weibel dispersion across k in [0.05, 50], asymptotic saturation gamma -> omega_pe * v_d / c_em, and PDEs
    p_wb = PicColdParams(
        amp=1.0e-3,
        eps0=1.05,
        mu0_em=0.92,
        q_charge=-1.1,
        m_mass=0.95,
        omega_pe=1.6,
        mach_inf=0.25,
        lx=1.2,
        alpha_rot=0.41,
        beta_rot=0.58,
        mode_id=PIC_COLD_WEIBEL,
    )
    assert solve_weibel_gamma(0.0, p_wb) == (0.0, 0.0)
    for k_val in np.geomspace(0.05, 50.0, 40):
        g_wb, res_wb = solve_weibel_gamma(float(k_val), p_wb)
        assert g_wb > 0.0
        assert res_wb <= 1.0e-14
    g_inf, _ = solve_weibel_gamma(1.0e6, p_wb)
    assert abs(g_inf - p_wb.omega_pe * p_wb.mach_inf) / (p_wb.omega_pe * p_wb.mach_inf) <= 1.0e-11

    _q_wb, j_wb = quiet_beam_state_python(x0, y0, z0, t0, p_wb)
    dq_dx_w = np.zeros((6, 3), dtype=np.float64)
    for ax in range(3):
        for m_step, w_coef in W8:
            d = [0.0, 0.0, 0.0]
            d[ax] = float(m_step) * h_fd
            qp, _ = quiet_beam_state_python(x0 + d[0], y0 + d[1], z0 + d[2], t0, p_wb)
            qm, _ = quiet_beam_state_python(x0 - d[0], y0 - d[1], z0 - d[2], t0, p_wb)
            dq_dx_w[:, ax] += w_coef * (qp - qm) / h_fd
    dq_dt_w = np.zeros(6, dtype=np.float64)
    for m_step, w_coef in W8:
        dt_s = float(m_step) * h_fd
        qp, _ = quiet_beam_state_python(x0, y0, z0, t0 + dt_s, p_wb)
        qm, _ = quiet_beam_state_python(x0, y0, z0, t0 - dt_s, p_wb)
        dq_dt_w += w_coef * (qp - qm) / h_fd

    curl_e_w = (
        np.array(
            [dq_dx_w[2, 1] - dq_dx_w[1, 2], dq_dx_w[0, 2] - dq_dx_w[2, 0], dq_dx_w[1, 0] - dq_dx_w[0, 1]],
            dtype=np.float64,
        )
        / p_wb.eps0
    )
    curl_b_w = np.array([dq_dx_w[5, 1] - dq_dx_w[4, 2], dq_dx_w[3, 2] - dq_dx_w[5, 0], dq_dx_w[4, 0] - dq_dx_w[3, 1]])
    rho_wb = p_wb.q_charge * (
        quiet_beam_density_perturbation_python(x0, y0, z0, 1, t0, p_wb)
        + quiet_beam_density_perturbation_python(x0, y0, z0, -1, t0, p_wb)
    )
    assert abs(rho_wb) <= 1.0e-15
    assert float(np.max(np.abs(dq_dt_w[3:] + curl_e_w))) <= 1.0e-14
    assert float(np.max(np.abs(curl_b_w - p_wb.mu0_em * dq_dt_w[:3] - p_wb.mu0_em * j_wb))) <= 1.0e-14

    # Check quiet-start beam particle convective derivative (d/dt + v0 . grad) dx_s == v_{1,s} for TS and Weibel
    h_conv = 8.0e-3
    for p_case in (p_ts, p_wb):
        e1, _e2, e3 = em_frame_3d(p_case.alpha_rot, p_case.beta_rot)
        c_loc = 1.0 / float(np.sqrt(p_case.eps0 * p_case.mu0_em))
        vd_loc = p_case.mach_inf * c_loc
        for bsign in (1, -1):
            v0_beam = float(bsign) * vd_loc * (e3 if p_case.mode_id == PIC_COLD_TWO_STREAM else e1)
            xu0 = np.array([x0, y0, z0], dtype=np.float64)
            xp_c, vp_c = quiet_beam_particle_python(xu0, bsign, t0, p_case)
            _ = xp_c
            v1_c = vp_c - v0_beam
            ddx_dt = np.zeros(3, dtype=np.float64)
            ddx_dconv = np.zeros(3, dtype=np.float64)
            for m_step, w_coef in W8:
                ds = float(m_step) * h_conv
                xpp, _ = quiet_beam_particle_python(xu0, bsign, t0 + ds, p_case)
                xpm, _ = quiet_beam_particle_python(xu0, bsign, t0 - ds, p_case)
                ddx_dt += w_coef * ((xpp - xu0) - (xpm - xu0)) / h_conv
                xsp, _ = quiet_beam_particle_python(xu0 + ds * v0_beam, bsign, t0, p_case)
                xsm, _ = quiet_beam_particle_python(xu0 - ds * v0_beam, bsign, t0, p_case)
                ddx_dconv += w_coef * ((xsp - (xu0 + ds * v0_beam)) - (xsm - (xu0 - ds * v0_beam))) / h_conv
            assert float(np.max(np.abs((ddx_dt + ddx_dconv) - v1_c))) <= 1.0e-14


def test_fortran_python_parity_amos_pic_cold(tmp_path: Path) -> None:
    """Compile generated `src/lib/amos_pic_cold.F90` with `gfortran` and assert `<= 1e-14` parity with Python."""
    committed = (REPO_ROOT / "src" / "lib" / "amos_pic_cold.F90").read_text(encoding="utf-8")
    assert committed == render_pic_cold_module()

    fc, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    penf_sources = [
        penf_dir / "penf_global_parameters_variables.F90",
        penf_dir / "penf_b_size.F90",
        penf_dir / "penf_stringify.F90",
        penf_dir / "penf_allocatable_memory.F90",
        penf_dir / "penf.F90",
    ]
    amos_sources = fortran_library_sources(REPO_ROOT)

    driver = tmp_path / "parity_pic_cold.F90"
    driver.write_text(
        "\n".join(
            [
                "program parity_pic_cold",
                "use iso_fortran_env, only : output_unit",
                "use amos, only : I4P, R_P, AMOS_TWO_PI, AMOS_NV_MAXWELL, &",
                "                 AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL, &",
                "                 amos_params_t, amos_default_params, &",
                "                 amos_pic_whistler_omega, amos_pic_two_stream_gamma, amos_pic_weibel_gamma, &",
                "                 amos_pic_quiet_beam_state, amos_pic_quiet_beam_particle",
                "implicit none",
                "type(amos_params_t) :: p",
                "real(R_P) :: q(AMOS_NV_MAXWELL), jv(3), xu(3), xp(3), vp(3), rate, res, kv",
                "integer(I4P) :: m",
                "p = amos_default_params()",
                "p%amp = 0.35_R_P ; p%eps0 = 1.1_R_P ; p%mu0_em = 0.9_R_P",
                "p%q_charge = -1.2_R_P ; p%m_mass = 0.85_R_P",
                "p%omega_pe = 1.6_R_P ; p%omega_ce = 2.3_R_P ; p%mach_inf = 0.18_R_P ; p%lx = 1.3_R_P",
                "p%cx = 0.05_R_P ; p%cy = -0.04_R_P ; p%cz = 0.09_R_P",
                "p%alpha_rot = 0.42_R_P ; p%beta_rot = 0.59_R_P",
                "kv = AMOS_TWO_PI / p%lx",
                "xu = [ 0.23_R_P, -0.17_R_P, 0.39_R_P ]",
                "do m = 1_I4P, 3_I4P",
                "   p%mode_id = m",
                "   if (m == AMOS_PIC_COLD_WHISTLER) call amos_pic_whistler_omega(kv, p, rate, res)",
                "   if (m == AMOS_PIC_COLD_TWO_STREAM) call amos_pic_two_stream_gamma(kv, p, rate, res)",
                "   if (m == AMOS_PIC_COLD_WEIBEL) call amos_pic_weibel_gamma(kv, p, rate, res)",
                "   call amos_pic_quiet_beam_state(xu(1), xu(2), xu(3), 0.31_R_P, p, q, jv)",
                "   call amos_pic_quiet_beam_particle(xu, -1_I4P, 0.31_R_P, p, xp, vp)",
                "   write(output_unit, '(16(ES25.17E3,1X))') rate, q, jv, xp, vp",
                "enddo",
                "endprogram parity_pic_cold",
                "",
            ]
        ),
        encoding="utf-8",
    )

    exe = tmp_path / "parity_pic_cold"
    cmd = [
        fc,
        "-O2",
        "-cpp",
        "-J",
        str(tmp_path),
        *[str(s) for s in penf_sources],
        *[str(s) for s in amos_sources],
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True, env=env, cwd=tmp_path)
    proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True, env=env, cwd=tmp_path)
    rows = [np.fromstring(line, sep=" ", dtype=np.float64) for line in proc.stdout.strip().splitlines()]
    assert len(rows) == 3

    xu_py = np.array([0.23, -0.17, 0.39], dtype=np.float64)
    kv_py = 2.0 * np.pi / 1.3
    for idx, mode_id in enumerate((PIC_COLD_WHISTLER, PIC_COLD_TWO_STREAM, PIC_COLD_WEIBEL)):
        p_py = PicColdParams(
            amp=0.35,
            eps0=1.1,
            mu0_em=0.9,
            q_charge=-1.2,
            m_mass=0.85,
            omega_pe=1.6,
            omega_ce=2.3,
            mach_inf=0.18,
            lx=1.3,
            cx=0.05,
            cy=-0.04,
            cz=0.09,
            alpha_rot=0.42,
            beta_rot=0.59,
            mode_id=mode_id,
        )
        if mode_id == PIC_COLD_WHISTLER:
            rate_py, _ = solve_whistler_omega(kv_py, p_py)
        elif mode_id == PIC_COLD_TWO_STREAM:
            rate_py, _ = solve_two_stream_gamma(kv_py, p_py)
        else:
            rate_py, _ = solve_weibel_gamma(kv_py, p_py)
        q_py, j_py = quiet_beam_state_python(0.23, -0.17, 0.39, 0.31, p_py)
        xp_py, vp_py = quiet_beam_particle_python(xu_py, -1, 0.31, p_py)
        ref_vec = np.concatenate(([rate_py], q_py, j_py, xp_py, vp_py))
        assert float(np.max(np.abs(rows[idx] - ref_vec))) <= 1.0e-14


def test_pic_kinetics_observables_cli_and_comparator_gate(tmp_path: Path) -> None:
    """Verify `pic_kinetics --self-test`, CLI `--operator pic_kinetics`, and `prism.pic_quiet_whistler_weibel` gate."""
    rep = run_pic_kinetics_self_test()
    assert rep.whistler_omega_error <= 1.0e-14
    assert rep.weibel_gamma_error <= 1.0e-14
    assert rep.p_obs_amr_mode >= 1.95
    assert rep.p_obs_amr_magnetic_energy >= 1.95
    assert rep.max_rank_partition_diff <= 1.0e-14

    assert cli_main(["self-test", "--operator", "pic_kinetics"]) == 0
    from amos_vv.observables.pic_kinetics import main as pk_main

    assert pk_main(["--self-test"]) == 0

    # Windowed mode fit + 8x8 square particle array branch
    t_s = np.linspace(0.0, 4.0, 41, dtype=np.float64)
    tr_s = 0.2 * np.exp((0.35 - 1j * 1.2) * t_s)
    w_fit = fit_complex_exponential_mode(t_s, tr_s, t_window=(0.5, 3.5))
    assert abs(w_fit.gamma - 0.35) <= 1.0e-14
    assert abs(w_fit.omega_r - 1.2) <= 1.0e-14
    assert abs(fit_energy_growth_rate(t_s, np.abs(tr_s) ** 2, t_window=(0.5, 3.5)) - 0.35) <= 1.0e-14

    q8 = np.ones((8, 8), dtype=np.float64)
    mom8 = compute_pic_particle_moments(q8)
    assert mom8.n_macro == 8
    assert compute_vlasov_maxwell_energy_drift([1.0, 1.0 + 1.0e-12], [2.0, 2.0 - 1.0e-12]) <= 1.0e-15

    # Evaluate frozen `prism/pic_quiet_whistler_weibel.toml` gate on synthetic coarse/fine runs
    p_gate = PicColdParams(amp=0.25, omega_pe=1.5, omega_ce=2.0, lx=1.0)
    blocks_1 = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 0)]

    def _make_whistler_run(rdir: Path, nc: int) -> None:
        h = 1.0 / float(nc)

        def _fn(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _dxyz: np.ndarray, _lvl: int) -> dict[str, np.ndarray]:
            bx = np.empty_like(xx, dtype=np.float64)
            for idx in np.ndindex(xx.shape):
                q_st, _, _ = whistler_state_python(float(xx[idx]), float(yy[idx]), float(zz[idx]), 0.0, p_gate)
                bx[idx] = q_st[3] + 0.04 * (h * h) * float(np.cos(2.0 * np.pi * zz[idx]))
            z = np.zeros_like(xx, dtype=np.float64)
            return {"Dx": z, "Dy": z, "Dz": z, "Bx": bx, "By": z, "Bz": z}

        write_synthetic_adam_run(
            rdir,
            blocks_1,
            cells_per_axis=nc,
            field_fn=_fn,
            emin=(0.0, 0.0, 0.0),
            emax=(1.0, 1.0, 1.0),
            periodic=(True, True, True),
        )
        (rdir / "synth_history.dat").write_text(
            "# step time total_vm_energy\n0 0.0 1.2500000000\n10 0.5 1.2500000002\n",
            encoding="utf-8",
        )
        snap = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "pic_quiet_whistler_weibel.toml")
        _ = snap

    rc_dir = tmp_path / "whistler_c"
    rf_dir = tmp_path / "whistler_f"
    _make_whistler_run(rc_dir, 8)
    _make_whistler_run(rf_dir, 16)

    from amos_vv.adam_io.octree import AdamRun

    obs_f = extract_amr_pic_field_observables(
        AdamRun(rf_dir).load_step(),
        k_vec=(0.0, 0.0, 2.0 * np.pi),
        mode_field="Bx",
    )
    assert obs_f.mode_amplitude > 0.2

    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "pic_quiet_whistler_weibel.toml")
    cert = evaluate_gate(amos_repo=REPO_ROOT, spec=spec, run_dirs=[rc_dir, rf_dir], require_sealed=False)
    assert cert.verdict == "PASS"
    assert cert.passed_assertions == 3
    assert cert.skipped_assertions == 0


def test_pic_kinetics_validation_branches() -> None:
    """Exercise defensive input-validation branches in `pic_kinetics`."""
    with pytest.raises(ValueError, match=">= 3 samples"):
        fit_complex_exponential_mode(np.array([0.0, 1.0]), np.array([1.0 + 0j, 1.0 + 0j]))
    with pytest.raises(ValueError, match="< 3 samples"):
        fit_complex_exponential_mode(
            np.array([0.0, 1.0, 2.0]),
            np.array([1.0 + 0j, 1.0 + 0j, 1.0 + 0j]),
            t_window=(0.0, 0.5),
        )
    with pytest.raises(ValueError, match="non-zero mode amplitudes"):
        fit_complex_exponential_mode(np.array([0.0, 1.0, 2.0]), np.array([1.0 + 0j, 0.0 + 0j, 1.0 + 0j]))
    with pytest.raises(ValueError, match="Degenerate time stamps"):
        fit_complex_exponential_mode(np.array([1.0, 1.0, 1.0]), np.array([1.0 + 0j, 1.0 + 0j, 1.0 + 0j]))
    with pytest.raises(ValueError, match="strictly positive energy"):
        fit_energy_growth_rate(np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="2-D"):
        compute_pic_particle_moments(np.ones(8))
    with pytest.raises(ValueError, match="8 particle slots"):
        compute_pic_particle_moments(np.ones((4, 5)))
    with pytest.raises(ValueError, match=">= 2 samples"):
        compute_vlasov_maxwell_energy_drift([1.0], [1.0])
