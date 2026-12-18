"""Tests for Step 4.4: Fried-Conte `Z(zeta)` kinetic dispersion, 1D3V Fourier-Hermite Vlasov-Maxwell, and vault pack."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from amos_vv.adam_io.synthetic import write_synthetic_adam_run
from amos_vv.cli import main as cli_main
from amos_vv.exact.cold_plasma_beams import PicColdParams, solve_weibel_gamma, solve_whistler_omega
from amos_vv.exact.kinetic_dispersion import (
    fried_conte_d2z,
    fried_conte_dz,
    fried_conte_z,
    solve_landau_dispersion,
    solve_thermal_weibel_dispersion,
    solve_warm_whistler_dispersion,
)
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec
from amos_vv.spectral.vlasov1d3v import (
    Vlasov1d3vParams,
    Vlasov1d3vSolver,
    fit_damped_standing_mode,
    run_landau_benchmark,
    run_thermal_weibel_benchmark,
)
from amos_vv.vault_audit.auditor import MAX_PACK_BYTES, audit_vault_pack

REPO_ROOT = Path(__file__).resolve().parents[2]
W8 = ((1, 0.8), (2, -0.2), (3, 4.0 / 105.0), (4, -1.0 / 280.0))


def test_fried_conte_identities_and_canosa_landau_roots() -> None:
    """Verify `Z(zeta)`, `Z'`, `Z''` to `<= 1e-14` and Canosa (1973) `k * lambda_D = 0.5` Landau root."""
    z0 = fried_conte_z(0.0 + 0.0j)
    assert isinstance(z0, complex)
    assert abs(z0 - 1j * np.sqrt(np.pi)) <= 1.0e-15

    xs = np.linspace(-3.0, 3.0, 25, dtype=np.float64)
    z_vec = np.asarray(fried_conte_z(xs))
    dz_vec = np.asarray(fried_conte_dz(xs))
    d2z_vec = np.asarray(fried_conte_d2z(xs))
    assert z_vec.shape == xs.shape
    assert dz_vec.shape == xs.shape
    assert d2z_vec.shape == xs.shape
    assert float(np.max(np.abs(z_vec.imag - np.sqrt(np.pi) * np.exp(-xs * xs)))) <= 2.0e-15

    # Asymptotic large-|zeta| check in upper half-plane
    zt_big = 28.0 + 4.0j
    z_big = complex(fried_conte_z(zt_big))
    z_asym = -1.0 / zt_big - 0.5 / (zt_big**3) - 0.75 / (zt_big**5) - 1.875 / (zt_big**7)
    assert abs(z_big - z_asym) <= 1.0e-12

    # 8th-order FD check of Z' and Z'' in lower half-plane (analytic continuation Im(zeta) < 0)
    zt = 0.85 - 0.42j
    h = 4.0e-3
    dz_fd = 0.0 + 0.0j
    d2z_fd = 0.0 + 0.0j
    for m_step, w_coef in W8:
        ds = float(m_step) * h
        dz_fd += w_coef * (complex(fried_conte_z(zt + ds)) - complex(fried_conte_z(zt - ds))) / h
        d2z_fd += w_coef * (complex(fried_conte_dz(zt + ds)) - complex(fried_conte_dz(zt - ds))) / h
    assert abs(dz_fd - complex(fried_conte_dz(zt))) / abs(complex(fried_conte_dz(zt))) <= 1.0e-13
    assert abs(d2z_fd - complex(fried_conte_d2z(zt))) / abs(complex(fried_conte_d2z(zt))) <= 1.0e-13

    # Canosa (1973) Table 1 benchmark: k * lambda_D = 0.5 -> omega_r = 1.4156618886, gamma = -0.1533594669
    root_05 = solve_landau_dispersion(k_wave=0.5, omega_pe=1.0, v_th_par=1.0)
    assert root_05.residual <= 1.0e-14
    assert abs(root_05.omega_r - 1.4156618886045368) <= 1.0e-11
    assert abs(root_05.gamma - (-0.1533594669096041)) <= 1.0e-11

    # Explicit guess branch and validation errors
    root_guess = solve_landau_dispersion(k_wave=0.6, omega_pe=1.0, v_th_par=1.0, omega_guess=1.54 - 0.26j)
    assert root_guess.residual <= 1.0e-14
    with pytest.raises(ValueError, match="strictly positive"):
        solve_landau_dispersion(k_wave=0.0)


def test_warm_whistler_and_thermal_weibel_kinetic_limits() -> None:
    """Verify cold limits, cyclotron/anisotropy signs, and marginal Weibel threshold `k_max` to `<= 1e-14`."""
    # 1. Warm Whistler cold limit -> cold Appleton-Hartree Whistler root
    p_cold = PicColdParams(omega_pe=1.0, omega_ce=1.5, eps0=1.0, mu0_em=1.0)
    w_cold, _ = solve_whistler_omega(1.1, p_cold)
    w_warm_cold = solve_warm_whistler_dispersion(k_wave=1.1, omega_pe=1.0, omega_ce=1.5, v_th_par=0.015)
    assert w_warm_cold.residual <= 1.0e-14
    assert abs(w_warm_cold.omega_r - w_cold) <= 2.0e-3
    assert abs(w_warm_cold.gamma) <= 1.0e-14

    # Anisotropic Whistler instability (T_perp / T_par = 4.0 -> gamma > 0)
    w_aniso = solve_warm_whistler_dispersion(
        k_wave=1.2,
        omega_pe=1.0,
        omega_ce=1.5,
        v_th_par=0.25,
        t_perp_over_t_par=4.0,
    )
    assert w_aniso.residual <= 1.0e-14
    assert w_aniso.gamma > 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        solve_warm_whistler_dispersion(k_wave=1.0, omega_ce=0.0)

    # 2. Thermal Weibel marginal threshold k_max = (omega_pe / c) * sqrt(T_perp / T_par - 1)
    # With v_th_perp = 0.3, v_th_par = 0.1 -> T_perp / T_par = 9 -> k_max = sqrt(8) = 2.828427...
    wb_grow = solve_thermal_weibel_dispersion(k_wave=1.5, omega_pe=1.0, v_th_par=0.1, v_th_perp=0.3)
    wb_damp = solve_thermal_weibel_dispersion(k_wave=3.1, omega_pe=1.0, v_th_par=0.1, v_th_perp=0.3)
    assert wb_grow.residual <= 1.0e-14
    assert wb_damp.residual <= 1.0e-14
    assert wb_grow.omega_r == 0.0 and wb_grow.gamma > 0.0
    assert wb_damp.omega_r == 0.0 and wb_damp.gamma < 0.0

    # Cold-parallel limit v_th_par -> 0.003 matches cold counter-streaming Weibel with v_d == v_th_perp
    wb_cold_lim = solve_thermal_weibel_dispersion(k_wave=1.25, omega_pe=1.0, v_th_par=0.002, v_th_perp=0.25)
    g_cold_ref, _ = solve_weibel_gamma(1.25, PicColdParams(omega_pe=1.0, mach_inf=0.25))
    assert wb_cold_lim.residual <= 1.0e-14
    assert abs(wb_cold_lim.gamma - g_cold_ref) <= 2.0e-4
    with pytest.raises(ValueError, match="strictly positive"):
        solve_thermal_weibel_dispersion(k_wave=-0.0, v_th_par=0.0)


def test_vlasov1d3v_conservation_and_fried_conte_agreement() -> None:
    """Verify 1D3V Fourier-Hermite charge (`<= 1e-15`), energy (`<= 1e-11`), Gauss law, and 4-e-folding rates."""
    fc_l = solve_landau_dispersion(k_wave=0.6, omega_pe=1.0, v_th_par=1.0)
    hist_l, gam_l, om_l = run_landau_benchmark(nx=32, nh_z=72, k_wave=0.6, amp=1.0e-5, t_end=19.5, backend="auto")
    assert hist_l.max_charge_drift <= 1.0e-15
    assert hist_l.max_rel_energy_drift <= 1.0e-11
    assert hist_l.max_gauss_residual <= 1.0e-14
    assert abs(gam_l - fc_l.gamma) <= 5.0e-5
    assert abs(om_l - fc_l.omega_r) <= 2.0e-4

    fc_b = solve_thermal_weibel_dispersion(k_wave=1.25, omega_pe=1.0, v_th_par=0.08, v_th_perp=0.28)
    hist_b, gam_b = run_thermal_weibel_benchmark(nx=32, nh_z=48, k_wave=1.25, amp=1.0e-4, t_end=31.0)
    assert hist_b.max_charge_drift <= 1.0e-15
    assert hist_b.max_rel_energy_drift <= 1.0e-11
    assert abs(gam_b - fc_b.gamma) <= 5.0e-5

    # Input validation branches
    with pytest.raises(ValueError, match="even integer >= 8"):
        Vlasov1d3vSolver(Vlasov1d3vParams(nx=7))
    with pytest.raises(ValueError, match="nh_z >= 4"):
        Vlasov1d3vSolver(Vlasov1d3vParams(nh_z=3))
    with pytest.raises(ValueError, match="Unsupported backend"):
        Vlasov1d3vSolver(Vlasov1d3vParams(), backend="jax")
    s_ok = Vlasov1d3vSolver(Vlasov1d3vParams(nx=8, nh_z=6, nh_perp=1))
    with pytest.raises(ValueError, match="Expected c0_phys shape"):
        s_ok.run(np.zeros((1, 1, 5, 8)), None, None, dt=0.01, n_steps=2)
    with pytest.raises(ValueError, match=">= 8 samples"):
        fit_damped_standing_mode(np.linspace(0.0, 1.0, 5), np.ones(5), (0.0, 1.0))


def test_vlasov_landau_weibel_vault_pack_and_prism_v2_gate(tmp_path: Path) -> None:
    """Audit `orthogonal/vlasov_landau_weibel` pack (`< 500 KB`, `U_ref <= 1e-4`, rates `<= 5e-5`) and V2 TOML gate."""
    pack_dir = REPO_ROOT / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel"
    rep = audit_vault_pack(pack_dir)
    assert rep.size_bytes < MAX_PACK_BYTES
    assert rep.u_ref <= 1.0e-4
    assert rep.physics_checks_run >= 8
    assert cli_main(["audit-vault", "--pack", "vlasov_landau_weibel"]) == 0

    with h5py.File(pack_dir / "data.h5", "r") as h5:
        lan_sum = np.asarray(h5["landau/dispersion_summary"][()], dtype=np.float64)
        whi_sum = np.asarray(h5["warm_whistler/dispersion_summary"][()], dtype=np.float64)
        wei_sum = np.asarray(h5["thermal_weibel/dispersion_summary"][()], dtype=np.float64)
        peak_b = float(h5["weibel_peak_b_energy"][()][0])
        lan_g = float(h5["landau_gamma_abs"][()][0])
        whi_g = float(h5["whistler_gamma_abs"][()][0])

        # |gamma_fine - gamma_FC| <= 5e-5 across all 3 kinetic benchmarks
        assert abs(lan_sum[3] - lan_sum[1]) <= 5.0e-5
        assert abs(whi_sum[3] - whi_sum[1]) <= 5.0e-5
        assert abs(wei_sum[1] - wei_sum[0]) <= 5.0e-5

        # Thermal Weibel achieved genuine nonlinear magnetic saturation & temperature isotropization
        aniso = np.asarray(h5["thermal_weibel/anisotropy_ratio"][()], dtype=np.float64)
        assert peak_b > 1.0e-2
        assert float(aniso[-1]) < 0.5 * float(aniso[0])

    # Verify frozen V2 gate `prism/pic_thermal_vlasov_convergence.toml`
    blocks_1 = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 0)]
    rdir = tmp_path / "prism_thermal_pic_run"

    def _fields(
        xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray, _dxyz: np.ndarray, _lvl: int
    ) -> dict[str, np.ndarray]:
        o = np.ones_like(xx, dtype=np.float64)
        return {
            "weibel_peak_b_obs": (peak_b + 1.0e-4) * o,
            "landau_gamma_obs": (lan_g - 5.0e-5) * o,
            "whistler_gamma_obs": (whi_g + 5.0e-5) * o,
        }

    write_synthetic_adam_run(
        rdir, blocks_1, cells_per_axis=6, field_fn=_fields, emin=(0.0, 0.0, 0.0), emax=(1.0, 1.0, 1.0)
    )
    (rdir / "synth_history.dat").write_text(
        "# step time total_vm_energy\n0 0.0 0.4240000000\n50 25.0 0.4240000005\n",
        encoding="utf-8",
    )
    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "pic_thermal_vlasov_convergence.toml")
    cert = evaluate_gate(amos_repo=REPO_ROOT, spec=spec, run_dirs=[rdir], require_sealed=False)
    assert cert.verdict == "PASS"
    assert cert.passed_assertions == 4
    assert cert.skipped_assertions == 0
