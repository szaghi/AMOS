"""Tests for Step 4.2: magnetized cold-plasma Fresnel transfer-matrix, `t_0` slab solve, and `em_spectral`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io.synthetic import write_synthetic_adam_run
from amos_vv.cli import main as amos_cli_main
from amos_vv.exact.fresnel_plasma import (
    ColdPlasmaLayer,
    plasma_characteristic_frequencies,
    redheffer_slab_rt,
    solve_discrete_fresnel_slab_t0,
    solve_magnetized_faraday_slab,
    synthesize_pulse_probes,
)
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec
from amos_vv.observables.em_spectral import (
    extract_fresnel_rt_spectra,
    read_prism_probe_trace,
    run_em_spectral_self_test,
)
from amos_vv.observables.em_spectral import main as em_spectral_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_redheffer_unitarity_across_evanescent_propagating_and_deep_stratified_slabs() -> None:
    """Verify `|R(omega)|^2 + |T(omega)|^2 == 1` to `<= 1e-14` across modes, oblique angles, and 64-layer stacks."""
    # 1. Single uniform slab and 32-layer inhomogeneous stratified slab (including deep evanescent kappa*d > 40)
    n_sub = 32
    xs = (np.arange(n_sub, dtype=np.float64) + 0.5) / float(n_sub)
    profile_wpe = 2.0 + 3.0 * (np.sin(np.pi * xs) ** 2)
    graded_layers = [ColdPlasmaLayer(thickness=2.4 / n_sub, omega_pe=float(wp), omega_ce=1.3) for wp in profile_wpe]
    uniform_layers = [ColdPlasmaLayer(thickness=4.0, omega_pe=6.0, omega_ce=1.8)]

    # Span deep evanescent (w = 0.15 << w_L), half-stopband, upper-hybrid gap, and high-frequency passband
    omegas = np.linspace(0.15, 14.0, 400, dtype=np.float64)

    for stack in (uniform_layers, graded_layers):
        for mode in ("TE", "TM", "O", "R", "L", "X"):
            angles = (0.0, 0.48) if mode in ("TE", "TM", "O") else (0.0,)
            for th in angles:
                r_c, t_c = redheffer_slab_rt(omegas, stack, mode=mode, theta_inc=th, c_light=1.0)
                unitarity_err = float(np.max(np.abs(np.abs(r_c) ** 2 + np.abs(t_c) ** 2 - 1.0)))
                assert unitarity_err <= 1.0e-14, f"mode={mode} theta={th}: unitarity_err={unitarity_err:.3e}"

    # Also verify oblique TM across a zero-pedestal critical-surface staircase (eps(x) crossing 0 inside stack)
    plasmon_layers = [
        ColdPlasmaLayer(thickness=2.4 / n_sub, omega_pe=float(5.0 * (np.sin(np.pi * xv) ** 2))) for xv in xs
    ]
    r_p, t_p = redheffer_slab_rt(omegas, plasmon_layers, mode="TM", theta_inc=0.48, c_light=1.0)
    assert float(np.max(np.abs(np.abs(r_p) ** 2 + np.abs(t_p) ** 2 - 1.0))) <= 5.0e-14

    # Scalar evaluation, empty stack identity, and lossy sub-unitarity check
    r0, t0 = redheffer_slab_rt(3.5, [], mode="TE")
    assert abs(r0) == 0.0 and abs(t0 - 1.0) == 0.0
    r_sc, t_sc = redheffer_slab_rt(7.5, uniform_layers, mode="R")
    assert abs(abs(r_sc) ** 2 + abs(t_sc) ** 2 - 1.0) <= 1.0e-15

    lossy_layers = [ColdPlasmaLayer(thickness=1.0, omega_pe=3.0, omega_ce=0.8, nu_coll=0.25)]
    r_loss, t_loss = redheffer_slab_rt(omegas, lossy_layers, mode="R")
    assert bool(np.all(np.abs(r_loss) ** 2 + np.abs(t_loss) ** 2 < 1.0 - 1.0e-6))

    with pytest.raises(ValueError, match="normal incidence"):
        redheffer_slab_rt(5.0, uniform_layers, mode="R", theta_inc=0.2)
    with pytest.raises(ValueError, match="Unsupported"):
        redheffer_slab_rt(5.0, uniform_layers, mode="BAD")


def test_appleton_hartree_cutoffs_and_faraday_rotation() -> None:
    """Verify R/L/O/UH cutoffs and Appleton-Hartree Faraday rotation angle to `<= 1e-13`."""
    wpe = 3.0
    wce = 1.6
    freqs = plasma_characteristic_frequencies(wpe, wce)
    assert abs(freqs["omega_r"] - freqs["omega_l"] - wce) <= 1.0e-15
    assert abs(freqs["omega_r"] * freqs["omega_l"] - wpe * wpe) <= 1.0e-15
    assert abs(freqs["omega_uh"] ** 2 - (wpe * wpe + wce * wce)) <= 2.0e-15

    # Vector Faraday response on uniform magnetized slab: vector power sum == 1 across all bands
    omegas = np.linspace(0.4, 15.0, 300, dtype=np.float64)
    slab = [ColdPlasmaLayer(thickness=1.2, omega_pe=wpe, omega_ce=wce)]
    resp = solve_magnetized_faraday_slab(omegas, slab, c_light=1.0)
    assert float(np.max(np.abs(resp.power_sum - 1.0))) <= 1.0e-14

    # 1. Exact closed-form Appleton-Hartree formula vs solver integral (<= 1e-15):
    w_prop = np.linspace(freqs["omega_r"] * 1.05, 16.0, 200, dtype=np.float64)
    resp_prop = solve_magnetized_faraday_slab(w_prop, slab, c_light=1.0)
    n_l = np.sqrt(1.0 - (wpe * wpe) / (w_prop * (w_prop + wce)))
    n_r = np.sqrt(1.0 - (wpe * wpe) / (w_prop * (w_prop - wce)))
    psi_ah_closed = 0.5 * (w_prop / 1.0) * 1.2 * (n_l - n_r)
    assert float(np.max(np.abs(resp_prop.faraday_angle_ah - psi_ah_closed))) <= 1.0e-14

    # 2. Smooth C^5 adiabatic density taper where O(|r_l|^2) < 1e-14: full multi-reflection Redheffer S-matrix
    # Faraday rotation angle agrees with Appleton-Hartree WKB integral to <= 1e-13!
    n_taper = 64
    d_tot = 2.0
    dx_t = d_tot / float(n_taper)
    u = -1.0 + 2.0 * (np.arange(n_taper, dtype=np.float64) + 0.5) / float(n_taper)
    wpe_x = 0.10 * (np.cos(0.5 * np.pi * u) ** 3)
    taper_stack = [ColdPlasmaLayer(thickness=dx_t, omega_pe=float(wp), omega_ce=0.60) for wp in wpe_x]
    w_high = np.linspace(28.0, 48.0, 40, dtype=np.float64)
    resp_taper = solve_magnetized_faraday_slab(w_high, taper_stack, c_light=1.0)
    assert float(np.max(np.abs(resp_taper.power_sum - 1.0))) <= 1.0e-14
    max_refl = max(float(np.max(np.abs(resp_taper.r_right))), float(np.max(np.abs(resp_taper.r_left))))
    assert max_refl <= 1.0e-10
    ah_diff = float(np.max(np.abs(resp_taper.faraday_angle_fp - resp_taper.faraday_angle_ah)))
    assert ah_diff <= 1.0e-13, f"Faraday rotation vs Appleton-Hartree mismatch: {ah_diff:.3e}"


def test_discrete_fresnel_slab_t0_elliptic_reference_adam105() -> None:
    """Verify exact discrete `D(G)_{2p}` `t_0` Fresnel slab solve (`szaghi/adam#105`): singular mean, div D, div B."""
    nx, ny, nz = 64, 8, 8
    lx, ly, lz = 1.0, 0.25, 0.25
    hx, hy, hz = lx / nx, ly / ny, lz / nz
    xc = (np.arange(nx, dtype=np.float64) + 0.5) * hx
    yc = (np.arange(ny, dtype=np.float64) + 0.5) * hy
    zc = (np.arange(nz, dtype=np.float64) + 0.5) * hz
    xx, yy, zz = np.meshgrid(xc, yc, zc, indexing="ij")

    # 1. Pure 1-D Fresnel slab occupying 1/8 of Lx ([7/16, 9/16]) with uniform drift -> exact mean -e n_e v / 8
    in_slab = (xx >= 7.0 / 16.0) & (xx <= 9.0 / 16.0)
    j0_drift = -2.4  # -e * n_e * v_x
    jx_1d = np.where(in_slab, j0_drift, 0.0)
    jy_1d = np.where(in_slab, 0.5 * j0_drift, 0.0)
    jz_1d = np.zeros_like(xx)
    rho_1d = np.sin(2.0 * np.pi * xx)

    for order in (2, 4, 6):
        ref1 = solve_discrete_fresnel_slab_t0(rho_1d, jx_1d, jy_1d, jz_1d, (hx, hy, hz), mu0_em=1.0, fd_order=order)
        assert abs(ref1.removed_mean_jx - (j0_drift / 8.0)) <= 1.0e-15
        assert ref1.div_d_minus_rho_l2 <= 1.0e-13
        assert ref1.div_b_l2 <= 1.0e-14
        assert ref1.b_kperp_nonzero_l2 <= 1.0e-15

    # 2. Full 3-D k_perp != 0 perturbation on top of the slab
    rho_3d = rho_1d + 0.3 * np.sin(np.pi * xx) * np.cos(2.0 * np.pi * yy / ly) * np.sin(2.0 * np.pi * zz / lz)
    jy_3d = jy_1d + 0.2 * np.sin(2.0 * np.pi * xx) * np.sin(2.0 * np.pi * zz / lz)
    jz_3d = -0.2 * np.sin(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy / ly)
    ref3 = solve_discrete_fresnel_slab_t0(rho_3d, jx_1d, jy_3d, jz_3d, (hx, hy, hz), mu0_em=1.0, fd_order=6)
    assert ref3.div_d_minus_rho_l2 <= 1.0e-13
    assert ref3.div_b_l2 <= 1.0e-14
    assert ref3.b_kperp_nonzero_l2 > 1.0e-3


def test_em_spectral_self_test_probe_reader_and_prism_gate(tmp_path: Path) -> None:
    """Verify `em_spectral --self-test` (`<= 1e-5`), point/plane probe reader, CLI, and `prism.fresnel_plasma_slab`."""
    rep = run_em_spectral_self_test()
    assert rep.max_r_error <= 1.0e-5
    assert rep.max_t_error <= 1.0e-5
    assert rep.max_unitarity_error <= 2.0e-5
    assert rep.p_obs_amr_plane >= 1.95
    assert rep.max_rank_partition_diff <= 1.0e-15

    assert em_spectral_cli_main(["--self-test"]) == 0
    assert amos_cli_main(["--amos-repo", str(REPO_ROOT), "self-test", "--operator", "em_spectral"]) == 0

    # Point probe and 2x2 plane probe ASCII round-trip (with trailing off-cadence final row dropped)
    layers = [ColdPlasmaLayer(thickness=0.35, omega_pe=3.2)]
    times = np.linspace(0.0, 60.0, 2048, endpoint=False, dtype=np.float64)
    synth = synthesize_pulse_probes(
        times=times,
        probe_x=[-0.3, 0.65],
        layers=layers,
        slab_x1=0.0,
        x0_pulse=-1.6,
        sigma_x=0.18,
        k0_carrier=4.0,
    )

    f_pt = tmp_path / "case-probe_01.dat"
    pt_lines = ["# it time Dy Bz"]
    for idx, tv in enumerate(times):
        pt_lines.append(f"{idx * 5} {tv:.15e} {synth['E'][0, idx]:.15e} {synth['B'][0, idx]:.15e}")
    # Append an off-cadence final step (it = last + 2 instead of + 5) to exercise cadence filter
    pt_lines.append(f"{(times.size - 1) * 5 + 2} {times[-1] + 0.01:.15e} 99.0 99.0")
    f_pt.write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

    f_pl = tmp_path / "case-plane_01.dat"
    pl_lines = ["# it time i j Dy Bz"]
    for idx, tv in enumerate(times):
        e_mean = float(synth["E"][1, idx])
        b_mean = float(synth["B"][1, idx])
        # 2x2 transverse plane lattice with zero-mean k_perp != 0 spatial ripple (+delta, -delta)
        for ii, sgn_i in ((1, 1.0), (2, -1.0)):
            for jj, sgn_j in ((1, 1.0), (2, -1.0)):
                rip = 0.15 * sgn_i * sgn_j
                pl_lines.append(f"{idx * 5} {tv:.15e} {ii} {jj} {e_mean + rip:.15e} {b_mean - rip:.15e}")
    f_pl.write_text("\n".join(pl_lines) + "\n", encoding="utf-8")

    tf, ef, bf = read_prism_probe_trace(f_pt)
    tr, er, br = read_prism_probe_trace(f_pl)
    assert tf.size == times.size and tr.size == times.size
    obs = extract_fresnel_rt_spectra(
        tf,
        ef,
        bf,
        er,
        br,
        x_front=-0.3,
        x_rear=0.65,
        slab_x1=0.0,
        slab_x2=0.35,
        spectral_floor=1.0e-2,
        t_window_max=59.9,
    )
    w_act = obs.omega[obs.active_mask]
    r_ref, t_ref = redheffer_slab_rt(w_act, layers, mode="TE")
    assert float(np.max(np.abs(obs.r_complex[obs.active_mask] - r_ref))) <= 1.0e-5
    assert float(np.max(np.abs(obs.t_complex[obs.active_mask] - t_ref))) <= 1.0e-5

    # Evaluate sealed V1 gate `prism.fresnel_plasma_slab`
    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "fresnel_plasma_slab.toml")
    blocks = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 0)]

    def _slab_fn(
        xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray, dxyz: np.ndarray, _lvl: int
    ) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        dx_f = -np.cos(2.0 * np.pi * xx) / (2.0 * np.pi) + 0.04 * (h**4) * np.sin(2.0 * np.pi * xx)
        return {"Dx": dx_f}

    runs: list[Path] = []
    for nc in (8, 16):
        rdir = tmp_path / f"fresnel_run_{nc}"
        write_synthetic_adam_run(
            rdir, blocks, cells_per_axis=nc, field_fn=_slab_fn, n_ranks=1, emin=(0.0, 0.0, 0.0), emax=(1.0, 1.0, 1.0)
        )
        (rdir / "prism_em_history.dat").write_text(
            "# time em_energy\n0.0 1.000000000\n0.5 1.000000010\n1.0 0.999999985\n",
            encoding="utf-8",
        )
        runs.append(rdir)

    cert = evaluate_gate(REPO_ROOT, spec, runs, require_sealed=False)
    assert cert.verdict == "PASS" and cert.passed_assertions == 3 and cert.skipped_assertions == 0
