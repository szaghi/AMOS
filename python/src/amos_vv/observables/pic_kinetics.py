"""Self-tested AMR PIC Fourier mode-growth, frequency, and macro-particle conservation observables (`Step 4.3`)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from amos_vv.adam_io.octree import AdamRun, AdamSnapshot
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.exact.cold_plasma_beams import (
    PIC_COLD_WEIBEL,
    PIC_COLD_WHISTLER,
    PicColdParams,
    solve_weibel_gamma,
    solve_whistler_omega,
    whistler_particle_python,
)
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables.norms import neumaier_sum, observed_order

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class AmrEmFieldObservables:
    """Volume-integrated electromagnetic energies and complex Fourier mode projection on an AMR snapshot."""

    volume: float
    electric_energy: float
    magnetic_energy: float
    total_em_energy: float
    mode_complex: complex
    mode_amplitude: float


@dataclass(frozen=True)
class ExponentialModeFit:
    """Complex exponential least-squares fit `A_0 * exp((gamma - i * omega_r) * t)` over a mode time series."""

    gamma: float
    omega_r: float
    amplitude_t0: float
    max_rel_fit_residual: float


@dataclass(frozen=True)
class PicParticleMoments:
    """Exact Neumaier-accumulated macro-particle charge, mass, momentum, and non-relativistic kinetic energy."""

    n_macro: int
    total_charge: float
    total_mass: float
    momentum: tuple[float, float, float]
    kinetic_energy: float


@dataclass(frozen=True)
class PicKineticsSelfTestReport:
    """Quantitative verification report returned by `run_pic_kinetics_self_test`."""

    whistler_omega_error: float
    weibel_gamma_error: float
    p_obs_amr_mode: float
    p_obs_amr_magnetic_energy: float
    particle_energy_drift: float
    max_rank_partition_diff: float


def _ordered_blocks(snap: AdamSnapshot) -> list:
    """Return AMR leaf blocks sorted canonically by `(level, origin_x, origin_y, origin_z)` for rank invariance."""
    return sorted(
        snap.blocks,
        key=lambda b: (
            int(b.level),
            round(float(b.origin[0]), 12),
            round(float(b.origin[1]), 12),
            round(float(b.origin[2]), 12),
        ),
    )


def extract_amr_pic_field_observables(
    snap: AdamSnapshot,
    k_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode_field: str = "By",
    d_fields: tuple[str, str, str] = ("Dx", "Dy", "Dz"),
    b_fields: tuple[str, str, str] = ("Bx", "By", "Bz"),
    eps0: float = 1.0,
    mu0_em: float = 1.0,
) -> AmrEmFieldObservables:
    """Compute volume-integrated `(U_E, U_B)` and complex Fourier projection `<F(x) exp(-i k . x)>` on an AMR snapshot.

    Accumulates block integrals in canonical `(level, origin)` order via Neumaier summation so 1-rank and N-rank
    partitions agree to `<= 1e-15`.
    """
    blocks = _ordered_blocks(snap)
    kx, ky, kz = (float(k_vec[0]), float(k_vec[1]), float(k_vec[2]))

    vol_terms: list[float] = []
    d2_terms: list[float] = []
    b2_terms: list[float] = []
    m_re_terms: list[float] = []
    m_im_terms: list[float] = []

    for blk in blocks:
        cvol = float(blk.cell_volume)
        dx_arr = np.asarray(blk.fields[d_fields[0]], dtype=np.float64)
        dy_arr = np.asarray(blk.fields[d_fields[1]], dtype=np.float64)
        dz_arr = np.asarray(blk.fields[d_fields[2]], dtype=np.float64)
        bx_arr = np.asarray(blk.fields[b_fields[0]], dtype=np.float64)
        by_arr = np.asarray(blk.fields[b_fields[1]], dtype=np.float64)
        bz_arr = np.asarray(blk.fields[b_fields[2]], dtype=np.float64)
        mf_arr = np.asarray(blk.fields[mode_field], dtype=np.float64)

        vol_terms.append(cvol * float(mf_arr.size))
        d2_cell = (dx_arr * dx_arr + dy_arr * dy_arr + dz_arr * dz_arr).ravel()
        b2_cell = (bx_arr * bx_arr + by_arr * by_arr + bz_arr * bz_arr).ravel()
        d2_terms.append(cvol * neumaier_sum(d2_cell))
        b2_terms.append(cvol * neumaier_sum(b2_cell))

        xc, yc, zc = blk.cell_centers_1d()
        xx, yy, zz = np.meshgrid(xc, yc, zc, indexing="ij")
        phase = kx * xx + ky * yy + kz * zz
        m_re_terms.append(cvol * neumaier_sum((mf_arr * np.cos(phase)).ravel()))
        m_im_terms.append(-cvol * neumaier_sum((mf_arr * np.sin(phase)).ravel()))

    tot_vol = neumaier_sum(np.asarray(vol_terms, dtype=np.float64))
    if tot_vol <= 0.0:
        raise ValueError("AMR snapshot has non-positive volume")

    u_e = (0.5 / float(eps0)) * neumaier_sum(np.asarray(d2_terms, dtype=np.float64))
    u_b = (0.5 / float(mu0_em)) * neumaier_sum(np.asarray(b2_terms, dtype=np.float64))
    mode_re = neumaier_sum(np.asarray(m_re_terms, dtype=np.float64)) / tot_vol
    mode_im = neumaier_sum(np.asarray(m_im_terms, dtype=np.float64)) / tot_vol
    c_val = complex(mode_re, mode_im)
    return AmrEmFieldObservables(
        volume=tot_vol,
        electric_energy=u_e,
        magnetic_energy=u_b,
        total_em_energy=u_e + u_b,
        mode_complex=c_val,
        mode_amplitude=2.0 * abs(c_val),
    )


def fit_complex_exponential_mode(
    times: np.ndarray,
    mode_series: np.ndarray,
    t_window: tuple[float, float] | None = None,
) -> ExponentialModeFit:
    """Extract `(gamma, omega_r)` from a complex Fourier mode trace `F_hat(t) ~ c_0 * exp((gamma - i * omega_r) * t)`.

    Uses unwrapped phase and Neumaier-compensated linear regression on `log(|F_hat(t)|)` and `-unwrap(arg(F_hat(t)))`.
    """
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    f_arr = np.asarray(mode_series, dtype=np.complex128).ravel()
    if t_arr.size != f_arr.size or t_arr.size < 3:
        raise ValueError("fit_complex_exponential_mode requires equal-length series with >= 3 samples")

    if t_window is not None:
        mask = (t_arr >= float(t_window[0])) & (t_arr <= float(t_window[1]))
        t_use = t_arr[mask]
        f_use = f_arr[mask]
    else:
        t_use = t_arr
        f_use = f_arr

    if t_use.size < 3:
        raise ValueError("Selected time window contains < 3 samples")

    amps = np.abs(f_use)
    if np.any(amps <= 0.0):
        raise ValueError("fit_complex_exponential_mode requires strictly non-zero mode amplitudes in fit window")

    log_a = np.log(amps)
    neg_phase = -np.unwrap(np.angle(f_use))

    n_pts = float(t_use.size)
    t_mean = neumaier_sum(t_use) / n_pts
    dt = t_use - t_mean
    s_tt = neumaier_sum(dt * dt)
    if s_tt <= 0.0:
        raise ValueError("Degenerate time stamps in fit_complex_exponential_mode")

    la_mean = neumaier_sum(log_a) / n_pts
    ph_mean = neumaier_sum(neg_phase) / n_pts

    gamma = neumaier_sum(dt * (log_a - la_mean)) / s_tt
    omega_r = neumaier_sum(dt * (neg_phase - ph_mean)) / s_tt

    la0 = la_mean - gamma * t_mean
    ph0 = ph_mean - omega_r * t_mean
    c0 = complex(float(np.exp(la0)) * float(np.cos(-ph0)), float(np.exp(la0)) * float(np.sin(-ph0)))
    fitted = c0 * np.exp((gamma - 1j * omega_r) * t_use)
    scale = max(float(np.max(amps)), 1.0e-300)
    max_res = float(np.max(np.abs(f_use - fitted))) / scale

    return ExponentialModeFit(
        gamma=float(gamma),
        omega_r=float(omega_r),
        amplitude_t0=2.0 * abs(c0),
        max_rel_fit_residual=max_res,
    )


def fit_energy_growth_rate(
    times: np.ndarray,
    energy_series: np.ndarray,
    t_window: tuple[float, float] | None = None,
) -> float:
    """Extract linear field-amplitude growth rate `gamma = 0.5 * d(log U) / dt` from a positive energy trace `U(t)`."""
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    u_arr = np.asarray(energy_series, dtype=np.float64).ravel()
    if t_window is not None:
        mask = (t_arr >= float(t_window[0])) & (t_arr <= float(t_window[1]))
        t_arr = t_arr[mask]
        u_arr = u_arr[mask]
    if t_arr.size < 3 or np.any(u_arr <= 0.0):
        raise ValueError("fit_energy_growth_rate requires >= 3 strictly positive energy samples")

    log_u = np.log(u_arr)
    n_pts = float(t_arr.size)
    t_mean = neumaier_sum(t_arr) / n_pts
    lu_mean = neumaier_sum(log_u) / n_pts
    dt = t_arr - t_mean
    s_tt = neumaier_sum(dt * dt)
    return float(0.5 * neumaier_sum(dt * (log_u - lu_mean)) / s_tt)


def compute_pic_particle_moments(q_pic: np.ndarray) -> PicParticleMoments:
    """Compute charge, mass, momentum, and kinetic energy from PRISM's 8-slot `q_pic` macro-particle array.

    Accepts either `(np, 8)` (C row-major) or `(8, np)` (Fortran column-major) layout with slots
    `(x, y, z, vx, vy, vz, q_p, m_p)`, where `q_p = w * q` and `m_p = w * m` per `adam_prism_pic_object.F90`.
    Sorts macro-particles canonically by `(x, y, z, vx)` before Neumaier summation so MPI particle-order permutations
    yield identical FP64 reductions.
    """
    arr = np.asarray(q_pic, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"q_pic must be 2-D, got shape={arr.shape}")
    if arr.shape[1] == 8 and arr.shape[0] != 8:
        pts = arr
    elif arr.shape[0] == 8 and arr.shape[1] != 8:
        pts = arr.T
    elif arr.shape == (8, 8):
        pts = arr
    else:
        raise ValueError(f"q_pic must have 8 particle slots along axis 0 or 1, got shape={arr.shape}")

    order = np.lexsort((pts[:, 3], pts[:, 2], pts[:, 1], pts[:, 0]))
    ordered = pts[order]

    vx = ordered[:, 3]
    vy = ordered[:, 4]
    vz = ordered[:, 5]
    qp = ordered[:, 6]
    mp = ordered[:, 7]

    tot_q = neumaier_sum(qp)
    tot_m = neumaier_sum(mp)
    px = neumaier_sum(mp * vx)
    py = neumaier_sum(mp * vy)
    pz = neumaier_sum(mp * vz)
    ke = 0.5 * neumaier_sum(mp * (vx * vx + vy * vy + vz * vz))

    return PicParticleMoments(
        n_macro=int(ordered.shape[0]),
        total_charge=tot_q,
        total_mass=tot_m,
        momentum=(px, py, pz),
        kinetic_energy=ke,
    )


def compute_vlasov_maxwell_energy_drift(
    em_energies: Sequence[float],
    kinetic_energies: Sequence[float],
) -> float:
    """Compute positive-norm normalized total Vlasov-Maxwell energy drift `max |E(t) - E(0)| / max(E(0), 1e-30)`."""
    e_em = np.asarray(em_energies, dtype=np.float64).ravel()
    e_kin = np.asarray(kinetic_energies, dtype=np.float64).ravel()
    if e_em.size != e_kin.size or e_em.size < 2:
        raise ValueError("compute_vlasov_maxwell_energy_drift requires equal-length series with >= 2 samples")
    e_tot = e_em + e_kin
    denom = max(float(abs(e_tot[0])), 1.0e-30)
    return float(np.max(np.abs(e_tot - e_tot[0]))) / denom


def run_pic_kinetics_self_test() -> PicKineticsSelfTestReport:
    """Execute analytical 2-level AMR, Whistler/Weibel dispersion, and multi-rank invariance self-tests (`D5`)."""
    # 1. Exact complex Fourier mode frequency & growth-rate recovery on Whistler and Weibel traces
    p_wh = PicColdParams(amp=0.25, omega_pe=1.4, omega_ce=2.2, lx=1.0, mode_id=PIC_COLD_WHISTLER)
    k_wh = 2.0 * np.pi / p_wh.lx
    omega_wh, _ = solve_whistler_omega(k_wh, p_wh)
    t_wh = np.linspace(0.0, 4.0, 81, dtype=np.float64)
    trace_wh = (0.25 * p_wh.m_mass * p_wh.omega_ce) * np.exp(-1j * omega_wh * t_wh)
    fit_wh = fit_complex_exponential_mode(t_wh, trace_wh)
    wh_err = max(abs(fit_wh.omega_r - omega_wh), abs(fit_wh.gamma))
    if wh_err > 1.0e-13:
        raise ObservableSelfTestError(f"Whistler mode fit error {wh_err:.3e} > 1e-13")

    p_wb = PicColdParams(amp=1.0e-4, omega_pe=1.5, mach_inf=0.25, lx=1.0, mode_id=PIC_COLD_WEIBEL)
    k_wb = 2.0 * np.pi / p_wb.lx
    gamma_wb, _ = solve_weibel_gamma(k_wb, p_wb)
    t_wb = np.linspace(0.0, 5.0, 61, dtype=np.float64)
    trace_wb = (0.5 * 1.0e-4) * np.exp(gamma_wb * t_wb) + 0.0j
    fit_wb = fit_complex_exponential_mode(t_wb, trace_wb)
    gamma_u_wb = fit_energy_growth_rate(t_wb, np.abs(trace_wb) ** 2)
    wb_err = max(abs(fit_wb.gamma - gamma_wb), abs(gamma_u_wb - gamma_wb), abs(fit_wb.omega_r))
    if wb_err > 1.0e-13:
        raise ObservableSelfTestError(f"Weibel growth fit error {wb_err:.3e} > 1e-13")

    # 2. Exact nonlinear Whistler Lagrangian macro-particle energy & MPI permutation invariance
    n_p = 64
    z_grid = (np.arange(n_p, dtype=np.float64) + 0.5) * (p_wh.lx / float(n_p))
    w_macro = p_wh.lx / float(n_p)
    ke_series: list[float] = []
    for t_sample in (0.0, 0.37, 1.15, 2.63):
        q_pic = np.zeros((n_p, 8), dtype=np.float64)
        for idx, z0 in enumerate(z_grid):
            xp, vp = whistler_particle_python(np.array([0.1, -0.2, float(z0)]), t_sample, p_wh)
            q_pic[idx, :3] = xp
            q_pic[idx, 3:6] = vp
            q_pic[idx, 6] = w_macro * p_wh.q_charge
            q_pic[idx, 7] = w_macro * p_wh.m_mass
        mom = compute_pic_particle_moments(q_pic)
        ke_series.append(mom.kinetic_energy)

    # Check permutation invariance on scrambled particles & column-major (8, np) transpose
    rng = np.random.default_rng(20261218)
    perm = rng.permutation(n_p)
    mom_ref = compute_pic_particle_moments(q_pic)
    mom_perm = compute_pic_particle_moments(q_pic[perm].T)
    part_perm_diff = abs(mom_ref.kinetic_energy - mom_perm.kinetic_energy)
    ke_drift = compute_vlasov_maxwell_energy_drift(np.zeros_like(ke_series), ke_series)
    if ke_drift > 1.0e-14 or part_perm_diff > 1.0e-15:
        raise ObservableSelfTestError(f"Whistler macro-particle KE drift={ke_drift:.3e} perm_diff={part_perm_diff:.3e}")

    # 3. 2-level 64-block AMR octree convergence (`p_obs >= 1.95`) and 1-rank vs 4-rank partition invariance
    # Non-periodic smooth packet on [-1.5, 1.5]^2 x [-2.0, 2.0] (V = 36):
    #   By(x, y, z) = cos(pi*x/4) * cos(pi*y/4) * cos(kz*z),  kz = pi / 2.
    # Exact closed-form integrals over [-1.5, 1.5]:
    #   I_1 = int_{-1.5}^{1.5} cos(pi*x/4) dx = (8 / pi) * sin(3*pi / 8),
    #   I_2 = int_{-1.5}^{1.5} cos^2(pi*x/4) dx = 1.5 + sqrt(2) / pi.
    kz_amr = 0.5 * np.pi
    ix1 = (8.0 / np.pi) * float(np.sin(3.0 * np.pi / 8.0))
    exact_mode_amp = 2.0 * (ix1 * ix1 * 2.0) / 36.0
    ix2 = 1.5 + float(np.sqrt(2.0)) / np.pi
    exact_ub = 0.5 * (ix2 * ix2 * 2.0)

    def _amr_fields(
        xx: np.ndarray,
        yy: np.ndarray,
        zz: np.ndarray,
        _dxyz: np.ndarray,
        _lvl: int,
    ) -> dict[str, np.ndarray]:
        env_xy = np.cos((np.pi / 4.0) * xx) * np.cos((np.pi / 4.0) * yy)
        by = env_xy * np.cos(kz_amr * zz)
        dx_f = 0.5 * env_xy * np.sin(kz_amr * zz)
        zeros = np.zeros_like(xx, dtype=np.float64)
        return {"Dx": dx_f, "Dy": zeros, "Dz": zeros, "Bx": zeros, "By": by, "Bz": zeros}

    blocks_spec = build_synthetic_2level_octree_64()
    mode_errs: list[float] = []
    ub_errs: list[float] = []
    rank_diff = 0.0

    with tempfile.TemporaryDirectory(prefix="amos_pic_kinetics_st_") as tmp:
        troot = Path(tmp)
        for nc in (4, 8):
            r1_dir = troot / f"amr_nc{nc}_r1"
            write_synthetic_adam_run(r1_dir, blocks_spec, cells_per_axis=nc, field_fn=_amr_fields, n_ranks=1)
            snap1 = AdamRun(r1_dir).load_step()
            obs1 = extract_amr_pic_field_observables(snap1, k_vec=(0.0, 0.0, kz_amr), mode_field="By")
            mode_errs.append(abs(obs1.mode_amplitude - exact_mode_amp))
            ub_errs.append(abs(obs1.magnetic_energy - exact_ub))

            if nc == 8:
                r4_dir = troot / f"amr_nc{nc}_r4"
                write_synthetic_adam_run(
                    r4_dir,
                    blocks_spec,
                    cells_per_axis=nc,
                    field_fn=_amr_fields,
                    n_ranks=4,
                    scramble_ranks=True,
                )
                snap4 = AdamRun(r4_dir).load_step()
                obs4 = extract_amr_pic_field_observables(snap4, k_vec=(0.0, 0.0, kz_amr), mode_field="By")
                rank_diff = max(
                    abs(obs1.mode_amplitude - obs4.mode_amplitude),
                    abs(obs1.magnetic_energy - obs4.magnetic_energy),
                    abs(obs1.electric_energy - obs4.electric_energy),
                )

    p_mode = observed_order(mode_errs[0], mode_errs[1], 1.0 / 4.0, 1.0 / 8.0)
    p_ub = observed_order(ub_errs[0], ub_errs[1], 1.0 / 4.0, 1.0 / 8.0)
    if p_mode < 1.95 or p_ub < 1.95:
        raise ObservableSelfTestError(f"2-level AMR PIC observable order too low: p_mode={p_mode:.4f}, p_ub={p_ub:.4f}")
    if rank_diff > 1.0e-14:
        raise ObservableSelfTestError(f"Multi-rank PIC observable invariance violated: diff={rank_diff:.3e} > 1e-14")

    return PicKineticsSelfTestReport(
        whistler_omega_error=wh_err,
        weibel_gamma_error=wb_err,
        p_obs_amr_mode=p_mode,
        p_obs_amr_magnetic_energy=p_ub,
        particle_energy_drift=ke_drift,
        max_rank_partition_diff=max(rank_diff, part_perm_diff),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m amos_vv.observables.pic_kinetics --self-test`."""
    parser = argparse.ArgumentParser(description="AMOS PIC Fourier mode-growth and particle conservation observables.")
    parser.add_argument("--self-test", action="store_true", required=True, help="Run analytical 2-level AMR self-test.")
    parser.parse_args(argv)
    try:
        rep = run_pic_kinetics_self_test()
    except ObservableSelfTestError as exc:
        print(f"pic_kinetics --self-test: FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"pic_kinetics --self-test: ok "
        f"(whistler_err={rep.whistler_omega_error:.2e}, weibel_err={rep.weibel_gamma_error:.2e}, "
        f"p_mode={rep.p_obs_amr_mode:.4f}, p_ub={rep.p_obs_amr_magnetic_energy:.4f}, "
        f"rank_diff={rep.max_rank_partition_diff:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
