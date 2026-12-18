"""Self-tested electromagnetic probe/AMR-slice Fourier `R(omega), T(omega)` and Faraday observables (`Step 4.2`)."""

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
from amos_vv.exact.fresnel_plasma import ColdPlasmaLayer, redheffer_slab_rt, synthesize_pulse_probes
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables.norms import neumaier_sum, observed_order

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class FresnelSpectralObservable:
    """Extracted complex reflection/transmission spectra from front and rear vacuum probes or AMR slices."""

    omega: np.ndarray
    r_complex: np.ndarray
    t_complex: np.ndarray
    power_sum: np.ndarray
    incident_spectrum_amp: np.ndarray
    active_mask: np.ndarray


@dataclass(frozen=True)
class EmSpectralSelfTestReport:
    """Quantitative verification report returned by `run_em_spectral_self_test`."""

    max_r_error: float
    max_t_error: float
    max_unitarity_error: float
    p_obs_amr_plane: float
    max_rank_partition_diff: float


def extract_amr_transverse_plane_average(
    snap: AdamSnapshot,
    x_plane: float,
    field_names: Sequence[str] = ("Dy", "Bz"),
) -> dict[str, float]:
    """Compute exact `k_perp = 0` transverse plane average at `x = x_plane` on a multi-rank AMR octree snapshot.

    Uses `PRISM`'s tent-interpolation weights along `x` (`max(0, 1 - |x_plane - xc| / dx)`) weighted by each block's
    transverse cell area `dy * dz`, accumulated in canonical spatial block order via Neumaier summation so multi-rank
    partitions agree bitwise / to `<= 1e-15`.
    """
    ordered_blocks = sorted(
        snap.blocks,
        key=lambda b: (
            int(b.level),
            round(float(b.origin[0]), 12),
            round(float(b.origin[1]), 12),
            round(float(b.origin[2]), 12),
        ),
    )
    weight_terms: list[float] = []
    field_terms: dict[str, list[float]] = {fn: [] for fn in field_names}

    for blk in ordered_blocks:
        dx = float(blk.dxyz[0])
        dy = float(blk.dxyz[1])
        dz = float(blk.dxyz[2])
        xc = float(blk.origin[0]) + (np.arange(blk.fields[field_names[0]].shape[0], dtype=np.float64) + 0.5) * dx
        wx = np.maximum(0.0, 1.0 - np.abs(float(x_plane) - xc) / dx)
        if not np.any(wx > 0.0):
            continue
        area_yz = dy * dz
        ny = blk.fields[field_names[0]].shape[1]
        nz = blk.fields[field_names[0]].shape[2]
        active_i = np.nonzero(wx > 0.0)[0]
        for i_idx in active_i:
            w_slice = float(wx[i_idx]) * area_yz
            weight_terms.append(w_slice * float(ny * nz))
            for fn in field_names:
                slab_vals = np.asarray(blk.fields[fn][i_idx, :, :], dtype=np.float64).ravel()
                field_terms[fn].append(w_slice * neumaier_sum(slab_vals))

    denom = neumaier_sum(np.asarray(weight_terms, dtype=np.float64))
    if denom <= 0.0:
        raise ValueError(f"Plane x={x_plane} does not intersect any AMR block in snapshot step={snap.step}")

    return {fn: neumaier_sum(np.asarray(terms, dtype=np.float64)) / denom for fn, terms in field_terms.items()}


def read_prism_probe_trace(
    probe_path: Path,
    e_col: str = "Dy",
    b_col: str = "Bz",
    eps0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a `PRISM` point (`*-probe_NN.dat`) or plane (`*-plane_NN.dat`) ASCII trace onto `(time, E, B)`.

    Automatically collapses `(i, j)` plane-probe lattices onto their `k_perp = 0` transverse mean per saved step and
    drops any trailing off-cadence final dump, matching `prism_fresnel_probes.m`.
    """
    lines = [ln.strip() for ln in probe_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header_tokens: list[str] = []
    data_rows: list[list[float]] = []
    for ln in lines:
        if ln.startswith("#") or ln[0].isalpha():
            cleaned = ln.lstrip("#").replace(",", " ").split()
            if cleaned:
                header_tokens = cleaned
            continue
        data_rows.append([float(tok) for tok in ln.split()])

    if not header_tokens or not data_rows:
        raise ValueError(f"Probe file {probe_path} contains no header or numeric rows")

    arr = np.asarray(data_rows, dtype=np.float64)
    col_idx = {name: idx for idx, name in enumerate(header_tokens)}
    for req in ("it", "time", e_col, b_col):
        if req not in col_idx:
            raise ValueError(f"Probe file {probe_path} missing required column {req!r} in {header_tokens}")

    has_plane_ij = ("i" in col_idx) and ("j" in col_idx)
    if has_plane_ij:
        # Group consecutive rows sharing identical iteration `it`
        its_raw = arr[:, col_idx["it"]]
        unique_its, inv = np.unique(its_raw, return_inverse=True)
        n_steps = unique_its.size
        counts = np.bincount(inv)
        n_q = int(counts[0])
        valid_steps = [s for s in range(n_steps) if counts[s] == n_q]
        it_series = unique_its[valid_steps]
        t_series = np.array([float(np.mean(arr[inv == s, col_idx["time"]])) for s in valid_steps], dtype=np.float64)
        e_series = np.array(
            [float(np.mean(arr[inv == s, col_idx[e_col]])) / float(eps0) for s in valid_steps], dtype=np.float64
        )
        b_series = np.array([float(np.mean(arr[inv == s, col_idx[b_col]])) for s in valid_steps], dtype=np.float64)
    else:
        it_series = arr[:, col_idx["it"]]
        t_series = arr[:, col_idx["time"]]
        e_series = arr[:, col_idx[e_col]] / float(eps0)
        b_series = arr[:, col_idx[b_col]]

    if it_series.size >= 3:
        cadence = float(it_series[1] - it_series[0])
        if cadence > 0.0:
            on_cadence = np.abs(np.mod(it_series - it_series[0], cadence)) < 1.0e-9
            t_series = t_series[on_cadence]
            e_series = e_series[on_cadence]
            b_series = b_series[on_cadence]

    return t_series, e_series, b_series


def extract_fresnel_rt_spectra(
    times: np.ndarray,
    e_front: np.ndarray,
    b_front: np.ndarray,
    e_rear: np.ndarray,
    b_rear: np.ndarray,
    x_front: float,
    x_rear: float,
    slab_x1: float,
    slab_x2: float,
    c_light: float = 1.0,
    verse: float = 1.0,
    spectral_floor: float = 1.0e-3,
    t_window_max: float | None = None,
) -> FresnelSpectralObservable:
    """Extract complex `R(omega)` and `T(omega)` (`exp(-i omega t)` convention) from front/rear probe histories."""
    t = np.asarray(times, dtype=np.float64)
    ef = np.asarray(e_front, dtype=np.float64).copy()
    bf = np.asarray(b_front, dtype=np.float64).copy()
    er = np.asarray(e_rear, dtype=np.float64).copy()
    br = np.asarray(b_rear, dtype=np.float64).copy()

    if not (t.size == ef.size == bf.size == er.size == br.size and t.size >= 8):
        raise ValueError("Probe time and field traces must be equal-length 1-D arrays with >= 8 samples")
    dt = float(t[1] - t[0])

    if t_window_max is not None:
        mask_t = t <= float(t_window_max)
        t = t[mask_t]
        ef, bf, er, br = ef[mask_t], bf[mask_t], er[mask_t], br[mask_t]

    s = 1.0 if float(verse) >= 0.0 else -1.0
    c = float(c_light)

    # Characteristic wave splitting: F_+ travels along +s*x, F_- travels along -s*x
    fp_front = 0.5 * (ef + s * c * bf)
    fm_front = 0.5 * (ef - s * c * bf)
    fp_rear = 0.5 * (er + s * c * br)

    # Forward Fourier transform in physical exp(-i omega t) convention: F_phys(w) = dt * conj(rfft(f)) * exp(+i w t[0])
    n_t = t.size
    w_all = 2.0 * np.pi * np.fft.rfftfreq(n_t, d=dt)
    nz = w_all > 0.0
    w = w_all[nz]
    t0_phase = np.exp(1j * w * float(t[0]))

    fp_f_hat = dt * np.conj(np.fft.rfft(fp_front)[nz]) * t0_phase
    fm_f_hat = dt * np.conj(np.fft.rfft(fm_front)[nz]) * t0_phase
    fp_r_hat = dt * np.conj(np.fft.rfft(fp_rear)[nz]) * t0_phase

    # Propagate wave phasors to the slab boundaries x_1 (front) and x_2 (rear)
    dist_front = s * (float(slab_x1) - float(x_front))
    dist_rear = s * (float(x_rear) - float(slab_x2))
    if dist_front < -1.0e-12 or dist_rear < -1.0e-12:
        raise ValueError("Front probe must lie upstream of slab_x1 and rear probe downstream of slab_x2")

    inc_at_x1 = fp_f_hat * np.exp(1j * (w / c) * dist_front)
    refl_at_x1 = fm_f_hat * np.exp(-1j * (w / c) * dist_front)
    tran_at_x2 = fp_r_hat * np.exp(-1j * (w / c) * dist_rear)

    inc_amp = np.abs(inc_at_x1)
    peak_amp = max(float(np.max(inc_amp)), 1.0e-30)
    active = inc_amp >= float(spectral_floor) * peak_amp

    safe_inc = np.where(active, inc_at_x1, 1.0 + 0.0j)
    r_obs = np.where(active, refl_at_x1 / safe_inc, 0.0 + 0.0j)
    t_obs = np.where(active, tran_at_x2 / safe_inc, 0.0 + 0.0j)
    p_sum = np.abs(r_obs) ** 2 + np.abs(t_obs) ** 2

    return FresnelSpectralObservable(
        omega=w,
        r_complex=r_obs,
        t_complex=t_obs,
        power_sum=p_sum,
        incident_spectrum_amp=inc_amp,
        active_mask=active,
    )


def run_em_spectral_self_test() -> EmSpectralSelfTestReport:
    """Run analytical self-test on stratified dispersive Fresnel probes and 64-block 2-level AMR slices.

    Raises
    ------
    ObservableSelfTestError
        If `R(omega), T(omega)` extraction error exceeds `1e-5`, AMR slice order `< 1.95`, or multi-rank diff `> 1e-15`.
    """
    layers = (
        ColdPlasmaLayer(thickness=0.12, omega_pe=2.4),
        ColdPlasmaLayer(thickness=0.26, omega_pe=4.0),
        ColdPlasmaLayer(thickness=0.12, omega_pe=2.4),
    )
    c_light = 1.0
    slab_x1 = 0.0
    slab_x2 = 0.50
    x_front = -0.35
    x_rear = 0.85

    # Wide clean time window capturing incident pulse + dispersive Fabry-Perot ringing down to < 1e-12
    times = np.linspace(0.0, 80.0, 4096, endpoint=False, dtype=np.float64)
    synth = synthesize_pulse_probes(
        times=times,
        probe_x=[x_front, x_rear],
        layers=layers,
        slab_x1=slab_x1,
        x0_pulse=-1.6,
        sigma_x=0.16,
        k0_carrier=0.0,
        amp=1.0,
        c_light=c_light,
        mode="TE",
    )
    obs = extract_fresnel_rt_spectra(
        times=times,
        e_front=synth["E"][0],
        b_front=synth["B"][0],
        e_rear=synth["E"][1],
        b_rear=synth["B"][1],
        x_front=x_front,
        x_rear=x_rear,
        slab_x1=slab_x1,
        slab_x2=slab_x2,
        c_light=c_light,
        spectral_floor=2.0e-2,
    )
    w_act = obs.omega[obs.active_mask]
    if w_act.size < 20:
        raise ObservableSelfTestError(f"em_spectral self-test activated too few frequency bins: {w_act.size}")

    r_ex, t_ex = redheffer_slab_rt(w_act, layers, mode="TE", c_light=c_light)
    max_r_err = float(np.max(np.abs(obs.r_complex[obs.active_mask] - r_ex)))
    max_t_err = float(np.max(np.abs(obs.t_complex[obs.active_mask] - t_ex)))
    max_unit_err = float(np.max(np.abs(obs.power_sum[obs.active_mask] - 1.0)))

    if max(max_r_err, max_t_err) > 1.0e-5:
        raise ObservableSelfTestError(
            f"em_spectral self-test R/T error ({max_r_err:.3e}, {max_t_err:.3e}) exceeds 1e-5 gate"
        )

    # 2. 64-block 2-level AMR octree transverse plane-average convergence + 1-rank vs 4-rank invariance
    blocks = build_synthetic_2level_octree_64()
    x_slice = 0.23
    # Analytic field with transverse k_perp != 0 modes (which integrate to 0 over [-1.5, 1.5]^2) + smooth 1-D wave!
    ey_exact = float(np.exp(-0.4 * x_slice**2) * np.cos(2.1 * x_slice))
    bz_exact = 0.85 * ey_exact

    def _em_amr_fields(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _dxyz: np.ndarray, _lvl: int
    ) -> dict[str, np.ndarray]:
        k_perp = (2.0 * np.pi) / 3.0
        ey = np.exp(-0.4 * xx * xx) * np.cos(2.1 * xx) + 0.35 * np.sin(k_perp * yy) * np.cos(k_perp * zz)
        bz = 0.85 * np.exp(-0.4 * xx * xx) * np.cos(2.1 * xx) - 0.25 * np.cos(2.0 * k_perp * yy)
        return {"Dy": ey, "Bz": bz}

    errs: list[float] = []
    hs: list[float] = []
    rank_diff = 0.0
    with tempfile.TemporaryDirectory(prefix="amos_selftest_em_spec_") as tmp_str:
        tmp = Path(tmp_str)
        for nc in (8, 16):
            r1 = tmp / f"amr_n{nc}_r1"
            write_synthetic_adam_run(r1, blocks, cells_per_axis=nc, field_fn=_em_amr_fields, n_ranks=1)
            snap1 = AdamRun(r1).load_step(100)
            avg1 = extract_amr_transverse_plane_average(snap1, x_plane=x_slice, field_names=("Dy", "Bz"))
            err = max(abs(avg1["Dy"] - ey_exact), abs(avg1["Bz"] - bz_exact))
            errs.append(err)
            hs.append(1.0 / float(nc))

            if nc == 8:
                r4 = tmp / f"amr_n{nc}_r4"
                write_synthetic_adam_run(r4, blocks, cells_per_axis=nc, field_fn=_em_amr_fields, n_ranks=4)
                snap4 = AdamRun(r4).load_step(100)
                avg4 = extract_amr_transverse_plane_average(snap4, x_plane=x_slice, field_names=("Dy", "Bz"))
                rank_diff = max(abs(avg1["Dy"] - avg4["Dy"]), abs(avg1["Bz"] - avg4["Bz"]))

    p_obs = observed_order(errs[0], errs[1], hs[0], hs[1])
    if p_obs < 1.95:
        raise ObservableSelfTestError(f"em_spectral AMR plane average observed order {p_obs:.4f} < 1.95")
    if rank_diff > 1.0e-15:
        raise ObservableSelfTestError(f"em_spectral 1-rank vs 4-rank diff {rank_diff:.3e} > 1e-15")

    return EmSpectralSelfTestReport(
        max_r_error=max_r_err,
        max_t_error=max_t_err,
        max_unitarity_error=max_unit_err,
        p_obs_amr_plane=p_obs,
        max_rank_partition_diff=rank_diff,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m amos_vv.observables.em_spectral --self-test`."""
    parser = argparse.ArgumentParser(description="AMOS EM spectral Fresnel & AMR-slice observable operator.")
    parser.add_argument("--self-test", action="store_true", required=True, help="Run analytical self-test.")
    parser.parse_args(argv)
    try:
        rep = run_em_spectral_self_test()
    except ObservableSelfTestError as exc:
        print(f"em_spectral self-test: FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"em_spectral self-test: ok (max_R_err={rep.max_r_error:.2e}, max_T_err={rep.max_t_error:.2e}, "
        f"p_obs_amr={rep.p_obs_amr_plane:.4f}, rank_diff={rep.max_rank_partition_diff:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
