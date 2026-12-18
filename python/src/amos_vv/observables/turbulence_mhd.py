"""Self-tested 3-D AMR compressible MHD turbulence budgets and isotropic shell spectra (Step 3.4)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.fft import rfftn as scipy_rfftn

from amos_vv.adam_io.octree import AdamBlock, AdamRun, AdamSnapshot
from amos_vv.adam_io.synthetic import (
    build_synthetic_2level_octree_64,
    write_synthetic_adam_run,
)
from amos_vv.codegen.mms_ns_periodic import VISC_POWER, VISC_SUTHERLAND
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables.norms import neumaier_sum, observed_order

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class MhdTurbulenceTransport:
    """Transport parameters matching FLUME's `compute_turbulence_integrands` and Ohmic diffusivity."""

    mu0_visc: float = 4.0e-3
    zeta_bulk: float = 0.0
    eta_mhd: float = 4.0e-3
    visc_law: int = VISC_SUTHERLAND
    t_ref: float = 1.0
    s_suth: float = 0.4042
    visc_exp: float = 0.75
    r_gas: float = 1.0


@dataclass(frozen=True)
class MhdTurbulenceObservables:
    """Volume-averaged compressible MHD turbulence budgets and 3-D isotropic shell spectra extracted from an AMR run."""

    volume: float
    e_kin: float
    e_mag: float
    enstrophy: float
    eps_s: float
    eps_d: float
    eps_visc_work: float
    p_dilatation: float
    eps_eta: float
    k_shells: np.ndarray
    spectrum_kin: np.ndarray
    spectrum_mag: np.ndarray


@dataclass(frozen=True)
class TurbulenceMhdSelfTestReport:
    """Outcome of `turbulence_mhd --self-test` across uniform 4th-order and composite 2-level AMR octree ladders."""

    p_obs_uniform: dict[str, float]
    p_obs_amr_2level: dict[str, float]
    finest_amr_errors: dict[str, float]
    max_rank_partition_diff: float
    parseval_mag_rel_err: float


def _eval_viscosity(temp: np.ndarray, tr: MhdTurbulenceTransport) -> np.ndarray:
    """Evaluate dynamic viscosity `mu(T)` matching `adam_flume_dissipation_library::temperature_law`."""
    if tr.visc_law == VISC_SUTHERLAND:
        ratio = temp / tr.t_ref
        return tr.mu0_visc * (ratio * np.sqrt(ratio)) * ((tr.t_ref + tr.s_suth) / (temp + tr.s_suth))
    if tr.visc_law == VISC_POWER:
        return tr.mu0_visc * ((temp / tr.t_ref) ** tr.visc_exp)
    return np.full_like(temp, tr.mu0_visc, dtype=np.float64)


class _PeriodicOctreeIndex:
    """O(1) periodic block locator and 27-point triquadratic Lagrange evaluator over an `AdamSnapshot`."""

    def __init__(self, snap: AdamSnapshot) -> None:
        if not snap.blocks:
            raise ObservableSelfTestError("AdamSnapshot contains 0 blocks")
        self.blocks: tuple[AdamBlock, ...] = snap.blocks
        self.origin_min = np.min(np.stack([b.origin for b in self.blocks], axis=0), axis=0)
        self.upper_max = np.max(np.stack([b.upper for b in self.blocks], axis=0), axis=0)
        self.domain_len = self.upper_max - self.origin_min
        if np.any(self.domain_len <= 0.0):
            raise ObservableSelfTestError(f"Invalid periodic domain extent {self.domain_len}")

        max_lvl = max(b.level for b in self.blocks)
        ref_fine = next(b for b in self.blocks if b.level == max_lvl)
        self.dxyz_fine = ref_fine.dxyz.copy()
        self.block_span_fine = ref_fine.dxyz * np.asarray(ref_fine.shape, dtype=np.float64)

        m_counts = np.rint(self.domain_len / self.block_span_fine).astype(np.int64)
        if np.any(m_counts < 1) or not np.allclose(
            m_counts.astype(np.float64) * self.block_span_fine,
            self.domain_len,
            rtol=1.0e-9,
            atol=1.0e-11,
        ):
            raise ObservableSelfTestError("Octree blocks do not tile a periodic Cartesian box")
        self.grid_counts = tuple(int(v) for v in m_counts)
        self.owner_lut = np.full(self.grid_counts, -1, dtype=np.int64)

        for idx, blk in enumerate(self.blocks):
            i0 = np.rint((blk.origin - self.origin_min) / self.block_span_fine).astype(np.int64)
            i1 = np.rint((blk.upper - self.origin_min) / self.block_span_fine).astype(np.int64)
            self.owner_lut[i0[0] : i1[0], i0[1] : i1[1], i0[2] : i1[2]] = idx

        if np.any(self.owner_lut < 0):
            raise ObservableSelfTestError("Octree leaf blocks leave uncovered gaps in periodic domain")

    def sample_periodic_points(
        self,
        xw: np.ndarray,
        yw: np.ndarray,
        zw: np.ndarray,
        field_names: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Evaluate `field_names` at points `(xw, yw, zw)` via periodic 27-point triquadratic interpolation."""
        flat_x = self.origin_min[0] + np.mod(xw.ravel() - self.origin_min[0], self.domain_len[0])
        flat_y = self.origin_min[1] + np.mod(yw.ravel() - self.origin_min[1], self.domain_len[1])
        flat_z = self.origin_min[2] + np.mod(zw.ravel() - self.origin_min[2], self.domain_len[2])

        gx = np.clip(
            np.floor((flat_x - self.origin_min[0]) / self.block_span_fine[0]).astype(np.int64),
            0,
            self.grid_counts[0] - 1,
        )
        gy = np.clip(
            np.floor((flat_y - self.origin_min[1]) / self.block_span_fine[1]).astype(np.int64),
            0,
            self.grid_counts[1] - 1,
        )
        gz = np.clip(
            np.floor((flat_z - self.origin_min[2]) / self.block_span_fine[2]).astype(np.int64),
            0,
            self.grid_counts[2] - 1,
        )
        owners = self.owner_lut[gx, gy, gz]

        n_pts = flat_x.size
        out = {fname: np.empty(n_pts, dtype=np.float64) for fname in field_names}

        for b_idx in np.unique(owners):
            mask = owners == b_idx
            blk = self.blocks[int(b_idx)]
            ni, nj, nk = blk.shape
            if min(ni, nj, nk) < 3:
                raise ObservableSelfTestError(f"Block {blk.block_id} shape {blk.shape} must be >= 3 per axis")

            uc = (flat_x[mask] - blk.origin[0]) / blk.dxyz[0] - 0.5
            vc = (flat_y[mask] - blk.origin[1]) / blk.dxyz[1] - 0.5
            wc = (flat_z[mask] - blk.origin[2]) / blk.dxyz[2] - 0.5

            i_base = np.clip(np.rint(uc).astype(np.int64) - 1, 0, ni - 3)
            j_base = np.clip(np.rint(vc).astype(np.int64) - 1, 0, nj - 3)
            k_base = np.clip(np.rint(wc).astype(np.int64) - 1, 0, nk - 3)

            sx = uc - (i_base.astype(np.float64) + 1.0)
            sy = vc - (j_base.astype(np.float64) + 1.0)
            sz = wc - (k_base.astype(np.float64) + 1.0)

            wx = (0.5 * sx * (sx - 1.0), 1.0 - sx * sx, 0.5 * sx * (sx + 1.0))
            wy = (0.5 * sy * (sy - 1.0), 1.0 - sy * sy, 0.5 * sy * (sy + 1.0))
            wz = (0.5 * sz * (sz - 1.0), 1.0 - sz * sz, 0.5 * sz * (sz + 1.0))

            for fname in field_names:
                arr = blk.fields[fname]
                acc = np.zeros(sx.size, dtype=np.float64)
                for a in range(3):
                    ia = i_base + a
                    wxa = wx[a]
                    for b_off in range(3):
                        jb = j_base + b_off
                        wxy = wxa * wy[b_off]
                        for c_off in range(3):
                            kc = k_base + c_off
                            acc += (wxy * wz[c_off]) * arr[ia, jb, kc]
                out[fname][mask] = acc

        return {fname: val.reshape(xw.shape) for fname, val in out.items()}

    def block_with_ghosts(self, blk: AdamBlock, field_names: Sequence[str], ng: int = 2) -> dict[str, np.ndarray]:
        """Return `(ni + 2*ng, nj + 2*ng, nk + 2*ng)` ghost-extended arrays for `blk`."""
        ni, nj, nk = blk.shape
        padded_shape = (ni + 2 * ng, nj + 2 * ng, nk + 2 * ng)
        padded = {fname: np.empty(padded_shape, dtype=np.float64) for fname in field_names}
        for fname in field_names:
            padded[fname][ng:-ng, ng:-ng, ng:-ng] = blk.fields[fname]

        interior_mask = np.zeros(padded_shape, dtype=bool)
        interior_mask[ng:-ng, ng:-ng, ng:-ng] = True
        ghost_mask = ~interior_mask

        ii = np.arange(-ng, ni + ng, dtype=np.float64) + 0.5
        jj = np.arange(-ng, nj + ng, dtype=np.float64) + 0.5
        kk = np.arange(-ng, nk + ng, dtype=np.float64) + 0.5
        gx, gy, gz = np.meshgrid(
            blk.origin[0] + ii * blk.dxyz[0],
            blk.origin[1] + jj * blk.dxyz[1],
            blk.origin[2] + kk * blk.dxyz[2],
            indexing="ij",
        )
        sampled = self.sample_periodic_points(gx[ghost_mask], gy[ghost_mask], gz[ghost_mask], field_names)
        for fname in field_names:
            padded[fname][ghost_mask] = sampled[fname]
        return padded


def _grad4_interior(arr_pad: np.ndarray, dxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate FLUME's 4th-order centered gradient `(df/dx, df/dy, df/dz)` over interior `[2:-2, 2:-2, 2:-2]`."""
    df_dx = (
        8.0 * (arr_pad[3:-1, 2:-2, 2:-2] - arr_pad[1:-3, 2:-2, 2:-2])
        - (arr_pad[4:, 2:-2, 2:-2] - arr_pad[:-4, 2:-2, 2:-2])
    ) / (12.0 * float(dxyz[0]))
    df_dy = (
        8.0 * (arr_pad[2:-2, 3:-1, 2:-2] - arr_pad[2:-2, 1:-3, 2:-2])
        - (arr_pad[2:-2, 4:, 2:-2] - arr_pad[2:-2, :-4, 2:-2])
    ) / (12.0 * float(dxyz[1]))
    df_dz = (
        8.0 * (arr_pad[2:-2, 2:-2, 3:-1] - arr_pad[2:-2, 2:-2, 1:-3])
        - (arr_pad[2:-2, 2:-2, 4:] - arr_pad[2:-2, 2:-2, :-4])
    ) / (12.0 * float(dxyz[2]))
    return df_dx, df_dy, df_dz


def compute_mhd_turbulence_observables(
    snap: AdamSnapshot,
    transport: MhdTurbulenceTransport | None = None,
    compute_spectra: bool = True,
) -> MhdTurbulenceObservables:
    """Extract rank-invariant 3-D AMR compressible MHD turbulence budgets and isotropic shell spectra `E_{K,M}(k)`."""
    tr = transport if transport is not None else MhdTurbulenceTransport()
    idx = _PeriodicOctreeIndex(snap)

    available = set(snap.field_names)
    has_mag = {"Bx", "By", "Bz"}.issubset(available)
    grad_fields = ["u", "v", "w", "Bx", "By", "Bz"] if has_mag else ["u", "v", "w"]

    vol_terms: list[float] = []
    ek_terms: list[float] = []
    em_terms: list[float] = []
    enst_terms: list[float] = []
    es_terms: list[float] = []
    ed_terms: list[float] = []
    ev_terms: list[float] = []
    pd_terms: list[float] = []
    eeta_terms: list[float] = []

    for blk in snap.blocks:
        dv = blk.cell_volume
        n_cells = int(blk.shape[0] * blk.shape[1] * blk.shape[2])
        vol_terms.append(dv * float(n_cells))

        rho = blk.fields["rho"]
        u = blk.fields["u"]
        v = blk.fields["v"]
        w = blk.fields["w"]
        p_gas = blk.fields["p"] if "p" in blk.fields else rho * tr.r_gas * blk.fields["T"]
        temp = blk.fields["T"] if "T" in blk.fields else p_gas / (rho * tr.r_gas)

        pad = idx.block_with_ghosts(blk, grad_fields, ng=2)
        ux, uy, uz = _grad4_interior(pad["u"], blk.dxyz)
        vx, vy, vz = _grad4_interior(pad["v"], blk.dxyz)
        wx, wy, wz = _grad4_interior(pad["w"], blk.dxyz)

        mu = _eval_viscosity(temp, tr)
        theta = ux + vy + wz
        om_x = wy - vz
        om_y = uz - wx
        om_z = vx - uy
        om_sq = om_x * om_x + om_y * om_y + om_z * om_z

        s12 = uy + vx
        s13 = uz + wx
        s23 = vz + wy
        visc_work = mu * (s12 * s12 + s13 * s13 + s23 * s23 + 2.0 * (ux * ux + vy * vy + wz * wz)) + (
            tr.zeta_bulk - (2.0 / 3.0) * mu
        ) * (theta * theta)

        ek_terms.append(float((0.5 * rho * (u * u + v * v + w * w)).sum(dtype=np.float64)) * dv)
        enst_terms.append(float((0.5 * rho * om_sq).sum(dtype=np.float64)) * dv)
        es_terms.append(float((mu * om_sq).sum(dtype=np.float64)) * dv)
        ed_terms.append(float((((4.0 / 3.0) * mu + tr.zeta_bulk) * (theta * theta)).sum(dtype=np.float64)) * dv)
        ev_terms.append(float(visc_work.sum(dtype=np.float64)) * dv)
        pd_terms.append(float((p_gas * theta).sum(dtype=np.float64)) * dv)

        if has_mag:
            bx = blk.fields["Bx"]
            by = blk.fields["By"]
            bz = blk.fields["Bz"]
            _, bxy, bxz = _grad4_interior(pad["Bx"], blk.dxyz)
            byx, _, byz = _grad4_interior(pad["By"], blk.dxyz)
            bzx, bzy, _ = _grad4_interior(pad["Bz"], blk.dxyz)
            jx = bzy - byz
            jy = bxz - bzx
            jz = byx - bxy
            em_terms.append(float((0.5 * (bx * bx + by * by + bz * bz)).sum(dtype=np.float64)) * dv)
            eeta_terms.append(float((tr.eta_mhd * (jx * jx + jy * jy + jz * jz)).sum(dtype=np.float64)) * dv)
        else:
            em_terms.append(0.0)
            eeta_terms.append(0.0)

    total_vol = neumaier_sum(vol_terms)
    if compute_spectra:
        k_shells, spec_k, spec_m = compute_mhd_shell_spectra(snap, index=idx)
    else:
        k_shells = np.zeros(0, dtype=np.float64)
        spec_k = np.zeros(0, dtype=np.float64)
        spec_m = np.zeros(0, dtype=np.float64)

    return MhdTurbulenceObservables(
        volume=total_vol,
        e_kin=neumaier_sum(ek_terms) / total_vol,
        e_mag=neumaier_sum(em_terms) / total_vol,
        enstrophy=neumaier_sum(enst_terms) / total_vol,
        eps_s=neumaier_sum(es_terms) / total_vol,
        eps_d=neumaier_sum(ed_terms) / total_vol,
        eps_visc_work=neumaier_sum(ev_terms) / total_vol,
        p_dilatation=neumaier_sum(pd_terms) / total_vol,
        eps_eta=neumaier_sum(eeta_terms) / total_vol,
        k_shells=k_shells,
        spectrum_kin=spec_k,
        spectrum_mag=spec_m,
    )


def compute_mhd_shell_spectra(
    snap: AdamSnapshot,
    index: _PeriodicOctreeIndex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3-D isotropic kinetic and magnetic shell spectra `E_K(k), E_M(k)` on the finest AMR level lattice."""
    idx = index if index is not None else _PeriodicOctreeIndex(snap)
    nx, ny, nz = (int(v) for v in np.rint(idx.domain_len / idx.dxyz_fine))
    x1 = idx.origin_min[0] + (np.arange(nx, dtype=np.float64) + 0.5) * idx.dxyz_fine[0]
    y1 = idx.origin_min[1] + (np.arange(ny, dtype=np.float64) + 0.5) * idx.dxyz_fine[1]
    z1 = idx.origin_min[2] + (np.arange(nz, dtype=np.float64) + 0.5) * idx.dxyz_fine[2]
    xg, yg, zg = np.meshgrid(x1, y1, z1, indexing="ij")

    has_mag = {"Bx", "By", "Bz"}.issubset(set(snap.field_names))
    want = ["rho", "u", "v", "w", "Bx", "By", "Bz"] if has_mag else ["rho", "u", "v", "w"]
    uni = idx.sample_periodic_points(xg, yg, zg, want)

    sr = np.sqrt(np.maximum(uni["rho"], 0.0))
    w0 = scipy_rfftn(sr * uni["u"])
    w1 = scipy_rfftn(sr * uni["v"])
    w2 = scipy_rfftn(sr * uni["w"])

    nx_i = np.fft.fftfreq(nx, d=1.0 / nx)
    ny_i = np.fft.fftfreq(ny, d=1.0 / ny)
    nz_i = np.fft.rfftfreq(nz, d=1.0 / nz)
    n1, n2, n3 = np.meshgrid(nx_i, ny_i, nz_i, indexing="ij")

    lx, ly, lz = (float(v) for v in idx.domain_len)
    kx = (2.0 * np.pi / lx) * n1
    ky = (2.0 * np.pi / ly) * n2
    kz = (2.0 * np.pi / lz) * n3
    k0_fund = 2.0 * np.pi / max(lx, ly, lz)
    shell_idx = np.floor(np.sqrt(kx * kx + ky * ky + kz * kz) / k0_fund + 0.5).astype(np.int64)
    k_max = max(1, min(nx, ny, nz) // 3)
    k_shells = np.arange(1, k_max + 1, dtype=np.float64)

    rfft_w = np.full(nz_i.size, 2.0, dtype=np.float64)
    rfft_w[0] = 1.0
    if nz % 2 == 0:
        rfft_w[-1] = 1.0
    weights = rfft_w[None, None, :] / (2.0 * float(nx * ny * nz) ** 2)

    ek_mode = weights * (np.abs(w0) ** 2 + np.abs(w1) ** 2 + np.abs(w2) ** 2)
    flat_sh = shell_idx.ravel()
    valid = (flat_sh >= 1) & (flat_sh <= k_max)
    spec_k = np.bincount(flat_sh[valid], weights=ek_mode.ravel()[valid], minlength=k_max + 1)[1:].astype(np.float64)

    if has_mag:
        b0 = scipy_rfftn(uni["Bx"])
        b1 = scipy_rfftn(uni["By"])
        b2 = scipy_rfftn(uni["Bz"])
        em_mode = weights * (np.abs(b0) ** 2 + np.abs(b1) ** 2 + np.abs(b2) ** 2)
        spec_m = np.bincount(flat_sh[valid], weights=em_mode.ravel()[valid], minlength=k_max + 1)[1:].astype(np.float64)
    else:
        spec_m = np.zeros_like(spec_k)

    return k_shells, spec_k, spec_m


def _build_uniform_octree_8() -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Construct an 8-block `2 x 2 x 2` uniform periodic root octree on `[-0.5, 0.5]^3`."""
    specs: list[tuple[np.ndarray, np.ndarray, int]] = []
    b_len = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                origin = np.array([-0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz], dtype=np.float64)
                specs.append((origin, b_len.copy(), 0))
    return specs


def _analytic_mhd_tgv_fields_and_truth(
    transport: MhdTurbulenceTransport,
    rho0: float = 1.0,
    a_rho: float = 0.15,
    t0: float = 1.0,
    a_t: float = 0.15,
    v0: float = 1.0,
    alpha_d: float = 0.12,
    b0: float = 0.60,
) -> tuple[dict[str, float], object]:
    """Build closed-form 3-D compressible Sutherland MHD Taylor-Green fields and exact volume-averaged budgets."""
    nodes, weights = leggauss(64)
    xs = 0.5 * nodes
    ws = 0.5 * weights
    xi_q = 2.0 * np.pi * xs
    t_q = t0 + a_t * np.cos(xi_q)
    mu_q = _eval_viscosity(t_q, transport)

    exact_e_kin = 0.125 * rho0 * (v0 * v0) + 0.75 * rho0 * (alpha_d * alpha_d)
    exact_e_mag = 0.375 * (b0 * b0)
    exact_eps_eta = 9.0 * (np.pi**2) * transport.eta_mhd * (b0 * b0)
    exact_eps_s = float(np.sum(ws * mu_q * (np.pi**2) * (v0 * v0) * (1.0 + 4.0 * (np.sin(xi_q) ** 2))))
    exact_eps_d = float(
        np.sum(
            ws
            * (((4.0 / 3.0) * mu_q + transport.zeta_bulk) * 16.0 * (np.pi**2) * (alpha_d * alpha_d))
            * (1.0 + (np.cos(2.0 * xi_q) ** 2))
        )
    )
    exact_p_dil = 2.0 * np.pi * alpha_d * transport.r_gas * a_rho * t0

    truth = {
        "e_kin": exact_e_kin,
        "e_mag": exact_e_mag,
        "eps_s": exact_eps_s,
        "eps_d": exact_eps_d,
        "eps_eta": exact_eps_eta,
        "p_dilatation": exact_p_dil,
    }

    def _field_gen(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        _dxyz: np.ndarray,
        _level: int,
    ) -> dict[str, np.ndarray]:
        xi = 2.0 * np.pi * x
        ey = 2.0 * np.pi * y
        ze = 2.0 * np.pi * z
        rho = rho0 + a_rho * np.cos(2.0 * xi)
        temp = t0 + a_t * np.cos(xi)
        p_gas = rho * transport.r_gas * temp
        u = v0 * np.sin(xi) * np.cos(ey) * np.cos(ze) + alpha_d * np.sin(2.0 * xi)
        v = -v0 * np.cos(xi) * np.sin(ey) * np.cos(ze) + alpha_d * np.sin(2.0 * ey)
        w = alpha_d * np.sin(2.0 * ze)
        bx = b0 * np.cos(xi) * np.sin(ey) * np.sin(ze)
        by = b0 * np.sin(xi) * np.cos(ey) * np.sin(ze)
        bz = -2.0 * b0 * np.sin(xi) * np.sin(ey) * np.cos(ze)
        return {"rho": rho, "p": p_gas, "T": temp, "u": u, "v": v, "w": w, "Bx": bx, "By": by, "Bz": bz}

    return truth, _field_gen


def run_turbulence_mhd_self_test() -> TurbulenceMhdSelfTestReport:
    """Execute mandatory `--self-test` verifying uniform 4th-order, 2-level AMR, and rank-invariance gates."""
    transport = MhdTurbulenceTransport(
        mu0_visc=4.0e-3,
        zeta_bulk=0.0,
        eta_mhd=4.0e-3,
        visc_law=VISC_SUTHERLAND,
        t_ref=1.0,
        s_suth=0.4042,
        r_gas=1.0,
    )
    truth, field_fn = _analytic_mhd_tgv_fields_and_truth(transport)
    deriv_budgets = ("eps_s", "eps_d", "eps_eta")
    all_budgets = ("e_kin", "e_mag", "eps_s", "eps_d", "eps_eta")

    with tempfile.TemporaryDirectory(prefix="amos_turb_mhd_st_") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Uniform 8-block periodic octree ladder: verify 4th-order derivative stencil (`p_obs >= 3.95`)
        uni_specs = _build_uniform_octree_8()
        uni_n = (12, 24)
        uni_obs: list[MhdTurbulenceObservables] = []
        for n_c in uni_n:
            rdir = tmp / f"uni_n{n_c}"
            write_synthetic_adam_run(
                rdir,
                uni_specs,
                cells_per_axis=n_c,
                field_fn=field_fn,  # type: ignore[arg-type]
                n_ranks=1,
                emin=(-0.5, -0.5, -0.5),
                emax=(0.5, 0.5, 0.5),
                periodic=(True, True, True),
            )
            snap = AdamRun(rdir).load_step(100)
            uni_obs.append(compute_mhd_turbulence_observables(snap, transport=transport, compute_spectra=(n_c == 24)))

        # On a periodic uniform grid, midpoint quadrature of trigonometric polynomials is exact to machine precision
        for key in ("e_kin", "e_mag"):
            err_quad = abs(getattr(uni_obs[-1], key) - truth[key])
            if err_quad > 1.0e-14:
                raise ObservableSelfTestError(f"Uniform periodic {key} quadrature error {err_quad:.3e} > 1e-14")

        parseval_mag_err = abs(float(np.sum(uni_obs[-1].spectrum_mag)) - truth["e_mag"]) / truth["e_mag"]
        if parseval_mag_err > 1.0e-14:
            raise ObservableSelfTestError(f"Shell spectrum Parseval magnetic error {parseval_mag_err:.3e} > 1e-14")

        p_obs_uniform: dict[str, float] = {}
        for key in deriv_budgets:
            e_coarse = abs(getattr(uni_obs[0], key) - truth[key])
            e_fine = abs(getattr(uni_obs[1], key) - truth[key])
            p_val = observed_order(e_coarse, e_fine, h_coarse=1.0 / uni_n[0], h_fine=1.0 / uni_n[1])
            p_obs_uniform[key] = p_val
            if p_val < 3.95:
                raise ObservableSelfTestError(
                    f"Uniform 4th-order stencil {key} observed order {p_val:.4f} < 3.95 "
                    f"(e_c={e_coarse:.3e}, e_f={e_fine:.3e})"
                )

        # 2. Composite 64-block 2-level 2:1 AMR octree ladder: verify `p_obs >= 1.95` + 1 vs 4 rank invariance
        amr_specs = build_synthetic_2level_octree_64()
        amr_n = (8, 16)
        amr_obs: list[MhdTurbulenceObservables] = []
        for n_c in amr_n:
            rdir = tmp / f"amr_n{n_c}_r1"
            write_synthetic_adam_run(
                rdir,
                amr_specs,
                cells_per_axis=n_c,
                field_fn=field_fn,  # type: ignore[arg-type]
                n_ranks=1,
                periodic=(True, True, True),
            )
            snap = AdamRun(rdir).load_step(100)
            amr_obs.append(compute_mhd_turbulence_observables(snap, transport=transport, compute_spectra=(n_c == 16)))

        p_obs_amr: dict[str, float] = {}
        finest_errs: dict[str, float] = {}
        for key in all_budgets:
            e_coarse = abs(getattr(amr_obs[0], key) - truth[key])
            e_fine = abs(getattr(amr_obs[1], key) - truth[key])
            finest_errs[key] = e_fine
            if e_fine <= 1.0e-14:
                p_val = 4.0
            else:
                p_val = observed_order(e_coarse, e_fine, h_coarse=1.0 / amr_n[0], h_fine=1.0 / amr_n[1])
            p_obs_amr[key] = p_val
            if p_val < 1.95:
                raise ObservableSelfTestError(
                    f"2-level AMR octree {key} observed order {p_val:.4f} < 1.95 (e_c={e_coarse:.3e}, e_f={e_fine:.3e})"
                )

        # Multi-rank 1-file vs scrambled 4-file HDF5 invariance (`<= 1e-15`)
        rdir_4 = tmp / "amr_n16_r4"
        write_synthetic_adam_run(
            rdir_4,
            amr_specs,
            cells_per_axis=16,
            field_fn=field_fn,  # type: ignore[arg-type]
            n_ranks=4,
            periodic=(True, True, True),
        )
        obs_r4 = compute_mhd_turbulence_observables(AdamRun(rdir_4).load_step(100), transport=transport)
        obs_r1 = amr_obs[-1]

        scalar_diffs = [
            abs(getattr(obs_r1, attr) - getattr(obs_r4, attr))
            for attr in (
                "volume",
                "e_kin",
                "e_mag",
                "enstrophy",
                "eps_s",
                "eps_d",
                "eps_visc_work",
                "p_dilatation",
                "eps_eta",
            )
        ]
        spec_diff = max(
            float(np.max(np.abs(obs_r1.spectrum_kin - obs_r4.spectrum_kin))),
            float(np.max(np.abs(obs_r1.spectrum_mag - obs_r4.spectrum_mag))),
        )
        max_rank_diff = max(*scalar_diffs, spec_diff)
        if max_rank_diff > 1.0e-15:
            raise ObservableSelfTestError(
                f"1-file vs 4-file multi-rank partition invariance violated: {max_rank_diff:.3e} > 1e-15"
            )

    return TurbulenceMhdSelfTestReport(
        p_obs_uniform=p_obs_uniform,
        p_obs_amr_2level=p_obs_amr,
        finest_amr_errors=finest_errs,
        max_rank_partition_diff=max_rank_diff,
        parseval_mag_rel_err=parseval_mag_err,
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AMOS 3-D AMR compressible MHD turbulence observable operator.")
    parser.add_argument("--self-test", action="store_true", required=True, help="Run analytical 2-level AMR self-test.")
    parser.parse_args(argv)
    try:
        rep = run_turbulence_mhd_self_test()
    except ObservableSelfTestError as exc:
        print(f"turbulence_mhd --self-test: FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"turbulence_mhd --self-test: ok "
        f"(uni_min={min(rep.p_obs_uniform.values()):.4f}, "
        f"amr_min={min(rep.p_obs_amr_2level.values()):.4f}, "
        f"rank_diff={rep.max_rank_partition_diff:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
