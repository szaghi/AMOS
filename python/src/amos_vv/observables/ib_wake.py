"""Self-tested 3-D AMR sharp-IB wake observables (`C_dp, C_dv, Nu, L_r/D, theta_sep, Delta/D, St`) (Step 2.3)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.legendre import leggauss

from amos_vv.adam_io.octree import AdamRun, AdamSnapshot
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.codegen.mms_ns_ib import (
    VISC_CONSTANT,
    VISC_POWER,
    VISC_SUTHERLAND,
    WALL_ISOTHERMAL,
    NsIbParams,
    exact_sphere_loads_python,
)
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables.norms import observed_order

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class SphereSurfaceLoads:
    """Extracted integrated sphere aerodynamic forces, Nusselt number, and polar separation angle."""

    c_dp: float
    c_dv: float
    c_d: float
    nu_surf: float
    theta_sep_deg: float | None


@dataclass(frozen=True)
class IbWakeSelfTestReport:
    """Outcome of `ib_wake --self-test` on a 64-block 2-level AMR octree against Step 2.1 exact MMS loads."""

    p_obs_cdp: float
    p_obs_cdv: float
    p_obs_nu: float
    finest_err_cdp: float
    finest_err_cdv: float
    finest_err_nu: float
    max_rank_partition_diff: float
    strouhal_error: float
    recirculation_error: float
    standoff_error: float


class UniformFinePatch:
    """Rank-independent uniform Cartesian subvolume stitched from overlapping fine leaf blocks of an `AdamSnapshot`."""

    def __init__(
        self,
        snap: AdamSnapshot,
        bbox_min: Sequence[float],
        bbox_max: Sequence[float],
        field_names: Sequence[str],
    ) -> None:
        bmin = np.asarray(bbox_min, dtype=np.float64)
        bmax = np.asarray(bbox_max, dtype=np.float64)
        overlapping = [
            blk
            for blk in snap.blocks
            if np.all((blk.origin + blk.dxyz * np.asarray(blk.shape, dtype=np.float64)) > bmin + 1.0e-12)
            and np.all(blk.origin < bmax - 1.0e-12)
        ]
        if not overlapping:
            raise ObservableSelfTestError(f"No AMR blocks overlap bounding box [{bmin}, {bmax}]")

        max_lvl = max(blk.level for blk in overlapping)
        ref_blk = min(
            (blk for blk in overlapping if blk.level == max_lvl),
            key=lambda b: (float(b.origin[0]), float(b.origin[1]), float(b.origin[2])),
        )
        self.dxyz = ref_blk.dxyz.copy()

        # Align patch origin to the fine block lattice so fine block cell centers map to exact integers
        anchor = ref_blk.origin
        k_min = np.floor((bmin - anchor) / self.dxyz + 1.0e-9).astype(np.int64)
        k_max = np.ceil((bmax - anchor) / self.dxyz - 1.0e-9).astype(np.int64)
        self.origin = anchor + k_min.astype(np.float64) * self.dxyz
        self.shape = tuple(int(v) for v in (k_max - k_min))
        if any(n < 3 for n in self.shape):
            raise ObservableSelfTestError(f"Stitched patch {self.shape} must be >= 3 cells wide per axis")

        self.fields: dict[str, np.ndarray] = {fname: np.zeros(self.shape, dtype=np.float64) for fname in field_names}
        covered = np.zeros(self.shape, dtype=bool)

        # Coarse blocks first, fine blocks last, deterministically ordered by physical origin
        for blk in sorted(
            overlapping, key=lambda b: (b.level, float(b.origin[0]), float(b.origin[1]), float(b.origin[2]))
        ):
            ratio = 1 << (max_lvl - blk.level)
            off = np.rint((blk.origin - self.origin) / self.dxyz).astype(np.int64)
            ni, nj, nk = blk.shape
            e_ni, e_nj, e_nk = ni * ratio, nj * ratio, nk * ratio
            s_i0 = max(0, int(off[0]))
            s_j0 = max(0, int(off[1]))
            s_k0 = max(0, int(off[2]))
            s_i1 = min(self.shape[0], int(off[0] + e_ni))
            s_j1 = min(self.shape[1], int(off[1] + e_nj))
            s_k1 = min(self.shape[2], int(off[2] + e_nk))
            if s_i0 >= s_i1 or s_j0 >= s_j1 or s_k0 >= s_k1:
                continue

            b_i0, b_i1 = s_i0 - int(off[0]), s_i1 - int(off[0])
            b_j0, b_j1 = s_j0 - int(off[1]), s_j1 - int(off[1])
            b_k0, b_k1 = s_k0 - int(off[2]), s_k1 - int(off[2])

            for fname in field_names:
                arr = blk.fields[fname]
                if ratio > 1:
                    arr = np.repeat(np.repeat(np.repeat(arr, ratio, axis=0), ratio, axis=1), ratio, axis=2)
                self.fields[fname][s_i0:s_i1, s_j0:s_j1, s_k0:s_k1] = arr[b_i0:b_i1, b_j0:b_j1, b_k0:b_k1]
            covered[s_i0:s_i1, s_j0:s_j1, s_k0:s_k1] = True

        if not bool(np.all(covered)):
            raise ObservableSelfTestError("Stitched fine patch has uncovered holes inside requested bounding box")

    def sample_triquadratic(
        self,
        pts: np.ndarray,
        field_names: Sequence[str],
        outward_dir: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate 3x3x3 tensor-product quadratic Lagrange interpolation (`O(h^3)`) at `pts` (`(M, 3)`)."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        # Continuous cell-center coordinates (`0` at first cell center `origin + 0.5 * dxyz`)
        fcoord = (p - (self.origin + 0.5 * self.dxyz)) / self.dxyz
        if outward_dir is None:
            ic = np.rint(fcoord).astype(np.int64)
        else:
            od = np.atleast_2d(np.asarray(outward_dir, dtype=np.float64))
            ic = np.where(od >= 0.0, np.floor(fcoord).astype(np.int64) + 1, np.ceil(fcoord).astype(np.int64) - 1)
        for ax in range(3):
            ic[:, ax] = np.clip(ic[:, ax], 1, self.shape[ax] - 2)
        xi = fcoord - ic.astype(np.float64)

        # 1-D quadratic Lagrange basis on `{-1, 0, +1}`:
        # L_{-1}(t) = 0.5 * t * (t - 1), L_0(t) = 1 - t^2, L_{+1}(t) = 0.5 * t * (t + 1)
        wx = np.column_stack(
            [0.5 * xi[:, 0] * (xi[:, 0] - 1.0), 1.0 - xi[:, 0] ** 2, 0.5 * xi[:, 0] * (xi[:, 0] + 1.0)]
        )
        wy = np.column_stack(
            [0.5 * xi[:, 1] * (xi[:, 1] - 1.0), 1.0 - xi[:, 1] ** 2, 0.5 * xi[:, 1] * (xi[:, 1] + 1.0)]
        )
        wz = np.column_stack(
            [0.5 * xi[:, 2] * (xi[:, 2] - 1.0), 1.0 - xi[:, 2] ** 2, 0.5 * xi[:, 2] * (xi[:, 2] + 1.0)]
        )

        out: dict[str, np.ndarray] = {fname: np.zeros(p.shape[0], dtype=np.float64) for fname in field_names}
        for dx_i in range(3):
            ix = ic[:, 0] + (dx_i - 1)
            for dy_i in range(3):
                iy = ic[:, 1] + (dy_i - 1)
                w_xy = wx[:, dx_i] * wy[:, dy_i]
                for dz_i in range(3):
                    iz = ic[:, 2] + (dz_i - 1)
                    w_xyz = w_xy * wz[:, dz_i]
                    for fname in field_names:
                        out[fname] += w_xyz * self.fields[fname][ix, iy, iz]
        return out


def _viscosity_at_temp(
    temp: np.ndarray | float,
    mu0_visc: float = 1.0e-2,
    visc_law: int = VISC_CONSTANT,
    t_ref: float = 1.0,
    s_suth: float = 0.3686,
    visc_exp: float = 0.75,
) -> np.ndarray | float:
    """Evaluate dynamic shear viscosity `mu(T)` matching `amos_mms_ns_viscosity`."""
    if visc_law == VISC_SUTHERLAND:
        tr = temp / t_ref
        return mu0_visc * (tr * np.sqrt(tr)) * ((t_ref + s_suth) / (temp + s_suth))
    if visc_law == VISC_POWER:
        return mu0_visc * ((temp / t_ref) ** visc_exp)
    return np.full_like(temp, mu0_visc, dtype=np.float64) if isinstance(temp, np.ndarray) else mu0_visc


def compute_sphere_surface_loads(
    snap: AdamSnapshot,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.5,
    q_dyn_ref: float = 0.5,
    t_wall: float | None = 1.0,
    t_inf_nu_scale: float | None = None,
    mu0_visc: float = 1.0e-2,
    zeta_bulk: float = 0.0,
    visc_law: int = VISC_CONSTANT,
    t_ref: float = 1.0,
    s_suth: float = 0.3686,
    visc_exp: float = 0.75,
    n_mu: int = 24,
    n_phi: int = 48,
) -> SphereSurfaceLoads:
    """Extract `(C_dp, C_dv, C_d, Nu, theta_sep)` on a sphere from an multi-rank AMR `AdamSnapshot`.

    Uses exterior outward-normal rays `(s_1, s_2, s_3) = (1.75 h, 2.75 h, 3.75 h)` sampled by `O(h^3)` triquadratic
    interpolation across a stitched fine-level patch so solid cells (`phi < 0`) are never touched and 1-rank vs N-rank
    partitions agree to machine precision.
    """
    cx, cy, cz = (float(v) for v in center)
    min_h = min(float(b.dxyz[0]) for b in snap.blocks)
    pad = radius + 4.25 * min_h
    patch = UniformFinePatch(
        snap,
        bbox_min=(cx - pad, cy - pad, cz - pad),
        bbox_max=(cx + pad, cy + pad, cz + pad),
        field_names=("p", "u", "v", "w", "temp"),
    )
    h_f = float(patch.dxyz[0])
    # With outward-shifted 3x3x3 stencils, the innermost corner sits at <= sqrt(3) * h_f = 1.7321 * h_f behind `p`;
    # setting `s1 = 1.80 * h_f` keeps all 27 stencil nodes strictly in `phi > 0`.
    s1, s2, s3 = 1.80 * h_f, 2.30 * h_f, 2.80 * h_f

    mu_nodes, mu_weights = leggauss(n_mu)
    ph_xi, ph_w_u = leggauss(n_phi)
    ph_nodes = np.pi * (ph_xi + 1.0)
    ph_weights = np.pi * ph_w_u

    # Parameterize `(mu_z, phi)` for `S^2` quadrature; compute polar separation profile separately below.
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu_nodes**2))
    mu_g, ph_g = np.meshgrid(mu_nodes, ph_nodes, indexing="ij")
    sin_g, _ = np.meshgrid(sin_th, ph_nodes, indexing="ij")
    w_g = (radius * radius) * (mu_weights[:, None] * ph_weights[None, :])

    nx = (sin_g * np.cos(ph_g)).ravel()
    ny = (sin_g * np.sin(ph_g)).ravel()
    nz = mu_g.ravel()
    ds = w_g.ravel()
    nvec = np.column_stack([nx, ny, nz])
    x_surf = np.array([cx, cy, cz], dtype=np.float64) + radius * nvec

    q1 = patch.sample_triquadratic(x_surf + s1 * nvec, ("p", "u", "v", "w", "temp"), outward_dir=nvec)
    q2 = patch.sample_triquadratic(x_surf + s2 * nvec, ("p", "u", "v", "w", "temp"), outward_dir=nvec)
    q3 = patch.sample_triquadratic(x_surf + s3 * nvec, ("p", "u", "v", "w", "temp"), outward_dir=nvec)

    # 3-point Lagrange extrapolation to `s = 0` (`O(h^3)`) for wall pressure (and wall temperature if unprescribed)
    c_e1 = (s2 * s3) / ((s2 - s1) * (s3 - s1))
    c_e2 = -(s1 * s3) / ((s2 - s1) * (s3 - s2))
    c_e3 = (s1 * s2) / ((s3 - s1) * (s3 - s2))
    p_wall = c_e1 * q1["p"] + c_e2 * q2["p"] + c_e3 * q3["p"]

    if t_wall is None:
        tw_arr = c_e1 * q1["temp"] + c_e2 * q2["temp"] + c_e3 * q3["temp"]
    else:
        tw_arr = np.full_like(p_wall, float(t_wall))

    # 4-point one-sided normal derivative at `s = 0` using exact no-slip `u(0) = 0`:
    # General Lagrange derivative weights at `s = 0` for nodes `(0, s1, s2, s3)`:
    d_w1 = (s2 * s3) / (s1 * (s2 - s1) * (s3 - s1))
    d_w2 = -(s1 * s3) / (s2 * (s2 - s1) * (s3 - s2))
    d_w3 = (s1 * s2) / (s3 * (s3 - s1) * (s3 - s2))
    d_w0 = -(d_w1 + d_w2 + d_w3)

    du_dn = d_w1 * q1["u"] + d_w2 * q2["u"] + d_w3 * q3["u"]
    dv_dn = d_w1 * q1["v"] + d_w2 * q2["v"] + d_w3 * q3["v"]
    dw_dn = d_w1 * q1["w"] + d_w2 * q2["w"] + d_w3 * q3["w"]

    if t_wall is not None:
        dt_dn = d_w0 * tw_arr + d_w1 * q1["temp"] + d_w2 * q2["temp"] + d_w3 * q3["temp"]
    else:
        # 3-point exterior derivative when wall temperature is adiabatic/unknown (`(s1, s2, s3) -> s=0`, `O(h^2)`)
        e_d1 = -(s2 + s3) / ((s2 - s1) * (s3 - s1))
        e_d2 = (s1 + s3) / ((s2 - s1) * (s3 - s2))
        e_d3 = -(s1 + s2) / ((s3 - s1) * (s3 - s2))
        dt_dn = e_d1 * q1["temp"] + e_d2 * q2["temp"] + e_d3 * q3["temp"]

    # Exact curved no-slip surface viscous traction:
    # (tau . n)_i = mu(T_w) * (du_i/dn + (1/3) * (du_n/dn) * n_i) + zeta * (du_n/dn) * n_i
    dun_dn = du_dn * nx + dv_dn * ny + dw_dn * nz
    mu_w = _viscosity_at_temp(
        tw_arr, mu0_visc=mu0_visc, visc_law=visc_law, t_ref=t_ref, s_suth=s_suth, visc_exp=visc_exp
    )
    tau_nx = mu_w * (du_dn + (1.0 / 3.0) * dun_dn * nx) + zeta_bulk * dun_dn * nx

    a_ref = np.pi * (radius**2)
    denom_f = q_dyn_ref * a_ref
    f_px = float(np.sum((-p_wall * nx) * ds))
    f_vx = float(np.sum(tau_nx * ds))
    c_dp = f_px / denom_f
    c_dv = f_vx / denom_f

    nu_scale = float(t_inf_nu_scale) if t_inf_nu_scale is not None else (float(t_wall) if t_wall is not None else 1.0)
    # Matching Step 2.1 `nu = (1 / (2 * pi * R * nu_scale)) * int_{S^2} (dT/dn) dS`:
    nu_surf = float(np.sum(dt_dn * ds)) / (2.0 * np.pi * radius * nu_scale)

    # Polar separation angle from forward stagnation (`theta = 0` at `n = (-1, 0, 0)`, `theta = pi` at `n = (+1, 0, 0)`)
    n_polar = 91
    thetas = np.linspace(0.05, np.pi - 0.05, n_polar, dtype=np.float64)
    n_az = 16
    az_ring = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False, dtype=np.float64)
    tau_polar = np.zeros(n_polar, dtype=np.float64)
    for it, th_v in enumerate(thetas):
        n_ring = np.column_stack(
            [
                np.full(n_az, -np.cos(th_v)),
                np.sin(th_v) * np.cos(az_ring),
                np.sin(th_v) * np.sin(az_ring),
            ]
        )
        # Downstream tangent unit vector `e_theta = d(n)/d(theta) = (sin(th), cos(th)cos(az), cos(th)sin(az))`
        t_ring = np.column_stack(
            [
                np.full(n_az, np.sin(th_v)),
                np.cos(th_v) * np.cos(az_ring),
                np.cos(th_v) * np.sin(az_ring),
            ]
        )
        xs_r = np.array([cx, cy, cz], dtype=np.float64) + radius * n_ring
        r1 = patch.sample_triquadratic(xs_r + s1 * n_ring, ("u", "v", "w"), outward_dir=n_ring)
        r2 = patch.sample_triquadratic(xs_r + s2 * n_ring, ("u", "v", "w"), outward_dir=n_ring)
        r3 = patch.sample_triquadratic(xs_r + s3 * n_ring, ("u", "v", "w"), outward_dir=n_ring)
        ut1 = r1["u"] * t_ring[:, 0] + r1["v"] * t_ring[:, 1] + r1["w"] * t_ring[:, 2]
        ut2 = r2["u"] * t_ring[:, 0] + r2["v"] * t_ring[:, 1] + r2["w"] * t_ring[:, 2]
        ut3 = r3["u"] * t_ring[:, 0] + r3["v"] * t_ring[:, 1] + r3["w"] * t_ring[:, 2]
        dut_dn = d_w1 * ut1 + d_w2 * ut2 + d_w3 * ut3
        tau_polar[it] = float(np.mean(dut_dn))

    theta_sep: float | None = None
    for it in range(n_polar - 1):
        if tau_polar[it] > 0.0 and tau_polar[it + 1] <= 0.0:
            frac = tau_polar[it] / (tau_polar[it] - tau_polar[it + 1])
            theta_sep = float(np.degrees(thetas[it] + frac * (thetas[it + 1] - thetas[it])))
            break

    return SphereSurfaceLoads(
        c_dp=c_dp,
        c_dv=c_dv,
        c_d=c_dp + c_dv,
        nu_surf=nu_surf,
        theta_sep_deg=theta_sep,
    )


def compute_recirculation_length(
    snap: AdamSnapshot,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.5,
    max_wake_diameters: float = 5.0,
    n_samples: int = 400,
) -> float:
    """Extract normalized wake recirculation bubble length `L_r / D` along the downstream axis `x > cx + R`."""
    cx, cy, cz = (float(v) for v in center)
    diam = 2.0 * radius
    x_end = min(
        cx + radius + max_wake_diameters * diam,
        max(float(b.origin[0] + b.dxyz[0] * b.shape[0]) for b in snap.blocks)
        - 2.0 * min(float(b.dxyz[0]) for b in snap.blocks),
    )
    min_h = min(float(b.dxyz[0]) for b in snap.blocks)
    patch = UniformFinePatch(
        snap,
        bbox_min=(cx + radius, cy - 2.5 * min_h, cz - 2.5 * min_h),
        bbox_max=(x_end + 2.0 * min_h, cy + 2.5 * min_h, cz + 2.5 * min_h),
        field_names=("u",),
    )
    xs = np.linspace(cx + radius + 0.5 * float(patch.dxyz[0]), x_end, n_samples, dtype=np.float64)
    pts = np.column_stack([xs, np.full_like(xs, cy), np.full_like(xs, cz)])
    u_axis = patch.sample_triquadratic(pts, ("u",))["u"]

    for idx in range(n_samples - 1):
        if u_axis[idx] < 0.0 and u_axis[idx + 1] >= 0.0:
            frac = -u_axis[idx] / (u_axis[idx + 1] - u_axis[idx])
            x_zero = float(xs[idx] + frac * (xs[idx + 1] - xs[idx]))
            return (x_zero - (cx + radius)) / diam
    return 0.0


def compute_shock_standoff(
    snap: AdamSnapshot,
    mach_inf: float,
    p_inf: float = 1.0,
    gamma: float = 1.4,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.5,
    max_upstream_diameters: float = 1.5,
    n_samples: int = 400,
) -> float:
    """Extract normalized supersonic bow-shock stand-off distance `Delta / D` upstream of `x = cx - R`."""
    if mach_inf <= 1.0:
        return 0.0
    cx, cy, cz = (float(v) for v in center)
    diam = 2.0 * radius
    min_h = min(float(b.dxyz[0]) for b in snap.blocks)
    x_min_dom = min(float(b.origin[0]) for b in snap.blocks) + 2.0 * min_h
    x_start = max(cx - radius - max_upstream_diameters * diam, x_min_dom)
    patch = UniformFinePatch(
        snap,
        bbox_min=(x_start - 2.0 * min_h, cy - 2.5 * min_h, cz - 2.5 * min_h),
        bbox_max=(cx - radius + 0.5 * min_h, cy + 2.5 * min_h, cz + 2.5 * min_h),
        field_names=("p",),
    )
    xs = np.linspace(x_start, cx - radius - 0.5 * float(patch.dxyz[0]), n_samples, dtype=np.float64)
    pts = np.column_stack([xs, np.full_like(xs, cy), np.full_like(xs, cz)])
    p_axis = patch.sample_triquadratic(pts, ("p",))["p"]

    p2 = p_inf * (1.0 + (2.0 * gamma / (gamma + 1.0)) * (mach_inf**2 - 1.0))
    p_mid = 0.5 * (p_inf + p2)
    for idx in range(n_samples - 1):
        if p_axis[idx] <= p_mid < p_axis[idx + 1]:
            frac = (p_mid - p_axis[idx]) / (p_axis[idx + 1] - p_axis[idx])
            x_sh = float(xs[idx] + frac * (xs[idx + 1] - xs[idx]))
            return ((cx - radius) - x_sh) / diam
    # Fallback to maximum pressure gradient `dp/dx`
    dp_dx = np.gradient(p_axis, xs)
    x_sh = float(xs[int(np.argmax(dp_dx))])
    return ((cx - radius) - x_sh) / diam


def compute_strouhal_number(time: np.ndarray, signal: np.ndarray, diameter: float = 1.0, u_inf: float = 1.0) -> float:
    """Estimate Strouhal number `St = f_peak * D / U_inf` via Hann-windowed parabolic-interpolated FFT peak."""
    t = np.asarray(time, dtype=np.float64).ravel()
    y = np.asarray(signal, dtype=np.float64).ravel()
    if t.size != y.size or t.size < 16:
        raise ObservableSelfTestError("compute_strouhal_number requires >= 16 equal-length samples")
    dt = float(np.mean(np.diff(t)))
    y_detrend = y - np.polyval(np.polyfit(t, y, 1), t)
    if float(np.max(np.abs(y_detrend))) <= 1.0e-12:
        return 0.0
    win = np.hanning(t.size)
    spec = np.abs(np.fft.rfft(y_detrend * win))
    freqs = np.fft.rfftfreq(t.size, d=dt)
    spec[0] = 0.0
    k_pk = int(np.argmax(spec))
    if 1 <= k_pk < spec.size - 1:
        a_m, a_0, a_p = np.log(np.maximum(spec[k_pk - 1 : k_pk + 2], 1.0e-30))
        denom = a_m - 2.0 * a_0 + a_p
        delta = 0.5 * (a_m - a_p) / denom if abs(denom) > 1.0e-20 else 0.0
        f_peak = float(freqs[k_pk]) + float(delta) * (1.0 / (t.size * dt))
    else:
        f_peak = float(freqs[k_pk])
    return f_peak * diameter / u_inf


def run_ib_wake_self_test(work_dir: Path | None = None) -> IbWakeSelfTestReport:
    """Run 2-level 64-block AMR self-test recovering Step 2.1 exact MMS sphere `(C_dp, C_dv, Nu)` at `p_obs >= 1.95`."""
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="amos_ib_wake_selftest_") as tmp:
            return run_ib_wake_self_test(work_dir=Path(tmp))

    scale = 2.0
    r_sph = 0.5
    # Restrict 2-level AMR octree to central z-slabs `[-2, 2]` (32 blocks: 16 root + 16 fine) for fast dyadic 16 -> 32
    blocks_spec = [
        (orig * scale, blen * scale, lvl)
        for orig, blen, lvl in build_synthetic_2level_octree_64()
        if float(orig[2]) >= -1.01 and float(orig[2] + blen[2]) <= 1.01
    ]
    t_eval = 0.17
    p_mms = NsIbParams(
        geom_a=r_sph,
        geom_b=r_sph,
        geom_c=r_sph,
        t_wall=1.25,
        amp=0.12,
        mu0_visc=1.0e-2,
        zeta_bulk=3.0e-3,
        visc_law=VISC_SUTHERLAND,
        wall_bc=WALL_ISOTHERMAL,
    )
    cdp_ex, cdv_ex, nu_ex = exact_sphere_loads_python(t_eval, p_mms)
    gt = 1.0 + 0.2 * float(np.sin(2.0 * np.pi * t_eval))

    def _mms_sphere_fields(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _dxyz: np.ndarray, _level: int
    ) -> dict[str, np.ndarray]:
        tx, ty, tz = xx / r_sph, yy / r_sph, zz / r_sph
        r2 = tx * tx + ty * ty + tz * tz
        phi = r2 - 1.0
        env = 1.0 / (1.0 + 0.5 * r2)
        rho = 1.0 + p_mms.amp * gt * env * (-0.6 * tx + 0.25 * ty - 0.2 * tz)
        u = phi * (env * env) * gt * (1.0 + 0.25 * ty - 0.2 * tz)
        v = phi * p_mms.amp * (env * env) * gt * (0.5 * tx + (1.0 / 3.0) * tz)
        w = phi * p_mms.amp * (env * env) * gt * (-(1.0 / 3.0) * tx + 0.25 * ty)
        temp = p_mms.t_wall + p_mms.amp * phi * (env * env) * gt * (1.0 + 0.3 * tx - 0.2 * ty)
        pr = rho * p_mms.r_gas * temp
        # Poison solid interior (`phi < 0`) with dummy values to prove exterior-only sharp-IB stencil independence!
        solid = phi < 0.0
        return {
            "p": np.where(solid, -999.0, pr),
            "u": np.where(solid, 0.0, u),
            "v": np.where(solid, 0.0, v),
            "w": np.where(solid, 0.0, w),
            "temp": np.where(solid, p_mms.t_wall, temp),
            "phi": phi,
        }

    emin = (-1.5 * scale, -1.5 * scale, -1.0 * scale)
    emax = (1.5 * scale, 1.5 * scale, 1.0 * scale)
    dir_c = work_dir / "ib_coarse_1rank"
    dir_f1 = work_dir / "ib_fine_1rank"
    dir_f4 = work_dir / "ib_fine_4rank"

    write_synthetic_adam_run(
        dir_c, blocks_spec, cells_per_axis=16, field_fn=_mms_sphere_fields, n_ranks=1, emin=emin, emax=emax
    )
    write_synthetic_adam_run(
        dir_f1, blocks_spec, cells_per_axis=32, field_fn=_mms_sphere_fields, n_ranks=1, emin=emin, emax=emax
    )
    write_synthetic_adam_run(
        dir_f4,
        blocks_spec,
        cells_per_axis=32,
        field_fn=_mms_sphere_fields,
        n_ranks=4,
        with_ghost=True,
        scramble_ranks=True,
        emin=emin,
        emax=emax,
    )

    kw = {
        "center": (0.0, 0.0, 0.0),
        "radius": r_sph,
        "q_dyn_ref": 0.5,
        "t_wall": p_mms.t_wall,
        "mu0_visc": p_mms.mu0_visc,
        "zeta_bulk": p_mms.zeta_bulk,
        "visc_law": p_mms.visc_law,
        "t_ref": p_mms.t_ref,
        "s_suth": p_mms.s_suth,
    }
    loads_c = compute_sphere_surface_loads(AdamRun(dir_c).load_step(100), **kw)
    loads_f1 = compute_sphere_surface_loads(AdamRun(dir_f1).load_step(100), **kw)
    loads_f4 = compute_sphere_surface_loads(AdamRun(dir_f4).load_step(100), **kw)

    rank_diff = max(
        abs(loads_f1.c_dp - loads_f4.c_dp),
        abs(loads_f1.c_dv - loads_f4.c_dv),
        abs(loads_f1.nu_surf - loads_f4.nu_surf),
    )
    if rank_diff > 1.0e-14:
        raise ObservableSelfTestError(f"1-rank vs 4-rank IB load diff {rank_diff:.3e} > 1e-14")

    ec_p, ef_p = abs(loads_c.c_dp - cdp_ex), abs(loads_f1.c_dp - cdp_ex)
    ec_v, ef_v = abs(loads_c.c_dv - cdv_ex), abs(loads_f1.c_dv - cdv_ex)
    ec_n, ef_n = abs(loads_c.nu_surf - nu_ex), abs(loads_f1.nu_surf - nu_ex)
    p_cdp = observed_order(ec_p, ef_p, h_coarse=1.0 / 16.0, h_fine=1.0 / 32.0)
    p_cdv = observed_order(ec_v, ef_v, h_coarse=1.0 / 16.0, h_fine=1.0 / 32.0)
    p_nu = observed_order(ec_n, ef_n, h_coarse=1.0 / 16.0, h_fine=1.0 / 32.0)

    for label, p_val in (("C_dp", p_cdp), ("C_dv", p_cdv), ("Nu", p_nu)):
        if p_val < 1.95:
            raise ObservableSelfTestError(f"IB observable {label} observed order {p_val:.4f} < 1.95")

    # Verify analytic wake recirculation `L_r/D`, shock standoff `Delta/D`, and Strouhal `St`
    lr_target = 0.37
    delta_target = 0.20
    mach_test = 2.0
    p2_shock = 1.0 + (2.0 * 1.4 / 2.4) * (mach_test**2 - 1.0)

    def _wake_shock_fields(
        xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray, _dxyz: np.ndarray, _level: int
    ) -> dict[str, np.ndarray]:
        x_reattach = 0.5 + lr_target * 1.0
        x_shock = -0.5 - delta_target * 1.0
        u_wake = (xx - 0.5) * (xx - x_reattach)
        p_shock = 1.0 + 0.5 * (p2_shock - 1.0) * (1.0 + np.tanh((xx - x_shock) / 0.14))
        return {"u": u_wake, "p": p_shock}

    dir_ws = work_dir / "ib_wake_shock"
    write_synthetic_adam_run(
        dir_ws, blocks_spec, cells_per_axis=16, field_fn=_wake_shock_fields, n_ranks=2, emin=emin, emax=emax
    )
    snap_ws = AdamRun(dir_ws).load_step(100)
    lr_got = compute_recirculation_length(snap_ws, center=(0.0, 0.0, 0.0), radius=0.5)
    delta_got = compute_shock_standoff(snap_ws, mach_inf=mach_test, p_inf=1.0, center=(0.0, 0.0, 0.0), radius=0.5)
    lr_err = abs(lr_got - lr_target)
    delta_err = abs(delta_got - delta_target)
    if lr_err > 1.0e-3:
        raise ObservableSelfTestError(f"Recirculation length self-test error {lr_err:.3e} > 1e-3")
    if delta_err > 2.0e-3:
        raise ObservableSelfTestError(f"Shock standoff self-test error {delta_err:.3e} > 2e-3")

    t_sig = np.linspace(0.0, 200.0, 2048, dtype=np.float64)
    st_target = 0.137
    cl_sig = 0.04 * np.sin(2.0 * np.pi * st_target * t_sig + 0.3)
    st_got = compute_strouhal_number(t_sig, cl_sig, diameter=1.0, u_inf=1.0)
    st_err = abs(st_got - st_target)
    if st_err > 5.0e-4:
        raise ObservableSelfTestError(f"Strouhal number self-test error {st_err:.3e} > 5e-4")

    return IbWakeSelfTestReport(
        p_obs_cdp=p_cdp,
        p_obs_cdv=p_cdv,
        p_obs_nu=p_nu,
        finest_err_cdp=ef_p,
        finest_err_cdv=ef_v,
        finest_err_nu=ef_n,
        max_rank_partition_diff=rank_diff,
        strouhal_error=st_err,
        recirculation_error=lr_err,
        standoff_error=delta_err,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m amos_vv.observables.ib_wake --self-test`."""
    parser = argparse.ArgumentParser(description="Self-tested 3-D AMR sharp-IB wake observable operator.")
    parser.add_argument("--self-test", action="store_true", required=True, help="Run 2-level AMR MMS self-test.")
    parser.parse_args(argv)
    try:
        rep = run_ib_wake_self_test()
    except ObservableSelfTestError as exc:
        print(f"ib_wake --self-test: FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"ib_wake --self-test: ok (p_cdp={rep.p_obs_cdp:.3f}, p_cdv={rep.p_obs_cdv:.3f}, "
        f"p_nu={rep.p_obs_nu:.3f}, rank_diff={rep.max_rank_partition_diff:.2e})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
