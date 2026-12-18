"""Compressible visco-resistive-conductive Harris current-sheet tearing-mode Chebyshev spectral solver."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import eig

from amos_vv.exact.compressible_bl import (
    _chebyshev_dct1_coeffs,
    _chebyshev_lobatto_diff_matrix,
    eval_piecewise_clenshaw_python,
)

N_MHD_PANELS = 24
N_MHD_COEFF = 32
GAMMA_MHD = 5.0 / 3.0
R_GAS_MHD = 1.0


@dataclass(frozen=True)
class TearingPreset:
    """Tabulated compressible visco-resistive Harris current-sheet tearing-mode preset."""

    mode_id: int
    name: str
    eta_mhd: float
    mu0_visc: float
    prandtl: float
    k_wave: float
    b0_sheet: float = 1.0
    b_guide: float = 0.0
    rho_inf: float = 1.0
    t_inf: float = 1.0
    half_domain: float = 6.0
    alpha_spectral: float = 2.15
    alpha_panels: float = 2.7


@dataclass(frozen=True)
class TearingSolution:
    """Converged Chebyshev tearing eigenmode and `20 x 32` Clenshaw panel projection."""

    preset: TearingPreset
    gamma_64: float
    gamma_128: float
    eigenvalue_diff: float
    knots: np.ndarray
    coeff_rho: np.ndarray
    coeff_un: np.ndarray
    coeff_ut: np.ndarray
    coeff_temp: np.ndarray
    coeff_bn: np.ndarray
    coeff_bt: np.ndarray
    max_clenshaw_err: float


TEARING_CATALOG: tuple[TearingPreset, ...] = (
    TearingPreset(
        mode_id=4,
        name="tearing_s100_k0p5",
        eta_mhd=1.0e-2,
        mu0_visc=1.0e-2,
        prandtl=0.71,
        k_wave=0.5,
        b_guide=0.0,
    ),
    TearingPreset(
        mode_id=5,
        name="tearing_s200_k0p5",
        eta_mhd=5.0e-3,
        mu0_visc=5.0e-3,
        prandtl=0.71,
        k_wave=0.5,
        b_guide=0.0,
    ),
    TearingPreset(
        mode_id=6,
        name="tearing_s100_guide",
        eta_mhd=1.0e-2,
        mu0_visc=1.0e-2,
        prandtl=0.71,
        k_wave=0.4,
        b_guide=0.5,
    ),
)


def mhd_frame_3d(alpha_rot: float, beta_rot: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal 3-D basis `(e_n, e_t, e_b)` for `Q = R_y(-beta) R_z(alpha)`.

    Parameters
    ----------
    alpha_rot : float
        Azimuthal rotation angle `alpha` [rad].
    beta_rot : float
        Polar / elevation rotation angle `beta` [rad].

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        `(e_n, e_t, e_b)` unit vectors in `R^3` with `e_n x e_t = e_b`.
    """
    ca = float(np.cos(alpha_rot))
    sa = float(np.sin(alpha_rot))
    cb = float(np.cos(beta_rot))
    sb = float(np.sin(beta_rot))
    e_n = np.array([cb * ca, cb * sa, sb], dtype=np.float64)
    e_t = np.array([-sa, ca, 0.0], dtype=np.float64)
    e_b = np.array([-sb * ca, -sb * sa, cb], dtype=np.float64)
    return e_n, e_t, e_b


@lru_cache(maxsize=16)
def solve_tearing_spectral_n(preset: TearingPreset, n_cheb: int) -> tuple[float, np.ndarray, list[np.ndarray]]:
    """Solve the mapped Chebyshev-Lobatto linear tearing eigenvalue problem at resolution `n_cheb`.

    Parameters
    ----------
    preset : TearingPreset
        Harris sheet and visco-resistive parameters.
    n_cheb : int
        Number of Chebyshev-Lobatto collocation points across `[-L, L]` (`>= 16`).

    Returns
    -------
    tuple[float, np.ndarray, list[np.ndarray]]
        `(growth_rate, s_nodes, [rho_hat, un_hat, ut_hat, temp_hat, bn_hat, bt_hat])` normalized so
        the reconnected vector potential at the sheet midplane satisfies `psi_A(0) = 1`.
    """
    _, d_s = _chebyshev_lobatto_diff_matrix(-1.0, 1.0, n_cheb)
    j = np.arange(n_cheb, dtype=np.float64)
    s_nodes = -np.cos(np.pi * j / float(n_cheb - 1))

    alpha_m = preset.alpha_spectral
    l_dom = preset.half_domain
    sh_a = float(np.sinh(alpha_m))
    xi = l_dom * np.sinh(alpha_m * s_nodes) / sh_a
    ds_dxi = sh_a / (l_dom * alpha_m * np.cosh(alpha_m * s_nodes))
    d1 = np.diag(ds_dxi) @ d_s
    d2 = d1 @ d1

    k = preset.k_wave
    eta = preset.eta_mhd
    mu = preset.mu0_visc
    b0 = preset.b0_sheet
    t0 = preset.t_inf
    rho_inf = preset.rho_inf
    cv = R_GAS_MHD / (GAMMA_MHD - 1.0)
    cp = GAMMA_MHD * cv
    kap = mu * cp / preset.prandtl

    sech2 = 1.0 / (np.cosh(xi) ** 2)
    th = np.tanh(xi)
    bt0 = b0 * th
    dbt0 = b0 * sech2
    p0 = rho_inf * R_GAS_MHD * t0 + 0.5 * (b0**2) * sech2
    rho0 = p0 / (R_GAS_MHD * t0)
    drho0 = -(b0**2 / (R_GAS_MHD * t0)) * sech2 * th
    inv_rho0 = 1.0 / rho0

    eye_n = np.eye(n_cheb, dtype=np.float64)
    sl = slice(1, -1)
    ni = n_cheb - 2
    ntot = n_cheb + 4 * ni
    mat = np.zeros((ntot, ntot), dtype=np.float64)

    i_rho = slice(0, n_cheb)
    i_un = slice(n_cheb, n_cheb + ni)
    i_ut = slice(n_cheb + ni, n_cheb + 2 * ni)
    i_t = slice(n_cheb + 2 * ni, n_cheb + 3 * ni)
    i_psi = slice(n_cheb + 3 * ni, n_cheb + 4 * ni)

    mat[i_rho, i_un] = -(np.diag(drho0) + np.diag(rho0) @ d1)[:, sl]
    mat[i_rho, i_ut] = -(k * np.diag(rho0))[:, sl]

    mat[i_un, i_rho] = (np.diag(-R_GAS_MHD * t0 * inv_rho0) @ d1)[sl, :]
    mat[i_un, i_un] = (np.diag(mu * inv_rho0) @ ((4.0 / 3.0) * d2 - (k**2) * eye_n))[sl, sl]
    mat[i_un, i_ut] = (np.diag((1.0 / 3.0) * mu * k * inv_rho0) @ d1)[sl, sl]
    mat[i_un, i_t] = (np.diag(-R_GAS_MHD * inv_rho0) @ (np.diag(drho0) + np.diag(rho0) @ d1))[sl, sl]
    mat[i_un, i_psi] = (np.diag(inv_rho0) @ (np.diag(bt0) @ d2 + np.diag(dbt0) @ d1 - (k**2) * np.diag(bt0)))[sl, sl]

    mat[i_ut, i_rho] = np.diag(k * R_GAS_MHD * t0 * inv_rho0)[sl, :]
    mat[i_ut, i_un] = (np.diag(-(1.0 / 3.0) * mu * k * inv_rho0) @ d1)[sl, sl]
    mat[i_ut, i_ut] = (np.diag(mu * inv_rho0) @ (d2 - (4.0 / 3.0) * (k**2) * eye_n))[sl, sl]
    mat[i_ut, i_t] = np.diag(k * R_GAS_MHD * np.ones(n_cheb, dtype=np.float64))[sl, sl]
    mat[i_ut, i_psi] = np.diag(-k * dbt0 * inv_rho0)[sl, sl]

    mat[i_t, i_un] = (np.diag(-p0 / (rho0 * cv)) @ d1)[sl, sl]
    mat[i_t, i_ut] = np.diag(-k * p0 / (rho0 * cv))[sl, sl]
    mat[i_t, i_t] = (np.diag(kap / (rho0 * cv)) @ (d2 - (k**2) * eye_n))[sl, sl]

    mat[i_psi, i_un] = np.diag(bt0)[sl, sl]
    mat[i_psi, i_psi] = (eta * (d2 - (k**2) * eye_n))[sl, sl]

    evals, evecs = eig(mat)
    pos = np.where((evals.real > 1.0e-5) & (np.abs(evals.imag) < 1.0e-9))[0]
    if pos.size == 0:
        msg = f"No unstable tearing eigenmode found for preset {preset.name}"
        raise RuntimeError(msg)
    best = int(pos[int(np.argmax(evals[pos].real))])
    gamma_rate = float(evals[best].real)
    vec = evecs[:, best].real.astype(np.float64)

    psi = np.zeros(n_cheb, dtype=np.float64)
    psi[sl] = vec[i_psi]
    c_psi_s = _chebyshev_dct1_coeffs(psi)[:, None]
    psi0 = float(eval_piecewise_clenshaw_python(0.0, np.array([-1.0, 1.0]), c_psi_s)[0])
    vec = vec / psi0
    psi = psi / psi0

    rho_h = vec[i_rho].copy()
    un_h = np.zeros(n_cheb, dtype=np.float64)
    un_h[sl] = vec[i_un]
    ut_h = np.zeros(n_cheb, dtype=np.float64)
    ut_h[sl] = vec[i_ut]
    temp_h = np.zeros(n_cheb, dtype=np.float64)
    temp_h[sl] = vec[i_t]
    bn_h = -k * psi
    bt_h = -(d1 @ psi)
    return gamma_rate, s_nodes, [rho_h, un_h, ut_h, temp_h, bn_h, bt_h]


@lru_cache(maxsize=16)
def solve_tearing_preset(preset: TearingPreset) -> TearingSolution:
    """Solve `preset` at `N_cheb = 64` and `128`, verify spectral convergence, and build Clenshaw panels."""
    gamma_64, _, _ = solve_tearing_spectral_n(preset, 64)
    gamma_128, _, profs_128 = solve_tearing_spectral_n(preset, 128)
    eig_diff = abs(gamma_128 - gamma_64)

    s_knots = np.array([-1.0, 1.0], dtype=np.float64)
    s_coeffs = [_chebyshev_dct1_coeffs(p)[:, None] for p in profs_128]
    l_dom = preset.half_domain
    alpha_m = preset.alpha_spectral
    sh_m = float(np.sinh(alpha_m))

    def eval_spectral_xi(xi_arr: np.ndarray) -> list[np.ndarray]:
        xi_c = np.clip(xi_arr, -l_dom, l_dom)
        s_q = np.arcsinh(xi_c * sh_m / l_dom) / alpha_m
        return [eval_piecewise_clenshaw_python(s_q, s_knots, c) for c in s_coeffs]

    u_grid = np.linspace(-1.0, 1.0, N_MHD_PANELS + 1, dtype=np.float64)
    knots = l_dom * np.sinh(preset.alpha_panels * u_grid) / float(np.sinh(preset.alpha_panels))
    knots[0] = -l_dom
    knots[-1] = l_dom

    s_asc = -np.cos(np.pi * np.arange(N_MHD_COEFF, dtype=np.float64) / float(N_MHD_COEFF - 1))
    tables = [np.zeros((N_MHD_COEFF, N_MHD_PANELS), dtype=np.float64) for _ in range(6)]
    for p_idx in range(N_MHD_PANELS):
        a_k = float(knots[p_idx])
        b_k = float(knots[p_idx + 1])
        nodes = 0.5 * (a_k + b_k) + 0.5 * (b_k - a_k) * s_asc
        nodes[0] = a_k
        nodes[-1] = b_k
        vals_p = eval_spectral_xi(nodes)
        for m in range(6):
            tables[m][:, p_idx] = _chebyshev_dct1_coeffs(vals_p[m])

    xi_test = np.linspace(-l_dom, l_dom, 600, dtype=np.float64)
    ref_vals = eval_spectral_xi(xi_test)
    max_err = 0.0
    for m in range(6):
        clen_v = eval_piecewise_clenshaw_python(xi_test, knots, tables[m])
        max_err = max(max_err, float(np.max(np.abs(clen_v - ref_vals[m]))))

    return TearingSolution(
        preset=preset,
        gamma_64=gamma_64,
        gamma_128=gamma_128,
        eigenvalue_diff=eig_diff,
        knots=knots,
        coeff_rho=tables[0],
        coeff_un=tables[1],
        coeff_ut=tables[2],
        coeff_temp=tables[3],
        coeff_bn=tables[4],
        coeff_bt=tables[5],
        max_clenshaw_err=max_err,
    )


def eval_tearing_exact_3d(
    x: float,
    y: float,
    z: float,
    t: float,
    preset: TearingPreset,
    amp: float = 1.0e-2,
    alpha_rot: float = 0.0,
    beta_rot: float = 0.0,
    cx: float = 0.0,
    cy: float = 0.0,
    cz: float = 0.0,
    gamma: float = GAMMA_MHD,
    r_gas: float = R_GAS_MHD,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3-D rotated Harris + Chebyshev tearing eigenmode directly from the `N_cheb = 128` spectral truth.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        `(prim_9, q_9)` where `prim_9 = [rho, u, v, w, p, T, Bx, By, Bz]` and `q_9` is the conservative MHD state.
    """
    sol = solve_tearing_preset(preset)
    _, _, profs_128 = solve_tearing_spectral_n(preset, 128)
    s_knots = np.array([-1.0, 1.0], dtype=np.float64)
    s_coeffs = [_chebyshev_dct1_coeffs(p)[:, None] for p in profs_128]

    e_n, e_t, e_b = mhd_frame_3d(alpha_rot, beta_rot)
    dx_vec = np.array([x - cx, y - cy, z - cz], dtype=np.float64)
    xi = float(np.dot(dx_vec, e_n))
    chi = float(np.dot(dx_vec, e_t))

    l_dom = preset.half_domain
    xi_eff = float(np.clip(xi, -l_dom, l_dom))
    s_q = float(np.arcsinh(xi_eff * np.sinh(preset.alpha_spectral) / l_dom) / preset.alpha_spectral)
    rho_h, un_h, ut_h, temp_h, bn_h, bt_h = [
        float(eval_piecewise_clenshaw_python(s_q, s_knots, c)[0]) for c in s_coeffs
    ]

    sech2 = float(1.0 / (np.cosh(xi_eff) ** 2))
    bt0 = float(preset.b0_sheet * np.tanh(xi_eff))
    p0 = preset.rho_inf * r_gas * preset.t_inf + 0.5 * (preset.b0_sheet**2) * sech2
    rho0 = p0 / (r_gas * preset.t_inf)

    efac = float(amp * np.exp(sol.gamma_128 * t))
    c_chi = float(np.cos(preset.k_wave * chi))
    s_chi = float(np.sin(preset.k_wave * chi))

    rho = rho0 + efac * rho_h * c_chi
    temp = preset.t_inf + efac * temp_h * c_chi
    p_gas = rho * r_gas * temp

    u_n = efac * un_h * c_chi
    u_t = efac * ut_h * s_chi
    b_n = efac * bn_h * s_chi
    b_t = bt0 + efac * bt_h * c_chi
    b_b = preset.b_guide

    vel = u_n * e_n + u_t * e_t
    mag = b_n * e_n + b_t * e_t + b_b * e_b
    re = p_gas / (gamma - 1.0) + 0.5 * rho * float(np.dot(vel, vel)) + 0.5 * float(np.dot(mag, mag))

    prim = np.array([rho, vel[0], vel[1], vel[2], p_gas, temp, mag[0], mag[1], mag[2]], dtype=np.float64)
    q_state = np.array(
        [rho, rho * vel[0], rho * vel[1], rho * vel[2], re, mag[0], mag[1], mag[2], 0.0],
        dtype=np.float64,
    )
    return prim, q_state
