"""1-D steady nonlinear visco-resistive-conductive Becker MHD shock BVP and `amos_ode_mhd.F90` generator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

from amos_vv.codegen.fortran_emitter import audit_fortran_source, emit_real_literal
from amos_vv.codegen.mms_ns_periodic import VISC_CONSTANT, VISC_POWER, VISC_SUTHERLAND
from amos_vv.exact.compressible_bl import _chebyshev_dct1_coeffs, eval_piecewise_clenshaw_python
from amos_vv.exact.tearing_chebyshev import (
    GAMMA_MHD,
    N_MHD_COEFF,
    N_MHD_PANELS,
    R_GAS_MHD,
    TEARING_CATALOG,
    mhd_frame_3d,
    solve_tearing_preset,
)


@dataclass(frozen=True)
class BeckerMhdPreset:
    """Tabulated 1-D nonlinear visco-resistive-conductive oblique fast-magnetosonic Becker MHD shock preset."""

    mode_id: int
    name: str
    mach_fast: float
    visc_law: int
    mu0_visc: float
    eta_mhd: float
    prandtl: float
    b_normal: float
    bt_left: float
    rho_left: float = 1.0
    t_left: float = 1.0
    t_ref: float = 1.0
    s_suth: float = 0.3686
    visc_exp: float = 0.75
    zeta_bulk: float = 0.0
    half_domain: float = 2.0
    alpha_panels: float = 3.1


@dataclass(frozen=True)
class BeckerMhdSolution:
    """Solved heteroclinic visco-resistive-conductive Becker MHD shock and Clenshaw tables."""

    preset: BeckerMhdPreset
    m0_flux: float
    pn0_flux: float
    pt0_flux: float
    ez0_flux: float
    h0_flux: float
    xi_center_shift: float
    lam_neg: float
    eps_join: float
    y_join: np.ndarray
    v1_manifold: np.ndarray
    w2_manifold: np.ndarray
    y_left: np.ndarray
    y_right: np.ndarray
    q_left: np.ndarray
    q_right: np.ndarray
    rh_jump_residual: float
    max_clenshaw_err: float
    knots: np.ndarray
    coeff_un: np.ndarray
    coeff_ut: np.ndarray
    coeff_bt: np.ndarray
    coeff_temp: np.ndarray


BECKER_MHD_CATALOG: tuple[BeckerMhdPreset, ...] = (
    BeckerMhdPreset(
        mode_id=1,
        name="becker_mf2p0_const",
        mach_fast=2.0,
        visc_law=VISC_CONSTANT,
        mu0_visc=2.0e-2,
        eta_mhd=2.0e-2,
        prandtl=0.71,
        b_normal=0.75,
        bt_left=0.60,
    ),
    BeckerMhdPreset(
        mode_id=2,
        name="becker_mf2p2_suth",
        mach_fast=2.2,
        visc_law=VISC_SUTHERLAND,
        mu0_visc=2.0e-2,
        eta_mhd=2.0e-2,
        prandtl=0.71,
        b_normal=0.75,
        bt_left=0.60,
    ),
    BeckerMhdPreset(
        mode_id=3,
        name="becker_mf2p5_pow",
        mach_fast=2.5,
        visc_law=VISC_POWER,
        mu0_visc=2.5e-2,
        eta_mhd=2.0e-2,
        prandtl=0.71,
        b_normal=0.50,
        bt_left=0.80,
        half_domain=2.4,
        alpha_panels=3.2,
    ),
)


def _mu_law(temp: float, preset: BeckerMhdPreset) -> float:
    """Evaluate dynamic shear viscosity `mu(T)` matching FLUME's transport laws."""
    if preset.visc_law == VISC_SUTHERLAND:
        tr = temp / preset.t_ref
        return float(preset.mu0_visc * (tr * np.sqrt(tr)) * ((preset.t_ref + preset.s_suth) / (temp + preset.s_suth)))
    if preset.visc_law == VISC_POWER:
        return float(preset.mu0_visc * ((temp / preset.t_ref) ** preset.visc_exp))
    return float(preset.mu0_visc)


def _fast_magnetosonic_speed(rho: float, p_gas: float, bn: float, bt: float, gamma: float = GAMMA_MHD) -> float:
    """Compute fast magnetosonic speed `c_f` along the shock normal."""
    a2 = gamma * p_gas / rho
    b2 = (bn * bn + bt * bt) / rho
    bt2 = (bt * bt) / rho
    return float(np.sqrt(0.5 * (a2 + b2 + np.sqrt((a2 - b2) ** 2 + 4.0 * a2 * bt2))))


def _inviscid_1d_mhd_flux(
    rho: float,
    un: float,
    ut: float,
    temp: float,
    bn: float,
    bt: float,
    gamma: float = GAMMA_MHD,
    r_gas: float = R_GAS_MHD,
) -> np.ndarray:
    """Evaluate 8-component 1-D inviscid MHD flux `F_1(Q)` matching `ruth_mhd_flux`."""
    p_gas = rho * r_gas * temp
    pb = 0.5 * (bn * bn + bt * bt)
    pt = p_gas + pb
    re = p_gas / (gamma - 1.0) + 0.5 * rho * (un * un + ut * ut) + pb
    ub = un * bn + ut * bt
    return np.array(
        [
            rho * un,
            rho * un * un + pt - bn * bn,
            rho * un * ut - bn * bt,
            0.0,
            (re + pt) * un - ub * bn,
            0.0,
            bt * un - ut * bn,
            0.0,
        ],
        dtype=np.float64,
    )


def _state_from_y(
    y_vec: np.ndarray, m0: float, bn: float, gamma: float = GAMMA_MHD, r_gas: float = R_GAS_MHD
) -> np.ndarray:
    """Pack `[u_n, u_t, B_t, T]` into 8-component conservative MHD state `q(1:8)`."""
    un, ut, bt, temp = (float(v) for v in y_vec)
    rho = m0 / un
    p_gas = rho * r_gas * temp
    re = p_gas / (gamma - 1.0) + 0.5 * rho * (un * un + ut * ut) + 0.5 * (bn * bn + bt * bt)
    return np.array([rho, rho * un, rho * ut, 0.0, re, bn, bt, 0.0], dtype=np.float64)


@lru_cache(maxsize=16)
def solve_becker_mhd_shock(preset: BeckerMhdPreset) -> BeckerMhdSolution:
    """Solve the 1-D nonlinear visco-resistive-conductive fast-magnetosonic Becker MHD shock BVP to `~1e-15`."""
    cv = R_GAS_MHD / (GAMMA_MHD - 1.0)
    cp = GAMMA_MHD * cv

    rho_l = preset.rho_left
    t_l = preset.t_left
    p_l = rho_l * R_GAS_MHD * t_l
    bn = preset.b_normal
    bt_l = preset.bt_left
    cf_l = _fast_magnetosonic_speed(rho_l, p_l, bn, bt_l)
    un_l = preset.mach_fast * cf_l
    ut_l = 0.0

    with mp.workdps(50):
        gam_m = mp.mpf(5) / 3
        rg_m = mp.mpf(1)
        cv_m = rg_m / (gam_m - 1)
        cp_m = gam_m * cv_m
        rl_m = mp.mpf(str(rho_l))
        tl_m = mp.mpf(str(t_l))
        pl_m = rl_m * rg_m * tl_m
        bn_m = mp.mpf(str(bn))
        btl_m = mp.mpf(str(bt_l))
        a2_m = gam_m * pl_m / rl_m
        b2_m = (bn_m * bn_m + btl_m * btl_m) / rl_m
        bt2_m = (btl_m * btl_m) / rl_m
        cfl_m = mp.sqrt(mp.mpf("0.5") * (a2_m + b2_m + mp.sqrt((a2_m - b2_m) ** 2 + 4 * a2_m * bt2_m)))
        unl_m = mp.mpf(str(preset.mach_fast)) * cfl_m
        m0_m = rl_m * unl_m
        pn0_m = m0_m * unl_m + pl_m + mp.mpf("0.5") * btl_m * btl_m
        pt0_m = -bn_m * btl_m
        ez0_m = unl_m * btl_m
        h0_m = m0_m * (cp_m * tl_m + mp.mpf("0.5") * unl_m * unl_m) + unl_m * btl_m * btl_m
        sol_mp = mp.findroot(
            lambda un_v, ut_v, bt_v, t_v: (
                m0_m * un_v + m0_m * rg_m * t_v / un_v + mp.mpf("0.5") * bt_v * bt_v - pn0_m,
                m0_m * ut_v - bn_m * bt_v - pt0_m,
                un_v * bt_v - ut_v * bn_m - ez0_m,
                m0_m * cv_m * t_v
                - mp.mpf("0.5") * m0_m * (un_v * un_v + ut_v * ut_v)
                - mp.mpf("0.5") * un_v * bt_v * bt_v
                + bn_m * bt_v * ut_v
                + pn0_m * un_v
                + pt0_m * ut_v
                + ez0_m * bt_v
                - h0_m,
            ),
            (
                mp.mpf("0.38") * unl_m,
                mp.mpf("0.25"),
                mp.mpf("2.2") * btl_m,
                max(mp.mpf("1.8"), mp.mpf("0.55") * (mp.mpf(str(preset.mach_fast)) ** 2)) * tl_m,
            ),
        )
        un_l = float(unl_m)
        m0 = float(m0_m)
        pn0 = float(pn0_m)
        pt0 = float(pt0_m)
        ez0 = float(ez0_m)
        h0 = float(h0_m)
        y_left = np.array([un_l, 0.0, bt_l, t_l], dtype=np.float64)
        y_right = np.array([float(sol_mp[0]), float(sol_mp[1]), float(sol_mp[2]), float(sol_mp[3])], dtype=np.float64)

    def rhs(y_vec: np.ndarray) -> np.ndarray:
        un, ut, bt, temp = (float(v) for v in y_vec)
        mu = _mu_law(temp, preset)
        mu_long = (4.0 / 3.0) * mu + preset.zeta_bulk
        kap = mu * cp / preset.prandtl
        dun = (m0 * un + (m0 * R_GAS_MHD * temp) / un + 0.5 * bt * bt - pn0) / mu_long
        dut = (m0 * ut - bn * bt - pt0) / mu
        dbt = (un * bt - ut * bn - ez0) / preset.eta_mhd
        dtemp = (
            m0 * cv * temp
            - 0.5 * m0 * (un * un + ut * ut)
            - 0.5 * un * bt * bt
            + bn * bt * ut
            + pn0 * un
            + pt0 * ut
            + ez0 * bt
            - h0
        ) / kap
        return np.array([dun, dut, dbt, dtemp], dtype=np.float64)

    # Verify strict fast-magnetosonic shock admissibility (u_n,L > c_f,L and c_A,R < u_n,R < c_f,R)
    rho_r = m0 / float(y_right[0])
    p_r = rho_r * R_GAS_MHD * float(y_right[3])
    cf_r = _fast_magnetosonic_speed(rho_r, p_r, bn, float(y_right[2]))
    ca_r = abs(bn) / float(np.sqrt(rho_r))
    if not (ca_r < float(y_right[0]) < cf_r):
        msg = f"Downstream root for {preset.name} is not a fast MHD shock: ca={ca_r}, un={y_right[0]}, cf={cf_r}"
        raise RuntimeError(msg)

    f_l = _inviscid_1d_mhd_flux(rho_l, un_l, ut_l, t_l, bn, bt_l)
    f_r = _inviscid_1d_mhd_flux(rho_r, float(y_right[0]), float(y_right[1]), float(y_right[3]), bn, float(y_right[2]))
    rh_jump_res = float(np.max(np.abs(f_r - f_l)))

    # Compute exact 1-D stable manifold of y_right up to 2nd order: y(s) = y_R + e*v1 + e^2*w2
    eps_j = 1.0e-8
    jac_r = np.column_stack(
        [(rhs(y_right + eps_j * e) - rhs(y_right - eps_j * e)) / (2.0 * eps_j) for e in np.eye(4, dtype=np.float64)]
    )
    evals, evecs = np.linalg.eig(jac_r)
    idx_neg = int(np.argmin(evals.real))
    lam_neg = float(evals[idx_neg].real)
    v1 = evecs[:, idx_neg].real.astype(np.float64)
    if v1[0] < 0.0:
        v1 = -v1
    v1 = v1 / float(np.linalg.norm(v1))

    h2 = 1.0e-5
    d2_half = 0.5 * (rhs(y_right + h2 * v1) - 2.0 * rhs(y_right) + rhs(y_right - h2 * v1)) / (h2 * h2)
    w2 = np.linalg.solve(2.0 * lam_neg * np.eye(4, dtype=np.float64) - jac_r, d2_half)

    eps0 = 1.0e-10
    y_join = y_right + eps0 * v1 + (eps0 * eps0) * w2
    mid_un = 0.5 * (un_l + float(y_right[0]))

    def _center_event(_xi: float, y_curr: np.ndarray) -> float:
        return float(y_curr[0]) - mid_un

    _center_event.terminal = False  # type: ignore[attr-defined]
    s_min = -4.2
    ivp_center = solve_ivp(
        lambda _s, y_curr: rhs(y_curr),
        (0.0, s_min),
        y_join,
        method="DOP853",
        rtol=2.25e-14,
        atol=1.0e-15,
        max_step=5.0e-4,
        events=_center_event,
    )
    if not ivp_center.success or len(ivp_center.t_events[0]) == 0:
        msg = f"Backward heteroclinic integration failed for {preset.name}"
        raise RuntimeError(msg)
    xi_c = float(ivp_center.t_events[0][0])

    l_dom = preset.half_domain
    u_grid = np.linspace(-1.0, 1.0, N_MHD_PANELS + 1, dtype=np.float64)
    knots = l_dom * np.sinh(preset.alpha_panels * u_grid) / float(np.sinh(preset.alpha_panels))
    knots[0] = -l_dom
    knots[-1] = l_dom

    s_asc = -np.cos(np.pi * np.arange(N_MHD_COEFF, dtype=np.float64) / float(N_MHD_COEFF - 1))
    panel_nodes: list[np.ndarray] = []
    for p_idx in range(N_MHD_PANELS):
        a_k = float(knots[p_idx])
        b_k = float(knots[p_idx + 1])
        nds = 0.5 * (a_k + b_k) + 0.5 * (b_k - a_k) * s_asc
        nds[0] = a_k
        nds[-1] = b_k
        panel_nodes.append(nds)

    xi_test = np.linspace(-l_dom, l_dom, 700, dtype=np.float64)
    all_xi = np.concatenate([*panel_nodes, xi_test])
    s_shifted = all_xi + xi_c
    neg_mask = (s_shifted < 0.0) & (s_shifted > s_min)
    s_neg_unique = np.unique(s_shifted[neg_mask])

    ivp_eval = solve_ivp(
        lambda _s, y_curr: rhs(y_curr),
        (0.0, s_min),
        y_join,
        method="DOP853",
        t_eval=s_neg_unique[::-1],
        rtol=2.25e-14,
        atol=1.0e-15,
        max_step=5.0e-4,
    )
    if not ivp_eval.success:
        msg = f"Node evaluation DOP853 failed for {preset.name}"
        raise RuntimeError(msg)

    y_all = np.empty((4, all_xi.size), dtype=np.float64)
    y_all[:, neg_mask] = ivp_eval.y[:, ::-1][:, np.searchsorted(s_neg_unique, s_shifted[neg_mask])]
    pos_mask = s_shifted >= 0.0
    if np.any(pos_mask):
        e_pos = eps0 * np.exp(lam_neg * s_shifted[pos_mask])
        y_all[:, pos_mask] = y_right[:, None] + v1[:, None] * e_pos[None, :] + w2[:, None] * ((e_pos * e_pos)[None, :])
    far_l_mask = s_shifted <= s_min
    if np.any(far_l_mask):
        y_all[:, far_l_mask] = y_left[:, None]

    tables = [np.zeros((N_MHD_COEFF, N_MHD_PANELS), dtype=np.float64) for _ in range(4)]
    for p_idx in range(N_MHD_PANELS):
        sl_p = slice(p_idx * N_MHD_COEFF, (p_idx + 1) * N_MHD_COEFF)
        for k_var in range(4):
            tables[k_var][:, p_idx] = _chebyshev_dct1_coeffs(y_all[k_var, sl_p])

    y_test_ref = y_all[:, N_MHD_PANELS * N_MHD_COEFF :]
    max_clen_err = 0.0
    for k_var in range(4):
        clen_v = eval_piecewise_clenshaw_python(xi_test, knots, tables[k_var])
        max_clen_err = max(max_clen_err, float(np.max(np.abs(clen_v - y_test_ref[k_var]))))

    return BeckerMhdSolution(
        preset=preset,
        m0_flux=m0,
        pn0_flux=pn0,
        pt0_flux=pt0,
        ez0_flux=ez0,
        h0_flux=h0,
        xi_center_shift=xi_c,
        lam_neg=lam_neg,
        eps_join=eps0,
        y_join=y_join,
        v1_manifold=v1,
        w2_manifold=w2,
        y_left=y_left,
        y_right=y_right,
        q_left=_state_from_y(y_left, m0, bn),
        q_right=_state_from_y(y_right, m0, bn),
        rh_jump_residual=rh_jump_res,
        max_clenshaw_err=max_clen_err,
        knots=knots,
        coeff_un=tables[0],
        coeff_ut=tables[1],
        coeff_bt=tables[2],
        coeff_temp=tables[3],
    )


def eval_becker_dop853_1d(xi_values: np.ndarray, preset: BeckerMhdPreset) -> np.ndarray:
    """Evaluate `[u_n, u_t, B_t, T]` directly via `DOP853` heteroclinic integration (independent of Clenshaw)."""
    sol = solve_becker_mhd_shock(preset)
    cv = R_GAS_MHD / (GAMMA_MHD - 1.0)
    cp = GAMMA_MHD * cv
    bn = preset.b_normal
    m0 = sol.m0_flux
    pn0 = sol.pn0_flux
    pt0 = sol.pt0_flux
    ez0 = sol.ez0_flux
    h0 = sol.h0_flux

    def rhs(y_vec: np.ndarray) -> np.ndarray:
        un, ut, bt, temp = (float(v) for v in y_vec)
        mu = _mu_law(temp, preset)
        mu_long = (4.0 / 3.0) * mu + preset.zeta_bulk
        kap = mu * cp / preset.prandtl
        return np.array(
            [
                (m0 * un + (m0 * R_GAS_MHD * temp) / un + 0.5 * bt * bt - pn0) / mu_long,
                (m0 * ut - bn * bt - pt0) / mu,
                (un * bt - ut * bn - ez0) / preset.eta_mhd,
                (
                    m0 * cv * temp
                    - 0.5 * m0 * (un * un + ut * ut)
                    - 0.5 * un * bt * bt
                    + bn * bt * ut
                    + pn0 * un
                    + pt0 * ut
                    + ez0 * bt
                    - h0
                )
                / kap,
            ],
            dtype=np.float64,
        )

    xi_arr = np.atleast_1d(np.asarray(xi_values, dtype=np.float64))
    s_arr = xi_arr + sol.xi_center_shift
    out = np.empty((4, xi_arr.size), dtype=np.float64)

    pos_mask = s_arr >= 0.0
    if np.any(pos_mask):
        e_p = sol.eps_join * np.exp(sol.lam_neg * s_arr[pos_mask])
        out[:, pos_mask] = (
            sol.y_right[:, None]
            + sol.v1_manifold[:, None] * e_p[None, :]
            + sol.w2_manifold[:, None] * ((e_p**2)[None, :])
        )
    far_l = s_arr <= -4.2
    if np.any(far_l):
        out[:, far_l] = sol.y_left[:, None]

    mid_mask = (s_arr < 0.0) & (s_arr > -4.2)
    if np.any(mid_mask):
        s_sub = s_arr[mid_mask]
        s_unique = np.unique(s_sub)[::-1]
        ivp = solve_ivp(
            lambda _s, y_curr: rhs(y_curr),
            (0.0, -4.2),
            sol.y_join,
            method="DOP853",
            t_eval=s_unique,
            rtol=2.25e-14,
            atol=1.0e-15,
            max_step=5.0e-4,
        )
        y_asc = ivp.y[:, ::-1]
        s_asc = s_unique[::-1]
        idx_map = np.searchsorted(s_asc, s_sub)
        out[:, mid_mask] = y_asc[:, idx_map]
    return out


def eval_becker_mhd_exact_3d_batch(
    coords: np.ndarray,
    rots: np.ndarray,
    preset: BeckerMhdPreset,
    gamma: float = GAMMA_MHD,
    r_gas: float = R_GAS_MHD,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-evaluate 3-D rotated Becker MHD shock over `N` points in one `DOP853` sweep."""
    sol = solve_becker_mhd_shock(preset)
    n_pts = coords.shape[0]
    xis = np.empty(n_pts, dtype=np.float64)
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n_pts):
        e_n, e_t, e_b = mhd_frame_3d(float(rots[i, 0]), float(rots[i, 1]))
        frames.append((e_n, e_t, e_b))
        dx_v = coords[i, :3] - rots[i, 2:5]
        xis[i] = float(np.dot(dx_v, e_n))

    y_all = np.empty((4, n_pts), dtype=np.float64)
    l_mask = xis <= float(sol.knots[0])
    r_mask = xis >= float(sol.knots[-1])
    m_mask = ~(l_mask | r_mask)
    if np.any(l_mask):
        y_all[:, l_mask] = sol.y_left[:, None]
    if np.any(r_mask):
        y_all[:, r_mask] = sol.y_right[:, None]
    if np.any(m_mask):
        y_all[:, m_mask] = eval_becker_dop853_1d(xis[m_mask], preset)

    prims = np.empty((n_pts, 9), dtype=np.float64)
    q_states = np.empty((n_pts, 9), dtype=np.float64)
    bn = preset.b_normal
    for i in range(n_pts):
        e_n, e_t, _ = frames[i]
        un, ut, bt, temp = (float(v) for v in y_all[:, i])
        rho = sol.m0_flux / un
        p_gas = rho * r_gas * temp
        vel = un * e_n + ut * e_t
        mag = bn * e_n + bt * e_t
        re = p_gas / (gamma - 1.0) + 0.5 * rho * float(np.dot(vel, vel)) + 0.5 * float(np.dot(mag, mag))
        prims[i] = [rho, vel[0], vel[1], vel[2], p_gas, temp, mag[0], mag[1], mag[2]]
        q_states[i] = [rho, rho * vel[0], rho * vel[1], rho * vel[2], re, mag[0], mag[1], mag[2], 0.0]
    return prims, q_states


def eval_becker_mhd_exact_3d(
    x: float,
    y: float,
    z: float,
    preset: BeckerMhdPreset,
    alpha_rot: float = 0.0,
    beta_rot: float = 0.0,
    cx: float = 0.0,
    cy: float = 0.0,
    cz: float = 0.0,
    gamma: float = GAMMA_MHD,
    r_gas: float = R_GAS_MHD,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3-D rotated nonlinear Becker MHD shock at `(x, y, z)` via independent `DOP853` ODE truth."""
    sol = solve_becker_mhd_shock(preset)
    e_n, e_t, e_b = mhd_frame_3d(alpha_rot, beta_rot)
    xi = float(np.dot(np.array([x - cx, y - cy, z - cz], dtype=np.float64), e_n))
    if xi <= float(sol.knots[0]):
        un, ut, bt, temp = (float(v) for v in sol.y_left)
    elif xi >= float(sol.knots[-1]):
        un, ut, bt, temp = (float(v) for v in sol.y_right)
    else:
        y_pt = eval_becker_dop853_1d(np.array([xi], dtype=np.float64), preset)[:, 0]
        un, ut, bt, temp = (float(v) for v in y_pt)

    rho = sol.m0_flux / un
    p_gas = rho * r_gas * temp
    bn = preset.b_normal

    vel = un * e_n + ut * e_t + 0.0 * e_b
    mag = bn * e_n + bt * e_t + 0.0 * e_b
    re = p_gas / (gamma - 1.0) + 0.5 * rho * float(np.dot(vel, vel)) + 0.5 * float(np.dot(mag, mag))

    prim = np.array([rho, vel[0], vel[1], vel[2], p_gas, temp, mag[0], mag[1], mag[2]], dtype=np.float64)
    q_state = np.array(
        [rho, rho * vel[0], rho * vel[1], rho * vel[2], re, mag[0], mag[1], mag[2], 0.0],
        dtype=np.float64,
    )
    return prim, q_state


def _format_f90_array_1d(values: np.ndarray, indent: int = 6, max_col: int = 114) -> list[str]:
    """Format a 1-D float64 vector as a wrapped Fortran `_R_P` array constructor `[ ... ]`."""
    tokens = [emit_real_literal(float(v), dps=17) for v in values]
    pad = " " * indent
    lines: list[str] = []
    cur = pad + "[ " + tokens[0]
    for tok in tokens[1:]:
        cand = f"{cur}, {tok}"
        if len(cand) + 2 <= max_col:
            cur = cand
        else:
            lines.append(cur + ", &")
            cur = pad + "  " + tok
    lines.append(cur + " ]")
    return lines


def _reshape_decl(name: str, shape_str: str, flat: np.ndarray) -> list[str]:
    """Emit a rank-2+ Fortran `parameter` declaration with `<= 255` continuation lines when `flat.size <= 700`."""
    body = _format_f90_array_1d(flat, indent=6, max_col=114)
    out = [f"real(R_P), parameter :: {name}({shape_str}) = reshape( &"]
    out.extend(body[:-1])
    out.append(f"{body[-1]}, &")
    out.append(f"      [ {shape_str} ])")
    return out


def render_ode_mhd_module() -> str:
    """Solve all 3 Becker MHD shocks and 3 Chebyshev tearing eigenmodes and emit `src/lib/amos_ode_mhd.F90`."""
    becker_sols = [solve_becker_mhd_shock(pr) for pr in BECKER_MHD_CATALOG]
    tearing_sols = [solve_tearing_preset(pr) for pr in TEARING_CATALOG]
    n_becker = len(becker_sols)
    n_tear = len(tearing_sols)
    n_modes = n_becker + n_tear

    all_knots = np.column_stack([*[s.knots for s in becker_sols], *[s.knots for s in tearing_sols]]).ravel(order="F")

    # Pack 6 Clenshaw slots per mode:
    # - Becker (modes 1..3): slot 1=un, slot 2=ut, slot 3=Bt, slot 4=T, slot 5=0, slot 6=0
    # - Tearing (modes 4..6): slot 1=rho_hat, slot 2=un_hat, slot 3=ut_hat, slot 4=T_hat, slot 5=Bn_hat, slot 6=Bt_hat
    z_table = np.zeros((N_MHD_COEFF, N_MHD_PANELS), dtype=np.float64)
    slot_tables: list[list[np.ndarray]] = [[] for _ in range(6)]
    for bs in becker_sols:
        slot_tables[0].append(bs.coeff_un)
        slot_tables[1].append(bs.coeff_ut)
        slot_tables[2].append(bs.coeff_bt)
        slot_tables[3].append(bs.coeff_temp)
        slot_tables[4].append(z_table)
        slot_tables[5].append(z_table)
    for ts in tearing_sols:
        slot_tables[0].append(ts.coeff_rho)
        slot_tables[1].append(ts.coeff_un)
        slot_tables[2].append(ts.coeff_ut)
        slot_tables[3].append(ts.coeff_temp)
        slot_tables[4].append(ts.coeff_bn)
        slot_tables[5].append(ts.coeff_bt)

    shape_knots = f"{N_MHD_PANELS + 1}_I4P, {n_modes}_I4P"
    shape_m2d = f"{N_MHD_COEFF}_I4P, {N_MHD_PANELS}_I4P"
    shape_3d = f"{N_MHD_COEFF}_I4P, {N_MHD_PANELS}_I4P, {n_modes}_I4P"

    per_slot_decls: list[str] = []
    slot_full_names: list[str] = []
    for s_idx in range(6):
        sub_names: list[str] = []
        for m_idx in range(n_modes):
            sname = f"MHD_C{s_idx + 1}_M{m_idx + 1:02d}"
            sub_names.append(sname)
            per_slot_decls.extend(_reshape_decl(sname, shape_m2d, slot_tables[s_idx][m_idx].ravel(order="F")))
        fname = f"MHD_COEFF_{s_idx + 1}"
        slot_full_names.append(fname)
        joined = ", ".join(sub_names)
        per_slot_decls.extend(
            [
                f"real(R_P), parameter :: {fname}({shape_3d}) = reshape( &",
                f"   [ {joined} ], &",
                f"   [ {shape_3d} ])",
            ]
        )

    is_tear_toks = ", ".join(["0_I4P"] * n_becker + ["1_I4P"] * n_tear)
    mu0_arr = np.array(
        [*[s.preset.mu0_visc for s in becker_sols], *[s.preset.mu0_visc for s in tearing_sols]],
        dtype=np.float64,
    )
    eta_arr = np.array(
        [*[s.preset.eta_mhd for s in becker_sols], *[s.preset.eta_mhd for s in tearing_sols]],
        dtype=np.float64,
    )
    pr_arr = np.array(
        [*[s.preset.prandtl for s in becker_sols], *[s.preset.prandtl for s in tearing_sols]],
        dtype=np.float64,
    )
    m0_arr = np.array([*[s.m0_flux for s in becker_sols], *([0.0] * n_tear)], dtype=np.float64)
    bn_arr = np.array([*[s.preset.b_normal for s in becker_sols], *([0.0] * n_tear)], dtype=np.float64)
    gr_arr = np.array([*([0.0] * n_becker), *[s.gamma_128 for s in tearing_sols]], dtype=np.float64)
    kw_arr = np.array([*([0.0] * n_becker), *[s.preset.k_wave for s in tearing_sols]], dtype=np.float64)
    b0_arr = np.array([*([0.0] * n_becker), *[s.preset.b0_sheet for s in tearing_sols]], dtype=np.float64)
    bg_arr = np.array([*([0.0] * n_becker), *[s.preset.b_guide for s in tearing_sols]], dtype=np.float64)
    rinf_arr = np.array([*([1.0] * n_becker), *[s.preset.rho_inf for s in tearing_sols]], dtype=np.float64)
    tinf_arr = np.array([*([1.0] * n_becker), *[s.preset.t_inf for s in tearing_sols]], dtype=np.float64)

    yl_flat = np.column_stack([s.y_left for s in becker_sols]).ravel(order="F")
    yr_flat = np.column_stack([s.y_right for s in becker_sols]).ravel(order="F")
    ql_flat = np.column_stack([s.q_left for s in becker_sols]).ravel(order="F")
    qr_flat = np.column_stack([s.q_right for s in becker_sols]).ravel(order="F")

    def _vec_decl(vname: str, arr: np.ndarray) -> list[str]:
        body = _format_f90_array_1d(arr, indent=6, max_col=114)
        return [f"real(R_P), parameter :: {vname}({arr.size}_I4P) = &", *body]

    mode_consts = [
        *[f"integer(I4P), parameter :: AMOS_MHD_{s.preset.name.upper()} = {s.preset.mode_id}_I4P" for s in becker_sols],
        *[
            f"integer(I4P), parameter :: AMOS_MHD_{s.preset.name.upper()} = {s.preset.mode_id}_I4P"
            for s in tearing_sols
        ],
    ]
    mode_exports = [
        *[f"public :: AMOS_MHD_{s.preset.name.upper()}" for s in becker_sols],
        *[f"public :: AMOS_MHD_{s.preset.name.upper()}" for s in tearing_sols],
    ]

    lines: list[str] = [
        "!< AMOS, Clenshaw 3-D-rotated visco-resistive Becker MHD shock and Chebyshev tearing eigenmodes (step 3.2).",
        "!<",
        "!< AUTO-GENERATED by `scripts/gen_amos.py` (`amos_vv.exact.becker_mhd`, `amos_vv.exact.tearing_chebyshev`).",
        "!< Do not edit by hand; run `python/.venv/bin/python scripts/gen_amos.py` and verify with `--check`.",
        "module amos_ode_mhd",
        "!< Piecewise Chebyshev Clenshaw tables (`20` `sinh`-stretched panels x `32` coefficients) for 3 nonlinear",
        "!< visco-resistive-conductive fast-magnetosonic Becker MHD shocks (`M_f in {2.0, 2.2, 3.0}`, constant,",
        "!< Sutherland, power-law viscosity) and 3 compressible visco-resistive Harris-sheet tearing eigenmodes.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_NV_MHD, AMOS_NV_MHD_GLM, &",
        "                                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &",
        "                                 AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, AMOS_IQ_PSI, &",
        "                                 amos_params_t",
        "use amos_clenshaw,        only : amos_gl4_point, amos_gl4_weight",
        "implicit none",
        "private",
        "",
        "public :: AMOS_ODE_MHD_N_MODES, AMOS_ODE_MHD_N_PANELS, AMOS_ODE_MHD_N_COEFF",
        *mode_exports,
        "public :: amos_ode_mhd_frame",
        "public :: amos_ode_mhd_metadata",
        "public :: amos_ode_mhd_shock_jumps",
        "public :: amos_ode_mhd_tearing_eq_source",
        "public :: amos_ode_mhd_primitive",
        "public :: amos_ode_mhd_state",
        "public :: amos_ode_mhd_cell_avg",
        "",
        f"integer(I4P), parameter :: AMOS_ODE_MHD_N_MODES  = {n_modes}_I4P",
        f"integer(I4P), parameter :: AMOS_ODE_MHD_N_PANELS = {N_MHD_PANELS}_I4P",
        f"integer(I4P), parameter :: AMOS_ODE_MHD_N_COEFF  = {N_MHD_COEFF}_I4P",
        f"integer(I4P), parameter :: N_BECKER_MODES        = {n_becker}_I4P",
        *mode_consts,
        "",
        "real(R_P), parameter :: GAMMA_MHD_DEFAULT = (5.0_R_P / 3.0_R_P)",
        f"integer(I4P), parameter :: MHD_IS_TEAR({n_modes}_I4P) = [ {is_tear_toks} ]",
        *_vec_decl("MHD_MU0", mu0_arr),
        *_vec_decl("MHD_ETA", eta_arr),
        *_vec_decl("MHD_PRANDTL", pr_arr),
        *_vec_decl("MHD_M0_FLUX", m0_arr),
        *_vec_decl("MHD_BN_SHOCK", bn_arr),
        *_vec_decl("MHD_GROWTH", gr_arr),
        *_vec_decl("MHD_KWAVE", kw_arr),
        *_vec_decl("MHD_B0_SHEET", b0_arr),
        *_vec_decl("MHD_BGUIDE", bg_arr),
        *_vec_decl("MHD_RHO_INF", rinf_arr),
        *_vec_decl("MHD_T_INF", tinf_arr),
        *_reshape_decl("MHD_YL_SHOCK", f"4_I4P, {n_becker}_I4P", yl_flat),
        *_reshape_decl("MHD_YR_SHOCK", f"4_I4P, {n_becker}_I4P", yr_flat),
        *_reshape_decl("MHD_QL_SHOCK", f"AMOS_NV_MHD, {n_becker}_I4P", ql_flat),
        *_reshape_decl("MHD_QR_SHOCK", f"AMOS_NV_MHD, {n_becker}_I4P", qr_flat),
        *_reshape_decl("MHD_KNOTS", shape_knots, all_knots),
        *per_slot_decls,
        "!$acc declare copyin(MHD_IS_TEAR, MHD_MU0, MHD_ETA, MHD_PRANDTL, MHD_M0_FLUX, MHD_BN_SHOCK)",
        "!$acc declare copyin(MHD_GROWTH, MHD_KWAVE, MHD_B0_SHEET, MHD_BGUIDE, MHD_RHO_INF, MHD_T_INF)",
        "!$acc declare copyin(MHD_YL_SHOCK, MHD_YR_SHOCK, MHD_QL_SHOCK, MHD_QR_SHOCK, MHD_KNOTS)",
        f"!$acc declare copyin({', '.join(slot_full_names)})",
        "!$omp declare target(MHD_IS_TEAR, MHD_MU0, MHD_ETA, MHD_PRANDTL, MHD_M0_FLUX, MHD_BN_SHOCK)",
        "!$omp declare target(MHD_GROWTH, MHD_KWAVE, MHD_B0_SHEET, MHD_BGUIDE, MHD_RHO_INF, MHD_T_INF)",
        "!$omp declare target(MHD_YL_SHOCK, MHD_YR_SHOCK, MHD_QL_SHOCK, MHD_QR_SHOCK, MHD_KNOTS)",
        f"!$omp declare target({', '.join(slot_full_names)})",
        "",
        "contains",
        "   pure function clamp_mode(mode_id) result(mid)",
        "   !< Clamp `mode_id` into `1..AMOS_ODE_MHD_N_MODES`.",
        "   integer(I4P), intent(in) :: mode_id !< Requested preset index.",
        "   integer(I4P)             :: mid     !< Validated preset index.",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   if (mode_id >= 1_I4P .and. mode_id <= AMOS_ODE_MHD_N_MODES) then",
        "      mid = mode_id",
        "   else",
        "      mid = 1_I4P",
        "   endif",
        "   endfunction clamp_mode",
        "",
        "   pure subroutine amos_ode_mhd_frame(alpha, beta, e_n, e_t, e_b)",
        "   !< Return right-handed orthonormal 3-D frame `(e_n, e_t, e_b)` for `Q = R_y(-beta) R_z(alpha)`.",
        "   real(R_P), intent(in)  :: alpha, beta !< Rotation angles [rad].",
        "   real(R_P), intent(out) :: e_n(3)      !< Shock / current-sheet normal unit vector.",
        "   real(R_P), intent(out) :: e_t(3)      !< Coplanar tangential unit vector.",
        "   real(R_P), intent(out) :: e_b(3)      !< Binormal / out-of-plane unit vector (`e_n x e_t`).",
        "   real(R_P)              :: ca, sa, cb, sb",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   ca     = cos(alpha)",
        "   sa     = sin(alpha)",
        "   cb     = cos(beta)",
        "   sb     = sin(beta)",
        "   e_n(1) = cb * ca",
        "   e_n(2) = cb * sa",
        "   e_n(3) = sb",
        "   e_t(1) = -sa",
        "   e_t(2) = ca",
        "   e_t(3) = 0.0_R_P",
        "   e_b(1) = -sb * ca",
        "   e_b(2) = -sb * sa",
        "   e_b(3) = cb",
        "   endsubroutine amos_ode_mhd_frame",
        "",
        "   pure subroutine amos_ode_mhd_metadata(mode_id, is_tearing, gamma_mhd, mu0, eta, prandtl, &",
        "                                         growth_rate, k_tear)",
        "   !< Query physical transport parameters and tearing eigenvalue metadata for preset `mode_id`.",
        "   integer(I4P), intent(in)  :: mode_id     !< Preset selector in 1..6.",
        "   logical,      intent(out) :: is_tearing  !< `.true.` for tearing modes, `.false.` for Becker shocks.",
        "   real(R_P),    intent(out) :: gamma_mhd   !< Tabulated specific-heat ratio (5/3).",
        "   real(R_P),    intent(out) :: mu0, eta    !< Reference dynamic viscosity and magnetic diffusivity.",
        "   real(R_P),    intent(out) :: prandtl     !< Molecular Prandtl number.",
        "   real(R_P),    intent(out) :: growth_rate !< Converged linear tearing growth rate sigma (`0` for shocks).",
        "   real(R_P),    intent(out) :: k_tear      !< Sheet-tangential wavenumber k (`0` for shocks).",
        "   integer(I4P)              :: mid",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   mid         = clamp_mode(mode_id)",
        "   is_tearing  = (MHD_IS_TEAR(mid) == 1_I4P)",
        "   gamma_mhd   = GAMMA_MHD_DEFAULT",
        "   mu0         = MHD_MU0(mid)",
        "   eta         = MHD_ETA(mid)",
        "   prandtl     = MHD_PRANDTL(mid)",
        "   growth_rate = MHD_GROWTH(mid)",
        "   k_tear      = MHD_KWAVE(mid)",
        "   endsubroutine amos_ode_mhd_metadata",
        "",
        "   pure subroutine amos_ode_mhd_shock_jumps(mode_id, q_left, q_right)",
        "   !< Return exact unrotated 1-D Rankine-Hugoniot upstream and downstream 8-eq states for Becker mode `1..3`.",
        "   integer(I4P), intent(in)  :: mode_id              !< Becker shock mode in 1..3.",
        "   real(R_P),    intent(out) :: q_left(AMOS_NV_MHD)  !< Upstream super-fast conservative state.",
        "   real(R_P),    intent(out) :: q_right(AMOS_NV_MHD) !< Downstream sub-fast conservative state.",
        "   integer(I4P)              :: bid, m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   bid = min(max(mode_id, 1_I4P), N_BECKER_MODES)",
        "   do m = 1_I4P, AMOS_NV_MHD",
        "      q_left(m)  = MHD_QL_SHOCK(m, bid)",
        "      q_right(m) = MHD_QR_SHOCK(m, bid)",
        "   enddo",
        "   endsubroutine amos_ode_mhd_shock_jumps",
        "",
        "   pure function eval_mhd_slot(slot_id, mid, xi) result(val)",
        "   !< Scalar-indexed Clenshaw evaluator avoiding strided device temporary array sections.",
        "   integer(I4P), intent(in) :: slot_id !< Coefficient slot in 1..6.",
        "   integer(I4P), intent(in) :: mid     !< Mode index in 1..AMOS_ODE_MHD_N_MODES.",
        "   real(R_P),    intent(in) :: xi      !< Normal coordinate.",
        "   real(R_P)                :: val     !< Interpolated profile value.",
        "   real(R_P)                :: xi_eff, a, b, s, b1, b2, bk, two_s, ck",
        "   integer(I4P)             :: lo, hi, mid_p, p, k",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   xi_eff = min(max(xi, MHD_KNOTS(1_I4P, mid)), MHD_KNOTS(AMOS_ODE_MHD_N_PANELS + 1_I4P, mid))",
        "   if (xi_eff <= MHD_KNOTS(2_I4P, mid)) then",
        "      p = 1_I4P",
        "   elseif (xi_eff >= MHD_KNOTS(AMOS_ODE_MHD_N_PANELS, mid)) then",
        "      p = AMOS_ODE_MHD_N_PANELS",
        "   else",
        "      lo = 1_I4P",
        "      hi = AMOS_ODE_MHD_N_PANELS",
        "      do while (lo < hi)",
        "         mid_p = (lo + hi + 1_I4P) / 2_I4P",
        "         if (xi_eff >= MHD_KNOTS(mid_p, mid)) then",
        "            lo = mid_p",
        "         else",
        "            hi = mid_p - 1_I4P",
        "         endif",
        "      enddo",
        "      p = lo",
        "   endif",
        "   a     = MHD_KNOTS(p, mid)",
        "   b     = MHD_KNOTS(p + 1_I4P, mid)",
        "   s     = ((xi_eff - a) - (b - xi_eff)) / (b - a)",
        "   b1    = 0.0_R_P",
        "   b2    = 0.0_R_P",
        "   two_s = 2.0_R_P * s",
        "   do k = AMOS_ODE_MHD_N_COEFF, 2_I4P, -1_I4P",
        "      select case (slot_id)",
        "      case (1_I4P); ck = MHD_COEFF_1(k, p, mid)",
        "      case (2_I4P); ck = MHD_COEFF_2(k, p, mid)",
        "      case (3_I4P); ck = MHD_COEFF_3(k, p, mid)",
        "      case (4_I4P); ck = MHD_COEFF_4(k, p, mid)",
        "      case (5_I4P); ck = MHD_COEFF_5(k, p, mid)",
        "      case default; ck = MHD_COEFF_6(k, p, mid)",
        "      endselect",
        "      bk = two_s * b1 - b2 + ck",
        "      b2 = b1",
        "      b1 = bk",
        "   enddo",
        "   select case (slot_id)",
        "   case (1_I4P); ck = MHD_COEFF_1(1_I4P, p, mid)",
        "   case (2_I4P); ck = MHD_COEFF_2(1_I4P, p, mid)",
        "   case (3_I4P); ck = MHD_COEFF_3(1_I4P, p, mid)",
        "   case (4_I4P); ck = MHD_COEFF_4(1_I4P, p, mid)",
        "   case (5_I4P); ck = MHD_COEFF_5(1_I4P, p, mid)",
        "   case default; ck = MHD_COEFF_6(1_I4P, p, mid)",
        "   endselect",
        "   val = s * b1 - b2 + ck",
        "   endfunction eval_mhd_slot",
        "",
        "   pure subroutine amos_ode_mhd_tearing_eq_source(x, y, z, params, s_eq)",
        "   !< Evaluate exact 3-D rotated background Ohmic source `s_eq(1:9) = div(F_ohm(Q_0))` holding the Harris",
        "   !< current sheet stationary in nonlinear visco-resistive MHD evolutions (`0` for Becker shock modes).",
        "   real(R_P),           intent(in)  :: x, y, z                !< Cartesian coordinates.",
        "   type(amos_params_t), intent(in)  :: params                 !< POD parameter struct.",
        "   real(R_P),           intent(out) :: s_eq(AMOS_NV_MHD_GLM)  !< Equilibrium source vector.",
        "   real(R_P)                        :: e_n(3), e_t(3), e_b(3), xi, ch_xi, sech2, th, b0, eta, s_bt",
        "   integer(I4P)                     :: mid, m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   do m = 1_I4P, AMOS_NV_MHD_GLM",
        "      s_eq(m) = 0.0_R_P",
        "   enddo",
        "   mid = clamp_mode(params%mode_id)",
        "   if (MHD_IS_TEAR(mid) == 0_I4P) return",
        "   call amos_ode_mhd_frame(alpha=params%alpha_rot, beta=params%beta_rot, e_n=e_n, e_t=e_t, e_b=e_b)",
        "   xi    = (x - params%cx) * e_n(1) + (y - params%cy) * e_n(2) + (z - params%cz) * e_n(3)",
        "   ch_xi = cosh(min(max(xi, -50.0_R_P), 50.0_R_P))",
        "   sech2 = 1.0_R_P / (ch_xi * ch_xi)",
        "   th    = tanh(xi)",
        "   b0    = MHD_B0_SHEET(mid)",
        "   eta   = MHD_ETA(mid)",
        "   s_bt  = 2.0_R_P * eta * b0 * sech2 * th",
        "   s_eq(AMOS_IQ_RE) = -eta * (b0 * b0) * sech2 * (sech2 - 2.0_R_P * (th * th))",
        "   s_eq(AMOS_IQ_BX) = s_bt * e_t(1)",
        "   s_eq(AMOS_IQ_BY) = s_bt * e_t(2)",
        "   s_eq(AMOS_IQ_BZ) = s_bt * e_t(3)",
        "   endsubroutine amos_ode_mhd_tearing_eq_source",
        "",
        "   pure subroutine amos_ode_mhd_primitive(x, y, z, t, params, rho, u, v, w, p, temp, bx, by, bz)",
        "   !< Evaluate 3-D rotated primitive fields `(rho, u, v, w, p, T, Bx, By, Bz)` for Becker or tearing modes.",
        "   real(R_P),           intent(in)  :: x, y, z, t   !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params       !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w !< Density and Cartesian velocity components.",
        "   real(R_P),           intent(out) :: p, temp      !< Thermal gas pressure and temperature.",
        "   real(R_P),           intent(out) :: bx, by, bz   !< Rationalized magnetic field components.",
        "   real(R_P)                        :: e_n(3), e_t(3), e_b(3), xi, chi, xi_eff, ch_xi, sech2",
        "   real(R_P)                        :: un, ut, bn, bt, bb, rho0, p0, b0, efac, c_chi, s_chi",
        "   real(R_P)                        :: rho_h, un_h, ut_h, temp_h, bn_h, bt_h",
        "   integer(I4P)                     :: mid",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   mid = clamp_mode(params%mode_id)",
        "   call amos_ode_mhd_frame(alpha=params%alpha_rot, beta=params%beta_rot, e_n=e_n, e_t=e_t, e_b=e_b)",
        "   xi  = (x - params%cx) * e_n(1) + (y - params%cy) * e_n(2) + (z - params%cz) * e_n(3)",
        "   chi = (x - params%cx) * e_t(1) + (y - params%cy) * e_t(2) + (z - params%cz) * e_t(3)",
        "",
        "   if (MHD_IS_TEAR(mid) == 0_I4P) then",
        "      if (xi <= MHD_KNOTS(1_I4P, mid)) then",
        "         un   = MHD_YL_SHOCK(1_I4P, mid)",
        "         ut   = MHD_YL_SHOCK(2_I4P, mid)",
        "         bt   = MHD_YL_SHOCK(3_I4P, mid)",
        "         temp = MHD_YL_SHOCK(4_I4P, mid)",
        "      elseif (xi >= MHD_KNOTS(AMOS_ODE_MHD_N_PANELS + 1_I4P, mid)) then",
        "         un   = MHD_YR_SHOCK(1_I4P, mid)",
        "         ut   = MHD_YR_SHOCK(2_I4P, mid)",
        "         bt   = MHD_YR_SHOCK(3_I4P, mid)",
        "         temp = MHD_YR_SHOCK(4_I4P, mid)",
        "      else",
        "         un   = eval_mhd_slot(1_I4P, mid, xi)",
        "         ut   = eval_mhd_slot(2_I4P, mid, xi)",
        "         bt   = eval_mhd_slot(3_I4P, mid, xi)",
        "         temp = eval_mhd_slot(4_I4P, mid, xi)",
        "      endif",
        "      rho  = MHD_M0_FLUX(mid) / un",
        "      p    = rho * params%r_gas * temp",
        "      bn   = MHD_BN_SHOCK(mid)",
        "      bb   = 0.0_R_P",
        "   else",
        "      xi_eff = min(max(xi, MHD_KNOTS(1_I4P, mid)), MHD_KNOTS(AMOS_ODE_MHD_N_PANELS + 1_I4P, mid))",
        "      ch_xi  = cosh(xi_eff)",
        "      sech2  = 1.0_R_P / (ch_xi * ch_xi)",
        "      b0     = MHD_B0_SHEET(mid)",
        "      p0     = MHD_RHO_INF(mid) * params%r_gas * MHD_T_INF(mid) + 0.5_R_P * (b0 * b0) * sech2",
        "      rho0   = p0 / (params%r_gas * MHD_T_INF(mid))",
        "      rho_h  = eval_mhd_slot(1_I4P, mid, xi_eff)",
        "      un_h   = eval_mhd_slot(2_I4P, mid, xi_eff)",
        "      ut_h   = eval_mhd_slot(3_I4P, mid, xi_eff)",
        "      temp_h = eval_mhd_slot(4_I4P, mid, xi_eff)",
        "      bn_h   = eval_mhd_slot(5_I4P, mid, xi_eff)",
        "      bt_h   = eval_mhd_slot(6_I4P, mid, xi_eff)",
        "      efac   = params%amp * exp(MHD_GROWTH(mid) * t)",
        "      c_chi  = cos(MHD_KWAVE(mid) * chi)",
        "      s_chi  = sin(MHD_KWAVE(mid) * chi)",
        "      rho    = rho0 + efac * rho_h * c_chi",
        "      temp   = MHD_T_INF(mid) + efac * temp_h * c_chi",
        "      p      = rho * params%r_gas * temp",
        "      un     = efac * un_h * c_chi",
        "      ut     = efac * ut_h * s_chi",
        "      bn     = efac * bn_h * s_chi",
        "      bt     = b0 * tanh(xi_eff) + efac * bt_h * c_chi",
        "      bb     = MHD_BGUIDE(mid)",
        "   endif",
        "",
        "   u  = un * e_n(1) + ut * e_t(1)",
        "   v  = un * e_n(2) + ut * e_t(2)",
        "   w  = un * e_n(3) + ut * e_t(3)",
        "   bx = bn * e_n(1) + bt * e_t(1) + bb * e_b(1)",
        "   by = bn * e_n(2) + bt * e_t(2) + bb * e_b(2)",
        "   bz = bn * e_n(3) + bt * e_t(3) + bb * e_b(3)",
        "   endsubroutine amos_ode_mhd_primitive",
        "",
        "   pure subroutine amos_ode_mhd_state(x, y, z, t, params, q)",
        "   !< Evaluate 9-component conservative MHD state `q(1:9)` (`q(9) = 0`, `gamma = 5/3` by default).",
        "   real(R_P),           intent(in)  :: x, y, z, t          !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params              !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MHD_GLM)  !< Conservative state vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp, bx, by, bz",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_ode_mhd_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                               rho=rho, u=u, v=v, w=w, p=p, temp=temp, bx=bx, by=by, bz=bz)",
        "   q(AMOS_IQ_R)   = rho",
        "   q(AMOS_IQ_RU)  = rho * u",
        "   q(AMOS_IQ_RV)  = rho * v",
        "   q(AMOS_IQ_RW)  = rho * w",
        "   q(AMOS_IQ_RE)  = p / (GAMMA_MHD_DEFAULT - 1.0_R_P) + &",
        "                    0.5_R_P * rho * (u * u + v * v + w * w) + &",
        "                    0.5_R_P * (bx * bx + by * by + bz * bz)",
        "   q(AMOS_IQ_BX)  = bx",
        "   q(AMOS_IQ_BY)  = by",
        "   q(AMOS_IQ_BZ)  = bz",
        "   q(AMOS_IQ_PSI) = 0.0_R_P",
        "   endsubroutine amos_ode_mhd_state",
        "",
        "   pure subroutine amos_ode_mhd_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg)",
        "   !< Compute 64-point 4-pt Gauss-Legendre 3-D cell average of rotated Becker shock or tearing eigenmode.",
        "   real(R_P),           intent(in)  :: xc, yc, zc             !< Cell center coordinates.",
        "   real(R_P),           intent(in)  :: dx, dy, dz             !< Cell widths.",
        "   real(R_P),           intent(in)  :: t                      !< Evaluation time.",
        "   type(amos_params_t), intent(in)  :: params                 !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_MHD_GLM) !< Cell-averaged conservative state.",
        "   real(R_P)                        :: q_pt(AMOS_NV_MHD_GLM)",
        "   real(R_P)                        :: xq, yq, zq, wx, wy, wz, w3",
        "   integer(I4P)                     :: qx, qy, qz, m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   do m = 1_I4P, AMOS_NV_MHD_GLM",
        "      q_avg(m) = 0.0_R_P",
        "   enddo",
        "   do qz = 1_I4P, 4_I4P",
        "      zq = amos_gl4_point(xc=zc, dx=dz, q=qz)",
        "      wz = amos_gl4_weight(q=qz)",
        "      do qy = 1_I4P, 4_I4P",
        "         yq = amos_gl4_point(xc=yc, dx=dy, q=qy)",
        "         wy = amos_gl4_weight(q=qy)",
        "         do qx = 1_I4P, 4_I4P",
        "            xq = amos_gl4_point(xc=xc, dx=dx, q=qx)",
        "            wx = amos_gl4_weight(q=qx)",
        "            w3 = wx * wy * wz",
        "            call amos_ode_mhd_state(x=xq, y=yq, z=zq, t=t, params=params, q=q_pt)",
        "            do m = 1_I4P, AMOS_NV_MHD_GLM",
        "               q_avg(m) = q_avg(m) + w3 * q_pt(m)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_ode_mhd_cell_avg",
        "endmodule amos_ode_mhd",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_ode_mhd.F90")
    return source
