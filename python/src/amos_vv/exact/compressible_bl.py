"""Illingworth-Stewartson compressible laminar boundary-layer BVP solver and Clenshaw Fortran generator (Step 2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root

from amos_vv.codegen.fortran_emitter import audit_fortran_source, emit_real_literal

VISC_CONSTANT = 0
VISC_SUTHERLAND = 1
VISC_POWER = 2
WALL_ISOTHERMAL = 0
WALL_ADIABATIC = 1

GAMMA_BL = 1.4
S_SUTH_RATIO = 0.3686
POWER_OMEGA = 0.75
N_BL_PANELS = 12
N_BL_COEFF = 28


@dataclass(frozen=True)
class BlPreset:
    """Specification of one canonical compressible laminar boundary-layer similarity BVP."""

    mode_id: int
    name: str
    mach_inf: float
    visc_law: int
    wall_bc: int
    prandtl: float
    t_wall_ratio: float = 2.0
    eta_max: float = 13.5


BL_PRESET_CATALOG: tuple[BlPreset, ...] = (
    # 12 canonical Pr = 0.71 presets: M_inf in {0.5, 2.0, 4.0} x {Sutherland, Power} x {Adiabatic, Isothermal Tw=2}
    BlPreset(1, "m0p5_suth_adi", 0.5, VISC_SUTHERLAND, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(2, "m0p5_suth_iso", 0.5, VISC_SUTHERLAND, WALL_ISOTHERMAL, 0.71, 2.0),
    BlPreset(3, "m0p5_pow_adi", 0.5, VISC_POWER, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(4, "m0p5_pow_iso", 0.5, VISC_POWER, WALL_ISOTHERMAL, 0.71, 2.0),
    BlPreset(5, "m2p0_suth_adi", 2.0, VISC_SUTHERLAND, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(6, "m2p0_suth_iso", 2.0, VISC_SUTHERLAND, WALL_ISOTHERMAL, 0.71, 2.0),
    BlPreset(7, "m2p0_pow_adi", 2.0, VISC_POWER, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(8, "m2p0_pow_iso", 2.0, VISC_POWER, WALL_ISOTHERMAL, 0.71, 2.0),
    BlPreset(9, "m4p0_suth_adi", 4.0, VISC_SUTHERLAND, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(10, "m4p0_suth_iso", 4.0, VISC_SUTHERLAND, WALL_ISOTHERMAL, 0.71, 2.0),
    BlPreset(11, "m4p0_pow_adi", 4.0, VISC_POWER, WALL_ADIABATIC, 0.71, 1.0),
    BlPreset(12, "m4p0_pow_iso", 4.0, VISC_POWER, WALL_ISOTHERMAL, 0.71, 2.0),
    # Pr = 1.0 Crocco-Busemann exact enthalpy-integral verification presets (adiabatic & isothermal)
    BlPreset(13, "crocco_m2p0_suth_adi", 2.0, VISC_SUTHERLAND, WALL_ADIABATIC, 1.0, 1.0),
    BlPreset(14, "crocco_m4p0_pow_iso", 4.0, VISC_POWER, WALL_ISOTHERMAL, 1.0, 2.0),
    # Classical Chapman-Rubesin C = 1 constant-viscosity Blasius reference
    BlPreset(15, "blasius_m0p5_const_adi", 0.5, VISC_CONSTANT, WALL_ADIABATIC, 0.71, 1.0),
)


@dataclass(frozen=True)
class BlBvpSolution:
    """High-precision DOP853 solution and piecewise Chebyshev Clenshaw projection of a `BlPreset`."""

    preset: BlPreset
    fpp_wall: float
    g_wall: float
    gp_wall: float
    zeta_max: float
    knots: np.ndarray
    coeff_u: np.ndarray
    coeff_g: np.ndarray
    coeff_v: np.ndarray
    eta_sample: np.ndarray
    zeta_sample: np.ndarray
    f_sample: np.ndarray
    fp_sample: np.ndarray
    fpp_sample: np.ndarray
    g_sample: np.ndarray
    gp_sample: np.ndarray
    max_ode_residual: float
    max_clenshaw_error: float


def chapman_rubesin(g: np.ndarray | float, visc_law: int) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Return Chapman-Rubesin factor `C(g) = (rho * mu) / (rho_inf * mu_inf)` and `dC/dg`."""
    if visc_law == VISC_SUTHERLAND:
        c_val = np.sqrt(g) * (1.0 + S_SUTH_RATIO) / (g + S_SUTH_RATIO)
        dc_dg = c_val * (0.5 / g - 1.0 / (g + S_SUTH_RATIO))
        return c_val, dc_dg
    if visc_law == VISC_POWER:
        c_val = g ** (POWER_OMEGA - 1.0)
        dc_dg = (POWER_OMEGA - 1.0) * (g ** (POWER_OMEGA - 2.0))
        return c_val, dc_dg
    z = np.zeros_like(g) if isinstance(g, np.ndarray) else 0.0
    o = np.ones_like(g) if isinstance(g, np.ndarray) else 1.0
    return o, z


def _bl_rhs_eta(eta: float | np.ndarray, y: np.ndarray, preset: BlPreset) -> np.ndarray:
    """Evaluate 6-state ODE RHS `d/d(eta) [f, f', f'', g, g', Y]`."""
    _ = eta
    f_val, fp_val, fpp_val, g_val, gp_val, _y_val = y
    g_safe = np.maximum(g_val, 1.0e-8)
    c_val, dc_dg = chapman_rubesin(g_safe, preset.visc_law)
    ec = (GAMMA_BL - 1.0) * (preset.mach_inf**2)
    fppp = -(dc_dg * gp_val * fpp_val + f_val * fpp_val) / c_val
    gpp = (
        -(dc_dg * gp_val * gp_val + preset.prandtl * f_val * gp_val + preset.prandtl * c_val * ec * (fpp_val**2))
        / c_val
    )
    return np.array([fp_val, fpp_val, fppp, gp_val, gpp, g_safe], dtype=np.float64)


def _bl_rhs_zeta(_zeta: float, y: np.ndarray, preset: BlPreset) -> np.ndarray:
    """Evaluate 6-state ODE RHS `d/d(zeta) [f, f', f'', g, g', eta] = (1 / g) * d/d(eta)`."""
    f_val, fp_val, fpp_val, g_val, gp_val, _eta_val = y
    g_safe = max(float(g_val), 1.0e-8)
    c_val, dc_dg = chapman_rubesin(g_safe, preset.visc_law)
    c_f = float(c_val)
    dc_f = float(dc_dg)
    ec = (GAMMA_BL - 1.0) * (preset.mach_inf**2)
    fppp = -(dc_f * gp_val * fpp_val + f_val * fpp_val) / c_f
    gpp = -(dc_f * gp_val * gp_val + preset.prandtl * f_val * gp_val + preset.prandtl * c_f * ec * (fpp_val**2)) / c_f
    inv_g = 1.0 / g_safe
    return np.array(
        [fp_val * inv_g, fpp_val * inv_g, fppp * inv_g, gp_val * inv_g, gpp * inv_g, inv_g], dtype=np.float64
    )


def _chebyshev_dct1_coeffs(f_lobatto_asc: np.ndarray) -> np.ndarray:
    """Compute Chebyshev coefficients `c_0..c_M` from values at ascending `s_j = -cos(pi * j / M)` (`j = 0..M`).

    Uses exact quadrant reduction matching `src/tests/amos_test_clenshaw.F90` so high modes suffer zero phase drift.
    """
    m_deg = f_lobatto_asc.size - 1
    # Standard DCT-I uses descending `x_l = cos(pi * l / M) = -s_{M - l}`
    f_desc = f_lobatto_asc[::-1]
    coeffs = np.zeros(m_deg + 1, dtype=np.float64)
    j_idx = np.arange(m_deg + 1, dtype=np.int64)
    weights = np.ones(m_deg + 1, dtype=np.float64)
    weights[0] = 0.5
    weights[-1] = 0.5
    two_m = 2 * m_deg
    for k in range(m_deg + 1):
        rem = (k * j_idx) % two_m
        rem = np.where(rem > m_deg, two_m - rem, rem)
        cos_vec = np.where(
            rem <= (m_deg // 2),
            np.cos(np.pi * rem.astype(np.float64) / float(m_deg)),
            -np.cos(np.pi * (m_deg - rem).astype(np.float64) / float(m_deg)),
        )
        if m_deg % 2 == 0:
            cos_vec = np.where(rem == (m_deg // 2), 0.0, cos_vec)
        s_val = float(np.dot(weights * f_desc, cos_vec))
        scale = (1.0 / float(m_deg)) if (k == 0 or k == m_deg) else (2.0 / float(m_deg))
        coeffs[k] = scale * s_val
    return coeffs


def eval_piecewise_clenshaw_python(x: np.ndarray | float, knots: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """Evaluate a multi-panel Chebyshev Clenshaw table `(n_coeff, n_panels)` in Python FP64."""
    arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    x_eff = np.clip(arr, float(knots[0]), float(knots[-1]))
    n_coeff, n_panels = coeff.shape
    p_idx = np.searchsorted(knots[1:-1], x_eff, side="right")
    p_idx = np.clip(p_idx, 0, n_panels - 1)
    a = knots[p_idx]
    b = knots[p_idx + 1]
    s = ((x_eff - a) - (b - x_eff)) / (b - a)

    b1 = np.zeros_like(s)
    b2 = np.zeros_like(s)
    two_s = 2.0 * s
    for k in range(n_coeff - 1, 0, -1):
        bk = two_s * b1 - b2 + coeff[k, p_idx]
        b2 = b1
        b1 = bk
    return s * b1 - b2 + coeff[0, p_idx]


def _chebyshev_lobatto_diff_matrix(a: float, b: float, n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    """Build physical Chebyshev-Lobatto nodes on `[a, b]` (ascending) and spectral differentiation matrix `D`."""
    m_deg = n_pts - 1
    j = np.arange(n_pts, dtype=np.float64)
    s_desc = np.cos(np.pi * j / float(m_deg))
    c_w = np.ones(n_pts, dtype=np.float64)
    c_w[0] = 2.0
    c_w[-1] = 2.0
    c_w = c_w * ((-1.0) ** j)
    diff_x = s_desc[:, None] - s_desc[None, :]
    d_mat = (c_w[:, None] / c_w[None, :]) / (diff_x + np.eye(n_pts))
    d_mat -= np.diag(np.sum(d_mat, axis=1))
    d_asc = d_mat[::-1, ::-1] * (2.0 / (b - a))
    nodes = 0.5 * (a + b) + 0.5 * (b - a) * s_desc[::-1]
    return nodes, d_asc


@lru_cache(maxsize=32)
def solve_compressible_bl_bvp(preset: BlPreset) -> BlBvpSolution:
    """Solve `preset` to `~1e-15` via `solve_bvp` warm-start + `DOP853` Newton shooting and project onto Clenshaw."""
    eta_init = np.linspace(0.0, preset.eta_max, 180, dtype=np.float64)
    rec_factor = np.sqrt(preset.prandtl)
    g0_guess = (
        1.0 + 0.5 * rec_factor * (GAMMA_BL - 1.0) * (preset.mach_inf**2)
        if preset.wall_bc == WALL_ADIABATIC
        else preset.t_wall_ratio
    )
    fp_guess = np.tanh(0.5 * eta_init)
    f_guess = 2.0 * np.log(np.cosh(0.5 * eta_init))
    fpp_guess = 0.5 / (np.cosh(0.5 * eta_init) ** 2)
    g_guess = 1.0 + (g0_guess - 1.0) * np.exp(-0.35 * (eta_init**2))
    gp_guess = -0.7 * eta_init * (g0_guess - 1.0) * np.exp(-0.35 * (eta_init**2))
    y_init = np.vstack([f_guess, fp_guess, fpp_guess, g_guess, gp_guess, eta_init])

    def _bc_fn(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        wall_t = ya[4] if preset.wall_bc == WALL_ADIABATIC else (ya[3] - preset.t_wall_ratio)
        return np.array([ya[0], ya[1], wall_t, ya[5], yb[1] - 1.0, yb[3] - 1.0], dtype=np.float64)

    bvp_warm = solve_bvp(lambda e, y: _bl_rhs_eta(e, y, preset), _bc_fn, eta_init, y_init, tol=1.0e-9, max_nodes=4000)
    assert bvp_warm.success, f"Warm-start solve_bvp failed for {preset.name}: {bvp_warm.message}"

    if preset.wall_bc == WALL_ADIABATIC:
        s0 = np.array([float(bvp_warm.y[2, 0]), float(bvp_warm.y[3, 0])], dtype=np.float64)
    else:
        s0 = np.array([float(bvp_warm.y[2, 0]), float(bvp_warm.y[4, 0])], dtype=np.float64)

    def _make_y0(shoot_vars: np.ndarray) -> np.ndarray:
        if preset.wall_bc == WALL_ADIABATIC:
            return np.array([0.0, 0.0, shoot_vars[0], shoot_vars[1], 0.0, 0.0], dtype=np.float64)
        return np.array([0.0, 0.0, shoot_vars[0], preset.t_wall_ratio, shoot_vars[1], 0.0], dtype=np.float64)

    def _shoot_residual(shoot_vars: np.ndarray) -> np.ndarray:
        ivp = solve_ivp(
            lambda e, y: _bl_rhs_eta(e, y, preset),
            (0.0, preset.eta_max),
            _make_y0(shoot_vars),
            method="DOP853",
            rtol=2.5e-14,
            atol=1.0e-15,
            max_step=0.05,
        )
        yf = ivp.y[:, -1]
        return np.array([yf[1] - 1.0, yf[3] - 1.0], dtype=np.float64)

    sol_root = root(_shoot_residual, s0, method="hybr", tol=1.0e-15)
    y0_exact = _make_y0(sol_root.x)
    fpp_wall = float(y0_exact[2])
    g_wall = float(y0_exact[3])
    gp_wall = float(y0_exact[4])

    # Integrate once in eta to obtain exact zeta_max = Y(eta_max) and verify independent Chebyshev ODE residual
    eta_panels = np.linspace(0.0, preset.eta_max, 14, dtype=np.float64)
    eta_lob_all: list[np.ndarray] = []
    d_mats: list[np.ndarray] = []
    for p_idx in range(eta_panels.size - 1):
        nodes_p, d_p = _chebyshev_lobatto_diff_matrix(float(eta_panels[p_idx]), float(eta_panels[p_idx + 1]), 25)
        eta_lob_all.append(nodes_p)
        d_mats.append(d_p)
    eta_unique = np.unique(np.concatenate(eta_lob_all))

    ivp_eta = solve_ivp(
        lambda e, y: _bl_rhs_eta(e, y, preset),
        (0.0, preset.eta_max),
        y0_exact,
        method="DOP853",
        t_eval=eta_unique,
        rtol=2.5e-14,
        atol=1.0e-15,
        max_step=0.05,
    )
    assert ivp_eta.success
    zeta_max = float(ivp_eta.y[5, -1])

    # Independent spectral differentiation ODE residual check on interior collocation nodes of each panel
    max_ode_res = max(abs(float(ivp_eta.y[1, -1]) - 1.0), abs(float(ivp_eta.y[3, -1]) - 1.0))
    ec = (GAMMA_BL - 1.0) * (preset.mach_inf**2)
    g_scale = max(float(np.max(np.abs(ivp_eta.y[3, :]))), 1.0)
    for nodes_p, d_p in zip(eta_lob_all, d_mats, strict=True):
        idx_map = np.array([int(np.argmin(np.abs(eta_unique - val))) for val in nodes_p], dtype=np.int64)
        f_p = ivp_eta.y[0, idx_map]
        fp_p = ivp_eta.y[1, idx_map]
        fpp_p = ivp_eta.y[2, idx_map]
        g_p = ivp_eta.y[3, idx_map]
        gp_p = ivp_eta.y[4, idx_map]
        f_scale = max(float(np.max(np.abs(f_p))), 1.0)
        mom_scale = max(float(np.max(np.abs(f_p * fpp_p))), 1.0)
        ene_scale = max(g_scale, float(np.max(np.abs(f_p * gp_p))) + ec)
        c_p, _ = chapman_rubesin(g_p, preset.visc_law)
        r_f = (((d_p @ f_p) - fp_p) / f_scale)[3:-3]
        r_fp = ((d_p @ fp_p) - fpp_p)[3:-3]
        r_g = (((d_p @ g_p) - gp_p) / g_scale)[3:-3]
        r_mom = (((d_p @ (c_p * fpp_p)) + f_p * fpp_p) / mom_scale)[3:-3]
        r_ene = (((d_p @ ((c_p / preset.prandtl) * gp_p)) + f_p * gp_p + c_p * ec * (fpp_p**2)) / ene_scale)[3:-3]
        max_ode_res = max(
            max_ode_res,
            float(np.max(np.abs(r_f))),
            float(np.max(np.abs(r_fp))),
            float(np.max(np.abs(r_g))),
            float(np.max(np.abs(r_mom))),
            float(np.max(np.abs(r_ene))),
        )

    # Build stretched physical-zeta knots on [0, zeta_max] (finer near wall zeta = 0)
    u_grid = np.linspace(0.0, 1.0, N_BL_PANELS + 1, dtype=np.float64)
    knots = zeta_max * (0.35 * u_grid + 0.65 * (u_grid**2.5))
    knots[0] = 0.0
    knots[-1] = zeta_max

    m_deg = N_BL_COEFF - 1
    s_lob = -np.cos(np.pi * np.arange(N_BL_COEFF, dtype=np.float64) / float(m_deg))
    panel_zeta_nodes: list[np.ndarray] = []
    for p_idx in range(N_BL_PANELS):
        a_k, b_k = float(knots[p_idx]), float(knots[p_idx + 1])
        z_nodes = 0.5 * (a_k + b_k) + 0.5 * (b_k - a_k) * s_lob
        z_nodes[0] = a_k
        z_nodes[-1] = b_k
        panel_zeta_nodes.append(z_nodes)

    zeta_test = np.linspace(0.0, zeta_max, 600, dtype=np.float64)
    zeta_eval_all = np.unique(np.concatenate([*panel_zeta_nodes, zeta_test]))
    y0_zeta = np.array([0.0, 0.0, fpp_wall, g_wall, gp_wall, 0.0], dtype=np.float64)
    ivp_zeta = solve_ivp(
        lambda z_v, y: _bl_rhs_zeta(z_v, y, preset),
        (0.0, zeta_max),
        y0_zeta,
        method="DOP853",
        t_eval=zeta_eval_all,
        rtol=2.5e-14,
        atol=1.0e-15,
        max_step=0.05,
    )
    assert ivp_zeta.success

    coeff_u = np.zeros((N_BL_COEFF, N_BL_PANELS), dtype=np.float64)
    coeff_g = np.zeros((N_BL_COEFF, N_BL_PANELS), dtype=np.float64)
    coeff_v = np.zeros((N_BL_COEFF, N_BL_PANELS), dtype=np.float64)
    for p_idx, z_nodes in enumerate(panel_zeta_nodes):
        idx_m = np.searchsorted(zeta_eval_all, z_nodes)
        f_v = ivp_zeta.y[0, idx_m]
        fp_v = ivp_zeta.y[1, idx_m]
        g_v = ivp_zeta.y[3, idx_m]
        v_v = z_nodes * fp_v - g_v * f_v
        coeff_u[:, p_idx] = _chebyshev_dct1_coeffs(fp_v)
        coeff_g[:, p_idx] = _chebyshev_dct1_coeffs(g_v)
        coeff_v[:, p_idx] = _chebyshev_dct1_coeffs(v_v)

    idx_t = np.searchsorted(zeta_eval_all, zeta_test)
    u_true = ivp_zeta.y[1, idx_t]
    g_true = ivp_zeta.y[3, idx_t]
    v_true = zeta_test * u_true - g_true * ivp_zeta.y[0, idx_t]
    u_clen = eval_piecewise_clenshaw_python(zeta_test, knots, coeff_u)
    g_clen = eval_piecewise_clenshaw_python(zeta_test, knots, coeff_g)
    v_clen = eval_piecewise_clenshaw_python(zeta_test, knots, coeff_v)
    max_clen_err = float(
        max(
            np.max(np.abs(u_clen - u_true)),
            np.max(np.abs(g_clen - g_true)),
            np.max(np.abs(v_clen - v_true)),
        )
    )

    return BlBvpSolution(
        preset=preset,
        fpp_wall=fpp_wall,
        g_wall=g_wall,
        gp_wall=gp_wall,
        zeta_max=zeta_max,
        knots=knots,
        coeff_u=coeff_u,
        coeff_g=coeff_g,
        coeff_v=coeff_v,
        eta_sample=eta_unique,
        zeta_sample=ivp_eta.y[5, :],
        f_sample=ivp_eta.y[0, :],
        fp_sample=ivp_eta.y[1, :],
        fpp_sample=ivp_eta.y[2, :],
        g_sample=ivp_eta.y[3, :],
        gp_sample=ivp_eta.y[4, :],
        max_ode_residual=max_ode_res,
        max_clenshaw_error=max_clen_err,
    )


def bl_frame_vectors(alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal 3-D plate basis `(e_s, e_n, e_b)` for rotation `(alpha, beta)`."""
    ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
    cb, sb = float(np.cos(beta)), float(np.sin(beta))
    e_s = np.array([ca * cb, sa, ca * sb], dtype=np.float64)
    e_n = np.array([-sa * cb, ca, -sa * sb], dtype=np.float64)
    e_b = np.array([-sb, 0.0, cb], dtype=np.float64)
    return e_s, e_n, e_b


def eval_tilted_bl_python(
    x: float,
    y: float,
    z: float,
    sol: BlBvpSolution,
    cx: float = 0.0,
    cy: float = 0.0,
    cz: float = 0.0,
    alpha: float = 0.0,
    beta: float = 0.0,
    lx: float = 1.0,
    re_inf: float = 1.0e4,
    r_gas: float = 1.0,
    t_ref: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Python DOP853 tilted 3-D boundary-layer primitive `(rho,u,v,w,p,T)` and conservative `q(1:5)`."""
    e_s, e_n, _ = bl_frame_vectors(alpha, beta)
    dvec = np.array([x - cx, y - cy, z - cz], dtype=np.float64)
    x_s = max(lx + float(np.dot(e_s, dvec)), 1.0e-6 * lx)
    y_n = max(float(np.dot(e_n, dvec)), 0.0)
    xs_ratio = x_s / lx
    re_x = re_inf * xs_ratio
    zeta = (y_n / lx) * float(np.sqrt(re_inf / (2.0 * xs_ratio)))

    # Integrate DOP853 directly to `min(zeta, zeta_max)` for independent non-Clenshaw truth!
    zeta_clamped = min(zeta, sol.zeta_max)
    if zeta_clamped <= 0.0:
        u_nd = 0.0
        g_nd = sol.g_wall
        v_nd = 0.0
    else:
        y0_z = np.array([0.0, 0.0, sol.fpp_wall, sol.g_wall, sol.gp_wall, 0.0], dtype=np.float64)
        ivp = solve_ivp(
            lambda z_v, y_v: _bl_rhs_zeta(z_v, y_v, sol.preset),
            (0.0, zeta_clamped),
            y0_z,
            method="DOP853",
            rtol=2.5e-14,
            atol=1.0e-15,
            max_step=0.05,
        )
        yf = ivp.y[:, -1]
        u_nd = float(yf[1])
        g_nd = float(yf[3])
        v_nd = zeta_clamped * u_nd - g_nd * float(yf[0])
        if zeta > sol.zeta_max:
            u_nd = 1.0
            g_nd = 1.0

    p_inf = r_gas * t_ref
    a_inf = float(np.sqrt(GAMMA_BL * r_gas * t_ref))
    u_inf = sol.preset.mach_inf * a_inf
    temp = t_ref * g_nd
    rho = 1.0 / g_nd
    p_val = p_inf
    u_s = u_inf * u_nd
    v_n = (u_inf / float(np.sqrt(2.0 * re_x))) * v_nd
    vel = u_s * e_s + v_n * e_n
    prim = np.array([rho, vel[0], vel[1], vel[2], p_val, temp], dtype=np.float64)
    ke = 0.5 * rho * float(np.dot(vel, vel))
    q_vec = np.array([rho, rho * vel[0], rho * vel[1], rho * vel[2], p_val / (GAMMA_BL - 1.0) + ke], dtype=np.float64)
    return prim, q_vec


def _format_f90_array_1d(values: np.ndarray, indent: int = 6, max_col: int = 116) -> list[str]:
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


def render_ode_bl_module() -> str:
    """Solve all 15 `BL_PRESET_CATALOG` modes and emit `src/lib/amos_ode_bl.F90`."""
    solutions = [solve_compressible_bl_bvp(pr) for pr in BL_PRESET_CATALOG]
    n_modes = len(solutions)

    knots_flat = np.column_stack([s.knots for s in solutions]).ravel(order="F")
    machs = np.array([s.preset.mach_inf for s in solutions], dtype=np.float64)
    prs = np.array([s.preset.prandtl for s in solutions], dtype=np.float64)
    fpp_w = np.array([s.fpp_wall for s in solutions], dtype=np.float64)
    g_w = np.array([s.g_wall for s in solutions], dtype=np.float64)
    gp_w = np.array([s.gp_wall for s in solutions], dtype=np.float64)
    vlaws_toks = [f"{s.preset.visc_law}_I4P" for s in solutions]
    wbcs_toks = [f"{s.preset.wall_bc}_I4P" for s in solutions]
    vlaws_l1 = ", ".join(vlaws_toks[:8])
    vlaws_l2 = ", ".join(vlaws_toks[8:])
    wbcs_l1 = ", ".join(wbcs_toks[:8])
    wbcs_l2 = ", ".join(wbcs_toks[8:])

    mode_consts = [
        f"integer(I4P), parameter :: AMOS_BL_{s.preset.name.upper()} = {s.preset.mode_id}_I4P" for s in solutions
    ]
    mode_exports = [f"public :: AMOS_BL_{s.preset.name.upper()}" for s in solutions]

    def _reshape_decl(name: str, shape_str: str, flat: np.ndarray) -> list[str]:
        body = _format_f90_array_1d(flat, indent=6, max_col=114)
        out = [f"real(R_P), parameter :: {name}({shape_str}) = reshape( &"]
        for ln in body[:-1]:
            out.append(ln)
        out.append(f"{body[-1]}, &")
        out.append(f"      [ {shape_str} ])")
        return out

    shape_knots = f"{N_BL_PANELS + 1}_I4P, {n_modes}_I4P"
    shape_m2d = f"{N_BL_COEFF}_I4P, {N_BL_PANELS}_I4P"
    shape_coeff = f"{N_BL_COEFF}_I4P, {N_BL_PANELS}_I4P, {n_modes}_I4P"

    # Emit one 2-D parameter per mode (<= 112 continuation lines each, well below ISO F2018 255-continuation limit)
    per_mode_decls: list[str] = []
    for tag, attr in (("CU", "coeff_u"), ("CG", "coeff_g"), ("CV", "coeff_v")):
        sub_names: list[str] = []
        for s in solutions:
            sname = f"BL_{tag}_M{s.preset.mode_id:02d}"
            sub_names.append(sname)
            per_mode_decls.extend(_reshape_decl(sname, shape_m2d, getattr(s, attr).ravel(order="F")))
        c_l1 = ", ".join(sub_names[:5])
        c_l2 = ", ".join(sub_names[5:10])
        c_l3 = ", ".join(sub_names[10:])
        full_name = {"CU": "BL_COEFF_U", "CG": "BL_COEFF_G", "CV": "BL_COEFF_V"}[tag]
        per_mode_decls.extend(
            [
                f"real(R_P), parameter :: {full_name}({shape_coeff}) = reshape( &",
                f"   [ {c_l1}, &",
                f"     {c_l2}, &",
                f"     {c_l3} ], [ {shape_coeff} ])",
            ]
        )

    def _vec_decl(name: str, vec: np.ndarray) -> list[str]:
        body = _format_f90_array_1d(vec, indent=6, max_col=114)
        out = [f"real(R_P), parameter :: {name}({n_modes}_I4P) = &"]
        out.extend(body)
        return out

    lines: list[str] = [
        "!< AMOS, Clenshaw-embedded 3-D-tilted compressible Blasius and Crocco-Busemann BVPs (plan #1, step 2.2).",
        "!<",
        "!< AUTO-GENERATED by `scripts/gen_amos.py` (`amos_vv.exact.compressible_bl`).",
        "!< Do not edit by hand; run `python/.venv/bin/python scripts/gen_amos.py` and verify with `--check`.",
        "module amos_ode_bl",
        "!< Piecewise Chebyshev Clenshaw tables (`10` stretched panels x `26` coefficients) for 15 canonical",
        "!< compressible similarity laminar boundary-layer BVPs (`M_inf in {0.5, 2.0, 4.0}`, Sutherland/power/constant",
        "!< viscosity, adiabatic/isothermal walls, plus `Pr = 1` Crocco-Busemann modes) with 3-D frame rotation.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &",
        "                                 amos_params_t",
        "use amos_clenshaw,        only : amos_gl4_point, amos_gl4_weight",
        "implicit none",
        "private",
        "",
        "public :: AMOS_BL_N_MODES, AMOS_BL_N_PANELS, AMOS_BL_N_COEFF",
        *mode_exports,
        "public :: amos_ode_bl_find_mode",
        "public :: amos_ode_bl_frame",
        "public :: amos_ode_bl_wall_metadata",
        "public :: amos_ode_bl_similarity",
        "public :: amos_ode_bl_primitive",
        "public :: amos_ode_bl_state",
        "public :: amos_ode_bl_cell_avg",
        "",
        f"integer(I4P), parameter :: AMOS_BL_N_MODES  = {n_modes}_I4P",
        f"integer(I4P), parameter :: AMOS_BL_N_PANELS = {N_BL_PANELS}_I4P",
        f"integer(I4P), parameter :: AMOS_BL_N_COEFF  = {N_BL_COEFF}_I4P",
        *mode_consts,
        "",
        f"integer(I4P), parameter :: BL_VISC_LAW({n_modes}_I4P) = [ {vlaws_l1}, &",
        f"   {vlaws_l2} ]",
        f"integer(I4P), parameter :: BL_WALL_BC({n_modes}_I4P)  = [ {wbcs_l1}, &",
        f"   {wbcs_l2} ]",
        *_vec_decl("BL_MACH", machs),
        *_vec_decl("BL_PRANDTL", prs),
        *_vec_decl("BL_FPP_WALL", fpp_w),
        *_vec_decl("BL_G_WALL", g_w),
        *_vec_decl("BL_GP_WALL", gp_w),
        *_reshape_decl("BL_KNOTS", shape_knots, knots_flat),
        *per_mode_decls,
        "!$acc declare copyin(BL_VISC_LAW, BL_WALL_BC, BL_MACH, BL_PRANDTL, BL_FPP_WALL, BL_G_WALL, BL_GP_WALL)",
        "!$acc declare copyin(BL_KNOTS, BL_COEFF_U, BL_COEFF_G, BL_COEFF_V)",
        "!$omp declare target(BL_VISC_LAW, BL_WALL_BC, BL_MACH, BL_PRANDTL, BL_FPP_WALL, BL_G_WALL, BL_GP_WALL)",
        "!$omp declare target(BL_KNOTS, BL_COEFF_U, BL_COEFF_G, BL_COEFF_V)",
        "",
        "contains",
        "   pure function amos_ode_bl_find_mode(mach_inf, visc_law, wall_bc, prandtl) result(mode_id)",
        "   !< Match `(mach_inf, visc_law, wall_bc, prandtl)` against the 15 tabulated presets (`0` if unmatched).",
        "   real(R_P),    intent(in) :: mach_inf !< Freestream Mach number.",
        "   integer(I4P), intent(in) :: visc_law !< Viscosity law selector.",
        "   integer(I4P), intent(in) :: wall_bc  !< Wall thermal BC selector.",
        "   real(R_P),    intent(in) :: prandtl  !< Molecular Prandtl number.",
        "   integer(I4P)             :: mode_id  !< Matched preset index in 1..15 or 0.",
        "   integer(I4P)             :: m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   mode_id = 0_I4P",
        "   do m = 1_I4P, AMOS_BL_N_MODES",
        "      if (BL_VISC_LAW(m) == visc_law .and. BL_WALL_BC(m) == wall_bc) then",
        "         if (abs(BL_MACH(m) - mach_inf) <= 1.0e-3_R_P .and. abs(BL_PRANDTL(m) - prandtl) <= 1.0e-3_R_P) then",
        "            mode_id = m",
        "            return",
        "         endif",
        "      endif",
        "   enddo",
        "   endfunction amos_ode_bl_find_mode",
        "",
        "   pure function resolve_bl_mode(params) result(mode_id)",
        "   !< Resolve active boundary-layer preset: explicit `mode_id` when `> 1`, else parameter match.",
        "   type(amos_params_t), intent(in) :: params  !< POD parameter struct.",
        "   integer(I4P)                    :: mode_id !< Active preset in 1..AMOS_BL_N_MODES.",
        "   integer(I4P)                    :: matched",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   if (params%mode_id > 1_I4P .and. params%mode_id <= AMOS_BL_N_MODES) then",
        "      mode_id = params%mode_id",
        "      return",
        "   endif",
        "   matched = amos_ode_bl_find_mode(params%mach_inf, params%visc_law, params%wall_bc, params%prandtl)",
        "   if (matched >= 1_I4P) then",
        "      mode_id = matched",
        "   else",
        "      mode_id = 1_I4P",
        "   endif",
        "   endfunction resolve_bl_mode",
        "",
        "   pure subroutine amos_ode_bl_frame(alpha, beta, e_s, e_n, e_b)",
        "   !< Return right-handed orthonormal 3-D plate basis `(e_s, e_n, e_b)` for rotation `R_y(-beta) R_z(alpha)`.",
        "   real(R_P), intent(in)  :: alpha, beta !< Rotation angles [rad].",
        "   real(R_P), intent(out) :: e_s(3)      !< Streamwise unit vector.",
        "   real(R_P), intent(out) :: e_n(3)      !< Wall-normal unit vector.",
        "   real(R_P), intent(out) :: e_b(3)      !< Spanwise unit vector.",
        "   real(R_P)              :: ca, sa, cb, sb",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   ca     = cos(alpha)",
        "   sa     = sin(alpha)",
        "   cb     = cos(beta)",
        "   sb     = sin(beta)",
        "   e_s(1) = ca * cb",
        "   e_s(2) = sa",
        "   e_s(3) = ca * sb",
        "   e_n(1) = -sa * cb",
        "   e_n(2) = ca",
        "   e_n(3) = -sa * sb",
        "   e_b(1) = -sb",
        "   e_b(2) = 0.0_R_P",
        "   e_b(3) = cb",
        "   endsubroutine amos_ode_bl_frame",
        "",
        "   pure subroutine amos_ode_bl_wall_metadata(mode_id, mach_inf, prandtl, fpp_wall, g_wall, gp_wall)",
        "   !< Query exact shooting wall derivatives and recovery/wall temperature ratio of preset `mode_id`.",
        "   integer(I4P), intent(in)  :: mode_id                    !< Preset index in 1..15.",
        "   real(R_P),    intent(out) :: mach_inf, prandtl          !< Preset Mach and Prandtl numbers.",
        "   real(R_P),    intent(out) :: fpp_wall, g_wall, gp_wall  !< Exact f''(0), g(0), g'(0).",
        "   integer(I4P)              :: m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   m        = min(max(mode_id, 1_I4P), AMOS_BL_N_MODES)",
        "   mach_inf = BL_MACH(m)",
        "   prandtl  = BL_PRANDTL(m)",
        "   fpp_wall = BL_FPP_WALL(m)",
        "   g_wall   = BL_G_WALL(m)",
        "   gp_wall  = BL_GP_WALL(m)",
        "   endsubroutine amos_ode_bl_wall_metadata",
        "",
        "   pure function eval_bl_table(zeta, mode_id, coeff_tbl) result(val)",
        "   !< Scalar-indexed Clenshaw table evaluator (avoids array-section descriptors inside OpenACC device loops).",
        "   real(R_P),    intent(in) :: zeta",
        "   integer(I4P), intent(in) :: mode_id",
        "   real(R_P),    intent(in) :: coeff_tbl(AMOS_BL_N_COEFF, AMOS_BL_N_PANELS, AMOS_BL_N_MODES)",
        "   real(R_P)                :: val",
        "   real(R_P)                :: x_eff, a, b, s, two_s, b1, b2, bk",
        "   integer(I4P)             :: lo, hi, mid, p, k",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   x_eff = min(max(zeta, BL_KNOTS(1, mode_id)), BL_KNOTS(AMOS_BL_N_PANELS + 1_I4P, mode_id))",
        "   if (x_eff <= BL_KNOTS(2, mode_id)) then",
        "      p = 1_I4P",
        "   elseif (x_eff >= BL_KNOTS(AMOS_BL_N_PANELS, mode_id)) then",
        "      p = AMOS_BL_N_PANELS",
        "   else",
        "      lo = 1_I4P",
        "      hi = AMOS_BL_N_PANELS",
        "      do while (lo < hi)",
        "         mid = (lo + hi + 1_I4P) / 2_I4P",
        "         if (x_eff >= BL_KNOTS(mid, mode_id)) then",
        "            lo = mid",
        "         else",
        "            hi = mid - 1_I4P",
        "         endif",
        "      enddo",
        "      p = lo",
        "   endif",
        "   a     = BL_KNOTS(p, mode_id)",
        "   b     = BL_KNOTS(p + 1_I4P, mode_id)",
        "   s     = ((x_eff - a) - (b - x_eff)) / (b - a)",
        "   two_s = 2.0_R_P * s",
        "   b1    = 0.0_R_P",
        "   b2    = 0.0_R_P",
        "   do k = AMOS_BL_N_COEFF, 2_I4P, -1_I4P",
        "      bk = two_s * b1 - b2 + coeff_tbl(k, p, mode_id)",
        "      b2 = b1",
        "      b1 = bk",
        "   enddo",
        "   val = s * b1 - b2 + coeff_tbl(1_I4P, p, mode_id)",
        "   endfunction eval_bl_table",
        "",
        "   pure subroutine amos_ode_bl_similarity(mode_id, zeta, u_nd, g_nd, v_nd)",
        "   !< Evaluate dimensionless Clenshaw similarity profiles `(u_s/U_inf, T/T_inf, sqrt(2 Re_x) v_n/U_inf)`.",
        "   integer(I4P), intent(in)  :: mode_id            !< Preset index in 1..15.",
        "   real(R_P),    intent(in)  :: zeta               !< Scaled physical wall-normal coordinate >= 0.",
        "   real(R_P),    intent(out) :: u_nd, g_nd, v_nd   !< Dimensionless velocity, temp, and normal factor.",
        "   integer(I4P)              :: m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   m    = min(max(mode_id, 1_I4P), AMOS_BL_N_MODES)",
        "   u_nd = eval_bl_table(zeta=zeta, mode_id=m, coeff_tbl=BL_COEFF_U)",
        "   g_nd = eval_bl_table(zeta=zeta, mode_id=m, coeff_tbl=BL_COEFF_G)",
        "   v_nd = eval_bl_table(zeta=zeta, mode_id=m, coeff_tbl=BL_COEFF_V)",
        "   endsubroutine amos_ode_bl_similarity",
        "",
        "   pure subroutine amos_ode_bl_primitive(x, y, z, params, rho, u, v, w, p, temp)",
        "   !< Evaluate 3-D-tilted compressible boundary-layer primitive state `(rho, u, v, w, p, T)` at `(x, y, z)`.",
        "   real(R_P),           intent(in)  :: x, y, z      !< Cartesian evaluation coordinates.",
        "   type(amos_params_t), intent(in)  :: params       !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w !< Density and 3-D Cartesian velocity components.",
        "   real(R_P),           intent(out) :: p, temp      !< Pressure and temperature.",
        "   real(R_P)                        :: e_s(3), e_n(3), e_b(3), dx, dy, dz",
        "   real(R_P)                        :: x_s, y_n, xs_ratio, re_x, zeta, u_nd, g_nd, v_nd",
        "   real(R_P)                        :: a_inf, u_inf, u_s, v_n",
        "   integer(I4P)                     :: m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   m = resolve_bl_mode(params)",
        "   call amos_ode_bl_frame(alpha=params%alpha_rot, beta=params%beta_rot, e_s=e_s, e_n=e_n, e_b=e_b)",
        "   dx       = x - params%cx",
        "   dy       = y - params%cy",
        "   dz       = z - params%cz",
        "   x_s      = max(params%lx + (e_s(1) * dx + e_s(2) * dy + e_s(3) * dz), 1.0e-6_R_P * params%lx)",
        "   y_n      = max(e_n(1) * dx + e_n(2) * dy + e_n(3) * dz, 0.0_R_P)",
        "   xs_ratio = x_s / params%lx",
        "   re_x     = params%re_inf * xs_ratio",
        "   zeta     = (y_n / params%lx) * sqrt(params%re_inf / (2.0_R_P * xs_ratio))",
        "   call amos_ode_bl_similarity(mode_id=m, zeta=zeta, u_nd=u_nd, g_nd=g_nd, v_nd=v_nd)",
        "",
        "   p     = params%r_gas * params%t_ref",
        "   a_inf = sqrt(1.4_R_P * params%r_gas * params%t_ref)",
        "   u_inf = BL_MACH(m) * a_inf",
        "   temp  = params%t_ref * g_nd",
        "   rho   = 1.0_R_P / g_nd",
        "   u_s   = u_inf * u_nd",
        "   v_n   = (u_inf / sqrt(2.0_R_P * re_x)) * v_nd",
        "   u     = u_s * e_s(1) + v_n * e_n(1)",
        "   v     = u_s * e_s(2) + v_n * e_n(2)",
        "   w     = u_s * e_s(3) + v_n * e_n(3)",
        "   endsubroutine amos_ode_bl_primitive",
        "",
        "   pure subroutine amos_ode_bl_state(x, y, z, params, q)",
        "   !< Evaluate 3-D-tilted compressible boundary-layer conservative state `q(1:5)` at `(x, y, z)`.",
        "   real(R_P),           intent(in)  :: x, y, z       !< Cartesian evaluation coordinates.",
        "   type(amos_params_t), intent(in)  :: params        !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q(AMOS_NV_NS) !< Conservative state vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_ode_bl_primitive(x=x, y=y, z=z, params=params, rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "   q(AMOS_IQ_R)  = rho",
        "   q(AMOS_IQ_RU) = rho * u",
        "   q(AMOS_IQ_RV) = rho * v",
        "   q(AMOS_IQ_RW) = rho * w",
        "   q(AMOS_IQ_RE) = p / 0.4_R_P + 0.5_R_P * rho * (u * u + v * v + w * w)",
        "   endsubroutine amos_ode_bl_state",
        "",
        "   pure subroutine amos_ode_bl_cell_avg(xc, yc, zc, dx, dy, dz, params, q_avg)",
        "   !< Compute 64-node 4-pt Gauss-Legendre 3-D cell average of the tilted boundary-layer conservative state.",
        "   real(R_P),           intent(in)  :: xc, yc, zc        !< Cell center coordinates.",
        "   real(R_P),           intent(in)  :: dx, dy, dz        !< Cell widths.",
        "   type(amos_params_t), intent(in)  :: params            !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_NS) !< Cell-averaged conservative state.",
        "   real(R_P)                        :: q_pt(AMOS_NV_NS), xq, yq, zq, wx, wy, wz, w3",
        "   integer(I4P)                     :: qx, qy, qz, k",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   do k = 1_I4P, AMOS_NV_NS",
        "      q_avg(k) = 0.0_R_P",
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
        "            call amos_ode_bl_state(x=xq, y=yq, z=zq, params=params, q=q_pt)",
        "            do k = 1_I4P, AMOS_NV_NS",
        "               q_avg(k) = q_avg(k) + w3 * q_pt(k)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_ode_bl_cell_avg",
        "endmodule amos_ode_bl",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_ode_bl.F90")
    return source
