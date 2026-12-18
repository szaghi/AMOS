"""Deterministic zero-thermal-noise (`T = 0` quiet-start) cold-plasma PIC and Vlasov-Maxwell oracles (`Step 4.3`).

Implements Step 4.3 of `szaghi/AMOS#1`:
1. Finite-amplitude circularly polarized magnetized cold Whistler wave (`PIC_COLD_WHISTLER = 1`): exact all-time
   nonlinear solution of the coupled 3-D Maxwell and non-relativistic Lorentz PDEs in arbitrary 3-D rotated frames
   `(alpha_rot, beta_rot)`, together with the closed-form zero-cancellation Lagrangian macro-particle trajectory
   `(x_p(t), v_p(t))`.
2. Quiet-start counter-streaming cold electrostatic two-stream instability (`PIC_COLD_TWO_STREAM = 2`): rationalized
   zero-cancellation linear growth rate `gamma_TS(k)`, dispersion residual `D_TS(i * gamma, k)`, longitudinal Maxwell
   fields, and beam-`s` (`s in {+1, -1}`) quiet-start particle displacements and velocities satisfying Gauss's law
   `div(D) == rho` and Ampere-Maxwell `dD/dt + J == 0` identically.
3. Quiet-start counter-streaming cold electromagnetic Weibel filamentation instability (`PIC_COLD_WEIBEL = 3`):
   rationalized zero-cancellation linear growth rate `gamma_Weibel(k)`, dispersion residual `D_Weibel(i * gamma, k)`,
   transverse electromagnetic fields `(E_1, B_2)`, and charge-neutral beam-`s` pinch displacements and velocities.

Also renders the `pure`, `!$acc routine seq`, `!$omp declare target` Fortran Truth module `src/lib/amos_pic_cold.F90`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amos_vv.codegen.fortran_emitter import audit_fortran_source
from amos_vv.exact.em_coils_mie import em_frame_3d

PIC_COLD_WHISTLER: int = 1
PIC_COLD_TWO_STREAM: int = 2
PIC_COLD_WEIBEL: int = 3


@dataclass(frozen=True)
class PicColdParams:
    """POD-matching parameter mirror for `amos_pic_cold` evaluations in Python (`float64`)."""

    amp: float = 0.1
    eps0: float = 1.0
    mu0_em: float = 1.0
    c_light: float = 1.0
    q_charge: float = -1.0
    m_mass: float = 1.0
    omega_pe: float = 1.0
    omega_ce: float = 2.0
    mach_inf: float = 0.2
    lx: float = 1.0
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    alpha_rot: float = 0.0
    beta_rot: float = 0.0
    mode_id: int = PIC_COLD_WHISTLER


def _sinc_regular(u: float) -> float:
    """Evaluate `sin(u) / u` without `0 / 0` cancellation near `u -> 0`."""
    au = abs(u)
    if au <= 1.0e-4:
        u2 = u * u
        return float(1.0 - u2 / 6.0 + (u2 * u2) / 120.0 - (u2 * u2 * u2) / 5040.0)
    return float(np.sin(u) / u)


def solve_whistler_omega(k_wave: float, params: PicColdParams) -> tuple[float, float]:
    """Solve the cold parallel Whistler (`R`-mode) cubic dispersion relation for `omega in (0, omega_ce)`.

    Solves `P(omega) = omega^3 - omega_ce * omega^2 - (c_em^2 * k^2 + omega_pe^2) * omega + c_em^2 * k^2 * omega_ce = 0`
    on the tight monotone bracket `(0, omega_init)` with `omega_init = c_em^2 * k^2 * omega_ce / (c_em^2 * k^2 + wpe^2)`
    using 12 safeguarded Halley iterations.

    Parameters
    ----------
    k_wave : float
        Parallel wavenumber `k > 0`.
    params : PicColdParams
        Cold magnetized plasma parameters (`omega_pe > 0`, `omega_ce > 0`, `eps0 > 0`, `mu0_em > 0`).

    Returns
    -------
    tuple[float, float]
        `(omega, normalized_residual)` in `float64`.
    """
    k_abs = abs(float(k_wave))
    wce = abs(float(params.omega_ce))
    wpe2 = float(params.omega_pe) ** 2
    if k_abs == 0.0 or wce == 0.0:
        return 0.0, 0.0

    c2_em = 1.0 / (float(params.eps0) * float(params.mu0_em))
    ck2 = c2_em * k_abs * k_abs
    a1 = ck2 + wpe2
    a0 = ck2 * wce

    lo = 0.0
    hi = a0 / a1
    w = hi * (1.0 - (hi * (wce - hi)) / (a1 + 2.0 * wce * hi - 3.0 * hi * hi))
    if not (lo < w < hi):
        w = 0.5 * (lo + hi)

    for _ in range(12):
        p_val = (w - wce) * (w * w - ck2) - wpe2 * w
        if p_val == 0.0:
            break
        if p_val > 0.0:
            lo = w
        else:
            hi = w
        dp = (3.0 * w - 2.0 * wce) * w - a1
        d2p = 6.0 * w - 2.0 * wce
        denom = 2.0 * dp * dp - p_val * d2p
        w_cand = (w - (2.0 * p_val * dp) / denom) if abs(denom) > 0.0 else 0.5 * (lo + hi)
        if abs(w_cand - w) <= 2.0 * np.finfo(np.float64).eps * abs(w):
            w = w_cand if (lo <= w_cand <= hi) else w
            break
        w = w_cand if (lo < w_cand < hi) else 0.5 * (lo + hi)

    p_final = (w - wce) * (w * w - ck2) - wpe2 * w
    scale = max(wce * (a1 + wce * wce), 1.0e-300)
    return float(w), float(abs(p_final) / scale)


def whistler_state_python(
    x: float,
    y: float,
    z: float,
    t: float,
    params: PicColdParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 3-D nonlinear cold Whistler `(q(6), j_vec(3), v_vec(3))` at `(x, y, z, t)`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        `(q, j_vec, v_vec)` where `q = (Dx, Dy, Dz, Bx, By, Bz)`.
    """
    e1, e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    k_wave = (2.0 * np.pi) / float(params.lx)
    omega, _ = solve_whistler_omega(k_wave, params)

    q_sp = float(params.q_charge)
    m_sp = float(params.m_mass)
    wce = abs(float(params.omega_ce))
    wpe = float(params.omega_pe)
    eps0 = float(params.eps0)

    sigma = 1.0 if q_sp >= 0.0 else -1.0
    b0 = (m_sp * wce) / abs(q_sp)
    bw = float(params.amp) * b0
    vw = (sigma * (q_sp / m_sp) * (omega / k_wave) / (omega - wce)) * bw
    n0 = (eps0 * m_sp * wpe * wpe) / (q_sp * q_sp)

    dx_v = np.array([x - params.cx, y - params.cy, z - params.cz], dtype=np.float64)
    zeta = float(np.dot(dx_v, e3))
    psi = k_wave * zeta - omega * float(t)
    cp = float(np.cos(psi))
    sp = float(np.sin(psi))

    b_vec = bw * (cp * e1 + sigma * sp * e2) + b0 * e3
    e_vec = (omega / k_wave) * bw * (sigma * sp * e1 - cp * e2)
    v_vec = vw * (cp * e1 + sigma * sp * e2)
    j_vec = (q_sp * n0) * v_vec

    q_state = np.empty(6, dtype=np.float64)
    q_state[:3] = eps0 * e_vec
    q_state[3:] = b_vec
    return q_state, j_vec, v_vec


def whistler_particle_python(
    x_p0: np.ndarray,
    t: float,
    params: PicColdParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact all-time nonlinear 3-D Lagrangian Whistler macro-particle trajectory `(x_p(t), v_p(t))`."""
    x0 = np.asarray(x_p0, dtype=np.float64).reshape(3)
    e1, e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    k_wave = (2.0 * np.pi) / float(params.lx)
    omega, _ = solve_whistler_omega(k_wave, params)

    q_sp = float(params.q_charge)
    m_sp = float(params.m_mass)
    wce = abs(float(params.omega_ce))
    sigma = 1.0 if q_sp >= 0.0 else -1.0
    b0 = (m_sp * wce) / abs(q_sp)
    bw = float(params.amp) * b0
    vw = (sigma * (q_sp / m_sp) * (omega / k_wave) / (omega - wce)) * bw

    origin = np.array([params.cx, params.cy, params.cz], dtype=np.float64)
    zeta0 = float(np.dot(x0 - origin, e3))
    psi0 = k_wave * zeta0
    t_val = float(t)
    psi_t = psi0 - omega * t_val

    v_p = vw * (float(np.cos(psi_t)) * e1 + sigma * float(np.sin(psi_t)) * e2)
    half_wt = 0.5 * omega * t_val
    mid_phase = psi0 - half_wt
    disp_amp = vw * t_val * _sinc_regular(half_wt)
    x_p = x0 + disp_amp * (float(np.cos(mid_phase)) * e1 + sigma * float(np.sin(mid_phase)) * e2)
    return x_p, v_p


def solve_two_stream_gamma(k_wave: float, params: PicColdParams) -> tuple[float, float]:
    """Compute exact cold counter-streaming two-stream growth rate `gamma_TS(k)` and dispersion residual.

    For two symmetric cold beams `v_{0,s} = +- v_d * e_3` (`v_d = mach_inf / sqrt(eps0 * mu0_em)`) of density `n_0 / 2`
    each (`omega_pe^2 = n_0 * q^2 / (eps0 * m)`), solves
    `D_TS(omega, k) = 1 - (omega_pe^2 / 2) / (omega - k * v_d)^2 - (omega_pe^2 / 2) / (omega + k * v_d)^2 = 0`
    inside the unstable band `0 < k * v_d < omega_pe` via the cancellation-free rationalized form.
    """
    k_abs = abs(float(k_wave))
    c_em = 1.0 / float(np.sqrt(float(params.eps0) * float(params.mu0_em)))
    v_d = abs(float(params.mach_inf)) * c_em
    kvd = k_abs * v_d
    wpe = abs(float(params.omega_pe))
    wpe2 = wpe * wpe
    kvd2 = kvd * kvd

    if kvd <= 0.0 or kvd >= wpe:
        return 0.0, 0.0

    rad = float(np.sqrt(wpe2 * wpe2 + 8.0 * kvd2 * wpe2))
    gamma2 = (kvd2 * (wpe2 - kvd2)) / (0.5 * rad + kvd2 + 0.5 * wpe2)
    gamma = float(np.sqrt(max(0.0, gamma2)))

    # Term-normalized quartic dispersion residual |((gamma^2 + k^2 v_d^2)^2 - wpe^2 (k^2 v_d^2 - gamma^2))| / scale
    u_sum = gamma2 + kvd2
    poly_res = abs(u_sum * u_sum - wpe2 * (kvd2 - gamma2)) / max(wpe2 * u_sum, 1.0e-300)
    return gamma, float(poly_res)


def solve_weibel_gamma(k_wave: float, params: PicColdParams) -> tuple[float, float]:
    """Compute exact cold electromagnetic Weibel filamentation growth rate `gamma_Weibel(k)` and dispersion residual.

    For two symmetric transverse cold beams `v_{0,s} = +- v_d * e_1` (`v_d = mach_inf * c_em`) perpendicular to
    `k = k * e_3`, solves `D_W(omega, k) = omega^2 - c_em^2 * k^2 - omega_pe^2 - omega_pe^2 * k^2 * v_d^2 / omega^2 = 0`
    at `omega = i * gamma` via the cancellation-free positive-denominator root.
    """
    k_abs = abs(float(k_wave))
    c2_em = 1.0 / (float(params.eps0) * float(params.mu0_em))
    v_d = abs(float(params.mach_inf)) * float(np.sqrt(c2_em))
    wpe2 = float(params.omega_pe) ** 2
    ck2 = c2_em * k_abs * k_abs
    k2_vd2 = (k_abs * v_d) ** 2

    if k_abs == 0.0 or v_d == 0.0 or wpe2 == 0.0:
        return 0.0, 0.0

    b_coef = ck2 + wpe2
    rad = float(np.sqrt(b_coef * b_coef + 4.0 * wpe2 * k2_vd2))
    gamma2 = (2.0 * wpe2 * k2_vd2) / (b_coef + rad)
    gamma = float(np.sqrt(max(0.0, gamma2)))

    res = abs(-gamma2 - ck2 - wpe2 + (wpe2 * k2_vd2) / gamma2) / max(b_coef, 1.0e-300)
    return gamma, float(res)


def quiet_beam_state_python(
    x: float,
    y: float,
    z: float,
    t: float,
    params: PicColdParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3-D Maxwell state `q(1:6)` and current `j_vec(1:3)` for `mode_id` (`WHISTLER/TWO_STREAM/WEIBEL`)."""
    if params.mode_id == PIC_COLD_WHISTLER:
        q_w, j_w, _ = whistler_state_python(x, y, z, t, params)
        return q_w, j_w

    e1, e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    k_wave = (2.0 * np.pi) / float(params.lx)
    dx_v = np.array([x - params.cx, y - params.cy, z - params.cz], dtype=np.float64)
    zeta = float(np.dot(dx_v, e3))
    kz = k_wave * zeta
    sk = float(np.sin(kz))
    ck = float(np.cos(kz))

    eps0 = float(params.eps0)
    q_abs = abs(float(params.q_charge))
    m_sp = float(params.m_mass)
    wpe = abs(float(params.omega_pe))
    wpe2 = wpe * wpe

    if params.mode_id == PIC_COLD_TWO_STREAM:
        gamma, _ = solve_two_stream_gamma(k_wave, params)
        egt = float(np.exp(gamma * float(t)))
        e0 = float(params.amp) * (m_sp * wpe2) / (q_abs * k_wave)
        e3_val = e0 * egt * sk
        j3_val = -eps0 * gamma * e0 * egt * sk
        q_state = np.empty(6, dtype=np.float64)
        q_state[:3] = eps0 * e3_val * e3
        q_state[3:] = 0.0
        return q_state, j3_val * e3

    # PIC_COLD_WEIBEL
    gamma, _ = solve_weibel_gamma(k_wave, params)
    egt = float(np.exp(gamma * float(t)))
    c2_em = 1.0 / (eps0 * float(params.mu0_em))
    v_d = abs(float(params.mach_inf)) * float(np.sqrt(c2_em))
    bw0 = float(params.amp) * (m_sp * wpe) / q_abs

    b2_val = bw0 * egt * ck
    e1_val = -(gamma / k_wave) * bw0 * egt * sk
    j1_val = eps0 * wpe2 * ((k_wave * v_d * v_d) / (gamma * gamma) - 1.0 / k_wave) * bw0 * egt * sk

    q_state = np.empty(6, dtype=np.float64)
    q_state[:3] = eps0 * e1_val * e1
    q_state[3:] = b2_val * e2
    return q_state, j1_val * e1


def quiet_beam_particle_python(
    x_u: np.ndarray,
    beam_sign: int,
    t: float,
    params: PicColdParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate quiet-start macro-particle `(x_p(3), v_p(3))` from lattice point `x_u(3)` for beam `beam_sign`."""
    xu = np.asarray(x_u, dtype=np.float64).reshape(3)
    if params.mode_id == PIC_COLD_WHISTLER:
        return whistler_particle_python(xu, t, params)

    s_val = 1.0 if int(beam_sign) >= 0 else -1.0
    e1, _e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    k_wave = (2.0 * np.pi) / float(params.lx)
    origin = np.array([params.cx, params.cy, params.cz], dtype=np.float64)
    zeta = float(np.dot(xu - origin, e3))
    kz = k_wave * zeta
    sk = float(np.sin(kz))
    ck = float(np.cos(kz))

    q_sp = float(params.q_charge)
    q_abs = abs(q_sp)
    m_sp = float(params.m_mass)
    qm = q_sp / m_sp
    wpe = abs(float(params.omega_pe))
    wpe2 = wpe * wpe
    c_em = 1.0 / float(np.sqrt(float(params.eps0) * float(params.mu0_em)))
    v_d = abs(float(params.mach_inf)) * c_em

    if params.mode_id == PIC_COLD_TWO_STREAM:
        gamma, _ = solve_two_stream_gamma(k_wave, params)
        egt = float(np.exp(gamma * float(t)))
        e0 = float(params.amp) * (m_sp * wpe2) / (q_abs * k_wave)
        kvd = k_wave * v_d
        denom = gamma * gamma + kvd * kvd
        dz_s = (qm * e0 * egt / (denom * denom)) * (-2.0 * s_val * gamma * kvd * ck + (gamma * gamma - kvd * kvd) * sk)
        dv3_s = (qm * e0 * egt / denom) * (-s_val * kvd * ck + gamma * sk)
        x_p = xu + dz_s * e3
        v_p = (s_val * v_d + dv3_s) * e3
        return x_p, v_p

    # PIC_COLD_WEIBEL
    gamma, _ = solve_weibel_gamma(k_wave, params)
    egt = float(np.exp(gamma * float(t)))
    bw0 = float(params.amp) * (m_sp * wpe) / q_abs
    dv1 = -(qm / k_wave) * bw0 * egt * sk
    dx1 = dv1 / gamma
    dv3 = s_val * (qm * v_d / gamma) * bw0 * egt * ck
    dz_s = dv3 / gamma
    x_p = xu + dx1 * e1 + dz_s * e3
    v_p = (s_val * v_d + dv1) * e1 + dv3 * e3
    return x_p, v_p


def quiet_beam_density_perturbation_python(
    x: float,
    y: float,
    z: float,
    beam_sign: int,
    t: float,
    params: PicColdParams,
) -> float:
    """Return linearized number-density perturbation `delta_n_s(x, t) = -n_{0,s} * div(dx_s)` for beam `beam_sign`."""
    if params.mode_id == PIC_COLD_WHISTLER:
        return 0.0

    s_val = 1.0 if int(beam_sign) >= 0 else -1.0
    _e1, _e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    k_wave = (2.0 * np.pi) / float(params.lx)
    dx_v = np.array([x - params.cx, y - params.cy, z - params.cz], dtype=np.float64)
    zeta = float(np.dot(dx_v, e3))
    kz = k_wave * zeta
    sk = float(np.sin(kz))
    ck = float(np.cos(kz))

    eps0 = float(params.eps0)
    q_sp = float(params.q_charge)
    q_abs = abs(q_sp)
    m_sp = float(params.m_mass)
    qm = q_sp / m_sp
    wpe = abs(float(params.omega_pe))
    wpe2 = wpe * wpe
    n0_s = 0.5 * (eps0 * m_sp * wpe2) / (q_sp * q_sp)
    c_em = 1.0 / float(np.sqrt(eps0 * float(params.mu0_em)))
    v_d = abs(float(params.mach_inf)) * c_em

    if params.mode_id == PIC_COLD_TWO_STREAM:
        gamma, _ = solve_two_stream_gamma(k_wave, params)
        egt = float(np.exp(gamma * float(t)))
        e0 = float(params.amp) * (m_sp * wpe2) / (q_abs * k_wave)
        kvd = k_wave * v_d
        denom = gamma * gamma + kvd * kvd
        ddz_dzeta = (
            k_wave
            * (qm * e0 * egt / (denom * denom))
            * (2.0 * s_val * gamma * kvd * sk + (gamma * gamma - kvd * kvd) * ck)
        )
        return float(-n0_s * ddz_dzeta)

    gamma, _ = solve_weibel_gamma(k_wave, params)
    egt = float(np.exp(gamma * float(t)))
    bw0 = float(params.amp) * (m_sp * wpe) / q_abs
    ddz_dzeta = -s_val * k_wave * (qm * v_d / (gamma * gamma)) * bw0 * egt * sk
    return float(-n0_s * ddz_dzeta)


def render_pic_cold_module() -> str:
    """Render deterministic `pure`, device-callable `src/lib/amos_pic_cold.F90` source text."""
    lines: list[str] = [
        "!< AMOS, noiseless quiet-start cold Whistler, two-stream, and Weibel PIC oracles (generated by gen_amos.py).",
        "module amos_pic_cold",
        "!< AMOS, noiseless quiet-start cold Whistler, two-stream, and Weibel PIC oracles.",
        "!<",
        "!< Pure, zero-I/O, device-callable (`!$acc routine seq`, `!$omp declare target`) kernels providing:",
        "!< 1. Finite-amplitude circularly polarized cold Whistler wave (`AMOS_PIC_COLD_WHISTLER`): exact all-time",
        "!<    nonlinear solution of the coupled 3-D Maxwell and non-relativistic Lorentz PDEs in arbitrary rotated",
        "!<    frames `(alpha_rot, beta_rot)`, 4-point 3-D Gauss-Legendre cell averages, and closed-form Lagrangian",
        "!<    macro-particle trajectories `(x_p(t), v_p(t))`.",
        "!< 2. Quiet-start counter-streaming cold electrostatic two-stream eigenmode (`AMOS_PIC_COLD_TWO_STREAM`):",
        "!<    cancellation-free growth rate `gamma_TS(k)`, longitudinal Maxwell state, and beam-`s` displacements.",
        "!< 3. Quiet-start counter-streaming cold electromagnetic Weibel filamentation (`AMOS_PIC_COLD_WEIBEL`):",
        "!<    cancellation-free growth rate `gamma_Weibel(k)`, transverse `(E_1, B_2)` state, and pinch trajectories.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_TWO_PI, AMOS_GL4_NODES, AMOS_GL4_WEIGHTS, &",
        "                                 AMOS_NV_MAXWELL, amos_params_t",
        "use amos_em_exact,        only : amos_em_frame_3d",
        "implicit none",
        "private",
        "",
        "public :: AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL",
        "public :: amos_pic_whistler_omega, amos_pic_whistler_state, amos_pic_whistler_cell_avg",
        "public :: amos_pic_whistler_particle",
        "public :: amos_pic_two_stream_gamma, amos_pic_weibel_gamma",
        "public :: amos_pic_quiet_beam_state, amos_pic_quiet_beam_particle",
        "",
        "integer(I4P), parameter :: AMOS_PIC_COLD_WHISTLER   = 1_I4P !< Nonlinear cold Whistler wave.",
        "integer(I4P), parameter :: AMOS_PIC_COLD_TWO_STREAM = 2_I4P !< Quiet-start cold two-stream beams.",
        "integer(I4P), parameter :: AMOS_PIC_COLD_WEIBEL     = 3_I4P !< Quiet-start cold EM Weibel beams.",
        "",
        "contains",
        "   pure function sinc_regular(u) result(val)",
        "   !< Evaluate `sin(u) / u` without subtractive `0 / 0` cancellation near `u -> 0`.",
        "   real(R_P), intent(in) :: u",
        "   real(R_P)             :: val",
        "   real(R_P)             :: u2",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   if (abs(u) <= 1.0e-4_R_P) then",
        "      u2  = u * u",
        "      val = 1.0_R_P - u2 / 6.0_R_P + (u2 * u2) / 120.0_R_P - (u2 * u2 * u2) / 5040.0_R_P",
        "   else",
        "      val = sin(u) / u",
        "   endif",
        "   endfunction sinc_regular",
        "",
        "   pure subroutine amos_pic_whistler_omega(k_wave, params, omega, disp_res)",
        "   !< Solve cold parallel Whistler (`R`-mode) cubic dispersion relation for `omega in (0, omega_ce)`.",
        "   real(R_P),           intent(in)  :: k_wave",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: omega, disp_res",
        "   real(R_P)                        :: k_abs, wce, wpe2, c2_em, ck2, a1, a0",
        "   real(R_P)                        :: lo, hi, w, p_val, dp, d2p, denom, w_cand, scale",
        "   integer(I4P)                     :: iter",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   k_abs = abs(k_wave)",
        "   wce   = abs(params%omega_ce)",
        "   wpe2  = params%omega_pe * params%omega_pe",
        "   if (k_abs <= 0.0_R_P .or. wce <= 0.0_R_P) then",
        "      omega    = 0.0_R_P",
        "      disp_res = 0.0_R_P",
        "      return",
        "   endif",
        "   c2_em = 1.0_R_P / (params%eps0 * params%mu0_em)",
        "   ck2   = c2_em * k_abs * k_abs",
        "   a1    = ck2 + wpe2",
        "   a0    = ck2 * wce",
        "   lo    = 0.0_R_P",
        "   hi    = a0 / a1",
        "   w     = hi * (1.0_R_P - (hi * (wce - hi)) / (a1 + 2.0_R_P * wce * hi - 3.0_R_P * hi * hi))",
        "   if (w <= lo .or. w >= hi) w = 0.5_R_P * (lo + hi)",
        "   do iter = 1_I4P, 14_I4P",
        "      p_val = (w - wce) * (w * w - ck2) - wpe2 * w",
        "      if (abs(p_val) <= 0.0_R_P) exit",
        "      if (p_val > 0.0_R_P) then",
        "         lo = w",
        "      else",
        "         hi = w",
        "      endif",
        "      dp    = (3.0_R_P * w - 2.0_R_P * wce) * w - a1",
        "      d2p   = 6.0_R_P * w - 2.0_R_P * wce",
        "      denom = 2.0_R_P * dp * dp - p_val * d2p",
        "      if (abs(denom) > 0.0_R_P) then",
        "         w_cand = w - (2.0_R_P * p_val * dp) / denom",
        "      else",
        "         w_cand = 0.5_R_P * (lo + hi)",
        "      endif",
        "      if (abs(w_cand - w) <= 2.0_R_P * epsilon(1.0_R_P) * abs(w)) then",
        "         if (w_cand >= lo .and. w_cand <= hi) w = w_cand",
        "         exit",
        "      endif",
        "      if (w_cand > lo .and. w_cand < hi) then",
        "         w = w_cand",
        "      else",
        "         w = 0.5_R_P * (lo + hi)",
        "      endif",
        "   enddo",
        "   p_val    = (w - wce) * (w * w - ck2) - wpe2 * w",
        "   scale    = max(wce * (a1 + wce * wce), tiny(1.0_R_P))",
        "   omega    = w",
        "   disp_res = abs(p_val) / scale",
        "   endsubroutine amos_pic_whistler_omega",
        "",
        "   pure subroutine amos_pic_whistler_state(x, y, z, t, params, q, j_vec, v_vec)",
        "   !< Return exact 3-D rotated nonlinear Whistler Maxwell state `q(1:6)`, `j_vec(3)`, and `v_vec(3)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MAXWELL), j_vec(3), v_vec(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), k_wave, omega, disp_res",
        "   real(R_P)                        :: sigma, wce, b0, bw, vw, n0, zeta, psi, cp, sp, e_val, b_val",
        "   integer(I4P)                     :: c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   k_wave = AMOS_TWO_PI / params%lx",
        "   call amos_pic_whistler_omega(k_wave, params, omega, disp_res)",
        "   if (params%q_charge >= 0.0_R_P) then",
        "      sigma = 1.0_R_P",
        "   else",
        "      sigma = -1.0_R_P",
        "   endif",
        "   wce  = abs(params%omega_ce)",
        "   b0   = (params%m_mass * wce) / abs(params%q_charge)",
        "   bw   = params%amp * b0",
        "   vw   = (sigma * (params%q_charge / params%m_mass) * (omega / k_wave) / (omega - wce)) * bw",
        "   n0   = (params%eps0 * params%m_mass * params%omega_pe * params%omega_pe) / &",
        "          (params%q_charge * params%q_charge)",
        "   zeta = (x - params%cx) * e3(1) + (y - params%cy) * e3(2) + (z - params%cz) * e3(3)",
        "   psi  = k_wave * zeta - omega * t",
        "   cp   = cos(psi)",
        "   sp   = sin(psi)",
        "   do c = 1_I4P, 3_I4P",
        "      b_val        = bw * (cp * e1(c) + sigma * sp * e2(c)) + b0 * e3(c)",
        "      e_val        = (omega / k_wave) * bw * (sigma * sp * e1(c) - cp * e2(c))",
        "      v_vec(c)     = vw * (cp * e1(c) + sigma * sp * e2(c))",
        "      j_vec(c)     = params%q_charge * n0 * v_vec(c)",
        "      q(c)         = params%eps0 * e_val",
        "      q(3_I4P + c) = b_val",
        "   enddo",
        "   endsubroutine amos_pic_whistler_state",
        "",
        "   pure subroutine amos_pic_whistler_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg)",
        "   !< Return 4-point 3-D Gauss-Legendre finite-volume cell-averaged Maxwell state `q_avg(1:6)`.",
        "   real(R_P),           intent(in)  :: xc, yc, zc, dx, dy, dz, t",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_MAXWELL)",
        "   real(R_P)                        :: q_pt(AMOS_NV_MAXWELL), j_pt(3), v_pt(3), xq, yq, zq, wgt",
        "   integer(I4P)                     :: ix, iy, iz, c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   do c = 1_I4P, AMOS_NV_MAXWELL",
        "      q_avg(c) = 0.0_R_P",
        "   enddo",
        "   do iz = 1_I4P, 4_I4P",
        "      zq = zc + 0.5_R_P * dz * AMOS_GL4_NODES(iz)",
        "      do iy = 1_I4P, 4_I4P",
        "         yq = yc + 0.5_R_P * dy * AMOS_GL4_NODES(iy)",
        "         do ix = 1_I4P, 4_I4P",
        "            xq  = xc + 0.5_R_P * dx * AMOS_GL4_NODES(ix)",
        "            wgt = 0.125_R_P * AMOS_GL4_WEIGHTS(ix) * AMOS_GL4_WEIGHTS(iy) * AMOS_GL4_WEIGHTS(iz)",
        "            call amos_pic_whistler_state(xq, yq, zq, t, params, q_pt, j_pt, v_pt)",
        "            do c = 1_I4P, AMOS_NV_MAXWELL",
        "               q_avg(c) = q_avg(c) + wgt * q_pt(c)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_pic_whistler_cell_avg",
        "",
        "   pure subroutine amos_pic_whistler_particle(x_p0, t, params, x_p, v_p)",
        "   !< Return exact all-time nonlinear 3-D Lagrangian Whistler particle `(x_p(3), v_p(3))` from `x_p0(3)`.",
        "   real(R_P),           intent(in)  :: x_p0(3), t",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: x_p(3), v_p(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), k_wave, omega, disp_res",
        "   real(R_P)                        :: sigma, wce, b0, bw, vw, zeta0, psi0, psi_t, half_wt, mid_p, damp",
        "   integer(I4P)                     :: c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   k_wave = AMOS_TWO_PI / params%lx",
        "   call amos_pic_whistler_omega(k_wave, params, omega, disp_res)",
        "   if (params%q_charge >= 0.0_R_P) then",
        "      sigma = 1.0_R_P",
        "   else",
        "      sigma = -1.0_R_P",
        "   endif",
        "   wce     = abs(params%omega_ce)",
        "   b0      = (params%m_mass * wce) / abs(params%q_charge)",
        "   bw      = params%amp * b0",
        "   vw      = (sigma * (params%q_charge / params%m_mass) * (omega / k_wave) / (omega - wce)) * bw",
        "   zeta0   = (x_p0(1) - params%cx) * e3(1) + (x_p0(2) - params%cy) * e3(2) + (x_p0(3) - params%cz) * e3(3)",
        "   psi0    = k_wave * zeta0",
        "   psi_t   = psi0 - omega * t",
        "   half_wt = 0.5_R_P * omega * t",
        "   mid_p   = psi0 - half_wt",
        "   damp    = vw * t * sinc_regular(half_wt)",
        "   do c = 1_I4P, 3_I4P",
        "      v_p(c) = vw * (cos(psi_t) * e1(c) + sigma * sin(psi_t) * e2(c))",
        "      x_p(c) = x_p0(c) + damp * (cos(mid_p) * e1(c) + sigma * sin(mid_p) * e2(c))",
        "   enddo",
        "   endsubroutine amos_pic_whistler_particle",
        "",
        "   pure subroutine amos_pic_two_stream_gamma(k_wave, params, gamma_rate, disp_res)",
        "   !< Return rationalized cold electrostatic two-stream growth rate `gamma_rate` and `|D_TS(i*gamma, k)|`.",
        "   real(R_P),           intent(in)  :: k_wave",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: gamma_rate, disp_res",
        "   real(R_P)                        :: k_abs, c_em, v_d, kvd, wpe, wpe2, kvd2, rad, g2, d_re, denom",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   k_abs = abs(k_wave)",
        "   c_em  = 1.0_R_P / sqrt(params%eps0 * params%mu0_em)",
        "   v_d   = abs(params%mach_inf) * c_em",
        "   kvd   = k_abs * v_d",
        "   wpe   = abs(params%omega_pe)",
        "   wpe2  = wpe * wpe",
        "   kvd2  = kvd * kvd",
        "   if (kvd <= 0.0_R_P .or. kvd >= wpe) then",
        "      gamma_rate = 0.0_R_P",
        "      disp_res   = 0.0_R_P",
        "      return",
        "   endif",
        "   rad        = sqrt(wpe2 * wpe2 + 8.0_R_P * kvd2 * wpe2)",
        "   g2         = (kvd2 * (wpe2 - kvd2)) / (0.5_R_P * rad + kvd2 + 0.5_R_P * wpe2)",
        "   gamma_rate = sqrt(max(0.0_R_P, g2))",
        "   denom      = g2 + kvd2",
        "   d_re       = denom * denom - wpe2 * (kvd2 - g2)",
        "   disp_res   = abs(d_re) / max(wpe2 * denom, tiny(1.0_R_P))",
        "   endsubroutine amos_pic_two_stream_gamma",
        "",
        "   pure subroutine amos_pic_weibel_gamma(k_wave, params, gamma_rate, disp_res)",
        "   !< Return rationalized cold electromagnetic Weibel growth rate `gamma_rate` and dispersion residual.",
        "   real(R_P),           intent(in)  :: k_wave",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: gamma_rate, disp_res",
        "   real(R_P)                        :: k_abs, c2_em, v_d, wpe2, ck2, k2_vd2, b_coef, rad, g2",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   k_abs  = abs(k_wave)",
        "   c2_em  = 1.0_R_P / (params%eps0 * params%mu0_em)",
        "   v_d    = abs(params%mach_inf) * sqrt(c2_em)",
        "   wpe2   = params%omega_pe * params%omega_pe",
        "   ck2    = c2_em * k_abs * k_abs",
        "   k2_vd2 = (k_abs * v_d) * (k_abs * v_d)",
        "   if (k_abs <= 0.0_R_P .or. v_d <= 0.0_R_P .or. wpe2 <= 0.0_R_P) then",
        "      gamma_rate = 0.0_R_P",
        "      disp_res   = 0.0_R_P",
        "      return",
        "   endif",
        "   b_coef     = ck2 + wpe2",
        "   rad        = sqrt(b_coef * b_coef + 4.0_R_P * wpe2 * k2_vd2)",
        "   g2         = (2.0_R_P * wpe2 * k2_vd2) / (b_coef + rad)",
        "   gamma_rate = sqrt(max(0.0_R_P, g2))",
        "   disp_res   = abs(-g2 - ck2 - wpe2 + (wpe2 * k2_vd2) / g2) / max(b_coef, tiny(1.0_R_P))",
        "   endsubroutine amos_pic_weibel_gamma",
        "",
        "   pure subroutine amos_pic_quiet_beam_state(x, y, z, t, params, q, j_vec)",
        "   !< Return 3-D Maxwell state `q(1:6)` and `j_vec(3)` for `params%mode_id` (`1=WHISTLER, 2=TS, 3=WEIBEL`).",
        "   real(R_P),           intent(in)  :: x, y, z, t",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MAXWELL), j_vec(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), v_dummy(3), k_wave, zeta, kz, sk, ck",
        "   real(R_P)                        :: gamma_rate, disp_res, egt, wpe, wpe2, q_abs, e0, e3_val, j3_val",
        "   real(R_P)                        :: c2_em, v_d, bw0, b2_val, e1_val, j1_val",
        "   integer(I4P)                     :: c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   if (params%mode_id == AMOS_PIC_COLD_WHISTLER) then",
        "      call amos_pic_whistler_state(x, y, z, t, params, q, j_vec, v_dummy)",
        "      return",
        "   endif",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   k_wave = AMOS_TWO_PI / params%lx",
        "   zeta   = (x - params%cx) * e3(1) + (y - params%cy) * e3(2) + (z - params%cz) * e3(3)",
        "   kz     = k_wave * zeta",
        "   sk     = sin(kz)",
        "   ck     = cos(kz)",
        "   wpe    = abs(params%omega_pe)",
        "   wpe2   = wpe * wpe",
        "   q_abs  = abs(params%q_charge)",
        "   if (params%mode_id == AMOS_PIC_COLD_TWO_STREAM) then",
        "      call amos_pic_two_stream_gamma(k_wave, params, gamma_rate, disp_res)",
        "      egt    = exp(gamma_rate * t)",
        "      e0     = params%amp * (params%m_mass * wpe2) / (q_abs * k_wave)",
        "      e3_val = e0 * egt * sk",
        "      j3_val = -params%eps0 * gamma_rate * e0 * egt * sk",
        "      do c = 1_I4P, 3_I4P",
        "         q(c)         = params%eps0 * e3_val * e3(c)",
        "         q(3_I4P + c) = 0.0_R_P",
        "         j_vec(c)     = j3_val * e3(c)",
        "      enddo",
        "      return",
        "   endif",
        "   call amos_pic_weibel_gamma(k_wave, params, gamma_rate, disp_res)",
        "   egt    = exp(gamma_rate * t)",
        "   c2_em  = 1.0_R_P / (params%eps0 * params%mu0_em)",
        "   v_d    = abs(params%mach_inf) * sqrt(c2_em)",
        "   bw0    = params%amp * (params%m_mass * wpe) / q_abs",
        "   b2_val = bw0 * egt * ck",
        "   e1_val = -(gamma_rate / k_wave) * bw0 * egt * sk",
        "   j1_val = params%eps0 * wpe2 * ((k_wave * v_d * v_d) / (gamma_rate * gamma_rate) - 1.0_R_P / k_wave) * &",
        "            bw0 * egt * sk",
        "   do c = 1_I4P, 3_I4P",
        "      q(c)         = params%eps0 * e1_val * e1(c)",
        "      q(3_I4P + c) = b2_val * e2(c)",
        "      j_vec(c)     = j1_val * e1(c)",
        "   enddo",
        "   endsubroutine amos_pic_quiet_beam_state",
        "",
        "   pure subroutine amos_pic_quiet_beam_particle(x_u, beam_sign, t, params, x_p, v_p)",
        "   !< Return quiet-start macro-particle `(x_p(3), v_p(3))` from lattice point `x_u(3)` for `beam_sign`.",
        "   real(R_P),           intent(in)  :: x_u(3), t",
        "   integer(I4P),        intent(in)  :: beam_sign",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: x_p(3), v_p(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), s_val, k_wave, zeta, kz, sk, ck",
        "   real(R_P)                        :: q_abs, qm, wpe, wpe2, c_em, v_d, gamma_rate, disp_res, egt",
        "   real(R_P)                        :: e0, kvd, denom, dz_s, dv3_s, bw0, dv1, dx1",
        "   integer(I4P)                     :: c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   if (params%mode_id == AMOS_PIC_COLD_WHISTLER) then",
        "      call amos_pic_whistler_particle(x_u, t, params, x_p, v_p)",
        "      return",
        "   endif",
        "   if (beam_sign >= 0_I4P) then",
        "      s_val = 1.0_R_P",
        "   else",
        "      s_val = -1.0_R_P",
        "   endif",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   k_wave = AMOS_TWO_PI / params%lx",
        "   zeta   = (x_u(1) - params%cx) * e3(1) + (x_u(2) - params%cy) * e3(2) + (x_u(3) - params%cz) * e3(3)",
        "   kz     = k_wave * zeta",
        "   sk     = sin(kz)",
        "   ck     = cos(kz)",
        "   q_abs  = abs(params%q_charge)",
        "   qm     = params%q_charge / params%m_mass",
        "   wpe    = abs(params%omega_pe)",
        "   wpe2   = wpe * wpe",
        "   c_em   = 1.0_R_P / sqrt(params%eps0 * params%mu0_em)",
        "   v_d    = abs(params%mach_inf) * c_em",
        "   if (params%mode_id == AMOS_PIC_COLD_TWO_STREAM) then",
        "      call amos_pic_two_stream_gamma(k_wave, params, gamma_rate, disp_res)",
        "      egt   = exp(gamma_rate * t)",
        "      e0    = params%amp * (params%m_mass * wpe2) / (q_abs * k_wave)",
        "      kvd   = k_wave * v_d",
        "      denom = gamma_rate * gamma_rate + kvd * kvd",
        "      dz_s  = (qm * e0 * egt / (denom * denom)) * &",
        "              (-2.0_R_P * s_val * gamma_rate * kvd * ck + (gamma_rate * gamma_rate - kvd * kvd) * sk)",
        "      dv3_s = (qm * e0 * egt / denom) * (-s_val * kvd * ck + gamma_rate * sk)",
        "      do c = 1_I4P, 3_I4P",
        "         x_p(c) = x_u(c) + dz_s * e3(c)",
        "         v_p(c) = (s_val * v_d + dv3_s) * e3(c)",
        "      enddo",
        "      return",
        "   endif",
        "   call amos_pic_weibel_gamma(k_wave, params, gamma_rate, disp_res)",
        "   egt   = exp(gamma_rate * t)",
        "   bw0   = params%amp * (params%m_mass * wpe) / q_abs",
        "   dv1   = -(qm / k_wave) * bw0 * egt * sk",
        "   dx1   = dv1 / gamma_rate",
        "   dv3_s = s_val * (qm * v_d / gamma_rate) * bw0 * egt * ck",
        "   dz_s  = dv3_s / gamma_rate",
        "   do c = 1_I4P, 3_I4P",
        "      x_p(c) = x_u(c) + dx1 * e1(c) + dz_s * e3(c)",
        "      v_p(c) = (s_val * v_d + dv1) * e1(c) + dv3_s * e3(c)",
        "   enddo",
        "   endsubroutine amos_pic_quiet_beam_particle",
        "endmodule amos_pic_cold",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_pic_cold.F90")
    return source
