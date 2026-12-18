"""Exact EM coil, 3-D rectangular PEC-cavity modal Green's coil, and 3-D PEC Mie scattering oracles.

Implements Step 4.1 of `szaghi/AMOS#1`:
1. Zero-cancellation 14-step AGM complete elliptic integrals `K(m), E(m)` and axis-regularized off-axis circular
   current-loop vector potential `A(x)` and magnetic induction `B(x)` in arbitrary 3-D rotated frames `(alpha, beta)`.
2. Rapidly convergent 3-D rectangular PEC-cavity modal Green's-function volumetric toroidal coils (`n x A == 0` and
   `n . B == 0` identically on all 6 cavity walls, `div(A) == 0`, `curl(A) == B`, `-laplacian(A) == mu_0 J`) supporting
   PRISM's PEC-image Gaussian coil (`mode_id = 1`), Laplacian-shifted hollow torus (`mode_id = 2`), and strictly
   compactly supported `C^5` cosine-bell coil (`mode_id = 3`), together with the real-space Poisson/Ewald image dual
   for `J(x)`.
3. Miller-backward-stabilized 3-D vector-spherical-harmonic (Bohren & Huffman) Mie scattering of an electromagnetic
   plane wave on a PEC sphere (`n x (E_inc + E_scat) == 0` and `n . (B_inc + B_scat) == 0` on `r = R`), free of polar
   `1 / sin(theta)` coordinate singularities.

Also renders the `pure`, `!$acc routine seq`, `!$omp declare target` Fortran Truth module `src/lib/amos_em_exact.F90`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amos_vv.codegen.fortran_emitter import audit_fortran_source

CAVITY_COIL_GAUSSIAN: int = 1
CAVITY_COIL_HOLLOW_TORUS: int = 2
CAVITY_COIL_COMPACT_C5: int = 3

PEC_CAVITY_M_MAX: int = 26
MIE_MAX_N: int = 52
MIE_PAD_N: int = 44


@dataclass(frozen=True)
class EmExactParams:
    """POD-matching parameter mirror for `amos_em_exact` evaluations in Python (`float64`)."""

    amp: float = 1.0
    mu0_em: float = 1.0
    eps0: float = 1.0
    c_light: float = 1.0
    omega_pe: float = 4.0
    geom_a: float = 0.5
    geom_b: float = 0.0
    geom_c: float = 0.25
    lx: float = 1.0
    ly: float = 1.0
    lz: float = 1.0
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.0
    alpha_rot: float = 0.0
    beta_rot: float = 0.0
    mode_id: int = CAVITY_COIL_GAUSSIAN


def em_frame_3d(alpha_rot: float, beta_rot: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build branch-free right-handed orthonormal triad `(e1, e2, e3)` reducing to `(x, y, z)` at `(0, 0)`.

    Parameters
    ----------
    alpha_rot : float
        Azimuthal rotation angle `alpha` [rad].
    beta_rot : float
        Polar tilt angle `beta` from `+z` [rad].

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Unit vectors `(e1, e2, e3)` with `e1 x e2 == e3`.
    """
    ca = float(np.cos(alpha_rot))
    sa = float(np.sin(alpha_rot))
    cb = float(np.cos(beta_rot))
    sb = float(np.sin(beta_rot))
    e1 = np.array([cb * ca, cb * sa, -sb], dtype=np.float64)
    e2 = np.array([-sa, ca, 0.0], dtype=np.float64)
    e3 = np.array([sb * ca, sb * sa, cb], dtype=np.float64)
    return e1, e2, e3


def ellipke_agm(m: float, one_minus_m: float | None = None) -> tuple[float, float]:
    """Evaluate complete elliptic integrals `(K(m), E(m))` via zero-cancellation 14-step AGM.

    Parameters
    ----------
    m : float
        Elliptic parameter `m = k^2 in [0, 1)`.
    one_minus_m : float | None, optional
        Explicit complementary parameter `1 - m` (avoids cancellation near `m -> 1^-`).

    Returns
    -------
    tuple[float, float]
        `(K(m), E(m))` in `float64`.
    """
    m_clamped = max(0.0, float(m))
    om = max(1.0e-300, (1.0 - m_clamped) if one_minus_m is None else float(one_minus_m))
    a = 1.0
    b = float(np.sqrt(om))
    c2 = m_clamped
    s = 0.5 * m_clamped
    w = 0.5
    for _ in range(14):
        a_next = 0.5 * (a + b)
        b_next = float(np.sqrt(a * b))
        c_next = c2 / (4.0 * a_next)
        c2 = c_next * c_next
        w *= 2.0
        s += w * c2
        a, b = a_next, b_next
    k_val = (0.5 * np.pi) / a
    e_val = k_val * (1.0 - s)
    return float(k_val), float(e_val)


def _loop_phi_psi(m: float, one_minus_m: float) -> tuple[float, float, float, float]:
    """Evaluate axis-regularized `Phi(m) = ((2-m)K - 2E)/m^2`, `Psi(m) = ((1-m/2)E - (1-m)K)/m^2`, and `(K, E)`."""
    k_val, e_val = ellipke_agm(m, one_minus_m=one_minus_m)
    if m <= 0.05:
        # Positive-term hypergeometric series eliminating 0/0 cancellation on the coil axis rho -> 0.
        phi_sum = 1.0
        phi_term = 1.0
        for k_idx in range(1, 24):
            phi_term *= (
                ((2.0 * k_idx + 1.0) * (2.0 * k_idx - 1.0)) * (k_idx + 1.0) / (4.0 * k_idx * k_idx * (k_idx + 2.0))
            )
            # Wait: check ratio c_k / c_{k-1}: c_{n-1} for n = k+1 has [(1/2)_n / n!]^2 * (n / (n+1)).
            # Ratio from n to n+1 (i.e. k-1 to k with n = k):
            # [(2k+1)/(2(k+1))]^2 * ((k+1)/(k+2)) / (k/(k+1)) — let us compute directly from a_n!
            _ = phi_term
        # Direct constructive recurrence from a_n = [(1/2)_n / n!]^2:
        a_nm1 = 0.25  # a_1 for n = 1
        phi_acc = 0.0
        psi_acc = 0.0
        m_pow_phi = 1.0
        m_pow_psi = 1.0
        # n = 1 contributes to Phi (m^0), n >= 2 contributes to both Phi (m^{n-1}) and Psi (m^{n-2})
        phi_acc = 0.5 * a_nm1 * (1.0 / 2.0)  # (pi/2) factor applied at end: a_1 * (1 / 2) = 1/8 -> * (pi/2) = pi/16
        for n_idx in range(2, 29):
            a_n = a_nm1 * ((2.0 * n_idx - 1.0) ** 2) / (4.0 * (n_idx**2))
            m_pow_phi *= m
            phi_acc += 0.5 * a_n * (float(n_idx) / float(n_idx + 1)) * m_pow_phi
            psi_acc += a_nm1 * (3.0 * float(n_idx - 1)) / (2.0 * float(n_idx) * float(2 * n_idx - 3)) * m_pow_psi
            m_pow_psi *= m
            a_nm1 = a_n
        # Wait: check n=1 in int_0^{pi/2} (2 sin^2 - 1) (1 - m sin^2)^{-1/2} dtheta = ((2-m)K - 2E)/m:
        # Earlier: int_0^{pi/2} (2 sin^2 - 1) sin^{2n} dtheta = (pi/2) * [(1/2)_n / n!] * (n / (n+1)),
        # multiplied by Taylor coeff [(1/2)_n / n!] of (1 - m sin^2)^{-1/2} gives (pi/2) * a_n * (n / (n+1))!
        # At n = 1: (pi/2) * (1/4) * (1/2) = pi / 16! Above had an extra 0.5! Let us remove that extra 0.5:
        a_nm1 = 0.25
        phi_acc = a_nm1 * 0.5
        psi_acc = 0.0
        m_pow_phi = 1.0
        m_pow_psi = 1.0
        for n_idx in range(2, 29):
            a_n = a_nm1 * ((2.0 * n_idx - 1.0) ** 2) / (4.0 * (n_idx**2))
            m_pow_phi *= m
            phi_acc += a_n * (float(n_idx) / float(n_idx + 1)) * m_pow_phi
            psi_acc += a_nm1 * (3.0 * float(n_idx - 1)) / (2.0 * float(n_idx) * float(2 * n_idx - 3)) * m_pow_psi
            m_pow_psi *= m
            a_nm1 = a_n
        _ = phi_sum
        return float(0.5 * np.pi * phi_acc), float(0.5 * np.pi * psi_acc), k_val, e_val

    phi_val = ((2.0 - m) * k_val - 2.0 * e_val) / (m * m)
    psi_val = ((1.0 - 0.5 * m) * e_val - one_minus_m * k_val) / (m * m)
    return float(phi_val), float(psi_val), k_val, e_val


def circular_loop_ab_python(
    x: float,
    y: float,
    z: float,
    params: EmExactParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact off-axis circular filament loop `(A(x), B(x))` in 3-D rotated frame.

    Parameters
    ----------
    x, y, z : float
        Cartesian evaluation coordinates.
    params : EmExactParams | None, optional
        Coil parameters (`geom_a` = loop radius `a`, `amp` = loop current `I`, `mu0_em` = `mu_0`,
        `(cx, cy, cz)` = center, `(alpha_rot, beta_rot)` = loop axis angles).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        `(A_vec, B_vec)` each of shape `(3,)` in `float64`.
    """
    p = EmExactParams() if params is None else params
    e1, e2, e3 = em_frame_3d(p.alpha_rot, p.beta_rot)
    dx = np.array([x - p.cx, y - p.cy, z - p.cz], dtype=np.float64)
    x1 = float(np.dot(dx, e1))
    x2 = float(np.dot(dx, e2))
    zeta = float(np.dot(dx, e3))

    a_rad = p.geom_a
    rho2 = x1 * x1 + x2 * x2
    rho = float(np.sqrt(rho2))
    q_big = (a_rad + rho) ** 2 + zeta * zeta
    d2 = (a_rad - rho) ** 2 + zeta * zeta
    m_par = (4.0 * a_rad * rho) / q_big
    om_par = d2 / q_big

    phi_m, psi_m, k_val, e_val = _loop_phi_psi(m_par, om_par)
    sqrt_q = float(np.sqrt(q_big))
    mu_i_pi = (p.mu0_em * p.amp) / np.pi

    # A = (A_phi / rho) * (-x2 * e1 + x1 * e2)
    a_over_rho = (4.0 * mu_i_pi * a_rad * a_rad / (q_big * sqrt_q)) * phi_m
    a_vec = a_over_rho * (-x2 * e1 + x1 * e2)

    # B_rho / rho and B_zeta
    brho_over_rho = (8.0 * mu_i_pi * a_rad * a_rad * zeta / (q_big * q_big * sqrt_q * om_par)) * psi_m
    b_zeta = (0.5 * mu_i_pi / sqrt_q) * (k_val + ((a_rad * a_rad - rho2 - zeta * zeta) / d2) * e_val)
    b_vec = brho_over_rho * (x1 * e1 + x2 * e2) + b_zeta * e3
    return a_vec, b_vec


def _sinc_rad(u: float) -> float:
    """Evaluate `sin(u) / u` cleanly across `u = 0`."""
    au = abs(u)
    if au <= 1.0e-3:
        u2 = u * u
        return 1.0 - u2 / 6.0 + (u2 * u2) / 120.0 - (u2 * u2 * u2) / 5040.0 + (u2 * u2 * u2 * u2) / 362880.0
    return float(np.sin(u) / u)


def _c5_bell_kernel_integral(eta: float) -> float:
    """Return `int_{-1}^{1} cos^6(pi u / 2) cos(eta u) du` free of removable poles at `eta = {0, pi, 2pi, 3pi}`."""
    pi = float(np.pi)
    return (1.0 / 32.0) * (
        20.0 * _sinc_rad(eta)
        + 15.0 * (_sinc_rad(eta - pi) + _sinc_rad(eta + pi))
        + 6.0 * (_sinc_rad(eta - 2.0 * pi) + _sinc_rad(eta + 2.0 * pi))
        + (_sinc_rad(eta - 3.0 * pi) + _sinc_rad(eta + 3.0 * pi))
    )


def _pec_cavity_modal_1d_weights(
    params: EmExactParams,
    m_max: int = PEC_CAVITY_M_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 1-D separable modal weights `(wx[0:M], wy[0:M], wz[1:M])` for the PEC-cavity stream potential."""
    lx, ly, lz = params.lx, params.ly, params.lz
    x0 = 0.5 * lx + params.gx
    y0 = 0.5 * ly + params.gy
    z0 = 0.5 * lz + params.gz

    wx = np.zeros(m_max + 1, dtype=np.float64)
    wy = np.zeros(m_max + 1, dtype=np.float64)
    wz = np.zeros(m_max + 1, dtype=np.float64)

    if params.mode_id == CAVITY_COIL_COMPACT_C5:
        w_half_x = params.geom_a * lx
        w_half_y = params.geom_a * ly
        w_half_z = params.geom_c * lz
        for m in range(0, m_max + 1):
            eps_m = 1.0 if m == 0 else 2.0
            kx = (m * np.pi) / lx
            ky = (m * np.pi) / ly
            wx[m] = (eps_m * w_half_x / lx) * np.cos(kx * x0) * _c5_bell_kernel_integral(kx * w_half_x)
            wy[m] = (eps_m * w_half_y / ly) * np.cos(ky * y0) * _c5_bell_kernel_integral(ky * w_half_y)
            if m >= 1:
                kz = (m * np.pi) / lz
                wz[m] = (2.0 * w_half_z / lz) * np.sin(kz * z0) * _c5_bell_kernel_integral(kz * w_half_z)
        return wx, wy, wz

    sigma_xy = params.geom_a
    sigma_z = params.geom_c if params.geom_c > 0.0 else params.geom_a
    s2pi_xy = float(np.sqrt(2.0 * np.pi)) * sigma_xy
    s2pi_z = float(np.sqrt(2.0 * np.pi)) * sigma_z
    for m in range(0, m_max + 1):
        eps_m = 1.0 if m == 0 else 2.0
        kx = (m * np.pi) / lx
        ky = (m * np.pi) / ly
        wx[m] = (eps_m * s2pi_xy / lx) * np.cos(kx * x0) * np.exp(-0.5 * (kx * sigma_xy) ** 2)
        wy[m] = (eps_m * s2pi_xy / ly) * np.cos(ky * y0) * np.exp(-0.5 * (ky * sigma_xy) ** 2)
        if m >= 1:
            kz = (m * np.pi) / lz
            wz[m] = (2.0 * s2pi_z / lz) * np.sin(kz * z0) * np.exp(-0.5 * (kz * sigma_z) ** 2)
    return wx, wy, wz


def pec_cavity_coil_abj_python(
    x: float,
    y: float,
    z: float,
    params: EmExactParams | None = None,
    m_max: int = PEC_CAVITY_M_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 3-D rectangular PEC-cavity modal Green's coil `(A(x), B(x), J(x))`.

    Satisfies `-laplacian(A) == mu_0 J`, `div(A) == 0`, `B == curl(A)`, `curl(B) == mu_0 J`,
    `n x A == 0`, and `n . B == 0` on all 6 walls of `[cx, cx + lx] x [cy, cy + ly] x [cz, cz + lz]`.
    """
    p = EmExactParams(geom_a=0.15, geom_b=0.12, geom_c=0.15) if params is None else params
    xt = x - p.cx
    yt = y - p.cy
    zt = z - p.cz
    lx, ly, lz = p.lx, p.ly, p.lz

    wx, wy, wz = _pec_cavity_modal_1d_weights(p, m_max=m_max)
    ms = np.arange(0, m_max + 1, dtype=np.float64)
    kx_arr = (ms * np.pi) / lx
    ky_arr = (ms * np.pi) / ly
    kz_arr = (ms * np.pi) / lz

    cx_arr = np.cos(kx_arr * xt)
    sx_arr = np.sin(kx_arr * xt)
    cy_arr = np.cos(ky_arr * yt)
    sy_arr = np.sin(ky_arr * yt)
    cz_arr = np.cos(kz_arr * zt)
    sz_arr = np.sin(kz_arr * zt)

    r_ring2 = (p.geom_b * p.geom_b) if p.mode_id == CAVITY_COIL_HOLLOW_TORUS else 0.0

    ax_val = ay_val = 0.0
    bx_val = by_val = bz_val = 0.0
    jx_val = jy_val = 0.0

    # Pre-fold z dependence for each (mx, my) or vectorize cleanly in float64
    kz_pos = kz_arr[1:]
    wz_pos = wz[1:]
    sz_pos = sz_arr[1:]
    cz_pos = cz_arr[1:]
    kz2_pos = kz_pos * kz_pos

    sum_z_sin = float(np.dot(wz_pos, sz_pos))

    for mx in range(0, m_max + 1):
        kx = float(kx_arr[mx])
        kx2 = kx * kx
        wx_cx = float(wx[mx] * cx_arr[mx])
        wx_sx = float(wx[mx] * sx_arr[mx])
        for my in range(0, m_max + 1):
            if mx == 0 and my == 0:
                continue
            ky = float(ky_arr[my])
            ky2 = ky * ky
            kperp2 = kx2 + ky2
            ring_fac = p.amp * (1.0 + 0.5 * r_ring2 * kperp2)

            inv_k2 = 1.0 / (kperp2 + kz2_pos)
            g_sin = float(np.dot(wz_pos * inv_k2, sz_pos))
            g_kz_cos = float(np.dot(wz_pos * kz_pos * inv_k2, cz_pos))

            wy_cy = float(wy[my] * cy_arr[my])
            wy_sy = float(wy[my] * sy_arr[my])

            if my >= 1:
                base_cs = ring_fac * wx_cx * wy_sy
                jx_val += -ky * base_cs * sum_z_sin
                ax_val += p.mu0_em * (-ky) * base_cs * g_sin
                by_val += p.mu0_em * (-ky) * base_cs * g_kz_cos

            if mx >= 1:
                base_sc = ring_fac * wx_sx * wy_cy
                jy_val += kx * base_sc * sum_z_sin
                ay_val += p.mu0_em * kx * base_sc * g_sin
                bx_val += p.mu0_em * (-kx) * base_sc * g_kz_cos

            base_cc = ring_fac * wx_cx * wy_cy
            bz_val += p.mu0_em * kperp2 * base_cc * g_sin

    a_vec = np.array([ax_val, ay_val, 0.0], dtype=np.float64)
    b_vec = np.array([bx_val, by_val, bz_val], dtype=np.float64)
    j_vec = np.array([jx_val, jy_val, 0.0], dtype=np.float64)
    return a_vec, b_vec, j_vec


def _gaussian_1d_images(
    xi: float,
    xi0: float,
    sigma: float,
    length: float,
    even: bool,
    n_img: int = 4,
) -> tuple[float, float, float, float]:
    """Evaluate 1-D PEC method-of-images Gaussian `(g, g', g'', g''')` via direct real-space Ewald lattice sum."""
    g0 = g1 = g2 = g3 = 0.0
    inv_s2 = 1.0 / (sigma * sigma)
    sign_mirror = 1.0 if even else -1.0
    for n in range(-n_img, n_img + 1):
        shift = 2.0 * float(n) * length
        d_plus = xi - xi0 - shift
        e_plus = float(np.exp(-0.5 * d_plus * d_plus * inv_s2))
        p1 = -d_plus * inv_s2
        p2 = (d_plus * d_plus * inv_s2 - 1.0) * inv_s2
        p3 = -d_plus * inv_s2 * inv_s2 * (d_plus * d_plus * inv_s2 - 3.0)
        g0 += e_plus
        g1 += p1 * e_plus
        g2 += p2 * e_plus
        g3 += p3 * e_plus

        d_minus = xi + xi0 - shift
        e_minus = float(np.exp(-0.5 * d_minus * d_minus * inv_s2))
        m1 = -d_minus * inv_s2
        m2 = (d_minus * d_minus * inv_s2 - 1.0) * inv_s2
        m3 = -d_minus * inv_s2 * inv_s2 * (d_minus * d_minus * inv_s2 - 3.0)
        g0 += sign_mirror * e_minus
        g1 += sign_mirror * m1 * e_minus
        g2 += sign_mirror * m2 * e_minus
        g3 += sign_mirror * m3 * e_minus
    return g0, g1, g2, g3


def _c5_1d_profile(xi: float, xi0: float, w_half: float) -> tuple[float, float]:
    """Evaluate compactly supported `C^5` cosine-bell `(W_5((xi-xi0)/w), d/dxi W_5)`."""
    u = (xi - xi0) / w_half
    if abs(u) >= 1.0:
        return 0.0, 0.0
    c = float(np.cos(0.5 * np.pi * u))
    s = float(np.sin(0.5 * np.pi * u))
    val = c**6
    dval = -3.0 * (np.pi / w_half) * (c**5) * s
    return val, dval


def pec_cavity_coil_ewald_j_python(
    x: float,
    y: float,
    z: float,
    params: EmExactParams | None = None,
) -> np.ndarray:
    """Evaluate real-space PEC method-of-images (Poisson/Ewald dual) coil current density `J(x)`."""
    p = EmExactParams(geom_a=0.15, geom_b=0.12, geom_c=0.15) if params is None else params
    xt = x - p.cx
    yt = y - p.cy
    zt = z - p.cz
    lx, ly, lz = p.lx, p.ly, p.lz
    x0 = 0.5 * lx + p.gx
    y0 = 0.5 * ly + p.gy
    z0 = 0.5 * lz + p.gz

    if p.mode_id == CAVITY_COIL_COMPACT_C5:
        fx, dfx = _c5_1d_profile(xt, x0, p.geom_a * lx)
        fy, dfy = _c5_1d_profile(yt, y0, p.geom_a * ly)
        fz, _ = _c5_1d_profile(zt, z0, p.geom_c * lz)
        return np.array([p.amp * fx * dfy * fz, -p.amp * dfx * fy * fz, 0.0], dtype=np.float64)

    sigma_xy = p.geom_a
    sigma_z = p.geom_c if p.geom_c > 0.0 else p.geom_a
    gx0, gx1, gx2, gx3 = _gaussian_1d_images(xt, x0, sigma_xy, lx, even=True)
    gy0, gy1, gy2, gy3 = _gaussian_1d_images(yt, y0, sigma_xy, ly, even=True)
    gz0, _, _, _ = _gaussian_1d_images(zt, z0, sigma_z, lz, even=False)

    r_ring2 = (p.geom_b * p.geom_b) if p.mode_id == CAVITY_COIL_HOLLOW_TORUS else 0.0
    # Upsilon = I_0 * [gx0*gy0 - 0.5*r_ring^2 * (gx2*gy0 + gx0*gy2)] * gz0
    dups_dy = p.amp * (gx0 * gy1 - 0.5 * r_ring2 * (gx2 * gy1 + gx0 * gy3)) * gz0
    dups_dx = p.amp * (gx1 * gy0 - 0.5 * r_ring2 * (gx3 * gy0 + gx1 * gy2)) * gz0
    return np.array([dups_dy, -dups_dx, 0.0], dtype=np.float64)


def spherical_bessel_jy_miller(u: float, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(j_0..j_{n_max}, y_0..y_{n_max})` via rescaled Miller downward recurrence + stable upward Neumann."""
    jn = np.zeros(n_max + 1, dtype=np.float64)
    yn = np.zeros(n_max + 1, dtype=np.float64)

    m_top = n_max + MIE_PAD_N
    f_next = 0.0
    f_curr = 1.0
    for m in range(m_top, 0, -1):
        f_prev = ((2.0 * float(m) + 1.0) / u) * f_curr - f_next
        if m - 1 <= n_max:
            jn[m - 1] = f_prev
        f_next, f_curr = f_curr, f_prev
        if abs(f_curr) > 1.0e15:
            scale = 1.0e-15
            f_curr *= scale
            f_next *= scale
            lo = max(0, m - 1)
            if lo <= n_max:
                jn[lo : n_max + 1] *= scale

    su = float(np.sin(u))
    cu = float(np.cos(u))
    j0_ex = su / u
    j1_ex = (su / u - cu) / u
    s_fac = (j0_ex / jn[0]) if abs(j0_ex) >= abs(j1_ex) else (j1_ex / jn[1])
    jn *= s_fac

    yn[0] = -cu / u
    if n_max >= 1:
        yn[1] = (-cu / u - su) / u
    for n in range(1, n_max):
        yn[n + 1] = ((2.0 * float(n) + 1.0) / u) * yn[n] - yn[n - 1]
    return jn, yn


def mie_pec_phasor_python(
    x: float,
    y: float,
    z: float,
    params: EmExactParams | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3-D PEC sphere Mie complex phasors `(E_inc, B_inc, E_scat, B_scat)` (`exp(-i omega t)` convention).

    Parameters
    ----------
    x, y, z : float
        Cartesian evaluation coordinates.
    params : EmExactParams | None, optional
        Parameters (`geom_a` = sphere radius `R`, `omega_pe` = angular frequency `omega`, `c_light` = `c`,
        `amp` = incident electric amplitude `E_0`, `(cx, cy, cz)` = center, `(alpha_rot, beta_rot)` = wave frame).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Complex `(E_inc, B_inc, E_scat, B_scat)` vectors of shape `(3,)` in `complex128`.
    """
    p = EmExactParams() if params is None else params
    e1, e2, e3 = em_frame_3d(p.alpha_rot, p.beta_rot)
    dvec = np.array([x - p.cx, y - p.cy, z - p.cz], dtype=np.float64)
    xl = float(np.dot(dvec, e1))
    yl = float(np.dot(dvec, e2))
    zl = float(np.dot(dvec, e3))

    k_wave = p.omega_pe / p.c_light
    e0 = p.amp
    phase_inc = np.exp(1j * k_wave * zl)
    e_inc = (e0 * phase_inc) * e1.astype(np.complex128)
    b_inc = ((e0 / p.c_light) * phase_inc) * e2.astype(np.complex128)

    r_rad = float(np.sqrt(xl * xl + yl * yl + zl * zl))
    a_sph = p.geom_a
    if r_rad < a_sph * (1.0 - 1.0e-14):
        return e_inc, b_inc, -e_inc, -b_inc

    x_size = k_wave * a_sph
    rho = k_wave * r_rad
    n_stop = min(MIE_MAX_N, max(36, int(np.ceil(x_size + 5.5 * (x_size ** (1.0 / 3.0)) + 26.0))))

    mu = max(-1.0, min(1.0, zl / r_rad))
    st = float(np.sqrt(max(0.0, 1.0 - mu * mu)))
    phi = float(np.arctan2(yl, xl)) if st > 1.0e-14 else 0.0
    cp = float(np.cos(phi))
    sp = float(np.sin(phi))

    ja, ya = spherical_bessel_jy_miller(x_size, n_stop)
    jr, yr = spherical_bessel_jy_miller(rho, n_stop)

    pi_nm1 = 0.0
    pi_n = 1.0
    er_s = et_s = ep_s = 0.0j
    br_s = bt_s = bp_s = 0.0j

    for n in range(1, n_stop + 1):
        fn = float(n)
        if n >= 2:
            pi_next = ((2.0 * fn - 1.0) / (fn - 1.0)) * mu * pi_n - (fn / (fn - 1.0)) * pi_nm1
            pi_nm1, pi_n = pi_n, pi_next
        tau_n = fn * mu * pi_n - (fn + 1.0) * pi_nm1

        # [u f_n(u)]' = u f_{n-1}(u) - n f_n(u)
        psi_a = x_size * ja[n]
        dpsi_a = x_size * ja[n - 1] - fn * ja[n]
        xi_a = complex(x_size * ja[n], x_size * ya[n])
        dxi_a = complex(x_size * ja[n - 1] - fn * ja[n], x_size * ya[n - 1] - fn * ya[n])

        an = dpsi_a / dxi_a
        bn = psi_a / xi_a

        h1_r = complex(jr[n], yr[n])
        dh1_over_rho = complex(jr[n - 1] - (fn / rho) * jr[n], yr[n - 1] - (fn / rho) * yr[n])

        # i^n cycle: 1 -> i, 2 -> -1, 3 -> -i, 0 -> +1
        i_pow = (1j) ** (n % 4)
        en = i_pow * (2.0 * fn + 1.0) / (fn * (fn + 1.0))

        mo_t = cp * pi_n * h1_r
        mo_p = -sp * tau_n * h1_r
        me_t = -sp * pi_n * h1_r
        me_p = -cp * tau_n * h1_r

        ne_r = cp * fn * (fn + 1.0) * st * pi_n * (h1_r / rho)
        ne_t = cp * tau_n * dh1_over_rho
        ne_p = -sp * pi_n * dh1_over_rho

        no_r = sp * fn * (fn + 1.0) * st * pi_n * (h1_r / rho)
        no_t = sp * tau_n * dh1_over_rho
        no_p = cp * pi_n * dh1_over_rho

        er_s += e0 * en * (1j * an * ne_r)
        et_s += e0 * en * (1j * an * ne_t - bn * mo_t)
        ep_s += e0 * en * (1j * an * ne_p - bn * mo_p)

        br_s += (e0 / p.c_light) * en * (1j * bn * no_r)
        bt_s += (e0 / p.c_light) * en * (an * me_t + 1j * bn * no_t)
        bp_s += (e0 / p.c_light) * en * (an * me_p + 1j * bn * no_p)

    er_local = st * cp * e1 + st * sp * e2 + mu * e3
    et_local = mu * cp * e1 + mu * sp * e2 - st * e3
    ep_local = -sp * e1 + cp * e2

    e_scat = er_s * er_local + et_s * et_local + ep_s * ep_local
    b_scat = br_s * er_local + bt_s * et_local + bp_s * ep_local
    return e_inc, b_inc, e_scat, b_scat


def mie_pec_state_python(
    x: float,
    y: float,
    z: float,
    t: float,
    params: EmExactParams | None = None,
) -> np.ndarray:
    """Return PRISM 6-component Maxwell conservative state `q = (Dx, Dy, Dz, Bx, By, Bz)` at time `t`."""
    p = EmExactParams() if params is None else params
    e_inc, b_inc, e_scat, b_scat = mie_pec_phasor_python(x, y, z, p)
    time_fac = np.exp(-1j * p.omega_pe * t)
    e_tot = np.real((e_inc + e_scat) * time_fac)
    b_tot = np.real((b_inc + b_scat) * time_fac)
    q = np.zeros(6, dtype=np.float64)
    q[0:3] = p.eps0 * e_tot
    q[3:6] = b_tot
    return q


def render_em_exact_module() -> str:
    """Render deterministic `src/lib/amos_em_exact.F90` for `scripts/gen_amos.py`."""
    lines: list[str] = [
        "!< AMOS, exact device-callable elliptic-integral coils, PEC-cavity Green's coils, and 3-D PEC Mie kernels.",
        "!<",
        "!< AUTO-GENERATED BY `scripts/gen_amos.py` (`amos_vv.exact.em_coils_mie`). DO NOT EDIT BY HAND.",
        "module amos_em_exact",
        "!< Exact electromagnetic coil and 3-D vector-spherical-harmonic Mie scattering oracles for PRISM.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_PI, AMOS_HALF_PI, AMOS_TWO_PI, &",
        "                                 AMOS_GL4_NODES, AMOS_GL4_WEIGHTS, &",
        "                                 AMOS_IM_DX, AMOS_IM_DY, AMOS_IM_DZ, &",
        "                                 AMOS_IM_BX, AMOS_IM_BY, AMOS_IM_BZ, AMOS_NV_MAXWELL, &",
        "                                 amos_params_t",
        "implicit none",
        "private",
        "",
        "public :: AMOS_CAVITY_COIL_GAUSSIAN, AMOS_CAVITY_COIL_HOLLOW_TORUS, AMOS_CAVITY_COIL_COMPACT_C5",
        "public :: AMOS_PEC_CAVITY_M_MAX, AMOS_MIE_MAX_N",
        "public :: amos_em_frame_3d, amos_ellipke",
        "public :: amos_em_circular_loop_ab, amos_em_circular_loop_cell_avg",
        "public :: amos_em_pec_cavity_coil_abj, amos_em_pec_cavity_coil_ewald_j",
        "public :: amos_em_pec_cavity_coil_state, amos_em_pec_cavity_coil_cell_avg",
        "public :: amos_spherical_bessel_jy, amos_em_mie_pec_phasor, amos_em_mie_pec_state",
        "",
        f"integer(I4P), parameter :: AMOS_CAVITY_COIL_GAUSSIAN     = {CAVITY_COIL_GAUSSIAN}_I4P !< Gaussian coil.",
        f"integer(I4P), parameter :: AMOS_CAVITY_COIL_HOLLOW_TORUS = {CAVITY_COIL_HOLLOW_TORUS}_I4P !< Hollow torus.",
        f"integer(I4P), parameter :: AMOS_CAVITY_COIL_COMPACT_C5   = {CAVITY_COIL_COMPACT_C5}_I4P !< Compact C^5 bell.",
        f"integer(I4P), parameter :: AMOS_PEC_CAVITY_M_MAX         = {PEC_CAVITY_M_MAX}_I4P !< PEC modal cutoff.",
        f"integer(I4P), parameter :: AMOS_MIE_MAX_N                = {MIE_MAX_N}_I4P !< Max Mie multipole order.",
        f"integer(I4P), parameter :: AMOS_MIE_PAD_N                = {MIE_PAD_N}_I4P !< Miller downward seed padding.",
        "",
        "contains",
        "   pure subroutine amos_em_frame_3d(alpha_rot, beta_rot, e1, e2, e3)",
        "   !< Build branch-free right-handed orthonormal triad `(e1, e2, e3)` reducing to `(x, y, z)` at `(0, 0)`.",
        "   real(R_P), intent(in)  :: alpha_rot, beta_rot",
        "   real(R_P), intent(out) :: e1(3), e2(3), e3(3)",
        "   real(R_P)              :: ca, sa, cb, sb",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   ca    = cos(alpha_rot)",
        "   sa    = sin(alpha_rot)",
        "   cb    = cos(beta_rot)",
        "   sb    = sin(beta_rot)",
        "   e1(1) = cb * ca",
        "   e1(2) = cb * sa",
        "   e1(3) = -sb",
        "   e2(1) = -sa",
        "   e2(2) = ca",
        "   e2(3) = 0.0_R_P",
        "   e3(1) = sb * ca",
        "   e3(2) = sb * sa",
        "   e3(3) = cb",
        "   endsubroutine amos_em_frame_3d",
        "",
        "   pure subroutine amos_ellipke(m, one_minus_m, k_val, e_val)",
        "   !< Evaluate complete elliptic integrals `(K(m), E(m))` via zero-cancellation 14-step AGM.",
        "   real(R_P), intent(in)  :: m, one_minus_m",
        "   real(R_P), intent(out) :: k_val, e_val",
        "   real(R_P)              :: m_c, om_c, a, b, a_next, b_next, c_next, c2, s, w",
        "   integer(I4P)           :: it",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   m_c  = max(0.0_R_P, m)",
        "   om_c = max(tiny(1.0_R_P), one_minus_m)",
        "   a    = 1.0_R_P",
        "   b    = sqrt(om_c)",
        "   c2   = m_c",
        "   s    = 0.5_R_P * m_c",
        "   w    = 0.5_R_P",
        "   do it = 1_I4P, 14_I4P",
        "      a_next = 0.5_R_P * (a + b)",
        "      b_next = sqrt(a * b)",
        "      c_next = c2 / (4.0_R_P * a_next)",
        "      c2     = c_next * c_next",
        "      w      = 2.0_R_P * w",
        "      s      = s + w * c2",
        "      a      = a_next",
        "      b      = b_next",
        "   enddo",
        "   k_val = AMOS_HALF_PI / a",
        "   e_val = k_val * (1.0_R_P - s)",
        "   endsubroutine amos_ellipke",
        "",
        "   pure subroutine amos_em_circular_loop_ab(x, y, z, params, a_vec, b_vec)",
        "   !< Evaluate exact off-axis circular filament loop `(A(x), B(x))` with axis-regularized small-`m` series.",
        "   real(R_P),           intent(in)  :: x, y, z",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: a_vec(3), b_vec(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), dx, dy, dz, x1, x2, zeta",
        "   real(R_P)                        :: a_rad, rho2, rho, q_big, d2, m_par, om_par, sqrt_q, mu_i_pi",
        "   real(R_P)                        :: k_val, e_val, phi_m, psi_m, a_nm1, a_n, m_pow_phi, m_pow_psi",
        "   real(R_P)                        :: fn, a_over_rho, brho_over_rho, b_zeta",
        "   integer(I4P)                     :: n_idx, c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   dx   = x - params%cx",
        "   dy   = y - params%cy",
        "   dz   = z - params%cz",
        "   x1   = dx * e1(1) + dy * e1(2) + dz * e1(3)",
        "   x2   = dx * e2(1) + dy * e2(2) + dz * e2(3)",
        "   zeta = dx * e3(1) + dy * e3(2) + dz * e3(3)",
        "   a_rad  = params%geom_a",
        "   rho2   = x1 * x1 + x2 * x2",
        "   rho    = sqrt(rho2)",
        "   q_big  = (a_rad + rho) * (a_rad + rho) + zeta * zeta",
        "   d2     = (a_rad - rho) * (a_rad - rho) + zeta * zeta",
        "   m_par  = (4.0_R_P * a_rad * rho) / q_big",
        "   om_par = d2 / q_big",
        "   call amos_ellipke(m_par, om_par, k_val, e_val)",
        "   if (m_par <= 0.05_R_P) then",
        "      a_nm1     = 0.25_R_P",
        "      phi_m     = 0.5_R_P * a_nm1",
        "      psi_m     = 0.0_R_P",
        "      m_pow_phi = 1.0_R_P",
        "      m_pow_psi = 1.0_R_P",
        "      do n_idx = 2_I4P, 28_I4P",
        "         fn        = real(n_idx, R_P)",
        "         a_n       = a_nm1 * ((2.0_R_P * fn - 1.0_R_P) * (2.0_R_P * fn - 1.0_R_P)) / (4.0_R_P * fn * fn)",
        "         m_pow_phi = m_pow_phi * m_par",
        "         phi_m     = phi_m + a_n * (fn / (fn + 1.0_R_P)) * m_pow_phi",
        "         psi_m     = psi_m + a_nm1 * (3.0_R_P * (fn - 1.0_R_P)) / &",
        "                     (2.0_R_P * fn * (2.0_R_P * fn - 3.0_R_P)) * m_pow_psi",
        "         m_pow_psi = m_pow_psi * m_par",
        "         a_nm1     = a_n",
        "      enddo",
        "      phi_m = AMOS_HALF_PI * phi_m",
        "      psi_m = AMOS_HALF_PI * psi_m",
        "   else",
        "      phi_m = ((2.0_R_P - m_par) * k_val - 2.0_R_P * e_val) / (m_par * m_par)",
        "      psi_m = ((1.0_R_P - 0.5_R_P * m_par) * e_val - om_par * k_val) / (m_par * m_par)",
        "   endif",
        "   sqrt_q        = sqrt(q_big)",
        "   mu_i_pi       = (params%mu0_em * params%amp) / AMOS_PI",
        "   a_over_rho    = (4.0_R_P * mu_i_pi * a_rad * a_rad / (q_big * sqrt_q)) * phi_m",
        "   brho_over_rho = (8.0_R_P * mu_i_pi * a_rad * a_rad * zeta / (q_big * q_big * sqrt_q * om_par)) * psi_m",
        "   b_zeta        = (0.5_R_P * mu_i_pi / sqrt_q) * &",
        "                   (k_val + ((a_rad * a_rad - rho2 - zeta * zeta) / d2) * e_val)",
        "   do c = 1_I4P, 3_I4P",
        "      a_vec(c) = a_over_rho * (-x2 * e1(c) + x1 * e2(c))",
        "      b_vec(c) = brho_over_rho * (x1 * e1(c) + x2 * e2(c)) + b_zeta * e3(c)",
        "   enddo",
        "   endsubroutine amos_em_circular_loop_ab",
        "",
        "   pure subroutine amos_em_circular_loop_cell_avg(xc, yc, zc, dx, dy, dz, params, b_avg)",
        "   !< Compute 64-point 3-D Gauss-Legendre cell-averaged magnetic induction `b_avg(3)` of a circular loop.",
        "   real(R_P),           intent(in)  :: xc, yc, zc, dx, dy, dz",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: b_avg(3)",
        "   real(R_P)                        :: xg, yg, zg, wx, wy, wz, w3, a_loc(3), b_loc(3)",
        "   integer(I4P)                     :: i, j, k, c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   do c = 1_I4P, 3_I4P",
        "      b_avg(c) = 0.0_R_P",
        "   enddo",
        "   do k = 1_I4P, 4_I4P",
        "      zg = zc + 0.5_R_P * dz * AMOS_GL4_NODES(k)",
        "      wz = 0.5_R_P * AMOS_GL4_WEIGHTS(k)",
        "      do j = 1_I4P, 4_I4P",
        "         yg = yc + 0.5_R_P * dy * AMOS_GL4_NODES(j)",
        "         wy = 0.5_R_P * AMOS_GL4_WEIGHTS(j)",
        "         do i = 1_I4P, 4_I4P",
        "            xg = xc + 0.5_R_P * dx * AMOS_GL4_NODES(i)",
        "            wx = 0.5_R_P * AMOS_GL4_WEIGHTS(i)",
        "            w3 = wx * wy * wz",
        "            call amos_em_circular_loop_ab(xg, yg, zg, params, a_loc, b_loc)",
        "            do c = 1_I4P, 3_I4P",
        "               b_avg(c) = b_avg(c) + w3 * b_loc(c)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_em_circular_loop_cell_avg",
        "",
        "   pure function sinc_rad(u) result(val)",
        "   !< Evaluate `sin(u) / u` cleanly across `u = 0`.",
        "   real(R_P), intent(in) :: u",
        "   real(R_P)             :: val, u2",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   if (abs(u) <= 1.0e-3_R_P) then",
        "      u2  = u * u",
        "      val = 1.0_R_P - u2 / 6.0_R_P + (u2 * u2) / 120.0_R_P - &",
        "            (u2 * u2 * u2) / 5040.0_R_P + (u2 * u2 * u2 * u2) / 362880.0_R_P",
        "   else",
        "      val = sin(u) / u",
        "   endif",
        "   endfunction sinc_rad",
        "",
        "   pure function c5_bell_kernel_integral(eta) result(val)",
        "   !< Evaluate `int_{-1}^{1} cos^6(pi u / 2) cos(eta u) du` without removable poles.",
        "   real(R_P), intent(in) :: eta",
        "   real(R_P)             :: val",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   val = (1.0_R_P / 32.0_R_P) * ( &",
        "      20.0_R_P * sinc_rad(eta) + &",
        "      15.0_R_P * (sinc_rad(eta - AMOS_PI) + sinc_rad(eta + AMOS_PI)) + &",
        "       6.0_R_P * (sinc_rad(eta - AMOS_TWO_PI) + sinc_rad(eta + AMOS_TWO_PI)) + &",
        "                 (sinc_rad(eta - 3.0_R_P * AMOS_PI) + sinc_rad(eta + 3.0_R_P * AMOS_PI)))",
        "   endfunction c5_bell_kernel_integral",
        "",
        "   pure subroutine amos_em_pec_cavity_coil_abj(x, y, z, params, a_vec, b_vec, j_vec)",
        "   !< Evaluate exact 3-D rectangular PEC-cavity modal Green's volumetric coil `(A(x), B(x), J(x))`.",
        "   real(R_P),           intent(in)  :: x, y, z",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: a_vec(3), b_vec(3), j_vec(3)",
        "   real(R_P)                        :: xt, yt, zt, lx, ly, lz, x0, y0, z0",
        "   real(R_P)                        :: sigma_xy, sigma_z, s2pi_xy, s2pi_z, whx, why, whz",
        "   real(R_P)                        :: wx(0:AMOS_PEC_CAVITY_M_MAX), wy(0:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: wz(1:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: cx_a(0:AMOS_PEC_CAVITY_M_MAX), sx_a(0:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: cy_a(0:AMOS_PEC_CAVITY_M_MAX), sy_a(0:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: cz_a(1:AMOS_PEC_CAVITY_M_MAX), sz_a(1:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: kx_a(0:AMOS_PEC_CAVITY_M_MAX), ky_a(0:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: kz_a(1:AMOS_PEC_CAVITY_M_MAX)",
        "   real(R_P)                        :: fm, eps_m, kx, ky, kz, kx2, ky2, kperp2, r_ring2, ring_fac",
        "   real(R_P)                        :: sum_z_sin, g_sin, g_kz_cos, inv_k2",
        "   real(R_P)                        :: wx_cx, wx_sx, wy_cy, wy_sy, base_cs, base_sc, base_cc",
        "   integer(I4P)                     :: m, mx, my, mz",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   xt = x - params%cx",
        "   yt = y - params%cy",
        "   zt = z - params%cz",
        "   lx = params%lx",
        "   ly = params%ly",
        "   lz = params%lz",
        "   x0 = 0.5_R_P * lx + params%gx",
        "   y0 = 0.5_R_P * ly + params%gy",
        "   z0 = 0.5_R_P * lz + params%gz",
        "   sigma_xy = params%geom_a",
        "   if (params%geom_c > 0.0_R_P) then",
        "      sigma_z = params%geom_c",
        "   else",
        "      sigma_z = params%geom_a",
        "   endif",
        "   s2pi_xy   = sqrt(AMOS_TWO_PI) * sigma_xy",
        "   s2pi_z    = sqrt(AMOS_TWO_PI) * sigma_z",
        "   whx       = params%geom_a * lx",
        "   why       = params%geom_a * ly",
        "   whz       = sigma_z * lz",
        "   sum_z_sin = 0.0_R_P",
        "   do m = 0_I4P, AMOS_PEC_CAVITY_M_MAX",
        "      fm = real(m, R_P)",
        "      if (m == 0_I4P) then",
        "         eps_m = 1.0_R_P",
        "      else",
        "         eps_m = 2.0_R_P",
        "      endif",
        "      kx       = (fm * AMOS_PI) / lx",
        "      ky       = (fm * AMOS_PI) / ly",
        "      kx_a(m)  = kx",
        "      ky_a(m)  = ky",
        "      cx_a(m)  = cos(kx * xt)",
        "      sx_a(m)  = sin(kx * xt)",
        "      cy_a(m)  = cos(ky * yt)",
        "      sy_a(m)  = sin(ky * yt)",
        "      if (params%mode_id == AMOS_CAVITY_COIL_COMPACT_C5) then",
        "         wx(m) = (eps_m * whx / lx) * cos(kx * x0) * c5_bell_kernel_integral(kx * whx)",
        "         wy(m) = (eps_m * why / ly) * cos(ky * y0) * c5_bell_kernel_integral(ky * why)",
        "      else",
        "         wx(m) = (eps_m * s2pi_xy / lx) * cos(kx * x0) * exp(-0.5_R_P * (kx * sigma_xy) * (kx * sigma_xy))",
        "         wy(m) = (eps_m * s2pi_xy / ly) * cos(ky * y0) * exp(-0.5_R_P * (ky * sigma_xy) * (ky * sigma_xy))",
        "      endif",
        "   enddo",
        "   do m = 1_I4P, AMOS_PEC_CAVITY_M_MAX",
        "      fm      = real(m, R_P)",
        "      kz      = (fm * AMOS_PI) / lz",
        "      kz_a(m) = kz",
        "      cz_a(m) = cos(kz * zt)",
        "      sz_a(m) = sin(kz * zt)",
        "      if (params%mode_id == AMOS_CAVITY_COIL_COMPACT_C5) then",
        "         wz(m) = (2.0_R_P * whz / lz) * sin(kz * z0) * c5_bell_kernel_integral(kz * whz)",
        "      else",
        "         wz(m) = (2.0_R_P * s2pi_z / lz) * sin(kz * z0) * exp(-0.5_R_P * (kz * sigma_z) * (kz * sigma_z))",
        "      endif",
        "      sum_z_sin = sum_z_sin + wz(m) * sz_a(m)",
        "   enddo",
        "   if (params%mode_id == AMOS_CAVITY_COIL_HOLLOW_TORUS) then",
        "      r_ring2 = params%geom_b * params%geom_b",
        "   else",
        "      r_ring2 = 0.0_R_P",
        "   endif",
        "   a_vec(1) = 0.0_R_P ; a_vec(2) = 0.0_R_P ; a_vec(3) = 0.0_R_P",
        "   b_vec(1) = 0.0_R_P ; b_vec(2) = 0.0_R_P ; b_vec(3) = 0.0_R_P",
        "   j_vec(1) = 0.0_R_P ; j_vec(2) = 0.0_R_P ; j_vec(3) = 0.0_R_P",
        "   do mx = 0_I4P, AMOS_PEC_CAVITY_M_MAX",
        "      kx    = kx_a(mx)",
        "      kx2   = kx * kx",
        "      wx_cx = wx(mx) * cx_a(mx)",
        "      wx_sx = wx(mx) * sx_a(mx)",
        "      do my = 0_I4P, AMOS_PEC_CAVITY_M_MAX",
        "         if (mx == 0_I4P .and. my == 0_I4P) cycle",
        "         ky       = ky_a(my)",
        "         ky2      = ky * ky",
        "         kperp2   = kx2 + ky2",
        "         ring_fac = params%amp * (1.0_R_P + 0.5_R_P * r_ring2 * kperp2)",
        "         g_sin    = 0.0_R_P",
        "         g_kz_cos = 0.0_R_P",
        "         do mz = 1_I4P, AMOS_PEC_CAVITY_M_MAX",
        "            kz       = kz_a(mz)",
        "            inv_k2   = 1.0_R_P / (kperp2 + kz * kz)",
        "            g_sin    = g_sin + wz(mz) * inv_k2 * sz_a(mz)",
        "            g_kz_cos = g_kz_cos + wz(mz) * kz * inv_k2 * cz_a(mz)",
        "         enddo",
        "         wy_cy = wy(my) * cy_a(my)",
        "         wy_sy = wy(my) * sy_a(my)",
        "         if (my >= 1_I4P) then",
        "            base_cs  = ring_fac * wx_cx * wy_sy",
        "            j_vec(1) = j_vec(1) - ky * base_cs * sum_z_sin",
        "            a_vec(1) = a_vec(1) - params%mu0_em * ky * base_cs * g_sin",
        "            b_vec(2) = b_vec(2) - params%mu0_em * ky * base_cs * g_kz_cos",
        "         endif",
        "         if (mx >= 1_I4P) then",
        "            base_sc  = ring_fac * wx_sx * wy_cy",
        "            j_vec(2) = j_vec(2) + kx * base_sc * sum_z_sin",
        "            a_vec(2) = a_vec(2) + params%mu0_em * kx * base_sc * g_sin",
        "            b_vec(1) = b_vec(1) - params%mu0_em * kx * base_sc * g_kz_cos",
        "         endif",
        "         base_cc  = ring_fac * wx_cx * wy_cy",
        "         b_vec(3) = b_vec(3) + params%mu0_em * kperp2 * base_cc * g_sin",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_em_pec_cavity_coil_abj",
        "",
        "   pure subroutine gaussian_1d_images(xi, xi0, sigma, length, is_even, g0, g1, g2, g3)",
        "   !< Evaluate 1-D PEC method-of-images Gaussian `(g, g', g'', g''')` over `n = -4..4` images.",
        "   real(R_P), intent(in)  :: xi, xi0, sigma, length",
        "   logical,   intent(in)  :: is_even",
        "   real(R_P), intent(out) :: g0, g1, g2, g3",
        "   real(R_P)              :: inv_s2, sgn, shift, dp, ep, p1, p2, p3, dm, em, m1, m2, m3",
        "   integer(I4P)           :: n",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   g0     = 0.0_R_P ; g1 = 0.0_R_P ; g2 = 0.0_R_P ; g3 = 0.0_R_P",
        "   inv_s2 = 1.0_R_P / (sigma * sigma)",
        "   if (is_even) then",
        "      sgn = 1.0_R_P",
        "   else",
        "      sgn = -1.0_R_P",
        "   endif",
        "   do n = -4_I4P, 4_I4P",
        "      shift = 2.0_R_P * real(n, R_P) * length",
        "      dp    = xi - xi0 - shift",
        "      ep    = exp(-0.5_R_P * dp * dp * inv_s2)",
        "      p1    = -dp * inv_s2",
        "      p2    = (dp * dp * inv_s2 - 1.0_R_P) * inv_s2",
        "      p3    = -dp * inv_s2 * inv_s2 * (dp * dp * inv_s2 - 3.0_R_P)",
        "      g0    = g0 + ep",
        "      g1    = g1 + p1 * ep",
        "      g2    = g2 + p2 * ep",
        "      g3    = g3 + p3 * ep",
        "      dm    = xi + xi0 - shift",
        "      em    = exp(-0.5_R_P * dm * dm * inv_s2)",
        "      m1    = -dm * inv_s2",
        "      m2    = (dm * dm * inv_s2 - 1.0_R_P) * inv_s2",
        "      m3    = -dm * inv_s2 * inv_s2 * (dm * dm * inv_s2 - 3.0_R_P)",
        "      g0    = g0 + sgn * em",
        "      g1    = g1 + sgn * m1 * em",
        "      g2    = g2 + sgn * m2 * em",
        "      g3    = g3 + sgn * m3 * em",
        "   enddo",
        "   endsubroutine gaussian_1d_images",
        "",
        "   pure subroutine c5_1d_profile(xi, xi0, w_half, val, dval)",
        "   !< Evaluate compactly supported `C^5` cosine-bell `(W_5, dW_5/dxi)`.",
        "   real(R_P), intent(in)  :: xi, xi0, w_half",
        "   real(R_P), intent(out) :: val, dval",
        "   real(R_P)              :: u, c, s, c2, c5",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   u = (xi - xi0) / w_half",
        "   if (abs(u) >= 1.0_R_P) then",
        "      val  = 0.0_R_P",
        "      dval = 0.0_R_P",
        "   else",
        "      c    = cos(AMOS_HALF_PI * u)",
        "      s    = sin(AMOS_HALF_PI * u)",
        "      c2   = c * c",
        "      c5   = c2 * c2 * c",
        "      val  = c5 * c",
        "      dval = -3.0_R_P * (AMOS_PI / w_half) * c5 * s",
        "   endif",
        "   endsubroutine c5_1d_profile",
        "",
        "   pure subroutine amos_em_pec_cavity_coil_ewald_j(x, y, z, params, j_ewald)",
        "   !< Evaluate real-space PEC method-of-images (Poisson/Ewald dual) coil current density `J(x)`.",
        "   real(R_P),           intent(in)  :: x, y, z",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: j_ewald(3)",
        "   real(R_P)                        :: xt, yt, zt, lx, ly, lz, x0, y0, z0, sigma_xy, sigma_z, r_ring2",
        "   real(R_P)                        :: fx, dfx, fy, dfy, fz, dfz",
        "   real(R_P)                        :: gx0, gx1, gx2, gx3, gy0, gy1, gy2, gy3, gz0, gz1, gz2, gz3",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   xt = x - params%cx",
        "   yt = y - params%cy",
        "   zt = z - params%cz",
        "   lx = params%lx",
        "   ly = params%ly",
        "   lz = params%lz",
        "   x0 = 0.5_R_P * lx + params%gx",
        "   y0 = 0.5_R_P * ly + params%gy",
        "   z0 = 0.5_R_P * lz + params%gz",
        "   if (params%geom_c > 0.0_R_P) then",
        "      sigma_z = params%geom_c",
        "   else",
        "      sigma_z = params%geom_a",
        "   endif",
        "   if (params%mode_id == AMOS_CAVITY_COIL_COMPACT_C5) then",
        "      call c5_1d_profile(xt, x0, params%geom_a * lx, fx, dfx)",
        "      call c5_1d_profile(yt, y0, params%geom_a * ly, fy, dfy)",
        "      call c5_1d_profile(zt, z0, sigma_z * lz, fz, dfz)",
        "      j_ewald(1) = params%amp * fx * dfy * fz",
        "      j_ewald(2) = -params%amp * dfx * fy * fz",
        "      j_ewald(3) = 0.0_R_P",
        "      return",
        "   endif",
        "   sigma_xy = params%geom_a",
        "   call gaussian_1d_images(xt, x0, sigma_xy, lx, .true., gx0, gx1, gx2, gx3)",
        "   call gaussian_1d_images(yt, y0, sigma_xy, ly, .true., gy0, gy1, gy2, gy3)",
        "   call gaussian_1d_images(zt, z0, sigma_z, lz, .false., gz0, gz1, gz2, gz3)",
        "   if (params%mode_id == AMOS_CAVITY_COIL_HOLLOW_TORUS) then",
        "      r_ring2 = params%geom_b * params%geom_b",
        "   else",
        "      r_ring2 = 0.0_R_P",
        "   endif",
        "   j_ewald(1) = params%amp * (gx0 * gy1 - 0.5_R_P * r_ring2 * (gx2 * gy1 + gx0 * gy3)) * gz0",
        "   j_ewald(2) = -params%amp * (gx1 * gy0 - 0.5_R_P * r_ring2 * (gx3 * gy0 + gx1 * gy2)) * gz0",
        "   j_ewald(3) = 0.0_R_P",
        "   endsubroutine amos_em_pec_cavity_coil_ewald_j",
        "",
        "   pure subroutine amos_em_pec_cavity_coil_state(x, y, z, params, q)",
        "   !< Return magnetostatic PRISM 6-component state `q = (0, 0, 0, Bx, By, Bz)` of the PEC-cavity coil.",
        "   real(R_P),           intent(in)  :: x, y, z",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MAXWELL)",
        "   real(R_P)                        :: a_loc(3), b_loc(3), j_loc(3)",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_pec_cavity_coil_abj(x, y, z, params, a_loc, b_loc, j_loc)",
        "   q(AMOS_IM_DX) = 0.0_R_P",
        "   q(AMOS_IM_DY) = 0.0_R_P",
        "   q(AMOS_IM_DZ) = 0.0_R_P",
        "   q(AMOS_IM_BX) = b_loc(1)",
        "   q(AMOS_IM_BY) = b_loc(2)",
        "   q(AMOS_IM_BZ) = b_loc(3)",
        "   endsubroutine amos_em_pec_cavity_coil_state",
        "",
        "   pure subroutine amos_em_pec_cavity_coil_cell_avg(xc, yc, zc, dx, dy, dz, params, q_avg)",
        "   !< Compute 64-point 3-D Gauss-Legendre cell-averaged Maxwell state `q_avg(6)` of the PEC-cavity coil.",
        "   real(R_P),           intent(in)  :: xc, yc, zc, dx, dy, dz",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_MAXWELL)",
        "   real(R_P)                        :: xg, yg, zg, wx, wy, wz, w3, q_loc(AMOS_NV_MAXWELL)",
        "   integer(I4P)                     :: i, j, k, c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   do c = 1_I4P, AMOS_NV_MAXWELL",
        "      q_avg(c) = 0.0_R_P",
        "   enddo",
        "   do k = 1_I4P, 4_I4P",
        "      zg = zc + 0.5_R_P * dz * AMOS_GL4_NODES(k)",
        "      wz = 0.5_R_P * AMOS_GL4_WEIGHTS(k)",
        "      do j = 1_I4P, 4_I4P",
        "         yg = yc + 0.5_R_P * dy * AMOS_GL4_NODES(j)",
        "         wy = 0.5_R_P * AMOS_GL4_WEIGHTS(j)",
        "         do i = 1_I4P, 4_I4P",
        "            xg = xc + 0.5_R_P * dx * AMOS_GL4_NODES(i)",
        "            wx = 0.5_R_P * AMOS_GL4_WEIGHTS(i)",
        "            w3 = wx * wy * wz",
        "            call amos_em_pec_cavity_coil_state(xg, yg, zg, params, q_loc)",
        "            do c = 1_I4P, AMOS_NV_MAXWELL",
        "               q_avg(c) = q_avg(c) + w3 * q_loc(c)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_em_pec_cavity_coil_cell_avg",
        "",
        "   pure subroutine amos_spherical_bessel_jy(u, n_stop, jn, yn)",
        "   !< Compute `(j_0..j_{n_stop}, y_0..y_{n_stop})` via rescaled Miller downward recurrence.",
        "   real(R_P),    intent(in)  :: u",
        "   integer(I4P), intent(in)  :: n_stop",
        "   real(R_P),    intent(out) :: jn(0:AMOS_MIE_MAX_N), yn(0:AMOS_MIE_MAX_N)",
        "   real(R_P)                 :: f_next, f_curr, f_prev, su, cu, j0_ex, j1_ex, s_fac, scale",
        "   integer(I4P)              :: m_top, m, n, n_cap, lo, idx",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   n_cap = min(AMOS_MIE_MAX_N, max(1_I4P, n_stop))",
        "   do idx = 0_I4P, AMOS_MIE_MAX_N",
        "      jn(idx) = 0.0_R_P",
        "      yn(idx) = 0.0_R_P",
        "   enddo",
        "   m_top  = n_cap + AMOS_MIE_PAD_N",
        "   f_next = 0.0_R_P",
        "   f_curr = 1.0_R_P",
        "   do m = m_top, 1_I4P, -1_I4P",
        "      f_prev = ((2.0_R_P * real(m, R_P) + 1.0_R_P) / u) * f_curr - f_next",
        "      if (m - 1_I4P <= n_cap) then",
        "         jn(m - 1_I4P) = f_prev",
        "      endif",
        "      f_next = f_curr",
        "      f_curr = f_prev",
        "      if (abs(f_curr) > 1.0e15_R_P) then",
        "         scale  = 1.0e-15_R_P",
        "         f_curr = f_curr * scale",
        "         f_next = f_next * scale",
        "         lo     = max(0_I4P, m - 1_I4P)",
        "         do idx = lo, n_cap",
        "            jn(idx) = jn(idx) * scale",
        "         enddo",
        "      endif",
        "   enddo",
        "   su    = sin(u)",
        "   cu    = cos(u)",
        "   j0_ex = su / u",
        "   j1_ex = (su / u - cu) / u",
        "   if (abs(j0_ex) >= abs(j1_ex)) then",
        "      s_fac = j0_ex / jn(0)",
        "   else",
        "      s_fac = j1_ex / jn(1)",
        "   endif",
        "   do idx = 0_I4P, n_cap",
        "      jn(idx) = jn(idx) * s_fac",
        "   enddo",
        "   yn(0) = -cu / u",
        "   yn(1) = (-cu / u - su) / u",
        "   do n = 1_I4P, n_cap - 1_I4P",
        "      yn(n + 1_I4P) = ((2.0_R_P * real(n, R_P) + 1.0_R_P) / u) * yn(n) - yn(n - 1_I4P)",
        "   enddo",
        "   endsubroutine amos_spherical_bessel_jy",
        "",
        "   pure subroutine cmul(ar, ai, br, bi, cr, ci)",
        "   !< Multiply two scalar complex pairs `(ar + i ai) * (br + i bi)` without complex temporaries.",
        "   real(R_P), intent(in)  :: ar, ai, br, bi",
        "   real(R_P), intent(out) :: cr, ci",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   cr = ar * br - ai * bi",
        "   ci = ar * bi + ai * br",
        "   endsubroutine cmul",
        "",
        "   pure subroutine amos_em_mie_pec_phasor(x, y, z, params, &",
        "                                          e_inc_re, e_inc_im, b_inc_re, b_inc_im, &",
        "                                          e_scat_re, e_scat_im, b_scat_re, b_scat_im)",
        "   !< Evaluate 3-D PEC sphere Mie real/imag phasors `(E_inc, B_inc, E_scat, B_scat)` (`exp(-i omega t)`).",
        "   real(R_P),           intent(in)  :: x, y, z",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: e_inc_re(3), e_inc_im(3), b_inc_re(3), b_inc_im(3)",
        "   real(R_P),           intent(out) :: e_scat_re(3), e_scat_im(3), b_scat_re(3), b_scat_im(3)",
        "   real(R_P)                        :: e1(3), e2(3), e3(3), dx, dy, dz, xl, yl, zl",
        "   real(R_P)                        :: k_wave, e0, c_inv, c_inc, s_inc, r_rad, a_sph, x_size, rho",
        "   real(R_P)                        :: mu, st, phi, cp, sp, pi_nm1, pi_n, pi_next, tau_n, fn",
        "   real(R_P)                        :: ja(0:AMOS_MIE_MAX_N), ya(0:AMOS_MIE_MAX_N)",
        "   real(R_P)                        :: jr(0:AMOS_MIE_MAX_N), yr(0:AMOS_MIE_MAX_N)",
        "   real(R_P)                        :: psi_a, dpsi_a, xi_ar, xi_ai, dxi_ar, dxi_ai, denom_a, denom_b",
        "   real(R_P)                        :: an_r, an_i, bn_r, bn_i, h1_r, h1_i, dh1_r, dh1_i",
        "   real(R_P)                        :: en_scale, en_r, en_i, ian_r, ian_i, ibn_r, ibn_i",
        "   real(R_P)                        :: mo_tr, mo_ti, mo_pr, mo_pi, me_tr, me_ti, me_pr, me_pi",
        "   real(R_P)                        :: ne_rr, ne_ri, ne_tr, ne_ti, ne_pr, ne_pi",
        "   real(R_P)                        :: no_rr, no_ri, no_tr, no_ti, no_pr, no_pi",
        "   real(R_P)                        :: tr1, ti1, tr2, ti2, wr, wi",
        "   real(R_P)                        :: er_sr, er_si, et_sr, et_si, ep_sr, ep_si",
        "   real(R_P)                        :: br_sr, br_si, bt_sr, bt_si, bp_sr, bp_si",
        "   real(R_P)                        :: er_v(3), et_v(3), ep_v(3)",
        "   integer(I4P)                     :: n_stop, n, rem4, c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_frame_3d(params%alpha_rot, params%beta_rot, e1, e2, e3)",
        "   dx     = x - params%cx",
        "   dy     = y - params%cy",
        "   dz     = z - params%cz",
        "   xl     = dx * e1(1) + dy * e1(2) + dz * e1(3)",
        "   yl     = dx * e2(1) + dy * e2(2) + dz * e2(3)",
        "   zl     = dx * e3(1) + dy * e3(2) + dz * e3(3)",
        "   k_wave = params%omega_pe / params%c_light",
        "   e0     = params%amp",
        "   c_inv  = 1.0_R_P / params%c_light",
        "   c_inc  = cos(k_wave * zl)",
        "   s_inc  = sin(k_wave * zl)",
        "   do c = 1_I4P, 3_I4P",
        "      e_inc_re(c) = e0 * c_inc * e1(c)",
        "      e_inc_im(c) = e0 * s_inc * e1(c)",
        "      b_inc_re(c) = e0 * c_inv * c_inc * e2(c)",
        "      b_inc_im(c) = e0 * c_inv * s_inc * e2(c)",
        "   enddo",
        "   r_rad = sqrt(xl * xl + yl * yl + zl * zl)",
        "   a_sph = params%geom_a",
        "   if (r_rad < a_sph * (1.0_R_P - 100.0_R_P * epsilon(1.0_R_P))) then",
        "      do c = 1_I4P, 3_I4P",
        "         e_scat_re(c) = -e_inc_re(c)",
        "         e_scat_im(c) = -e_inc_im(c)",
        "         b_scat_re(c) = -b_inc_re(c)",
        "         b_scat_im(c) = -b_inc_im(c)",
        "      enddo",
        "      return",
        "   endif",
        "   x_size = k_wave * a_sph",
        "   rho    = k_wave * r_rad",
        "   n_stop = min(AMOS_MIE_MAX_N, &",
        "                max(36_I4P, int(x_size + 5.5_R_P * (x_size**(1.0_R_P / 3.0_R_P)) + 27.0_R_P, I4P)))",
        "   mu     = max(-1.0_R_P, min(1.0_R_P, zl / r_rad))",
        "   st     = sqrt(max(0.0_R_P, 1.0_R_P - mu * mu))",
        "   if (st > 1.0e-14_R_P) then",
        "      phi = atan2(yl, xl)",
        "   else",
        "      phi = 0.0_R_P",
        "   endif",
        "   cp = cos(phi)",
        "   sp = sin(phi)",
        "   call amos_spherical_bessel_jy(x_size, n_stop, ja, ya)",
        "   call amos_spherical_bessel_jy(rho, n_stop, jr, yr)",
        "   pi_nm1 = 0.0_R_P",
        "   pi_n   = 1.0_R_P",
        "   er_sr  = 0.0_R_P ; er_si = 0.0_R_P",
        "   et_sr  = 0.0_R_P ; et_si = 0.0_R_P",
        "   ep_sr  = 0.0_R_P ; ep_si = 0.0_R_P",
        "   br_sr  = 0.0_R_P ; br_si = 0.0_R_P",
        "   bt_sr  = 0.0_R_P ; bt_si = 0.0_R_P",
        "   bp_sr  = 0.0_R_P ; bp_si = 0.0_R_P",
        "   do n = 1_I4P, n_stop",
        "      fn = real(n, R_P)",
        "      if (n >= 2_I4P) then",
        "         pi_next = ((2.0_R_P * fn - 1.0_R_P) / (fn - 1.0_R_P)) * mu * pi_n - (fn / (fn - 1.0_R_P)) * pi_nm1",
        "         pi_nm1  = pi_n",
        "         pi_n    = pi_next",
        "      endif",
        "      tau_n   = fn * mu * pi_n - (fn + 1.0_R_P) * pi_nm1",
        "      psi_a   = x_size * ja(n)",
        "      dpsi_a  = x_size * ja(n - 1_I4P) - fn * ja(n)",
        "      xi_ar   = psi_a",
        "      xi_ai   = x_size * ya(n)",
        "      dxi_ar  = dpsi_a",
        "      dxi_ai  = x_size * ya(n - 1_I4P) - fn * ya(n)",
        "      denom_a = dxi_ar * dxi_ar + dxi_ai * dxi_ai",
        "      denom_b = xi_ar * xi_ar + xi_ai * xi_ai",
        "      an_r    = (dpsi_a * dxi_ar) / denom_a",
        "      an_i    = (-dpsi_a * dxi_ai) / denom_a",
        "      bn_r    = (psi_a * xi_ar) / denom_b",
        "      bn_i    = (-psi_a * xi_ai) / denom_b",
        "      h1_r    = jr(n)",
        "      h1_i    = yr(n)",
        "      dh1_r   = jr(n - 1_I4P) - (fn / rho) * jr(n)",
        "      dh1_i   = yr(n - 1_I4P) - (fn / rho) * yr(n)",
        "      en_scale = (2.0_R_P * fn + 1.0_R_P) / (fn * (fn + 1.0_R_P))",
        "      rem4     = mod(n, 4_I4P)",
        "      if (rem4 == 1_I4P) then",
        "         en_r = 0.0_R_P ; en_i = en_scale",
        "      elseif (rem4 == 2_I4P) then",
        "         en_r = -en_scale ; en_i = 0.0_R_P",
        "      elseif (rem4 == 3_I4P) then",
        "         en_r = 0.0_R_P ; en_i = -en_scale",
        "      else",
        "         en_r = en_scale ; en_i = 0.0_R_P",
        "      endif",
        "      ian_r = -an_i ; ian_i = an_r",
        "      ibn_r = -bn_i ; ibn_i = bn_r",
        "      mo_tr = cp * pi_n * h1_r   ; mo_ti = cp * pi_n * h1_i",
        "      mo_pr = -sp * tau_n * h1_r ; mo_pi = -sp * tau_n * h1_i",
        "      me_tr = -sp * pi_n * h1_r  ; me_ti = -sp * pi_n * h1_i",
        "      me_pr = -cp * tau_n * h1_r ; me_pi = -cp * tau_n * h1_i",
        "      ne_rr = cp * fn * (fn + 1.0_R_P) * st * pi_n * (h1_r / rho)",
        "      ne_ri = cp * fn * (fn + 1.0_R_P) * st * pi_n * (h1_i / rho)",
        "      ne_tr = cp * tau_n * dh1_r  ; ne_ti = cp * tau_n * dh1_i",
        "      ne_pr = -sp * pi_n * dh1_r  ; ne_pi = -sp * pi_n * dh1_i",
        "      no_rr = sp * fn * (fn + 1.0_R_P) * st * pi_n * (h1_r / rho)",
        "      no_ri = sp * fn * (fn + 1.0_R_P) * st * pi_n * (h1_i / rho)",
        "      no_tr = sp * tau_n * dh1_r  ; no_ti = sp * tau_n * dh1_i",
        "      no_pr = cp * pi_n * dh1_r   ; no_pi = cp * pi_n * dh1_i",
        "      ! E_r",
        "      call cmul(ian_r, ian_i, ne_rr, ne_ri, tr1, ti1)",
        "      call cmul(en_r, en_i, tr1, ti1, wr, wi)",
        "      er_sr = er_sr + e0 * wr ; er_si = er_si + e0 * wi",
        "      ! E_theta",
        "      call cmul(ian_r, ian_i, ne_tr, ne_ti, tr1, ti1)",
        "      call cmul(bn_r, bn_i, mo_tr, mo_ti, tr2, ti2)",
        "      call cmul(en_r, en_i, tr1 - tr2, ti1 - ti2, wr, wi)",
        "      et_sr = et_sr + e0 * wr ; et_si = et_si + e0 * wi",
        "      ! E_phi",
        "      call cmul(ian_r, ian_i, ne_pr, ne_pi, tr1, ti1)",
        "      call cmul(bn_r, bn_i, mo_pr, mo_pi, tr2, ti2)",
        "      call cmul(en_r, en_i, tr1 - tr2, ti1 - ti2, wr, wi)",
        "      ep_sr = ep_sr + e0 * wr ; ep_si = ep_si + e0 * wi",
        "      ! B_r",
        "      call cmul(ibn_r, ibn_i, no_rr, no_ri, tr1, ti1)",
        "      call cmul(en_r, en_i, tr1, ti1, wr, wi)",
        "      br_sr = br_sr + e0 * c_inv * wr ; br_si = br_si + e0 * c_inv * wi",
        "      ! B_theta",
        "      call cmul(an_r, an_i, me_tr, me_ti, tr1, ti1)",
        "      call cmul(ibn_r, ibn_i, no_tr, no_ti, tr2, ti2)",
        "      call cmul(en_r, en_i, tr1 + tr2, ti1 + ti2, wr, wi)",
        "      bt_sr = bt_sr + e0 * c_inv * wr ; bt_si = bt_si + e0 * c_inv * wi",
        "      ! B_phi",
        "      call cmul(an_r, an_i, me_pr, me_pi, tr1, ti1)",
        "      call cmul(ibn_r, ibn_i, no_pr, no_pi, tr2, ti2)",
        "      call cmul(en_r, en_i, tr1 + tr2, ti1 + ti2, wr, wi)",
        "      bp_sr = bp_sr + e0 * c_inv * wr ; bp_si = bp_si + e0 * c_inv * wi",
        "   enddo",
        "   do c = 1_I4P, 3_I4P",
        "      er_v(c)      = st * cp * e1(c) + st * sp * e2(c) + mu * e3(c)",
        "      et_v(c)      = mu * cp * e1(c) + mu * sp * e2(c) - st * e3(c)",
        "      ep_v(c)      = -sp * e1(c) + cp * e2(c)",
        "      e_scat_re(c) = er_sr * er_v(c) + et_sr * et_v(c) + ep_sr * ep_v(c)",
        "      e_scat_im(c) = er_si * er_v(c) + et_si * et_v(c) + ep_si * ep_v(c)",
        "      b_scat_re(c) = br_sr * er_v(c) + bt_sr * et_v(c) + bp_sr * ep_v(c)",
        "      b_scat_im(c) = br_si * er_v(c) + bt_si * et_v(c) + bp_si * ep_v(c)",
        "   enddo",
        "   endsubroutine amos_em_mie_pec_phasor",
        "",
        "   pure subroutine amos_em_mie_pec_state(x, y, z, t, params, q)",
        "   !< Return instantaneous PRISM 6-component Maxwell state `q = (Dx, Dy, Dz, Bx, By, Bz)` at time `t`.",
        "   real(R_P),           intent(in)  :: x, y, z, t",
        "   type(amos_params_t), intent(in)  :: params",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MAXWELL)",
        "   real(R_P)                        :: eir(3), eii(3), bir(3), bii(3), esr(3), esi(3), bsr(3), bsi(3)",
        "   real(R_P)                        :: ct, st_t, etot_r, btot_r",
        "   integer(I4P)                     :: c",
        "   !$acc routine seq",
        "   !$omp declare target",
        "   call amos_em_mie_pec_phasor(x, y, z, params, eir, eii, bir, bii, esr, esi, bsr, bsi)",
        "   ct   = cos(params%omega_pe * t)",
        "   st_t = sin(params%omega_pe * t)",
        "   do c = 1_I4P, 3_I4P",
        "      etot_r        = (eir(c) + esr(c)) * ct + (eii(c) + esi(c)) * st_t",
        "      btot_r        = (bir(c) + bsr(c)) * ct + (bii(c) + bsi(c)) * st_t",
        "      q(c)          = params%eps0 * etot_r",
        "      q(3_I4P + c)  = btot_r",
        "   enddo",
        "   endsubroutine amos_em_mie_pec_state",
        "endmodule amos_em_exact",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_em_exact.F90")
    return source
