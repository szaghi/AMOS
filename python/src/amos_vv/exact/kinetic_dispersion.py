"""Non-relativistic hot-Maxwellian kinetic Vlasov-Maxwell dispersion solver via Fried-Conte `Z(zeta)` (`Step 4.4`).

Implements Step 4.4 (part 1) of `szaghi/AMOS#1`:
- Exact analytic-continuation plasma dispersion function `Z(zeta) = i * sqrt(pi) * wofz(zeta)` (`scipy.special.wofz`)
  and analytical derivatives `Z'(zeta) = -2 * (1 + zeta * Z(zeta))`, `Z''(zeta) = -2 * (Z(zeta) + zeta * Z'(zeta))`.
- Safeguarded complex Newton-Halley root solvers converging to `<= 1e-14` across the upper and lower complex `omega`
  half-planes for:
  1. Electrostatic hot-Maxwellian Landau damping:
     `D_L(omega, k) = 1 + (omega_pe^2 / (k^2 * v_th_par^2)) * (1 + zeta * Z(zeta)) = 0`;
  2. Warm magnetized parallel Whistler (`R`-mode, optional bi-Maxwellian anisotropy `A = T_perp / T_par`):
     `D_W(omega, k) = omega^2 - c_em^2 * k^2 + wpe^2 * [zeta_0 * Z(zeta_{-1}) + (A - 1) * (1 + zeta_{-1} * Z)] = 0`;
  3. Anisotropic bi-Maxwellian (`T_perp > T_par`) thermal electromagnetic Weibel instability:
     `D_Tb(omega, k) = omega^2 - c_em^2 * k^2 - omega_pe^2 * [1 - (T_perp / T_par) * (1 + zeta * Z(zeta))] = 0`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import wofz


@dataclass(frozen=True)
class KineticDispersionRoot:
    """Converged complex angular frequency `omega = omega_r + i * gamma` and residual `|D(omega, k)|`."""

    k_wave: float
    omega: complex
    omega_r: float
    gamma: float
    residual: float
    iterations: int


def fried_conte_z(zeta: complex | np.ndarray) -> complex | np.ndarray:
    """Evaluate Fried-Conte dispersion function `Z(zeta) = i * sqrt(pi) * wofz(zeta)` (`float64`/`complex128`)."""
    z_in = np.asarray(zeta, dtype=np.complex128)
    out = 1j * np.sqrt(np.pi) * wofz(z_in)
    if np.ndim(zeta) == 0:
        return complex(out.item())
    return out


def fried_conte_dz(zeta: complex | np.ndarray) -> complex | np.ndarray:
    """Evaluate first derivative `Z'(zeta) = -2 * (1 + zeta * Z(zeta))`."""
    z_val = fried_conte_z(zeta)
    if isinstance(z_val, complex):
        return complex(-2.0 * (1.0 + complex(zeta) * z_val))
    z_in = np.asarray(zeta, dtype=np.complex128)
    return -2.0 * (1.0 + z_in * z_val)


def fried_conte_d2z(zeta: complex | np.ndarray) -> complex | np.ndarray:
    """Evaluate second derivative `Z''(zeta) = -2 * (Z(zeta) + zeta * Z'(zeta))`."""
    z_val = fried_conte_z(zeta)
    dz_val = fried_conte_dz(zeta)
    if isinstance(z_val, complex) and isinstance(dz_val, complex):
        return complex(-2.0 * (z_val + complex(zeta) * dz_val))
    z_in = np.asarray(zeta, dtype=np.complex128)
    return -2.0 * (np.asarray(z_val) + z_in * np.asarray(dz_val))


def _newton_complex(
    eval_f_df: callable,
    omega0: complex,
    scale_fn: callable,
    tol: float = 1.0e-15,
    max_iter: int = 60,
) -> tuple[complex, float, int]:
    """Damped complex Newton solver with backtracking line search to `<= 1e-14` normalized residual."""
    w = complex(omega0)
    f_val, df_val = eval_f_df(w)
    res = abs(f_val) / max(float(scale_fn(w)), 1.0e-300)
    for it in range(1, max_iter + 1):
        if res <= tol:
            return w, res, it - 1
        if abs(df_val) == 0.0:
            w += 1.0e-6 * (1.0 + 1j)
            f_val, df_val = eval_f_df(w)
            continue
        step = f_val / df_val
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 1024.0:
            w_try = w - alpha * step
            f_try, df_try = eval_f_df(w_try)
            if np.isfinite(f_try.real) and np.isfinite(f_try.imag) and abs(f_try) < (1.0 - 0.25 * alpha) * abs(f_val):
                w = w_try
                f_val = f_try
                df_val = df_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            w = w - 0.25 * step
            f_val, df_val = eval_f_df(w)
        res = abs(f_val) / max(float(scale_fn(w)), 1.0e-300)
        if abs(step) <= 1.0e-15 * max(1.0, abs(w)) and res <= 1.0e-14:
            return w, res, it
    return w, res, max_iter


def solve_landau_dispersion(
    k_wave: float,
    omega_pe: float = 1.0,
    v_th_par: float = 1.0,
    omega_guess: complex | None = None,
) -> KineticDispersionRoot:
    """Solve electrostatic hot-Maxwellian Landau dispersion for the least-damped Langmuir root (`omega_r > 0`).

    Parameters
    ----------
    k_wave : float
        Parallel wavenumber `k > 0`.
    omega_pe : float, optional
        Electron plasma frequency `omega_pe > 0` (default `1.0`).
    v_th_par : float, optional
        Parallel thermal speed `v_th_par = sqrt(k_B T_par / m)` where `<v_z^2> = v_th_par^2` (default `1.0`).
    omega_guess : complex | None, optional
        Optional starting guess; defaults to warm Bohm-Gross + weak-damping / multi-seed continuation.
    """
    k_abs = abs(float(k_wave))
    wpe = abs(float(omega_pe))
    vth = abs(float(v_th_par))
    if k_abs <= 0.0 or wpe <= 0.0 or vth <= 0.0:
        raise ValueError("k_wave, omega_pe, and v_th_par must be strictly positive")

    alpha_coef = (wpe * wpe) / (k_abs * k_abs * vth * vth)
    inv_s2_kv = 1.0 / (np.sqrt(2.0) * k_abs * vth)

    def _f_df(w: complex) -> tuple[complex, complex]:
        zeta = w * inv_s2_kv
        dz = complex(fried_conte_dz(zeta))
        d2z = complex(fried_conte_d2z(zeta))
        f_val = 1.0 - 0.5 * alpha_coef * dz
        df_val = -0.5 * alpha_coef * d2z * inv_s2_kv
        return f_val, df_val

    def _scale(_w: complex) -> float:
        return 1.0 + alpha_coef

    if omega_guess is not None:
        w_sol, res, n_it = _newton_complex(_f_df, omega_guess, _scale)
    else:
        # Continuation from small k*lambda_D (Bohm-Gross) up to target k*lambda_D guarantees the principal least-damped
        # Langmuir branch without jumping onto higher Landau poles.
        kld_target = (k_abs * vth) / wpe
        kld_start = min(0.25, kld_target)
        n_steps = max(1, int(np.ceil(abs(kld_target - kld_start) / 0.15)) + 1)
        kld_grid = np.linspace(kld_start, kld_target, n_steps, dtype=np.float64)

        wr0 = wpe * float(np.sqrt(1.0 + 3.0 * kld_start * kld_start))
        wi0 = -wpe * float(np.sqrt(np.pi / 8.0) / (kld_start**3) * np.exp(-1.0 / (2.0 * kld_start * kld_start) - 1.5))
        w_cur = complex(wr0, min(wi0, -1.0e-5 * wpe))
        for kld in kld_grid:
            k_cur = float(kld) * wpe / vth
            ac_cur = 1.0 / (float(kld) * float(kld))
            isk_cur = 1.0 / (np.sqrt(2.0) * k_cur * vth)

            def _f_step(w: complex, ac: float = ac_cur, isk: float = isk_cur) -> tuple[complex, complex]:
                zt = w * isk
                dz_s = complex(fried_conte_dz(zt))
                d2z_s = complex(fried_conte_d2z(zt))
                return 1.0 - 0.5 * ac * dz_s, -0.5 * ac * d2z_s * isk

            w_cur, res, n_it = _newton_complex(_f_step, w_cur, lambda _w, ac=ac_cur: 1.0 + ac)
        w_sol, res, n_it = _newton_complex(_f_df, w_cur, _scale)

    return KineticDispersionRoot(
        k_wave=k_abs,
        omega=w_sol,
        omega_r=float(w_sol.real),
        gamma=float(w_sol.imag),
        residual=res,
        iterations=n_it,
    )


def solve_warm_whistler_dispersion(
    k_wave: float,
    omega_pe: float = 1.0,
    omega_ce: float = 1.5,
    v_th_par: float = 0.15,
    t_perp_over_t_par: float = 1.0,
    c_em: float = 1.0,
    omega_guess: complex | None = None,
) -> KineticDispersionRoot:
    """Solve warm parallel magnetized Whistler (`R`-mode) kinetic dispersion relation to `<= 1e-14`.

    Solves `D_W = omega^2 - c_em^2 * k^2 + wpe^2 * [zeta_0 * Z(zeta_m) + (A - 1) * (1 + zeta_m * Z(zeta_m))] = 0`
    where `A = T_perp / T_par`, `zeta_0 = omega / (sqrt(2) * k * v_th_par)`, and
    `zeta_m = (omega - omega_ce) / (sqrt(2) * k * v_th_par)`.
    """
    k_abs = abs(float(k_wave))
    wpe = abs(float(omega_pe))
    wce = abs(float(omega_ce))
    vth = abs(float(v_th_par))
    aniso = float(t_perp_over_t_par)
    c_val = abs(float(c_em))
    if k_abs <= 0.0 or wpe <= 0.0 or wce <= 0.0 or vth <= 0.0 or c_val <= 0.0:
        raise ValueError("k_wave, omega_pe, omega_ce, v_th_par, and c_em must be strictly positive")

    wpe2 = wpe * wpe
    ck2 = (c_val * k_abs) ** 2
    inv_s2_kv = 1.0 / (np.sqrt(2.0) * k_abs * vth)

    def _f_df(w: complex) -> tuple[complex, complex]:
        z0 = w * inv_s2_kv
        zm = (w - wce) * inv_s2_kv
        z_m = complex(fried_conte_z(zm))
        dz_m = complex(fried_conte_dz(zm))
        bracket = z0 * z_m + (aniso - 1.0) * (1.0 + zm * z_m)
        dbracket_dw = inv_s2_kv * (z_m + z0 * dz_m + (aniso - 1.0) * (z_m + zm * dz_m))
        f_val = w * w - ck2 + wpe2 * bracket
        df_val = 2.0 * w + wpe2 * dbracket_dw
        return f_val, df_val

    def _scale(w: complex) -> float:
        return float(abs(w) * abs(w) + ck2 + wpe2)

    if omega_guess is None:
        from amos_vv.exact.cold_plasma_beams import PicColdParams, solve_whistler_omega

        p_cold = PicColdParams(omega_pe=wpe, omega_ce=wce, eps0=1.0, mu0_em=1.0 / (c_val * c_val))
        w_cold, _ = solve_whistler_omega(k_abs, p_cold)
        # Continue v_th from cold-like 0.02 * wce / k up to target v_th_par to stay on the principal R-mode branch
        v_cold = min(vth, 0.04 * wce / k_abs)
        n_steps = max(1, int(np.ceil(abs(vth - v_cold) / max(0.03 * wce / k_abs, 1.0e-3))) + 1)
        w_cur = complex(w_cold, -1.0e-6 * wce)
        for v_step in np.linspace(v_cold, vth, n_steps, dtype=np.float64):
            isk = 1.0 / (np.sqrt(2.0) * k_abs * float(v_step))

            def _f_cont(w: complex, s_k: float = isk) -> tuple[complex, complex]:
                z0_s = w * s_k
                zm_s = (w - wce) * s_k
                zm_v = complex(fried_conte_z(zm_s))
                dzm_v = complex(fried_conte_dz(zm_s))
                br = z0_s * zm_v + (aniso - 1.0) * (1.0 + zm_s * zm_v)
                dbr = s_k * (zm_v + z0_s * dzm_v + (aniso - 1.0) * (zm_v + zm_s * dzm_v))
                return w * w - ck2 + wpe2 * br, 2.0 * w + wpe2 * dbr

            w_cur, _, _ = _newton_complex(_f_cont, w_cur, _scale)
        omega_guess = w_cur

    w_sol, res, n_it = _newton_complex(_f_df, omega_guess, _scale)
    return KineticDispersionRoot(
        k_wave=k_abs,
        omega=w_sol,
        omega_r=float(w_sol.real),
        gamma=float(w_sol.imag),
        residual=res,
        iterations=n_it,
    )


def solve_thermal_weibel_dispersion(
    k_wave: float,
    omega_pe: float = 1.0,
    v_th_par: float = 0.1,
    v_th_perp: float = 0.3,
    c_em: float = 1.0,
    omega_guess: complex | None = None,
) -> KineticDispersionRoot:
    """Solve unmagnetized bi-Maxwellian (`v_th_perp > v_th_par`) thermal electromagnetic Weibel dispersion (`<= 1e-14`).

    Solves `D_Tb(omega, k) = omega^2 - c_em^2 * k^2 - omega_pe^2 * [1 - (T_perp / T_par) * (1 + zeta * Z(zeta))] = 0`
    where `T_perp / T_par = (v_th_perp / v_th_par)^2` and `zeta = omega / (sqrt(2) * k * v_th_par)`.
    Unstable (`gamma > 0`, `omega_r == 0`) for `0 < k < (omega_pe / c_em) * sqrt(T_perp / T_par - 1)`.
    """
    k_abs = abs(float(k_wave))
    wpe = abs(float(omega_pe))
    v_par = abs(float(v_th_par))
    v_perp = abs(float(v_th_perp))
    c_val = abs(float(c_em))
    if k_abs <= 0.0 or wpe <= 0.0 or v_par <= 0.0 or v_perp <= 0.0 or c_val <= 0.0:
        raise ValueError("k_wave, omega_pe, v_th_par, v_th_perp, and c_em must be strictly positive")

    aniso = (v_perp / v_par) ** 2
    wpe2 = wpe * wpe
    ck2 = (c_val * k_abs) ** 2
    inv_s2_kv = 1.0 / (np.sqrt(2.0) * k_abs * v_par)

    def _f_df(w: complex) -> tuple[complex, complex]:
        zeta = w * inv_s2_kv
        dz = complex(fried_conte_dz(zeta))
        d2z = complex(fried_conte_d2z(zeta))
        # Note 1 + zeta * Z(zeta) == -0.5 * Z'(zeta)
        f_val = w * w - ck2 - wpe2 * (1.0 + 0.5 * aniso * dz)
        df_val = 2.0 * w - 0.5 * wpe2 * aniso * d2z * inv_s2_kv
        return f_val, df_val

    def _scale(w: complex) -> float:
        return float(abs(w) * abs(w) + ck2 + wpe2 * (1.0 + aniso))

    if omega_guess is None:
        # Purely imaginary unstable/damped Weibel mode: omega = i * gamma
        k_max2 = (wpe2 / (c_val * c_val)) * max(0.0, aniso - 1.0)
        if k_abs * k_abs < k_max2:
            # Small-zeta asymptotic estimate: gamma ~ sqrt(2 / pi) * k * v_par * (k_max^2 - k^2) * c^2 / (wpe^2 * A)
            g_est = float(
                np.sqrt(2.0 / np.pi) * k_abs * v_par * (c_val * c_val * (k_max2 - k_abs * k_abs)) / (wpe2 * aniso)
            )
            omega_guess = 1j * max(g_est, 1.0e-5 * wpe)
        else:
            g_est = -float(
                np.sqrt(2.0 / np.pi) * k_abs * v_par * (c_val * c_val * (k_abs * k_abs - k_max2)) / (wpe2 * aniso)
            )
            omega_guess = 1j * min(g_est, -1.0e-5 * wpe)

    w_sol, res, n_it = _newton_complex(_f_df, omega_guess, _scale)
    # Enforce exact imaginary axis symmetry when |Re(omega)| <= 1e-14 * |Im(omega)|
    if abs(w_sol.real) <= 1.0e-14 * max(1.0, abs(w_sol.imag)):
        w_sol = complex(0.0, w_sol.imag)
        f_chk, _ = _f_df(w_sol)
        res = abs(f_chk) / max(_scale(w_sol), 1.0e-300)

    return KineticDispersionRoot(
        k_wave=k_abs,
        omega=w_sol,
        omega_r=float(w_sol.real),
        gamma=float(w_sol.imag),
        residual=res,
        iterations=n_it,
    )
