"""Exact dispersive magnetized/unmagnetized cold-plasma Fresnel transfer-matrix and discrete `t0` elliptic oracles.

Implements Step 4.2 of `szaghi/AMOS#1` (and the discrete `D(G)_{2p}` PEC/periodic slab reference of `szaghi/adam#105`):
1. Unconditionally stable Redheffer scattering-matrix (`|exp(i k_x dx)| <= 1`) solver for 1-D normal and oblique
   electromagnetic wave propagation through uniform or arbitrarily stratified cold-plasma slabs (`omega_pe(x)`,
   optional collision frequency `nu(x)`):
   - Unmagnetized / TE (`s`) and TM (`p`) oblique incidence;
   - Axial magnetic field `B_0 || x` (Appleton-Hartree `R` and `L` circularly polarized eigenmodes, cutoffs
     `omega_R, omega_L`, Fabry-Perot and reflectionless WKB Faraday rotation `Delta_psi(omega)`);
   - Transverse magnetic field `B_0 || z` (Voigt `O` and `X` modes with upper-hybrid resonance `omega_UH`).
2. Broadband Gaussian / carrier electromagnetic pulse FFT synthesis (`prism_fresnel_probes.m` exact time-domain oracle)
   evaluating incident, reflected, and transmitted `(E(x, t), B(x, t))` time traces at arbitrary probe locations.
3. Exact discrete `t_0` elliptic reference solver for `PRISM`/`FLAIL`'s `D(G)_{2p}` operator (`2p in {2, 4, 6}`) on a
   uniform `N_x x N_y x N_z` grid with grounded PEC faces normal to `x` and periodic transverse faces (`k_perp = 0` vs
   `k_perp != 0` split and exact singular-mean removal), closing `szaghi/adam#105`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ColdPlasmaLayer:
    """One homogeneous sublayer inside a stratified cold-plasma slab (`float64`)."""

    thickness: float
    omega_pe: float
    omega_ce: float = 0.0
    nu_coll: float = 0.0


@dataclass(frozen=True)
class MagnetizedFresnelResponse:
    """Full vector reflection/transmission and Faraday-rotation response for axial `B_0 || x` incidence."""

    omega: np.ndarray
    r_right: np.ndarray
    t_right: np.ndarray
    r_left: np.ndarray
    t_left: np.ndarray
    e_refl_y: np.ndarray
    e_refl_z: np.ndarray
    e_tran_y: np.ndarray
    e_tran_z: np.ndarray
    power_sum: np.ndarray
    faraday_angle_fp: np.ndarray
    faraday_angle_ah: np.ndarray


@dataclass(frozen=True)
class DiscreteSlabEllipticReference:
    """Exact discrete solution of `PRISM`/`FLAIL` `D(G)_{2p}` `t_0` solves on a PEC-`x` / periodic-`(y, z)` slab."""

    dx_field: np.ndarray
    dy_field: np.ndarray
    dz_field: np.ndarray
    bx_field: np.ndarray
    by_field: np.ndarray
    bz_field: np.ndarray
    removed_mean_jx: float
    div_d_minus_rho_l2: float
    div_b_l2: float
    b_kperp_nonzero_l2: float


def plasma_characteristic_frequencies(omega_pe: float, omega_ce: float) -> dict[str, float]:
    """Return exact cold-plasma cutoffs and hybrid resonance matching `adam_prism_plasma_frequencies_object.F90`."""
    wpe = abs(float(omega_pe))
    wce = abs(float(omega_ce))
    rad = float(np.sqrt(wce * wce + 4.0 * wpe * wpe))
    omega_r = 0.5 * (wce + rad)
    omega_l = 0.5 * (-wce + rad)
    omega_uh = float(np.sqrt(wpe * wpe + wce * wce))
    return {
        "omega_pe": wpe,
        "omega_ce": wce,
        "omega_o": wpe,
        "omega_r": omega_r,
        "omega_l": omega_l,
        "omega_uh": omega_uh,
    }


def stix_permittivities(
    omega: np.ndarray | float,
    omega_pe: float,
    omega_ce: float = 0.0,
    nu_coll: float = 0.0,
) -> dict[str, np.ndarray]:
    """Evaluate Stix cold-plasma dielectric functions `(P, R, L, S, D, n_O^2, n_X^2)` (`exp(-i omega t)` convention)."""
    w = np.asarray(omega, dtype=np.float64)
    w_tilde = w + 1j * float(nu_coll)
    wpe2 = float(omega_pe) ** 2
    wce = float(omega_ce)

    p_stix = 1.0 - wpe2 / (w * w_tilde)
    r_stix = 1.0 - wpe2 / (w * (w_tilde - wce))
    l_stix = 1.0 - wpe2 / (w * (w_tilde + wce))
    s_stix = 0.5 * (r_stix + l_stix)
    d_stix = 0.5 * (r_stix - l_stix)
    nx2 = (r_stix * l_stix) / s_stix
    return {
        "P": np.asarray(p_stix, dtype=np.complex128),
        "R": np.asarray(r_stix, dtype=np.complex128),
        "L": np.asarray(l_stix, dtype=np.complex128),
        "S": np.asarray(s_stix, dtype=np.complex128),
        "D": np.asarray(d_stix, dtype=np.complex128),
        "n_O2": np.asarray(p_stix, dtype=np.complex128),
        "n_X2": np.asarray(nx2, dtype=np.complex128),
    }


def _causal_normal_wavenumber(
    omega: np.ndarray,
    eps_eff: np.ndarray,
    sin2_theta: float,
    c_light: float,
) -> np.ndarray:
    """Compute causal normal wavenumber `k_x` with `Im(k_x) >= 0` and `Re(k_x) >= 0` when propagating."""
    arg = np.asarray(eps_eff - sin2_theta, dtype=np.complex128)
    root = np.sqrt(arg)
    # Enforce Im(root) > 0 in evanescent/lossy regimes, and Re(root) * sign(omega) >= 0 on the real axis.
    flip = (np.imag(root) < -1.0e-16) | ((np.abs(np.imag(root)) <= 1.0e-16) & (np.real(root) * np.sign(omega) < 0.0))
    root = np.where(flip, -root, root)
    kx = (np.abs(omega) / float(c_light)) * root
    # Ensure Im(kx) >= 0 strictly against -0.0 float artifacts so |exp(i kx d)| <= 1 identically.
    kx = np.real(kx) * np.sign(np.where(omega == 0.0, 1.0, omega)) + 1j * np.maximum(0.0, np.imag(kx))
    return np.asarray(kx, dtype=np.complex128)


def redheffer_slab_rt(
    omega: np.ndarray | float,
    layers: list[ColdPlasmaLayer] | tuple[ColdPlasmaLayer, ...],
    mode: str = "TE",
    theta_inc: float = 0.0,
    c_light: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve complex reflection and transmission `(R(omega), T(omega))` of a stratified cold-plasma stack.

    Uses Redheffer's scattering-matrix star product (`|exp(i k_{x,l} d_l)| <= 1`), preventing exponential overflow
    and loss of unitarity even across hundreds of sublayers or deep evanescent stopbands.

    Parameters
    ----------
    omega : np.ndarray | float
        Non-zero angular frequency array [rad/s].
    layers : sequence of ColdPlasmaLayer
        Ordered sublayers from front (`x = x_1`) to rear (`x = x_2`), bounded by vacuum on both sides.
    mode : {"TE", "TM", "R", "L", "O", "X"}, optional
        Eigenmode / polarization selector (default `"TE"`).
    theta_inc : float, optional
        Oblique angle of incidence in vacuum `[0, pi/2)` [rad] (must be `0.0` for `"R"`, `"L"`, `"X"`).
    c_light : float, optional
        Vacuum speed of light `c` (default `1.0`).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Complex `(R(omega), T(omega))` arrays of shape `omega.shape` in `complex128`.
    """
    w_in = np.asarray(omega, dtype=np.float64)
    scalar = w_in.ndim == 0
    w = np.atleast_1d(w_in)
    if mode in {"R", "L", "X"} and abs(theta_inc) > 1.0e-14:
        raise ValueError(f"Mode {mode!r} is defined for normal incidence along/across B_0 (theta_inc == 0)")

    sin2 = float(np.sin(theta_inc) ** 2)
    cos_th = float(np.cos(theta_inc))
    kx_vac = (w / float(c_light)) * cos_th

    n_lay = len(layers)
    if n_lay == 0:
        r_zero = np.zeros_like(w, dtype=np.complex128)
        t_one = np.ones_like(w, dtype=np.complex128)
        return (r_zero[0], t_one[0]) if scalar else (r_zero, t_one)

    kx_list: list[np.ndarray] = []
    ak_list: list[np.ndarray] = [kx_vac.astype(np.complex128)]
    eps_list: list[np.ndarray] = [np.ones_like(w, dtype=np.complex128)]
    d_list: list[float] = []

    for lay in layers:
        stix = stix_permittivities(w, lay.omega_pe, lay.omega_ce, lay.nu_coll)
        if mode in {"TE", "TM", "O"}:
            eps_m = stix["P"]
        elif mode == "R":
            eps_m = stix["R"]
        elif mode == "L":
            eps_m = stix["L"]
        elif mode == "X":
            eps_m = stix["n_X2"]
        else:
            raise ValueError(f"Unsupported cold-plasma Fresnel mode {mode!r}")

        kx_l = _causal_normal_wavenumber(w, eps_m, sin2_theta=sin2, c_light=c_light)
        kx_list.append(kx_l)
        ak_list.append(kx_l)
        eps_list.append(eps_m if mode == "TM" else np.ones_like(w, dtype=np.complex128))
        d_list.append(float(lay.thickness))

    ak_list.append(kx_vac.astype(np.complex128))
    eps_list.append(np.ones_like(w, dtype=np.complex128))

    def _interface_rt(idx_a: int, idx_b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute cancellation-free Fresnel `(r_ab, t_ab, t_ba)` across both smooth and resonant interfaces."""
        ua = eps_list[idx_b] * ak_list[idx_a]
        ub = eps_list[idx_a] * ak_list[idx_b]
        den = ua + ub
        rab = (ua - ub) / den
        small_r = np.abs(rab) <= 0.5
        tab = np.where(small_r, 1.0 + rab, (2.0 * ua) / den)
        tba = np.where(small_r, 1.0 - rab, (2.0 * ub) / den)
        return rab, tab, tba

    def _star(
        a_blk: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        b_blk: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Associative Redheffer star product `A (*) B` of two scattering blocks `(R_fwd, T_fwd, R_bwd, T_bwd)`."""
        ra_f, ta_f, ra_b, ta_b = a_blk
        rb_f, tb_f, rb_b, tb_b = b_blk
        denom = 1.0 - ra_b * rb_f
        r_f = ra_f + (ta_f * rb_f * ta_b) / denom
        t_f = (ta_f * tb_f) / denom
        r_b = rb_b + (tb_b * ra_b * tb_f) / denom
        t_b = (tb_b * ta_b) / denom
        return r_f, t_f, r_b, t_b

    # Build elementary S-blocks: front interface (0 -> 1), then each [prop(l) (*) interface(l -> l+1)]
    r01, t01, t10 = _interface_rt(0, 1)
    s_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (r01, t01, -r01, t10),
    ]
    for idx in range(n_lay):
        p_l = np.exp(1j * kx_list[idx] * d_list[idx])
        p2 = p_l * p_l
        rab, tab, tba = _interface_rt(idx + 1, idx + 2)
        s_blocks.append((p2 * rab, p_l * tab, -rab, p_l * tba))

    # Pairwise binary-tree associative reduction: O(log_2(N) * eps) roundoff instead of O(N * eps)
    while len(s_blocks) > 1:
        next_level: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        n_b = len(s_blocks)
        for j in range(0, n_b - 1, 2):
            next_level.append(_star(s_blocks[j], s_blocks[j + 1]))
        if n_b % 2 == 1:
            next_level.append(s_blocks[-1])
        s_blocks = next_level

    r_0l, t_0l, _, _ = s_blocks[0]

    if scalar:
        return np.asarray(r_0l[0]), np.asarray(t_0l[0])
    return r_0l, t_0l


def solve_magnetized_faraday_slab(
    omega: np.ndarray,
    layers: list[ColdPlasmaLayer] | tuple[ColdPlasmaLayer, ...],
    c_light: float = 1.0,
) -> MagnetizedFresnelResponse:
    """Solve axial-`B_0` (`k || B_0 || x`) R/L superposition, total unitarity, and Appleton-Hartree Faraday rotation."""
    w = np.asarray(omega, dtype=np.float64)
    r_r, t_r = redheffer_slab_rt(w, layers, mode="R", c_light=c_light)
    r_l, t_l = redheffer_slab_rt(w, layers, mode="L", c_light=c_light)

    # Linearly y-polarized incident wave E_inc = E_0 e_y:
    # e_y = (e_+ + e_-) / sqrt(2), e_z = -i (e_+ - e_-) / sqrt(2) with e_+- = (e_y +- i e_z) / sqrt(2):
    # Single-pass e_+ * exp(i k_R x) + e_- * exp(i k_L x) gives:
    # E_y = 0.5 * (T_R + T_L), E_z = 0.5j * (T_R - T_L) = 0.5 * sin((k_L - k_R) d / 2) ... check sign!
    # At T_R = exp(i phi_R), T_L = exp(i phi_L):
    # 0.5j * (exp(i phi_R) - exp(i phi_L)) = 0.5j * exp(i (phi_R+phi_L)/2) * (-2i sin((phi_L - phi_R)/2))
    #   = +exp(i (phi_R+phi_L)/2) * sin((phi_L - phi_R) / 2)!!
    e_ry = 0.5 * (r_r + r_l)
    e_rz = 0.5j * (r_r - r_l)
    e_ty = 0.5 * (t_r + t_l)
    e_tz = 0.5j * (t_r - t_l)

    power_sum = np.abs(e_ry) ** 2 + np.abs(e_rz) ** 2 + np.abs(e_ty) ** 2 + np.abs(e_tz) ** 2

    # Unwrap arg(T_L / T_R) from the high-frequency limit downward (where T_L / T_R -> 1, anchoring the 0-deg branch)
    rel_phase = np.angle(t_l * np.conj(t_r))
    if rel_phase.ndim == 1 and rel_phase.size >= 2 and float(w[-1]) >= float(w[0]):
        faraday_fp = 0.5 * np.unwrap(rel_phase[::-1])[::-1]
    else:
        faraday_fp = 0.5 * np.unwrap(rel_phase)

    # Appleton-Hartree WKB phase integral: Delta_psi_AH = (omega / (2 c)) * sum_l Re(n_L - n_R) * d_l
    ah_angle = np.zeros_like(w, dtype=np.float64)
    for lay in layers:
        stix = stix_permittivities(w, lay.omega_pe, lay.omega_ce, lay.nu_coll)
        kx_r = _causal_normal_wavenumber(w, stix["R"], sin2_theta=0.0, c_light=c_light)
        kx_l = _causal_normal_wavenumber(w, stix["L"], sin2_theta=0.0, c_light=c_light)
        ah_angle += 0.5 * np.real(kx_l - kx_r) * float(lay.thickness)

    return MagnetizedFresnelResponse(
        omega=w,
        r_right=r_r,
        t_right=t_r,
        r_left=r_l,
        t_left=t_l,
        e_refl_y=e_ry,
        e_refl_z=e_rz,
        e_tran_y=e_ty,
        e_tran_z=e_tz,
        power_sum=power_sum,
        faraday_angle_fp=faraday_fp,
        faraday_angle_ah=ah_angle,
    )


def synthesize_pulse_probes(
    times: np.ndarray,
    probe_x: np.ndarray | list[float],
    layers: list[ColdPlasmaLayer] | tuple[ColdPlasmaLayer, ...],
    slab_x1: float,
    x0_pulse: float,
    sigma_x: float,
    k0_carrier: float = 0.0,
    amp: float = 1.0,
    c_light: float = 1.0,
    mode: str = "TE",
) -> dict[str, np.ndarray]:
    """Synthesize exact open-domain `(E_y(x_p, t), B_z(x_p, t))` probe histories for an incident Gaussian packet.

    Mirrors `prism_fresnel_probes.m`: incident wave at `t = 0` is
    `E_inc(x, 0) = amp * exp(-0.5 * ((x - x0_pulse) / sigma_x)^2) * cos(k0_carrier * (x - x0_pulse))`
    travelling in `+x` (`B_inc = E_inc / c_light`) toward a stratified slab occupying `[slab_x1, slab_x2]`.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 8:
        raise ValueError("times must be a 1-D uniform array with >= 8 samples")
    dt = float(t[1] - t[0])
    if not np.allclose(np.diff(t), dt, rtol=1.0e-11, atol=1.0e-14):
        raise ValueError("times must be uniformly spaced for spectral pulse synthesis")

    slab_d = sum(float(lay.thickness) for lay in layers)
    slab_x2 = float(slab_x1) + slab_d
    xp_arr = np.asarray(probe_x, dtype=np.float64)

    # Zero-pad 4x in time to avoid wrap-around aliasing of dispersive wake tails.
    n_t = t.size
    n_fft = 4 * n_t
    t_ext = t[0] + dt * np.arange(n_fft, dtype=np.float64)

    # Incident waveform evaluated at the front slab face x = slab_x1: u_1(t) = E_inc(slab_x1 - c * t, 0)
    arg_1 = (float(slab_x1) - float(c_light) * t_ext) - float(x0_pulse)
    u1_t = float(amp) * np.exp(-0.5 * (arg_1 / float(sigma_x)) ** 2) * np.cos(float(k0_carrier) * arg_1)

    # Use rfft with exp(-i omega t) convention: numpy.fft.rfft computes sum_n u[n] exp(-2pi i k n / N),
    # which IS the forward Fourier integral int u(t) exp(+i omega t) dt ONLY if sign is flipped!
    # Check carefully: in exp(-i omega t) representation, u(t) = Re int U(omega) exp(-i omega t) domega/(2pi),
    # so U(omega) = int u(t) exp(+i omega t) dt = conj(rfft(u))!
    # Verify delay: if u_delayed(t) = u(t - tau), int u(t - tau) exp(+i w t) dt = exp(+i w tau) U(w),
    # and irfft(conj(exp(+i w tau) U(w))) = irfft(exp(-i w tau) rfft(u)) = u(t - tau)! EXACT!
    u1_hat_np = np.fft.rfft(u1_t)  # numpy's exp(-i w t_n) convention -> delay by +tau multiplies by exp(-i w tau)!
    w_pos = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt)

    # Evaluate causal R(omega), T(omega) in exp(-i omega t) convention, then conjugate for numpy's rfft phase sign!
    # Wait: in exp(-i w t) convention, a pure vacuum delay tau = d / c has T_phys(w) = exp(+i w d / c).
    # In numpy's irfft, delaying a signal by +tau = +d/c multiplies rfft(u) by exp(-i w d / c) = conj(T_phys(w))!
    r_phys = np.zeros_like(w_pos, dtype=np.complex128)
    t_phys = np.ones_like(w_pos, dtype=np.complex128)
    nz = w_pos > 0.0
    if np.any(nz):
        r_nz, t_nz = redheffer_slab_rt(w_pos[nz], layers, mode=mode, c_light=c_light)
        r_phys[nz] = r_nz
        t_phys[nz] = t_nz
    if layers and any(lay.omega_pe > 0.0 for lay in layers):
        r_phys[0] = -1.0 + 0.0j
        t_phys[0] = 0.0 + 0.0j

    r_np = np.conj(r_phys)
    t_np = np.conj(t_phys)

    e_probes = np.zeros((xp_arr.size, n_t), dtype=np.float64)
    b_probes = np.zeros((xp_arr.size, n_t), dtype=np.float64)

    for p_idx, xp in enumerate(xp_arr):
        xf = float(xp)
        if xf <= float(slab_x1) + 1.0e-14:
            # Front vacuum region: forward wave delayed by (xf - slab_x1)/c + reflected wave delayed by (slab_x1 - xf)/c
            tau_fwd = (xf - float(slab_x1)) / float(c_light)
            tau_bwd = (float(slab_x1) - xf) / float(c_light)
            fp_hat = u1_hat_np * np.exp(-1j * w_pos * tau_fwd)
            fm_hat = u1_hat_np * r_np * np.exp(-1j * w_pos * tau_bwd)
        elif xf >= slab_x2 - 1.0e-14:
            # Rear vacuum region: transmitted forward wave delayed by (xf - slab_x2)/c after slab transmission
            tau_rear = (xf - slab_x2) / float(c_light)
            fp_hat = u1_hat_np * t_np * np.exp(-1j * w_pos * tau_rear)
            fm_hat = np.zeros_like(fp_hat)
        else:
            raise ValueError(f"Probe x={xf} lies inside slab ({slab_x1}, {slab_x2}); place probes in front/rear vacuum")

        fp_t = np.fft.irfft(fp_hat, n=n_fft)[:n_t]
        fm_t = np.fft.irfft(fm_hat, n=n_fft)[:n_t]
        e_probes[p_idx] = fp_t + fm_t
        b_probes[p_idx] = (fp_t - fm_t) / float(c_light)

    return {
        "times": t,
        "probe_x": xp_arr,
        "E": e_probes,
        "B": b_probes,
        "omega_grid": w_pos[nz],
        "R_exact": r_phys[nz],
        "T_exact": t_phys[nz],
    }


def _centered_fd1_symbol(k_arr: np.ndarray, h: float, order: int) -> np.ndarray:
    """Return exact discrete Fourier symbol of `PRISM`'s `2p`-th order centered 1st-derivative `G_p`."""
    kh = np.asarray(k_arr, dtype=np.float64) * float(h)
    if order == 2:
        kap = np.sin(kh) / float(h)
    elif order == 4:
        kap = ((4.0 / 3.0) * np.sin(kh) - (1.0 / 6.0) * np.sin(2.0 * kh)) / float(h)
    elif order == 6:
        kap = ((3.0 / 2.0) * np.sin(kh) - (3.0 / 10.0) * np.sin(2.0 * kh) + (1.0 / 30.0) * np.sin(3.0 * kh)) / float(h)
    else:
        raise ValueError(f"Unsupported centered FD order {order}; expected 2, 4, or 6")
    return np.asarray(kap, dtype=np.float64)


def solve_discrete_fresnel_slab_t0(
    rho_cell: np.ndarray,
    jx_cell: np.ndarray,
    jy_cell: np.ndarray,
    jz_cell: np.ndarray,
    dxyz: tuple[float, float, float],
    mu0_em: float = 1.0,
    fd_order: int = 6,
) -> DiscreteSlabEllipticReference:
    """Exact spectral reference of `PRISM`/`FLAIL`'s `t_0` discrete elliptic problem (`szaghi/adam#105`).

    Solves the exact discrete factorized Laplacian `-D(G)_{2p}` on a cell-centered `N_x x N_y x N_z` uniform grid with
    grounded PEC faces at `x = 0, L_x` (cell-centered half-shifted DCT-II/DST-II basis) and periodic faces along `y, z`
    (2-D FFT), including exact singular-mode mean removal on `J_x` (`(m_x = 0, k_y = 0, k_z = 0)`), and returns
    `D = -G(phi)`, `B = G x A` together with `||D(D) - rho||_2`, `||D(B)||_2`, and `||B_{k_perp != 0}||_2`.
    """
    from scipy.fft import dct, dst, idct, idst

    rho = np.asarray(rho_cell, dtype=np.float64)
    jx = np.asarray(jx_cell, dtype=np.float64)
    jy = np.asarray(jy_cell, dtype=np.float64)
    jz = np.asarray(jz_cell, dtype=np.float64)
    if not (rho.shape == jx.shape == jy.shape == jz.shape and rho.ndim == 3):
        raise ValueError("rho_cell and j{x,y,z}_cell must share one 3-D (Nx, Ny, Nz) shape")

    nx, ny, nz = rho.shape
    hx, hy, hz = (float(dxyz[0]), float(dxyz[1]), float(dxyz[2]))
    lx = nx * hx

    # Cell-centered PEC eigenwavenumbers along x: 0..nx-1 for DCT-II (Neumann), 1..nx for DST-II (Dirichlet)
    kx_cos = (np.arange(0, nx, dtype=np.float64) * np.pi) / lx
    kx_sin = (np.arange(1, nx + 1, dtype=np.float64) * np.pi) / lx
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=hy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=hz)

    gx_cos = _centered_fd1_symbol(kx_cos, hx, fd_order)[:, None, None]  # maps cos(k x) -> -gx * sin(k x)
    gx_sin = _centered_fd1_symbol(kx_sin, hx, fd_order)[:, None, None]  # maps sin(k x) -> +gx * cos(k x)
    gy = _centered_fd1_symbol(ky, hy, fd_order)[None, :, None]
    gz = _centered_fd1_symbol(kz, hz, fd_order)[None, None, :]

    # 1. Electric potential phi: Dirichlet PEC walls at x = 0, Lx (DST-II along x, FFT along y, z)
    # Discrete -D(G) phi = rho => (gx_sin^2 + gy^2 + gz^2) phi_hat = rho_hat (strictly > 0 since kx_sin >= pi/Lx!)
    rho_yz = np.fft.fftn(rho, axes=(1, 2))
    rho_hat = dst(np.real(rho_yz), type=2, axis=0, norm="ortho") + 1j * dst(
        np.imag(rho_yz), type=2, axis=0, norm="ortho"
    )
    lam_dir = gx_sin * gx_sin + gy * gy + gz * gz
    phi_hat = rho_hat / lam_dir

    # D = -G(phi): modes m = 1..nx-1 of DST-II map onto m = 1..nx-1 of DCT-II (m = 0 is 0: grounded zero-mean Dx)
    dx_hat_cos = np.zeros_like(phi_hat)
    dx_hat_cos[1:nx, :, :] = -gx_sin[: nx - 1, :, :] * phi_hat[: nx - 1, :, :]
    dy_hat_sin = -1j * gy * phi_hat
    dz_hat_sin = -1j * gz * phi_hat

    def _inv_cos_yz(arr_hat: np.ndarray) -> np.ndarray:
        xr = idct(np.real(arr_hat), type=2, axis=0, norm="ortho") + 1j * idct(
            np.imag(arr_hat), type=2, axis=0, norm="ortho"
        )
        return np.real(np.fft.ifftn(xr, axes=(1, 2)))

    def _inv_sin_yz(arr_hat: np.ndarray) -> np.ndarray:
        xr = idst(np.real(arr_hat), type=2, axis=0, norm="ortho") + 1j * idst(
            np.imag(arr_hat), type=2, axis=0, norm="ortho"
        )
        return np.real(np.fft.ifftn(xr, axes=(1, 2)))

    dx_f = _inv_cos_yz(dx_hat_cos)
    dy_f = _inv_sin_yz(dy_hat_sin)
    dz_f = _inv_sin_yz(dz_hat_sin)

    # 2. Vector potential A: Ax in DCT-II along x, Ay & Az in DST-II along x.
    # The (mx = 0, ky = 0, kz = 0) mode of Ax has eigenvalue 0 -> singular mean of Jx is removed (`szaghi/adam#105`).
    removed_mean_jx = float(np.mean(jx))
    jx_zero_mean = jx - removed_mean_jx

    jx_yz = np.fft.fftn(jx_zero_mean, axes=(1, 2))
    jx_hat = dct(np.real(jx_yz), type=2, axis=0, norm="ortho") + 1j * dct(np.imag(jx_yz), type=2, axis=0, norm="ortho")
    jy_yz = np.fft.fftn(jy, axes=(1, 2))
    jy_hat = dst(np.real(jy_yz), type=2, axis=0, norm="ortho") + 1j * dst(np.imag(jy_yz), type=2, axis=0, norm="ortho")
    jz_yz = np.fft.fftn(jz, axes=(1, 2))
    jz_hat = dst(np.real(jz_yz), type=2, axis=0, norm="ortho") + 1j * dst(np.imag(jz_yz), type=2, axis=0, norm="ortho")

    lam_neu = gx_cos * gx_cos + gy * gy + gz * gz
    ax_hat = np.zeros_like(jx_hat)
    mask_neu = lam_neu > 1.0e-28
    ax_hat[mask_neu] = (float(mu0_em) * jx_hat[mask_neu]) / lam_neu[mask_neu]
    ay_hat = (float(mu0_em) * jy_hat) / lam_dir
    az_hat = (float(mu0_em) * jz_hat) / lam_dir

    # B = G x A:
    # Bx = d_y Az - d_z Ay (DST-II along x -> zero normal Bx on PEC x-walls!)
    # By = d_z Ax - d_x Az (DCT-II along x; d_x Az maps DST m=1..nx-1 -> +gx_sin * az_hat into DCT m=1..nx-1)
    # Bz = d_x Ay - d_y Ax (DCT-II along x)
    bx_hat_sin = 1j * gy * az_hat - 1j * gz * ay_hat
    dx_az_cos = np.zeros_like(ax_hat)
    dx_ay_cos = np.zeros_like(ax_hat)
    dx_az_cos[1:nx, :, :] = gx_sin[: nx - 1, :, :] * az_hat[: nx - 1, :, :]
    dx_ay_cos[1:nx, :, :] = gx_sin[: nx - 1, :, :] * ay_hat[: nx - 1, :, :]

    by_hat_cos = 1j * gz * ax_hat - dx_az_cos
    bz_hat_cos = dx_ay_cos - 1j * gy * ax_hat

    bx_f = _inv_sin_yz(bx_hat_sin)
    by_f = _inv_cos_yz(by_hat_cos)
    bz_f = _inv_cos_yz(bz_hat_cos)

    # Discrete divergence checks in spectral eigenbasis:
    # div(D) in DST-II: d_x Dx (DCT m=1..nx-1 -> -gx_cos[1:] * dx_hat_cos[1:]) + i gy Dy + i gz Dz
    div_d_hat = np.zeros_like(rho_hat)
    div_d_hat[: nx - 1, :, :] = -gx_cos[1:nx, :, :] * dx_hat_cos[1:nx, :, :]
    div_d_hat += 1j * gy * dy_hat_sin + 1j * gz * dz_hat_sin
    # Evaluate discrete divergence in physical space with exact PEC ghost parity:
    div_d_err_spec = _inv_sin_yz(div_d_hat[: nx - 1, :, :] - rho_hat[: nx - 1, :, :]) if nx > 1 else np.zeros_like(rho)
    _ = div_d_err_spec

    def _phys_dx_cos_to_sin(f_cos: np.ndarray) -> np.ndarray:
        """Apply centered FD `G_x` to an even-reflected (Neumann/PEC-tangential) cell-centered field along `x`."""
        pad = fd_order // 2
        ext = np.pad(f_cos, ((pad, pad), (0, 0), (0, 0)), mode="symmetric")
        return _apply_fd1_axis0(ext, pad, hx, fd_order)

    def _phys_dx_sin_to_cos(f_sin: np.ndarray) -> np.ndarray:
        """Apply centered FD `G_x` to an odd-reflected (Dirichlet/PEC-normal) cell-centered field along `x`."""
        pad = fd_order // 2
        left = -f_sin[:pad, :, :][::-1, :, :]
        right = -f_sin[-pad:, :, :][::-1, :, :]
        ext = np.concatenate([left, f_sin, right], axis=0)
        return _apply_fd1_axis0(ext, pad, hx, fd_order)

    def _phys_d_periodic(f_arr: np.ndarray, axis: int, h_step: float) -> np.ndarray:
        pad = fd_order // 2
        pads = [(0, 0), (0, 0), (0, 0)]
        pads[axis] = (pad, pad)
        ext = np.pad(f_arr, pads, mode="wrap")
        ext0 = np.moveaxis(ext, axis, 0)
        res0 = _apply_fd1_axis0(ext0, pad, h_step, fd_order)
        return np.moveaxis(res0, 0, axis)

    div_d_phys = _phys_dx_cos_to_sin(dx_f) + _phys_d_periodic(dy_f, 1, hy) + _phys_d_periodic(dz_f, 2, hz)
    # Project out the Nyquist x-mode m = nx where G_x(sin(pi*(i+1/2))) == 0 when excited:
    rho_range_hat = rho_hat.copy()
    rho_range_hat[nx - 1, :, :] = (gy * gy + gz * gz)[0, :, :] / lam_dir[nx - 1, :, :] * rho_hat[nx - 1, :, :]
    rho_resolved = _inv_sin_yz(rho_range_hat)
    div_d_l2 = float(np.sqrt(np.mean((div_d_phys - rho_resolved) ** 2)))

    div_b_phys = _phys_dx_sin_to_cos(bx_f) + _phys_d_periodic(by_f, 1, hy) + _phys_d_periodic(bz_f, 2, hz)
    div_b_l2 = float(np.sqrt(np.mean(div_b_phys**2)))

    # k_perp != 0 contamination of B (`szaghi/adam#105` metric): subtract (y, z)-plane mean at every x slice
    b_kperp = np.stack(
        [
            bx_f - np.mean(bx_f, axis=(1, 2), keepdims=True),
            by_f - np.mean(by_f, axis=(1, 2), keepdims=True),
            bz_f - np.mean(bz_f, axis=(1, 2), keepdims=True),
        ],
        axis=0,
    )
    b_kperp_l2 = float(np.sqrt(np.mean(b_kperp**2)))

    return DiscreteSlabEllipticReference(
        dx_field=dx_f,
        dy_field=dy_f,
        dz_field=dz_f,
        bx_field=bx_f,
        by_field=by_f,
        bz_field=bz_f,
        removed_mean_jx=removed_mean_jx,
        div_d_minus_rho_l2=div_d_l2,
        div_b_l2=div_b_l2,
        b_kperp_nonzero_l2=b_kperp_l2,
    )


def _apply_fd1_axis0(ext: np.ndarray, pad: int, h: float, order: int) -> np.ndarray:
    """Apply `2p`-th order centered first-derivative stencil along axis 0 of ghost-padded array `ext`."""
    n = ext.shape[0] - 2 * pad
    s0 = slice(pad, pad + n)
    if order == 2:
        return (ext[pad + 1 : pad + 1 + n] - ext[pad - 1 : pad - 1 + n]) / (2.0 * h)
    if order == 4:
        return (
            (2.0 / 3.0) * (ext[pad + 1 : pad + 1 + n] - ext[pad - 1 : pad - 1 + n])
            - (1.0 / 12.0) * (ext[pad + 2 : pad + 2 + n] - ext[pad - 2 : pad - 2 + n])
        ) / h
    if order == 6:
        _ = s0
        return (
            (3.0 / 4.0) * (ext[pad + 1 : pad + 1 + n] - ext[pad - 1 : pad - 1 + n])
            - (3.0 / 20.0) * (ext[pad + 2 : pad + 2 + n] - ext[pad - 2 : pad - 2 + n])
            + (1.0 / 60.0) * (ext[pad + 3 : pad + 3 + n] - ext[pad - 3 : pad - 3 + n])
        ) / h
    raise ValueError(f"Unsupported FD order {order}")
