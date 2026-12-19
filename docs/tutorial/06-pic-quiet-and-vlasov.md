---
title: "6. Two-Stage Vlasov–Maxwell PIC Verification"
description: Isolate deterministic RK-PIC and B-spline deposition order with T=0 quiet-start cold Whistler/beam oracles, then certify finite-temperature O(N_p^-1/2) convergence against Fried-Conte and 1D3V continuum Vlasov-Maxwell truth.
---

# 6. Two-Stage Vlasov–Maxwell PIC Verification

Thermal Monte-Carlo macro-particle sampling injects $O(N_p^{-1/2})$ shot noise at $t = 0$ that masks 2nd-, 3rd-, or 4th-order bugs in Runge–Kutta particle pushers, B-spline shape functions, and charge-conserving Esirkepov/Totorica current deposition. AMOS separates particle-in-cell (`PIC`) verification into two distinct stages:

1. **Stage 1 (`T = 0` deterministic quiet start, `amos_pic_cold`):** zero-thermal-noise initial fields and macro-particle positions/velocities where every stage and spline order converges deterministically at $O(h^p + \Delta t^q)$;
2. **Stage 2 (Hot kinetic Vlasov–Maxwell, `kinetic_dispersion` + `vlasov1d3v`):** exact Fried–Conte $Z(\zeta)$ dispersion roots paired with a noiseless strict-FP64 1D3V Fourier–Hermite continuum Eulerian solver (`orthogonal/vlasov_landau_weibel`) to measure $O(N_p^{-1/2})$ convergence through nonlinear saturation.

## Stage 1: Exact Finite-Amplitude Nonlinear Cold Whistler & Quiet Beams (`amos_pic_cold`)

A circularly polarized transverse electromagnetic Whistler wave propagating along an arbitrarily tilted 3-D background magnetic field $\mathbf{B}_0 = (m\Omega_{ce} / |q|)\,\hat{\mathbf{e}}_\parallel$ satisfies the **full nonlinear** cold Maxwell–Lorentz system at arbitrary wave amplitude $B_w / B_0$ with zero harmonic generation. `amos_pic_whistler_omega` solves the factored Appleton–Hartree cubic

$$
P(\omega) = (\omega - \Omega_{ce})\big(\omega^2 - c_{\text{em}}^2 k^2\big) - \omega_{pe}^2\,\omega = 0
$$

by safeguarded Halley iteration to 1 ULP, `amos_pic_whistler_state` (and `_cell_avg`) returns the exact 3-D rotated $(\mathbf{D}, \mathbf{B}, \mathbf{J}, \mathbf{v})$, and `amos_pic_whistler_particle` evaluates the exact helical Lagrangian macro-particle trajectory using a zero-cancellation $\operatorname{sinc}(\omega t / 2)$ displacement formula:

<<< @/examples/snippets/t06_pic_quiet_whistler-whistler_setup.F90{fortran}

For unstable beam-plasma regimes, `amos_pic_two_stream_gamma`, `amos_pic_weibel_gamma`, and `amos_pic_quiet_beam_particle` initialize paired counter-streaming beams (`beam_sign = +1` and `-1`) with rationalized positive-denominator growth rates so net $t = 0$ background current cancels identically:

<<< @/examples/snippets/t06_pic_quiet_whistler-quiet_beams.F90{fortran}

<<< @/examples/output/t06_pic_quiet_whistler.txt{text}

## Stage 2: Fried–Conte $Z(\zeta)$ Dispersion & 1D3V Continuum Vlasov–Maxwell Companion

Once your PIC loop passes Stage 1 at design order, turn on thermal Maxwellian loading and benchmark against `amos_vv.exact.kinetic_dispersion` ($Z(\zeta) = i\sqrt{\pi}\,\operatorname{wofz}(\zeta)$ to $|D(\omega, k)| \le 10^{-14}$) and the strict-FP64 `2/3`-dealiased 1D3V asymmetrically weighted Fourier–Hermite continuum solver `amos_vv.spectral.vlasov1d3v`:

<<< @/examples_py/snippets/t06_vlasov_landau_weibel-kinetic_and_vlasov.py{python}

<<< @/examples_py/output/t06_vlasov_landau_weibel.txt{text}

<img class="light-only" src="/tutorial/t06-pic-two-stage-light.png" alt="Cold vs bi-Maxwellian Fried-Conte Weibel growth rates and 1D3V continuum Vlasov-Maxwell nonlinear magnetic saturation and energy conservation">
<img class="dark-only" src="/tutorial/t06-pic-two-stage-dark.png" alt="Cold vs bi-Maxwellian Fried-Conte Weibel growth rates and 1D3V continuum Vlasov-Maxwell nonlinear magnetic saturation and energy conservation">

::: tip Key Takeaway
Never debug a PIC field solver, particle pusher, or current deposition kernel on a noisy thermal plasma. Certify deterministic $O(h^p + \Delta t^q)$ convergence on `amos_pic_cold` first, then measure $O(N_p^{-1/2})$ convergence against `orthogonal/vlasov_landau_weibel`.
:::

<details><summary>The complete Fortran program (<code>docs/examples/src/t06_pic_quiet_whistler.F90</code>)</summary>

<<< @/examples/snippets/t06_pic_quiet_whistler.F90{fortran}

</details>

Next: [7. On the GPU & Across Precisions: OpenACC LTO and `R4P` / `R8P` / `R16P`](/tutorial/07-gpu-openacc-precision).
