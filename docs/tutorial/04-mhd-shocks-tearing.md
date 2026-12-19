---
title: "4. Visco-Resistive MHD, Becker Shocks & Tearing Modes"
description: Exercise the 9-variable solenoidal gravitating MHD + GLM/EGLM MMS, 3-D-rotated visco-resistive Becker fast-MHD shocks, and Chebyshev Harris-sheet tearing eigenmodes.
---

# 4. Visco-Resistive Gravitating MHD, Rotated Becker Shocks & Tearing Modes

Adding magnetic fields, resistive induction, divergence cleaning, and self-gravity expands the conservative state vector from 5 Navier–Stokes variables (`AMOS_NV_NS = 5`) to 9 GLM-MHD variables (`AMOS_NV_MHD_GLM = 9`: $\rho, \rho u, \rho v, \rho w, \rho E, B_x, B_y, B_z, \psi$). Phase 3 of AMOS covers smooth 3-D manufactured verification (`amos_mms_mhd`) and nonlinear shock/reconnection physics (`amos_ode_mhd`).

## Five Coupled Regimes in `amos_mms_mhd`

`params%mode_id` selects five nested physics regimes inside `amos_mms_mhd`:

| `params%mode_id` | Magnetic & Cleaning Physics | Self-Gravity | Key Invariant |
|---|---|---|---|
| `AMOS_MHD_MMS_HYDRO` | $\mathbf{B} = \mathbf{0}$, $\psi = 0$ | Off | Bitwise `0.0_R_P` difference from `amos_mms_ns_periodic` |
| `AMOS_MHD_MMS_SOLENOIDAL` | $\mathbf{B} = \nabla\times\mathbf{A}$, $\psi = 0$ | Off | Pointwise $\|\nabla\cdot\mathbf{B}\| \le 10^{-15}$ |
| `AMOS_MHD_MMS_GLM_TELEGRAPH` | Non-solenoidal $\mathbf{B}$ + Dedner mixed hyperbolic-parabolic $\psi$ | Off | Exercises $c_h^2\nabla(\nabla\cdot\mathbf{B})$ and $\psi$ damping |
| `AMOS_MHD_MMS_EGLM_TELEGRAPH` | Non-solenoidal $\mathbf{B}$ + Derigs et al. (2018) Powell/EGLM sources | Off | Exercises Galilean-invariant cleaning terms |
| `AMOS_MHD_MMS_SELF_GRAVITY` | Solenoidal $\mathbf{B} = \nabla\times\mathbf{A}$ | $\nabla^2\Phi = 4\pi G(\rho - \bar{\rho})$ | Coupled periodic MHD + Poisson self-gravity |

Evaluating `AMOS_MHD_MMS_HYDRO` first is a fast regression test when refactoring an MHD solver: with $\mathbf{B} = \mathbf{0}$, your 9-equation MHD residual must reproduce your 5-equation Navier–Stokes residual bit for bit:

<<< @/examples/snippets/t04_mhd_shocks_tearing-mhd_mms_modes.F90{fortran}

## 3-D-Rotated Becker Fast-MHD Shocks & Chebyshev Tearing Eigenmodes (`amos_ode_mhd`)

Discontinuous Riemann tests (`Brio–Wu`) yield only $O(h^1)$ convergence at shocks and cannot verify viscous, resistive, or conductive terms inside the shock layer. `amos_ode_mhd` embeds smooth, resolved 1-D nonlinear MHD structures projected onto `24 x 32` stretched Clenshaw panels and rotated into 3-D by `amos_ode_mhd_frame(alpha, beta, e_n, e_t, e_b)`:

1. **Three oblique fast-magnetosonic visco-resistive-conductive Becker shock profiles** (`AMOS_MHD_BECKER_MF2P0_CONST`, `AMOS_MHD_BECKER_MF2P2_SUTH`, `AMOS_MHD_BECKER_MF2P5_POW`), whose upstream/downstream states (`amos_ode_mhd_shock_jumps`) satisfy all 8 MHD Rankine–Hugoniot jump relations $[\mathbf{F}_n(\mathbf{Q})]_-^+ = \mathbf{0}$ to $\le 7.2 \times 10^{-15}$;
2. **Three compressible visco-resistive Harris current-sheet tearing eigenmodes** (`AMOS_MHD_TEARING_S100_K0P5`, `AMOS_MHD_TEARING_S200_K0P5`, `AMOS_MHD_TEARING_S100_GUIDE`), supplying both the exact Chebyshev spectral growth rate $\gamma$ (`amos_ode_mhd_metadata`) and the steady Ohmic equilibrium source `amos_ode_mhd_tearing_eq_source` preventing background sheet diffusion while the linear island grows as $e^{\gamma t}$:

<<< @/examples/snippets/t04_mhd_shocks_tearing-becker_and_tearing.F90{fortran}

## Running Chapter 4

<<< @/examples/output/t04_mhd_shocks_tearing.txt{text}

<img class="light-only" src="/tutorial/t04-becker-tearing-light.png" alt="Visco-resistive Mf=2.2 Sutherland Becker fast-magnetosonic shock structure and S=100 Harris-sheet tearing eigenfunctions">
<img class="dark-only" src="/tutorial/t04-becker-tearing-dark.png" alt="Visco-resistive Mf=2.2 Sutherland Becker fast-magnetosonic shock structure and S=100 Harris-sheet tearing eigenfunctions">

::: tip Key Takeaway
Use `amos_ode_mhd` with non-zero `(alpha_rot, beta_rot)` to test shock-capturing and resistive-reconnection schemes at their full high-order design rate across resolved internal dissipation layers.
:::

<details><summary>The complete program (<code>docs/examples/src/t04_mhd_shocks_tearing.F90</code>)</summary>

<<< @/examples/snippets/t04_mhd_shocks_tearing.F90{fortran}

</details>

Next: [5. PRISM Coils, PEC Cavities, 3-D Mie & Dispersive Plasma Slabs](/tutorial/05-prism-em-coils-fresnel).
