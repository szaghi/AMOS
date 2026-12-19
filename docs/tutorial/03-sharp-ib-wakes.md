---
title: "3. Curved Immersed Boundaries & Supersonic Boundary Layers"
description: Test curved sphere and ellipsoid no-slip isothermal/adiabatic walls, closed-form surface force integrals, and 3-D-tilted supersonic Blasius/Crocco-Busemann profiles.
---

# 3. Curved Immersed Boundaries & Supersonic Boundary Layers

Periodic boxes cannot test immersed-boundary ghost extrapolation, cut-cell wall closures, surface traction integration, or compressible viscous heating near a solid wall. Phase 2 of AMOS provides two complementary `FLUME` truth families:

1. **`amos_levelsets` + `amos_mms_ns_ib`**: an unsteady 3-D compressible Navier–Stokes manufactured solution whose fields satisfy exact homogeneous boundary conditions on curved spheres and triaxial ellipsoids $\phi(\mathbf{x}) = 0$, paired with closed-form rational sphere drag and Nusselt integrals;
2. **`amos_ode_bl`**: 15 high-precision compressible similarity boundary-layer BVPs ($M_\infty \in \{0.5, 2.0, 4.0\}$, adiabatic and isothermal walls, constant/Sutherland/power-law viscosity, plus $\mathrm{Pr} = 1$ Crocco–Busemann modes) embedded as piecewise Clenshaw tables with arbitrary 3-D `SO(3)` plate tilt.

## Curved Level-Set No-Slip Walls (`phi` vs `phi^2`)

For an ellipsoid centered at $(c_x, c_y, c_z)$ with semi-axes $(a, b, c)$, `amos_levelset_from_params` evaluates the algebraic level set

$$
\phi(\mathbf{x}) = \left(\frac{x - c_x}{a}\right)^2 + \left(\frac{y - c_y}{b}\right)^2 + \left(\frac{z - c_z}{c}\right)^2 - 1,
$$

its gradient $\nabla\phi$, and the outward unit normal $\mathbf{n} = \nabla\phi / \|\nabla\phi\|$ (with a branch-safe $(1, 0, 0)$ fallback at the center $\mathbf{x} = \mathbf{c}$):

<<< @/examples/snippets/t03_sharp_ib_wakes-sphere_setup.F90{fortran}

Multiplying the velocity ansatz by $\phi(\mathbf{x})$ enforces exact no-slip $\mathbf{u}|_{\phi=0} = \mathbf{0}$ everywhere on the curved surface. Selecting `params%wall_bc` switches the thermal boundary condition algebraically:

- `AMOS_WALL_ISOTHERMAL`: $T(\mathbf{x}, t) = T_w + \phi(\mathbf{x})\,\tilde{T}(\mathbf{x}, t)$, so $T|_{\phi=0} = T_w$ identically;
- `AMOS_WALL_ADIABATIC`: $T(\mathbf{x}, t) = T_w + \phi(\mathbf{x})^2\,\tilde{T}(\mathbf{x}, t)$, so $\nabla T|_{\phi=0} = 2\phi\tilde{T}\nabla\phi + \phi^2\nabla\tilde{T} = \mathbf{0}$ and $\nabla T\cdot\mathbf{n}|_{\phi=0} = 0$ identically.

`amos_mms_ns_ib_surface_traction` returns local surface pressure $p_s$, viscous traction $\boldsymbol{\tau}\cdot\mathbf{n}$, and wall heat-flux gradient $\partial_n T$, while `amos_mms_ns_ib_exact_sphere_loads` returns the exact analytical sphere integrals $(C_{dp}, C_{dv}, \mathrm{Nu})$:

<<< @/examples/snippets/t03_sharp_ib_wakes-sphere_traction.F90{fortran}

## 3-D-Tilted Supersonic Compressible Boundary Layers (`amos_ode_bl`)

Grid-aligned flat plates leave cross-derivative viscous terms inactive. `amos_ode_bl_find_mode` looks up any of the 15 compiled Clenshaw presets by $(M_\infty, \text{viscosity law}, \text{wall BC}, \mathrm{Pr})$, and `amos_ode_bl_frame(alpha, beta, e_s, e_n, e_b)` builds an orthonormal right-handed plate triad $(\hat{\mathbf{e}}_s, \hat{\mathbf{e}}_n, \hat{\mathbf{e}}_b) \in \mathrm{SO}(3)$ so you can tilt the boundary layer obliquely across 3-D AMR blocks:

<<< @/examples/snippets/t03_sharp_ib_wakes-bl_tilted_eval.F90{fortran}

For $\mathrm{Pr} = 1$, the similarity tables satisfy the exact Crocco–Busemann quadratic total-enthalpy integral

$$
\frac{T(\zeta)}{T_\infty} = \frac{T_w}{T_\infty} + \left(1 - \frac{T_w}{T_\infty} + \frac{\gamma - 1}{2}M_\infty^2\right)\frac{u_s}{U_\infty} - \frac{\gamma - 1}{2}M_\infty^2\left(\frac{u_s}{U_\infty}\right)^2
$$

to $\le 10^{-13}$ across the entire boundary layer.

## Running Chapter 3

<<< @/examples/output/t03_sharp_ib_wakes.txt{text}

<img class="light-only" src="/tutorial/t03-ib-blasius-light.png" alt="Curved sphere isothermal vs adiabatic level-set wall profiles and supersonic M=0.5, 2.0, 4.0 Clenshaw boundary layers">
<img class="dark-only" src="/tutorial/t03-ib-blasius-dark.png" alt="Curved sphere isothermal vs adiabatic level-set wall profiles and supersonic M=0.5, 2.0, 4.0 Clenshaw boundary layers">

::: tip Key Takeaway
Test immersed-boundary solvers in two steps: first verify local field convergence and surface force integration (`C_dp, C_dv, Nu`) against `amos_mms_ns_ib`, then tilt a supersonic `amos_ode_bl` flat plate by $(\alpha, \beta)$ to expose directional wall-reconstruction asymmetries.
:::

<details><summary>The complete program (<code>docs/examples/src/t03_sharp_ib_wakes.F90</code>)</summary>

<<< @/examples/snippets/t03_sharp_ib_wakes.F90{fortran}

</details>

Next: [4. Visco-Resistive Gravitating MHD, Rotated Becker Shocks & Tearing Modes](/tutorial/04-mhd-shocks-tearing).
