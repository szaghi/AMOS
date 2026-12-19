---
title: "2. 3-D Periodic Navier–Stokes MMS & RK Stages"
description: Drive a 3-D compressible viscous-conductive spatial operator across constant, Sutherland, and power-law viscosity and inject MMS sources at SSP-RK3 stage times.
---

# 2. Stage-Time Manufactured Sources in a 3-D Navier–Stokes Loop

`amos_mms_ns_periodic` (generated from SymPy CSE by `scripts/gen_amos.py`) provides an unsteady, fully coupled 3-D compressible Navier–Stokes manufactured solution on the periodic box $[0, L_x] \times [0, L_y] \times [0, L_z]$:

$$
\partial_t \mathbf{Q} + \sum_{d=1}^{3} \partial_{x_d}\!\left(\mathbf{F}^{\text{inv}}_d(\mathbf{Q}) - \mathbf{F}^{\text{visc}}_d(\mathbf{Q}, \nabla\mathbf{Q})\right) = \mathbf{S}_{\text{MMS}}(\mathbf{x}, t).
$$

The viscous flux tensor includes Stokes deviatoric shear, optional bulk viscosity $\zeta_{\text{bulk}}\,(\nabla\cdot\mathbf{u})\,\mathbf{I}$, viscous work $\boldsymbol{\tau}\cdot\mathbf{u}$, Fourier heat conduction $\mathbf{q} = -\kappa(T)\nabla T$ with $\kappa(T) = \mu(T) c_p / \mathrm{Pr}$, and the full variable-transport chain rule $\partial_{x_d}\mu(T) = (\mathrm{d}\mu/\mathrm{d}T)\,\partial_{x_d} T$.

## Selecting the Viscosity Law

Set `params%visc_law` to `AMOS_VISC_CONSTANT`, `AMOS_VISC_SUTHERLAND`, or `AMOS_VISC_POWER`. Both `amos_mms_ns_viscosity` and `amos_mms_ns_periodic_source` switch automatically so your solver's transport module and the manufactured source evaluate the exact same $\mu(T)$ and $\mathrm{d}\mu/\mathrm{d}T$:

<<< @/examples/snippets/t02_periodic_ns_mms-ns_params.F90{fortran}

## Evaluating Sources at Every Runge–Kutta Stage Time

A manufactured solution with nontrivial time dependence $\partial_t \mathbf{Q} \neq \mathbf{0}$ requires you to evaluate $\mathbf{S}_{\text{MMS}}(\mathbf{x}, t^{(s)})$ at **each stage abscissa** $t^{(s)} = t^n + c_s \Delta t$ of your Runge–Kutta integrator. For the 3-stage Shu–Osher `SSP-RK(3,3)` scheme ($c_0 = 0$, $c_1 = 1$, $c_2 = 1/2$):

<<< @/examples/snippets/t02_periodic_ns_mms-ssp_rk3_stages.F90{fortran}

Computing $\mathbf{S}_{\text{MMS}}$ once at $t^n$ and reusing that frozen array in stages 1 and 2 introduces an $O(\Delta t)$ quadrature error that drops a 3rd-order time integrator down to 1st order.

## Running Chapter 2

`t02_periodic_ns_mms.F90` first discretizes the full 3-D compressible viscous-conductive flux divergence on $12^3$, $24^3$, and $48^3$ periodic meshes with 4th-order central finite differences across all three viscosity laws, then advances a forced trajectory under `SSP-RK(3,3)` comparing stage-time evaluation against frozen-$t^n$ reuse:

<<< @/examples/output/t02_periodic_ns_mms.txt{text}

All three viscosity laws converge at fourth order (`3.96`, `3.95`, `3.95`), verifying every cross-derivative and $\mathrm{d}\mu/\mathrm{d}T$ chain-rule term in `amos_mms_ns_periodic_source`. Evaluating sources at $(t^n, t^n + \Delta t, t^n + \Delta t/2)$ preserves `3.01` temporal order; freezing $\mathbf{S}(t^n)$ collapses temporal convergence to `1.00`.

<img class="light-only" src="/tutorial/t02-ns-rk-stages-light.png" alt="Fourth-order 3-D compressible Navier-Stokes spatial convergence across three viscosity laws and SSP-RK3 stage-time vs frozen-source temporal order">
<img class="dark-only" src="/tutorial/t02-ns-rk-stages-dark.png" alt="Fourth-order 3-D compressible Navier-Stokes spatial convergence across three viscosity laws and SSP-RK3 stage-time vs frozen-source temporal order">

::: tip Key Takeaway
Pass the stage clock `t_stage = t_n + c_s * dt` into AMOS source evaluators on every RK substep, and verify all three viscosity branches (`constant`, `Sutherland`, `power-law`) so missing $\mathrm{d}\mu/\mathrm{d}T$ terms cannot hide behind constant-$\mu_0$ tests.
:::

<details><summary>The complete program (<code>docs/examples/src/t02_periodic_ns_mms.F90</code>)</summary>

<<< @/examples/snippets/t02_periodic_ns_mms.F90{fortran}

</details>

Next: [3. Curved Immersed Boundaries & Supersonic Boundary Layers](/tutorial/03-sharp-ib-wakes).
