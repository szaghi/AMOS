---
title: "FD Pointwise vs FV Cell Averages & RK Stages"
description: Prevent O(h^2) midpoint bias and O(dt) frozen-stage order collapse when wiring AMOS states and manufactured sources into multi-stage finite-volume solvers.
---

# `FD` Pointwise vs `FV` Gauss-4 Cell Averages & RK Stages

Two subtle integration bugs account for most false "my high-order finite-volume scheme stalled at 2nd order" reports during Method-of-Manufactured-Solutions (`MMS`) verification:

1. **Midpoint bias ($O(h^2)$ spatial ceiling):** initializing or forcing a finite-volume cell $\Omega_{ijk} = [x_c - \Delta x/2, x_c + \Delta x/2] \times \dots$ with pointwise cell-center calls (`*_state(xc, yc, zc, ...)` and `*_source(xc, yc, zc, ...)`) instead of true cell averages (`*_cell_avg`);
2. **Frozen-stage source bias ($O(\Delta t)$ temporal ceiling):** evaluating a time-dependent manufactured source once at $t_n$ and reusing that frozen array across every internal Runge-Kutta substage instead of evaluating at each stage abscissa $t_n + c_s \Delta t$.

## Matching the Subroutine Suffix to Your Discretization

| Solver Paradigm | Initial / Reference State | Manufactured Source | Quadrature Accuracy |
|---|---|---|---|
| Pointwise Finite Difference (`FD`) | `*_state(x, y, z, t, params, q)` | `*_source(x, y, z, t, params, s)` | Exact pointwise evaluation |
| Cell-Averaged Finite Volume (`FV`) | `*_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg, s_avg)` | Returned in `s_avg` by the same `*_cell_avg` call | 64-point tensor-product Gauss-Legendre ($O(h^8)$, exact through degree 7) |

On smooth oscillatory fields at resolution $h = 1/16$, `amos_mms_ns_periodic_cell_avg` already matches the true cell integral to $< 10^{-10}$, whereas cell-center midpoint evaluation incurs an $O(h^2)$ bias more than five orders of magnitude larger.

## Multi-Stage `SSP-RK(3,3)` Stage-Time Injection

For the standard 3-stage third-order Shu-Osher strong-stability-preserving Runge-Kutta scheme (`SSP-RK(3,3)`), the stage abscissae are **$c_1 = 0$, $c_2 = 1$, and $c_3 = 1/2$** (note that stage 3 sits at $t_n + \frac{1}{2}\Delta t$, *after* stage 2 at $t_n + \Delta t$):

$$
\begin{aligned}
\bar{\mathbf{Q}}^{(1)} &= \bar{\mathbf{Q}}^n + \Delta t\,\Big[\mathcal{L}\big(\bar{\mathbf{Q}}^n\big) + \bar{\mathbf{S}}\big(t_n\big)\Big], \\
\bar{\mathbf{Q}}^{(2)} &= \tfrac{3}{4}\bar{\mathbf{Q}}^n + \tfrac{1}{4}\Big\{\bar{\mathbf{Q}}^{(1)} + \Delta t\,\Big[\mathcal{L}\big(\bar{\mathbf{Q}}^{(1)}\big) + \bar{\mathbf{S}}\big(t_n + \Delta t\big)\Big]\Big\}, \\
\bar{\mathbf{Q}}^{n+1} &= \tfrac{1}{3}\bar{\mathbf{Q}}^n + \tfrac{2}{3}\Big\{\bar{\mathbf{Q}}^{(2)} + \Delta t\,\Big[\mathcal{L}\big(\bar{\mathbf{Q}}^{(2)}\big) + \bar{\mathbf{S}}\big(t_n + \tfrac{1}{2}\Delta t\big)\Big]\Big\}.
\end{aligned}
$$

Evaluating `*_cell_avg` at `(t_n, t_n + dt, t_n + 0.5_R_P * dt)` preserves clean third-order temporal convergence ($p_t = 3.00$), whereas freezing $\bar{\mathbf{S}}(t_n)$ collapses temporal accuracy to first order ($p_t = 1.00$):

<<< @/examples/snippets/c01_rk_stage_fv-fv_rk3_stages.F90{fortran}

<<< @/examples/output/c01_rk_stage_fv.txt{text}

<img class="light-only" src="/cookbook/c01-stage-time-injection-light.png" alt="FV Gauss-4 cell-average quadrature vs O(h^2) midpoint bias and SSP-RK(3,3) stage-time vs frozen-time temporal convergence">
<img class="dark-only" src="/cookbook/c01-stage-time-injection-dark.png" alt="FV Gauss-4 cell-average quadrature vs O(h^2) midpoint bias and SSP-RK(3,3) stage-time vs frozen-time temporal convergence">

<details><summary>The complete program (<code>docs/examples/src/c01_rk_stage_fv.F90</code>)</summary>

<<< @/examples/snippets/c01_rk_stage_fv.F90{fortran}

</details>
