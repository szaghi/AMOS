---
title: "1. The Plumb Line: Clenshaw & Gauss-4"
description: Configure POD amos_params_t, evaluate piecewise Chebyshev Clenshaw tables, and eliminate the O(h^2) midpoint trap with 4-point Gauss-Legendre cell averages.
---

# 1. The Plumb Line: Clenshaw & Gauss-4

Two numerical errors masquerade as solver bugs when you wire analytical truths into a high-order code:

1. **Table interpolation drift** when 1-D ODE or boundary-layer profiles are read from coarse ASCII files and interpolated linearly inside a kernel;
2. **The $O(h^2)$ midpoint trap** when you initialize or score a finite-volume (`FV`) solver against cell-center point values instead of true cell averages.

AMOS closes both gaps in `amos_parameters` and `amos_clenshaw`, re-exported by the single facade `use amos`.

## Plain-Old-Data Parameters (`amos_params_t`)

Every AMOS Fortran procedure is `pure`, `!$acc routine seq`, and `!$omp declare target`. It reads no global state, allocates no memory, and opens no files. Configuration travels through a single plain-old-data (`POD`) value struct `type(amos_params_t)`, initialized to physical defaults (`gamma = 1.4`, `r_gas = 1.0`, `prandtl = 0.71`, unit box) by `amos_default_params()`:

<<< @/examples/snippets/t01_plumb_line-use_and_params.F90{fortran}

Because `amos_params_t` holds only fixed-kind scalars, you pass it by `copyin(params)` to any OpenACC or OpenMP-target loop without deep-copy descriptors.

## Piecewise Chebyshev Clenshaw Evaluation

To evaluate 1-D similarity profiles, visco-resistive shocks, or stability eigenmodes on CPU and GPU without transcendental intrinsics, AMOS projects high-precision ODE solutions onto $P$ panels of $M + 1$ Chebyshev polynomials:

$$
p(s) = \sum_{k=0}^{M} c_{k, p}\,T_k(s), \qquad
s = \frac{(x - a_p) - (b_p - x)}{b_p - a_p} \in [-1, 1].
$$

Writing the affine map as $((x - a_p) - (b_p - x)) / (b_p - a_p)$ instead of $(2x - (a_p + b_p)) / (b_p - a_p)$ prevents catastrophic cancellation inside thin stretched shock panels where $a_p \approx b_p \neq 0$. `amos_clenshaw_find_panel` locates $p$ by binary search in $O(\log P)$ comparisons, `amos_clenshaw_eval_piecewise` evaluates $p(s)$ by Clenshaw's backward recurrence, and `amos_clenshaw_eval_d1_piecewise` computes both $f(x)$ and $f'(x)$ in a single backward pass:

<<< @/examples/snippets/t01_plumb_line-clenshaw_eval.F90{fortran}

## Why Finite-Volume Solvers Need 4-Point Gauss–Legendre Cell Averages

On a 3-D cell $C_{ijk} = [x_c - h/2, x_c + h/2] \times [y_c - h/2, y_c + h/2] \times [z_c - h/2, z_c + h/2]$, Taylor expansion around the cell center gives

$$
\bar{f}_{ijk} - f(x_c, y_c, z_c) = \frac{h^2}{24}\,\nabla^2 f(x_c, y_c, z_c) + O(h^4).
$$

If your WENO5 or TENO6 solver evolves cell averages $\bar{\mathbf{Q}}_{ijk}$ while your test initializes $\mathbf{Q}(x_c, y_c, z_c)$ or measures $\|\bar{\mathbf{Q}}_{ijk} - \mathbf{Q}(x_c, y_c, z_c)\|_2$, that $h^2 / 24$ mismatch caps your observed convergence rate at $2.00$.

`amos_gl4_point(xc, dx, q)` returns the four Gauss–Legendre nodes ($q \in \{1, 2, 3, 4\}$) inside $[x_c - \Delta x/2, x_c + \Delta x/2]$, and `amos_gl4_reduce_3d(f_pts)` contracts the $4 \times 4 \times 4 = 64$ point evaluations with symmetric pairwise summation to $O(h^8)$ accuracy (exact for polynomials up to degree 7 in every coordinate):

<<< @/examples/snippets/t01_plumb_line-gauss4_cell.F90{fortran}

## Running Chapter 1

Compile `t01_plumb_line.F90` against `libamos.a` and run the 3-grid refinement sweep on $f(x, y, z) = e^x \cos(7y)\cos(7z)$:

<<< @/examples/output/t01_plumb_line.txt{text}

Cell-center evaluation stalls at slope `1.98` to `2.00` ($3.77 \times 10^{-3}$ at $32^3$). Four-point Gauss–Legendre quadrature converges at slope `7.97` and reaches double-precision round-off ($3.68 \times 10^{-15}$) on $32^3$.

<img class="light-only" src="/tutorial/t01-gauss4-vs-midpoint-light.png" alt="Stretched multi-panel Clenshaw nodes and 3-D cell-average L2 error comparing O(h^2) midpoint evaluation against O(h^8) Gauss-4 quadrature">
<img class="dark-only" src="/tutorial/t01-gauss4-vs-midpoint-dark.png" alt="Stretched multi-panel Clenshaw nodes and 3-D cell-average L2 error comparing O(h^2) midpoint evaluation against O(h^8) Gauss-4 quadrature">

::: tip Key Takeaway
Use `*_primitive`, `*_state`, and `*_source` for finite-difference point collocation. Use `*_cell_avg` (or `amos_gl4_point` + `amos_gl4_reduce_3d`) whenever your solver stores cell averages.
:::

<details><summary>The complete program (<code>docs/examples/src/t01_plumb_line.F90</code>)</summary>

<<< @/examples/snippets/t01_plumb_line.F90{fortran}

</details>

Next: [2. Stage-Time Manufactured Sources in a 3-D Navier–Stokes Loop](/tutorial/02-periodic-ns-mms).
