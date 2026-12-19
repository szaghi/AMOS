---
title: Clenshaw & Gauss-4 Kernels
description: Pure, device-callable piecewise Chebyshev Clenshaw evaluation and 4-point Gauss-Legendre cell-average kernels.
---

# Piecewise Clenshaw & Gauss-4 Cell-Average Kernels

One-dimensional and similarity ODE, BVP, and linear-eigenmode reference solutions (compressible Blasius/Crocco-Busemann boundary layers, nonlinear visco-resistive Becker MHD shocks, tearing eigenmodes) are solved to $10^{-15}$ in `amos_vv` and compiled directly into `src/lib/` as immutable `real(R_P), parameter` piecewise Chebyshev tables (`!$acc declare copyin(...)` and `!$omp declare target(...)`).

This architecture (Decision `D2` of [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1)) eliminates runtime file I/O, mutable host/device buffers, and the $O(\Delta x^2)$ error floor of linear table interpolation that otherwise masks fourth- and fifth-order finite-difference/WENO schemes.

## Mathematical Formulation

### Multi-Panel Chebyshev Projection & Clenshaw Recurrence

Given panel boundaries $x_1 < x_2 < \dots < x_{P+1}$ (`knots(1:n_panels+1)`), a coordinate $x \in [x_p, x_{p+1}]$ is located in $O(\log P)$ comparisons (`amos_clenshaw_find_panel`) and mapped to $s \in [-1, 1]$ via the midpoint-cancellation-free form:

$$s(x) = \frac{(x - x_p) - (x_{p+1} - x)}{x_{p+1} - x_p}.$$

Unlike $(2x - (x_p + x_{p+1})) / (x_{p+1} - x_p)$, subtracting the distances to both endpoints first preserves full relative precision when $x_{p+1} - x_p \ll |x_p|$ (e.g., $\sinh$-clustered sub-panels across thin shocks).

On panel $p$, the degree-$M$ ($M = n_{\text{coeff}} - 1$) Chebyshev expansion

$$f_p(s) = \sum_{k=0}^{M} c_{k,p} \, T_k(s)$$

is evaluated in `amos_clenshaw_eval_unit` through Clenshaw's backward three-term recurrence:

$$b_{M+1} = b_{M+2} = 0, \qquad b_k = 2 s \, b_{k+1} - b_{k+2} + c_{k,p} \quad (k = M, \dots, 1), \qquad f_p(s) = s \, b_1 - b_2 + c_{0,p}.$$

Simultaneous first-derivative evaluation (`amos_clenshaw_eval_d1_unit` / `amos_clenshaw_eval_d1_piecewise`) differentiates the recurrence in one pass:

$$b'_k = 2 b_{k+1} + 2 s \, b'_{k+1} - b'_{k+2} \quad (k = M, \dots, 1), \qquad \frac{\mathrm{d}f_p}{\mathrm{d}x} = \frac{2}{x_{p+1} - x_p}\left(b_1 + s \, b'_1 - b'_2\right).$$

Because every arithmetic operation in the recurrence is an IEEE-754 multiplication, addition, or subtraction (zero transcendental intrinsics), disabling FMA contraction (`fobis build --mode tests-nvf-oac-lto --varset "cc89 nofma"`) yields **bitwise identical (`max_diff == 0.0_R_P`)** outputs between sequential CPU execution and OpenACC GPU offload.

### 4-Point Gauss-Legendre Finite-Volume Cell Averages

Finite-difference (`FD`) solvers sample pointwise values $f(\mathbf{x}_{i,j,k})$, whereas high-order finite-volume (`FV`) solvers evolve cell averages

$$\bar{f}_{i,j,k} = \frac{1}{\Delta x \, \Delta y \, \Delta z} \int_{x_i - \Delta x/2}^{x_i + \Delta x/2} \int_{y_j - \Delta y/2}^{y_j + \Delta y/2} \int_{z_k - \Delta z/2}^{z_k + \Delta z/2} f(x, y, z) \, \mathrm{d}z \, \mathrm{d}y \, \mathrm{d}x.$$

Initializing or measuring an `FV` scheme higher than second order against midpoint values introduces an $O(h^2)$ initialization error. `amos_clenshaw` provides 38-digit 4-point Gauss-Legendre nodes and weights (`AMOS_GL4_NODES`, `AMOS_GL4_WEIGHTS`) with symmetric pairwise reduction (`amos_gl4_reduce_1d`, `amos_gl4_reduce_2d`, `amos_gl4_reduce_3d`), integrating polynomials up to degree $2 \times 4 - 1 = 7$ in every coordinate to machine round-off and achieving $O(h^8)$ truncation accuracy on smooth fields.

| Quadrature index $q$ | Reference node $\xi_q \in [-1, 1]$ | Normalized cell weight $\tilde{w}_q = w_q / 2$ |
|---:|---:|---:|
| `1` | $-\sqrt{\tfrac{3}{7} + \tfrac{2}{7}\sqrt{\tfrac{6}{5}}} \approx -0.8611363115940526$ | $\tfrac{18 - \sqrt{30}}{72} \approx 0.1739274225687269$ |
| `2` | $-\sqrt{\tfrac{3}{7} - \tfrac{2}{7}\sqrt{\tfrac{6}{5}}} \approx -0.3399810435848563$ | $\tfrac{18 + \sqrt{30}}{72} \approx 0.3260725774312731$ |
| `3` | $+\sqrt{\tfrac{3}{7} - \tfrac{2}{7}\sqrt{\tfrac{6}{5}}} \approx +0.3399810435848563$ | $\tfrac{18 + \sqrt{30}}{72} \approx 0.3260725774312731$ |
| `4` | $+\sqrt{\tfrac{3}{7} + \tfrac{2}{7}\sqrt{\tfrac{6}{5}}} \approx +0.8611363115940526$ | $\tfrac{18 - \sqrt{30}}{72} \approx 0.1739274225687269$ |

## Fortran API (`use amos`)

All procedures are `pure`, annotated with `!$acc routine seq` and `!$omp declare target`, and operate in working precision `R_P` (`R4P`, `R8P`, or host `R16P`).

| Procedure / Type | Role |
|---|---|
| `amos_params_t`, `amos_default_params()` | POD parameter contract (`gamma`, `r_gas`, `mu0_visc`, `prandtl`, `visc_law`, `wall_bc`, `eta_mhd`, `eps0`, `mu0_em`, ...) safe for OpenACC/OpenMP value transfer |
| `amos_clenshaw_eval_unit(s, n_coeff, coeff)` | Single-panel Clenshaw evaluation on $s \in [-1, 1]$ |
| `amos_clenshaw_eval_d1_unit(s, n_coeff, coeff, val, dval_ds)` | Simultaneous value and reference derivative $\mathrm{d}p/\mathrm{d}s$ |
| `amos_clenshaw_find_panel(x, n_panels, knots)` | Binary search returning panel index $p \in [1, n_{\text{panels}}]$ |
| `amos_clenshaw_eval_piecewise(x, n_panels, n_coeff, knots, coeff)` | Clamped multi-panel piecewise Clenshaw evaluation |
| `amos_clenshaw_eval_d1_piecewise(x, n_panels, n_coeff, knots, coeff, val, dval_dx)` | Clamped multi-panel value and physical derivative $\mathrm{d}f/\mathrm{d}x$ |
| `amos_clenshaw_eval_radial(x, y, z, cx, cy, cz, ...)` | Radial profile evaluation $f(\|\mathbf{x} - \mathbf{c}\|_2)$ |
| `amos_project_axis_3d(x, y, z, x0, y0, z0, alpha, beta)` | Projection onto unit axis $\mathbf{n}(\alpha, \beta) = (\cos\alpha\cos\beta, \sin\alpha\cos\beta, \sin\beta)$ |
| `amos_gl4_point(xc, dx, q)`, `amos_gl4_weight(q)` | Register-inlined 4-point Gauss-Legendre abscissae and normalized weights |
| `amos_gl4_reduce_1d`, `amos_gl4_reduce_2d`, `amos_gl4_reduce_3d` | Symmetric pairwise 1-D/2-D/3-D Gauss-4 cell-average reductions |
| `amos_clenshaw_cell_avg_1d`, `amos_clenshaw_cell_avg_2d_oriented`, `amos_clenshaw_cell_avg_3d_oriented` | Direct 4-, 16-, and 64-point cell-average evaluators of oriented 1-D Clenshaw tables |

### Example: OpenACC Offload Kernel

```fortran
use amos, only : I4P, R_P, amos_params_t, amos_default_params, &
                 amos_clenshaw_eval_piecewise, amos_clenshaw_cell_avg_3d_oriented

type(amos_params_t) :: params
params = amos_default_params()

!$acc parallel loop gang vector collapse(3) copyin(params) copyout(q_cell)
do k = 1, nk
   do j = 1, nj
      do i = 1, ni
         q_cell(i, j, k) = amos_clenshaw_cell_avg_3d_oriented( &
            xc=x(i), yc=y(j), zc=z(k), dx=dx, dy=dy, dz=dz, &
            nx=1.0_R_P, ny=0.0_R_P, nz=0.0_R_P, &
            x0=params%cx, y0=params%cy, z0=params%cz, &
            n_panels=NPAN, n_coeff=NCOEF, knots=KNOTS, coeff=COEFF)
      enddo
   enddo
enddo
!$acc end parallel loop
```

## Verification Gates (`amos_test_clenshaw`, `amos_test_device_core`)

| Test Target | Metric | `R8P` Gate | `R16P` Gate |
|---|---|---|---|
| Smooth periodic $f(x) = \exp(\sin x)$ on $[-\pi, \pi]$ ($P=8, M=34$) | $\max |f_{\text{Clenshaw}} - f|$ | $\le 5 \times 10^{-15}$ | $\le 1 \times 10^{-31}$ |
| Steep shock $f(x) = \tanh(x / 0.05)$ on $[-1, 1]$ ($P=24$ $\sinh$-stretched, $M=34$) | $\max |f_{\text{Clenshaw}} - f|$ | $\le 5 \times 10^{-15}$ | $\le 1 \times 10^{-31}$ |
| Tensor degree-$(7,7,7)$ 3-D polynomial cell average | $|\bar{P}_{\text{GL4}} - \bar{P}_{\text{exact}}|$ | $\le 2 \times 10^{-14}$ | $\le 1 \times 10^{-31}$ |
| Degree-8 3-D polynomial cell-average refinement ($h = 1.6 \to 0.8$) | $p_{\text{obs}} = \log_2(E_{2h}/E_h)$ | $\ge 7.95$ ($8.0000$) | $\ge 7.95$ ($8.0000$) |
| CPU vs RTX 4070 OpenACC (`--varset "cc89 nofma"`) | $\max |u_{\text{GPU}} - u_{\text{CPU}}|$ | `0.0_R_P` (bitwise) | host-only |
