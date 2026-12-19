---
title: "SO(3) Rotations & Tilted 3-D Reference Frames"
description: Expose directional stencil and flux-splitting bugs by tilting 1-D/axisymmetric Blasius, Becker MHD, coil, and Whistler solutions across all three Cartesian axes.
---

# `SO(3)` Rotations & Tilted 3-D Reference Frames

Testing a 3-D Cartesian solver only on axis-aligned 1-D shocks, boundary layers, or plasma waves (`alpha_rot = 0`, `beta_rot = 0`) leaves `y`- and `z`-flux Jacobians, cross-derivative viscous terms $\partial_x(\mu \partial_y u)$, and transverse magnetic divergence terms completely unexercised. A transposed index in `fy` or `fz` passes every `x`-aligned shock tube bit for bit and fails immediately in 3-D production runs.

Every 1-D or axisymmetric truth in AMOS embeds into 3-D through a right-handed orthonormal rotation matrix $\mathbf{R}(\alpha, \beta) \in \mathrm{SO}(3)$ controlled by two scalar fields on `type(amos_params_t)`:

- `params%alpha_rot` (`real(R_P)`, radians): azimuthal rotation angle;
- `params%beta_rot` (`real(R_P)`, radians): polar / elevation tilt angle;
- `params%cx, params%cy, params%cz`: physical anchor point $\mathbf{x}_0$ in laboratory coordinates.

## The Three Frame Helpers & Their Column Conventions

Each physics module exposes its exact `pure`, `!$acc routine seq` frame constructor so your boundary conditions, inflow profiles, and post-processing projections share the identical machine-orthonormal triad (`|R^T R - I| <= 1e-15`, `det(R) == +1`):

| Frame Helper | Triad Columns `(col 1, col 2, col 3)` | Consumed By |
|---|---|---|
| `amos_ode_bl_frame(alpha, beta, e_s, e_n, e_b)` | `(streamwise e_s, wall-normal e_n, spanwise e_b)` | `amos_ode_bl_primitive`, `amos_ode_bl_state`, `amos_ode_bl_cell_avg` |
| `amos_ode_mhd_frame(alpha, beta, e_n, e_t, e_b)` | `(shock/sheet normal e_n, tangential e_t, binormal e_b)` | `amos_ode_mhd_primitive`, `amos_ode_mhd_state`, `amos_ode_mhd_cell_avg`, `amos_ode_mhd_tearing_eq_source` |
| `amos_em_frame_3d(alpha, beta, e1, e2, e3)` | `(transverse e1, transverse e2, symmetry/wave axis e3)` | `amos_em_circular_loop_*`, `amos_em_mie_pec_*`, `amos_pic_whistler_*`, `amos_pic_quiet_beam_*` |

Note that `amos_ode_bl_cell_avg`, `amos_ode_mhd_cell_avg`, `amos_em_circular_loop_cell_avg`, and `amos_pic_whistler_cell_avg` integrate over the **3-D Cartesian cell** $[x_c - \Delta x/2, x_c + \Delta x/2] \times [y_c - \Delta y/2, y_c + \Delta y/2] \times [z_c - \Delta z/2, z_c + \Delta z/2]$ using 64-point 3-D Gauss-Legendre quadrature whenever the profile varies across all three rotated coordinates!

## Verifying Orthonormality & 3-D Vector Covariance

Choose non-commensurate oblique angles such as `alpha = 0.61_R_P` and `beta = 0.43_R_P` so all nine entries of $\mathbf{R}$ are non-zero and distinct. Scalar conservative quantities ($\rho$, $\rho E$) remain invariant under $\mathbf{x}_{\text{lab}} = \mathbf{x}_0 + \mathbf{R}\,\mathbf{x}_{\text{loc}}$, while 3-vectors ($\rho\mathbf{u}$, $\mathbf{B}$, $\mathbf{A}$, $\mathbf{D}$, $\mathbf{J}$) transform covariantly as $\mathbf{v}_{\text{lab}} = \mathbf{R}\,\mathbf{v}_{\text{loc}}$ to machine precision:

<<< @/examples/snippets/c02_so3_tilted_triad-so3_triads.F90{fortran}

<<< @/examples/output/c02_so3_tilted_triad.txt{text}

<details><summary>The complete program (<code>docs/examples/src/c02_so3_tilted_triad.F90</code>)</summary>

<<< @/examples/snippets/c02_so3_tilted_triad.F90{fortran}

</details>
