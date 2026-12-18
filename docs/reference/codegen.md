---
title: SymPy-to-Fortran Codegen
description: Deterministic SymPy CSE code generation, static _R_P kind auditing, and cross-language mpmath parity.
---

# SymPy-to-Fortran Codegen & Cross-Language Parity

Hand-transcribing 3-D compressible viscous, variable-transport, or MHD manufactured source terms into Fortran invites sign errors, double-precision literal lock-in (`1.0d0`), and register-spilling expression swell on GPUs. AMOS generates every symbolic manufactured solution deterministically from `python/src/amos_vv/codegen/` via `scripts/gen_amos.py` and locks the generated `.F90` modules in step with `python/` through byte-drift and `mpmath` parity gates.

## Generation Contract (`amos_vv.codegen`)

1. **Common-Subexpression Elimination (`cse_fortran_block`):** Symbolic PDE expressions are factored with `sympy.cse(..., optimizations="basic", order="canonical")` into flat `tp*` / `ts*` scalar temporaries, bounding `nvfortran -acc -gpu=cc89,lto` compile times and GPU per-thread register pressure.
2. **Strict `_R_P` Kind Discipline (`expr_to_fortran`, `audit_fortran_source`):**
   - Rational numbers with non-terminating expansions emit as exact typed quotients `(2.0_R_P / 3.0_R_P)` so `R4P`, `R8P`, and `R16P` builds evaluate to full precision without decimal truncation.
   - Algebraic powers expand into register-friendly intrinsics (`x**2 -> (x * x)`, `x**(3/2) -> ((x) * sqrt(x))`), avoiding `pow()` libdevice calls in Sutherland's law.
   - Static auditing rejects any `d0`/`D0` literal, `dsqrt`/`dble` legacy intrinsic, bare `real(8)`, `double precision`, integer-kinded real literal (`2_R_P`), or line exceeding 132 columns.
3. **Zero Byte Drift (`scripts/gen_amos.py --check`):** Re-renders every registered target in memory, audits all `src/lib/*.F90` files, and fails with exit status `1` if any file on disk differs by a single byte.

```bash
# Regenerate all Fortran Truth modules from SymPy/SciPy definitions
python/.venv/bin/python scripts/gen_amos.py

# CI / gate drift verification (read-only)
python/.venv/bin/python scripts/gen_amos.py --check
```

## Seeded 3-D Periodic Navier-Stokes MMS (`amos_mms_ns_periodic`)

`src/lib/amos_mms_ns_periodic.F90` implements a smooth, asymmetric, time-dependent 3-D compressible viscous Fourier-conducting Navier-Stokes manufactured solution on $[0, L_x] \times [0, L_y] \times [0, L_z]$ matching FLUME's exact flux conventions (`adam_flume_dissipation_library.F90`):

$$\frac{\partial \mathbf{Q}}{\partial t} + \frac{\partial (\mathbf{F}^{\text{inv}}_x + \mathbf{F}^{\text{visc}}_x)}{\partial x} + \frac{\partial (\mathbf{F}^{\text{inv}}_y + \mathbf{F}^{\text{visc}}_y)}{\partial y} + \frac{\partial (\mathbf{F}^{\text{inv}}_z + \mathbf{F}^{\text{visc}}_z)}{\partial z} = \mathbf{S}(x, y, z, t),$$

with viscous stress and heat flux

$$\tau_{di} = \mu(T)\left(\frac{\partial u_i}{\partial x_d} + \frac{\partial u_d}{\partial x_i} - \frac{2}{3}(\nabla \cdot \mathbf{u})\delta_{di}\right) + \zeta (\nabla \cdot \mathbf{u})\delta_{di}, \qquad q_d = -\frac{\mu(T) c_p}{\mathrm{Pr}} \frac{\partial T}{\partial x_d}.$$

Through the chain-rule decomposition $\partial_{x_d} \mu(T) = \mu'(T) \, \partial_{x_d} T$ (`amos_mms_ns_viscosity`), a single generated CSE kernel supports all three FLUME viscosity models (`AMOS_VISC_CONSTANT`, `AMOS_VISC_SUTHERLAND`, and `AMOS_VISC_POWER`), reducing identically to 3-D compressible Euler when `params%mu0_visc = 0.0_R_P`.

| Fortran Procedure (`use amos`) | Purpose |
|---|---|
| `amos_mms_ns_viscosity(temp, params, mu_val, dmu_dt)` | Dynamic viscosity $\mu(T)$ and $\mathrm{d}\mu/\mathrm{d}T$ for constant, Sutherland, and power-law models |
| `amos_mms_ns_periodic_primitive(x, y, z, t, params, rho, u, v, w, p, temp)` | Pointwise primitive fields $(\rho, u, v, w, p, T)$ |
| `amos_mms_ns_periodic_state(x, y, z, t, params, q)` | Pointwise conservative vector $\mathbf{Q} = (\rho, \rho u, \rho v, \rho w, \rho E)^T$ (`FD` evaluation) |
| `amos_mms_ns_periodic_source(x, y, z, t, params, s)` | Pointwise manufactured residual source $\mathbf{S}(x, y, z, t)$ (`SELAH` stage-time forcing) |
| `amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg, s_avg)` | 64-point 4-pt Gauss-Legendre 3-D cell averages of $\mathbf{Q}$ and $\mathbf{S}$ (`FV` evaluation) |

## Orthogonal `mpmath` Flux-Divergence Parity Gate

To prevent a bug in the symbolic generator from baking into both the Fortran code and its Python test (`ai-research-verification` Rule 2), `eval_mms_ns_periodic_mpmath` computes $\mathbf{S}$ **without using the SymPy derivative tree**: it evaluates the conservative fluxes $(\mathbf{F}_x, \mathbf{F}_y, \mathbf{F}_z)$ directly in 55-digit `mpmath` arithmetic using complex-step velocity/temperature gradients ($\varepsilon = 10^{-30}$) and fourth-order finite-difference flux divergences ($h = 10^{-12}$, truncation $O(10^{-48})$).

| Parity Check (`test_codegen_parity.py`, `amos_test_mms_ns_periodic`) | Sample Size | Bound |
|---|---|---|
| Compiled Fortran (`gfortran -O3`) vs 50-digit `mpmath` state $\mathbf{Q}$ | 1,000 random 3-D $(x, y, z, t)$ points across all 3 viscosity laws | $\max |\mathbf{Q}_{\text{F90}} - \mathbf{Q}_{\text{mp}}| \le 5 \times 10^{-14}$ |
| Compiled Fortran (`gfortran -O3`) vs 50-digit `mpmath` source $\mathbf{S}$ | 1,000 random 3-D $(x, y, z, t)$ points across all 3 viscosity laws | $\max |\mathbf{S}_{\text{F90}} - \mathbf{S}_{\text{mp}}| \le 5 \times 10^{-14}$ |
| CPU vs RTX 4070 OpenACC (`amos_mms_ns_periodic_cell_avg`, Sutherland law) | $6^3 \times 64 = 13{,}824$ quadrature evaluations | $\max |\Delta| \le 1 \times 10^{-14}$ |
