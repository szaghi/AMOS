---
title: Tutorial
description: Ten progressive hands-on chapters covering every Fortran Truth kernel, OpenACC GPU execution, AdamRun AMR observables, spectral companions, and Comparator-sealed gates.
---

# Tutorial

This progressive ten-chapter tutorial walks through every subsystem of AMOS, from a single Clenshaw and Gauss-4 cell
average in Fortran to multi-rank AMR topological zone norms, orthogonal spectral/continuum companions, and
`Comparator`-sealed `T2` verification certificates.

| Chapter | Focus & What You Verify |
|---|---|
| [1. The Plumb Line: Clenshaw & Gauss-4](/tutorial/01-plumb-line) | POD `amos_params_t`, piecewise Clenshaw $f$ and $f'$, and why Gauss-4 cell averages ($p_{\text{obs}} = 7.97$) beat $O(h^2)$ midpoint initialization |
| [2. 3-D Periodic Navier–Stokes MMS & RK Stages](/tutorial/02-periodic-ns-mms) | 4th-order 3-D compressible NS flux balance across `constant`/`Sutherland`/`power-law` viscosity and `SSP-RK(3,3)` stage-time source injection |
| [3. Curved Immersed Boundaries & Supersonic Boundary Layers](/tutorial/03-sharp-ib-wakes) | Sphere/ellipsoid level-set isothermal (`phi`) & adiabatic (`phi^2`) no-slip MMS, exact `(C_dp, C_dv, Nu)` loads, and `SO(3)`-tilted supersonic Blasius/Crocco–Busemann profiles |
| [4. Visco-Resistive MHD, Becker Shocks & Tearing Modes](/tutorial/04-mhd-shocks-tearing) | 9-variable solenoidal gravitating MHD + GLM/EGLM MMS (`B = 0` bitwise NS reduction), rotated Becker fast-MHD shocks, and Harris-sheet tearing eigenmodes |
| [5. PRISM Coils, PEC Cavities, 3-D Mie & Dispersive Plasma Slabs](/tutorial/05-prism-em-coils-fresnel) | AGM elliptic loops, 3-D PEC-cavity Green's toroidal coils, 3-D PEC Mie scattering, Redheffer magnetized cold-plasma slabs, and discrete $D(G)_6$ $t_0$ solves |
| [6. Two-Stage Vlasov–Maxwell PIC Verification](/tutorial/06-pic-quiet-and-vlasov) | Stage 1 noiseless nonlinear cold Whistler (`sinc` orbits) & quiet beams (`T = 0`), then Stage 2 Fried–Conte `Z(zeta)` roots & 1D3V continuum Vlasov–Maxwell saturation |
| [7. On the GPU & Across Precisions (`R4P` / `R8P` / `R16P`)](/tutorial/07-gpu-openacc-precision) | Race-free `!$acc parallel loop` usage (`copyin(params)` + fixed-size `private` locals), RTX 4070 `cc89,lto,nofma` bitwise parity, and 32/64/128-bit builds |

Every code snippet and program output included across these pages is compiled against `lib/gnu/static/libamos.a`
(`bash scripts/docs_examples.sh`) or executed against `amos_vv` (`python/scripts/make_py_examples.py`) and drift-checked
in CI:

<<< @/examples/snippets/t00_quickstart-loop.F90{fortran}

<<< @/examples/output/t00_quickstart.txt{text}

And from the Python Truth & `Comparator` CLI side:

<<< @/examples_py/snippets/t00_quickstart_cli-audit_api.py{python}

<<< @/examples_py/output/t00_quickstart_api.txt{text}
