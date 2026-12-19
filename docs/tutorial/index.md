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

Every code snippet and program output included across these pages is compiled against `lib/gnu/static/libamos.a`
(`bash scripts/docs_examples.sh`) or executed against `amos_vv` (`python/scripts/make_py_examples.py`) and drift-checked
in CI:

<<< @/examples/snippets/t00_quickstart-loop.F90{fortran}

<<< @/examples/output/t00_quickstart.txt{text}

And from the Python Truth & `Comparator` CLI side:

<<< @/examples_py/snippets/t00_quickstart_cli-audit_api.py{python}

<<< @/examples_py/output/t00_quickstart_api.txt{text}
