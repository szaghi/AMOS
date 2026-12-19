---
title: "Add a SymPy / Clenshaw Fortran Truth Kernel"
description: Author a new symbolic manufactured solution or Chebyshev ODE kernel in Python, pass the _R_P kind-discipline auditor, and verify <= 1e-15 parity against 50-digit mpmath.
---

# Add a SymPy / Clenshaw Fortran Truth Kernel

Generated Fortran Truth modules in `src/lib/` (`amos_mms_ns_periodic.F90`, `amos_mms_ns_ib.F90`, `amos_mms_mhd.F90`, `amos_ode_bl.F90`, `amos_ode_mhd.F90`, `amos_em_exact.F90`, `amos_pic_cold.F90`) are never edited by hand: `python/.venv/bin/python scripts/gen_amos.py --check` rejects any manual diff in CI. To add a new manufactured solution or tabulated ODE projection, author a generator module under `python/src/amos_vv/codegen/` or `python/src/amos_vv/exact/` using `amos_vv.codegen.fortran_emitter`.

## The Four Invariants Every Generated `.F90` Kernel Must Pass

1. **Device-callable pure contract:** every public evaluator is `pure`, carries `!$acc routine seq` and `!$omp declare target`, and takes only scalar or explicit-shape array arguments plus `type(amos_params_t)`;
2. **Strict `_R_P` kind discipline (`audit_fortran_source`):** zero `d0` / `D0` exponents, zero legacy specific intrinsics (`dsin`, `dcos`, `dsqrt`, `dble`), zero bare `real(8)` kinds, zero integer-kinded real literals (`2_R_P` instead of `2.0_R_P`), and every line `<= 132` columns;
3. **Deterministic CSE (`cse_fortran_block`):** common subexpression elimination runs with `order="canonical"` so `gen_amos.py` emits byte-identical `.F90` output across Python platforms;
4. **Cross-language 50-digit `mpmath` parity:** a `pytest` test compiles the generated Fortran with `gfortran -std=f2018 -Wall -Wextra -Werror` and verifies `max |Fortran - mpmath(50 dps)| <= 1e-15` in `R8P`.

## End-to-End Runnable Example: 3-D Advection-Diffusion-Reaction MMS

The script below defines a 3-D nonlinear advection-diffusion-reaction ansatz $u(x, y, z, t)$ in SymPy, computes $S = \partial_t u + \mathbf{a}\cdot\nabla u - \kappa\nabla^2 u + \beta u^2$ symbolically, emits CSE `_R_P` Fortran declarations and statements, audits the generated module source, compiles it with `gfortran -Wall -Wextra -Werror`, and checks `<= 1e-15` agreement against 50-digit `mpmath`:

<<< @/examples_py/snippets/c06_custom_mms_codegen-custom_codegen.py{python}

<<< @/examples_py/output/c06_custom_mms_codegen.txt{text}

## Registering Your Generator in `scripts/gen_amos.py`

Once your standalone kernel passes `audit_fortran_source` and 50-digit `mpmath` parity:

1. Add its `(Path("src/lib/amos_<name>.F90"), render_<name>_module)` entry to `python/src/amos_vv/codegen/registry.py`;
2. Re-export its public symbols in `src/lib/amos.F90` (`private` by default, explicit `use ..., only :` and `public ::`);
3. Run `python/.venv/bin/python scripts/gen_amos.py` followed by `fobis build --mode tests-gnu-debug`, `tests-gnu-r4`, `tests-gnu-r16`, and `tests-nvf-oac-lto --varset "cc89 nofma"`.

<details><summary>The complete script (<code>docs/examples_py/src/c06_custom_mms_codegen.py</code>)</summary>

<<< @/examples_py/snippets/c06_custom_mms_codegen.py{python}

</details>
