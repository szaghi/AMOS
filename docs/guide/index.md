# About AMOS

**AMOS** (**A**nalytical, **M**anufactured and **O**rthogonal **S**olutions) is the verification and validation
truth authority for [ADAM](https://github.com/szaghi/adam) (`FLUME` and `PRISM`), named after the plumb line of Amos
7:7–8.

It holds two strictly separated halves in one lockstep repository:

1. **Fortran Truth (`src/lib/`)** — pure, zero-dependency, device-callable (`!$acc routine seq`, `!$omp declare target`)
   kernels for symbolic Method of Manufactured Solutions (including curved level-set immersed boundaries), closed-form
   analytical solutions and compile-time piecewise Chebyshev Clenshaw projections of 1-D ODE/BVP/eigenmode truths.
2. **Python Truth (`python/`)** — the SymPy/SciPy code-generation engine, strict-FP64 pseudo-spectral and continuum
   Vlasov–Maxwell companion solvers, physics-audited external reference packs (`HDF5` + `TOML`), self-tested AMR
   observable operators and the `Comparator`-sealed `V0–V3` gate runner.

The implementation roadmap is tracked in [GitHub issue #1](https://github.com/szaghi/AMOS/issues/1).
