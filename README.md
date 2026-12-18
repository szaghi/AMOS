# AMOS

**A**nalytical, **M**anufactured and **O**rthogonal **S**olutions: verified reference solutions, manufactured sources
and V&V oracles for HPC, in modern Fortran and Python.

[![CI](https://github.com/szaghi/AMOS/actions/workflows/ci.yml/badge.svg)](https://github.com/szaghi/AMOS/actions/workflows/ci.yml)
[![Matrix](https://github.com/szaghi/AMOS/actions/workflows/matrix.yml/badge.svg)](https://github.com/szaghi/AMOS/actions/workflows/matrix.yml)
[![Fortran](https://img.shields.io/badge/Fortran-modern-734f96?logo=fortran&logoColor=white)](https://fortran-lang.org/)
[![License: GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE.gpl3.md)
[![License: BSD-2](https://img.shields.io/badge/license-BSD--2--Clause-blue)](LICENSE.bsd-2.md)
[![License: BSD-3](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE.bsd-3.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE.mit.md)

AMOS is the metrological plumb line (Amos 7:7–8) for the solvers of [ADAM](https://github.com/szaghi/adam) (`FLUME` and
`PRISM`), following the conventions of [SETH](https://github.com/szaghi/SETH), [SELAH](https://github.com/szaghi/SELAH),
[GIDEON](https://github.com/szaghi/GIDEON), [RUTH](https://github.com/szaghi/RUTH) and
[ELISHA](https://github.com/szaghi/ELISHA). It separates two truths inside one lockstep repository:

- **Fortran Truth (`src/lib/`)** — zero-dependency, `pure`, device-callable (`!$acc routine seq`,
  `!$omp declare target`) kernels for symbolic Method of Manufactured Solutions (including curved level-set immersed
  boundaries), closed-form analytical fields and compile-time piecewise Chebyshev Clenshaw projections of 1-D
  ODE/BVP/eigenmode solutions.
- **Python Truth (`python/`)** — SymPy/SciPy code-generation, strict-FP64 pseudo-spectral and continuum Vlasov–Maxwell
  companion solvers, physics-audited external reference packs (`HDF5` + `TOML`), self-tested AMR observable extractors
  and `Comparator`-sealed `V0–V3` V&V gates.

**Status.** The repository is seeded: the Fortran and Python build/test skeletons and CI are in place; no oracle is in
the library yet. The plan is [issue #1](https://github.com/szaghi/AMOS/issues/1).

```bash
fobis fetch && fobis build --mode tests-gnu && bash scripts/run_tests.sh
make -C python test && make -C python lint
```

Documentation: https://szaghi.github.io/AMOS/. License: your choice of GPL-3.0-or-later, BSD-2-Clause, BSD-3-Clause
or MIT.
