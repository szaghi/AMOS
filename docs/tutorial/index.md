---
title: Tutorial
description: Ten progressive hands-on chapters covering every Fortran Truth kernel, OpenACC GPU execution, AdamRun AMR observables, spectral companions, and Comparator-sealed gates.
---

# Tutorial

This progressive ten-chapter tutorial walks through every subsystem of AMOS, from a single Clenshaw and Gauss-4 cell
average in Fortran to multi-rank AMR topological zone norms, orthogonal spectral/continuum companions, and
`Comparator`-sealed `T2` verification certificates.

Every code snippet and program output included across these pages is compiled against `lib/gnu/static/libamos.a`
(`bash scripts/docs_examples.sh`) or executed against `amos_vv` (`python/scripts/make_py_examples.py`) and drift-checked
in CI:

<<< @/examples/snippets/t00_quickstart-loop.F90{fortran}

<<< @/examples/output/t00_quickstart.txt{text}

And from the Python Truth & `Comparator` CLI side:

<<< @/examples_py/snippets/t00_quickstart_cli-audit_api.py{python}

<<< @/examples_py/output/t00_quickstart_api.txt{text}
