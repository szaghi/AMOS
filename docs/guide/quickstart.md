---
title: Quick Start
description: Minimal end-to-end compiled Fortran and executed CLI recipes for calling AMOS kernels on CPU/GPU and certifying runs with amos verify.
---

# Quick Start

Every code snippet and terminal output below is compiled against `lib/gnu/static/libamos.a` (`scripts/docs_examples.sh`) or executed against `amos_vv` (`python/scripts/make_py_examples.py`).

## 1. Consume Fortran Truth in a Solver (`use amos`)

Add `AMOS` to your solver's `fobos` (or `fpm.toml`):

```ini
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master
AMOS     = https://github.com/szaghi/AMOS :: branch=main
```

Evaluate a 3-D periodic compressible Navier-Stokes Gauss-4 cell-averaged state and manufactured source on the host:

<<< @/examples/snippets/t00_quickstart-loop.F90{fortran}

<<< @/examples/output/t00_quickstart.txt{text}

Or offload AMOS `!$acc routine seq` kernels directly inside a collapsed 3-D OpenACC device loop using `copyin(params)` and fixed-size `private` locals (see [Chapter 7](/tutorial/07-gpu-openacc-precision) and [Race-Free GPU Device Loops](/cookbook/device-loops-and-precision)):

<<< @/examples/snippets/t07_gpu_precision-openacc_loop.F90{fortran}

<<< @/examples/output/t07_gpu_precision.txt{text}

## 2. Run Self-Tests, Vault Audits & `Comparator` Gates (`amos`)

Verify all five 2-level AMR observable self-tests (`norms`, `ib_wake`, `turbulence_mhd`, `em_spectral`, `pic_kinetics`):

<<< @/examples_py/output/t08_selftest_all.txt{text}

Audit every `< 500 KB` HDF5 + TOML external and orthogonal pack in `python/vault/`:

<<< @/examples_py/output/t09_audit_repo_vault.txt{text}

Evaluate a sealed `V1-V3` gate across ADAM run directories to emit a `T2` provenance certificate (`0 skipped` assertions):

```bash
python/.venv/bin/amos verify \
  --spec flume/mms_ns_periodic_v1 \
  --runs run_coarse run_medium run_fine \
  --require-sealed \
  --cert-json v1_cert.json \
  --cert-md v1_cert.md
```

Continue with the progressive [10-Chapter Tutorial](/tutorial/) or jump to a specific task in the [9-Recipe Cookbook](/cookbook/).
