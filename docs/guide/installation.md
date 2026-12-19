---
title: Installation
description: Building AMOS Fortran Truth with FoBiS.py or fpm (CPU, R4P, R16P, OpenACC and OpenMP GPU) and installing the amos_vv Python harness.
---

# Installation

## 1. Fortran Truth Library (`src/lib/`)

Fetch [PENF](https://github.com/szaghi/PENF) into `src/third_party/` and build with [FoBiS.py](https://github.com/szaghi/FoBiS) (`>= 3.8`):

```bash
git clone https://github.com/szaghi/AMOS && cd AMOS
fobis fetch

# Static double-precision (R8P) library -> lib/gnu/static/libamos.a
fobis build --mode static-gnu

# Standard R8P, debug, single-precision (R4P), and quadruple-precision (R16P) test suites
fobis build --mode tests-gnu && bash scripts/run_tests.sh
fobis build --mode tests-gnu-debug && bash scripts/run_tests.sh
fobis build --mode tests-gnu-r4 && bash scripts/run_tests.sh --exe-dir exe-r4
fobis build --mode tests-gnu-r16 && bash scripts/run_tests.sh --exe-dir exe-r16
```

### NVIDIA OpenACC & OpenMP GPU Offload (`nvfortran`)

Default GPU compute capability is `cc89` (Ada); override with `--varset cc80`, `--varset cc90`, or `--varset iac` (`cc80,cuda12.9` for A30 clusters), and add `nofma` when asserting strict bitwise CPU-GPU equivalence:

```bash
fobis build --mode tests-nvf-oac-lto --varset "cc89 nofma" && bash scripts/run_tests.sh
fobis build --mode tests-nvf-omp && OMP_TARGET_OFFLOAD=MANDATORY bash scripts/run_tests.sh
```

### Fortran Package Manager (`fpm`)

```bash
fpm build
fpm test
```

## 2. Python Truth & Harness (`python/`, `amos-vv`)

Requires Python `>= 3.11`. Always work inside `python/.venv` via `make -C python`:

```bash
make -C python dev       # create python/.venv and install editable amos-vv[dev]
make -C python test      # run pytest suite with >= 90% coverage gate
make -C python lint      # run ruff check and ruff format --check
```

Optional CUDA GPU acceleration for multi-dimensional spectral/continuum companions (`CuPy`):

```bash
python/.venv/bin/pip install -e "python[gpu,dev]"
```
