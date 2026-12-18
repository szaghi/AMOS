# Installation

## Fortran library (`src/lib/`)

Fetch [PENF](https://github.com/szaghi/PENF) and build with [FoBiS.py](https://github.com/szaghi/FoBiS):

```bash
git clone https://github.com/szaghi/AMOS && cd AMOS
fobis fetch
fobis build --mode static-gnu
fobis build --mode tests-gnu && bash scripts/run_tests.sh
```

Or build with `fpm`:

```bash
fpm build
fpm test
```

## Python truth package (`python/`)

Create the virtual environment and install editable development dependencies via `make`:

```bash
make -C python dev
make -C python test
make -C python lint
```
