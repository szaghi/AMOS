# Quick Start

As a FoBiS dependency in your solver's `fobos`:

```ini
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master
AMOS     = https://github.com/szaghi/AMOS :: branch=main
```

In Fortran:

```fortran
use amos, only : I4P, R8P, R_P
```

In Python (from `python/.venv`):

```bash
cd python && make test
```
