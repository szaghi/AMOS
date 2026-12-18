# `amos-vv` — Python Truth Package of AMOS

Self-contained Python Truth package of [AMOS](https://github.com/szaghi/AMOS), kept strictly outside `../src/` so
FoBiS's Fortran scanner never traverses Python sources or HDF5 vault files.

```bash
make dev
make test
make lint
```
