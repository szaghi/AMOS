# CLAUDE.md

This file provides guidance to Claude Code and AI agents when working with code in this repository.

## What AMOS is

**AMOS** (**A**nalytical, **M**anufactured and **O**rthogonal **S**olutions) is the verification and validation truth
factory, audited reference vault, and `Comparator`-sealed gate harness for ADAM (`~/fortran/adam`, applications `FLUME`
and `PRISM`). Sibling of SETH, SELAH, GIDEON, RUTH and ELISHA (`~/fortran/{SETH,SELAH,GIDEON,RUTH,ELISHA}`).

AMOS holds **two strictly separated halves** in one lockstep repository:

1. **Fortran Truth (`src/lib/`)** — pure, zero-dependency (only `PENF` kinds), device-callable (`!$acc routine seq`,
   `!$omp declare target`) kernels compiled into ADAM via `fobis fetch`: symbolic MMS states and sources, algebraic
   level-set surfaces matching `FOSSIL`, closed-form analytical fields, and compile-time `real(R_P), parameter`
   piecewise Chebyshev Clenshaw projections of 1-D ODE/BVP/eigenmode solutions (both pointwise for `FD` and 4-point
   Gauss–Legendre cell-average for `FV`).
2. **Python Truth (`python/`, outside `src/` so FoBiS never scans it)** — the `amos_vv` Python package (`pyproject.toml`
   + `.venv`): SymPy/SciPy generators (`scripts/gen_amos.py`), strict-FP64 `NumPy`/`CuPy` pseudo-spectral and continuum
   Vlasov–Maxwell companion solvers, physics-audited HDF5+TOML reference packs (`< 500 KB` each, never raw 3-D
   checkpoints), one canonical `AdamRun` multi-rank octree/forest reader with topological zone classification (`bulk`,
   `amr_2to1_skin`, `ib_skin`, `bc_skin`), self-tested quantitative observable operators, and the `Comparator`-sealed
   `V0–V3` `amos verify` gate engine.

## The plan lives in GitHub issue #1, not in the repository

`szaghi/AMOS#1` is the only copy of the roadmap: steps, decisions `D1–D9`, standing gates, and status table. Update it
with the `plan-issue` skill (`~/.claude/skills/plan-issue/scripts/plan-issue`). Read `szaghi/AMOS#1` (`gh api
repos/szaghi/AMOS/issues/1 --jq .body`) before implementing any step.

Key architectural invariants locked in §3 Decisions of `#1`:

- **Separation of trees:** `src/` is 100% pure Fortran. Python code, `.venv`, and HDF5 vault packs live exclusively
  under `python/` (plus the top-level generator entry point `scripts/gen_amos.py`).
- **No runtime I/O or mutable state in Fortran Truth:** every routine in `src/lib/` is `pure`, `!$acc routine seq` and
  `!$omp declare target`, taking scalar/explicit-shape dummies and a POD `amos_params_t` struct.
- **Strict FP64 in Python Truth:** all ODE, spectral, and observable reductions run in `float64`/`complex128` with
  Neumaier/pairwise summation and positive-norm denominators (`CLAUDE-gpu.md`).
- **Mandatory `--self-test` on observables:** every operator in `amos_vv.observables` must carry an analytical self-test
  on a synthetic 2-level AMR octree asserting design accuracy and multi-file rank invariance (`< 1e-14`).
- **`Comparator` anti-gaming seal (`ai-research-verification`):** `amos verify --require-sealed` must verify
  `git status --porcelain` is empty inside `AMOS`, enforce `passed == expected_assertions` and `skipped == 0`, and emit
  a `T2` provenance certificate; `--local-spec` is permitted only without `--require-sealed` and stamps
  `T1 (UNSEALED_LOCAL_SPEC)`.

## Commands

Toolchain paths and versions follow `~/.claude/CLAUDE.md` (`gfortran 16.2.0`, `nvfortran 26.9`).

### Fortran (`src/lib/`, `src/tests/`)

```bash
fobis fetch                                                                  # PENF into src/third_party/
fobis build --mode static-gnu                                                # lib/gnu/static/libamos.a
fobis build --mode tests-gnu && bash scripts/run_tests.sh                    # R8P test suite
fobis build --mode tests-gnu-debug && bash scripts/run_tests.sh              # bounds & FPE checks
fobis build --mode tests-gnu-r4 && bash scripts/run_tests.sh --exe-dir exe-r4
fobis build --mode tests-gnu-r16 && bash scripts/run_tests.sh --exe-dir exe-r16
fobis build --mode tests-nvf-oac-lto && bash scripts/run_tests.sh            # OpenACC + device LTO (cc89 default)
fobis rule --ex makecoverage-analysis                                        # CI coverage gate
fobis rule --ex makedoc                                                      # VitePress docs build
fobis scaffold status --strict                                               # scaffold drift gate
```

### Python (`python/`)

Follow `~/.claude/skills/python-conventions/SKILL.md` (always invoke tools through `python/.venv/bin/` via `make -C python`):

```bash
make -C python dev       # create python/.venv and install editable .[dev]
make -C python test      # pytest with coverage
make -C python lint      # ruff check + ruff format --check (read-only)
make -C python fmt       # ruff auto-fix + format
```
