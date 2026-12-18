---
title: Changelog
---

# Changelog

All notable changes to **AMOS** are documented in this file and tracked against [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1).

## [v0.1.0] - 2026-12-18

### Added

- **Fortran Core & Clenshaw Spine (`src/lib/amos_parameters.F90`, `src/lib/amos_clenshaw.F90`):**
  - 38-digit `_R_P` mathematical constants, 4-point Gauss-Legendre nodes/weights, `FLUME`/`PRISM`/`RUTH` state-vector indices, and POD `amos_params_t` parameter contract across `R4P`, `R8P`, and host `R16P`.
  - `pure`, `!$acc routine seq`, `!$omp declare target` single-panel and binary-searched multi-panel Chebyshev Clenshaw value and first-derivative evaluators (`<= 5e-15` in `R8P`, `<= 1e-31` in `R16P`) with bitwise CPU–GPU parity under `--varset "cc89 nofma"`.
  - 1-D, 2-D, and 3-D 4-point tensor-product Gauss-Legendre cell-average reductions (`p_obs = 8.00` on smooth fields, exact up to degree 7 in every coordinate).
- **SymPy-to-Fortran CSE Codegen & Parity (`scripts/gen_amos.py`, `amos_vv.codegen`, `amos_mms_ns_periodic.F90`):**
  - Deterministic CSE `_R_P` Fortran emitter, static kind-discipline auditor, and `--check` zero-byte-drift gate.
  - 3-D periodic compressible viscous Fourier-conducting Navier-Stokes MMS supporting constant, Sutherland, and power-law viscosity, verified across 1,000 random 3-D space-time points (`max|F90 - mpmath| <= 5e-14`) against an orthogonal 50-digit `mpmath` complex-step/FD flux-divergence oracle.
- **`AdamRun` Multi-Rank Octree/Forest Reader & Zone Norms (`amos_vv.adam_io`, `amos_vv.observables.norms`):**
  - Canonical reader for single-realm `*.ini`, multi-realm `forest.ini` manifests, `*-proc*.h5` XH5F checkpoints (automatic ghost stripping and canonical spatial ordering), and all three `*_history.dat` / `*-residuals.dat` formats.
  - Disjoint 3-D topological fluid cell classification (`ib_skin`, `bc_skin`, `amr_2to1_skin`, `bulk`) and Neumaier-compensated positive-norm `L1`/`L2`/`Linf` operators verified by a 64-block 2-level AMR `--self-test` (`p_obs` within `+-0.006` of `[5.00, 2.00, 2.00]`, `1`-rank vs `4`-rank difference `0.0`).
- **`Comparator`-Sealed `V0`–`V3` Harness & Vault Auditor (`amos_vv.harness`, `amos_vv.vault_audit`, `amos` CLI):**
  - `amos verify`, `amos audit-vault`, and `amos self-test` CLI enforcing clean git trees under `--require-sealed`, `0 skipped` assertions, mandatory `scope_exclusions`, explicit `delta_model` on `V3`, `< 500 KB` strict-FP64 HDF5 vault checks, and `T1`/`T2` JSON + Markdown certificates.
- **Sumi Family Visual Identity (`docs/brand/`):**
  - *Kabe ni sagefuri* 壁に下げ振り mark in *Hisui* 翡翠 (`#007268` / `#45e3c8`) on `similitudo.eu` grey (`#eaebed`) and silver ink (`#0e1116`), VitePress documentation site, and verification figure pipeline (`python/scripts/make_doc_figures.py`).
