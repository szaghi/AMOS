---
title: Changelog
---

# Changelog

All notable changes to **AMOS** are documented in this file and tracked against [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1).

## [v0.2.0] - 2026-12-18

### Added

- **Curved 3-D Level-Set Navier-Stokes MMS (`src/lib/amos_levelsets.F90`, `src/lib/amos_mms_ns_ib.F90`):**
  - Algebraic sphere and triaxial ellipsoid level-set evaluators and SymPy-CSE-generated 3-D compressible viscous-conductive Navier-Stokes MMS supporting exact curved no-slip (`|u| <= 1e-15`), isothermal (`T == T_w`), and adiabatic (`|grad(T).n| <= 1e-15`) wall modes across constant, Sutherland, and power-law viscosity.
  - Exact rational closed-form sphere surface integrals `(C_dp, C_dv, Nu)` verified against `32 x 64` `S^2` Gauss-Legendre quadrature (`<= 1e-13`) and 45-digit `mpmath` flux divergence (`<= 1e-13`).
- **3-D-Tilted Supersonic Compressible Blasius & Crocco-Busemann BVPs (`src/lib/amos_ode_bl.F90`, `amos_vv.exact.compressible_bl`):**
  - 15 similarity presets (`M_inf in {0.5, 2.0, 4.0}`, Sutherland/power/constant viscosity, adiabatic and isothermal `T_w = 2 T_inf`, plus `Pr = 1` Crocco-Busemann enthalpy-integral verification modes) projected directly in physical coordinate `zeta = Y(eta)` onto scalar-indexed `12 x 28` Clenshaw tables (`<= 5e-14` parity across 3-D tilted `SO(3)` frames).
- **Self-Tested 3-D Sharp-IB Wake Observables & Nagata DNS Vault Pack (`amos_vv.observables.ib_wake`, `external/nagata_sphere`):**
  - Rank-order-invariant stitched fine-level `3 x 3 x 3` outward-shifted triquadratic extractors for `C_dp, C_dv, Nu, theta_sep, L_r/D, Delta/D, St` (`p_obs = 2.52-2.67` on 2-level AMR MMS self-test, `0.0` 1-rank vs 4-rank difference).
  - Audited `external/nagata_sphere` (`59.1 KB`, 6 physics checks) from Nagata et al. (2016, 2018) and Riahi et al. (2018) plus sealed `V3` gate `flume.nagata_sphere_supersonic` (`delta_model = 0.015`).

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
