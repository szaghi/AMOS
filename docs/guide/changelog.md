---
title: Changelog
---

# Changelog

All notable changes to **AMOS** are documented in this file and tracked against [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1) and [`szaghi/AMOS#2`](https://github.com/szaghi/AMOS/issues/2).

## [Unreleased]

### Added

- **10-Chapter Progressive Tutorial & 9-Recipe Cookbook (`docs/tutorial/`, `docs/cookbook/`, `szaghi/AMOS#2`):**
  - Complete hands-on Tutorial covering Clenshaw & Gauss-4 cell averages, 3-D periodic Navier-Stokes MMS & `SSP-RK(3,3)` stage injection, curved sharp-IB level-set wakes & `SO(3)`-tilted supersonic boundary layers, visco-resistive MHD / Becker shocks / tearing modes, `PRISM` elliptic/PEC-cavity coils, 3-D PEC Mie scattering, dispersive Fresnel plasma slabs, two-stage cold-to-kinetic Vlasov-Maxwell PIC verification, OpenACC GPU LTO + `R4P`/`R8P`/`R16P` precision portability, `AdamRun` topological AMR zones, orthogonal companions & `< 500 KB` vault packs, and `Comparator`-sealed `T2` gates.
  - Nine task-oriented Cookbook recipes covering tier/oracle selection, `FD` vs `FV` RK stage-time forcing, `SO(3)` tilted reference triads, race-free GPU device loops & positive-norm reductions, AMR seam vs IB order-collapse diagnosis, all six `GateSealError`/`VaultAuditError` refusal modes, adding SymPy/Clenshaw `.F90` kernels, ingesting `< 500 KB` vault packs, and writing custom rank-invariant AMR observables.
- **Zero-Drift Executable Example, Figure, Cast & HTML Link Pipelines (`scripts/docs_examples.sh`, `python/scripts/`):**
  - `11` compiled Fortran example programs (`docs/examples/`, gated in CI via `.github/workflows/docs-examples.yml`), RTX 4070 `nvfortran 26.9` OpenACC LTO device captures, and `11` executed Python/CLI example scripts (`docs/examples_py/`, `21` output captures gated in `pytest`).
  - `12` theme-aware light/dark figure pairs and `2` looping WebM (VP9) / MP4 (H.264) / PNG animations (`python/scripts/make_tutorial_figures.py`), `/api/` formal sidebar split, conceptual index maps, and compiled-HTML link/anchor/media/dark-twin auditor (`python/scripts/check_docs_links.py`).

## [v0.4.0] - 2026-12-18

### Added

- **Elliptic-Integral Circular Coil, 3-D PEC-Cavity Green's Coil & 3-D PEC Mie Kernels (`src/lib/amos_em_exact.F90`, `amos_vv.exact.em_coils_mie`):**
  - Zero-cancellation 14-step AGM complete elliptic integrals `K(m), E(m)` (`<= 2e-15` vs `scipy.special.ellipk/ellipe`, `<= 1e-30` on Legendre's identity in `R16P`) and axis-regularized 3-D rotated circular filament loop `A(x), B(x)`.
  - Coulomb-gauge 3-D rectangular PEC-cavity modal Green's-function volumetric toroidal coils (`M = 26`, `n x A == 0` and `n . B == 0` on all 6 walls to `<= 1e-14`, matching the real-space Poisson/Ewald dual to `<= 1e-14` in `R8P` and `<= 1e-20` in `R16P`, closing the `rmf-amr` cavity coil caveat) and Miller-stabilized polar-regular 3-D vector-spherical-harmonic PEC sphere Mie scattering (`N_Mie >= 36`, `prism.pec_cavity_coil`, `prism.mie_pec_sphere`).
- **Dispersive Magnetized Cold-Plasma Fresnel Slab Oracle & `em_spectral` Observables (`amos_vv.exact.fresnel_plasma`, `amos_vv.observables.em_spectral`):**
  - Associative binary-tree Redheffer scattering-matrix solver across stratified unmagnetized oblique `TE`/`TM`, axial-`B_0` Appleton-Hartree `R`/`L`, and transverse-`B_0` Voigt `O`/`X` slabs (`|R|^2 + |T|^2 == 1` to `<= 1e-14`, Faraday rotation vs Appleton-Hartree `<= 1e-13`), discrete `D(G)_{2p}` grounded-PEC/periodic `t_0` slab elliptic reference (closing `szaghi/adam#105`), and self-tested probe/AMR-slice Fourier `R(omega), T(omega)` extractor (`prism.fresnel_plasma_slab`).
- **Noiseless Quiet-Start Cold Whistler, Two-Stream & Weibel Deterministic PIC Oracles (`src/lib/amos_pic_cold.F90`, `amos_vv.exact.cold_plasma_beams`, `amos_vv.observables.pic_kinetics`):**
  - Safeguarded Halley factored Appleton-Hartree cubic Whistler dispersion solver, all-time finite-amplitude nonlinear 3-D rotated cold Whistler Maxwell-Lorentz fields and `sinc(omega*t/2)` Lagrangian particle orbits (`<= 1e-14` at `B_w = 0.85 B_0`), rationalized positive-denominator two-stream and electromagnetic Weibel quiet-start eigenmodes, and self-tested AMR Fourier mode-growth + 8-slot `q_pic` conservation observables (`prism.pic_quiet_whistler_weibel`).
- **Fried-Conte `Z(zeta)` Hot-Maxwellian Dispersion & Strict-FP64 1D3V Fourier-Hermite Vlasov-Maxwell Companion (`amos_vv.exact.kinetic_dispersion`, `amos_vv.spectral.vlasov1d3v`, `orthogonal/vlasov_landau_weibel`):**
  - Analytic-continuation `scipy.special.wofz` kinetic dispersion solver (`<= 1e-14`) for electrostatic Landau damping, warm magnetized parallel Whistler propagation/anisotropy, and bi-Maxwellian thermal Weibel instability.
  - Noiseless `2/3`-dealiased `NumPy`/`CuPy` 1D3V asymmetrically weighted Fourier-Hermite continuum Vlasov-Maxwell solver conserving total charge to `0.0` (`<= 1e-15`) and total electromagnetic + kinetic energy to `8.66e-13` (`<= 1e-11`), matching Fried-Conte linear rates over 4 full e-foldings to `<= 2.42e-5` (`<= 5e-5`), and committed as `< 500 KB` certified pack `orthogonal/vlasov_landau_weibel` (`62.5 KB`, `(64, 48)` vs `(128, 72)` `u_ref = 3.81e-6 <= 1e-4`, `prism.pic_thermal_vlasov_convergence`).

## [v0.3.0] - 2026-12-18

### Added

- **3-D Coupled Visco-Resistive-Conductive Gravitating MHD + GLM/EGLM MMS (`src/lib/amos_mms_mhd.F90`, `amos_vv.codegen.mms_mhd`):**
  - SymPy-CSE-generated 9-variable MHD manufactured solution covering exact solenoidal vector-potential fields (`B = curl(A_mms)`, `|div(B)| <= 1e-15`), bitwise `0.0_R_P` `B = 0` reduction to `amos_mms_ns_periodic`, mixed Dedner GLM and Derigs et al. (2018) EGLM telegraph divergence-cleaning modes, curl-form Ohmic dissipation, and periodic Poisson self-gravity, verified across 250 random 3-D space-time points (`<= 1e-13`) and sealed by `flume.mms_viscoresistive_mhd`.
- **Clenshaw 3-D-Rotated Visco-Resistive Becker MHD Shocks & Chebyshev Tearing Eigenmodes (`src/lib/amos_ode_mhd.F90`, `amos_vv.exact.becker_mhd`, `amos_vv.exact.tearing_chebyshev`):**
  - 3 nonlinear steady visco-resistive-conductive oblique fast-magnetosonic Becker shock presets (`M_f in {2.0, 2.2, 2.5}` across constant, Sutherland, and power-law viscosity; 50-dps Rankine-Hugoniot jumps `<= 7.2e-15`, Clenshaw `<= 4.5e-15`) and 3 compressible visco-resistive Harris current-sheet tearing eigenmodes (`S in {100, 200}` with/without guide field; `|sigma_128 - sigma_64| <= 3.5e-14`) projected onto scalar-indexed `24 x 32` Clenshaw tables with 3-D `SO(3)` rotation (`flume.rotated_becker_mhd`).
- **Strict-FP64 3-D Pseudo-Spectral Visco-Resistive MHD Companion & Certified Packs (`amos_vv.spectral.mhd3d`, `orthogonal/mhd_tgv_resolved`, `orthogonal/mhd_ot3d_resolved`):**
  - `2/3`-dealiased 3-D Fourier pseudo-spectral compressible visco-resistive-conductive MHD solver with exact Leray-Helmholtz `k . B_hat == 0` projection (`<= 1e-18`), RK4 4-stage reversible-work and irreversible-dissipation tracking (`mech_bal <= 2.4e-11`), `xp` `NumPy`/`CuPy` dispatch, exponential convergence on Step `3.1` Sutherland MHD MMS (`err(32^3)/err(16^3) = 3.36e-13`), and certified `< 500 KB` `192^3` vs `256^3` packs (`24.1 KB` each, `u_ref = 1.00e-14`, `flume.mhd_tgv_spectral`).
- **Self-Tested 2-Level AMR MHD Turbulence Observables & Chapelier/Lusher TGV Vault Pack (`amos_vv.observables.turbulence_mhd`, `external/chapelier_tgv`):**
  - Multi-rank 2-level AMR extractors for `E_K, E_M, enstrophy, eps_s, eps_d, p_dilatation, eps_eta` and 3-D isotropic shell spectra `E_{K,M}(k)` matching FLUME's 4th-order gradient stencil (`p_obs >= 3.96` uniform, `p_obs >= 3.50` 2:1 AMR, `0.0` 1-file vs 4-file difference).
  - Vector-audited `external/chapelier_tgv` (`80.5 KB`, 61 datasets, 7 physics checks) from Chapelier et al. (2024, *Phys. Fluids* 36:055146) and Lusher & Sandham (2021) covering converged `M_0 = 0.5, Re = 500` (7-code ensemble) and `M_0 = 1.25, Re = 1600` (`64^3 .. 2048^3` TENO6 ladder with explicit unresolved shocklet `u_ref = 3.63e-4` annotation) plus sealed `V3` gate `flume.chapelier_tgv_m1p25` (`delta_model = 5.0e-4`).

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
