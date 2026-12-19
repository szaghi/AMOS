---
title: Reference Overview
description: Complete feature map of AMOS Fortran Truth modules (src/lib/) and Python Truth subpackages (amos_vv).
---

# Reference Overview

AMOS exposes one public Fortran facade (`use amos`) backed by 11 specialized `pure`, device-callable (`!$acc routine seq`,
`!$omp declare target`) modules under `src/lib/`, paired with 7 Python subpackages under `python/src/amos_vv/` and the
`amos` CLI.

## Fortran Truth (`src/lib/`, `use amos`)

Every module below compiles with zero external dependencies beyond `PENF` across `R4P` (`-D_R_P_IS_R4P`), `R8P`
(default), and host `R16P` (`-DPENF_R16P -D_R_P_IS_R16P`).

| Module | Regime | Key Exported Procedures & Constants | Reference Page |
|---|---|---|---|
| `amos` | Public facade | Re-exports all kinds, state indices, `amos_params_t`, and kernels below | [API Index](/api/) |
| `amos_kind_parameters` | Working precision | `R_P` (`R4P`, `R8P`, or `R16P`) | [Clenshaw & Gauss-4](/reference/clenshaw) |
| `amos_parameters` | POD contract | `amos_params_t`, `amos_default_params`, 38-digit `_R_P` constants, `AMOS_IQ_*`, `AMOS_IM_*`, `AMOS_GL4_*` | [Clenshaw & Gauss-4](/reference/clenshaw) |
| `amos_clenshaw` | Chebyshev & Gauss-4 | `amos_clenshaw_eval_piecewise`, `amos_clenshaw_eval_d1_piecewise`, `amos_gl4_reduce_{1d,2d,3d}`, `amos_clenshaw_cell_avg_3d_oriented` | [Clenshaw & Gauss-4](/reference/clenshaw) |
| `amos_mms_ns_periodic` | 3-D periodic NS MMS | `amos_mms_ns_viscosity`, `amos_mms_ns_periodic_{primitive,state,source,cell_avg}` | [SymPy Codegen](/reference/codegen) |
| `amos_levelsets` | Immersed geometry | `amos_levelset_sphere`, `amos_levelset_ellipsoid`, `amos_levelset_from_params` | [Curved IB NS MMS](/verification/mms-ns-ib) |
| `amos_mms_ns_ib` | 3-D curved-IB NS MMS | `amos_mms_ns_ib_{primitive,state,source,cell_avg,surface_traction,exact_sphere_loads}` | [Curved IB NS MMS](/verification/mms-ns-ib) |
| `amos_ode_bl` | Supersonic Blasius & Crocco–Busemann | 15 modes (`AMOS_BL_*`), `amos_ode_bl_{frame,wall_metadata,similarity,primitive,state,cell_avg}` | [Tilted Compressible BL](/verification/compressible-bl) |
| `amos_mms_mhd` | 3-D gravitating visco-resistive MHD + GLM/EGLM MMS | `AMOS_MHD_MMS_*`, `amos_mms_mhd_{vector_potential,magnetic,gravity_potential,primitive,state,source,cell_avg}` | [Visco-Resistive MHD MMS](/verification/mms-mhd) |
| `amos_ode_mhd` | Rotated Becker MHD shocks & tearing modes | 6 modes (`AMOS_MHD_BECKER_*`, `AMOS_MHD_TEARING_*`), `amos_ode_mhd_{frame,metadata,shock_jumps,tearing_eq_source,primitive,state,cell_avg}` | [Becker Shock & Tearing MHD](/verification/becker-tearing-mhd) |
| `amos_em_exact` | Coils, 3-D PEC cavity & 3-D PEC Mie | `amos_ellipke`, `amos_em_circular_loop_{ab,cell_avg}`, `amos_em_pec_cavity_coil_{abj,ewald_j,state,cell_avg}`, `amos_em_mie_pec_{phasor,state}` | [PRISM EM Coils & PEC Mie](/verification/prism-em-exact) |
| `amos_pic_cold` | Deterministic quiet-start cold PIC | `amos_pic_whistler_{omega,state,cell_avg,particle}`, `amos_pic_{two_stream,weibel}_gamma`, `amos_pic_quiet_beam_{state,particle}` | [Quiet-Start Cold PIC Oracles](/verification/pic-quiet-oracles) |

## Python Truth (`python/src/amos_vv/`)

| Subpackage / CLI | Modules | Purpose | Reference Page |
|---|---|---|---|
| `amos_vv.codegen` | `fortran_emitter`, `registry`, `mms_ns_periodic`, `mms_ns_ib`, `mms_mhd` | SymPy CSE → `_R_P` Fortran emitter, kind-discipline auditor, `scripts/gen_amos.py --check` | [SymPy Codegen](/reference/codegen) |
| `amos_vv.exact` | `compressible_bl`, `becker_mhd`, `tearing_chebyshev`, `em_coils_mie`, `fresnel_plasma`, `cold_plasma_beams`, `kinetic_dispersion` | High-precision SciPy/`mpmath` BVP, Chebyshev eigenvalue, Redheffer Fresnel, cold-beam, and Fried–Conte `Z(zeta)` solvers | [Verification Catalog](/verification/) |
| `amos_vv.adam_io` | `ini_manifest`, `octree`, `zones`, `history`, `synthetic` | Multi-rank `AdamRun` octree/forest XH5F reader, 3-D topological zone classifier, and synthetic 2-level AMR generator | [AdamRun & Zone Norms](/reference/observables-norms) |
| `amos_vv.observables` | `norms`, `ib_wake`, `turbulence_mhd`, `em_spectral`, `pic_kinetics` | Five rank-invariant AMR observable operators, each gated by an analytical `--self-test` | [AdamRun & Zone Norms](/reference/observables-norms) |
| `amos_vv.spectral` | `mhd3d`, `vlasov1d3v` | Strict-FP64 `NumPy`/`CuPy` `2/3`-dealiased 3-D visco-resistive MHD and 1D3V Fourier–Hermite Vlasov–Maxwell companions | [3D Spectral MHD](/verification/spectral-mhd-companion), [1D3V Vlasov](/verification/continuum-vlasov-companion) |
| `amos_vv.vault_audit` | `auditor` | `< 500 KB` strict-FP64 HDF5 + `manifest.toml` schema and physics-equation auditor (`amos audit-vault`) | [Gate & Vault Schema](/reference/gate-schema) |
| `amos_vv.harness` & `cli` | `schema`, `seal`, `runner`, `certificates`, `cli` | `Comparator`-sealed `V0–V3` TOML gate evaluator and `T1`/`T2` certificate emitter (`amos verify`, `amos self-test`) | [Comparator Gates](/guide/comparator-gates), [Gate & Vault Schema](/reference/gate-schema) |
