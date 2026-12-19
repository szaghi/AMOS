---
title: Verification Catalog
description: Index of all verified analytical, manufactured, orthogonal-companion, and external-vault cases in AMOS, with their sealed FLUME and PRISM gate specifications.
---

# Verification Catalog

Every analytical kernel, manufactured solution, orthogonal companion solver, and reference vault pack in AMOS is
backed by cross-language parity tests (`max|F90 - Py/mpmath| <= 1e-13`), multi-precision CPU + OpenACC GPU tests
(`R4P`, `R8P`, `R16P`, RTX 4070 `cc89,lto,nofma`), and a frozen `Comparator` gate specification under `python/gates/`.

## Gate & Case Matrix

| Target Application | Verification Page | Tier | Frozen Gate Spec (`python/gates/`) | Truth & Key Tolerance |
|---|---|---|---|---|
| `FLUME` (NS) | [SymPy Codegen (3-D Periodic NS MMS)](/reference/codegen) | `V1` | `flume/mms_ns_periodic_v1.toml`, `flume/ns_periodic_mms_smoke.toml` | SymPy CSE 3-D periodic viscous-conductive NS (`<= 5e-14` vs 50-digit `mpmath`) |
| `FLUME` (Sharp IB) | [Curved IB NS MMS](/verification/mms-ns-ib) | `V1` | `flume/mms_ns_sphere.toml` | Sphere/ellipsoid isothermal (`phi`) & adiabatic (`phi^2`) no-slip MMS + exact `(C_dp, C_dv, Nu)` (`<= 1e-13`) |
| `FLUME` (Sharp IB / BL) | [Tilted Compressible BL](/verification/compressible-bl) | `V1` | `flume/tilted_compressible_bl.toml` | 15 supersonic Blasius & Crocco–Busemann Clenshaw modes (`M = 0.5..4.0`, `SO(3)` tilted, `<= 5e-14`) |
| `FLUME` (Sharp IB Wake) | [Nagata Sphere & IB Wakes](/verification/nagata-sphere) | `V3` | `flume/nagata_sphere_supersonic.toml` | Audited `external/nagata_sphere` DNS pack (`59.1 KB`, `delta_model = 0.015`) + `ib_wake` observables |
| `FLUME` (MHD) | [Visco-Resistive MHD MMS](/verification/mms-mhd) | `V1` | `flume/mms_viscoresistive_mhd.toml` | 9-var solenoidal gravitating MHD + GLM/EGLM MMS (`div(B) <= 1e-15`, bitwise `B = 0` NS reduction) |
| `FLUME` (MHD Shocks/Tearing) | [Becker Shock & Tearing MHD](/verification/becker-tearing-mhd) | `V1` | `flume/rotated_becker_mhd.toml` | 3 oblique Becker fast-MHD shocks (RH `<= 7.2e-15`) + 3 Chebyshev tearing modes (`<= 3.5e-14`) |
| `FLUME` (MHD Turbulence) | [3D Spectral MHD Companion](/verification/spectral-mhd-companion) | `V2` | `flume/mhd_tgv_spectral.toml` | `192^3` vs `256^3` FP64 `mhd3d` packs `orthogonal/mhd_{tgv,ot3d}_resolved` (`24.1 KB`, `u_ref = 1e-14`) |
| `FLUME` (Compressible TGV) | [Chapelier Compressible TGV](/verification/compressible-tgv-vault) | `V3` | `flume/chapelier_tgv_m1p25.toml` | Vector-audited `external/chapelier_tgv` pack (`80.5 KB`, `M_0 = 0.5` & `1.25`, `delta_model = 5e-4`) |
| `PRISM` (Maxwell / Coils) | [PRISM EM Coils & PEC Mie](/verification/prism-em-exact) | `V1` | `prism/pec_cavity_coil.toml`, `prism/mie_pec_sphere.toml` | AGM `K, E` (`<= 2e-15`), 3-D PEC-cavity Green's coil (`M = 26`, wall BCs `<= 1e-14`), 3-D PEC Mie (`<= 1e-13`) |
| `PRISM` (Dispersive EM) | [Cold-Plasma Fresnel Slab](/verification/fresnel-plasma-slab) | `V1` | `prism/fresnel_plasma_slab.toml` | Redheffer `TE`/`TM`/`R`/`L`/`O`/`X` slab (`\|R\|^2 + \|T\|^2 == 1` to `<= 1e-14`) + `D(G)_{2p}` `t_0` reference |
| `PRISM` (Cold RK-PIC) | [Quiet-Start Cold PIC Oracles](/verification/pic-quiet-oracles) | `V1` | `prism/pic_quiet_whistler_weibel.toml` | Finite-amplitude 3-D nonlinear cold Whistler (`B_w = 0.85 B_0`, PDE `<= 1e-14`) + two-stream/Weibel eigenmodes |
| `PRISM` (Hot Vlasov PIC) | [1D3V Continuum Vlasov Companion](/verification/continuum-vlasov-companion) | `V2` | `prism/pic_thermal_vlasov_convergence.toml` | Fried–Conte `Z(zeta)` (`<= 1e-14`) + 1D3V AW Fourier–Hermite pack `orthogonal/vlasov_landau_weibel` (`62.5 KB`, `u_ref = 3.81e-6`) |

## Committed Audited Vault Packs (`python/vault/`)

Run `amos audit-vault --all` to re-verify every HDF5 dataset (`float64` purity, SHA-256 digest, `< 500 KB` size budget)
and declarative physics equation across all six committed packs:

1. `orthogonal/ns_periodic_mms_seed` (`19.7 KB`, 8 datasets, 4 physics checks, `u_ref = 5.00e-15`)
2. `external/nagata_sphere` (`59.1 KB`, 26 datasets, 6 physics checks, `u_ref = 1.50e-02`)
3. `orthogonal/mhd_tgv_resolved` (`24.1 KB`, 34 datasets, 6 physics checks, `u_ref = 1.00e-14`)
4. `orthogonal/mhd_ot3d_resolved` (`24.1 KB`, 34 datasets, 6 physics checks, `u_ref = 1.00e-14`)
5. `external/chapelier_tgv` (`80.5 KB`, 61 datasets, 7 physics checks, `u_ref = 3.00e-04`)
6. `orthogonal/vlasov_landau_weibel` (`62.5 KB`, 34 datasets, 8 physics checks, `u_ref = 3.81e-06`)
