---
title: "Choose the Right Tier & Oracle"
description: Decision matrix mapping every FLUME and PRISM physical regime to its AMOS Fortran Truth module, Python observable operator, vault pack, and V0-V3 gate.
---

# Choose the Right Tier & Oracle

Before wiring a test or filing a pull request in `ADAM`, select the **lowest verification tier (`V1` -> `V2` -> `V3`)** capable of isolating the operator or physical coupling you changed. Debugging a broken spatial stencil or boundary reconstruction directly on a turbulent `V3` DNS benchmark wastes compute and conflates truncation error with subgrid/model discrepancy.

```mermaid
flowchart TD
  Q1{"Testing a smooth PDE operator,\nwall BC, coil, or cold PIC loop?"}
  Q1 -- "Yes" --> V1["Tier V1: Exact / MMS / Clenshaw ODE\n(delta_model = 0, machine-precision truth)"]
  Q1 -- "No: nonlinear cascade\nor thermal saturation" --> Q2{"Does an orthogonal spectral\nor continuum solver cover it?"}
  Q2 -- "Yes" --> V2["Tier V2: Spectral MHD / 1D3V Vlasov\n(delta_model = 0, certified u_ref <= 1e-4)"]
  Q2 -- "No: 3-D curved wake\nor high-Re compressible TGV" --> V3["Tier V3: Audited External DNS / Exp\n(explicit declared delta_model > 0)"]
```

## `FLUME` Regime-to-Oracle Matrix (Compressible NS, Sharp-IB & MHD)

| Solver Feature Under Test | Tier | Fortran Truth (`use amos`) | Python Observable (`amos_vv.observables`) | Vault Pack / Sealed Gate (`python/gates/`) |
|---|---|---|---|---|
| Interior convective + viscous + heat-flux stencils (`constant`, `Sutherland`, `power-law`) | `V1` | `amos_mms_ns_periodic` | `norms` (`compute_zone_norms`) | `flume/mms_ns_periodic_v1.toml` |
| Curved sphere/ellipsoid sharp-IB no-slip isothermal & adiabatic walls + surface traction | `V1` | `amos_levelsets`, `amos_mms_ns_ib` | `norms`, `ib_wake` (`compute_sphere_surface_loads`) | `flume/mms_ns_sphere.toml` |
| Subsonic to supersonic (`M = 0.5..4.0`) laminar boundary layers at arbitrary 3-D plate tilt | `V1` | `amos_ode_bl` (15 Clenshaw presets) | `norms` | `flume/tilted_compressible_bl.toml` |
| 3-D compressible viscous sphere wake (`Re = 300`, `M = 0.3..2.0`, `C_d, L_r/D, Delta/D`) | `V3` | `amos_levelsets` | `ib_wake` | `external/nagata_sphere` + `flume/nagata_sphere_supersonic.toml` |
| Solenoidal / GLM / EGLM visco-resistive gravitating MHD (`B = 0` NS limit check) | `V1` | `amos_mms_mhd` | `norms` | `flume/mms_viscoresistive_mhd.toml` |
| Oblique visco-resistive fast-magnetosonic shock structure & Harris-sheet tearing rate | `V1` | `amos_ode_mhd` (6 Clenshaw presets) | `norms`, `turbulence_mhd` | `flume/rotated_becker_mhd.toml` |
| 3-D compressible visco-resistive MHD Taylor-Green / Orszag-Tang dissipation budgets | `V2` | (periodic IC in solver / Python) | `turbulence_mhd` (`compute_mhd_turbulence_observables`) | `orthogonal/mhd_{tgv,ot3d}_resolved` + `flume/mhd_tgv_spectral.toml` |
| High-Re compressible hydrodynamic Taylor-Green vortex (`M = 1.25`, `Re = 1600`) | `V3` | (periodic IC) | `turbulence_mhd` | `external/chapelier_tgv` + `flume/chapelier_tgv_m1p25.toml` |

## `PRISM` Regime-to-Oracle Matrix (Full-Wave Maxwell, Dispersive Plasma & PIC)

| Solver Feature Under Test | Tier | Fortran Truth (`use amos`) | Python Observable (`amos_vv.observables`) | Vault Pack / Sealed Gate (`python/gates/`) |
|---|---|---|---|---|
| Free-space circular coil Biot-Savart & 3-D PEC-cavity volumetric toroidal coils | `V1` | `amos_em_exact` (`amos_ellipke`, `amos_em_pec_cavity_coil_*`) | `norms` | `prism/pec_cavity_coil.toml` |
| Curved 3-D PEC immersed-boundary plane-wave scattering | `V1` | `amos_em_exact` (`amos_em_mie_pec_*`) | `norms` | `prism/mie_pec_sphere.toml` |
| Broadband pulse reflection, transmission, Faraday rotation & $D(G)_{2p}$ $t_0$ solve | `V1` | (dispersive cold-plasma slab) | `em_spectral` (`extract_fresnel_rt_spectra`) | `prism/fresnel_plasma_slab.toml` |
| RK-PIC particle pushers, B-spline deposition & charge conservation (zero shot noise) | `V1` | `amos_pic_cold` (`WHISTLER`, `TWO_STREAM`, `WEIBEL`) | `pic_kinetics` (`fit_complex_exponential_mode`) | `prism/pic_quiet_whistler_weibel.toml` |
| Thermal Maxwellian PIC ($O(N_p^{-1/2})$ convergence, Landau damping, nonlinear Weibel) | `V2` | (hot Maxwellian loader) | `pic_kinetics` (`fit_energy_growth_rate`) | `orthogonal/vlasov_landau_weibel` + `prism/pic_thermal_vlasov_convergence.toml` |

## Three Golden Selection Rules

1. **Always certify `V1` before running `V2` or `V3`.** If `flume/mms_ns_sphere.toml` fails 2nd-order `ib_skin` convergence, running `nagata_sphere_supersonic.toml` (`V3`) will never isolate which term in the ghost reconstruction broke.
2. **Test rotational symmetry explicitly.** Whenever an oracle takes `alpha_rot` and `beta_rot` (`amos_ode_bl`, `amos_ode_mhd`, `amos_em_exact`, `amos_pic_cold`), run at oblique angles such as `(0.61, 0.43)` rad rather than `(0, 0)` so directional index-swap bugs cannot hide along coordinate axes.
3. **Match your discretization paradigm.** Pointwise finite-difference (`FD`) solvers call `*_state` and `*_source`; finite-volume (`FV`) solvers call `*_cell_avg` (see [FD Pointwise vs FV Gauss-4 Cell Averages & RK Stages](/cookbook/fd-vs-fv-cell-averages)).
