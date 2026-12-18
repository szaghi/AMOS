# Changelog

All notable changes to this project are documented here.
Versions follow [Semantic Versioning](https://semver.org/).
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.3.0] — 2026-12-18
### Added
- **mhd**: Add 3D coupled visco-resistive-conductive gravitating MHD + GLM/EGLM MMS kernels (`amos_mms_mhd`, `flume.mms_viscoresistive_mhd`)

- **mhd**: Add Clenshaw 3D-rotated visco-resistive Becker MHD shock and Chebyshev tearing eigenmodes (`amos_ode_mhd`, `flume.rotated_becker_mhd`)

- **spectral**: Add strict-FP64 3D pseudo-spectral visco-resistive MHD companion solver (`amos_vv.spectral.mhd3d`) and certified `192^3` vs `256^3` budget packs (`orthogonal/mhd_tgv_resolved`, `orthogonal/mhd_ot3d_resolved`, `flume.mhd_tgv_spectral`)

- **turbulence**: Add self-tested 2-level AMR MHD turbulence budget and shell-spectrum observables (`amos_vv.observables.turbulence_mhd`) and vector-audited Chapelier/Lusher compressible TGV pack (`external/chapelier_tgv`, `flume.chapelier_tgv_m1p25`)


## [0.2.0] — 2026-12-18
### Added
- **ib**: Add 3D curved level-set isothermal and adiabatic Navier-Stokes MMS and exact force integrals (`amos_levelsets`, `amos_mms_ns_ib`, `flume.mms_ns_sphere`)

- **exact**: Add Clenshaw-embedded 3D-tilted supersonic compressible Blasius and Crocco-Busemann BVPs (`amos_ode_bl`, `flume.tilted_compressible_bl`)

- **vault**: Add self-tested 3D IB wake observables (`amos_vv.observables.ib_wake`) and audited Nagata supersonic viscous sphere pack (`external/nagata_sphere`, `flume.nagata_sphere_supersonic`)


## [0.1.0] — 2026-12-18
### Added
- Scaffold AMOS, the V&V truth library and harness for HPC

- **core**: Add pure device-callable piecewise Clenshaw and Gauss-4 cell-average kernels

- **codegen**: Add SymPy-to-Fortran CSE generator and 3D periodic NS MMS parity suite

- **observables**: Add AdamRun octree zone classifier and self-tested Neumaier norm operators

- **harness**: Add Comparator-sealed V0-V3 gate runner and vault consistency auditor


### Documentation
- **brand**: Establish AMOS Sumi family visual identity and VitePress theme



