# Changelog

All notable changes to this project are documented here.
Versions follow [Semantic Versioning](https://semver.org/).
Format follows [Keep a Changelog](https://keepachangelog.com/).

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



