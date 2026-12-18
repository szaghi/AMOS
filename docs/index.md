---
layout: home

hero:
  name: AMOS
  text: Analytical, Manufactured and Orthogonal Solutions
  tagline: The metrological plumb line for HPC solvers — pure device-callable Fortran truths paired with a Python reference factory and Comparator-sealed V&V harness
  actions:
    - theme: brand
      text: Guide
      link: /guide/
    - theme: alt
      text: View on GitHub
      link: https://github.com/szaghi/AMOS

features:
  - title: Fortran Truth (CPU & GPU)
    details: Symbolic level-set MMS sources, exact analytical fields and piecewise Chebyshev Clenshaw ODE/BVP truths compiled as pure, !$acc routine seq and !$omp declare target kernels.
  - title: Python Truth Factory & Vault
    details: Strict-FP64 pseudo-spectral companion solvers, 10^-15 ODE/Chebyshev generators and physics-audited HDF5 reference packs separated cleanly from the Fortran build tree.
  - title: Comparator-Sealed V&V Gates
    details: Self-tested AMR observable operators and a four-tier (V0–V3) gate engine enforcing frozen specifications and machine-readable provenance certificates.
---
