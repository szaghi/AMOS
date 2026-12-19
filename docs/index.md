---
layout: home

hero:
  name: AMOS
  text: "Measure the solver against the plumb line, on every CPU and GPU"
  tagline: "Analytical, Manufactured and Orthogonal Solutions: verified reference solutions, manufactured sources and V&V oracles for HPC, in modern Fortran and Python."
  image:
    light: /logo.svg
    dark: /logo-dark.svg
    alt: "AMOS (Analytical, Manufactured and Orthogonal Solutions), a bowed sumi wall judged against a taut plumb line and conical sagefuri bob in Hisui jade"
  actions:
    - theme: brand
      text: Tutorial
      link: /tutorial/
    - theme: alt
      text: Cookbook
      link: /cookbook/
    - theme: alt
      text: Quick start
      link: /guide/quickstart
    - theme: alt
      text: Verification
      link: /verification/
    - theme: alt
      text: API
      link: /api/
    - theme: alt
      text: View on GitHub
      link: https://github.com/szaghi/AMOS

features:
  - icon:
      light: /icons/fortran-gpu.svg
      dark: /icons/fortran-gpu-dark.svg
      width: 44
      height: 44
    title: Fortran Truth on CPU and GPU
    details: "Zero-dependency, pure, acc routine seq and omp declare target kernels compiled directly into your solver loops, with no runtime file I/O or mutable device state."
    link: /tutorial/07-gpu-openacc-precision
    linkText: GPU & precision chapter
  - icon:
      light: /icons/clenshaw.svg
      dark: /icons/clenshaw-dark.svg
      width: 44
      height: 44
    title: Piecewise Clenshaw and Gauss-4
    details: "1-D ODE, BVP and Chebyshev stability truths projected to compile-time Clenshaw coefficients, evaluated to 10^-14 pointwise or as 8th-order cell averages."
    link: /tutorial/01-plumb-line
    linkText: Chapter 1
  - icon:
      light: /icons/levelset-mms.svg
      dark: /icons/levelset-mms-dark.svg
      width: 44
      height: 44
    title: Curved Level-Set MMS
    details: "Symbolic manufactured solutions whose fields satisfy homogeneous no-slip, isothermal and adiabatic conditions identically on curved immersed surfaces phi(x) = 0."
    link: /tutorial/03-sharp-ib-wakes
    linkText: Curved IB & wakes
  - icon:
      light: /icons/spectral.svg
      dark: /icons/spectral-dark.svg
      width: 44
      height: 44
    title: Orthogonal Spectral Companions
    details: "Strict-FP64 pseudo-spectral 3-D visco-resistive MHD and 1D3V continuum Vlasov-Maxwell micro-solvers generating independent converged reference budgets."
    link: /tutorial/09-orthogonal-companions-vault
    linkText: Companions & vault
  - icon:
      light: /icons/vault.svg
      dark: /icons/vault-dark.svg
      width: 44
      height: 44
    title: Physics-Audited Reference Vault
    details: "Compact HDF5 + TOML external DNS and experimental packs gated at ingestion by automated equation-of-state, Rankine-Hugoniot and integral checks."
    link: /cookbook/ingest-vault-pack
    linkText: Vault pack recipe
  - icon:
      light: /icons/comparator.svg
      dark: /icons/comparator-dark.svg
      width: 44
      height: 44
    title: Comparator-Sealed V0-V3 Gates
    details: "Self-tested AMR topological zone observables and a four-tier gate runner enforcing frozen specifications, zero skipped checks and provenance certificates."
    link: /tutorial/10-comparator-gates-certificates
    linkText: Comparator gates
---

<script setup>
import { VPTeamMembers } from 'vitepress/theme-without-fonts'

const authors = [
  {
    avatar: 'https://github.com/szaghi.png',
    name: 'Stefano Zaghi',
    title: 'Chief Yak Shaver & Keeper of the Plumb Line',
    desc: 'Named a V&V authority after a prophet with a plumb bob so neither solver nor agent could bend the reference to fit the wall.',
    links: [{ icon: 'github', link: 'https://github.com/szaghi' }],
  },
]
</script>

## Quick start

::: code-group

```bash [Fortran build & test]
git clone https://github.com/szaghi/AMOS && cd AMOS
fobis fetch                                                   # PENF into src/third_party/
fobis build --mode static-gnu                                 # lib/gnu/static/libamos.a
fobis build --mode tests-gnu && bash scripts/run_tests.sh     # Fortran test suite
```

```bash [Python Truth & Harness]
make -C python dev
make -C python test
make -C python lint
```

```ini [FoBiS dependency]
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master
AMOS     = https://github.com/szaghi/AMOS :: branch=main
```

```toml [fpm dependency]
[dependencies]
AMOS = { git = "https://github.com/szaghi/AMOS", branch = "main" }
```

:::

## Authors

<VPTeamMembers size="medium" :members="authors" />

## License

AMOS is available under your choice of license:

| License | SPDX | File |
|---|---|---|
| GNU General Public License v3 | `GPL-3.0-or-later` | [LICENSE.gpl3.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.gpl3.md) |
| BSD 2-Clause | `BSD-2-Clause` | [LICENSE.bsd-2.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.bsd-2.md) |
| BSD 3-Clause | `BSD-3-Clause` | [LICENSE.bsd-3.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.bsd-3.md) |
| MIT | `MIT` | [LICENSE.mit.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.mit.md) |

© [Stefano Zaghi](https://github.com/szaghi)
