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

<div class="amos-home">

## Quick start

<p class="amos-lead">Build the Fortran Truth library and run the verification suites, or add AMOS to your solver.</p>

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

```bash [One-line installer]
curl -fsSL https://github.com/szaghi/AMOS/releases/latest/download/install.sh | bash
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

<p class="amos-lead">The <a href="./tutorial/">tutorial</a> progresses from one Clenshaw and Gauss-4 cell average to curved immersed boundaries, Vlasov-Maxwell PIC, OpenACC GPUs and <code>Comparator</code>-sealed certificates; the <a href="./cookbook/">cookbook</a> answers focused solver integration tasks; the <a href="./reference/">reference</a> documents every kernel, vault pack and gate rule.</p>

## Gallery

<p class="amos-lead">Every animation and figure is generated from AMOS's compiled Fortran programs and executed Python benchmarks; each card opens the chapter that derives and runs it, and the <a href="./verification/">verification catalog</a> audits the full suite.</p>

<div class="amos-casts">
<figure class="amos-cast" style="--ar: 1.0">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t03-curved-ib-wake-light.png" aria-label="Curved sphere sharp-IB manufactured wave and supersonic Clenshaw boundary layer"><source src="/tutorial/casts/t03-curved-ib-wake-light.webm" type="video/webm"><source src="/tutorial/casts/t03-curved-ib-wake-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t03-curved-ib-wake-dark.png" aria-label="Curved sphere sharp-IB manufactured wave and supersonic Clenshaw boundary layer"><source src="/tutorial/casts/t03-curved-ib-wake-dark.webm" type="video/webm"><source src="/tutorial/casts/t03-curved-ib-wake-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./tutorial/03-sharp-ib-wakes">Curved sharp-IB and supersonic boundary layer: level-set manufactured wave vanishing smoothly on the sphere wall, paired with an SO(3)-tilted Mach 2 Clenshaw similarity profile.</a></figcaption>
</figure>
<figure class="amos-cast" style="--ar: 1.0">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-whistler-vlasov-light.png" aria-label="Nonlinear cold Whistler orbit and 1D3V continuum Vlasov-Maxwell Weibel saturation"><source src="/tutorial/casts/t06-whistler-vlasov-light.webm" type="video/webm"><source src="/tutorial/casts/t06-whistler-vlasov-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-whistler-vlasov-dark.png" aria-label="Nonlinear cold Whistler orbit and 1D3V continuum Vlasov-Maxwell Weibel saturation"><source src="/tutorial/casts/t06-whistler-vlasov-dark.webm" type="video/webm"><source src="/tutorial/casts/t06-whistler-vlasov-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./tutorial/06-pic-quiet-and-vlasov">Two-stage Vlasov-Maxwell PIC verification: Stage 1 finite-amplitude nonlinear cold Whistler helix (Bw = 0.85 B0) and Stage 2 1D3V continuum thermal Weibel saturation.</a></figcaption>
</figure>
</div>

<div class="amos-gallery">

[![Stretched multi-panel Clenshaw nodes and 3-D cell-average L2 error comparing O(h^2) midpoint evaluation against O(h^8) Gauss-4 quadrature](/tutorial/t01-gauss4-vs-midpoint-light.png){.light-only}![Stretched multi-panel Clenshaw nodes and 3-D cell-average L2 error comparing O(h^2) midpoint evaluation against O(h^8) Gauss-4 quadrature](/tutorial/t01-gauss4-vs-midpoint-dark.png){.dark-only}<strong>Clenshaw & Gauss-4 cell averages</strong><span>8th-order Gauss-4 initialization (p_obs = 7.97) eliminating O(h^2) midpoint bias</span>](/tutorial/01-plumb-line)

[![Visco-resistive Mf=2.2 Sutherland Becker fast-magnetosonic shock structure and S=100 Harris-sheet tearing eigenfunctions](/tutorial/t04-becker-tearing-light.png){.light-only}![Visco-resistive Mf=2.2 Sutherland Becker fast-magnetosonic shock structure and S=100 Harris-sheet tearing eigenfunctions](/tutorial/t04-becker-tearing-dark.png){.dark-only}<strong>Visco-resistive MHD & tearing</strong><span>rotated Becker fast-MHD shock structure and Chebyshev Harris-sheet tearing eigenmode</span>](/tutorial/04-mhd-shocks-tearing)

[![Kind-polymorphic residual scaling across R4P, R8P, and R16P and host CPU vs RTX 4070 OpenACC LTO parity](/tutorial/t07-precision-ladder-light.png){.light-only}![Kind-polymorphic residual scaling across R4P, R8P, and R16P and host CPU vs RTX 4070 OpenACC LTO parity](/tutorial/t07-precision-ladder-dark.png){.dark-only}<strong>GPU OpenACC & R4P / R8P / R16P</strong><span>32/64/128-bit precision ladder and host versus device OpenACC LTO parity</span>](/tutorial/07-gpu-openacc-precision)

[![Midplane z=0 slice of the 4 disjoint topological AMR zones and zone-split vs global L2 convergence orders](/tutorial/t08-zone-order-split-light.png){.light-only}![Midplane z=0 slice of the 4 disjoint topological AMR zones and zone-split vs global L2 convergence orders](/tutorial/t08-zone-order-split-dark.png){.dark-only}<strong>Topological AMR zones</strong><span>5th-order bulk convergence isolated from 2nd-order 2:1 seam and immersed-boundary skins</span>](/tutorial/08-adamrun-zones-observables)

</div>

## Authors

</div>

<VPTeamMembers size="medium" :members="authors" />

<div class="amos-home">

## License

<p class="amos-lead">AMOS is available under your choice of license.</p>

| License | SPDX | File |
|---|---|---|
| GNU General Public License v3 | `GPL-3.0-or-later` | [LICENSE.gpl3.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.gpl3.md) |
| BSD 2-Clause | `BSD-2-Clause` | [LICENSE.bsd-2.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.bsd-2.md) |
| BSD 3-Clause | `BSD-3-Clause` | [LICENSE.bsd-3.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.bsd-3.md) |
| MIT | `MIT` | [LICENSE.mit.md](https://github.com/szaghi/AMOS/blob/main/LICENSE.mit.md) |

<p class="amos-lead">© <a href="https://github.com/szaghi">Stefano Zaghi</a></p>

</div>
