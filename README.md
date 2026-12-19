<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="docs/public/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/public/logo.svg">
  <img src="docs/public/logo.svg" alt="AMOS, Kabe ni sagefuri: a bowed sumi wall judged against a taut plumb line and conical sagefuri bob in Hisui jade" width="320">
</picture>

# AMOS

#### *Measure the solver against the plumb line, on every CPU and GPU*

### **A**nalytical, **M**anufactured and **O**rthogonal **S**olutions

> Verified reference solutions, manufactured sources and `Comparator`-sealed V&V oracles for HPC, in modern Fortran and
> Python: `pure`, device-callable Fortran truths paired with a strict-FP64 reference factory and self-tested AMR
> observables.

[![CI](https://github.com/szaghi/AMOS/actions/workflows/ci.yml/badge.svg)](https://github.com/szaghi/AMOS/actions/workflows/ci.yml)
[![Matrix](https://github.com/szaghi/AMOS/actions/workflows/matrix.yml/badge.svg)](https://github.com/szaghi/AMOS/actions/workflows/matrix.yml)
[![Fortran](https://img.shields.io/badge/Fortran-modern-734f96?logo=fortran&logoColor=white)](https://fortran-lang.org/)
[![License: GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE.gpl3.md)
[![License: BSD-2](https://img.shields.io/badge/license-BSD--2--Clause-blue)](LICENSE.bsd-2.md)
[![License: BSD-3](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE.bsd-3.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE.mit.md)

<div>
<table>
<tr>
<td><b>🎯 Fortran Truth on CPU and GPU</b><br><sub>Zero-dependency, <code>pure</code>, <code>!$acc routine seq</code> and <code>!$omp declare target</code> kernels compiled directly into solver loops, with no runtime file I/O or mutable device state. <a href="https://szaghi.github.io/AMOS/tutorial/07-gpu-openacc-precision">GPU &amp; precision</a></sub></td>
<td><b>📐 Piecewise Clenshaw and Gauss-4</b><br><sub>1-D ODE, BVP and Chebyshev stability truths projected to compile-time Clenshaw coefficients, evaluated to 10⁻¹⁴ pointwise or as 8th-order cell averages. <a href="https://szaghi.github.io/AMOS/tutorial/01-plumb-line">Tutorial Ch. 1</a></sub></td>
</tr>
<tr>
<td><b>🪨 Curved Level-Set MMS</b><br><sub>Symbolic manufactured solutions whose fields satisfy homogeneous no-slip, isothermal and adiabatic conditions identically on curved immersed surfaces <code>phi(x) = 0</code>. <a href="https://szaghi.github.io/AMOS/tutorial/03-sharp-ib-wakes">Curved IB &amp; wakes</a></sub></td>
<td><b>🌊 Orthogonal Spectral Companions</b><br><sub>Strict-FP64 pseudo-spectral 3-D visco-resistive MHD and 1D3V continuum Vlasov–Maxwell micro-solvers generating independent converged reference budgets. <a href="https://szaghi.github.io/AMOS/tutorial/09-orthogonal-companions-vault">Companions &amp; vault</a></sub></td>
</tr>
<tr>
<td><b>📜 Physics-Audited Reference Vault</b><br><sub>Compact HDF5 + TOML external DNS and experimental packs gated at ingestion by automated equation-of-state, Rankine–Hugoniot and integral checks. <a href="https://szaghi.github.io/AMOS/cookbook/ingest-vault-pack">Cookbook</a></sub></td>
<td><b>🔒 Comparator-Sealed V0–V3 Gates</b><br><sub>Self-tested AMR topological zone observables and a four-tier gate runner enforcing frozen specifications, zero skipped checks and provenance certificates. <a href="https://szaghi.github.io/AMOS/tutorial/10-comparator-gates-certificates">Comparator gates</a></sub></td>
</tr>
</table>
</div>

<table>
<tr>
<td width="33%"><a href="https://szaghi.github.io/AMOS/tutorial/03-sharp-ib-wakes"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/public/tutorial/casts/t03-curved-ib-wake-dark.webp"><img src="docs/public/tutorial/casts/t03-curved-ib-wake-light.webp" alt="Curved sharp-IB sphere manufactured solution and supersonic Clenshaw boundary layer"></picture></a><br><sub><b>Curved sharp-IB &amp; supersonic BL</b>: level-set wall fields and Mach 2 Clenshaw similarity profile</sub></td>
<td width="33%"><a href="https://szaghi.github.io/AMOS/tutorial/06-pic-quiet-and-vlasov"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/public/tutorial/casts/t06-whistler-vlasov-dark.webp"><img src="docs/public/tutorial/casts/t06-whistler-vlasov-light.webp" alt="Two-stage Vlasov-Maxwell PIC verification: nonlinear cold Whistler orbit and 1D3V thermal Weibel saturation"></picture></a><br><sub><b>Two-stage Vlasov-Maxwell PIC</b>: cold Whistler orbit and 1D3V continuum Weibel saturation</sub></td>
<td width="33%"><a href="https://szaghi.github.io/AMOS/tutorial/08-adamrun-zones-observables"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/public/tutorial/t08-zone-order-split-dark.png"><img src="docs/public/tutorial/t08-zone-order-split-light.png" alt="Topological AMR zone error convergence separating 5th-order bulk from 2nd-order seam and IB skins"></picture></a><br><sub><b>Topological AMR zones</b>: 5th-order bulk isolated from 2nd-order 2:1 seam and IB skins</sub></td>
</tr>
</table>

**[Full documentation](https://szaghi.github.io/AMOS/)**: [tutorial](https://szaghi.github.io/AMOS/tutorial/) · [cookbook](https://szaghi.github.io/AMOS/cookbook/) · [guide](https://szaghi.github.io/AMOS/guide/) · [reference](https://szaghi.github.io/AMOS/reference/) · [verification](https://szaghi.github.io/AMOS/verification/) · [API](https://szaghi.github.io/AMOS/api/)

</div>

---

## Quick start

```bash
git clone https://github.com/szaghi/AMOS && cd AMOS
fobis fetch                                                   # PENF into src/third_party/
fobis build --mode static-gnu                                 # lib/gnu/static/libamos.a
fobis build --mode tests-gnu && bash scripts/run_tests.sh     # Fortran test suite
make -C python test && make -C python lint                    # Python Truth & Harness suite
```

One-line installer (latest release, built with FoBiS or fpm into `~/.local`):

```bash
curl -fsSL https://github.com/szaghi/AMOS/releases/latest/download/install.sh | bash
```

As a FoBiS dependency, in your project's `fobos` (then `fobis fetch && fobis build`):

```ini
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master
AMOS     = https://github.com/szaghi/AMOS :: branch=main
```

Or as an fpm dependency, in `fpm.toml`:

```toml
[dependencies]
AMOS = { git = "https://github.com/szaghi/AMOS", branch = "main" }
```

## Authors

**[Stefano Zaghi](https://github.com/szaghi)** · stefano.zaghi@gmail.com
> *Chief Yak Shaver & Keeper of the Plumb Line* — named a V&V authority after a prophet with a plumb bob so neither solver nor agent could bend the reference to fit the wall

## License

AMOS is available under your choice of license:

| License | SPDX | File |
|---|---|---|
| GNU General Public License v3 | `GPL-3.0-or-later` | [LICENSE.gpl3.md](LICENSE.gpl3.md) |
| BSD 2-Clause | `BSD-2-Clause` | [LICENSE.bsd-2.md](LICENSE.bsd-2.md) |
| BSD 3-Clause | `BSD-3-Clause` | [LICENSE.bsd-3.md](LICENSE.bsd-3.md) |
| MIT | `MIT` | [LICENSE.mit.md](LICENSE.mit.md) |

© [Stefano Zaghi](https://github.com/szaghi)
