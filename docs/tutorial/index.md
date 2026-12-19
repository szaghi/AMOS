---
title: Tutorial
description: Ten progressive hands-on chapters covering every Fortran Truth kernel, OpenACC GPU execution, AdamRun AMR observables, spectral companions, and Comparator-sealed gates.
---

# Tutorial

Ten progressive chapters, from one Clenshaw and Gauss-4 cell average in Fortran to curved sharp-IB wakes, two-stage Vlasov-Maxwell PIC verification, OpenACC GPU offload, multi-rank AMR topological zones, orthogonal spectral/continuum companions, and `Comparator`-sealed `T2` verification certificates. Every code block on these pages is sliced from a standalone Fortran program in `docs/examples/src/` (`bash scripts/docs_examples.sh`) or Python script in `docs/examples_py/src/` (`python/scripts/make_py_examples.py`), and CI fails whenever snippets or outputs drift.

<div class="amos-casts">
<figure class="amos-cast" style="--ar: 1.0">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t03-curved-ib-wake-light.png" aria-label="Curved sphere sharp-IB manufactured wave and supersonic Clenshaw boundary layer"><source src="/tutorial/casts/t03-curved-ib-wake-light.webm" type="video/webm"><source src="/tutorial/casts/t03-curved-ib-wake-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t03-curved-ib-wake-dark.png" aria-label="Curved sphere sharp-IB manufactured wave and supersonic Clenshaw boundary layer"><source src="/tutorial/casts/t03-curved-ib-wake-dark.webm" type="video/webm"><source src="/tutorial/casts/t03-curved-ib-wake-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./03-sharp-ib-wakes">Chapter 3</a>: curved sphere level-set sharp-IB manufactured wave vanishing smoothly on the solid wall, paired with an <code>SO(3)</code>-tilted supersonic Clenshaw boundary layer.</figcaption>
</figure>
<figure class="amos-cast" style="--ar: 1.0">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-whistler-vlasov-light.png" aria-label="Nonlinear cold Whistler orbit and 1D3V continuum Vlasov-Maxwell Weibel saturation"><source src="/tutorial/casts/t06-whistler-vlasov-light.webm" type="video/webm"><source src="/tutorial/casts/t06-whistler-vlasov-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-whistler-vlasov-dark.png" aria-label="Nonlinear cold Whistler orbit and 1D3V continuum Vlasov-Maxwell Weibel saturation"><source src="/tutorial/casts/t06-whistler-vlasov-dark.webm" type="video/webm"><source src="/tutorial/casts/t06-whistler-vlasov-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./06-pic-quiet-and-vlasov">Chapter 6</a>: Stage 1 finite-amplitude nonlinear cold Whistler helix (<code>Bw = 0.85 B0</code>) and Stage 2 1D3V continuum Vlasov-Maxwell thermal Weibel saturation.</figcaption>
</figure>
</div>

```mermaid
flowchart LR
  C1["1 Clenshaw & Gauss-4"] --> C2["2 Periodic NS MMS"]
  C2 --> C3["3 Curved IB & BL"]
  C2 --> C4["4 MHD, Becker & Tearing"]
  C1 --> C5["5 PRISM Coils, Mie & Fresnel"]
  C5 --> C6["6 Two-Stage PIC & Vlasov"]
  C3 --> C7["7 GPU OpenACC & R4P/R8P/R16P"]
  C4 --> C7
  C6 --> C7
  C7 --> C8["8 AdamRun & AMR Zones"]
  C8 --> C9["9 Companions & Vault"]
  C9 --> C10["10 Comparator T2 Gates"]
```

| Chapter | Focus & What You Verify |
|---|---|
| [1. The Plumb Line: Clenshaw & Gauss-4](/tutorial/01-plumb-line) | POD `amos_params_t`, piecewise Clenshaw $f$ and $f'$, and why Gauss-4 cell averages ($p_{\text{obs}} = 7.97$) beat $O(h^2)$ midpoint initialization |
| [2. 3-D Periodic Navier-Stokes MMS & RK Stages](/tutorial/02-periodic-ns-mms) | 4th-order 3-D compressible NS flux balance across `constant`/`Sutherland`/`power-law` viscosity and `SSP-RK(3,3)` stage-time source injection |
| [3. Curved Immersed Boundaries & Supersonic Boundary Layers](/tutorial/03-sharp-ib-wakes) | Sphere/ellipsoid level-set isothermal (`phi`) & adiabatic (`phi^2`) no-slip MMS, exact `(C_dp, C_dv, Nu)` loads, and `SO(3)`-tilted supersonic Blasius/Crocco-Busemann profiles |
| [4. Visco-Resistive MHD, Becker Shocks & Tearing Modes](/tutorial/04-mhd-shocks-tearing) | 9-variable solenoidal gravitating MHD + GLM/EGLM MMS (`B = 0` bitwise NS reduction), rotated Becker fast-MHD shocks, and Harris-sheet tearing eigenmodes |
| [5. PRISM Coils, PEC Cavities, 3-D Mie & Dispersive Plasma Slabs](/tutorial/05-prism-em-coils-fresnel) | AGM elliptic loops, 3-D PEC-cavity Green's toroidal coils, 3-D PEC Mie scattering, Redheffer magnetized cold-plasma slabs, and discrete $D(G)_6$ $t_0$ solves |
| [6. Two-Stage Vlasov-Maxwell PIC Verification](/tutorial/06-pic-quiet-and-vlasov) | Stage 1 noiseless nonlinear cold Whistler (`sinc` orbits) & quiet beams (`T = 0`), then Stage 2 Fried-Conte `Z(zeta)` roots & 1D3V continuum Vlasov-Maxwell saturation |
| [7. On the GPU & Across Precisions (`R4P` / `R8P` / `R16P`)](/tutorial/07-gpu-openacc-precision) | Race-free `!$acc parallel loop` usage (`copyin(params)` + fixed-size `private` locals), RTX 4070 `cc89,lto,nofma` parity, and 32/64/128-bit builds |
| [8. Reading ADAM Runs, Topological Zones & Observable Self-Tests](/tutorial/08-adamrun-zones-observables) | Canonical `AdamRun` multi-rank HDF5 loading, disjoint 3-D `bulk`/`amr_2to1_skin`/`ib_skin`/`bc_skin` norms, and all 5 `amos self-test` operators |
| [9. Orthogonal Companion Solvers & Audited Vault Packs](/tutorial/09-orthogonal-companions-vault) | Strict-FP64 `mhd3d` & `vlasov1d3v` companions, `(coarse, fine)` `u_ref` certification, and `< 500 KB` SHA-256 + physics-audited vault packs |
| [10. `Comparator`-Sealed Gates & Provenance Certificates](/tutorial/10-comparator-gates-certificates) | Frozen `V0-V3` TOML gates, quadrature $\tau_{\text{gate}}$ budgets, `T2` sealed vs `T1` `--local-spec` certificates, and `exit 2` tamper detection |

## Quick Taste

Fortran Truth cell averages in five lines:

<<< @/examples/snippets/t00_quickstart-loop.F90{fortran}

<<< @/examples/output/t00_quickstart.txt{text}

Python Truth & `Comparator` vault auditing:

<<< @/examples_py/snippets/t00_quickstart_cli-audit_api.py{python}

<<< @/examples_py/output/t00_quickstart_api.txt{text}

## Building & Verifying the Examples Locally

Every Fortran program in Chapters 1-7 links directly against `lib/gnu/static/libamos.a` the same way an external solver links AMOS, and every Python/CLI script in Chapters 5-10 runs against `python/.venv`:

```bash
# 1. Compile and drift-check all pure Fortran examples (Chapters 1-7)
fobis fetch
bash scripts/docs_examples.sh --check

# 2. Execute and drift-check all Python Truth & Comparator CLI examples (Chapters 5-10)
python/.venv/bin/python python/scripts/make_py_examples.py --check

# 3. Verify all 10 light/dark figure pairs and 4 WebM/MP4 cast bundles
python/.venv/bin/python python/scripts/make_tutorial_figures.py --check

# 4. Build the API documentation and VitePress site
fobis rule --ex makedoc
```

Chapter 7's multi-precision (`R4P` / `R16P`) and NVIDIA OpenACC LTO (`nvfortran -acc -gpu=cc89,lto,nofma`) output is stored under `docs/examples/device/t07_gpu_precision.txt`.

