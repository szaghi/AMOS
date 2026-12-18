# AMR MHD Turbulence Observables & Audited Chapelier/Lusher Compressible TGV Pack

Step `3.4` pairs self-tested multi-rank 2-level AMR compressible MHD turbulence diagnostics
(`python/src/amos_vv/observables/turbulence_mhd.py`) with the vector-audited compressible Taylor–Green Vortex (TGV)
reference pack (`python/vault/external/chapelier_tgv/`) from **Chapelier, Lusher, Van Noordt et al. (2024, *Phys. Fluids*
36:055146)** and **Lusher & Sandham (2021, *J. Comput. Phys.* 428:110073)**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/chapelier-tgv-dark.png">
  <img src="/verification/chapelier-tgv-light.png" alt="Chapelier et al. (2024) 2048^3 supersonic Taylor-Green vortex mesh ladder and 7-code subsonic verification">
</picture>

## Multi-Rank 2-Level AMR Turbulence Budgets & Isotropic Shell Spectra

`compute_mhd_turbulence_observables` mirrors FLUME's `compute_turbulence_integrands` (`adam_flume_dissipation_library.F90`)
and `compute_turbulence_integrals` (`adam_flume_cpu_dissipation_kernels.F90`) across arbitrary multi-rank AMR octree
checkpoints:

- $O(1)$ periodic leaf-block lookup with 27-point tensor-product triquadratic Lagrange halo reconstruction (`ng = 2`),
  reducing to bit-exact nodal copying across same-level periodic neighbors and $O(h^3)$ prolongation/restriction across
  2:1 AMR level seams;
- FLUME's 4th-order centered gradient stencil $(8(f_{i+1} - f_{i-1}) - (f_{i+2} - f_{i-2})) / (12\,\Delta x)$ for
  $(\mathbf{u}, \mathbf{B})$, evaluating kinetic energy $E_K$, magnetic energy $E_M$, enstrophy, Sutherland/power-law
  solenoidal dissipation $\varepsilon_s = \langle \mu(T)|\boldsymbol{\omega}|^2 \rangle$, dilatational dissipation
  $\varepsilon_d = \langle (\frac{4}{3}\mu(T) + \zeta)(\nabla\cdot\mathbf{u})^2 \rangle$, total viscous stress work
  $\langle \boldsymbol{\tau}:\nabla\mathbf{u} \rangle$, reversible pressure dilatation $\langle p\,\nabla\cdot\mathbf{u} \rangle$,
  and curl-form Ohmic dissipation $\varepsilon_\eta = \langle \eta |\nabla\times\mathbf{B}|^2 \rangle$ via compensated
  Neumaier volume summation;
- 3-D isotropic shell spectra $E_K(k)$ (from $\sqrt{\rho}\mathbf{u}$) and $E_M(k)$ (from $\mathbf{B}$) projected onto the
  finest periodic AMR lattice.

`amos self-test --operator turbulence_mhd` verifies all five budgets against closed-form 3-D compressible Sutherland MHD
Taylor–Green integrals:

- **Uniform 4th-order stencil:** $p_{\text{obs}} \ge 3.96 \ge 3.95$ across $(\varepsilon_s, \varepsilon_d, \varepsilon_\eta)$,
  with Parseval shell-spectrum identity $|\sum_k E_M(k) - E_M| / E_M \le 10^{-15}$;
- **Composite 64-block 2-level 2:1 AMR octree:** $p_{\text{obs}} \ge 3.50 \ge 1.95$ across all five budgets;
- **Multi-rank partition invariance:** `0.00e+00 <= 1e-15` between 1-file and scrambled 4-file XH5F checkpoints.

## Audited `external/chapelier_tgv` Reference Pack (`80.5 KB`)

Extracted directly from the vector polylines and major grid frames of Chapelier et al. (2024, Figs. 2–4 & 9–10; linked
to `llm-wiki` `turbulence-modelling/benchmarks/taylor-green-vortex`, $\gamma = 1.4$, $\mathrm{Pr} = 0.71$, Sutherland
$S / T_{\text{ref}} = 0.4042$):

| Regime | Reference Ensemble | $E_k(0)$ | $\varepsilon_s(0)$ | Peak $\varepsilon_s$ | Final $E_k$ | Uncertainty Annotation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| $M_0 = 0.5,\ \mathrm{Re} = 500$ (`t in [0, 10]`) | 7-code converged ensemble (`CODA 256`, `OpenSBLI 256`, `NS3D 256`, `SD3D 384`, `FLEXI 384`, `H3AMR 320`, `SPADE 512`) | `0.12500` | `1.500e-3` | `1.125e-2` | `0.05843` | Multi-code half-spread $\max |u_{\text{ref}}(E_k)| = 3.72\times 10^{-5}$ |
| $M_0 = 1.25,\ \mathrm{Re} = 1600$ (`t in [0, 20]`) | OpenSBLI 6th-order TENO ladder $64^3 \dots 2048^3$ (`1.96M` A64FX core-h) | `0.12500` | `4.6875e-4` | `1.064e-2` | `0.02484` | Converged $E_k$ (`1.39e-4`) & $\varepsilon_s$ (`2.24e-5`); **unresolved first shocklet peak** at $t \approx 2.6$: $\varepsilon_{d,2048} = 1.143\times 10^{-3}$ vs $\varepsilon_{d,1024} = 7.80\times 10^{-4}$ ($u_{\text{ref}} = 3.63\times 10^{-4}$, `31.7%`) |

## Sealed `V3` Gate

`python/gates/flume/chapelier_tgv_m1p25.toml` (`flume.chapelier_tgv_m1p25`) declares explicit subgrid/shock-capturing
model discrepancy $\Delta_{\text{model}} = 5.0\times 10^{-4}$ alongside the separate unresolved-shocklet $u_{\text{ref}} = 3.65\times 10^{-4}$
on `m1p25_re1600_peak1_eps_d`.
