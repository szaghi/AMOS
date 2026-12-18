# Immersed-Body Wake Observables & Nagata Supersonic Sphere Pack

`amos_vv.observables.ib_wake` implements multi-rank 2-level AMR sharp immersed-boundary extractors for pressure drag
$C_{d,p}$, viscous skin-friction drag $C_{d,v}$, surface-averaged Nusselt number $\mathrm{Nu}$, polar separation angle
$\theta_{\text{sep}}$, downstream recirculation bubble length $L_r / D$, supersonic bow-shock stand-off distance
$\Delta / D$, and Hann-windowed parabolic-FFT Strouhal shedding frequency $\mathrm{St}$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/nagata-sphere-dark.png">
  <img src="/verification/nagata-sphere-light.png" alt="2-level AMR sharp-IB observable convergence and audited Nagata supersonic sphere DNS benchmarks">
</picture>

## Exterior-Only Outward-Shifted Triquadratic Extraction

On sharp-IB Cartesian AMR runs, solid interior cells ($\phi < 0$) hold non-fluid state. `UniformFinePatch` stitches all
fine leaf blocks intersecting the body halo into a rank-order-invariant lattice and evaluates outward-shifted $3\times 3\times 3$
triquadratic Lagrange stencils (`O(h^3)`) at exterior normal probe rays $(s_1, s_2, s_3) = (1.80, 2.30, 2.80)\,h_f$. By
Cauchy–Schwarz ($s_1 > \sqrt{3}\,h_f = 1.7321\,h_f$), all 27 stencil nodes lie strictly inside $\phi > 0$.

`amos self-test --operator ib_wake` poisons $\phi < 0$ with `-999.0` on a 2-level AMR octree initialized from Step `2.1`'s
curved NS MMS sphere and verifies:

- observed convergence orders $p_{\text{obs}}(C_{d,p}) = 2.67$, $p_{\text{obs}}(C_{d,v}) = 2.52$, $p_{\text{obs}}(\mathrm{Nu}) = 2.54$ (`>= 1.95`);
- bitwise (`0.00e+00 <= 1e-14`) 1-rank vs scrambled 4-rank HDF5 partition invariance.

## Audited `external/nagata_sphere` Reference Pack

`python/vault/external/nagata_sphere/` (`60.5 KB`, SHA-256 verified) archives peer-reviewed 3-D body-fitted DNS
observables from **Nagata et al. (2016, *Phys. Fluids* 28:056101; 2018, *Int. J. Heat Mass Transf.* 120:284–299)** and
**Riahi et al. (2018, *J. Comput. Phys.* 374:361–391)** (cross-checked in **Ménez et al., 2023, *J. Comput. Phys.* 493:112465**
and **Turner, Seo & Mittal, 2024, *J. Comput. Phys.* 500:112748**, linked to `llm-wiki`
`immersed-boundary-methods/benchmarks/flow-past-sphere`):

| Regime ($Re_D = 300$) | $M_\infty$ | Thermal BC | $C_d$ | $C_{d,p}$ | $C_{d,v}$ | $L_r / D$ | $\theta_{\text{sep}}$ | $\Delta / D$ | $\mathrm{Nu}$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Transonic | $0.95$ | Adiabatic | $0.95$ | $0.70$ | $0.25$ | $3.49$ | $111.7^\circ$ | — | $0$ |
| Supersonic | $2.00$ | Adiabatic | $1.38$ | $1.05$ | $0.33$ | $0.37$ | $150.9^\circ$ | $0.20$ | $0$ |
| Supersonic heated | $2.00$ | $T_w = 2 T_\infty$ | $1.44$ | — | — | $0.29$ | $154.0^\circ$ | $0.22$ | $3.5$ |

`amos audit-vault --pack nagata_sphere` verifies exact drag decomposition ($C_d == C_{d,p} + C_{d,v}$), supersonic
Rayleigh Pitot stagnation $C_{p,\text{stag}}(M_\infty = 2.0, \gamma = 1.4) = 1.65730$, positivity, and monotonicity.

## Sealed `V3` Gate

`python/gates/flume/nagata_sphere_supersonic.toml` (`flume.nagata_sphere_supersonic`) declares explicit model-transport
discrepancy $\Delta_{\text{model}} = 0.015$ and cross-study DNS uncertainty $u_{\text{ref}} = 0.015$.
