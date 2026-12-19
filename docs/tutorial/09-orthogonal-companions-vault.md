---
title: "9. Orthogonal Companion Solvers & Audited Vault Packs"
description: Generate independent strict-FP64 spectral MHD and 1D3V continuum Vlasov-Maxwell baselines, quantify resolution uncertainty u_ref, and audit < 500 KB HDF5 + TOML vault packs.
---

# 9. Orthogonal Companion Solvers & Audited Vault Packs

Analytical and manufactured solutions (`V1`) test your PDE operators in smooth regimes, yet nonlinear turbulent cascades, current-sheet reconnection, and kinetic filamentation saturation have no closed-form formulas at late time. Comparing a finite-volume AMR run against an older run of the *same* finite-volume code only tests regression against your own discretization bugs.

AMOS bridges smooth `V1` truth and external literature `V3` benchmarks with **Tier `V2` orthogonal companion solvers**: completely independent strict-`float64`/`complex128` spectral and continuum solvers (`NumPy`/`SciPy` + optional `CuPy`) whose discretization shares zero stencil or particle-sampling machinery with `FLUME` or `PRISM`:

- **`amos_vv.spectral.mhd3d` (`SpectralMhd3dSolver`):** `2/3`-dealiased 3-D Fourier pseudo-spectral compressible visco-resistive-conductive MHD with exact spectral Leray-type $\mathbf{k}\cdot\hat{\mathbf{B}} = 0$ projection (`max|k . B_hat| <= 1e-15`) and RK4-integrated solenoidal, dilatational, pressure-dilatation, and Ohmic dissipation budgets;
- **`amos_vv.spectral.vlasov1d3v` (`Vlasov1d3vSolver`):** `2/3`-dealiased 1D3V asymmetrically weighted Fourier-Hermite continuum Vlasov-Maxwell solver free of $O(N_p^{-1/2})$ Monte-Carlo shot noise (`max_charge_drift <= 1e-15`).

## Certifying Resolution Uncertainty `u_ref` & Writing a `< 500 KB` Pack

AMOS never commits multi-gigabyte raw 3-D field checkpoints to git. Instead, every vault pack under `python/vault/{orthogonal,external}/<pack_id>/` stores only **reduced quantitative FP64 observables** (`data.h5` + `manifest.toml`) subject to a hard `< 500 KB` size ceiling, SHA-256 integrity hashing, strict `float64` dtype enforcement, and domain-specific physics checks (`energy_balance`, `drag_decomposition`, `rankine_hugoniot_stagnation`, `positive_definite`, `monotonic_increasing`).

Every orthogonal pack runs a paired `(coarse, fine)` resolution study and records the maximum normalized discrepancy across all tracked budgets as its certified reference uncertainty `u_ref`:

<<< @/examples_py/snippets/t09_companions_vault-companion_pack.py{python}

<<< @/examples_py/output/t09_companions_vault.txt{text}

## Auditing the Committed AMOS Reference Vault

Run `amos audit-vault --all` at any time to verify every `orthogonal` and `external` pack in `python/vault/` against its SHA-256 digest, `< 500 KB` budget, strict-FP64 finiteness rules, and physical conservation identities:

<<< @/examples_py/output/t09_audit_repo_vault.txt{text}

<img class="light-only" src="/tutorial/t09-vault-audit-light.png" alt="3-D spectral MHD Orszag-Tang kinetic, magnetic, and dissipation budgets and audited vault pack sizes below the 500 KB ceiling">
<img class="dark-only" src="/tutorial/t09-vault-audit-dark.png" alt="3-D spectral MHD Orszag-Tang kinetic, magnetic, and dissipation budgets and audited vault pack sizes below the 500 KB ceiling">

::: tip Key Takeaway
Store reduced quantitative curves with a measured resolution uncertainty `u_ref` and executable conservation checks rather than opaque checkpoint blobs. Any corrupted dataset, `float32` downcast, `NaN`, or broken energy/Rankine-Hugoniot balance fails `amos audit-vault` immediately.
:::

<details><summary>The complete script (<code>docs/examples_py/src/t09_companions_vault.py</code>)</summary>

<<< @/examples_py/snippets/t09_companions_vault.py{python}

</details>

Next: [10. `Comparator`-Sealed `V0-V3` Gates & `T1`/`T2` Certificates](/tutorial/10-comparator-gates-certificates).
