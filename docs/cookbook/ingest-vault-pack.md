---
title: "Ingest & Certify a < 500 KB Vault Pack"
description: Package reduced strict-FP64 literature or companion observables into data.h5 + manifest.toml with SHA-256 and physics checks, and certify with amos audit-vault.
---

# Ingest & Certify a `< 500 KB` Vault Pack

When adding a new Tier `V3` external DNS/experimental dataset or Tier `V2` orthogonal companion benchmark under `python/vault/{external,orthogonal}/<pack_id>/`, AMOS enforces five hard rules via `amos_vv.vault_audit`:

1. **Reduced observables only (`< 500 KB` total):** store 1-D profiles, spectra, time histories, and scalar tables, never raw 3-D field dumps;
2. **Strict `np.float64` (`track_times=False`):** every floating dataset in `data.h5` must have `dtype == float64` with zero `NaN` or `Inf` entries; passing `track_times=False` to `h5.create_dataset(...)` keeps the HDF5 file byte-reproducible so `sha256_h5` never drifts on regeneration;
3. **Complete provenance in `[pack]`:** `id`, `category` (`"orthogonal"` or `"external"`), `title`, `citation` + `doi` (for `"external"`) or `generator` (for `"orthogonal"`), optional `llm_wiki` bundle slug, positive `u_ref`, `max_size_kb <= 500.0`, and `sha256_h5`;
4. **Executable `[[physics_checks]]`:** at least one declarative conservation or thermodynamic check (`drag_decomposition`, `rankine_hugoniot_stagnation`, `ideal_gas_eos`, `energy_balance`, `positive_definite`, `monotonic_increasing`).

## Building & Auditing a Supersonic Aerodynamic Pack

The runnable script below builds an 8-dataset supersonic blunt-body validation pack (`data.h5` + `manifest.toml`), computes its deterministic SHA-256 digest, and certifies it through both the Python API (`audit_vault_pack`) and the `amos audit-vault` CLI:

<<< @/examples_py/snippets/c07_build_vault_pack-build_vault_pack.py{python}

<<< @/examples_py/output/c07_build_vault_pack.txt{text}

## Supported `[[physics_checks]]` Reference

| `kind` | Required Keys | Physical Identity Verified |
|---|---|---|
| `"monotonic_increasing"` | `dataset` | `np.all(np.diff(arr) > 0)` (time axes, Mach sweeps, wavenumber shells) |
| `"positive_definite"` | `dataset`, optional `min_value` (`0.0`) | `min(arr) >= min_value` (densities, temperatures, kinetic/magnetic energies) |
| `"drag_decomposition"` | `cd`, `cdp`, `cdv`, `tolerance` | $\max |C_d - (C_{dp} + C_{dv})| \le \text{tol}$ |
| `"rankine_hugoniot_stagnation"` | `mach`, `cp_stag`, `gamma`, `tolerance` | Rayleigh supersonic Pitot stagnation pressure ratio for all $M > 1$ entries |
| `"ideal_gas_eos"` | `p`, `rho`, `temp`, `r_gas`, `tolerance` | $\max |p - \rho R T| \le \text{tol}$ |
| `"energy_balance"` | `time`, `total_energy`, `dissipation_rate`, `tolerance` | Trapezoidal integral of dissipation matches $-\Delta E(t) / |E(0)|$ within `tolerance` |

<details><summary>The complete script (<code>docs/examples_py/src/c07_build_vault_pack.py</code>)</summary>

<<< @/examples_py/snippets/c07_build_vault_pack.py{python}

</details>
