---
title: Gate & Vault TOML Schema
description: Normative TOML schema reference for python/gates/*.toml V0-V3 gate specifications and python/vault/*/manifest.toml packs.
---

# Gate & Vault TOML Schema Reference

## 1. Gate Specification Schema (`python/gates/<app>/<name>.toml`)

Every sealed gate specification in `python/gates/` contains a top-level `[gate]` table and an `[[assertions]]` array of length `expected_assertions`.

```toml
[gate]
id = "flume.mms_ns_periodic_v1"          # unique dotted identifier
title = "3-D Periodic & 2-Level AMR Navier-Stokes MMS Zone-Split Order Gate"
tier_kind = "V1"                         # "V0" | "V1" | "V2" | "V3"
application = "flume"                    # "flume" | "prism" | "amos"
expected_assertions = 3                  # mandatory integer >= 1 (0 skipped enforced)
skin_cells = 2                           # AMR/IB/BC stencil half-width in local cells
levelset_field = "phi"                   # immersed-boundary level-set dataset (or "")
# delta_model = 2.5e-2                   # MANDATORY when tier_kind == "V3"
scope_exclusions = [                     # MANDATORY non-empty list of scope exclusions
  "Smooth manufactured regime only; shock-capturing limiters are outside this V1 statement.",
]
escape_hatches_forbidden = ["CFL", "limiter", "tolerances", "MMS source"]

[[assertions]]
name = "bulk_fifth_order_l2"
kind = "zone_order"                      # see supported assertion kinds below
zone = "bulk"
field = "u"
metric = "l2"
exact_oracle = "analytic_self_test"
min_order = 4.90
```

### Supported Assertion Kinds (`[[assertions]]`)

| `kind` | Required Keys | Optional Keys | Semantics |
|---|---|---|---|
| `zone_order` | `zone`, `field`, `min_order` | `metric` (`"l2"`), `exact_oracle`, `last_pairs` (`1`) | Asserts $p_{\text{obs}} \ge \text{min\_order}$ across $\ge 2$ sorted refinement levels |
| `zone_bound` | `zone`, `field`, `max_error` | `metric` (`"l2"`), `exact_oracle`, `u_ref` (`0.0`) | Asserts finest-grid zone norm $\le \text{max\_error} + U_{\text{ref}} + \Delta_{\text{model}}$ |
| `rank_invariance` | `field`, `tolerance` | `exact_oracle` | Asserts maximum zone-norm discrepancy between two partitions/backends $\le \text{tolerance}$ |
| `history_drift` | `history_suffix`, `column`, `max_drift` | `ref_scale` (positive float) | Asserts $\max_n |y_n - y_0| / \text{denom} \le \text{max\_drift}$ on `*_history.dat` |
| `vault_observable` | `vault_pack`, `dataset`, `field`, `tolerance` | `reduction` (`"mean"` \| `"max"`), `u_ref` (`0.0`) | Compares finest-run observable against `python/vault/<vault_pack>/data.h5` |

## 2. Reference Vault Manifest Schema (`python/vault/<category>/<pack_id>/manifest.toml`)

Every reference vault pack pairs a gzipped strict-`float64` HDF5 file `data.h5` (`< 500 KB` hard limit, Decision `D4`) with a `manifest.toml` audited by `amos audit-vault`:

```toml
[pack]
id = "ns_periodic_mms_seed"              # must match parent directory name
category = "orthogonal"                  # "orthogonal" (requires `generator`) | "external" (requires `citation`)
title = "3-D Periodic Compressible Navier-Stokes MMS Observable Seed Pack"
generator = "amos_vv.codegen.mms_ns_periodic"
u_ref = 5.0e-15                          # non-negative reference uncertainty bound U_ref
max_size_kb = 50.0                       # capped at <= 500.0 KB
sha256_h5 = "<64-char hex digest of data.h5>"

[[physics_checks]]
kind = "ideal_gas_eos"
p = "p"
rho = "rho"
temp = "temp"
r_gas = 1.0
tolerance = 1.0e-15
```

### Supported Vault Physics Checks (`[[physics_checks]]`)

| `kind` | Checked Physical Law |
|---|---|
| `drag_decomposition` | $\|C_d - (C_{d,p} + C_{d,v})\|_\infty \le \text{tolerance}$ |
| `ideal_gas_eos` | $\|p - \rho R T\|_\infty \le \text{tolerance}$ |
| `rankine_hugoniot_stagnation` | Supersonic ($M_\infty > 1$) Rayleigh Pitot stagnation pressure coefficient $C_{p,\text{stag}}$ |
| `energy_balance` | $\max_t |E(t) - E(0) + \int_0^t \varepsilon(s)\,\mathrm{d}s| / |E(0)| \le \text{tolerance}$ |
| `positive_definite` | $\min(\text{dataset}) \ge \text{min\_value}$ |
| `monotonic_increasing` | Strictly increasing coordinate/time grid ($\Delta t_n > 0$) |
