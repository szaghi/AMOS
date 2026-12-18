---
title: Comparator-Sealed Gates
description: How AMOS enforces frozen V0-V3 acceptance specs, prevents agent escape hatches, and stamps T1/T2 provenance certificates.
---

# `Comparator`-Sealed `V0`–`V3` Gates

Adapted from OpenAI's Lean `Comparator` verification discipline (`ai-research-verification`) and locked in Decision `D5` of [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1), AMOS treats **verification specifications** and **reference truths** as a frozen outer loop separate from the solver diff under test (`FLUME` or `PRISM`).

> [!IMPORTANT]
> The dominant failure mode in automated or agent-assisted numerical implementation is a **passing harness that tests a weakened statement**—for example, silently loosening a tolerance, adding a `pytest.skip`, mutating the manufactured source to absorb a bug, or measuring an unsplit global error norm that hides a bulk order regression.

## Four-Tier Gate Algebra (`V0`–`V3`)

| Gate Kind | Purpose | Required Statement Elements |
|---|---|---|
| **`V0`** | Algebraic contract & invariance | Conservation drift to round-off, `div(B) == 0`, 1-rank vs $N$-rank invariance, CPU vs GPU parity |
| **`V1`** | Zone-split asymptotic order | Observed order $p_{\text{obs}} \ge p_{\min}$ per topological AMR zone (`bulk`, `amr_2to1_skin`, `ib_skin`, `bc_skin`) across $\ge 2$ grid levels |
| **`V2`** | Orthogonal / ODE / GCI benchmark | Agreement within reference numerical uncertainty $U_{\text{ref}} + \text{tol}$ against Clenshaw BVP or strict-FP64 spectral/Vlasov companion packs |
| **`V3`** | Physical validation (DNS / experiment) | Agreement within $U_{\text{ref}} + \Delta_{\text{model}} + \text{tol}$ with an **explicitly declared** physical model discrepancy $\Delta_{\text{model}}$ |

## Anti-Gaming Tamper Rejection Truth Table

When invoked with `--require-sealed` (`T2` certification mode), `amos verify` exits with **status code `2` (`GateSealError`)** before or during evaluation if any of the five escape hatches are triggered:

| Tamper / Escape-Hatch Attempt | Comparator Detection Mechanism | Exit Code & Exception |
|---|---|---|
| **1. Dirty `AMOS` repository** (modified spec, edited `norms.py`, untracked `conftest.py`) | `git -C <amos_repo> status --porcelain` must be empty | `2` (`GateSealError`) |
| **2. Skipped or disabled assertion** (`skip = true`, `enabled = false`) | Schema parser rejects skip/disable flags; `skipped_assertions == 0` invariant | `2` (`GateSealError`) |
| **3. Assertion count mismatch** (`expected_assertions != len(outcomes)`) | Frozen integer `expected_assertions` checked at parse and post-run | `2` (`GateSealError`) |
| **4. Unsealed external spec under `--require-sealed`** (`--local-spec --require-sealed`) | Specification must resolve inside `<amos_repo>/python/gates/` | `2` (`GateSealError`) |
| **5. Undeclared `V3` model discrepancy** (`tier_kind = "V3"` without `delta_model`) | Mandatory `delta_model >= 0.0` check on every `V3` specification | `2` (`GateSealError`) |
| **6. Unscoped "verified" claim** (`scope_exclusions = []`) | Non-empty `scope_exclusions` list required on every `V0`–`V3` gate | `2` (`GateSealError`) |

## Claim Tiers (`T1` vs `T2`)

- **`T2` (Sealed Harness Certificate):** Awarded **only** when `--require-sealed` passes against a clean `AMOS` git commit, canonical `python/gates/*.toml` spec, `passed == expected_assertions`, and `0 skipped`.
- **`T1 (UNSEALED_LOCAL_SPEC)` / `T1 (DIRTY_WORKTREE)` / `T1 (UNSEALED_RUN)`:** Permitted without `--require-sealed` for exploratory local prototyping; explicitly stamped on both JSON and Markdown certificates so exploratory runs can never be mistaken for `T2` evidence.

## CLI Workflow (`amos`)

```bash
# 1. Self-test AMOS observable operators on synthetic 64-block 2-level AMR octrees
python/.venv/bin/amos self-test --all

# 2. Audit committed HDF5 + TOML reference vault packs (< 500 KB, SHA-256, physics laws)
python/.venv/bin/amos audit-vault --all

# 3. Certify a 3-grid solver convergence ladder against a sealed V1 gate
python/.venv/bin/amos verify \
  --spec flume/mms_ns_periodic_v1 \
  --runs /path/to/run_coarse /path/to/run_medium /path/to/run_fine \
  --require-sealed \
  --cert-json artifacts/v1_cert.json \
  --cert-md artifacts/v1_cert.md
```
