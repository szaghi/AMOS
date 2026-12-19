---
title: "When AMOS Refuses: Seal & Audit Troubleshooting"
description: Every GateSealError (exit 2) and VaultAuditError (exit 1) refusal message, why AMOS blocks the run, and the legitimate fix.
---

# When AMOS Refuses: Seal & Audit Troubleshooting

`amos verify` and `amos audit-vault` distinguish **numerical solver failures (`exit status 1`)** from **harness integrity or seal violations (`exit status 2`, `GateSealError`)** and **corrupted reference packs (`exit status 1`, `VaultAuditError`)**. Refusals are intentional anti-gaming guardrails (`ai-research-verification`): never work around them by deleting checks or editing sealed files in `python/gates/`.

Here is the complete catalog of refusals reproduced verbatim against the `amos` CLI (`docs/examples_py/src/c05_refusal_catalog.py`), together with the legitimate fix for each.

## 1. Dirty Git Working Tree Under `--require-sealed` (`exit status 2`)

<<< @/examples_py/output/c05_r1_dirty.txt{text}

- **Why it refuses:** Any uncommitted edit or untracked file inside the AMOS checkout (such as an injected `conftest.py` or edited tolerance) invalidates the commit SHA recorded on a `T2` certificate.
- **Legitimate fix:** Run `git status` inside AMOS and remove scratch files (`git status --porcelain` must be empty) before running `--require-sealed`. During local prototyping, omit `--require-sealed` (AMOS will evaluate normally and stamp `T1 (DIRTY_WORKTREE)`).

## 2. Skipped or Disabled Assertion in a Gate Spec (`exit status 2`)

<<< @/examples_py/output/c05_r2_skip.txt{text}

- **Why it refuses:** Conditional skips (`skip = true`, `enabled = false`, `xfail`) silently turn broken verification gates green.
- **Legitimate fix:** Remove `skip` / `enabled = false`. Every assertion declared in a gate TOML must execute (`skipped_assertions == 0`). If a new exploratory check covers fewer assertions, write a separate `--local-spec` TOML with its honest `expected_assertions` count (`T1`).

## 3. Assertion Count Mismatch (`expected_assertions != len(assertions)`, `exit status 2`)

<<< @/examples_py/output/c05_r3_count.txt{text}

- **Why it refuses:** Prevents silent deletion of a failing `[[assertions]]` block without updating the header contract.
- **Legitimate fix:** Restore the missing `[[assertions]]` block (or set `expected_assertions` equal to the true assertion count when authoring a new spec).

## 4. Combining `--local-spec` With `--require-sealed` (`exit status 2`)

<<< @/examples_py/output/c05_r4_local_sealed.txt{text}

- **Why it refuses:** `T2` certificates can only be issued for specifications version-controlled under `<amos_repo>/python/gates/`.
- **Legitimate fix:** Drop `--require-sealed` when running `--local-spec` (`T1 (UNSEALED_LOCAL_SPEC)`), or promote the reviewed gate into `python/gates/` in a dedicated AMOS commit before sealing.

## 5. Undeclared `delta_model` on a `V3` Physical Validation Gate (`exit status 2`)

<<< @/examples_py/output/c05_r5_v3_delta.txt{text}

- **Why it refuses:** External DNS and experimental comparisons (`V3`) carry physical modeling differences (wall roughness, EOS, subgrid model, Mach/Reynolds matching). Hiding $\delta_{\text{model}}$ inside an inflated `u_num` conflates discretization error with physics discrepancy.
- **Legitimate fix:** Declare an explicit non-negative `delta_model = ...` in `[gate]` (and document its physical origin in comments / `scope_exclusions`).

## 6. Vault Pack Checksum, Precision, Size, or Physics Failure (`exit status 1`)

<<< @/examples_py/output/c05_r6_vault.txt{text}

- **Why it refuses:** `amos audit-vault` rejects any pack exceeding `max_size_kb` (`<= 500 KB`), mismatched `sha256_h5`, non-`float64` datasets (`float32` downcasts), `NaN`/`Inf` entries, or violated `[[physics_checks]]` (`energy_balance`, `drag_decomposition`, `rankine_hugoniot_stagnation`).
- **Legitimate fix:** Store strict `np.float64` reduced observables, verify every conservation check in Python before writing `data.h5`, and recompute `hashlib.sha256(h5_path.read_bytes()).hexdigest()` into `manifest.toml` (see [Ingest & Certify a `< 500 KB` Vault Pack](/cookbook/ingest-vault-pack)).

<details><summary>The fixture generator script (<code>docs/examples_py/src/c05_refusal_catalog.py</code>)</summary>

<<< @/examples_py/snippets/c05_refusal_catalog.py{python}

</details>
