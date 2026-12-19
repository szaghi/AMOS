---
title: "10. Comparator-Sealed Gates & Provenance Certificates"
description: Certify solver runs against frozen V0-V3 gate specifications with amos verify --require-sealed, inspect T2 vs T1 certificates, and understand tamper exit code 2.
---

# 10. `Comparator`-Sealed Gates & Provenance Certificates

Automated coding agents and rushed benchmark campaigns routinely "fix" failing verification tests by widening a tolerance in place, adding a conditional skip hook, dropping an assertion, or pointing the runner at a local edited spec. Following the `Comparator` separation principle (`ai-research-verification`), AMOS keeps frozen acceptance gates inside `python/gates/{flume,prism}/*.toml` and enforces cryptographic and repository-cleanliness preconditions before stamping a **`T2` (harness-verified)** claim tier.

## The `V0-V3` Gate Ladder & Quadrature Tolerance Decomposition

Every gate TOML specification declares its verification tier (`V0` smoke/conservation, `V1` exact/MMS/ODE order, `V2` orthogonal spectral/continuum companion, or `V3` external DNS/experimental validation), an explicit `expected_assertions` count, mandatory `scope_exclusions` stating what the gate does *not* prove, and per-assertion uncertainty budgets combined in quadrature:

$$
\tau_{\text{gate}} = \sqrt{u_{\text{num}}^2 + u_{\text{ref}}^2 + \delta_{\text{model}}^2}
$$

For `V1` and `V2` gates, $\delta_{\text{model}} = 0$ identically; any `V3` gate comparing against external DNS or experiments must declare its physical model discrepancy $\delta_{\text{model}}$ explicitly rather than hiding it inside a loose ad-hoc tolerance.

## Issuing a Sealed `T2` Certificate vs Exploratory `T1` (`--local-spec`)

When `amos verify` runs with `--require-sealed`, `verify_comparator_seal` checks four anti-gaming invariants before evaluating a single number:

1. `git status --porcelain` inside the AMOS repository is completely empty (zero modified, staged, or untracked files);
2. `--spec` resolves inside canonical `<amos_repo>/python/gates/` (`--local-spec` combined with `--require-sealed` is unconditionally rejected);
3. Zero assertions carry `skip` or `enabled = false` (`skipped_assertions == 0`);
4. The number of evaluated assertions equals `expected_assertions` (`passed_assertions == expected_assertions` for `PASS`).

During exploratory development you may evaluate a custom external specification by passing `--local-spec` *without* `--require-sealed`; AMOS evaluates the assertions normally and stamps the resulting JSON and Markdown certificate **`T1 (UNSEALED_LOCAL_SPEC)`** so unsealed runs can never impersonate a `T2` release gate:

<<< @/examples_py/snippets/t10_comparator_gates-comparator_verify.py{python}

<<< @/examples_py/output/t10_setup_and_verify.txt{text}

## Tamper Detection (`exit status 2`)

If any file in the AMOS repository is modified or an untracked file (such as a rogue `conftest.py`) appears while `--require-sealed` is active, `amos verify` aborts immediately with `GateSealError` and **exit status `2`** (distinct from numerical assertion failure exit status `1`):

<<< @/examples_py/output/t10_tamper.txt{text}

<img class="light-only" src="/tutorial/t10-comparator-seal-light.png" alt="Quadrature gate tolerance decomposition across V1-V3 tiers and Comparator seal verdict exit codes">
<img class="dark-only" src="/tutorial/t10-comparator-seal-dark.png" alt="Quadrature gate tolerance decomposition across V1-V3 tiers and Comparator seal verdict exit codes">

::: tip Key Takeaway
Use `--local-spec` (`T1`) freely while prototyping a new solver feature, and require `amos verify --require-sealed` (`T2`, `exit 0`, `0 skipped`) in CI and release gates. Never relax a sealed gate in place to turn a red solver run green.
:::

<details><summary>The complete script (<code>docs/examples_py/src/t10_comparator_gates.py</code>)</summary>

<<< @/examples_py/snippets/t10_comparator_gates.py{python}

</details>

Next: [Task-oriented recipes in the Cookbook](/cookbook/).
