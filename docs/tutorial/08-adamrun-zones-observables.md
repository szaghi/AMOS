---
title: "8. Reading ADAM Runs, Topological Zones & Observable Self-Tests"
description: Load multi-rank octree/forest HDF5 checkpoints with AdamRun, classify disjoint 3-D topological zones, and run all 5 mandatory --self-test observable operators.
---

# 8. Reading ADAM Runs, Topological Zones & Observable Self-Tests

A single global $L_2$ or $L_\infty$ norm over an adaptive mesh refinement (`AMR`) domain with curved immersed boundaries blends four completely different numerical mechanisms into one number. Even when your interior 5th-order WENO or 4th-order finite-difference stencil is working at design order, a 2nd-order 2:1 AMR prolongation operator or cut-cell ghost reconstruction pulls the global norm down to $O(h^2)$ (in $L_2$) or $O(h)$ (in $L_\infty$), hiding genuine interior regressions behind expected boundary behavior.

`amos_vv.adam_io` and `amos_vv.observables` solve this with one canonical multi-rank octree/forest reader (`AdamRun`), a disjoint 3-D topological classifier (`classify_snapshot_zones`), and five self-tested quantitative observable modules.

## Disjoint 3-D Topological Zones & Rank-Order Invariance

`AdamRun(run_dir).load_step()` reads single-rank or multi-rank ADAM `XH5F` HDF5 checkpoints (`<base>-<step:09d>-proc*.h5` + `.ini` or `forest.ini` manifests), reverses `(z, y, x)` metadata to physical `(x, y, z)`, strips ghost cells when present, and sorts every leaf block into canonical spatial order `(level, z0, y0, x0)`. That canonical ordering guarantees **bitwise `0.0` MPI partition invariance** regardless of how blocks were distributed across 1, 4, or 64 ranks.

`classify_snapshot_zones(snap, skin_cells=2, levelset_fn=...)` partitions every fluid cell (`phi >= 0`) into four mutually exclusive topological zones in strict priority order:

1. **`ib_skin`:** fluid cells whose stencil box of half-width `skin_cells * dxyz` intersects the solid boundary $\phi(\mathbf{x}) \le 0$;
2. **`bc_skin`:** remaining fluid cells within `skin_cells` of the physical domain outer faces;
3. **`amr_2to1_skin`:** remaining fluid cells within `skin_cells` of any coarse/fine 2:1 refinement interface;
4. **`bulk`:** pure interior fluid cells untouched by immersed walls, outer boundaries, or 2:1 AMR seams.

`compute_zone_norms` reduces volume-weighted `L1`, `L2`, and `Linf` errors over each zone using vectorized Knuth TwoSum + Neumaier compensation (`O(eps_mach)` independent of cell count) and strictly positive reference-norm denominators:

<<< @/examples_py/snippets/t08_adamrun_zones-zone_convergence.py{python}

<<< @/examples_py/output/t08_adamrun_zones.txt{text}

Look at the four observed orders: `bulk` recovers `4.99` ($O(h^5)$), `amr_2to1_skin` and `ib_skin` each recover `2.00` ($O(h^2)$), while `all_fluid` collapses to `2.51`. And the 1-rank vs scrambled 4-rank HDF5 partition difference is `0.0` across every zone and norm.

<img class="light-only" src="/tutorial/t08-zone-order-split-light.png" alt="Midplane z=0 slice of the 4 disjoint topological AMR zones and zone-split vs global L2 convergence orders">
<img class="dark-only" src="/tutorial/t08-zone-order-split-dark.png" alt="Midplane z=0 slice of the 4 disjoint topological AMR zones and zone-split vs global L2 convergence orders">

## Mandatory `--self-test` Observable Operators

Before any observable operator is allowed inside an AMOS gate specification, it must carry an analytical `--self-test` on a synthetic 2-level AMR octree verifying design convergence order and `< 1e-15` multi-rank invariance. Run all five operators (`norms`, `ib_wake`, `turbulence_mhd`, `em_spectral`, `pic_kinetics`) from the `amos` CLI:

<<< @/examples_py/output/t08_selftest_all.txt{text}

::: tip Key Takeaway
Never accept or debug an AMR solver using a single unpartitioned global norm. Assert design high order on `bulk` and scheme-consistent interface order on `amr_2to1_skin`, `ib_skin`, and `bc_skin` independently, and require `amos self-test --all` to pass before trusting any post-processing extractor.
:::

<details><summary>The complete script (<code>docs/examples_py/src/t08_adamrun_zones.py</code>)</summary>

<<< @/examples_py/snippets/t08_adamrun_zones.py{python}

</details>

Next: [9. Orthogonal Companion Solvers & `< 500 KB` Audited Vault Packs](/tutorial/09-orthogonal-companions-vault).
