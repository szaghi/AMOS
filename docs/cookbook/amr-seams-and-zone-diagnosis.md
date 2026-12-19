---
title: "Diagnosing AMR Seam & Immersed-Boundary Order Collapse"
description: Read zone-resolved observed-order tables to isolate interior stencil regressions from 2:1 AMR prolongation and cut-cell ghost extrapolation bugs.
---

# Diagnosing AMR Seam & Immersed-Boundary Order Collapse

When a grid-refinement study on an adaptive mesh with curved solid bodies reports a disappointing global $L_2$ order such as $p_{\text{obs}} \approx 1.5$, staring at `all_fluid` alone cannot tell you whether your interior WENO/FD stencil broke, your 2:1 coarse-to-fine prolongation dropped to piecewise-constant injection, or your immersed-boundary (`IB`) ghost-point mirror lost a normal sign.

Because `classify_snapshot_zones` partitions every fluid cell into four **mutually exclusive** topological zones (`bulk`, `amr_2to1_skin`, `ib_skin`, `bc_skin`), each class of solver defect produces an unmistakable signature in the per-zone `compute_zone_convergence` table.

## Reading the Four Fault Signatures

| Observed `p_obs` Table `(bulk, amr_2to1_skin, ib_skin, bc_skin)` | Root Cause | Where to Look in Your Solver |
|---|---|---|
| `(5.00, 2.00, 2.00, 3.00)` while `all_fluid ~ 2.5` | **Healthy mixed-order AMR/IB run** (not a bug!) | Nothing is broken: lower-order interface skins have $O(1)$ surface area and naturally dominate unpartitioned global $L_2$ on fine grids |
| `(5.00, 1.00, 2.00, 3.00)` while `all_fluid ~ 1.5` | **2:1 AMR prolongation / restriction defect** | Coarse-to-fine ghost prolongation weights, half-cell center offsets `+-dx/4`, or missing `update device` after multi-level MPI halo exchange |
| `(5.00, 2.00, 1.00, 3.00)` while `all_fluid ~ 1.6` | **Immersed-boundary ghost-cell defect** | Mirror-point distance along $\nabla\phi / \|\nabla\phi\|$, bilinear/trilinear fluid-probe interpolation, or adiabatic $\partial_n T = 0$ ghost sign |
| `(2.00, 2.00, 2.00, 2.00)` | **Interior PDE operator or RK stage bug** | Missing cross-derivative viscous terms, midpoint source evaluation instead of `*_cell_avg`, or frozen $t_n$ manufactured source across RK stages |

## Reproducing & Isolating Seam vs IB Faults Programmatically

The following standalone script runs three synthetic 2-level 64-block AMR refinement studies (`healthy_solver`, `seam_prolong_bug`, and `ib_ghost_bug`). Notice how `bulk` stays pinned at `4.99` across both interface faults while the broken skin zone drops cleanly from `2.00` to `1.00`:

<<< @/examples_py/snippets/c04_diagnose_seam_collapse-diagnose_zones.py{python}

<<< @/examples_py/output/c04_diagnose_seam_collapse.txt{text}

<img class="light-only" src="/cookbook/c04-zone-diagnosis-light.png" alt="Zone-split observed order signatures across healthy, 2:1 AMR prolongation fault, IB ghost fault, and interior stencil fault">
<img class="dark-only" src="/cookbook/c04-zone-diagnosis-dark.png" alt="Zone-split observed order signatures across healthy, 2:1 AMR prolongation fault, IB ghost fault, and interior stencil fault">

<details><summary>The complete script (<code>docs/examples_py/src/c04_diagnose_seam_collapse.py</code>)</summary>

<<< @/examples_py/snippets/c04_diagnose_seam_collapse.py{python}

</details>
