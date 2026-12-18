---
title: AdamRun & AMR Zone Norms
description: Canonical multi-rank ADAM octree/forest HDF5 reader, 3-D topological zone classifier, and self-tested Neumaier norm operators.
---

# `AdamRun` Octree Reader & Self-Tested AMR Zone Norms

In adaptive mesh refinement (`AMR`) and sharp immersed-boundary (`IB`) solvers such as `FLUME` and `PRISM`, global error norms mix distinct numerical regimes: an $O(h^5)$ bulk WENO/FD interior is inevitably bounded by $O(h^2)$ coarse-fine `2:1` prolongation/refluxing seams and $O(h^2)$ cut/ghost immersed-boundary skins. Evaluating an unsplit global $L_2$ or $L_\infty$ norm masks fifth-order bulk regressions behind second-order interface errors.

`amos_vv.adam_io` and `amos_vv.observables.norms` (Step `1.3`, Decision `D6` of [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1)) provide one canonical multi-rank octree/forest reader, an automatic 3-D topological cell classifier, and Neumaier-compensated zone norm operators verified by an orthogonal 64-block 2-level AMR `--self-test`.

![AMR topological zone masks and zone-split convergence](/verification/zone-masks-light.png){.light-only}
![AMR topological zone masks and zone-split convergence](/verification/zone-masks-dark.png){.dark-only}

*Regenerate or byte-check with `python/.venv/bin/python python/scripts/make_doc_figures.py --only zone-masks [--check]`.*

## Canonical `AdamRun` Multi-Rank & Forest Reader

`AdamRun` (`amos_vv.adam_io.octree`) reads single-realm run directories (`*.ini`, `<base>-<step:09d>-proc*.h5`, `<base>-<step:09d>.xdmf`, `*_history.dat`, `*-residuals.dat`) as well as multi-realm `forest.ini` manifests (`[forest]`, `[realm.k]`, `[forest.topology.face_k]`):

- **XH5F Fortran-to-Python layout fidelity:** Reverses XDMF `(z, y, x)` block metadata (`-origin`, `-dxdydz`) and transposes `(nk, nj, ni)` HDF5 datasets back to physical `(ni, nj, nk)` `float64` arrays.
- **Automatic ghost-layer stripping:** Detects whether checkpoints were saved with `with_ghost = .false.` or `with_ghost = .true.` by comparing dataset dimensions against `[grid] ni, nj, nk`, slicing interior cells and shifting `origin` by `+ngc_saved * dxyz`.
- **Bitwise rank-partition invariance:** Sorts loaded `AdamBlock` instances canonically by `(level, z0, y0, x0)` regardless of which MPI rank (`-proc00000k.h5`) wrote them. Combined with Neumaier summation, 1-rank and scrambled 4-rank checkpoints yield identical norms (`max_diff == 0.0 <= 1e-15`).

## Disjoint 3-D Topological Zone Partition (`classify_snapshot_zones`)

Every active fluid cell ($\phi(\mathbf{x}_c) \ge 0$) of width $\mathbf{d}_b = (\Delta x_b, \Delta y_b, \Delta z_b)$ is classified using stencil half-width `skin_cells` (default `2` cells) into four mutually exclusive zones partitioning the fluid volume ($\sum_Z V_Z = V_{\text{fluid}}$):

| Priority | Zone | Definition |
|---:|---|---|
| `1` | `ib_skin` | Fluid cells ($\phi \ge 0$) whose `[x_c +- w dx]` 15-point stencil box intersects the immersed boundary $\phi(\mathbf{x}) \le 0$ (no $|\nabla \phi| = 1$ assumption) |
| `2` | `bc_skin` | Remaining fluid cells within `w` local cell widths of any **non-periodic** outer domain face (`[bc_*] type != periodic`) |
| `3` | `amr_2to1_skin` | Remaining fluid cells (both coarse and fine sides) within `w` local cell widths of any face, edge, or corner contact between blocks of differing AMR level |
| `4` | `bulk` | Interior fluid cells whose full stencil lies on a single AMR level away from immersed and outer boundaries |

## Neumaier Norms & Positive-Norm Denominators

All reductions in `amos_vv.observables.norms` run in `float64` using vectorized Knuth `TwoSum` tree folding plus sequential Neumaier compensation (`neumaier_sum`), achieving $O(\varepsilon_{\text{mach}})$ rounding error independent of cell count $N$. Relative errors divide exclusively by positive reference norms ($\max(\|u_{\text{ref}}\|_{L^p(Z)}, 10^{-30})$ or explicit `ref_scale > 0`), preventing zero-mean antisymmetric denominator collapse.

### Analytical 64-Block 2-Level AMR `--self-test`

```bash
python/.venv/bin/python -m amos_vv.observables.norms --self-test
```

The self-test constructs a 64-block 2-level 3-D AMR octree ($32$ coarse $\ell=0$ unit blocks + $32$ fine $\ell=1$ central blocks) around an immersed sphere of radius $R = 0.22$, plants errors directly from closed-form Euclidean/prism geometry ($O(h^5)$ in the bulk, $O(h_{\text{seam}}^2)$ across the `2:1` AMR interface, $O(h^2)$ in the sphere skin), writes real 1-rank and scrambled 4-rank HDF5 runs at $N = 8$ and $N = 16$ cells/block-axis, and asserts:

| Metric | Target | Measured |
|---|---|---|
| `bulk` observed $L_2$ order $p_{\text{obs}}$ | $5.00 \pm 0.02$ | `4.9945` |
| `amr_2to1_skin` observed $L_2$ order $p_{\text{obs}}$ | $2.00 \pm 0.02$ | `2.0000` |
| `ib_skin` observed $L_2$ order $p_{\text{obs}}$ | $2.00 \pm 0.02$ | `2.0000` |
| Unsplit global `all_fluid` $L_2$ order (for contrast) | contaminated by seams | `2.5061` |
| 1-file vs scrambled 4-file (with ghosts) norm difference | $\le 10^{-15}$ | `0.00e+00` |
