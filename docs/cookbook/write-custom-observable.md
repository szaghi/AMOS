---
title: "Write a Custom Rank-Invariant AMR Observable"
description: Build a custom post-processing observable over AdamSnapshot + SnapshotZoneMasks with Neumaier compensation, positive-norm denominators, and a mandatory 2-level AMR --self-test.
---

# Write a Custom Rank-Invariant AMR Observable

Every quantitative extractor under `python/src/amos_vv/observables/` (`norms`, `ib_wake`, `turbulence_mhd`, `em_spectral`, `pic_kinetics`) obeys four architectural invariants so post-processing bugs can never masquerade as solver regressions:

1. **Operate on `AdamSnapshot` + `SnapshotZoneMasks`:** `AdamRun.load_step()` has already stripped ghost layers, reversed `XH5F` `(z, y, x)` metadata to `(x, y, z)`, and sorted blocks by canonical `(level, z0, y0, x0)`. Iterating `zip(snapshot.blocks, zone_masks.per_block, strict=True)` processes blocks in the exact same sequence regardless of MPI rank count;
2. **Accumulate with `neumaier_sum` (`float64`):** naive `np.sum` over $10^7$ cells accumulates $O(N\varepsilon_{\text{mach}})$ rounding drift; `amos_vv.observables.neumaier_sum` folds vectorized Knuth TwoSum trees down to $O(\varepsilon_{\text{mach}})$ independent of $N$;
3. **Normalize by a positive scale:** never divide by a signed integral whose symmetry mean can vanish (`CLAUDE-gpu.md`);
4. **Ship a mandatory 2-level AMR `--self-test`:** build a synthetic 64-block 2-level octree with an exact closed-form integral, assert expected convergence order between coarse and fine grids, and assert `|val_1rank - val_4rank_scrambled| <= 1e-15` (`ObservableSelfTestError` on violation).

## Complete Example: Zone-Masked Fluid Kinetic Energy Extractor & Self-Test

The script below implements `compute_zone_kinetic_energy` over the fluid exterior of a curved immersed sphere $\phi(\mathbf{x}) \ge 0$ on the 64-block 2-level AMR octree, verifies $O(h^2)$ cut-cell midpoint volume-quadrature convergence against the exact analytical fluid integral $\int_{\Omega \setminus B_R} \frac{1}{2}\rho|\mathbf{u}|^2\,\mathrm{d}V$, and proves `0.0` difference between a single-rank checkpoint and a ghost-padded, rank-scrambled 4-rank MPI checkpoint:

<<< @/examples_py/snippets/c08_custom_amr_observable-custom_observable.py{python}

<<< @/examples_py/output/c08_custom_amr_observable.txt{text}

## Wiring Your Observable Into `amos self-test`

To promote a custom observable into `amos_vv.observables`:

1. Place the module at `python/src/amos_vv/observables/<name>.py` with a `run_<name>_self_test()` function and `python -m amos_vv.observables.<name> --self-test` entrypoint;
2. Re-export its public functions and `SelfTestReport` dataclass in `python/src/amos_vv/observables/__init__.py`;
3. Add `"<name>"` to `_cmd_self_test` and `--operator choices` in `python/src/amos_vv/cli.py`, and add a unit test under `python/tests/test_<name>_selftest.py`.

<details><summary>The complete script (<code>docs/examples_py/src/c08_custom_amr_observable.py</code>)</summary>

<<< @/examples_py/snippets/c08_custom_amr_observable.py{python}

</details>
