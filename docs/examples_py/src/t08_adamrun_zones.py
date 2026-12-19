"""Tutorial Chapter 8: AdamRun multi-rank AMR octree loading, disjoint topological zones, and observable self-tests."""

from __future__ import annotations

# run t08_adamrun_zones python t08_adamrun_zones.py
# run t08_selftest_all amos self-test --all
# region zone_convergence
import tempfile
from pathlib import Path

from amos_vv.adam_io import (
    ZONE_NAMES,
    AdamRun,
    build_synthetic_2level_octree_64,
    classify_snapshot_zones,
    write_synthetic_adam_run,
)
from amos_vv.observables import compute_zone_convergence, compute_zone_norms
from amos_vv.observables.norms import _analytic_field, _planted_field_generator, _sphere_phi

blocks = build_synthetic_2level_octree_64()
planter = _planted_field_generator(skin_cells=2, radius=0.22)

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    write_synthetic_adam_run(work / "coarse_1r", blocks, cells_per_axis=8, field_fn=planter, n_ranks=1)
    write_synthetic_adam_run(work / "fine_1r", blocks, cells_per_axis=16, field_fn=planter, n_ranks=1)
    write_synthetic_adam_run(
        work / "fine_4r", blocks, cells_per_axis=16, field_fn=planter, n_ranks=4, with_ghost=True, scramble_ranks=True
    )

    snap_c = AdamRun(work / "coarse_1r").load_step()
    snap_f1 = AdamRun(work / "fine_1r").load_step()
    snap_f4 = AdamRun(work / "fine_4r").load_step()

    masks_c = classify_snapshot_zones(snap_c, skin_cells=2, levelset_fn=_sphere_phi)
    masks_f1 = classify_snapshot_zones(snap_f1, skin_cells=2, levelset_fn=_sphere_phi)
    masks_f4 = classify_snapshot_zones(snap_f4, skin_cells=2, levelset_fn=_sphere_phi)

    norms_c = compute_zone_norms(snap_c, masks_c, "u", _analytic_field)
    norms_f1 = compute_zone_norms(snap_f1, masks_f1, "u", _analytic_field)
    norms_f4 = compute_zone_norms(snap_f4, masks_f4, "u", _analytic_field)

orders = compute_zone_convergence(norms_c, norms_f1, h_coarse=1.0 / 8.0, h_fine=1.0 / 16.0, metric="l2")
sum_zones = sum(norms_f1[z].cell_count for z in ZONE_NAMES)
disjoint_ok = sum_zones == norms_f1["all_fluid"].cell_count
rank_diff = max(abs(norms_f1[z].l2 - norms_f4[z].l2) for z in ("all_fluid", *ZONE_NAMES))

print(f"disjoint fluid partition (4 zones == all_fluid) : {disjoint_ok} ({sum_zones} cells)")
print(
    f"zone p_obs (bulk, amr_2to1, ib_skin, all_fluid) : "
    f"({orders['bulk']:.2f}, {orders['amr_2to1_skin']:.2f}, {orders['ib_skin']:.2f}, {orders['all_fluid']:.2f})"
)
print(f"1-rank vs 4-rank MPI partition max |dL2| == 0.0 : {rank_diff <= 1.0e-15}")
# endregion zone_convergence
