"""Cookbook Recipe 5: Diagnose global L2 order collapse by comparing bulk, amr_2to1_skin, ib_skin, and bc_skin."""

from __future__ import annotations

# run c04_diagnose_seam_collapse python c04_diagnose_seam_collapse.py
# region diagnose_zones
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from amos_vv.adam_io import (
    AdamRun,
    build_synthetic_2level_octree_64,
    classify_snapshot_zones,
    write_synthetic_adam_run,
)
from amos_vv.observables import compute_zone_convergence, compute_zone_norms
from amos_vv.observables.norms import _analytic_field, _sphere_phi


def make_fault_planter(
    p_bulk: int = 5,
    p_seam: int = 2,
    p_ib: int = 2,
    p_bc: int = 3,
    skin_cells: int = 2,
    radius: float = 0.22,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], dict[str, np.ndarray]]:
    """Plant distinct algebraic truncation exponents `(p_bulk, p_seam, p_ib, p_bc)` across the 4 topological zones."""

    def planter(
        xx: np.ndarray,
        yy: np.ndarray,
        zz: np.ndarray,
        dxyz: np.ndarray,
        lvl: int,
    ) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        w_tol = (float(skin_cells) + 1.0e-9) * h
        phi = _sphere_phi(xx, yy, zz, radius=radius)
        u_ex = _analytic_field(xx, yy, zz)

        rx = ry = rz = float(skin_cells) * h
        pmin = phi.copy()
        pmax = phi.copy()
        offsets = [(rx, 0.0, 0.0), (-rx, 0.0, 0.0), (0.0, ry, 0.0), (0.0, -ry, 0.0), (0.0, 0.0, rz), (0.0, 0.0, -rz)]
        for sx in (-rx, rx):
            for sy in (-ry, ry):
                for sz in (-rz, rz):
                    offsets.append((sx, sy, sz))
        for ox, oy, oz in offsets:
            po = _sphere_phi(xx + ox, yy + oy, zz + oz, radius=radius)
            np.minimum(pmin, po, out=pmin)
            np.maximum(pmax, po, out=pmax)
        in_ib = (phi >= 0.0) & (pmin <= 0.0) & (pmax >= 0.0)
        in_bc = (np.abs(xx) >= 1.5 - w_tol) | (np.abs(yy) >= 1.5 - w_tol) | (np.abs(zz) >= 2.0 - w_tol)
        on_x = (np.abs(np.abs(xx) - 0.5) <= w_tol) & (np.abs(yy) <= 0.5 + w_tol)
        on_y = (np.abs(np.abs(yy) - 0.5) <= w_tol) & (np.abs(xx) <= 0.5 + w_tol)

        fluid = phi >= 0.0
        ib_z = fluid & in_ib
        bc_z = fluid & (~ib_z) & in_bc
        seam_z = fluid & (~ib_z) & (~bc_z) & (on_x | on_y)
        bulk_z = fluid & (~ib_z) & (~bc_z) & (~seam_z)

        h_seam = h * float(2**lvl)
        err = np.zeros_like(u_ex)
        err[bulk_z] = 0.85 * (h**p_bulk)
        err[seam_z] = 0.45 * (h_seam**p_seam)
        err[ib_z] = 0.65 * (h**p_ib)
        err[bc_z] = 0.30 * (h**p_bc)
        return {"u": u_ex + err, "phi": phi}

    return planter


blocks = build_synthetic_2level_octree_64()
cases = [
    ("healthy_solver", make_fault_planter(p_bulk=5, p_seam=2, p_ib=2)),
    ("seam_prolong_bug", make_fault_planter(p_bulk=5, p_seam=1, p_ib=2)),
    ("ib_ghost_bug", make_fault_planter(p_bulk=5, p_seam=2, p_ib=1)),
]

print("case               bulk   amr_2to1   ib_skin   all_fluid")
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for label, fn in cases:
        write_synthetic_adam_run(work / f"{label}_c", blocks, cells_per_axis=8, field_fn=fn, n_ranks=1)
        write_synthetic_adam_run(work / f"{label}_f", blocks, cells_per_axis=16, field_fn=fn, n_ranks=1)
        sc = AdamRun(work / f"{label}_c").load_step()
        sf = AdamRun(work / f"{label}_f").load_step()
        mc = classify_snapshot_zones(sc, skin_cells=2, levelset_fn=_sphere_phi)
        mf = classify_snapshot_zones(sf, skin_cells=2, levelset_fn=_sphere_phi)
        ord_map = compute_zone_convergence(
            compute_zone_norms(sc, mc, "u", _analytic_field),
            compute_zone_norms(sf, mf, "u", _analytic_field),
            h_coarse=1.0 / 8.0,
            h_fine=1.0 / 16.0,
            metric="l2",
        )
        print(
            f"{label:<17} {ord_map['bulk']:5.2f}      {ord_map['amr_2to1_skin']:5.2f}     "
            f"{ord_map['ib_skin']:5.2f}       {ord_map['all_fluid']:5.2f}"
        )
# endregion diagnose_zones
