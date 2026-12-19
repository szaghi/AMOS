"""Cookbook Recipe 9: Write a rank-order-invariant 2-level AMR observable with Neumaier sum and mandatory self-test."""

from __future__ import annotations

# run c08_custom_amr_observable python c08_custom_amr_observable.py
# region custom_observable
import tempfile
from pathlib import Path

import numpy as np

from amos_vv.adam_io import (
    AdamRun,
    AdamSnapshot,
    SnapshotZoneMasks,
    build_synthetic_2level_octree_64,
    classify_snapshot_zones,
    write_synthetic_adam_run,
)
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables import neumaier_sum, observed_order
from amos_vv.observables.norms import _sphere_phi


def compute_zone_kinetic_energy(
    snapshot: AdamSnapshot,
    zone_masks: SnapshotZoneMasks,
    zone: str = "all_fluid",
    u_ref_speed: float = 1.0,
) -> float:
    """Compute dimensionless volume-averaged fluid kinetic energy `<0.5 * rho * |u|^2> / (0.5 * u_ref^2)`."""
    if u_ref_speed <= 0.0:
        msg = f"Reference speed must be strictly positive, got {u_ref_speed}"
        raise ValueError(msg)

    ke_chunks: list[np.ndarray] = []
    vol_chunks: list[float] = []
    for blk, bmask in zip(snapshot.blocks, zone_masks.per_block, strict=True):
        mask = bmask.mask_for(zone)
        n_sel = int(np.count_nonzero(mask))
        if n_sel == 0:
            continue
        rho = blk.fields["rho"][mask]
        ux = blk.fields["ux"][mask]
        uy = blk.fields["uy"][mask]
        uz = blk.fields["uz"][mask]
        dv = blk.cell_volume
        ke_chunks.append(0.5 * rho * (ux * ux + uy * uy + uz * uz) * dv)
        vol_chunks.append(float(n_sel) * dv)

    if not vol_chunks:
        return 0.0
    vol = neumaier_sum(np.asarray(vol_chunks, dtype=np.float64))
    ke_int = neumaier_sum(np.concatenate(ke_chunks))
    denom = max(0.5 * (u_ref_speed * u_ref_speed) * vol, 1.0e-30)
    return float(ke_int / denom)


def run_kinetic_energy_self_test() -> tuple[float, float]:
    """Verify O(h^2) midpoint convergence on a curved-sphere 2-level AMR octree and <= 1e-15 MPI rank invariance."""
    r_sph = 0.22
    v_dom = 3.0 * 3.0 * 4.0
    v_sph = (4.0 / 3.0) * np.pi * (r_sph**3)
    # Exact fluid integral of rho * |u|^2 / 2 = 0.5 * (x^2 + y^2 + z^2) over [-1.5,1.5]^2 x [-2,2] \ {r <= R}
    ix2_box = (2.0 * (1.5**3) / 3.0) * 3.0 * 4.0
    iz2_box = 3.0 * 3.0 * (2.0 * (2.0**3) / 3.0)
    ir2_sph = 4.0 * np.pi * (r_sph**5) / 5.0
    exact_ke = 0.5 * ((2.0 * ix2_box + iz2_box) - ir2_sph) / (0.5 * (v_dom - v_sph))

    def field_fn(
        xx: np.ndarray,
        yy: np.ndarray,
        zz: np.ndarray,
        _dxyz: np.ndarray,
        _lvl: int,
    ) -> dict[str, np.ndarray]:
        return {"rho": np.ones_like(xx), "ux": xx, "uy": yy, "uz": zz, "phi": _sphere_phi(xx, yy, zz, radius=r_sph)}

    blocks = build_synthetic_2level_octree_64()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_synthetic_adam_run(work / "c1", blocks, cells_per_axis=8, field_fn=field_fn, n_ranks=1)
        write_synthetic_adam_run(work / "f1", blocks, cells_per_axis=16, field_fn=field_fn, n_ranks=1)
        write_synthetic_adam_run(
            work / "f4", blocks, cells_per_axis=16, field_fn=field_fn, n_ranks=4, with_ghost=True, scramble_ranks=True
        )

        sc = AdamRun(work / "c1").load_step()
        sf1 = AdamRun(work / "f1").load_step()
        sf4 = AdamRun(work / "f4").load_step()

        ke_c = compute_zone_kinetic_energy(sc, classify_snapshot_zones(sc, skin_cells=2, levelset_fn=_sphere_phi))
        ke_f1 = compute_zone_kinetic_energy(sf1, classify_snapshot_zones(sf1, skin_cells=2, levelset_fn=_sphere_phi))
        ke_f4 = compute_zone_kinetic_energy(sf4, classify_snapshot_zones(sf4, skin_cells=2, levelset_fn=_sphere_phi))

    p_obs = observed_order(abs(ke_c - exact_ke), abs(ke_f1 - exact_ke), h_coarse=1.0 / 8.0, h_fine=1.0 / 16.0)
    rank_diff = abs(ke_f1 - ke_f4)
    if p_obs < 1.80 or rank_diff > 1.0e-15:
        msg = f"Self-test failed: p_obs={p_obs:.3f}, rank_diff={rank_diff:.2e}"
        raise ObservableSelfTestError(msg)
    return p_obs, rank_diff


p_val, r_diff = run_kinetic_energy_self_test()
print(f"2-level curved-IB AMR self-test order >= 1.8 : {p_val >= 1.80} (p_obs={p_val:.2f})")
print(f"1-rank vs scrambled 4-rank diff <= 1e-15     : {r_diff <= 1.0e-15}")
# endregion custom_observable
