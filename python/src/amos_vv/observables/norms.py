"""Neumaier-compensated AMR zone norm operators, observed-order reductions, and 2-level AMR self-test."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from amos_vv.adam_io.octree import AdamRun, AdamSnapshot
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.adam_io.zones import ZONE_NAMES, SnapshotZoneMasks, classify_snapshot_zones
from amos_vv.exceptions import AmosError, ObservableSelfTestError

if TYPE_CHECKING:
    from collections.abc import Callable

_REF_NORM_FLOOR = 1.0e-30


@dataclass(frozen=True)
class ZoneNormResult:
    """Volume-weighted `L1`, `L2`, and `Linf` error norms over one topological AMR zone."""

    zone: str
    cell_count: int
    volume: float
    l1: float
    l2: float
    linf: float
    rel_l1: float
    rel_l2: float
    rel_linf: float


@dataclass(frozen=True)
class NormsSelfTestReport:
    """Quantitative summary returned by `run_norms_self_test` (`norms --self-test`)."""

    p_obs_bulk_l2: float
    p_obs_seam_l2: float
    p_obs_ib_l2: float
    p_obs_global_l2: float
    max_rank_partition_diff: float
    coarse_norms: dict[str, ZoneNormResult]
    fine_norms: dict[str, ZoneNormResult]


def _scalar_neumaier(arr_1d: np.ndarray) -> float:
    """Sequential Neumaier compensated sum on a short 1-D `float64` array."""
    acc = 0.0
    comp = 0.0
    for val in arr_1d.tolist():
        t = acc + val
        if abs(acc) >= abs(val):
            comp += (acc - t) + val
        else:
            comp += (val - t) + acc
        acc = t
    return float(acc + comp)


def neumaier_sum(values: np.ndarray) -> float:
    """Compute an `O(eps_mach)` compensated `float64` sum independent of array length `N`.

    Applies vectorized Knuth TwoSum (`a + b == s + err` error-free transformation) tree folding in NumPy down to
    `<= 64` buckets, then combines the final buckets and accumulated residuals with sequential Neumaier summation.

    Parameters
    ----------
    values : np.ndarray
        Input array of any shape; cast to `float64` without precision loss.

    Returns
    -------
    float
        Compensated `float64` sum.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        return 0.0
    if n <= 64:
        return _scalar_neumaier(flat)

    cur = flat
    residuals: list[np.ndarray] = []
    while cur.size > 64:
        half = cur.size // 2
        a = cur[:half]
        b = cur[half : 2 * half]
        s = a + b
        v = s - a
        err = (a - (s - v)) + (b - v)
        residuals.append(err)
        cur = np.concatenate((s, cur[2 * half :])) if cur.size % 2 == 1 else s

    res_reduced = [neumaier_sum(r) if r.size > 64 else _scalar_neumaier(r) for r in residuals]
    tail = np.concatenate((cur, np.asarray(res_reduced, dtype=np.float64)))
    return _scalar_neumaier(tail)


def observed_order(err_coarse: float, err_fine: float, h_coarse: float, h_fine: float) -> float:
    """Compute observed algebraic convergence order `ln(err_c / err_f) / ln(h_c / h_f)`.

    Raises
    ------
    AmosError
        If errors or grid spacings are non-positive or `h_coarse == h_fine`.
    """
    if err_coarse <= 0.0 or err_fine <= 0.0:
        raise AmosError(f"Errors must be positive for observed_order, got ({err_coarse}, {err_fine})")
    if h_coarse <= 0.0 or h_fine <= 0.0 or h_coarse == h_fine:
        raise AmosError(f"Invalid grid spacings for observed_order: ({h_coarse}, {h_fine})")
    return float(np.log(err_coarse / err_fine) / np.log(h_coarse / h_fine))


def compute_zone_norms(
    snapshot: AdamSnapshot,
    zone_masks: SnapshotZoneMasks,
    field_name: str,
    exact: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | str,
    ref_scale: float | None = None,
) -> dict[str, ZoneNormResult]:
    """Compute Neumaier-compensated `L1`, `L2`, and `Linf` norms per topological AMR zone.

    Relative norms always divide by a positive reference norm (`L1`, `L2`, `Linf` of `exact`, or explicit positive
    `ref_scale`), never by a signed integral (`CLAUDE-gpu.md`).

    Parameters
    ----------
    snapshot : AdamSnapshot
        Canonically ordered AMR octree snapshot.
    zone_masks : SnapshotZoneMasks
        Zone classification matching `snapshot.blocks`.
    field_name : str
        Numerical field dataset name on each block.
    exact : Callable | str
        Either an analytical callable `exact(X, Y, Z)` or the name of a reference dataset stored on `snapshot`.
    ref_scale : float | None, optional
        Explicit positive reference scale overriding the exact field's zone norm denominator.

    Returns
    -------
    dict[str, ZoneNormResult]
        Mapping over `("all_fluid", "bulk", "amr_2to1_skin", "ib_skin", "bc_skin")`.
    """
    if len(snapshot.blocks) != len(zone_masks.per_block):
        raise AmosError("snapshot.blocks and zone_masks.per_block length mismatch")
    if ref_scale is not None and ref_scale <= 0.0:
        raise AmosError(f"ref_scale must be strictly positive, got {ref_scale}")

    all_zones = ("all_fluid", *ZONE_NAMES)
    vol_chunks: dict[str, list[float]] = {z: [] for z in all_zones}
    err_l1_chunks: dict[str, list[np.ndarray]] = {z: [] for z in all_zones}
    err_l2_chunks: dict[str, list[np.ndarray]] = {z: [] for z in all_zones}
    ref_l1_chunks: dict[str, list[np.ndarray]] = {z: [] for z in all_zones}
    ref_l2_chunks: dict[str, list[np.ndarray]] = {z: [] for z in all_zones}
    err_linf: dict[str, float] = dict.fromkeys(all_zones, 0.0)
    ref_linf: dict[str, float] = dict.fromkeys(all_zones, 0.0)
    counts: dict[str, int] = dict.fromkeys(all_zones, 0)

    for blk, bmask in zip(snapshot.blocks, zone_masks.per_block, strict=True):
        if field_name not in blk.fields:
            raise AmosError(f"Field {field_name!r} missing on block {blk.block_id}")
        u_num = blk.fields[field_name]
        if isinstance(exact, str):
            if exact not in blk.fields:
                raise AmosError(f"Reference field {exact!r} missing on block {blk.block_id}")
            u_ref = blk.fields[exact]
        else:
            xx, yy, zz = blk.cell_centers_mesh()
            u_ref = np.asarray(exact(xx, yy, zz), dtype=np.float64)

        abs_err = np.abs(u_num - u_ref)
        abs_ref = np.abs(u_ref)
        dv = blk.cell_volume

        for z in all_zones:
            mask = bmask.mask_for(z)
            n_sel = int(np.count_nonzero(mask))
            if n_sel == 0:
                continue
            counts[z] += n_sel
            vol_chunks[z].append(float(n_sel) * dv)
            e_sel = abs_err[mask]
            r_sel = abs_ref[mask]
            err_l1_chunks[z].append(e_sel * dv)
            err_l2_chunks[z].append((e_sel * e_sel) * dv)
            ref_l1_chunks[z].append(r_sel * dv)
            ref_l2_chunks[z].append((r_sel * r_sel) * dv)
            err_linf[z] = max(err_linf[z], float(np.max(e_sel)))
            ref_linf[z] = max(ref_linf[z], float(np.max(r_sel)))

    results: dict[str, ZoneNormResult] = {}
    for z in all_zones:
        if counts[z] == 0:
            results[z] = ZoneNormResult(
                zone=z,
                cell_count=0,
                volume=0.0,
                l1=0.0,
                l2=0.0,
                linf=0.0,
                rel_l1=0.0,
                rel_l2=0.0,
                rel_linf=0.0,
            )
            continue

        vol = neumaier_sum(np.asarray(vol_chunks[z], dtype=np.float64))
        l1 = neumaier_sum(np.concatenate(err_l1_chunks[z])) / vol
        l2 = float(np.sqrt(neumaier_sum(np.concatenate(err_l2_chunks[z])) / vol))
        linf = err_linf[z]

        if ref_scale is not None:
            den_l1 = den_l2 = den_linf = ref_scale
        else:
            den_l1 = max(neumaier_sum(np.concatenate(ref_l1_chunks[z])) / vol, _REF_NORM_FLOOR)
            den_l2 = max(float(np.sqrt(neumaier_sum(np.concatenate(ref_l2_chunks[z])) / vol)), _REF_NORM_FLOOR)
            den_linf = max(ref_linf[z], _REF_NORM_FLOOR)

        results[z] = ZoneNormResult(
            zone=z,
            cell_count=counts[z],
            volume=vol,
            l1=l1,
            l2=l2,
            linf=linf,
            rel_l1=l1 / den_l1,
            rel_l2=l2 / den_l2,
            rel_linf=linf / den_linf,
        )

    return results


def compute_zone_convergence(
    coarse_norms: dict[str, ZoneNormResult],
    fine_norms: dict[str, ZoneNormResult],
    h_coarse: float,
    h_fine: float,
    metric: str = "l2",
) -> dict[str, float]:
    """Compute per-zone observed convergence order `p_obs` between two AMR snapshots."""
    valid_metrics = ("l1", "l2", "linf", "rel_l1", "rel_l2", "rel_linf")
    if metric not in valid_metrics:
        raise AmosError(f"Unknown metric {metric!r}; expected one of {valid_metrics}")

    orders: dict[str, float] = {}
    for z, c_res in coarse_norms.items():
        f_res = fine_norms[z]
        if c_res.cell_count == 0 or f_res.cell_count == 0:
            continue
        ec = float(getattr(c_res, metric))
        ef = float(getattr(f_res, metric))
        if ec > 0.0 and ef > 0.0:
            orders[z] = observed_order(err_coarse=ec, err_fine=ef, h_coarse=h_coarse, h_fine=h_fine)
    return orders


def _sphere_phi(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, radius: float = 0.22) -> np.ndarray:
    """Algebraic sphere level set `(x^2 + y^2 + z^2) / R^2 - 1` (`< 0` inside solid)."""
    return (xx * xx + yy * yy + zz * zz) / (radius * radius) - 1.0


def _analytic_field(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
    """Smooth positive 3-D reference field for the 2-level AMR self-test."""
    return 1.5 + 0.4 * np.sin(np.pi * xx) * np.cos(np.pi * yy) * np.cos(0.5 * np.pi * zz)


def _planted_field_generator(
    skin_cells: int = 2,
    radius: float = 0.22,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], dict[str, np.ndarray]]:
    """Build an orthogonal geometric field planter with `O(h^5)` bulk and `O(h^2)` seam/IB errors.

    Uses closed-form geometric distance tests to the sphere `r = 0.22`, the square 2:1 AMR prism boundary
    `max(|x|, |y|) = 0.5`, and the outer box `[-1.5, 1.5] x [-1.5, 1.5] x [-2.0, 2.0]` rather than calling
    `classify_snapshot_zones`, so any topological leak between zones would contaminate `p_obs` and fail `--self-test`.
    """

    def make_fields(
        xx: np.ndarray,
        yy: np.ndarray,
        zz: np.ndarray,
        dxyz: np.ndarray,
        _lvl: int,
    ) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        w_tol = (float(skin_cells) + 1.0e-9) * h
        phi = _sphere_phi(xx, yy, zz, radius=radius)
        u_ex = _analytic_field(xx, yy, zz)

        # Exact stencil-box intersection with sphere phi <= 0 (matching 15-point stencil test)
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

        # Outer box [-1.5, 1.5] x [-1.5, 1.5] x [-2.0, 2.0]
        in_bc = (
            ((xx - (-1.5)) <= w_tol)
            | ((1.5 - xx) <= w_tol)
            | ((yy - (-1.5)) <= w_tol)
            | ((1.5 - yy) <= w_tol)
            | ((zz - (-2.0)) <= w_tol)
            | ((2.0 - zz) <= w_tol)
        )

        # Exact 2:1 AMR boundary is the square prism boundary {|x| <= 0.5, |y| <= 0.5, z in [-2, 2]}
        # Distance in Chebyshev/axis units to the boundary of [-0.5, 0.5]^2 in (x, y):
        on_x_wall = (np.abs(np.abs(xx) - 0.5) <= w_tol) & (np.abs(yy) <= 0.5 + w_tol)
        on_y_wall = (np.abs(np.abs(yy) - 0.5) <= w_tol) & (np.abs(xx) <= 0.5 + w_tol)
        in_seam = on_x_wall | on_y_wall

        err = np.zeros_like(u_ex)
        fluid = phi >= 0.0
        ib_zone = fluid & in_ib
        bc_zone = fluid & (~ib_zone) & in_bc
        seam_zone = fluid & (~ib_zone) & (~bc_zone) & in_seam
        bulk_zone = fluid & (~ib_zone) & (~bc_zone) & (~seam_zone)

        h_seam = h * float(2**_lvl)
        err[bulk_zone] = 0.85 * (h**5)
        err[seam_zone] = 0.45 * (h_seam**2)
        err[ib_zone] = 0.65 * (h**2)
        err[bc_zone] = 0.30 * (h**3)

        return {"u": u_ex + err, "phi": phi}

    return make_fields


def run_norms_self_test(work_dir: Path | None = None) -> NormsSelfTestReport:
    """Execute the analytical 64-block 2-level AMR zone-norm and multi-rank invariance self-test.

    Asserts (plan #1, step 1.3):
    1. 64-block 2-level AMR octree recovers `p_obs` within `+-0.02` of `[5.00, 2.00, 2.00]` in
       `[bulk, amr_2to1_skin, ib_skin]`;
    2. 1-file single-rank vs scrambled 4-file multi-rank HDF5 partitions agree to `<= 1e-15` across every zone and norm.

    Raises
    ------
    ObservableSelfTestError
        If any zone order or multi-rank invariance bound is violated.
    """
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="amos_norms_selftest_") as tmp:
            return run_norms_self_test(work_dir=Path(tmp))

    blocks_spec = build_synthetic_2level_octree_64()
    if len(blocks_spec) != 64:
        raise ObservableSelfTestError(f"Expected 64-block 2-level octree, got {len(blocks_spec)}")

    planter = _planted_field_generator(skin_cells=2, radius=0.22)
    dir_c = work_dir / "coarse_1rank"
    dir_f1 = work_dir / "fine_1rank"
    dir_f4 = work_dir / "fine_4rank"

    write_synthetic_adam_run(dir_c, blocks_spec, cells_per_axis=8, field_fn=planter, n_ranks=1)
    write_synthetic_adam_run(dir_f1, blocks_spec, cells_per_axis=16, field_fn=planter, n_ranks=1)
    write_synthetic_adam_run(
        dir_f4,
        blocks_spec,
        cells_per_axis=16,
        field_fn=planter,
        n_ranks=4,
        with_ghost=True,
        scramble_ranks=True,
    )

    snap_c = AdamRun(dir_c).load_step(100)
    snap_f1 = AdamRun(dir_f1).load_step(100)
    snap_f4 = AdamRun(dir_f4).load_step(100)

    masks_c = classify_snapshot_zones(snap_c, skin_cells=2, levelset_fn=_sphere_phi)
    masks_f1 = classify_snapshot_zones(snap_f1, skin_cells=2, levelset_fn=_sphere_phi)
    masks_f4 = classify_snapshot_zones(snap_f4, skin_cells=2, levelset_fn=_sphere_phi)

    norms_c = compute_zone_norms(snap_c, masks_c, field_name="u", exact=_analytic_field)
    norms_f1 = compute_zone_norms(snap_f1, masks_f1, field_name="u", exact=_analytic_field)
    norms_f4 = compute_zone_norms(snap_f4, masks_f4, field_name="u", exact=_analytic_field)

    max_rank_diff = 0.0
    for z in ("all_fluid", *ZONE_NAMES):
        r1 = norms_f1[z]
        r4 = norms_f4[z]
        if r1.cell_count != r4.cell_count:
            raise ObservableSelfTestError(f"Rank cell_count mismatch in {z}: {r1.cell_count} vs {r4.cell_count}")
        for attr in ("volume", "l1", "l2", "linf", "rel_l1", "rel_l2", "rel_linf"):
            diff = abs(float(getattr(r1, attr)) - float(getattr(r4, attr)))
            max_rank_diff = max(max_rank_diff, diff)

    if max_rank_diff > 1.0e-15:
        raise ObservableSelfTestError(f"1-rank vs 4-rank partition diff {max_rank_diff:.3e} exceeds 1e-15")

    orders = compute_zone_convergence(norms_c, norms_f1, h_coarse=1.0 / 8.0, h_fine=1.0 / 16.0, metric="l2")
    p_bulk = orders["bulk"]
    p_seam = orders["amr_2to1_skin"]
    p_ib = orders["ib_skin"]
    p_glob = orders["all_fluid"]

    targets = [("bulk", p_bulk, 5.00), ("amr_2to1_skin", p_seam, 2.00), ("ib_skin", p_ib, 2.00)]
    for z_name, p_got, p_want in targets:
        if abs(p_got - p_want) > 0.02:
            raise ObservableSelfTestError(
                f"Zone {z_name} observed order p_obs={p_got:.5f} outside {p_want:.2f} +- 0.02"
            )

    return NormsSelfTestReport(
        p_obs_bulk_l2=p_bulk,
        p_obs_seam_l2=p_seam,
        p_obs_ib_l2=p_ib,
        p_obs_global_l2=p_glob,
        max_rank_partition_diff=max_rank_diff,
        coarse_norms=norms_c,
        fine_norms=norms_f1,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m amos_vv.observables.norms --self-test`."""
    parser = argparse.ArgumentParser(description="AMOS Neumaier AMR zone-norm operator and self-test.")
    parser.add_argument("--self-test", action="store_true", required=True, help="Run 64-block 2-level AMR self-test.")
    parser.parse_args(argv)
    try:
        rep = run_norms_self_test()
    except ObservableSelfTestError as exc:
        print(f"norms --self-test: FAIL: {exc}", file=sys.stderr)
        return 1

    print(
        f"norms --self-test: ok "
        f"(bulk p_obs={rep.p_obs_bulk_l2:.4f}, amr_2to1_skin p_obs={rep.p_obs_seam_l2:.4f}, "
        f"ib_skin p_obs={rep.p_obs_ib_l2:.4f}, global_unsplit p_obs={rep.p_obs_global_l2:.4f}, "
        f"1-vs-4-rank max_diff={rep.max_rank_partition_diff:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
