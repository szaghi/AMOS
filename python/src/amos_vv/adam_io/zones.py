"""3-D topological AMR cell classification (`bulk`, `amr_2to1_skin`, `ib_skin`, `bc_skin`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from amos_vv.adam_io.octree import AdamBlock, AdamSnapshot

ZONE_NAMES: tuple[str, ...] = ("bulk", "amr_2to1_skin", "ib_skin", "bc_skin")


@dataclass(frozen=True)
class BlockZoneMask:
    """Boolean cell masks of shape `(ni, nj, nk)` for one `AdamBlock`."""

    fluid: np.ndarray
    bulk: np.ndarray
    amr_2to1_skin: np.ndarray
    ib_skin: np.ndarray
    bc_skin: np.ndarray
    raw_amr_2to1_skin: np.ndarray
    raw_ib_skin: np.ndarray
    raw_bc_skin: np.ndarray

    def mask_for(self, zone: str) -> np.ndarray:
        """Return boolean `(ni, nj, nk)` mask for `zone` (`all_fluid` or one of `ZONE_NAMES`)."""
        if zone == "all_fluid":
            return self.fluid
        if zone == "bulk":
            return self.bulk
        if zone == "amr_2to1_skin":
            return self.amr_2to1_skin
        if zone == "ib_skin":
            return self.ib_skin
        if zone == "bc_skin":
            return self.bc_skin
        raise ValueError(f"Unknown zone {zone!r}; expected one of {('all_fluid', *ZONE_NAMES)}")


@dataclass(frozen=True)
class SnapshotZoneMasks:
    """Per-block topological cell zone classification across an `AdamSnapshot`."""

    skin_cells: int
    per_block: tuple[BlockZoneMask, ...]

    def zone_counts(self) -> dict[str, int]:
        """Return total cell count in each disjoint fluid zone plus `all_fluid` and `solid`."""
        counts = dict.fromkeys(("all_fluid", *ZONE_NAMES, "solid"), 0)
        for bm in self.per_block:
            counts["all_fluid"] += int(np.count_nonzero(bm.fluid))
            counts["solid"] += int(bm.fluid.size - np.count_nonzero(bm.fluid))
            for z in ZONE_NAMES:
                counts[z] += int(np.count_nonzero(bm.mask_for(z)))
        return counts


def _find_coarse_fine_seams(
    blocks: tuple[AdamBlock, ...],
    emin: np.ndarray,
    emax: np.ndarray,
    periodic: tuple[bool, bool, bool],
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Find incident coarse-fine 2:1 interface bounding boxes `[seam_lo, seam_hi]` for every block.

    Accounts for face, edge, and corner contacts between blocks of different refinement levels, including periodic
    wrapping along periodic domain axes.
    """
    n_blk = len(blocks)
    domain_len = emax - emin
    lows = np.array([b.origin for b in blocks], dtype=np.float64)
    highs = np.array([b.upper for b in blocks], dtype=np.float64)
    levels = np.array([b.level for b in blocks], dtype=np.int32)
    min_dx = min(float(np.min(b.dxyz)) for b in blocks)
    tol = 1.0e-8 * min_dx

    shifts_per_axis: list[tuple[float, ...]] = [
        (-float(domain_len[a]), 0.0, float(domain_len[a])) if periodic[a] else (0.0,) for a in range(3)
    ]

    seams_by_block: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_blk)]

    for i in range(n_blk):
        lo_i = lows[i]
        hi_i = highs[i]
        lv_i = levels[i]
        for j in range(i + 1, n_blk):
            if levels[j] == lv_i:
                continue
            lo_j_base = lows[j]
            hi_j_base = highs[j]
            for sx in shifts_per_axis[0]:
                if max(lo_i[0], lo_j_base[0] + sx) > min(hi_i[0], hi_j_base[0] + sx) + tol:
                    continue
                for sy in shifts_per_axis[1]:
                    if max(lo_i[1], lo_j_base[1] + sy) > min(hi_i[1], hi_j_base[1] + sy) + tol:
                        continue
                    for sz in shifts_per_axis[2]:
                        shift = np.array([sx, sy, sz], dtype=np.float64)
                        lo_j = lo_j_base + shift
                        hi_j = hi_j_base + shift
                        ov_lo = np.maximum(lo_i, lo_j)
                        ov_hi = np.minimum(hi_i, hi_j)
                        if np.all(ov_hi >= ov_lo - tol):
                            seam_lo = np.minimum(ov_lo, ov_hi)
                            seam_hi = np.maximum(ov_lo, ov_hi)
                            seams_by_block[i].append((seam_lo, seam_hi))
                            seams_by_block[j].append((seam_lo - shift, seam_hi - shift))

    return seams_by_block


def _ib_mask_for_block(
    blk: AdamBlock,
    skin_cells: int,
    levelset_field: str | None,
    levelset_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None,
    exclude_solid: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(fluid_mask, raw_ib_skin_mask)` on `blk` without assuming `|grad(phi)| == 1`.

    When `levelset_fn` is provided, tests whether each cell's stencil box `[x_c +- skin_cells*dx] * ...` intersects
    the zero level set `phi <= 0` by sampling the stencil center, face centers, and 8 stencil corners (15 points per
    cell, vectorized across the block), accurately capturing curved algebraic level sets such as `(r/R)^2 - 1 = 0`.
    When only a discrete `levelset_field` array is stored on the block, detects sign changes within a Chebyshev
    neighborhood of radius `skin_cells` cells.
    """
    ni, nj, nk = blk.shape
    if levelset_fn is None and (levelset_field is None or levelset_field not in blk.fields):
        return np.ones((ni, nj, nk), dtype=bool), np.zeros((ni, nj, nk), dtype=bool)

    if levelset_fn is not None:
        xx, yy, zz = blk.cell_centers_mesh()
        phi_c = np.asarray(levelset_fn(xx, yy, zz), dtype=np.float64)
        fluid = (phi_c >= 0.0) if exclude_solid else np.ones((ni, nj, nk), dtype=bool)
        rx = float(skin_cells) * float(blk.dxyz[0])
        ry = float(skin_cells) * float(blk.dxyz[1])
        rz = float(skin_cells) * float(blk.dxyz[2])

        phi_min = phi_c.copy()
        phi_max = phi_c.copy()
        offsets = [
            (rx, 0.0, 0.0),
            (-rx, 0.0, 0.0),
            (0.0, ry, 0.0),
            (0.0, -ry, 0.0),
            (0.0, 0.0, rz),
            (0.0, 0.0, -rz),
        ]
        for sx in (-rx, rx):
            for sy in (-ry, ry):
                for sz in (-rz, rz):
                    offsets.append((sx, sy, sz))
        for ox, oy, oz in offsets:
            p_off = np.asarray(levelset_fn(xx + ox, yy + oy, zz + oz), dtype=np.float64)
            np.minimum(phi_min, p_off, out=phi_min)
            np.maximum(phi_max, p_off, out=phi_max)

        crosses_zero = (phi_min <= 0.0) & (phi_max >= 0.0)
        return fluid, fluid & crosses_zero

    assert levelset_field is not None
    phi_c = blk.fields[levelset_field]
    fluid = (phi_c >= 0.0) if exclude_solid else np.ones((ni, nj, nk), dtype=bool)
    phi_min = phi_c.copy()
    phi_max = phi_c.copy()
    w = skin_cells
    padded = np.pad(phi_c, pad_width=w, mode="edge")
    for di in range(-w, w + 1):
        for dj in range(-w, w + 1):
            for dk in range(-w, w + 1):
                shifted = padded[w + di : w + di + ni, w + dj : w + dj + nj, w + dk : w + dk + nk]
                np.minimum(phi_min, shifted, out=phi_min)
                np.maximum(phi_max, shifted, out=phi_max)
    crosses_zero = (phi_min <= 0.0) & (phi_max >= 0.0)
    return fluid, fluid & crosses_zero


def classify_snapshot_zones(
    snapshot: AdamSnapshot,
    skin_cells: int = 2,
    levelset_field: str | None = "phi",
    levelset_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    exclude_solid: bool = True,
) -> SnapshotZoneMasks:
    """Classify all 3-D cells of `snapshot` into disjoint topological fluid zones.

    Priority order for the disjoint fluid partition (guaranteeing `bulk + amr_2to1_skin + ib_skin + bc_skin == fluid`):
    `ib_skin` > `bc_skin` > `amr_2to1_skin` > `bulk`. Raw per-feature masks (`raw_*`) are also retained on every
    `BlockZoneMask`.

    Parameters
    ----------
    snapshot : AdamSnapshot
        Multi-block AMR octree snapshot.
    skin_cells : int, optional
        Stencil half-width in local block cells around interfaces and boundaries (default 2).
    levelset_field : str | None, optional
        Field name of signed/algebraic level-set dataset (`phi < 0` inside solid; default `"phi"`).
    levelset_fn : Callable | None, optional
        Exact analytical level-set function `phi(X, Y, Z)` when not stored as a grid dataset.
    exclude_solid : bool, optional
        Exclude `phi < 0` interior solid cells from active fluid zones (default `True`).

    Returns
    -------
    SnapshotZoneMasks
        Per-block disjoint and raw boolean zone masks.
    """
    if skin_cells < 1:
        raise ValueError(f"skin_cells must be >= 1, got {skin_cells}")

    emin = np.asarray(snapshot.grid.emin, dtype=np.float64)
    emax = np.asarray(snapshot.grid.emax, dtype=np.float64)
    periodic = snapshot.grid.periodic
    seams_by_block = _find_coarse_fine_seams(snapshot.blocks, emin=emin, emax=emax, periodic=periodic)

    per_block: list[BlockZoneMask] = []
    w_tol = float(skin_cells) + 1.0e-9

    for b_idx, blk in enumerate(snapshot.blocks):
        ni, nj, nk = blk.shape
        xc, yc, zc = blk.cell_centers_1d()

        # 1. Outer non-periodic physical boundary skin (`bc_skin`)
        bc_x = np.zeros(ni, dtype=bool)
        bc_y = np.zeros(nj, dtype=bool)
        bc_z = np.zeros(nk, dtype=bool)
        if not periodic[0]:
            bc_x = ((xc - emin[0]) <= w_tol * blk.dxyz[0]) | ((emax[0] - xc) <= w_tol * blk.dxyz[0])
        if not periodic[1]:
            bc_y = ((yc - emin[1]) <= w_tol * blk.dxyz[1]) | ((emax[1] - yc) <= w_tol * blk.dxyz[1])
        if not periodic[2]:
            bc_z = ((zc - emin[2]) <= w_tol * blk.dxyz[2]) | ((emax[2] - zc) <= w_tol * blk.dxyz[2])
        raw_bc = bc_x[:, None, None] | bc_y[None, :, None] | bc_z[None, None, :]

        # 2. Coarse-fine 2:1 AMR level-interface skin (`amr_2to1_skin`)
        raw_seam = np.zeros((ni, nj, nk), dtype=bool)
        for seam_lo, seam_hi in seams_by_block[b_idx]:
            dx_dist = np.maximum(0.0, np.maximum(seam_lo[0] - xc, xc - seam_hi[0])) / blk.dxyz[0]
            dy_dist = np.maximum(0.0, np.maximum(seam_lo[1] - yc, yc - seam_hi[1])) / blk.dxyz[1]
            dz_dist = np.maximum(0.0, np.maximum(seam_lo[2] - zc, zc - seam_hi[2])) / blk.dxyz[2]
            in_x = dx_dist <= w_tol
            in_y = dy_dist <= w_tol
            in_z = dz_dist <= w_tol
            raw_seam |= in_x[:, None, None] & in_y[None, :, None] & in_z[None, None, :]

        # 3. Immersed-boundary skin (`ib_skin`) and fluid mask
        fluid, raw_ib = _ib_mask_for_block(
            blk=blk,
            skin_cells=skin_cells,
            levelset_field=levelset_field,
            levelset_fn=levelset_fn,
            exclude_solid=exclude_solid,
        )

        ib_skin = fluid & raw_ib
        bc_skin = fluid & (~ib_skin) & raw_bc
        amr_skin = fluid & (~ib_skin) & (~bc_skin) & raw_seam
        bulk = fluid & (~ib_skin) & (~bc_skin) & (~amr_skin)

        per_block.append(
            BlockZoneMask(
                fluid=fluid,
                bulk=bulk,
                amr_2to1_skin=amr_skin,
                ib_skin=ib_skin,
                bc_skin=bc_skin,
                raw_amr_2to1_skin=fluid & raw_seam,
                raw_ib_skin=raw_ib,
                raw_bc_skin=fluid & raw_bc,
            )
        )

    return SnapshotZoneMasks(skin_cells=skin_cells, per_block=tuple(per_block))
