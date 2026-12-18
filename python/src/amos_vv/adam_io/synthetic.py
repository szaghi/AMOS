"""Synthetic 2-level 64-block AMR octree generator and ADAM XH5F checkpoint writer for self-tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def build_synthetic_2level_octree_64() -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Construct a 64-block 2-level 3-D AMR octree on `[-1.5, 1.5] x [-1.5, 1.5] x [-2.0, 2.0]`.

    Starts from a `3 x 3 x 4 = 36` root grid of unit cubes (`L_0 = 1.0`, `level = 0`) and refines the 4 central column
    blocks `[-0.5, 0.5] x [-0.5, 0.5] x [-2.0, 2.0]` by `2 x 2 x 2` into `32` fine cubes (`L_1 = 0.5`, `level = 1`),
    yielding `(36 - 4) + 32 = 64` cubic leaf blocks with clean separation between:
    - an immersed sphere centered at `(0, 0, 0)` of radius `R = 0.22` (entirely inside the fine `level = 1` core),
    - the 2:1 AMR level interface at `|x| = 0.5` and `|y| = 0.5`,
    - and the outer box faces at `|x| = 1.5`, `|y| = 1.5`, `|z| = 2.0`.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray, int]]
        List of `(block_origin, block_lengths, level)` tuples of length 64.
    """
    blocks: list[tuple[np.ndarray, np.ndarray, int]] = []
    for iz in range(4):
        z0 = -2.0 + float(iz)
        for iy in range(3):
            y0 = -1.5 + float(iy)
            for ix in range(3):
                x0 = -1.5 + float(ix)
                if ix == 1 and iy == 1:
                    for cz in range(2):
                        for cy in range(2):
                            for cx in range(2):
                                f_orig = np.array([x0 + 0.5 * cx, y0 + 0.5 * cy, z0 + 0.5 * cz], dtype=np.float64)
                                f_len = np.array([0.5, 0.5, 0.5], dtype=np.float64)
                                blocks.append((f_orig, f_len, 1))
                else:
                    c_orig = np.array([x0, y0, z0], dtype=np.float64)
                    c_len = np.array([1.0, 1.0, 1.0], dtype=np.float64)
                    blocks.append((c_orig, c_len, 0))
    return blocks


def write_synthetic_adam_run(
    run_dir: Path,
    blocks_spec: list[tuple[np.ndarray, np.ndarray, int]],
    cells_per_axis: int,
    field_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], dict[str, np.ndarray]],
    n_ranks: int = 1,
    step: int = 100,
    sim_time: float = 0.25,
    basename: str = "synth",
    emin: tuple[float, float, float] = (-1.5, -1.5, -2.0),
    emax: tuple[float, float, float] = (1.5, 1.5, 2.0),
    periodic: tuple[bool, bool, bool] = (False, False, False),
    ngc: int = 2,
    with_ghost: bool = False,
    scramble_ranks: bool = True,
) -> Path:
    """Write a complete ADAM-format run directory (`*.ini`, `*.xdmf`, `*-proc*.h5`) partitioned across `n_ranks`.

    Follows `adam_realm_object.F90` (`save_q_xh5f`) verbatim:
    - `-origin` and `-dxdydz` stored in XDMF `(z, y, x)` axis order;
    - 3-D cell datasets stored in `(nk, nj, ni)` axis order (transposed on read to `(ni, nj, nk)`);
    - optional ghost cells shifted by `-ngc * dxyz` when `with_ghost=True`.

    Returns
    -------
    Path
        Path to the written `<basename>.ini` file.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    ni = nj = nk = cells_per_axis

    bc_lines: list[str] = []
    for axis, is_per in zip(("x", "y", "z"), periodic, strict=True):
        bc_type = "periodic" if is_per else "extrapolation"
        bc_lines.extend([f"[bc_{axis}_min]", f"type = {bc_type}", f"[bc_{axis}_max]", f"type = {bc_type}"])

    ini_path = run_dir / f"{basename}.ini"
    ini_path.write_text(
        "\n".join(
            [
                "[grid]",
                f"ni = {ni}",
                f"nj = {nj}",
                f"nk = {nk}",
                f"ngc = {ngc}",
                f"emin_x = {emin[0]:.16e}",
                f"emin_y = {emin[1]:.16e}",
                f"emin_z = {emin[2]:.16e}",
                f"emax_x = {emax[0]:.16e}",
                f"emax_y = {emax[1]:.16e}",
                f"emax_z = {emax[2]:.16e}",
                "[IO]",
                f"output_basename = {basename}",
                *bc_lines,
                "",
            ]
        ),
        encoding="utf-8",
    )

    xdmf_path = run_dir / f"{basename}-{step:09d}.xdmf"
    xdmf_path.write_text(
        f'<?xml version="1.0" ?>\n<Xdmf Version="3.0"><Domain><Grid Name="adam"><Time Value="{sim_time:.16e}"/>'
        f"</Grid></Domain></Xdmf>\n",
        encoding="utf-8",
    )

    # Distribute blocks across ranks (interleaved/scrambled when requested to prove rank-order independence)
    order = list(range(len(blocks_spec)))
    if scramble_ranks and n_ranks > 1:
        rng = np.random.default_rng(1729 + n_ranks)
        order = list(rng.permutation(len(blocks_spec)))

    rank_buckets: list[list[int]] = [[] for _ in range(n_ranks)]
    for pos, blk_idx in enumerate(order):
        rank_buckets[pos % n_ranks].append(blk_idx)

    ng_save = ngc if with_ghost else 0
    ntot = cells_per_axis + 2 * ng_save

    for rank, bucket in enumerate(rank_buckets):
        h5_path = run_dir / f"{basename}-{step:09d}-proc{rank:06d}.h5"
        with h5py.File(h5_path, "w") as h5:
            for local_idx, blk_idx in enumerate(bucket, start=1):
                b_orig, b_len, lvl = blocks_spec[blk_idx]
                dxyz = b_len / float(cells_per_axis)
                raw_origin = b_orig - float(ng_save) * dxyz
                bn = f"block_{local_idx:09d}-proc{rank:06d}"

                h5.create_dataset(f"{bn}-origin", data=raw_origin[::-1].astype(np.float64))
                h5.create_dataset(f"{bn}-dxdydz", data=dxyz[::-1].astype(np.float64))
                h5.create_dataset(f"{bn}-level", data=np.int32(lvl))
                h5.create_dataset(f"{bn}-time_iteration", data=np.int32(step))

                xc = raw_origin[0] + (np.arange(ntot, dtype=np.float64) + 0.5) * dxyz[0]
                yc = raw_origin[1] + (np.arange(ntot, dtype=np.float64) + 0.5) * dxyz[1]
                zc = raw_origin[2] + (np.arange(ntot, dtype=np.float64) + 0.5) * dxyz[2]
                xx, yy, zz = np.meshgrid(xc, yc, zc, indexing="ij")
                fields = field_fn(xx, yy, zz, dxyz, lvl)
                for fname, farr in fields.items():
                    # Store transposed (nk, nj, ni) matching Fortran/XH5F layout
                    h5.create_dataset(f"{bn}-{fname}", data=np.asarray(farr, dtype=np.float64).transpose(2, 1, 0))

    return ini_path
