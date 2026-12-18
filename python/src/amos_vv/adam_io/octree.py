"""Canonical multi-rank ADAM octree/forest HDF5 checkpoint reader (`AdamRun`, `AdamSnapshot`, `AdamBlock`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from amos_vv.adam_io.history import read_history_dat
from amos_vv.adam_io.ini_manifest import (
    ForestManifest,
    RealmGridConfig,
    is_forest_manifest,
    parse_forest_manifest,
    parse_realm_grid_config,
)
from amos_vv.exceptions import AmosError

_H5_STEP_RE = re.compile(r"^(?P<base>.+)-(?P<step>\d{9})-proc(?P<rank>\d+)\.h5$")
_BLOCK_RANK_RE = re.compile(r"-proc(\d+)$")
_XDMF_TIME_RE = re.compile(r'<Time\s+Value="([^"]+)"')
_META_SUFFIXES = frozenset({"origin", "dxdydz", "time_iteration", "ghosts", "level"})


@dataclass(frozen=True)
class AdamBlock:
    """One 3-D Cartesian AMR leaf block loaded from an ADAM XH5F checkpoint in strict `float64`."""

    block_id: str
    rank: int
    origin: np.ndarray
    dxyz: np.ndarray
    shape: tuple[int, int, int]
    level: int
    ngc_saved: int
    fields: dict[str, np.ndarray]

    @property
    def upper(self) -> np.ndarray:
        """Return physical upper corner `origin + shape * dxyz`."""
        return self.origin + np.asarray(self.shape, dtype=np.float64) * self.dxyz

    @property
    def cell_volume(self) -> float:
        """Return scalar 3-D cell volume `dx * dy * dz`."""
        return float(self.dxyz[0] * self.dxyz[1] * self.dxyz[2])

    def cell_centers_1d(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-D cell-center coordinate arrays `(xc, yc, zc)` along `(x, y, z)`."""
        ni, nj, nk = self.shape
        xc = self.origin[0] + (np.arange(ni, dtype=np.float64) + 0.5) * self.dxyz[0]
        yc = self.origin[1] + (np.arange(nj, dtype=np.float64) + 0.5) * self.dxyz[1]
        zc = self.origin[2] + (np.arange(nk, dtype=np.float64) + 0.5) * self.dxyz[2]
        return xc, yc, zc

    def cell_centers_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 3-D `(ni, nj, nk)` coordinate arrays `(X, Y, Z)` with `x` on axis 0."""
        xc, yc, zc = self.cell_centers_1d()
        return np.meshgrid(xc, yc, zc, indexing="ij")


@dataclass(frozen=True)
class AdamSnapshot:
    """Rank-invariant 3-D AMR octree checkpoint assembled across all `-proc*.h5` files of one time step."""

    basename: str
    step: int
    time: float
    grid: RealmGridConfig
    blocks: tuple[AdamBlock, ...]
    source_files: tuple[Path, ...]

    @property
    def field_names(self) -> tuple[str, ...]:
        """Return sorted field names carried by the blocks."""
        if not self.blocks:
            return ()
        return tuple(sorted(self.blocks[0].fields))

    @property
    def max_level(self) -> int:
        """Return finest refinement level present (`0` for uniform root blocks)."""
        return max((b.level for b in self.blocks), default=0)


def _canonical_block_sort_key(blk: AdamBlock) -> tuple[int, float, float, float]:
    """Deterministic spatial key `(level, z0, y0, x0)` ensuring bitwise multi-rank partition invariance."""
    return (
        blk.level,
        round(float(blk.origin[2]), 11),
        round(float(blk.origin[1]), 11),
        round(float(blk.origin[0]), 11),
    )


class AdamRun:
    """Canonical reader for a single-realm ADAM run directory/INI or a multi-realm `[forest]` manifest.

    Parameters
    ----------
    path : Path | str
        Either a run directory containing `*.ini` and `*-proc*.h5` files, or an explicit `.ini` / `forest.ini` path.
    basename : str | None, optional
        Explicit checkpoint prefix override when multiple basenames share one directory.
    """

    def __init__(self, path: Path | str, basename: str | None = None) -> None:
        target = Path(path).resolve()
        if target.is_dir():
            run_dir = target
            inis = sorted(run_dir.glob("*.ini"))
            if not inis:
                raise AmosError(f"No .ini file found in ADAM run directory: {run_dir}")
            # Prefer forest.ini if present, otherwise the first .ini
            forest_candidates = [p for p in inis if is_forest_manifest(p)]
            ini_path = forest_candidates[0] if forest_candidates else inis[0]
        elif target.is_file():
            ini_path = target
            run_dir = target.parent
        else:
            raise AmosError(f"ADAM run path does not exist: {target}")

        self.run_dir: Path = run_dir
        self.ini_path: Path = ini_path
        self.manifest: ForestManifest | None = None
        self.realms: tuple[AdamRun, ...] = ()
        self._grid: RealmGridConfig | None = None
        self._basename_override: str | None = basename

        if is_forest_manifest(ini_path):
            self.manifest = parse_forest_manifest(ini_path)
            self.realms = tuple(AdamRun(r_ini) for r_ini in self.manifest.realm_inis)
        else:
            self._grid = parse_realm_grid_config(ini_path)

    @property
    def is_forest(self) -> bool:
        """Return `True` if this run represents a multi-realm `[forest]` manifest."""
        return self.manifest is not None

    @property
    def grid(self) -> RealmGridConfig:
        """Return single-realm `RealmGridConfig` (raises on multi-realm forest root; index `.realms[i]` instead)."""
        if self._grid is None:
            raise AmosError("Multi-realm forest run has per-realm grids; access `run.realms[idx].grid`")
        return self._grid

    def _discover_checkpoints(self) -> dict[tuple[str, int], list[Path]]:
        """Group `<base>-<step:09d>-proc*.h5` files in `run_dir`."""
        grouped: dict[tuple[str, int], list[Path]] = {}
        want_base = self._basename_override or (self._grid.output_basename if self._grid else None)
        if want_base is not None:
            want_base = Path(want_base).name
        for entry in sorted(self.run_dir.glob("*-proc*.h5")):
            match = _H5_STEP_RE.match(entry.name)
            if match is None:
                continue
            b_name = match.group("base")
            if want_base is not None and b_name != want_base:
                continue
            step = int(match.group("step"))
            grouped.setdefault((b_name, step), []).append(entry)
        return grouped

    def steps(self) -> list[int]:
        """Return sorted checkpoint step integers available for this realm."""
        if self.is_forest:
            raise AmosError("Call `steps()` on a specific realm `run.realms[idx]`")
        grouped = self._discover_checkpoints()
        return sorted({step for (_, step) in grouped})

    def load_step(self, step: int | None = None, fields: tuple[str, ...] | None = None) -> AdamSnapshot:
        """Load one multi-rank 3-D octree checkpoint step into a canonically ordered `AdamSnapshot`.

        Parameters
        ----------
        step : int | None, optional
            Step number to load; defaults to the latest available step.
        fields : tuple[str, ...] | None, optional
            Subset of field names to read; reads all cell fields when `None`.

        Returns
        -------
        AdamSnapshot
            Loaded snapshot with blocks sorted by canonical spatial coordinate `(level, z0, y0, x0)`.
        """
        grid = self.grid
        grouped = self._discover_checkpoints()
        if not grouped:
            raise AmosError(f"No ADAM HDF5 checkpoints found in {self.run_dir}")

        if step is None:
            step = max(st for (_, st) in grouped)

        matching = [(b_name, files) for (b_name, st), files in grouped.items() if st == step]
        if not matching:
            raise AmosError(f"Checkpoint step {step:09d} not found in {self.run_dir}")
        if len(matching) > 1:
            bases = [b for b, _ in matching]
            raise AmosError(f"Ambiguous basenames {bases} for step {step:09d}; pass `basename=` explicitly")

        basename, h5_files = matching[0]
        xdmf_path = self.run_dir / f"{basename}-{step:09d}.xdmf"
        sim_time = float("nan")
        if xdmf_path.is_file():
            t_match = _XDMF_TIME_RE.search(xdmf_path.read_text(encoding="utf-8"))
            if t_match is not None:
                sim_time = float(t_match.group(1))

        raw_blocks: list[tuple[str, int, np.ndarray, np.ndarray, int, dict[str, np.ndarray], int | None]] = []
        expected_shape = (grid.ni, grid.nj, grid.nk)

        for h5_path in sorted(h5_files):
            with h5py.File(h5_path, "r") as h5:
                keys = list(h5.keys())
                block_prefixes = sorted({k.rsplit("-", 1)[0] for k in keys if k.endswith("-origin")})
                for prefix in block_prefixes:
                    rank_m = _BLOCK_RANK_RE.search(prefix)
                    rank = int(rank_m.group(1)) if rank_m is not None else 0
                    # XH5F stores 3D CoRectMesh origin and dxdydz in (z, y, x) order (`album3d_extract.py` lines 35-36)
                    dxyz = np.asarray(h5[f"{prefix}-dxdydz"][()][::-1], dtype=np.float64)
                    raw_origin = np.asarray(h5[f"{prefix}-origin"][()][::-1], dtype=np.float64)
                    explicit_level: int | None = None
                    if f"{prefix}-level" in h5:
                        explicit_level = int(np.asarray(h5[f"{prefix}-level"][()]).item())
                    if np.isnan(sim_time) and "time" in h5.attrs:
                        sim_time = float(h5.attrs["time"])

                    # Collect field datasets belonging to this block prefix
                    tag = f"{prefix}-"
                    blk_fields: dict[str, np.ndarray] = {}
                    ngc_saved = 0
                    for ds_name in keys:
                        if not ds_name.startswith(tag):
                            continue
                        field_name = ds_name[len(tag) :]
                        if field_name in _META_SUFFIXES:
                            continue
                        if fields is not None and field_name not in fields:
                            continue
                        arr_raw = h5[ds_name][()]
                        if arr_raw.ndim != 3:
                            continue
                        # Transpose HDF5 (nk, nj, ni) -> Fortran/physical (ni, nj, nk)
                        arr_xyz = np.asarray(arr_raw.transpose(2, 1, 0), dtype=np.float64)
                        diff_i = arr_xyz.shape[0] - grid.ni
                        diff_j = arr_xyz.shape[1] - grid.nj
                        diff_k = arr_xyz.shape[2] - grid.nk
                        if diff_i < 0 or diff_i % 2 != 0 or diff_j != diff_i or diff_k != diff_i:
                            raise AmosError(
                                f"{h5_path}:{ds_name} shape {arr_xyz.shape} incompatible with INI "
                                f"(ni,nj,nk)={expected_shape}"
                            )
                        ngc_saved = diff_i // 2
                        if ngc_saved > 0:
                            arr_int = np.ascontiguousarray(
                                arr_xyz[ngc_saved:-ngc_saved, ngc_saved:-ngc_saved, ngc_saved:-ngc_saved]
                            )
                        else:
                            arr_int = np.ascontiguousarray(arr_xyz)
                        blk_fields[field_name] = arr_int

                    interior_origin = raw_origin + float(ngc_saved) * dxyz
                    raw_blocks.append((prefix, rank, interior_origin, dxyz, ngc_saved, blk_fields, explicit_level))

        if not raw_blocks:
            raise AmosError(f"No blocks found across {[p.name for p in h5_files]}")

        # Infer octree refinement level 0, 1, 2, ... from coarsest dx present when explicit level is absent
        dx_max = max(float(item[3][0]) for item in raw_blocks)
        built_blocks: list[AdamBlock] = []
        for prefix, rank, origin, dxyz, ngc_saved, blk_fields, explicit_level in raw_blocks:
            if explicit_level is not None:
                lvl = explicit_level
            else:
                ratio = dx_max / float(dxyz[0])
                lvl = round(float(np.log2(max(ratio, 1.0))))
            built_blocks.append(
                AdamBlock(
                    block_id=prefix,
                    rank=rank,
                    origin=origin,
                    dxyz=dxyz,
                    shape=expected_shape,
                    level=lvl,
                    ngc_saved=ngc_saved,
                    fields=blk_fields,
                )
            )

        built_blocks.sort(key=_canonical_block_sort_key)
        if np.isnan(sim_time):
            sim_time = 0.0

        return AdamSnapshot(
            basename=basename,
            step=step,
            time=sim_time,
            grid=grid,
            blocks=tuple(built_blocks),
            source_files=tuple(sorted(h5_files)),
        )

    def histories(self) -> dict[str, dict[str, np.ndarray]]:
        """Read all `*_history.dat` and `*-residuals.dat` files in `run_dir`."""
        out: dict[str, dict[str, np.ndarray]] = {}
        for pattern in ("*_history.dat", "*-residuals.dat"):
            for path in sorted(self.run_dir.glob(pattern)):
                out[path.name] = read_history_dat(path)
        return out
