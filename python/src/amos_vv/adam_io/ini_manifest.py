"""Parsers for ADAM single-realm INI files and multi-realm `[forest]` manifests."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from typing import TYPE_CHECKING

from amos_vv.exceptions import AmosError

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class RealmGridConfig:
    """Grid, boundary-periodicity, and output configuration parsed from a single-realm ADAM `.ini`."""

    ni: int = 8
    nj: int = 8
    nk: int = 8
    ngc: int = 2
    emin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emax: tuple[float, float, float] = (1.0, 1.0, 1.0)
    periodic: tuple[bool, bool, bool] = (False, False, False)
    output_basename: str | None = None


@dataclass(frozen=True)
class ForestFacePair:
    """Inter-realm face coupling record from `[forest.topology.face_k]`."""

    realm_a: int
    face_a: str
    realm_b: int
    face_b: str
    coupling: str = "mirror"
    coupling_cadence: str = "end_of_step"


@dataclass(frozen=True)
class ForestManifest:
    """Parsed multi-realm `forest.ini` manifest matching `adam_forest_manifest.F90`."""

    manifest_path: Path
    realms_number: int
    realm_inis: tuple[Path, ...]
    face_pairs: tuple[ForestFacePair, ...]


def parse_adam_ini(ini_path: Path) -> configparser.ConfigParser:
    """Read an ADAM `.ini` file preserving case-insensitive lookups and stripping `;`/`#` inline comments.

    Parameters
    ----------
    ini_path : Path
        Path to the `.ini` file.

    Returns
    -------
    configparser.ConfigParser
        Parsed INI object.

    Raises
    ------
    AmosError
        If `ini_path` does not exist or cannot be parsed.
    """
    if not ini_path.is_file():
        raise AmosError(f"ADAM INI file does not exist: {ini_path}")
    parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), strict=False)
    try:
        parser.read(ini_path, encoding="utf-8")
    except configparser.Error as exc:
        raise AmosError(f"Failed to parse ADAM INI {ini_path}: {exc}") from exc
    return parser


def _find_section(parser: configparser.ConfigParser, target_lower: str) -> str | None:
    """Locate a section name case-insensitively."""
    for sec in parser.sections():
        if sec.lower() == target_lower:
            return sec
    return None


def is_forest_manifest(ini_path: Path) -> bool:
    """Return `True` if `ini_path` carries a `[forest]` section (`adam_forest_manifest.F90`)."""
    parser = parse_adam_ini(ini_path)
    return _find_section(parser, "forest") is not None


def parse_realm_grid_config(ini_path: Path) -> RealmGridConfig:
    """Extract `RealmGridConfig` from a single-realm ADAM `.ini` file."""
    parser = parse_adam_ini(ini_path)
    grid_sec = _find_section(parser, "grid")
    if grid_sec is None:
        raise AmosError(f"Missing [grid] section in realm INI: {ini_path}")

    g = parser[grid_sec]
    ni = int(g.get("ni", "8"))
    nj = int(g.get("nj", "8"))
    nk = int(g.get("nk", "8"))
    ngc = int(g.get("ngc", "2"))
    emin = (
        float(g.get("emin_x", "0.0")),
        float(g.get("emin_y", "0.0")),
        float(g.get("emin_z", "0.0")),
    )
    emax = (
        float(g.get("emax_x", "1.0")),
        float(g.get("emax_y", "1.0")),
        float(g.get("emax_z", "1.0")),
    )

    periodic_flags: list[bool] = []
    for axis in ("x", "y", "z"):
        sec_min = _find_section(parser, f"bc_{axis}_min")
        sec_max = _find_section(parser, f"bc_{axis}_max")
        is_per = False
        for sec_name in (sec_min, sec_max):
            if sec_name is not None:
                bc_type = parser[sec_name].get("type", "").strip().strip("'\"").lower()
                if "periodic" in bc_type:
                    is_per = True
        periodic_flags.append(is_per)

    io_sec = _find_section(parser, "io")
    out_base: str | None = None
    if io_sec is not None and "output_basename" in parser[io_sec]:
        raw_base = parser[io_sec]["output_basename"].strip().strip("'\"")
        if raw_base:
            out_base = raw_base

    return RealmGridConfig(
        ni=ni,
        nj=nj,
        nk=nk,
        ngc=ngc,
        emin=emin,
        emax=emax,
        periodic=(periodic_flags[0], periodic_flags[1], periodic_flags[2]),
        output_basename=out_base,
    )


def parse_forest_manifest(manifest_path: Path) -> ForestManifest:
    """Parse a multi-realm `forest.ini` manifest (`[forest]`, `[realm.k]`, `[forest.topology.face_k]`)."""
    parser = parse_adam_ini(manifest_path)
    forest_sec = _find_section(parser, "forest")
    if forest_sec is None:
        raise AmosError(f"File {manifest_path} is not a [forest] manifest")

    realms_number = int(parser[forest_sec]["realms_number"])
    if realms_number < 1:
        raise AmosError(f"Invalid realms_number={realms_number} in {manifest_path}")

    base_dir = manifest_path.parent
    realm_inis: list[Path] = []
    for idx in range(1, realms_number + 1):
        sec = _find_section(parser, f"realm.{idx}")
        if sec is None or "ini" not in parser[sec]:
            raise AmosError(f"Missing [realm.{idx}] ini entry in {manifest_path}")
        raw_rel = parser[sec]["ini"].strip().strip("'\"")
        cand = Path(raw_rel) if raw_rel.startswith("/") else (base_dir / raw_rel)
        realm_inis.append(cand.resolve())

    topo_sec = _find_section(parser, "forest.topology")
    n_faces = int(parser[topo_sec].get("inter_realm_faces_number", "0")) if topo_sec is not None else 0
    face_pairs: list[ForestFacePair] = []
    for f_idx in range(1, n_faces + 1):
        f_sec = _find_section(parser, f"forest.topology.face_{f_idx}")
        if f_sec is None:
            raise AmosError(f"Missing [forest.topology.face_{f_idx}] in {manifest_path}")
        f_cfg = parser[f_sec]
        face_pairs.append(
            ForestFacePair(
                realm_a=int(f_cfg["realm_a"]),
                face_a=f_cfg["face_a"].strip().strip("'\""),
                realm_b=int(f_cfg["realm_b"]),
                face_b=f_cfg["face_b"].strip().strip("'\""),
                coupling=f_cfg.get("coupling", "mirror").strip().strip("'\""),
                coupling_cadence=f_cfg.get("coupling_cadence", "end_of_step").strip().strip("'\""),
            )
        )

    return ForestManifest(
        manifest_path=manifest_path.resolve(),
        realms_number=realms_number,
        realm_inis=tuple(realm_inis),
        face_pairs=tuple(face_pairs),
    )
