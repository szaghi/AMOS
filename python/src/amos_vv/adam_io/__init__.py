"""Canonical ADAM multi-rank octree/forest HDF5, INI, manifest, history reader, and 3-D zone classifier."""

from __future__ import annotations

from amos_vv.adam_io.history import read_history_dat
from amos_vv.adam_io.ini_manifest import (
    ForestFacePair,
    ForestManifest,
    RealmGridConfig,
    is_forest_manifest,
    parse_adam_ini,
    parse_forest_manifest,
    parse_realm_grid_config,
)
from amos_vv.adam_io.octree import AdamBlock, AdamRun, AdamSnapshot
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.adam_io.zones import ZONE_NAMES, BlockZoneMask, SnapshotZoneMasks, classify_snapshot_zones

__all__ = [
    "ZONE_NAMES",
    "AdamBlock",
    "AdamRun",
    "AdamSnapshot",
    "BlockZoneMask",
    "ForestFacePair",
    "ForestManifest",
    "RealmGridConfig",
    "SnapshotZoneMasks",
    "build_synthetic_2level_octree_64",
    "classify_snapshot_zones",
    "is_forest_manifest",
    "parse_adam_ini",
    "parse_forest_manifest",
    "parse_realm_grid_config",
    "read_history_dat",
    "write_synthetic_adam_run",
]
