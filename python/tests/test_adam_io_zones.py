"""Unit tests for `AdamRun` multi-rank HDF5/INI/manifest/history reading and 3-D zone classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io import (
    ZONE_NAMES,
    AdamRun,
    build_synthetic_2level_octree_64,
    classify_snapshot_zones,
    is_forest_manifest,
    parse_forest_manifest,
    read_history_dat,
    write_synthetic_adam_run,
)
from amos_vv.exceptions import AmosError


def test_history_dat_all_three_adam_header_styles(tmp_path: Path) -> None:
    """Verify `read_history_dat` parses `VARIABLES=`, `%VARIABLES=`, and `# col` ADAM formats."""
    res_file = tmp_path / "case-residuals.dat"
    res_file.write_text(
        'VARIABLES="it" "time" "blocks_number" "rq1" "rq2"\n1 0.01 64 1.5e-3 2.5e-4\n2 0.02 64 1.1e-3 1.9e-4\n',
        encoding="utf-8",
    )
    res = read_history_dat(res_file)
    assert list(res) == ["it", "time", "blocks_number", "rq1", "rq2"]
    assert np.allclose(res["rq1"], [1.5e-3, 1.1e-3])

    div_file = tmp_path / "case-divergence_history.dat"
    div_file.write_text(
        '%VARIABLES="it" "blocks_number" "time" "D_divergence" "B_divergence"\n10 64 0.1 0.0 1.0e-15\n',
        encoding="utf-8",
    )
    div = read_history_dat(div_file)
    assert div["B_divergence"].shape == (1,)
    assert float(div["B_divergence"][0]) == pytest.approx(1.0e-15)

    pic_file = tmp_path / "case-charge_conservation_history.dat"
    pic_file.write_text(
        "# time\n# Q_particles\n# Q_deposited\n0.0 1.0 1.0\n0.5 1.0 0.999999999999999\n",
        encoding="utf-8",
    )
    pic = read_history_dat(pic_file)
    assert list(pic) == ["time", "Q_particles", "Q_deposited"]
    assert pic["time"].size == 2

    empty_file = tmp_path / "empty_history.dat"
    empty_file.write_text("# time\n# energy\n", encoding="utf-8")
    empty = read_history_dat(empty_file)
    assert empty["time"].size == 0

    with pytest.raises(AmosError, match="History file not found"):
        read_history_dat(tmp_path / "missing.dat")


def test_forest_manifest_and_multi_realm_adam_run(tmp_path: Path) -> None:
    """Verify `[forest]` manifest detection, inter-realm face pairs, and multi-realm `AdamRun` loading."""
    blocks = build_synthetic_2level_octree_64()[:8]

    def simple_field(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _d: np.ndarray, _lvl: int
    ) -> dict[str, np.ndarray]:
        return {"rho": 1.0 + 0.1 * xx + 0.2 * yy - 0.05 * zz}

    r1_dir = tmp_path / "realm1"
    r2_dir = tmp_path / "realm2"
    write_synthetic_adam_run(r1_dir, blocks, cells_per_axis=4, field_fn=simple_field, basename="r1", step=10)
    write_synthetic_adam_run(
        r2_dir,
        blocks,
        cells_per_axis=4,
        field_fn=simple_field,
        basename="r2",
        step=10,
        with_ghost=True,
        n_ranks=2,
    )
    (r1_dir / "r1-energy_history.dat").write_text("# time\n# E\n0.1 2.5\n", encoding="utf-8")

    forest_ini = tmp_path / "forest.ini"
    forest_ini.write_text(
        "\n".join(
            [
                "[forest]",
                "realms_number = 2",
                "[realm.1]",
                "ini = realm1/r1.ini ; relative to manifest",
                "[realm.2]",
                "ini = realm2/r2.ini",
                "[forest.topology]",
                "inter_realm_faces_number = 1",
                "[forest.topology.face_1]",
                "realm_a = 1",
                "face_a = +x",
                "realm_b = 2",
                "face_b = -x",
                "coupling = refined",
                "coupling_cadence = stage_coincident",
                "",
            ]
        ),
        encoding="utf-8",
    )

    assert is_forest_manifest(forest_ini)
    manifest = parse_forest_manifest(forest_ini)
    assert manifest.realms_number == 2
    assert len(manifest.face_pairs) == 1
    assert manifest.face_pairs[0].coupling == "refined"

    forest_run = AdamRun(tmp_path)
    assert forest_run.is_forest
    with pytest.raises(AmosError, match="Multi-realm forest"):
        _ = forest_run.grid
    with pytest.raises(AmosError, match="specific realm"):
        forest_run.steps()

    assert forest_run.realms[0].steps() == [10]
    snap1 = forest_run.realms[0].load_step()
    snap2 = forest_run.realms[1].load_step(10, fields=("rho",))
    assert snap1.field_names == ("rho",)
    assert len(snap1.blocks) == len(snap2.blocks) == 8
    for b1, b2 in zip(snap1.blocks, snap2.blocks, strict=True):
        assert np.allclose(b1.origin, b2.origin, atol=1.0e-14)
        assert np.allclose(b1.fields["rho"], b2.fields["rho"], atol=1.0e-14)

    hist = forest_run.realms[0].histories()
    assert "r1-energy_history.dat" in hist


def test_zone_partition_disjointness_periodic_and_discrete_phi(tmp_path: Path) -> None:
    """Verify disjoint fluid zone partition, periodic boundary suppression, and discrete `phi` field classification."""
    blocks = build_synthetic_2level_octree_64()

    def field_with_phi(
        xx: np.ndarray,
        yy: np.ndarray,
        zz: np.ndarray,
        _d: np.ndarray,
        _lvl: int,
    ) -> dict[str, np.ndarray]:
        phi = (xx * xx + yy * yy + zz * zz) / (0.22 * 0.22) - 1.0
        return {"u": 1.0 + xx, "phi": phi}

    run_per = tmp_path / "periodic_run"
    write_synthetic_adam_run(
        run_per,
        blocks,
        cells_per_axis=6,
        field_fn=field_with_phi,
        periodic=(True, True, True),
    )
    snap = AdamRun(run_per).load_step()
    assert snap.max_level == 1

    # Classify using discrete `phi` dataset (no `levelset_fn`) on fully periodic domain
    zmasks = classify_snapshot_zones(snap, skin_cells=2, levelset_field="phi", levelset_fn=None)
    counts = zmasks.zone_counts()
    assert counts["bc_skin"] == 0
    assert counts["solid"] > 0
    assert counts["ib_skin"] > 0
    assert counts["amr_2to1_skin"] > 0
    assert counts["bulk"] > 0
    assert sum(counts[z] for z in ZONE_NAMES) == counts["all_fluid"]

    for bm in zmasks.per_block:
        # Pairwise mutual exclusivity across all 4 zones
        total_int = bm.bulk.astype(int) + bm.amr_2to1_skin.astype(int) + bm.ib_skin.astype(int) + bm.bc_skin.astype(int)
        assert np.array_equal(total_int, bm.fluid.astype(int))

    with pytest.raises(ValueError, match="skin_cells"):
        classify_snapshot_zones(snap, skin_cells=0)
    with pytest.raises(ValueError, match="Unknown zone"):
        zmasks.per_block[0].mask_for("nonexistent")
