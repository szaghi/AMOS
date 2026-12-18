"""Tests for Neumaier-compensated AMR norms, positive-norm denominators, and the 2-level AMR `--self-test`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io import AdamRun, classify_snapshot_zones, write_synthetic_adam_run
from amos_vv.exceptions import AmosError
from amos_vv.observables import (
    compute_zone_convergence,
    compute_zone_norms,
    neumaier_sum,
    observed_order,
    run_norms_self_test,
)
from amos_vv.observables.norms import main as norms_cli_main


def test_neumaier_sum_beats_catastrophic_cancellation() -> None:
    """Verify `neumaier_sum` recovers exact small terms masked by `+-1e16` cancellation."""
    assert neumaier_sum(np.array([], dtype=np.float64)) == 0.0
    assert neumaier_sum(np.array([1.0, 2.0, 3.0], dtype=np.float64)) == 6.0

    # 2,000 alternating 1e16 / 1.0 / -1e16 / 1.0 terms: true sum is 2000.0; naive sequential sum loses 1.0s
    pattern = np.tile(np.array([1.0e16, 1.0, -1.0e16, 1.0], dtype=np.float64), 1000)
    assert neumaier_sum(pattern) == pytest.approx(2000.0, abs=1.0e-12)


def test_zero_mean_field_positive_norm_denominator_no_explosion(tmp_path: Path) -> None:
    """Verify zero-mean antisymmetric fields normalize by positive norms without denominator collapse."""
    blocks = [(np.array([-1.0, -1.0, -1.0]), np.array([2.0, 2.0, 2.0]), 0)]

    def antisym(xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray, _d: np.ndarray, _lvl: int) -> dict[str, np.ndarray]:
        exact = np.sin(np.pi * xx)  # zero signed integral over [-1, 1]^3
        return {"u": exact + 1.0e-4 * np.cos(np.pi * xx), "u_ref": exact}

    write_synthetic_adam_run(
        tmp_path,
        blocks,
        cells_per_axis=8,
        field_fn=antisym,
        emin=(-1.0, -1.0, -1.0),
        emax=(1.0, 1.0, 1.0),
        periodic=(True, True, True),
    )
    snap = AdamRun(tmp_path).load_step()
    masks = classify_snapshot_zones(snap, skin_cells=2, levelset_field=None)
    res = compute_zone_norms(snap, masks, field_name="u", exact="u_ref")
    assert 1.0e-5 < res["bulk"].rel_l2 < 1.0e-3
    assert res["bc_skin"].cell_count == 0

    res_scaled = compute_zone_norms(snap, masks, field_name="u", exact="u_ref", ref_scale=2.0)
    assert res_scaled["bulk"].rel_l2 == pytest.approx(res["bulk"].l2 / 2.0)

    with pytest.raises(AmosError, match="strictly positive"):
        compute_zone_norms(snap, masks, field_name="u", exact="u_ref", ref_scale=0.0)


def test_observed_order_validation_and_64_block_amr_selftest(tmp_path: Path) -> None:
    """Verify `run_norms_self_test` and `norms --self-test` CLI recover `[5.00, 2.00, 2.00] +- 0.02`."""
    assert observed_order(1.0e-2, 1.0e-2 / 32.0, 0.2, 0.1) == pytest.approx(5.0, abs=1.0e-12)
    with pytest.raises(AmosError, match="Errors must be positive"):
        observed_order(0.0, 1.0e-3, 0.2, 0.1)
    with pytest.raises(AmosError, match="Invalid grid spacings"):
        observed_order(1.0e-2, 1.0e-3, 0.1, 0.1)

    report = run_norms_self_test(work_dir=tmp_path)
    assert abs(report.p_obs_bulk_l2 - 5.00) <= 0.02
    assert abs(report.p_obs_seam_l2 - 2.00) <= 0.02
    assert abs(report.p_obs_ib_l2 - 2.00) <= 0.02
    assert report.p_obs_global_l2 < 3.0
    assert report.max_rank_partition_diff <= 1.0e-15

    with pytest.raises(AmosError, match="Unknown metric"):
        compute_zone_convergence(report.coarse_norms, report.fine_norms, 0.125, 0.0625, metric="bad")

    rc = norms_cli_main(["--self-test"])
    assert rc == 0
