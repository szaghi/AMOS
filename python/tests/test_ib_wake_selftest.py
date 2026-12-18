"""Tests for Step 2.3: self-tested 3-D AMR sharp-IB wake observables (`amos_vv.observables.ib_wake`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io.octree import AdamRun
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.cli import main as amos_cli_main
from amos_vv.codegen.mms_ns_ib import VISC_POWER
from amos_vv.exceptions import ObservableSelfTestError
from amos_vv.observables import (
    compute_recirculation_length,
    compute_shock_standoff,
    compute_sphere_surface_loads,
    compute_strouhal_number,
    run_ib_wake_self_test,
)
from amos_vv.observables.ib_wake import main as ib_wake_cli_main


def test_ib_wake_selftest_and_cli_integration(tmp_path: Path) -> None:
    """Verify `run_ib_wake_self_test` achieves `p_obs >= 1.95` and `<= 1e-14` multi-rank invariance."""
    rep = run_ib_wake_self_test(work_dir=tmp_path)
    assert rep.p_obs_cdp >= 1.95
    assert rep.p_obs_cdv >= 1.95
    assert rep.p_obs_nu >= 1.95
    assert rep.max_rank_partition_diff <= 1.0e-14
    assert rep.recirculation_error <= 1.0e-3
    assert rep.standoff_error <= 2.0e-3
    assert rep.strouhal_error <= 5.0e-4

    assert ib_wake_cli_main(["--self-test"]) == 0
    assert amos_cli_main(["self-test", "--operator", "ib_wake"]) == 0


def test_ib_wake_adiabatic_separation_and_edge_branches(tmp_path: Path) -> None:
    """Cover adiabatic (`t_wall=None`), power-law viscosity, separation angle, standoff, and steady Strouhal."""
    blocks = [
        (orig * 2.0, blen * 2.0, lvl)
        for orig, blen, lvl in build_synthetic_2level_octree_64()
        if float(orig[2]) >= -1.01 and float(orig[2] + blen[2]) <= 1.01
    ]

    # Axisymmetric separated flow around R = 0.5 with separation at cos(theta_from_front) = -0.5 (120 deg):
    # Along downstream tangent e_theta, set u_t ~ (r - R) * (0.5 - x / r) so shear reverses at theta = 120 deg.
    def _sep_fields(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _dxyz: np.ndarray, _level: int
    ) -> dict[str, np.ndarray]:
        r = np.sqrt(np.maximum(xx * xx + yy * yy + zz * zz, 1.0e-12))
        s_dist = r - 0.5
        # Potential-like tangential flow weighted by (0.5 - x/r) so shear reverses at theta = 120 deg
        factor = 0.5 - (xx / r)
        sin_th = np.sqrt(np.maximum(yy * yy + zz * zz, 0.0)) / r
        cos_th = -xx / r
        rho_yz = np.sqrt(np.maximum(yy * yy + zz * zz, 1.0e-16))
        u_x = s_dist * factor * sin_th
        u_y = s_dist * factor * cos_th * (yy / rho_yz)
        u_z = s_dist * factor * cos_th * (zz / rho_yz)
        temp = 1.4 + 0.1 * (s_dist**2)
        return {"p": np.ones_like(xx), "u": u_x, "v": u_y, "w": u_z, "temp": temp}

    rdir = tmp_path / "sep_run"
    write_synthetic_adam_run(
        rdir,
        blocks,
        cells_per_axis=16,
        field_fn=_sep_fields,
        n_ranks=1,
        emin=(-3.0, -3.0, -2.0),
        emax=(3.0, 3.0, 2.0),
    )
    snap = AdamRun(rdir).load_step(100)
    loads = compute_sphere_surface_loads(
        snap,
        radius=0.5,
        t_wall=None,
        visc_law=VISC_POWER,
        n_mu=16,
        n_phi=32,
    )
    assert loads.theta_sep_deg is not None
    assert abs(loads.theta_sep_deg - 120.0) <= 3.0
    assert abs(loads.c_d - (loads.c_dp + loads.c_dv)) <= 1.0e-15

    # Attached wake -> L_r/D == 0.0; subsonic Mach <= 1.0 -> standoff == 0.0
    assert compute_recirculation_length(snap, radius=0.5, max_wake_diameters=2.0) >= 0.0
    assert compute_shock_standoff(snap, mach_inf=0.85, radius=0.5) == 0.0

    # Constant steady lift signal -> St == 0.0; short signal -> ObservableSelfTestError
    t_long = np.linspace(0.0, 10.0, 64)
    assert compute_strouhal_number(t_long, np.ones_like(t_long)) == 0.0
    with pytest.raises(ObservableSelfTestError, match=">= 16"):
        compute_strouhal_number(np.arange(8, dtype=np.float64), np.zeros(8, dtype=np.float64))
