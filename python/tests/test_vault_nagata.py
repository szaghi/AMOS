"""Tests for Step 2.3: audited Nagata et al. (2016/2018) 3-D compressible sphere DNS vault pack & V3 gate."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.cli import main as amos_cli_main
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec
from amos_vv.vault_audit import audit_vault_pack

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_nagata_sphere_vault_pack_audit_and_contents() -> None:
    """Verify `python/vault/external/nagata_sphere` passes all 6 physics and provenance checks."""
    pack_dir = REPO_ROOT / "python" / "vault" / "external" / "nagata_sphere"
    rep = audit_vault_pack(pack_dir)
    assert rep.pack_id == "nagata_sphere"
    assert rep.category == "external"
    assert rep.size_bytes < 500 * 1024
    assert rep.physics_checks_run == 6
    assert amos_cli_main(["audit-vault", "--pack", "nagata_sphere"]) == 0

    with h5py.File(pack_dir / "data.h5", "r") as h5:
        cd_adi = np.asarray(h5["adiabatic_re300/cd"][()], dtype=np.float64)
        cdp_adi = np.asarray(h5["adiabatic_re300/cdp"][()], dtype=np.float64)
        cdv_adi = np.asarray(h5["adiabatic_re300/cdv"][()], dtype=np.float64)
        assert np.allclose(cd_adi, cdp_adi + cdv_adi, atol=1.0e-15)
        assert float(h5["isothermal_tw2_re300/cd"][()][0]) > float(cd_adi[1])
        assert float(h5["isothermal_tw2_re300/lr_over_d"][()][0]) < float(h5["adiabatic_re300/lr_over_d"][()][1])


def test_nagata_supersonic_v3_gate_execution(tmp_path: Path) -> None:
    """Verify `python/gates/flume/nagata_sphere_supersonic.toml` evaluates cleanly with `delta_model = 0.015`."""
    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "flume" / "nagata_sphere_supersonic.toml")
    assert spec.tier_kind == "V3"
    assert spec.delta_model == 0.015
    assert spec.expected_assertions == 3

    blocks = build_synthetic_2level_octree_64()[:4]

    def _obs_fields(
        xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray, _dxyz: np.ndarray, _level: int
    ) -> dict[str, np.ndarray]:
        return {
            "cd_obs": np.full_like(xx, 1.39),
            "standoff_obs": np.full_like(xx, 0.205),
            "phi": np.ones_like(xx),
        }

    rdir = tmp_path / "supersonic_sphere_run"
    write_synthetic_adam_run(rdir, blocks, cells_per_axis=4, field_fn=_obs_fields, n_ranks=1)
    (rdir / "synth_forces_history.dat").write_text(
        "# time cd cl\n10.0 1.389 0.000\n15.0 1.390 0.000\n20.0 1.390 0.000\n",
        encoding="utf-8",
    )

    cert = evaluate_gate(amos_repo=REPO_ROOT, spec=spec, run_dirs=[rdir], require_sealed=False)
    assert cert.verdict == "PASS"
    assert cert.delta_model == 0.015
