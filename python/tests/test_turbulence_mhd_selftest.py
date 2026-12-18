"""Tests for Step 3.4 AMR compressible MHD turbulence observables and audited Chapelier/Lusher TGV vault pack."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from amos_vv.adam_io.octree import AdamRun
from amos_vv.adam_io.synthetic import write_synthetic_adam_run
from amos_vv.cli import main as cli_main
from amos_vv.codegen.mms_ns_periodic import VISC_CONSTANT, VISC_POWER
from amos_vv.harness.schema import load_gate_spec
from amos_vv.observables import (
    MhdTurbulenceTransport,
    compute_mhd_turbulence_observables,
    run_turbulence_mhd_self_test,
)
from amos_vv.observables.turbulence_mhd import _build_uniform_octree_8
from amos_vv.vault_audit.auditor import MAX_PACK_BYTES, audit_vault_pack

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_turbulence_mhd_amr_self_test_orders_and_rank_invariance() -> None:
    """Verify `p_obs >= 3.95` (uniform 4th-order), `p_obs >= 1.95` (2:1 AMR), and `<= 1e-15` rank invariance."""
    rep = run_turbulence_mhd_self_test()
    for key, p_uni in rep.p_obs_uniform.items():
        assert p_uni >= 3.95, f"Uniform 4th-order {key} p_obs={p_uni:.4f} < 3.95"
    for key, p_amr in rep.p_obs_amr_2level.items():
        assert p_amr >= 1.95, f"2-level AMR {key} p_obs={p_amr:.4f} < 1.95"
    assert rep.max_rank_partition_diff <= 1.0e-15
    assert rep.parseval_mag_rel_err <= 1.0e-14

    rc = cli_main(["--amos-repo", str(REPO_ROOT), "self-test", "--operator", "turbulence_mhd"])
    assert rc == 0


def test_turbulence_mhd_hydro_limit_and_transport_branches(tmp_path: Path) -> None:
    """Verify hydrodynamic (`B = 0` omitted) and constant/power-law viscosity branches on periodic octrees."""
    specs = _build_uniform_octree_8()

    def _hydro_field(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        _dxyz: np.ndarray,
        _lvl: int,
    ) -> dict[str, np.ndarray]:
        xi = 2.0 * np.pi * x
        ey = 2.0 * np.pi * y
        ze = 2.0 * np.pi * z
        rho = np.ones_like(x, dtype=np.float64)
        temp = 1.0 + 0.1 * np.cos(xi)
        u = np.sin(xi) * np.cos(ey) * np.cos(ze)
        v = -np.cos(xi) * np.sin(ey) * np.cos(ze)
        w = np.zeros_like(x, dtype=np.float64)
        return {"rho": rho, "T": temp, "u": u, "v": v, "w": w}

    rdir = tmp_path / "hydro_uni"
    write_synthetic_adam_run(
        rdir,
        specs,
        cells_per_axis=12,
        field_fn=_hydro_field,
        n_ranks=2,
        emin=(-0.5, -0.5, -0.5),
        emax=(0.5, 0.5, 0.5),
        periodic=(True, True, True),
    )
    snap = AdamRun(rdir).load_step(100)

    for law in (VISC_CONSTANT, VISC_POWER):
        obs = compute_mhd_turbulence_observables(
            snap,
            transport=MhdTurbulenceTransport(mu0_visc=2.0e-3, visc_law=law),
            compute_spectra=(law == VISC_CONSTANT),
        )
        assert abs(obs.e_kin - 0.125) <= 1.0e-14
        assert obs.e_mag == 0.0
        assert obs.eps_eta == 0.0
        if law == VISC_CONSTANT:
            assert abs(obs.eps_visc_work - (obs.eps_s + obs.eps_d)) <= 1.0e-15
            assert obs.k_shells.size >= 4
            assert float(np.max(np.abs(obs.spectrum_mag))) == 0.0
        else:
            assert obs.k_shells.size == 0


def test_chapelier_tgv_vault_pack_and_v3_gate() -> None:
    """Audit `external/chapelier_tgv` (`< 500 KB`, exact `t=0` invariants, unresolved-shocklet `u_ref`) and V3 gate."""
    pack_dir = REPO_ROOT / "python" / "vault" / "external" / "chapelier_tgv"
    rep = audit_vault_pack(pack_dir)
    assert rep.category == "external"
    assert rep.size_bytes < MAX_PACK_BYTES
    assert rep.physics_checks_run >= 6

    with h5py.File(pack_dir / "data.h5", "r") as h5:
        ek_05 = np.asarray(h5["m0p5_re500/e_kin"][()], dtype=np.float64)
        es_05 = np.asarray(h5["m0p5_re500/eps_s"][()], dtype=np.float64)
        ed_05 = np.asarray(h5["m0p5_re500/eps_d"][()], dtype=np.float64)
        assert abs(float(ek_05[0]) - 0.125) <= 1.0e-14
        assert abs(float(es_05[0]) - 3.0 / (4.0 * 500.0)) <= 1.0e-14
        assert float(ed_05[0]) == 0.0

        ek_125 = np.asarray(h5["m1p25_re1600/e_kin"][()], dtype=np.float64)
        es_125 = np.asarray(h5["m1p25_re1600/eps_s"][()], dtype=np.float64)
        ed_125 = np.asarray(h5["m1p25_re1600/eps_d"][()], dtype=np.float64)
        u_shocklet = np.asarray(h5["m1p25_re1600/u_ref_eps_d_shocklet_t"][()], dtype=np.float64)
        u_es = np.asarray(h5["m1p25_re1600/u_ref_eps_s_t"][()], dtype=np.float64)
        assert abs(float(ek_125[0]) - 0.125) <= 1.0e-14
        assert abs(float(es_125[0]) - 3.0 / (4.0 * 1600.0)) <= 1.0e-14
        assert float(ed_125[0]) == 0.0
        # Verify unresolved shocklet peak jump between 1024^3 and 2048^3 exceeds solenoidal jump by > 10x
        assert float(np.max(u_shocklet)) > 10.0 * float(np.max(u_es))

    rc = cli_main(["--amos-repo", str(REPO_ROOT), "audit-vault", "--pack", "chapelier_tgv"])
    assert rc == 0

    spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "flume" / "chapelier_tgv_m1p25.toml")
    assert spec.gate_id == "flume.chapelier_tgv_m1p25"
    assert spec.tier_kind == "V3"
    assert spec.delta_model is not None and spec.delta_model > 0.0
    assert spec.expected_assertions == len(spec.assertions) == 4
