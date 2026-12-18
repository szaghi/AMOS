"""Tests for the reference vault auditor (`< 500 KB` ceiling, SHA-256, FP64 finiteness, and physics checks)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from amos_vv.cli import main as amos_cli_main
from amos_vv.exceptions import VaultAuditError
from amos_vv.vault_audit import audit_all_packs, audit_vault_pack

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_pack(
    pack_dir: Path,
    datasets: dict[str, np.ndarray],
    checks_toml: str,
    category: str = "external",
    max_size_kb: float = 500.0,
    tamper_sha: bool = False,
) -> Path:
    """Helper writing a temporary vault pack (`data.h5` + `manifest.toml`)."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    h5_path = pack_dir / "data.h5"
    with h5py.File(h5_path, "w") as h5:
        for name, arr in datasets.items():
            h5.create_dataset(name, data=arr)
    sha = "0" * 64 if tamper_sha else hashlib.sha256(h5_path.read_bytes()).hexdigest()
    prov_line = (
        'citation = "Nagata et al., J. Fluid Mech. 2016"'
        if category == "external"
        else 'generator = "amos_vv.spectral"'
    )
    (pack_dir / "manifest.toml").write_text(
        "\n".join(
            [
                "[pack]",
                f'id = "{pack_dir.name}"',
                f'category = "{category}"',
                f'title = "Test Pack {pack_dir.name}"',
                prov_line,
                "u_ref = 1.0e-4",
                f"max_size_kb = {max_size_kb}",
                f'sha256_h5 = "{sha}"',
                checks_toml,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return pack_dir


def test_committed_seed_vault_pack_passes_cli_audit() -> None:
    """Verify `amos audit-vault --all` and `--pack ns_periodic_mms_seed` pass on the repository vault."""
    reports = audit_all_packs(REPO_ROOT / "python" / "vault")
    assert len(reports) >= 1
    assert any(r.pack_id == "ns_periodic_mms_seed" for r in reports)
    assert amos_cli_main(["audit-vault", "--all"]) == 0
    assert amos_cli_main(["audit-vault", "--pack", "ns_periodic_mms_seed"]) == 0


def test_vault_drag_and_supersonic_rayleigh_pitot_checks(tmp_path: Path) -> None:
    """Verify `drag_decomposition` and `rankine_hugoniot_stagnation` pass on consistent data and fail on corruption."""
    gamma = 1.4
    mach = np.array([0.5, 1.5, 2.0], dtype=np.float64)
    cp_stag = np.zeros_like(mach)
    for idx, m_val in enumerate(mach):
        if m_val <= 1.0:
            cp_stag[idx] = 1.0
        else:
            t1 = (((gamma + 1.0) ** 2 * m_val**2) / (4.0 * gamma * m_val**2 - 2.0 * (gamma - 1.0))) ** (
                gamma / (gamma - 1.0)
            )
            t2 = (1.0 - gamma + 2.0 * gamma * m_val**2) / (gamma + 1.0)
            cp_stag[idx] = (t1 * t2 - 1.0) / (0.5 * gamma * m_val**2)

    cdp = np.array([0.8, 1.1, 1.05], dtype=np.float64)
    cdv = np.array([0.4, 0.25, 0.20], dtype=np.float64)
    cd = cdp + cdv

    checks = "\n".join(
        [
            "[[physics_checks]]",
            'kind = "drag_decomposition"',
            'cd = "cd"',
            'cdp = "cdp"',
            'cdv = "cdv"',
            "tolerance = 1.0e-14",
            "[[physics_checks]]",
            'kind = "rankine_hugoniot_stagnation"',
            'mach = "mach"',
            'cp_stag = "cp_stag"',
            "gamma = 1.4",
            "tolerance = 1.0e-12",
        ]
    )
    good_dir = _make_pack(
        tmp_path / "external" / "sphere_dns",
        {"mach": mach, "cp_stag": cp_stag, "cd": cd, "cdp": cdp, "cdv": cdv},
        checks,
    )
    rep = audit_vault_pack(good_dir)
    assert rep.physics_checks_run == 2

    # Corrupt Cd != Cdp + Cdv
    bad_drag_dir = _make_pack(
        tmp_path / "external" / "bad_drag",
        {"mach": mach, "cp_stag": cp_stag, "cd": cd + 0.05, "cdp": cdp, "cdv": cdv},
        checks,
    )
    with pytest.raises(VaultAuditError, match="drag_decomposition"):
        audit_vault_pack(bad_drag_dir)

    # Corrupt supersonic Rayleigh Pitot Cp_stag
    bad_rh_dir = _make_pack(
        tmp_path / "external" / "bad_rh",
        {"mach": mach, "cp_stag": cp_stag + 0.1, "cd": cd, "cdp": cdp, "cdv": cdv},
        checks,
    )
    with pytest.raises(VaultAuditError, match="rankine_hugoniot_stagnation"):
        audit_vault_pack(bad_rh_dir)


def test_vault_rejects_oversize_checksum_fp32_and_nan(tmp_path: Path) -> None:
    """Verify `< 500 KB` size limit, SHA-256 verification, strict `float64` dtype, and NaN rejection."""
    pos_check = '[[physics_checks]]\nkind = "positive_definite"\ndataset = "v"\nmin_value = 0.0'

    # 1. Tampered SHA-256
    p_sha = _make_pack(
        tmp_path / "external" / "bad_sha",
        {"v": np.ones(8, dtype=np.float64)},
        pos_check,
        tamper_sha=True,
    )
    with pytest.raises(VaultAuditError, match="SHA-256 mismatch"):
        audit_vault_pack(p_sha)

    # 2. Oversized pack (> max_size_kb)
    p_big = _make_pack(
        tmp_path / "external" / "too_big",
        {"v": np.linspace(1.0, 2.0, 10000, dtype=np.float64)},
        pos_check,
        max_size_kb=4.0,
    )
    with pytest.raises(VaultAuditError, match="exceeds"):
        audit_vault_pack(p_big)

    # 3. Non-FP64 (`float32`) dataset
    p_fp32 = _make_pack(tmp_path / "external" / "bad_fp32", {"v": np.ones(8, dtype=np.float32)}, pos_check)
    with pytest.raises(VaultAuditError, match="strict float64"):
        audit_vault_pack(p_fp32)

    # 4. NaN value in dataset
    p_nan = _make_pack(tmp_path / "external" / "bad_nan", {"v": np.array([1.0, np.nan], dtype=np.float64)}, pos_check)
    with pytest.raises(VaultAuditError, match="NaN or Inf"):
        audit_vault_pack(p_nan)

    assert amos_cli_main(["audit-vault", "--vault-root", str(tmp_path), "--pack", "bad_nan"]) == 1


def test_vault_eos_energy_monotonic_and_manifest_errors(tmp_path: Path) -> None:
    """Verify EOS, energy-balance, positive-definite, monotonic, and manifest-error rejections."""
    with pytest.raises(VaultAuditError, match=r"Missing manifest\.toml"):
        audit_vault_pack(tmp_path / "empty_pack")

    no_h5 = tmp_path / "no_h5"
    no_h5.mkdir()
    (no_h5 / "manifest.toml").write_text("[pack]\n", encoding="utf-8")
    with pytest.raises(VaultAuditError, match=r"Missing data\.h5"):
        audit_vault_pack(no_h5)

    # Failing EOS
    p_eos = _make_pack(
        tmp_path / "external" / "bad_eos",
        {
            "p": np.array([2.0], dtype=np.float64),
            "rho": np.array([1.0], dtype=np.float64),
            "temp": np.array([1.0], dtype=np.float64),
        },
        '[[physics_checks]]\nkind = "ideal_gas_eos"\np = "p"\nrho = "rho"\ntemp = "temp"\ntolerance = 1.0e-12',
    )
    with pytest.raises(VaultAuditError, match="ideal_gas_eos"):
        audit_vault_pack(p_eos)

    # Failing energy balance
    p_eng = _make_pack(
        tmp_path / "orthogonal" / "bad_eng",
        {
            "t": np.array([0.0, 1.0], dtype=np.float64),
            "e": np.array([1.0, 1.5], dtype=np.float64),
            "d": np.array([0.1, 0.1], dtype=np.float64),
        },
        '[[physics_checks]]\nkind = "energy_balance"\ntime = "t"\ntotal_energy = "e"\n'
        'dissipation_rate = "d"\ntolerance = 1.0e-6',
        category="orthogonal",
    )
    with pytest.raises(VaultAuditError, match="energy_balance"):
        audit_vault_pack(p_eng)

    # Failing positive_definite and monotonic_increasing and unknown check
    p_pos = _make_pack(
        tmp_path / "external" / "bad_pos",
        {"v": np.array([-0.1, 1.0], dtype=np.float64)},
        '[[physics_checks]]\nkind = "positive_definite"\ndataset = "v"\nmin_value = 0.0',
    )
    with pytest.raises(VaultAuditError, match="positive_definite"):
        audit_vault_pack(p_pos)

    p_mono = _make_pack(
        tmp_path / "external" / "bad_mono",
        {"t": np.array([0.0, 1.0, 0.5], dtype=np.float64)},
        '[[physics_checks]]\nkind = "monotonic_increasing"\ndataset = "t"',
    )
    with pytest.raises(VaultAuditError, match="monotonic_increasing"):
        audit_vault_pack(p_mono)

    p_unk = _make_pack(
        tmp_path / "external" / "bad_unk",
        {"t": np.array([0.0, 1.0], dtype=np.float64)},
        '[[physics_checks]]\nkind = "nonexistent_law"\ndataset = "t"',
    )
    with pytest.raises(VaultAuditError, match="unknown physics check"):
        audit_vault_pack(p_unk)

    with pytest.raises(VaultAuditError, match="Could not find pack"):
        audit_all_packs(tmp_path, pack_id="does_not_exist")
