"""Schema, `< 500 KB` size, SHA-256, FP64 finiteness, and physical consistency auditor for AMOS vault packs."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from amos_vv.exceptions import VaultAuditError

if TYPE_CHECKING:
    from pathlib import Path

MAX_PACK_BYTES = 500 * 1024  # Hard 500 KB ceiling per Decision D4


@dataclass(frozen=True)
class VaultAuditReport:
    """Verified audit record for one `<category>/<pack_id>` reference vault pack."""

    pack_id: str
    category: str
    pack_dir: Path
    size_bytes: int
    sha256_h5: str
    u_ref: float
    dataset_count: int
    physics_checks_run: int


def _load_datasets_fp64(h5_path: Path) -> dict[str, np.ndarray]:
    """Read all datasets in `h5_path`, enforcing strict `float64` / integer types and zero NaN/Inf values."""
    datasets: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as h5:

        def _visit(name: str, obj: Any) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            arr = obj[()]
            if np.issubdtype(arr.dtype, np.floating):
                if arr.dtype != np.float64:
                    raise VaultAuditError(
                        f"{h5_path}:{name} uses floating dtype {arr.dtype}; vault packs require strict float64"
                    )
                if not np.all(np.isfinite(arr)):
                    raise VaultAuditError(f"{h5_path}:{name} contains NaN or Inf values")
            elif not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.complexfloating)):
                raise VaultAuditError(f"{h5_path}:{name} has unsupported dtype {arr.dtype}")
            if arr.size == 0:
                raise VaultAuditError(f"{h5_path}:{name} is empty")
            datasets[name] = np.asarray(arr)

        h5.visititems(_visit)

    if not datasets:
        raise VaultAuditError(f"{h5_path}: HDF5 pack contains 0 datasets")
    return datasets


def _run_physics_check(check: dict[str, Any], datasets: dict[str, np.ndarray], label: str) -> None:
    """Execute one declarative physics consistency check over `datasets`."""
    kind = str(check.get("kind", "")).strip()
    tol = float(check.get("tolerance", 1.0e-12))

    def _req(key: str) -> np.ndarray:
        ds_name = str(check.get(key, "")).strip()
        if ds_name not in datasets:
            raise VaultAuditError(f"{label}: physics check {kind!r} references missing dataset {ds_name!r}")
        return np.asarray(datasets[ds_name], dtype=np.float64)

    if kind == "drag_decomposition":
        cd = _req("cd")
        cdp = _req("cdp")
        cdv = _req("cdv")
        err = float(np.max(np.abs(cd - (cdp + cdv))))
        if err > tol:
            raise VaultAuditError(f"{label}: drag_decomposition |Cd - (Cdp + Cdv)| = {err:.3e} > {tol:.3e}")
        return

    if kind == "ideal_gas_eos":
        p = _req("p")
        rho = _req("rho")
        temp = _req("temp")
        r_gas = float(check.get("r_gas", 1.0))
        err = float(np.max(np.abs(p - rho * r_gas * temp)))
        if err > tol:
            raise VaultAuditError(f"{label}: ideal_gas_eos |p - rho*R*T| = {err:.3e} > {tol:.3e}")
        return

    if kind == "rankine_hugoniot_stagnation":
        mach = _req("mach")
        cp_stag = _req("cp_stag")
        gamma = float(check.get("gamma", 1.4))
        for m_val, cp_val in zip(mach.ravel(), cp_stag.ravel(), strict=True):
            if m_val <= 1.0:
                continue
            # Rayleigh supersonic pitot stagnation pressure ratio p02 / p_inf
            term1 = (((gamma + 1.0) ** 2 * m_val**2) / (4.0 * gamma * m_val**2 - 2.0 * (gamma - 1.0))) ** (
                gamma / (gamma - 1.0)
            )
            term2 = (1.0 - gamma + 2.0 * gamma * m_val**2) / (gamma + 1.0)
            p02_over_pinf = term1 * term2
            cp_pitot = (p02_over_pinf - 1.0) / (0.5 * gamma * m_val**2)
            if abs(cp_val - cp_pitot) > tol:
                raise VaultAuditError(
                    f"{label}: rankine_hugoniot_stagnation M={m_val:.3f} Cp_stag={cp_val:.5f} "
                    f"violates Rayleigh pitot {cp_pitot:.5f} (tol={tol:.3e})"
                )
        return

    if kind == "energy_balance":
        t = _req("time").ravel()
        energy = _req("total_energy").ravel()
        diss = _req("dissipation_rate").ravel()
        if not (t.size == energy.size == diss.size and t.size >= 2):
            raise VaultAuditError(f"{label}: energy_balance requires >= 2 equal-length 1-D series")
        dt = np.diff(t)
        cum_diss = np.concatenate(([0.0], np.cumsum(0.5 * (diss[:-1] + diss[1:]) * dt)))
        e0 = max(abs(float(energy[0])), 1.0e-30)
        residual = float(np.max(np.abs((energy - energy[0]) + cum_diss))) / e0
        if residual > tol:
            raise VaultAuditError(f"{label}: energy_balance residual {residual:.3e} > {tol:.3e}")
        return

    if kind == "positive_definite":
        arr = _req("dataset")
        min_val = float(np.min(arr))
        floor = float(check.get("min_value", 0.0))
        if min_val < floor:
            raise VaultAuditError(f"{label}: positive_definite dataset minimum {min_val:.3e} < {floor:.3e}")
        return

    if kind == "monotonic_increasing":
        arr = _req("dataset").ravel()
        if arr.size >= 2 and not bool(np.all(np.diff(arr) > 0.0)):
            raise VaultAuditError(f"{label}: monotonic_increasing dataset is not strictly increasing")
        return

    raise VaultAuditError(f"{label}: unknown physics check kind {kind!r}")


def audit_vault_pack(pack_dir: Path) -> VaultAuditReport:
    """Audit a single vault pack directory (`manifest.toml` + `data.h5`).

    Raises
    ------
    VaultAuditError
        If schema, `< 500 KB` size limit, SHA-256 checksum, `float64` finiteness, or any physics check fails.
    """
    pdir = pack_dir.resolve()
    manifest_path = pdir / "manifest.toml"
    h5_path = pdir / "data.h5"

    if not manifest_path.is_file():
        raise VaultAuditError(f"Missing manifest.toml in vault pack: {pdir}")
    if not h5_path.is_file():
        raise VaultAuditError(f"Missing data.h5 in vault pack: {pdir}")

    try:
        doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise VaultAuditError(f"Invalid TOML in {manifest_path}: {exc}") from exc

    pack_tbl = doc.get("pack")
    if not isinstance(pack_tbl, dict):
        raise VaultAuditError(f"{manifest_path}: missing required [pack] table")

    pack_id = str(pack_tbl.get("id", "")).strip()
    category = str(pack_tbl.get("category", "")).strip()
    if not pack_id or pack_id != pdir.name:
        raise VaultAuditError(f"{manifest_path}: [pack] id={pack_id!r} must match directory name {pdir.name!r}")
    if category not in {"external", "orthogonal"}:
        raise VaultAuditError(f"{manifest_path}: [pack] category={category!r} must be 'external' or 'orthogonal'")

    if category == "external" and not str(pack_tbl.get("citation", "")).strip():
        raise VaultAuditError(f"{manifest_path}: external vault pack must record a non-empty `citation`")
    if category == "orthogonal" and not str(pack_tbl.get("generator", "")).strip():
        raise VaultAuditError(f"{manifest_path}: orthogonal vault pack must record a non-empty `generator`")

    if "u_ref" not in pack_tbl:
        raise VaultAuditError(f"{manifest_path}: missing required reference uncertainty bound `u_ref`")
    u_ref = float(pack_tbl["u_ref"])
    if u_ref < 0.0 or not np.isfinite(u_ref):
        raise VaultAuditError(f"{manifest_path}: invalid u_ref={u_ref}")

    expected_sha = str(pack_tbl.get("sha256_h5", "")).strip().lower()
    if len(expected_sha) != 64:
        raise VaultAuditError(f"{manifest_path}: [pack] sha256_h5 must be a 64-character hex digest")

    h5_bytes = h5_path.read_bytes()
    size_bytes = len(h5_bytes)
    max_kb = float(pack_tbl.get("max_size_kb", 500.0))
    byte_cap = min(MAX_PACK_BYTES, int(max_kb * 1024))
    if size_bytes > byte_cap:
        raise VaultAuditError(
            f"{h5_path}: pack size {size_bytes} bytes exceeds {byte_cap} byte ceiling (< 500 KB rule, Decision D4)"
        )

    actual_sha = hashlib.sha256(h5_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise VaultAuditError(f"{h5_path}: SHA-256 mismatch (expected {expected_sha}, got {actual_sha})")

    datasets = _load_datasets_fp64(h5_path)
    checks = doc.get("physics_checks", [])
    if not isinstance(checks, list) or not checks:
        raise VaultAuditError(f"{manifest_path}: every vault pack must declare >= 1 [[physics_checks]] entry")

    for chk in checks:
        if not isinstance(chk, dict):
            raise VaultAuditError(f"{manifest_path}: malformed [[physics_checks]] entry")
        _run_physics_check(chk, datasets, label=str(manifest_path))

    return VaultAuditReport(
        pack_id=pack_id,
        category=category,
        pack_dir=pdir,
        size_bytes=size_bytes,
        sha256_h5=actual_sha,
        u_ref=u_ref,
        dataset_count=len(datasets),
        physics_checks_run=len(checks),
    )


def audit_all_packs(vault_root: Path, pack_id: str | None = None) -> list[VaultAuditReport]:
    """Audit either a named `pack_id` or every pack under `vault_root/{external,orthogonal}/*`."""
    vroot = vault_root.resolve()
    if not vroot.is_dir():
        raise VaultAuditError(f"Vault root directory does not exist: {vroot}")

    candidates: list[Path] = []
    for cat in ("external", "orthogonal"):
        cat_dir = vroot / cat
        if not cat_dir.is_dir():
            continue
        for child in sorted(cat_dir.iterdir()):
            if child.is_dir() and (pack_id is None or child.name == pack_id):
                candidates.append(child)

    if not candidates:
        target_msg = f"pack {pack_id!r}" if pack_id is not None else "any vault packs"
        raise VaultAuditError(f"Could not find {target_msg} under {vroot}")

    return [audit_vault_pack(p) for p in candidates]
