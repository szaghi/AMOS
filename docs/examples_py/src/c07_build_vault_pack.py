"""Cookbook Recipe 8: Package reduced strict-FP64 observables into a < 500 KB HDF5 + TOML vault pack and audit it."""

from __future__ import annotations

# run c07_build_vault_pack python c07_build_vault_pack.py
# region build_vault_pack
import hashlib
import tempfile
from pathlib import Path

import h5py
import numpy as np

from amos_vv.cli import main as amos_cli_main
from amos_vv.vault_audit import MAX_PACK_BYTES, audit_vault_pack

gamma = 1.4
r_gas = 1.0
mach = np.array([0.50, 1.30, 1.75, 2.20], dtype=np.float64)
cdp = np.array([0.380, 0.910, 0.965, 0.985], dtype=np.float64)
cdv = np.array([0.245, 0.195, 0.165, 0.145], dtype=np.float64)
cd = cdp + cdv

# Exact Rayleigh supersonic Pitot stagnation pressure coefficient for M > 1
cp_stag = np.ones_like(mach)
for i, m_v in enumerate(mach):
    if m_v > 1.0:
        t1 = (((gamma + 1.0) ** 2 * m_v**2) / (4.0 * gamma * m_v**2 - 2.0 * (gamma - 1.0))) ** (gamma / (gamma - 1.0))
        t2 = (1.0 - gamma + 2.0 * gamma * m_v**2) / (gamma + 1.0)
        cp_stag[i] = (t1 * t2 - 1.0) / (0.5 * gamma * m_v**2)

rho = np.array([1.00, 1.52, 2.28, 2.95], dtype=np.float64)
temp = np.array([1.00, 1.19, 1.49, 1.86], dtype=np.float64)
p_gas = rho * r_gas * temp

with tempfile.TemporaryDirectory() as tmp:
    vault_root = Path(tmp) / "vault"
    pack_dir = vault_root / "external" / "blunt_body_demo"
    pack_dir.mkdir(parents=True, exist_ok=True)
    h5_path = pack_dir / "data.h5"

    with h5py.File(h5_path, "w") as h5:
        for name, arr in (
            ("mach", mach),
            ("cdp", cdp),
            ("cdv", cdv),
            ("cd", cd),
            ("cp_stag", cp_stag),
            ("rho", rho),
            ("temp", temp),
            ("p", p_gas),
        ):
            h5.create_dataset(name, data=np.asarray(arr, dtype=np.float64), track_times=False)

    sha256_h5 = hashlib.sha256(h5_path.read_bytes()).hexdigest()
    (pack_dir / "manifest.toml").write_text(
        "\n".join(
            [
                "[pack]",
                'id = "blunt_body_demo"',
                'category = "external"',
                'title = "Supersonic Sphere Aerodynamic & Rayleigh-Pitot Demo Pack"',
                'citation = "Nagata et al., J. Fluid Mech. 804 (2016)"',
                'doi = "10.1017/jfm.2016.534"',
                'llm_wiki = "high-speed-aerothermodynamics/blunt-body-wakes"',
                "u_ref = 1.2e-2",
                "max_size_kb = 100.0",
                f'sha256_h5 = "{sha256_h5}"',
                "",
                "[[physics_checks]]",
                'kind = "monotonic_increasing"',
                'dataset = "mach"',
                "",
                "[[physics_checks]]",
                'kind = "drag_decomposition"',
                'cd = "cd"',
                'cdp = "cdp"',
                'cdv = "cdv"',
                "tolerance = 1.0e-14",
                "",
                "[[physics_checks]]",
                'kind = "rankine_hugoniot_stagnation"',
                'mach = "mach"',
                'cp_stag = "cp_stag"',
                "gamma = 1.4",
                "tolerance = 1.0e-12",
                "",
                "[[physics_checks]]",
                'kind = "ideal_gas_eos"',
                'p = "p"',
                'rho = "rho"',
                'temp = "temp"',
                "r_gas = 1.0",
                "tolerance = 1.0e-14",
                "",
            ]
        ),
        encoding="utf-8",
    )

    rep = audit_vault_pack(pack_dir)
    rc = amos_cli_main(["audit-vault", "--vault-root", str(vault_root), "--pack", "blunt_body_demo"])

print(f"CLI exit 0 & size < 500 KB : {rc == 0 and rep.size_bytes < MAX_PACK_BYTES}")
print(f"datasets & physics checks  : {rep.dataset_count} datasets, {rep.physics_checks_run} checks passed")
# endregion build_vault_pack
