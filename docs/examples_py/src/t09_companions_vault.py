"""Tutorial Chapter 9: Strict-FP64 3-D spectral MHD companion, u_ref certification, and < 500 KB vault pack audit."""

from __future__ import annotations

# run t09_companions_vault python t09_companions_vault.py
# run t09_audit_repo_vault amos audit-vault --all
# region companion_pack
import tempfile
from pathlib import Path

from amos_vv.spectral.mhd3d import (
    Mhd3dParams,
    SpectralMhd3dSolver,
    init_mhd_taylor_green_3d,
    write_spectral_mhd_vault_pack,
)
from amos_vv.vault_audit import MAX_PACK_BYTES, audit_vault_pack

params = Mhd3dParams(mu0_visc=0.06, eta_mhd=0.06, prandtl=0.71)
solver_c = SpectralMhd3dSolver(nx=16, params=params, backend="numpy", cpu_threads=1)
solver_f = SpectralMhd3dSolver(nx=24, params=params, backend="numpy", cpu_threads=1)

q0_c = init_mhd_taylor_green_3d(solver_c.x_grid, solver_c.y_grid, solver_c.z_grid, mach_0=0.4, b0=0.4)
q0_f = init_mhd_taylor_green_3d(solver_f.x_grid, solver_f.y_grid, solver_f.z_grid, mach_0=0.4, b0=0.4)

hist_c = solver_c.run(q0_c, t_end=0.20, dt=0.004, sample_stride=5)
hist_f = solver_f.run(q0_f, t_end=0.20, dt=0.004, sample_stride=5)

with tempfile.TemporaryDirectory() as tmp:
    pack_dir = Path(tmp) / "orthogonal" / "tgv_mhd_tutorial"
    u_ref, per_budget = write_spectral_mhd_vault_pack(
        pack_dir=pack_dir,
        pack_id="tgv_mhd_tutorial",
        title="Tutorial 16^3 vs 24^3 3-D Visco-Resistive MHD Taylor-Green Pack",
        params=params,
        mach_0=0.4,
        b0=0.4,
        hist_coarse=hist_c,
        hist_fine=hist_f,
        n_coarse=16,
        n_fine=24,
    )
    report = audit_vault_pack(pack_dir)

print(f"spectral div-free max|k.B_hat| < 1e-15 : {hist_f.max_k_dot_bhat < 1.0e-15}")
print(f"total & mech energy balance < 1e-10    : {hist_f.mech_energy_balance_rel_err < 1.0e-10}")
print(f"certified (16^3 vs 24^3) u_ref < 1e-4  : {u_ref < 1.0e-4} (max budget diff={max(per_budget.values()):.2e})")
print(
    f"vault audit (<500 KB, 6 physics checks): "
    f"{report.size_bytes < MAX_PACK_BYTES and report.physics_checks_run == 6} ({report.size_bytes / 1024.0:.1f} KB)"
)
# endregion companion_pack
