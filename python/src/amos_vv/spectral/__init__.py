"""Strict-FP64 Fourier pseudo-spectral and continuum kinetic companion solvers for AMOS."""

from __future__ import annotations

from amos_vv.spectral.mhd3d import (
    Mhd3dBudgets,
    Mhd3dHistory,
    Mhd3dParams,
    SpectralMhd3dSolver,
    compute_budget_discrepancy,
    init_mhd_orszag_tang_3d,
    init_mhd_taylor_green_3d,
    write_spectral_mhd_vault_pack,
)
from amos_vv.spectral.vlasov1d3v import (
    Vlasov1d3vHistory,
    Vlasov1d3vParams,
    Vlasov1d3vSolver,
    fit_damped_standing_mode,
    run_landau_benchmark,
    run_thermal_weibel_benchmark,
    run_warm_whistler_benchmark,
    write_vlasov_vault_pack,
)

__all__ = [
    "Mhd3dBudgets",
    "Mhd3dHistory",
    "Mhd3dParams",
    "SpectralMhd3dSolver",
    "Vlasov1d3vHistory",
    "Vlasov1d3vParams",
    "Vlasov1d3vSolver",
    "compute_budget_discrepancy",
    "fit_damped_standing_mode",
    "init_mhd_orszag_tang_3d",
    "init_mhd_taylor_green_3d",
    "run_landau_benchmark",
    "run_thermal_weibel_benchmark",
    "run_warm_whistler_benchmark",
    "write_spectral_mhd_vault_pack",
    "write_vlasov_vault_pack",
]
