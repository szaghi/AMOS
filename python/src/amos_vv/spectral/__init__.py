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

__all__ = [
    "Mhd3dBudgets",
    "Mhd3dHistory",
    "Mhd3dParams",
    "SpectralMhd3dSolver",
    "compute_budget_discrepancy",
    "init_mhd_orszag_tang_3d",
    "init_mhd_taylor_green_3d",
    "write_spectral_mhd_vault_pack",
]
