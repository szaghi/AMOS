"""Exact analytical, similarity-BVP, and spectral-eigenmode solvers projected onto Fortran Clenshaw tables."""

from __future__ import annotations

from amos_vv.exact.becker_mhd import (
    BECKER_MHD_CATALOG,
    BeckerMhdPreset,
    BeckerMhdSolution,
    eval_becker_dop853_1d,
    eval_becker_mhd_exact_3d,
    render_ode_mhd_module,
    solve_becker_mhd_shock,
)
from amos_vv.exact.compressible_bl import (
    BL_PRESET_CATALOG,
    BlBvpSolution,
    BlPreset,
    eval_tilted_bl_python,
    render_ode_bl_module,
    solve_compressible_bl_bvp,
)
from amos_vv.exact.tearing_chebyshev import (
    TEARING_CATALOG,
    TearingPreset,
    TearingSolution,
    eval_tearing_exact_3d,
    mhd_frame_3d,
    solve_tearing_preset,
    solve_tearing_spectral_n,
)

__all__ = [
    "BECKER_MHD_CATALOG",
    "BL_PRESET_CATALOG",
    "TEARING_CATALOG",
    "BeckerMhdPreset",
    "BeckerMhdSolution",
    "BlBvpSolution",
    "BlPreset",
    "TearingPreset",
    "TearingSolution",
    "eval_becker_dop853_1d",
    "eval_becker_mhd_exact_3d",
    "eval_tearing_exact_3d",
    "eval_tilted_bl_python",
    "mhd_frame_3d",
    "render_ode_bl_module",
    "render_ode_mhd_module",
    "solve_becker_mhd_shock",
    "solve_compressible_bl_bvp",
    "solve_tearing_preset",
    "solve_tearing_spectral_n",
]
