"""Tutorial Chapter 6 (Stage 2): Fried-Conte Z(zeta) kinetic roots and 1D3V continuum Vlasov-Maxwell companion."""

from __future__ import annotations

# run t06_vlasov_landau_weibel python t06_vlasov_landau_weibel.py
# region kinetic_and_vlasov
import os
from pathlib import Path

import h5py

from amos_vv.exact.kinetic_dispersion import (
    solve_landau_dispersion,
    solve_thermal_weibel_dispersion,
    solve_warm_whistler_dispersion,
)
from amos_vv.spectral.vlasov1d3v import run_landau_benchmark

r_landau = solve_landau_dispersion(k_wave=0.5, omega_pe=1.0, v_th_par=1.0)
r_whist = solve_warm_whistler_dispersion(k_wave=1.2, omega_pe=1.0, omega_ce=1.5, v_th_par=0.25, t_perp_over_t_par=4.0)
r_weibel = solve_thermal_weibel_dispersion(k_wave=1.25, omega_pe=1.0, v_th_par=0.10, v_th_perp=0.30)

hist, gamma_sim, omega_sim = run_landau_benchmark(nx=32, nh_z=64, k_wave=0.6, t_end=18.0)
fc_06 = solve_landau_dispersion(k_wave=0.6, omega_pe=1.0, v_th_par=1.0)

repo_root = Path(os.environ.get("AMOS_REPO_ROOT", "."))
pack_h5 = repo_root / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel" / "data.h5"
with h5py.File(pack_h5, "r") as h5:
    b_energy_peak = float(h5["thermal_weibel/magnetic_energy"][:].max())

print(f"Canosa k*lam_D=0.5 (omega_r, gamma) : ({r_landau.omega_r:.6f}, {r_landau.gamma:.6f})")
print(f"anisotropic Whistler & Weibel gamma : ({r_whist.gamma:.6f}, {r_weibel.gamma:.6f})")
print(f"1D3V Landau |gamma - gamma_FC| <5e-5: {abs(gamma_sim - fc_06.gamma) < 5.0e-5} (omega_r={omega_sim:.4f})")
print(
    f"1D3V charge<1e-15 & energy<1e-11    : {hist.max_charge_drift < 1.0e-15 and hist.max_rel_energy_drift < 1.0e-11}"
)
print(f"vault Weibel peak magnetic energy   : {b_energy_peak:.5f}")
# endregion kinetic_and_vlasov
