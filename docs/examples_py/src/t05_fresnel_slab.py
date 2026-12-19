"""Tutorial Chapter 5 (Python): dispersive magnetized cold-plasma Fresnel slab and discrete t0 elliptic oracle."""

from __future__ import annotations

# run t05_fresnel_slab python t05_fresnel_slab.py
# region fresnel_and_t0
import numpy as np

from amos_vv.exact.fresnel_plasma import (
    ColdPlasmaLayer,
    plasma_characteristic_frequencies,
    redheffer_slab_rt,
    solve_discrete_fresnel_slab_t0,
    solve_magnetized_faraday_slab,
)

layers = [
    ColdPlasmaLayer(thickness=0.35, omega_pe=1.20, omega_ce=0.60),
    ColdPlasmaLayer(thickness=0.50, omega_pe=1.80, omega_ce=0.60),
    ColdPlasmaLayer(thickness=0.35, omega_pe=1.20, omega_ce=0.60),
]
omegas = np.linspace(0.40, 4.00, 121, dtype=np.float64)
r_tm, t_tm = redheffer_slab_rt(omegas, layers, mode="TM", theta_inc=0.35)
unitarity_tm = float(np.max(np.abs(np.abs(r_tm) ** 2 + np.abs(t_tm) ** 2 - 1.0)))

resp_mag = solve_magnetized_faraday_slab(omegas, layers)
unitarity_mag = float(np.max(np.abs(resp_mag.power_sum - 1.0)))
freqs = plasma_characteristic_frequencies(omega_pe=1.80, omega_ce=0.60)

# Discrete D(G)_6 grounded-PEC-x / periodic-(y, z) t0 slab elliptic reference (closing szaghi/adam#105)
nx, ny, nz = 24, 12, 12
dxyz = (1.0 / nx, 1.0 / ny, 1.0 / nz)
xs = (np.arange(nx, dtype=np.float64) + 0.5) * dxyz[0]
ys = (np.arange(ny, dtype=np.float64) + 0.5) * dxyz[1]
zs = (np.arange(nz, dtype=np.float64) + 0.5) * dxyz[2]
xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
rho = np.sin(2.0 * np.pi * xg) * np.cos(2.0 * np.pi * yg)
jx = 0.25 + 0.10 * np.cos(2.0 * np.pi * yg) * np.sin(2.0 * np.pi * zg)
jy = np.sin(np.pi * xg) * np.sin(2.0 * np.pi * zg)
jz = np.sin(np.pi * xg) * np.cos(2.0 * np.pi * yg)
t0_ref = solve_discrete_fresnel_slab_t0(rho, jx, jy, jz, dxyz=dxyz, fd_order=6)

print(f"core cutoffs (omega_L, omega_R) : ({freqs['omega_l']:.4f}, {freqs['omega_r']:.4f})")
print(f"oblique TM & Faraday unitarity  : {max(unitarity_tm, unitarity_mag) < 1.0e-14}")
print(f"discrete D(G)_6 div(D)-rho,divB : {max(t0_ref.div_d_minus_rho_l2, t0_ref.div_b_l2) < 1.0e-14}")
# endregion fresnel_and_t0
