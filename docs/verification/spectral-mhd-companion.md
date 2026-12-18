# Strict-FP64 3-D Pseudo-Spectral Visco-Resistive MHD Companion & Certified Budget Packs

Step `3.3` (`python/src/amos_vv/spectral/mhd3d.py`) provides AMOS's orthogonal `V2` continuum verification engine for
3-D periodic compressible visco-resistive-conductive magnetohydrodynamics (`SpectralMhd3dSolver`), eliminating WENO/TENO
upwind numerical dissipation, finite-difference dispersion error, and GLM/EGLM divergence-cleaning truncation through:

- exact Fourier spectral differentiation with Orszag `2/3`-rule cubic dealiasing (`|n_d| <= floor(N_d / 3)`);
- exact Leray–Helmholtz Fourier solenoidal projection
  $\hat{\mathbf{B}}(\mathbf{k}) \leftarrow \hat{\mathbf{B}}(\mathbf{k}) - \frac{\mathbf{k}\cdot\hat{\mathbf{B}}(\mathbf{k})}{|\mathbf{k}|^2}\mathbf{k}$
  enforcing $\max_{\mathbf{k}} |\mathbf{k}\cdot\hat{\mathbf{B}}(\mathbf{k})| / N_{\text{pts}} \le 10^{-15}$ at every
  Runge–Kutta substage;
- classical 4th-order Runge–Kutta time integration accumulating reversible pressure-dilatation work
  $\int_0^t \langle p\,\nabla\cdot\mathbf{u}\rangle\,dt'$ and total irreversible viscous + Ohmic dissipation
  $\int_0^t (\langle\boldsymbol{\tau}:\nabla\mathbf{u}\rangle + \varepsilon_\eta)\,dt'$ across all four RK stages;
- `xp` backend dispatch across `NumPy`/`SciPy` (with L3-cache-resident multi-threaded slab fusion on CPU) and `CuPy`
  `cuFFT` on GPU, executing strictly in IEEE-754 `float64` / `complex128` with SIMD pairwise volume reductions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/mhd-tgv-budgets-dark.png">
  <img src="/verification/mhd-tgv-budgets-light.png" alt="Certified 192^3 vs 256^3 3-D pseudo-spectral visco-resistive MHD budgets and isotropic kinetic/magnetic shell spectra">
</picture>

## Exponential Spectral Verification Against Step `3.1` Sutherland MHD MMS

Verified against Step `3.1`'s exact 3-D compressible Sutherland visco-resistive-conductive solenoidal MHD manufactured
solution (`AMOS_MHD_MMS_SOLENOIDAL`, three fundamental wavelengths per box on $[0, 1)^3$), `SpectralMhd3dSolver`
collapses the $L_2$ state error across all 8 conservative fields from $1.06\times 10^{-3}$ at $N = 16^3$ (`2/3` cutoff
$c = 5$) to $3.58\times 10^{-16}$ at $N = 32^3$ ($c = 10$), achieving
$\mathrm{err}(32^3)/\mathrm{err}(16^3) = 3.36\times 10^{-13} \ll 10^{-4}$.

## Certified `< 500 KB` Orthogonal Vault Packs (`192^3` vs `256^3`)

Two `< 500 KB` SHA-256-sealed HDF5 + TOML packs under `python/vault/orthogonal/` archive all five volume-averaged
compressible MHD budgets ($E_K, E_M, \varepsilon_s, \varepsilon_d, \varepsilon_\eta$), effective mechanical energy
$E_{\text{eff}}(t) = E_K(t) + E_M(t) - \int_0^t \langle p\,\nabla\cdot\mathbf{u}\rangle\,dt'$, and 3-D isotropic shell
spectra $E_K(k), E_M(k)$ on `[0, 2*pi)^3` (`Re = Rm = 250`, `Pr = 0.71`, `Pm = 1`, $\gamma = 5/3$):

| Pack ID | Flow Configuration | $M_0$ | $B_0$ | Certified Grid Pair | $\max_{\mathbf{k}}|\mathbf{k}\cdot\hat{\mathbf{B}}|$ | Mechanical Balance Error | Certified $U_{\text{ref}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `orthogonal/mhd_tgv_resolved` | 3-D compressible MHD Taylor–Green (isothermal FLUME IC + insulating Lee/Brachet $\mathbf{B}$) | `0.5` | `0.5` | $192^3$ vs $256^3$ | $\le 10^{-17}$ | $\le 3\times 10^{-11}$ | $\le 5\times 10^{-4}$ |
| `orthogonal/mhd_ot3d_resolved` | 3-D compressible visco-resistive Orszag–Tang ($\epsilon_{\text{3D}} = 0.2$) | `1.0` | `0.5` | $192^3$ vs $256^3$ | $\le 10^{-17}$ | $\le 1\times 10^{-11}$ | $\le 5\times 10^{-4}$ |

## Sealed `V2` Gate

`python/gates/flume/mhd_tgv_spectral.toml` (`flume.mhd_tgv_spectral`) gates FLUME's high-order visco-resistive MHD
discretization against `orthogonal/mhd_tgv_resolved` across kinetic energy, magnetic energy, solenoidal enstrophy
dissipation, and total conserved energy drift.
