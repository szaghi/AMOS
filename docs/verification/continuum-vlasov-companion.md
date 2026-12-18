# Fried–Conte Kinetic Dispersion & 1D3V Continuum Vlasov–Maxwell Companion

Step `4.4` (`python/src/amos_vv/exact/kinetic_dispersion.py`, `python/src/amos_vv/spectral/vlasov1d3v.py`, and
`python/vault/orthogonal/vlasov_landau_weibel/`) establishes the finite-temperature kinetic verification truth for
`PRISM`: exact non-relativistic hot-Maxwellian dispersion roots via the Fried–Conte plasma dispersion function
$Z(\zeta) = i\sqrt{\pi}\,\operatorname{wofz}(\zeta)$ (`<= 1e-14`) paired with a noiseless strict-FP64 `NumPy`/`CuPy`
1D3V asymmetrically weighted Fourier–Hermite continuum Eulerian Vlasov–Maxwell solver, enabling certified
$O(N_p^{-1/2})$ macro-particle Monte-Carlo convergence gates through nonlinear saturation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/vlasov-weibel-dark.png">
  <img src="/verification/vlasov-weibel-light.png" alt="1D3V Fourier-Hermite Landau, warm Whistler, and bi-Maxwellian thermal Weibel nonlinear saturation vs exact Fried-Conte Z(zeta) theory">
</picture>

## Exact Fried–Conte $Z(\zeta)$ Dispersion Solver (`kinetic_dispersion.py`)

Using `scipy.special.wofz` analytic continuation across both upper and lower complex $\omega = \omega_r + i\gamma$
half-planes with analytical derivatives $Z'(\zeta) = -2[1 + \zeta Z(\zeta)]$ and
$Z''(\zeta) = -2[Z(\zeta) + \zeta Z'(\zeta)]$, damped complex Newton continuation solves to $|D(\omega, k)| \le 10^{-14}$:

1. **Electrostatic Hot-Maxwellian Landau Damping** ($\zeta = \omega / (\sqrt{2}\,k v_{th,\parallel})$):
   $$
   1 + \frac{\omega_{pe}^2}{k^2 v_{th,\parallel}^2}\big[1 + \zeta\,Z(\zeta)\big] = 0
   \qquad (k\lambda_D = 0.5 \implies \omega_r = 1.4156618886\,\omega_{pe},\; \gamma = -0.1533594669\,\omega_{pe}).
   $$
2. **Warm Magnetized Parallel Whistler (`R`-Mode)** ($\zeta_0 = \omega / (\sqrt{2}\,k v_{th,\parallel})$,
   $\zeta_{-1} = (\omega - \Omega_{ce}) / (\sqrt{2}\,k v_{th,\parallel})$, $A = T_\perp / T_\parallel$):
   $$
   \omega^2 - c_{\text{em}}^2 k^2 + \omega_{pe}^2\Big[\zeta_0\,Z(\zeta_{-1}) + (A - 1)\big(1 + \zeta_{-1}\,Z(\zeta_{-1})\big)\Big] = 0.
   $$
3. **Bi-Maxwellian ($T_\perp > T_\parallel$) Thermal Electromagnetic Weibel Instability**:
   $$
   \omega^2 - c_{\text{em}}^2 k^2 - \omega_{pe}^2\left[1 - \frac{T_\perp}{T_\parallel}\big(1 + \zeta\,Z(\zeta)\big)\right] = 0,
   \qquad 0 < k < k_{\max} = \frac{\omega_{pe}}{c_{\text{em}}}\sqrt{\frac{T_\perp}{T_\parallel} - 1}.
   $$

## Conserving 1D3V Asymmetrically Weighted Fourier–Hermite Companion (`vlasov1d3v.py`)

Expanding $f(z, \mathbf{v}, t) = \frac{n_0}{\alpha_x\alpha_y\alpha_z}\sum_{m_x, m_y, m_z} C_{m_x, m_y, m_z}(z, t)
\psi_{m_x}(u_x)\psi_{m_y}(u_y)\psi_{m_z}(u_z)$ ($\alpha_s = \sqrt{2}\,v_{th,s}$) with `2/3`-dealiased Fourier modes in
$z$ confines mobile charge exclusively to $(k_z = 0, m = (0,0,0))$, current $\mathbf{J}$ to $|m| = 1$, and kinetic
energy $K(t)$ exclusively to $(0,0,0)$ and $\{2\mathbf{e}_x, 2\mathbf{e}_y, 2\mathbf{e}_z\}$. Degree-6 high-$m_z$
hypercollisional filamentation damping vanishing on $m_z \in \{0, 1, 2\}$ therefore preserves:

- **Total charge** to $\le 10^{-15}$;
- **Total electromagnetic + kinetic energy** $U_E(t) + U_B(t) + K(t)$ to $\le 10^{-11}$ across nonlinear trapping and
  temperature isotropization;
- **Linear Fried–Conte damping/growth rates** $|\gamma_{\text{sim}} - \gamma_{\text{FC}}| \le 5\times 10^{-5}$ over
  4 full e-foldings;
- **Spectral resolution uncertainty** $U_{\text{ref}} \le 10^{-4}$ between $(N_x, N_H) = (64, 48)$ and $(128, 72)$ in
  the `< 500 KB` audited pack `python/vault/orthogonal/vlasov_landau_weibel/`.

## Sealed `Comparator` Gate

- [`python/gates/prism/pic_thermal_vlasov_convergence.toml`](https://github.com/szaghi/AMOS/blob/main/python/gates/prism/pic_thermal_vlasov_convergence.toml) (`V2`, `prism.pic_thermal_vlasov_convergence`)
