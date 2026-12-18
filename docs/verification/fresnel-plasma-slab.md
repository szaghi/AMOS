# Dispersive Magnetized Cold-Plasma Fresnel Slab & Discrete $t_0$ Elliptic Reference

Step `4.2` (`python/src/amos_vv/exact/fresnel_plasma.py` and `python/src/amos_vv/observables/em_spectral.py`) delivers
the exact frequency-domain, time-domain, and discrete $t_0$ elliptic verification oracles for electromagnetic wave
propagation through stratified magnetized and unmagnetized cold-plasma slabs in `PRISM` (closing both the programmatic
`prism_fresnel_probes.m` harness and the discrete `FLAIL` $t_0$ slab reference of `szaghi/adam#105`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/fresnel-slab-dark.png">
  <img src="/verification/fresnel-slab-light.png" alt="Magnetized cold-plasma slab R/L/O Redheffer spectra, unitarity, and Appleton-Hartree Faraday rotation">
</picture>

## Unconditionally Stable Redheffer Scattering-Matrix Solver

Across an $N$-layer stratified cold-plasma stack ($\omega_{pe}(x), \Omega_{ce}(x), \nu(x)$), naive $2 \times 2$ wave
transfer matrices multiply $\exp(+\kappa \Delta x)$ in evanescent stopbands ($\omega < \omega_{\text{cutoff}}$),
overflowing and destroying unitarity once $\kappa d \gtrsim 18$. `redheffer_slab_rt` instead advances Redheffer's
scattering-matrix star product using exclusively causal decaying phase factors $p_l = \exp(i k_{x,l} d_l)$ with
$|p_l| = \exp(-\operatorname{Im}(k_{x,l}) d_l) \le 1$:

$$
D_l = 1 - p_l^2 R_{l \to 0} r_{l, l+1}, \qquad
R_{0 \to l+1} = R_{0 \to l} + \frac{T_{0 \to l}\,p_l^2\,r_{l, l+1}\,T_{l \to 0}}{D_l}, \qquad
T_{0 \to l+1} = \frac{T_{0 \to l}\,p_l\,t_{l, l+1}}{D_l}.
$$

Across unmagnetized oblique `TE`/`TM`, axial-$\mathbf{B}_0$ circularly polarized Appleton–Hartree `R`/`L` modes
($\omega_{R,L} = \frac{1}{2}(\pm\Omega_{ce} + \sqrt{\Omega_{ce}^2 + 4\omega_{pe}^2})$), and transverse-$\mathbf{B}_0$
Voigt `O`/`X` modes ($\omega_{UH} = \sqrt{\omega_{pe}^2 + \Omega_{ce}^2}$), collisionless energy conservation
$|R(\omega)|^2 + |T(\omega)|^2 = 1$ holds to $\le 10^{-14}$ across arbitrarily deep evanescent and multi-hundred-layer
graded profiles. On smooth $C^5$ reflection-matched plasma tapers, the multi-reflection polarization rotation
$\Delta\psi_{\text{FP}}(\omega) = \frac{1}{2}\arg(T_L / T_R)$ agrees with the Appleton–Hartree WKB integral
$\Delta\psi_{\text{AH}}(\omega) = \frac{\omega}{2 c}\int (n_L - n_R)\,dx$ to $\le 10^{-13}$.

## Exact Discrete `D(G)_{2p}` $t_0$ Fresnel Slab Reference (`szaghi/adam#105`)

`solve_discrete_fresnel_slab_t0` solves `PRISM`/`FLAIL`'s exact discrete factorized Laplacian $-D(G)_{2p}$
($2p \in \{2, 4, 6\}$) on a uniform $N_x \times N_y \times N_z$ cell-centered grid with grounded PEC faces normal to $x$
(`DCT-II`/`DST-II`) and periodic transverse faces (`2-D FFT`), removing the singular $(m_x = 0, \mathbf{k}_\perp = \mathbf{0})$
mean of $J_x$ ($\bar{J}_x = -e n_e v_0 / 8$ for a $1/8$-domain drifting slab) and certifying
$\|D_h \cdot \mathbf{D} - \rho\|_2 \le 10^{-13}$, $\|D_h \cdot \mathbf{B}\|_2 \le 10^{-14}$, and
$\|\mathbf{B}_{\mathbf{k}_\perp \ne \mathbf{0}}\|_2 \le 10^{-15}$.

## Self-Tested `em_spectral` Probe & AMR-Slice Observable

`amos self-test --operator em_spectral` (`amos_vv.observables.em_spectral`) decomposes front and rear probe or 2-level
AMR transverse-slice histories into Riemann characteristics $F_\pm = \frac{1}{2}(E \pm s c B)$, recovering complex
$R(\omega), T(\omega)$ across a 3-layer dispersive slab to $\le 10^{-5}$ while asserting 2nd-order convergence
($p_{\text{obs}} \ge 1.95$) and `0.0` (`<= 1e-15`) 1-rank vs 4-rank invariance on the 64-block 2-level AMR octree.

## Sealed `Comparator` Gate

- [`python/gates/prism/fresnel_plasma_slab.toml`](https://github.com/szaghi/AMOS/blob/main/python/gates/prism/fresnel_plasma_slab.toml) (`V1`, `prism.fresnel_plasma_slab`)
