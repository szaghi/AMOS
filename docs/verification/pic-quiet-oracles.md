# Quiet-Start Cold Whistler, Counter-Streaming Beam & Weibel PIC Oracles

Step `4.3` (`src/lib/amos_pic_cold.F90`, `python/src/amos_vv/exact/cold_plasma_beams.py`, and
`python/src/amos_vv/observables/pic_kinetics.py`) provides deterministic zero-thermal-noise ($T = 0$ quiet-start)
initial particle-and-field states and closed-form cold-plasma oracles for `PRISM`. Eliminating Monte-Carlo $O(N_p^{-1/2})$
shot noise isolates the true deterministic spatial and temporal truncation error $O(h^p + \Delta t^q)$ of `SELAH`
SSP-RK stages and B-spline Esirkepov/Totorica charge-conserving current deposits.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/pic-whistler-dark.png">
  <img src="/verification/pic-whistler-light.png" alt="Exact cold Whistler, two-stream, and Weibel dispersion branches and nonlinear finite-amplitude Whistler Lagrangian orbit">
</picture>

## Exact All-Time Finite-Amplitude Nonlinear Cold Whistler (`AMOS_PIC_COLD_WHISTLER`)

In an arbitrary rotated 3-D triad $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{e}}_3)$ with background field
$\mathbf{B}_{\text{bg}} = B_0\hat{\mathbf{e}}_3$ ($B_0 = m \Omega_{ce} / |q|$), polarization $\sigma = \operatorname{sign}(q)$
(`-1` for electrons, rotating in the electron cyclotron sense), and unique cubic root $\omega \in (0, \Omega_{ce})$ of

$$
\omega^3 - \Omega_{ce}\,\omega^2 - (c_{\text{em}}^2 k^2 + \omega_{pe}^2)\,\omega + c_{\text{em}}^2 k^2 \Omega_{ce} = 0
\qquad \left(c_{\text{em}}^2 = \frac{1}{\varepsilon_0\mu_0}\right),
$$

solved via 12 safeguarded Halley steps on $(0, c_{\text{em}}^2 k^2 \Omega_{ce} / (c_{\text{em}}^2 k^2 + \omega_{pe}^2))$
to $\le 10^{-15}$ (`R8P`) / $\le 10^{-31}$ (`R16P`), the circularly polarized wave of **arbitrary finite amplitude**
$B_w$:

$$
\mathbf{B}(\zeta, t) = B_w(\cos\psi\,\hat{\mathbf{e}}_1 + \sigma\sin\psi\,\hat{\mathbf{e}}_2) + B_0\hat{\mathbf{e}}_3,
\qquad
\mathbf{E}(\zeta, t) = \frac{\omega}{k} B_w(\sigma\sin\psi\,\hat{\mathbf{e}}_1 - \cos\psi\,\hat{\mathbf{e}}_2),
$$

$$
\mathbf{v}(\zeta, t) = V_w(\cos\psi\,\hat{\mathbf{e}}_1 + \sigma\sin\psi\,\hat{\mathbf{e}}_2),
\qquad
V_w = \frac{\sigma\,(q / m)\,(\omega / k)}{\omega - \Omega_{ce}}\,B_w,
\qquad \psi = k\zeta - \omega t,
$$

satisfies $(\mathbf{v}\cdot\nabla)\mathbf{v} \equiv \mathbf{0}$, $\nabla\cdot\mathbf{v} \equiv 0$ ($\delta n \equiv 0$),
and $\mathbf{v}_\perp \times \mathbf{B}_1 \equiv \mathbf{0}$ identically. It is therefore an **exact nonlinear solution**
of the 3-D Maxwell + Lorentz PDEs (`<= 1e-14` in `R8P`, `<= 1e-23` in `R16P` at $B_w = 0.85 B_0$), with closed-form
cancellation-free Lagrangian macro-particle trajectory (`amos_pic_whistler_particle`):

$$
\mathbf{x}_p(t) = \mathbf{x}_{p0} + V_w\,t\,\operatorname{sinc}\!\left(\frac{\omega t}{2}\right)
\left[\cos\!\left(k\zeta_{p0} - \frac{\omega t}{2}\right)\hat{\mathbf{e}}_1 +
\sigma\sin\!\left(k\zeta_{p0} - \frac{\omega t}{2}\right)\hat{\mathbf{e}}_2\right].
$$

## Quiet-Start Counter-Streaming Two-Stream & Weibel Eigenmodes

- **Longitudinal Two-Stream (`AMOS_PIC_COLD_TWO_STREAM`):** Two symmetric cold beams $\mathbf{v}_{0,s} = s v_d\hat{\mathbf{e}}_3$
  ($s \in \{+1, -1\}$, density $n_0 / 2$ each) unstable for $0 < k v_d < \omega_{pe}$ with rationalized growth rate
  $$
  \gamma_{\text{TS}}^2(k) = \frac{k^2 v_d^2(\omega_{pe}^2 - k^2 v_d^2)}{\frac{1}{2}\sqrt{\omega_{pe}^4 + 8\,k^2 v_d^2\omega_{pe}^2} + k^2 v_d^2 + \frac{1}{2}\omega_{pe}^2},
  $$
  initializing longitudinal $\mathbf{D}(\mathbf{x}, 0)$ and beam-separated displacements $\delta\zeta_s(\mathbf{x}_u, 0)$
  so Gauss's law $\nabla\cdot\mathbf{D} = \rho$ and $\partial_t\mathbf{D} + \mathbf{J} = \mathbf{0}$ hold to $\le 10^{-14}$.
- **Electromagnetic Weibel Filamentation (`AMOS_PIC_COLD_WEIBEL`):** Transverse counter-streaming beams
  $\mathbf{v}_{0,s} = s v_d\hat{\mathbf{e}}_1 \perp \mathbf{k} = k\hat{\mathbf{e}}_3$ unstable at all $k > 0$ with
  positive-denominator growth rate
  $$
  \gamma_{\text{W}}^2(k) = \frac{2\,\omega_{pe}^2 k^2 v_d^2}{(c_{\text{em}}^2 k^2 + \omega_{pe}^2) + \sqrt{(c_{\text{em}}^2 k^2 + \omega_{pe}^2)^2 + 4\,\omega_{pe}^2 k^2 v_d^2}},
  $$
  generating charge-neutral ($\rho \equiv 0$) magnetic filaments $B_2(\zeta, t)$ and inductive electric field $E_1(\zeta, t)$.

## Self-Tested `pic_kinetics` Observable & Sealed Gate

`amos self-test --operator pic_kinetics` verifies complex Fourier mode $(\gamma, \omega_r)$ regression to $\le 10^{-14}$,
8-slot `q_pic` macro-particle kinetic-energy conservation and MPI particle-permutation invariance to $\le 10^{-15}$, and
2nd-order 2-level AMR octree convergence ($p_{\text{obs}} \ge 1.95$) with `<= 1e-15` 1-rank vs 4-rank invariance.

- [`python/gates/prism/pic_quiet_whistler_weibel.toml`](https://github.com/szaghi/AMOS/blob/main/python/gates/prism/pic_quiet_whistler_weibel.toml) (`V1`, `prism.pic_quiet_whistler_weibel`)
