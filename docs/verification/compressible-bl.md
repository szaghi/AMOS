# 3-D-Tilted Supersonic Compressible Blasius & Crocco–Busemann BVPs

`amos_ode_bl` embeds 15 similarity solutions of the compressible flat-plate laminar boundary layer (`M_inf in {0.5, 2.0, 4.0}`,
Sutherland, power-law, and constant viscosity, adiabatic and isothermal $T_w = 2 T_\infty$ walls, plus $\mathrm{Pr} = 1$
Crocco–Busemann reference modes) as compile-time piecewise Chebyshev Clenshaw tables (`12` stretched panels $\times$
`28` coefficients) rotated arbitrarily in 3-D space by $(\alpha, \beta)$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/compressible-bl-dark.png">
  <img src="/verification/compressible-bl-light.png" alt="Compressible laminar boundary-layer profiles and Clenshaw Crocco-Busemann accuracy">
</picture>

## Illingworth–Stewartson BVP and Direct Physical-$\zeta$ Projection

Under the Illingworth–Stewartson transformation with Chapman–Rubesin factor
$C(g) = \frac{\rho\mu(T)}{\rho_\infty\mu(T_\infty)}$, dimensionless velocity $f'(\eta) = u_s / U_\infty$, and
temperature ratio $g(\eta) = T / T_\infty = \rho_\infty / \rho$:

$$
\bigl(C(g)\,f''\bigr)' + f\,f'' = 0,
\qquad
\left(\frac{C(g)}{\mathrm{Pr}}\,g'\right)' + f\,g' + C(g)\,(\gamma - 1)\,M_\infty^2\,(f'')^2 = 0,
$$

with $f(0) = f'(0) = 0$, $f'(\infty) = g(\infty) = 1$, and $g'(0) = 0$ (adiabatic) or $g(0) = T_w / T_\infty$
(isothermal). Defining the physical wall-normal integral $Y(\eta) = \int_0^\eta g(\tilde{\eta})\,d\tilde{\eta}$,
`amos_vv.exact.compressible_bl` solves the shooting BVP via `DOP853` (`rtol = 2.5e-14, atol = 1e-15`) and projects
$U(\zeta) = f'(\eta(\zeta))$, $G(\zeta) = g(\eta(\zeta))$, and the exact compressible normal-velocity factor
$V(\zeta) = \zeta f'(\eta) - g(\eta) f(\eta) = \sqrt{2 Re_x}\,(v_n / U_\infty)$ directly in the physical similarity
coordinate:

$$
\zeta = \frac{y_n}{L_x}\sqrt{\frac{Re_\infty}{2\,(x_s / L_x)}} \equiv Y(\eta).
$$

This eliminates runtime Newton inversion on GPU while satisfying compressible continuity
$\partial_{x_s}(\rho u_s) + \partial_{y_n}(\rho v_n) = 0$ identically and clamping cleanly to the finite displacement
thickness limit $\lim_{\zeta\to\infty} V(\zeta) = \Delta^*_{\text{disp}}$ in the freestream.

## 3-D Tilted Plate Frame $SO(3)$ Rotation

`amos_ode_bl_frame(alpha, beta, e_s, e_n, e_b)` applies $Q(\alpha, \beta) = R_y(-\beta)\,R_z(\alpha)$:

$$
\mathbf{e}_s = (\cos\alpha\cos\beta,\; \sin\alpha,\; \cos\alpha\sin\beta),
\qquad
\mathbf{e}_n = (-\sin\alpha\cos\beta,\; \cos\alpha,\; -\sin\alpha\sin\beta),
$$

tilting both streamwise and wall-normal directions across all three Cartesian axes to stress non-grid-aligned sharp-IB
cut cells in `FLUME`.

## Sealed `V2` Gate

`python/gates/flume/tilted_compressible_bl.toml` (`flume.tilted_compressible_bl`) enforces `bulk` and `ib_skin`
convergence orders plus a finest-grid temperature $L_2$ bound with reference oracle uncertainty $U_{\text{ref}} = 5\times 10^{-14}$.
