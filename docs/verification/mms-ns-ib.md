# Curved 3-D Level-Set Navier–Stokes MMS

`amos_levelsets` and `amos_mms_ns_ib` provide a globally smooth, thermodynamically positive 3-D compressible
viscous-conductive manufactured solution around an immersed sphere or triaxial ellipsoid whose zero level set
$\phi(\mathbf{x}) = 0$ satisfies **exact no-slip** ($\mathbf{u}|_{\phi=0} = \mathbf{0}$) and either **isothermal**
($T|_{\phi=0} = T_w$) or **adiabatic** ($\nabla T \cdot \mathbf{n}|_{\phi=0} = 0$) wall conditions without singular
piecewise clipping.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="/verification/mms-ns-sphere-dark.png">
  <img src="/verification/mms-ns-sphere-light.png" alt="Curved 3-D level-set Navier-Stokes MMS wall profiles and exact sphere load convergence">
</picture>

## Algebraic Level-Set and Lorentzian Ansatz

Given center $(c_x, c_y, c_z)$ and semi-axes $(a, b, c)$, define normalized body coordinates
$\tilde{\mathbf{x}} = \left(\frac{x - c_x}{a}, \frac{y - c_y}{b}, \frac{z - c_z}{c}\right)$, radial invariant
$\tilde{r}^2 = \tilde{x}^2 + \tilde{y}^2 + \tilde{z}^2$, algebraic level set $\phi(\mathbf{x}) = \tilde{r}^2 - 1$, and
Lorentzian envelope $E(\tilde{r}^2) = (1 + \frac{1}{2}\tilde{r}^2)^{-1} \in (0, 1]$:

$$
\mathbf{u}(\mathbf{x}, t) = \phi(\mathbf{x})\,\boldsymbol{\Psi}(\mathbf{x}, t),
\qquad
T_{\text{iso}}(\mathbf{x}, t) = T_w + A\,\phi\,E^2\,\Theta,
\qquad
T_{\text{adi}}(\mathbf{x}, t) = T_w + A\,\phi^2\,E^3\,\Theta.
$$

Because $E(\tilde{r}^2 = 1) = \frac{2}{3}$ is constant over the entire level set $\phi = 0$:

1. $\mathbf{u}|_{\phi=0} = \mathbf{0}$ identically (`<= 1e-15` across 1,000 Fibonacci-spiral points on spheres and
   triaxial ellipsoids);
2. $\nabla T_{\text{adi}}|_{\phi=0} = \left[2\phi\nabla\phi\,A E^3\Theta + \phi^2\nabla(A E^3\Theta)\right]_{\phi=0} = \mathbf{0}$,
   so $\nabla T_{\text{adi}}\cdot\mathbf{n}|_{\phi=0} = 0$ identically;
3. On a sphere ($a = b = c = R$, frontal area $A_{\text{ref}} = \pi R^2$, reference dynamic pressure $q_0 = \frac{1}{2}$),
   the surface integrals of pressure traction, full compressible viscous traction (including Sutherland/power-law
   $\mu(T_w)$ and bulk viscosity $\zeta$), and Fourier heat flux admit exact rational closed forms:

$$
C_{d,p}(t) = \frac{16}{15}\,R_{\text{gas}}\,T_w\,A\,g(t),
\qquad
C_{d,v}(t) = \frac{64\,g(t)\,\bigl(10\,\mu(T_w) + 3\,\zeta\bigr)}{81\,R},
\qquad
\mathrm{Nu}_{\text{iso}}(t) = \frac{16}{9\,T_w}\,A\,g(t),
$$

with $g(t) = 1 + \frac{1}{5}\sin(2\pi t)$ and $\mathrm{Nu}_{\text{adi}}(t) \equiv 0$.

## Public Fortran Truth API

Re-exported from `use amos`:

- `amos_levelset_ellipsoid`, `amos_levelset_sphere`, `amos_levelset_from_params` — `pure`, `!$acc routine seq`,
  `!$omp declare target` evaluators returning $\phi$, $\nabla\phi$, outward unit normal $\mathbf{n}$, and $|\nabla\phi|$.
- `amos_mms_ns_ib_primitive`, `amos_mms_ns_ib_primitive_grads`, `amos_mms_ns_ib_state`, `amos_mms_ns_ib_source`,
  `amos_mms_ns_ib_cell_avg` — exact conservative state, SymPy-CSE PDE source $\partial_t\mathbf{Q} + \nabla\cdot(\mathbf{F}_{\text{inv}} + \mathbf{F}_{\text{visc}})$,
  and 64-node 4-point Gauss–Legendre 3-D cell averages.
- `amos_mms_ns_ib_surface_traction`, `amos_mms_ns_ib_exact_sphere_loads` — local wall pressure/traction/heat-flux and
  closed-form integrated $(C_{d,p}, C_{d,v}, \mathrm{Nu})$ for self-testing sharp-IB force extractors (`Step 2.3`).

## Sealed `V1` Gate

`python/gates/flume/mms_ns_sphere.toml` (`flume.mms_ns_sphere`) freezes zone-split `V1` observed convergence orders across
`bulk`, `amr_2to1_skin`, and `ib_skin` with solid interior cells ($\phi < 0$) masked out topologically.
