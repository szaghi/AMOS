---
title: "5. PRISM Coils, PEC Cavities, 3-D Mie & Dispersive Plasma Slabs"
description: Evaluate device-callable elliptic circular loops, 3-D PEC-cavity Green's coils, 3-D PEC sphere Mie scattering, and magnetized cold-plasma Fresnel transfer matrices.
---

# 5. PRISM Coils, PEC Cavities, 3-D Mie & Dispersive Plasma Slabs

Full-wave Maxwell and hybrid electromagnetic solvers (`PRISM`) evolve the 6-component state $(\mathbf{D}, \mathbf{B})$ (`AMOS_NV_MAXWELL = 6`) driven by volumetric coil currents, perfect-electric-conductor (`PEC`) walls, curved scatterers, and dispersive plasma media. AMOS pairs device-callable Fortran electromagnetics (`amos_em_exact`) with Python's stratified magnetized cold-plasma transfer-matrix and discrete elliptic references (`amos_vv.exact.fresnel_plasma`).

## Off-Axis Elliptic Circular Coils & 3-D PEC-Cavity Green's Coils (`amos_em_exact`)

Free-space Biot–Savart formulas for a circular filament loop violate $\mathbf{n}\times\mathbf{A} = \mathbf{0}$ and $\mathbf{n}\cdot\mathbf{B} = 0$ on enclosing PEC walls, contaminating cavity convergence tests whenever the boundary sits at finite distance. `amos_em_exact` supplies both:

1. **Free-space off-axis circular filament loops (`amos_ellipke`, `amos_em_circular_loop_ab`):** 14-step arithmetic-geometric mean (`AGM`) evaluation of $K(m)$ and $E(m)$ taking the complementary parameter $1 - m$ directly to prevent cancellation near the wire, with smooth small-$m$ regularization right onto the tilted symmetry axis;
2. **3-D rectangular PEC-cavity modal Green's coils (`amos_em_pec_cavity_coil_abj`, `amos_em_pec_cavity_coil_state`, `amos_em_pec_cavity_coil_cell_avg`):** exact Coulomb-gauge ($\nabla\cdot\mathbf{A} = 0$) eigenfunction expansion over $M = 26$ cavity modes for volumetric Gaussian, hollow-torus, and compactly supported $C^5$ toroidal coils inside $[c_x, c_x + L_x] \times [c_y, c_y + L_y] \times [c_z, c_z + L_z]$, satisfying $\mathbf{n}\times\mathbf{A} = \mathbf{0}$ and $\mathbf{n}\cdot\mathbf{B} = 0$ on all six walls to $\le 10^{-14}$ and cross-checked against the real-space Ewald image sum `amos_em_pec_cavity_coil_ewald_j`:

<<< @/examples/snippets/t05_prism_em_coils-ellip_and_loop.F90{fortran}

<<< @/examples/snippets/t05_prism_em_coils-pec_cavity_coil.F90{fortran}

## 3-D Vector-Spherical-Harmonic PEC Sphere Mie Scattering

To test curved electromagnetic immersed boundaries without staircase approximations, `amos_em_mie_pec_phasor` and `amos_em_mie_pec_state` evaluate the exact 3-D vector-spherical-harmonic Mie series ($N_{\text{Mie}} \ge 36$, Miller downward-recurrence $j_n$ + upward $y_n$) for a plane wave scattered by a PEC sphere of radius `params%geom_a`, using polar-regular $\pi_n(\cos\theta)$ and $\tau_n(\cos\theta)$ recurrences so $\theta = 0$ and $\theta = \pi$ have zero $1 / \sin\theta$ singularity:

<<< @/examples/snippets/t05_prism_em_coils-pec_mie_surface.F90{fortran}

<<< @/examples/output/t05_prism_em_coils.txt{text}

## Dispersive Magnetized Cold-Plasma Fresnel Slabs & Discrete $D(G)_{2p}$ $t_0$ Reference

When a broadband electromagnetic pulse hits a stratified magnetized cold-plasma slab ($\omega_{pe}(x)$, $\mathbf{B}_0$), naive $2 \times 2$ wave-transfer matrices overflow exponentially inside evanescent bands ($\omega < \omega_{\text{cut}}$ where $k_x = i\kappa$). `amos_vv.exact.fresnel_plasma` composes unconditionally bounded Redheffer scattering matrices ($|e^{ik_x\Delta x}| \le 1$) by associative binary-tree reduction across unmagnetized oblique `TE`/`TM`, axial-$\mathbf{B}_0$ Appleton–Hartree `R`/`L` Faraday-rotation, and transverse-$\mathbf{B}_0$ Voigt `O`/`X` slabs, and provides `solve_discrete_fresnel_slab_t0` for `PRISM`'s initial wide-operator $D(G)_{2p}$ ($2p \in \{2, 4, 6\}$) divergence solve on grounded-PEC-$x$ / periodic-$(y, z)$ meshes:

<<< @/examples_py/snippets/t05_fresnel_slab-fresnel_and_t0.py{python}

<<< @/examples_py/output/t05_fresnel_slab.txt{text}

<img class="light-only" src="/tutorial/t05-cavity-mie-fresnel-light.png" alt="3-D PEC-cavity hollow-torus magnetic cutline and magnetized cold-plasma slab R/L transmittance and power unitarity">
<img class="dark-only" src="/tutorial/t05-cavity-mie-fresnel-dark.png" alt="3-D PEC-cavity hollow-torus magnetic cutline and magnetized cold-plasma slab R/L transmittance and power unitarity">

::: tip Key Takeaway
Use `amos_em_pec_cavity_coil_*` whenever your coil domain is enclosed by PEC walls, `amos_em_mie_pec_*` for curved PEC immersed boundaries, and `fresnel_plasma` + `amos_vv.observables.em_spectral` to verify dispersive reflection, transmission, and Faraday rotation across cutoffs.
:::

<details><summary>The complete Fortran program (<code>docs/examples/src/t05_prism_em_coils.F90</code>)</summary>

<<< @/examples/snippets/t05_prism_em_coils.F90{fortran}

</details>

Next: [6. Two-Stage Vlasov–Maxwell PIC Verification: Quiet Cold to Hot Kinetic](/tutorial/06-pic-quiet-and-vlasov).
