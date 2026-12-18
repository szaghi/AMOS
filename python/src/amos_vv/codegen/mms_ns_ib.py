"""3-D curved level-set Navier-Stokes MMS (`phi` isothermal & `phi^2` adiabatic no-slip spheres/ellipsoids)."""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp
import sympy as sp

from amos_vv.codegen.fortran_emitter import (
    audit_fortran_source,
    cse_fortran_block,
    format_declaration_list,
)

VISC_CONSTANT = 0
VISC_SUTHERLAND = 1
VISC_POWER = 2
WALL_ISOTHERMAL = 0
WALL_ADIABATIC = 1


@dataclass(frozen=True)
class NsIbParams:
    """Parameters matching Fortran `amos_params_t` for 3-D curved level-set Navier-Stokes MMS."""

    gamma: float = 1.4
    r_gas: float = 1.0
    mu0_visc: float = 1.0e-2
    zeta_bulk: float = 0.0
    prandtl: float = 0.71
    t_ref: float = 1.0
    s_suth: float = 0.3686
    visc_exp: float = 0.75
    visc_law: int = VISC_CONSTANT
    t_wall: float = 1.0
    wall_bc: int = WALL_ISOTHERMAL
    geom_a: float = 0.5
    geom_b: float = 0.5
    geom_c: float = 0.5
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    amp: float = 0.1


def build_symbolic_ns_ib(wall_bc: int) -> tuple[list[tuple[str, sp.Expr]], list[tuple[str, sp.Expr]]]:
    """Construct exact SymPy primitive and PDE source expressions for curved level-set NS MMS.

    Uses Lorentzian-bounded coordinates around `phi(x) = ((x-cx)/a)^2 + ((y-cy)/b)^2 + ((z-cz)/c)^2 - 1`:
    - `u = phi * Psi` -> exact no-slip `u == 0` on `phi = 0`;
    - `T = t_wall + phi * Theta` (`WALL_ISOTHERMAL`) -> exact `T == t_wall` on `phi = 0`;
    - `T = t_wall + phi^2 * Theta` (`WALL_ADIABATIC`) -> exact `T == t_wall` AND `grad(T) . n == 0` on `phi = 0`.
    """
    x, y, z, t = sp.symbols("x y z t", real=True)
    cx, cy, cz = sp.symbols("cx cy cz", real=True)
    a, b, c = sp.symbols("geom_a geom_b geom_c", positive=True)
    gamma, r_gas, zeta_bulk, prandtl = sp.symbols("gamma r_gas zeta_bulk prandtl", positive=True)
    t_wall, amp = sp.symbols("t_wall amp", real=True)
    mu_val, dmu_dt = sp.symbols("mu_val dmu_dt", real=True)

    tx = (x - cx) / a
    ty = (y - cy) / b
    tz = (z - cz) / c
    r2 = tx**2 + ty**2 + tz**2
    phi = r2 - sp.Integer(1)
    env = sp.Integer(1) / (sp.Integer(1) + sp.Rational(1, 2) * r2)
    gt = sp.Integer(1) + sp.Rational(1, 5) * sp.sin(2 * sp.pi * t)

    rho = sp.Integer(1) + amp * gt * env * (sp.Rational(-3, 5) * tx + sp.Rational(1, 4) * ty - sp.Rational(1, 5) * tz)
    psi_x = (env**2) * gt * (sp.Integer(1) + sp.Rational(1, 4) * ty - sp.Rational(1, 5) * tz)
    psi_y = amp * (env**2) * gt * (sp.Rational(1, 2) * tx + sp.Rational(1, 3) * tz)
    psi_z = amp * (env**2) * gt * (sp.Rational(-1, 3) * tx + sp.Rational(1, 4) * ty)

    u = phi * psi_x
    v = phi * psi_y
    w = phi * psi_z

    theta_core = gt * (sp.Integer(1) + sp.Rational(3, 10) * tx - sp.Rational(1, 5) * ty)
    if wall_bc == WALL_ISOTHERMAL:
        temp = t_wall + amp * phi * (env**2) * theta_core
    else:
        temp = t_wall + amp * (phi**2) * (env**3) * theta_core

    p = rho * r_gas * temp
    ke = sp.Rational(1, 2) * rho * (u**2 + v**2 + w**2)
    rho_e = p / (gamma - sp.Integer(1)) + ke
    cp_over_pr = (gamma * r_gas / (gamma - sp.Integer(1))) / prandtl

    coords = (x, y, z)
    vels = (u, v, w)
    div_u = sp.diff(u, x) + sp.diff(v, y) + sp.diff(w, z)

    tau_tensor: list[list[sp.Expr]] = [[sp.Integer(0)] * 3 for _ in range(3)]
    dtau_dd: list[list[sp.Expr]] = [[sp.Integer(0)] * 3 for _ in range(3)]
    for d in range(3):
        dt_dd = sp.diff(temp, coords[d])
        ddiv_dd = sp.diff(div_u, coords[d])
        for i in range(3):
            s_di = sp.diff(vels[i], coords[d]) + sp.diff(vels[d], coords[i])
            if d == i:
                s_di = s_di - sp.Rational(2, 3) * div_u
            tau_di = mu_val * s_di + (zeta_bulk * div_u if d == i else sp.Integer(0))
            tau_tensor[d][i] = tau_di
            dtau_dd[d][i] = (
                dmu_dt * dt_dd * s_di
                + mu_val * sp.diff(s_di, coords[d])
                + (zeta_bulk * ddiv_dd if d == i else sp.Integer(0))
            )

    q_vec = [rho, rho * u, rho * v, rho * w, rho_e]
    inv_fluxes: list[list[sp.Expr]] = []
    dvisc_flux_dd: list[list[sp.Expr]] = []
    for d in range(3):
        ud = vels[d]
        dt_dd = sp.diff(temp, coords[d])
        d2t_dd2 = sp.diff(dt_dd, coords[d])
        inv_fluxes.append(
            [
                rho * ud,
                rho * ud * u + (p if d == 0 else sp.Integer(0)),
                rho * ud * v + (p if d == 1 else sp.Integer(0)),
                rho * ud * w + (p if d == 2 else sp.Integer(0)),
                (rho_e + p) * ud,
            ]
        )
        dwork_dd = sum(sp.diff(vels[i], coords[d]) * tau_tensor[d][i] + vels[i] * dtau_dd[d][i] for i in range(3))
        dheat_dd = cp_over_pr * (dmu_dt * dt_dd * dt_dd + mu_val * d2t_dd2)
        dvisc_flux_dd.append(
            [
                sp.Integer(0),
                -dtau_dd[d][0],
                -dtau_dd[d][1],
                -dtau_dd[d][2],
                -dwork_dd - dheat_dd,
            ]
        )

    sources = [
        sp.diff(q_vec[m], t)
        + sp.diff(inv_fluxes[0][m], x)
        + dvisc_flux_dd[0][m]
        + sp.diff(inv_fluxes[1][m], y)
        + dvisc_flux_dd[1][m]
        + sp.diff(inv_fluxes[2][m], z)
        + dvisc_flux_dd[2][m]
        for m in range(5)
    ]

    # Also emit exact velocity gradient `du(i, d) = du_i / dx_d` and temperature gradient `grad_t(d) = dT / dx_d`
    # for exact pointwise surface traction and heat-flux queries!
    prim_outputs: list[tuple[str, sp.Expr]] = [
        ("rho", rho),
        ("u", u),
        ("v", v),
        ("w", w),
        ("p", p),
        ("temp", temp),
    ]
    for i in range(3):
        for d in range(3):
            prim_outputs.append((f"du({i + 1}, {d + 1})", sp.diff(vels[i], coords[d])))
    for d in range(3):
        prim_outputs.append((f"grad_t({d + 1})", sp.diff(temp, coords[d])))

    source_outputs = [(f"s({m + 1})", sources[m]) for m in range(5)]
    return prim_outputs, source_outputs


def build_exact_sphere_loads_symbolic() -> list[tuple[str, sp.Expr]]:
    """Derive exact closed-form sphere surface integrals `(c_dp, c_dv, nu_iso)` via symbolic S^2 integration.

    On a sphere of radius `R = geom_a` (`geom_a = geom_b = geom_c = R`, frontal area `A_ref = pi * R^2`, dynamic
    pressure `q_0 = 1/2`):
    - `c_dp = (2 / (pi * R^2)) * int_{S^2} (-p * n_x) R^2 dOmega`
    - `c_dv = (2 / (pi * R^2)) * int_{S^2} (tau . n)_x R^2 dOmega`
    - `nu_iso = (1 / (2 * pi * R * kappa_w * t_wall)) * int_{S^2} kappa_w * (grad(T) . n) R^2 dOmega`
    """
    th, ph, t = sp.symbols("th ph t", real=True)
    r_rad, r_gas, t_wall, amp, mu_w, zeta_bulk = sp.symbols("r_rad r_gas t_wall amp mu_w zeta_bulk", positive=True)

    tx = sp.sin(th) * sp.cos(ph)
    ty = sp.sin(th) * sp.sin(ph)
    tz = sp.cos(th)
    gt = sp.Integer(1) + sp.Rational(1, 5) * sp.sin(2 * sp.pi * t)
    env_surf = sp.Rational(2, 3)  # 1 / (1 + 1/2 * 1) = 2/3 on phi = 0

    rho_s = sp.Integer(1) + amp * gt * env_surf * (
        sp.Rational(-3, 5) * tx + sp.Rational(1, 4) * ty - sp.Rational(1, 5) * tz
    )
    p_s = rho_s * r_gas * t_wall
    psi_x = (env_surf**2) * gt * (sp.Integer(1) + sp.Rational(1, 4) * ty - sp.Rational(1, 5) * tz)
    psi_y = amp * (env_surf**2) * gt * (sp.Rational(1, 2) * tx + sp.Rational(1, 3) * tz)
    psi_z = amp * (env_surf**2) * gt * (sp.Rational(-1, 3) * tx + sp.Rational(1, 4) * ty)

    psi_dot_n = psi_x * tx + psi_y * ty + psi_z * tz
    # On r = R, |grad(phi)| = 2 / R, dS = R^2 * sin(th) dth dph
    grad_norm_s = sp.Integer(2) / r_rad
    tau_nx = grad_norm_s * (mu_w * psi_x + (sp.Rational(1, 3) * mu_w + zeta_bulk) * psi_dot_n * tx)

    theta_s = amp * (env_surf**2) * gt * (sp.Integer(1) + sp.Rational(3, 10) * tx - sp.Rational(1, 5) * ty)
    dtn_s = grad_norm_s * theta_s

    d_omega = sp.sin(th)
    f_px = sp.integrate(sp.integrate(-p_s * tx * (r_rad**2) * d_omega, (ph, 0, 2 * sp.pi)), (th, 0, sp.pi))
    f_vx = sp.integrate(sp.integrate(tau_nx * (r_rad**2) * d_omega, (ph, 0, 2 * sp.pi)), (th, 0, sp.pi))
    q_int = sp.integrate(sp.integrate(dtn_s * (r_rad**2) * d_omega, (ph, 0, 2 * sp.pi)), (th, 0, sp.pi))

    c_dp = sp.simplify(f_px / (sp.Rational(1, 2) * sp.pi * r_rad**2))
    c_dv = sp.simplify(f_vx / (sp.Rational(1, 2) * sp.pi * r_rad**2))
    nu_iso = sp.simplify(q_int / (2 * sp.pi * r_rad * t_wall))
    return [("c_dp", c_dp), ("c_dv", c_dv), ("nu_iso", nu_iso)]


def render_mms_ns_ib_module() -> str:
    """Render `src/lib/amos_mms_ns_ib.F90` deterministically via SymPy CSE."""
    prim_iso, src_iso = build_symbolic_ns_ib(WALL_ISOTHERMAL)
    prim_adi, src_adi = build_symbolic_ns_ib(WALL_ADIABATIC)
    loads_sym = build_exact_sphere_loads_symbolic()

    p_iso_t, p_iso_e = cse_fortran_block(prim_iso, temp_prefix="tpi", indent=9, max_col=118)
    p_adi_t, p_adi_e = cse_fortran_block(prim_adi, temp_prefix="tpa", indent=9, max_col=118)
    s_iso_t, s_iso_e = cse_fortran_block(src_iso, temp_prefix="tsi", indent=9, max_col=118)
    s_adi_t, s_adi_e = cse_fortran_block(src_adi, temp_prefix="tsa", indent=9, max_col=118)
    ld_t, ld_e = cse_fortran_block(loads_sym, temp_prefix="tl", indent=6, max_col=118)

    p_decls = format_declaration_list([*p_iso_t, *p_adi_t], decl_prefix="      real(R_P) :: ", max_col=118)
    s_decls = format_declaration_list([*s_iso_t, *s_adi_t], decl_prefix="      real(R_P) :: ", max_col=118)
    ld_decls = format_declaration_list(ld_t, decl_prefix="      real(R_P) :: ", max_col=118)

    lines: list[str] = [
        "!< AMOS, generated 3-D curved level-set Navier-Stokes MMS and closed-form sphere loads (plan #1, step 2.1).",
        "!<",
        "!< AUTO-GENERATED by `scripts/gen_amos.py` (`amos_vv.codegen.mms_ns_ib`).",
        "!< Do not edit by hand; run `python/.venv/bin/python scripts/gen_amos.py` and verify with `--check`.",
        "module amos_mms_ns_ib",
        "!< 3-D compressible viscous Fourier-conducting Navier-Stokes MMS around algebraic spheres and ellipsoids",
        "!< (`phi(x) = ((x-cx)/a)^2 + ((y-cy)/b)^2 + ((z-cz)/c)^2 - 1 = 0`), supporting isothermal (`T = Tw + phi*Th`)",
        "!< and adiabatic (`T = Tw + phi^2*Th`, `grad(T).n == 0`) no-slip walls plus exact closed-form sphere loads.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_PI, AMOS_NV_NS, &",
        "                                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &",
        "                                 AMOS_WALL_ADIABATIC, amos_params_t",
        "use amos_clenshaw,        only : amos_gl4_point, amos_gl4_weight",
        "use amos_levelsets,       only : amos_levelset_from_params",
        "use amos_mms_ns_periodic, only : amos_mms_ns_viscosity",
        "implicit none",
        "private",
        "",
        "public :: amos_mms_ns_ib_primitive_grads",
        "public :: amos_mms_ns_ib_primitive",
        "public :: amos_mms_ns_ib_state",
        "public :: amos_mms_ns_ib_source",
        "public :: amos_mms_ns_ib_cell_avg",
        "public :: amos_mms_ns_ib_surface_traction",
        "public :: amos_mms_ns_ib_exact_sphere_loads",
        "",
        "contains",
        "   pure subroutine amos_mms_ns_ib_primitive_grads(x, y, z, t, params, rho, u, v, w, p, temp, du, grad_t)",
        "   !< Evaluate primitive state, velocity gradient `du(i, d) = du_i/dx_d`, and `grad_t(d) = dT/dx_d`.",
        "   real(R_P),           intent(in)  :: x, y, z, t    !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params        !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w  !< Density and Cartesian velocities.",
        "   real(R_P),           intent(out) :: p, temp       !< Pressure and temperature.",
        "   real(R_P),           intent(out) :: du(3, 3)      !< Velocity Jacobian du_i / dx_d.",
        "   real(R_P),           intent(out) :: grad_t(3)     !< Temperature gradient dT / dx_d.",
        "   real(R_P)                        :: r_gas, t_wall, amp, cx, cy, cz, geom_a, geom_b, geom_c",
        *p_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      r_gas  = params%r_gas",
        "      t_wall = params%t_wall",
        "      amp    = params%amp",
        "      cx     = params%cx",
        "      cy     = params%cy",
        "      cz     = params%cz",
        "      geom_a = params%geom_a",
        "      geom_b = params%geom_b",
        "      geom_c = params%geom_c",
        "      if (params%wall_bc == AMOS_WALL_ADIABATIC) then",
        *p_adi_e,
        "      else",
        *p_iso_e,
        "      endif",
        "   endsubroutine amos_mms_ns_ib_primitive_grads",
        "",
        "   pure subroutine amos_mms_ns_ib_primitive(x, y, z, t, params, rho, u, v, w, p, temp)",
        "   !< Evaluate primitive state `(rho, u, v, w, p, T)` of the curved level-set Navier-Stokes MMS.",
        "   real(R_P),           intent(in)  :: x, y, z, t   !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params       !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w !< Density and velocities.",
        "   real(R_P),           intent(out) :: p, temp      !< Pressure and temperature.",
        "   real(R_P)                        :: du(3, 3), grad_t(3)",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_ib_primitive_grads(x=x, y=y, z=z, t=t, params=params, &",
        "                                       rho=rho, u=u, v=v, w=w, p=p, temp=temp, du=du, grad_t=grad_t)",
        "   endsubroutine amos_mms_ns_ib_primitive",
        "",
        "   pure subroutine amos_mms_ns_ib_state(x, y, z, t, params, q)",
        "   !< Evaluate exact conservative state `q(1:5)` of the curved level-set Navier-Stokes MMS.",
        "   real(R_P),           intent(in)  :: x, y, z, t    !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params        !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q(AMOS_NV_NS) !< Conservative state vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t, params=params, rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "   q(AMOS_IQ_R)  = rho",
        "   q(AMOS_IQ_RU) = rho * u",
        "   q(AMOS_IQ_RV) = rho * v",
        "   q(AMOS_IQ_RW) = rho * w",
        "   q(AMOS_IQ_RE) = p / (params%gamma - 1.0_R_P) + 0.5_R_P * rho * (u * u + v * v + w * w)",
        "   endsubroutine amos_mms_ns_ib_state",
        "",
        "   pure subroutine amos_mms_ns_ib_source(x, y, z, t, params, s)",
        "   !< Evaluate exact PDE manufactured source `s(1:5) = dQ/dt + div(F_inv + F_visc)` at `(x, y, z, t)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t    !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params        !< POD parameter struct.",
        "   real(R_P),           intent(out) :: s(AMOS_NV_NS) !< Manufactured PDE source vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp, mu_val, dmu_dt",
        "   real(R_P)                        :: gamma, r_gas, zeta_bulk, prandtl, t_wall, amp",
        "   real(R_P)                        :: cx, cy, cz, geom_a, geom_b, geom_c",
        *s_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                                    rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "      call amos_mms_ns_viscosity(temp=temp, params=params, mu_val=mu_val, dmu_dt=dmu_dt)",
        "      gamma     = params%gamma",
        "      r_gas     = params%r_gas",
        "      zeta_bulk = params%zeta_bulk",
        "      prandtl   = params%prandtl",
        "      t_wall    = params%t_wall",
        "      amp       = params%amp",
        "      cx        = params%cx",
        "      cy        = params%cy",
        "      cz        = params%cz",
        "      geom_a    = params%geom_a",
        "      geom_b    = params%geom_b",
        "      geom_c    = params%geom_c",
        "      if (params%wall_bc == AMOS_WALL_ADIABATIC) then",
        *s_adi_e,
        "      else",
        *s_iso_e,
        "      endif",
        "   endsubroutine amos_mms_ns_ib_source",
        "",
        "   pure subroutine amos_mms_ns_ib_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg, s_avg)",
        "   !< Compute 64-point 4-pt Gauss-Legendre 3-D cell averages of state `q` and source `s`.",
        "   real(R_P),           intent(in)  :: xc, yc, zc        !< Cell center coordinates.",
        "   real(R_P),           intent(in)  :: dx, dy, dz        !< Cell widths.",
        "   real(R_P),           intent(in)  :: t                 !< Evaluation time.",
        "   type(amos_params_t), intent(in)  :: params            !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_NS) !< Cell-averaged conservative state.",
        "   real(R_P),           intent(out) :: s_avg(AMOS_NV_NS) !< Cell-averaged manufactured source.",
        "   real(R_P)                        :: q_pt(AMOS_NV_NS), s_pt(AMOS_NV_NS)",
        "   real(R_P)                        :: xq, yq, zq, wx, wy, wz, w3",
        "   integer(I4P)                     :: qx, qy, qz, m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   do m = 1_I4P, AMOS_NV_NS",
        "      q_avg(m) = 0.0_R_P",
        "      s_avg(m) = 0.0_R_P",
        "   enddo",
        "   do qz = 1_I4P, 4_I4P",
        "      zq = amos_gl4_point(xc=zc, dx=dz, q=qz)",
        "      wz = amos_gl4_weight(q=qz)",
        "      do qy = 1_I4P, 4_I4P",
        "         yq = amos_gl4_point(xc=yc, dx=dy, q=qy)",
        "         wy = amos_gl4_weight(q=qy)",
        "         do qx = 1_I4P, 4_I4P",
        "            xq = amos_gl4_point(xc=xc, dx=dx, q=qx)",
        "            wx = amos_gl4_weight(q=qx)",
        "            w3 = wx * wy * wz",
        "            call amos_mms_ns_ib_state(x=xq, y=yq, z=zq, t=t, params=params, q=q_pt)",
        "            call amos_mms_ns_ib_source(x=xq, y=yq, z=zq, t=t, params=params, s=s_pt)",
        "            do m = 1_I4P, AMOS_NV_NS",
        "               q_avg(m) = q_avg(m) + w3 * q_pt(m)",
        "               s_avg(m) = s_avg(m) + w3 * s_pt(m)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_mms_ns_ib_cell_avg",
        "",
        "   pure subroutine amos_mms_ns_ib_surface_traction(x, y, z, t, params, p_surf, tau_n, dtemp_dn)",
        "   !< Evaluate pressure `p_surf`, viscous traction `(tau . n)(1:3)`, and normal derivative `grad(T) . n`.",
        "   real(R_P),           intent(in)  :: x, y, z, t  !< Evaluation point (typically on phi = 0).",
        "   type(amos_params_t), intent(in)  :: params      !< POD parameter struct.",
        "   real(R_P),           intent(out) :: p_surf      !< Local pressure p.",
        "   real(R_P),           intent(out) :: tau_n(3)    !< Viscous traction vector tau_ji * n_j.",
        "   real(R_P),           intent(out) :: dtemp_dn    !< Outward normal temperature derivative grad(T) . n.",
        "   real(R_P)                        :: rho, u, v, w, temp, du(3, 3), grad_t(3)",
        "   real(R_P)                        :: phi, grad_phi(3), nvec(3), gnorm, mu_val, dmu_dt, div_u, s_ji",
        "   integer(I4P)                     :: i, j",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_levelset_from_params(x=x, y=y, z=z, params=params, phi=phi, grad_phi=grad_phi, &",
        "                                  normal=nvec, grad_norm=gnorm)",
        "   call amos_mms_ns_ib_primitive_grads(x=x, y=y, z=z, t=t, params=params, &",
        "                                       rho=rho, u=u, v=v, w=w, p=p_surf, temp=temp, du=du, grad_t=grad_t)",
        "   call amos_mms_ns_viscosity(temp=temp, params=params, mu_val=mu_val, dmu_dt=dmu_dt)",
        "   div_u = du(1, 1) + du(2, 2) + du(3, 3)",
        "   do i = 1_I4P, 3_I4P",
        "      tau_n(i) = 0.0_R_P",
        "      do j = 1_I4P, 3_I4P",
        "         s_ji = du(i, j) + du(j, i)",
        "         if (i == j) s_ji = s_ji - (2.0_R_P / 3.0_R_P) * div_u",
        "         tau_n(i) = tau_n(i) + (mu_val * s_ji) * nvec(j)",
        "      enddo",
        "      tau_n(i) = tau_n(i) + params%zeta_bulk * div_u * nvec(i)",
        "   enddo",
        "   dtemp_dn = grad_t(1) * nvec(1) + grad_t(2) * nvec(2) + grad_t(3) * nvec(3)",
        "   endsubroutine amos_mms_ns_ib_surface_traction",
        "",
        "   pure subroutine amos_mms_ns_ib_exact_sphere_loads(t, params, c_dp, c_dv, nu_surf)",
        "   !< Return exact closed-form surface integrals `(C_dp, C_dv, Nu)` on a sphere (`geom_a = geom_b = geom_c`).",
        "   real(R_P),           intent(in)  :: t                !< Evaluation time.",
        "   type(amos_params_t), intent(in)  :: params           !< POD parameter struct.",
        "   real(R_P),           intent(out) :: c_dp, c_dv       !< Pressure and viscous x-drag coefficients.",
        "   real(R_P),           intent(out) :: nu_surf          !< Surface-averaged Nusselt number.",
        "   real(R_P)                        :: r_rad, r_gas, t_wall, amp, mu_w, dmu_dt, zeta_bulk, nu_iso",
        *ld_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_ns_viscosity(temp=params%t_wall, params=params, mu_val=mu_w, dmu_dt=dmu_dt)",
        "      r_rad     = params%geom_a",
        "      r_gas     = params%r_gas",
        "      t_wall    = params%t_wall",
        "      amp       = params%amp",
        "      zeta_bulk = params%zeta_bulk",
        *ld_e,
        "      if (params%wall_bc == AMOS_WALL_ADIABATIC) then",
        "         nu_surf = 0.0_R_P",
        "      else",
        "         nu_surf = nu_iso",
        "      endif",
        "   endsubroutine amos_mms_ns_ib_exact_sphere_loads",
        "endmodule amos_mms_ns_ib",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_mms_ns_ib.F90")
    return source


def eval_mms_ns_ib_mpmath(
    x: float | str,
    y: float | str,
    z: float | str,
    t: float | str,
    params: NsIbParams | None = None,
    dps: int = 45,
) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Orthogonal `mpmath` complex-step/4th-order-FD conservation-law oracle for curved level-set NS MMS."""
    p = params if params is not None else NsIbParams()
    with mp.workdps(dps + 15):
        xm, ym, zm, tm = mp.mpf(str(x)), mp.mpf(str(y)), mp.mpf(str(z)), mp.mpf(str(t))
        cx, cy, cz = mp.mpf(str(p.cx)), mp.mpf(str(p.cy)), mp.mpf(str(p.cz))
        a, b, c = mp.mpf(str(p.geom_a)), mp.mpf(str(p.geom_b)), mp.mpf(str(p.geom_c))
        gam, rg = mp.mpf(str(p.gamma)), mp.mpf(str(p.r_gas))
        mu0, zbulk, pr = mp.mpf(str(p.mu0_visc)), mp.mpf(str(p.zeta_bulk)), mp.mpf(str(p.prandtl))
        tref, ssuth, vexp = mp.mpf(str(p.t_ref)), mp.mpf(str(p.s_suth)), mp.mpf(str(p.visc_exp))
        twall, amp = mp.mpf(str(p.t_wall)), mp.mpf(str(p.amp))
        cp = gam * rg / (gam - 1)

        def prim_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            tx, ty, tz = (xx - cx) / a, (yy - cy) / b, (zz - cz) / c
            r2 = tx * tx + ty * ty + tz * tz
            phi = r2 - 1
            env = 1 / (1 + mp.mpf("0.5") * r2)
            gt = 1 + mp.mpf("0.2") * mp.sin(2 * mp.pi * tt)
            rho = 1 + amp * gt * env * (-mp.mpf("0.6") * tx + mp.mpf("0.25") * ty - mp.mpf("0.2") * tz)
            u = phi * (env**2) * gt * (1 + mp.mpf("0.25") * ty - mp.mpf("0.2") * tz)
            v = phi * amp * (env**2) * gt * (mp.mpf("0.5") * tx + (mp.mpf(1) / 3) * tz)
            w = phi * amp * (env**2) * gt * (-(mp.mpf(1) / 3) * tx + mp.mpf("0.25") * ty)
            tcore = gt * (1 + mp.mpf("0.3") * tx - mp.mpf("0.2") * ty)
            if p.wall_bc == WALL_ADIABATIC:
                temp = twall + amp * (phi**2) * (env**3) * tcore
            else:
                temp = twall + amp * phi * (env**2) * tcore
            return rho, u, v, w, temp

        def mu_at(temp: mp.mpf) -> mp.mpf:
            if p.visc_law == VISC_SUTHERLAND:
                tr = temp / tref
                return mu0 * tr * mp.sqrt(tr) * ((tref + ssuth) / (temp + ssuth))
            if p.visc_law == VISC_POWER:
                return mu0 * ((temp / tref) ** vexp)
            return mu0

        def state_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> list[mp.mpf]:
            rho, u, v, w, temp = prim_at(xx, yy, zz, tt)
            pr_gas = rho * rg * temp
            re = pr_gas / (gam - 1) + mp.mpf("0.5") * rho * (u * u + v * v + w * w)
            return [rho, rho * u, rho * v, rho * w, re]

        eps_cs = mp.mpf("1e-30")

        def flux_dir(d: int, xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> list[mp.mpf]:
            rho, u, v, w, temp = prim_at(xx, yy, zz, tt)
            pts = [
                prim_at(xx + 1j * eps_cs, yy, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy + 1j * eps_cs, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy, zz + 1j * eps_cs, tt),  # type: ignore[arg-type]
            ]
            grads = [[mp.im(pts[dd][v_idx]) / eps_cs for dd in range(3)] for v_idx in range(5)]
            vels = (u, v, w)
            du = [grads[1], grads[2], grads[3]]
            dt_grad = grads[4]
            div_u = du[0][0] + du[1][1] + du[2][2]
            mu_v = mu_at(temp)
            kap = mu_v * cp / pr
            tau_row = [
                mu_v * (du[i][d] + du[d][i] - ((mp.mpf(2) / 3) * div_u if d == i else mp.mpf(0)))
                + (zbulk * div_u if d == i else mp.mpf(0))
                for i in range(3)
            ]
            pr_gas = rho * rg * temp
            re = pr_gas / (gam - 1) + mp.mpf("0.5") * rho * (u * u + v * v + w * w)
            ud = vels[d]
            return [
                rho * ud,
                rho * ud * u + (pr_gas if d == 0 else mp.mpf(0)) - tau_row[0],
                rho * ud * v + (pr_gas if d == 1 else mp.mpf(0)) - tau_row[1],
                rho * ud * w + (pr_gas if d == 2 else mp.mpf(0)) - tau_row[2],
                (re + pr_gas) * ud - (tau_row[0] * u + tau_row[1] * v + tau_row[2] * w) - kap * dt_grad[d],
            ]

        q_now = state_at(xm, ym, zm, tm)
        h_fd = mp.mpf("1e-12")

        def diff4(fn_1d) -> list[mp.mpf]:
            fm2, fm1, fp1, fp2 = fn_1d(-2 * h_fd), fn_1d(-h_fd), fn_1d(h_fd), fn_1d(2 * h_fd)
            return [(fm2[m] - 8 * fm1[m] + 8 * fp1[m] - fp2[m]) / (12 * h_fd) for m in range(5)]

        dq_dt = diff4(lambda dt: state_at(xm, ym, zm, tm + dt))
        dfx = diff4(lambda dx: flux_dir(0, xm + dx, ym, zm, tm))
        dfy = diff4(lambda dy: flux_dir(1, xm, ym + dy, zm, tm))
        dfz = diff4(lambda dz: flux_dir(2, xm, ym, zm + dz, tm))
        s_now = [dq_dt[m] + dfx[m] + dfy[m] + dfz[m] for m in range(5)]

    with mp.workdps(dps):
        return [+val for val in q_now], [+val for val in s_now]


def exact_sphere_loads_python(t: float, params: NsIbParams | None = None) -> tuple[float, float, float]:
    """Closed-form Python evaluation of `(C_dp, C_dv, Nu)` on a sphere (`geom_a = geom_b = geom_c = R`)."""
    p = params if params is not None else NsIbParams()
    gt = 1.0 + 0.2 * float(mp.sin(2 * mp.pi * mp.mpf(str(t))))
    if p.visc_law == VISC_SUTHERLAND:
        tr = p.t_wall / p.t_ref
        mu_w = p.mu0_visc * (tr**1.5) * ((p.t_ref + p.s_suth) / (p.t_wall + p.s_suth))
    elif p.visc_law == VISC_POWER:
        mu_w = p.mu0_visc * ((p.t_wall / p.t_ref) ** p.visc_exp)
    else:
        mu_w = p.mu0_visc

    r_rad = p.geom_a
    c_dp = (16.0 / 15.0) * p.r_gas * p.t_wall * p.amp * gt
    c_dv = (64.0 * gt * (10.0 * mu_w + 3.0 * p.zeta_bulk)) / (81.0 * r_rad)
    nu_surf = 0.0 if p.wall_bc == WALL_ADIABATIC else (16.0 / (9.0 * p.t_wall)) * p.amp * gt
    return c_dp, c_dv, nu_surf
