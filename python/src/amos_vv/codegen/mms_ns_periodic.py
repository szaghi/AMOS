"""3-D periodic compressible viscous Fourier-conducting Navier-Stokes MMS generator and mpmath oracle."""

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


@dataclass(frozen=True)
class NsPeriodicParams:
    """Parameters matching Fortran `amos_params_t` for 3-D periodic Navier-Stokes MMS."""

    gamma: float = 1.4
    r_gas: float = 1.0
    mu0_visc: float = 1.0e-2
    zeta_bulk: float = 0.0
    prandtl: float = 0.71
    t_ref: float = 1.0
    s_suth: float = 0.3686
    visc_exp: float = 0.75
    visc_law: int = VISC_CONSTANT
    lx: float = 1.0
    ly: float = 1.0
    lz: float = 1.0
    amp: float = 0.1


def build_symbolic_ns_periodic() -> tuple[dict[str, sp.Symbol], list[tuple[str, sp.Expr]], list[tuple[str, sp.Expr]]]:
    """Construct exact SymPy primitive, conservative, and residual source expressions for 3-D periodic NS.

    Matches FLUME (`adam_flume_dissipation_library.F90`):
    - ideal gas `p = rho * R * T`, `c_p = gamma * R / (gamma - 1)`, `rho * E = p / (gamma - 1) + 1/2 * rho * |u|^2`;
    - viscous stress `tau_ij = mu(T) * (du_i/dx_j + du_j/dx_i - 2/3 * div(u) * delta_ij) + zeta * div(u) * delta_ij`;
    - Fourier conduction `q_j = -kappa(T) * dT/dx_j` with `kappa(T) = mu(T) * c_p / Pr`;
    - variable transport chain rule `d(mu(T))/dx_j = dmu_dT * dT/dx_j` supporting constant, Sutherland, and power-law
      viscosity through two scalar inputs `(mu_val, dmu_dt)`.

    Returns
    -------
    tuple[dict[str, sp.Symbol], list[tuple[str, sp.Expr]], list[tuple[str, sp.Expr]]]
        `(symbols_map, primitive_outputs, source_outputs)`.
    """
    x, y, z, t = sp.symbols("x y z t", real=True)
    gamma, r_gas, zeta_bulk, prandtl = sp.symbols("gamma r_gas zeta_bulk prandtl", positive=True)
    lx, ly, lz, amp = sp.symbols("lx ly lz amp", real=True)
    mu_val, dmu_dt = sp.symbols("mu_val dmu_dt", real=True)

    two_pi = 2 * sp.pi
    xi = two_pi * x / lx
    eta = two_pi * y / ly
    zeta = two_pi * z / lz
    tau_t = two_pi * t

    rho = sp.Integer(1) + amp * (
        sp.Rational(1, 2) * sp.sin(xi + tau_t)
        + sp.Rational(1, 3) * sp.cos(eta - tau_t)
        + sp.Rational(1, 4) * sp.sin(xi + eta + zeta - tau_t)
    )
    u = sp.Rational(1, 2) + amp * (sp.cos(xi - tau_t) * sp.sin(eta) + sp.Rational(1, 2) * sp.cos(zeta + tau_t))
    v = sp.Rational(-1, 4) + amp * (sp.sin(xi) * sp.cos(zeta - tau_t) + sp.Rational(1, 2) * sp.sin(eta + tau_t))
    w = sp.Rational(1, 5) + amp * (sp.cos(eta + tau_t) * sp.sin(zeta) + sp.Rational(1, 2) * sp.sin(xi - zeta + tau_t))
    temp = sp.Integer(1) + amp * (
        sp.Rational(2, 5) * sp.cos(xi - eta + tau_t) + sp.Rational(1, 3) * sp.sin(eta + zeta - tau_t)
    )

    p = rho * r_gas * temp
    ke = sp.Rational(1, 2) * rho * (u**2 + v**2 + w**2)
    rho_e = p / (gamma - sp.Integer(1)) + ke

    cp = gamma * r_gas / (gamma - sp.Integer(1))
    cp_over_pr = cp / prandtl

    coords = (x, y, z)
    vels = (u, v, w)
    div_u = sp.diff(u, x) + sp.diff(v, y) + sp.diff(w, z)

    s_rate: list[list[sp.Expr]] = [[sp.Integer(0)] * 3 for _ in range(3)]
    tau_tensor: list[list[sp.Expr]] = [[sp.Integer(0)] * 3 for _ in range(3)]
    dtau_dd: list[list[sp.Expr]] = [[sp.Integer(0)] * 3 for _ in range(3)]
    for d in range(3):
        dt_dd = sp.diff(temp, coords[d])
        ddiv_dd = sp.diff(div_u, coords[d])
        for i in range(3):
            s_di = sp.diff(vels[i], coords[d]) + sp.diff(vels[d], coords[i])
            if d == i:
                s_di = s_di - sp.Rational(2, 3) * div_u
            s_rate[d][i] = s_di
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

    sources: list[sp.Expr] = []
    for m in range(5):
        s_m = (
            sp.diff(q_vec[m], t)
            + sp.diff(inv_fluxes[0][m], x)
            + dvisc_flux_dd[0][m]
            + sp.diff(inv_fluxes[1][m], y)
            + dvisc_flux_dd[1][m]
            + sp.diff(inv_fluxes[2][m], z)
            + dvisc_flux_dd[2][m]
        )
        sources.append(s_m)

    prim_outputs = [
        ("rho", rho),
        ("u", u),
        ("v", v),
        ("w", w),
        ("p", p),
        ("temp", temp),
    ]
    source_outputs = [(f"s({m + 1})", sources[m]) for m in range(5)]
    sym_map = {
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "gamma": gamma,
        "r_gas": r_gas,
        "zeta_bulk": zeta_bulk,
        "prandtl": prandtl,
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "amp": amp,
        "mu_val": mu_val,
        "dmu_dt": dmu_dt,
    }
    return sym_map, prim_outputs, source_outputs


def render_mms_ns_periodic_module() -> str:
    """Render `src/lib/amos_mms_ns_periodic.F90` deterministically via SymPy CSE.

    Returns
    -------
    str
        Complete Fortran 2018 source file audited for `_R_P` kind discipline.
    """
    _, prim_outputs, source_outputs = build_symbolic_ns_periodic()
    prim_temps, prim_exec = cse_fortran_block(prim_outputs, temp_prefix="tp", indent=6, max_col=118)
    src_temps, src_exec = cse_fortran_block(source_outputs, temp_prefix="ts", indent=6, max_col=118)

    prim_decls = format_declaration_list(prim_temps, decl_prefix="      real(R_P) :: ", max_col=118)
    src_decls = format_declaration_list(src_temps, decl_prefix="      real(R_P) :: ", max_col=118)

    lines: list[str] = [
        "!< AMOS, generated 3-D periodic compressible Navier-Stokes manufactured solution (plan #1, step 1.2).",
        "!<",
        "!< AUTO-GENERATED by `scripts/gen_amos.py` (`amos_vv.codegen.mms_ns_periodic`).",
        "!< Do not edit by hand; run `python/.venv/bin/python scripts/gen_amos.py` and verify with `--check`.",
        "module amos_mms_ns_periodic",
        "!< 3-D periodic compressible viscous Fourier-conducting Navier-Stokes MMS matching FLUME's PDE signs and",
        "!< transport laws (`constant`, `sutherland`, `power-law`). Every routine is `pure`, `!$acc routine seq`, and",
        "!< `!$omp declare target`.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_PI, AMOS_NV_NS, &",
        "                                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &",
        "                                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &",
        "                                 amos_params_t",
        "use amos_clenshaw,        only : amos_gl4_point, amos_gl4_weight",
        "implicit none",
        "private",
        "",
        "public :: amos_mms_ns_viscosity",
        "public :: amos_mms_ns_periodic_primitive",
        "public :: amos_mms_ns_periodic_state",
        "public :: amos_mms_ns_periodic_source",
        "public :: amos_mms_ns_periodic_cell_avg",
        "",
        "contains",
        "   pure subroutine amos_mms_ns_viscosity(temp, params, mu_val, dmu_dt)",
        "   !< Evaluate dynamic viscosity `mu(T)` and its derivative `dmu/dT` for FLUME's transport laws.",
        "   real(R_P),           intent(in)  :: temp   !< Local temperature T.",
        "   type(amos_params_t), intent(in)  :: params !< POD parameter struct.",
        "   real(R_P),           intent(out) :: mu_val !< Dynamic viscosity mu(T).",
        "   real(R_P),           intent(out) :: dmu_dt !< Temperature derivative dmu/dT.",
        "   real(R_P)                        :: tr, tr_sqrt, denom",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   select case (params%visc_law)",
        "   case (AMOS_VISC_SUTHERLAND)",
        "      tr      = temp / params%t_ref",
        "      tr_sqrt = sqrt(tr)",
        "      denom   = temp + params%s_suth",
        "      mu_val  = params%mu0_visc * (tr * tr_sqrt) * ((params%t_ref + params%s_suth) / denom)",
        "      dmu_dt  = mu_val * (1.5_R_P / temp - 1.0_R_P / denom)",
        "   case (AMOS_VISC_POWER)",
        "      tr     = temp / params%t_ref",
        "      mu_val = params%mu0_visc * (tr**params%visc_exp)",
        "      dmu_dt = mu_val * (params%visc_exp / temp)",
        "   case default",
        "      mu_val = params%mu0_visc",
        "      dmu_dt = 0.0_R_P",
        "   endselect",
        "   endsubroutine amos_mms_ns_viscosity",
        "",
        "   pure subroutine amos_mms_ns_periodic_primitive(x, y, z, t, params, rho, u, v, w, p, temp)",
        "   !< Evaluate exact primitive fields `(rho, u, v, w, p, T)` of the 3-D periodic Navier-Stokes MMS.",
        "   real(R_P),           intent(in)  :: x, y, z, t       !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params           !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w     !< Density and Cartesian velocity components.",
        "   real(R_P),           intent(out) :: p, temp          !< Pressure and temperature.",
        "   real(R_P)                        :: r_gas, lx, ly, lz, amp",
        *prim_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      r_gas = params%r_gas",
        "      lx    = params%lx",
        "      ly    = params%ly",
        "      lz    = params%lz",
        "      amp   = params%amp",
        *prim_exec,
        "   endsubroutine amos_mms_ns_periodic_primitive",
        "",
        "   pure subroutine amos_mms_ns_periodic_state(x, y, z, t, params, q)",
        "   !< Evaluate exact conservative state `q(1:5) = [rho, rho*u, rho*v, rho*w, rho*E]` at `(x, y, z, t)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t     !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params         !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q(AMOS_NV_NS)  !< Conservative state vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_periodic_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                                       rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "   q(AMOS_IQ_R)  = rho",
        "   q(AMOS_IQ_RU) = rho * u",
        "   q(AMOS_IQ_RV) = rho * v",
        "   q(AMOS_IQ_RW) = rho * w",
        "   q(AMOS_IQ_RE) = p / (params%gamma - 1.0_R_P) + 0.5_R_P * rho * (u * u + v * v + w * w)",
        "   endsubroutine amos_mms_ns_periodic_state",
        "",
        "   pure subroutine amos_mms_ns_periodic_source(x, y, z, t, params, s)",
        "   !< Evaluate exact PDE manufactured source `s(1:5) = dQ/dt + div(F_inv + F_visc)` at `(x, y, z, t)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t     !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params         !< POD parameter struct.",
        "   real(R_P),           intent(out) :: s(AMOS_NV_NS)  !< Manufactured PDE source vector.",
        "   real(R_P)                        :: rho, u, v, w, p, temp, mu_val, dmu_dt",
        "   real(R_P)                        :: gamma, r_gas, zeta_bulk, prandtl, lx, ly, lz, amp",
        *src_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_ns_periodic_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                                          rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "      call amos_mms_ns_viscosity(temp=temp, params=params, mu_val=mu_val, dmu_dt=dmu_dt)",
        "      gamma     = params%gamma",
        "      r_gas     = params%r_gas",
        "      zeta_bulk = params%zeta_bulk",
        "      prandtl   = params%prandtl",
        "      lx        = params%lx",
        "      ly        = params%ly",
        "      lz        = params%lz",
        "      amp       = params%amp",
        *src_exec,
        "   endsubroutine amos_mms_ns_periodic_source",
        "",
        "   pure subroutine amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg, s_avg)",
        "   !< Compute 64-point 4-pt Gauss-Legendre 3-D cell averages of conservative state `q` and source `s`.",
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
        "            call amos_mms_ns_periodic_state(x=xq, y=yq, z=zq, t=t, params=params, q=q_pt)",
        "            call amos_mms_ns_periodic_source(x=xq, y=yq, z=zq, t=t, params=params, s=s_pt)",
        "            do m = 1_I4P, AMOS_NV_NS",
        "               q_avg(m) = q_avg(m) + w3 * q_pt(m)",
        "               s_avg(m) = s_avg(m) + w3 * s_pt(m)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_mms_ns_periodic_cell_avg",
        "endmodule amos_mms_ns_periodic",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_mms_ns_periodic.F90")
    return source


def eval_mms_ns_periodic_mpmath(
    x: float | str,
    y: float | str,
    z: float | str,
    t: float | str,
    params: NsPeriodicParams | None = None,
    dps: int = 50,
) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Evaluate exact 3-D periodic NS MMS conservative state `q` and PDE source `s` in `mpmath` precision.

    Uses independent direct evaluation of the conservative fluxes `(F_x, F_y, F_z)` via `mpmath` complex-step /
    high-precision differentiation of the PDE conservation laws `dQ/dt + dF_x/dx + dF_y/dy + dF_z/dz` so it acts as an
    orthogonal oracle to the SymPy symbolic differentiator.

    Parameters
    ----------
    x, y, z, t : float | str
        Space-time coordinates.
    params : NsPeriodicParams | None, optional
        Model parameters (defaults to `NsPeriodicParams()`).
    dps : int, optional
        Working decimal precision in `mpmath` (default 50).

    Returns
    -------
    tuple[list[mp.mpf], list[mp.mpf]]
        `(q_exact, s_exact)` each of length 5 in `mpmath.mpf`.
    """
    p = params if params is not None else NsPeriodicParams()
    with mp.workdps(dps + 15):
        xm = mp.mpf(str(x))
        ym = mp.mpf(str(y))
        zm = mp.mpf(str(z))
        tm = mp.mpf(str(t))
        gam = mp.mpf(str(p.gamma))
        rg = mp.mpf(str(p.r_gas))
        mu0 = mp.mpf(str(p.mu0_visc))
        zbulk = mp.mpf(str(p.zeta_bulk))
        pr = mp.mpf(str(p.prandtl))
        tref = mp.mpf(str(p.t_ref))
        ssuth = mp.mpf(str(p.s_suth))
        vexp = mp.mpf(str(p.visc_exp))
        lx = mp.mpf(str(p.lx))
        ly = mp.mpf(str(p.ly))
        lz = mp.mpf(str(p.lz))
        amp = mp.mpf(str(p.amp))
        cp = gam * rg / (gam - 1)
        two_pi = 2 * mp.pi

        def prim_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            xi = two_pi * xx / lx
            eta = two_pi * yy / ly
            ze = two_pi * zz / lz
            tau = two_pi * tt
            rho = 1 + amp * (
                mp.mpf("0.5") * mp.sin(xi + tau)
                + (mp.mpf(1) / 3) * mp.cos(eta - tau)
                + mp.mpf("0.25") * mp.sin(xi + eta + ze - tau)
            )
            u = mp.mpf("0.5") + amp * (mp.cos(xi - tau) * mp.sin(eta) + mp.mpf("0.5") * mp.cos(ze + tau))
            v = mp.mpf("-0.25") + amp * (mp.sin(xi) * mp.cos(ze - tau) + mp.mpf("0.5") * mp.sin(eta + tau))
            w = mp.mpf("0.2") + amp * (mp.cos(eta + tau) * mp.sin(ze) + mp.mpf("0.5") * mp.sin(xi - ze + tau))
            temp = 1 + amp * (mp.mpf("0.4") * mp.cos(xi - eta + tau) + (mp.mpf(1) / 3) * mp.sin(eta + ze - tau))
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

        # Complex-step first derivative (exact to machine precision in 65-dps mpmath with h = 1e-30!)
        eps_cs = mp.mpf("1e-30")

        def cstep_grad_prim(
            xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf
        ) -> tuple[tuple[mp.mpf, ...], list[list[mp.mpf]]]:
            base = prim_at(xx, yy, zz, tt)
            pts = [
                prim_at(xx + 1j * eps_cs, yy, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy + 1j * eps_cs, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy, zz + 1j * eps_cs, tt),  # type: ignore[arg-type]
            ]
            # grads[var_idx][dir_idx] for var in (rho, u, v, w, temp), dir in (x, y, z)
            grads = [[mp.im(pts[d][v_idx]) / eps_cs for d in range(3)] for v_idx in range(5)]
            return base, grads

        def flux_dir(d: int, xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> list[mp.mpf]:
            (rho, u, v, w, temp), grads = cstep_grad_prim(xx, yy, zz, tt)
            vels = (u, v, w)
            du = [grads[1], grads[2], grads[3]]
            dt_grad = grads[4]
            div_u = du[0][0] + du[1][1] + du[2][2]
            mu_v = mu_at(temp)
            kap = mu_v * cp / pr
            tau_row: list[mp.mpf] = []
            for i in range(3):
                s_di = du[i][d] + du[d][i] - ((mp.mpf(2) / 3) * div_u if d == i else mp.mpf(0))
                t_di = mu_v * s_di + (zbulk * div_u if d == i else mp.mpf(0))
                tau_row.append(t_di)
            pr_gas = rho * rg * temp
            re = pr_gas / (gam - 1) + mp.mpf("0.5") * rho * (u * u + v * v + w * w)
            ud = vels[d]
            f_mass = rho * ud
            f_mom = [rho * ud * vels[i] + (pr_gas if d == i else mp.mpf(0)) - tau_row[i] for i in range(3)]
            f_eng = (re + pr_gas) * ud - (tau_row[0] * u + tau_row[1] * v + tau_row[2] * w) - kap * dt_grad[d]
            return [f_mass, f_mom[0], f_mom[1], f_mom[2], f_eng]

        q_now = state_at(xm, ym, zm, tm)
        # 4-point 4th-order step h = 1e-12 in 65-dps mpmath gives O(h^4) = 1e-48 truncation and 1e-53 roundoff!
        h_fd = mp.mpf("1e-12")

        def diff4(fn_1d) -> list[mp.mpf]:
            fm2 = fn_1d(-2 * h_fd)
            fm1 = fn_1d(-h_fd)
            fp1 = fn_1d(h_fd)
            fp2 = fn_1d(2 * h_fd)
            return [(fm2[m] - 8 * fm1[m] + 8 * fp1[m] - fp2[m]) / (12 * h_fd) for m in range(5)]

        dq_dt = diff4(lambda dt: state_at(xm, ym, zm, tm + dt))
        dfx_dx = diff4(lambda dx: flux_dir(0, xm + dx, ym, zm, tm))
        dfy_dy = diff4(lambda dy: flux_dir(1, xm, ym + dy, zm, tm))
        dfz_dz = diff4(lambda dz: flux_dir(2, xm, ym, zm + dz, tm))
        s_now = [dq_dt[m] + dfx_dx[m] + dfy_dy[m] + dfz_dz[m] for m in range(5)]

    with mp.workdps(dps):
        return [+val for val in q_now], [+val for val in s_now]
