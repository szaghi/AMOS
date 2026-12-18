"""3-D coupled visco-resistive-conductive gravitating MHD + GLM/EGLM MMS generator and mpmath oracle."""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp
import sympy as sp

from amos_vv.codegen.fortran_emitter import (
    audit_fortran_source,
    cse_fortran_block,
    format_declaration_list,
)
from amos_vv.codegen.mms_ns_periodic import VISC_CONSTANT, VISC_POWER, VISC_SUTHERLAND

MHD_MMS_HYDRO = 0
MHD_MMS_SOLENOIDAL = 1
MHD_MMS_GLM_TELEGRAPH = 2
MHD_MMS_EGLM_TELEGRAPH = 3
MHD_MMS_SELF_GRAVITY = 4


@dataclass(frozen=True)
class MhdMmsParams:
    """Parameters matching Fortran `amos_params_t` for 3-D visco-resistive-conductive MHD MMS."""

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
    eta_mhd: float = 1.0e-2
    ch_glm: float = 1.0
    cp_glm: float = 1.0
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.0
    mode_id: int = MHD_MMS_SOLENOIDAL


def build_symbolic_mhd_mms() -> tuple[
    dict[str, sp.Symbol],
    list[tuple[str, sp.Expr]],
    list[tuple[str, sp.Expr]],
    list[tuple[str, sp.Expr]],
    list[tuple[str, sp.Expr]],
]:
    """Construct exact SymPy vector-potential, magnetic, self-gravity, and incremental MHD PDE source blocks.

    Matches FLUME and RUTH (`ruth_mhd.F90`, `adam_flume_dissipation_library.F90`,
    `adam_flume_fnl_mhd_eglm_kernels.F90`, `adam_flume_gravity_object.F90`):
    - rationalized magnetic field `B` (`p_B = 1/2 * |B|^2`, `p_t = p + p_B`);
    - solenoidal core `B_sol = curl(A_mms)` so `div(B_sol) == 0` identically;
    - opt-in non-solenoidal perturbation `B_div` + scalar `psi` exercising Dedner mixed GLM (`mode_id = 2`)
      or Derigs et al. (2018) EGLM (`mode_id = 3`, with `+1/2 * psi^2` in `rho * E`, conservative EGLM flux,
      non-conservative Powell/Derigs terms, and parabolic `psi`-only damping);
    - curl-form Ohmic resistive flux `F_d(B_i) = -eta * (dB_i/dx_d - dB_d/dx_i)` and Poynting energy flux
      `F_d(E) = +eta * sum_j B_j * (dB_d/dx_j - dB_j/dx_d) = +eta * (J x B)_d`;
    - uniform/linear-potential external gravity `(gx, gy, gz)` plus exact periodic zero-mean Poisson
      self-gravity `laplacian(Phi_sg) = 4 * pi * G_star * (rho - mean(rho))` (`mode_id = 4`).

    The hydrodynamic primitives `(rho, u, v, w, T)` are identical to `amos_mms_ns_periodic` so the magnetic
    incremental source `ds_mag(1:5)` vanishes identically when `B = 0` and `psi = 0`, yielding exact bitwise
    reduction to `amos_mms_ns_periodic_source` in `MHD_MMS_HYDRO` (`mode_id = 0`, `g = 0`).

    Returns
    -------
    tuple
        `(sym_map, vecpot_outputs, mag_outputs, sg_outputs, mhd_increment_outputs)`.
    """
    x, y, z, t = sp.symbols("x y z t", real=True)
    lx, ly, lz = sp.symbols("lx ly lz", positive=True)
    amp, eta_mhd, ch_glm, damp_glm = sp.symbols("amp eta_mhd ch_glm damp_glm", real=True)
    s_sol, s_div, s_eglm = sp.symbols("s_sol s_div s_eglm", real=True)
    g_star = sp.symbols("g_star", real=True)

    two_pi = 2 * sp.pi
    xi = two_pi * x / lx
    eta_y = two_pi * y / ly
    zeta = two_pi * z / lz
    tau_t = two_pi * t

    # Exact same hydrodynamic ansatz as amos_mms_ns_periodic for bitwise B=0 reduction
    rho = sp.Integer(1) + amp * (
        sp.Rational(1, 2) * sp.sin(xi + tau_t)
        + sp.Rational(1, 3) * sp.cos(eta_y - tau_t)
        + sp.Rational(1, 4) * sp.sin(xi + eta_y + zeta - tau_t)
    )
    u = sp.Rational(1, 2) + amp * (sp.cos(xi - tau_t) * sp.sin(eta_y) + sp.Rational(1, 2) * sp.cos(zeta + tau_t))
    v = sp.Rational(-1, 4) + amp * (sp.sin(xi) * sp.cos(zeta - tau_t) + sp.Rational(1, 2) * sp.sin(eta_y + tau_t))
    w = sp.Rational(1, 5) + amp * (sp.cos(eta_y + tau_t) * sp.sin(zeta) + sp.Rational(1, 2) * sp.sin(xi - zeta + tau_t))

    # Smooth periodic vector potential A_mms
    ax = (
        s_sol
        * (amp / two_pi)
        * (
            sp.Rational(2, 5) * ly * sp.sin(eta_y - tau_t) * sp.cos(zeta)
            + sp.Rational(1, 4) * lz * sp.cos(xi + zeta + tau_t)
        )
    )
    ay = (
        s_sol
        * (amp / two_pi)
        * (
            sp.Rational(3, 7) * lz * sp.cos(zeta + tau_t) * sp.sin(xi)
            + sp.Rational(1, 5) * lx * sp.sin(xi - eta_y + tau_t)
        )
    )
    az = (
        s_sol
        * (amp / two_pi)
        * (
            sp.Rational(1, 3) * lx * sp.sin(xi + tau_t) * sp.cos(eta_y)
            + sp.Rational(3, 10) * ly * sp.cos(eta_y + zeta - tau_t)
        )
    )

    bx_sol = sp.diff(az, y) - sp.diff(ay, z)
    by_sol = sp.diff(ax, z) - sp.diff(az, x)
    bz_sol = sp.diff(ay, x) - sp.diff(ax, y)

    # Verify symbolic curl identity at generator time
    div_sol_check = sp.simplify(sp.diff(bx_sol, x) + sp.diff(by_sol, y) + sp.diff(bz_sol, z))
    if div_sol_check != 0:
        msg = f"Symbolic div(curl(A_mms)) failed to vanish: {div_sol_check}"
        raise RuntimeError(msg)

    # Opt-in non-solenoidal telegraph mode perturbation
    bx_div = s_div * amp * sp.Rational(3, 10) * sp.sin(xi + eta_y - tau_t)
    by_div = s_div * amp * sp.Rational(1, 4) * sp.cos(eta_y + zeta + tau_t)
    bz_div = s_div * amp * sp.Rational(1, 5) * sp.sin(zeta - xi + tau_t)

    bx = bx_sol + bx_div
    by = by_sol + by_div
    bz = bz_sol + bz_div
    # Exact divergence (vanishes identically when s_div == 0 because div(B_sol) == 0)
    div_b = sp.diff(bx_div, x) + sp.diff(by_div, y) + sp.diff(bz_div, z)

    psi_base = amp * sp.Rational(7, 20) * sp.cos(xi - eta_y + zeta - tau_t)
    # Mixed GLM scales psi in (c_h * B) units; EGLM scales psi in B units
    psi = s_div * ((sp.Integer(1) - s_eglm) * ch_glm + s_eglm) * psi_base

    # Periodic zero-mean Poisson self-gravity solving laplacian(Phi_sg) = 4 * pi * g_star * (rho - 1)
    kx = two_pi / lx
    ky = two_pi / ly
    kz = two_pi / lz
    kxyz2 = kx**2 + ky**2 + kz**2
    phi_sg = (
        -4
        * sp.pi
        * g_star
        * amp
        * (
            sp.Rational(1, 2) * sp.sin(xi + tau_t) / (kx**2)
            + sp.Rational(1, 3) * sp.cos(eta_y - tau_t) / (ky**2)
            + sp.Rational(1, 4) * sp.sin(xi + eta_y + zeta - tau_t) / kxyz2
        )
    )
    gx_sg = -sp.diff(phi_sg, x)
    gy_sg = -sp.diff(phi_sg, y)
    gz_sg = -sp.diff(phi_sg, z)

    lap_phi = sp.diff(phi_sg, x, 2) + sp.diff(phi_sg, y, 2) + sp.diff(phi_sg, z, 2)
    lap_phi_check = sp.simplify(lap_phi - 4 * sp.pi * g_star * (rho - 1))
    if lap_phi_check != 0:
        msg = f"Symbolic Poisson self-gravity check failed: {lap_phi_check}"
        raise RuntimeError(msg)

    # Incremental conservative state and fluxes over Navier-Stokes:
    # Q_inc = [0, 0, 0, 0, 1/2*|B|^2 + s_eglm*1/2*psi^2, Bx, By, Bz, psi]
    coords = (x, y, z)
    vels = (u, v, w)
    b_vec = (bx, by, bz)
    b2 = bx**2 + by**2 + bz**2
    pb = sp.Rational(1, 2) * b2
    ub = u * bx + v * by + w * bz
    e_mag_clean = pb + s_eglm * sp.Rational(1, 2) * psi**2

    # Gradient d B_a / d x_b
    db_grad = [[sp.diff(b_vec[a], coords[b]) for b in range(3)] for a in range(3)]

    f_inc_mom: list[list[sp.Expr]] = []
    f_inc_eng: list[sp.Expr] = []
    f_ind: list[list[sp.Expr]] = []
    f_psi: list[sp.Expr] = []

    psi_ind_flux = (sp.Integer(1) - s_eglm) * psi + s_eglm * ch_glm * psi
    c_psi_speed = (sp.Integer(1) - s_eglm) * (ch_glm**2) + s_eglm * ch_glm

    for d in range(3):
        ud = vels[d]
        bd = b_vec[d]
        mom_row = [(pb if d == i else sp.Integer(0)) - bd * b_vec[i] for i in range(3)]
        f_inc_mom.append(mom_row)

        f_ohm_eng = eta_mhd * sum(b_vec[j] * (db_grad[d][j] - db_grad[j][d]) for j in range(3))
        eng_d = b2 * ud - ub * bd + f_ohm_eng + s_eglm * (sp.Rational(1, 2) * (psi**2) * ud + ch_glm * psi * bd)
        f_inc_eng.append(eng_d)

        ind_row: list[sp.Expr] = []
        for i in range(3):
            f_inv_bi = sp.Integer(0) if i == d else (b_vec[i] * ud - vels[i] * bd)
            f_ohm_bi = -eta_mhd * (db_grad[i][d] - db_grad[d][i])
            f_glm_bi = psi_ind_flux if i == d else sp.Integer(0)
            ind_row.append(f_inv_bi + f_ohm_bi + f_glm_bi)
        f_ind.append(ind_row)

        f_psi.append(s_div * c_psi_speed * bd)

    # EGLM non-conservative Powell/Derigs + GLM parabolic damping physical RHS sources G_mhd:
    # S_mms = dQ/dt + div(F) - G_rhs
    u_grad_psi = u * sp.diff(psi, x) + v * sp.diff(psi, y) + w * sp.diff(psi, z)
    g_eglm_mom = [-s_eglm * div_b * b_vec[i] for i in range(3)]
    g_eglm_eng = -s_eglm * (div_b * ub + u_grad_psi * psi)
    g_eglm_ind = [-s_eglm * div_b * vels[i] for i in range(3)]
    g_psi_rhs = -s_eglm * u_grad_psi - s_div * damp_glm * psi

    ds_mom = [sum(sp.diff(f_inc_mom[d][i], coords[d]) for d in range(3)) - g_eglm_mom[i] for i in range(3)]
    ds_eng = sp.diff(e_mag_clean, t) + sum(sp.diff(f_inc_eng[d], coords[d]) for d in range(3)) - g_eglm_eng
    s_ind = [
        sp.diff(b_vec[i], t) + sum(sp.diff(f_ind[d][i], coords[d]) for d in range(3)) - g_eglm_ind[i] for i in range(3)
    ]
    s_psi = sp.diff(psi, t) + sum(sp.diff(f_psi[d], coords[d]) for d in range(3)) - g_psi_rhs

    vecpot_outputs = [("ax", ax), ("ay", ay), ("az", az)]
    mag_outputs = [("bx", bx), ("by", by), ("bz", bz), ("psi", psi), ("div_b", div_b)]
    sg_outputs = [("phi_sg", phi_sg), ("gx_sg", gx_sg), ("gy_sg", gy_sg), ("gz_sg", gz_sg)]
    mhd_inc_outputs = [
        ("ds_ru", ds_mom[0]),
        ("ds_rv", ds_mom[1]),
        ("ds_rw", ds_mom[2]),
        ("ds_re", ds_eng),
        ("s_bx", s_ind[0]),
        ("s_by", s_ind[1]),
        ("s_bz", s_ind[2]),
        ("s_psi", s_psi),
    ]
    sym_map = {
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "amp": amp,
        "eta_mhd": eta_mhd,
        "ch_glm": ch_glm,
        "damp_glm": damp_glm,
        "s_sol": s_sol,
        "s_div": s_div,
        "s_eglm": s_eglm,
        "g_star": g_star,
    }
    return sym_map, vecpot_outputs, mag_outputs, sg_outputs, mhd_inc_outputs


def render_mms_mhd_module() -> str:
    """Render `src/lib/amos_mms_mhd.F90` deterministically via SymPy CSE.

    Returns
    -------
    str
        Complete Fortran 2018 source file audited for `_R_P` kind discipline and 132-column bounds.
    """
    _, vecpot_out, mag_out, sg_out, mhd_inc_out = build_symbolic_mhd_mms()

    vp_temps, vp_exec = cse_fortran_block(vecpot_out, temp_prefix="tv", indent=6, max_col=118)
    mg_temps, mg_exec = cse_fortran_block(mag_out, temp_prefix="tm", indent=6, max_col=118)
    sg_temps, sg_exec = cse_fortran_block(sg_out, temp_prefix="tg", indent=6, max_col=118)
    inc_temps, inc_exec = cse_fortran_block(mhd_inc_out, temp_prefix="ti", indent=6, max_col=118)

    vp_decls = format_declaration_list(vp_temps, decl_prefix="      real(R_P) :: ", max_col=118)
    mg_decls = format_declaration_list(mg_temps, decl_prefix="      real(R_P) :: ", max_col=118)
    sg_decls = format_declaration_list(sg_temps, decl_prefix="      real(R_P) :: ", max_col=118)
    inc_decls = format_declaration_list(inc_temps, decl_prefix="      real(R_P) :: ", max_col=118)

    lines: list[str] = [
        "!< AMOS, generated 3-D coupled visco-resistive-conductive gravitating MHD + GLM/EGLM MMS (plan #1, step 3.1).",
        "!<",
        "!< AUTO-GENERATED by `scripts/gen_amos.py` (`amos_vv.codegen.mms_mhd`).",
        "!< Do not edit by hand; run `python/.venv/bin/python scripts/gen_amos.py` and verify with `--check`.",
        "module amos_mms_mhd",
        "!< 3-D compressible visco-resistive-conductive MHD + external/potential gravity + GLM/EGLM manufactured",
        "!< solution matching FLUME and RUTH (`ruth_mhd`, `adam_flume_dissipation_library`,",
        "!< `adam_flume_gravity_object`, `adam_flume_fnl_mhd_eglm_kernels`).",
        "!< Every routine is `pure`, `!$acc routine seq`, and `!$omp declare target`.",
        "use penf,                 only : I4P",
        "use amos_kind_parameters, only : R_P",
        "use amos_parameters,      only : AMOS_PI, AMOS_NV_NS, AMOS_NV_MHD_GLM, &",
        "                                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &",
        "                                 AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, AMOS_IQ_PSI, &",
        "                                 amos_params_t",
        "use amos_clenshaw,        only : amos_gl4_point, amos_gl4_weight",
        "use amos_mms_ns_periodic, only : amos_mms_ns_periodic_primitive, &",
        "                                 amos_mms_ns_periodic_state, &",
        "                                 amos_mms_ns_periodic_source",
        "implicit none",
        "private",
        "",
        "public :: AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL",
        "public :: AMOS_MHD_MMS_GLM_TELEGRAPH, AMOS_MHD_MMS_EGLM_TELEGRAPH, AMOS_MHD_MMS_SELF_GRAVITY",
        "public :: amos_mms_mhd_vector_potential",
        "public :: amos_mms_mhd_magnetic",
        "public :: amos_mms_mhd_gravity_potential",
        "public :: amos_mms_mhd_primitive",
        "public :: amos_mms_mhd_state",
        "public :: amos_mms_mhd_source",
        "public :: amos_mms_mhd_cell_avg",
        "",
        "integer(I4P), parameter :: AMOS_MHD_MMS_HYDRO          = 0_I4P !< Hydrodynamic NS limit (B = 0, psi = 0).",
        "integer(I4P), parameter :: AMOS_MHD_MMS_SOLENOIDAL     = 1_I4P !< Solenoidal B = curl(A_mms), div(B) == 0.",
        "integer(I4P), parameter :: AMOS_MHD_MMS_GLM_TELEGRAPH  = 2_I4P !< Mixed Dedner GLM non-zero div(B) telegraph.",
        "integer(I4P), parameter :: AMOS_MHD_MMS_EGLM_TELEGRAPH = 3_I4P !< Derigs EGLM non-zero div(B) + Powell.",
        "integer(I4P), parameter :: AMOS_MHD_MMS_SELF_GRAVITY   = 4_I4P !< Solenoidal MHD + periodic Poisson gravity.",
        "",
        "contains",
        "   pure subroutine amos_mms_mhd_mode_switches(mode_id, s_sol, s_div, s_eglm)",
        "   !< Decode `params%mode_id` into branch-free real mode weights `(s_sol, s_div, s_eglm)`.",
        "   integer(I4P), intent(in)  :: mode_id !< MHD MMS sub-mode selector.",
        "   real(R_P),    intent(out) :: s_sol   !< Solenoidal vector-potential weight (0 in HYDRO, 1 otherwise).",
        "   real(R_P),    intent(out) :: s_div   !< Non-solenoidal telegraph cleaning weight.",
        "   real(R_P),    intent(out) :: s_eglm  !< Extended GLM (Derigs et al. 2018) weight.",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   select case (mode_id)",
        "   case (AMOS_MHD_MMS_HYDRO)",
        "      s_sol  = 0.0_R_P",
        "      s_div  = 0.0_R_P",
        "      s_eglm = 0.0_R_P",
        "   case (AMOS_MHD_MMS_GLM_TELEGRAPH)",
        "      s_sol  = 1.0_R_P",
        "      s_div  = 1.0_R_P",
        "      s_eglm = 0.0_R_P",
        "   case (AMOS_MHD_MMS_EGLM_TELEGRAPH)",
        "      s_sol  = 1.0_R_P",
        "      s_div  = 1.0_R_P",
        "      s_eglm = 1.0_R_P",
        "   case default",
        "      s_sol  = 1.0_R_P",
        "      s_div  = 0.0_R_P",
        "      s_eglm = 0.0_R_P",
        "   endselect",
        "   endsubroutine amos_mms_mhd_mode_switches",
        "",
        "   pure subroutine amos_mms_mhd_vector_potential(x, y, z, t, params, ax, ay, az)",
        "   !< Evaluate smooth periodic vector potential `A_mms = (ax, ay, az)` generating `B_sol = curl(A_mms)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params     !< POD parameter struct.",
        "   real(R_P),           intent(out) :: ax, ay, az !< Cartesian vector-potential components.",
        "   real(R_P)                        :: lx, ly, lz, amp, s_sol, s_div, s_eglm",
        *vp_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_mhd_mode_switches(mode_id=params%mode_id, s_sol=s_sol, s_div=s_div, s_eglm=s_eglm)",
        "      lx  = params%lx",
        "      ly  = params%ly",
        "      lz  = params%lz",
        "      amp = params%amp",
        *vp_exec,
        "   endsubroutine amos_mms_mhd_vector_potential",
        "",
        "   pure subroutine amos_mms_mhd_magnetic(x, y, z, t, params, bx, by, bz, psi, div_b)",
        "   !< Evaluate exact magnetic field `(bx, by, bz)`, GLM/EGLM scalar `psi`, and divergence `div_b`.",
        "   real(R_P),           intent(in)  :: x, y, z, t !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params     !< POD parameter struct.",
        "   real(R_P),           intent(out) :: bx, by, bz !< Rationalized magnetic field components.",
        "   real(R_P),           intent(out) :: psi, div_b !< GLM cleaning scalar and analytical div(B).",
        "   real(R_P)                        :: lx, ly, lz, amp, ch_glm, s_sol, s_div, s_eglm",
        *mg_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_mhd_mode_switches(mode_id=params%mode_id, s_sol=s_sol, s_div=s_div, s_eglm=s_eglm)",
        "      lx     = params%lx",
        "      ly     = params%ly",
        "      lz     = params%lz",
        "      amp    = params%amp",
        "      ch_glm = params%ch_glm",
        *mg_exec,
        "   endsubroutine amos_mms_mhd_magnetic",
        "",
        "   pure subroutine amos_mms_mhd_gravity_potential(x, y, z, t, params, g_star, phi_sg, gx_sg, gy_sg, gz_sg)",
        "   !< Evaluate zero-mean periodic Poisson self-gravity potential `phi_sg` and `g_sg = -grad(phi_sg)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t          !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params              !< POD parameter struct.",
        "   real(R_P),           intent(in)  :: g_star              !< Nondimensional gravitational coupling G_*.",
        "   real(R_P),           intent(out) :: phi_sg              !< Periodic zero-mean gravitational potential.",
        "   real(R_P),           intent(out) :: gx_sg, gy_sg, gz_sg !< Self-gravitational acceleration components.",
        "   real(R_P)                        :: lx, ly, lz, amp",
        *sg_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      lx  = params%lx",
        "      ly  = params%ly",
        "      lz  = params%lz",
        "      amp = params%amp",
        *sg_exec,
        "   endsubroutine amos_mms_mhd_gravity_potential",
        "",
        "   pure subroutine amos_mms_mhd_primitive(x, y, z, t, params, rho, u, v, w, p, temp, bx, by, bz, psi)",
        "   !< Evaluate full primitive MHD state `(rho, u, v, w, p, T, Bx, By, Bz, psi)` at `(x, y, z, t)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t   !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params       !< POD parameter struct.",
        "   real(R_P),           intent(out) :: rho, u, v, w !< Density and Cartesian velocity components.",
        "   real(R_P),           intent(out) :: p, temp      !< Thermal gas pressure and temperature.",
        "   real(R_P),           intent(out) :: bx, by, bz   !< Rationalized magnetic field components.",
        "   real(R_P),           intent(out) :: psi          !< GLM/EGLM divergence-cleaning scalar.",
        "   real(R_P)                        :: div_b",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_periodic_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                                       rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "   call amos_mms_mhd_magnetic(x=x, y=y, z=z, t=t, params=params, &",
        "                              bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)",
        "   endsubroutine amos_mms_mhd_primitive",
        "",
        "   pure subroutine amos_mms_mhd_state(x, y, z, t, params, q)",
        "   !< Evaluate conservative 9-component MHD/GLM/EGLM state `q(1:9)` at `(x, y, z, t)`.",
        "   real(R_P),           intent(in)  :: x, y, z, t          !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params              !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q(AMOS_NV_MHD_GLM)  !< Conservative state vector.",
        "   real(R_P)                        :: q_ns(AMOS_NV_NS)",
        "   real(R_P)                        :: bx, by, bz, psi, div_b, e_mag",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t, params=params, q=q_ns)",
        "   call amos_mms_mhd_magnetic(x=x, y=y, z=z, t=t, params=params, &",
        "                              bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)",
        "   e_mag = 0.5_R_P * (bx * bx + by * by + bz * bz)",
        "   if (params%mode_id == AMOS_MHD_MMS_EGLM_TELEGRAPH) then",
        "      e_mag = e_mag + 0.5_R_P * (psi * psi)",
        "   endif",
        "   q(AMOS_IQ_R)   = q_ns(AMOS_IQ_R)",
        "   q(AMOS_IQ_RU)  = q_ns(AMOS_IQ_RU)",
        "   q(AMOS_IQ_RV)  = q_ns(AMOS_IQ_RV)",
        "   q(AMOS_IQ_RW)  = q_ns(AMOS_IQ_RW)",
        "   q(AMOS_IQ_RE)  = q_ns(AMOS_IQ_RE) + e_mag",
        "   q(AMOS_IQ_BX)  = bx",
        "   q(AMOS_IQ_BY)  = by",
        "   q(AMOS_IQ_BZ)  = bz",
        "   q(AMOS_IQ_PSI) = psi",
        "   endsubroutine amos_mms_mhd_state",
        "",
        "   pure subroutine amos_mms_mhd_increment(x, y, z, t, params, ds_ru, ds_rv, ds_rw, ds_re, &",
        "                                          s_bx, s_by, s_bz, s_psi)",
        "   !< Evaluate exact SymPy-CSE Lorentz, Poynting, Ohmic curl, and GLM/EGLM incremental PDE sources.",
        "   real(R_P),           intent(in)  :: x, y, z, t                !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params                    !< POD parameter struct.",
        "   real(R_P),           intent(out) :: ds_ru, ds_rv, ds_rw, ds_re !< Incremental momentum and energy sources.",
        "   real(R_P),           intent(out) :: s_bx, s_by, s_bz, s_psi    !< Induction and GLM/EGLM scalar sources.",
        "   real(R_P)                        :: lx, ly, lz, amp, eta_mhd, ch_glm, damp_glm",
        "   real(R_P)                        :: s_sol, s_div, s_eglm",
        *inc_decls,
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "      call amos_mms_mhd_mode_switches(mode_id=params%mode_id, s_sol=s_sol, s_div=s_div, s_eglm=s_eglm)",
        "      lx      = params%lx",
        "      ly      = params%ly",
        "      lz      = params%lz",
        "      amp     = params%amp",
        "      eta_mhd = params%eta_mhd",
        "      ch_glm  = params%ch_glm",
        "      if (params%cp_glm > 0.0_R_P) then",
        "         damp_glm = (params%ch_glm / params%cp_glm) * (params%ch_glm / params%cp_glm)",
        "      else",
        "         damp_glm = 0.0_R_P",
        "      endif",
        *inc_exec,
        "   endsubroutine amos_mms_mhd_increment",
        "",
        "   pure subroutine amos_mms_mhd_source(x, y, z, t, params, s)",
        "   !< Evaluate exact PDE manufactured source `s(1:9) = dQ/dt + div(F_inv + F_visc + F_ohm) - G_rhs`.",
        "   real(R_P),           intent(in)  :: x, y, z, t          !< Space-time coordinates.",
        "   type(amos_params_t), intent(in)  :: params              !< POD parameter struct.",
        "   real(R_P),           intent(out) :: s(AMOS_NV_MHD_GLM)  !< Manufactured PDE source vector.",
        "   real(R_P)                        :: s_ns(AMOS_NV_NS)",
        "   real(R_P)                        :: rho, u, v, w, p, temp",
        "   real(R_P)                        :: ds_ru, ds_rv, ds_rw, ds_re, s_bx, s_by, s_bz, s_psi",
        "   real(R_P)                        :: g_tot_x, g_tot_y, g_tot_z, phi_sg, gx_sg, gy_sg, gz_sg",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   call amos_mms_ns_periodic_source(x=x, y=y, z=z, t=t, params=params, s=s_ns)",
        "   if (params%mode_id == AMOS_MHD_MMS_HYDRO .and. &",
        "       abs(params%gx) <= 0.0_R_P .and. abs(params%gy) <= 0.0_R_P .and. abs(params%gz) <= 0.0_R_P) then",
        "      s(1:AMOS_NV_NS) = s_ns(1:AMOS_NV_NS)",
        "      s(AMOS_IQ_BX)   = 0.0_R_P",
        "      s(AMOS_IQ_BY)   = 0.0_R_P",
        "      s(AMOS_IQ_BZ)   = 0.0_R_P",
        "      s(AMOS_IQ_PSI)  = 0.0_R_P",
        "      return",
        "   endif",
        "",
        "   call amos_mms_ns_periodic_primitive(x=x, y=y, z=z, t=t, params=params, &",
        "                                       rho=rho, u=u, v=v, w=w, p=p, temp=temp)",
        "   call amos_mms_mhd_increment(x=x, y=y, z=z, t=t, params=params, &",
        "                               ds_ru=ds_ru, ds_rv=ds_rv, ds_rw=ds_rw, ds_re=ds_re, &",
        "                               s_bx=s_bx, s_by=s_by, s_bz=s_bz, s_psi=s_psi)",
        "   g_tot_x = params%gx",
        "   g_tot_y = params%gy",
        "   g_tot_z = params%gz",
        "   if (params%mode_id == AMOS_MHD_MMS_SELF_GRAVITY) then",
        "      call amos_mms_mhd_gravity_potential(x=x, y=y, z=z, t=t, params=params, g_star=1.0_R_P, &",
        "                                          phi_sg=phi_sg, gx_sg=gx_sg, gy_sg=gy_sg, gz_sg=gz_sg)",
        "      g_tot_x = g_tot_x + gx_sg",
        "      g_tot_y = g_tot_y + gy_sg",
        "      g_tot_z = g_tot_z + gz_sg",
        "   endif",
        "   s(AMOS_IQ_R)   = s_ns(AMOS_IQ_R)",
        "   s(AMOS_IQ_RU)  = s_ns(AMOS_IQ_RU) + ds_ru - rho * g_tot_x",
        "   s(AMOS_IQ_RV)  = s_ns(AMOS_IQ_RV) + ds_rv - rho * g_tot_y",
        "   s(AMOS_IQ_RW)  = s_ns(AMOS_IQ_RW) + ds_rw - rho * g_tot_z",
        "   s(AMOS_IQ_RE)  = s_ns(AMOS_IQ_RE) + ds_re - rho * (u * g_tot_x + v * g_tot_y + w * g_tot_z)",
        "   s(AMOS_IQ_BX)  = s_bx",
        "   s(AMOS_IQ_BY)  = s_by",
        "   s(AMOS_IQ_BZ)  = s_bz",
        "   s(AMOS_IQ_PSI) = s_psi",
        "   endsubroutine amos_mms_mhd_source",
        "",
        "   pure subroutine amos_mms_mhd_cell_avg(xc, yc, zc, dx, dy, dz, t, params, q_avg, s_avg)",
        "   !< Compute 64-point 4-pt Gauss-Legendre 3-D cell averages of MHD conservative state `q` and source `s`.",
        "   real(R_P),           intent(in)  :: xc, yc, zc             !< Cell center coordinates.",
        "   real(R_P),           intent(in)  :: dx, dy, dz             !< Cell widths.",
        "   real(R_P),           intent(in)  :: t                      !< Evaluation time.",
        "   type(amos_params_t), intent(in)  :: params                 !< POD parameter struct.",
        "   real(R_P),           intent(out) :: q_avg(AMOS_NV_MHD_GLM) !< Cell-averaged conservative state.",
        "   real(R_P),           intent(out) :: s_avg(AMOS_NV_MHD_GLM) !< Cell-averaged manufactured source.",
        "   real(R_P)                        :: q_pt(AMOS_NV_MHD_GLM), s_pt(AMOS_NV_MHD_GLM)",
        "   real(R_P)                        :: xq, yq, zq, wx, wy, wz, w3",
        "   integer(I4P)                     :: qx, qy, qz, m",
        "   !$acc routine seq",
        "   !$omp declare target",
        "",
        "   do m = 1_I4P, AMOS_NV_MHD_GLM",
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
        "            call amos_mms_mhd_state(x=xq, y=yq, z=zq, t=t, params=params, q=q_pt)",
        "            call amos_mms_mhd_source(x=xq, y=yq, z=zq, t=t, params=params, s=s_pt)",
        "            do m = 1_I4P, AMOS_NV_MHD_GLM",
        "               q_avg(m) = q_avg(m) + w3 * q_pt(m)",
        "               s_avg(m) = s_avg(m) + w3 * s_pt(m)",
        "            enddo",
        "         enddo",
        "      enddo",
        "   enddo",
        "   endsubroutine amos_mms_mhd_cell_avg",
        "endmodule amos_mms_mhd",
        "",
    ]
    source = "\n".join(lines)
    audit_fortran_source(source, path_label="src/lib/amos_mms_mhd.F90")
    return source


def eval_mms_mhd_mpmath(
    x: float | str,
    y: float | str,
    z: float | str,
    t: float | str,
    params: MhdMmsParams | None = None,
    dps: int = 45,
) -> tuple[list[mp.mpf], list[mp.mpf], mp.mpf]:
    """Evaluate exact 9-component MHD/GLM/EGLM state `q`, PDE source `s`, and `div(B)` in `mpmath` precision.

    Computes `B_sol = curl(A_mms)` via complex-step differentiation of the vector potential `A_mms`, then
    evaluates the **undivided** conservative 9-component MHD + viscous + Fourier + Ohmic + GLM/EGLM fluxes
    `(F_x, F_y, F_z)` and differentiates `dQ/dt + dF_x/dx + dF_y/dy + dF_z/dz - G_rhs` directly via 4th-order
    step `h = 1e-12` in `(dps + 18)` decimal digits. This acts as a completely independent verification oracle
    of the SymPy incremental decomposition and CSE Fortran emitter.

    Parameters
    ----------
    x, y, z, t : float | str
        Space-time coordinates.
    params : MhdMmsParams | None, optional
        Model parameters (defaults to `MhdMmsParams()`).
    dps : int, optional
        Working decimal precision in `mpmath` (default 45).

    Returns
    -------
    tuple[list[mp.mpf], list[mp.mpf], mp.mpf]
        `(q_exact, s_exact, div_b_exact)` where `q_exact` and `s_exact` have length 9.
    """
    p = params if params is not None else MhdMmsParams()
    with mp.workdps(dps + 18):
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
        eta_mhd = mp.mpf(str(p.eta_mhd))
        ch = mp.mpf(str(p.ch_glm))
        cp_g = mp.mpf(str(p.cp_glm))
        damp = (ch / cp_g) ** 2 if cp_g > 0 else mp.mpf(0)
        gx_ext = mp.mpf(str(p.gx))
        gy_ext = mp.mpf(str(p.gy))
        gz_ext = mp.mpf(str(p.gz))
        cp_gas = gam * rg / (gam - 1)
        two_pi = 2 * mp.pi

        is_hydro = p.mode_id == MHD_MMS_HYDRO
        is_div = p.mode_id in (MHD_MMS_GLM_TELEGRAPH, MHD_MMS_EGLM_TELEGRAPH)
        is_eglm = p.mode_id == MHD_MMS_EGLM_TELEGRAPH
        is_sg = p.mode_id == MHD_MMS_SELF_GRAVITY

        eps_cs = mp.mpf("1e-30")

        def vecpot_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
            if is_hydro:
                z0 = mp.mpf(0)
                return z0, z0, z0
            xi = two_pi * xx / lx
            ey = two_pi * yy / ly
            ze = two_pi * zz / lz
            tau = two_pi * tt
            scale = amp / two_pi
            ax = scale * (
                mp.mpf("0.4") * ly * mp.sin(ey - tau) * mp.cos(ze) + mp.mpf("0.25") * lz * mp.cos(xi + ze + tau)
            )
            ay = scale * (
                (mp.mpf(3) / 7) * lz * mp.cos(ze + tau) * mp.sin(xi) + mp.mpf("0.2") * lx * mp.sin(xi - ey + tau)
            )
            az = scale * (
                (mp.mpf(1) / 3) * lx * mp.sin(xi + tau) * mp.cos(ey) + mp.mpf("0.3") * ly * mp.cos(ey + ze - tau)
            )
            return ax, ay, az

        def prim_at(
            xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf
        ) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            xi = two_pi * xx / lx
            ey = two_pi * yy / ly
            ze = two_pi * zz / lz
            tau = two_pi * tt
            rho = 1 + amp * (
                mp.mpf("0.5") * mp.sin(xi + tau)
                + (mp.mpf(1) / 3) * mp.cos(ey - tau)
                + mp.mpf("0.25") * mp.sin(xi + ey + ze - tau)
            )
            u = mp.mpf("0.5") + amp * (mp.cos(xi - tau) * mp.sin(ey) + mp.mpf("0.5") * mp.cos(ze + tau))
            v = mp.mpf("-0.25") + amp * (mp.sin(xi) * mp.cos(ze - tau) + mp.mpf("0.5") * mp.sin(ey + tau))
            w = mp.mpf("0.2") + amp * (mp.cos(ey + tau) * mp.sin(ze) + mp.mpf("0.5") * mp.sin(xi - ze + tau))
            temp = 1 + amp * (mp.mpf("0.4") * mp.cos(xi - ey + tau) + (mp.mpf(1) / 3) * mp.sin(ey + ze - tau))

            if is_hydro:
                z0 = mp.mpf(0)
                return rho, u, v, w, temp, z0, z0, z0, z0

            daz_dy = amp * (
                -(mp.mpf(1) / 3) * (lx / ly) * mp.sin(xi + tau) * mp.sin(ey) - mp.mpf("0.3") * mp.sin(ey + ze - tau)
            )
            day_dz = amp * (-(mp.mpf(3) / 7) * mp.sin(ze + tau) * mp.sin(xi))
            dax_dz = amp * (
                -mp.mpf("0.4") * (ly / lz) * mp.sin(ey - tau) * mp.sin(ze) - mp.mpf("0.25") * mp.sin(xi + ze + tau)
            )
            daz_dx = amp * ((mp.mpf(1) / 3) * mp.cos(xi + tau) * mp.cos(ey))
            day_dx = amp * (
                (mp.mpf(3) / 7) * (lz / lx) * mp.cos(ze + tau) * mp.cos(xi) + mp.mpf("0.2") * mp.cos(xi - ey + tau)
            )
            dax_dy = amp * (mp.mpf("0.4") * mp.cos(ey - tau) * mp.cos(ze))

            bx = daz_dy - day_dz
            by = dax_dz - daz_dx
            bz = day_dx - dax_dy

            if is_div:
                bx = bx + amp * mp.mpf("0.3") * mp.sin(xi + ey - tau)
                by = by + amp * mp.mpf("0.25") * mp.cos(ey + ze + tau)
                bz = bz + amp * mp.mpf("0.2") * mp.sin(ze - xi + tau)
                psi_base = amp * mp.mpf("0.35") * mp.cos(xi - ey + ze - tau)
                psi = psi_base if is_eglm else ch * psi_base
            else:
                psi = mp.mpf(0)

            return rho, u, v, w, temp, bx, by, bz, psi

        def mu_at(temp: mp.mpf) -> mp.mpf:
            if p.visc_law == VISC_SUTHERLAND:
                tr = temp / tref
                return mu0 * tr * mp.sqrt(tr) * ((tref + ssuth) / (temp + ssuth))
            if p.visc_law == VISC_POWER:
                return mu0 * ((temp / tref) ** vexp)
            return mu0

        def sg_accel_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
            if not is_sg:
                z0 = mp.mpf(0)
                return z0, z0, z0
            kx = two_pi / lx
            ky = two_pi / ly
            kz = two_pi / lz
            kxyz2 = kx * kx + ky * ky + kz * kz

            def phi_fn(px: mp.mpf, py: mp.mpf, pz: mp.mpf) -> mp.mpf:
                xi = two_pi * px / lx
                ey = two_pi * py / ly
                ze = two_pi * pz / lz
                tau = two_pi * tt
                return (
                    -4
                    * mp.pi
                    * amp
                    * (
                        mp.mpf("0.5") * mp.sin(xi + tau) / (kx * kx)
                        + (mp.mpf(1) / 3) * mp.cos(ey - tau) / (ky * ky)
                        + mp.mpf("0.25") * mp.sin(xi + ey + ze - tau) / kxyz2
                    )
                )

            gxs = -mp.im(phi_fn(xx + 1j * eps_cs, yy, zz)) / eps_cs  # type: ignore[arg-type]
            gys = -mp.im(phi_fn(xx, yy + 1j * eps_cs, zz)) / eps_cs  # type: ignore[arg-type]
            gzs = -mp.im(phi_fn(xx, yy, zz + 1j * eps_cs)) / eps_cs  # type: ignore[arg-type]
            return gxs, gys, gzs

        def state_at(xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> list[mp.mpf]:
            rho, u, v, w, temp, bx, by, bz, psi = prim_at(xx, yy, zz, tt)
            pr_gas = rho * rg * temp
            re = (
                pr_gas / (gam - 1)
                + mp.mpf("0.5") * rho * (u * u + v * v + w * w)
                + mp.mpf("0.5") * (bx * bx + by * by + bz * bz)
                + (mp.mpf("0.5") * psi * psi if is_eglm else mp.mpf(0))
            )
            return [rho, rho * u, rho * v, rho * w, re, bx, by, bz, psi]

        def cstep_grad_prim(
            xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf
        ) -> tuple[tuple[mp.mpf, ...], list[list[mp.mpf]]]:
            base = prim_at(xx, yy, zz, tt)
            pts = [
                prim_at(xx + 1j * eps_cs, yy, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy + 1j * eps_cs, zz, tt),  # type: ignore[arg-type]
                prim_at(xx, yy, zz + 1j * eps_cs, tt),  # type: ignore[arg-type]
            ]
            grads = [[mp.im(pts[d][v_idx]) / eps_cs for d in range(3)] for v_idx in range(9)]
            return base, grads

        def flux_dir(d: int, xx: mp.mpf, yy: mp.mpf, zz: mp.mpf, tt: mp.mpf) -> list[mp.mpf]:
            (rho, u, v, w, temp, bx, by, bz, psi), grads = cstep_grad_prim(xx, yy, zz, tt)
            vels = (u, v, w)
            b_vec = (bx, by, bz)
            du = [grads[1], grads[2], grads[3]]
            dt_grad = grads[4]
            db = [grads[5], grads[6], grads[7]]
            div_u = du[0][0] + du[1][1] + du[2][2]
            mu_v = mu_at(temp)
            kap = mu_v * cp_gas / pr
            tau_row: list[mp.mpf] = []
            for i in range(3):
                s_di = du[i][d] + du[d][i] - ((mp.mpf(2) / 3) * div_u if d == i else mp.mpf(0))
                t_di = mu_v * s_di + (zbulk * div_u if d == i else mp.mpf(0))
                tau_row.append(t_di)

            pr_gas = rho * rg * temp
            pb = mp.mpf("0.5") * (bx * bx + by * by + bz * bz)
            pt = pr_gas + pb
            re = (
                pr_gas / (gam - 1)
                + mp.mpf("0.5") * rho * (u * u + v * v + w * w)
                + pb
                + (mp.mpf("0.5") * psi * psi if is_eglm else mp.mpf(0))
            )
            ud = vels[d]
            bd = b_vec[d]
            ub = u * bx + v * by + w * bz

            f_mass = rho * ud
            f_mom = [rho * ud * vels[i] + (pt if d == i else mp.mpf(0)) - bd * b_vec[i] - tau_row[i] for i in range(3)]
            f_ohm_e = eta_mhd * sum(b_vec[j] * (db[d][j] - db[j][d]) for j in range(3))
            f_eng = (
                (re + pt) * ud
                - ub * bd
                + (ch * psi * bd if is_eglm else mp.mpf(0))
                - (tau_row[0] * u + tau_row[1] * v + tau_row[2] * w)
                - kap * dt_grad[d]
                + f_ohm_e
            )
            f_ind: list[mp.mpf] = []
            for i in range(3):
                f_inv_b = mp.mpf(0) if i == d else (b_vec[i] * ud - vels[i] * bd)
                f_ohm_b = -eta_mhd * (db[i][d] - db[d][i])
                f_glm_b = (ch * psi if is_eglm else psi) if i == d else mp.mpf(0)
                f_ind.append(f_inv_b + f_ohm_b + f_glm_b)
            f_psi = ((ch if is_eglm else ch * ch) * bd) if is_div else mp.mpf(0)
            return [f_mass, f_mom[0], f_mom[1], f_mom[2], f_eng, f_ind[0], f_ind[1], f_ind[2], f_psi]

        q_now = state_at(xm, ym, zm, tm)
        if not is_hydro and not is_div:
            bx_cs = mp.im(vecpot_at(xm, ym + 1j * eps_cs, zm, tm)[2]) / eps_cs - (  # type: ignore[arg-type]
                mp.im(vecpot_at(xm, ym, zm + 1j * eps_cs, tm)[1]) / eps_cs  # type: ignore[arg-type]
            )
            if abs(q_now[5] - bx_cs) > mp.mpf("1e-35"):
                msg = f"curl(A_mms) x-component mismatch: {abs(q_now[5] - bx_cs)}"
                raise RuntimeError(msg)
        (rho0, u0, v0, w0, _, bx0, by0, bz0, psi0), grads0 = cstep_grad_prim(xm, ym, zm, tm)
        div_b_now = grads0[5][0] + grads0[6][1] + grads0[7][2]
        dpsi0 = grads0[8]

        h_fd = mp.mpf("1e-11")

        def diff4(fn_1d) -> list[mp.mpf]:
            fm2 = fn_1d(-2 * h_fd)
            fm1 = fn_1d(-h_fd)
            fp1 = fn_1d(h_fd)
            fp2 = fn_1d(2 * h_fd)
            return [(fm2[m] - 8 * fm1[m] + 8 * fp1[m] - fp2[m]) / (12 * h_fd) for m in range(9)]

        dq_dt = diff4(lambda dt: state_at(xm, ym, zm, tm + dt))
        dfx_dx = diff4(lambda dx: flux_dir(0, xm + dx, ym, zm, tm))
        dfy_dy = diff4(lambda dy: flux_dir(1, xm, ym + dy, zm, tm))
        dfz_dz = diff4(lambda dz: flux_dir(2, xm, ym, zm + dz, tm))

        gxs, gys, gzs = sg_accel_at(xm, ym, zm, tm)
        gtot = (gx_ext + gxs, gy_ext + gys, gz_ext + gzs)

        g_rhs = [mp.mpf(0)] * 9
        g_rhs[1] = rho0 * gtot[0]
        g_rhs[2] = rho0 * gtot[1]
        g_rhs[3] = rho0 * gtot[2]
        g_rhs[4] = rho0 * (u0 * gtot[0] + v0 * gtot[1] + w0 * gtot[2])

        if is_eglm:
            b0 = (bx0, by0, bz0)
            vel0 = (u0, v0, w0)
            ub0 = u0 * bx0 + v0 * by0 + w0 * bz0
            upsi0 = u0 * dpsi0[0] + v0 * dpsi0[1] + w0 * dpsi0[2]
            for i in range(3):
                g_rhs[1 + i] = g_rhs[1 + i] - div_b_now * b0[i]
                g_rhs[5 + i] = g_rhs[5 + i] - div_b_now * vel0[i]
            g_rhs[4] = g_rhs[4] - div_b_now * ub0 - upsi0 * psi0
            g_rhs[8] = g_rhs[8] - upsi0

        if is_div:
            g_rhs[8] = g_rhs[8] - damp * psi0

        s_now = [dq_dt[m] + dfx_dx[m] + dfy_dy[m] + dfz_dz[m] - g_rhs[m] for m in range(9)]

    with mp.workdps(dps):
        return [+val for val in q_now], [+val for val in s_now], +div_b_now
