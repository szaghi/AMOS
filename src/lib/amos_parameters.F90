!< AMOS, mathematical constants, state-vector indices, and POD parameter contract.
module amos_parameters
!< AMOS, mathematical constants, state-vector indices, and POD parameter contract.
!<
!< Every literal carries 38 significant decimal digits with the `_R_P` kind suffix so single (`R4P`), double (`R8P`),
!< and host quadruple (`R16P`) precision builds share one source without precision loss. Conservative variable indices
!< match ADAM (`FLUME` and `PRISM`) and `RUTH` so state and source vectors pass across library boundaries without copy.
use penf,                 only : I4P
use amos_kind_parameters, only : R_P
implicit none
private

public :: AMOS_PI, AMOS_TWO_PI, AMOS_HALF_PI, AMOS_SQRT2, AMOS_SQRT3
public :: AMOS_GL4_X_OUTER, AMOS_GL4_X_INNER, AMOS_GL4_W_OUTER, AMOS_GL4_W_INNER
public :: AMOS_GL4_NODES, AMOS_GL4_WEIGHTS
public :: AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE
public :: AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, AMOS_IQ_PSI
public :: AMOS_NV_NS, AMOS_NV_MHD, AMOS_NV_MHD_GLM
public :: AMOS_IM_DX, AMOS_IM_DY, AMOS_IM_DZ, AMOS_IM_BX, AMOS_IM_BY, AMOS_IM_BZ, AMOS_NV_MAXWELL
public :: AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER
public :: AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC
public :: amos_params_t, amos_default_params

! mathematical constants (38 significant digits for R16P fidelity)
real(R_P), parameter :: AMOS_PI      = 3.1415926535897932384626433832795028842_R_P !< Pi.
real(R_P), parameter :: AMOS_TWO_PI  = 6.2831853071795864769252867665590057684_R_P !< 2 * Pi.
real(R_P), parameter :: AMOS_HALF_PI = 1.5707963267948966192313216916397514421_R_P !< Pi / 2.
real(R_P), parameter :: AMOS_SQRT2   = 1.4142135623730950488016887242096980786_R_P !< sqrt(2).
real(R_P), parameter :: AMOS_SQRT3   = 1.7320508075688772935274463415058723669_R_P !< sqrt(3).

! 4-point Gauss-Legendre quadrature nodes and weights on [-1, 1] (exact up to degree 7)
real(R_P), parameter :: AMOS_GL4_X_OUTER = 0.8611363115940525752239464888928095051_R_P  !< Outer positive node.
real(R_P), parameter :: AMOS_GL4_X_INNER = 0.3399810435848562648026657591032446872_R_P  !< Inner positive node.
real(R_P), parameter :: AMOS_GL4_W_OUTER = 0.34785484513745385737306394922199940724_R_P !< Outer weight on [-1, 1].
real(R_P), parameter :: AMOS_GL4_W_INNER = 0.65214515486254614262693605077800059276_R_P !< Inner weight on [-1, 1].

real(R_P), parameter :: AMOS_GL4_NODES(4) = [ &
   -AMOS_GL4_X_OUTER, -AMOS_GL4_X_INNER, AMOS_GL4_X_INNER, AMOS_GL4_X_OUTER ] !< Ordered 4-pt nodes on [-1, 1].
real(R_P), parameter :: AMOS_GL4_WEIGHTS(4) = [ &
    AMOS_GL4_W_OUTER,  AMOS_GL4_W_INNER, AMOS_GL4_W_INNER, AMOS_GL4_W_OUTER ] !< Ordered 4-pt weights on [-1, 1].
!$acc declare copyin(AMOS_GL4_NODES, AMOS_GL4_WEIGHTS)
!$omp declare target(AMOS_GL4_NODES, AMOS_GL4_WEIGHTS)

! conservative variable indices matching FLUME and RUTH
integer(I4P), parameter :: AMOS_IQ_R   = 1_I4P !< Density rho.
integer(I4P), parameter :: AMOS_IQ_RU  = 2_I4P !< Momentum x-component rho * u.
integer(I4P), parameter :: AMOS_IQ_RV  = 3_I4P !< Momentum y-component rho * v.
integer(I4P), parameter :: AMOS_IQ_RW  = 4_I4P !< Momentum z-component rho * w.
integer(I4P), parameter :: AMOS_IQ_RE  = 5_I4P !< Total energy per unit volume rho * E.
integer(I4P), parameter :: AMOS_IQ_BX  = 6_I4P !< Magnetic field x-component B_x.
integer(I4P), parameter :: AMOS_IQ_BY  = 7_I4P !< Magnetic field y-component B_y.
integer(I4P), parameter :: AMOS_IQ_BZ  = 8_I4P !< Magnetic field z-component B_z.
integer(I4P), parameter :: AMOS_IQ_PSI = 9_I4P !< GLM divergence-cleaning scalar psi.

integer(I4P), parameter :: AMOS_NV_NS      = 5_I4P !< Width of compressible Euler / Navier-Stokes conservative state.
integer(I4P), parameter :: AMOS_NV_MHD     = 8_I4P !< Width of compressible MHD conservative state (no GLM).
integer(I4P), parameter :: AMOS_NV_MHD_GLM = 9_I4P !< Width of compressible MHD conservative state with GLM/EGLM.

! Maxwell conservative state indices matching PRISM and RUTH
integer(I4P), parameter :: AMOS_IM_DX      = 1_I4P !< Electric displacement D_x.
integer(I4P), parameter :: AMOS_IM_DY      = 2_I4P !< Electric displacement D_y.
integer(I4P), parameter :: AMOS_IM_DZ      = 3_I4P !< Electric displacement D_z.
integer(I4P), parameter :: AMOS_IM_BX      = 4_I4P !< Magnetic induction B_x.
integer(I4P), parameter :: AMOS_IM_BY      = 5_I4P !< Magnetic induction B_y.
integer(I4P), parameter :: AMOS_IM_BZ      = 6_I4P !< Magnetic induction B_z.
integer(I4P), parameter :: AMOS_NV_MAXWELL = 6_I4P !< Width of 3-D Maxwell state (D, B).

! transport and wall selectors
integer(I4P), parameter :: AMOS_VISC_CONSTANT   = 0_I4P !< Constant dynamic viscosity mu = mu0.
integer(I4P), parameter :: AMOS_VISC_SUTHERLAND = 1_I4P !< Sutherland law mu(T) = mu0 * (T/T_ref)^(3/2) * (T_ref+S)/(T+S).
integer(I4P), parameter :: AMOS_VISC_POWER      = 2_I4P !< Power-law viscosity mu(T) = mu0 * (T/T_ref)^visc_exp.

integer(I4P), parameter :: AMOS_WALL_ISOTHERMAL = 0_I4P !< Isothermal no-slip wall T = t_wall on phi = 0.
integer(I4P), parameter :: AMOS_WALL_ADIABATIC  = 1_I4P !< Adiabatic no-slip wall grad(T) . n = 0 on phi = 0.

type :: amos_params_t
   !< POD value struct carrying thermodynamic, geometric, MHD, and EM/PIC parameters into device kernels.
   !<
   !< No allocatable or pointer components, and intentionally no default component initializers: initialize every
   !< instance via `params = amos_default_params()`. Omitting default component initializers avoids an `nvfortran 26.9`
   !< OpenACC device-LTO code-generation bug (`nvnvvmd` emits duplicate `@_st_<hash>__amos_parameters_12` static
   !< initializer globals when two `!$acc routine seq` procedures in one translation unit declare local `amos_params_t`
   !< variables) while keeping by-value and `copyin` transfer safe across gfortran, nvfortran, ifx, and LFortran.
   real(R_P)    :: gamma     !< Ratio of specific heats c_p / c_v (default 1.4).
   real(R_P)    :: r_gas     !< Specific gas constant R (default 1.0).
   real(R_P)    :: mu0_visc  !< Reference dynamic shear viscosity mu_0 (default 1.0e-2).
   real(R_P)    :: zeta_bulk !< Bulk viscosity zeta (Stokes hypothesis when 0; default 0.0).
   real(R_P)    :: prandtl   !< Molecular Prandtl number Pr = mu * c_p / kappa (default 0.71).
   real(R_P)    :: t_ref     !< Reference temperature T_ref for Sutherland / power viscosity (default 1.0).
   real(R_P)    :: s_suth    !< Sutherland temperature S in same units as T_ref (default 0.3686).
   real(R_P)    :: visc_exp  !< Power-law viscosity exponent omega (default 0.75).
   integer(I4P) :: visc_law  !< Viscosity model selector AMOS_VISC_* (default AMOS_VISC_CONSTANT).
   real(R_P)    :: lx        !< Domain period or reference length along x (default 1.0).
   real(R_P)    :: ly        !< Domain period or reference length along y (default 1.0).
   real(R_P)    :: lz        !< Domain period or reference length along z (default 1.0).
   real(R_P)    :: amp       !< Perturbation / manufactured-mode amplitude (default 0.1).
   real(R_P)    :: mach_inf  !< Freestream Mach number M_inf (default 0.5).
   real(R_P)    :: re_inf    !< Freestream Reynolds number Re (default 100.0).
   real(R_P)    :: t_wall    !< Isothermal wall temperature T_w (default 1.0).
   integer(I4P) :: wall_bc   !< Immersed-wall thermal BC AMOS_WALL_* (default AMOS_WALL_ISOTHERMAL).
   real(R_P)    :: geom_a    !< Level-set semi-axis a along x / major radius (default 0.5).
   real(R_P)    :: geom_b    !< Level-set semi-axis b along y / minor radius (default 0.5).
   real(R_P)    :: geom_c    !< Level-set semi-axis c along z (default 0.5).
   real(R_P)    :: cx        !< Geometry / profile origin x_0 (default 0.0).
   real(R_P)    :: cy        !< Geometry / profile origin y_0 (default 0.0).
   real(R_P)    :: cz        !< Geometry / profile origin z_0 (default 0.0).
   real(R_P)    :: alpha_rot !< Azimuthal 3-D frame rotation angle alpha [rad] (default 0.0).
   real(R_P)    :: beta_rot  !< Polar / elevation 3-D frame rotation angle beta [rad] (default 0.0).
   real(R_P)    :: eta_mhd   !< Magnetic diffusivity / resistivity eta (default 1.0e-2).
   real(R_P)    :: ch_glm    !< GLM hyperbolic divergence-cleaning wave speed c_h (default 1.0).
   real(R_P)    :: cp_glm    !< GLM parabolic damping parameter c_p (default 1.0).
   real(R_P)    :: gx        !< External gravitational acceleration g_x (default 0.0).
   real(R_P)    :: gy        !< External gravitational acceleration g_y (default 0.0).
   real(R_P)    :: gz        !< External gravitational acceleration g_z (default 0.0).
   real(R_P)    :: eps0      !< Vacuum permittivity epsilon_0 (default 1.0).
   real(R_P)    :: mu0_em    !< Vacuum permeability mu_0 (default 1.0).
   real(R_P)    :: c_light   !< Vacuum speed of light c (default 1.0).
   real(R_P)    :: q_charge  !< Species charge q (default -1.0).
   real(R_P)    :: m_mass    !< Species mass m (default 1.0).
   real(R_P)    :: omega_pe  !< Electron plasma frequency omega_pe (default 1.0).
   real(R_P)    :: omega_ce  !< Electron cyclotron frequency omega_ce (default 0.0).
   real(R_P)    :: nu_coll   !< Cold-plasma collision frequency nu (default 0.0).
   integer(I4P) :: mode_id   !< Sub-case / preset selector (default 1).
endtype amos_params_t

contains
   pure function amos_default_params() result(params)
   !< Return an `amos_params_t` instance populated with canonical nondimensional defaults.
   type(amos_params_t) :: params !< Default parameter struct.
   !$acc routine seq
   !$omp declare target

   params%gamma     = 1.4_R_P
   params%r_gas     = 1.0_R_P
   params%mu0_visc  = 1.0e-2_R_P
   params%zeta_bulk = 0.0_R_P
   params%prandtl   = 0.71_R_P
   params%t_ref     = 1.0_R_P
   params%s_suth    = 0.3686_R_P
   params%visc_exp  = 0.75_R_P
   params%visc_law  = AMOS_VISC_CONSTANT
   params%lx        = 1.0_R_P
   params%ly        = 1.0_R_P
   params%lz        = 1.0_R_P
   params%amp       = 0.1_R_P
   params%mach_inf  = 0.5_R_P
   params%re_inf    = 100.0_R_P
   params%t_wall    = 1.0_R_P
   params%wall_bc   = AMOS_WALL_ISOTHERMAL
   params%geom_a    = 0.5_R_P
   params%geom_b    = 0.5_R_P
   params%geom_c    = 0.5_R_P
   params%cx        = 0.0_R_P
   params%cy        = 0.0_R_P
   params%cz        = 0.0_R_P
   params%alpha_rot = 0.0_R_P
   params%beta_rot  = 0.0_R_P
   params%eta_mhd   = 1.0e-2_R_P
   params%ch_glm    = 1.0_R_P
   params%cp_glm    = 1.0_R_P
   params%gx        = 0.0_R_P
   params%gy        = 0.0_R_P
   params%gz        = 0.0_R_P
   params%eps0      = 1.0_R_P
   params%mu0_em    = 1.0_R_P
   params%c_light   = 1.0_R_P
   params%q_charge  = -1.0_R_P
   params%m_mass    = 1.0_R_P
   params%omega_pe  = 1.0_R_P
   params%omega_ce  = 0.0_R_P
   params%nu_coll   = 0.0_R_P
   params%mode_id   = 1_I4P
   endfunction amos_default_params
endmodule amos_parameters
