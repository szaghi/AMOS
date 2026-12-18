!< AMOS, Analytical, Manufactured and Orthogonal Solutions: the library's entry point.
module amos
!< AMOS, Analytical, Manufactured and Orthogonal Solutions: the library's entry point.
!<
!< Single entry module for Fortran clients (`use amos`): re-exports PENF integer/real kinds, the working real kind
!< `R_P`, conservative state-vector indices, the POD `amos_params_t` contract, piecewise Chebyshev Clenshaw 1-D/radial
!< evaluators, 4-point Gauss-Legendre 1-D/2-D/3-D cell-average quadrature kernels, and generated manufactured solutions.
use penf,                 only : I4P, I8P, R4P, R8P
use amos_kind_parameters, only : R_P
use amos_parameters,      only : AMOS_PI, AMOS_TWO_PI, AMOS_HALF_PI, AMOS_SQRT2, AMOS_SQRT3, &
                                 AMOS_GL4_X_OUTER, AMOS_GL4_X_INNER, AMOS_GL4_W_OUTER, AMOS_GL4_W_INNER, &
                                 AMOS_GL4_NODES, AMOS_GL4_WEIGHTS, &
                                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &
                                 AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, AMOS_IQ_PSI, &
                                 AMOS_NV_NS, AMOS_NV_MHD, AMOS_NV_MHD_GLM, &
                                 AMOS_IM_DX, AMOS_IM_DY, AMOS_IM_DZ, AMOS_IM_BX, AMOS_IM_BY, AMOS_IM_BZ, &
                                 AMOS_NV_MAXWELL, &
                                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                                 AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC, &
                                 amos_params_t, amos_default_params
use amos_clenshaw,        only : amos_clenshaw_eval_unit, amos_clenshaw_eval_d1_unit, &
                                 amos_clenshaw_find_panel, &
                                 amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise, &
                                 amos_clenshaw_eval_radial, amos_project_axis_3d, &
                                 amos_gl4_point, amos_gl4_weight, &
                                 amos_gl4_reduce_1d, amos_gl4_reduce_2d, amos_gl4_reduce_3d, &
                                 amos_clenshaw_cell_avg_1d, amos_clenshaw_cell_avg_2d_oriented, &
                                 amos_clenshaw_cell_avg_3d_oriented
use amos_mms_ns_periodic, only : amos_mms_ns_viscosity, &
                                 amos_mms_ns_periodic_primitive, &
                                 amos_mms_ns_periodic_state, &
                                 amos_mms_ns_periodic_source, &
                                 amos_mms_ns_periodic_cell_avg
use amos_levelsets,       only : amos_levelset_ellipsoid, &
                                 amos_levelset_sphere, &
                                 amos_levelset_from_params
use amos_mms_ns_ib,       only : amos_mms_ns_ib_primitive_grads, &
                                 amos_mms_ns_ib_primitive, &
                                 amos_mms_ns_ib_state, &
                                 amos_mms_ns_ib_source, &
                                 amos_mms_ns_ib_cell_avg, &
                                 amos_mms_ns_ib_surface_traction, &
                                 amos_mms_ns_ib_exact_sphere_loads
use amos_ode_bl,          only : AMOS_BL_N_MODES, AMOS_BL_N_PANELS, AMOS_BL_N_COEFF, &
                                 AMOS_BL_M0P5_SUTH_ADI, AMOS_BL_M0P5_SUTH_ISO, &
                                 AMOS_BL_M0P5_POW_ADI, AMOS_BL_M0P5_POW_ISO, &
                                 AMOS_BL_M2P0_SUTH_ADI, AMOS_BL_M2P0_SUTH_ISO, &
                                 AMOS_BL_M2P0_POW_ADI, AMOS_BL_M2P0_POW_ISO, &
                                 AMOS_BL_M4P0_SUTH_ADI, AMOS_BL_M4P0_SUTH_ISO, &
                                 AMOS_BL_M4P0_POW_ADI, AMOS_BL_M4P0_POW_ISO, &
                                 AMOS_BL_CROCCO_M2P0_SUTH_ADI, AMOS_BL_CROCCO_M4P0_POW_ISO, &
                                 AMOS_BL_BLASIUS_M0P5_CONST_ADI, &
                                 amos_ode_bl_find_mode, amos_ode_bl_frame, &
                                 amos_ode_bl_wall_metadata, amos_ode_bl_similarity, &
                                 amos_ode_bl_primitive, amos_ode_bl_state, &
                                 amos_ode_bl_cell_avg
use amos_mms_mhd,         only : AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL, &
                                 AMOS_MHD_MMS_GLM_TELEGRAPH, AMOS_MHD_MMS_EGLM_TELEGRAPH, &
                                 AMOS_MHD_MMS_SELF_GRAVITY, &
                                 amos_mms_mhd_vector_potential, amos_mms_mhd_magnetic, &
                                 amos_mms_mhd_gravity_potential, amos_mms_mhd_primitive, &
                                 amos_mms_mhd_state, amos_mms_mhd_source, &
                                 amos_mms_mhd_cell_avg
use amos_ode_mhd,         only : AMOS_ODE_MHD_N_MODES, AMOS_ODE_MHD_N_PANELS, AMOS_ODE_MHD_N_COEFF, &
                                 AMOS_MHD_BECKER_MF2P0_CONST, AMOS_MHD_BECKER_MF2P2_SUTH, &
                                 AMOS_MHD_BECKER_MF2P5_POW, &
                                 AMOS_MHD_TEARING_S100_K0P5, AMOS_MHD_TEARING_S200_K0P5, &
                                 AMOS_MHD_TEARING_S100_GUIDE, &
                                 amos_ode_mhd_frame, amos_ode_mhd_metadata, &
                                 amos_ode_mhd_shock_jumps, amos_ode_mhd_tearing_eq_source, &
                                 amos_ode_mhd_primitive, amos_ode_mhd_state, &
                                 amos_ode_mhd_cell_avg
use amos_em_exact,        only : AMOS_CAVITY_COIL_GAUSSIAN, AMOS_CAVITY_COIL_HOLLOW_TORUS, &
                                 AMOS_CAVITY_COIL_COMPACT_C5, &
                                 AMOS_PEC_CAVITY_M_MAX, AMOS_MIE_MAX_N, &
                                 amos_em_frame_3d, amos_ellipke, &
                                 amos_em_circular_loop_ab, amos_em_circular_loop_cell_avg, &
                                 amos_em_pec_cavity_coil_abj, amos_em_pec_cavity_coil_ewald_j, &
                                 amos_em_pec_cavity_coil_state, amos_em_pec_cavity_coil_cell_avg, &
                                 amos_spherical_bessel_jy, amos_em_mie_pec_phasor, amos_em_mie_pec_state
use amos_pic_cold,        only : AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL, &
                                 amos_pic_whistler_omega, amos_pic_whistler_state, amos_pic_whistler_cell_avg, &
                                 amos_pic_whistler_particle, &
                                 amos_pic_two_stream_gamma, amos_pic_weibel_gamma, &
                                 amos_pic_quiet_beam_state, amos_pic_quiet_beam_particle
implicit none
private

public :: I4P, I8P, R4P, R8P, R_P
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
public :: amos_clenshaw_eval_unit, amos_clenshaw_eval_d1_unit
public :: amos_clenshaw_find_panel
public :: amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise
public :: amos_clenshaw_eval_radial, amos_project_axis_3d
public :: amos_gl4_point, amos_gl4_weight
public :: amos_gl4_reduce_1d, amos_gl4_reduce_2d, amos_gl4_reduce_3d
public :: amos_clenshaw_cell_avg_1d, amos_clenshaw_cell_avg_2d_oriented, amos_clenshaw_cell_avg_3d_oriented
public :: amos_mms_ns_viscosity
public :: amos_mms_ns_periodic_primitive
public :: amos_mms_ns_periodic_state
public :: amos_mms_ns_periodic_source
public :: amos_mms_ns_periodic_cell_avg
public :: amos_levelset_ellipsoid, amos_levelset_sphere, amos_levelset_from_params
public :: amos_mms_ns_ib_primitive_grads
public :: amos_mms_ns_ib_primitive
public :: amos_mms_ns_ib_state
public :: amos_mms_ns_ib_source
public :: amos_mms_ns_ib_cell_avg
public :: amos_mms_ns_ib_surface_traction
public :: amos_mms_ns_ib_exact_sphere_loads
public :: AMOS_BL_N_MODES, AMOS_BL_N_PANELS, AMOS_BL_N_COEFF
public :: AMOS_BL_M0P5_SUTH_ADI, AMOS_BL_M0P5_SUTH_ISO
public :: AMOS_BL_M0P5_POW_ADI, AMOS_BL_M0P5_POW_ISO
public :: AMOS_BL_M2P0_SUTH_ADI, AMOS_BL_M2P0_SUTH_ISO
public :: AMOS_BL_M2P0_POW_ADI, AMOS_BL_M2P0_POW_ISO
public :: AMOS_BL_M4P0_SUTH_ADI, AMOS_BL_M4P0_SUTH_ISO
public :: AMOS_BL_M4P0_POW_ADI, AMOS_BL_M4P0_POW_ISO
public :: AMOS_BL_CROCCO_M2P0_SUTH_ADI, AMOS_BL_CROCCO_M4P0_POW_ISO
public :: AMOS_BL_BLASIUS_M0P5_CONST_ADI
public :: amos_ode_bl_find_mode, amos_ode_bl_frame
public :: amos_ode_bl_wall_metadata, amos_ode_bl_similarity
public :: amos_ode_bl_primitive, amos_ode_bl_state, amos_ode_bl_cell_avg
public :: AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL
public :: AMOS_MHD_MMS_GLM_TELEGRAPH, AMOS_MHD_MMS_EGLM_TELEGRAPH, AMOS_MHD_MMS_SELF_GRAVITY
public :: amos_mms_mhd_vector_potential, amos_mms_mhd_magnetic
public :: amos_mms_mhd_gravity_potential, amos_mms_mhd_primitive
public :: amos_mms_mhd_state, amos_mms_mhd_source, amos_mms_mhd_cell_avg
public :: AMOS_ODE_MHD_N_MODES, AMOS_ODE_MHD_N_PANELS, AMOS_ODE_MHD_N_COEFF
public :: AMOS_MHD_BECKER_MF2P0_CONST, AMOS_MHD_BECKER_MF2P2_SUTH, AMOS_MHD_BECKER_MF2P5_POW
public :: AMOS_MHD_TEARING_S100_K0P5, AMOS_MHD_TEARING_S200_K0P5, AMOS_MHD_TEARING_S100_GUIDE
public :: amos_ode_mhd_frame, amos_ode_mhd_metadata
public :: amos_ode_mhd_shock_jumps, amos_ode_mhd_tearing_eq_source
public :: amos_ode_mhd_primitive, amos_ode_mhd_state, amos_ode_mhd_cell_avg
public :: AMOS_CAVITY_COIL_GAUSSIAN, AMOS_CAVITY_COIL_HOLLOW_TORUS, AMOS_CAVITY_COIL_COMPACT_C5
public :: AMOS_PEC_CAVITY_M_MAX, AMOS_MIE_MAX_N
public :: amos_em_frame_3d, amos_ellipke
public :: amos_em_circular_loop_ab, amos_em_circular_loop_cell_avg
public :: amos_em_pec_cavity_coil_abj, amos_em_pec_cavity_coil_ewald_j
public :: amos_em_pec_cavity_coil_state, amos_em_pec_cavity_coil_cell_avg
public :: amos_spherical_bessel_jy, amos_em_mie_pec_phasor, amos_em_mie_pec_state
public :: AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL
public :: amos_pic_whistler_omega, amos_pic_whistler_state, amos_pic_whistler_cell_avg
public :: amos_pic_whistler_particle
public :: amos_pic_two_stream_gamma, amos_pic_weibel_gamma
public :: amos_pic_quiet_beam_state, amos_pic_quiet_beam_particle
endmodule amos
