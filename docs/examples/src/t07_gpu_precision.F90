!< Tutorial Chapter 7: race-free OpenACC / OpenMP-target device loops and R4P / R8P / R16P precision portability.
program t07_gpu_precision
!run t07_gpu_precision t07_gpu_precision
use amos, only : I4P, R_P, AMOS_HALF_PI, AMOS_NV_NS, AMOS_NV_MAXWELL, &
                 AMOS_VISC_SUTHERLAND, AMOS_BL_BLASIUS_M0P5_CONST_ADI, &
                 AMOS_CAVITY_COIL_GAUSSIAN, AMOS_PIC_COLD_WHISTLER, &
                 amos_params_t, amos_default_params, &
                 amos_ellipke, amos_ode_bl_similarity, amos_mms_ns_periodic_cell_avg, &
                 amos_em_pec_cavity_coil_state, amos_pic_whistler_state
implicit none

integer(I4P), parameter :: NG = 6_I4P
type(amos_params_t)     :: p_ns, p_cav, p_wh
real(R_P)               :: q_host(AMOS_NV_NS, NG, NG, NG), q_dev(AMOS_NV_NS, NG, NG, NG)
real(R_P)               :: em_host(AMOS_NV_MAXWELL, NG, NG, NG), em_dev(AMOS_NV_MAXWELL, NG, NG, NG)
real(R_P)               :: bl_host(3, NG, NG, NG), bl_dev(3, NG, NG, NG), bl_loc(3)
real(R_P)               :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS), q_em(AMOS_NV_MAXWELL), q_wh(AMOS_NV_MAXWELL)
real(R_P)               :: j_wh(3), v_wh(3), dx, t0, xc, yc, zc, km, em_v, kc, ec
real(R_P)               :: leg_err, alg_diff, trans_diff, tol_rp
integer(I4P)            :: i, j, k, bits_rp

bits_rp = storage_size(1.0_R_P)
tol_rp  = 20.0_R_P * epsilon(1.0_R_P)

call amos_ellipke(0.35_R_P, 0.65_R_P, km, em_v)
call amos_ellipke(0.65_R_P, 0.35_R_P, kc, ec)
leg_err = abs(em_v * kc + ec * km - km * kc - AMOS_HALF_PI)

p_ns          = amos_default_params()
p_ns%visc_law = AMOS_VISC_SUTHERLAND

p_cav         = amos_default_params()
p_cav%mode_id = AMOS_CAVITY_COIL_GAUSSIAN
p_cav%cx      = -0.5_R_P ; p_cav%cy = -0.5_R_P ; p_cav%cz = -0.5_R_P
p_cav%lx      = 1.0_R_P  ; p_cav%ly = 1.0_R_P  ; p_cav%lz = 1.0_R_P
p_cav%geom_a  = 0.16_R_P ; p_cav%geom_c = 0.15_R_P

p_wh          = amos_default_params()
p_wh%mode_id  = AMOS_PIC_COLD_WHISTLER
p_wh%amp      = 0.70_R_P
p_wh%omega_pe = 1.5_R_P
p_wh%omega_ce = 2.2_R_P
p_wh%lx       = 6.0_R_P

dx = 1.0_R_P / real(NG, R_P)
t0 = 0.20_R_P

do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dx
         zc = (real(k, R_P) - 0.5_R_P) * dx
         call amos_ode_bl_similarity(AMOS_BL_BLASIUS_M0P5_CONST_ADI, 4.0_R_P * (xc + yc), &
                                     bl_loc(1), bl_loc(2), bl_loc(3))
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dx, dx, t0, p_ns, q_loc, s_loc)
         call amos_em_pec_cavity_coil_state(xc - 0.5_R_P, yc - 0.5_R_P, zc - 0.5_R_P, p_cav, q_em)
         call amos_pic_whistler_state(xc, yc, zc, t0, p_wh, q_wh, j_wh, v_wh)
         bl_host(:, i, j, k) = bl_loc
         q_host(:, i, j, k)  = q_loc + 0.0_R_P * s_loc
         em_host(:, i, j, k) = q_em + q_wh + [j_wh(1), j_wh(2), j_wh(3), v_wh(1), v_wh(2), v_wh(3)] * 0.0_R_P
      enddo
   enddo
enddo

!region openacc_loop
!$acc parallel loop gang vector collapse(3) copyin(p_ns, p_cav, p_wh, dx, t0) &
!$acc& copyout(bl_dev, q_dev, em_dev) private(xc, yc, zc, bl_loc, q_loc, s_loc, q_em, q_wh, j_wh, v_wh)
do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dx
         zc = (real(k, R_P) - 0.5_R_P) * dx
         call amos_ode_bl_similarity(AMOS_BL_BLASIUS_M0P5_CONST_ADI, 4.0_R_P * (xc + yc), &
                                     bl_loc(1), bl_loc(2), bl_loc(3))
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dx, dx, t0, p_ns, q_loc, s_loc)
         call amos_em_pec_cavity_coil_state(xc - 0.5_R_P, yc - 0.5_R_P, zc - 0.5_R_P, p_cav, q_em)
         call amos_pic_whistler_state(xc, yc, zc, t0, p_wh, q_wh, j_wh, v_wh)
         bl_dev(:, i, j, k) = bl_loc
         q_dev(:, i, j, k)  = q_loc + 0.0_R_P * s_loc
         em_dev(:, i, j, k) = q_em + q_wh + [j_wh(1), j_wh(2), j_wh(3), v_wh(1), v_wh(2), v_wh(3)] * 0.0_R_P
      enddo
   enddo
enddo
!$acc end parallel loop
!endregion openacc_loop

alg_diff   = maxval(abs(bl_dev - bl_host))
trans_diff = max(maxval(abs(q_dev - q_host)), maxval(abs(em_dev - em_host)))
print '(A,I4,A)', 'working real R_P size             :', bits_rp, ' bits'
print '(A,L2)',   'AGM Legendre residual < 20*eps    :', leg_err < tol_rp
print '(A,L2)',   'algebraic Clenshaw parity == 0.0  :', alg_diff <= 0.0_R_P
print '(A,L2)',   'MMS/EM/PIC host-device < 20*eps   :', trans_diff < tol_rp
endprogram t07_gpu_precision
