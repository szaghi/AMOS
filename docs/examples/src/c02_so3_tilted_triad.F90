!< Cookbook Recipe 3: Machine-orthonormal SO(3) triads and 3-D rotational covariance across BL, MHD, EM, and PIC.
program c02_so3_tilted_triad
!run c02_so3_tilted_triad c02_so3_tilted_triad
use amos, only : R_P, AMOS_NV_NS, AMOS_NV_MHD_GLM, AMOS_NV_MAXWELL, &
                 AMOS_BL_M2P0_SUTH_ADI, AMOS_MHD_BECKER_MF2P2_SUTH, AMOS_PIC_COLD_WHISTLER, &
                 amos_params_t, amos_default_params, &
                 amos_ode_bl_frame, amos_ode_bl_state, &
                 amos_ode_mhd_frame, amos_ode_mhd_state, &
                 amos_em_frame_3d, amos_em_circular_loop_ab, amos_pic_whistler_state
implicit none

real(R_P), parameter :: EYE3(3, 3) = reshape([1.0_R_P, 0.0_R_P, 0.0_R_P, &
                                              0.0_R_P, 1.0_R_P, 0.0_R_P, &
                                              0.0_R_P, 0.0_R_P, 1.0_R_P], [3, 3])
type(amos_params_t)  :: p0, p_rot
real(R_P)            :: alpha, beta, r_bl(3, 3), r_mhd(3, 3), r_em(3, 3), orth_err, det_err
real(R_P)            :: x_loc(3), x_lab(3), q_bl0(AMOS_NV_NS), q_blr(AMOS_NV_NS)
real(R_P)            :: q_mhd0(AMOS_NV_MHD_GLM), q_mhdr(AMOS_NV_MHD_GLM)
real(R_P)            :: a0(3), b0(3), ar(3), br(3), qw0(AMOS_NV_MAXWELL), qwr(AMOS_NV_MAXWELL)
real(R_P)            :: jw0(3), vw0(3), jwr(3), vwr(3), cov_bl, cov_mhd, cov_em, cov_pic

!region so3_triads
alpha = 0.61_R_P   ! oblique azimuthal rotation (~34.95 deg)
beta  = 0.43_R_P   ! oblique elevation tilt (~24.64 deg)

call amos_ode_bl_frame(alpha, beta, r_bl(:, 1),  r_bl(:, 2),  r_bl(:, 3))
call amos_ode_mhd_frame(alpha, beta, r_mhd(:, 1), r_mhd(:, 2), r_mhd(:, 3))
call amos_em_frame_3d(alpha, beta, r_em(:, 1),  r_em(:, 2),  r_em(:, 3))

orth_err = max(maxval(abs(matmul(transpose(r_bl),  r_bl)  - EYE3)), &
               maxval(abs(matmul(transpose(r_mhd), r_mhd) - EYE3)), &
               maxval(abs(matmul(transpose(r_em),  r_em)  - EYE3)))
det_err  = max(abs(det3(r_bl) - 1.0_R_P), abs(det3(r_mhd) - 1.0_R_P), abs(det3(r_em) - 1.0_R_P))
!endregion so3_triads

! 1. Tilted supersonic boundary layer (e_s = col 1, e_n = col 2, e_b = col 3)
p0           = amos_default_params()
p0%mode_id   = AMOS_BL_M2P0_SUTH_ADI
p0%re_inf    = 2500.0_R_P
p_rot        = p0
p_rot%cx     = 0.15_R_P ; p_rot%cy = -0.10_R_P ; p_rot%cz = 0.20_R_P
p_rot%alpha_rot = alpha ; p_rot%beta_rot = beta
x_loc        = [0.85_R_P, 0.045_R_P, -0.12_R_P]
x_lab        = [p_rot%cx, p_rot%cy, p_rot%cz] + matmul(r_bl, x_loc)
call amos_ode_bl_state(x_loc(1), x_loc(2), x_loc(3), p0,    q_bl0)
call amos_ode_bl_state(x_lab(1), x_lab(2), x_lab(3), p_rot, q_blr)
cov_bl = max(abs(q_blr(1) - q_bl0(1)), abs(q_blr(5) - q_bl0(5)), &
             maxval(abs(q_blr(2:4) - matmul(r_bl, q_bl0(2:4)))))

! 2. Tilted visco-resistive Becker fast-MHD shock (e_n = col 1, e_t = col 2, e_b = col 3)
p0           = amos_default_params()
p0%mode_id   = AMOS_MHD_BECKER_MF2P2_SUTH
p_rot        = p0
p_rot%cx     = -0.08_R_P ; p_rot%cy = 0.12_R_P ; p_rot%cz = -0.05_R_P
p_rot%alpha_rot = alpha  ; p_rot%beta_rot = beta
x_loc        = [0.06_R_P, -0.22_R_P, 0.17_R_P]
x_lab        = [p_rot%cx, p_rot%cy, p_rot%cz] + matmul(r_mhd, x_loc)
call amos_ode_mhd_state(x_loc(1), x_loc(2), x_loc(3), 0.0_R_P, p0,    q_mhd0)
call amos_ode_mhd_state(x_lab(1), x_lab(2), x_lab(3), 0.0_R_P, p_rot, q_mhdr)
cov_mhd = max(abs(q_mhdr(1) - q_mhd0(1)), abs(q_mhdr(5) - q_mhd0(5)), &
              maxval(abs(q_mhdr(2:4) - matmul(r_mhd, q_mhd0(2:4)))), &
              maxval(abs(q_mhdr(6:8) - matmul(r_mhd, q_mhd0(6:8)))))

! 3. Tilted off-axis circular filament loop & nonlinear cold Whistler wave
p0           = amos_default_params()
p0%geom_a    = 0.35_R_P
p0%amp       = 0.80_R_P
p0%mode_id   = AMOS_PIC_COLD_WHISTLER
p0%omega_pe  = 1.5_R_P
p0%omega_ce  = 2.3_R_P
p0%lx        = 5.0_R_P
p_rot        = p0
p_rot%alpha_rot = alpha ; p_rot%beta_rot = beta
x_loc        = [0.19_R_P, -0.14_R_P, 0.27_R_P]
x_lab        = matmul(r_em, x_loc)
call amos_em_circular_loop_ab(x_loc(1), x_loc(2), x_loc(3), p0,    a0, b0)
call amos_em_circular_loop_ab(x_lab(1), x_lab(2), x_lab(3), p_rot, ar, br)
cov_em = max(maxval(abs(ar - matmul(r_em, a0))), maxval(abs(br - matmul(r_em, b0))))

call amos_pic_whistler_state(x_loc(1), x_loc(2), x_loc(3), 0.35_R_P, p0,    qw0, jw0, vw0)
call amos_pic_whistler_state(x_lab(1), x_lab(2), x_lab(3), 0.35_R_P, p_rot, qwr, jwr, vwr)
cov_pic = max(maxval(abs(qwr(1:3) - matmul(r_em, qw0(1:3)))), &
              maxval(abs(qwr(4:6) - matmul(r_em, qw0(4:6)))), &
              maxval(abs(jwr - matmul(r_em, jw0))), maxval(abs(vwr - matmul(r_em, vw0))))

print '(A,L2)', 'SO(3) |R^T R - I| & |det(R)-1| < 1e-15 :', max(orth_err, det_err) < 1.0e-15_R_P
print '(A,L2)', 'tilted supersonic BL covariance < 1e-14:', cov_bl < 1.0e-14_R_P
print '(A,L2)', 'tilted Becker MHD covariance < 1e-14   :', cov_mhd < 1.0e-14_R_P
print '(A,L2)', 'tilted coil & Whistler covar < 1e-14   :', max(cov_em, cov_pic) < 1.0e-14_R_P

contains
   pure function det3(m) result(d)
   real(R_P), intent(in) :: m(3, 3)
   real(R_P)             :: d
   d = m(1, 1) * (m(2, 2) * m(3, 3) - m(2, 3) * m(3, 2)) - &
       m(1, 2) * (m(2, 1) * m(3, 3) - m(2, 3) * m(3, 1)) + &
       m(1, 3) * (m(2, 1) * m(3, 2) - m(2, 2) * m(3, 1))
   endfunction det3
endprogram c02_so3_tilted_triad
