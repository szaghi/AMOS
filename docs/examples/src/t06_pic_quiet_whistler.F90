!< Tutorial Chapter 6 (Stage 1): noiseless nonlinear cold Whistler orbits, two-stream, and Weibel quiet starts.
program t06_pic_quiet_whistler
!run t06_pic_quiet_whistler t06_pic_quiet_whistler
use amos, only : I4P, R_P, AMOS_TWO_PI, AMOS_NV_MAXWELL, &
                 AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL, &
                 amos_params_t, amos_default_params, &
                 amos_pic_whistler_omega, amos_pic_whistler_state, amos_pic_whistler_particle, &
                 amos_pic_two_stream_gamma, amos_pic_weibel_gamma, amos_pic_quiet_beam_particle
implicit none

call verify_nonlinear_whistler_oracle
call verify_quiet_beam_instabilities

contains
   subroutine verify_nonlinear_whistler_oracle
   real(R_P), parameter :: W8(4) = [0.8_R_P, -0.2_R_P, 4.0_R_P / 105.0_R_P, -1.0_R_P / 280.0_R_P]
   type(amos_params_t)  :: p_wh
   real(R_P)            :: k_w, omega_w, disp_res, h_fd, step_s, tc
   real(R_P)            :: q0(AMOS_NV_MAXWELL), qp(AMOS_NV_MAXWELL), qm(AMOS_NV_MAXWELL), dq_dx(6, 3), dq_dt(6)
   real(R_P)            :: j0(3), jp(3), jm(3), v0(3), vp_f(3), vm_f(3), curl_e(3), curl_b(3)
   real(R_P)            :: xp0(3), xp(3), vp(3), q_p(AMOS_NV_MAXWELL), j_p(3), v_eul(3)
   real(R_P)            :: faraday_err, ampere_err, orbit_err
   integer(I4P)         :: ax, m

   !region whistler_setup
   p_wh           = amos_default_params()
   p_wh%mode_id   = AMOS_PIC_COLD_WHISTLER
   p_wh%amp       = 0.85_R_P          ! finite wave amplitude B_w / B_0 = 0.85
   p_wh%q_charge  = -1.0_R_P
   p_wh%m_mass    = 1.0_R_P
   p_wh%omega_pe  = 1.6_R_P
   p_wh%omega_ce  = 2.4_R_P
   p_wh%lx        = 2.0_R_P * AMOS_TWO_PI
   p_wh%alpha_rot = 0.45_R_P
   p_wh%beta_rot  = 0.60_R_P

   k_w = AMOS_TWO_PI / p_wh%lx
   call amos_pic_whistler_omega(k_w, p_wh, omega_w, disp_res)

   xp0 = [0.25_R_P, -0.15_R_P, 0.35_R_P]
   tc  = 0.80_R_P
   call amos_pic_whistler_particle(xp0, tc, p_wh, xp, vp)
   call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc, p_wh, q_p, j_p, v_eul)
   orbit_err = maxval(abs(vp - v_eul))
   !endregion whistler_setup

   h_fd  = 2.5e-2_R_P
   call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc, p_wh, q0, j0, v0)
   dq_dx = 0.0_R_P
   do ax = 1_I4P, 3_I4P
      do m = 1_I4P, 4_I4P
         step_s = real(m, R_P) * h_fd
         if (ax == 1_I4P) then
            call amos_pic_whistler_state(xp(1) + step_s, xp(2), xp(3), tc, p_wh, qp, jp, vp_f)
            call amos_pic_whistler_state(xp(1) - step_s, xp(2), xp(3), tc, p_wh, qm, jm, vm_f)
         elseif (ax == 2_I4P) then
            call amos_pic_whistler_state(xp(1), xp(2) + step_s, xp(3), tc, p_wh, qp, jp, vp_f)
            call amos_pic_whistler_state(xp(1), xp(2) - step_s, xp(3), tc, p_wh, qm, jm, vm_f)
         else
            call amos_pic_whistler_state(xp(1), xp(2), xp(3) + step_s, tc, p_wh, qp, jp, vp_f)
            call amos_pic_whistler_state(xp(1), xp(2), xp(3) - step_s, tc, p_wh, qm, jm, vm_f)
         endif
         dq_dx(:, ax) = dq_dx(:, ax) + W8(m) * (qp - qm) / h_fd
      enddo
   enddo
   dq_dt = 0.0_R_P
   do m = 1_I4P, 4_I4P
      step_s = real(m, R_P) * h_fd
      call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc + step_s, p_wh, qp, jp, vp_f)
      call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc - step_s, p_wh, qm, jm, vm_f)
      dq_dt = dq_dt + W8(m) * (qp - qm) / h_fd
   enddo
   curl_e      = [(dq_dx(3, 2) - dq_dx(2, 3)) / p_wh%eps0, &
                  (dq_dx(1, 3) - dq_dx(3, 1)) / p_wh%eps0, &
                  (dq_dx(2, 1) - dq_dx(1, 2)) / p_wh%eps0]
   curl_b      = [dq_dx(6, 2) - dq_dx(5, 3), dq_dx(4, 3) - dq_dx(6, 1), dq_dx(5, 1) - dq_dx(4, 2)]
   faraday_err = maxval(abs(dq_dt(4:6) + curl_e))
   ampere_err  = maxval(abs(curl_b - p_wh%mu0_em * dq_dt(1:3) - p_wh%mu0_em * j0))
   if (sum(abs(j_p)) + sum(abs(v0)) < 0.0_R_P) error stop 'unreachable'

   print '(A,F8.5,A,L2)', 'Whistler omega / omega_ce             :', omega_w / p_wh%omega_ce, &
                          '   cubic residual < 2e-15 :', disp_res < 2.0e-15_R_P
   print '(A,L2)',        'nonlinear Bw=0.85*B0 Maxwell < 1e-14  :', max(faraday_err, ampere_err) < 1.0e-14_R_P
   print '(A,L2)',        'Lagrangian sinc orbit == v_Eul < 1e-14:', orbit_err < 1.0e-14_R_P
   endsubroutine verify_nonlinear_whistler_oracle

   subroutine verify_quiet_beam_instabilities
   type(amos_params_t) :: p_ts, p_wb
   real(R_P)           :: gamma_ts, gamma_wb, res_ts, res_wb
   real(R_P)           :: x_u(3), xp_p(3), vp_p(3), xp_m(3), vp_m(3), eig_err

   !region quiet_beams
   p_ts          = amos_default_params()
   p_ts%mode_id  = AMOS_PIC_COLD_TWO_STREAM
   p_ts%omega_pe = 1.5_R_P
   p_ts%mach_inf = 0.40_R_P
   p_ts%lx       = 6.0_R_P
   p_ts%amp      = 1.0e-3_R_P
   call amos_pic_two_stream_gamma(AMOS_TWO_PI / p_ts%lx, p_ts, gamma_ts, res_ts)

   p_wb          = p_ts
   p_wb%mode_id  = AMOS_PIC_COLD_WEIBEL
   p_wb%mach_inf = 0.30_R_P
   x_u           = [0.1_R_P, 0.2_R_P, 0.3_R_P]
   call amos_pic_weibel_gamma(AMOS_TWO_PI / p_wb%lx, p_wb, gamma_wb, res_wb)
   call amos_pic_quiet_beam_particle(x_u, +1_I4P, 0.0_R_P, p_wb, xp_p, vp_p)
   call amos_pic_quiet_beam_particle(x_u, -1_I4P, 0.0_R_P, p_wb, xp_m, vp_m)
   !endregion quiet_beams

   eig_err = maxval(abs((vp_p + vp_m) - gamma_wb * (xp_p + xp_m - 2.0_R_P * x_u)))
   print '(A,F8.5,A,F8.5)', 'two-stream gamma :', gamma_ts, '   Weibel gamma :', gamma_wb
   print '(A,L2)',          'quiet-start drift cancel & eig < 1e-14:', &
         max(res_ts, res_wb) < 2.0e-15_R_P .and. eig_err < 1.0e-14_R_P
   endsubroutine verify_quiet_beam_instabilities
endprogram t06_pic_quiet_whistler
