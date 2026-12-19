!< Cookbook Recipe 2: FV Gauss-4 stage-time source injection vs midpoint and frozen-stage bugs in SSP-RK(3,3).
program c01_rk_stage_fv
!run c01_rk_stage_fv c01_rk_stage_fv
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source, &
                 amos_mms_ns_periodic_cell_avg
implicit none

call compare_fv_vs_midpoint_spatial_floor
call compare_rk3_fv_stage_times

contains
   subroutine compare_fv_vs_midpoint_spatial_floor
   !< Compare Gauss-4 cell-averaged state/source against cell-center midpoint evaluation on a coarse h = 1/8 cell.
   type(amos_params_t) :: params
   real(R_P)           :: q_avg(AMOS_NV_NS), s_avg(AMOS_NV_NS), q_mid(AMOS_NV_NS), s_mid(AMOS_NV_NS)
   real(R_P)           :: q_fine(AMOS_NV_NS), s_fine(AMOS_NV_NS), q_sub(AMOS_NV_NS), s_sub(AMOS_NV_NS)
   real(R_P)           :: h, hs, xc, yc, zc, xs, ys, zs, t0, err_gl4, err_mid
   integer(I4P)        :: i, j, k, nsub

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   params%amp      = 0.15_R_P
   h               = 0.0625_R_P
   xc              = 0.3125_R_P
   yc              = 0.4375_R_P
   zc              = 0.5625_R_P
   t0              = 0.15_R_P

   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t0, params, q_avg, s_avg)
   call amos_mms_ns_periodic_state(xc, yc, zc, t0, params, q_mid)
   call amos_mms_ns_periodic_source(xc, yc, zc, t0, params, s_mid)

   ! Reference integral via 4x4x4 sub-cell Gauss-4 composite rule (h/4 -> 4^8 = 65536x smaller error)
   nsub   = 4_I4P
   hs     = h / real(nsub, R_P)
   q_fine = 0.0_R_P
   s_fine = 0.0_R_P
   do k = 1_I4P, nsub
      zs = (zc - 0.5_R_P * h) + (real(k, R_P) - 0.5_R_P) * hs
      do j = 1_I4P, nsub
         ys = (yc - 0.5_R_P * h) + (real(j, R_P) - 0.5_R_P) * hs
         do i = 1_I4P, nsub
            xs = (xc - 0.5_R_P * h) + (real(i, R_P) - 0.5_R_P) * hs
            call amos_mms_ns_periodic_cell_avg(xs, ys, zs, hs, hs, hs, t0, params, q_sub, s_sub)
            q_fine = q_fine + q_sub
            s_fine = s_fine + s_sub
         enddo
      enddo
   enddo
   q_fine  = q_fine / real(nsub * nsub * nsub, R_P)
   s_fine  = s_fine / real(nsub * nsub * nsub, R_P)
   err_gl4 = max(maxval(abs(q_avg - q_fine)), maxval(abs(s_avg - s_fine)))
   err_mid = max(maxval(abs(q_mid - q_fine)), maxval(abs(s_mid - s_fine)))

   print '(A,L2)', 'FV Gauss-4 cell_avg error < 1e-10 at h=1/16:', err_gl4 < 1.0e-10_R_P
   print '(A,L2)', 'midpoint O(h^2) bias > 1e5 * Gauss-4 error :', err_mid > 1.0e5_R_P * err_gl4
   endsubroutine compare_fv_vs_midpoint_spatial_floor

   subroutine compare_rk3_fv_stage_times
   !< Evolve cell-averaged dQ_bar/dt + lam * Q_bar = S_bar(t) with SSP-RK(3,3) stage-time vs frozen-time cell averages.
   type(amos_params_t) :: params
   real(R_P)           :: q_st(AMOS_NV_NS), q_fr(AMOS_NV_NS), q1(AMOS_NV_NS), q2(AMOS_NV_NS), q_ex(AMOS_NV_NS)
   real(R_P)           :: s_dummy(AMOS_NV_NS), b0(AMOS_NV_NS), b1(AMOS_NV_NS), b2(AMOS_NV_NS)
   real(R_P)           :: xc, yc, zc, h, lam, dt, t_n, err_st_prev, err_fr_prev, err_st, err_fr, p_st, p_fr
   integer(I4P)        :: ir, n_steps, istep

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   xc              = 0.25_R_P
   yc              = 0.35_R_P
   zc              = 0.45_R_P
   h               = 0.10_R_P
   lam             = 1.8_R_P
   err_st_prev     = 0.0_R_P
   err_fr_prev     = 0.0_R_P
   p_st            = 0.0_R_P
   p_fr            = 0.0_R_P

   do ir = 1_I4P, 3_I4P
      n_steps = 12_I4P * (2_I4P**(ir - 1_I4P))
      dt      = 0.24_R_P / real(n_steps, R_P)
      call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, 0.0_R_P, params, q_st, s_dummy)
      q_fr = q_st

      do istep = 1_I4P, n_steps
         t_n = real(istep - 1_I4P, R_P) * dt
         !region fv_rk3_stages
         ! Shu-Osher SSP-RK(3,3) abscissae: c_1 = 0, c_2 = 1, c_3 = 1/2
         call fv_cell_avg_forcing(xc, yc, zc, h, t_n,               lam, params, b0)
         call fv_cell_avg_forcing(xc, yc, zc, h, t_n + dt,          lam, params, b1)
         call fv_cell_avg_forcing(xc, yc, zc, h, t_n + 0.5_R_P * dt, lam, params, b2)

         q1   = q_st + dt * (-lam * q_st + b0)
         q2   = 0.75_R_P * q_st + 0.25_R_P * (q1 + dt * (-lam * q1 + b1))
         q_st = (1.0_R_P / 3.0_R_P) * q_st + (2.0_R_P / 3.0_R_P) * (q2 + dt * (-lam * q2 + b2))
         !endregion fv_rk3_stages

         q1   = q_fr + dt * (-lam * q_fr + b0)
         q2   = 0.75_R_P * q_fr + 0.25_R_P * (q1 + dt * (-lam * q1 + b0))
         q_fr = (1.0_R_P / 3.0_R_P) * q_fr + (2.0_R_P / 3.0_R_P) * (q2 + dt * (-lam * q2 + b0))
      enddo

      call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, 0.24_R_P, params, q_ex, s_dummy)
      err_st = maxval(abs(q_st - q_ex))
      err_fr = maxval(abs(q_fr - q_ex))
      if (ir > 1_I4P) then
         p_st = log(err_st_prev / err_st) / log(2.0_R_P)
         p_fr = log(err_fr_prev / err_fr) / log(2.0_R_P)
      endif
      err_st_prev = err_st
      err_fr_prev = err_fr
   enddo

   print '(A,F6.2,A,F6.2)', 'SSP-RK3 FV stage-time order :', p_st, '   frozen-stage order :', p_fr
   print '(A,L2)',          'stage-time recovers O(dt^3) :', abs(p_st - 3.0_R_P) < 0.03_R_P .and. p_fr < 1.15_R_P
   endsubroutine compare_rk3_fv_stage_times

   subroutine fv_cell_avg_forcing(xc, yc, zc, h, t, lam, params, b_bar)
   real(R_P),           intent(in)  :: xc, yc, zc, h, t, lam
   type(amos_params_t), intent(in)  :: params
   real(R_P),           intent(out) :: b_bar(AMOS_NV_NS)
   real(R_P)                        :: q0(5), qm2(5), qm1(5), qp1(5), qp2(5), sd(5), ht
   ht = 1.0e-5_R_P
   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t,                params, q0,  sd)
   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t - 2.0_R_P * ht, params, qm2, sd)
   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t - ht,           params, qm1, sd)
   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t + ht,           params, qp1, sd)
   call amos_mms_ns_periodic_cell_avg(xc, yc, zc, h, h, h, t + 2.0_R_P * ht, params, qp2, sd)
   b_bar = (qm2 - 8.0_R_P * qm1 + 8.0_R_P * qp1 - qp2) / (12.0_R_P * ht) + lam * q0 + 0.0_R_P * sd
   endsubroutine fv_cell_avg_forcing
endprogram c01_rk_stage_fv
