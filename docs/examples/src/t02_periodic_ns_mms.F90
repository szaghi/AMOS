!< Tutorial Chapter 2: 3-D periodic compressible Navier-Stokes MMS spatial convergence and SSP-RK3 stage injection.
program t02_periodic_ns_mms
!run t02_periodic_ns_mms t02_periodic_ns_mms
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &
                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_viscosity, amos_mms_ns_periodic_primitive, &
                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source
implicit none

call sweep_spatial_ns_operator
call compare_rk3_stage_injection

contains
   pure function wrap_idx(idx, n) result(iw)
   integer(I4P), intent(in) :: idx, n
   integer(I4P)             :: iw
   iw = modulo(idx - 1_I4P, n) + 1_I4P
   endfunction wrap_idx

   subroutine eval_ns_fd4_max_err(n, visc_law, max_err)
   !< Compute 4th-order central spatial flux divergence + exact dQ/dt on [0, L]^3 and compare against S_MMS.
   integer(I4P), intent(in)  :: n, visc_law
   real(R_P),    intent(out) :: max_err
   type(amos_params_t)       :: params
   real(R_P), allocatable    :: u_f(:,:,:,:), temp_f(:,:,:), p_f(:,:,:), rho_f(:,:,:)
   real(R_P), allocatable    :: fx(:,:,:,:), fy(:,:,:,:), fz(:,:,:,:)
   real(R_P)                 :: dx, dy, dz, t0, dt_fd, cp_pr, mu_v, dmu_v, div_u
   real(R_P)                 :: du_dx(3), du_dy(3), du_dz(3), dt_dx, dt_dy, dt_dz
   real(R_P)                 :: tau(3, 3), u_loc(3), e_tot, q_m2(5), q_m1(5), q_p1(5), q_p2(5)
   real(R_P)                 :: dq_dt(5), div_f(5), s_mms(5), x, y, z
   integer(I4P)              :: i, j, k, im2, im1, ip1, ip2, jm2, jm1, jp1, jp2, km2, km1, kp1, kp2

   !region ns_params
   params           = amos_default_params()
   params%visc_law  = visc_law
   params%mu0_visc  = 2.0e-2_R_P
   params%zeta_bulk = 4.0e-3_R_P
   params%amp       = 0.10_R_P
   !endregion ns_params

   dx    = params%lx / real(n, R_P)
   dy    = params%ly / real(n, R_P)
   dz    = params%lz / real(n, R_P)
   t0    = 0.18_R_P
   dt_fd = 1.0e-4_R_P
   cp_pr = (params%gamma * params%r_gas / (params%gamma - 1.0_R_P)) / params%prandtl

   allocate(u_f(3, n, n, n), temp_f(n, n, n), p_f(n, n, n), rho_f(n, n, n))
   allocate(fx(AMOS_NV_NS, n, n, n), fy(AMOS_NV_NS, n, n, n), fz(AMOS_NV_NS, n, n, n))

   do k = 1_I4P, n
      z = (real(k - 1_I4P, R_P)) * dz
      do j = 1_I4P, n
         y = (real(j - 1_I4P, R_P)) * dy
         do i = 1_I4P, n
            x = (real(i - 1_I4P, R_P)) * dx
            call amos_mms_ns_periodic_primitive(x=x, y=y, z=z, t=t0, params=params, &
                                                rho=rho_f(i, j, k), u=u_f(1, i, j, k), &
                                                v=u_f(2, i, j, k), w=u_f(3, i, j, k), &
                                                p=p_f(i, j, k), temp=temp_f(i, j, k))
         enddo
      enddo
   enddo

   do k = 1_I4P, n
      km2 = wrap_idx(k - 2_I4P, n) ; km1 = wrap_idx(k - 1_I4P, n)
      kp1 = wrap_idx(k + 1_I4P, n) ; kp2 = wrap_idx(k + 2_I4P, n)
      do j = 1_I4P, n
         jm2 = wrap_idx(j - 2_I4P, n) ; jm1 = wrap_idx(j - 1_I4P, n)
         jp1 = wrap_idx(j + 1_I4P, n) ; jp2 = wrap_idx(j + 2_I4P, n)
         do i = 1_I4P, n
            im2 = wrap_idx(i - 2_I4P, n) ; im1 = wrap_idx(i - 1_I4P, n)
            ip1 = wrap_idx(i + 1_I4P, n) ; ip2 = wrap_idx(i + 2_I4P, n)

            du_dx = (u_f(:, im2, j, k) - 8.0_R_P * u_f(:, im1, j, k) + &
                     8.0_R_P * u_f(:, ip1, j, k) - u_f(:, ip2, j, k)) / (12.0_R_P * dx)
            du_dy = (u_f(:, i, jm2, k) - 8.0_R_P * u_f(:, i, jm1, k) + &
                     8.0_R_P * u_f(:, i, jp1, k) - u_f(:, i, jp2, k)) / (12.0_R_P * dy)
            du_dz = (u_f(:, i, j, km2) - 8.0_R_P * u_f(:, i, j, km1) + &
                     8.0_R_P * u_f(:, i, j, kp1) - u_f(:, i, j, kp2)) / (12.0_R_P * dz)
            dt_dx = (temp_f(im2, j, k) - 8.0_R_P * temp_f(im1, j, k) + &
                     8.0_R_P * temp_f(ip1, j, k) - temp_f(ip2, j, k)) / (12.0_R_P * dx)
            dt_dy = (temp_f(i, jm2, k) - 8.0_R_P * temp_f(i, jm1, k) + &
                     8.0_R_P * temp_f(i, jp1, k) - temp_f(i, jp2, k)) / (12.0_R_P * dy)
            dt_dz = (temp_f(i, j, km2) - 8.0_R_P * temp_f(i, j, km1) + &
                     8.0_R_P * temp_f(i, j, kp1) - temp_f(i, j, kp2)) / (12.0_R_P * dz)

            call amos_mms_ns_viscosity(temp=temp_f(i, j, k), params=params, mu_val=mu_v, dmu_dt=dmu_v)
            div_u       = du_dx(1) + du_dy(2) + du_dz(3)
            tau(1, 1)   = mu_v * (2.0_R_P * du_dx(1) - (2.0_R_P / 3.0_R_P) * div_u) + params%zeta_bulk * div_u
            tau(2, 2)   = mu_v * (2.0_R_P * du_dy(2) - (2.0_R_P / 3.0_R_P) * div_u) + params%zeta_bulk * div_u
            tau(3, 3)   = mu_v * (2.0_R_P * du_dz(3) - (2.0_R_P / 3.0_R_P) * div_u) + params%zeta_bulk * div_u
            tau(1, 2)   = mu_v * (du_dx(2) + du_dy(1)) ; tau(2, 1) = tau(1, 2)
            tau(1, 3)   = mu_v * (du_dx(3) + du_dz(1)) ; tau(3, 1) = tau(1, 3)
            tau(2, 3)   = mu_v * (du_dy(3) + du_dz(2)) ; tau(3, 2) = tau(2, 3)

            u_loc = u_f(:, i, j, k)
            e_tot = p_f(i, j, k) / (params%gamma - 1.0_R_P) + 0.5_R_P * rho_f(i, j, k) * sum(u_loc * u_loc)

            fx(AMOS_IQ_R,  i, j, k) = rho_f(i, j, k) * u_loc(1)
            fx(AMOS_IQ_RU, i, j, k) = rho_f(i, j, k) * u_loc(1) * u_loc(1) + p_f(i, j, k) - tau(1, 1)
            fx(AMOS_IQ_RV, i, j, k) = rho_f(i, j, k) * u_loc(1) * u_loc(2) - tau(1, 2)
            fx(AMOS_IQ_RW, i, j, k) = rho_f(i, j, k) * u_loc(1) * u_loc(3) - tau(1, 3)
            fx(AMOS_IQ_RE, i, j, k) = (e_tot + p_f(i, j, k)) * u_loc(1) - sum(tau(1, :) * u_loc) - mu_v * cp_pr * dt_dx

            fy(AMOS_IQ_R,  i, j, k) = rho_f(i, j, k) * u_loc(2)
            fy(AMOS_IQ_RU, i, j, k) = rho_f(i, j, k) * u_loc(2) * u_loc(1) - tau(2, 1)
            fy(AMOS_IQ_RV, i, j, k) = rho_f(i, j, k) * u_loc(2) * u_loc(2) + p_f(i, j, k) - tau(2, 2)
            fy(AMOS_IQ_RW, i, j, k) = rho_f(i, j, k) * u_loc(2) * u_loc(3) - tau(2, 3)
            fy(AMOS_IQ_RE, i, j, k) = (e_tot + p_f(i, j, k)) * u_loc(2) - sum(tau(2, :) * u_loc) - mu_v * cp_pr * dt_dy

            fz(AMOS_IQ_R,  i, j, k) = rho_f(i, j, k) * u_loc(3)
            fz(AMOS_IQ_RU, i, j, k) = rho_f(i, j, k) * u_loc(3) * u_loc(1) - tau(3, 1)
            fz(AMOS_IQ_RV, i, j, k) = rho_f(i, j, k) * u_loc(3) * u_loc(2) - tau(3, 2)
            fz(AMOS_IQ_RW, i, j, k) = rho_f(i, j, k) * u_loc(3) * u_loc(3) + p_f(i, j, k) - tau(3, 3)
            fz(AMOS_IQ_RE, i, j, k) = (e_tot + p_f(i, j, k)) * u_loc(3) - sum(tau(3, :) * u_loc) - mu_v * cp_pr * dt_dz
         enddo
      enddo
   enddo

   max_err = 0.0_R_P
   do k = 1_I4P, n
      z   = real(k - 1_I4P, R_P) * dz
      km2 = wrap_idx(k - 2_I4P, n) ; km1 = wrap_idx(k - 1_I4P, n)
      kp1 = wrap_idx(k + 1_I4P, n) ; kp2 = wrap_idx(k + 2_I4P, n)
      do j = 1_I4P, n
         y   = real(j - 1_I4P, R_P) * dy
         jm2 = wrap_idx(j - 2_I4P, n) ; jm1 = wrap_idx(j - 1_I4P, n)
         jp1 = wrap_idx(j + 1_I4P, n) ; jp2 = wrap_idx(j + 2_I4P, n)
         do i = 1_I4P, n
            x   = real(i - 1_I4P, R_P) * dx
            im2 = wrap_idx(i - 2_I4P, n) ; im1 = wrap_idx(i - 1_I4P, n)
            ip1 = wrap_idx(i + 1_I4P, n) ; ip2 = wrap_idx(i + 2_I4P, n)

            div_f = (fx(:, im2, j, k) - 8.0_R_P * fx(:, im1, j, k) + &
                     8.0_R_P * fx(:, ip1, j, k) - fx(:, ip2, j, k)) / (12.0_R_P * dx) + &
                    (fy(:, i, jm2, k) - 8.0_R_P * fy(:, i, jm1, k) + &
                     8.0_R_P * fy(:, i, jp1, k) - fy(:, i, jp2, k)) / (12.0_R_P * dy) + &
                    (fz(:, i, j, km2) - 8.0_R_P * fz(:, i, j, km1) + &
                     8.0_R_P * fz(:, i, j, kp1) - fz(:, i, j, kp2)) / (12.0_R_P * dz)

            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 - 2.0_R_P * dt_fd, params=params, q=q_m2)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 - dt_fd,           params=params, q=q_m1)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 + dt_fd,           params=params, q=q_p1)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 + 2.0_R_P * dt_fd, params=params, q=q_p2)
            dq_dt = (q_m2 - 8.0_R_P * q_m1 + 8.0_R_P * q_p1 - q_p2) / (12.0_R_P * dt_fd)

            call amos_mms_ns_periodic_source(x=x, y=y, z=z, t=t0, params=params, s=s_mms)
            max_err = max(max_err, maxval(abs((dq_dt + div_f) - s_mms)))
         enddo
      enddo
   enddo
   if (dmu_v < -1.0e30_R_P) max_err = -1.0_R_P
   deallocate(u_f, temp_f, p_f, rho_f, fx, fy, fz)
   endsubroutine eval_ns_fd4_max_err

   subroutine sweep_spatial_ns_operator
   integer(I4P), parameter :: GRIDS(3) = [12_I4P, 24_I4P, 48_I4P]
   real(R_P)               :: e_const(3), e_suth(3), e_pow(3)
   integer(I4P)            :: ig

   do ig = 1_I4P, 3_I4P
      call eval_ns_fd4_max_err(GRIDS(ig), AMOS_VISC_CONSTANT,   e_const(ig))
      call eval_ns_fd4_max_err(GRIDS(ig), AMOS_VISC_SUTHERLAND, e_suth(ig))
      call eval_ns_fd4_max_err(GRIDS(ig), AMOS_VISC_POWER,      e_pow(ig))
   enddo
   print '(A)', '  mesh   Sutherland residual   const order   Suth order   power order'
   print '(I4,A,ES18.2,A)', GRIDS(1), '^3', e_suth(1), '            --           --            --'
   do ig = 2_I4P, 3_I4P
      print '(I4,A,ES18.2,F14.2,F13.2,F14.2)', GRIDS(ig), '^3', e_suth(ig), &
            log(e_const(ig - 1) / e_const(ig)) / log(2.0_R_P), &
            log(e_suth(ig - 1)  / e_suth(ig))  / log(2.0_R_P), &
            log(e_pow(ig - 1)   / e_pow(ig))   / log(2.0_R_P)
   enddo
   endsubroutine sweep_spatial_ns_operator

   subroutine compare_rk3_stage_injection
   !< Advance dQ/dt + lambda * Q = dQ_mms/dt + lambda * Q_mms over [0, T] with stage-time vs frozen-time sources.
   type(amos_params_t) :: params
   real(R_P)           :: q_stage(5), q_froz(5), q1(5), q2(5), q_ex(5)
   real(R_P)           :: rhs0(5), rhs1(5), rhs2(5), s0(5), s1(5), s2(5)
   real(R_P)           :: xp, yp, zp, t_n, dt, lam, err_st_prev, err_fr_prev, err_st, err_fr
   integer(I4P)        :: ir, n_steps, istep

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   xp              = 0.31_R_P
   yp              = 0.47_R_P
   zp              = 0.63_R_P
   lam             = 1.5_R_P
   err_st_prev     = 0.0_R_P
   err_fr_prev     = 0.0_R_P

   print '(A)', '  steps   SSP-RK3 stage-time order   frozen-source order'
   do ir = 1_I4P, 3_I4P
      n_steps = 10_I4P * (2_I4P**(ir - 1_I4P))
      dt      = 0.20_R_P / real(n_steps, R_P)
      call amos_mms_ns_periodic_state(x=xp, y=yp, z=zp, t=0.0_R_P, params=params, q=q_stage)
      q_froz = q_stage
      do istep = 1_I4P, n_steps
         t_n = real(istep - 1_I4P, R_P) * dt
         !region ssp_rk3_stages
         call exact_linear_source(xp, yp, zp, t_n,               lam, params, s0)
         call exact_linear_source(xp, yp, zp, t_n + dt,          lam, params, s1)
         call exact_linear_source(xp, yp, zp, t_n + 0.5_R_P * dt, lam, params, s2)

         rhs0    = -lam * q_stage + s0
         q1      = q_stage + dt * rhs0
         rhs1    = -lam * q1 + s1
         q2      = 0.75_R_P * q_stage + 0.25_R_P * (q1 + dt * rhs1)
         rhs2    = -lam * q2 + s2
         q_stage = (1.0_R_P / 3.0_R_P) * q_stage + (2.0_R_P / 3.0_R_P) * (q2 + dt * rhs2)
         !endregion ssp_rk3_stages

         rhs0   = -lam * q_froz + s0
         q1     = q_froz + dt * rhs0
         rhs1   = -lam * q1 + s0
         q2     = 0.75_R_P * q_froz + 0.25_R_P * (q1 + dt * rhs1)
         rhs2   = -lam * q2 + s0
         q_froz = (1.0_R_P / 3.0_R_P) * q_froz + (2.0_R_P / 3.0_R_P) * (q2 + dt * rhs2)
      enddo
      call amos_mms_ns_periodic_state(x=xp, y=yp, z=zp, t=0.20_R_P, params=params, q=q_ex)
      err_st = maxval(abs(q_stage - q_ex))
      err_fr = maxval(abs(q_froz  - q_ex))
      if (ir > 1_I4P) then
         print '(I7,F27.2,F22.2)', n_steps, &
               log(err_st_prev / err_st) / log(2.0_R_P), &
               log(err_fr_prev / err_fr) / log(2.0_R_P)
      endif
      err_st_prev = err_st
      err_fr_prev = err_fr
   enddo
   endsubroutine compare_rk3_stage_injection

   subroutine exact_linear_source(x, y, z, t, lam, params, s_lin)
   real(R_P),           intent(in)  :: x, y, z, t, lam
   type(amos_params_t), intent(in)  :: params
   real(R_P),           intent(out) :: s_lin(5)
   real(R_P)                        :: q0(5), qm2(5), qm1(5), qp1(5), qp2(5), h_t
   h_t = 1.0e-5_R_P
   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t,               params=params, q=q0)
   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t - 2.0_R_P*h_t, params=params, q=qm2)
   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t - h_t,         params=params, q=qm1)
   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t + h_t,         params=params, q=qp1)
   call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t + 2.0_R_P*h_t, params=params, q=qp2)
   s_lin = (qm2 - 8.0_R_P * qm1 + 8.0_R_P * qp1 - qp2) / (12.0_R_P * h_t) + lam * q0
   endsubroutine exact_linear_source
endprogram t02_periodic_ns_mms
