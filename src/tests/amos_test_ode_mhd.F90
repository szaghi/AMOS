!< AMOS test: Clenshaw 3-D-rotated visco-resistive Becker MHD shock and Chebyshev tearing eigenmodes (`amos_ode_mhd`).
program amos_test_ode_mhd
!< Verify SO(3) frame rotation, exact MHD Rankine-Hugoniot jumps (`<= 1e-14`), rotational vector covariance of `(u, B)`,
!< Harris-sheet Ohmic equilibrium source, and OpenACC GPU offload parity across all 6 presets.
use amos, only : I4P, R_P, AMOS_NV_MHD, AMOS_NV_MHD_GLM, &
                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &
                 AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, &
                 AMOS_ODE_MHD_N_MODES, &
                 AMOS_MHD_BECKER_MF2P0_CONST, AMOS_MHD_BECKER_MF2P2_SUTH, AMOS_MHD_BECKER_MF2P5_POW, &
                 AMOS_MHD_TEARING_S100_K0P5, AMOS_MHD_TEARING_S200_K0P5, AMOS_MHD_TEARING_S100_GUIDE, &
                 amos_params_t, amos_default_params, &
                 amos_ode_mhd_frame, amos_ode_mhd_metadata, amos_ode_mhd_shock_jumps, &
                 amos_ode_mhd_tearing_eq_source, amos_ode_mhd_primitive, amos_ode_mhd_state, &
                 amos_ode_mhd_cell_avg
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_ROUND = 5.0e-5_R_P
real(R_P), parameter :: TOL_RH    = 1.0e-4_R_P
real(R_P), parameter :: TOL_FD    = 2.0e-2_R_P
real(R_P), parameter :: TOL_GPU   = 5.0e-5_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_ROUND = 1.0e-13_R_P
real(R_P), parameter :: TOL_RH    = 1.0e-13_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-9_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-30_R_P
#else
real(R_P), parameter :: TOL_ROUND = 5.0e-14_R_P
real(R_P), parameter :: TOL_RH    = 1.0e-14_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-8_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-14_R_P
#endif

call check_frame_and_rankine_hugoniot
call check_3d_rotation_covariance
call check_tearing_eq_source_and_growth
call check_cell_avg_gpu_offload

print '(A)', 'amos_test_ode_mhd: ok'

contains
   pure function flux_1d_mhd(gamma_v, q) result(f)
   !< Compute 8-component 1-D inviscid MHD flux `F_1(Q)` matching `ruth_mhd_flux`.
   real(R_P), intent(in) :: gamma_v
   real(R_P), intent(in) :: q(AMOS_NV_MHD)
   real(R_P)             :: f(AMOS_NV_MHD)
   real(R_P)             :: rho, u, v, w, bx, by, bz, pb, p, pt, ub

   rho = q(AMOS_IQ_R)
   u   = q(AMOS_IQ_RU) / rho
   v   = q(AMOS_IQ_RV) / rho
   w   = q(AMOS_IQ_RW) / rho
   bx  = q(AMOS_IQ_BX)
   by  = q(AMOS_IQ_BY)
   bz  = q(AMOS_IQ_BZ)
   pb  = 0.5_R_P * (bx * bx + by * by + bz * bz)
   p   = (gamma_v - 1.0_R_P) * (q(AMOS_IQ_RE) - 0.5_R_P * rho * (u * u + v * v + w * w) - pb)
   pt  = p + pb
   ub  = u * bx + v * by + w * bz

   f(AMOS_IQ_R)  = rho * u
   f(AMOS_IQ_RU) = rho * u * u + pt - bx * bx
   f(AMOS_IQ_RV) = rho * u * v - bx * by
   f(AMOS_IQ_RW) = rho * u * w - bx * bz
   f(AMOS_IQ_RE) = (q(AMOS_IQ_RE) + pt) * u - ub * bx
   f(AMOS_IQ_BX) = 0.0_R_P
   f(AMOS_IQ_BY) = by * u - v * bx
   f(AMOS_IQ_BZ) = bz * u - w * bx
   endfunction flux_1d_mhd

   subroutine check_frame_and_rankine_hugoniot
   !< Verify SO(3) frame orthonormality and exact MHD Rankine-Hugoniot jumps across all 3 Becker presets.
   type(amos_params_t) :: params
   real(R_P)           :: e_n(3), e_t(3), e_b(3), cr(3)
   real(R_P)           :: ql(AMOS_NV_MHD), qr(AMOS_NV_MHD), fl(AMOS_NV_MHD), fr(AMOS_NV_MHD)
   real(R_P)           :: q_far_l(AMOS_NV_MHD_GLM), q_far_r(AMOS_NV_MHD_GLM)
   real(R_P)           :: gamma_mhd, mu0, eta, pr, gr, kw
   logical             :: is_tear
   integer(I4P)        :: m

   call amos_ode_mhd_frame(alpha=0.57_R_P, beta=-0.39_R_P, e_n=e_n, e_t=e_t, e_b=e_b)
   if (abs(sum(e_n * e_n) - 1.0_R_P) > TOL_ROUND) error stop 'e_n not unit'
   if (abs(sum(e_t * e_t) - 1.0_R_P) > TOL_ROUND) error stop 'e_t not unit'
   if (abs(sum(e_b * e_b) - 1.0_R_P) > TOL_ROUND) error stop 'e_b not unit'
   if (abs(sum(e_n * e_t)) > TOL_ROUND) error stop 'e_n . e_t /= 0'
   cr = [e_n(2) * e_t(3) - e_n(3) * e_t(2), &
         e_n(3) * e_t(1) - e_n(1) * e_t(3), &
         e_n(1) * e_t(2) - e_n(2) * e_t(1)]
   if (maxval(abs(cr - e_b)) > TOL_ROUND) error stop 'e_n x e_t /= e_b'

   params = amos_default_params()
   do m = AMOS_MHD_BECKER_MF2P0_CONST, AMOS_MHD_BECKER_MF2P5_POW
      call amos_ode_mhd_metadata(mode_id=m, is_tearing=is_tear, gamma_mhd=gamma_mhd, mu0=mu0, eta=eta, &
                                 prandtl=pr, growth_rate=gr, k_tear=kw)
      if (is_tear) error stop 'Becker mode misflagged as tearing'
      call amos_ode_mhd_shock_jumps(mode_id=m, q_left=ql, q_right=qr)
      fl = flux_1d_mhd(gamma_mhd, ql)
      fr = flux_1d_mhd(gamma_mhd, qr)
      if (maxval(abs(fr - fl)) > TOL_RH) error stop 'Rankine-Hugoniot jump residual exceeded tolerance'

      params%mode_id = m
      call amos_ode_mhd_state(x=-2.5_R_P, y=0.0_R_P, z=0.0_R_P, t=0.0_R_P, params=params, q=q_far_l)
      call amos_ode_mhd_state(x=2.5_R_P,  y=0.0_R_P, z=0.0_R_P, t=0.0_R_P, params=params, q=q_far_r)
      if (maxval(abs(q_far_l(1:AMOS_NV_MHD) - ql)) > TOL_ROUND) error stop 'upstream Clenshaw /= q_left'
      if (maxval(abs(q_far_r(1:AMOS_NV_MHD) - qr)) > TOL_ROUND) error stop 'downstream Clenshaw /= q_right'
   enddo
   endsubroutine check_frame_and_rankine_hugoniot

   subroutine check_3d_rotation_covariance
   !< Verify 3-D rotation `Q = [e_n, e_t, e_b]` transforms `(u, B)` covariantly and keeps `(rho, p, T, rho*E)` invariant.
   type(amos_params_t) :: p0, pr
   real(R_P)           :: e_n(3), e_t(3), e_b(3), x_loc(3), x_rot(3)
   real(R_P)           :: r0, u0, v0, w0, pr0, t0, bx0, by0, bz0
   real(R_P)           :: rr, ur, vr, wr, prr, tr, bxr, byr, bzr
   real(R_P)           :: u_exp(3), b_exp(3), q0(AMOS_NV_MHD_GLM), qr(AMOS_NV_MHD_GLM)
   integer(I4P), parameter :: TEST_MODES(2) = [AMOS_MHD_BECKER_MF2P2_SUTH, AMOS_MHD_TEARING_S100_GUIDE]
   integer(I4P)        :: im

   p0     = amos_default_params()
   p0%amp = 2.0e-2_R_P
   pr     = p0
   pr%cx        = 0.35_R_P
   pr%cy        = -0.20_R_P
   pr%cz        = 0.45_R_P
   pr%alpha_rot = 0.63_R_P
   pr%beta_rot  = -0.41_R_P

   call amos_ode_mhd_frame(alpha=pr%alpha_rot, beta=pr%beta_rot, e_n=e_n, e_t=e_t, e_b=e_b)
   x_loc = [-0.14_R_P, 0.72_R_P, -0.33_R_P]
   x_rot = [pr%cx, pr%cy, pr%cz] + x_loc(1) * e_n + x_loc(2) * e_t + x_loc(3) * e_b

   do im = 1_I4P, 2_I4P
      p0%mode_id = TEST_MODES(im)
      pr%mode_id = TEST_MODES(im)
      call amos_ode_mhd_primitive(x=x_loc(1), y=x_loc(2), z=x_loc(3), t=0.25_R_P, params=p0, &
                                  rho=r0, u=u0, v=v0, w=w0, p=pr0, temp=t0, bx=bx0, by=by0, bz=bz0)
      call amos_ode_mhd_primitive(x=x_rot(1), y=x_rot(2), z=x_rot(3), t=0.25_R_P, params=pr, &
                                  rho=rr, u=ur, v=vr, w=wr, p=prr, temp=tr, bx=bxr, by=byr, bz=bzr)
      u_exp = u0 * e_n + v0 * e_t + w0 * e_b
      b_exp = bx0 * e_n + by0 * e_t + bz0 * e_b
      if (abs(rr - r0) > TOL_ROUND .or. abs(prr - pr0) > TOL_ROUND .or. abs(tr - t0) > TOL_ROUND) then
         error stop 'scalar SO(3) invariance failed'
      endif
      if (maxval(abs([ur, vr, wr] - u_exp)) > TOL_ROUND) error stop 'velocity SO(3) covariance failed'
      if (maxval(abs([bxr, byr, bzr] - b_exp)) > TOL_ROUND) error stop 'magnetic SO(3) covariance failed'

      call amos_ode_mhd_state(x=x_loc(1), y=x_loc(2), z=x_loc(3), t=0.25_R_P, params=p0, q=q0)
      call amos_ode_mhd_state(x=x_rot(1), y=x_rot(2), z=x_rot(3), t=0.25_R_P, params=pr, q=qr)
      if (abs(qr(AMOS_IQ_RE) - q0(AMOS_IQ_RE)) > TOL_ROUND) error stop 'total energy SO(3) invariance failed'
   enddo
   endsubroutine check_3d_rotation_covariance

   subroutine check_tearing_eq_source_and_growth
   !< Verify positive tearing growth rates (`4..6`) and 1-D Ohmic equilibrium source `s_eq == dF_ohm(Q_0)/dx`.
   type(amos_params_t) :: params
   real(R_P)           :: s_eq(AMOS_NV_MHD_GLM), gamma_mhd, mu0, eta, pr, gr4, gr5, gr6, kw
   real(R_P)           :: x0, h_s, bt_m2, bt_m1, bt_0, bt_p1, bt_p2, d2bt_dx2, dbt_dx, s_by_fd, s_re_fd
   real(R_P)           :: r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bz_d
   logical             :: is_tear

   call amos_ode_mhd_metadata(AMOS_MHD_TEARING_S100_K0P5,  is_tear, gamma_mhd, mu0, eta, pr, gr4, kw)
   if (.not. is_tear .or. gr4 <= 0.0_R_P) error stop 'tearing mode 4 growth rate invalid'
   call amos_ode_mhd_metadata(AMOS_MHD_TEARING_S200_K0P5,  is_tear, gamma_mhd, mu0, eta, pr, gr5, kw)
   if (.not. is_tear .or. gr5 <= 0.0_R_P .or. gr5 >= gr4) error stop 'S=200 tearing growth must be < S=100'
   call amos_ode_mhd_metadata(AMOS_MHD_TEARING_S100_GUIDE, is_tear, gamma_mhd, mu0, eta, pr, gr6, kw)
   if (.not. is_tear .or. gr6 <= 0.0_R_P) error stop 'guide-field tearing growth rate invalid'

   params         = amos_default_params()
   params%mode_id = AMOS_MHD_TEARING_S100_K0P5
   params%amp     = 0.0_R_P
   x0             = 0.42_R_P
#if defined _R_P_IS_R4P
   h_s = 1.0e-2_R_P
#elif defined _R_P_IS_R16P
   h_s = 1.0e-6_R_P
#else
   h_s = 5.0e-4_R_P
#endif
   call amos_ode_mhd_metadata(params%mode_id, is_tear, gamma_mhd, mu0, eta, pr, gr4, kw)
   call amos_ode_mhd_tearing_eq_source(x=x0, y=0.2_R_P, z=-0.1_R_P, params=params, s_eq=s_eq)
   call amos_ode_mhd_primitive(x0 - 2.0_R_P * h_s, 0.0_R_P, 0.0_R_P, 0.0_R_P, params, &
                               r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bt_m2, bz_d)
   call amos_ode_mhd_primitive(x0 - h_s,           0.0_R_P, 0.0_R_P, 0.0_R_P, params, &
                               r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bt_m1, bz_d)
   call amos_ode_mhd_primitive(x0,                 0.0_R_P, 0.0_R_P, 0.0_R_P, params, &
                               r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bt_0,  bz_d)
   call amos_ode_mhd_primitive(x0 + h_s,           0.0_R_P, 0.0_R_P, 0.0_R_P, params, &
                               r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bt_p1, bz_d)
   call amos_ode_mhd_primitive(x0 + 2.0_R_P * h_s, 0.0_R_P, 0.0_R_P, 0.0_R_P, params, &
                               r_d, u_d, v_d, w_d, p_d, t_d, bx_d, bt_p2, bz_d)

   dbt_dx   = (bt_m2 - 8.0_R_P * bt_m1 + 8.0_R_P * bt_p1 - bt_p2) / (12.0_R_P * h_s)
   d2bt_dx2 = (-bt_m2 + 16.0_R_P * bt_m1 - 30.0_R_P * bt_0 + 16.0_R_P * bt_p1 - bt_p2) / (12.0_R_P * h_s * h_s)
   s_by_fd  = -eta * d2bt_dx2
   s_re_fd  = -eta * (dbt_dx * dbt_dx + bt_0 * d2bt_dx2)
   if (abs(s_eq(AMOS_IQ_BY) - s_by_fd) > TOL_FD) error stop 'tearing s_eq(By) /= FD dF_ohm/dx'
   if (abs(s_eq(AMOS_IQ_RE) - s_re_fd) > TOL_FD) error stop 'tearing s_eq(E) /= FD dF_ohm/dx'
   endsubroutine check_tearing_eq_source_and_growth

   subroutine check_cell_avg_gpu_offload
   !< Verify OpenACC 3-D loop offload parity across all 6 Becker and tearing presets.
   integer(I4P), parameter :: NI = 6_I4P, NJ = 5_I4P, NK = 4_I4P
   type(amos_params_t)     :: p_base, p_loc
   real(R_P)               :: q_cpu(AMOS_NV_MHD_GLM, NI, NJ, NK), q_gpu(AMOS_NV_MHD_GLM, NI, NJ, NK)
   real(R_P)               :: q_loc(AMOS_NV_MHD_GLM), dx, dy, dz, xc, yc, zc, t0, max_diff
   integer(I4P)            :: i, j, k

   p_base           = amos_default_params()
   p_base%amp       = 1.0e-2_R_P
   p_base%alpha_rot = 0.42_R_P
   p_base%beta_rot  = -0.28_R_P
   dx               = 0.25_R_P
   dy               = 0.30_R_P
   dz               = 0.25_R_P
   t0               = 0.50_R_P

   do k = 1_I4P, NK
      zc = -0.5_R_P + (real(k, R_P) - 0.5_R_P) * dz
      do j = 1_I4P, NJ
         yc = -0.6_R_P + (real(j, R_P) - 0.5_R_P) * dy
         do i = 1_I4P, NI
            xc = -0.7_R_P + (real(i, R_P) - 0.5_R_P) * dx
            p_loc = p_base
            p_loc%mode_id = 1_I4P + mod(i + j + k, AMOS_ODE_MHD_N_MODES)
            call amos_ode_mhd_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=p_loc, q_avg=q_loc)
            q_cpu(1:AMOS_NV_MHD_GLM, i, j, k) = q_loc
         enddo
      enddo
   enddo

   !$acc parallel loop gang vector collapse(3) copyin(p_base, dx, dy, dz, t0) copyout(q_gpu) &
   !$acc& private(xc, yc, zc, p_loc, q_loc)
   do k = 1_I4P, NK
      do j = 1_I4P, NJ
         do i = 1_I4P, NI
            xc = -0.7_R_P + (real(i, R_P) - 0.5_R_P) * dx
            yc = -0.6_R_P + (real(j, R_P) - 0.5_R_P) * dy
            zc = -0.5_R_P + (real(k, R_P) - 0.5_R_P) * dz
            p_loc = p_base
            p_loc%mode_id = 1_I4P + mod(i + j + k, AMOS_ODE_MHD_N_MODES)
            call amos_ode_mhd_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=p_loc, q_avg=q_loc)
            q_gpu(1:AMOS_NV_MHD_GLM, i, j, k) = q_loc
         enddo
      enddo
   enddo
   !$acc end parallel loop

   if (minval(q_cpu(AMOS_IQ_R, :, :, :)) <= 0.0_R_P)  error stop 'non-positive cell-avg density'
   if (minval(q_cpu(AMOS_IQ_RE, :, :, :)) <= 0.0_R_P) error stop 'non-positive cell-avg energy'
   max_diff = maxval(abs(q_gpu - q_cpu))
   if (max_diff > TOL_GPU) error stop 'CPU vs GPU OpenACC amos_ode_mhd_cell_avg parity failed'
   endsubroutine check_cell_avg_gpu_offload
endprogram amos_test_ode_mhd
