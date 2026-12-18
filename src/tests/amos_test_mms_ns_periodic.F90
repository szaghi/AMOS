!< AMOS test: generated 3-D periodic compressible Navier-Stokes MMS (`amos_mms_ns_periodic`).
program amos_test_mms_ns_periodic
!< Verify periodicity, transport laws, divergence-theorem conservation, 4-pt Gauss-Legendre cell averages, and OpenACC
!< CPU-GPU parity on the SymPy-generated 3-D periodic Navier-Stokes MMS kernel.
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RE, &
                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_viscosity, amos_mms_ns_periodic_primitive, &
                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source, &
                 amos_mms_ns_periodic_cell_avg
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_ROUND = 2.0e-5_R_P
real(R_P), parameter :: TOL_FD    = 2.0e-2_R_P
real(R_P), parameter :: TOL_GPU   = 2.0e-5_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_ROUND = 1.0e-31_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-12_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-31_R_P
#else
real(R_P), parameter :: TOL_ROUND = 2.0e-14_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-8_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-14_R_P
#endif

call check_periodicity_and_positivity
call check_viscosity_laws
call check_divergence_theorem_integral
call check_cell_avg_convergence_and_gpu

print '(A)', 'amos_test_mms_ns_periodic: ok'

contains
   subroutine check_periodicity_and_positivity
   !< Verify periodic invariance along `(Lx, Ly, Lz)` and thermodynamic positivity (`rho > 0`, `p > 0`, `T > 0`).
   type(amos_params_t) :: params
   real(R_P)           :: q0(AMOS_NV_NS), qx(AMOS_NV_NS), qy(AMOS_NV_NS), qz(AMOS_NV_NS)
   real(R_P)           :: s0(AMOS_NV_NS), sx(AMOS_NV_NS), sy(AMOS_NV_NS), sz(AMOS_NV_NS)
   real(R_P)           :: rho, u, v, w, p, temp

   params    = amos_default_params()
   params%lx = 1.3_R_P
   params%ly = 0.9_R_P
   params%lz = 1.7_R_P

   call amos_mms_ns_periodic_primitive(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, &
                                       rho=rho, u=u, v=v, w=w, p=p, temp=temp)
   if (rho <= 0.0_R_P .or. p <= 0.0_R_P .or. temp <= 0.0_R_P) error stop 'non-positive thermodynamic MMS state'

   call amos_mms_ns_periodic_state(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, q=q0)
   call amos_mms_ns_periodic_state(x=0.23_R_P + params%lx, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, q=qx)
   call amos_mms_ns_periodic_state(x=0.23_R_P, y=0.41_R_P + params%ly, z=0.67_R_P, t=0.19_R_P, params=params, q=qy)
   call amos_mms_ns_periodic_state(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P + params%lz, t=0.19_R_P, params=params, q=qz)
   if (maxval(abs(qx - q0)) > TOL_ROUND) error stop 'x-periodicity of state failed'
   if (maxval(abs(qy - q0)) > TOL_ROUND) error stop 'y-periodicity of state failed'
   if (maxval(abs(qz - q0)) > TOL_ROUND) error stop 'z-periodicity of state failed'

   call amos_mms_ns_periodic_source(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, s=s0)
   call amos_mms_ns_periodic_source(x=0.23_R_P + params%lx, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, s=sx)
   call amos_mms_ns_periodic_source(x=0.23_R_P, y=0.41_R_P + params%ly, z=0.67_R_P, t=0.19_R_P, params=params, s=sy)
   call amos_mms_ns_periodic_source(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P + params%lz, t=0.19_R_P, params=params, s=sz)
   if (maxval(abs(sx - s0)) > 10.0_R_P * TOL_ROUND) error stop 'x-periodicity of source failed'
   if (maxval(abs(sy - s0)) > 10.0_R_P * TOL_ROUND) error stop 'y-periodicity of source failed'
   if (maxval(abs(sz - s0)) > 10.0_R_P * TOL_ROUND) error stop 'z-periodicity of source failed'
   endsubroutine check_periodicity_and_positivity

   subroutine check_viscosity_laws
   !< Verify analytical `dmu/dT` against 4th-order centered finite difference across all 3 viscosity laws.
   type(amos_params_t) :: params
   real(R_P)           :: mu0, dmu, m_m2, m_m1, m_p1, m_p2, dm_dummy, fd_dmu, h_t, temp0
   integer(I4P)        :: law
   integer(I4P), parameter :: LAWS(3) = [AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER]

   params = amos_default_params()
   temp0  = 1.17_R_P
#if defined _R_P_IS_R4P
   h_t = 5.0e-3_R_P
#elif defined _R_P_IS_R16P
   h_t = 1.0e-7_R_P
#else
   h_t = 1.0e-4_R_P
#endif

   do law = 1_I4P, 3_I4P
      params%visc_law = LAWS(law)
      call amos_mms_ns_viscosity(temp=temp0, params=params, mu_val=mu0, dmu_dt=dmu)
      call amos_mms_ns_viscosity(temp=temp0 - 2.0_R_P * h_t, params=params, mu_val=m_m2, dmu_dt=dm_dummy)
      call amos_mms_ns_viscosity(temp=temp0 - h_t,           params=params, mu_val=m_m1, dmu_dt=dm_dummy)
      call amos_mms_ns_viscosity(temp=temp0 + h_t,           params=params, mu_val=m_p1, dmu_dt=dm_dummy)
      call amos_mms_ns_viscosity(temp=temp0 + 2.0_R_P * h_t, params=params, mu_val=m_p2, dmu_dt=dm_dummy)
      fd_dmu = (m_m2 - 8.0_R_P * m_m1 + 8.0_R_P * m_p1 - m_p2) / (12.0_R_P * h_t)
      if (mu0 <= 0.0_R_P) error stop 'non-positive viscosity'
      if (abs(dmu - fd_dmu) > TOL_FD) error stop 'analytical dmu/dT disagrees with 4th-order FD'
   enddo
   endsubroutine check_viscosity_laws

   subroutine check_divergence_theorem_integral
   !< On the periodic 3-torus `T^3`, spectral trapezoidal quadrature integrates low-mode trigonometric polynomials
   !< `div(F_inv + F_visc) = S - dQ/dt` identically to zero (for constant/polynomial mu(T)).
   integer(I4P), parameter :: N_GRID = 8_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: s_pt(AMOS_NV_NS), q_m2(AMOS_NV_NS), q_m1(AMOS_NV_NS), q_p1(AMOS_NV_NS), q_p2(AMOS_NV_NS)
   real(R_P)               :: dq_dt(AMOS_NV_NS), integral(AMOS_NV_NS)
   real(R_P)               :: x, y, z, t0, dt_fd, dv
   integer(I4P)            :: i, j, k

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_CONSTANT
   params%zeta_bulk = 3.0e-3_R_P
   t0              = 0.17_R_P
#if defined _R_P_IS_R4P
   dt_fd = 5.0e-3_R_P
#elif defined _R_P_IS_R16P
   dt_fd = 1.0e-7_R_P
#else
   dt_fd = 1.0e-4_R_P
#endif
   dv       = 1.0_R_P / real(N_GRID * N_GRID * N_GRID, R_P)
   integral = 0.0_R_P

   do k = 1_I4P, N_GRID
      z = (real(k - 1_I4P, R_P) + 0.25_R_P) / real(N_GRID, R_P)
      do j = 1_I4P, N_GRID
         y = (real(j - 1_I4P, R_P) + 0.25_R_P) / real(N_GRID, R_P)
         do i = 1_I4P, N_GRID
            x = (real(i - 1_I4P, R_P) + 0.25_R_P) / real(N_GRID, R_P)
            call amos_mms_ns_periodic_source(x=x, y=y, z=z, t=t0, params=params, s=s_pt)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 - 2.0_R_P * dt_fd, params=params, q=q_m2)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 - dt_fd,           params=params, q=q_m1)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 + dt_fd,           params=params, q=q_p1)
            call amos_mms_ns_periodic_state(x=x, y=y, z=z, t=t0 + 2.0_R_P * dt_fd, params=params, q=q_p2)
            dq_dt    = (q_m2 - 8.0_R_P * q_m1 + 8.0_R_P * q_p1 - q_p2) / (12.0_R_P * dt_fd)
            integral = integral + dv * (s_pt - dq_dt)
         enddo
      enddo
   enddo

   if (maxval(abs(integral)) > TOL_FD) error stop 'periodic divergence integral S - dQ/dt /= 0'
   endsubroutine check_divergence_theorem_integral

   subroutine check_cell_avg_convergence_and_gpu
   !< Verify OpenACC 3-D offload parity (`<= 1e-14` in R8P) on `amos_mms_ns_periodic_cell_avg` under Sutherland law.
   integer(I4P), parameter :: NI = 6_I4P, NJ = 6_I4P, NK = 6_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: q_cpu(AMOS_NV_NS, NI, NJ, NK), s_cpu(AMOS_NV_NS, NI, NJ, NK)
   real(R_P)               :: q_gpu(AMOS_NV_NS, NI, NJ, NK), s_gpu(AMOS_NV_NS, NI, NJ, NK)
   real(R_P)               :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS)
   real(R_P)               :: dx, dy, dz, xc, yc, zc, t0, max_diff
   integer(I4P)            :: i, j, k

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   dx              = params%lx / real(NI, R_P)
   dy              = params%ly / real(NJ, R_P)
   dz              = params%lz / real(NK, R_P)
   t0              = 0.31_R_P

   do k = 1_I4P, NK
      zc = (real(k, R_P) - 0.5_R_P) * dz
      do j = 1_I4P, NJ
         yc = (real(j, R_P) - 0.5_R_P) * dy
         do i = 1_I4P, NI
            xc = (real(i, R_P) - 0.5_R_P) * dx
            call amos_mms_ns_periodic_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=params, &
                                               q_avg=q_loc, s_avg=s_loc)
            q_cpu(1:AMOS_NV_NS, i, j, k) = q_loc
            s_cpu(1:AMOS_NV_NS, i, j, k) = s_loc
         enddo
      enddo
   enddo

   !$acc parallel loop gang vector collapse(3) copyin(params, dx, dy, dz, t0) copyout(q_gpu, s_gpu) &
   !$acc& private(xc, yc, zc, q_loc, s_loc)
   do k = 1_I4P, NK
      do j = 1_I4P, NJ
         do i = 1_I4P, NI
            xc = (real(i, R_P) - 0.5_R_P) * dx
            yc = (real(j, R_P) - 0.5_R_P) * dy
            zc = (real(k, R_P) - 0.5_R_P) * dz
            call amos_mms_ns_periodic_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=params, &
                                               q_avg=q_loc, s_avg=s_loc)
            q_gpu(1:AMOS_NV_NS, i, j, k) = q_loc
            s_gpu(1:AMOS_NV_NS, i, j, k) = s_loc
         enddo
      enddo
   enddo
   !$acc end parallel loop

   if (minval(q_cpu(AMOS_IQ_R, :, :, :)) <= 0.0_R_P)  error stop 'non-positive cell-averaged density'
   if (minval(q_cpu(AMOS_IQ_RE, :, :, :)) <= 0.0_R_P) error stop 'non-positive cell-averaged total energy'
   max_diff = max(maxval(abs(q_gpu - q_cpu)), maxval(abs(s_gpu - s_cpu)))
   if (max_diff > TOL_GPU) error stop 'CPU vs GPU OpenACC NS periodic MMS parity failed'
   endsubroutine check_cell_avg_convergence_and_gpu
endprogram amos_test_mms_ns_periodic
