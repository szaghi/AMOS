!< AMOS test: curved 3-D level-set Navier-Stokes MMS and exact sphere loads (`amos_levelsets`, `amos_mms_ns_ib`).
program amos_test_mms_ns_ib
!< Verify exact no-slip (`|u| <= 1e-15`), isothermal (`T == Tw`), and adiabatic (`|grad(T).n| <= 1e-15`) conditions on
!< 1,000 sphere and triaxial-ellipsoid surface points, spherical Gauss-Legendre quadrature vs closed-form `(C_dp, C_dv, Nu)`,
!< far-field thermodynamic positivity, and OpenACC CPU-GPU offload parity on RTX 4070.
use amos, only : I4P, R_P, AMOS_PI, AMOS_TWO_PI, AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RE, &
                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                 AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC, &
                 amos_params_t, amos_default_params, &
                 amos_gl4_point, amos_gl4_weight, &
                 amos_levelset_ellipsoid, amos_levelset_sphere, amos_levelset_from_params, &
                 amos_mms_ns_viscosity, &
                 amos_mms_ns_ib_primitive, amos_mms_ns_ib_state, amos_mms_ns_ib_source, &
                 amos_mms_ns_ib_cell_avg, amos_mms_ns_ib_surface_traction, &
                 amos_mms_ns_ib_exact_sphere_loads
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_SURF  = 5.0e-6_R_P
real(R_P), parameter :: TOL_LOADS = 2.0e-5_R_P
real(R_P), parameter :: TOL_GPU   = 2.0e-5_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_SURF  = 1.0e-32_R_P
real(R_P), parameter :: TOL_LOADS = 1.0e-31_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-31_R_P
#else
real(R_P), parameter :: TOL_SURF  = 1.0e-15_R_P
real(R_P), parameter :: TOL_LOADS = 1.0e-13_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-14_R_P
#endif

call check_levelset_identities
call check_1000_surface_points_bc
call check_sphere_quadrature_vs_closed_form
call check_farfield_positivity_and_gpu_parity

print '(A)', 'amos_test_mms_ns_ib: ok'

contains
   subroutine check_levelset_identities
   !< Verify sphere/ellipsoid level-set zero locus, outward normal unit norm, and degenerate center fallback.
   type(amos_params_t) :: params
   real(R_P)           :: phi, gphi(3), nvec(3), gnorm, phi2, gphi2(3), nvec2(3), gnorm2

   params        = amos_default_params()
   params%cx     = 0.15_R_P
   params%cy     = -0.08_R_P
   params%cz     = 0.11_R_P
   params%geom_a = 0.45_R_P
   params%geom_b = 0.45_R_P
   params%geom_c = 0.45_R_P

   call amos_levelset_sphere(x=params%cx + params%geom_a, y=params%cy, z=params%cz, &
                             cx=params%cx, cy=params%cy, cz=params%cz, radius=params%geom_a, &
                             phi=phi, grad_phi=gphi, normal=nvec, grad_norm=gnorm)
   call amos_levelset_from_params(x=params%cx + params%geom_a, y=params%cy, z=params%cz, params=params, &
                                  phi=phi2, grad_phi=gphi2, normal=nvec2, grad_norm=gnorm2)
   if (abs(phi) > TOL_SURF .or. abs(phi - phi2) > TOL_SURF) error stop 'sphere levelset zero failed'
   if (abs(nvec(1) - 1.0_R_P) > TOL_SURF .or. abs(gnorm - (2.0_R_P / params%geom_a)) > TOL_SURF) then
      error stop 'sphere outward normal or gradient norm failed'
   endif

   ! Degenerate center point `x == c` must return finite unit fallback normal `(1, 0, 0)` without NaN
   call amos_levelset_ellipsoid(x=params%cx, y=params%cy, z=params%cz, &
                                cx=params%cx, cy=params%cy, cz=params%cz, &
                                a=0.6_R_P, b=0.4_R_P, c=0.3_R_P, &
                                phi=phi, grad_phi=gphi, normal=nvec, grad_norm=gnorm)
   if (abs(phi + 1.0_R_P) > TOL_SURF) error stop 'ellipsoid center phi /= -1'
   if (abs(nvec(1) - 1.0_R_P) > TOL_SURF .or. abs(nvec(2)) > TOL_SURF .or. abs(nvec(3)) > TOL_SURF) then
      error stop 'ellipsoid center fallback normal failed'
   endif
   endsubroutine check_levelset_identities

   subroutine check_1000_surface_points_bc
   !< Verify `|u| <= 1e-15`, isothermal `|T - Tw| <= 1e-15`, and adiabatic `|grad(T).n| <= 1e-15` on 1,000 points
   !< distributed over both a sphere and a triaxial ellipsoid via Fibonacci spiral parameterization.
   integer(I4P), parameter :: N_SURF = 1000_I4P
   real(R_P),    parameter :: GOLDEN_ANGLE = 2.3999632297286533222315555066336138530_R_P
   type(amos_params_t)     :: params
   real(R_P)               :: mu_z, r_xy, az, x, y, z, t0
   real(R_P)               :: phi, gphi(3), nvec(3), gnorm
   real(R_P)               :: rho, u, v, w, p, temp, p_s, tau_n(3), dtn
   real(R_P)               :: max_u, max_tw, max_dtn
   integer(I4P)            :: idx, geom_case

   t0      = 0.23_R_P
   max_u   = 0.0_R_P
   max_tw  = 0.0_R_P
   max_dtn = 0.0_R_P

   do geom_case = 1_I4P, 2_I4P
      params          = amos_default_params()
      params%cx       = 0.12_R_P
      params%cy       = -0.07_R_P
      params%cz       = 0.05_R_P
      params%t_wall   = 1.35_R_P
      params%visc_law = AMOS_VISC_SUTHERLAND
      if (geom_case == 1_I4P) then
         params%geom_a = 0.50_R_P
         params%geom_b = 0.50_R_P
         params%geom_c = 0.50_R_P
      else
         params%geom_a = 0.62_R_P
         params%geom_b = 0.41_R_P
         params%geom_c = 0.33_R_P
      endif

      do idx = 1_I4P, N_SURF
         mu_z = 1.0_R_P - (2.0_R_P * (real(idx, R_P) - 0.5_R_P)) / real(N_SURF, R_P)
         r_xy = sqrt(max(0.0_R_P, 1.0_R_P - mu_z * mu_z))
         az   = real(idx - 1_I4P, R_P) * GOLDEN_ANGLE
         x    = params%cx + params%geom_a * r_xy * cos(az)
         y    = params%cy + params%geom_b * r_xy * sin(az)
         z    = params%cz + params%geom_c * mu_z

         call amos_levelset_from_params(x=x, y=y, z=z, params=params, phi=phi, grad_phi=gphi, &
                                        normal=nvec, grad_norm=gnorm)
         if (abs(phi) > 4.0_R_P * TOL_SURF) error stop 'surface test point drifted off phi = 0'
         if (abs((nvec(1)*nvec(1) + nvec(2)*nvec(2) + nvec(3)*nvec(3)) - 1.0_R_P) > 4.0_R_P * TOL_SURF) then
            error stop 'surface outward normal not unit length'
         endif

         ! Isothermal mode
         params%wall_bc = AMOS_WALL_ISOTHERMAL
         call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t0, params=params, rho=rho, u=u, v=v, w=w, p=p, temp=temp)
         max_u  = max(max_u, max(abs(u), max(abs(v), abs(w))))
         max_tw = max(max_tw, abs(temp - params%t_wall))

         ! Adiabatic mode (`phi^2` temperature profile -> exact `grad(T) . n == 0`)
         params%wall_bc = AMOS_WALL_ADIABATIC
         call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t0, params=params, rho=rho, u=u, v=v, w=w, p=p, temp=temp)
         call amos_mms_ns_ib_surface_traction(x=x, y=y, z=z, t=t0, params=params, p_surf=p_s, tau_n=tau_n, dtemp_dn=dtn)
         max_u   = max(max_u, max(abs(u), max(abs(v), abs(w))))
         max_tw  = max(max_tw, abs(temp - params%t_wall))
         max_dtn = max(max_dtn, abs(dtn))
      enddo
   enddo

   if (max_u > TOL_SURF)   error stop 'no-slip |u| on phi = 0 exceeded tolerance'
   if (max_tw > 4.0_R_P * TOL_SURF) error stop 'wall temperature T - Tw on phi = 0 exceeded tolerance'
   if (max_dtn > TOL_SURF) error stop 'adiabatic |grad(T).n| on phi = 0 exceeded tolerance'
   endsubroutine check_1000_surface_points_bc

   subroutine check_sphere_quadrature_vs_closed_form
   !< Integrate pressure, viscous traction, and normal heat flux over `S^2` with composite 4-pt Gauss-Legendre
   !< quadrature (`32 x 64` surface nodes) and verify `<= 1e-13` match against `amos_mms_ns_ib_exact_sphere_loads`.
   integer(I4P), parameter :: N_MU_PAN = 8_I4P, N_PH_PAN = 16_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: dmu_pan, dph_pan, mu_c, ph_c, mu_q, ph_q, w_mu, w_ph, sin_th, ds_area
   real(R_P)               :: x, y, z, t0, p_s, tau_n(3), dtn, nx
   real(R_P)               :: f_px, f_vx, q_int, c_dp_num, c_dv_num, nu_num
   real(R_P)               :: c_dp_ex, c_dv_ex, nu_ex
   integer(I4P)            :: im, ip, qm, qp, law, bc
   integer(I4P), parameter :: LAWS(3) = [AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER]
   integer(I4P), parameter :: BCS(2)  = [AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC]

   t0      = 0.37_R_P
   dmu_pan = 2.0_R_P / real(N_MU_PAN, R_P)
   dph_pan = AMOS_TWO_PI / real(N_PH_PAN, R_P)

   do law = 1_I4P, 3_I4P
      do bc = 1_I4P, 2_I4P
         params           = amos_default_params()
         params%cx        = -0.09_R_P
         params%cy        = 0.14_R_P
         params%cz        = -0.04_R_P
         params%geom_a    = 0.42_R_P
         params%geom_b    = 0.42_R_P
         params%geom_c    = 0.42_R_P
         params%t_wall    = 1.25_R_P
         params%zeta_bulk = 4.0e-3_R_P
         params%visc_law  = LAWS(law)
         params%wall_bc   = BCS(bc)

         f_px  = 0.0_R_P
         f_vx  = 0.0_R_P
         q_int = 0.0_R_P

         do im = 1_I4P, N_MU_PAN
            mu_c = -1.0_R_P + (real(im, R_P) - 0.5_R_P) * dmu_pan
            do qm = 1_I4P, 4_I4P
               mu_q   = amos_gl4_point(xc=mu_c, dx=dmu_pan, q=qm)
               w_mu   = amos_gl4_weight(q=qm) * dmu_pan
               sin_th = sqrt(max(0.0_R_P, 1.0_R_P - mu_q * mu_q))
               do ip = 1_I4P, N_PH_PAN
                  ph_c = (real(ip, R_P) - 0.5_R_P) * dph_pan
                  do qp = 1_I4P, 4_I4P
                     ph_q    = amos_gl4_point(xc=ph_c, dx=dph_pan, q=qp)
                     w_ph    = amos_gl4_weight(q=qp) * dph_pan
                     ds_area = (params%geom_a * params%geom_a) * w_mu * w_ph
                     nx      = sin_th * cos(ph_q)
                     x       = params%cx + params%geom_a * nx
                     y       = params%cy + params%geom_a * sin_th * sin(ph_q)
                     z       = params%cz + params%geom_a * mu_q
                     call amos_mms_ns_ib_surface_traction(x=x, y=y, z=z, t=t0, params=params, &
                                                          p_surf=p_s, tau_n=tau_n, dtemp_dn=dtn)
                     f_px  = f_px + (-p_s * nx) * ds_area
                     f_vx  = f_vx + tau_n(1) * ds_area
                     q_int = q_int + dtn * ds_area
                  enddo
               enddo
            enddo
         enddo

         c_dp_num = f_px / (0.5_R_P * AMOS_PI * params%geom_a * params%geom_a)
         c_dv_num = f_vx / (0.5_R_P * AMOS_PI * params%geom_a * params%geom_a)
         nu_num   = q_int / (2.0_R_P * AMOS_PI * params%geom_a * params%t_wall)

         call amos_mms_ns_ib_exact_sphere_loads(t=t0, params=params, c_dp=c_dp_ex, c_dv=c_dv_ex, nu_surf=nu_ex)

         if (abs(c_dp_num - c_dp_ex) > TOL_LOADS) error stop 'sphere C_dp quadrature vs closed-form mismatch'
         if (abs(c_dv_num - c_dv_ex) > TOL_LOADS) error stop 'sphere C_dv quadrature vs closed-form mismatch'
         if (abs(nu_num - nu_ex) > TOL_LOADS)     error stop 'sphere Nu quadrature vs closed-form mismatch'
      enddo
   enddo
   endsubroutine check_sphere_quadrature_vs_closed_form

   subroutine check_farfield_positivity_and_gpu_parity
   !< Verify global thermodynamic positivity (`r` up to `50 R`) and OpenACC CPU-GPU parity (`<= 1e-14` in R8P) across
   !< both isothermal and adiabatic modes.
   integer(I4P), parameter :: NI = 5_I4P, NJ = 5_I4P, NK = 5_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: q_cpu(AMOS_NV_NS, NI, NJ, NK), s_cpu(AMOS_NV_NS, NI, NJ, NK)
   real(R_P)               :: q_gpu(AMOS_NV_NS, NI, NJ, NK), s_gpu(AMOS_NV_NS, NI, NJ, NK)
   real(R_P)               :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS)
   real(R_P)               :: loads_cpu(3), loads_gpu(3)
   real(R_P)               :: rho, u, v, w, p, temp, dx, xc, yc, zc, t0, max_diff
   integer(I4P)            :: i, j, k, bc
   integer(I4P), parameter :: BCS(2) = [AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC]

   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   call amos_mms_ns_ib_primitive(x=25.0_R_P, y=-18.0_R_P, z=12.0_R_P, t=0.41_R_P, params=params, &
                                 rho=rho, u=u, v=v, w=w, p=p, temp=temp)
   if (rho <= 0.0_R_P .or. p <= 0.0_R_P .or. temp <= 0.0_R_P) error stop 'far-field positivity failed'

   dx = 0.4_R_P
   t0 = 0.29_R_P
   do bc = 1_I4P, 2_I4P
      params%wall_bc = BCS(bc)
      call amos_mms_ns_ib_exact_sphere_loads(t=t0, params=params, c_dp=loads_cpu(1), c_dv=loads_cpu(2), &
                                             nu_surf=loads_cpu(3))

      do k = 1_I4P, NK
         zc = -1.0_R_P + (real(k, R_P) - 0.5_R_P) * dx
         do j = 1_I4P, NJ
            yc = -1.0_R_P + (real(j, R_P) - 0.5_R_P) * dx
            do i = 1_I4P, NI
               xc = -1.0_R_P + (real(i, R_P) - 0.5_R_P) * dx
               call amos_mms_ns_ib_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dx, dz=dx, t=t0, params=params, &
                                            q_avg=q_loc, s_avg=s_loc)
               q_cpu(1:AMOS_NV_NS, i, j, k) = q_loc
               s_cpu(1:AMOS_NV_NS, i, j, k) = s_loc
            enddo
         enddo
      enddo

      !$acc parallel loop gang vector collapse(3) copyin(params, dx, t0) copyout(q_gpu, s_gpu, loads_gpu) &
      !$acc& private(xc, yc, zc, q_loc, s_loc)
      do k = 1_I4P, NK
         do j = 1_I4P, NJ
            do i = 1_I4P, NI
               xc = -1.0_R_P + (real(i, R_P) - 0.5_R_P) * dx
               yc = -1.0_R_P + (real(j, R_P) - 0.5_R_P) * dx
               zc = -1.0_R_P + (real(k, R_P) - 0.5_R_P) * dx
               call amos_mms_ns_ib_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dx, dz=dx, t=t0, params=params, &
                                            q_avg=q_loc, s_avg=s_loc)
               q_gpu(1:AMOS_NV_NS, i, j, k) = q_loc
               s_gpu(1:AMOS_NV_NS, i, j, k) = s_loc
               if (i == 1_I4P .and. j == 1_I4P .and. k == 1_I4P) then
                  call amos_mms_ns_ib_exact_sphere_loads(t=t0, params=params, &
                                                         c_dp=loads_gpu(1), c_dv=loads_gpu(2), nu_surf=loads_gpu(3))
               endif
            enddo
         enddo
      enddo
      !$acc end parallel loop

      if (minval(q_cpu(AMOS_IQ_R, :, :, :)) <= 0.0_R_P)  error stop 'non-positive IB MMS cell-avg density'
      if (minval(q_cpu(AMOS_IQ_RE, :, :, :)) <= 0.0_R_P) error stop 'non-positive IB MMS cell-avg energy'
      max_diff = max(maxval(abs(q_gpu - q_cpu)), max(maxval(abs(s_gpu - s_cpu)), maxval(abs(loads_gpu - loads_cpu))))
      if (max_diff > TOL_GPU) error stop 'CPU vs GPU OpenACC NS IB MMS parity failed'
   enddo
   endsubroutine check_farfield_positivity_and_gpu_parity
endprogram amos_test_mms_ns_ib
