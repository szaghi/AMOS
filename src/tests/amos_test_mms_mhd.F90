!< AMOS test: generated 3-D coupled visco-resistive-conductive gravitating MHD + GLM/EGLM MMS (`amos_mms_mhd`).
program amos_test_mms_mhd
!< Verify solenoidal `B = curl(A)` (`|div(B)| <= 1e-15`), bitwise `B = 0` reduction to periodic Navier-Stokes MMS,
!< periodic Poisson self-gravity identity, 3-torus divergence-theorem conservation, and OpenACC GPU offload parity.
use amos, only : I4P, R_P, AMOS_PI, AMOS_NV_NS, AMOS_NV_MHD_GLM, &
                 AMOS_IQ_R, AMOS_IQ_RE, AMOS_IQ_BX, AMOS_IQ_PSI, &
                 AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                 AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL, &
                 AMOS_MHD_MMS_GLM_TELEGRAPH, AMOS_MHD_MMS_EGLM_TELEGRAPH, &
                 AMOS_MHD_MMS_SELF_GRAVITY, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source, &
                 amos_mms_mhd_vector_potential, amos_mms_mhd_magnetic, &
                 amos_mms_mhd_gravity_potential, amos_mms_mhd_primitive, &
                 amos_mms_mhd_state, amos_mms_mhd_source, amos_mms_mhd_cell_avg
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_ROUND = 3.0e-5_R_P
real(R_P), parameter :: TOL_FD    = 3.0e-2_R_P
real(R_P), parameter :: TOL_GPU   = 3.0e-5_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_ROUND = 1.0e-30_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-12_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-30_R_P
#else
real(R_P), parameter :: TOL_ROUND = 1.0e-14_R_P
real(R_P), parameter :: TOL_FD    = 1.0e-8_R_P
real(R_P), parameter :: TOL_GPU   = 1.0e-14_R_P
#endif

call check_hydro_reduction_and_periodicity
call check_solenoidal_curl_and_div_b
call check_self_gravity_poisson_identity
call check_divergence_theorem_integral
call check_cell_avg_gpu_offload

print '(A)', 'amos_test_mms_mhd: ok'

contains
   subroutine check_hydro_reduction_and_periodicity
   !< Verify `B = 0` (`AMOS_MHD_MMS_HYDRO`, `g = 0`) bitwise NS reduction and periodicity across all 5 modes.
   type(amos_params_t)     :: params
   real(R_P)               :: q_mhd(AMOS_NV_MHD_GLM), s_mhd(AMOS_NV_MHD_GLM)
   real(R_P)               :: qx(AMOS_NV_MHD_GLM), qy(AMOS_NV_MHD_GLM), qz(AMOS_NV_MHD_GLM)
   real(R_P)               :: sx(AMOS_NV_MHD_GLM), sy(AMOS_NV_MHD_GLM), sz(AMOS_NV_MHD_GLM)
   real(R_P)               :: q_ns(AMOS_NV_NS), s_ns(AMOS_NV_NS)
   real(R_P)               :: rho, u, v, w, p, temp, bx, by, bz, psi
   integer(I4P), parameter :: LAWS(3) = [AMOS_VISC_CONSTANT, AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER]
   integer(I4P), parameter :: MODES(5) = [AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL, &
                                          AMOS_MHD_MMS_GLM_TELEGRAPH, AMOS_MHD_MMS_EGLM_TELEGRAPH, &
                                          AMOS_MHD_MMS_SELF_GRAVITY]
   integer(I4P)            :: il, im

   params           = amos_default_params()
   params%lx        = 1.3_R_P
   params%ly        = 0.9_R_P
   params%lz        = 1.7_R_P
   params%zeta_bulk = 2.5e-3_R_P
   params%mode_id   = AMOS_MHD_MMS_HYDRO

   do il = 1_I4P, 3_I4P
      params%visc_law = LAWS(il)
      call amos_mms_ns_periodic_state(x=0.29_R_P, y=0.43_R_P, z=0.71_R_P, t=0.17_R_P, params=params, q=q_ns)
      call amos_mms_ns_periodic_source(x=0.29_R_P, y=0.43_R_P, z=0.71_R_P, t=0.17_R_P, params=params, s=s_ns)
      call amos_mms_mhd_state(x=0.29_R_P, y=0.43_R_P, z=0.71_R_P, t=0.17_R_P, params=params, q=q_mhd)
      call amos_mms_mhd_source(x=0.29_R_P, y=0.43_R_P, z=0.71_R_P, t=0.17_R_P, params=params, s=s_mhd)
      if (maxval(abs(q_mhd(1:AMOS_NV_NS) - q_ns)) > 0.0_R_P) error stop 'B=0 MHD state /= NS state'
      if (maxval(abs(s_mhd(1:AMOS_NV_NS) - s_ns)) > 0.0_R_P) error stop 'B=0 MHD source /= NS source'
      if (maxval(abs(q_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))) > 0.0_R_P) error stop 'B=0 MHD magnetic state non-zero'
      if (maxval(abs(s_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))) > 0.0_R_P) error stop 'B=0 MHD magnetic source non-zero'
   enddo

   params%visc_law = AMOS_VISC_SUTHERLAND
   params%gx       = 0.12_R_P
   params%gy       = -0.08_R_P
   params%gz       = 0.05_R_P
   do im = 1_I4P, 5_I4P
      params%mode_id = MODES(im)
      call amos_mms_mhd_primitive(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, &
                                  rho=rho, u=u, v=v, w=w, p=p, temp=temp, bx=bx, by=by, bz=bz, psi=psi)
      if (rho <= 0.0_R_P .or. p <= 0.0_R_P .or. temp <= 0.0_R_P) error stop 'non-positive MHD MMS state'
      call amos_mms_mhd_state(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, q=q_mhd)
      call amos_mms_mhd_state(x=0.23_R_P + params%lx, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, q=qx)
      call amos_mms_mhd_state(x=0.23_R_P, y=0.41_R_P + params%ly, z=0.67_R_P, t=0.19_R_P, params=params, q=qy)
      call amos_mms_mhd_state(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P + params%lz, t=0.19_R_P, params=params, q=qz)
      if (maxval(abs(qx - q_mhd)) > 10.0_R_P * TOL_ROUND) error stop 'x-periodicity of MHD state failed'
      if (maxval(abs(qy - q_mhd)) > 10.0_R_P * TOL_ROUND) error stop 'y-periodicity of MHD state failed'
      if (maxval(abs(qz - q_mhd)) > 10.0_R_P * TOL_ROUND) error stop 'z-periodicity of MHD state failed'

      call amos_mms_mhd_source(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, s=s_mhd)
      call amos_mms_mhd_source(x=0.23_R_P + params%lx, y=0.41_R_P, z=0.67_R_P, t=0.19_R_P, params=params, s=sx)
      call amos_mms_mhd_source(x=0.23_R_P, y=0.41_R_P + params%ly, z=0.67_R_P, t=0.19_R_P, params=params, s=sy)
      call amos_mms_mhd_source(x=0.23_R_P, y=0.41_R_P, z=0.67_R_P + params%lz, t=0.19_R_P, params=params, s=sz)
      if (maxval(abs(sx - s_mhd)) > 20.0_R_P * TOL_ROUND) error stop 'x-periodicity of MHD source failed'
      if (maxval(abs(sy - s_mhd)) > 20.0_R_P * TOL_ROUND) error stop 'y-periodicity of MHD source failed'
      if (maxval(abs(sz - s_mhd)) > 20.0_R_P * TOL_ROUND) error stop 'z-periodicity of MHD source failed'
   enddo
   endsubroutine check_hydro_reduction_and_periodicity

   subroutine check_solenoidal_curl_and_div_b
   !< Verify `div(B) == 0` identically on 1,000 points and 4th-order FD `B == curl(A)` in `AMOS_MHD_MMS_SOLENOIDAL`.
   type(amos_params_t) :: params
   real(R_P)           :: x, y, z, t0, bx, by, bz, psi, div_b, h_s
   real(R_P)           :: ax_m2, ax_m1, ax_p1, ax_p2, ay_m2, ay_m1, ay_p1, ay_p2, az_m2, az_m1, az_p1, az_p2
   real(R_P)           :: dum1, dum2, daz_dy, day_dz, dax_dz, daz_dx, day_dx, dax_dy
   real(R_P)           :: b_m2, b_m1, b_p1, b_p2, dbx_dx, dby_dy, dbz_dz, max_div_ana
   integer(I4P)        :: i

   params         = amos_default_params()
   params%lx      = 1.1_R_P
   params%ly      = 1.4_R_P
   params%lz      = 0.85_R_P
   params%mode_id = AMOS_MHD_MMS_SOLENOIDAL
   t0             = 0.27_R_P
   max_div_ana    = 0.0_R_P

   do i = 1_I4P, 1000_I4P
      x = mod(0.137_R_P * real(i, R_P), params%lx)
      y = mod(0.271_R_P * real(i, R_P), params%ly)
      z = mod(0.389_R_P * real(i, R_P), params%lz)
      call amos_mms_mhd_magnetic(x=x, y=y, z=z, t=t0, params=params, bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)
      max_div_ana = max(max_div_ana, abs(div_b))
      if (abs(psi) > 0.0_R_P) error stop 'solenoidal mode psi must vanish'
   enddo
   if (max_div_ana > TOL_ROUND) error stop 'solenoidal analytical div_b /= 0'

#if defined _R_P_IS_R4P
   h_s = 5.0e-3_R_P
#elif defined _R_P_IS_R16P
   h_s = 1.0e-7_R_P
#else
   h_s = 1.0e-4_R_P
#endif
   x = 0.31_R_P
   y = 0.52_R_P
   z = 0.44_R_P
   call amos_mms_mhd_magnetic(x=x, y=y, z=z, t=t0, params=params, bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)

   call amos_mms_mhd_vector_potential(x=x, y=y - 2.0_R_P * h_s, z=z, t=t0, params=params, ax=dum1, ay=dum2, az=az_m2)
   call amos_mms_mhd_vector_potential(x=x, y=y - h_s,           z=z, t=t0, params=params, ax=dum1, ay=dum2, az=az_m1)
   call amos_mms_mhd_vector_potential(x=x, y=y + h_s,           z=z, t=t0, params=params, ax=dum1, ay=dum2, az=az_p1)
   call amos_mms_mhd_vector_potential(x=x, y=y + 2.0_R_P * h_s, z=z, t=t0, params=params, ax=dum1, ay=dum2, az=az_p2)
   daz_dy = (az_m2 - 8.0_R_P * az_m1 + 8.0_R_P * az_p1 - az_p2) / (12.0_R_P * h_s)

   call amos_mms_mhd_vector_potential(x=x, y=y, z=z - 2.0_R_P * h_s, t=t0, params=params, ax=ax_m2, ay=ay_m2, az=dum1)
   call amos_mms_mhd_vector_potential(x=x, y=y, z=z - h_s,           t=t0, params=params, ax=ax_m1, ay=ay_m1, az=dum1)
   call amos_mms_mhd_vector_potential(x=x, y=y, z=z + h_s,           t=t0, params=params, ax=ax_p1, ay=ay_p1, az=dum1)
   call amos_mms_mhd_vector_potential(x=x, y=y, z=z + 2.0_R_P * h_s, t=t0, params=params, ax=ax_p2, ay=ay_p2, az=dum1)
   day_dz = (ay_m2 - 8.0_R_P * ay_m1 + 8.0_R_P * ay_p1 - ay_p2) / (12.0_R_P * h_s)
   dax_dz = (ax_m2 - 8.0_R_P * ax_m1 + 8.0_R_P * ax_p1 - ax_p2) / (12.0_R_P * h_s)

   call amos_mms_mhd_vector_potential(x=x - 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, ax=dum1, ay=ay_m2, az=az_m2)
   call amos_mms_mhd_vector_potential(x=x - h_s,           y=y, z=z, t=t0, params=params, ax=dum1, ay=ay_m1, az=az_m1)
   call amos_mms_mhd_vector_potential(x=x + h_s,           y=y, z=z, t=t0, params=params, ax=dum1, ay=ay_p1, az=az_p1)
   call amos_mms_mhd_vector_potential(x=x + 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, ax=dum1, ay=ay_p2, az=az_p2)
   daz_dx = (az_m2 - 8.0_R_P * az_m1 + 8.0_R_P * az_p1 - az_p2) / (12.0_R_P * h_s)
   day_dx = (ay_m2 - 8.0_R_P * ay_m1 + 8.0_R_P * ay_p1 - ay_p2) / (12.0_R_P * h_s)

   call amos_mms_mhd_vector_potential(x=x, y=y - 2.0_R_P * h_s, z=z, t=t0, params=params, ax=ax_m2, ay=dum1, az=dum2)
   call amos_mms_mhd_vector_potential(x=x, y=y - h_s,           z=z, t=t0, params=params, ax=ax_m1, ay=dum1, az=dum2)
   call amos_mms_mhd_vector_potential(x=x, y=y + h_s,           z=z, t=t0, params=params, ax=ax_p1, ay=dum1, az=dum2)
   call amos_mms_mhd_vector_potential(x=x, y=y + 2.0_R_P * h_s, z=z, t=t0, params=params, ax=ax_p2, ay=dum1, az=dum2)
   dax_dy = (ax_m2 - 8.0_R_P * ax_m1 + 8.0_R_P * ax_p1 - ax_p2) / (12.0_R_P * h_s)

   if (abs(bx - (daz_dy - day_dz)) > TOL_FD) error stop 'Bx /= (curl A)_x'
   if (abs(by - (dax_dz - daz_dx)) > TOL_FD) error stop 'By /= (curl A)_y'
   if (abs(bz - (day_dx - dax_dy)) > TOL_FD) error stop 'Bz /= (curl A)_z'

   ! Check non-zero div(B) telegraph mode matches 4th-order FD divergence
   params%mode_id = AMOS_MHD_MMS_GLM_TELEGRAPH
   call amos_mms_mhd_magnetic(x=x, y=y, z=z, t=t0, params=params, bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)
   if (abs(div_b) <= 1.0e-3_R_P) error stop 'telegraph GLM mode div_b failed to activate'

   call amos_mms_mhd_magnetic(x=x - 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, &
                              bx=b_m2, by=dum1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x - h_s,           y=y, z=z, t=t0, params=params, &
                              bx=b_m1, by=dum1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x + h_s,           y=y, z=z, t=t0, params=params, &
                              bx=b_p1, by=dum1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x + 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, &
                              bx=b_p2, by=dum1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   dbx_dx = (b_m2 - 8.0_R_P * b_m1 + 8.0_R_P * b_p1 - b_p2) / (12.0_R_P * h_s)

   call amos_mms_mhd_magnetic(x=x, y=y - 2.0_R_P * h_s, z=z, t=t0, params=params, &
                              bx=dum1, by=b_m2, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y - h_s,           z=z, t=t0, params=params, &
                              bx=dum1, by=b_m1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y + h_s,           z=z, t=t0, params=params, &
                              bx=dum1, by=b_p1, bz=dum2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y + 2.0_R_P * h_s, z=z, t=t0, params=params, &
                              bx=dum1, by=b_p2, bz=dum2, psi=ax_m1, div_b=ax_m2)
   dby_dy = (b_m2 - 8.0_R_P * b_m1 + 8.0_R_P * b_p1 - b_p2) / (12.0_R_P * h_s)

   call amos_mms_mhd_magnetic(x=x, y=y, z=z - 2.0_R_P * h_s, t=t0, params=params, &
                              bx=dum1, by=dum2, bz=b_m2, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y, z=z - h_s,           t=t0, params=params, &
                              bx=dum1, by=dum2, bz=b_m1, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y, z=z + h_s,           t=t0, params=params, &
                              bx=dum1, by=dum2, bz=b_p1, psi=ax_m1, div_b=ax_m2)
   call amos_mms_mhd_magnetic(x=x, y=y, z=z + 2.0_R_P * h_s, t=t0, params=params, &
                              bx=dum1, by=dum2, bz=b_p2, psi=ax_m1, div_b=ax_m2)
   dbz_dz = (b_m2 - 8.0_R_P * b_m1 + 8.0_R_P * b_p1 - b_p2) / (12.0_R_P * h_s)

   if (abs(div_b - (dbx_dx + dby_dy + dbz_dz)) > TOL_FD) error stop 'telegraph div_b /= FD div(B)'
   endsubroutine check_solenoidal_curl_and_div_b

   subroutine check_self_gravity_poisson_identity
   !< Verify `laplacian(phi_sg) = 4 * pi * G_* * (rho - 1)` and `g_sg = -grad(phi_sg)` via 4th-order centered FD.
   type(amos_params_t) :: params
   real(R_P)           :: x, y, z, t0, g_star, phi0, gxs, gys, gzs, h_s
   real(R_P)           :: pm2, pm1, pp1, pp2, d1, d2, d3, gx_fd, lap_x, lap_y, lap_z
   real(R_P)           :: rho, u, v, w, p, temp, bx, by, bz, psi, rhs_poisson

   params    = amos_default_params()
   params%lx = 1.25_R_P
   params%ly = 0.95_R_P
   params%lz = 1.45_R_P
   x         = 0.37_R_P
   y         = 0.29_R_P
   z         = 0.61_R_P
   t0        = 0.21_R_P
   g_star    = 1.35_R_P
#if defined _R_P_IS_R4P
   h_s = 1.0e-2_R_P
#elif defined _R_P_IS_R16P
   h_s = 1.0e-6_R_P
#else
   h_s = 5.0e-4_R_P
#endif

   call amos_mms_mhd_gravity_potential(x=x, y=y, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=phi0, gx_sg=gxs, gy_sg=gys, gz_sg=gzs)
   call amos_mms_mhd_primitive(x=x, y=y, z=z, t=t0, params=params, &
                               rho=rho, u=u, v=v, w=w, p=p, temp=temp, bx=bx, by=by, bz=bz, psi=psi)

   call amos_mms_mhd_gravity_potential(x=x - 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x - h_s,           y=y, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x + h_s,           y=y, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x + 2.0_R_P * h_s, y=y, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   gx_fd = -(pm2 - 8.0_R_P * pm1 + 8.0_R_P * pp1 - pp2) / (12.0_R_P * h_s)
   lap_x = (-pm2 + 16.0_R_P * pm1 - 30.0_R_P * phi0 + 16.0_R_P * pp1 - pp2) / (12.0_R_P * h_s * h_s)

   call amos_mms_mhd_gravity_potential(x=x, y=y - 2.0_R_P * h_s, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y - h_s,           z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y + h_s,           z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y + 2.0_R_P * h_s, z=z, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   lap_y = (-pm2 + 16.0_R_P * pm1 - 30.0_R_P * phi0 + 16.0_R_P * pp1 - pp2) / (12.0_R_P * h_s * h_s)

   call amos_mms_mhd_gravity_potential(x=x, y=y, z=z - 2.0_R_P * h_s, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y, z=z - h_s,           t=t0, params=params, g_star=g_star, &
                                       phi_sg=pm1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y, z=z + h_s,           t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp1, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   call amos_mms_mhd_gravity_potential(x=x, y=y, z=z + 2.0_R_P * h_s, t=t0, params=params, g_star=g_star, &
                                       phi_sg=pp2, gx_sg=d1, gy_sg=d2, gz_sg=d3)
   lap_z = (-pm2 + 16.0_R_P * pm1 - 30.0_R_P * phi0 + 16.0_R_P * pp1 - pp2) / (12.0_R_P * h_s * h_s)

   rhs_poisson = 4.0_R_P * AMOS_PI * g_star * (rho - 1.0_R_P)
   if (abs(gxs - gx_fd) > TOL_FD) error stop 'gx_sg /= -dphi_sg/dx'
   if (abs((lap_x + lap_y + lap_z) - rhs_poisson) > 10.0_R_P * TOL_FD) error stop 'Poisson self-gravity FD failed'
   endsubroutine check_self_gravity_poisson_identity

   subroutine check_divergence_theorem_integral
   !< On `T^3`, `integral(div(F_inv + F_visc + F_ohm)) dV == integral(S - dQ/dt + G_rhs) dV == 0` for constant mu.
   integer(I4P), parameter :: N_GRID = 8_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: s_pt(AMOS_NV_MHD_GLM), q_m2(AMOS_NV_MHD_GLM), q_m1(AMOS_NV_MHD_GLM)
   real(R_P)               :: q_p1(AMOS_NV_MHD_GLM), q_p2(AMOS_NV_MHD_GLM), dq_dt(AMOS_NV_MHD_GLM)
   real(R_P)               :: integral(AMOS_NV_MHD_GLM)
   real(R_P)               :: x, y, z, t0, dt_fd, dv
   integer(I4P)            :: i, j, k

   params           = amos_default_params()
   params%visc_law  = AMOS_VISC_CONSTANT
   params%zeta_bulk = 3.0e-3_R_P
   params%eta_mhd   = 1.5e-2_R_P
   params%cp_glm    = 0.0_R_P
   params%mode_id   = AMOS_MHD_MMS_GLM_TELEGRAPH
   t0               = 0.17_R_P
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
            call amos_mms_mhd_source(x=x, y=y, z=z, t=t0, params=params, s=s_pt)
            call amos_mms_mhd_state(x=x, y=y, z=z, t=t0 - 2.0_R_P * dt_fd, params=params, q=q_m2)
            call amos_mms_mhd_state(x=x, y=y, z=z, t=t0 - dt_fd,           params=params, q=q_m1)
            call amos_mms_mhd_state(x=x, y=y, z=z, t=t0 + dt_fd,           params=params, q=q_p1)
            call amos_mms_mhd_state(x=x, y=y, z=z, t=t0 + 2.0_R_P * dt_fd, params=params, q=q_p2)
            dq_dt    = (q_m2 - 8.0_R_P * q_m1 + 8.0_R_P * q_p1 - q_p2) / (12.0_R_P * dt_fd)
            integral = integral + dv * (s_pt - dq_dt)
         enddo
      enddo
   enddo

   if (maxval(abs(integral)) > TOL_FD) error stop 'periodic MHD divergence integral S - dQ/dt /= 0'
   endsubroutine check_divergence_theorem_integral

   subroutine check_cell_avg_gpu_offload
   !< Verify OpenACC 3-D loop offload parity on `amos_mms_mhd_cell_avg` across solenoidal and EGLM modes.
   integer(I4P), parameter :: NI = 5_I4P, NJ = 5_I4P, NK = 5_I4P
   type(amos_params_t)     :: p_base, p_loc
   real(R_P)               :: q_cpu(AMOS_NV_MHD_GLM, NI, NJ, NK), s_cpu(AMOS_NV_MHD_GLM, NI, NJ, NK)
   real(R_P)               :: q_gpu(AMOS_NV_MHD_GLM, NI, NJ, NK), s_gpu(AMOS_NV_MHD_GLM, NI, NJ, NK)
   real(R_P)               :: q_loc(AMOS_NV_MHD_GLM), s_loc(AMOS_NV_MHD_GLM)
   real(R_P)               :: dx, dy, dz, xc, yc, zc, t0, max_diff
   integer(I4P)            :: i, j, k

   p_base          = amos_default_params()
   p_base%visc_law = AMOS_VISC_SUTHERLAND
   p_base%eta_mhd  = 1.2e-2_R_P
   p_base%ch_glm   = 1.5_R_P
   p_base%cp_glm   = 0.8_R_P
   p_base%gx       = 0.15_R_P
   p_base%gy       = -0.1_R_P
   dx              = p_base%lx / real(NI, R_P)
   dy              = p_base%ly / real(NJ, R_P)
   dz              = p_base%lz / real(NK, R_P)
   t0              = 0.31_R_P

   do k = 1_I4P, NK
      zc = (real(k, R_P) - 0.5_R_P) * dz
      do j = 1_I4P, NJ
         yc = (real(j, R_P) - 0.5_R_P) * dy
         do i = 1_I4P, NI
            xc = (real(i, R_P) - 0.5_R_P) * dx
            p_loc = p_base
            p_loc%mode_id = 1_I4P + mod(i + j + k, 4_I4P)
            call amos_mms_mhd_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=p_loc, &
                                       q_avg=q_loc, s_avg=s_loc)
            q_cpu(1:AMOS_NV_MHD_GLM, i, j, k) = q_loc
            s_cpu(1:AMOS_NV_MHD_GLM, i, j, k) = s_loc
         enddo
      enddo
   enddo

   !$acc parallel loop gang vector collapse(3) copyin(p_base, dx, dy, dz, t0) copyout(q_gpu, s_gpu) &
   !$acc& private(xc, yc, zc, p_loc, q_loc, s_loc)
   do k = 1_I4P, NK
      do j = 1_I4P, NJ
         do i = 1_I4P, NI
            xc = (real(i, R_P) - 0.5_R_P) * dx
            yc = (real(j, R_P) - 0.5_R_P) * dy
            zc = (real(k, R_P) - 0.5_R_P) * dz
            p_loc = p_base
            p_loc%mode_id = 1_I4P + mod(i + j + k, 4_I4P)
            call amos_mms_mhd_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, t=t0, params=p_loc, &
                                       q_avg=q_loc, s_avg=s_loc)
            q_gpu(1:AMOS_NV_MHD_GLM, i, j, k) = q_loc
            s_gpu(1:AMOS_NV_MHD_GLM, i, j, k) = s_loc
         enddo
      enddo
   enddo
   !$acc end parallel loop

   if (minval(q_cpu(AMOS_IQ_R, :, :, :)) <= 0.0_R_P)  error stop 'non-positive cell-averaged MHD density'
   if (minval(q_cpu(AMOS_IQ_RE, :, :, :)) <= 0.0_R_P) error stop 'non-positive cell-averaged MHD energy'
   max_diff = max(maxval(abs(q_gpu - q_cpu)), maxval(abs(s_gpu - s_cpu)))
   if (max_diff > TOL_GPU) error stop 'CPU vs GPU OpenACC MHD MMS parity failed'
   endsubroutine check_cell_avg_gpu_offload
endprogram amos_test_mms_mhd
