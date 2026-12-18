!< AMOS test: Clenshaw-embedded 3-D-tilted supersonic compressible Blasius and Crocco-Busemann BVPs (`amos_ode_bl`).
program amos_test_ode_bl
!< Verify wall/freestream boundary conditions, classical Blasius shear, exact `Pr = 1` Crocco-Busemann enthalpy
!< integrals (`<= 1e-13` in R8P), 3-D SO(3) tilted-plate rotation invariance, and OpenACC CPU-GPU offload parity.
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RE, &
                 AMOS_VISC_SUTHERLAND, AMOS_VISC_POWER, &
                 AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC, &
                 AMOS_BL_N_MODES, &
                 AMOS_BL_CROCCO_M2P0_SUTH_ADI, AMOS_BL_CROCCO_M4P0_POW_ISO, &
                 AMOS_BL_BLASIUS_M0P5_CONST_ADI, &
                 amos_params_t, amos_default_params, &
                 amos_ode_bl_find_mode, amos_ode_bl_frame, &
                 amos_ode_bl_wall_metadata, amos_ode_bl_similarity, &
                 amos_ode_bl_primitive, amos_ode_bl_state, amos_ode_bl_cell_avg
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_ROUND  = 2.0e-5_R_P
real(R_P), parameter :: TOL_CROCCO = 5.0e-5_R_P
real(R_P), parameter :: TOL_GPU    = 2.0e-5_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_ROUND  = 5.0e-15_R_P
real(R_P), parameter :: TOL_CROCCO = 5.0e-14_R_P
real(R_P), parameter :: TOL_GPU    = 1.0e-31_R_P
#else
real(R_P), parameter :: TOL_ROUND  = 2.0e-14_R_P
real(R_P), parameter :: TOL_CROCCO = 1.0e-13_R_P
real(R_P), parameter :: TOL_GPU    = 1.0e-14_R_P
#endif

call check_catalog_and_blasius_shear
call check_crocco_busemann_identity
call check_3d_tilted_frame_invariance
call check_openacc_gpu_parity

print '(A)', 'amos_test_ode_bl: ok'

contains
   subroutine check_catalog_and_blasius_shear
   !< Verify all 15 presets satisfy wall (`u = 0, v = 0, T = Tw`) and freestream (`u = 1, T = 1`) limits, plus
   !< classical Blasius wall shear `f''(0) = 0.469599988361` under constant viscosity (`C = 1`).
   real(R_P)    :: mach_m, pr_m, fpp_w, g_w, gp_w, u0, g0, v0, u_inf, g_inf, v_inf
   integer(I4P) :: m, found

   found = amos_ode_bl_find_mode(mach_inf=2.0_R_P, visc_law=AMOS_VISC_SUTHERLAND, &
                                 wall_bc=AMOS_WALL_ADIABATIC, prandtl=0.71_R_P)
   if (found /= 5_I4P) error stop 'failed to locate m2p0_suth_adi preset'

   found = amos_ode_bl_find_mode(mach_inf=9.5_R_P, visc_law=AMOS_VISC_POWER, &
                                 wall_bc=AMOS_WALL_ISOTHERMAL, prandtl=0.71_R_P)
   if (found /= 0_I4P) error stop 'unmatched Mach number did not return 0'

   call amos_ode_bl_wall_metadata(mode_id=AMOS_BL_BLASIUS_M0P5_CONST_ADI, mach_inf=mach_m, prandtl=pr_m, &
                                  fpp_wall=fpp_w, g_wall=g_w, gp_wall=gp_w)
   if (abs(fpp_w - 0.469599988361_R_P) > max(1.0e-11_R_P, TOL_ROUND)) then
      error stop 'classical Blasius f''''(0) shear mismatch'
   endif

   do m = 1_I4P, AMOS_BL_N_MODES
      call amos_ode_bl_wall_metadata(mode_id=m, mach_inf=mach_m, prandtl=pr_m, fpp_wall=fpp_w, g_wall=g_w, gp_wall=gp_w)
      call amos_ode_bl_similarity(mode_id=m, zeta=0.0_R_P, u_nd=u0, g_nd=g0, v_nd=v0)
      call amos_ode_bl_similarity(mode_id=m, zeta=30.0_R_P, u_nd=u_inf, g_nd=g_inf, v_nd=v_inf)
      if (abs(u0) > TOL_ROUND .or. abs(v0) > TOL_ROUND) error stop 'non-zero wall velocity in similarity table'
      if (abs(g0 - g_w) > 5.0_R_P * TOL_ROUND) error stop 'wall temperature mismatch in similarity table'
      if (abs(u_inf - 1.0_R_P) > 5.0_R_P * TOL_ROUND) error stop 'freestream u_nd /= 1'
      if (abs(g_inf - 1.0_R_P) > 5.0_R_P * TOL_ROUND) error stop 'freestream g_nd /= 1'
      if (v_inf <= 0.0_R_P) error stop 'non-positive displacement thickness limit v_inf'
   enddo
   endsubroutine check_catalog_and_blasius_shear

   subroutine check_crocco_busemann_identity
   !< Verify `Pr = 1` Crocco-Busemann enthalpy integral identity to `<= 1e-13` across 200 wall-normal stations.
   integer(I4P), parameter :: N_Z = 200_I4P
   real(R_P)               :: zeta, u_nd, g_nd, v_nd, ec_half, g_cb, max_err
   integer(I4P)            :: iz

   max_err = 0.0_R_P
   do iz = 0_I4P, N_Z
      zeta = 20.0_R_P * real(iz, R_P) / real(N_Z, R_P)

      ! Adiabatic M = 2.0, Sutherland, Pr = 1.0: g = 1 + 0.5*(gamma-1)*M^2*(1 - u^2)
      ec_half = 0.5_R_P * 0.4_R_P * 4.0_R_P
      call amos_ode_bl_similarity(mode_id=AMOS_BL_CROCCO_M2P0_SUTH_ADI, zeta=zeta, u_nd=u_nd, g_nd=g_nd, v_nd=v_nd)
      g_cb    = 1.0_R_P + ec_half * (1.0_R_P - u_nd * u_nd)
      max_err = max(max_err, abs(g_nd - g_cb))

      ! Isothermal Tw/Tinf = 2.0, M = 4.0, Power-law, Pr = 1.0: g = gw + (1 - gw + ec_half)*u - ec_half*u^2
      ec_half = 0.5_R_P * 0.4_R_P * 16.0_R_P
      call amos_ode_bl_similarity(mode_id=AMOS_BL_CROCCO_M4P0_POW_ISO, zeta=zeta, u_nd=u_nd, g_nd=g_nd, v_nd=v_nd)
      g_cb    = 2.0_R_P + (1.0_R_P - 2.0_R_P + ec_half) * u_nd - ec_half * (u_nd * u_nd)
      max_err = max(max_err, abs(g_nd - g_cb))
   enddo

   if (max_err > TOL_CROCCO) error stop 'Crocco-Busemann Pr = 1 enthalpy integral residual exceeded 1e-13'
   endsubroutine check_crocco_busemann_identity

   subroutine check_3d_tilted_frame_invariance
   !< Verify SO(3) invariance: evaluating at rotated physical point `x = c + xs_off*e_s + yn*e_n + zb*e_b` gives
   !< identical `(rho, p, T, u.e_s, u.e_n)` and `u.e_b == 0` across arbitrary `(alpha, beta)`.
   type(amos_params_t) :: p0, pr
   real(R_P)           :: e_s(3), e_n(3), e_b(3), x_pt, y_pt, z_pt
   real(R_P)           :: rho0, u0, v0, w0, pr0, t0
   real(R_P)           :: rhor, ur, vr, wr, prr, tr, us_rot, vn_rot, wb_rot
   real(R_P)           :: rhow, uw, vw, ww, prw, tw, qw(AMOS_NV_NS)

   p0         = amos_default_params()
   p0%re_inf  = 1.0e4_R_P
   p0%mode_id = 9_I4P ! M = 4.0 Sutherland adiabatic

   call amos_ode_bl_primitive(x=0.35_R_P, y=0.025_R_P, z=0.0_R_P, params=p0, &
                              rho=rho0, u=u0, v=v0, w=w0, p=pr0, temp=t0)

   pr           = p0
   pr%cx        = -0.15_R_P
   pr%cy        = 0.22_R_P
   pr%cz        = -0.09_R_P
   pr%alpha_rot = 0.63_R_P
   pr%beta_rot  = -0.41_R_P
   call amos_ode_bl_frame(alpha=pr%alpha_rot, beta=pr%beta_rot, e_s=e_s, e_n=e_n, e_b=e_b)

   ! Orthonormality check
   if (abs(e_s(1)*e_n(1) + e_s(2)*e_n(2) + e_s(3)*e_n(3)) > TOL_ROUND) error stop 'e_s . e_n /= 0'
   if (abs(e_s(1)*e_b(1) + e_s(2)*e_b(2) + e_s(3)*e_b(3)) > TOL_ROUND) error stop 'e_s . e_b /= 0'
   if (abs(e_n(1)*e_b(1) + e_n(2)*e_b(2) + e_n(3)*e_b(3)) > TOL_ROUND) error stop 'e_n . e_b /= 0'

   x_pt = pr%cx + 0.35_R_P * e_s(1) + 0.025_R_P * e_n(1) - 0.77_R_P * e_b(1)
   y_pt = pr%cy + 0.35_R_P * e_s(2) + 0.025_R_P * e_n(2) - 0.77_R_P * e_b(2)
   z_pt = pr%cz + 0.35_R_P * e_s(3) + 0.025_R_P * e_n(3) - 0.77_R_P * e_b(3)
   call amos_ode_bl_primitive(x=x_pt, y=y_pt, z=z_pt, params=pr, rho=rhor, u=ur, v=vr, w=wr, p=prr, temp=tr)

   us_rot = ur * e_s(1) + vr * e_s(2) + wr * e_s(3)
   vn_rot = ur * e_n(1) + vr * e_n(2) + wr * e_n(3)
   wb_rot = ur * e_b(1) + vr * e_b(2) + wr * e_b(3)

   if (abs(rhor - rho0) > 4.0_R_P * TOL_ROUND) error stop 'rotated BL density mismatch'
   if (abs(tr - t0) > 4.0_R_P * TOL_ROUND)     error stop 'rotated BL temperature mismatch'
   if (abs(us_rot - u0) > 4.0_R_P * TOL_ROUND) error stop 'rotated BL streamwise velocity mismatch'
   if (abs(vn_rot - v0) > 4.0_R_P * TOL_ROUND) error stop 'rotated BL wall-normal velocity mismatch'
   if (abs(wb_rot) > 4.0_R_P * TOL_ROUND)      error stop 'non-zero spanwise velocity in 3-D tilted BL'

   ! Exact no-slip on tilted wall `y_n = 0`
   x_pt = pr%cx + 0.35_R_P * e_s(1) + 0.50_R_P * e_b(1)
   y_pt = pr%cy + 0.35_R_P * e_s(2) + 0.50_R_P * e_b(2)
   z_pt = pr%cz + 0.35_R_P * e_s(3) + 0.50_R_P * e_b(3)
   call amos_ode_bl_primitive(x=x_pt, y=y_pt, z=z_pt, params=pr, rho=rhow, u=uw, v=vw, w=ww, p=prw, temp=tw)
   call amos_ode_bl_state(x=x_pt, y=y_pt, z=z_pt, params=pr, q=qw)
   if (max(abs(uw), max(abs(vw), abs(ww))) > 4.0_R_P * TOL_ROUND) error stop 'tilted wall no-slip failed'
   if (abs(qw(AMOS_IQ_R) - rhow) > TOL_ROUND) error stop 'tilted wall conservative state density mismatch'
   endsubroutine check_3d_tilted_frame_invariance

   subroutine check_openacc_gpu_parity
   !< Verify OpenACC 3-D GPU offload parity (`<= 1e-14` in R8P) across all 15 boundary-layer modes simultaneously.
   integer(I4P), parameter :: NI = 4_I4P, NJ = 4_I4P
   type(amos_params_t)     :: p_base, p_loc
   real(R_P)               :: q_cpu(AMOS_NV_NS, NI, NJ, AMOS_BL_N_MODES)
   real(R_P)               :: q_gpu(AMOS_NV_NS, NI, NJ, AMOS_BL_N_MODES)
   real(R_P)               :: q_loc(AMOS_NV_NS), xc, yc, zc, dx, max_diff
   integer(I4P)            :: i, j, m

   p_base           = amos_default_params()
   p_base%re_inf    = 5.0e3_R_P
   p_base%alpha_rot = 0.28_R_P
   p_base%beta_rot  = -0.19_R_P
   dx               = 0.04_R_P

   do m = 1_I4P, AMOS_BL_N_MODES
      p_loc         = p_base
      p_loc%mode_id = m
      zc            = 0.05_R_P * real(m, R_P)
      do j = 1_I4P, NJ
         yc = (real(j, R_P) - 0.5_R_P) * dx
         do i = 1_I4P, NI
            xc = 0.1_R_P + (real(i, R_P) - 0.5_R_P) * dx
            call amos_ode_bl_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dx, dz=dx, params=p_loc, q_avg=q_loc)
            q_cpu(1:AMOS_NV_NS, i, j, m) = q_loc
         enddo
      enddo
   enddo

   !$acc parallel loop gang vector collapse(3) copyin(p_base, dx) copyout(q_gpu) private(p_loc, xc, yc, zc, q_loc)
   do m = 1_I4P, AMOS_BL_N_MODES
      do j = 1_I4P, NJ
         do i = 1_I4P, NI
            p_loc         = p_base
            p_loc%mode_id = m
            xc            = 0.1_R_P + (real(i, R_P) - 0.5_R_P) * dx
            yc            = (real(j, R_P) - 0.5_R_P) * dx
            zc            = 0.05_R_P * real(m, R_P)
            call amos_ode_bl_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dx, dz=dx, params=p_loc, q_avg=q_loc)
            q_gpu(1:AMOS_NV_NS, i, j, m) = q_loc
         enddo
      enddo
   enddo
   !$acc end parallel loop

   if (minval(q_cpu(AMOS_IQ_R, :, :, :)) <= 0.0_R_P)  error stop 'non-positive BL cell-avg density'
   if (minval(q_cpu(AMOS_IQ_RE, :, :, :)) <= 0.0_R_P) error stop 'non-positive BL cell-avg total energy'
   max_diff = maxval(abs(q_gpu - q_cpu))
   if (max_diff > TOL_GPU) error stop 'CPU vs GPU OpenACC tilted BL Clenshaw parity failed'
   endsubroutine check_openacc_gpu_parity
endprogram amos_test_ode_bl
