!< Tutorial Chapter 3: curved level-set Navier-Stokes MMS, sphere loads, and 3-D-tilted supersonic Blasius BVPs.
program t03_sharp_ib_wakes
!run t03_sharp_ib_wakes t03_sharp_ib_wakes
use amos, only : I4P, R_P, AMOS_PI, AMOS_TWO_PI, &
                 AMOS_VISC_SUTHERLAND, AMOS_WALL_ISOTHERMAL, AMOS_WALL_ADIABATIC, &
                 AMOS_BL_CROCCO_M4P0_POW_ISO, &
                 amos_params_t, amos_default_params, &
                 amos_gl4_point, amos_gl4_weight, &
                 amos_levelset_from_params, &
                 amos_mms_ns_ib_primitive, amos_mms_ns_ib_surface_traction, amos_mms_ns_ib_exact_sphere_loads, &
                 amos_ode_bl_find_mode, amos_ode_bl_frame, amos_ode_bl_similarity, amos_ode_bl_primitive
implicit none

call verify_curved_ib_bcs_and_loads
call verify_tilted_supersonic_bl

contains
   subroutine verify_curved_ib_bcs_and_loads
   !< Check isothermal and adiabatic no-slip sphere BCs on phi = 0 and integrate surface tractions vs closed-form loads.
   integer(I4P), parameter :: N_MU = 8_I4P, N_PH = 16_I4P
   type(amos_params_t)     :: params
   real(R_P)               :: phi, gphi(3), nvec(3), gnorm
   real(R_P)               :: rho, u, v, w, p, temp, p_s, tau_n(3), dtn
   real(R_P)               :: dmu, dph, mu_c, ph_c, mu_q, ph_q, w_mu, w_ph, sin_th, ds, nx, x, y, z, t0
   real(R_P)               :: f_px, f_vx, q_int, c_dp_q, c_dv_q, nu_q, c_dp_ex, c_dv_ex, nu_ex
   real(R_P)               :: max_u_wall, max_t_iso, max_dtn_adi
   integer(I4P)            :: im, ip, qm, qp

   !region sphere_setup
   params          = amos_default_params()
   params%cx       = 0.10_R_P
   params%cy       = -0.05_R_P
   params%cz       = 0.08_R_P
   params%geom_a   = 0.45_R_P
   params%geom_b   = 0.45_R_P
   params%geom_c   = 0.45_R_P
   params%t_wall   = 1.40_R_P
   params%visc_law = AMOS_VISC_SUTHERLAND
   t0              = 0.25_R_P
   !endregion sphere_setup

   dmu         = 2.0_R_P / real(N_MU, R_P)
   dph         = AMOS_TWO_PI / real(N_PH, R_P)
   f_px        = 0.0_R_P
   f_vx        = 0.0_R_P
   q_int       = 0.0_R_P
   max_u_wall  = 0.0_R_P
   max_t_iso   = 0.0_R_P
   max_dtn_adi = 0.0_R_P

   do im = 1_I4P, N_MU
      mu_c = -1.0_R_P + (real(im, R_P) - 0.5_R_P) * dmu
      do qm = 1_I4P, 4_I4P
         mu_q   = amos_gl4_point(xc=mu_c, dx=dmu, q=qm)
         w_mu   = amos_gl4_weight(q=qm) * dmu
         sin_th = sqrt(max(0.0_R_P, 1.0_R_P - mu_q * mu_q))
         do ip = 1_I4P, N_PH
            ph_c = (real(ip, R_P) - 0.5_R_P) * dph
            do qp = 1_I4P, 4_I4P
               ph_q = amos_gl4_point(xc=ph_c, dx=dph, q=qp)
               w_ph = amos_gl4_weight(q=qp) * dph
               ds   = (params%geom_a * params%geom_a) * w_mu * w_ph
               nx   = sin_th * cos(ph_q)
               x    = params%cx + params%geom_a * nx
               y    = params%cy + params%geom_a * sin_th * sin(ph_q)
               z    = params%cz + params%geom_a * mu_q

               !region sphere_traction
               params%wall_bc = AMOS_WALL_ISOTHERMAL
               call amos_levelset_from_params(x=x, y=y, z=z, params=params, &
                                              phi=phi, grad_phi=gphi, normal=nvec, grad_norm=gnorm)
               call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t0, params=params, &
                                             rho=rho, u=u, v=v, w=w, p=p, temp=temp)
               call amos_mms_ns_ib_surface_traction(x=x, y=y, z=z, t=t0, params=params, &
                                                    p_surf=p_s, tau_n=tau_n, dtemp_dn=dtn)
               !endregion sphere_traction
               max_u_wall = max(max_u_wall, sqrt(u * u + v * v + w * w), abs(phi))
               max_t_iso  = max(max_t_iso,  abs(temp - params%t_wall))
               f_px       = f_px + (-p_s * nx) * ds
               f_vx       = f_vx + tau_n(1) * ds
               q_int      = q_int + dtn * ds

               params%wall_bc = AMOS_WALL_ADIABATIC
               call amos_mms_ns_ib_surface_traction(x=x, y=y, z=z, t=t0, params=params, &
                                                    p_surf=p_s, tau_n=tau_n, dtemp_dn=dtn)
               max_dtn_adi = max(max_dtn_adi, abs(dtn))
            enddo
         enddo
      enddo
   enddo

   params%wall_bc = AMOS_WALL_ISOTHERMAL
   c_dp_q = f_px  / (0.5_R_P * AMOS_PI * params%geom_a * params%geom_a)
   c_dv_q = f_vx  / (0.5_R_P * AMOS_PI * params%geom_a * params%geom_a)
   nu_q   = q_int / (2.0_R_P * AMOS_PI * params%geom_a * params%t_wall)
   call amos_mms_ns_ib_exact_sphere_loads(t=t0, params=params, c_dp=c_dp_ex, c_dv=c_dv_ex, nu_surf=nu_ex)

   if (rho <= 0.0_R_P .or. p <= 0.0_R_P .or. gnorm <= 0.0_R_P .or. abs(sum(nvec * nvec) - 1.0_R_P) > 1.0e-14_R_P) then
      error stop 'invalid level-set or thermodynamic state'
   endif
   print '(A,L2)', 'curved wall no-slip & T == Tw (< 1e-15) :', &
         max_u_wall < 1.0e-15_R_P .and. max_t_iso < 1.0e-15_R_P
   print '(A,L2)', 'adiabatic wall grad(T).n == 0 (< 1e-15) :', max_dtn_adi < 1.0e-15_R_P
   print '(A,L2)', 'closed-form (C_dp, C_dv, Nu)  (< 1e-13) :', &
         max(abs(c_dp_q - c_dp_ex), abs(c_dv_q - c_dv_ex), abs(nu_q - nu_ex)) < 1.0e-13_R_P
   if (abs(gphi(1)) < -1.0_R_P) error stop 'unreachable'
   endsubroutine verify_curved_ib_bcs_and_loads

   subroutine verify_tilted_supersonic_bl
   !< Evaluate a 3-D-tilted Mach 2 Sutherland adiabatic plate and check Mach 4 Pr = 1 Crocco-Busemann enthalpy.
   type(amos_params_t) :: p_ax, p_rot
   real(R_P)           :: e_s(3), e_n(3), e_b(3), x_rot(3)
   real(R_P)           :: r0, u0, v0, w0, pr0, t0, rr, ur, vr, wr, prr, tr
   real(R_P)           :: zeta, u_nd, g_nd, v_nd, ec_half, g_cb, max_cb, rot_err
   integer(I4P)        :: mode_m2, iz

   !region bl_tilted_eval
   mode_m2        = amos_ode_bl_find_mode(mach_inf=2.0_R_P, visc_law=AMOS_VISC_SUTHERLAND, &
                                          wall_bc=AMOS_WALL_ADIABATIC, prandtl=0.71_R_P)
   p_ax           = amos_default_params()
   p_ax%re_inf    = 1.0e4_R_P
   p_ax%mode_id   = mode_m2

   p_rot           = p_ax
   p_rot%cx        = 0.20_R_P
   p_rot%cy        = -0.15_R_P
   p_rot%cz        = 0.10_R_P
   p_rot%alpha_rot = 0.58_R_P
   p_rot%beta_rot  = -0.37_R_P
   call amos_ode_bl_frame(alpha=p_rot%alpha_rot, beta=p_rot%beta_rot, e_s=e_s, e_n=e_n, e_b=e_b)

   x_rot = [p_rot%cx, p_rot%cy, p_rot%cz] + 0.40_R_P * e_s + 0.02_R_P * e_n + 0.11_R_P * e_b
   call amos_ode_bl_primitive(x=0.40_R_P, y=0.02_R_P, z=0.11_R_P, params=p_ax, &
                              rho=r0, u=u0, v=v0, w=w0, p=pr0, temp=t0)
   call amos_ode_bl_primitive(x=x_rot(1), y=x_rot(2), z=x_rot(3), params=p_rot, &
                              rho=rr, u=ur, v=vr, w=wr, p=prr, temp=tr)
   !endregion bl_tilted_eval

   rot_err = max(abs(rr - r0), abs(prr - pr0), abs(tr - t0), &
                 abs((ur * e_s(1) + vr * e_s(2) + wr * e_s(3)) - u0), &
                 abs((ur * e_n(1) + vr * e_n(2) + wr * e_n(3)) - v0), &
                 abs(ur * e_b(1) + vr * e_b(2) + wr * e_b(3) - w0))

   max_cb  = 0.0_R_P
   ec_half = 0.5_R_P * 0.4_R_P * 16.0_R_P
   do iz = 0_I4P, 100_I4P
      zeta   = 15.0_R_P * real(iz, R_P) / 100.0_R_P
      call amos_ode_bl_similarity(mode_id=AMOS_BL_CROCCO_M4P0_POW_ISO, zeta=zeta, u_nd=u_nd, g_nd=g_nd, v_nd=v_nd)
      g_cb   = 2.0_R_P + (1.0_R_P - 2.0_R_P + ec_half) * u_nd - ec_half * (u_nd * u_nd)
      max_cb = max(max_cb, abs(g_nd - g_cb))
   enddo
   if (v_nd <= 0.0_R_P) error stop 'invalid v_nd'

   print '(A,I2,A,L2)', 'Mach 2 Sutherland adiabatic mode ID     :', mode_m2, &
                        '   SO(3) frame invariant (< 1e-14) :', rot_err < 1.0e-14_R_P
   print '(A,L2)',      'Mach 4 Pr=1 Crocco-Busemann (< 1e-13)   :', max_cb < 1.0e-13_R_P
   endsubroutine verify_tilted_supersonic_bl
endprogram t03_sharp_ib_wakes
