!< Tutorial Chapter 4: 9-variable visco-resistive MHD MMS, rotated Becker fast-MHD shocks, and tearing modes.
program t04_mhd_shocks_tearing
!run t04_mhd_shocks_tearing t04_mhd_shocks_tearing
use amos, only : R_P, AMOS_NV_NS, AMOS_NV_MHD, AMOS_NV_MHD_GLM, &
                 AMOS_IQ_R, AMOS_IQ_RU, AMOS_IQ_RV, AMOS_IQ_RW, AMOS_IQ_RE, &
                 AMOS_IQ_BX, AMOS_IQ_BY, AMOS_IQ_BZ, AMOS_IQ_PSI, &
                 AMOS_VISC_SUTHERLAND, &
                 AMOS_MHD_MMS_HYDRO, AMOS_MHD_MMS_SOLENOIDAL, AMOS_MHD_MMS_SELF_GRAVITY, &
                 AMOS_MHD_BECKER_MF2P2_SUTH, AMOS_MHD_TEARING_S100_GUIDE, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source, &
                 amos_mms_mhd_magnetic, amos_mms_mhd_state, amos_mms_mhd_source, &
                 amos_ode_mhd_frame, amos_ode_mhd_metadata, amos_ode_mhd_shock_jumps, &
                 amos_ode_mhd_tearing_eq_source, amos_ode_mhd_cell_avg
implicit none

call verify_mhd_mms_modes
call verify_rotated_becker_and_tearing

contains
   pure function mhd_flux_n(gamma_v, q) result(f)
   real(R_P), intent(in) :: gamma_v, q(AMOS_NV_MHD)
   real(R_P)             :: f(AMOS_NV_MHD)
   real(R_P)             :: rho, u, v, w, bx, by, bz, pb, p, pt, ub
   rho = q(AMOS_IQ_R)
   u   = q(AMOS_IQ_RU) / rho ; v = q(AMOS_IQ_RV) / rho ; w = q(AMOS_IQ_RW) / rho
   bx  = q(AMOS_IQ_BX)       ; by = q(AMOS_IQ_BY)      ; bz = q(AMOS_IQ_BZ)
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
   endfunction mhd_flux_n

   subroutine verify_mhd_mms_modes
   type(amos_params_t) :: params
   real(R_P)           :: q_ns(AMOS_NV_NS), s_ns(AMOS_NV_NS)
   real(R_P)           :: q_mhd(AMOS_NV_MHD_GLM), s_mhd(AMOS_NV_MHD_GLM)
   real(R_P)           :: bx, by, bz, psi, div_b, ns_diff

   !region mhd_mms_modes
   params          = amos_default_params()
   params%visc_law = AMOS_VISC_SUTHERLAND
   params%mode_id  = AMOS_MHD_MMS_HYDRO
   call amos_mms_ns_periodic_state(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, q=q_ns)
   call amos_mms_ns_periodic_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_ns)
   call amos_mms_mhd_state(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, q=q_mhd)
   call amos_mms_mhd_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_mhd)
   ns_diff = max(maxval(abs(q_mhd(1:AMOS_NV_NS) - q_ns)), &
                 maxval(abs(s_mhd(1:AMOS_NV_NS) - s_ns)), &
                 maxval(abs(q_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))), &
                 maxval(abs(s_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))))

   params%mode_id = AMOS_MHD_MMS_SOLENOIDAL
   call amos_mms_mhd_magnetic(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, &
                              bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)

   params%mode_id = AMOS_MHD_MMS_SELF_GRAVITY
   call amos_mms_mhd_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_mhd)
   !endregion mhd_mms_modes

   if (bx * bx + by * by + bz * bz <= 0.0_R_P .or. abs(psi) > 0.0_R_P) error stop 'invalid solenoidal B'
   print '(A,L2)', 'B = 0 bitwise NS reduction (diff == 0)  :', ns_diff <= 0.0_R_P
   print '(A,L2)', 'solenoidal curl(A) |div(B)| < 1e-15     :', abs(div_b) < 1.0e-15_R_P
   endsubroutine verify_mhd_mms_modes

   subroutine verify_rotated_becker_and_tearing
   type(amos_params_t) :: params
   real(R_P)           :: e_n(3), e_t(3), e_b(3)
   real(R_P)           :: ql(AMOS_NV_MHD), qr(AMOS_NV_MHD), fl(AMOS_NV_MHD), fr(AMOS_NV_MHD)
   real(R_P)           :: q_avg(AMOS_NV_MHD_GLM), s_eq(AMOS_NV_MHD_GLM)
   real(R_P)           :: gamma_mhd, mu0, eta, pr, gamma_tear, k_tear
   logical             :: is_tear

   !region becker_and_tearing
   params           = amos_default_params()
   params%mode_id   = AMOS_MHD_BECKER_MF2P2_SUTH
   params%alpha_rot = 0.52_R_P
   params%beta_rot  = -0.34_R_P
   call amos_ode_mhd_frame(alpha=params%alpha_rot, beta=params%beta_rot, e_n=e_n, e_t=e_t, e_b=e_b)
   call amos_ode_mhd_metadata(mode_id=params%mode_id, is_tearing=is_tear, gamma_mhd=gamma_mhd, &
                              mu0=mu0, eta=eta, prandtl=pr, growth_rate=gamma_tear, k_tear=k_tear)
   call amos_ode_mhd_shock_jumps(mode_id=params%mode_id, q_left=ql, q_right=qr)
   call amos_ode_mhd_cell_avg(xc=0.05_R_P, yc=-0.02_R_P, zc=0.01_R_P, &
                              dx=0.04_R_P, dy=0.04_R_P, dz=0.04_R_P, t=0.0_R_P, params=params, q_avg=q_avg)

   params%mode_id = AMOS_MHD_TEARING_S100_GUIDE
   params%amp     = 1.0e-2_R_P
   call amos_ode_mhd_metadata(mode_id=params%mode_id, is_tearing=is_tear, gamma_mhd=gamma_mhd, &
                              mu0=mu0, eta=eta, prandtl=pr, growth_rate=gamma_tear, k_tear=k_tear)
   call amos_ode_mhd_tearing_eq_source(x=0.10_R_P, y=-0.05_R_P, z=0.03_R_P, params=params, s_eq=s_eq)
   !endregion becker_and_tearing

   fl = mhd_flux_n(gamma_mhd, ql)
   fr = mhd_flux_n(gamma_mhd, qr)
   if (.not. is_tear .or. mu0 <= 0.0_R_P .or. eta <= 0.0_R_P .or. pr <= 0.0_R_P .or. k_tear <= 0.0_R_P) then
      error stop 'invalid tearing metadata'
   endif
   if (q_avg(AMOS_IQ_R) <= 0.0_R_P .or. maxval(abs(s_eq)) <= 0.0_R_P .or. abs(sum(e_n * e_b)) > 1.0e-15_R_P) then
      error stop 'invalid rotated MHD evaluation'
   endif
   print '(A,L2)',   'Becker Mf=2.2 Rankine-Hugoniot < 1e-14  :', maxval(abs(fr - fl)) < 1.0e-14_R_P
   print '(A,F8.5)', 'S=100 guide-field tearing growth gamma  :', gamma_tear
   endsubroutine verify_rotated_becker_and_tearing
endprogram t04_mhd_shocks_tearing
