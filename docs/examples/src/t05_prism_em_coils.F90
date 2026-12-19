!< Tutorial Chapter 5: AGM elliptic circular coils, 3-D PEC-cavity Green's coils, and 3-D PEC sphere Mie scattering.
program t05_prism_em_coils
!run t05_prism_em_coils t05_prism_em_coils
use amos, only : I4P, R_P, AMOS_HALF_PI, AMOS_NV_MAXWELL, &
                 AMOS_CAVITY_COIL_HOLLOW_TORUS, &
                 amos_params_t, amos_default_params, &
                 amos_ellipke, amos_em_circular_loop_ab, &
                 amos_em_pec_cavity_coil_abj, amos_em_pec_cavity_coil_ewald_j, &
                 amos_em_mie_pec_phasor, amos_em_mie_pec_state
implicit none

call verify_agm_loop_and_pec_cavity
call verify_pec_sphere_mie

contains
   subroutine verify_agm_loop_and_pec_cavity
   type(amos_params_t) :: p_loop, p_cav
   real(R_P)           :: km, em_v, kc, ec, leg_err, m_v, om_v
   real(R_P)           :: a_loop(3), b_loop(3), a0(3), b0(3), j0(3), jew(3), b_axis, wall_err, x_ax, y_ax, z_ax
   integer(I4P)        :: i

   !region ellip_and_loop
   leg_err = 0.0_R_P
   do i = 1_I4P, 9_I4P
      m_v  = 0.1_R_P * real(i, R_P)
      om_v = 1.0_R_P - m_v
      call amos_ellipke(m_v, om_v, km, em_v)
      call amos_ellipke(om_v, m_v, kc, ec)
      leg_err = max(leg_err, abs(em_v * kc + ec * km - km * kc - AMOS_HALF_PI))
   enddo

   p_loop           = amos_default_params()
   p_loop%geom_a    = 0.45_R_P
   p_loop%amp       = 1.25_R_P
   p_loop%mu0_em    = 1.0_R_P
   p_loop%alpha_rot = 0.40_R_P
   p_loop%beta_rot  = 0.55_R_P
   x_ax = 0.30_R_P * sin(p_loop%beta_rot) * cos(p_loop%alpha_rot)
   y_ax = 0.30_R_P * sin(p_loop%beta_rot) * sin(p_loop%alpha_rot)
   z_ax = 0.30_R_P * cos(p_loop%beta_rot)
   call amos_em_circular_loop_ab(x_ax, y_ax, z_ax, p_loop, a_loop, b_loop)
   b_axis = (p_loop%mu0_em * p_loop%amp * p_loop%geom_a**2) / &
            (2.0_R_P * (p_loop%geom_a**2 + 0.09_R_P) * sqrt(p_loop%geom_a**2 + 0.09_R_P))
   !endregion ellip_and_loop

   !region pec_cavity_coil
   p_cav         = amos_default_params()
   p_cav%mode_id = AMOS_CAVITY_COIL_HOLLOW_TORUS
   p_cav%cx      = -0.5_R_P ; p_cav%cy = -0.5_R_P ; p_cav%cz = -0.5_R_P
   p_cav%lx      = 1.0_R_P  ; p_cav%ly = 1.0_R_P  ; p_cav%lz = 1.0_R_P
   p_cav%geom_a  = 0.16_R_P ; p_cav%geom_b = 0.12_R_P ; p_cav%geom_c = 0.15_R_P
   p_cav%amp     = 1.10_R_P

   call amos_em_pec_cavity_coil_abj(p_cav%cx, 0.10_R_P, -0.08_R_P, p_cav, a0, b0, j0)
   wall_err = max(abs(a0(2)), abs(a0(3)), abs(b0(1)))
   call amos_em_pec_cavity_coil_abj(0.12_R_P, p_cav%cy + p_cav%ly, 0.07_R_P, p_cav, a0, b0, j0)
   wall_err = max(wall_err, abs(a0(1)), abs(a0(3)), abs(b0(2)))
   call amos_em_pec_cavity_coil_abj(-0.09_R_P, 0.14_R_P, p_cav%cz + p_cav%lz, p_cav, a0, b0, j0)
   wall_err = max(wall_err, abs(a0(1)), abs(a0(2)), abs(b0(3)))

   call amos_em_pec_cavity_coil_abj(-0.11_R_P, 0.09_R_P, -0.07_R_P, p_cav, a0, b0, j0)
   call amos_em_pec_cavity_coil_ewald_j(-0.11_R_P, 0.09_R_P, -0.07_R_P, p_cav, jew)
   !endregion pec_cavity_coil

   print '(A,L2)', 'AGM Legendre identity & Biot-Savart (< 2e-15) :', &
         leg_err < 2.0e-15_R_P .and. maxval(abs(a_loop)) < 2.0e-15_R_P .and. &
         abs(sqrt(sum(b_loop * b_loop)) - b_axis) < 2.0e-15_R_P
   print '(A,L2)', 'PEC cavity wall n x A = 0, n . B = 0 (< 1e-14):', wall_err < 1.0e-14_R_P
   print '(A,L2)', 'PEC cavity modal vs Ewald J dual (< 5e-14)    :', maxval(abs(j0 - jew)) < 5.0e-14_R_P
   endsubroutine verify_agm_loop_and_pec_cavity

   subroutine verify_pec_sphere_mie
   type(amos_params_t) :: p_mie
   real(R_P)           :: eir(3), eii(3), bir(3), bii(3), esr(3), esi(3), bsr(3), bsi(3)
   real(R_P)           :: etr(3), eti(3), btr(3), bti(3), nhat(3), c_re(3), c_im(3)
   real(R_P)           :: q_in(AMOS_NV_MAXWELL), th, ph, x, y, z, max_bc
   integer(I4P)        :: s

   !region pec_mie_surface
   p_mie           = amos_default_params()
   p_mie%geom_a    = 0.40_R_P
   p_mie%omega_pe  = 4.20_R_P
   p_mie%c_light   = 1.00_R_P
   p_mie%alpha_rot = 0.35_R_P
   p_mie%beta_rot  = 0.48_R_P

   call amos_em_mie_pec_state(0.05_R_P, -0.03_R_P, 0.04_R_P, 0.25_R_P, p_mie, q_in)
   max_bc = maxval(abs(q_in))
   do s = 0_I4P, 8_I4P
      th   = real(s, R_P) * (2.0_R_P * AMOS_HALF_PI) / 8.0_R_P
      ph   = 0.60_R_P * real(s, R_P)
      nhat = [sin(th) * cos(ph), sin(th) * sin(ph), cos(th)]
      x    = p_mie%geom_a * nhat(1) ; y = p_mie%geom_a * nhat(2) ; z = p_mie%geom_a * nhat(3)
      call amos_em_mie_pec_phasor(x, y, z, p_mie, eir, eii, bir, bii, esr, esi, bsr, bsi)
      etr  = eir + esr ; eti = eii + esi
      btr  = bir + bsr ; bti = bii + bsi
      c_re = [nhat(2)*etr(3) - nhat(3)*etr(2), nhat(3)*etr(1) - nhat(1)*etr(3), nhat(1)*etr(2) - nhat(2)*etr(1)]
      c_im = [nhat(2)*eti(3) - nhat(3)*eti(2), nhat(3)*eti(1) - nhat(1)*eti(3), nhat(1)*eti(2) - nhat(2)*eti(1)]
      max_bc = max(max_bc, maxval(abs(c_re)), maxval(abs(c_im)), abs(sum(nhat * btr)), abs(sum(nhat * bti)))
   enddo
   !endregion pec_mie_surface

   print '(A,L2)', '3-D PEC sphere Mie BCs & interior 0 (< 1e-13) :', max_bc < 1.0e-13_R_P
   endsubroutine verify_pec_sphere_mie
endprogram t05_prism_em_coils
