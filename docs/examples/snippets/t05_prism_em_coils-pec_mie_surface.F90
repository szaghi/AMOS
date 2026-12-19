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
