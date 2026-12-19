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
