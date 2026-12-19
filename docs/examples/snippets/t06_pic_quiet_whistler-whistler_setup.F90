p_wh           = amos_default_params()
p_wh%mode_id   = AMOS_PIC_COLD_WHISTLER
p_wh%amp       = 0.85_R_P          ! finite wave amplitude B_w / B_0 = 0.85
p_wh%q_charge  = -1.0_R_P
p_wh%m_mass    = 1.0_R_P
p_wh%omega_pe  = 1.6_R_P
p_wh%omega_ce  = 2.4_R_P
p_wh%lx        = 2.0_R_P * AMOS_TWO_PI
p_wh%alpha_rot = 0.45_R_P
p_wh%beta_rot  = 0.60_R_P

k_w = AMOS_TWO_PI / p_wh%lx
call amos_pic_whistler_omega(k_w, p_wh, omega_w, disp_res)

xp0 = [0.25_R_P, -0.15_R_P, 0.35_R_P]
tc  = 0.80_R_P
call amos_pic_whistler_particle(xp0, tc, p_wh, xp, vp)
call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc, p_wh, q_p, j_p, v_eul)
orbit_err = maxval(abs(vp - v_eul))
