p_ts          = amos_default_params()
p_ts%mode_id  = AMOS_PIC_COLD_TWO_STREAM
p_ts%omega_pe = 1.5_R_P
p_ts%mach_inf = 0.40_R_P
p_ts%lx       = 6.0_R_P
p_ts%amp      = 1.0e-3_R_P
call amos_pic_two_stream_gamma(AMOS_TWO_PI / p_ts%lx, p_ts, gamma_ts, res_ts)

p_wb          = p_ts
p_wb%mode_id  = AMOS_PIC_COLD_WEIBEL
p_wb%mach_inf = 0.30_R_P
x_u           = [0.1_R_P, 0.2_R_P, 0.3_R_P]
call amos_pic_weibel_gamma(AMOS_TWO_PI / p_wb%lx, p_wb, gamma_wb, res_wb)
call amos_pic_quiet_beam_particle(x_u, +1_I4P, 0.0_R_P, p_wb, xp_p, vp_p)
call amos_pic_quiet_beam_particle(x_u, -1_I4P, 0.0_R_P, p_wb, xp_m, vp_m)
