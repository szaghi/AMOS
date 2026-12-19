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
