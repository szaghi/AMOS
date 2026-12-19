! Shu-Osher SSP-RK(3,3) abscissae: c_1 = 0, c_2 = 1, c_3 = 1/2
call fv_cell_avg_forcing(xc, yc, zc, h, t_n,               lam, params, b0)
call fv_cell_avg_forcing(xc, yc, zc, h, t_n + dt,          lam, params, b1)
call fv_cell_avg_forcing(xc, yc, zc, h, t_n + 0.5_R_P * dt, lam, params, b2)

q1   = q_st + dt * (-lam * q_st + b0)
q2   = 0.75_R_P * q_st + 0.25_R_P * (q1 + dt * (-lam * q1 + b1))
q_st = (1.0_R_P / 3.0_R_P) * q_st + (2.0_R_P / 3.0_R_P) * (q2 + dt * (-lam * q2 + b2))
