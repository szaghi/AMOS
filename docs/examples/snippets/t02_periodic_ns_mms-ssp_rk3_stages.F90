call exact_linear_source(xp, yp, zp, t_n,               lam, params, s0)
call exact_linear_source(xp, yp, zp, t_n + dt,          lam, params, s1)
call exact_linear_source(xp, yp, zp, t_n + 0.5_R_P * dt, lam, params, s2)

rhs0    = -lam * q_stage + s0
q1      = q_stage + dt * rhs0
rhs1    = -lam * q1 + s1
q2      = 0.75_R_P * q_stage + 0.25_R_P * (q1 + dt * rhs1)
rhs2    = -lam * q2 + s2
q_stage = (1.0_R_P / 3.0_R_P) * q_stage + (2.0_R_P / 3.0_R_P) * (q2 + dt * rhs2)
