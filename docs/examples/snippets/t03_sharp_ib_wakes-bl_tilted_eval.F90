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
