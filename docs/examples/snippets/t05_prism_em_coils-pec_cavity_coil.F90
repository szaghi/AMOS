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
