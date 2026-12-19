alpha = 0.61_R_P   ! oblique azimuthal rotation (~34.95 deg)
beta  = 0.43_R_P   ! oblique elevation tilt (~24.64 deg)

call amos_ode_bl_frame(alpha, beta, r_bl(:, 1),  r_bl(:, 2),  r_bl(:, 3))
call amos_ode_mhd_frame(alpha, beta, r_mhd(:, 1), r_mhd(:, 2), r_mhd(:, 3))
call amos_em_frame_3d(alpha, beta, r_em(:, 1),  r_em(:, 2),  r_em(:, 3))

orth_err = max(maxval(abs(matmul(transpose(r_bl),  r_bl)  - EYE3)), &
               maxval(abs(matmul(transpose(r_mhd), r_mhd) - EYE3)), &
               maxval(abs(matmul(transpose(r_em),  r_em)  - EYE3)))
det_err  = max(abs(det3(r_bl) - 1.0_R_P), abs(det3(r_mhd) - 1.0_R_P), abs(det3(r_em) - 1.0_R_P))
