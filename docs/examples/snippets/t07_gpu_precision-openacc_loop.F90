!$acc parallel loop gang vector collapse(3) copyin(p_ns, p_cav, p_wh, dx, t0) &
!$acc& copyout(bl_dev, q_dev, em_dev) private(xc, yc, zc, bl_loc, q_loc, s_loc, q_em, q_wh, j_wh, v_wh)
do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dx
         zc = (real(k, R_P) - 0.5_R_P) * dx
         call amos_ode_bl_similarity(AMOS_BL_BLASIUS_M0P5_CONST_ADI, 4.0_R_P * (xc + yc), &
                                     bl_loc(1), bl_loc(2), bl_loc(3))
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dx, dx, t0, p_ns, q_loc, s_loc)
         call amos_em_pec_cavity_coil_state(xc - 0.5_R_P, yc - 0.5_R_P, zc - 0.5_R_P, p_cav, q_em)
         call amos_pic_whistler_state(xc, yc, zc, t0, p_wh, q_wh, j_wh, v_wh)
         bl_dev(:, i, j, k) = bl_loc
         q_dev(:, i, j, k)  = q_loc + 0.0_R_P * s_loc
         em_dev(:, i, j, k) = q_em + q_wh + [j_wh(1), j_wh(2), j_wh(3), v_wh(1), v_wh(2), v_wh(3)] * 0.0_R_P
      enddo
   enddo
enddo
!$acc end parallel loop
