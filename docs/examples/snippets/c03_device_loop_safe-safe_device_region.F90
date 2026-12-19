!$acc data create(u_solver, s_rhs) copyin(params, dx, dy, dz, dv, t_now)

! 1. Populate cell averages & stage sources using fixed-size private locals (NEVER strided shared sections)
!$acc parallel loop gang vector collapse(3) present(u_solver, s_rhs, params) &
!$acc& private(xc, yc, zc, q_loc, s_loc, v)
do k = 1_I4P, NK
   do j = 1_I4P, NJ
      do i = 1_I4P, NI
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dy
         zc = (real(k, R_P) - 0.5_R_P) * dz
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t_now, params, q_loc, s_loc)
         do v = 1_I4P, AMOS_NV_NS
            u_solver(v, i, j, k) = q_loc(v)
            s_rhs(v, i, j, k)    = s_loc(v)
         enddo
         ! Inject a synthetic 1e-6 solver perturbation on zero-mean momentum rho*u
         u_solver(AMOS_IQ_RU, i, j, k) = u_solver(AMOS_IQ_RU, i, j, k) + 1.0e-6_R_P * sin(AMOS_TWO_PI * xc)
      enddo
   enddo
enddo
!$acc end parallel loop

! 2. Positive-norm L2 reduction (divides by sqrt(sum(q_ref^2 * dv)), never by signed zero-mean sum(q_ref))
err_sq_sum = 0.0_R_P
ref_sq_sum = 0.0_R_P
!$acc parallel loop gang vector collapse(3) present(u_solver, params) &
!$acc& private(xc, yc, zc, q_loc, s_loc, diff_ru) reduction(+:err_sq_sum, ref_sq_sum)
do k = 1_I4P, NK
   do j = 1_I4P, NJ
      do i = 1_I4P, NI
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dy
         zc = (real(k, R_P) - 0.5_R_P) * dz
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t_now, params, q_loc, s_loc)
         diff_ru    = u_solver(AMOS_IQ_RU, i, j, k) - q_loc(AMOS_IQ_RU)
         err_sq_sum = err_sq_sum + (diff_ru * diff_ru) * dv
         ref_sq_sum = ref_sq_sum + (q_loc(AMOS_IQ_RU) * q_loc(AMOS_IQ_RU)) * dv
      enddo
   enddo
enddo
!$acc end parallel loop

!$acc update host(u_solver, s_rhs)
!$acc end data
