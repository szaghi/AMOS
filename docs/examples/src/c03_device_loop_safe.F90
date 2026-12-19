!< Cookbook Recipe 4: Race-free OpenACC device loops with fixed-size private locals and positive-norm L2 reduction.
program c03_device_loop_safe
!run c03_device_loop_safe c03_device_loop_safe
use amos, only : I4P, R_P, AMOS_TWO_PI, AMOS_NV_NS, AMOS_IQ_RU, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, amos_mms_ns_periodic_cell_avg
implicit none

integer(I4P), parameter :: NI = 16_I4P, NJ = 16_I4P, NK = 16_I4P
type(amos_params_t)     :: params
real(R_P)               :: u_solver(AMOS_NV_NS, NI, NJ, NK), s_rhs(AMOS_NV_NS, NI, NJ, NK)
real(R_P)               :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS)
real(R_P)               :: dx, dy, dz, dv, t_now, xc, yc, zc, diff_ru
real(R_P)               :: err_sq_sum, ref_sq_sum, rel_l2_dev, rel_l2_host
real(R_P)               :: err_buf(NI * NJ * NK), ref_buf(NI * NJ * NK)
integer(I4P)            :: i, j, k, idx, v

params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND
dx              = params%lx / real(NI, R_P)
dy              = params%ly / real(NJ, R_P)
dz              = params%lz / real(NK, R_P)
dv              = dx * dy * dz
t_now           = 0.25_R_P

!region safe_device_region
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
!endregion safe_device_region

rel_l2_dev = sqrt(err_sq_sum / max(ref_sq_sum, tiny(1.0_R_P)))

! Host Neumaier-compensated reference check over the 4096 cells
do k = 1_I4P, NK
   do j = 1_I4P, NJ
      do i = 1_I4P, NI
         idx = i + (j - 1_I4P) * NI + (k - 1_I4P) * NI * NJ
         xc  = (real(i, R_P) - 0.5_R_P) * dx
         yc  = (real(j, R_P) - 0.5_R_P) * dy
         zc  = (real(k, R_P) - 0.5_R_P) * dz
         call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t_now, params, q_loc, s_loc)
         diff_ru      = u_solver(AMOS_IQ_RU, i, j, k) - q_loc(AMOS_IQ_RU)
         err_buf(idx) = (diff_ru * diff_ru) * dv
         ref_buf(idx) = (q_loc(AMOS_IQ_RU) * q_loc(AMOS_IQ_RU)) * dv
      enddo
   enddo
enddo
rel_l2_host = sqrt(neumaier_sum_1d(err_buf) / max(neumaier_sum_1d(ref_buf), tiny(1.0_R_P)))
if (sum(abs(s_rhs)) <= 0.0_R_P) error stop 'empty rhs'

print '(A,L2)', 'positive-norm zero-mean L2 well-posed   :', rel_l2_dev > 1.0e-6_R_P .and. rel_l2_dev < 1.0e-3_R_P
print '(A,L2)', 'GPU reduction vs host Neumaier < 1e-14  :', abs(rel_l2_dev - rel_l2_host) < 1.0e-14_R_P

contains
   pure function neumaier_sum_1d(arr) result(total)
   real(R_P), intent(in) :: arr(:)
   real(R_P)             :: total, acc, comp, t_sum, val
   integer(I4P)          :: m
   acc  = 0.0_R_P
   comp = 0.0_R_P
   do m = 1_I4P, size(arr)
      val   = arr(m)
      t_sum = acc + val
      if (abs(acc) >= abs(val)) then
         comp = comp + ((acc - t_sum) + val)
      else
         comp = comp + ((val - t_sum) + acc)
      endif
      acc = t_sum
   enddo
   total = acc + comp
   endfunction neumaier_sum_1d
endprogram c03_device_loop_safe
