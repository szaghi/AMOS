!< Quickstart smoke example: evaluate 3-D periodic Sutherland Navier-Stokes manufactured cell averages.
program t00_quickstart
!run t00_quickstart t00_quickstart
!region loop
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_IQ_R, AMOS_IQ_RE, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, amos_mms_ns_periodic_cell_avg
implicit none

integer(I4P), parameter :: NI = 8_I4P, NJ = 8_I4P, NK = 8_I4P
type(amos_params_t)     :: params
real(R_P)               :: dx, dy, dz, t_stage, xc, yc, zc
real(R_P)               :: q_cell(AMOS_NV_NS, NI, NJ, NK), s_cell(AMOS_NV_NS, NI, NJ, NK)
real(R_P)               :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS)
integer(I4P)            :: i, j, k

params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND
dx              = params%lx / real(NI, R_P)
dy              = params%ly / real(NJ, R_P)
dz              = params%lz / real(NK, R_P)
t_stage         = 0.15_R_P

!$acc parallel loop gang vector collapse(3) copyin(params, dx, dy, dz, t_stage) &
!$acc& copyout(q_cell, s_cell) private(xc, yc, zc, q_loc, s_loc)
do k = 1_I4P, NK
   do j = 1_I4P, NJ
      do i = 1_I4P, NI
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dy
         zc = (real(k, R_P) - 0.5_R_P) * dz
         call amos_mms_ns_periodic_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, &
                                            t=t_stage, params=params, q_avg=q_loc, s_avg=s_loc)
         q_cell(:, i, j, k) = q_loc
         s_cell(:, i, j, k) = s_loc
      enddo
   enddo
enddo
!$acc end parallel loop
!endregion loop

print '(A,L2)',    'positive density & energy :', minval(q_cell(AMOS_IQ_R, :, :, :)) > 0.5_R_P .and. &
                                                  minval(q_cell(AMOS_IQ_RE, :, :, :)) > 1.0_R_P
print '(A,L2)',    'zero-mean periodic source :', abs(sum(s_cell(AMOS_IQ_R, :, :, :)) / real(NI * NJ * NK, R_P)) < 1.0e-14_R_P
print '(A,F8.5)',  'mean density on [0, L]^3  :', sum(q_cell(AMOS_IQ_R, :, :, :)) / real(NI * NJ * NK, R_P)
endprogram t00_quickstart
