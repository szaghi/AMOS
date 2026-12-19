!< AMOS test: OpenACC device offload and bitwise CPU-GPU parity (`nofma`) on compile-time Clenshaw parameter tables.
module amos_test_device_table_mod
!< Embedded compile-time `real(R_P), parameter` 4-panel Chebyshev projection of `exp(sin(x))` on `[-2, 2]`.
use amos, only : I4P, R_P
implicit none
public

integer(I4P), parameter :: EXP_SIN_NPANELS = 4_I4P
integer(I4P), parameter :: EXP_SIN_NCOEFF  = 19_I4P

real(R_P), parameter :: EXP_SIN_KNOTS(EXP_SIN_NPANELS + 1) = [ &
   -2.0_R_P, -1.0_R_P, 0.0_R_P, 1.0_R_P, 2.0_R_P ]

real(R_P), parameter :: EXP_SIN_COEFF(EXP_SIN_NCOEFF, EXP_SIN_NPANELS) = reshape([ &
   ! panel 1: [-2.0, -1.0]
   0.39263106230195868575_R_P, &
   0.013861358797727209253_R_P, &
   0.024069576271327091833_R_P, &
   0.00027286887087757550779_R_P, &
   0.00024078913423019234374_R_P, &
   2.1313104352106956615e-7_R_P, &
   1.2331170946629011208e-7_R_P, &
   -2.8417953714541165917e-8_R_P, &
   -1.259295478168817501e-8_R_P, &
   -1.2208977561131912433e-10_R_P, &
   -4.213748583117111655e-11_R_P, &
   1.4194661623506130476e-12_R_P, &
   4.2509233047430659688e-13_R_P, &
   7.9174149839931495614e-15_R_P, &
   1.9327462226966449526e-15_R_P, &
   -5.5359746227960411533e-17_R_P, &
   -1.2643314669564038625e-17_R_P, &
   -3.0395952625167007224e-19_R_P, &
   -5.6929432732595779242e-20_R_P, &
   ! panel 2: [-1.0, 0.0]
   0.66738992778291535669_R_P, &
   0.28137726875379121817_R_P, &
   0.048205890459980772959_R_P, &
   0.0031414152234757168377_R_P, &
   -0.000051495727885101047305_R_P, &
   -0.000056413634849792915148_R_P, &
   -6.3837259936442042419e-6_R_P, &
   -2.5209933367143918139e-7_R_P, &
   3.6160013934347489074e-8_R_P, &
   6.450111057685769396e-9_R_P, &
   3.7854095113618769964e-10_R_P, &
   -1.5652393274889488831e-11_R_P, &
   -4.7807187119595819001e-12_R_P, &
   -3.4127498242479743169e-13_R_P, &
   4.3754641174169482137e-15_R_P, &
   2.9779775870090368714e-15_R_P, &
   2.37369109441445313e-16_R_P, &
   -3.9592593000591942295e-19_R_P, &
   -1.6658662334075755356e-18_R_P, &
   ! panel 3: [0.0, 1.0]
   1.6392056658834241682_R_P, &
   0.67203057584621389828_R_P, &
   0.022343435378783465098_R_P, &
   -0.012176739737256869353_R_P, &
   -0.0016881037299728840107_R_P, &
   0.000032826950554941127382_R_P, &
   0.000027622711736327732398_R_P, &
   1.7846157583663453486e-6_R_P, &
   -2.07777549308515172e-7_R_P, &
   -3.5680602144063652859e-8_R_P, &
   -1.3225561076954762597e-10_R_P, &
   3.6532165766576586818e-10_R_P, &
   2.4100272585187313246e-11_R_P, &
   -2.0625590380870866676e-12_R_P, &
   -3.4274486731014800413e-13_R_P, &
   -8.643971532200645118e-16_R_P, &
   2.9169270444267865153e-15_R_P, &
   1.6041485794879598404e-16_R_P, &
   -1.5362890907348927626e-17_R_P, &
   ! panel 4: [1.0, 2.0]
   2.5531700180456295272_R_P, &
   0.084854453341896933144_R_P, &
   -0.15510204670279679211_R_P, &
   -0.0035373070448972610912_R_P, &
   0.003158465055709037694_R_P, &
   0.000084807497981737554073_R_P, &
   -0.000049816172680660221914_R_P, &
   -1.5244562174040202126e-6_R_P, &
   6.6384005460277507065e-7_R_P, &
   2.259807620669886186e-8_R_P, &
   -7.7820867144795486383e-9_R_P, &
   -2.9057261295430742152e-10_R_P, &
   8.2392366374809937302e-11_R_P, &
   3.3407848692564424881e-12_R_P, &
   -8.0171815610928819548e-13_R_P, &
   -3.5047177327824181633e-14_R_P, &
   7.2609622640787174279e-15_R_P, &
   3.372488390273891936e-16_R_P, &
   -6.1774196509666728828e-17_R_P ], [EXP_SIN_NCOEFF, EXP_SIN_NPANELS])

!$acc declare copyin(EXP_SIN_KNOTS, EXP_SIN_COEFF)
!$omp declare target(EXP_SIN_KNOTS, EXP_SIN_COEFF)
endmodule amos_test_device_table_mod

program amos_test_device_core
!< Verify OpenACC and OpenMP-target 3-D loop offload of POD `amos_params_t`, Clenshaw evaluation, and Gauss-4 cell averages.
use amos, only : I4P, R_P, AMOS_BL_M2P0_SUTH_ADI, AMOS_CAVITY_COIL_HOLLOW_TORUS, AMOS_PIC_COLD_WHISTLER, &
                 amos_params_t, amos_default_params, amos_clenshaw_eval_d1_piecewise, &
                 amos_clenshaw_cell_avg_3d_oriented, amos_em_pec_cavity_coil_cell_avg, &
                 amos_ode_bl_state, amos_ode_mhd_state, amos_pic_whistler_cell_avg
#ifdef _OPENMP
use omp_lib, only : omp_get_num_devices, omp_is_initial_device
#endif
use amos_test_device_table_mod, only : EXP_SIN_NPANELS, EXP_SIN_NCOEFF, EXP_SIN_KNOTS, EXP_SIN_COEFF
implicit none

integer(I4P), parameter :: NI = 12_I4P, NJ = 12_I4P, NK = 12_I4P
real(R_P),    parameter :: NX_DIR = 0.6_R_P, NY_DIR = -0.48_R_P, NZ_DIR = 0.64_R_P
type(amos_params_t)     :: params
real(R_P)               :: dx, dy, dz
real(R_P)               :: val_cpu(NI, NJ, NK), dval_cpu(NI, NJ, NK), avg_cpu(NI, NJ, NK)
real(R_P)               :: val_gpu(NI, NJ, NK), dval_gpu(NI, NJ, NK), avg_gpu(NI, NJ, NK)
real(R_P)               :: loc_a_cpu(5, NI), loc_a_gpu(5, NI), loc_b_cpu(9, NI), loc_b_gpu(9, NI)
real(R_P)               :: em_cpu(6, NI), em_gpu(6, NI), wh_cpu(6, NI), wh_gpu(6, NI)
real(R_P)               :: xc, yc, zc, xi, v_loc, dv_loc, max_diff, tol_host_dev, tol_trans_dev
integer(I4P)            :: i, j, k

#ifdef _OPENMP
block
   logical :: on_host
   on_host = .true.
   !$omp target map(from:on_host)
   on_host = omp_is_initial_device()
   !$omp end target
   print '(A,I0,A,L1)', 'OpenMP build: devices ', omp_get_num_devices(), ', target region on the device: ', .not.on_host
   if (omp_get_num_devices() > 0 .and. on_host) error stop 'OpenMP target region ran on host instead of device'
endblock
#endif

params     = amos_default_params()
params%amp = 1.25_R_P
dx         = 2.0_R_P / real(NI, R_P)
dy         = 2.0_R_P / real(NJ, R_P)
dz         = 2.0_R_P / real(NK, R_P)

do k = 1_I4P, NK
   zc = -1.0_R_P + (real(k, R_P) - 0.5_R_P) * dz
   do j = 1_I4P, NJ
      yc = -1.0_R_P + (real(j, R_P) - 0.5_R_P) * dy
      do i = 1_I4P, NI
         xc = -1.0_R_P + (real(i, R_P) - 0.5_R_P) * dx
         xi = NX_DIR * (xc - params%cx) + NY_DIR * (yc - params%cy) + NZ_DIR * (zc - params%cz)
         call amos_clenshaw_eval_d1_piecewise(x=xi, n_panels=EXP_SIN_NPANELS, n_coeff=EXP_SIN_NCOEFF, &
                                              knots=EXP_SIN_KNOTS, coeff=EXP_SIN_COEFF, val=v_loc, dval_dx=dv_loc)
         val_cpu(i, j, k)  = params%amp * v_loc
         dval_cpu(i, j, k) = params%amp * dv_loc
         avg_cpu(i, j, k)  = params%amp * amos_clenshaw_cell_avg_3d_oriented( &
                             xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, &
                             nx=NX_DIR, ny=NY_DIR, nz=NZ_DIR, x0=params%cx, y0=params%cy, z0=params%cz, &
                             n_panels=EXP_SIN_NPANELS, n_coeff=EXP_SIN_NCOEFF, &
                             knots=EXP_SIN_KNOTS, coeff=EXP_SIN_COEFF)
      enddo
   enddo
enddo

!$acc parallel loop gang vector collapse(3) copyin(params, dx, dy, dz) copyout(val_gpu, dval_gpu, avg_gpu) &
!$acc& private(xc, yc, zc, xi, v_loc, dv_loc)
!$omp target teams distribute parallel do collapse(3) map(to:params, dx, dy, dz) &
!$omp& map(from:val_gpu, dval_gpu, avg_gpu) private(xc, yc, zc, xi, v_loc, dv_loc)
do k = 1_I4P, NK
   do j = 1_I4P, NJ
      do i = 1_I4P, NI
         xc = -1.0_R_P + (real(i, R_P) - 0.5_R_P) * dx
         yc = -1.0_R_P + (real(j, R_P) - 0.5_R_P) * dy
         zc = -1.0_R_P + (real(k, R_P) - 0.5_R_P) * dz
         xi = NX_DIR * (xc - params%cx) + NY_DIR * (yc - params%cy) + NZ_DIR * (zc - params%cz)
         call amos_clenshaw_eval_d1_piecewise(x=xi, n_panels=EXP_SIN_NPANELS, n_coeff=EXP_SIN_NCOEFF, &
                                              knots=EXP_SIN_KNOTS, coeff=EXP_SIN_COEFF, val=v_loc, dval_dx=dv_loc)
         val_gpu(i, j, k)  = params%amp * v_loc
         dval_gpu(i, j, k) = params%amp * dv_loc
         avg_gpu(i, j, k)  = params%amp * amos_clenshaw_cell_avg_3d_oriented( &
                             xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, &
                             nx=NX_DIR, ny=NY_DIR, nz=NZ_DIR, x0=params%cx, y0=params%cy, z0=params%cz, &
                             n_panels=EXP_SIN_NPANELS, n_coeff=EXP_SIN_NCOEFF, &
                             knots=EXP_SIN_KNOTS, coeff=EXP_SIN_COEFF)
      enddo
   enddo
enddo
!$omp end target teams distribute parallel do
!$acc end parallel loop

max_diff = max(maxval(abs(val_gpu - val_cpu)), maxval(abs(dval_gpu - dval_cpu)), maxval(abs(avg_gpu - avg_cpu)))

#if defined AMOS_NOFMA
tol_host_dev = 0.0_R_P
#else
tol_host_dev = 16.0_R_P * epsilon(1.0_R_P)
#endif
tol_trans_dev = 32.0_R_P * epsilon(1.0_R_P)

if (max_diff > tol_host_dev) error stop 'CPU vs GPU OpenACC/OpenMP Clenshaw/Gauss-4 parity failed'

! Regression check for nvfortran 26.9 OpenACC LTO & OpenMP target offload: distinct device routines in one
! translation unit each declaring a local `type(amos_params_t)` initialized via `amos_default_params()`.
do i = 1_I4P, NI
   call device_local_params_a(i, loc_a_cpu(:, i))
   call device_local_params_b(i, loc_b_cpu(:, i))
   call device_em_pic_cell_avg(i, em_cpu(:, i), wh_cpu(:, i))
enddo
!$acc parallel loop gang vector copyout(loc_a_gpu, loc_b_gpu, em_gpu, wh_gpu)
!$omp target teams distribute parallel do map(from:loc_a_gpu, loc_b_gpu, em_gpu, wh_gpu)
do i = 1_I4P, NI
   call device_local_params_a(i, loc_a_gpu(:, i))
   call device_local_params_b(i, loc_b_gpu(:, i))
   call device_em_pic_cell_avg(i, em_gpu(:, i), wh_gpu(:, i))
enddo
!$omp end target teams distribute parallel do
!$acc end parallel loop

max_diff = max(maxval(abs(loc_a_gpu - loc_a_cpu)), maxval(abs(loc_b_gpu - loc_b_cpu)))
if (max_diff > tol_host_dev) error stop 'CPU vs GPU local amos_params_t in multiple device routines failed'
max_diff = max(maxval(abs(em_gpu - em_cpu)), maxval(abs(wh_gpu - wh_cpu)))
if (max_diff > tol_trans_dev) error stop 'CPU vs GPU EM/PIC 3-D Gauss-4 cell-average parity failed'

print '(A)', 'amos_test_device_core: ok'

contains
   pure subroutine device_local_params_a(idx, q5)
   !< First device routine with a local `type(amos_params_t)` variable.
   integer(I4P), intent(in)  :: idx
   real(R_P),    intent(out) :: q5(5)
   type(amos_params_t)       :: p_loc
   !$acc routine seq
   !$omp declare target

   p_loc         = amos_default_params()
   p_loc%mode_id = AMOS_BL_M2P0_SUTH_ADI
   call amos_ode_bl_state(0.5_R_P, 0.25_R_P * real(idx, R_P), 0.0_R_P, p_loc, q5)
   endsubroutine device_local_params_a

   pure subroutine device_local_params_b(idx, q9)
   !< Second device routine in the same file with a local `type(amos_params_t)` variable.
   integer(I4P), intent(in)  :: idx
   real(R_P),    intent(out) :: q9(9)
   type(amos_params_t)       :: p_loc
   !$acc routine seq
   !$omp declare target

   p_loc         = amos_default_params()
   p_loc%mode_id = 1_I4P + mod(idx - 1_I4P, 3_I4P)
   call amos_ode_mhd_state(-3.0_R_P + 0.5_R_P * real(idx, R_P), 0.0_R_P, 0.0_R_P, 0.0_R_P, p_loc, q9)
   endsubroutine device_local_params_b

   pure subroutine device_em_pic_cell_avg(idx, q_em, q_wh)
   !< Device routine exercising 64-point 3-D Gauss-Legendre cell averages in `amos_em_exact` and `amos_pic_cold`.
   integer(I4P), intent(in)  :: idx
   real(R_P),    intent(out) :: q_em(6), q_wh(6)
   type(amos_params_t)       :: p_em, p_wh
   real(R_P)                 :: xc
   !$acc routine seq
   !$omp declare target

   xc = 0.15_R_P + 0.05_R_P * real(idx, R_P)
   p_em         = amos_default_params()
   p_em%mode_id = AMOS_CAVITY_COIL_HOLLOW_TORUS
   p_em%cx      = 0.5_R_P ; p_em%cy = 0.5_R_P ; p_em%cz = 0.5_R_P
   p_em%geom_a  = 0.24_R_P ; p_em%geom_b = 0.08_R_P
   call amos_em_pec_cavity_coil_cell_avg(xc, 0.35_R_P, 0.45_R_P, 0.05_R_P, 0.05_R_P, 0.05_R_P, p_em, q_em)

   p_wh         = amos_default_params()
   p_wh%mode_id = AMOS_PIC_COLD_WHISTLER
   call amos_pic_whistler_cell_avg(xc, 0.25_R_P, 0.35_R_P, 0.05_R_P, 0.05_R_P, 0.05_R_P, 0.1_R_P, p_wh, q_wh)
   endsubroutine device_em_pic_cell_avg
endprogram amos_test_device_core
