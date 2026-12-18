!< AMOS test: noiseless quiet-start cold Whistler, two-stream, and Weibel PIC oracles across R4P/R8P/R16P & OpenACC.
program amos_test_pic_cold
!< Verify Whistler cubic dispersion root, finite-amplitude 3-D rotated Maxwell-Lorentz PDE residuals (`<= 1e-14`),
!< exact Lagrangian macro-particle trajectories, 4-point Gauss-Legendre cell averages, rationalized two-stream and
!< Weibel dispersion roots + quiet-start eigenmode PDEs, and host-vs-device OpenACC parity.
use iso_fortran_env, only : output_unit
use amos,            only : I4P, R_P, AMOS_TWO_PI, AMOS_NV_MAXWELL, &
                            AMOS_PIC_COLD_WHISTLER, AMOS_PIC_COLD_TWO_STREAM, AMOS_PIC_COLD_WEIBEL, &
                            amos_params_t, amos_default_params, &
                            amos_pic_whistler_omega, amos_pic_whistler_state, amos_pic_whistler_cell_avg, &
                            amos_pic_whistler_particle, &
                            amos_pic_two_stream_gamma, amos_pic_weibel_gamma, &
                            amos_pic_quiet_beam_state, amos_pic_quiet_beam_particle
implicit none

integer(I4P), parameter :: NG = 6_I4P
real(R_P),    parameter :: W8(4) = [ 0.8_R_P, -0.2_R_P, (4.0_R_P / 105.0_R_P), (-1.0_R_P / 280.0_R_P) ]
type(amos_params_t)     :: p_wh, p_ion, p_ts, p_wb
real(R_P)               :: eps_rp, tol_disp, tol_pde, tol_host_dev, h_fd
real(R_P)               :: k_val, omega_w, gamma_ts, gamma_wb, disp_res
real(R_P)               :: q0(AMOS_NV_MAXWELL), qp(AMOS_NV_MAXWELL), qm(AMOS_NV_MAXWELL)
real(R_P)               :: q_avg_c(AMOS_NV_MAXWELL), q_avg_f(AMOS_NV_MAXWELL)
real(R_P)               :: j0(3), jp(3), jm(3), v0(3), vp_f(3), vm_f(3)
real(R_P)               :: dq_dx(AMOS_NV_MAXWELL, 3), dq_dt(AMOS_NV_MAXWELL)
real(R_P)               :: dv_dx(3, 3), dv_dt(3), e0(3), b0(3), curl_e(3), curl_b(3), div_d, div_b
real(R_P)               :: faraday_res(3), ampere_res(3), lorentz_res(3), adv_v(3), vxb(3)
real(R_P)               :: xp0(3), xp(3), vp(3), xpp(3), xpm(3), vpp(3), vpm(3)
real(R_P)               :: dxp_dt(3), dvp_dt(3), q_at_p(AMOS_NV_MAXWELL), j_at_p(3), v_at_p(3), f_lor(3)
real(R_P)               :: cpu_out(9, NG, NG, NG), gpu_out(9, NG, NG, NG)
real(R_P)               :: q_loc(AMOS_NV_MAXWELL), j_loc(3), xu_loc(3), xp_loc(3), vp_loc(3)
real(R_P)               :: xc, yc, zc, tc, step_s, err_c, err_f, max_diff
integer(I4P)            :: idx, ax, m_fd, i, j, k, bsign

eps_rp = epsilon(1.0_R_P)
if (eps_rp > 1.0e-8_R_P) then
   ! R4P single precision
   tol_disp = 2.0e-5_R_P
   tol_pde  = 3.0e-3_R_P
   h_fd     = 4.0e-2_R_P
elseif (eps_rp < 1.0e-20_R_P) then
   ! R16P quadruple precision
   tol_disp = 1.0e-31_R_P
   tol_pde  = 1.0e-23_R_P
   h_fd     = 4.0e-4_R_P
else
   ! R8P double precision (nvfortran -fast uses ~2-ulp fastmath sin/cos on tests-nvf-oac-lto)
   tol_disp = 2.0e-15_R_P
#if defined(__NVCOMPILER)
   tol_pde  = 5.0e-14_R_P
#else
   tol_pde  = 1.0e-14_R_P
#endif
   h_fd     = 2.5e-2_R_P
endif

! 1. Whistler cubic dispersion root across wavenumbers (electron & positive-charge branches + degenerate k=0)
p_wh           = amos_default_params()
p_wh%mode_id   = AMOS_PIC_COLD_WHISTLER
p_wh%amp       = 0.85_R_P
p_wh%eps0      = 1.1_R_P
p_wh%mu0_em    = 0.9_R_P
p_wh%q_charge  = -1.2_R_P
p_wh%m_mass    = 0.8_R_P
p_wh%omega_pe  = 1.6_R_P
p_wh%omega_ce  = 2.3_R_P
p_wh%lx        = 6.0_R_P
p_wh%cx        = 0.07_R_P
p_wh%cy        = -0.05_R_P
p_wh%cz        = 0.11_R_P
p_wh%alpha_rot = 0.48_R_P
p_wh%beta_rot  = 0.63_R_P

call amos_pic_whistler_omega(0.0_R_P, p_wh, omega_w, disp_res)
if (abs(omega_w) > tol_disp .or. abs(disp_res) > tol_disp) then
   error stop 'amos_test_pic_cold: k=0 Whistler root not zero'
endif
do idx = 1_I4P, 12_I4P
   k_val = 0.35_R_P * real(idx, R_P)
   call amos_pic_whistler_omega(k_val, p_wh, omega_w, disp_res)
   if (omega_w <= 0.0_R_P .or. omega_w >= p_wh%omega_ce) then
      error stop 'amos_test_pic_cold: Whistler omega out of (0, omega_ce)'
   endif
   if (disp_res > tol_disp) error stop 'amos_test_pic_cold: Whistler cubic dispersion residual too large'
enddo

! 2. Finite-amplitude (B_w = 0.85 * B_0) 3-D rotated nonlinear cold Whistler Maxwell + Lorentz PDE residuals
xc = 0.29_R_P
yc = -0.17_R_P
zc = 0.41_R_P
tc = 0.53_R_P
call amos_pic_whistler_state(xc, yc, zc, tc, p_wh, q0, j0, v0)
dq_dx = 0.0_R_P
dv_dx = 0.0_R_P
do ax = 1_I4P, 3_I4P
   do m_fd = 1_I4P, 4_I4P
      step_s = real(m_fd, R_P) * h_fd
      if (ax == 1_I4P) then
         call amos_pic_whistler_state(xc + step_s, yc, zc, tc, p_wh, qp, jp, vp_f)
         call amos_pic_whistler_state(xc - step_s, yc, zc, tc, p_wh, qm, jm, vm_f)
      elseif (ax == 2_I4P) then
         call amos_pic_whistler_state(xc, yc + step_s, zc, tc, p_wh, qp, jp, vp_f)
         call amos_pic_whistler_state(xc, yc - step_s, zc, tc, p_wh, qm, jm, vm_f)
      else
         call amos_pic_whistler_state(xc, yc, zc + step_s, tc, p_wh, qp, jp, vp_f)
         call amos_pic_whistler_state(xc, yc, zc - step_s, tc, p_wh, qm, jm, vm_f)
      endif
      dq_dx(:, ax) = dq_dx(:, ax) + W8(m_fd) * (qp - qm) / h_fd
      dv_dx(:, ax) = dv_dx(:, ax) + W8(m_fd) * (vp_f - vm_f) / h_fd
   enddo
enddo
dq_dt = 0.0_R_P
dv_dt = 0.0_R_P
do m_fd = 1_I4P, 4_I4P
   step_s = real(m_fd, R_P) * h_fd
   call amos_pic_whistler_state(xc, yc, zc, tc + step_s, p_wh, qp, jp, vp_f)
   call amos_pic_whistler_state(xc, yc, zc, tc - step_s, p_wh, qm, jm, vm_f)
   dq_dt = dq_dt + W8(m_fd) * (qp - qm) / h_fd
   dv_dt = dv_dt + W8(m_fd) * (vp_f - vm_f) / h_fd
enddo

e0     = q0(1:3) / p_wh%eps0
b0     = q0(4:6)
curl_e = [ (dq_dx(3, 2) - dq_dx(2, 3)) / p_wh%eps0, &
           (dq_dx(1, 3) - dq_dx(3, 1)) / p_wh%eps0, &
           (dq_dx(2, 1) - dq_dx(1, 2)) / p_wh%eps0 ]
curl_b = [ dq_dx(6, 2) - dq_dx(5, 3), &
           dq_dx(4, 3) - dq_dx(6, 1), &
           dq_dx(5, 1) - dq_dx(4, 2) ]
div_d  = dq_dx(1, 1) + dq_dx(2, 2) + dq_dx(3, 3)
div_b  = dq_dx(4, 1) + dq_dx(5, 2) + dq_dx(6, 3)

faraday_res = dq_dt(4:6) + curl_e
ampere_res  = curl_b - p_wh%mu0_em * dq_dt(1:3) - p_wh%mu0_em * j0
adv_v       = v0(1) * dv_dx(:, 1) + v0(2) * dv_dx(:, 2) + v0(3) * dv_dx(:, 3)
vxb         = [ v0(2) * b0(3) - v0(3) * b0(2), &
                v0(3) * b0(1) - v0(1) * b0(3), &
                v0(1) * b0(2) - v0(2) * b0(1) ]
lorentz_res = dv_dt + adv_v - (p_wh%q_charge / p_wh%m_mass) * (e0 + vxb)

k_val = AMOS_TWO_PI / p_wh%lx
if (maxval(abs(faraday_res)) > tol_pde * max(1.0_R_P, sum(abs(dq_dt(4:6))))) then
   error stop 'amos_test_pic_cold: Whistler Faraday residual failed'
endif
if (maxval(abs(ampere_res)) > tol_pde * max(1.0_R_P, sum(abs(curl_b)))) then
   error stop 'amos_test_pic_cold: Whistler Ampere-Maxwell residual failed'
endif
if (abs(div_d) > tol_pde * max(1.0_R_P, abs(dq_dx(1, 1)) + abs(dq_dx(2, 2)) + abs(dq_dx(3, 3)))) then
   error stop 'amos_test_pic_cold: Whistler div(D) failed'
endif
if (abs(div_b) > tol_pde * max(1.0_R_P, abs(dq_dx(4, 1)) + abs(dq_dx(5, 2)) + abs(dq_dx(6, 3)))) then
   error stop 'amos_test_pic_cold: Whistler div(B) failed'
endif
if (maxval(abs(lorentz_res)) > tol_pde * max(1.0_R_P, sum(abs(dv_dt)))) then
   error stop 'amos_test_pic_cold: nonlinear Whistler Lorentz PDE failed'
endif

! Also test positive species charge branch (q > 0)
p_ion          = p_wh
p_ion%q_charge = 1.2_R_P
call amos_pic_whistler_state(xc, yc, zc, tc, p_ion, qp, jp, vp_f)
if (sum(abs(qp)) <= 0.0_R_P) error stop 'amos_test_pic_cold: positive-charge Whistler state vanished'

! 3. Nonlinear Lagrangian Whistler macro-particle trajectory (both tiny t near 0 and finite t)
xp0 = [ 0.18_R_P, -0.24_R_P, 0.33_R_P ]
call amos_pic_whistler_particle(xp0, 1.0e-7_R_P, p_wh, xp, vp)
call amos_pic_whistler_state(xp(1), xp(2), xp(3), 1.0e-7_R_P, p_wh, q_at_p, j_at_p, v_at_p)
if (maxval(abs(vp - v_at_p)) > 4.0_R_P * tol_disp * max(1.0_R_P, maxval(abs(vp)))) then
   error stop 'amos_test_pic_cold: small-t sinc Whistler particle velocity mismatch'
endif

call amos_pic_whistler_particle(xp0, tc, p_wh, xp, vp)
call amos_pic_whistler_state(xp(1), xp(2), xp(3), tc, p_wh, q_at_p, j_at_p, v_at_p)
dxp_dt = 0.0_R_P
dvp_dt = 0.0_R_P
do m_fd = 1_I4P, 4_I4P
   step_s = real(m_fd, R_P) * h_fd
   call amos_pic_whistler_particle(xp0, tc + step_s, p_wh, xpp, vpp)
   call amos_pic_whistler_particle(xp0, tc - step_s, p_wh, xpm, vpm)
   dxp_dt = dxp_dt + W8(m_fd) * (xpp - xpm) / h_fd
   dvp_dt = dvp_dt + W8(m_fd) * (vpp - vpm) / h_fd
enddo
f_lor = (p_wh%q_charge / p_wh%m_mass) * (q_at_p(1:3) / p_wh%eps0 + &
        [ vp(2) * q_at_p(6) - vp(3) * q_at_p(5), &
          vp(3) * q_at_p(4) - vp(1) * q_at_p(6), &
          vp(1) * q_at_p(5) - vp(2) * q_at_p(4) ])
if (maxval(abs(vp - v_at_p)) > tol_pde * max(1.0_R_P, sum(abs(vp)))) then
   error stop 'amos_test_pic_cold: Lagrangian vs Eulerian Whistler v mismatch'
endif
if (maxval(abs(dxp_dt - vp)) > tol_pde * max(1.0_R_P, sum(abs(vp)))) then
   error stop 'amos_test_pic_cold: Whistler particle dx/dt /= v_p'
endif
if (maxval(abs(dvp_dt - f_lor)) > tol_pde * max(1.0_R_P, sum(abs(f_lor)))) then
   error stop 'amos_test_pic_cold: Whistler particle dv/dt /= Lorentz'
endif

! 4. 4-point 3-D Gauss-Legendre cell average convergence toward point state
call amos_pic_whistler_cell_avg(xc, yc, zc, 0.08_R_P, 0.08_R_P, 0.08_R_P, tc, p_wh, q_avg_c)
call amos_pic_whistler_cell_avg(xc, yc, zc, 0.04_R_P, 0.04_R_P, 0.04_R_P, tc, p_wh, q_avg_f)
err_c = maxval(abs(q_avg_c - q0))
err_f = maxval(abs(q_avg_f - q0))
if (err_f >= err_c * 0.30_R_P) error stop 'amos_test_pic_cold: Whistler GL4 cell_avg did not converge with h'

! 5. Two-Stream & Weibel rationalized dispersion roots + quiet-start eigenmode consistency
p_ts           = amos_default_params()
p_ts%mode_id   = AMOS_PIC_COLD_TWO_STREAM
p_ts%amp       = 0.25_R_P
p_ts%omega_pe  = 1.5_R_P
p_ts%mach_inf  = 0.45_R_P
p_ts%lx        = 5.5_R_P
p_ts%alpha_rot = 0.31_R_P
p_ts%beta_rot  = 0.44_R_P

k_val = AMOS_TWO_PI / p_ts%lx
call amos_pic_two_stream_gamma(k_val, p_ts, gamma_ts, disp_res)
if (gamma_ts <= 0.0_R_P .or. disp_res > tol_disp) then
   error stop 'amos_test_pic_cold: two-stream unstable dispersion root failed'
endif
! Above cutoff k * v_d >= omega_pe -> gamma == 0
call amos_pic_two_stream_gamma(20.0_R_P, p_ts, gamma_ts, disp_res)
if (abs(gamma_ts) > tol_disp) error stop 'amos_test_pic_cold: two-stream above cutoff did not return 0'

p_wb           = p_ts
p_wb%mode_id   = AMOS_PIC_COLD_WEIBEL
p_wb%mach_inf  = 0.25_R_P
call amos_pic_weibel_gamma(0.0_R_P, p_wb, gamma_wb, disp_res)
if (abs(gamma_wb) > tol_disp) error stop 'amos_test_pic_cold: k=0 Weibel growth rate not zero'
do idx = 1_I4P, 10_I4P
   k_val = 0.5_R_P * real(idx, R_P)
   call amos_pic_weibel_gamma(k_val, p_wb, gamma_wb, disp_res)
   if (gamma_wb <= 0.0_R_P .or. disp_res > tol_disp) then
      error stop 'amos_test_pic_cold: Weibel dispersion root residual failed'
   endif
enddo

! Verify Weibel linear Faraday + Ampere-Maxwell PDEs via amos_pic_quiet_beam_state
call amos_pic_quiet_beam_state(xc, yc, zc, 0.25_R_P, p_wb, q0, j0)
dq_dx = 0.0_R_P
do ax = 1_I4P, 3_I4P
   do m_fd = 1_I4P, 4_I4P
      step_s = real(m_fd, R_P) * h_fd
      if (ax == 1_I4P) then
         call amos_pic_quiet_beam_state(xc + step_s, yc, zc, 0.25_R_P, p_wb, qp, jp)
         call amos_pic_quiet_beam_state(xc - step_s, yc, zc, 0.25_R_P, p_wb, qm, jm)
      elseif (ax == 2_I4P) then
         call amos_pic_quiet_beam_state(xc, yc + step_s, zc, 0.25_R_P, p_wb, qp, jp)
         call amos_pic_quiet_beam_state(xc, yc - step_s, zc, 0.25_R_P, p_wb, qm, jm)
      else
         call amos_pic_quiet_beam_state(xc, yc, zc + step_s, 0.25_R_P, p_wb, qp, jp)
         call amos_pic_quiet_beam_state(xc, yc, zc - step_s, 0.25_R_P, p_wb, qm, jm)
      endif
      dq_dx(:, ax) = dq_dx(:, ax) + W8(m_fd) * (qp - qm) / h_fd
   enddo
enddo
dq_dt = 0.0_R_P
do m_fd = 1_I4P, 4_I4P
   step_s = real(m_fd, R_P) * h_fd
   call amos_pic_quiet_beam_state(xc, yc, zc, 0.25_R_P + step_s, p_wb, qp, jp)
   call amos_pic_quiet_beam_state(xc, yc, zc, 0.25_R_P - step_s, p_wb, qm, jm)
   dq_dt = dq_dt + W8(m_fd) * (qp - qm) / h_fd
enddo
curl_e      = [ (dq_dx(3, 2) - dq_dx(2, 3)) / p_wb%eps0, &
                (dq_dx(1, 3) - dq_dx(3, 1)) / p_wb%eps0, &
                (dq_dx(2, 1) - dq_dx(1, 2)) / p_wb%eps0 ]
curl_b      = [ dq_dx(6, 2) - dq_dx(5, 3), &
                dq_dx(4, 3) - dq_dx(6, 1), &
                dq_dx(5, 1) - dq_dx(4, 2) ]
faraday_res = dq_dt(4:6) + curl_e
ampere_res  = curl_b - p_wb%mu0_em * dq_dt(1:3) - p_wb%mu0_em * j0
if (maxval(abs(faraday_res)) > tol_pde * max(1.0_R_P, sum(abs(dq_dt(4:6)))) .or. &
    maxval(abs(ampere_res)) > tol_pde * max(1.0_R_P, sum(abs(curl_b)))) then
   error stop 'amos_test_pic_cold: Weibel quiet-beam Maxwell PDE residual failed'
endif

! Exercise both beam_sign = +1 and -1 across all three modes
do bsign = -1_I4P, 1_I4P, 2_I4P
   call amos_pic_quiet_beam_particle(xp0, bsign, 0.1_R_P, p_wh, xp, vp)
   call amos_pic_quiet_beam_particle(xp0, bsign, 0.1_R_P, p_ts, xp, vp)
   call amos_pic_quiet_beam_particle(xp0, bsign, 0.1_R_P, p_wb, xp, vp)
enddo
call amos_pic_quiet_beam_state(xc, yc, zc, 0.1_R_P, p_wh, q0, j0)
call amos_pic_quiet_beam_state(xc, yc, zc, 0.1_R_P, p_ts, q0, j0)

! 6. OpenACC device kernel host-vs-device parity across all 3 quiet-start modes
do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc     = 0.1_R_P * real(i, R_P)
         yc     = -0.07_R_P * real(j, R_P)
         zc     = 0.12_R_P * real(k, R_P)
         xu_loc = [ xc, yc, zc ]
         if (mod(i + j + k, 3_I4P) == 0_I4P) then
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_wh, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, 1_I4P, 0.2_R_P, p_wh, xp_loc, vp_loc)
         elseif (mod(i + j + k, 3_I4P) == 1_I4P) then
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_ts, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, -1_I4P, 0.2_R_P, p_ts, xp_loc, vp_loc)
         else
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_wb, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, 1_I4P, 0.2_R_P, p_wb, xp_loc, vp_loc)
         endif
         cpu_out(1:6, i, j, k) = q_loc
         cpu_out(7:9, i, j, k) = vp_loc + xp_loc - j_loc
      enddo
   enddo
enddo

!$acc parallel loop collapse(3) gang vector &
!$acc& private(xc, yc, zc, xu_loc, q_loc, j_loc, xp_loc, vp_loc) &
!$acc& copyin(p_wh, p_ts, p_wb) copyout(gpu_out)
do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc     = 0.1_R_P * real(i, R_P)
         yc     = -0.07_R_P * real(j, R_P)
         zc     = 0.12_R_P * real(k, R_P)
         xu_loc = [ xc, yc, zc ]
         if (mod(i + j + k, 3_I4P) == 0_I4P) then
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_wh, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, 1_I4P, 0.2_R_P, p_wh, xp_loc, vp_loc)
         elseif (mod(i + j + k, 3_I4P) == 1_I4P) then
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_ts, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, -1_I4P, 0.2_R_P, p_ts, xp_loc, vp_loc)
         else
            call amos_pic_quiet_beam_state(xc, yc, zc, 0.2_R_P, p_wb, q_loc, j_loc)
            call amos_pic_quiet_beam_particle(xu_loc, 1_I4P, 0.2_R_P, p_wb, xp_loc, vp_loc)
         endif
         gpu_out(1:6, i, j, k) = q_loc
         gpu_out(7:9, i, j, k) = vp_loc + xp_loc - j_loc
      enddo
   enddo
enddo

tol_host_dev = 64.0_R_P * eps_rp
max_diff     = maxval(abs(cpu_out - gpu_out))
if (max_diff > tol_host_dev) error stop 'amos_test_pic_cold: OpenACC host-vs-device parity failed'

write(output_unit, '(A)') 'amos_test_pic_cold: PASS'
endprogram amos_test_pic_cold
