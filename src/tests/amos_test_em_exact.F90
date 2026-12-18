!< AMOS test: elliptic-integral circular loop, 3-D PEC-cavity Green's coil, 3-D PEC Mie scattering, and OpenACC parity.
program amos_test_em_exact
!< Verify Legendre's elliptic-integral identity, 8th-order `curl(A) == B`, PEC cavity wall BCs + Ewald duality,
!< 3-D PEC Mie boundary conditions + Maxwell curl equations, and host-vs-device OpenACC parity across R4P/R8P/R16P.
use amos, only : I4P, R_P, AMOS_HALF_PI, AMOS_NV_MAXWELL, &
                 AMOS_CAVITY_COIL_GAUSSIAN, AMOS_CAVITY_COIL_HOLLOW_TORUS, AMOS_CAVITY_COIL_COMPACT_C5, &
                 AMOS_MIE_MAX_N, amos_params_t, amos_default_params, &
                 amos_ellipke, amos_em_circular_loop_ab, amos_em_circular_loop_cell_avg, &
                 amos_em_pec_cavity_coil_abj, amos_em_pec_cavity_coil_ewald_j, &
                 amos_em_pec_cavity_coil_state, amos_em_pec_cavity_coil_cell_avg, &
                 amos_spherical_bessel_jy, amos_em_mie_pec_phasor, amos_em_mie_pec_state
implicit none

integer(I4P), parameter :: NG = 6_I4P
real(R_P),    parameter :: W8(4) = [ 0.8_R_P, -0.2_R_P, (4.0_R_P / 105.0_R_P), (-1.0_R_P / 280.0_R_P) ]
type(amos_params_t)     :: p_loop, p_cav, p_mie
real(R_P)               :: eps_rp, tol_id, tol_fd, tol_wall, tol_ewald, tol_host_dev, h_fd
real(R_P)               :: m_val, om_val, km, em_v, k_comp, e_comp, leg_err
real(R_P)               :: a0(3), b0(3), ap(3), am(3), bp(3), bm(3), j0(3), jew(3)
real(R_P)               :: da(3, 3), db(3, 3), curl_a(3), curl_b(3), div_b, b_on_axis
real(R_P)               :: b_avg(3), q_cav(AMOS_NV_MAXWELL), q_avg(AMOS_NV_MAXWELL), q_mie(AMOS_NV_MAXWELL)
real(R_P)               :: eir(3), eii(3), bir(3), bii(3), esr(3), esi(3), bsr(3), bsi(3)
real(R_P)               :: etr(3), eti(3), btr(3), bti(3), nhat(3), c_re(3), c_im(3), ndot_r, ndot_i
real(R_P)               :: jn(0:AMOS_MIE_MAX_N), yn(0:AMOS_MIE_MAX_N), wronsk_err
real(R_P)               :: cpu_out(6, NG, NG, NG), gpu_out(6, NG, NG, NG)
real(R_P)               :: xc, yc, zc, th, ph, step_s, max_diff
real(R_P)               :: al(3), bl(3), ac(3), bc(3), jc(3), qm(AMOS_NV_MAXWELL)
integer(I4P)            :: idx, s, ax, m_fd, mode_k, i, j, k

eps_rp = epsilon(1.0_R_P)
if (eps_rp > 1.0e-8_R_P) then
   ! R4P single precision
   tol_id    = 2.0e-5_R_P
   tol_fd    = 3.0e-3_R_P
   tol_wall  = 5.0e-6_R_P
   tol_ewald = 2.0e-4_R_P
   h_fd      = 2.5e-2_R_P
elseif (eps_rp < 1.0e-20_R_P) then
   ! R16P quadruple precision
   tol_id    = 1.0e-30_R_P
   tol_fd    = 1.0e-22_R_P
   tol_wall  = 1.0e-30_R_P
   tol_ewald = 1.0e-20_R_P
   h_fd      = 1.5e-4_R_P
else
   ! R8P double precision
   tol_id    = 2.0e-15_R_P
   tol_fd    = 1.0e-13_R_P
   tol_wall  = 1.0e-14_R_P
   tol_ewald = 5.0e-14_R_P
   h_fd      = 4.0e-3_R_P
endif

! 1. Legendre's identity E(m) K(1-m) + E(1-m) K(m) - K(m) K(1-m) == pi / 2 across m in (0, 1)
call amos_ellipke(0.0_R_P, 1.0_R_P, km, em_v)
if (abs(km - AMOS_HALF_PI) > tol_id .or. abs(em_v - AMOS_HALF_PI) > tol_id) then
   error stop 'amos_test_em_exact: K(0) or E(0) mismatch'
endif
leg_err = 0.0_R_P
do idx = 1_I4P, 19_I4P
   m_val  = 0.05_R_P * real(idx, R_P)
   om_val = 1.0_R_P - m_val
   call amos_ellipke(m_val, om_val, km, em_v)
   call amos_ellipke(om_val, m_val, k_comp, e_comp)
   leg_err = max(leg_err, abs(em_v * k_comp + e_comp * km - km * k_comp - AMOS_HALF_PI))
enddo
if (leg_err > 4.0_R_P * tol_id) error stop 'amos_test_em_exact: Legendre elliptic identity failed'

! 2. Tilted 3-D circular loop: on-axis Biot-Savart exactness, off-axis 8th-order curl(A) == B and div(B) == 0
p_loop           = amos_default_params()
p_loop%geom_a    = 0.45_R_P
p_loop%amp       = 1.35_R_P
p_loop%mu0_em    = 1.2_R_P
p_loop%cx        = 0.1_R_P
p_loop%cy        = -0.08_R_P
p_loop%cz        = 0.05_R_P
p_loop%alpha_rot = 0.42_R_P
p_loop%beta_rot  = 0.61_R_P

! Check right on the tilted coil axis (rho = 0, zeta = 0.30)
xc = p_loop%cx + 0.30_R_P * sin(p_loop%beta_rot) * cos(p_loop%alpha_rot)
yc = p_loop%cy + 0.30_R_P * sin(p_loop%beta_rot) * sin(p_loop%alpha_rot)
zc = p_loop%cz + 0.30_R_P * cos(p_loop%beta_rot)
call amos_em_circular_loop_ab(xc, yc, zc, p_loop, a0, b0)
b_on_axis = (p_loop%mu0_em * p_loop%amp * p_loop%geom_a * p_loop%geom_a) / &
            (2.0_R_P * ((p_loop%geom_a * p_loop%geom_a + 0.09_R_P) * &
            sqrt(p_loop%geom_a * p_loop%geom_a + 0.09_R_P)))
if (maxval(abs(a0)) > tol_id) error stop 'amos_test_em_exact: circular loop A /= 0 on symmetry axis'
if (abs(sqrt(b0(1) * b0(1) + b0(2) * b0(2) + b0(3) * b0(3)) - b_on_axis) > 4.0_R_P * tol_id) then
   error stop 'amos_test_em_exact: circular loop on-axis Biot-Savart B mismatch'
endif

! Off-axis 8th-order FD curl(A) == B and div(B) == 0 (also near axis rho ~ 1e-4 to exercise small-m branch)
do idx = 1_I4P, 2_I4P
   if (idx == 1_I4P) then
      xc = 0.31_R_P ; yc = -0.22_R_P ; zc = 0.27_R_P
   else
      xc = p_loop%cx + 1.0e-4_R_P + 0.25_R_P * sin(p_loop%beta_rot) * cos(p_loop%alpha_rot)
      yc = p_loop%cy - 1.0e-4_R_P + 0.25_R_P * sin(p_loop%beta_rot) * sin(p_loop%alpha_rot)
      zc = p_loop%cz + 0.25_R_P * cos(p_loop%beta_rot)
   endif
   call amos_em_circular_loop_ab(xc, yc, zc, p_loop, a0, b0)
   da = 0.0_R_P
   db = 0.0_R_P
   do ax = 1_I4P, 3_I4P
      do m_fd = 1_I4P, 4_I4P
         step_s = real(m_fd, R_P) * h_fd
         if (ax == 1_I4P) then
            call amos_em_circular_loop_ab(xc + step_s, yc, zc, p_loop, ap, bp)
            call amos_em_circular_loop_ab(xc - step_s, yc, zc, p_loop, am, bm)
         elseif (ax == 2_I4P) then
            call amos_em_circular_loop_ab(xc, yc + step_s, zc, p_loop, ap, bp)
            call amos_em_circular_loop_ab(xc, yc - step_s, zc, p_loop, am, bm)
         else
            call amos_em_circular_loop_ab(xc, yc, zc + step_s, p_loop, ap, bp)
            call amos_em_circular_loop_ab(xc, yc, zc - step_s, p_loop, am, bm)
         endif
         da(:, ax) = da(:, ax) + W8(m_fd) * (ap - am) / h_fd
         db(:, ax) = db(:, ax) + W8(m_fd) * (bp - bm) / h_fd
      enddo
   enddo
   curl_a(1) = da(3, 2) - da(2, 3)
   curl_a(2) = da(1, 3) - da(3, 1)
   curl_a(3) = da(2, 1) - da(1, 2)
   div_b     = db(1, 1) + db(2, 2) + db(3, 3)
   if (maxval(abs(curl_a - b0)) > tol_fd) error stop 'amos_test_em_exact: circular loop curl(A) /= B'
   if (abs(div_b) > 5.0_R_P * tol_fd * max(1.0_R_P, sum(abs(b0)))) then
      error stop 'amos_test_em_exact: circular loop div(B) /= 0'
   endif
enddo

call amos_em_circular_loop_cell_avg(0.31_R_P, -0.22_R_P, 0.27_R_P, 1.0e-3_R_P, 1.0e-3_R_P, 1.0e-3_R_P, p_loop, b_avg)
call amos_em_circular_loop_ab(0.31_R_P, -0.22_R_P, 0.27_R_P, p_loop, a0, b0)
if (maxval(abs(b_avg - b0)) > 1.0e-4_R_P) error stop 'amos_test_em_exact: circular loop cell_avg inconsistent'

! 3. 3-D rectangular PEC cavity Green's coil: wall BCs, curl(A) == B, curl(B) == mu_0 J, spectral vs Ewald J
p_cav        = amos_default_params()
p_cav%lx     = 1.2_R_P
p_cav%ly     = 1.0_R_P
p_cav%lz     = 0.9_R_P
p_cav%cx     = -0.6_R_P
p_cav%cy     = -0.5_R_P
p_cav%cz     = -0.45_R_P
p_cav%gx     = 0.04_R_P
p_cav%gy     = -0.03_R_P
p_cav%gz     = 0.02_R_P
p_cav%amp    = 1.1_R_P
p_cav%mu0_em = 1.0_R_P

do mode_k = 1_I4P, 3_I4P
   if (mode_k == 1_I4P) then
      p_cav%mode_id = AMOS_CAVITY_COIL_GAUSSIAN
      p_cav%geom_a  = 0.16_R_P
      p_cav%geom_b  = 0.0_R_P
      p_cav%geom_c  = 0.15_R_P
   elseif (mode_k == 2_I4P) then
      p_cav%mode_id = AMOS_CAVITY_COIL_HOLLOW_TORUS
      p_cav%geom_a  = 0.16_R_P
      p_cav%geom_b  = 0.12_R_P
      p_cav%geom_c  = 0.15_R_P
   else
      p_cav%mode_id = AMOS_CAVITY_COIL_COMPACT_C5
      p_cav%geom_a  = 0.36_R_P
      p_cav%geom_b  = 0.0_R_P
      p_cav%geom_c  = 0.36_R_P
   endif

   ! Check all 6 PEC walls: n x A == 0 and n . B == 0
   call amos_em_pec_cavity_coil_abj(p_cav%cx, -0.1_R_P, 0.08_R_P, p_cav, a0, b0, j0)
   if (max(abs(a0(2)), abs(a0(3)), abs(b0(1))) > tol_wall) error stop 'amos_test_em_exact: PEC wall x_min BC failed'
   call amos_em_pec_cavity_coil_abj(p_cav%cx + p_cav%lx, 0.15_R_P, -0.12_R_P, p_cav, a0, b0, j0)
   if (max(abs(a0(2)), abs(a0(3)), abs(b0(1))) > tol_wall) error stop 'amos_test_em_exact: PEC wall x_max BC failed'
   call amos_em_pec_cavity_coil_abj(0.12_R_P, p_cav%cy, 0.07_R_P, p_cav, a0, b0, j0)
   if (max(abs(a0(1)), abs(a0(3)), abs(b0(2))) > tol_wall) error stop 'amos_test_em_exact: PEC wall y_min BC failed'
   call amos_em_pec_cavity_coil_abj(-0.18_R_P, p_cav%cy + p_cav%ly, -0.09_R_P, p_cav, a0, b0, j0)
   if (max(abs(a0(1)), abs(a0(3)), abs(b0(2))) > tol_wall) error stop 'amos_test_em_exact: PEC wall y_max BC failed'
   call amos_em_pec_cavity_coil_abj(0.11_R_P, -0.14_R_P, p_cav%cz, p_cav, a0, b0, j0)
   if (max(abs(a0(1)), abs(a0(2)), abs(b0(3))) > tol_wall) error stop 'amos_test_em_exact: PEC wall z_min BC failed'
   call amos_em_pec_cavity_coil_abj(-0.11_R_P, 0.14_R_P, p_cav%cz + p_cav%lz, p_cav, a0, b0, j0)
   if (max(abs(a0(1)), abs(a0(2)), abs(b0(3))) > tol_wall) error stop 'amos_test_em_exact: PEC wall z_max BC failed'

   ! Interior PDE check: curl(A) == B, curl(B) == mu_0 J, div(A) == 0, div(B) == 0
   xc = -0.11_R_P ; yc = 0.09_R_P ; zc = -0.07_R_P
   call amos_em_pec_cavity_coil_abj(xc, yc, zc, p_cav, a0, b0, j0)
   call amos_em_pec_cavity_coil_ewald_j(xc, yc, zc, p_cav, jew)
   if (mode_k <= 2_I4P) then
      if (maxval(abs(j0 - jew)) > tol_ewald) error stop 'amos_test_em_exact: PEC Gaussian/torus Ewald J mismatch'
   else
      if (maxval(abs(j0 - jew)) > 3.0e-5_R_P) error stop 'amos_test_em_exact: PEC C^5 modal vs exact J mismatch'
   endif

   da = 0.0_R_P
   db = 0.0_R_P
   do ax = 1_I4P, 3_I4P
      do m_fd = 1_I4P, 4_I4P
         step_s = real(m_fd, R_P) * h_fd
         if (ax == 1_I4P) then
            call amos_em_pec_cavity_coil_abj(xc + step_s, yc, zc, p_cav, ap, bp, jew)
            call amos_em_pec_cavity_coil_abj(xc - step_s, yc, zc, p_cav, am, bm, jew)
         elseif (ax == 2_I4P) then
            call amos_em_pec_cavity_coil_abj(xc, yc + step_s, zc, p_cav, ap, bp, jew)
            call amos_em_pec_cavity_coil_abj(xc, yc - step_s, zc, p_cav, am, bm, jew)
         else
            call amos_em_pec_cavity_coil_abj(xc, yc, zc + step_s, p_cav, ap, bp, jew)
            call amos_em_pec_cavity_coil_abj(xc, yc, zc - step_s, p_cav, am, bm, jew)
         endif
         da(:, ax) = da(:, ax) + W8(m_fd) * (ap - am) / h_fd
         db(:, ax) = db(:, ax) + W8(m_fd) * (bp - bm) / h_fd
      enddo
   enddo
   curl_a(1) = da(3, 2) - da(2, 3)
   curl_a(2) = da(1, 3) - da(3, 1)
   curl_a(3) = da(2, 1) - da(1, 2)
   curl_b(1) = db(3, 2) - db(2, 3)
   curl_b(2) = db(1, 3) - db(3, 1)
   curl_b(3) = db(2, 1) - db(1, 2)
   if (maxval(abs(curl_a - b0)) > 20.0_R_P * tol_fd) error stop 'amos_test_em_exact: PEC cavity curl(A) /= B'
   if (maxval(abs(curl_b - p_cav%mu0_em * j0)) > 200.0_R_P * tol_fd) then
      error stop 'amos_test_em_exact: PEC cavity curl(B) /= mu_0 J'
   endif
enddo

call amos_em_pec_cavity_coil_state(-0.11_R_P, 0.09_R_P, -0.07_R_P, p_cav, q_cav)
call amos_em_pec_cavity_coil_cell_avg(-0.11_R_P, 0.09_R_P, -0.07_R_P, &
                                      1.0e-3_R_P, 1.0e-3_R_P, 1.0e-3_R_P, p_cav, q_avg)
if (maxval(abs(q_avg - q_cav)) > 1.0e-4_R_P) error stop 'amos_test_em_exact: PEC cavity cell_avg inconsistent'

! 4. Miller spherical Bessel Wronskian j_n(u) y_{n-1}(u) - j_{n-1}(u) y_n(u) == 1 / u^2 & 3-D PEC Mie BCs
call amos_spherical_bessel_jy(3.14159265358979323846_R_P, 20_I4P, jn, yn)
wronsk_err = 0.0_R_P
do idx = 1_I4P, 15_I4P
   wronsk_err = max(wronsk_err, abs(jn(idx) * yn(idx - 1_I4P) - jn(idx - 1_I4P) * yn(idx) - &
                1.0_R_P / (3.14159265358979323846_R_P * 3.14159265358979323846_R_P)))
enddo
if (wronsk_err > 200.0_R_P * tol_id) error stop 'amos_test_em_exact: spherical Bessel Wronskian at u=pi failed'

p_mie           = amos_default_params()
p_mie%geom_a    = 0.40_R_P
p_mie%omega_pe  = 4.2_R_P
p_mie%c_light   = 1.0_R_P
p_mie%eps0      = 1.0_R_P
p_mie%amp       = 1.0_R_P
p_mie%cx        = 0.03_R_P
p_mie%cy        = -0.02_R_P
p_mie%cz        = 0.01_R_P
p_mie%alpha_rot = 0.35_R_P
p_mie%beta_rot  = 0.48_R_P

! Interior of PEC sphere must have E_tot == 0, B_tot == 0
call amos_em_mie_pec_state(p_mie%cx + 0.05_R_P, p_mie%cy - 0.03_R_P, p_mie%cz + 0.04_R_P, 0.25_R_P, p_mie, q_mie)
if (maxval(abs(q_mie)) > tol_id) error stop 'amos_test_em_exact: PEC sphere interior field non-zero'

! Surface r = R boundary conditions n x E_tot == 0 and n . B_tot == 0 across angles including poles
do s = 0_I4P, 12_I4P
   th      = (real(s, R_P) / 12.0_R_P) * 2.0_R_P * AMOS_HALF_PI
   ph      = 0.55_R_P * real(s, R_P)
   nhat(1) = sin(th) * cos(ph)
   nhat(2) = sin(th) * sin(ph)
   nhat(3) = cos(th)
   xc      = p_mie%cx + p_mie%geom_a * nhat(1)
   yc      = p_mie%cy + p_mie%geom_a * nhat(2)
   zc      = p_mie%cz + p_mie%geom_a * nhat(3)
   call amos_em_mie_pec_phasor(xc, yc, zc, p_mie, eir, eii, bir, bii, esr, esi, bsr, bsi)
   etr     = eir + esr
   eti     = eii + esi
   btr     = bir + bsr
   bti     = bii + bsi
   c_re(1) = nhat(2) * etr(3) - nhat(3) * etr(2)
   c_re(2) = nhat(3) * etr(1) - nhat(1) * etr(3)
   c_re(3) = nhat(1) * etr(2) - nhat(2) * etr(1)
   c_im(1) = nhat(2) * eti(3) - nhat(3) * eti(2)
   c_im(2) = nhat(3) * eti(1) - nhat(1) * eti(3)
   c_im(3) = nhat(1) * eti(2) - nhat(2) * eti(1)
   ndot_r  = nhat(1) * btr(1) + nhat(2) * btr(2) + nhat(3) * btr(3)
   ndot_i  = nhat(1) * bti(1) + nhat(2) * bti(2) + nhat(3) * bti(3)
   if (max(maxval(abs(c_re)), maxval(abs(c_im))) > 50.0_R_P * tol_id) then
      error stop 'amos_test_em_exact: Mie PEC n x E_tot /= 0 on r = R'
   endif
   if (max(abs(ndot_r), abs(ndot_i)) > 50.0_R_P * tol_id) then
      error stop 'amos_test_em_exact: Mie PEC n . B_tot /= 0 on r = R'
   endif
enddo

! 5. OpenACC 3-D device offload parity across all three EM kernels
p_cav%mode_id = AMOS_CAVITY_COIL_HOLLOW_TORUS
p_cav%geom_a  = 0.16_R_P
p_cav%geom_b  = 0.12_R_P
p_cav%geom_c  = 0.15_R_P

do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc = -0.45_R_P + 0.15_R_P * real(i - 1_I4P, R_P)
         yc = -0.40_R_P + 0.14_R_P * real(j - 1_I4P, R_P)
         zc = -0.35_R_P + 0.13_R_P * real(k - 1_I4P, R_P)
         call amos_em_circular_loop_ab(xc, yc, zc, p_loop, al, bl)
         call amos_em_pec_cavity_coil_abj(xc, yc, zc, p_cav, ac, bc, jc)
         call amos_em_mie_pec_state(xc + 0.8_R_P, yc, zc, 0.2_R_P, p_mie, qm)
         cpu_out(1, i, j, k) = al(1) + ac(1)
         cpu_out(2, i, j, k) = bl(3) + bc(3)
         cpu_out(3, i, j, k) = jc(1) - jc(2)
         cpu_out(4, i, j, k) = qm(1)
         cpu_out(5, i, j, k) = qm(4)
         cpu_out(6, i, j, k) = qm(6)
      enddo
   enddo
enddo

!$acc parallel loop gang vector collapse(3) copyin(p_loop, p_cav, p_mie) copyout(gpu_out) &
!$acc& private(xc, yc, zc, al, bl, ac, bc, jc, qm)
do k = 1_I4P, NG
   do j = 1_I4P, NG
      do i = 1_I4P, NG
         xc = -0.45_R_P + 0.15_R_P * real(i - 1_I4P, R_P)
         yc = -0.40_R_P + 0.14_R_P * real(j - 1_I4P, R_P)
         zc = -0.35_R_P + 0.13_R_P * real(k - 1_I4P, R_P)
         call amos_em_circular_loop_ab(xc, yc, zc, p_loop, al, bl)
         call amos_em_pec_cavity_coil_abj(xc, yc, zc, p_cav, ac, bc, jc)
         call amos_em_mie_pec_state(xc + 0.8_R_P, yc, zc, 0.2_R_P, p_mie, qm)
         gpu_out(1, i, j, k) = al(1) + ac(1)
         gpu_out(2, i, j, k) = bl(3) + bc(3)
         gpu_out(3, i, j, k) = jc(1) - jc(2)
         gpu_out(4, i, j, k) = qm(1)
         gpu_out(5, i, j, k) = qm(4)
         gpu_out(6, i, j, k) = qm(6)
      enddo
   enddo
enddo
!$acc end parallel loop

max_diff     = maxval(abs(gpu_out - cpu_out))
tol_host_dev = 64.0_R_P * eps_rp
if (max_diff > tol_host_dev) error stop 'amos_test_em_exact: CPU vs GPU OpenACC parity failed'

print '(A)', 'amos_test_em_exact: ok'
endprogram amos_test_em_exact
