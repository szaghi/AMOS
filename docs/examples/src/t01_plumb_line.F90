!< Tutorial Chapter 1: POD parameters, piecewise Clenshaw evaluation, and Gauss-4 vs midpoint cell averages.
program t01_plumb_line
!run t01_plumb_line t01_plumb_line
!region use_and_params
use amos, only : I4P, R_P, AMOS_PI, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, &
                 amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise, &
                 amos_gl4_point, amos_gl4_reduce_3d
implicit none

type(amos_params_t) :: params
params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND
params%mach_inf = 2.0_R_P
!endregion use_and_params

call check_piecewise_clenshaw
call compare_midpoint_vs_gauss4

contains
   pure function cos_pi_ratio(num, den) result(cval)
   integer(I4P), intent(in) :: num, den
   real(R_P)                :: cval
   integer(I4P)             :: r
   r = modulo(num, 2_I4P * den)
   if (r > den) r = 2_I4P * den - r
   if (2_I4P * r == den) then
      cval = 0.0_R_P
   elseif (2_I4P * r > den) then
      cval = -cos(AMOS_PI * real(den - r, R_P) / real(den, R_P))
   else
      cval = cos(AMOS_PI * real(r, R_P) / real(den, R_P))
   endif
   endfunction cos_pi_ratio

   subroutine check_piecewise_clenshaw
   !< Project f(x) = exp(x / 2) onto 4 panels x 18 Chebyshev nodes on [-1, 1] and evaluate f and df/dx via Clenshaw.
   integer(I4P), parameter :: NP = 4_I4P, NC = 18_I4P
   real(R_P),    parameter :: KNOTS(NP + 1) = [-1.0_R_P, -0.5_R_P, 0.0_R_P, 0.5_R_P, 1.0_R_P]
   real(R_P)               :: coeff(NC, NP), fnodes(NC)
   real(R_P)               :: a, b, s_j, x_j, acc, w_end, x_q, val, dval, max_v, max_dv
   integer(I4P)            :: p, j, k, iq

   do p = 1_I4P, NP
      a = KNOTS(p)
      b = KNOTS(p + 1_I4P)
      do j = 1_I4P, NC
         s_j       = cos_pi_ratio(j - 1_I4P, NC - 1_I4P)
         x_j       = 0.5_R_P * ((a + b) + (b - a) * s_j)
         fnodes(j) = exp(0.5_R_P * x_j)
      enddo
      do k = 1_I4P, NC
         acc = 0.0_R_P
         do j = 1_I4P, NC
            w_end = 1.0_R_P
            if (j == 1_I4P .or. j == NC) w_end = 0.5_R_P
            acc = acc + w_end * fnodes(j) * cos_pi_ratio((k - 1_I4P) * (j - 1_I4P), NC - 1_I4P)
         enddo
         coeff(k, p) = (2.0_R_P / real(NC - 1_I4P, R_P)) * acc
         if (k == 1_I4P .or. k == NC) coeff(k, p) = 0.5_R_P * coeff(k, p)
      enddo
   enddo

   !region clenshaw_eval
   max_v  = 0.0_R_P
   max_dv = 0.0_R_P
   do iq = 0_I4P, 80_I4P
      x_q = -1.0_R_P + 2.0_R_P * real(iq, R_P) / 80.0_R_P
      val = amos_clenshaw_eval_piecewise(x=x_q, n_panels=NP, n_coeff=NC, knots=KNOTS, coeff=coeff)
      call amos_clenshaw_eval_d1_piecewise(x=x_q, n_panels=NP, n_coeff=NC, knots=KNOTS, coeff=coeff, &
                                           val=val, dval_dx=dval)
      max_v  = max(max_v,  abs(val  - exp(0.5_R_P * x_q)))
      max_dv = max(max_dv, abs(dval - 0.5_R_P * exp(0.5_R_P * x_q)))
   enddo
   !endregion clenshaw_eval
   print '(A,L2,A,L2)', 'Clenshaw value < 5e-15 :', max_v < 5.0e-15_R_P, &
                        '   derivative < 3e-13 :', max_dv < 3.0e-13_R_P
   endsubroutine check_piecewise_clenshaw

   subroutine compare_midpoint_vs_gauss4
   !< Compare cell-center point evaluation against 4-point 3-D Gauss-Legendre cell averages on [0, 1]^3.
   integer(I4P), parameter :: GRIDS(3) = [8_I4P, 16_I4P, 32_I4P]
   real(R_P)               :: f_pts(4, 4, 4)
   real(R_P)               :: h, dv, xc, yc, zc, xq, yq, zq, fac_x, fac_yz, avg_exact, avg_gl4
   real(R_P)               :: sum_mid, sum_gl4, err_mid, err_gl4, prev_mid, prev_gl4, p_mid, p_gl4
   integer(I4P)            :: ig, n, i, j, k, qx, qy, qz

   print '(A)', '  cells    midpoint L2 err   order   Gauss-4 L2 err   order'
   prev_mid = 0.0_R_P
   prev_gl4 = 0.0_R_P
   do ig = 1_I4P, 3_I4P
      n       = GRIDS(ig)
      h       = 1.0_R_P / real(n, R_P)
      dv      = h * h * h
      fac_x   = (exp(0.5_R_P * h) - exp(-0.5_R_P * h)) / h
      fac_yz  = (2.0_R_P * sin(3.5_R_P * h)) / (7.0_R_P * h)
      sum_mid = 0.0_R_P
      sum_gl4 = 0.0_R_P
      !region gauss4_cell
      do k = 1_I4P, n
         zc = (real(k, R_P) - 0.5_R_P) * h
         do j = 1_I4P, n
            yc = (real(j, R_P) - 0.5_R_P) * h
            do i = 1_I4P, n
               xc        = (real(i, R_P) - 0.5_R_P) * h
               avg_exact = (fac_x * exp(xc)) * (fac_yz * cos(7.0_R_P * yc)) * (fac_yz * cos(7.0_R_P * zc))
               do qz = 1_I4P, 4_I4P
                  zq = amos_gl4_point(xc=zc, dx=h, q=qz)
                  do qy = 1_I4P, 4_I4P
                     yq = amos_gl4_point(xc=yc, dx=h, q=qy)
                     do qx = 1_I4P, 4_I4P
                        xq                = amos_gl4_point(xc=xc, dx=h, q=qx)
                        f_pts(qx, qy, qz) = exp(xq) * cos(7.0_R_P * yq) * cos(7.0_R_P * zq)
                     enddo
                  enddo
               enddo
               avg_gl4 = amos_gl4_reduce_3d(fval=f_pts)
               sum_mid = sum_mid + dv * (exp(xc) * cos(7.0_R_P * yc) * cos(7.0_R_P * zc) - avg_exact)**2
               sum_gl4 = sum_gl4 + dv * (avg_gl4 - avg_exact)**2
            enddo
         enddo
      enddo
      !endregion gauss4_cell
      err_mid = sqrt(sum_mid)
      err_gl4 = sqrt(sum_gl4)
      if (ig == 1_I4P) then
         print '(I5,A,ES19.3,A,ES17.3,A)', n, '^3', err_mid, '      --', err_gl4, '      --'
      else
         p_mid = log(prev_mid / err_mid) / log(2.0_R_P)
         p_gl4 = log(prev_gl4 / err_gl4) / log(2.0_R_P)
         print '(I5,A,ES19.3,F8.2,ES17.3,F8.2)', n, '^3', err_mid, p_mid, err_gl4, p_gl4
      endif
      prev_mid = err_mid
      prev_gl4 = err_gl4
   enddo
   if (params%mach_inf <= 0.0_R_P) error stop 'invalid params'
   endsubroutine compare_midpoint_vs_gauss4
endprogram t01_plumb_line
