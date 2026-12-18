!< AMOS test: piecewise Chebyshev Clenshaw 1-D/radial evaluation and 4-point Gauss-Legendre cell averages.
program amos_test_clenshaw
!< AMOS test: piecewise Chebyshev Clenshaw 1-D/radial evaluation and 4-point Gauss-Legendre cell averages.
use amos, only : I4P, R_P, AMOS_PI, AMOS_GL4_NODES, AMOS_GL4_WEIGHTS, AMOS_VISC_CONSTANT, AMOS_WALL_ISOTHERMAL, &
                 amos_params_t, amos_default_params, &
                 amos_clenshaw_eval_unit, amos_clenshaw_eval_d1_unit, amos_clenshaw_find_panel, &
                 amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise, &
                 amos_clenshaw_eval_radial, amos_project_axis_3d, &
                 amos_gl4_point, amos_gl4_weight, &
                 amos_gl4_reduce_1d, amos_gl4_reduce_2d, amos_gl4_reduce_3d, &
                 amos_clenshaw_cell_avg_1d, amos_clenshaw_cell_avg_2d_oriented, amos_clenshaw_cell_avg_3d_oriented
implicit none

#if defined _R_P_IS_R4P
real(R_P), parameter :: TOL_CLENSHAW   = 5.0e-6_R_P
real(R_P), parameter :: TOL_DERIV      = 2.0e-3_R_P
real(R_P), parameter :: TOL_POLY_EXACT = 5.0e-6_R_P
#elif defined _R_P_IS_R16P
real(R_P), parameter :: TOL_CLENSHAW   = 1.0e-31_R_P
real(R_P), parameter :: TOL_DERIV      = 1.0e-29_R_P
real(R_P), parameter :: TOL_POLY_EXACT = 1.0e-31_R_P
#else
real(R_P), parameter :: TOL_CLENSHAW   = 5.0e-15_R_P
real(R_P), parameter :: TOL_DERIV      = 3.0e-13_R_P
real(R_P), parameter :: TOL_POLY_EXACT = 2.0e-14_R_P
#endif

call check_params_and_edge_branches
call check_exp_sin_piecewise
call check_tanh_shock_piecewise
call check_radial_and_oriented_averages
call check_gauss4_3d_exactness_and_order

print '(A)', 'amos_test_clenshaw: ok'

contains
   pure function cos_pi_ratio(num, den) result(cval)
   !< Evaluate `cos(pi * num / den)` with exact integer quadrant reduction to `[0, pi/2]` so large `k * j` loses 0 bits.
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

   pure subroutine project_cheb_panel(a, b, n_coeff, mode, delta, coeff)
   !< Project test function `mode` (`1=exp(sin(x))`, `2=tanh(x/delta)`, `3=exp(-x^2)`, `4=poly7(x)`) onto Chebyshev.
   real(R_P),    intent(in)  :: a, b             !< Panel bounds.
   integer(I4P), intent(in)  :: n_coeff          !< Number of coefficients (M + 1).
   integer(I4P), intent(in)  :: mode             !< Function selector.
   real(R_P),    intent(in)  :: delta            !< Scale parameter.
   real(R_P),    intent(out) :: coeff(1:n_coeff) !< Projected Chebyshev coefficients.
   real(R_P)                 :: fj(0:n_coeff - 1), s_j, x_j, acc, comp, term, t_sum, wj, fac
   integer(I4P)              :: m_deg, j, k

   m_deg = n_coeff - 1_I4P
   do j = 0_I4P, m_deg
      s_j   = cos_pi_ratio(num=j, den=m_deg)
      x_j   = 0.5_R_P * (a + b) + 0.5_R_P * (b - a) * s_j
      fj(j) = eval_target(x=x_j, mode=mode, delta=delta)
   enddo
   do k = 0_I4P, m_deg
      acc  = 0.0_R_P
      comp = 0.0_R_P
      do j = 0_I4P, m_deg
         if (j == 0_I4P .or. j == m_deg) then
            wj = 0.5_R_P
         else
            wj = 1.0_R_P
         endif
         term  = wj * fj(j) * cos_pi_ratio(num=k * j, den=m_deg)
         t_sum = acc + term
         if (abs(acc) >= abs(term)) then
            comp = comp + ((acc - t_sum) + term)
         else
            comp = comp + ((term - t_sum) + acc)
         endif
         acc = t_sum
      enddo
      if (k == 0_I4P .or. k == m_deg) then
         fac = 1.0_R_P / real(m_deg, R_P)
      else
         fac = 2.0_R_P / real(m_deg, R_P)
      endif
      coeff(k + 1_I4P) = fac * (acc + comp)
   enddo
   endsubroutine project_cheb_panel

   pure function eval_target(x, mode, delta) result(val)
   !< Exact target test functions.
   real(R_P),    intent(in) :: x
   integer(I4P), intent(in) :: mode
   real(R_P),    intent(in) :: delta
   real(R_P)                :: val

   select case (mode)
   case (1_I4P)
      val = exp(sin(x))
   case (2_I4P)
      val = tanh(x / delta)
   case (3_I4P)
      val = exp(-x * x)
   case (4_I4P)
      val = 1.0_R_P + 0.5_R_P * x - 0.25_R_P * x**3 + 0.125_R_P * x**5 + 0.0625_R_P * x**7
   case default
      val = 0.0_R_P
   endselect
   endfunction eval_target

   pure function exact_poly7_avg(xc, dx) result(avg)
   !< Exact analytical cell average of `1 + 0.5*x - 0.25*x^3 + 0.125*x^5 + 0.0625*x^7` over `[xc - dx/2, xc + dx/2]`.
   real(R_P), intent(in) :: xc, dx
   real(R_P)             :: avg
   real(R_P)             :: a, b, ia, ib

   a   = xc - 0.5_R_P * dx
   b   = xc + 0.5_R_P * dx
   ia  = a + 0.25_R_P * a**2 - 0.0625_R_P * a**4 + (0.125_R_P / 6.0_R_P) * a**6 + (0.0625_R_P / 8.0_R_P) * a**8
   ib  = b + 0.25_R_P * b**2 - 0.0625_R_P * b**4 + (0.125_R_P / 6.0_R_P) * b**6 + (0.0625_R_P / 8.0_R_P) * b**8
   avg = (ib - ia) / dx
   endfunction exact_poly7_avg

   subroutine check_params_and_edge_branches
   !< Verify default POD parameters, degenerate polynomial degrees, clamping, and out-of-range quadrature selectors.
   type(amos_params_t) :: params
   real(R_P)           :: c1(1), c2(2, 1), k1(2), v, dv, wsum

   params = amos_default_params()
   if (abs(params%gamma - 1.4_R_P) > TOL_POLY_EXACT) error stop 'default gamma mismatch'
   if (params%visc_law /= AMOS_VISC_CONSTANT)        error stop 'default visc_law mismatch'
   if (params%wall_bc /= AMOS_WALL_ISOTHERMAL)       error stop 'default wall_bc mismatch'

   c1(1) = 3.25_R_P
   if (abs(amos_clenshaw_eval_unit(s=0.3_R_P, n_coeff=0_I4P, coeff=c1)) > 0.0_R_P) error stop 'n_coeff=0 eval failed'
   if (abs(amos_clenshaw_eval_unit(s=0.3_R_P, n_coeff=1_I4P, coeff=c1) - 3.25_R_P) > TOL_POLY_EXACT) then
      error stop 'n_coeff=1 eval failed'
   endif
   call amos_clenshaw_eval_d1_unit(s=0.3_R_P, n_coeff=0_I4P, coeff=c1, val=v, dval_ds=dv)
   if (abs(v) > 0.0_R_P .or. abs(dv) > 0.0_R_P) error stop 'n_coeff=0 d1 failed'
   call amos_clenshaw_eval_d1_unit(s=0.3_R_P, n_coeff=1_I4P, coeff=c1, val=v, dval_ds=dv)
   if (abs(v - 3.25_R_P) > TOL_POLY_EXACT .or. abs(dv) > 0.0_R_P) error stop 'n_coeff=1 d1 failed'

   k1       = [-1.0_R_P, 1.0_R_P]
   c2(:, 1) = [2.0_R_P, 0.5_R_P]
   if (amos_clenshaw_find_panel(x=0.1_R_P, n_panels=1_I4P, knots=k1) /= 1_I4P) error stop '1-panel lookup failed'
   call amos_clenshaw_eval_d1_piecewise(x=-2.0_R_P, n_panels=1_I4P, n_coeff=2_I4P, knots=k1, coeff=c2, val=v, dval_dx=dv)
   if (abs(v - 1.5_R_P) > TOL_POLY_EXACT .or. abs(dv) > 0.0_R_P) error stop 'left clamp d1 failed'
   call amos_clenshaw_eval_d1_piecewise(x=2.0_R_P, n_panels=1_I4P, n_coeff=2_I4P, knots=k1, coeff=c2, val=v, dval_dx=dv)
   if (abs(v - 2.5_R_P) > TOL_POLY_EXACT .or. abs(dv) > 0.0_R_P) error stop 'right clamp d1 failed'

   wsum = sum(AMOS_GL4_WEIGHTS)
   if (abs(wsum - 2.0_R_P) > TOL_POLY_EXACT) error stop 'AMOS_GL4_WEIGHTS sum /= 2'
   if (abs(sum(AMOS_GL4_NODES)) > TOL_POLY_EXACT) error stop 'AMOS_GL4_NODES not symmetric'
   if (abs(amos_gl4_point(xc=1.5_R_P, dx=0.4_R_P, q=0_I4P) - 1.5_R_P) > 0.0_R_P) error stop 'gl4_point fallback failed'
   if (abs(amos_gl4_weight(q=0_I4P)) > 0.0_R_P) error stop 'gl4_weight fallback failed'
   if (abs(amos_gl4_weight(1_I4P) + amos_gl4_weight(2_I4P) + amos_gl4_weight(3_I4P) + amos_gl4_weight(4_I4P) - 1.0_R_P) &
       > TOL_POLY_EXACT) error stop 'normalized gl4 weights sum /= 1'
   endsubroutine check_params_and_edge_branches

   subroutine check_exp_sin_piecewise
   !< Verify piecewise Clenshaw accuracy on `exp(sin(x))` over `[-pi, pi]` (`<= 5e-15` in R8P, `<= 1e-31` in R16P).
   integer(I4P), parameter :: N_PANELS = 8_I4P
   integer(I4P), parameter :: N_COEFF  = 35_I4P
   integer(I4P), parameter :: N_SAMPLES = 400_I4P
   real(R_P)               :: knots(N_PANELS + 1), coeff(N_COEFF, N_PANELS)
   real(R_P)               :: x, val, dval, exact_v, exact_dv, max_err, max_derr
   integer(I4P)            :: p, i

   do p = 1_I4P, N_PANELS + 1_I4P
      knots(p) = -AMOS_PI + (2.0_R_P * AMOS_PI) * real(p - 1_I4P, R_P) / real(N_PANELS, R_P)
   enddo
   do p = 1_I4P, N_PANELS
      call project_cheb_panel(a=knots(p), b=knots(p + 1_I4P), n_coeff=N_COEFF, mode=1_I4P, delta=1.0_R_P, &
                              coeff=coeff(1:N_COEFF, p))
   enddo

   max_err  = 0.0_R_P
   max_derr = 0.0_R_P
   do i = 1_I4P, N_SAMPLES
      x        = -AMOS_PI + (2.0_R_P * AMOS_PI) * (real(i - 1_I4P, R_P) + 0.37_R_P) / real(N_SAMPLES, R_P)
      exact_v  = exp(sin(x))
      exact_dv = cos(x) * exact_v
      call amos_clenshaw_eval_d1_piecewise(x=x, n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff, &
                                           val=val, dval_dx=dval)
      max_err  = max(max_err, abs(val - exact_v))
      max_derr = max(max_derr, abs(dval - exact_dv))
      val      = amos_clenshaw_eval_piecewise(x=x, n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff)
      max_err  = max(max_err, abs(val - exact_v))
   enddo

   if (max_err > TOL_CLENSHAW) error stop 'exp(sin(x)) Clenshaw error exceeds tolerance'
   if (max_derr > TOL_DERIV)   error stop 'exp(sin(x)) Clenshaw derivative error exceeds tolerance'
   endsubroutine check_exp_sin_piecewise

   subroutine check_tanh_shock_piecewise
   !< Verify sinh-stretched piecewise Clenshaw on steep `tanh(x / 0.05)` shock profile (`<= 5e-15` R8P, `<= 1e-31` R16P).
   integer(I4P), parameter :: N_PANELS  = 24_I4P
#if defined _R_P_IS_R16P
   integer(I4P), parameter :: N_COEFF   = 35_I4P
#else
   integer(I4P), parameter :: N_COEFF   = 25_I4P
#endif
   integer(I4P), parameter :: N_SAMPLES = 800_I4P
   real(R_P),    parameter :: DELTA     = 0.05_R_P
   real(R_P),    parameter :: ALPHA_MAP = 3.6_R_P
   real(R_P)               :: knots(N_PANELS + 1), coeff(N_COEFF, N_PANELS)
   real(R_P)               :: xi_map, x, val, dval, th, ch_val, exact_dv, max_err, max_derr
   integer(I4P)            :: p, i

   do p = 1_I4P, N_PANELS + 1_I4P
      xi_map   = -1.0_R_P + 2.0_R_P * real(p - 1_I4P, R_P) / real(N_PANELS, R_P)
      knots(p) = sinh(ALPHA_MAP * xi_map) / sinh(ALPHA_MAP)
   enddo
   knots(1)                = -1.0_R_P
   knots(N_PANELS / 2 + 1) = 0.0_R_P
   knots(N_PANELS + 1)     = 1.0_R_P

   do p = 1_I4P, N_PANELS
      call project_cheb_panel(a=knots(p), b=knots(p + 1_I4P), n_coeff=N_COEFF, mode=2_I4P, delta=DELTA, &
                              coeff=coeff(1:N_COEFF, p))
   enddo

   max_err  = 0.0_R_P
   max_derr = 0.0_R_P
   do i = 1_I4P, N_SAMPLES
      x        = -1.0_R_P + 2.0_R_P * (real(i - 1_I4P, R_P) + 0.41_R_P) / real(N_SAMPLES, R_P)
      th       = tanh(x / DELTA)
      ch_val   = cosh(x / DELTA)
      exact_dv = 1.0_R_P / (DELTA * ch_val * ch_val)
      call amos_clenshaw_eval_d1_piecewise(x=x, n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff, &
                                           val=val, dval_dx=dval)
      max_err  = max(max_err, abs(val - th))
      max_derr = max(max_derr, abs(dval - exact_dv))
   enddo

   if (max_err > TOL_CLENSHAW)         error stop 'tanh(x/delta) Clenshaw error exceeds tolerance'
   if (max_derr * DELTA > TOL_DERIV)   error stop 'tanh(x/delta) relative Clenshaw derivative error exceeds tolerance'
   endsubroutine check_tanh_shock_piecewise

   subroutine check_radial_and_oriented_averages
   !< Verify radial evaluation, 3-D axis projection, and 1-D/2-D/3-D oriented Clenshaw cell averages.
   integer(I4P), parameter :: N_PANELS = 6_I4P
   integer(I4P), parameter :: N_COEFF  = 33_I4P
   real(R_P)               :: knots(N_PANELS + 1), coeff_rad(N_COEFF, N_PANELS), coeff_p7(N_COEFF, N_PANELS)
   real(R_P)               :: r, val, xi, avg1, avg2, avg3, ex1
   integer(I4P)            :: p

   do p = 1_I4P, N_PANELS + 1_I4P
      knots(p) = -1.5_R_P + 3.0_R_P * real(p - 1_I4P, R_P) / real(N_PANELS, R_P)
   enddo
   do p = 1_I4P, N_PANELS
      call project_cheb_panel(a=knots(p), b=knots(p + 1_I4P), n_coeff=N_COEFF, mode=3_I4P, delta=1.0_R_P, &
                              coeff=coeff_rad(1:N_COEFF, p))
      call project_cheb_panel(a=knots(p), b=knots(p + 1_I4P), n_coeff=N_COEFF, mode=4_I4P, delta=1.0_R_P, &
                              coeff=coeff_p7(1:N_COEFF, p))
   enddo

   r   = sqrt((0.5_R_P - 0.1_R_P)**2 + (-0.2_R_P + 0.3_R_P)**2 + (0.4_R_P - 0.05_R_P)**2)
   val = amos_clenshaw_eval_radial(x=0.5_R_P, y=-0.2_R_P, z=0.4_R_P, cx=0.1_R_P, cy=-0.3_R_P, cz=0.05_R_P, &
                                   n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff_rad)
   if (abs(val - exp(-r * r)) > TOL_CLENSHAW) error stop 'radial Clenshaw evaluation failed'

   xi = amos_project_axis_3d(x=1.2_R_P, y=-0.4_R_P, z=0.7_R_P, x0=0.2_R_P, y0=-0.4_R_P, z0=0.7_R_P, &
                             alpha=0.0_R_P, beta=0.0_R_P)
   if (abs(xi - 1.0_R_P) > TOL_POLY_EXACT) error stop 'amos_project_axis_3d failed'

   avg1 = amos_clenshaw_cell_avg_1d(xc=0.25_R_P, dx=0.4_R_P, n_panels=N_PANELS, n_coeff=N_COEFF, &
                                    knots=knots, coeff=coeff_p7)
   ex1  = exact_poly7_avg(xc=0.25_R_P, dx=0.4_R_P)
   if (abs(avg1 - ex1) > TOL_POLY_EXACT) error stop '1-D Clenshaw cell average on degree-7 polynomial failed'

   avg2 = amos_clenshaw_cell_avg_2d_oriented(xc=0.25_R_P, yc=-0.3_R_P, dx=0.4_R_P, dy=0.5_R_P, &
                                             nx=1.0_R_P, ny=0.0_R_P, x0=0.0_R_P, y0=0.0_R_P, &
                                             n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff_p7)
   if (abs(avg2 - ex1) > TOL_POLY_EXACT) error stop '2-D oriented Clenshaw cell average failed'

   avg3 = amos_clenshaw_cell_avg_3d_oriented(xc=0.25_R_P, yc=-0.3_R_P, zc=0.1_R_P, dx=0.4_R_P, dy=0.5_R_P, dz=0.3_R_P, &
                                             nx=1.0_R_P, ny=0.0_R_P, nz=0.0_R_P, x0=0.0_R_P, y0=0.0_R_P, z0=0.0_R_P, &
                                             n_panels=N_PANELS, n_coeff=N_COEFF, knots=knots, coeff=coeff_p7)
   if (abs(avg3 - ex1) > TOL_POLY_EXACT) error stop '3-D oriented Clenshaw cell average failed'
   endsubroutine check_radial_and_oriented_averages

   subroutine check_gauss4_3d_exactness_and_order
   !< Verify exactness on 3-D polynomials up to degree 7 in each axis and `p_obs >= 7.95` convergence rate.
   real(R_P)    :: f3d(4, 4, 4), xc, yc, zc, dx, dy, dz, xq, yq, zq
   real(R_P)    :: avg_num, avg_exact, err_h1, err_h2, p_obs
   integer(I4P) :: qx, qy, qz

   xc = 0.35_R_P
   yc = -0.25_R_P
   zc = 0.15_R_P
   dx = 0.6_R_P
   dy = 0.5_R_P
   dz = 0.7_R_P

   do qz = 1_I4P, 4_I4P
      zq = amos_gl4_point(xc=zc, dx=dz, q=qz)
      do qy = 1_I4P, 4_I4P
         yq = amos_gl4_point(xc=yc, dx=dy, q=qy)
         do qx = 1_I4P, 4_I4P
            xq = amos_gl4_point(xc=xc, dx=dx, q=qx)
            f3d(qx, qy, qz) = eval_target(x=xq, mode=4_I4P, delta=1.0_R_P) * &
                              eval_target(x=yq, mode=4_I4P, delta=1.0_R_P) * &
                              eval_target(x=zq, mode=4_I4P, delta=1.0_R_P)
         enddo
      enddo
   enddo

   avg_num   = amos_gl4_reduce_3d(fval=f3d)
   avg_exact = exact_poly7_avg(xc=xc, dx=dx) * exact_poly7_avg(xc=yc, dx=dy) * exact_poly7_avg(xc=zc, dx=dz)
   if (abs(avg_num - avg_exact) > TOL_POLY_EXACT) error stop '3-D Gauss-4 not exact on degree-(7,7,7) polynomial'

   err_h1 = deg8_3d_quad_error(xc=0.4_R_P, yc=0.3_R_P, zc=0.2_R_P, h=1.6_R_P)
   err_h2 = deg8_3d_quad_error(xc=0.4_R_P, yc=0.3_R_P, zc=0.2_R_P, h=0.8_R_P)
   p_obs  = log(err_h1 / err_h2) / log(2.0_R_P)
   if (p_obs < 7.95_R_P) error stop '3-D Gauss-4 cell average observed order p_obs < 7.95'
   endsubroutine check_gauss4_3d_exactness_and_order

   pure function deg8_3d_quad_error(xc, yc, zc, h) result(err)
   !< Return absolute quadrature error of 4-pt 3-D Gauss-Legendre cell average on `x^8 + 0.5*y^8 + 0.25*z^8`.
   real(R_P), intent(in) :: xc, yc, zc, h
   real(R_P)             :: err
   real(R_P)             :: f3d(4, 4, 4), xq, yq, zq, ex_x, ex_y, ex_z, ex_tot
   integer(I4P)          :: qx, qy, qz

   do qz = 1_I4P, 4_I4P
      zq = amos_gl4_point(xc=zc, dx=h, q=qz)
      do qy = 1_I4P, 4_I4P
         yq = amos_gl4_point(xc=yc, dx=h, q=qy)
         do qx = 1_I4P, 4_I4P
            xq              = amos_gl4_point(xc=xc, dx=h, q=qx)
            f3d(qx, qy, qz) = xq**8 + 0.5_R_P * yq**8 + 0.25_R_P * zq**8
         enddo
      enddo
   enddo
   ex_x   = ((xc + 0.5_R_P * h)**9 - (xc - 0.5_R_P * h)**9) / (9.0_R_P * h)
   ex_y   = ((yc + 0.5_R_P * h)**9 - (yc - 0.5_R_P * h)**9) / (9.0_R_P * h)
   ex_z   = ((zc + 0.5_R_P * h)**9 - (zc - 0.5_R_P * h)**9) / (9.0_R_P * h)
   ex_tot = ex_x + 0.5_R_P * ex_y + 0.25_R_P * ex_z
   err    = abs(amos_gl4_reduce_3d(fval=f3d) - ex_tot)
   endfunction deg8_3d_quad_error
endprogram amos_test_clenshaw
