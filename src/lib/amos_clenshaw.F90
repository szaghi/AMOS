!< AMOS, piecewise Chebyshev Clenshaw 1-D/radial evaluator and 4-point Gauss-Legendre cell-average kernels.
module amos_clenshaw
!< AMOS, piecewise Chebyshev Clenshaw 1-D/radial evaluator and 4-point Gauss-Legendre cell-average kernels.
!<
!< Implements the compile-time ODE/BVP/eigenmode truth boundary (plan #1, step 1.1; decision D2):
!<
!< * backward Clenshaw evaluation of `p(s) = sum_{k=0}^{M} c_k T_k(s)` on `s in [-1, 1]` using purely algebraic IEEE
!<   multiply/add/subtract operations (no transcendental device intrinsics, giving bitwise CPU-GPU parity under `nofma`);
!< * single-pass value + first-derivative Clenshaw recurrence `dp/dx` for similarity streamfunctions and eigenmodes;
!< * `O(log P)` binary-searched piecewise multi-panel Chebyshev evaluation with cancellation-free panel mapping
!<   `s = ((x - a) - (b - x)) / (b - a)` so thin stretched panels around steep shocks avoid midpoint loss of precision;
!< * 1-D, 2-D, and 3-D 4-point tensor-product Gauss-Legendre cell-average primitives (`O(h^8)`, exact up to degree 7 in
!<   every coordinate) for finite-volume initial conditions and error norms.
use penf,                 only : I4P
use amos_kind_parameters, only : R_P
use amos_parameters,      only : AMOS_GL4_W_INNER, AMOS_GL4_W_OUTER, AMOS_GL4_X_INNER, AMOS_GL4_X_OUTER
implicit none
private

public :: amos_clenshaw_eval_unit, amos_clenshaw_eval_d1_unit
public :: amos_clenshaw_find_panel
public :: amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise
public :: amos_clenshaw_eval_radial, amos_project_axis_3d
public :: amos_gl4_point, amos_gl4_weight
public :: amos_gl4_reduce_1d, amos_gl4_reduce_2d, amos_gl4_reduce_3d
public :: amos_clenshaw_cell_avg_1d, amos_clenshaw_cell_avg_2d_oriented, amos_clenshaw_cell_avg_3d_oriented

contains
   pure function amos_clenshaw_eval_unit(s, n_coeff, coeff) result(val)
   !< Evaluate `p(s) = sum_{k=0}^{n_coeff-1} coeff(k+1) * T_k(s)` on `s in [-1, 1]` by Clenshaw's backward recurrence.
   real(R_P),    intent(in) :: s                !< Reference coordinate in [-1, 1].
   integer(I4P), intent(in) :: n_coeff          !< Number of Chebyshev coefficients (M + 1 >= 1).
   real(R_P),    intent(in) :: coeff(1:n_coeff) !< Chebyshev coefficients [c_0, c_1, ..., c_M].
   real(R_P)                :: val              !< Evaluated polynomial value p(s).
   real(R_P)                :: b1, b2, bk, two_s
   integer(I4P)             :: k
   !$acc routine seq
   !$omp declare target

   if (n_coeff <= 0_I4P) then
      val = 0.0_R_P
      return
   endif
   if (n_coeff == 1_I4P) then
      val = coeff(1)
      return
   endif
   b1    = 0.0_R_P
   b2    = 0.0_R_P
   two_s = 2.0_R_P * s
   do k = n_coeff, 2_I4P, -1_I4P
      bk = two_s * b1 - b2 + coeff(k)
      b2 = b1
      b1 = bk
   enddo
   val = s * b1 - b2 + coeff(1)
   endfunction amos_clenshaw_eval_unit

   pure subroutine amos_clenshaw_eval_d1_unit(s, n_coeff, coeff, val, dval_ds)
   !< Evaluate `p(s)` and `dp/ds(s)` simultaneously on `s in [-1, 1]` by differentiated Clenshaw recurrence.
   real(R_P),    intent(in)  :: s                !< Reference coordinate in [-1, 1].
   integer(I4P), intent(in)  :: n_coeff          !< Number of Chebyshev coefficients (M + 1 >= 1).
   real(R_P),    intent(in)  :: coeff(1:n_coeff) !< Chebyshev coefficients [c_0, c_1, ..., c_M].
   real(R_P),    intent(out) :: val              !< Polynomial value p(s).
   real(R_P),    intent(out) :: dval_ds          !< First derivative dp/ds(s).
   real(R_P)                 :: b1, b2, bk, db1, db2, dbk, two_s
   integer(I4P)              :: k
   !$acc routine seq
   !$omp declare target

   if (n_coeff <= 0_I4P) then
      val     = 0.0_R_P
      dval_ds = 0.0_R_P
      return
   endif
   if (n_coeff == 1_I4P) then
      val     = coeff(1)
      dval_ds = 0.0_R_P
      return
   endif
   b1    = 0.0_R_P
   b2    = 0.0_R_P
   db1   = 0.0_R_P
   db2   = 0.0_R_P
   two_s = 2.0_R_P * s
   do k = n_coeff, 2_I4P, -1_I4P
      dbk = 2.0_R_P * b1 + two_s * db1 - db2
      bk  = two_s * b1 - b2 + coeff(k)
      db2 = db1
      db1 = dbk
      b2  = b1
      b1  = bk
   enddo
   val     = s * b1 - b2 + coeff(1)
   dval_ds = b1 + s * db1 - db2
   endsubroutine amos_clenshaw_eval_d1_unit

   pure function amos_clenshaw_find_panel(x, n_panels, knots) result(panel)
   !< Locate `panel in [1, n_panels]` containing `x` inside strictly increasing `knots(1:n_panels+1)` via binary search.
   real(R_P),    intent(in) :: x                     !< Physical coordinate.
   integer(I4P), intent(in) :: n_panels              !< Number of panels (>= 1).
   real(R_P),    intent(in) :: knots(1:n_panels + 1) !< Strictly increasing panel boundaries.
   integer(I4P)             :: panel                 !< Panel index in [1, n_panels].
   integer(I4P)             :: lo, hi, mid
   !$acc routine seq
   !$omp declare target

   if (n_panels <= 1_I4P) then
      panel = 1_I4P
      return
   endif
   if (x <= knots(2)) then
      panel = 1_I4P
      return
   endif
   if (x >= knots(n_panels)) then
      panel = n_panels
      return
   endif
   lo = 1_I4P
   hi = n_panels
   do while (lo < hi)
      mid = (lo + hi + 1_I4P) / 2_I4P
      if (x >= knots(mid)) then
         lo = mid
      else
         hi = mid - 1_I4P
      endif
   enddo
   panel = lo
   endfunction amos_clenshaw_find_panel

   pure function amos_clenshaw_eval_piecewise(x, n_panels, n_coeff, knots, coeff) result(val)
   !< Evaluate a piecewise Chebyshev Clenshaw expansion at `x`, clamping outside `[knots(1), knots(n_panels+1)]`.
   real(R_P),    intent(in) :: x                             !< Physical coordinate.
   integer(I4P), intent(in) :: n_panels                      !< Number of panels (>= 1).
   integer(I4P), intent(in) :: n_coeff                       !< Number of Chebyshev coefficients per panel (>= 1).
   real(R_P),    intent(in) :: knots(1:n_panels + 1)         !< Strictly increasing panel boundaries.
   real(R_P),    intent(in) :: coeff(1:n_coeff, 1:n_panels)  !< Column-major coefficients: `coeff(:, p)` for panel `p`.
   real(R_P)                :: val                           !< Evaluated value f(x).
   real(R_P)                :: x_eff, a, b, s
   integer(I4P)             :: p
   !$acc routine seq
   !$omp declare target

   x_eff = min(max(x, knots(1)), knots(n_panels + 1))
   p     = amos_clenshaw_find_panel(x=x_eff, n_panels=n_panels, knots=knots)
   a     = knots(p)
   b     = knots(p + 1_I4P)
   s     = ((x_eff - a) - (b - x_eff)) / (b - a)
   val   = amos_clenshaw_eval_unit(s=s, n_coeff=n_coeff, coeff=coeff(1:n_coeff, p))
   endfunction amos_clenshaw_eval_piecewise

   pure subroutine amos_clenshaw_eval_d1_piecewise(x, n_panels, n_coeff, knots, coeff, val, dval_dx)
   !< Evaluate a piecewise Chebyshev Clenshaw expansion and its physical first derivative `df/dx` at `x`.
   !<
   !< Outside `[knots(1), knots(n_panels+1)]`, `val` clamps to the endpoint value and `dval_dx` vanishes cleanly.
   real(R_P),    intent(in)  :: x                             !< Physical coordinate.
   integer(I4P), intent(in)  :: n_panels                      !< Number of panels (>= 1).
   integer(I4P), intent(in)  :: n_coeff                       !< Number of Chebyshev coefficients per panel (>= 1).
   real(R_P),    intent(in)  :: knots(1:n_panels + 1)         !< Strictly increasing panel boundaries.
   real(R_P),    intent(in)  :: coeff(1:n_coeff, 1:n_panels)  !< Column-major coefficients: `coeff(:, p)` for panel `p`.
   real(R_P),    intent(out) :: val                           !< Evaluated value f(x).
   real(R_P),    intent(out) :: dval_dx                       !< Evaluated derivative df/dx(x).
   real(R_P)                 :: x_eff, a, b, s, dval_ds
   integer(I4P)              :: p
   !$acc routine seq
   !$omp declare target

   if (x < knots(1)) then
      val     = amos_clenshaw_eval_unit(s=-1.0_R_P, n_coeff=n_coeff, coeff=coeff(1:n_coeff, 1))
      dval_dx = 0.0_R_P
      return
   endif
   if (x > knots(n_panels + 1)) then
      val     = amos_clenshaw_eval_unit(s=1.0_R_P, n_coeff=n_coeff, coeff=coeff(1:n_coeff, n_panels))
      dval_dx = 0.0_R_P
      return
   endif
   x_eff = x
   p     = amos_clenshaw_find_panel(x=x_eff, n_panels=n_panels, knots=knots)
   a     = knots(p)
   b     = knots(p + 1_I4P)
   s     = ((x_eff - a) - (b - x_eff)) / (b - a)
   call amos_clenshaw_eval_d1_unit(s=s, n_coeff=n_coeff, coeff=coeff(1:n_coeff, p), val=val, dval_ds=dval_ds)
   dval_dx = (2.0_R_P / (b - a)) * dval_ds
   endsubroutine amos_clenshaw_eval_d1_piecewise

   pure function amos_clenshaw_eval_radial(x, y, z, cx, cy, cz, n_panels, n_coeff, knots, coeff) result(val)
   !< Evaluate a radial piecewise Chebyshev Clenshaw profile `f(r)` around center `(cx, cy, cz)`.
   real(R_P),    intent(in) :: x, y, z                       !< Evaluation point coordinates.
   real(R_P),    intent(in) :: cx, cy, cz                    !< Radial center coordinates.
   integer(I4P), intent(in) :: n_panels                      !< Number of radial panels.
   integer(I4P), intent(in) :: n_coeff                       !< Number of Chebyshev coefficients per panel.
   real(R_P),    intent(in) :: knots(1:n_panels + 1)         !< Radial panel boundaries.
   real(R_P),    intent(in) :: coeff(1:n_coeff, 1:n_panels)  !< Radial Chebyshev coefficients.
   real(R_P)                :: val                           !< Evaluated radial profile value.
   real(R_P)                :: dx, dy, dz, r
   !$acc routine seq
   !$omp declare target

   dx  = x - cx
   dy  = y - cy
   dz  = z - cz
   r   = sqrt(dx * dx + dy * dy + dz * dz)
   val = amos_clenshaw_eval_piecewise(x=r, n_panels=n_panels, n_coeff=n_coeff, knots=knots, coeff=coeff)
   endfunction amos_clenshaw_eval_radial

   pure function amos_project_axis_3d(x, y, z, x0, y0, z0, alpha, beta) result(xi)
   !< Project `(x - x0, y - y0, z - z0)` onto unit axis `n(alpha, beta) = (cos a cos b, sin a cos b, sin b)`.
   real(R_P), intent(in) :: x, y, z    !< Cartesian coordinates.
   real(R_P), intent(in) :: x0, y0, z0 !< Reference origin on the profile axis.
   real(R_P), intent(in) :: alpha      !< Azimuthal angle in radians.
   real(R_P), intent(in) :: beta       !< Elevation angle in radians.
   real(R_P)             :: xi         !< Projected 1-D coordinate along n.
   real(R_P)             :: cb, nx, ny, nz
   !$acc routine seq
   !$omp declare target

   cb = cos(beta)
   nx = cos(alpha) * cb
   ny = sin(alpha) * cb
   nz = sin(beta)
   xi = nx * (x - x0) + ny * (y - y0) + nz * (z - z0)
   endfunction amos_project_axis_3d

   pure function amos_gl4_point(xc, dx, q) result(xq)
   !< Return the `q`-th (`q in 1..4`) 4-point Gauss-Legendre coordinate inside cell `[xc - dx/2, xc + dx/2]`.
   real(R_P),    intent(in) :: xc !< Cell center coordinate.
   real(R_P),    intent(in) :: dx !< Cell width.
   integer(I4P), intent(in) :: q  !< Quadrature point index in 1..4.
   real(R_P)                :: xq !< Physical quadrature coordinate.
   real(R_P)                :: half_dx
   !$acc routine seq
   !$omp declare target

   half_dx = 0.5_R_P * dx
   select case (q)
   case (1_I4P)
      xq = xc - half_dx * AMOS_GL4_X_OUTER
   case (2_I4P)
      xq = xc - half_dx * AMOS_GL4_X_INNER
   case (3_I4P)
      xq = xc + half_dx * AMOS_GL4_X_INNER
   case (4_I4P)
      xq = xc + half_dx * AMOS_GL4_X_OUTER
   case default
      xq = xc
   endselect
   endfunction amos_gl4_point

   pure function amos_gl4_weight(q) result(wq)
   !< Return the `q`-th (`q in 1..4`) normalized 4-point Gauss-Legendre cell-average weight (summing to 1).
   integer(I4P), intent(in) :: q  !< Quadrature point index in 1..4.
   real(R_P)                :: wq !< Normalized weight `w_q / 2`.
   !$acc routine seq
   !$omp declare target

   select case (q)
   case (1_I4P, 4_I4P)
      wq = 0.5_R_P * AMOS_GL4_W_OUTER
   case (2_I4P, 3_I4P)
      wq = 0.5_R_P * AMOS_GL4_W_INNER
   case default
      wq = 0.0_R_P
   endselect
   endfunction amos_gl4_weight

   pure function amos_gl4_reduce_1d(fval) result(avg)
   !< Reduce 4 1-D Gauss-Legendre point values `fval(1:4)` into the cell average with symmetric pairwise grouping.
   real(R_P), intent(in) :: fval(1:4) !< Function values at `q = 1..4`.
   real(R_P)             :: avg       !< 1-D cell average.
   !$acc routine seq
   !$omp declare target

   avg = 0.5_R_P * (AMOS_GL4_W_OUTER * (fval(1) + fval(4)) + AMOS_GL4_W_INNER * (fval(2) + fval(3)))
   endfunction amos_gl4_reduce_1d

   pure function amos_gl4_reduce_2d(fval) result(avg)
   !< Reduce 16 2-D tensor-product Gauss-Legendre point values `fval(1:4, 1:4)` into the 2-D cell average.
   real(R_P), intent(in) :: fval(1:4, 1:4) !< Function values `f(x_i, y_j)` with `i` innermost.
   real(R_P)             :: avg            !< 2-D cell average.
   real(R_P)             :: row_avg(1:4)
   integer(I4P)          :: qy
   !$acc routine seq
   !$omp declare target

   do qy = 1_I4P, 4_I4P
      row_avg(qy) = amos_gl4_reduce_1d(fval=fval(1:4, qy))
   enddo
   avg = amos_gl4_reduce_1d(fval=row_avg)
   endfunction amos_gl4_reduce_2d

   pure function amos_gl4_reduce_3d(fval) result(avg)
   !< Reduce 64 3-D tensor-product Gauss-Legendre point values `fval(1:4, 1:4, 1:4)` into the 3-D cell average.
   real(R_P), intent(in) :: fval(1:4, 1:4, 1:4) !< Function values `f(x_i, y_j, z_k)` with `i` innermost.
   real(R_P)             :: avg                 !< 3-D cell average.
   real(R_P)             :: slab_avg(1:4)
   integer(I4P)          :: qz
   !$acc routine seq
   !$omp declare target

   do qz = 1_I4P, 4_I4P
      slab_avg(qz) = amos_gl4_reduce_2d(fval=fval(1:4, 1:4, qz))
   enddo
   avg = amos_gl4_reduce_1d(fval=slab_avg)
   endfunction amos_gl4_reduce_3d

   pure function amos_clenshaw_cell_avg_1d(xc, dx, n_panels, n_coeff, knots, coeff) result(avg)
   !< Compute the 4-point Gauss-Legendre 1-D cell average of a piecewise Clenshaw table on `[xc - dx/2, xc + dx/2]`.
   real(R_P),    intent(in) :: xc                            !< Cell center coordinate.
   real(R_P),    intent(in) :: dx                            !< Cell width.
   integer(I4P), intent(in) :: n_panels                      !< Number of Chebyshev panels.
   integer(I4P), intent(in) :: n_coeff                       !< Number of Chebyshev coefficients per panel.
   real(R_P),    intent(in) :: knots(1:n_panels + 1)         !< Panel boundaries.
   real(R_P),    intent(in) :: coeff(1:n_coeff, 1:n_panels)  !< Chebyshev coefficients.
   real(R_P)                :: avg                           !< 1-D cell average.
   real(R_P)                :: fval(1:4), xq
   integer(I4P)             :: qx
   !$acc routine seq
   !$omp declare target

   do qx = 1_I4P, 4_I4P
      xq       = amos_gl4_point(xc=xc, dx=dx, q=qx)
      fval(qx) = amos_clenshaw_eval_piecewise(x=xq, n_panels=n_panels, n_coeff=n_coeff, knots=knots, coeff=coeff)
   enddo
   avg = amos_gl4_reduce_1d(fval=fval)
   endfunction amos_clenshaw_cell_avg_1d

   pure function amos_clenshaw_cell_avg_2d_oriented(xc, yc, dx, dy, nx, ny, x0, y0, &
                                                    n_panels, n_coeff, knots, coeff) result(avg)
   !< Compute the 16-point Gauss-Legendre 2-D cell average of `f(nx*(x - x0) + ny*(y - y0))`.
   real(R_P),    intent(in) :: xc, yc                        !< Cell center coordinates.
   real(R_P),    intent(in) :: dx, dy                        !< Cell widths.
   real(R_P),    intent(in) :: nx, ny                        !< Profile normal components.
   real(R_P),    intent(in) :: x0, y0                        !< Origin on profile axis.
   integer(I4P), intent(in) :: n_panels                      !< Number of Chebyshev panels.
   integer(I4P), intent(in) :: n_coeff                       !< Number of Chebyshev coefficients per panel.
   real(R_P),    intent(in) :: knots(1:n_panels + 1)         !< Panel boundaries.
   real(R_P),    intent(in) :: coeff(1:n_coeff, 1:n_panels)  !< Chebyshev coefficients.
   real(R_P)                :: avg                           !< 2-D cell average.
   real(R_P)                :: frow(1:4), row_avg(1:4), xq, yq, xi
   integer(I4P)             :: qx, qy
   !$acc routine seq
   !$omp declare target

   do qy = 1_I4P, 4_I4P
      yq = amos_gl4_point(xc=yc, dx=dy, q=qy)
      do qx = 1_I4P, 4_I4P
         xq       = amos_gl4_point(xc=xc, dx=dx, q=qx)
         xi       = nx * (xq - x0) + ny * (yq - y0)
         frow(qx) = amos_clenshaw_eval_piecewise(x=xi, n_panels=n_panels, n_coeff=n_coeff, knots=knots, coeff=coeff)
      enddo
      row_avg(qy) = amos_gl4_reduce_1d(fval=frow)
   enddo
   avg = amos_gl4_reduce_1d(fval=row_avg)
   endfunction amos_clenshaw_cell_avg_2d_oriented

   pure function amos_clenshaw_cell_avg_3d_oriented(xc, yc, zc, dx, dy, dz, nx, ny, nz, x0, y0, z0, &
                                                    n_panels, n_coeff, knots, coeff) result(avg)
   !< Compute the 64-point Gauss-Legendre 3-D cell average of `f(nx*(x - x0) + ny*(y - y0) + nz*(z - z0))`.
   real(R_P),    intent(in) :: xc, yc, zc                    !< Cell center coordinates.
   real(R_P),    intent(in) :: dx, dy, dz                    !< Cell widths.
   real(R_P),    intent(in) :: nx, ny, nz                    !< Profile normal components.
   real(R_P),    intent(in) :: x0, y0, z0                    !< Origin on profile axis.
   integer(I4P), intent(in) :: n_panels                      !< Number of Chebyshev panels.
   integer(I4P), intent(in) :: n_coeff                       !< Number of Chebyshev coefficients per panel.
   real(R_P),    intent(in) :: knots(1:n_panels + 1)         !< Panel boundaries.
   real(R_P),    intent(in) :: coeff(1:n_coeff, 1:n_panels)  !< Chebyshev coefficients.
   real(R_P)                :: avg                           !< 3-D cell average.
   real(R_P)                :: frow(1:4), row_avg(1:4), slab_avg(1:4), xq, yq, zq, xi
   integer(I4P)             :: qx, qy, qz
   !$acc routine seq
   !$omp declare target

   do qz = 1_I4P, 4_I4P
      zq = amos_gl4_point(xc=zc, dx=dz, q=qz)
      do qy = 1_I4P, 4_I4P
         yq = amos_gl4_point(xc=yc, dx=dy, q=qy)
         do qx = 1_I4P, 4_I4P
            xq       = amos_gl4_point(xc=xc, dx=dx, q=qx)
            xi       = nx * (xq - x0) + ny * (yq - y0) + nz * (zq - z0)
            frow(qx) = amos_clenshaw_eval_piecewise(x=xi, n_panels=n_panels, n_coeff=n_coeff, knots=knots, coeff=coeff)
         enddo
         row_avg(qy) = amos_gl4_reduce_1d(fval=frow)
      enddo
      slab_avg(qz) = amos_gl4_reduce_1d(fval=row_avg)
   enddo
   avg = amos_gl4_reduce_1d(fval=slab_avg)
   endfunction amos_clenshaw_cell_avg_3d_oriented
endmodule amos_clenshaw
