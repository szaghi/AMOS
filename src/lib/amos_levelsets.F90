!< AMOS, algebraic 3-D sphere and triaxial ellipsoid level-set geometry kernels (plan #1, step 2.1).
module amos_levelsets
!< AMOS, algebraic 3-D sphere and triaxial ellipsoid level-set geometry kernels (plan #1, step 2.1).
!<
!< Smooth implicit level-set representation `phi(x) = ((x - cx)/a)^2 + ((y - cy)/b)^2 + ((z - cz)/c)^2 - 1` matching
!< FOSSIL/FLUME sharp immersed-boundary conventions:
!< * `phi < 0`: solid interior;
!< * `phi = 0`: immersed wall `Gamma`;
!< * `phi > 0`: exterior fluid domain;
!< * `normal = grad(phi) / |grad(phi)|`: outward unit normal pointing from the solid body into the fluid.
use amos_kind_parameters, only : R_P
use amos_parameters,      only : amos_params_t
implicit none
private

public :: amos_levelset_ellipsoid
public :: amos_levelset_sphere
public :: amos_levelset_from_params

contains
   pure subroutine amos_levelset_ellipsoid(x, y, z, cx, cy, cz, a, b, c, phi, grad_phi, normal, grad_norm)
   !< Evaluate algebraic ellipsoid `phi`, its gradient `grad_phi(1:3)`, outward unit normal `normal(1:3)`, and `|grad|`.
   real(R_P), intent(in)  :: x, y, z       !< Cartesian evaluation coordinates.
   real(R_P), intent(in)  :: cx, cy, cz    !< Ellipsoid center coordinates.
   real(R_P), intent(in)  :: a, b, c       !< Positive semi-axes along x, y, z.
   real(R_P), intent(out) :: phi           !< Level-set value (< 0 solid, 0 wall, > 0 fluid).
   real(R_P), intent(out) :: grad_phi(1:3) !< Spatial gradient d(phi)/dx_i.
   real(R_P), intent(out) :: normal(1:3)   !< Outward unit normal grad_phi / max(|grad_phi|, tiny).
   real(R_P), intent(out) :: grad_norm     !< Euclidean norm |grad_phi|.
   real(R_P)              :: tx, ty, tz, inv_gn
   !$acc routine seq
   !$omp declare target

   tx = (x - cx) / a
   ty = (y - cy) / b
   tz = (z - cz) / c

   phi         = tx * tx + ty * ty + tz * tz - 1.0_R_P
   grad_phi(1) = (2.0_R_P * tx) / a
   grad_phi(2) = (2.0_R_P * ty) / b
   grad_phi(3) = (2.0_R_P * tz) / c
   grad_norm   = sqrt(grad_phi(1) * grad_phi(1) + grad_phi(2) * grad_phi(2) + grad_phi(3) * grad_phi(3))

   if (grad_norm > 1.0e-30_R_P) then
      inv_gn    = 1.0_R_P / grad_norm
      normal(1) = grad_phi(1) * inv_gn
      normal(2) = grad_phi(2) * inv_gn
      normal(3) = grad_phi(3) * inv_gn
   else
      normal(1) = 1.0_R_P
      normal(2) = 0.0_R_P
      normal(3) = 0.0_R_P
   endif
   endsubroutine amos_levelset_ellipsoid

   pure subroutine amos_levelset_sphere(x, y, z, cx, cy, cz, radius, phi, grad_phi, normal, grad_norm)
   !< Evaluate algebraic sphere `(r / R)^2 - 1` and its outward unit normal.
   real(R_P), intent(in)  :: x, y, z       !< Cartesian evaluation coordinates.
   real(R_P), intent(in)  :: cx, cy, cz    !< Sphere center coordinates.
   real(R_P), intent(in)  :: radius        !< Positive sphere radius R.
   real(R_P), intent(out) :: phi           !< Level-set value.
   real(R_P), intent(out) :: grad_phi(1:3) !< Spatial gradient.
   real(R_P), intent(out) :: normal(1:3)   !< Outward unit normal.
   real(R_P), intent(out) :: grad_norm     !< Gradient magnitude.
   !$acc routine seq
   !$omp declare target

   call amos_levelset_ellipsoid(x=x, y=y, z=z, cx=cx, cy=cy, cz=cz, a=radius, b=radius, c=radius, &
                                phi=phi, grad_phi=grad_phi, normal=normal, grad_norm=grad_norm)
   endsubroutine amos_levelset_sphere

   pure subroutine amos_levelset_from_params(x, y, z, params, phi, grad_phi, normal, grad_norm)
   !< Evaluate ellipsoid/sphere level set parameterized by POD `params%cx, cy, cz, geom_a, geom_b, geom_c`.
   real(R_P),           intent(in)  :: x, y, z       !< Cartesian evaluation coordinates.
   type(amos_params_t), intent(in)  :: params        !< POD parameter struct.
   real(R_P),           intent(out) :: phi           !< Level-set value.
   real(R_P),           intent(out) :: grad_phi(1:3) !< Spatial gradient.
   real(R_P),           intent(out) :: normal(1:3)   !< Outward unit normal.
   real(R_P),           intent(out) :: grad_norm     !< Gradient magnitude.
   !$acc routine seq
   !$omp declare target

   call amos_levelset_ellipsoid(x=x, y=y, z=z, cx=params%cx, cy=params%cy, cz=params%cz, &
                                a=params%geom_a, b=params%geom_b, c=params%geom_c, &
                                phi=phi, grad_phi=grad_phi, normal=normal, grad_norm=grad_norm)
   endsubroutine amos_levelset_from_params
endmodule amos_levelsets
