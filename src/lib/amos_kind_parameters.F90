!< AMOS, the working real kind of the kernels.
module amos_kind_parameters
!< AMOS, the working real kind of the kernels.
!<
!< Every kernel computes in PENF's R_P, chosen when AMOS (and PENF, compiled from its sources by the same build mode)
!< is built: -D_R_P_IS_R4P, -D_R_P_IS_R16P (with -DPENF_R16P, host verification), or nothing (R8P, PENF's default).
!< One precision per build, no generic interfaces: the kernels are compiled once, for that kind.
!<
!< A compile-time check ties the macro to PENF's R_P: a build that defines it for AMOS but not for PENF (or the
!< reverse) stops with a division by zero in a constant expression.
use penf, only : R_P, R4P, R8P, R16P
implicit none
private
public :: R_P

#if defined _R_P_IS_R4P
integer, parameter :: KIND_CHECK = 1/merge(1, 0, R_P == R4P)  !< Stops the build if PENF's R_P is not R4P.
#elif defined _R_P_IS_R16P
integer, parameter :: KIND_CHECK = 1/merge(1, 0, R_P == R16P) !< Stops the build if PENF's R_P is not R16P.
#else
integer, parameter :: KIND_CHECK = 1/merge(1, 0, R_P == R8P)  !< Stops the build if PENF's R_P is not R8P.
#endif
endmodule amos_kind_parameters
