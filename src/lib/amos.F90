!< AMOS, Analytical, Manufactured and Orthogonal Solutions: the library's entry point.
module amos
!< AMOS, Analytical, Manufactured and Orthogonal Solutions: the library's entry point.
!<
!< Seed of the repository: it re-exports the working kinds, so a client needs `use amos` only. The analytical fields,
!< symbolic manufactured sources, level-set surfaces and Clenshaw-projected ODE/BVP truths for ADAM (FLUME and PRISM)
!< are added behind this module, each as a `pure`, device-callable kernel.
use penf, only : I4P, I8P, R4P, R8P
use amos_kind_parameters, only : R_P
implicit none
private
public :: I4P, I8P, R4P, R8P, R_P
endmodule amos
