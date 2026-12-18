!< AMOS test: the working kinds reach a client through `use amos` (the PENF dependency is wired).
program amos_test_kinds
!< AMOS test: the working kinds reach a client through `use amos` (the PENF dependency is wired).
use amos, only : I4P, I8P, R4P, R8P, R_P
implicit none

if (storage_size(1_I4P) /= 32)   error stop 'I4P is not a 32-bit integer'
if (storage_size(1_I8P) /= 64)   error stop 'I8P is not a 64-bit integer'
if (storage_size(1.0_R4P) /= 32) error stop 'R4P is not a 32-bit real'
if (storage_size(1.0_R8P) /= 64) error stop 'R8P is not a 64-bit real'
#if defined _R_P_IS_R4P
if (R_P /= R4P) error stop 'R_P is not R4P in a single-precision build'
#elif defined _R_P_IS_R16P
if (storage_size(1.0_R_P) < 80) error stop 'R_P is not extended/quadruple precision in an R16P build'
#else
if (R_P /= R8P) error stop 'R_P is not R8P in a double-precision build'
#endif
print '(A)', 'amos_test_kinds: ok'
endprogram amos_test_kinds
