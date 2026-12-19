use amos, only : I4P, R_P, AMOS_PI, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, &
                 amos_clenshaw_eval_piecewise, amos_clenshaw_eval_d1_piecewise, &
                 amos_gl4_point, amos_gl4_reduce_3d
implicit none

type(amos_params_t) :: params
params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND
params%mach_inf = 2.0_R_P
