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
