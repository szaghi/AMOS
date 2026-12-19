params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND
params%mode_id  = AMOS_MHD_MMS_HYDRO
call amos_mms_ns_periodic_state(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, q=q_ns)
call amos_mms_ns_periodic_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_ns)
call amos_mms_mhd_state(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, q=q_mhd)
call amos_mms_mhd_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_mhd)
ns_diff = max(maxval(abs(q_mhd(1:AMOS_NV_NS) - q_ns)), &
              maxval(abs(s_mhd(1:AMOS_NV_NS) - s_ns)), &
              maxval(abs(q_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))), &
              maxval(abs(s_mhd(AMOS_IQ_BX:AMOS_IQ_PSI))))

params%mode_id = AMOS_MHD_MMS_SOLENOIDAL
call amos_mms_mhd_magnetic(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, &
                           bx=bx, by=by, bz=bz, psi=psi, div_b=div_b)

params%mode_id = AMOS_MHD_MMS_SELF_GRAVITY
call amos_mms_mhd_source(x=0.31_R_P, y=0.47_R_P, z=0.69_R_P, t=0.22_R_P, params=params, s=s_mhd)
