params%wall_bc = AMOS_WALL_ISOTHERMAL
call amos_levelset_from_params(x=x, y=y, z=z, params=params, &
                               phi=phi, grad_phi=gphi, normal=nvec, grad_norm=gnorm)
call amos_mms_ns_ib_primitive(x=x, y=y, z=z, t=t0, params=params, &
                              rho=rho, u=u, v=v, w=w, p=p, temp=temp)
call amos_mms_ns_ib_surface_traction(x=x, y=y, z=z, t=t0, params=params, &
                                     p_surf=p_s, tau_n=tau_n, dtemp_dn=dtn)
