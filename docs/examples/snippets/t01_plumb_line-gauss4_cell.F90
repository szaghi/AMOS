do k = 1_I4P, n
   zc = (real(k, R_P) - 0.5_R_P) * h
   do j = 1_I4P, n
      yc = (real(j, R_P) - 0.5_R_P) * h
      do i = 1_I4P, n
         xc        = (real(i, R_P) - 0.5_R_P) * h
         avg_exact = (fac_x * exp(xc)) * (fac_yz * cos(7.0_R_P * yc)) * (fac_yz * cos(7.0_R_P * zc))
         do qz = 1_I4P, 4_I4P
            zq = amos_gl4_point(xc=zc, dx=h, q=qz)
            do qy = 1_I4P, 4_I4P
               yq = amos_gl4_point(xc=yc, dx=h, q=qy)
               do qx = 1_I4P, 4_I4P
                  xq                = amos_gl4_point(xc=xc, dx=h, q=qx)
                  f_pts(qx, qy, qz) = exp(xq) * cos(7.0_R_P * yq) * cos(7.0_R_P * zq)
               enddo
            enddo
         enddo
         avg_gl4 = amos_gl4_reduce_3d(fval=f_pts)
         sum_mid = sum_mid + dv * (exp(xc) * cos(7.0_R_P * yc) * cos(7.0_R_P * zc) - avg_exact)**2
         sum_gl4 = sum_gl4 + dv * (avg_gl4 - avg_exact)**2
      enddo
   enddo
enddo
