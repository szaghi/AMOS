---
title: Quick Start
description: Minimal end-to-end recipes for calling AMOS Fortran kernels on CPU/GPU and certifying runs with amos verify.
---

# Quick Start

## 1. Consume Fortran Truth in a Solver (`use amos`)

Add `AMOS` to your solver's `fobos` (or `fpm.toml`):

```ini
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master
AMOS     = https://github.com/szaghi/AMOS :: branch=main
```

Evaluate a 3-D periodic compressible Navier-Stokes manufactured initial condition and stage-time residual source inside an OpenACC loop:

```fortran
use amos, only : I4P, R_P, AMOS_NV_NS, AMOS_VISC_SUTHERLAND, &
                 amos_params_t, amos_default_params, &
                 amos_mms_ns_periodic_cell_avg

type(amos_params_t) :: params
real(R_P)           :: q_cell(AMOS_NV_NS, ni, nj, nk), s_cell(AMOS_NV_NS, ni, nj, nk)
real(R_P)           :: q_loc(AMOS_NV_NS), s_loc(AMOS_NV_NS), xc, yc, zc
integer(I4P)        :: i, j, k

params          = amos_default_params()
params%visc_law = AMOS_VISC_SUTHERLAND

!$acc parallel loop gang vector collapse(3) copyin(params, dx, dy, dz, t_stage) &
!$acc& copyout(q_cell, s_cell) private(xc, yc, zc, q_loc, s_loc)
do k = 1, nk
   do j = 1, nj
      do i = 1, ni
         xc = (real(i, R_P) - 0.5_R_P) * dx
         yc = (real(j, R_P) - 0.5_R_P) * dy
         zc = (real(k, R_P) - 0.5_R_P) * dz
         call amos_mms_ns_periodic_cell_avg(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, &
                                            t=t_stage, params=params, q_avg=q_loc, s_avg=s_loc)
         q_cell(:, i, j, k) = q_loc
         s_cell(:, i, j, k) = s_loc
      enddo
   enddo
enddo
!$acc end parallel loop
```

## 2. Run Self-Tests, Vault Audits, and `Comparator` Gates (`amos`)

```bash
# Verify 0 byte drift between SymPy/exact generators and src/lib/*.F90 (7 generated targets)
python/.venv/bin/python scripts/gen_amos.py --check

# Run all 5 analytical 2-level AMR observable self-tests (norms, ib_wake, turbulence_mhd, em_spectral, pic_kinetics)
python/.venv/bin/amos self-test --all

# Audit all committed < 500 KB HDF5 + TOML external & orthogonal reference vault packs
python/.venv/bin/amos audit-vault --all

# Evaluate sealed FLUME or PRISM V1-V3 gates across ADAM run directories
python/.venv/bin/amos verify \
  --spec flume/mms_ns_periodic_v1 \
  --runs run_coarse run_medium run_fine \
  --require-sealed \
  --cert-json v1_cert.json \
  --cert-md v1_cert.md

python/.venv/bin/amos verify \
  --spec prism/pic_thermal_vlasov_convergence \
  --runs prism_weibel_np1024 \
  --require-sealed \
  --cert-json prism_v2_cert.json
```
