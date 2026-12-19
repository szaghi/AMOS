---
title: "Race-Free GPU Device Loops & Positive-Norm Reductions"
description: Avoid shared-temporary thread races, zero-mean denominator explosions, and consumer-GPU mixed-precision traps when calling AMOS kernels on OpenACC / OpenMP devices.
---

# Race-Free GPU Device Loops & Positive-Norm Reductions

Every procedure in AMOS's Fortran library carries `pure`, `!$acc routine seq`, and `!$omp declare target` with zero module mutable state, so calling AMOS on an NVIDIA or AMD GPU requires no separate device wrapper. However, four GPU and diagnostic rules from `ADAM` production experience must be respected in the **caller's** kernel loop.

## Rule 1: Never Pass Strided Shared-Array Sections as `intent(out)` Dummies

Inside a collapsed `!$acc parallel loop gang vector collapse(3)`, writing:

```fortran
! WRONG: compiler materializes a non-privatized temporary descriptor -> threads race!
call amos_mms_ns_periodic_cell_avg(xc, yc, zc, dx, dy, dz, t_now, params, &
                                   u_solver(1:5, i, j, k), s_rhs(1:5, i, j, k))
```

can cause GPU compilers to materialize a shared temporary buffer across threads when array bounds are non-unit-strided or ghost-offset. Always declare fixed-size procedure-local buffers `q_loc(AMOS_NV_NS)` and `s_loc(AMOS_NV_NS)`, list them in `private(...)`, and assign scalar components into your global field array.

## Rule 2: Normalize Zero-Mean Fields by a Positive Norm

Manufactured momentum components ($\rho u$, $\rho v$, $\rho w$) and transverse wave fields ($B_x$, $E_y$) have zero spatial mean by symmetry. Dividing error by the signed sum $\sum Q_{\text{ref}}$ divides by $O(\varepsilon_{\text{mach}})$ round-off and fabricates $10^{300}$ "divergences" on step 1. Always reduce $\sum \|Q - Q_{\text{ref}}\|^2 \Delta V$ and divide by $\max(\sum \|Q_{\text{ref}}\|^2 \Delta V, \text{tiny})$:

<<< @/examples/snippets/c03_device_loop_safe-safe_device_region.F90{fortran}

Host `gfortran 16.2.0` output:

<<< @/examples/output/c03_device_loop_safe.txt{text}

RTX 4070 (`nvfortran 26.9`, both `--varset "cc89 nofma"` and default FMA `--varset "cc89"`):

<<< @/examples/device/c03_device_loop_safe.txt{text}

## Rule 3: Reduction Targets & Module Allocatables

Never target a module-level `allocatable` carrying `!$acc declare create` directly in an OpenACC `reduction(+:...)` clause (triggers `CUDA_ERROR_LAUNCH_FAILED` on `nvfortran` reduction epilogues). Reduce into procedure-local scalars (`err_sq_sum`, `ref_sq_sum`) as shown above, then store or broadcast on the host after the parallel region exits.

## Rule 4: The Consumer-GPU FP64 Mixed-Precision Trap

On consumer GPUs (NVIDIA Ada/Ampere/Blackwell RTX with 1:64 `FP64:FP32` throughput), mixing `R4P` (`FP32`) field storage with `R8P` (`FP64`) AMOS or stencil arithmetic inside the same inner kernel engages the slow `FP64` ALU datapath while paying conversion overhead on top (`~0.99x` of pure `FP64` speed with `FP32` accuracy!). Choose one homogeneous working precision per build:

- **Verification & order studies (`V1`/`V2`):** build both your solver and AMOS in pure `R8P` (`static-gnu` / `static-nvf`, or `tests-gnu-r16` on host CPU when probing below $10^{-15}$);
- **High-throughput single-precision production runs:** build AMOS in pure `R4P` (`static-gnu-r4` / `static-nvf-r4`, `-D_R_P_IS_R4P`) and use Neumaier-compensated RK accumulation on the solver state.

## Rule 5: Always Initialize `amos_params_t` via `amos_default_params()`

`type(amos_params_t)` intentionally omits Fortran default component initializers (`real(R_P) :: gamma = 1.4_R_P`, etc.): in `nvfortran 26.9` with `-acc -gpu=...,lto`, declaring local variables of a default-initialized derived type inside two distinct `!$acc routine seq` procedures of the same translation unit emits duplicate LLVM static-initializer globals (`@_st_<hash>__amos_parameters_12`) and aborts `nvnvvmd`. Always initialize via `params = amos_default_params()`, which is `pure`, `!$acc routine seq`, and `!$omp declare target` so it works identically on the host (passed via `copyin(params)`) and inside device subroutines.

<details><summary>The complete program (<code>docs/examples/src/c03_device_loop_safe.F90</code>)</summary>

<<< @/examples/snippets/c03_device_loop_safe.F90{fortran}

</details>
