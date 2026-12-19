---
title: "7. On the GPU & Across Precisions (OpenACC & R4P/R8P/R16P)"
description: Offload AMOS Fortran Truth kernels inside OpenACC / OpenMP-target device loops without thread races and compile identical code across 32-bit, 64-bit, and 128-bit real kinds.
---

# 7. On the GPU & Across Precisions (`R4P` / `R8P` / `R16P`)

Every procedure in `src/lib/` carries `pure`, `!$acc routine seq`, and `!$omp declare target`, and every floating-point literal and intrinsic resolves through the working kind `R_P` (`amos_kind_parameters`). That contract lets the exact same solver kernel run on CPU or GPU and recompile across single (`R4P`), double (`R8P`), and host quadruple (`R16P`) precision without touching a line of source.

## Race-Free OpenACC Device Loops

Calling `!$acc routine seq` procedures inside a collapsed 3-D gang/vector loop requires two rules to prevent silent shared-temporary thread races on GPU compilers:

1. Pass `type(amos_params_t)` scalars by `copyin(...)`;
2. Declare all per-cell output buffers (`q_loc(AMOS_NV_NS)`, `s_loc(AMOS_NV_NS)`, `q_em(AMOS_NV_MAXWELL)`) as **fixed-size procedure-local arrays** listed in `private(...)`, then copy them into your global 4-D field array (`q_dev(:, i, j, k) = q_loc`) rather than passing strided sections of a shared device array directly as `intent(out)` arguments:

<<< @/examples/snippets/t07_gpu_precision-openacc_loop.F90{fortran}

On a host-only `gfortran` build (`scripts/docs_examples.sh`), OpenACC directives are comments and both loops execute on the CPU:

<<< @/examples/output/t07_gpu_precision.txt{text}

## Bitwise Host–Device Parity (`nofma`) and `R4P` / `R16P` Recompilation

Recompiling the same `t07_gpu_precision.F90` file under single precision (`-D_R_P_IS_R4P`), NVIDIA OpenACC with device link-time optimization and FMA disabled (`nvfortran -acc -gpu=cc89,lto,nofma -fast -Mnofma -DAMOS_NOFMA`), and quadruple precision (`-DPENF_R16P -D_R_P_IS_R16P`) produces:

<<< @/examples/device/t07_gpu_precision.txt{text}

With `nofma` active (`--varset "cc89 nofma"`), algebraic Clenshaw kernels (`amos_clenshaw_eval_piecewise`, `amos_ode_bl_similarity`) match bit for bit (`0.0`) between CPU and GPU, while transcendental `sin`/`cos`/`exp` kernels (`amos_mms_ns_periodic_cell_avg`, `amos_em_pec_cavity_coil_state`, `amos_pic_whistler_state`) agree to $1$–$3$ ULP between x86 `libm` and CUDA device math (well inside $20\,\varepsilon_{\texttt{R\_P}}$ and AMOS's $10^{-14}$ GPU standing gate). With default fused multiply-add (`cc89,lto` without `nofma`), host and GPU agree to $1$–$8$ ULP ($\le 2 \times 10^{-15}$ in `R8P`).

<img class="light-only" src="/tutorial/t07-precision-ladder-light.png" alt="Kind-polymorphic residual scaling across R4P, R8P, and R16P and host CPU vs RTX 4070 OpenACC LTO parity">
<img class="dark-only" src="/tutorial/t07-precision-ladder-dark.png" alt="Kind-polymorphic residual scaling across R4P, R8P, and R16P and host CPU vs RTX 4070 OpenACC LTO parity">

::: tip Key Takeaway
Hoist per-cell AMOS outputs into fixed-size `private` locals inside `!$acc parallel loop` regions, test GPU parity with `--varset "cc89 nofma"` when hunting subtle host–device divergences, and use `tests-gnu-r16` (`R16P`) whenever you need to distinguish discretization truncation error from `R8P` round-off.
:::

<details><summary>The complete program (<code>docs/examples/src/t07_gpu_precision.F90</code>)</summary>

<<< @/examples/snippets/t07_gpu_precision.F90{fortran}

</details>

Next: [8. Reading ADAM Runs, Topological Zones & Observable Self-Tests](/tutorial/08-adamrun-zones-observables).
