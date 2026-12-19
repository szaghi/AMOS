---
title: About AMOS
description: Architectural overview of AMOS (Analytical, Manufactured and Orthogonal Solutions) for HPC V&V.
---

# About AMOS

**AMOS** (**A**nalytical, **M**anufactured and **O**rthogonal **S**olutions) is the verification and validation (`V&V`) truth factory, physics-audited reference vault, and `Comparator`-sealed gate harness for [ADAM](https://github.com/szaghi/adam) (`FLUME` and `PRISM`), named after the plumb line of Amos 7:7-8. Sibling of `SETH`, `SELAH`, `GIDEON`, `RUTH`, `ELISHA`, `BARUCH`, and `HDFor`.

## Two Halves, One Lockstep Repository

AMOS separates runtime solver kernels from symbolic and orthogonal reference tooling inside a single versioned repository (Decision `D1` of [`szaghi/AMOS#1`](https://github.com/szaghi/AMOS/issues/1)):

```mermaid
flowchart LR
  subgraph PY["Python Truth (python/, amos_vv)"]
    GEN["SymPy CSE & Clenshaw Generators (scripts/gen_amos.py)"]
    VAULT["Audited < 500 KB HDF5 + TOML Vault (amos audit-vault)"]
    READ["AdamRun Octree/Forest Reader & Zone Norms (--self-test)"]
    COMP["Comparator V0-V3 Gate Runner (amos verify -> T1/T2)"]
  end
  subgraph F90["Fortran Truth (src/lib/, use amos)"]
    PAR["POD amos_params_t & 38-digit _R_P Constants"]
    CLEN["Pure Device Clenshaw & 4-pt Gauss-Legendre Cell Averages"]
    MMS["Generated Device MMS & Analytical Kernels"]
  end
  GEN -->|"--check (0 byte drift)"| F90
  F90 -->|"fobis fetch"| SOLVER["ADAM Solvers (FLUME / PRISM CPU & OpenACC GPU)"]
  SOLVER -->|"*-proc*.h5, *.ini, *_history.dat"| READ
  READ --> COMP
  VAULT --> COMP
```

1. **Fortran Truth (`src/lib/`)**: pure, zero-dependency (only [PENF](https://github.com/szaghi/PENF) kinds), device-callable (`!$acc routine seq`, `!$omp declare target`) routines compiled directly into solver loops via `fobis fetch` or `fpm`, with zero runtime file I/O or mutable device state (`12` modules across `R4P`, `R8P`, and host `R16P`):
   - [Clenshaw & Gauss-4 Kernels](/reference/clenshaw): multi-panel piecewise Chebyshev Clenshaw value/derivative evaluators (`amos_ode_bl`, `amos_ode_mhd`) and 4-point tensor-product Gauss-Legendre 1-D/2-D/3-D cell-average wrappers (`O(h^8)`, bitwise CPU-GPU identical under `nofma`).
   - [SymPy-to-Fortran Codegen](/reference/codegen) & Exact Analytical EM/PIC Kernels: CSE-factored `_R_P` manufactured states and sources (`amos_mms_ns_periodic`, `amos_mms_ns_ib`, `amos_mms_mhd`) plus exact elliptic-integral/PEC-cavity coils, 3-D PEC Mie scattering (`amos_em_exact`), and noiseless quiet-start nonlinear Whistler, two-stream, and Weibel PIC oracles (`amos_pic_cold`).
2. **Python Truth (`python/`, `amos_vv`)**: kept outside `src/` so FoBiS never scans `.py` or `.h5` artifacts:
   - [`AdamRun` & Self-Tested AMR Observables](/reference/observables-norms): single canonical multi-rank octree/forest HDF5 reader, automatic 3-D cell classification (`ib_skin`, `bc_skin`, `amr_2to1_skin`, `bulk`), and five self-tested observable operators (`norms`, `ib_wake`, `turbulence_mhd`, `em_spectral`, `pic_kinetics`).
   - Orthogonal Companions & Audited Reference Vault: strict-FP64 `2/3`-dealiased 3-D pseudo-spectral visco-resistive MHD (`mhd3d`) and 1D3V asymmetrically weighted Fourier-Hermite Vlasov-Maxwell (`vlasov1d3v`) micro-solvers plus six `< 500 KB` physics-audited external/orthogonal HDF5 + TOML packs (`nagata_sphere`, `chapelier_tgv`, `mhd_tgv_resolved`, `mhd_ot3d_resolved`, `vlasov_landau_weibel`, and `ns_periodic_mms_seed`).
   - [`Comparator`-Sealed Gates](/guide/comparator-gates) & [TOML Schema](/reference/gate-schema): `V0`-`V3` acceptance engine (`13` frozen `FLUME` and `PRISM` gate specs) enforcing clean git working trees under `--require-sealed`, `0 skipped` assertions, mandatory `scope_exclusions`, explicit `delta_model` on `V3`, and `T1`/`T2` certificates.

## Where to Go Next

| Section | Best For |
|---|---|
| [Quick Start](/guide/quickstart) & [Concepts](/guide/concepts) | Five-minute setup, mental model of `V0-V3` vs `T0-T3`, and zero-drift snippets |
| [10-Chapter Tutorial](/tutorial/) | Progressive hands-on path from Chapter 1 (`Clenshaw & Gauss-4`) through Chapter 10 (`Comparator T2 Certificates`) |
| [9-Recipe Cookbook](/cookbook/) | Focused solver recipes (`FD` vs `FV` RK stages, `SO(3)` tilted frames, GPU device loops, AMR seam diagnosis, refusals, extending AMOS) |
| [Verification Catalog](/verification/) | Physics derivations, benchmark figures, and sealed TOML contracts for all 11 verified problem families |
| [Reference](/reference/) & [Fortran API](/api/) | Complete module/TOML index and auto-generated `formal` Fortran 2018 procedure documentation |
