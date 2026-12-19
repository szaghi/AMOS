---
title: Concepts
description: Core architectural invariants of AMOS — separated Fortran and Python truths, Gauss-4 cell averages, AMR topological zones, orthogonal companions, and Comparator-sealed gates.
---

# Concepts

AMOS solves a recurring failure mode in HPC verification and validation: references embedded ad hoc inside solver test
drivers drift from analytical equations, conflate cell-center point values with finite-volume averages, mix interior
discretization errors with AMR 2:1 seam or immersed-boundary skin errors, and permit acceptance thresholds to be relaxed
when a run misses its target. Five architectural rules prevent each failure mode.

## 1. Two Strictly Separated Halves in One Lockstep Repository

Solver hot loops and post-processing toolchains have incompatible constraints. Solver loops on CPU and GPU need zero
I/O, zero dynamic allocation, and zero external library dependencies; reference factories and gate harnesses need
computer algebra, arbitrary-precision special functions, HDF5 readers, and schema validators.

AMOS keeps both halves in one repository so every analytical ansatz and its gate tolerance move in the same commit,
while separating their directory trees completely:

| Half | Path | Dependencies | Role |
|---|---|---|---|
| **Fortran Truth** | `src/lib/*.F90` (`use amos`) | `PENF` kinds only | `pure`, `!$acc routine seq`, `!$omp declare target` kernels compiled directly into solver loops (`R4P`, `R8P`, host `R16P`) |
| **Python Truth** | `python/src/amos_vv/` (`amos` CLI) | `numpy`, `scipy`, `sympy`, `h5py`, `tomli-w` (optional `cupy`) | Code generators (`scripts/gen_amos.py --check`), `AdamRun` AMR reader, `--self-test` observables, FP64 spectral companions, `< 500 KB` vault auditor, and `Comparator` `V0–V3` runner |

FoBiS scans only `src/lib/` (and `src/tests/` in test modes), so `.py` files, `.venv/`, and HDF5 vault packs never enter
the Fortran dependency graph.

## 2. Pointwise (`FD`) vs 4-Point Gauss–Legendre Cell Averages (`FV`)

Evaluating an exact smooth field $q(\mathbf{x}, t)$ at a cell center $(\bar{x}_i, \bar{y}_j, \bar{z}_k)$ differs from
its cell average by $O(h^2)$:

$$
\frac{1}{\Delta x\,\Delta y\,\Delta z}\int_{C_{ijk}} q(\mathbf{x}, t)\,\mathrm{d}\mathbf{x}
= q(\bar{\mathbf{x}}_{ijk}, t) + \frac{\Delta x^2}{24}\partial_{xx} q + \frac{\Delta y^2}{24}\partial_{yy} q + \frac{\Delta z^2}{24}\partial_{zz} q + O(h^4).
$$

Initializing or scoring a 5th-order WENO finite-volume solver against cell-center point values caps its observed order
at $p_{\text{obs}} = 2$. Every AMOS field and manufactured source therefore exposes **both**:

- `*_primitive` / `*_state` / `*_source`: pointwise evaluation at $(x, y, z, t)$ for finite-difference (`FD`) and
  point-collocation schemes;
- `*_cell_avg`: 4-point tensor-product Gauss–Legendre quadrature ($4^3 = 64$ nodes per 3-D cell), integrating
  polynomials up to degree 7 in each coordinate to machine round-off ($O(h^8)$ accuracy) on CPU and GPU alike.

1-D boundary-layer, shock, and tearing-mode ODE/BVP solutions (`amos_ode_bl`, `amos_ode_mhd`) are solved in Python at
high precision and projected onto compile-time `real(R_P), parameter` piecewise Chebyshev Clenshaw tables, giving
$\le 5\times 10^{-14}$ evaluation inside device kernels with zero runtime table loading.

## 3. Disjoint 3-D Topological AMR Zones

Global error norms over an adaptive immersed-boundary mesh hide where a solver succeeds and where it degrades. A
first-order bug in 2:1 ghost prolongation or cut-cell wall closure dominates global $L_\infty$ and drags global $L_2$
toward $p_{\text{obs}} \approx 1.5$ even when the interior WENO/central stencil converges at 5th order.

`AdamRun` classifies every fluid cell of a multi-rank octree/forest checkpoint into four disjoint topological masks
(plus `solid` for masked interior cells) by stencil reach $s$:

```mermaid
flowchart LR
  CELL["Every checkpoint cell (b, i, j, k)"] --> SOLID{"phi < 0 (solid interior)?"}
  SOLID -->|yes| M0["solid (excluded from fluid norms)"]
  SOLID -->|no| IB{"Within stencil s of phi = 0?"}
  IB -->|yes| M1["1. ib_skin"]
  IB -->|no| BC{"Within s of physical domain boundary?"}
  BC -->|yes| M2["2. bc_skin"]
  BC -->|no| SEAM{"Within s of 2:1 AMR level jump?"}
  SEAM -->|yes| M3["3. amr_2to1_skin"]
  SEAM -->|no| M4["4. bulk (uniform interior)"]
```

Every observable operator in `amos_vv.observables` carries a mandatory analytical `--self-test` on a synthetic 64-block
2-level AMR octree asserting its design order and proving `1`-file vs `4`-file MPI rank-partition invariance to
$\le 10^{-14}$ via Neumaier-compensated summation and positive-norm denominators.

## 4. Orthogonal Companions and the `< 500 KB` Audited Vault

Where closed-form analytical solutions stop (3-D compressible MHD turbulence, nonlinear Landau trapping, thermal Weibel
saturation), AMOS generates references with **numerically orthogonal** strict-FP64 micro-solvers (`amos_vv.spectral`):

- `mhd3d`: `2/3`-dealiased 3-D Fourier pseudo-spectral compressible visco-resistive-conductive MHD with exact
  $\mathbf{k}\cdot\hat{\mathbf{B}} = 0$ projection;
- `vlasov1d3v`: `2/3`-dealiased 1D3V asymmetrically weighted Fourier–Hermite continuum Eulerian Vlasov–Maxwell solver
  conserving total charge to $10^{-15}$ and total energy to $10^{-11}$.

Raw 3-D checkpoints never enter git. Only reduced FP64 observable curves and paired `(coarse, fine)` resolution
uncertainties $u_{\text{ref}}$ are stored in `< 500 KB` HDF5 + `manifest.toml` vault packs (`python/vault/`), each gated
by declarative physics checks (Rankine–Hugoniot jumps, ideal-gas EOS, energy-budget closure, scattering unitarity) via
`amos audit-vault`.

## 5. `Comparator`-Sealed `V0–V3` Gates

Following the `Comparator` verification discipline, `amos verify` separates gate specifications (`python/gates/*.toml`)
from solver outputs and enforces four verification tiers:

| Tier | Truth Source | Required Gate Checks |
|---|---|---|
| `V0` | Discrete conservation & invariants | Machine-floor conservation (`div(B)`, charge, mass/energy drift, symmetry, rank invariance) |
| `V1` | Exact / MMS / quiet-cold analytical truth | Observed order $p_{\text{obs}} \ge p_{\min}$ per topological zone across $\ge 3$ grids |
| `V2` | Orthogonal spectral / continuum companion | Distance to converged companion curve within companion uncertainty $u_{\text{ref}}$ + discretization budget |
| `V3` | Audited external DNS / experiment | Agreement within $u_{\text{ref}} + \Delta_{\text{model}}$ (`delta_model` mandatory in TOML; missing value aborts) |

Running `amos verify --require-sealed` verifies `git status --porcelain` is empty inside `AMOS`, requires
`passed == expected_assertions` and `skipped == 0`, refuses `--local-spec`, and emits a `T2` provenance certificate
recording the AMOS git commit SHA and SHA-256 digests of the gate spec and vault packs.
