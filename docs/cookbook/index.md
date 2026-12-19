---
title: Cookbook
description: Task-oriented recipes for solver integration, 3-D SO(3) rotations, OpenACC device loops, AMR zone order-collapse diagnosis, GateSealError troubleshooting, and extending AMOS.
---

# Cookbook

Short, self-contained recipes answering concrete solver-integration, diagnostic, and extension questions across both halves of AMOS. Every executable recipe compiles against `lib/gnu/static/libamos.a` (`scripts/docs_examples.sh`) or runs against `amos_vv` (`python/scripts/make_py_examples.py`) under CI drift gates.

## Solver Integration (Fortran Truth & GPU)

| Recipe | Problem Solved |
|---|---|
| [Choose the Right Tier & Oracle](/cookbook/choose-tier-and-oracle) | Map any `FLUME` or `PRISM` physics regime to its exact `V1`/`V2`/`V3` Fortran module, Python observable, vault pack, and gate TOML |
| [`FD` Pointwise vs `FV` Gauss-4 Cell Averages & RK Stages](/cookbook/fd-vs-fv-cell-averages) | Eliminate $O(h^2)$ midpoint initialization bias and $O(\Delta t)$ frozen-stage order collapse in multi-stage `SSP-RK(3,3)` finite-volume loops |
| [`SO(3)` Rotations & Tilted 3-D Reference Frames](/cookbook/rotation-and-tilted-frames) | Tilt 1-D/axisymmetric Blasius, Becker MHD, circular coil, and cold Whistler solutions across all 3 Cartesian axes (`|R^T R - I| < 1e-15`) |
| [Race-Free GPU Device Loops & Positive-Norm Reductions](/cookbook/device-loops-and-precision) | Offload `!$acc routine seq` calls without shared-temporary races, zero-mean denominator blowups, or consumer-GPU mixed-precision slowdowns |

## Diagnostics & Troubleshooting

| Recipe | Problem Solved |
|---|---|
| [Diagnosing AMR Seam & Immersed-Boundary Order Collapse](/cookbook/amr-seams-and-zone-diagnosis) | Read zone-split `(bulk, amr_2to1_skin, ib_skin, bc_skin)` observed-order tables to pinpoint prolongation vs cut-cell ghost bugs |
| [When AMOS Refuses: Seal & Audit Troubleshooting](/cookbook/when-amos-refuses) | Understand every `GateSealError` (`exit 2`) and `VaultAuditError` (`exit 1`) refusal message and fix the root cause without weakening gates |

## Extending AMOS (Codegen, Vault Packs & Observables)

| Recipe | Problem Solved |
|---|---|
| [Add a SymPy / Clenshaw Fortran Truth Kernel](/cookbook/add-codegen-kernel) | Emit `_R_P` CSE device-callable Fortran from SymPy, pass `audit_fortran_source`, and verify `<= 1e-15` parity against 50-digit `mpmath` |
| [Ingest & Certify a `< 500 KB` Vault Pack](/cookbook/ingest-vault-pack) | Package reduced strict-FP64 (`track_times=False`) observables + SHA-256 + physics checks into `python/vault/` and pass `amos audit-vault` |
| [Write a Custom Rank-Invariant AMR Observable](/cookbook/write-custom-observable) | Build a Neumaier-compensated, positive-norm extractor over `AdamSnapshot` + `SnapshotZoneMasks` with a mandatory 2-level AMR `--self-test` |

Looking for the sequential 10-chapter walkthrough instead? Start at the [Tutorial](/tutorial/).
