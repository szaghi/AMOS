"""V0-V3 Comparator gate execution engine over multi-grid `AdamRun` ladders and vault packs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np

from amos_vv.adam_io.octree import AdamRun, AdamSnapshot
from amos_vv.adam_io.zones import SnapshotZoneMasks, classify_snapshot_zones
from amos_vv.exceptions import GateSealError
from amos_vv.harness.certificates import GateCertificate, build_certificate
from amos_vv.harness.schema import AssertionSpec, GateSpec
from amos_vv.harness.seal import verify_comparator_seal
from amos_vv.observables.norms import _analytic_field, compute_zone_convergence, compute_zone_norms

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@dataclass(frozen=True)
class AssertionOutcome:
    """Evaluated numerical result of one frozen `AssertionSpec`."""

    name: str
    kind: str
    passed: bool
    measured: float
    threshold_desc: str
    detail: str


def _resolve_exact_oracle(
    oracle_spec: str,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | str:
    """Map an `exact_oracle` token to a built-in analytical callable or a block dataset name."""
    if oracle_spec == "analytic_self_test":
        return _analytic_field
    if oracle_spec == "mms_ns_periodic_rho":

        def _ns_rho(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            xi = 2.0 * np.pi * xx
            eta = 2.0 * np.pi * yy
            zeta = 2.0 * np.pi * zz
            return 1.0 + 0.1 * (0.5 * np.sin(xi) + (1.0 / 3.0) * np.cos(eta) + 0.25 * np.sin(xi + eta + zeta))

        return _ns_rho
    if oracle_spec == "mms_ns_ib_u_t0":

        def _ib_u(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            tx = xx / 0.5
            ty = yy / 0.5
            tz = zz / 0.5
            r2 = tx * tx + ty * ty + tz * tz
            phi = r2 - 1.0
            env = 1.0 / (1.0 + 0.5 * r2)
            return phi * (env * env) * (1.0 + 0.25 * ty - 0.2 * tz)

        return _ib_u
    if oracle_spec == "mms_mhd_bx_t0":

        def _mhd_bx(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            xi = 2.0 * np.pi * xx
            ey = 2.0 * np.pi * yy
            ze = 2.0 * np.pi * zz
            daz_dy = 0.1 * (-(1.0 / 3.0) * np.sin(xi) * np.sin(ey) - 0.3 * np.sin(ey + ze))
            day_dz = 0.1 * (-(3.0 / 7.0) * np.sin(ze) * np.sin(xi))
            return daz_dy - day_dz

        return _mhd_bx
    if oracle_spec == "becker_mhd_suth_bt":
        from amos_vv.exact.becker_mhd import BECKER_MHD_CATALOG, solve_becker_mhd_shock
        from amos_vv.exact.compressible_bl import eval_piecewise_clenshaw_python

        def _becker_bt(xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray) -> np.ndarray:
            sol = solve_becker_mhd_shock(BECKER_MHD_CATALOG[1])
            flat = eval_piecewise_clenshaw_python(xx.ravel(), sol.knots, sol.coeff_bt)
            return flat.reshape(xx.shape)

        return _becker_bt
    if oracle_spec == "pec_cavity_coil_bz":
        from amos_vv.exact.em_coils_mie import EmExactParams, pec_cavity_coil_abj_python

        def _pec_bz(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            p = EmExactParams(geom_a=0.15, geom_b=0.12, geom_c=0.15)
            out = np.empty_like(xx, dtype=np.float64)
            for idx in np.ndindex(xx.shape):
                _, b_vec, _ = pec_cavity_coil_abj_python(float(xx[idx]), float(yy[idx]), float(zz[idx]), p)
                out[idx] = b_vec[2]
            return out

        return _pec_bz
    if oracle_spec == "mie_pec_sphere_dx_t0":
        from amos_vv.exact.em_coils_mie import EmExactParams, mie_pec_state_python

        def _mie_dx(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            p = EmExactParams(geom_a=0.35, omega_pe=4.0, c_light=1.0, eps0=1.0, amp=1.0)
            out = np.empty_like(xx, dtype=np.float64)
            for idx in np.ndindex(xx.shape):
                out[idx] = mie_pec_state_python(float(xx[idx]), float(yy[idx]), float(zz[idx]), 0.0, p)[0]
            return out

        return _mie_dx
    if oracle_spec == "fresnel_slab_t0_dx":

        def _fresnel_dx(xx: np.ndarray, _yy: np.ndarray, _zz: np.ndarray) -> np.ndarray:
            # Grounded PEC slab [0, 1] zero-mean electric displacement for rho(x) = sin(2 pi x):
            return -np.cos(2.0 * np.pi * xx) / (2.0 * np.pi)

        return _fresnel_dx
    if oracle_spec == "pic_whistler_bx_t0":
        from amos_vv.exact.cold_plasma_beams import PicColdParams, whistler_state_python

        def _whistler_bx(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            p = PicColdParams(amp=0.25, omega_pe=1.5, omega_ce=2.0, lx=1.0)
            out = np.empty_like(xx, dtype=np.float64)
            for idx in np.ndindex(xx.shape):
                q_st, _, _ = whistler_state_python(float(xx[idx]), float(yy[idx]), float(zz[idx]), 0.0, p)
                out[idx] = q_st[3]
            return out

        return _whistler_bx
    return oracle_spec


def _root_spacing(snap: AdamSnapshot) -> float:
    """Return coarsest root spacing `h_0` of an `AdamSnapshot` (scaling `dxyz[0] * 2^level`)."""
    return max(float(b.dxyz[0]) * float(2**b.level) for b in snap.blocks)


def _eval_zone_order(
    aspec: AssertionSpec,
    snapshots: list[AdamSnapshot],
    masks_list: list[SnapshotZoneMasks],
) -> AssertionOutcome:
    """Evaluate a `V1` zone-split observed convergence order assertion across `>= 2` grid levels."""
    if len(snapshots) < 2:
        raise GateSealError(
            f"Assertion {aspec.name!r} (zone_order) requires >= 2 run directories, got {len(snapshots)}"
        )

    zone = str(aspec.params["zone"])
    field = str(aspec.params["field"])
    metric = str(aspec.params.get("metric", "l2"))
    min_order = float(aspec.params["min_order"])
    oracle = _resolve_exact_oracle(str(aspec.params.get("exact_oracle", f"{field}_exact")))

    # Sort snapshots from coarsest root spacing to finest root spacing
    paired = sorted(
        zip(snapshots, masks_list, strict=True),
        key=lambda item: _root_spacing(item[0]),
        reverse=True,
    )
    norms_ladder = [compute_zone_norms(sn, zm, field_name=field, exact=oracle) for sn, zm in paired]
    h_ladder = [_root_spacing(sn) for sn, _ in paired]

    # Measure observed order over the finest refinement pair (or minimum across trailing pairs)
    last_pairs = int(aspec.params.get("last_pairs", 1))
    pair_orders: list[float] = []
    start_idx = max(0, len(paired) - 1 - last_pairs)
    for idx in range(start_idx, len(paired) - 1):
        orders = compute_zone_convergence(
            norms_ladder[idx],
            norms_ladder[idx + 1],
            h_coarse=h_ladder[idx],
            h_fine=h_ladder[idx + 1],
            metric=metric,
        )
        if zone not in orders:
            raise GateSealError(f"Assertion {aspec.name!r}: zone {zone!r} has 0 active cells or zero error")
        pair_orders.append(orders[zone])

    measured = min(pair_orders)
    passed = measured >= min_order
    return AssertionOutcome(
        name=aspec.name,
        kind=aspec.kind,
        passed=passed,
        measured=measured,
        threshold_desc=f">= {min_order:.3f}",
        detail=f"zone={zone} metric={metric} pair_orders={[round(v, 4) for v in pair_orders]}",
    )


def _eval_zone_bound(
    aspec: AssertionSpec,
    spec: GateSpec,
    snapshots: list[AdamSnapshot],
    masks_list: list[SnapshotZoneMasks],
) -> AssertionOutcome:
    """Evaluate a `V0`/`V2`/`V3` error-norm upper bound on the finest snapshot."""
    zone = str(aspec.params["zone"])
    field = str(aspec.params["field"])
    metric = str(aspec.params.get("metric", "l2"))
    max_error = float(aspec.params["max_error"])
    u_ref = float(aspec.params.get("u_ref", 0.0))
    delta_m = spec.delta_model if spec.delta_model is not None else 0.0
    total_bound = max_error + u_ref + delta_m

    oracle = _resolve_exact_oracle(str(aspec.params.get("exact_oracle", f"{field}_exact")))
    finest_idx = int(np.argmin([_root_spacing(s) for s in snapshots]))
    znorms = compute_zone_norms(snapshots[finest_idx], masks_list[finest_idx], field_name=field, exact=oracle)
    measured = float(getattr(znorms[zone], metric))
    return AssertionOutcome(
        name=aspec.name,
        kind=aspec.kind,
        passed=measured <= total_bound,
        measured=measured,
        threshold_desc=f"<= {total_bound:.3e}",
        detail=f"zone={zone} metric={metric}",
    )


def _eval_rank_invariance(
    aspec: AssertionSpec,
    snapshots: list[AdamSnapshot],
    masks_list: list[SnapshotZoneMasks],
) -> AssertionOutcome:
    """Evaluate `V0` multi-rank / CPU-GPU partition invariance between the last two run directories."""
    if len(snapshots) < 2:
        raise GateSealError(f"Assertion {aspec.name!r} (rank_invariance) requires >= 2 runs")
    field = str(aspec.params["field"])
    tolerance = float(aspec.params["tolerance"])
    oracle = _resolve_exact_oracle(str(aspec.params.get("exact_oracle", "analytic_self_test")))

    n_a = compute_zone_norms(snapshots[-2], masks_list[-2], field_name=field, exact=oracle)
    n_b = compute_zone_norms(snapshots[-1], masks_list[-1], field_name=field, exact=oracle)
    max_diff = 0.0
    for z in n_a:
        for attr in ("volume", "l1", "l2", "linf"):
            max_diff = max(max_diff, abs(float(getattr(n_a[z], attr)) - float(getattr(n_b[z], attr))))

    return AssertionOutcome(
        name=aspec.name,
        kind=aspec.kind,
        passed=max_diff <= tolerance,
        measured=max_diff,
        threshold_desc=f"<= {tolerance:.3e}",
        detail=f"field={field} across all zones",
    )


def _eval_history_drift(aspec: AssertionSpec, runs: list[AdamRun]) -> AssertionOutcome:
    """Evaluate `V0`/`V2` conservation or divergence drift from `*_history.dat` with positive-norm scaling."""
    hist_map = runs[-1].histories()
    suffix = str(aspec.params["history_suffix"])
    col = str(aspec.params["column"])
    max_drift = float(aspec.params["max_drift"])
    pos_scale = float(aspec.params.get("ref_scale", 0.0))

    matches = [tbl for fname, tbl in hist_map.items() if fname.endswith(suffix)]
    if not matches:
        raise GateSealError(f"Assertion {aspec.name!r}: no history file ending with {suffix!r} in {runs[-1].run_dir}")
    series = matches[0].get(col)
    if series is None or series.size < 2:
        raise GateSealError(f"Assertion {aspec.name!r}: column {col!r} missing or has < 2 samples")

    denom = pos_scale if pos_scale > 0.0 else max(float(np.max(np.abs(series))), 1.0e-30)
    drift = float(np.max(np.abs(series - series[0]))) / denom
    return AssertionOutcome(
        name=aspec.name,
        kind=aspec.kind,
        passed=drift <= max_drift,
        measured=drift,
        threshold_desc=f"<= {max_drift:.3e}",
        detail=f"history={suffix} column={col}",
    )


def _eval_vault_observable(
    aspec: AssertionSpec,
    spec: GateSpec,
    amos_repo: Path,
    snapshots: list[AdamSnapshot],
) -> AssertionOutcome:
    """Compare a block-mean/max scalar observable on the finest snapshot against an audited vault pack."""
    pack_rel = str(aspec.params["vault_pack"])
    dataset = str(aspec.params["dataset"])
    field = str(aspec.params["field"])
    reduction = str(aspec.params.get("reduction", "mean"))
    tolerance = float(aspec.params["tolerance"])
    u_ref = float(aspec.params.get("u_ref", 0.0))
    delta_m = spec.delta_model if spec.delta_model is not None else 0.0
    total_bound = tolerance + u_ref + delta_m

    h5_path = amos_repo / "python" / "vault" / pack_rel / "data.h5"
    if not h5_path.is_file():
        raise GateSealError(f"Vault pack HDF5 missing for assertion {aspec.name!r}: {h5_path}")
    with h5py.File(h5_path, "r") as h5:
        if dataset not in h5:
            raise GateSealError(f"Dataset {dataset!r} missing in {h5_path}")
        ref_val = float(np.asarray(h5[dataset][()], dtype=np.float64).ravel()[0])

    snap = snapshots[-1]
    if reduction == "max":
        run_val = max(float(np.max(b.fields[field])) for b in snap.blocks)
    else:
        tot_v = sum(b.cell_volume * b.fields[field].size for b in snap.blocks)
        tot_q = sum(float(np.sum(b.fields[field])) * b.cell_volume for b in snap.blocks)
        run_val = tot_q / tot_v

    diff = abs(run_val - ref_val)
    return AssertionOutcome(
        name=aspec.name,
        kind=aspec.kind,
        passed=diff <= total_bound,
        measured=diff,
        threshold_desc=f"<= {total_bound:.3e}",
        detail=f"pack={pack_rel}:{dataset}",
    )


def evaluate_gate(
    amos_repo: Path,
    spec: GateSpec,
    run_dirs: list[Path],
    require_sealed: bool = False,
    local_spec: bool = False,
    step: int | None = None,
) -> GateCertificate:
    """Verify Comparator seal, evaluate all frozen assertions (`0 skipped`), and emit a `GateCertificate`.

    Raises
    ------
    GateSealError
        If any Comparator seal rule, count invariant, or non-skip rule is violated.
    AmosError
        If run input directories cannot be opened.
    """
    seal = verify_comparator_seal(
        amos_repo=amos_repo,
        spec_path=spec.spec_path,
        require_sealed=require_sealed,
        local_spec=local_spec,
    )
    if not run_dirs:
        raise GateSealError("evaluate_gate requires at least one ADAM run directory")

    runs = [AdamRun(p) for p in run_dirs]
    snapshots = [r.load_step(step) for r in runs]
    masks_list = [
        classify_snapshot_zones(s, skin_cells=spec.skin_cells, levelset_field=spec.levelset_field) for s in snapshots
    ]

    outcomes: list[AssertionOutcome] = []
    for aspec in spec.assertions:
        if aspec.kind == "zone_order":
            out = _eval_zone_order(aspec, snapshots, masks_list)
        elif aspec.kind == "zone_bound":
            out = _eval_zone_bound(aspec, spec, snapshots, masks_list)
        elif aspec.kind == "rank_invariance":
            out = _eval_rank_invariance(aspec, snapshots, masks_list)
        elif aspec.kind == "history_drift":
            out = _eval_history_drift(aspec, runs)
        elif aspec.kind == "vault_observable":
            out = _eval_vault_observable(aspec, spec, amos_repo, snapshots)
        else:  # pragma: no cover
            raise GateSealError(f"Unhandled assertion kind: {aspec.kind}")
        outcomes.append(out)

    if len(outcomes) != spec.expected_assertions:
        raise GateSealError(
            f"Evaluated assertion count {len(outcomes)} != expected_assertions {spec.expected_assertions}"
        )

    return build_certificate(
        spec=spec,
        seal=seal,
        run_paths=tuple(str(p.resolve()) for p in run_dirs),
        outcomes=tuple(outcomes),
    )
