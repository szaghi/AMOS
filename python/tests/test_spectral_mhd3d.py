"""Tests for Step 3.3 strict-FP64 3-D Fourier pseudo-spectral visco-resistive MHD solver and certified packs."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import sympy as sp

from amos_vv.codegen.mms_mhd import (
    MHD_MMS_SOLENOIDAL,
    MhdMmsParams,
    build_symbolic_mhd_mms,
    eval_mms_mhd_mpmath,
)
from amos_vv.codegen.mms_ns_periodic import (
    VISC_CONSTANT,
    VISC_POWER,
    VISC_SUTHERLAND,
    build_symbolic_ns_periodic,
)
from amos_vv.harness.schema import load_gate_spec
from amos_vv.spectral.mhd3d import (
    Mhd3dParams,
    SpectralMhd3dSolver,
    init_mhd_orszag_tang_3d,
    init_mhd_taylor_green_3d,
    write_spectral_mhd_vault_pack,
)
from amos_vv.vault_audit.auditor import MAX_PACK_BYTES, audit_vault_pack

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_sutherland_solenoidal_mms_evaluator(params: Mhd3dParams, l_mms: float, amp: float):
    """Compile a CSE-optimized NumPy evaluator for Step 3.1's exact 3-D Sutherland solenoidal MHD MMS."""
    ns_syms, ns_prim, ns_src = build_symbolic_ns_periodic()
    mhd_syms, _, mag_out, _, inc_out = build_symbolic_mhd_mms()

    all_names = sorted(set(ns_syms) | set(mhd_syms))
    umap = {name: sp.Symbol(name, real=True) for name in all_names}
    sub_ns = {sym: umap[name] for name, sym in ns_syms.items()}
    sub_mhd = {sym: umap[name] for name, sym in mhd_syms.items()}

    prim_d = {name: expr.xreplace(sub_ns) for name, expr in ns_prim}
    ns_s_list = [expr.xreplace(sub_ns) for _, expr in ns_src]
    mag_d = {name: expr.xreplace(sub_mhd) for name, expr in mag_out}
    inc_d = {name: expr.xreplace(sub_mhd) for name, expr in inc_out}

    rho, u, v, w, temp = prim_d["rho"], prim_d["u"], prim_d["v"], prim_d["w"], prim_d["temp"]
    bx, by, bz = mag_d["bx"], mag_d["by"], mag_d["bz"]
    gam, rg = umap["gamma"], umap["r_gas"]
    re = (
        rho * rg * temp / (gam - 1)
        + sp.Rational(1, 2) * rho * (u**2 + v**2 + w**2)
        + sp.Rational(1, 2) * (bx**2 + by**2 + bz**2)
    )
    q_exprs = [rho, rho * u, rho * v, rho * w, re, bx, by, bz]
    s_exprs = [
        ns_s_list[0],
        ns_s_list[1] + inc_d["ds_ru"],
        ns_s_list[2] + inc_d["ds_rv"],
        ns_s_list[3] + inc_d["ds_rw"],
        ns_s_list[4] + inc_d["ds_re"],
        inc_d["s_bx"],
        inc_d["s_by"],
        inc_d["s_bz"],
    ]

    args = [
        umap[k]
        for k in (
            "x",
            "y",
            "z",
            "t",
            "gamma",
            "r_gas",
            "zeta_bulk",
            "prandtl",
            "lx",
            "ly",
            "lz",
            "amp",
            "mu_val",
            "dmu_dt",
            "eta_mhd",
            "ch_glm",
            "damp_glm",
            "s_sol",
            "s_div",
            "s_eglm",
        )
    ]
    temp_fn = sp.lambdify([umap[k] for k in ("x", "y", "z", "t", "lx", "ly", "lz", "amp")], temp, "numpy", cse=True)
    qs_fn = sp.lambdify(args, q_exprs + s_exprs, "numpy", cse=True)

    def _eval(t_val: float, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tt = temp_fn(x, y, z, t_val, l_mms, l_mms, l_mms, amp)
        tr = tt / params.t_ref
        mu_v = params.mu0_visc * (tr * np.sqrt(tr)) * ((params.t_ref + params.s_suth) / (tt + params.s_suth))
        dmu = mu_v * (1.5 / tt - 1.0 / (tt + params.s_suth))
        vals = qs_fn(
            x,
            y,
            z,
            t_val,
            params.gamma,
            params.r_gas,
            params.zeta_bulk,
            params.prandtl,
            l_mms,
            l_mms,
            l_mms,
            amp,
            mu_v,
            dmu,
            params.eta_mhd,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
        )
        q_arr = np.stack([np.broadcast_to(np.asarray(v, dtype=np.float64), x.shape) for v in vals[:8]], axis=0)
        s_arr = np.stack([np.broadcast_to(np.asarray(v, dtype=np.float64), x.shape) for v in vals[8:]], axis=0)
        return q_arr, s_arr

    return _eval


def test_spectral_mhd3d_exponential_mms_convergence() -> None:
    """Verify `err(32^3) / err(16^3) < 1e-4` and `max|k . B_hat| <= 1e-15` on Step 3.1 Sutherland MHD MMS."""
    p_mhd = Mhd3dParams(
        gamma=1.4,
        r_gas=1.0,
        mu0_visc=1.0e-2,
        zeta_bulk=1.5e-3,
        prandtl=0.71,
        eta_mhd=1.0e-2,
        visc_law=VISC_SUTHERLAND,
        lx=1.0,
        ly=1.0,
        lz=1.0,
    )
    l_mms = 1.0 / 3.0
    amp = 0.08
    eval_qs = _build_sutherland_solenoidal_mms_evaluator(p_mhd, l_mms=l_mms, amp=amp)

    # Cross-check compiled evaluator at an arbitrary interior point against 45-dps mpmath oracle
    q_np, s_np = eval_qs(0.13, np.array([0.11]), np.array([0.23]), np.array([0.37]))
    q_mp, s_mp, _ = eval_mms_mhd_mpmath(
        "0.11",
        "0.23",
        "0.37",
        "0.13",
        params=MhdMmsParams(
            gamma=1.4,
            r_gas=1.0,
            mu0_visc=1.0e-2,
            zeta_bulk=1.5e-3,
            prandtl=0.71,
            visc_law=VISC_SUTHERLAND,
            lx=l_mms,
            ly=l_mms,
            lz=l_mms,
            amp=amp,
            eta_mhd=1.0e-2,
            mode_id=MHD_MMS_SOLENOIDAL,
        ),
        dps=45,
    )
    assert float(np.max(np.abs(q_np[:, 0] - np.array([float(v) for v in q_mp[:8]])))) <= 1.0e-14
    assert float(np.max(np.abs(s_np[:, 0] - np.array([float(v) for v in s_mp[:8]])))) <= 1.0e-13

    t_end = 1.0e-3
    dt = 1.0e-4
    errs: dict[int, float] = {}
    for n_grid in (16, 32):
        solver = SpectralMhd3dSolver(n_grid, params=p_mhd, backend="numpy")
        q0, _ = eval_qs(0.0, solver.x_grid, solver.y_grid, solver.z_grid)
        hist = solver.run(
            q0,
            t_end=t_end,
            dt=dt,
            sample_stride=10,
            source_phys_fn=lambda tv, xx, yy, zz: eval_qs(tv, xx, yy, zz)[1],
        )
        assert hist.max_k_dot_bhat <= 1.0e-15
        q_exact, _ = eval_qs(t_end, solver.x_grid, solver.y_grid, solver.z_grid)
        errs[n_grid] = float(np.sqrt(np.mean((hist.final_state - q_exact) ** 2)))

    ratio = errs[32] / errs[16]
    assert ratio < 1.0e-4, f"Expected exponential spectral decay err(32^3)/err(16^3) < 1e-4, got {ratio:.3e}"


def test_spectral_mhd3d_energy_balance_and_solenoidal_invariance(tmp_path: Path) -> None:
    """Verify total energy conservation `<= 1e-14`, mechanical energy balance `<= 1e-10`, and pack writer."""
    for law in (VISC_CONSTANT, VISC_POWER):
        params = Mhd3dParams(
            gamma=5.0 / 3.0,
            r_gas=1.0,
            mu0_visc=8.0e-3,
            eta_mhd=8.0e-3,
            prandtl=0.71,
            visc_law=law,
        )
        solver = SpectralMhd3dSolver(24, params=params, backend="numpy")
        q0 = init_mhd_taylor_green_3d(solver.x_grid, solver.y_grid, solver.z_grid, mach_0=0.5, b0=0.5)
        dt_est = solver.estimate_stable_dt(q0, cfl=0.60)
        assert dt_est > 5.0e-3
        hist = solver.run(q0, t_end=0.10, dt=0.005, sample_stride=2)
        assert hist.max_k_dot_bhat <= 1.0e-15
        assert hist.total_energy_rel_drift <= 1.0e-14
        assert hist.mech_energy_balance_rel_err <= 1.0e-10
        if law == VISC_CONSTANT:
            assert float(np.max(np.abs(hist.eps_visc_total - (hist.eps_s + hist.eps_d)))) <= 1.0e-15

    # Verify slab-threaded (N=64) and unthreaded (cpu_threads=1) paths agree to machine precision
    p64 = Mhd3dParams(gamma=5.0 / 3.0, mu0_visc=1.0e-2, eta_mhd=1.0e-2)
    s_thr = SpectralMhd3dSolver(64, params=p64, backend="numpy", cpu_threads=4)
    s_seq = SpectralMhd3dSolver(64, params=p64, backend="numpy", cpu_threads=1)
    q64 = init_mhd_orszag_tang_3d(s_thr.x_grid, s_thr.y_grid, s_thr.z_grid, mach_0=1.0, b0=0.5)
    h_thr = s_thr.run(q64, t_end=0.01, dt=0.005, sample_stride=1)
    h_seq = s_seq.run(q64, t_end=0.01, dt=0.005, sample_stride=1)
    assert float(np.max(np.abs(h_thr.final_state - h_seq.final_state))) <= 1.0e-14

    # Exercise write_spectral_mhd_vault_pack + audit_vault_pack on a fast N=24 vs N=32 pair
    s24 = SpectralMhd3dSolver(24, params=p64, backend="numpy")
    s32 = SpectralMhd3dSolver(32, params=p64, backend="numpy")
    h24 = s24.run(
        init_mhd_taylor_green_3d(s24.x_grid, s24.y_grid, s24.z_grid, mach_0=0.5, b0=0.5),
        t_end=0.04,
        dt=0.004,
        sample_stride=1,
    )
    h32 = s32.run(
        init_mhd_taylor_green_3d(s32.x_grid, s32.y_grid, s32.z_grid, mach_0=0.5, b0=0.5),
        t_end=0.04,
        dt=0.004,
        sample_stride=1,
    )
    tmp_pack = tmp_path / "mhd_test_pack"
    u_ref, disc = write_spectral_mhd_vault_pack(
        pack_dir=tmp_pack,
        pack_id="mhd_test_pack",
        title="Temporary Spectral MHD Pack Test",
        params=p64,
        mach_0=0.5,
        b0=0.5,
        hist_coarse=h24,
        hist_fine=h32,
        n_coarse=24,
        n_fine=32,
    )
    assert u_ref <= 5.0e-4
    assert max(disc.values()) <= 5.0e-4
    rep = audit_vault_pack(tmp_pack)
    assert rep.size_bytes < MAX_PACK_BYTES

    with pytest.raises(ValueError, match="Unsupported spectral backend"):
        SpectralMhd3dSolver(16, backend="invalid_backend")
    with pytest.raises(ValueError, match="must be >= 8"):
        SpectralMhd3dSolver(4)


def test_committed_spectral_mhd_vault_packs_and_gate() -> None:
    """Audit committed `mhd_tgv_resolved` and `mhd_ot3d_resolved` packs (`192^3` vs `256^3`, `< 500 KB`)."""
    for pack_id in ("mhd_tgv_resolved", "mhd_ot3d_resolved"):
        pack_dir = REPO_ROOT / "python" / "vault" / "orthogonal" / pack_id
        rep = audit_vault_pack(pack_dir)
        assert rep.category == "orthogonal"
        assert rep.size_bytes < MAX_PACK_BYTES
        assert rep.u_ref <= 5.0e-4
        assert rep.physics_checks_run >= 5

        with h5py.File(pack_dir / "data.h5", "r") as h5:
            res = np.asarray(h5["certification/resolutions"][()], dtype=np.int64)
            assert tuple(int(v) for v in res) in {(192, 256), (256, 384)}
            inv = np.asarray(h5["certification/invariants"][()], dtype=np.float64)
            max_div_b, tot_drift, mech_bal, raw_u_ref = (float(v) for v in inv)
            assert max_div_b <= 1.0e-15
            assert tot_drift <= 1.0e-12
            assert mech_bal <= 1.0e-10
            assert raw_u_ref <= 5.0e-4

            budget_u = np.asarray(h5["certification/budget_u_ref"][()], dtype=np.float64)
            assert budget_u.size == 5
            assert float(np.max(budget_u)) <= 5.0e-4

            # Re-verify coarse vs fine 5-budget discrepancy directly from archived time series
            for key in ("e_kin", "e_mag", "eps_s", "eps_d", "eps_eta"):
                fine_s = np.asarray(h5[key][()], dtype=np.float64)
                coarse_s = np.asarray(h5[f"coarse_grid/{key}"][()], dtype=np.float64)
                rel = float(np.max(np.abs(coarse_s - fine_s))) / max(float(np.max(np.abs(fine_s))), 1.0e-15)
                assert rel <= 5.0e-4, f"{pack_id}:{key} 192^3 vs 256^3 discrepancy {rel:.3e} > 5e-4"

    gate_spec = load_gate_spec(REPO_ROOT / "python" / "gates" / "flume" / "mhd_tgv_spectral.toml")
    assert gate_spec.gate_id == "flume.mhd_tgv_spectral"
    assert gate_spec.tier_kind == "V2"
    assert gate_spec.expected_assertions == len(gate_spec.assertions) == 4
