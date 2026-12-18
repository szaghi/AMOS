"""Tests for Step 4.1: elliptic-integral coil, 3-D PEC-cavity modal Green's coil, and 3-D PEC Mie scattering."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import ellipe, ellipk, spherical_jn, spherical_yn

from amos_vv.adam_io.synthetic import write_synthetic_adam_run
from amos_vv.codegen.registry import fortran_library_sources
from amos_vv.exact.em_coils_mie import (
    CAVITY_COIL_COMPACT_C5,
    CAVITY_COIL_GAUSSIAN,
    CAVITY_COIL_HOLLOW_TORUS,
    EmExactParams,
    circular_loop_ab_python,
    ellipke_agm,
    em_frame_3d,
    mie_pec_phasor_python,
    mie_pec_state_python,
    pec_cavity_coil_abj_python,
    pec_cavity_coil_ewald_j_python,
    spherical_bessel_jy_miller,
)
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
W8 = ((1, 0.8), (2, -0.2), (3, 4.0 / 105.0), (4, -1.0 / 280.0))


def _locate_gfortran() -> tuple[str, dict[str, str]]:
    """Locate gfortran and construct environment with matching runtime libraries."""
    env = dict(os.environ)
    preferred = Path("/opt/gcc/bin/16.2.0/bin/gfortran")
    if preferred.is_file():
        gcc_lib64 = "/opt/gcc/bin/16.2.0/lib64:/opt/gcc/bin/16.2.0/lib"
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{gcc_lib64}:{existing}" if existing else gcc_lib64
        return str(preferred), env
    found = shutil.which("gfortran")
    assert found is not None, "gfortran compiler required for cross-language Fortran-Python parity gate"
    return found, env


def test_ellipke_agm_matches_scipy() -> None:
    """Verify AGM `K(m), E(m)` match `scipy.special.ellipk/ellipe` to `<= 2e-15` across `[0, 1 - 1e-12]`."""
    ms = np.concatenate(
        [
            np.array([0.0, 1.0e-30, 1.0e-16, 1.0e-10, 1.0e-6], dtype=np.float64),
            np.linspace(0.005, 0.995, 199, dtype=np.float64),
            np.array([1.0 - 1.0e-5, 1.0 - 1.0e-8, 1.0 - 1.0e-11], dtype=np.float64),
        ]
    )
    for m_val in ms:
        om_val = float(1.0 - m_val)
        kv, ev = ellipke_agm(float(m_val), one_minus_m=om_val)
        k_ref = float(ellipk(m_val))
        e_ref = float(ellipe(m_val))
        assert abs(kv - k_ref) / max(1.0, abs(k_ref)) <= 2.0e-15
        assert abs(ev - e_ref) <= 2.0e-15


def test_circular_loop_curl_div_and_axis_regularity() -> None:
    """Verify 8th-order `curl(A) == B` (`<= 1e-13`), `div(B) == 0`, and smooth axis behavior on tilted 3-D loops."""
    params = EmExactParams(
        geom_a=0.45,
        amp=1.35,
        mu0_em=1.2,
        cx=0.1,
        cy=-0.08,
        cz=0.05,
        alpha_rot=0.42,
        beta_rot=0.61,
    )
    e1, e2, e3 = em_frame_3d(params.alpha_rot, params.beta_rot)
    assert abs(float(np.dot(e1, e2))) <= 1.0e-15
    assert abs(float(np.dot(e2, e3))) <= 1.0e-15
    assert np.allclose(np.cross(e1, e2), e3, atol=1.0e-15)

    # Exact on-axis Biot-Savart check (rho = 0, zeta = 0.30)
    zeta = 0.30
    pt_axis = np.array([params.cx, params.cy, params.cz], dtype=np.float64) + zeta * e3
    a_ax, b_ax = circular_loop_ab_python(float(pt_axis[0]), float(pt_axis[1]), float(pt_axis[2]), params)
    b_biot = (params.mu0_em * params.amp * params.geom_a**2) / (2.0 * (params.geom_a**2 + zeta**2) ** 1.5)
    assert np.max(np.abs(a_ax)) <= 1.0e-16
    assert np.allclose(b_ax, b_biot * e3, atol=1.0e-15)

    # Off-axis and near-axis (m < 0.05) 8th-order FD curl(A) == B and div(B) == 0
    h_fd = 4.0e-3
    test_pts = [
        np.array([0.31, -0.22, 0.27], dtype=np.float64),
        pt_axis + 1.0e-4 * e1 - 1.0e-4 * e2,
    ]
    for pt in test_pts:
        _, b0 = circular_loop_ab_python(float(pt[0]), float(pt[1]), float(pt[2]), params)
        da = np.zeros((3, 3), dtype=np.float64)
        db = np.zeros((3, 3), dtype=np.float64)
        for ax in range(3):
            ev = np.zeros(3, dtype=np.float64)
            ev[ax] = 1.0
            for m_step, w_m in W8:
                ap, bp = circular_loop_ab_python(*(pt + m_step * h_fd * ev), params)
                am, bm = circular_loop_ab_python(*(pt - m_step * h_fd * ev), params)
                da[:, ax] += w_m * (ap - am) / h_fd
                db[:, ax] += w_m * (bp - bm) / h_fd
        curl_a = np.array([da[2, 1] - da[1, 2], da[0, 2] - da[2, 0], da[1, 0] - da[0, 1]], dtype=np.float64)
        div_b = float(np.trace(db))
        assert float(np.max(np.abs(curl_a - b0))) <= 1.0e-13
        assert abs(div_b) <= 5.0e-13 * max(1.0, float(np.sum(np.abs(b0))))


def test_pec_cavity_coil_bcs_curl_and_ewald_duality() -> None:
    """Verify `n x A == 0` and `n . B == 0` (`<= 1e-14`) on all 6 PEC cavity walls, `curl(A) == B`, and Ewald `J`."""
    for mode_id, ga, gb, gc, j_tol in (
        (CAVITY_COIL_GAUSSIAN, 0.16, 0.0, 0.15, 1.0e-14),
        (CAVITY_COIL_HOLLOW_TORUS, 0.16, 0.12, 0.15, 1.0e-13),
        (CAVITY_COIL_COMPACT_C5, 0.36, 0.0, 0.36, 3.0e-5),
    ):
        p = EmExactParams(
            lx=1.2,
            ly=1.0,
            lz=0.9,
            cx=-0.6,
            cy=-0.5,
            cz=-0.45,
            gx=0.04,
            gy=-0.03,
            gz=0.02,
            geom_a=ga,
            geom_b=gb,
            geom_c=gc,
            amp=1.1,
            mu0_em=1.0,
            mode_id=mode_id,
        )
        # All 6 PEC walls
        for x_w in (p.cx, p.cx + p.lx):
            a_w, b_w, _ = pec_cavity_coil_abj_python(x_w, 0.11, -0.09, p)
            assert max(abs(a_w[1]), abs(a_w[2]), abs(b_w[0])) <= 1.0e-14
        for y_w in (p.cy, p.cy + p.ly):
            a_w, b_w, _ = pec_cavity_coil_abj_python(-0.13, y_w, 0.07, p)
            assert max(abs(a_w[0]), abs(a_w[2]), abs(b_w[1])) <= 1.0e-14
        for z_w in (p.cz, p.cz + p.lz):
            a_w, b_w, _ = pec_cavity_coil_abj_python(0.14, -0.12, z_w, p)
            assert max(abs(a_w[0]), abs(a_w[1]), abs(b_w[2])) <= 1.0e-14

        pt = np.array([-0.11, 0.09, -0.07], dtype=np.float64)
        _, b0, j0 = pec_cavity_coil_abj_python(float(pt[0]), float(pt[1]), float(pt[2]), p)
        j_ew = pec_cavity_coil_ewald_j_python(float(pt[0]), float(pt[1]), float(pt[2]), p)
        assert float(np.max(np.abs(j0 - j_ew))) <= j_tol

        if mode_id == CAVITY_COIL_HOLLOW_TORUS:
            h_fd = 4.0e-3
            da = np.zeros((3, 3), dtype=np.float64)
            db = np.zeros((3, 3), dtype=np.float64)
            for ax in range(3):
                ev = np.zeros(3, dtype=np.float64)
                ev[ax] = 1.0
                for m_step, w_m in W8:
                    ap, bp, _ = pec_cavity_coil_abj_python(*(pt + m_step * h_fd * ev), p)
                    am, bm, _ = pec_cavity_coil_abj_python(*(pt - m_step * h_fd * ev), p)
                    da[:, ax] += w_m * (ap - am) / h_fd
                    db[:, ax] += w_m * (bp - bm) / h_fd
            curl_a = np.array([da[2, 1] - da[1, 2], da[0, 2] - da[2, 0], da[1, 0] - da[0, 1]], dtype=np.float64)
            curl_b = np.array([db[2, 1] - db[1, 2], db[0, 2] - db[2, 0], db[1, 0] - db[0, 1]], dtype=np.float64)
            assert float(np.max(np.abs(curl_a - b0))) <= 1.0e-13
            assert float(np.max(np.abs(curl_b - p.mu0_em * j0))) <= 5.0e-12
            assert abs(float(np.trace(da))) <= 1.0e-13
            assert abs(float(np.trace(db))) <= 5.0e-13 * max(1.0, float(np.sum(np.abs(b0))))


def test_mie_pec_sphere_bcs_and_maxwell_curl() -> None:
    """Verify Miller Bessel parity, `n x (E_inc + E_scat) == 0` (`<= 1e-13`) on `r = R`, and Maxwell curl residuals."""
    for u_val in (0.08, 1.5, float(np.pi), 2.0 * float(np.pi), 9.4):
        jn, yn = spherical_bessel_jy_miller(u_val, 30)
        ns = np.arange(0, 31)
        assert float(np.max(np.abs(jn - spherical_jn(ns, u_val)))) <= 2.0e-15
        assert float(np.max(np.abs(yn - spherical_yn(ns, u_val)))) <= 5.0e-14 * max(1.0, float(np.max(np.abs(yn))))

    p = EmExactParams(
        geom_a=0.40,
        omega_pe=4.2,
        c_light=1.0,
        eps0=1.0,
        amp=1.0,
        cx=0.03,
        cy=-0.02,
        cz=0.01,
        alpha_rot=0.35,
        beta_rot=0.48,
    )
    # Inside PEC sphere
    q_in = mie_pec_state_python(p.cx + 0.05, p.cy - 0.03, p.cz + 0.04, 0.25, p)
    assert float(np.max(np.abs(q_in))) <= 1.0e-15

    # 50 random surface points + exact poles in rotated frame
    rng = np.random.default_rng(20261218)
    _, _, e3 = em_frame_3d(p.alpha_rot, p.beta_rot)
    dirs = [v / np.linalg.norm(v) for v in rng.normal(size=(50, 3))] + [e3, -e3]
    center = np.array([p.cx, p.cy, p.cz], dtype=np.float64)
    for nhat in dirs:
        pt = center + p.geom_a * nhat
        ei, bi, es, bs = mie_pec_phasor_python(float(pt[0]), float(pt[1]), float(pt[2]), p)
        assert float(np.linalg.norm(np.cross(nhat, ei + es))) <= 1.0e-13
        assert abs(complex(np.dot(nhat, bi + bs))) <= 1.0e-13

    # Exterior Maxwell curl equations: curl(E_scat) == i*omega*B_scat and curl(B_scat) == -i*(omega/c^2)*E_scat
    p0 = center + np.array([0.44, -0.36, 0.58], dtype=np.float64)
    h_fd = 4.0e-3
    de = np.zeros((3, 3), dtype=np.complex128)
    db = np.zeros((3, 3), dtype=np.complex128)
    for ax in range(3):
        ev = np.zeros(3, dtype=np.float64)
        ev[ax] = 1.0
        for m_step, w_m in W8:
            _, _, esp, bsp = mie_pec_phasor_python(*(p0 + m_step * h_fd * ev), p)
            _, _, esm, bsm = mie_pec_phasor_python(*(p0 - m_step * h_fd * ev), p)
            de[:, ax] += w_m * (esp - esm) / h_fd
            db[:, ax] += w_m * (bsp - bsm) / h_fd
    curl_e = np.array([de[2, 1] - de[1, 2], de[0, 2] - de[2, 0], de[1, 0] - de[0, 1]], dtype=np.complex128)
    curl_b = np.array([db[2, 1] - db[1, 2], db[0, 2] - db[2, 0], db[1, 0] - db[0, 1]], dtype=np.complex128)
    _, _, es0, bs0 = mie_pec_phasor_python(*p0, p)
    assert float(np.max(np.abs(curl_e - 1j * p.omega_pe * bs0))) <= 1.0e-13
    assert float(np.max(np.abs(curl_b + 1j * (p.omega_pe / (p.c_light**2)) * es0))) <= 1.0e-13


def test_fortran_python_em_exact_parity_and_prism_gates(tmp_path: Path) -> None:
    """Verify Fortran `amos_em_exact` vs Python parity (`<= 1e-13`) and evaluate sealed PRISM TOML gate specs."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    penf_sources = [
        penf_dir / "penf_global_parameters_variables.F90",
        penf_dir / "penf_b_size.F90",
        penf_dir / "penf_stringify.F90",
        penf_dir / "penf_allocatable_memory.F90",
        penf_dir / "penf.F90",
    ]
    amos_sources = fortran_library_sources(REPO_ROOT)

    rng = np.random.default_rng(41041)
    pts = rng.uniform(-0.42, 0.42, size=(25, 3))
    driver = tmp_path / "em_parity_driver.F90"
    exe = tmp_path / "em_parity_driver"
    pt_lines = [
        f"   pts(:, {i + 1}) = [ {p[0]:.17e}_R_P, {p[1]:.17e}_R_P, {p[2]:.17e}_R_P ]" for i, p in enumerate(pts)
    ]
    driver.write_text(
        "\n".join(
            [
                "program em_parity_driver",
                "use iso_fortran_env, only : output_unit",
                "use amos, only : I4P, R_P, AMOS_CAVITY_COIL_HOLLOW_TORUS, amos_params_t, amos_default_params, &",
                "                 amos_em_circular_loop_ab, amos_em_pec_cavity_coil_abj, amos_em_mie_pec_state",
                "implicit none",
                "real(R_P) :: pts(3, 25), al(3), bl(3), ac(3), bc(3), jc(3), qm(6)",
                "type(amos_params_t) :: pl, pc, pm",
                "integer(I4P) :: i",
                *pt_lines,
                "pl = amos_default_params()",
                "pl%geom_a = 0.45_R_P ; pl%amp = 1.35_R_P ; pl%mu0_em = 1.2_R_P",
                "pl%alpha_rot = 0.42_R_P ; pl%beta_rot = 0.61_R_P",
                "pc = amos_default_params()",
                "pc%mode_id = AMOS_CAVITY_COIL_HOLLOW_TORUS ; pc%amp = 1.0_R_P",
                "pc%cx = -0.5_R_P ; pc%cy = -0.5_R_P ; pc%cz = -0.5_R_P",
                "pc%geom_a = 0.15_R_P ; pc%geom_b = 0.12_R_P ; pc%geom_c = 0.15_R_P",
                "pm = amos_default_params()",
                "pm%geom_a = 0.35_R_P ; pm%omega_pe = 4.0_R_P ; pm%c_light = 1.0_R_P ; pm%amp = 1.0_R_P",
                "pm%alpha_rot = 0.25_R_P ; pm%beta_rot = 0.35_R_P",
                "do i = 1_I4P, 25_I4P",
                "   call amos_em_circular_loop_ab(pts(1, i), pts(2, i), pts(3, i), pl, al, bl)",
                "   call amos_em_pec_cavity_coil_abj(pts(1, i), pts(2, i), pts(3, i), pc, ac, bc, jc)",
                "   call amos_em_mie_pec_state(pts(1, i) + 0.85_R_P, pts(2, i), pts(3, i), 0.18_R_P, pm, qm)",
                "   write(output_unit, '(21ES26.17E3)') al, bl, ac, bc, jc, qm",
                "enddo",
                "endprogram em_parity_driver",
                "",
            ]
        ),
        encoding="utf-8",
    )

    cmd = [
        gfortran,
        "-O2",
        "-std=f2018",
        f"-J{tmp_path}",
        *[str(s) for s in penf_sources + amos_sources],
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True, env=env, cwd=tmp_path)
    proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True, env=env)
    f90_rows = np.loadtxt(proc.stdout.splitlines(), dtype=np.float64)

    pl = EmExactParams(geom_a=0.45, amp=1.35, mu0_em=1.2, alpha_rot=0.42, beta_rot=0.61)
    pc = EmExactParams(
        cx=-0.5, cy=-0.5, cz=-0.5, geom_a=0.15, geom_b=0.12, geom_c=0.15, mode_id=CAVITY_COIL_HOLLOW_TORUS
    )
    pm = EmExactParams(geom_a=0.35, omega_pe=4.0, c_light=1.0, amp=1.0, alpha_rot=0.25, beta_rot=0.35)
    for idx, pt in enumerate(pts):
        al, bl = circular_loop_ab_python(float(pt[0]), float(pt[1]), float(pt[2]), pl)
        ac, bc, jc = pec_cavity_coil_abj_python(float(pt[0]), float(pt[1]), float(pt[2]), pc)
        qm = mie_pec_state_python(float(pt[0] + 0.85), float(pt[1]), float(pt[2]), 0.18, pm)
        py_row = np.concatenate([al, bl, ac, bc, jc, qm])
        assert float(np.max(np.abs(f90_rows[idx] - py_row))) <= 1.0e-13

    # Verify both PRISM gate specifications parse cleanly and evaluate on synthetic 2-grid ladders
    spec_cav = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "pec_cavity_coil.toml")
    spec_mie = load_gate_spec(REPO_ROOT / "python" / "gates" / "prism" / "mie_pec_sphere.toml")
    assert spec_cav.application == "prism" and spec_cav.tier_kind == "V1"
    assert spec_mie.application == "prism" and spec_mie.tier_kind == "V1"

    cav_blocks = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 0)]
    mie_blocks = [(np.array([-1.0, -1.0, -1.0]), np.array([2.0, 2.0, 2.0]), 0)]
    p_gate_cav = EmExactParams(geom_a=0.15, geom_b=0.12, geom_c=0.15)
    p_gate_mie = EmExactParams(geom_a=0.35, omega_pe=4.0, c_light=1.0, eps0=1.0, amp=1.0)

    def _cav_fn(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, dxyz: np.ndarray, _lvl: int) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        bz = np.empty_like(xx, dtype=np.float64)
        for ix in np.ndindex(xx.shape):
            _, bv, _ = pec_cavity_coil_abj_python(float(xx[ix]), float(yy[ix]), float(zz[ix]), p_gate_cav)
            bz[ix] = bv[2] + 0.05 * (h**4) * np.sin(np.pi * float(xx[ix]))
        return {"Bz": bz, "phi": np.ones_like(xx)}

    def _mie_fn(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, dxyz: np.ndarray, _lvl: int) -> dict[str, np.ndarray]:
        h = float(dxyz[0])
        r = np.sqrt(xx * xx + yy * yy + zz * zz)
        phi = r - 0.35
        dx_f = np.empty_like(xx, dtype=np.float64)
        for ix in np.ndindex(xx.shape):
            if float(phi[ix]) < 0.0:
                dx_f[ix] = 0.0
            else:
                dx_f[ix] = mie_pec_state_python(float(xx[ix]), float(yy[ix]), float(zz[ix]), 0.0, p_gate_mie)[
                    0
                ] + 0.08 * (h**2)
        return {"Dx": dx_f, "phi": phi}

    cav_runs: list[Path] = []
    mie_runs: list[Path] = []
    for nc in (8, 12):
        rc = tmp_path / f"cav_{nc}"
        write_synthetic_adam_run(
            rc, cav_blocks, cells_per_axis=nc, field_fn=_cav_fn, n_ranks=1, emin=(0.0, 0.0, 0.0), emax=(1.0, 1.0, 1.0)
        )
        cav_runs.append(rc)

        rm = tmp_path / f"mie_{nc}"
        write_synthetic_adam_run(
            rm,
            mie_blocks,
            cells_per_axis=nc,
            field_fn=_mie_fn,
            n_ranks=1,
            emin=(-1.0, -1.0, -1.0),
            emax=(1.0, 1.0, 1.0),
        )
        mie_runs.append(rm)

    cert_cav = evaluate_gate(REPO_ROOT, spec_cav, cav_runs, require_sealed=False)
    cert_mie = evaluate_gate(REPO_ROOT, spec_mie, mie_runs, require_sealed=False)
    assert cert_cav.verdict == "PASS" and cert_cav.skipped_assertions == 0
    assert cert_mie.verdict == "PASS" and cert_mie.skipped_assertions == 0
