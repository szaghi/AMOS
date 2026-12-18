"""Tests for Step 3.1 3-D coupled visco-resistive-conductive gravitating MHD + GLM/EGLM MMS."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from amos_vv.codegen.mms_mhd import (
    MHD_MMS_EGLM_TELEGRAPH,
    MHD_MMS_GLM_TELEGRAPH,
    MHD_MMS_HYDRO,
    MHD_MMS_SELF_GRAVITY,
    MHD_MMS_SOLENOIDAL,
    MhdMmsParams,
    eval_mms_mhd_mpmath,
)
from amos_vv.codegen.mms_ns_periodic import (
    VISC_CONSTANT,
    VISC_POWER,
    VISC_SUTHERLAND,
    NsPeriodicParams,
    eval_mms_ns_periodic_mpmath,
)
from amos_vv.codegen.registry import check_or_write_all, fortran_library_sources
from amos_vv.harness.schema import load_gate_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def test_mhd_mms_solenoidal_div_b_and_hydro_reduction() -> None:
    """Verify `|div(B_mms)| <= 1e-15` in solenoidal mode and exact `B = 0` Navier-Stokes reduction."""
    processed = check_or_write_all(repo_root=REPO_ROOT, check_only=True)
    assert "src/lib/amos_mms_mhd.F90" in processed

    rng = np.random.default_rng(2026121831)
    pts = rng.uniform(low=[-0.2, -0.3, -0.1, 0.0], high=[1.3, 1.1, 1.5, 1.0], size=(24, 4))

    p_sol = MhdMmsParams(
        lx=1.3,
        ly=0.9,
        lz=1.7,
        eta_mhd=1.5e-2,
        visc_law=VISC_SUTHERLAND,
        mode_id=MHD_MMS_SOLENOIDAL,
    )
    max_div_b = 0.0
    for row in pts:
        _, _, div_b = eval_mms_mhd_mpmath(
            x=repr(float(row[0])),
            y=repr(float(row[1])),
            z=repr(float(row[2])),
            t=repr(float(row[3])),
            params=p_sol,
            dps=45,
        )
        max_div_b = max(max_div_b, abs(float(div_b)))
    assert max_div_b <= 1.0e-15, f"Solenoidal |div(B_mms)| exceeded 1e-15: {max_div_b:.3e}"

    for law in (VISC_CONSTANT, VISC_SUTHERLAND, VISC_POWER):
        p_hyd = MhdMmsParams(lx=1.3, ly=0.9, lz=1.7, zeta_bulk=2.5e-3, visc_law=law, mode_id=MHD_MMS_HYDRO)
        p_ns = NsPeriodicParams(lx=1.3, ly=0.9, lz=1.7, zeta_bulk=2.5e-3, visc_law=law)
        q_mhd, s_mhd, div_h = eval_mms_mhd_mpmath("0.31", "0.47", "0.69", "0.23", params=p_hyd, dps=45)
        q_ns, s_ns = eval_mms_ns_periodic_mpmath("0.31", "0.47", "0.69", "0.23", params=p_ns, dps=45)
        assert abs(float(div_h)) <= 1.0e-15
        for m in range(5):
            assert abs(float(q_mhd[m] - q_ns[m])) <= 1.0e-15
            assert abs(float(s_mhd[m] - s_ns[m])) <= 1.0e-15
        for m in range(5, 9):
            assert abs(float(q_mhd[m])) <= 1.0e-15
            assert abs(float(s_mhd[m])) <= 1.0e-15


def test_fortran_vs_mpmath_mhd_all_modes_parity(tmp_path: Path) -> None:
    """Compile `amos_mms_mhd.F90` and verify `|div(B)| <= 1e-15`, `B=0` bitwise NS reduction, and `<= 1e-13` parity."""
    gfortran, env = _locate_gfortran()
    penf_dir = REPO_ROOT / "src" / "third_party" / "PENF" / "src" / "lib"
    assert penf_dir.is_dir(), f"PENF sources missing at {penf_dir}; run `fobis fetch`"

    n_pts = 250
    rng = np.random.default_rng(31031)
    pts = rng.uniform(low=[-0.25, -0.15, -0.35, 0.0], high=[1.35, 1.25, 1.55, 1.0], size=(n_pts, 4)).astype(np.float64)
    laws = np.array([VISC_CONSTANT, VISC_SUTHERLAND, VISC_POWER], dtype=np.int32)
    modes = np.array(
        [
            MHD_MMS_HYDRO,
            MHD_MMS_SOLENOIDAL,
            MHD_MMS_GLM_TELEGRAPH,
            MHD_MMS_EGLM_TELEGRAPH,
            MHD_MMS_SELF_GRAVITY,
        ],
        dtype=np.int32,
    )
    pt_laws = laws[np.arange(n_pts) % 3]
    pt_modes = modes[np.arange(n_pts) % 5]

    in_bin = tmp_path / "mhd_inputs.bin"
    out_bin = tmp_path / "mhd_outputs.bin"
    with in_bin.open("wb") as fh:
        fh.write(pts.tobytes(order="C"))
        fh.write(pt_laws.tobytes(order="C"))
        fh.write(pt_modes.tobytes(order="C"))

    driver_f90 = tmp_path / "mhd_parity_driver.F90"
    driver_f90.write_text(
        "\n".join(
            [
                "program mhd_parity_driver",
                "use amos, only : I4P, R8P, AMOS_NV_NS, AMOS_NV_MHD_GLM, AMOS_MHD_MMS_HYDRO, &",
                "                 amos_params_t, amos_default_params, &",
                "                 amos_mms_ns_periodic_state, amos_mms_ns_periodic_source, &",
                "                 amos_mms_mhd_magnetic, amos_mms_mhd_state, amos_mms_mhd_source",
                "implicit none",
                f"integer(I4P), parameter :: N_PTS = {n_pts}_I4P",
                "real(R8P)           :: pts(4, N_PTS), q_out(AMOS_NV_MHD_GLM, N_PTS), s_out(AMOS_NV_MHD_GLM, N_PTS)",
                "real(R8P)           :: div_out(N_PTS), hydro_diff(N_PTS)",
                "real(R8P)           :: q_ns(AMOS_NV_NS), s_ns(AMOS_NV_NS), bx, by, bz, psi",
                "integer(I4P)        :: laws(N_PTS), modes(N_PTS), i, u_in, u_out",
                "type(amos_params_t) :: params, p_hyd",
                "character(len=512)  :: f_in, f_out",
                "call get_command_argument(1, f_in)",
                "call get_command_argument(2, f_out)",
                "open(newunit=u_in, file=trim(f_in), access='stream', form='unformatted', status='old')",
                "read(u_in) pts",
                "read(u_in) laws",
                "read(u_in) modes",
                "close(u_in)",
                "params           = amos_default_params()",
                "params%lx        = 1.3_R8P",
                "params%ly        = 0.9_R8P",
                "params%lz        = 1.7_R8P",
                "params%zeta_bulk = 2.5e-3_R8P",
                "params%eta_mhd   = 1.4e-2_R8P",
                "params%ch_glm    = 1.35_R8P",
                "params%cp_glm    = 0.85_R8P",
                "params%gx        = 0.11_R8P",
                "params%gy        = -0.07_R8P",
                "params%gz        = 0.04_R8P",
                "do i = 1_I4P, N_PTS",
                "   params%visc_law = laws(i)",
                "   params%mode_id  = modes(i)",
                "   call amos_mms_mhd_magnetic(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                              params=params, bx=bx, by=by, bz=bz, psi=psi, div_b=div_out(i))",
                "   call amos_mms_mhd_state(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                           params=params, q=q_out(:, i))",
                "   call amos_mms_mhd_source(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                            params=params, s=s_out(:, i))",
                "   p_hyd         = params",
                "   p_hyd%mode_id = AMOS_MHD_MMS_HYDRO",
                "   p_hyd%gx      = 0.0_R8P",
                "   p_hyd%gy      = 0.0_R8P",
                "   p_hyd%gz      = 0.0_R8P",
                "   call amos_mms_ns_periodic_state(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                                   params=p_hyd, q=q_ns)",
                "   call amos_mms_ns_periodic_source(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                                    params=p_hyd, s=s_ns)",
                "   if (modes(i) == AMOS_MHD_MMS_HYDRO) then",
                "      call amos_mms_mhd_source(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                               params=p_hyd, s=s_out(:, i))",
                "      call amos_mms_mhd_state(x=pts(1, i), y=pts(2, i), z=pts(3, i), t=pts(4, i), &",
                "                              params=p_hyd, q=q_out(:, i))",
                "      hydro_diff(i) = max(maxval(abs(q_out(1:5, i) - q_ns)), maxval(abs(s_out(1:5, i) - s_ns)))",
                "   else",
                "      hydro_diff(i) = 0.0_R8P",
                "   endif",
                "enddo",
                "open(newunit=u_out, file=trim(f_out), access='stream', form='unformatted', status='replace')",
                "write(u_out) q_out",
                "write(u_out) s_out",
                "write(u_out) div_out",
                "write(u_out) hydro_diff",
                "close(u_out)",
                "endprogram mhd_parity_driver",
                "",
            ]
        ),
        encoding="utf-8",
    )

    sources = [
        penf_dir / "penf_global_parameters_variables.F90",
        penf_dir / "penf_b_size.F90",
        penf_dir / "penf_stringify.F90",
        penf_dir / "penf_allocatable_memory.F90",
        penf_dir / "penf.F90",
        *fortran_library_sources(REPO_ROOT),
        driver_f90,
    ]
    exe = tmp_path / "mhd_parity_driver"
    cmd = [gfortran, "-O3", "-std=f2018", f"-J{tmp_path}", "-o", str(exe), *[str(s) for s in sources]]
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True, env=env, capture_output=True, text=True)

    raw = np.fromfile(out_bin, dtype=np.float64)
    assert raw.size == (2 * 9 + 2) * n_pts
    q_f90 = raw[: 9 * n_pts].reshape((n_pts, 9))
    s_f90 = raw[9 * n_pts : 18 * n_pts].reshape((n_pts, 9))
    div_f90 = raw[18 * n_pts : 19 * n_pts]
    hydro_diff = raw[19 * n_pts :]

    assert float(np.max(hydro_diff)) == 0.0, f"B=0 NS reduction failed bitwise: {float(np.max(hydro_diff)):.3e}"
    sol_mask = np.isin(pt_modes, [MHD_MMS_HYDRO, MHD_MMS_SOLENOIDAL, MHD_MMS_SELF_GRAVITY])
    assert float(np.max(np.abs(div_f90[sol_mask]))) <= 1.0e-15

    max_q_err = 0.0
    max_s_err = 0.0
    max_div_err = 0.0
    for i in range(n_pts):
        mode = int(pt_modes[i])
        law = int(pt_laws[i])
        gx, gy, gz = (0.0, 0.0, 0.0) if mode == MHD_MMS_HYDRO else (0.11, -0.07, 0.04)
        p_mp = MhdMmsParams(
            lx=1.3,
            ly=0.9,
            lz=1.7,
            zeta_bulk=2.5e-3,
            visc_law=law,
            eta_mhd=1.4e-2,
            ch_glm=1.35,
            cp_glm=0.85,
            gx=gx,
            gy=gy,
            gz=gz,
            mode_id=mode,
        )
        x_val, y_val, z_val, t_val = (repr(float(v)) for v in pts[i])
        q_mp, s_mp, div_mp = eval_mms_mhd_mpmath(x=x_val, y=y_val, z=z_val, t=t_val, params=p_mp, dps=40)
        q_ref = np.array([float(v) for v in q_mp], dtype=np.float64)
        s_ref = np.array([float(v) for v in s_mp], dtype=np.float64)
        max_q_err = max(max_q_err, float(np.max(np.abs(q_f90[i] - q_ref))))
        max_s_err = max(max_s_err, float(np.max(np.abs(s_f90[i] - s_ref))))
        max_div_err = max(max_div_err, abs(float(div_f90[i]) - float(div_mp)))

    assert max_q_err <= 1.0e-13, f"MHD state parity exceeded 1e-13: {max_q_err:.3e}"
    assert max_s_err <= 1.0e-13, f"MHD source parity exceeded 1e-13: {max_s_err:.3e}"
    assert max_div_err <= 1.0e-13, f"MHD div(B) parity exceeded 1e-13: {max_div_err:.3e}"


def test_mms_viscoresistive_mhd_gate_schema() -> None:
    """Verify canonical `python/gates/flume/mms_viscoresistive_mhd.toml` parses cleanly as a sealed V1 gate."""
    gate_path = REPO_ROOT / "python" / "gates" / "flume" / "mms_viscoresistive_mhd.toml"
    spec = load_gate_spec(gate_path)
    assert spec.gate_id == "flume.mms_viscoresistive_mhd"
    assert spec.tier_kind == "V1"
    assert spec.expected_assertions == len(spec.assertions) == 3
