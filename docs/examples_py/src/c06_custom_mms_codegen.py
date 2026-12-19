"""Cookbook Recipe 7: Emit a kind-disciplined SymPy CSE Fortran 2018 MMS kernel and verify <= 1e-15 mpmath parity."""

from __future__ import annotations

# run c06_custom_mms_codegen python c06_custom_mms_codegen.py
# region custom_codegen
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import mpmath as mp
import sympy as sp

from amos_vv.codegen.fortran_emitter import (
    audit_fortran_source,
    cse_fortran_block,
    format_declaration_list,
)

x, y, z, t = sp.symbols("x y z t", real=True)
kappa, beta = sp.Rational(1, 20), sp.Rational(3, 10)
ax, ay, az = sp.Rational(6, 5), sp.Rational(-4, 5), sp.Rational(1, 2)

u_sym = sp.Rational(3, 2) + sp.Rational(1, 5) * sp.sin(2 * sp.pi * x + sp.Rational(1, 4)) * sp.cos(
    2 * sp.pi * y
) * sp.cos(2 * sp.pi * z - t)
lap_u = sp.diff(u_sym, x, 2) + sp.diff(u_sym, y, 2) + sp.diff(u_sym, z, 2)
adv_u = ax * sp.diff(u_sym, x) + ay * sp.diff(u_sym, y) + az * sp.diff(u_sym, z)
s_sym = sp.diff(u_sym, t) + adv_u - kappa * lap_u + beta * u_sym**2

temps, exec_lines = cse_fortran_block([("u_val", u_sym), ("s_val", s_sym)], temp_prefix="c", indent=6)
decl_lines = format_declaration_list(temps, decl_prefix="      real(R_P) :: ")

f90_lines = [
    "module custom_adr_mms",
    "use iso_fortran_env, only : R_P => real64",
    "implicit none",
    "private",
    "public :: eval_adr_mms",
    "real(R_P), parameter :: AMOS_PI = 3.1415926535897932384626433832795028842_R_P",
    "contains",
    "   pure subroutine eval_adr_mms(x, y, z, t, u_val, s_val)",
    "      real(R_P), intent(in)  :: x, y, z, t",
    "      real(R_P), intent(out) :: u_val, s_val",
    *decl_lines,
    "      !$acc routine seq",
    "      !$omp declare target",
    *exec_lines,
    "   endsubroutine eval_adr_mms",
    "endmodule custom_adr_mms",
]
module_src = "\n".join(f90_lines) + "\n"
audit_fortran_source(module_src, path_label="custom_adr_mms.F90")

mp.mp.dps = 50
fn_mp = sp.lambdify((x, y, z, t), (u_sym, s_sym), modules="mpmath")
pts = [(round(0.13 + 0.11 * i, 2), round(0.27 + 0.07 * i, 2), round(0.41 + 0.05 * i, 2), 0.19) for i in range(6)]

gfc = "/opt/gcc/bin/16.2.0/bin/gfortran" if Path("/opt/gcc/bin/16.2.0/bin/gfortran").is_file() else None
gfc = gfc or shutil.which("gfortran")
assert gfc is not None

driver_lines = [
    module_src,
    "program test_custom_adr",
    "use iso_fortran_env, only : R_P => real64",
    "use custom_adr_mms, only : eval_adr_mms",
    "implicit none",
    "real(R_P) :: u_v, s_v",
]
for px, py, pz, pt in pts:
    driver_lines.append(f"call eval_adr_mms({px:.2f}_R_P, {py:.2f}_R_P, {pz:.2f}_R_P, {pt:.2f}_R_P, u_v, s_v)")
    driver_lines.append("print '(2ES26.17E3)', u_v, s_v")
driver_lines.append("endprogram test_custom_adr\n")

with tempfile.TemporaryDirectory() as tmp:
    src_f = Path(tmp) / "driver.F90"
    exe_f = Path(tmp) / "driver"
    src_f.write_text("\n".join(driver_lines), encoding="utf-8")
    subprocess.run([gfc, "-std=f2018", "-O2", "-Wall", "-Wextra", "-Werror", str(src_f), "-o", str(exe_f)], check=True)
    out = subprocess.run([str(exe_f)], capture_output=True, text=True, check=True, env=dict(os.environ)).stdout

max_err = 0.0
for (px, py, pz, pt), line in zip(pts, out.strip().splitlines(), strict=True):
    uf_s, sf_s = line.split()
    um, sm = fn_mp(mp.mpf(str(px)), mp.mpf(str(py)), mp.mpf(str(pz)), mp.mpf(str(pt)))
    max_err = max(max_err, abs(float(uf_s) - float(um)), abs(float(sf_s) - float(sm)))

print(f"CSE temporaries emitted & kind audit ok : True ({len(temps)} temporaries)")
print(f"gfortran -Wall -Werror vs 50-digit mpmath: max_err < 1e-15 is {max_err < 1.0e-15}")
# endregion custom_codegen
