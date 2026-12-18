"""Deterministic SymPy/SciPy to pure device-callable Fortran (.F90) code generation."""

from __future__ import annotations

from amos_vv.codegen.fortran_emitter import (
    audit_fortran_source,
    cse_fortran_block,
    emit_real_literal,
    expr_to_fortran,
    wrap_fortran_assignment,
)
from amos_vv.codegen.mms_mhd import (
    MhdMmsParams,
    eval_mms_mhd_mpmath,
    render_mms_mhd_module,
)
from amos_vv.codegen.mms_ns_ib import (
    NsIbParams,
    eval_mms_ns_ib_mpmath,
    exact_sphere_loads_python,
    render_mms_ns_ib_module,
)
from amos_vv.codegen.mms_ns_periodic import (
    eval_mms_ns_periodic_mpmath,
    render_mms_ns_periodic_module,
)
from amos_vv.codegen.registry import check_or_write_all, registered_targets

__all__ = [
    "MhdMmsParams",
    "NsIbParams",
    "audit_fortran_source",
    "check_or_write_all",
    "cse_fortran_block",
    "emit_real_literal",
    "eval_mms_mhd_mpmath",
    "eval_mms_ns_ib_mpmath",
    "eval_mms_ns_periodic_mpmath",
    "exact_sphere_loads_python",
    "expr_to_fortran",
    "registered_targets",
    "render_mms_mhd_module",
    "render_mms_ns_ib_module",
    "render_mms_ns_periodic_module",
    "wrap_fortran_assignment",
]
