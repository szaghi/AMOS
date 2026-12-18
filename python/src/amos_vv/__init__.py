"""AMOS Python Truth package seed.

Provides the symbolic code-generation engine, strict-FP64 orthogonal reference
solvers, physics-audited HDF5 vault tools, self-tested AMR observable operators,
and Comparator-sealed V0-V3 gate runner for AMOS.
"""

from __future__ import annotations

from amos_vv.exceptions import (
    AmosError,
    CodegenParityError,
    GateSealError,
    ObservableSelfTestError,
    VaultAuditError,
)

__version__ = "0.1.0"

__all__ = [
    "AmosError",
    "CodegenParityError",
    "GateSealError",
    "ObservableSelfTestError",
    "VaultAuditError",
    "__version__",
]
