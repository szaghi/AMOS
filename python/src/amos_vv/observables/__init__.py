"""Self-tested quantitative AMR/forest observable operators for AMOS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from amos_vv.observables.norms import (
        NormsSelfTestReport,
        ZoneNormResult,
        compute_zone_convergence,
        compute_zone_norms,
        neumaier_sum,
        observed_order,
        run_norms_self_test,
    )

__all__ = [
    "NormsSelfTestReport",
    "ZoneNormResult",
    "compute_zone_convergence",
    "compute_zone_norms",
    "neumaier_sum",
    "observed_order",
    "run_norms_self_test",
]


def __getattr__(name: str) -> Any:
    """Lazy re-export of `norms` symbols so `python -m amos_vv.observables.norms` runs warning-free."""
    if name in __all__:
        from amos_vv.observables import norms

        return getattr(norms, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
