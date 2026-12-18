"""Typed exception hierarchy for AMOS Python Truth and Harness."""

from __future__ import annotations


class AmosError(Exception):
    """Base exception for all AMOS Python Truth and V&V harness errors."""


class GateSealError(AmosError):
    """Raised when Comparator seal preconditions fail (dirty tree, skipped tests, unsealed spec)."""


class VaultAuditError(AmosError):
    """Raised when a reference vault pack fails schema, checksum, or physics consistency checks."""


class ObservableSelfTestError(AmosError):
    """Raised when an observable operator fails its analytical 2-level AMR self-test."""


class CodegenParityError(AmosError):
    """Raised when generated Fortran Truth diverges from Python Truth above tolerance."""
