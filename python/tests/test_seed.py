"""Seed sanity tests for the amos_vv package and exception hierarchy."""

from __future__ import annotations

import pytest

import amos_vv
from amos_vv import (
    AmosError,
    CodegenParityError,
    GateSealError,
    ObservableSelfTestError,
    VaultAuditError,
)


def test_version_matches_root_seed() -> None:
    """Verify package version string matches the 0.1.0 repository seed."""
    assert amos_vv.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "exc_cls",
    [
        GateSealError,
        VaultAuditError,
        ObservableSelfTestError,
        CodegenParityError,
    ],
)
def test_exception_hierarchy(exc_cls: type[AmosError]) -> None:
    """Verify every domain exception inherits from AmosError."""
    err = exc_cls("diagnostic failure")
    assert isinstance(err, AmosError)
    assert str(err) == "diagnostic failure"
