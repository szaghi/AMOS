"""Seed sanity tests for the amos_vv package and exception hierarchy."""

from __future__ import annotations

import tomllib
from pathlib import Path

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
    """Verify Fortran and Python package version manifests stay in lockstep."""
    repo_root = Path(__file__).resolve().parents[2]
    root_ver = (repo_root / "VERSION").read_text(encoding="utf-8").strip().lstrip("v")
    fpm_ver = tomllib.loads((repo_root / "fpm.toml").read_text(encoding="utf-8"))["version"]
    py_ver = tomllib.loads((repo_root / "python" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert amos_vv.__version__ == root_ver
    assert fpm_ver == root_ver
    assert py_ver == root_ver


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
