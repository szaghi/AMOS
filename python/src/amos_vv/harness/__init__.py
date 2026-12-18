"""Comparator-sealed V0-V3 gate specification, git-seal verifier, runner, and T1/T2 certificate emitter."""

from __future__ import annotations

from amos_vv.harness.certificates import GateCertificate, render_certificate_json, render_certificate_markdown
from amos_vv.harness.runner import AssertionOutcome, evaluate_gate
from amos_vv.harness.schema import AssertionSpec, GateSpec, load_gate_spec
from amos_vv.harness.seal import SealProvenance, verify_comparator_seal

__all__ = [
    "AssertionOutcome",
    "AssertionSpec",
    "GateCertificate",
    "GateSpec",
    "SealProvenance",
    "evaluate_gate",
    "load_gate_spec",
    "render_certificate_json",
    "render_certificate_markdown",
    "verify_comparator_seal",
]
