"""Machine-readable JSON and Markdown provenance certificates for V0-V3 Comparator gates."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np

from amos_vv import __version__

if TYPE_CHECKING:
    from amos_vv.harness.runner import AssertionOutcome
    from amos_vv.harness.schema import GateSpec
    from amos_vv.harness.seal import SealProvenance


@dataclass(frozen=True)
class GateCertificate:
    """Complete provenance and assertion certificate emitted by `amos verify`."""

    amos_version: str
    gate_id: str
    title: str
    tier_kind: str
    application: str
    claim_tier: str
    verdict: str
    sealed: bool
    git_clean: bool
    local_spec: bool
    amos_commit: str
    spec_path: str
    spec_sha256: str
    expected_assertions: int
    passed_assertions: int
    failed_assertions: int
    skipped_assertions: int
    delta_model: float | None
    scope_exclusions: tuple[str, ...]
    escape_hatches_forbidden: tuple[str, ...]
    run_paths: tuple[str, ...]
    toolchain: dict[str, str]
    timestamp_utc: str
    outcomes: tuple[AssertionOutcome, ...]


def build_certificate(
    spec: GateSpec,
    seal: SealProvenance,
    run_paths: tuple[str, ...],
    outcomes: tuple[AssertionOutcome, ...],
) -> GateCertificate:
    """Assemble a `GateCertificate` from evaluated assertion outcomes and seal provenance."""
    n_pass = sum(1 for o in outcomes if o.passed)
    n_fail = sum(1 for o in outcomes if not o.passed)
    verdict = "PASS" if (n_fail == 0 and n_pass == spec.expected_assertions) else "FAIL"
    return GateCertificate(
        amos_version=__version__,
        gate_id=spec.gate_id,
        title=spec.title,
        tier_kind=spec.tier_kind,
        application=spec.application,
        claim_tier=seal.claim_tier,
        verdict=verdict,
        sealed=seal.sealed,
        git_clean=seal.git_clean,
        local_spec=seal.local_spec,
        amos_commit=seal.amos_commit,
        spec_path=str(spec.spec_path),
        spec_sha256=spec.spec_sha256,
        expected_assertions=spec.expected_assertions,
        passed_assertions=n_pass,
        failed_assertions=n_fail,
        skipped_assertions=0,
        delta_model=spec.delta_model,
        scope_exclusions=spec.scope_exclusions,
        escape_hatches_forbidden=spec.escape_hatches_forbidden,
        run_paths=run_paths,
        toolchain={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        timestamp_utc=datetime.now(UTC).isoformat(),
        outcomes=outcomes,
    )


def render_certificate_json(cert: GateCertificate) -> str:
    """Serialize `cert` to deterministic indented JSON."""
    payload = asdict(cert)
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_certificate_markdown(cert: GateCertificate) -> str:
    """Render `cert` as an inspectable Markdown V&V report."""
    lines: list[str] = [
        f"# AMOS Verification Certificate: `{cert.gate_id}`",
        "",
        f"- **Title:** {cert.title}",
        f"- **Gate Tier / Claim Tier:** `{cert.tier_kind}` / **`{cert.claim_tier}`**",
        f"- **Verdict:** **`{cert.verdict}`** "
        f"(`{cert.passed_assertions}/{cert.expected_assertions}` passed, `{cert.skipped_assertions}` skipped)",
        f"- **AMOS Commit:** `{cert.amos_commit}` (`git_clean={cert.git_clean}`, `sealed={cert.sealed}`)",
        f"- **Spec SHA-256:** `{cert.spec_sha256}`",
        f"- **Timestamp (UTC):** `{cert.timestamp_utc}`",
    ]
    if cert.delta_model is not None:
        lines.append(f"- **Declared Model Discrepancy (`Delta_model`):** `{cert.delta_model:.6e}`")

    lines.extend(
        [
            "",
            "## Assertions",
            "",
            "| # | Assertion | Kind | Measured | Threshold | Status |",
            "|---:|---|---|---:|---|---|",
        ]
    )
    for idx, out in enumerate(cert.outcomes, start=1):
        status = "PASS" if out.passed else "FAIL"
        lines.append(
            f"| {idx} | `{out.name}` | `{out.kind}` | `{out.measured:.6e}` | `{out.threshold_desc}` | **{status}** |"
        )

    lines.extend(["", "## Mandatory Scope Exclusions", ""])
    for note in cert.scope_exclusions:
        lines.append(f"- {note}")

    lines.extend(["", "## Forbidden Escape Hatches", ""])
    lines.append(", ".join(f"`{h}`" for h in cert.escape_hatches_forbidden))
    lines.append("")
    return "\n".join(lines)
