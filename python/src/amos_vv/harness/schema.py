"""V0-V3 TOML gate specification parser and anti-gaming schema validator."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from amos_vv.exceptions import GateSealError

if TYPE_CHECKING:
    from pathlib import Path

VALID_TIER_KINDS = frozenset({"V0", "V1", "V2", "V3"})
VALID_ASSERTION_KINDS = frozenset({"zone_order", "zone_bound", "rank_invariance", "history_drift", "vault_observable"})


@dataclass(frozen=True)
class AssertionSpec:
    """One frozen behavioural assertion inside a V0-V3 gate specification."""

    name: str
    kind: str
    params: dict[str, Any]


@dataclass(frozen=True)
class GateSpec:
    """Parsed and schema-validated V0-V3 gate specification."""

    spec_path: Path
    spec_sha256: str
    gate_id: str
    title: str
    tier_kind: str
    application: str
    expected_assertions: int
    skin_cells: int
    levelset_field: str | None
    delta_model: float | None
    scope_exclusions: tuple[str, ...]
    escape_hatches_forbidden: tuple[str, ...]
    assertions: tuple[AssertionSpec, ...]


def load_gate_spec(spec_path: Path) -> GateSpec:
    """Load and validate a V0-V3 gate TOML specification.

    Enforces `ai-research-verification` statement-fidelity invariants at parse time:
    - `expected_assertions >= 1` and `len(assertions) == expected_assertions`;
    - zero assertions marked `skip = true` or `enabled = false` (`GateSealError`);
    - non-empty `scope_exclusions` list (`GateSealError`);
    - explicit positive or zero-bounded `delta_model` declared on every `V3` physical-validation gate (`GateSealError`).

    Raises
    ------
    GateSealError
        If the TOML file is missing, malformed, or violates any Comparator contract rule.
    """
    if not spec_path.is_file():
        raise GateSealError(f"Gate specification file not found: {spec_path}")

    raw_bytes = spec_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise GateSealError(f"Malformed TOML gate specification {spec_path}: {exc}") from exc

    gate_tbl = doc.get("gate")
    if not isinstance(gate_tbl, dict):
        raise GateSealError(f"{spec_path}: missing required [gate] table")

    gate_id = str(gate_tbl.get("id", "")).strip()
    if not gate_id:
        raise GateSealError(f"{spec_path}: [gate] id must be a non-empty string")

    title = str(gate_tbl.get("title", gate_id)).strip()
    tier_kind = str(gate_tbl.get("tier_kind", "")).strip()
    if tier_kind not in VALID_TIER_KINDS:
        raise GateSealError(f"{spec_path}: [gate] tier_kind={tier_kind!r} must be one of {sorted(VALID_TIER_KINDS)}")

    application = str(gate_tbl.get("application", "")).strip().lower()
    if application not in {"flume", "prism", "amos"}:
        raise GateSealError(f"{spec_path}: [gate] application={application!r} must be 'flume', 'prism', or 'amos'")

    if "expected_assertions" not in gate_tbl or not isinstance(gate_tbl["expected_assertions"], int):
        raise GateSealError(f"{spec_path}: [gate] expected_assertions must be an explicit integer >= 1")
    expected_assertions = int(gate_tbl["expected_assertions"])
    if expected_assertions < 1:
        raise GateSealError(f"{spec_path}: expected_assertions={expected_assertions} must be >= 1")

    raw_exclusions = gate_tbl.get("scope_exclusions")
    if (
        not isinstance(raw_exclusions, list)
        or not raw_exclusions
        or not all(isinstance(s, str) and s.strip() for s in raw_exclusions)
    ):
        raise GateSealError(
            f"{spec_path}: [gate] scope_exclusions must be a non-empty list of scope notes "
            "(ai-research-verification Rule 4)"
        )
    scope_exclusions = tuple(s.strip() for s in raw_exclusions)

    raw_hatches = gate_tbl.get("escape_hatches_forbidden", ["CFL", "limiter", "tolerances", "MMS source"])
    if not isinstance(raw_hatches, list) or not all(isinstance(s, str) for s in raw_hatches):
        raise GateSealError(f"{spec_path}: escape_hatches_forbidden must be a list of strings")
    escape_hatches = tuple(s.strip() for s in raw_hatches if s.strip())

    delta_model: float | None = None
    if "delta_model" in gate_tbl:
        delta_model = float(gate_tbl["delta_model"])
        if delta_model < 0.0:
            raise GateSealError(f"{spec_path}: delta_model={delta_model} must be >= 0.0")

    if tier_kind == "V3" and delta_model is None:
        raise GateSealError(
            f"{spec_path}: V3 physical validation gate must explicitly declare `delta_model` "
            "(model discrepancy budget cannot be silently omitted)"
        )

    skin_cells = int(gate_tbl.get("skin_cells", 2))
    raw_ls = gate_tbl.get("levelset_field", "phi")
    levelset_field = str(raw_ls).strip() if raw_ls else None

    raw_assertions = doc.get("assertions")
    if not isinstance(raw_assertions, list) or not raw_assertions:
        raise GateSealError(f"{spec_path}: missing non-empty [[assertions]] array")

    parsed_assertions: list[AssertionSpec] = []
    for idx, item in enumerate(raw_assertions, start=1):
        if not isinstance(item, dict):
            raise GateSealError(f"{spec_path}: assertion #{idx} is not a table")
        if item.get("skip", False) is True or item.get("enabled", True) is False:
            raise GateSealError(
                f"{spec_path}: assertion #{idx} is marked skipped/disabled; Comparator forbids skipped checks"
            )
        name = str(item.get("name", f"assertion_{idx}")).strip()
        kind = str(item.get("kind", "")).strip()
        if kind not in VALID_ASSERTION_KINDS:
            raise GateSealError(
                f"{spec_path}: assertion {name!r} kind={kind!r} must be one of {sorted(VALID_ASSERTION_KINDS)}"
            )
        params = {k: v for k, v in item.items() if k not in {"name", "kind"}}
        parsed_assertions.append(AssertionSpec(name=name, kind=kind, params=params))

    if len(parsed_assertions) != expected_assertions:
        raise GateSealError(
            f"{spec_path}: assertion count mismatch: spec declares expected_assertions={expected_assertions}, "
            f"found {len(parsed_assertions)} [[assertions]] entries"
        )

    return GateSpec(
        spec_path=spec_path.resolve(),
        spec_sha256=sha256,
        gate_id=gate_id,
        title=title,
        tier_kind=tier_kind,
        application=application,
        expected_assertions=expected_assertions,
        skin_cells=skin_cells,
        levelset_field=levelset_field,
        delta_model=delta_model,
        scope_exclusions=scope_exclusions,
        escape_hatches_forbidden=escape_hatches,
        assertions=tuple(parsed_assertions),
    )
