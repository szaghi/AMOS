"""Comparator repository git-cleanliness and sealed-specification verifier."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

from amos_vv.exceptions import GateSealError

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class SealProvenance:
    """Git and specification seal provenance recorded on every V0-V3 gate certificate."""

    amos_repo: Path
    amos_commit: str
    git_clean: bool
    sealed: bool
    local_spec: bool
    claim_tier: str


def _git_output(repo: Path, args: list[str]) -> str:
    """Run a read-only git query inside `repo` or raise `GateSealError`."""
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        stderr = res.stderr.strip() or "git command failed"
        raise GateSealError(f"Unable to inspect git seal in {repo}: {stderr}")
    return res.stdout


def verify_comparator_seal(
    amos_repo: Path,
    spec_path: Path,
    require_sealed: bool = False,
    local_spec: bool = False,
) -> SealProvenance:
    """Verify Comparator seal preconditions on `amos_repo` and `spec_path` (Decision D5).

    Rules:
    1. `--local-spec` combined with `--require-sealed` is unconditionally rejected (`GateSealError`).
    2. Without `--local-spec`, `spec_path` must reside under `<amos_repo>/python/gates/`.
    3. Under `--require-sealed`, `git status --porcelain` in `amos_repo` must be completely empty (zero modified,
       staged, or untracked files); on pass, stamps `claim_tier = "T2"`.
    4. Without `--require-sealed`, stamps `"T1 (UNSEALED_LOCAL_SPEC)"` when `local_spec=True`, `"T1 (DIRTY_WORKTREE)"`
       when `git status --porcelain` is non-empty, or `"T1 (UNSEALED_RUN)"` otherwise.

    Raises
    ------
    GateSealError
        If any Comparator seal precondition fails.
    """
    repo = amos_repo.resolve()
    resolved_spec = spec_path.resolve()

    if require_sealed and local_spec:
        raise GateSealError(
            "Comparator seal violation: --local-spec cannot be combined with --require-sealed "
            "(T2 certificates require a sealed specification inside python/gates/)"
        )

    canonical_gates_dir = (repo / "python" / "gates").resolve()
    if not local_spec:
        try:
            resolved_spec.relative_to(canonical_gates_dir)
        except ValueError as exc:
            raise GateSealError(
                f"Specification {resolved_spec} lies outside canonical {canonical_gates_dir}; "
                "pass --local-spec explicitly for unsealed T1 exploration"
            ) from exc

    porcelain = _git_output(repo, ["status", "--porcelain"]).strip()
    git_clean = porcelain == ""
    head_sha = _git_output(repo, ["rev-parse", "HEAD"]).strip()

    if require_sealed:
        if not git_clean:
            dirty_preview = "; ".join(ln.strip() for ln in porcelain.splitlines()[:8])
            raise GateSealError(
                f"Comparator seal violation: AMOS working tree is dirty ({dirty_preview}); "
                "--require-sealed demands an unmodified git repository"
            )
        return SealProvenance(
            amos_repo=repo,
            amos_commit=head_sha,
            git_clean=True,
            sealed=True,
            local_spec=False,
            claim_tier="T2",
        )

    if local_spec:
        tier = "T1 (UNSEALED_LOCAL_SPEC)"
    elif not git_clean:
        tier = "T1 (DIRTY_WORKTREE)"
    else:
        tier = "T1 (UNSEALED_RUN)"

    return SealProvenance(
        amos_repo=repo,
        amos_commit=head_sha,
        git_clean=git_clean,
        sealed=False,
        local_spec=local_spec,
        claim_tier=tier,
    )
