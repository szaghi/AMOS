"""Tests for Comparator seal anti-gaming rules, all 5 tamper modes, and T1/T2 certificate emission."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from amos_vv.adam_io import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.cli import main as amos_cli_main
from amos_vv.exceptions import GateSealError
from amos_vv.harness import evaluate_gate, load_gate_spec, verify_comparator_seal
from amos_vv.observables.norms import _planted_field_generator

REPO_ROOT = Path(__file__).resolve().parents[2]


def _init_sealed_git_repo(repo_dir: Path) -> Path:
    """Create a clean committed temporary git mirror of `python/gates/` and `python/vault/` for seal tests."""
    gates_dst = repo_dir / "python" / "gates" / "flume"
    vault_dst = repo_dir / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed"
    gates_dst.mkdir(parents=True, exist_ok=True)
    vault_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "python" / "gates" / "flume" / "mms_ns_periodic_v1.toml",
        gates_dst / "mms_ns_periodic_v1.toml",
    )
    for fname in ("manifest.toml", "data.h5"):
        shutil.copy2(REPO_ROOT / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed" / fname, vault_dst / fname)

    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@amos.local"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "AMOS Test"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "--no-gpg-sign", "-m", "seal"], check=True)
    return gates_dst / "mms_ns_periodic_v1.toml"


def _build_3grid_runs(work_dir: Path) -> list[Path]:
    """Build a 3-grid (`N = 6, 8, 12`) 64-block 2-level AMR ladder for `V1` gate certification."""
    blocks = build_synthetic_2level_octree_64()
    planter = _planted_field_generator(skin_cells=2, radius=0.22)
    run_dirs: list[Path] = []
    for n_cells in (6, 8, 12):
        rdir = work_dir / f"run_n{n_cells}"
        write_synthetic_adam_run(rdir, blocks, cells_per_axis=n_cells, field_fn=planter, n_ranks=1)
        run_dirs.append(rdir)
    return run_dirs


def test_clean_3grid_v1_emits_t2_certificate_and_unsealed_t1(tmp_path: Path) -> None:
    """Verify a clean git repo + 3-grid `V1` ladder emits a `T2` PASS certificate with `0 skipped`."""
    sealed_repo = tmp_path / "amos_repo"
    spec_path = _init_sealed_git_repo(sealed_repo)
    runs = _build_3grid_runs(tmp_path / "runs")

    cert_json = tmp_path / "out" / "cert.json"
    cert_md = tmp_path / "out" / "cert.md"
    rc = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            "flume/mms_ns_periodic_v1",
            "--runs",
            *[str(r) for r in runs],
            "--require-sealed",
            "--cert-json",
            str(cert_json),
            "--cert-md",
            str(cert_md),
        ]
    )
    assert rc == 0
    payload = json.loads(cert_json.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["claim_tier"] == "T2"
    assert payload["sealed"] is True
    assert payload["git_clean"] is True
    assert payload["expected_assertions"] == 3
    assert payload["passed_assertions"] == 3
    assert payload["skipped_assertions"] == 0
    md_text = cert_md.read_text(encoding="utf-8")
    assert "`T2`" in md_text
    assert "## Mandatory Scope Exclusions" in md_text

    # Unsealed --local-spec stamps T1 (UNSEALED_LOCAL_SPEC)
    local_copy = tmp_path / "local_gate.toml"
    shutil.copy2(spec_path, local_copy)
    cert_t1 = evaluate_gate(
        amos_repo=sealed_repo,
        spec=load_gate_spec(local_copy),
        run_dirs=runs,
        require_sealed=False,
        local_spec=True,
    )
    assert cert_t1.claim_tier == "T1 (UNSEALED_LOCAL_SPEC)"
    assert cert_t1.verdict == "PASS"


def test_all_five_comparator_tamper_modes_exit_code_2(tmp_path: Path) -> None:
    """Verify all 5 mandatory tamper modes raise `GateSealError` and return CLI exit code 2."""
    sealed_repo = tmp_path / "amos_repo"
    spec_path = _init_sealed_git_repo(sealed_repo)
    runs = _build_3grid_runs(tmp_path / "runs")

    # Tamper Mode 1: Dirty git working tree under --require-sealed (e.g. rogue untracked conftest.py)
    rogue = sealed_repo / "rogue_conftest.py"
    rogue.write_text("# skip hook\n", encoding="utf-8")
    with pytest.raises(GateSealError, match="dirty"):
        verify_comparator_seal(sealed_repo, spec_path, require_sealed=True, local_spec=False)
    rc1 = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            str(spec_path),
            "--runs",
            *[str(r) for r in runs],
            "--require-sealed",
        ]
    )
    assert rc1 == 2
    rogue.unlink()

    # Tamper Mode 2: Skipped / disabled assertion in spec
    skipped_toml = tmp_path / "skipped.toml"
    skipped_toml.write_text(
        spec_path.read_text(encoding="utf-8") + "\n# tamper\n",
        encoding="utf-8",
    )
    skipped_text = spec_path.read_text(encoding="utf-8").replace(
        'name = "ib_skin_second_order_l2"',
        'name = "ib_skin_second_order_l2"\nskip = true',
    )
    skipped_toml.write_text(skipped_text, encoding="utf-8")
    with pytest.raises(GateSealError, match="skipped/disabled"):
        load_gate_spec(skipped_toml)
    rc2 = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            str(skipped_toml),
            "--local-spec",
            "--runs",
            *[str(r) for r in runs],
        ]
    )
    assert rc2 == 2

    # Tamper Mode 3: Assertion count mismatch (expected_assertions != len(assertions))
    mismatch_toml = tmp_path / "mismatch.toml"
    mismatch_toml.write_text(
        spec_path.read_text(encoding="utf-8").replace("expected_assertions = 3", "expected_assertions = 4"),
        encoding="utf-8",
    )
    with pytest.raises(GateSealError, match="count mismatch"):
        load_gate_spec(mismatch_toml)
    rc3 = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            str(mismatch_toml),
            "--local-spec",
            "--runs",
            *[str(r) for r in runs],
        ]
    )
    assert rc3 == 2

    # Tamper Mode 4: --local-spec combined with --require-sealed
    local_toml = tmp_path / "external.toml"
    shutil.copy2(spec_path, local_toml)
    with pytest.raises(GateSealError, match="--local-spec cannot be combined with --require-sealed"):
        verify_comparator_seal(sealed_repo, local_toml, require_sealed=True, local_spec=True)
    rc4 = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            str(local_toml),
            "--local-spec",
            "--require-sealed",
            "--runs",
            *[str(r) for r in runs],
        ]
    )
    assert rc4 == 2

    # Tamper Mode 5: Undeclared `delta_model` on a `V3` physical validation gate
    v3_bad_toml = tmp_path / "v3_no_delta.toml"
    v3_bad_toml.write_text(
        spec_path.read_text(encoding="utf-8").replace('tier_kind = "V1"', 'tier_kind = "V3"'),
        encoding="utf-8",
    )
    with pytest.raises(GateSealError, match="delta_model"):
        load_gate_spec(v3_bad_toml)
    rc5 = amos_cli_main(
        [
            "--amos-repo",
            str(sealed_repo),
            "verify",
            "--spec",
            str(v3_bad_toml),
            "--local-spec",
            "--runs",
            *[str(r) for r in runs],
        ]
    )
    assert rc5 == 2

    # Also verify missing scope_exclusions is rejected
    no_scope_toml = tmp_path / "no_scope.toml"
    no_scope_toml.write_text(
        "\n".join(
            [
                "[gate]",
                'id = "flume.bad"',
                'tier_kind = "V0"',
                'application = "flume"',
                "expected_assertions = 1",
                "scope_exclusions = []",
                "[[assertions]]",
                'name = "a1"',
                'kind = "zone_bound"',
                'zone = "bulk"',
                'field = "u"',
                "max_error = 1.0",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(GateSealError, match="scope_exclusions"):
        load_gate_spec(no_scope_toml)


def test_v0_v2_v3_assertion_runners_and_self_test_cli(tmp_path: Path) -> None:
    """Exercise `zone_bound`, `rank_invariance`, `history_drift`, `vault_observable`, and `amos self-test`."""
    sealed_repo = tmp_path / "amos_repo"
    _init_sealed_git_repo(sealed_repo)

    blocks = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 0)]

    def rho_field(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _d: np.ndarray, _l: int) -> dict[str, np.ndarray]:
        xi, eta, ze = 2.0 * np.pi * xx, 2.0 * np.pi * yy, 2.0 * np.pi * zz
        rho = 1.0 + 0.1 * (0.5 * np.sin(xi) + (1.0 / 3.0) * np.cos(eta) + 0.25 * np.sin(xi + eta + ze))
        return {"rho": rho}

    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    write_synthetic_adam_run(
        r1, blocks, cells_per_axis=8, field_fn=rho_field, n_ranks=1, emin=(0.0, 0.0, 0.0), emax=(1.0, 1.0, 1.0)
    )
    write_synthetic_adam_run(
        r2, blocks, cells_per_axis=8, field_fn=rho_field, n_ranks=2, emin=(0.0, 0.0, 0.0), emax=(1.0, 1.0, 1.0)
    )
    (r2 / "synth-energy_history.dat").write_text("# time\n# E\n0.0 2.5\n0.1 2.500000000000001\n", encoding="utf-8")

    v3_toml = sealed_repo / "python" / "gates" / "flume" / "multi_checks_v3.toml"
    v3_toml.write_text(
        "\n".join(
            [
                "[gate]",
                'id = "flume.multi_checks_v3"',
                'tier_kind = "V3"',
                'application = "flume"',
                "expected_assertions = 4",
                "delta_model = 1.0e-4",
                'scope_exclusions = ["Periodic box only."]',
                "[[assertions]]",
                'name = "rho_bound"',
                'kind = "zone_bound"',
                'zone = "bulk"',
                'field = "rho"',
                'exact_oracle = "mms_ns_periodic_rho"',
                "max_error = 1.0e-12",
                "[[assertions]]",
                'name = "rank_inv"',
                'kind = "rank_invariance"',
                'field = "rho"',
                'exact_oracle = "mms_ns_periodic_rho"',
                "tolerance = 1.0e-15",
                "[[assertions]]",
                'name = "energy_drift"',
                'kind = "history_drift"',
                'history_suffix = "energy_history.dat"',
                'column = "E"',
                "max_drift = 1.0e-12",
                "[[assertions]]",
                'name = "mean_rho_vault"',
                'kind = "vault_observable"',
                'vault_pack = "orthogonal/ns_periodic_mms_seed"',
                'dataset = "mean_rho"',
                'field = "rho"',
                'reduction = "mean"',
                "tolerance = 1.0e-12",
                "",
            ]
        ),
        encoding="utf-8",
    )

    cert = evaluate_gate(
        amos_repo=sealed_repo,
        spec=load_gate_spec(v3_toml),
        run_dirs=[r1, r2],
        require_sealed=False,
    )
    assert cert.verdict == "PASS"
    assert cert.claim_tier == "T1 (DIRTY_WORKTREE)"
    assert cert.delta_model == pytest.approx(1.0e-4)

    assert amos_cli_main(["self-test", "--all"]) == 0


def test_schema_and_seal_edge_error_branches(tmp_path: Path) -> None:
    """Verify schema and git-seal validation error paths fail fast with `GateSealError`."""
    sealed_repo = tmp_path / "amos_repo"
    spec_path = _init_sealed_git_repo(sealed_repo)

    # Clean repo without --require-sealed -> T1 (UNSEALED_RUN)
    prov_clean = verify_comparator_seal(sealed_repo, spec_path, require_sealed=False, local_spec=False)
    assert prov_clean.claim_tier == "T1 (UNSEALED_RUN)"

    # Spec outside python/gates/ without --local-spec
    ext_spec = tmp_path / "outside.toml"
    shutil.copy2(spec_path, ext_spec)
    with pytest.raises(GateSealError, match="outside canonical"):
        verify_comparator_seal(sealed_repo, ext_spec, require_sealed=False, local_spec=False)

    # Non-git directory
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    with pytest.raises(GateSealError, match="Unable to inspect git seal"):
        verify_comparator_seal(non_git, ext_spec, require_sealed=False, local_spec=True)

    # Missing file and malformed TOML
    with pytest.raises(GateSealError, match="not found"):
        load_gate_spec(tmp_path / "missing.toml")

    bad_syntax = tmp_path / "bad_syntax.toml"
    bad_syntax.write_text("[gate\nbroken =", encoding="utf-8")
    with pytest.raises(GateSealError, match="Malformed TOML"):
        load_gate_spec(bad_syntax)

    cases = [
        (r"missing required \[gate\]", 'title = "x"\n'),
        ("id must be a non-empty", '[gate]\nid = ""\n'),
        ("tier_kind", '[gate]\nid = "a"\ntier_kind = "V9"\n'),
        ("application", '[gate]\nid = "a"\ntier_kind = "V0"\napplication = "other"\n'),
        ("expected_assertions", '[gate]\nid = "a"\ntier_kind = "V0"\napplication = "flume"\n'),
        (
            "delta_model",
            '[gate]\nid = "a"\ntier_kind = "V3"\napplication = "flume"\n'
            'expected_assertions = 1\ndelta_model = -0.1\nscope_exclusions = ["ok"]\n',
        ),
        (
            "assertions",
            '[gate]\nid = "a"\ntier_kind = "V0"\napplication = "flume"\n'
            'expected_assertions = 1\nscope_exclusions = ["ok"]\n',
        ),
        (
            "kind=",
            '[gate]\nid = "a"\ntier_kind = "V0"\napplication = "flume"\n'
            'expected_assertions = 1\nscope_exclusions = ["ok"]\n[[assertions]]\nname = "x"\nkind = "unknown"\n',
        ),
    ]
    for idx, (pattern, text) in enumerate(cases):
        p = tmp_path / f"case_{idx}.toml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(GateSealError, match=pattern):
            load_gate_spec(p)
