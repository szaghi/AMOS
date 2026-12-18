"""Unified `amos` command-line interface (`verify`, `audit-vault`, `self-test`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from amos_vv.exceptions import AmosError, GateSealError, ObservableSelfTestError, VaultAuditError
from amos_vv.harness.certificates import render_certificate_json, render_certificate_markdown
from amos_vv.harness.runner import evaluate_gate
from amos_vv.harness.schema import load_gate_spec
from amos_vv.observables.em_spectral import run_em_spectral_self_test
from amos_vv.observables.ib_wake import run_ib_wake_self_test
from amos_vv.observables.norms import run_norms_self_test
from amos_vv.observables.pic_kinetics import run_pic_kinetics_self_test
from amos_vv.observables.turbulence_mhd import run_turbulence_mhd_self_test
from amos_vv.vault_audit.auditor import audit_all_packs

DEFAULT_AMOS_REPO = Path(__file__).resolve().parents[3]


def _resolve_spec_arg(amos_repo: Path, spec_arg: str, local_spec: bool) -> Path:
    """Resolve `--spec` either as a filesystem path or a relative slug under `python/gates/`."""
    cand = Path(spec_arg)
    if cand.is_file() or local_spec:
        return cand
    gates_root = amos_repo / "python" / "gates"
    with_ext = spec_arg if spec_arg.endswith(".toml") else f"{spec_arg}.toml"
    nested = gates_root / with_ext
    if nested.is_file():
        return nested
    return cand


def _cmd_verify(args: argparse.Namespace) -> int:
    """Execute `amos verify` returning `0` (PASS), `1` (FAIL), or `2` (`GateSealError`)."""
    amos_repo = Path(args.amos_repo).resolve()
    spec_path = _resolve_spec_arg(amos_repo, args.spec, local_spec=args.local_spec)
    try:
        spec = load_gate_spec(spec_path)
        cert = evaluate_gate(
            amos_repo=amos_repo,
            spec=spec,
            run_dirs=[Path(r) for r in args.runs],
            require_sealed=args.require_sealed,
            local_spec=args.local_spec,
            step=args.step,
        )
    except GateSealError as exc:
        print(f"amos verify: SEAL_ERROR: {exc}", file=sys.stderr)
        return 2
    except AmosError as exc:
        print(f"amos verify: ERROR: {exc}", file=sys.stderr)
        return 1

    if args.cert_json is not None:
        out_json = Path(args.cert_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(render_certificate_json(cert), encoding="utf-8")
    if args.cert_md is not None:
        out_md = Path(args.cert_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_certificate_markdown(cert), encoding="utf-8")

    print(
        f"amos verify: {cert.verdict} [{cert.tier_kind} -> {cert.claim_tier}] "
        f"gate={cert.gate_id} ({cert.passed_assertions}/{cert.expected_assertions} passed, "
        f"{cert.skipped_assertions} skipped)"
    )
    return 0 if cert.verdict == "PASS" else 1


def _cmd_audit_vault(args: argparse.Namespace) -> int:
    """Execute `amos audit-vault` returning `0` on clean audit or `1` on `VaultAuditError`."""
    amos_repo = Path(args.amos_repo).resolve()
    vault_root = Path(args.vault_root).resolve() if args.vault_root else (amos_repo / "python" / "vault")
    pack_id = None if args.all else args.pack
    try:
        reports = audit_all_packs(vault_root=vault_root, pack_id=pack_id)
    except VaultAuditError as exc:
        print(f"amos audit-vault: FAIL: {exc}", file=sys.stderr)
        return 1

    for rep in reports:
        print(
            f"amos audit-vault: ok {rep.category}/{rep.pack_id} "
            f"({rep.size_bytes / 1024.0:.1f} KB, {rep.dataset_count} datasets, "
            f"{rep.physics_checks_run} physics checks, u_ref={rep.u_ref:.2e})"
        )
    return 0


def _cmd_self_test(args: argparse.Namespace) -> int:
    """Execute `amos self-test` across registered AMR observable operators."""
    selected = ("norms", "ib_wake", "turbulence_mhd", "em_spectral", "pic_kinetics") if args.all else (args.operator,)
    try:
        for op_name in selected:
            if op_name == "norms":
                rep = run_norms_self_test()
                print(
                    f"amos self-test [norms]: ok "
                    f"(bulk={rep.p_obs_bulk_l2:.4f}, seam={rep.p_obs_seam_l2:.4f}, "
                    f"ib={rep.p_obs_ib_l2:.4f}, rank_diff={rep.max_rank_partition_diff:.2e})"
                )
            elif op_name == "ib_wake":
                ib_rep = run_ib_wake_self_test()
                print(
                    f"amos self-test [ib_wake]: ok "
                    f"(p_cdp={ib_rep.p_obs_cdp:.4f}, p_cdv={ib_rep.p_obs_cdv:.4f}, "
                    f"p_nu={ib_rep.p_obs_nu:.4f}, rank_diff={ib_rep.max_rank_partition_diff:.2e})"
                )
            elif op_name == "turbulence_mhd":
                tm_rep = run_turbulence_mhd_self_test()
                print(
                    f"amos self-test [turbulence_mhd]: ok "
                    f"(uni_min={min(tm_rep.p_obs_uniform.values()):.4f}, "
                    f"amr_min={min(tm_rep.p_obs_amr_2level.values()):.4f}, "
                    f"rank_diff={tm_rep.max_rank_partition_diff:.2e})"
                )
            elif op_name == "em_spectral":
                em_rep = run_em_spectral_self_test()
                print(
                    f"amos self-test [em_spectral]: ok "
                    f"(max_R={em_rep.max_r_error:.2e}, max_T={em_rep.max_t_error:.2e}, "
                    f"p_amr={em_rep.p_obs_amr_plane:.4f}, rank_diff={em_rep.max_rank_partition_diff:.2e})"
                )
            elif op_name == "pic_kinetics":
                pk_rep = run_pic_kinetics_self_test()
                print(
                    f"amos self-test [pic_kinetics]: ok "
                    f"(whistler={pk_rep.whistler_omega_error:.2e}, weibel={pk_rep.weibel_gamma_error:.2e}, "
                    f"p_mode={pk_rep.p_obs_amr_mode:.4f}, rank_diff={pk_rep.max_rank_partition_diff:.2e})"
                )
    except ObservableSelfTestError as exc:
        print(f"amos self-test: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level `amos` CLI argument parser."""
    parser = argparse.ArgumentParser(prog="amos", description="AMOS Comparator-sealed V&V harness and vault auditor.")
    parser.add_argument(
        "--amos-repo",
        type=Path,
        default=DEFAULT_AMOS_REPO,
        help="Path to the AMOS repository root.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Evaluate a V0-V3 gate specification and emit T1/T2 certificates.")
    p_ver.add_argument("--spec", required=True, help="Gate TOML path or slug under python/gates/ (e.g. flume/foo).")
    p_ver.add_argument("--runs", nargs="+", required=True, help="One or more ADAM run directories (coarse -> fine).")
    p_ver.add_argument("--step", type=int, default=None, help="Checkpoint step integer (default: latest).")
    p_ver.add_argument("--require-sealed", action="store_true", help="Enforce clean git tree and canonical gate path.")
    p_ver.add_argument("--local-spec", action="store_true", help="Allow unsealed external spec (stamps T1 only).")
    p_ver.add_argument("--cert-json", type=Path, default=None, help="Output path for JSON certificate.")
    p_ver.add_argument("--cert-md", type=Path, default=None, help="Output path for Markdown certificate.")

    p_aud = sub.add_parser("audit-vault", help="Audit reference vault packs (< 500 KB, SHA-256, physics checks).")
    grp_aud = p_aud.add_mutually_exclusive_group(required=True)
    grp_aud.add_argument("--all", action="store_true", help="Audit all packs in python/vault/.")
    grp_aud.add_argument("--pack", type=str, help="Audit a single pack id.")
    p_aud.add_argument("--vault-root", type=Path, default=None, help="Override vault root directory.")

    p_st = sub.add_parser("self-test", help="Run analytical 2-level AMR self-tests for observable operators.")
    grp_st = p_st.add_mutually_exclusive_group(required=True)
    grp_st.add_argument("--all", action="store_true", help="Run all observable self-tests.")
    grp_st.add_argument(
        "--operator",
        choices=("norms", "ib_wake", "turbulence_mhd", "em_spectral", "pic_kinetics"),
        help="Run a single operator self-test.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the `amos` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "audit-vault":
        return _cmd_audit_vault(args)
    return _cmd_self_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
