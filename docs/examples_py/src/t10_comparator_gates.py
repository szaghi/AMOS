"""Tutorial Chapter 10: Comparator-sealed V0-V3 gate certification (T2 vs T1) and tamper rejection (exit code 2)."""

from __future__ import annotations

# run t10_setup_and_verify python t10_comparator_gates.py
# run -s t10_tamper amos --amos-repo dirty verify --spec flume/mms_ns_periodic_v1 --runs r6 r8 r12 --require-sealed
# region comparator_verify
import json
import os
import shutil
import subprocess
from pathlib import Path

from amos_vv.adam_io import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.cli import main as amos_cli_main
from amos_vv.observables.norms import _planted_field_generator

repo_src = Path(os.environ.get("AMOS_REPO_ROOT", ".")).resolve()
work = Path.cwd()
sealed_repo = work / "sealed_repo"
gates_dst = sealed_repo / "python" / "gates" / "flume"
vault_dst = sealed_repo / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed"
gates_dst.mkdir(parents=True, exist_ok=True)
vault_dst.mkdir(parents=True, exist_ok=True)

shutil.copy2(repo_src / "python" / "gates" / "flume" / "mms_ns_periodic_v1.toml", gates_dst / "mms_ns_periodic_v1.toml")
for fname in ("manifest.toml", "data.h5"):
    shutil.copy2(repo_src / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed" / fname, vault_dst / fname)

git_env = {
    **os.environ,
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
}
subprocess.run(["git", "init", "-q", str(sealed_repo)], check=True, env=git_env)
subprocess.run(["git", "-C", str(sealed_repo), "config", "user.email", "vv@amos.local"], check=True, env=git_env)
subprocess.run(["git", "-C", str(sealed_repo), "config", "user.name", "AMOS Comparator"], check=True, env=git_env)
subprocess.run(["git", "-C", str(sealed_repo), "add", "."], check=True, env=git_env)
subprocess.run(
    ["git", "-C", str(sealed_repo), "commit", "-q", "--no-gpg-sign", "-m", "seal gate"],
    check=True,
    env=git_env,
)

blocks = build_synthetic_2level_octree_64()
planter = _planted_field_generator(skin_cells=2, radius=0.22)
run_paths: list[str] = []
for n_cells in (6, 8, 12):
    rdir = work / f"r{n_cells}"
    write_synthetic_adam_run(rdir, blocks, cells_per_axis=n_cells, field_fn=planter, n_ranks=1)
    run_paths.append(str(rdir))

cert_t2 = work / "cert_t2.json"
rc_t2 = amos_cli_main(
    [
        "--amos-repo",
        str(sealed_repo),
        "verify",
        "--spec",
        "flume/mms_ns_periodic_v1",
        "--runs",
        *run_paths,
        "--require-sealed",
        "--cert-json",
        str(cert_t2),
    ]
)

local_spec = work / "exploratory_gate.toml"
shutil.copy2(gates_dst / "mms_ns_periodic_v1.toml", local_spec)
cert_t1 = work / "cert_t1.json"
rc_t1 = amos_cli_main(
    [
        "--amos-repo",
        str(sealed_repo),
        "verify",
        "--spec",
        str(local_spec),
        "--local-spec",
        "--runs",
        *run_paths,
        "--cert-json",
        str(cert_t1),
    ]
)

p_t2 = json.loads(cert_t2.read_text(encoding="utf-8"))
p_t1 = json.loads(cert_t1.read_text(encoding="utf-8"))
print(
    f"sealed JSON certificate   : rc={rc_t2}, tier={p_t2['claim_tier']}, "
    f"passed={p_t2['passed_assertions']}/{p_t2['expected_assertions']}, skipped={p_t2['skipped_assertions']}"
)
print(f"unsealed --local-spec tier: rc={rc_t1}, tier={p_t1['claim_tier']}, sealed={p_t1['sealed']}")

# Prepare a dirty copy with an untracked file for the CLI tamper demonstration
tampered = work / "dirty"
shutil.copytree(sealed_repo, tampered)
(tampered / "rogue_conftest.py").write_text("# unauthorized hook\n", encoding="utf-8")
# endregion comparator_verify
