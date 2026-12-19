"""Quickstart Python/CLI smoke example: observable self-tests and vault physics audit."""

from __future__ import annotations

# run t00_quickstart_cli amos self-test --operator norms && amos audit-vault --pack vlasov_landau_weibel
# run t00_quickstart_api python t00_quickstart_cli.py
# region audit_api
import os
from pathlib import Path

from amos_vv.observables.norms import run_norms_self_test
from amos_vv.vault_audit import audit_vault_pack

repo_root = Path(os.environ.get("AMOS_REPO_ROOT", "."))
report = run_norms_self_test()
pack_res = audit_vault_pack(repo_root / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel")
print(f"norms bulk order : {report.p_obs_bulk_l2:.2f} (rank diff {report.max_rank_partition_diff:.1e})")
print(
    f"vlasov pack      : {pack_res.pack_id} ({pack_res.physics_checks_run} checks, {pack_res.size_bytes // 1024} KiB)"
)
# endregion audit_api
