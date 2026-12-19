"""Cookbook Recipe 6: Deterministic catalog of all 6 Comparator seal and VaultAuditError refusal modes."""

from __future__ import annotations

# run c05_setup python c05_refusal_catalog.py
# run -s c05_r1_dirty amos --amos-repo dirty_r verify --spec flume/mms_ns_periodic_v1 --runs g6 g8 g12 --require-sealed
# run -s c05_r2_skip amos --amos-repo clean_r verify --spec skip.toml --local-spec --runs g6 g8 g12
# run -s c05_r3_count amos --amos-repo clean_r verify --spec cnt.toml --local-spec --runs g6 g8 g12
# run -s c05_r4_local_sealed amos --amos-repo clean_r verify --spec loc.toml --local-spec --require-sealed --runs g6
# run -s c05_r5_v3_delta amos --amos-repo clean_r verify --spec v3.toml --local-spec --runs g6 g8 g12
# run -s c05_r6_vault amos audit-vault --vault-root bad_vault --pack tampered_pack
# region refusal_setup
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

from amos_vv.adam_io import build_synthetic_2level_octree_64, write_synthetic_adam_run
from amos_vv.observables.norms import _planted_field_generator

repo_src = Path(os.environ.get("AMOS_REPO_ROOT", ".")).resolve()
base = Path.cwd()
clean = base / "clean_r"
gates_dst = clean / "python" / "gates" / "flume"
vault_dst = clean / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed"
gates_dst.mkdir(parents=True, exist_ok=True)
vault_dst.mkdir(parents=True, exist_ok=True)

src_spec = repo_src / "python" / "gates" / "flume" / "mms_ns_periodic_v1.toml"
shutil.copy2(src_spec, gates_dst / "mms_ns_periodic_v1.toml")
for fname in ("manifest.toml", "data.h5"):
    shutil.copy2(repo_src / "python" / "vault" / "orthogonal" / "ns_periodic_mms_seed" / fname, vault_dst / fname)

git_env = {**os.environ, "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"}
subprocess.run(["git", "init", "-q", str(clean)], check=True, env=git_env)
subprocess.run(["git", "-C", str(clean), "config", "user.email", "vv@amos.local"], check=True, env=git_env)
subprocess.run(["git", "-C", str(clean), "config", "user.name", "AMOS"], check=True, env=git_env)
subprocess.run(["git", "-C", str(clean), "add", "."], check=True, env=git_env)
subprocess.run(["git", "-C", str(clean), "commit", "-q", "--no-gpg-sign", "-m", "seal"], check=True, env=git_env)

blocks = build_synthetic_2level_octree_64()
planter = _planted_field_generator(skin_cells=2, radius=0.22)
for nc in (6, 8, 12):
    write_synthetic_adam_run(base / f"g{nc}", blocks, cells_per_axis=nc, field_fn=planter, n_ranks=1)

# 1. Dirty git tree under --require-sealed
dirty = base / "dirty_r"
shutil.copytree(clean, dirty)
(dirty / "untracked_patch.py").write_text("# local edit\n", encoding="utf-8")

# 2. Skipped assertion (skip = true)
spec_txt = src_spec.read_text(encoding="utf-8")
(base / "skip.toml").write_text(
    spec_txt.replace('name = "ib_skin_second_order_l2"', 'name = "ib_skin_second_order_l2"\nskip = true'),
    encoding="utf-8",
)

# 3. Assertion count mismatch (expected_assertions != len(assertions))
(base / "cnt.toml").write_text(
    spec_txt.replace("expected_assertions = 3", "expected_assertions = 5"),
    encoding="utf-8",
)

# 4. --local-spec combined with --require-sealed
shutil.copy2(src_spec, base / "loc.toml")

# 5. V3 validation gate missing explicit delta_model
(base / "v3.toml").write_text(
    spec_txt.replace('tier_kind = "V1"', 'tier_kind = "V3"'),
    encoding="utf-8",
)

# 6. Vault pack with non-FP64 (float32 downcast) dataset rejected by strict-FP64 audit
bad_pack = base / "bad_vault" / "external" / "tampered_pack"
bad_pack.mkdir(parents=True, exist_ok=True)
bad_h5 = bad_pack / "data.h5"
with h5py.File(bad_h5, "w") as h5:
    h5.create_dataset("cd", data=np.ones(4, dtype=np.float32), track_times=False)
sha_bad = hashlib.sha256(bad_h5.read_bytes()).hexdigest()
(bad_pack / "manifest.toml").write_text(
    "\n".join(
        [
            "[pack]",
            'id = "tampered_pack"',
            'category = "external"',
            'title = "Tampered Pack"',
            'citation = "Demo 2026"',
            "u_ref = 1.0e-3",
            "max_size_kb = 50.0",
            f'sha256_h5 = "{sha_bad}"',
            "[[physics_checks]]",
            'kind = "positive_definite"',
            'dataset = "cd"',
            "min_value = 0.0",
        ]
    ),
    encoding="utf-8",
)
print("prepared 6 deterministic refusal fixtures")
# endregion refusal_setup
