"""Parser for ADAM `*_history.dat` and `*-residuals.dat` diagnostic time series."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from amos_vv.exceptions import AmosError

if TYPE_CHECKING:
    from pathlib import Path

_QUOTED_RE = re.compile(r'"([^"]+)"')


def read_history_dat(path: Path) -> dict[str, np.ndarray]:
    """Parse an ADAM history or residuals `.dat` file into named `float64` column arrays.

    Supports all three ADAM header conventions (`adam_io_object.F90`):
    1. `VARIABLES="it" "time" "blocks_number" "rq1" ...`
    2. `%VARIABLES="it" "blocks_number" "time" ...`
    3. Multi-line `# col_name` comment headers (`charge_conservation_history.dat`).

    Parameters
    ----------
    path : Path
        Path to the `.dat` file.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping `{column_name: float64_1d_array}`.

    Raises
    ------
    AmosError
        If the file does not exist or column counts are inconsistent.
    """
    if not path.is_file():
        raise AmosError(f"History file not found: {path}")

    col_names: list[str] = []
    hash_headers: list[str] = []
    rows: list[list[float]] = []

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("%VARIABLES", "VARIABLES")):
            quoted = _QUOTED_RE.findall(line)
            if quoted:
                col_names = quoted
            continue
        if line.startswith("#"):
            token = line.lstrip("#").strip()
            if token and not rows:
                # Support either one `# col` per line or space-separated `# col1 col2 ...`
                parts = token.split()
                if len(parts) == 1:
                    hash_headers.append(parts[0])
                elif not hash_headers:
                    hash_headers.extend(parts)
            continue
        if line.startswith("%"):
            continue
        try:
            vals = [float(tok) for tok in line.split()]
        except ValueError as exc:
            raise AmosError(f"{path}:{lineno}: non-numeric history row {line!r}") from exc
        rows.append(vals)

    if not col_names and hash_headers:
        col_names = hash_headers

    if not rows:
        return {name: np.empty(0, dtype=np.float64) for name in col_names}

    n_cols = len(rows[0])
    for idx, row in enumerate(rows):
        if len(row) != n_cols:
            raise AmosError(f"{path}: row {idx + 1} has {len(row)} columns, expected {n_cols}")

    if not col_names:
        col_names = [f"col_{i + 1}" for i in range(n_cols)]
    elif len(col_names) != n_cols:
        raise AmosError(f"{path}: header defines {len(col_names)} columns ({col_names}), data has {n_cols}")

    mat = np.asarray(rows, dtype=np.float64)
    return {name: mat[:, idx].copy() for idx, name in enumerate(col_names)}
