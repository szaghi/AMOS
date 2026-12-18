#!/usr/bin/env python3
"""Deterministic theme-aware (`-light.png` / `-dark.png`) verification figure generator for AMOS docs."""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch, Rectangle
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_SRC = REPO_ROOT / "python" / "src"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from amos_vv.adam_io.octree import AdamRun  # noqa: E402
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run  # noqa: E402
from amos_vv.adam_io.zones import classify_snapshot_zones  # noqa: E402
from amos_vv.observables.norms import (  # noqa: E402
    _analytic_field,
    _planted_field_generator,
    _sphere_phi,
    compute_zone_norms,
)

PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#eaebed",
        "panel": "#f4f5f6",
        "ink": "#151515",
        "muted": "#525355",
        "grid": "#9fa3a7",
        "bulk": "#007268",
        "seam": "#b85c00",
        "ib": "#9e1f3b",
        "bc": "#4f5b78",
        "solid": "#c9ccce",
        "global": "#151515",
    },
    "dark": {
        "bg": "#0e1116",
        "panel": "#141820",
        "ink": "#e8ecf0",
        "muted": "#a9b1bb",
        "grid": "#4a5360",
        "bulk": "#45e3c8",
        "seam": "#f59f3d",
        "ib": "#f26b8a",
        "bc": "#8fa4d4",
        "solid": "#262c36",
        "global": "#e8ecf0",
    },
}


def _save_deterministic_png(fig: plt.Figure) -> bytes:
    """Render a Matplotlib figure into deterministic metadata-free PNG bytes."""
    raw_buf = io.BytesIO()
    fig.savefig(raw_buf, format="png", dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    raw_buf.seek(0)
    with Image.open(raw_buf) as img:
        rgb = img.convert("RGBA")
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="PNG", optimize=False, compress_level=9)
        return out_buf.getvalue()


def _render_zone_masks_theme(theme: str) -> bytes:
    """Render the two-panel `zone-masks` figure for `theme` (`light` or `dark`)."""
    pal = PALETTES[theme]
    blocks_spec = build_synthetic_2level_octree_64()
    planter = _planted_field_generator(skin_cells=2, radius=0.22)

    resolutions = (8, 12, 16)
    hs = np.array([1.0 / float(n) for n in resolutions], dtype=np.float64)
    errs: dict[str, list[float]] = {"all_fluid": [], "bulk": [], "amr_2to1_skin": [], "ib_skin": []}

    with tempfile.TemporaryDirectory(prefix="amos_fig_zones_") as tmp_str:
        tmp = Path(tmp_str)
        snap_mid = None
        masks_mid = None
        for n_cells in resolutions:
            rdir = tmp / f"n{n_cells}"
            write_synthetic_adam_run(rdir, blocks_spec, cells_per_axis=n_cells, field_fn=planter, n_ranks=1)
            snap = AdamRun(rdir).load_step(100)
            zmasks = classify_snapshot_zones(snap, skin_cells=2, levelset_fn=_sphere_phi)
            znorms = compute_zone_norms(snap, zmasks, field_name="u", exact=_analytic_field)
            for key in errs:
                errs[key].append(znorms[key].l2)
            if n_cells == 8:
                snap_mid = snap
                masks_mid = zmasks

        assert snap_mid is not None and masks_mid is not None

        plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
        fig, (ax_map, ax_conv) = plt.subplots(1, 2, figsize=(11.4, 5.0), facecolor=pal["bg"])

        # Left panel: equatorial z = 0+ slice of the 64-block 2-level AMR octree
        ax_map.set_facecolor(pal["panel"])
        zone_colors = {
            "solid": pal["solid"],
            "bulk": pal["bulk"],
            "amr_2to1_skin": pal["seam"],
            "ib_skin": pal["ib"],
            "bc_skin": pal["bc"],
        }

        for blk, bmask in zip(snap_mid.blocks, masks_mid.per_block, strict=True):
            _, _, zc = blk.cell_centers_1d()
            # Pick slab immediately above z = 0 (`zc in (0, 0.2)`)
            k_candidates = np.where((zc >= 0.0) & (zc < 0.5 * blk.dxyz[2] + 1.0e-9))[0]
            if k_candidates.size == 0:
                continue
            k_idx = int(k_candidates[0])
            ni, nj, _ = blk.shape
            dx, dy = float(blk.dxyz[0]), float(blk.dxyz[1])
            for i in range(ni):
                x0 = float(blk.origin[0]) + i * dx
                for j in range(nj):
                    y0 = float(blk.origin[1]) + j * dy
                    if not bmask.fluid[i, j, k_idx]:
                        cname = "solid"
                        alpha = 0.85
                    elif bmask.ib_skin[i, j, k_idx]:
                        cname = "ib_skin"
                        alpha = 0.88
                    elif bmask.bc_skin[i, j, k_idx]:
                        cname = "bc_skin"
                        alpha = 0.78
                    elif bmask.amr_2to1_skin[i, j, k_idx]:
                        cname = "amr_2to1_skin"
                        alpha = 0.85
                    else:
                        cname = "bulk"
                        alpha = 0.30
                    ax_map.add_patch(
                        Rectangle((x0, y0), dx, dy, facecolor=zone_colors[cname], edgecolor="none", alpha=alpha)
                    )
            ax_map.add_patch(
                Rectangle(
                    (float(blk.origin[0]), float(blk.origin[1])),
                    ni * dx,
                    nj * dy,
                    fill=False,
                    edgecolor=pal["ink"],
                    linewidth=0.85,
                    alpha=0.65,
                )
            )

        ax_map.add_patch(Circle((0.0, 0.0), 0.22, fill=False, edgecolor=pal["ink"], linewidth=1.6, linestyle="--"))
        ax_map.set_xlim(-1.5, 1.5)
        ax_map.set_ylim(-1.5, 1.5)
        ax_map.set_aspect("equal")
        ax_map.set_title("Equatorial z = 0+ AMR Zone Partition (64 blocks)", color=pal["ink"], fontsize=11, pad=10)
        ax_map.set_xlabel("x", color=pal["ink"], fontsize=10)
        ax_map.set_ylabel("y", color=pal["ink"], fontsize=10)
        ax_map.tick_params(colors=pal["muted"], labelsize=8.5)
        legend_handles = [
            Patch(facecolor=pal["bulk"], alpha=0.55, label="bulk (O(h^5))"),
            Patch(facecolor=pal["seam"], alpha=0.85, label="amr_2to1_skin (O(h^2))"),
            Patch(facecolor=pal["ib"], alpha=0.88, label="ib_skin (O(h^2))"),
            Patch(facecolor=pal["bc"], alpha=0.78, label="bc_skin (O(h^3))"),
            Patch(facecolor=pal["solid"], alpha=0.85, label="solid (phi < 0)"),
        ]
        leg1 = ax_map.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=7.8,
            facecolor=pal["panel"],
            edgecolor=pal["grid"],
            labelcolor=pal["ink"],
        )
        leg1.get_frame().set_alpha(0.94)

        # Right panel: log-log zone-split L2 convergence vs contaminated unsplit global L2
        ax_conv.set_facecolor(pal["panel"])
        series = [
            ("bulk", pal["bulk"], "o-", "bulk (p_obs = 5.00)"),
            ("amr_2to1_skin", pal["seam"], "s-", "amr_2to1_skin (p_obs = 2.00)"),
            ("ib_skin", pal["ib"], "^-", "ib_skin (p_obs = 2.00)"),
            ("all_fluid", pal["global"], "d--", "unsplit global L2 (p_obs = 2.51)"),
        ]
        for key, color, style, label in series:
            ax_conv.loglog(hs, errs[key], style, color=color, linewidth=2.0, markersize=6.0, label=label)

        ax_conv.invert_xaxis()
        ax_conv.set_xticks(hs)
        ax_conv.set_xticklabels(["1/8", "1/12", "1/16"])
        ax_conv.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax_conv.grid(True, which="both", color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
        ax_conv.set_title("Zone-Split vs Unsplit Global L2 Convergence", color=pal["ink"], fontsize=11, pad=10)
        ax_conv.set_xlabel("Root cell spacing h_0 (finer ->)", color=pal["ink"], fontsize=10)
        ax_conv.set_ylabel("Volume-weighted L2 error", color=pal["ink"], fontsize=10)
        ax_conv.tick_params(which="both", colors=pal["muted"], labelsize=8.5)
        leg2 = ax_conv.legend(
            loc="lower left",
            fontsize=8.2,
            facecolor=pal["panel"],
            edgecolor=pal["grid"],
            labelcolor=pal["ink"],
        )
        leg2.get_frame().set_alpha(0.94)

        fig.tight_layout()
        return _save_deterministic_png(fig)


def generate_zone_masks(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `zone-masks-light.png` and `zone-masks-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"zone-masks-{theme}.png"
        png_bytes = _render_zone_masks_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


FIGURES = {
    "zone-masks": generate_zone_masks,
}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python/scripts/make_doc_figures.py`."""
    parser = argparse.ArgumentParser(description="Generate or check AMOS documentation verification figures.")
    parser.add_argument(
        "--only",
        choices=sorted(FIGURES),
        default=None,
        help="Generate only the named figure group (default: all registered figure groups).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exactness against committed PNGs without writing.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "public" / "verification",
        help="Output directory for generated verification PNG pairs.",
    )
    args = parser.parse_args(argv)

    selected = [args.only] if args.only is not None else sorted(FIGURES)
    try:
        for name in selected:
            files = FIGURES[name](out_dir=args.out_dir.resolve(), check_only=args.check)
            verb = "verified" if args.check else "wrote"
            print(f"make_doc_figures: {verb} {name} ({', '.join(files)})")
    except RuntimeError as exc:
        print(f"make_doc_figures: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
