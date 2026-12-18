#!/usr/bin/env python3
"""Deterministic theme-aware (`-light.png` / `-dark.png`) verification figure generator for AMOS docs."""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch, Rectangle
from numpy.polynomial.legendre import leggauss
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_SRC = REPO_ROOT / "python" / "src"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from amos_vv.adam_io.octree import AdamRun  # noqa: E402
from amos_vv.adam_io.synthetic import build_synthetic_2level_octree_64, write_synthetic_adam_run  # noqa: E402
from amos_vv.adam_io.zones import classify_snapshot_zones  # noqa: E402
from amos_vv.codegen.mms_ns_ib import (  # noqa: E402
    VISC_SUTHERLAND,
    WALL_ISOTHERMAL,
    NsIbParams,
    exact_sphere_loads_python,
)
from amos_vv.exact.becker_mhd import (  # noqa: E402
    BECKER_MHD_CATALOG,
    solve_becker_mhd_shock,
)
from amos_vv.exact.cold_plasma_beams import (  # noqa: E402
    PIC_COLD_TWO_STREAM,
    PIC_COLD_WEIBEL,
    PIC_COLD_WHISTLER,
    PicColdParams,
    solve_two_stream_gamma,
    solve_weibel_gamma,
    solve_whistler_omega,
    whistler_particle_python,
    whistler_state_python,
)
from amos_vv.exact.compressible_bl import (  # noqa: E402
    BL_PRESET_CATALOG,
    GAMMA_BL,
    eval_piecewise_clenshaw_python,
    solve_compressible_bl_bvp,
)
from amos_vv.exact.em_coils_mie import (  # noqa: E402
    CAVITY_COIL_GAUSSIAN,
    CAVITY_COIL_HOLLOW_TORUS,
    EmExactParams,
    circular_loop_ab_python,
    mie_pec_phasor_python,
    pec_cavity_coil_abj_python,
    pec_cavity_coil_ewald_j_python,
)
from amos_vv.exact.fresnel_plasma import (  # noqa: E402
    ColdPlasmaLayer,
    plasma_characteristic_frequencies,
    redheffer_slab_rt,
    solve_magnetized_faraday_slab,
    synthesize_pulse_probes,
)
from amos_vv.exact.tearing_chebyshev import (  # noqa: E402
    TEARING_CATALOG,
    solve_tearing_preset,
    solve_tearing_spectral_n,
)
from amos_vv.observables.em_spectral import extract_fresnel_rt_spectra  # noqa: E402
from amos_vv.observables.ib_wake import compute_sphere_surface_loads  # noqa: E402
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


def _render_mms_ns_sphere_theme(theme: str) -> bytes:
    """Render two-panel `mms-ns-sphere` wall-BC and closed-form load quadrature verification figure."""
    pal = PALETTES[theme]
    r_rad = 0.5
    tw = 1.25
    amp = 0.15
    xs = np.linspace(0.0, 1.8, 361, dtype=np.float64)
    tx = xs / r_rad
    r2 = tx * tx
    phi = r2 - 1.0
    env = 1.0 / (1.0 + 0.5 * r2)
    u_prof = phi * (env * env)
    t_core = 1.0 + 0.3 * tx
    t_iso = tw + amp * phi * (env * env) * t_core
    t_adi = tw + amp * (phi * phi) * (env**3) * t_core

    p_cfg = NsIbParams(
        geom_a=r_rad,
        geom_b=r_rad,
        geom_c=r_rad,
        t_wall=tw,
        amp=amp,
        zeta_bulk=3.0e-3,
        visc_law=VISC_SUTHERLAND,
        wall_bc=WALL_ISOTHERMAL,
    )
    cdp_ex, cdv_ex, nu_ex = exact_sphere_loads_python(0.0, p_cfg)
    tr_w = tw / p_cfg.t_ref
    mu_w = p_cfg.mu0_visc * (tr_w**1.5) * ((p_cfg.t_ref + p_cfg.s_suth) / (tw + p_cfg.s_suth))

    n_mus = [1, 2, 3, 4, 6, 8]
    err_cdp: list[float] = []
    err_cdv: list[float] = []
    err_nu: list[float] = []
    for n_m in n_mus:
        n_p = 2 * n_m
        mu_n, mu_w_leg = leggauss(n_m)
        ph_xi, ph_w_u = leggauss(n_p)
        ph_n = np.pi * (ph_xi + 1.0)
        ph_w_leg = np.pi * ph_w_u
        f_px = 0.0
        f_vx = 0.0
        q_int = 0.0
        for mv, wm in zip(mu_n, mu_w_leg, strict=True):
            sth = float(np.sqrt(max(0.0, 1.0 - mv * mv)))
            for pv, wp in zip(ph_n, ph_w_leg, strict=True):
                nx = sth * float(np.cos(pv))
                ny = sth * float(np.sin(pv))
                nz = float(mv)
                ds = (r_rad * r_rad) * float(wm) * float(wp)
                rho_s = 1.0 + amp * (2.0 / 3.0) * (-0.6 * nx + 0.25 * ny - 0.2 * nz)
                p_s = rho_s * p_cfg.r_gas * tw
                psi_x = (4.0 / 9.0) * (1.0 + 0.25 * ny - 0.2 * nz)
                psi_y = amp * (4.0 / 9.0) * (0.5 * nx + (1.0 / 3.0) * nz)
                psi_z = amp * (4.0 / 9.0) * (-(1.0 / 3.0) * nx + 0.25 * ny)
                psi_dot = psi_x * nx + psi_y * ny + psi_z * nz
                gn = 2.0 / r_rad
                tau_nx = gn * (mu_w * psi_x + ((1.0 / 3.0) * mu_w + p_cfg.zeta_bulk) * psi_dot * nx)
                dtn = gn * amp * (4.0 / 9.0) * (1.0 + 0.3 * nx - 0.2 * ny)
                f_px += (-p_s * nx) * ds
                f_vx += tau_nx * ds
                q_int += dtn * ds
        cdp_q = f_px / (0.5 * np.pi * r_rad * r_rad)
        cdv_q = f_vx / (0.5 * np.pi * r_rad * r_rad)
        nu_q = q_int / (2.0 * np.pi * r_rad * tw)
        err_cdp.append(max(abs(cdp_q - cdp_ex), 1.0e-16))
        err_cdv.append(max(abs(cdv_q - cdv_ex), 1.0e-16))
        err_nu.append(max(abs(nu_q - nu_ex), 1.0e-16))

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_prof, ax_quad) = plt.subplots(1, 2, figsize=(11.4, 4.8), facecolor=pal["bg"])

    ax_prof.set_facecolor(pal["panel"])
    ax_prof.axvspan(0.0, r_rad, color=pal["solid"], alpha=0.55, label="solid interior (phi < 0)")
    ax_prof.axvline(r_rad, color=pal["ink"], linestyle="--", linewidth=1.3, label="wall phi = 0 (r = R)")
    ax_prof.plot(xs, u_prof, "-", color=pal["bulk"], linewidth=2.1, label="u(x, 0, 0) (no-slip u(R) = 0)")
    ax_prof.plot(xs, t_iso - tw, "-", color=pal["ib"], linewidth=2.0, label="T_iso - T_w (phi, dT/dn != 0)")
    ax_prof.plot(xs, t_adi - tw, "-.", color=pal["seam"], linewidth=2.1, label="T_adi - T_w (phi^2, dT/dn = 0)")
    ax_prof.axhline(0.0, color=pal["grid"], linestyle=":", linewidth=0.9)
    ax_prof.set_xlim(0.0, 1.8)
    ax_prof.set_title("Ray Profiles Across Immersed Wall phi = 0", color=pal["ink"], fontsize=11, pad=10)
    ax_prof.set_xlabel("Radial coordinate x (R = 0.5)", color=pal["ink"], fontsize=10)
    ax_prof.set_ylabel("Field amplitude", color=pal["ink"], fontsize=10)
    ax_prof.grid(True, color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_prof.tick_params(colors=pal["muted"], labelsize=8.5)
    leg_l = ax_prof.legend(
        loc="lower right", fontsize=7.9, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_l.get_frame().set_alpha(0.94)

    ax_quad.set_facecolor(pal["panel"])
    ax_quad.semilogy(n_mus, err_cdp, "o-", color=pal["bulk"], linewidth=2.0, markersize=6.0, label="|C_dp - exact|")
    ax_quad.semilogy(n_mus, err_cdv, "s-", color=pal["seam"], linewidth=2.0, markersize=6.0, label="|C_dv - exact|")
    ax_quad.semilogy(n_mus, err_nu, "^--", color=pal["ib"], linewidth=2.0, markersize=6.0, label="|Nu - exact|")
    ax_quad.set_xticks(n_mus)
    ax_quad.set_xticklabels([f"{m}x{2 * m}" for m in n_mus])
    ax_quad.set_ylim(5.0e-17, 1.0e0)
    ax_quad.grid(True, which="both", color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_quad.set_title("S^2 Gauss-Legendre Quadrature vs Closed-Form Loads", color=pal["ink"], fontsize=11, pad=10)
    ax_quad.set_xlabel("Surface quadrature order N_mu x N_phi", color=pal["ink"], fontsize=10)
    ax_quad.set_ylabel("Absolute error vs exact rational formula", color=pal["ink"], fontsize=10)
    ax_quad.tick_params(which="both", colors=pal["muted"], labelsize=8.5)
    leg_r = ax_quad.legend(
        loc="upper right", fontsize=8.3, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_r.get_frame().set_alpha(0.94)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_mms_ns_sphere(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `mms-ns-sphere-light.png` and `mms-ns-sphere-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"mms-ns-sphere-{theme}.png"
        png_bytes = _render_mms_ns_sphere_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_compressible_bl_theme(theme: str) -> bytes:
    """Render two-panel `compressible-bl` similarity profiles and Crocco-Busemann / Clenshaw residual figure."""
    pal = PALETTES[theme]
    # Modes: M=0.5 Suth Adi (1), M=2.0 Suth Adi (5), M=4.0 Suth Adi (9), M=4.0 Suth Iso Tw=2 (10)
    by_id = {p.mode_id: solve_compressible_bl_bvp(p) for p in BL_PRESET_CATALOG if p.mode_id in {1, 5, 9, 10, 13, 14}}
    zetas = np.linspace(0.0, 12.0, 320, dtype=np.float64)

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_prof, ax_cb) = plt.subplots(1, 2, figsize=(11.4, 4.8), facecolor=pal["bg"])

    ax_prof.set_facecolor(pal["panel"])
    curves = [
        (1, pal["bc"], "-", "M = 0.5 adiabatic"),
        (5, pal["bulk"], "-", "M = 2.0 adiabatic"),
        (9, pal["seam"], "-", "M = 4.0 adiabatic"),
        (10, pal["ib"], "--", "M = 4.0 isothermal (T_w = 2 T_inf)"),
    ]
    for mid, col, ls, lbl in curves:
        sol = by_id[mid]
        g_z = eval_piecewise_clenshaw_python(zetas, sol.knots, sol.coeff_g)
        u_z = eval_piecewise_clenshaw_python(zetas, sol.knots, sol.coeff_u)
        ax_prof.plot(g_z, zetas, ls, color=col, linewidth=2.1, label=f"T/T_inf: {lbl}")
        ax_prof.plot(u_z, zetas, ":", color=col, linewidth=1.3, alpha=0.85)

    ax_prof.set_xlim(0.0, 3.85)
    ax_prof.set_ylim(0.0, 12.0)
    ax_prof.grid(True, color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_prof.set_title(
        "Sutherland Boundary-Layer Profiles (solid T/T_inf, dotted u/U_inf)", color=pal["ink"], fontsize=10.5, pad=10
    )
    ax_prof.set_xlabel("Dimensionless temperature T/T_inf & velocity u_s/U_inf", color=pal["ink"], fontsize=9.8)
    ax_prof.set_ylabel("Scaled physical normal coordinate zeta", color=pal["ink"], fontsize=9.8)
    ax_prof.tick_params(colors=pal["muted"], labelsize=8.5)
    leg_l = ax_prof.legend(
        loc="upper right", fontsize=7.9, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_l.get_frame().set_alpha(0.94)

    ax_cb.set_facecolor(pal["panel"])
    s_cb_adi = by_id[13]
    s_cb_iso = by_id[14]
    ec_2 = 0.5 * (GAMMA_BL - 1.0) * (2.0**2)
    ec_4 = 0.5 * (GAMMA_BL - 1.0) * (4.0**2)
    u13 = eval_piecewise_clenshaw_python(zetas, s_cb_adi.knots, s_cb_adi.coeff_u)
    g13 = eval_piecewise_clenshaw_python(zetas, s_cb_adi.knots, s_cb_adi.coeff_g)
    g13_cb = 1.0 + ec_2 * (1.0 - u13 * u13)
    u14 = eval_piecewise_clenshaw_python(zetas, s_cb_iso.knots, s_cb_iso.coeff_u)
    g14 = eval_piecewise_clenshaw_python(zetas, s_cb_iso.knots, s_cb_iso.coeff_g)
    g14_cb = 2.0 + (1.0 - 2.0 + ec_4) * u14 - ec_4 * (u14 * u14)

    err13 = np.maximum(np.abs(g13 - g13_cb), 1.0e-16)
    err14 = np.maximum(np.abs(g14 - g14_cb), 1.0e-16)
    ax_cb.semilogy(zetas, err13, "-", color=pal["bulk"], linewidth=1.9, label="Pr=1 M=2.0 Suth adiabatic |g - g_CB|")
    ax_cb.semilogy(zetas, err14, "--", color=pal["ib"], linewidth=1.9, label="Pr=1 M=4.0 Power isothermal |g - g_CB|")
    ax_cb.axhline(5.0e-14, color=pal["seam"], linestyle=":", linewidth=1.3, label="5e-14 Clenshaw gate bound")
    ax_cb.set_xlim(0.0, 12.0)
    ax_cb.set_ylim(5.0e-17, 1.0e-12)
    ax_cb.grid(True, which="both", color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_cb.set_title("Clenshaw vs Exact Crocco-Busemann Enthalpy Integral", color=pal["ink"], fontsize=10.5, pad=10)
    ax_cb.set_xlabel("Scaled physical normal coordinate zeta", color=pal["ink"], fontsize=9.8)
    ax_cb.set_ylabel("Pointwise discrepancy |T/T_inf - T_CB/T_inf|", color=pal["ink"], fontsize=9.8)
    ax_cb.tick_params(which="both", colors=pal["muted"], labelsize=8.5)
    leg_r = ax_cb.legend(
        loc="upper right", fontsize=8.0, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_r.get_frame().set_alpha(0.94)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_compressible_bl(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `compressible-bl-light.png` and `compressible-bl-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"compressible-bl-{theme}.png"
        png_bytes = _render_compressible_bl_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_nagata_sphere_theme(theme: str) -> bytes:
    """Render two-panel `nagata-sphere` AMR IB observable convergence and audited DNS vault benchmark figure."""
    pal = PALETTES[theme]
    scale = 2.0
    r_sph = 0.5
    blocks = [
        (orig * scale, blen * scale, lvl)
        for orig, blen, lvl in build_synthetic_2level_octree_64()
        if float(orig[2]) >= -1.01 and float(orig[2] + blen[2]) <= 1.01
    ]
    t_eval = 0.17
    p_mms = NsIbParams(
        geom_a=r_sph,
        geom_b=r_sph,
        geom_c=r_sph,
        t_wall=1.25,
        amp=0.12,
        mu0_visc=1.0e-2,
        zeta_bulk=3.0e-3,
        visc_law=VISC_SUTHERLAND,
        wall_bc=WALL_ISOTHERMAL,
    )
    cdp_ex, cdv_ex, nu_ex = exact_sphere_loads_python(t_eval, p_mms)
    gt = 1.0 + 0.2 * float(np.sin(2.0 * np.pi * t_eval))

    def _mms_fields(
        xx: np.ndarray, yy: np.ndarray, zz: np.ndarray, _dxyz: np.ndarray, _level: int
    ) -> dict[str, np.ndarray]:
        tx, ty, tz = xx / r_sph, yy / r_sph, zz / r_sph
        r2 = tx * tx + ty * ty + tz * tz
        phi = r2 - 1.0
        env = 1.0 / (1.0 + 0.5 * r2)
        rho = 1.0 + p_mms.amp * gt * env * (-0.6 * tx + 0.25 * ty - 0.2 * tz)
        u = phi * (env * env) * gt * (1.0 + 0.25 * ty - 0.2 * tz)
        v = phi * p_mms.amp * (env * env) * gt * (0.5 * tx + (1.0 / 3.0) * tz)
        w = phi * p_mms.amp * (env * env) * gt * (-(1.0 / 3.0) * tx + 0.25 * ty)
        temp = p_mms.t_wall + p_mms.amp * phi * (env * env) * gt * (1.0 + 0.3 * tx - 0.2 * ty)
        solid = phi < 0.0
        return {
            "p": np.where(solid, -999.0, rho * temp),
            "u": np.where(solid, 0.0, u),
            "v": np.where(solid, 0.0, v),
            "w": np.where(solid, 0.0, w),
            "temp": np.where(solid, p_mms.t_wall, temp),
            "phi": phi,
        }

    res_ladder = (12, 16, 24, 32)
    hs = np.array([1.0 / float(n) for n in res_ladder], dtype=np.float64)
    err_p: list[float] = []
    err_v: list[float] = []
    err_n: list[float] = []
    with tempfile.TemporaryDirectory(prefix="amos_fig_ib_") as tmp_str:
        tmp = Path(tmp_str)
        for nc in res_ladder:
            rdir = tmp / f"n{nc}"
            write_synthetic_adam_run(
                rdir,
                blocks,
                cells_per_axis=nc,
                field_fn=_mms_fields,
                n_ranks=1,
                emin=(-3.0, -3.0, -2.0),
                emax=(3.0, 3.0, 2.0),
            )
            ld = compute_sphere_surface_loads(
                AdamRun(rdir).load_step(100),
                radius=r_sph,
                t_wall=p_mms.t_wall,
                mu0_visc=p_mms.mu0_visc,
                zeta_bulk=p_mms.zeta_bulk,
                visc_law=p_mms.visc_law,
            )
            err_p.append(abs(ld.c_dp - cdp_ex))
            err_v.append(abs(ld.c_dv - cdv_ex))
            err_n.append(abs(ld.nu_surf - nu_ex))

    h5_path = REPO_ROOT / "python" / "vault" / "external" / "nagata_sphere" / "data.h5"
    with h5py.File(h5_path, "r") as h5:
        cd_adi = np.asarray(h5["adiabatic_re300/cd"][()], dtype=np.float64)
        cdp_adi = np.asarray(h5["adiabatic_re300/cdp"][()], dtype=np.float64)
        cdv_adi = np.asarray(h5["adiabatic_re300/cdv"][()], dtype=np.float64)
        lr_adi = np.asarray(h5["adiabatic_re300/lr_over_d"][()], dtype=np.float64)
        st_adi = np.asarray(h5["adiabatic_re300/standoff_over_d"][()], dtype=np.float64)
        cd_iso = float(h5["isothermal_tw2_re300/cd"][()][0])
        lr_iso = float(h5["isothermal_tw2_re300/lr_over_d"][()][0])
        st_iso = float(h5["isothermal_tw2_re300/standoff_over_d"][()][0])

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_conv, ax_dns) = plt.subplots(1, 2, figsize=(11.4, 4.8), facecolor=pal["bg"])

    ax_conv.set_facecolor(pal["panel"])
    ax_conv.loglog(hs, err_p, "o-", color=pal["bulk"], linewidth=2.0, markersize=6.0, label="C_dp (p_obs = 2.67)")
    ax_conv.loglog(hs, err_v, "s-", color=pal["seam"], linewidth=2.0, markersize=6.0, label="C_dv (p_obs = 2.52)")
    ax_conv.loglog(hs, err_n, "^-", color=pal["ib"], linewidth=2.0, markersize=6.0, label="Nu (p_obs = 2.54)")
    ref_h2 = err_v[0] * ((hs / hs[0]) ** 2)
    ax_conv.loglog(hs, ref_h2, ":", color=pal["muted"], linewidth=1.4, label="O(h^2) reference slope")
    ax_conv.invert_xaxis()
    ax_conv.set_xticks(hs)
    ax_conv.set_xticklabels(["1/12", "1/16", "1/24", "1/32"])
    ax_conv.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_conv.grid(True, which="both", color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_conv.set_title("2-Level AMR Sharp-IB Load Self-Test Convergence", color=pal["ink"], fontsize=10.8, pad=10)
    ax_conv.set_xlabel("Fine-level spacing h_f (finer ->)", color=pal["ink"], fontsize=9.8)
    ax_conv.set_ylabel("Absolute error vs Step 2.1 exact MMS loads", color=pal["ink"], fontsize=9.8)
    ax_conv.tick_params(which="both", colors=pal["muted"], labelsize=8.5)
    leg_l = ax_conv.legend(
        loc="lower left", fontsize=8.1, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_l.get_frame().set_alpha(0.94)

    ax_dns.set_facecolor(pal["panel"])
    cases = ["M=0.95\nadiabatic", "M=2.0\nadiabatic", "M=2.0\nT_w=2 T_inf"]
    x_pos = np.arange(3, dtype=np.float64)
    w_bar = 0.24
    cd_vals = [float(cd_adi[0]), float(cd_adi[1]), cd_iso]
    lr_vals = [float(lr_adi[0]), float(lr_adi[1]), lr_iso]
    ds_vals = [float(st_adi[0]), float(st_adi[1]), st_iso]

    ax_dns.bar(x_pos - w_bar, cd_vals, width=w_bar, color=pal["bulk"], alpha=0.88, label="Total drag C_d")
    ax_dns.bar(
        x_pos[:2] - w_bar,
        [float(cdp_adi[0]), float(cdp_adi[1])],
        width=w_bar * 0.55,
        color=pal["bc"],
        alpha=0.9,
        label="Pressure drag C_dp (adi.)",
    )
    ax_dns.bar(x_pos, lr_vals, width=w_bar, color=pal["seam"], alpha=0.88, label="Wake length L_r / D")
    ax_dns.bar(x_pos + w_bar, ds_vals, width=w_bar, color=pal["ib"], alpha=0.88, label="Shock stand-off Delta / D")
    ax_dns.errorbar(
        x_pos - w_bar,
        cd_vals,
        yerr=[0.015, 0.030, 0.040],
        fmt="none",
        ecolor=pal["ink"],
        capsize=3.5,
        linewidth=1.1,
    )
    _ = cdv_adi
    ax_dns.set_xticks(x_pos)
    ax_dns.set_xticklabels(cases)
    ax_dns.grid(True, axis="y", color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55)
    ax_dns.set_title(
        "Audited Nagata et al. (2016/2018) Sphere DNS (Re_D = 300)", color=pal["ink"], fontsize=10.8, pad=10
    )
    ax_dns.set_ylabel("Dimensionless observable", color=pal["ink"], fontsize=9.8)
    ax_dns.tick_params(colors=pal["muted"], labelsize=8.5)
    leg_r = ax_dns.legend(
        loc="upper right", fontsize=8.0, facecolor=pal["panel"], edgecolor=pal["grid"], labelcolor=pal["ink"]
    )
    leg_r.get_frame().set_alpha(0.94)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_nagata_sphere(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `nagata-sphere-light.png` and `nagata-sphere-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"nagata-sphere-{theme}.png"
        png_bytes = _render_nagata_sphere_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_becker_mhd_theme(theme: str) -> bytes:
    """Render the two-panel `becker-mhd` figure for `theme` (`light` or `dark`)."""
    pal = PALETTES[theme]
    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_shk, ax_tear) = plt.subplots(1, 2, figsize=(11.4, 4.9), facecolor=pal["bg"])

    # Left panel: Sutherland M_f = 2.2 oblique visco-resistive-conductive Becker MHD shock
    bsol = solve_becker_mhd_shock(BECKER_MHD_CATALOG[1])
    xi_plot = np.linspace(-0.75, 0.75, 450, dtype=np.float64)
    un_p = eval_piecewise_clenshaw_python(xi_plot, bsol.knots, bsol.coeff_un)
    ut_p = eval_piecewise_clenshaw_python(xi_plot, bsol.knots, bsol.coeff_ut)
    bt_p = eval_piecewise_clenshaw_python(xi_plot, bsol.knots, bsol.coeff_bt)
    t_p = eval_piecewise_clenshaw_python(xi_plot, bsol.knots, bsol.coeff_temp)
    rho_p = bsol.m0_flux / un_p

    ax_shk.set_facecolor(pal["panel"])
    ax_shk.plot(xi_plot, rho_p / bsol.preset.rho_left, color=pal["bulk"], lw=2.1, label=r"$\rho / \rho_L$")
    ax_shk.plot(xi_plot, bt_p / bsol.preset.bt_left, color=pal["seam"], lw=2.1, label=r"$B_t / B_{t,L}$")
    ax_shk.plot(xi_plot, t_p / bsol.preset.t_left, color=pal["ib"], lw=2.0, label=r"$T / T_L$")
    ax_shk.plot(xi_plot, un_p / float(bsol.y_left[0]), color=pal["ink"], lw=1.8, ls="--", label=r"$u_n / u_{n,L}$")
    ax_shk.plot(xi_plot, 1.0 + ut_p, color=pal["bc"], lw=1.7, ls="-.", label=r"$1 + u_t$")
    for knot in bsol.knots:
        if -0.75 <= float(knot) <= 0.75:
            ax_shk.axvline(float(knot), color=pal["grid"], lw=0.45, alpha=0.45)
    ax_shk.set_xlim(-0.75, 0.75)
    ax_shk.set_xlabel(r"Shock-normal coordinate $\xi$", color=pal["ink"])
    ax_shk.set_ylabel("Normalized profile / RH asymptotes", color=pal["ink"])
    ax_shk.set_title(r"Sutherland Oblique Fast MHD Shock ($M_{f,L} = 2.2$)", color=pal["ink"], fontsize=11)
    ax_shk.tick_params(colors=pal["muted"])
    ax_shk.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_shk.legend(loc="center left", fontsize=8.5, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    # Right panel: Chebyshev tearing eigenfunctions & inset spectral eigenvalue convergence
    t_pr = TEARING_CATALOG[0]
    tsol = solve_tearing_preset(t_pr)
    xi_t = np.linspace(-3.5, 3.5, 450, dtype=np.float64)
    un_t = eval_piecewise_clenshaw_python(xi_t, tsol.knots, tsol.coeff_un)
    ut_t = eval_piecewise_clenshaw_python(xi_t, tsol.knots, tsol.coeff_ut)
    bn_t = eval_piecewise_clenshaw_python(xi_t, tsol.knots, tsol.coeff_bn)
    bt_t = eval_piecewise_clenshaw_python(xi_t, tsol.knots, tsol.coeff_bt)
    psi_t = -bn_t / t_pr.k_wave

    ax_tear.set_facecolor(pal["panel"])
    ax_tear.plot(xi_t, psi_t, color=pal["bulk"], lw=2.1, label=r"$\hat{\psi}_A(\xi)$")
    ax_tear.plot(xi_t, 0.35 * bt_t, color=pal["seam"], lw=1.9, label=r"$0.35\,\hat{B}_t(\xi)$")
    ax_tear.plot(xi_t, 5.0 * un_t, color=pal["ib"], lw=1.9, ls="--", label=r"$5\,\hat{u}_n(\xi)$")
    ax_tear.plot(xi_t, 2.0 * ut_t, color=pal["bc"], lw=1.8, ls="-.", label=r"$2\,\hat{u}_t(\xi)$")
    ax_tear.set_xlim(-3.5, 3.5)
    ax_tear.set_xlabel(r"Sheet-normal coordinate $\xi / a$", color=pal["ink"])
    ax_tear.set_ylabel("Scaled tearing eigenmode amplitude", color=pal["ink"])
    ax_tear.set_title(
        rf"Visco-Resistive Tearing ($S=100, k=0.5, \sigma={tsol.gamma_128:.5f}$)",
        color=pal["ink"],
        fontsize=11,
    )
    ax_tear.tick_params(colors=pal["muted"])
    ax_tear.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_tear.legend(loc="lower left", fontsize=8.3, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    # Inset showing exponential spectral decay |sigma_N - sigma_128|
    n_list = [20, 28, 36, 48, 64, 96]
    diffs = [max(abs(solve_tearing_spectral_n(t_pr, n_c)[0] - tsol.gamma_128), 1.0e-16) for n_c in n_list]
    ins = ax_tear.inset_axes([0.56, 0.56, 0.40, 0.38])
    ins.set_facecolor(pal["bg"])
    ins.semilogy(n_list, diffs, marker="o", ms=4.2, lw=1.5, color=pal["ib"])
    ins.set_title(r"$|\sigma_N - \sigma_{128}|$", color=pal["ink"], fontsize=8.5)
    ins.set_xlabel(r"$N_{\mathrm{cheb}}$", color=pal["muted"], fontsize=7.5)
    ins.tick_params(colors=pal["muted"], labelsize=7)
    ins.grid(True, color=pal["grid"], alpha=0.25, lw=0.5)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_becker_mhd(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `becker-mhd-light.png` and `becker-mhd-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"becker-mhd-{theme}.png"
        png_bytes = _render_becker_mhd_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_mhd_tgv_budgets_theme(theme: str) -> bytes:
    """Render two-panel `mhd-tgv-budgets` figure from certified `192^3` vs `256^3` orthogonal spectral MHD packs."""
    pal = PALETTES[theme]
    tgv_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "mhd_tgv_resolved" / "data.h5"
    ot_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "mhd_ot3d_resolved" / "data.h5"

    with h5py.File(tgv_h5, "r") as h5:
        t_tgv = np.asarray(h5["time"][()], dtype=np.float64)
        es_256 = np.asarray(h5["eps_s"][()], dtype=np.float64)
        ed_256 = np.asarray(h5["eps_d"][()], dtype=np.float64)
        eeta_256 = np.asarray(h5["eps_eta"][()], dtype=np.float64)
        es_192 = np.asarray(h5["coarse_grid/eps_s"][()], dtype=np.float64)
        eeta_192 = np.asarray(h5["coarse_grid/eps_eta"][()], dtype=np.float64)
        k_tgv = np.asarray(h5["k_shells"][()], dtype=np.float64)
        sk_tgv = np.asarray(h5["spectrum_kin"][()], dtype=np.float64)
        sm_tgv = np.asarray(h5["spectrum_mag"][()], dtype=np.float64)

    with h5py.File(ot_h5, "r") as h5:
        t_ot = np.asarray(h5["time"][()], dtype=np.float64)
        ed_ot_256 = np.asarray(h5["eps_d"][()], dtype=np.float64)
        eeta_ot_256 = np.asarray(h5["eps_eta"][()], dtype=np.float64)
        ed_ot_192 = np.asarray(h5["coarse_grid/eps_d"][()], dtype=np.float64)
        k_ot = np.asarray(h5["k_shells"][()], dtype=np.float64)
        sk_ot = np.asarray(h5["spectrum_kin"][()], dtype=np.float64)
        sm_ot = np.asarray(h5["spectrum_mag"][()], dtype=np.float64)

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_bud, ax_spec) = plt.subplots(1, 2, figsize=(11.6, 5.0), facecolor=pal["bg"])

    ax_bud.set_facecolor(pal["panel"])
    ax_bud.plot(t_tgv, 1.0e3 * es_256, color=pal["bulk"], lw=2.1, label=r"TGV $\varepsilon_s$ ($256^3$)")
    ax_bud.plot(
        t_tgv[::3],
        1.0e3 * es_192[::3],
        color=pal["bulk"],
        lw=0.0,
        marker="o",
        ms=4.0,
        label=r"TGV $\varepsilon_s$ ($192^3$)",
    )
    ax_bud.plot(t_tgv, 1.0e3 * eeta_256, color=pal["seam"], lw=2.0, label=r"TGV $\varepsilon_\eta$ ($256^3$)")
    ax_bud.plot(
        t_tgv[::3],
        1.0e3 * eeta_192[::3],
        color=pal["seam"],
        lw=0.0,
        marker="s",
        ms=3.8,
        label=r"TGV $\varepsilon_\eta$ ($192^3$)",
    )
    ax_bud.plot(t_ot, 1.0e3 * eeta_ot_256, color=pal["ib"], lw=2.0, ls="--", label=r"OT3D $\varepsilon_\eta$ ($256^3$)")
    ax_bud.plot(
        t_ot,
        1.0e3 * ed_ot_256,
        color=pal["bc"],
        lw=1.9,
        ls="-.",
        label=r"OT3D $\varepsilon_d$ ($M_0=1, 256^3$)",
    )
    ax_bud.plot(t_ot[::3], 1.0e3 * ed_ot_192[::3], color=pal["bc"], lw=0.0, marker="^", ms=4.0)
    ax_bud.plot(
        t_tgv,
        10.0 * 1.0e3 * ed_256,
        color=pal["muted"],
        lw=1.4,
        ls=":",
        label=r"TGV $10\,\varepsilon_d$ ($M_0=0.5$)",
    )
    ax_bud.set_xlabel(r"Convective time $t\,V_0 / L$", color=pal["ink"])
    ax_bud.set_ylabel(r"Dissipation rates $10^3 \times \varepsilon$", color=pal["ink"])
    ax_bud.set_title(
        r"Visco-Resistive MHD Budgets ($192^3$ vs $256^3$, $Re = Rm = 250$)",
        color=pal["ink"],
        fontsize=11,
    )
    ax_bud.tick_params(colors=pal["muted"])
    ax_bud.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_bud.legend(loc="center left", fontsize=7.8, ncol=2, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    ax_spec.set_facecolor(pal["panel"])
    m_tgv_k = sk_tgv > 1.0e-30
    m_tgv_m = sm_tgv > 1.0e-30
    m_ot_k = sk_ot > 1.0e-30
    m_ot_m = sm_ot > 1.0e-30
    ax_spec.loglog(k_tgv[m_tgv_k], sk_tgv[m_tgv_k], color=pal["bulk"], lw=2.1, label=r"TGV $E_K(k)$ ($256^3$)")
    ax_spec.loglog(k_tgv[m_tgv_m], sm_tgv[m_tgv_m], color=pal["seam"], lw=2.0, ls="--", label=r"TGV $E_M(k)$ ($256^3$)")
    ax_spec.loglog(k_ot[m_ot_k], sk_ot[m_ot_k], color=pal["ib"], lw=2.0, label=r"OT3D $E_K(k)$ ($256^3$)")
    ax_spec.loglog(k_ot[m_ot_m], sm_ot[m_ot_m], color=pal["bc"], lw=1.9, ls="-.", label=r"OT3D $E_M(k)$ ($256^3$)")
    ax_spec.set_ylim(1.0e-22, 1.0e0)
    ax_spec.set_xlabel(r"Isotropic shell wavenumber $k / k_0$", color=pal["ink"])
    ax_spec.set_ylabel(r"Shell energy spectrum $E(k)$", color=pal["ink"])
    ax_spec.set_title(r"Exponential Spectral Tail Resolution ($k_{\max} = 85$)", color=pal["ink"], fontsize=11)
    ax_spec.tick_params(colors=pal["muted"])
    ax_spec.grid(True, which="both", color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_spec.legend(loc="upper right", fontsize=8.3, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_mhd_tgv_budgets(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `mhd-tgv-budgets-light.png` and `mhd-tgv-budgets-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"mhd-tgv-budgets-{theme}.png"
        png_bytes = _render_mhd_tgv_budgets_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_chapelier_tgv_theme(theme: str) -> bytes:
    """Render two-panel `chapelier-tgv` figure from audited `external/chapelier_tgv` vector-extracted DNS pack."""
    pal = PALETTES[theme]
    h5_path = REPO_ROOT / "python" / "vault" / "external" / "chapelier_tgv" / "data.h5"

    with h5py.File(h5_path, "r") as h5:
        t125 = np.asarray(h5["m1p25_re1600/time"][()], dtype=np.float64)
        es_64 = np.asarray(h5["m1p25_re1600/eps_s_64"][()], dtype=np.float64)
        es_128 = np.asarray(h5["m1p25_re1600/eps_s_128"][()], dtype=np.float64)
        es_256 = np.asarray(h5["m1p25_re1600/eps_s_256"][()], dtype=np.float64)
        es_512 = np.asarray(h5["m1p25_re1600/eps_s_512"][()], dtype=np.float64)
        es_2048 = np.asarray(h5["m1p25_re1600/eps_s_2048"][()], dtype=np.float64)

        ed_128 = np.asarray(h5["m1p25_re1600/eps_d_128"][()], dtype=np.float64)
        ed_256 = np.asarray(h5["m1p25_re1600/eps_d_256"][()], dtype=np.float64)
        ed_512 = np.asarray(h5["m1p25_re1600/eps_d_512"][()], dtype=np.float64)
        ed_1024 = np.asarray(h5["m1p25_re1600/eps_d_1024"][()], dtype=np.float64)
        ed_2048 = np.asarray(h5["m1p25_re1600/eps_d_2048"][()], dtype=np.float64)
        u_ed = np.asarray(h5["m1p25_re1600/u_ref_eps_d_shocklet_t"][()], dtype=np.float64)

        t05 = np.asarray(h5["m0p5_re500/time"][()], dtype=np.float64)
        es_05 = np.asarray(h5["m0p5_re500/eps_s"][()], dtype=np.float64)
        u_es_05 = np.asarray(h5["m0p5_re500/u_ref_eps_s_t"][()], dtype=np.float64)

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_sol, ax_dil) = plt.subplots(1, 2, figsize=(11.6, 5.0), facecolor=pal["bg"])

    ax_sol.set_facecolor(pal["panel"])
    ax_sol.plot(t125, 1.0e3 * es_2048, color=pal["ink"], lw=2.2, label=r"$M_0=1.25$ TENO6 $2048^3$")
    ax_sol.plot(t125, 1.0e3 * es_512, color=pal["bulk"], lw=1.7, ls="--", label=r"$M_0=1.25$ TENO6 $512^3$")
    ax_sol.plot(t125, 1.0e3 * es_256, color=pal["seam"], lw=1.6, ls="-.", label=r"$M_0=1.25$ TENO6 $256^3$")
    ax_sol.plot(t125, 1.0e3 * es_128, color=pal["bc"], lw=1.5, ls=":", label=r"$M_0=1.25$ TENO6 $128^3$")
    ax_sol.plot(t125, 1.0e3 * es_64, color=pal["muted"], lw=1.2, ls=":", label=r"$M_0=1.25$ TENO6 $64^3$")
    ax_sol.plot(t05, 1.0e3 * es_05, color=pal["ib"], lw=2.0, label=r"$M_0=0.5, Re=500$ (7-code)")
    ax_sol.fill_between(
        t05,
        1.0e3 * (es_05 - u_es_05),
        1.0e3 * (es_05 + u_es_05),
        color=pal["ib"],
        alpha=0.25,
    )
    ax_sol.set_xlim(0.0, 20.0)
    ax_sol.set_ylim(0.0, 12.8)
    ax_sol.set_xlabel(r"Convective time $t\,U_0 / L$", color=pal["ink"])
    ax_sol.set_ylabel(r"Solenoidal dissipation $10^3 \times \varepsilon_s$", color=pal["ink"])
    ax_sol.set_title(r"Chapelier et al. (2024) Solenoidal Dissipation Convergence", color=pal["ink"], fontsize=11)
    ax_sol.tick_params(colors=pal["muted"])
    ax_sol.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_sol.legend(loc="upper right", fontsize=7.4, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    ax_dil.set_facecolor(pal["panel"])
    ax_dil.fill_between(
        t125,
        1.0e3 * np.maximum(ed_2048 - u_ed, 0.0),
        1.0e3 * (ed_2048 + u_ed),
        color=pal["ib"],
        alpha=0.22,
        label=r"Unresolved shocklet $\pm u_{\mathrm{ref}}(t)$",
    )
    ax_dil.plot(t125, 1.0e3 * ed_2048, color=pal["ink"], lw=2.1, label=r"TENO6 $2048^3$ (ref)")
    ax_dil.plot(t125, 1.0e3 * ed_1024, color=pal["ib"], lw=1.7, ls="--", label=r"TENO6 $1024^3$")
    ax_dil.plot(t125, 1.0e3 * ed_512, color=pal["bulk"], lw=1.6, ls="-.", label=r"TENO6 $512^3$")
    ax_dil.plot(t125, 1.0e3 * ed_256, color=pal["seam"], lw=1.5, ls=":", label=r"TENO6 $256^3$")
    ax_dil.plot(t125, 1.0e3 * ed_128, color=pal["bc"], lw=1.3, ls=":", label=r"TENO6 $128^3$")
    ax_dil.set_xlim(0.0, 20.0)
    ax_dil.set_xlabel(r"Convective time $t\,U_0 / L$", color=pal["ink"])
    ax_dil.set_ylabel(r"Dilatational dissipation $10^3 \times \varepsilon_d$", color=pal["ink"])
    ax_dil.set_title(
        r"Supersonic Shocklet Dissipation ($M_0=1.25, Re=1600$)",
        color=pal["ink"],
        fontsize=11,
    )
    ax_dil.tick_params(colors=pal["muted"])
    ax_dil.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_dil.legend(loc="upper right", fontsize=8.1, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_chapelier_tgv(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `chapelier-tgv-light.png` and `chapelier-tgv-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"chapelier-tgv-{theme}.png"
        png_bytes = _render_chapelier_tgv_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_pec_cavity_coil_theme(theme: str) -> bytes:
    """Render two-panel `pec-cavity-coil` figure (PEC cavity modal Green's coil + 3-D PEC Mie scattering)."""
    pal = PALETTES[theme]
    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_cav, ax_mie) = plt.subplots(1, 2, figsize=(11.6, 5.0), facecolor=pal["bg"])

    # Left panel: PEC cavity midplane B_z(x, 0, 0) & J_y(x, 0, 0) + inset modal-vs-Ewald exponential decay
    p_tor = EmExactParams(
        lx=1.0,
        ly=1.0,
        lz=1.0,
        cx=-0.5,
        cy=-0.5,
        cz=-0.5,
        geom_a=0.14,
        geom_b=0.13,
        geom_c=0.14,
        amp=1.0,
        mu0_em=1.0,
        mode_id=CAVITY_COIL_HOLLOW_TORUS,
    )
    p_gau = EmExactParams(
        lx=1.0,
        ly=1.0,
        lz=1.0,
        cx=-0.5,
        cy=-0.5,
        cz=-0.5,
        geom_a=0.14,
        geom_b=0.0,
        geom_c=0.14,
        amp=1.0,
        mu0_em=1.0,
        mode_id=CAVITY_COIL_GAUSSIAN,
    )
    xs = np.linspace(-0.5, 0.5, 201, dtype=np.float64)
    bz_tor = np.empty_like(xs)
    jy_tor = np.empty_like(xs)
    bz_gau = np.empty_like(xs)
    bz_loop = np.empty_like(xs)
    p_loop = EmExactParams(geom_a=0.22, amp=1.0, mu0_em=1.0)
    for i_x, xv in enumerate(xs):
        _, bt, jt = pec_cavity_coil_abj_python(float(xv), 0.0, 0.0, p_tor)
        _, bg, _ = pec_cavity_coil_abj_python(float(xv), 0.0, 0.0, p_gau)
        _, bl = circular_loop_ab_python(float(xv), 0.0, 0.14, p_loop)
        bz_tor[i_x] = bt[2]
        jy_tor[i_x] = jt[1]
        bz_gau[i_x] = bg[2]
        bz_loop[i_x] = bl[2]

    bz_scale = max(float(np.max(np.abs(bz_tor))), 1.0e-30)
    jy_scale = max(float(np.max(np.abs(jy_tor))), 1.0e-30)
    bl_scale = max(float(np.max(np.abs(bz_loop))), 1.0e-30)

    ax_cav.set_facecolor(pal["panel"])
    ax_cav.axhline(0.0, color=pal["grid"], lw=0.8, alpha=0.6)
    ax_cav.plot(xs, bz_tor / bz_scale, color=pal["bulk"], lw=2.2, label=r"Hollow torus $B_z / B_{z,\max}$")
    ax_cav.plot(xs, bz_gau / bz_scale, color=pal["seam"], lw=1.9, ls="--", label=r"Gaussian coil $B_z / B_{z,\max}$")
    ax_cav.plot(xs, jy_tor / jy_scale, color=pal["ib"], lw=1.8, ls="-.", label=r"Hollow torus $J_y / J_{y,\max}$")
    ax_cav.plot(
        xs,
        0.82 * (bz_loop / bl_scale),
        color=pal["bc"],
        lw=1.5,
        ls=":",
        label=r"Free-space loop $B_z(x, 0, \sigma)$",
    )
    ax_cav.set_xlim(-0.5, 0.5)
    ax_cav.set_ylim(-1.18, 1.56)
    ax_cav.set_xlabel(r"Midplane cavity coordinate $x / L_x$", color=pal["ink"])
    ax_cav.set_ylabel("Normalized field & toroidal current", color=pal["ink"])
    ax_cav.set_title("3-D Rectangular PEC-Cavity Modal Green's Coil", color=pal["ink"], fontsize=11)
    ax_cav.tick_params(colors=pal["muted"])
    ax_cav.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_cav.legend(loc="upper left", fontsize=7.8, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    # Inset in empty lower-right quadrant: modal truncation |J_modal(M) - J_Ewald| exponential decay
    m_list = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    pt_chk = (-0.17, 0.11, 0.08)
    j_ew = pec_cavity_coil_ewald_j_python(*pt_chk, p_tor)
    j_errs = [
        max(float(np.max(np.abs(pec_cavity_coil_abj_python(*pt_chk, p_tor, m_max=mv)[2] - j_ew))), 1.0e-16)
        for mv in m_list
    ]
    ins = ax_cav.inset_axes([0.62, 0.08, 0.34, 0.28])
    ins.set_facecolor(pal["bg"])
    ins.semilogy(m_list, j_errs, marker="o", ms=3.6, lw=1.5, color=pal["ib"])
    ins.set_title(r"$|\mathbf{J}_M - \mathbf{J}_{\mathrm{Ewald}}|_\infty$", color=pal["ink"], fontsize=7.9)
    ins.set_xlabel(r"Modal cutoff $M$", color=pal["muted"], fontsize=7.2)
    ins.tick_params(colors=pal["muted"], labelsize=6.8)
    ins.grid(True, color=pal["grid"], alpha=0.25, lw=0.5)

    # Right panel: 3-D PEC sphere bistatic radar cross-section sigma_bi / (pi R^2) in E-plane & H-plane
    thetas_deg = np.linspace(0.0, 180.0, 181, dtype=np.float64)
    thetas = np.deg2rad(thetas_deg)
    r_far = 60.0
    a_sph = 0.5
    ax_mie.set_facecolor(pal["panel"])
    styles = [
        (1.0, pal["bc"], "Rayleigh/trans. $kR=1$"),
        (2.5, pal["bulk"], "Resonant $kR=2.5$"),
        (5.0, pal["ib"], "High-freq. $kR=5.0$"),
    ]
    for ka_val, col, lbl in styles:
        pm = EmExactParams(geom_a=a_sph, omega_pe=ka_val / a_sph, c_light=1.0, amp=1.0)
        rcs_e = np.empty_like(thetas)
        rcs_h = np.empty_like(thetas)
        for i_t, th in enumerate(thetas):
            st_v = float(np.sin(th))
            ct_v = float(np.cos(th))
            _, _, es_e, _ = mie_pec_phasor_python(r_far * st_v, 0.0, r_far * ct_v, pm)
            _, _, es_h, _ = mie_pec_phasor_python(0.0, r_far * st_v, r_far * ct_v, pm)
            # Bistatic RCS normalized by geometric cross-section pi R^2: 4 (r / R)^2 |E_scat / E_0|^2
            rcs_e[i_t] = 4.0 * ((r_far / a_sph) ** 2) * float(np.vdot(es_e, es_e).real)
            rcs_h[i_t] = 4.0 * ((r_far / a_sph) ** 2) * float(np.vdot(es_h, es_h).real)
        ax_mie.semilogy(thetas_deg, rcs_e, color=col, lw=2.0, ls="-", label=f"{lbl} (E-plane)")
        ax_mie.semilogy(thetas_deg, rcs_h, color=col, lw=1.7, ls="--", label=f"{lbl} (H-plane)")

    ax_mie.set_xlim(0.0, 180.0)
    ax_mie.set_ylim(8.0e-3, 8.0e2)
    ax_mie.set_xlabel(
        r"Scattering polar angle $\theta$ [deg] ($0^\circ$ forward, $180^\circ$ backscatter)",
        color=pal["ink"],
    )
    ax_mie.set_ylabel(r"Normalized bistatic RCS $\sigma_{\mathrm{bi}} / (\pi R^2)$", color=pal["ink"])
    ax_mie.set_title("3-D PEC Sphere Mie Scattering (E-plane vs H-plane)", color=pal["ink"], fontsize=11)
    ax_mie.tick_params(which="both", colors=pal["muted"])
    ax_mie.grid(True, which="both", color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_mie.legend(loc="upper right", fontsize=7.6, ncol=2, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_pec_cavity_coil(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `pec-cavity-coil-light.png` and `pec-cavity-coil-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"pec-cavity-coil-{theme}.png"
        png_bytes = _render_pec_cavity_coil_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_fresnel_slab_theme(theme: str) -> bytes:
    """Render two-panel `fresnel-slab` figure (Redheffer R/L spectra + Appleton-Hartree Faraday rotation)."""
    pal = PALETTES[theme]
    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_rt, ax_far) = plt.subplots(1, 2, figsize=(11.6, 5.0), facecolor=pal["bg"])

    wpe = 3.0
    wce = 1.5
    d_slab = 1.1
    freqs = plasma_characteristic_frequencies(wpe, wce)
    slab = [ColdPlasmaLayer(thickness=d_slab, omega_pe=wpe, omega_ce=wce)]
    omegas = np.linspace(0.5, 9.5, 450, dtype=np.float64)
    resp = solve_magnetized_faraday_slab(omegas, slab, c_light=1.0)
    r_o, t_o = redheffer_slab_rt(omegas, slab, mode="O", c_light=1.0)
    _ = r_o

    # Probe time-trace synthesis & Fourier extraction overlay on O-mode
    times = np.linspace(0.0, 80.0, 4096, endpoint=False, dtype=np.float64)
    synth = synthesize_pulse_probes(
        times=times,
        probe_x=[-0.35, d_slab + 0.35],
        layers=slab,
        slab_x1=0.0,
        x0_pulse=-1.6,
        sigma_x=0.14,
        mode="O",
    )
    obs = extract_fresnel_rt_spectra(
        times=times,
        e_front=synth["E"][0],
        b_front=synth["B"][0],
        e_rear=synth["E"][1],
        b_rear=synth["B"][1],
        x_front=-0.35,
        x_rear=d_slab + 0.35,
        slab_x1=0.0,
        slab_x2=d_slab,
        spectral_floor=0.02,
    )
    w_obs = obs.omega[obs.active_mask]
    t2_obs = np.abs(obs.t_complex[obs.active_mask]) ** 2
    sel = (w_obs >= 0.6) & (w_obs <= 9.3)
    w_pts = w_obs[sel][::5]
    t2_pts = t2_obs[sel][::5]

    ax_rt.set_facecolor(pal["panel"])
    ax_rt.axvline(freqs["omega_l"] / wpe, color=pal["seam"], lw=1.1, ls=":", alpha=0.85)
    ax_rt.axvline(1.0, color=pal["bulk"], lw=1.1, ls=":", alpha=0.85)
    ax_rt.axvline(freqs["omega_r"] / wpe, color=pal["ib"], lw=1.1, ls=":", alpha=0.85)
    ax_rt.plot(
        omegas / wpe,
        np.abs(resp.t_left) ** 2,
        color=pal["seam"],
        lw=2.0,
        label=r"$|T_L(\omega)|^2$ ($\omega_L$ cutoff)",
    )
    ax_rt.plot(
        omegas / wpe, np.abs(t_o) ** 2, color=pal["bulk"], lw=2.1, label=r"$|T_O(\omega)|^2$ ($\omega_{pe}$ cutoff)"
    )
    ax_rt.plot(
        w_pts / wpe,
        t2_pts,
        color=pal["bulk"],
        lw=0.0,
        marker="o",
        ms=4.2,
        label=r"Probe FFT $|T_{O,\mathrm{obs}}|^2$",
    )
    ax_rt.plot(
        omegas / wpe,
        np.abs(resp.t_right) ** 2,
        color=pal["ib"],
        lw=2.0,
        ls="--",
        label=r"$|T_R(\omega)|^2$ ($\omega_R$ cutoff)",
    )
    ax_rt.plot(
        omegas / wpe,
        resp.power_sum,
        color=pal["bc"],
        lw=1.5,
        ls="-.",
        label=r"$|R_{\mathrm{tot}}|^2 + |T_{\mathrm{tot}}|^2 \equiv 1$",
    )
    ax_rt.set_xlim(0.2, 3.15)
    ax_rt.set_ylim(-0.04, 1.12)
    ax_rt.set_xlabel(r"Normalized angular frequency $\omega / \omega_{pe}$", color=pal["ink"])
    ax_rt.set_ylabel("Power transmittance & total unitarity", color=pal["ink"])
    ax_rt.set_title(r"Magnetized Cold-Plasma Slab ($\Omega_{ce} / \omega_{pe} = 0.5$)", color=pal["ink"], fontsize=11)
    ax_rt.tick_params(colors=pal["muted"])
    ax_rt.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_rt.legend(loc="lower right", fontsize=7.7, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    # Right panel: Faraday rotation angle above R-cutoff (sharp Fabry-Perot vs Appleton-Hartree & smooth C^5 taper)
    w_prop = np.linspace(freqs["omega_r"] * 1.03, 12.0, 260, dtype=np.float64)
    resp_sharp = solve_magnetized_faraday_slab(w_prop, slab, c_light=1.0)

    n_tap = 160
    u_tap = -1.0 + 2.0 * (np.arange(n_tap, dtype=np.float64) + 0.5) / float(n_tap)
    # Match integrated column int omega_pe^2 dx so high-frequency Faraday asymptotes coincide (5/16 -> 16/5 * d_slab):
    d_tap = (16.0 / 5.0) * d_slab
    taper = [
        ColdPlasmaLayer(thickness=d_tap / n_tap, omega_pe=float(wpe * (np.cos(0.5 * np.pi * uv) ** 3)), omega_ce=wce)
        for uv in u_tap
    ]
    resp_taper = solve_magnetized_faraday_slab(w_prop, taper, c_light=1.0)

    ax_far.set_facecolor(pal["panel"])
    ax_far.plot(
        w_prop / wpe,
        np.rad2deg(resp_sharp.faraday_angle_fp),
        color=pal["ib"],
        lw=2.0,
        label=r"Sharp slab Fabry-Perot $\Delta\psi_{\mathrm{FP}}$",
    )
    ax_far.plot(
        w_prop / wpe,
        np.rad2deg(resp_sharp.faraday_angle_ah),
        color=pal["ink"],
        lw=1.7,
        ls="--",
        label=r"Sharp slab Appleton-Hartree $\Delta\psi_{\mathrm{AH}}$",
    )
    ax_far.plot(
        w_prop / wpe,
        np.rad2deg(resp_taper.faraday_angle_fp),
        color=pal["bulk"],
        lw=2.1,
        label=r"Adiabatic $C^5$ taper Redheffer $\Delta\psi$",
    )
    ax_far.plot(
        w_prop[::10] / wpe,
        np.rad2deg(resp_taper.faraday_angle_ah[::10]),
        color=pal["seam"],
        lw=0.0,
        marker="s",
        ms=4.0,
        label=r"Adiabatic $C^5$ Appleton-Hartree WKB",
    )
    ax_far.set_xlim(freqs["omega_r"] / wpe, 4.0)
    ax_far.set_xlabel(r"Propagating frequency $\omega / \omega_{pe}$ ($\omega > \omega_R$)", color=pal["ink"])
    ax_far.set_ylabel(r"Faraday polarization rotation $\Delta\psi(\omega)$ [deg]", color=pal["ink"])
    ax_far.set_title("Fabry-Perot & Appleton-Hartree Faraday Rotation", color=pal["ink"], fontsize=11)
    ax_far.tick_params(colors=pal["muted"])
    ax_far.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_far.legend(loc="upper right", fontsize=7.9, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_fresnel_slab(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `fresnel-slab-light.png` and `fresnel-slab-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"fresnel-slab-{theme}.png"
        png_bytes = _render_fresnel_slab_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_pic_whistler_theme(theme: str) -> bytes:
    """Render two-panel `pic-whistler` figure (cold dispersion/growth branches + nonlinear Whistler orbit)."""
    pal = PALETTES[theme]
    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_disp, ax_wave) = plt.subplots(1, 2, figsize=(11.6, 4.9), facecolor=pal["bg"])

    # Left panel: exact cold Whistler omega(k), Two-Stream gamma_TS(k), and Weibel gamma_W(k)
    p_wh = PicColdParams(omega_pe=1.0, omega_ce=0.75, mode_id=PIC_COLD_WHISTLER)
    p_ts = PicColdParams(omega_pe=1.0, mach_inf=0.35, mode_id=PIC_COLD_TWO_STREAM)
    p_wb = PicColdParams(omega_pe=1.0, mach_inf=0.35, mode_id=PIC_COLD_WEIBEL)

    ks = np.linspace(0.01, 4.2, 320, dtype=np.float64)
    om_wh = np.array([solve_whistler_omega(float(kv), p_wh)[0] for kv in ks], dtype=np.float64)
    gam_ts = np.array([solve_two_stream_gamma(float(kv), p_ts)[0] for kv in ks], dtype=np.float64)
    gam_wb = np.array([solve_weibel_gamma(float(kv), p_wb)[0] for kv in ks], dtype=np.float64)

    ax_disp.set_facecolor(pal["panel"])
    ax_disp.axhline(p_wh.omega_ce, color=pal["bulk"], lw=1.1, ls=":", alpha=0.85)
    ax_disp.axhline(p_wb.mach_inf, color=pal["ib"], lw=1.1, ls=":", alpha=0.85)
    ax_disp.plot(
        ks,
        om_wh,
        color=pal["bulk"],
        lw=2.2,
        label=r"Whistler $\omega(k)/\omega_{pe}$ ($\Omega_{ce}=0.75\,\omega_{pe}$)",
    )
    ax_disp.plot(
        ks,
        gam_ts,
        color=pal["seam"],
        lw=2.1,
        label=r"Two-Stream $\gamma_{\mathrm{TS}}(k)/\omega_{pe}$ ($v_d=0.35\,c$)",
    )
    ax_disp.plot(
        ks,
        gam_wb,
        color=pal["ib"],
        lw=2.1,
        ls="--",
        label=r"EM Weibel $\gamma_{\mathrm{W}}(k)/\omega_{pe}$ ($v_d=0.35\,c$)",
    )
    k_opt_ts = float(np.sqrt(3.0 / 8.0)) / p_ts.mach_inf
    g_opt_ts = 1.0 / (2.0 * float(np.sqrt(2.0)))
    ax_disp.plot([k_opt_ts], [g_opt_ts], marker="o", ms=5.5, color=pal["seam"])
    ax_disp.set_xlim(0.0, 4.2)
    ax_disp.set_ylim(-0.03, 0.84)
    ax_disp.set_xlabel(r"Normalized wavenumber $c k / \omega_{pe}$", color=pal["ink"])
    ax_disp.set_ylabel(r"Normalized frequency or growth rate / $\omega_{pe}$", color=pal["ink"])
    ax_disp.set_title("Exact Cold Whistler, Two-Stream & Weibel Branches", color=pal["ink"], fontsize=11)
    ax_disp.tick_params(colors=pal["muted"])
    ax_disp.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_disp.legend(loc="upper left", fontsize=7.9, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    # Right panel: finite-amplitude (B_w = 0.85 B_0) nonlinear Whistler profiles & Lagrangian vs Eulerian velocity
    p_nl = PicColdParams(amp=0.85, omega_pe=1.5, omega_ce=2.0, lx=2.0 * np.pi, mode_id=PIC_COLD_WHISTLER)
    zs = np.linspace(0.0, 1.0, 240, dtype=np.float64)
    t_snap = 0.65
    b1_arr = np.empty_like(zs)
    b2_arr = np.empty_like(zs)
    e1_arr = np.empty_like(zs)
    v1_arr = np.empty_like(zs)
    for idx, zv in enumerate(zs):
        q_st, _, v_st = whistler_state_python(0.0, 0.0, float(zv * p_nl.lx), t_snap, p_nl)
        b1_arr[idx] = q_st[3] / p_nl.omega_ce
        b2_arr[idx] = q_st[4] / p_nl.omega_ce
        e1_arr[idx] = q_st[0] / p_nl.omega_ce
        v1_arr[idx] = v_st[0]

    z_pts = np.linspace(0.04, 0.96, 14, dtype=np.float64)
    vp1_pts = np.empty_like(z_pts)
    for idx, zv in enumerate(z_pts):
        _, vp_vec = whistler_particle_python(np.array([0.0, 0.0, float(zv * p_nl.lx)]), t_snap, p_nl)
        vp1_pts[idx] = vp_vec[0]

    ax_wave.set_facecolor(pal["panel"])
    ax_wave.plot(zs, b1_arr, color=pal["bulk"], lw=2.1, label=r"$B_x(\zeta, t) / B_0$ ($B_w = 0.85\,B_0$)")
    ax_wave.plot(zs, b2_arr, color=pal["seam"], lw=2.0, ls="--", label=r"$B_y(\zeta, t) / B_0$")
    ax_wave.plot(zs, e1_arr, color=pal["bc"], lw=1.8, ls="-.", label=r"$E_x(\zeta, t) / (c B_0)$")
    ax_wave.plot(zs, v1_arr, color=pal["ib"], lw=2.0, label=r"Eulerian $v_x(\zeta, t) / c$")
    ax_wave.plot(
        z_pts,
        vp1_pts,
        color=pal["ink"],
        lw=0.0,
        marker="o",
        ms=4.5,
        label=r"Lagrangian macro-particle $v_{p,x}(t) / c$",
    )
    ax_wave.set_xlim(0.0, 1.0)
    ax_wave.set_ylim(-1.05, 1.18)
    ax_wave.set_xlabel(r"Parallel phase coordinate $\zeta / L_\parallel$", color=pal["ink"])
    ax_wave.set_ylabel("Normalized finite-amplitude wave state", color=pal["ink"])
    ax_wave.set_title(r"Exact Nonlinear Cold Whistler ($B_w = 0.85\,B_0$, $t = 0.65$)", color=pal["ink"], fontsize=11)
    ax_wave.tick_params(colors=pal["muted"])
    ax_wave.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_wave.legend(loc="upper right", fontsize=7.8, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_pic_whistler(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `pic-whistler-light.png` and `pic-whistler-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"pic-whistler-{theme}.png"
        png_bytes = _render_pic_whistler_theme(theme)
        written.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        raise RuntimeError(f"Figure drift detected in {out_dir}: {', '.join(drift)}")
    return written


def _render_vlasov_weibel_theme(theme: str) -> bytes:
    """Render two-panel `vlasov-weibel` figure from certified `(64, 48)` vs `(128, 72)` 1D3V Vlasov-Maxwell pack."""
    pal = PALETTES[theme]
    pack_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel" / "data.h5"

    with h5py.File(pack_h5, "r") as h5:
        t_lan = np.asarray(h5["landau/time"][()], dtype=np.float64)
        ez_lan = np.asarray(h5["landau/mode_ez_amp"][()], dtype=np.float64)
        ue_lan_c = np.asarray(h5["landau/coarse_electric_energy"][()], dtype=np.float64)
        lan_sum = np.asarray(h5["landau/dispersion_summary"][()], dtype=np.float64)

        t_whi = np.asarray(h5["warm_whistler/time"][()], dtype=np.float64)
        br_whi = np.asarray(h5["warm_whistler/mode_br_amp"][()], dtype=np.float64)
        br_whi_c = np.asarray(h5["warm_whistler/coarse_mode_br_amp"][()], dtype=np.float64)
        whi_sum = np.asarray(h5["warm_whistler/dispersion_summary"][()], dtype=np.float64)

        t_wei = np.asarray(h5["thermal_weibel/time"][()], dtype=np.float64)
        by_wei = np.asarray(h5["thermal_weibel/mode_by_amp"][()], dtype=np.float64)
        ub_wei = np.asarray(h5["thermal_weibel/magnetic_energy"][()], dtype=np.float64)
        ub_wei_c = np.asarray(h5["thermal_weibel/coarse_magnetic_energy"][()], dtype=np.float64)
        an_wei = np.asarray(h5["thermal_weibel/anisotropy_ratio"][()], dtype=np.float64)
        an_wei_c = np.asarray(h5["thermal_weibel/coarse_anisotropy_ratio"][()], dtype=np.float64)
        etot_wei = np.asarray(h5["thermal_weibel/total_energy"][()], dtype=np.float64)
        wei_sum = np.asarray(h5["thermal_weibel/dispersion_summary"][()], dtype=np.float64)

    plt.rcParams.update({"font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "axes.edgecolor": pal["grid"]})
    fig, (ax_lin, ax_sat) = plt.subplots(1, 2, figsize=(11.6, 5.0), facecolor=pal["bg"])

    # Left panel: 4+ e-foldings of Landau damping, warm Whistler damping, and thermal Weibel growth vs Fried-Conte
    ax_lin.set_facecolor(pal["panel"])
    gam_lan_fc = float(lan_sum[1])
    gam_whi_fc = float(whi_sum[1])
    gam_wei_fc = float(wei_sum[0])

    ax_lin.semilogy(
        t_lan,
        np.maximum(ez_lan / max(float(ez_lan[0]), 1.0e-30), 1.0e-6),
        color=pal["bulk"],
        lw=1.7,
        alpha=0.92,
        label="1D3V Landau $|E_{z,k_1}|$ (128x72)",
    )
    t_l_ref = np.linspace(3.0, 19.0, 80, dtype=np.float64)
    idx_l0 = int(np.argmin(np.abs(t_lan - 3.0)))
    env_l0 = max(float(np.max(ez_lan[max(0, idx_l0 - 3) : idx_l0 + 4])) / max(float(ez_lan[0]), 1.0e-30), 1.0e-4)
    ax_lin.semilogy(
        t_l_ref,
        env_l0 * np.exp(gam_lan_fc * (t_l_ref - float(t_lan[idx_l0]))),
        color=pal["ink"],
        lw=1.6,
        ls="--",
        label=rf"Fried-Conte $\gamma_L = {gam_lan_fc:.4f}$",
    )

    ax_lin.semilogy(
        t_whi,
        br_whi / max(float(br_whi[0]), 1.0e-30),
        color=pal["seam"],
        lw=2.1,
        label="1D3V Warm Whistler $|B_{R,k_1}|$ (128x72)",
    )
    ax_lin.semilogy(
        t_whi[::10],
        br_whi_c[::10] / max(float(br_whi_c[0]), 1.0e-30),
        color=pal["seam"],
        lw=0.0,
        marker="s",
        ms=4.0,
        label="Warm Whistler coarse (64x48)",
    )
    t_w_ref = np.linspace(13.5, 31.8, 80, dtype=np.float64)
    idx_w0 = int(np.argmin(np.abs(t_whi - 13.5)))
    ax_lin.semilogy(
        t_w_ref,
        (float(br_whi[idx_w0]) / max(float(br_whi[0]), 1.0e-30))
        * np.exp(gam_whi_fc * (t_w_ref - float(t_whi[idx_w0]))),
        color=pal["bc"],
        lw=1.6,
        ls=":",
        label=rf"Fried-Conte $\gamma_W = +{gam_whi_fc:.4f}$",
    )

    ax_lin.semilogy(
        t_wei,
        by_wei / max(float(by_wei[0]), 1.0e-30),
        color=pal["ib"],
        lw=2.1,
        label="1D3V Thermal Weibel $|B_{y,k_1}|$ (128x72)",
    )
    t_b_ref = np.linspace(5.0, 30.2, 80, dtype=np.float64)
    idx_b0 = int(np.argmin(np.abs(t_wei - 5.0)))
    ax_lin.semilogy(
        t_b_ref,
        (float(by_wei[idx_b0]) / max(float(by_wei[0]), 1.0e-30))
        * np.exp(gam_wei_fc * (t_b_ref - float(t_wei[idx_b0]))),
        color=pal["ink"],
        lw=1.6,
        ls="-.",
        label=rf"Fried-Conte $\gamma_{{Tb}} = +{gam_wei_fc:.4f}$",
    )
    _ = ue_lan_c
    ax_lin.set_xlim(0.0, 52.5)
    ax_lin.set_ylim(2.0e-4, 4.0e3)
    ax_lin.set_xlabel(r"Normalized time $\omega_{pe} t$", color=pal["ink"])
    ax_lin.set_ylabel("Normalized fundamental Fourier amplitude", color=pal["ink"])
    ax_lin.set_title("1D3V Fourier-Hermite vs Exact Fried-Conte Rates", color=pal["ink"], fontsize=10.8)
    ax_lin.tick_params(colors=pal["muted"])
    ax_lin.grid(True, which="both", color=pal["grid"], alpha=0.25, lw=0.6)
    leg1 = ax_lin.legend(loc="lower right", fontsize=7.3, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg1.get_texts():
        txt.set_color(pal["ink"])

    # Right panel: Thermal Weibel nonlinear magnetic saturation, anisotropy isotropization & energy conservation
    ax_sat.set_facecolor(pal["panel"])
    ub_scale = max(float(np.max(ub_wei)), 1.0e-30)
    an_scale = max(float(an_wei[0]), 1.0)
    ax_sat.plot(
        t_wei,
        ub_wei / ub_scale,
        color=pal["ib"],
        lw=2.2,
        label=r"Magnetic energy $U_B(t) / U_{B,\max}$ (128x72)",
    )
    ax_sat.plot(
        t_wei[::10],
        ub_wei_c[::10] / ub_scale,
        color=pal["ib"],
        lw=0.0,
        marker="o",
        ms=4.2,
        label=r"Magnetic energy coarse (64x48)",
    )
    ax_sat.plot(
        t_wei,
        an_wei / an_scale,
        color=pal["bulk"],
        lw=2.1,
        label=r"Anisotropy $(T_\perp / T_\parallel) / A_0$ (128x72)",
    )
    ax_sat.plot(
        t_wei[::10],
        an_wei_c[::10] / an_scale,
        color=pal["seam"],
        lw=0.0,
        marker="s",
        ms=4.0,
        label=r"Anisotropy coarse (64x48)",
    )
    e_rel = np.abs(etot_wei - etot_wei[0]) / max(abs(float(etot_wei[0])), 1.0e-30)
    ax_sat.plot(
        t_wei,
        np.zeros_like(t_wei) + float(np.max(e_rel)),
        color=pal["bc"],
        lw=1.6,
        ls="--",
        label=rf"Max $|\Delta E_{{\mathrm{{tot}}}}| / E_0 = {float(np.max(e_rel)):.2e}$",
    )
    ax_sat.set_xlim(0.0, float(t_wei[-1]))
    ax_sat.set_ylim(-0.05, 1.18)
    ax_sat.set_xlabel(r"Normalized time $\omega_{pe} t$", color=pal["ink"])
    ax_sat.set_ylabel("Normalized saturation & anisotropy observables", color=pal["ink"])
    ax_sat.set_title("Thermal Weibel Nonlinear Saturation & Energy Balance", color=pal["ink"], fontsize=10.8)
    ax_sat.tick_params(colors=pal["muted"])
    ax_sat.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)
    leg2 = ax_sat.legend(loc="center left", fontsize=7.5, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["ink"])

    fig.tight_layout()
    return _save_deterministic_png(fig)


def generate_vlasov_weibel(out_dir: Path, check_only: bool = False) -> list[str]:
    """Generate or verify `vlasov-weibel-light.png` and `vlasov-weibel-dark.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    written: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"vlasov-weibel-{theme}.png"
        png_bytes = _render_vlasov_weibel_theme(theme)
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
    "mms-ns-sphere": generate_mms_ns_sphere,
    "compressible-bl": generate_compressible_bl,
    "nagata-sphere": generate_nagata_sphere,
    "becker-mhd": generate_becker_mhd,
    "mhd-tgv-budgets": generate_mhd_tgv_budgets,
    "chapelier-tgv": generate_chapelier_tgv,
    "pec-cavity-coil": generate_pec_cavity_coil,
    "fresnel-slab": generate_fresnel_slab,
    "pic-whistler": generate_pic_whistler,
    "vlasov-weibel": generate_vlasov_weibel,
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
