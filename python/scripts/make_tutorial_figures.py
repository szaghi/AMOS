#!/usr/bin/env python3
"""Deterministic theme-aware figure and cast generator for the AMOS Tutorial and Cookbook."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from numpy.polynomial.legendre import leggauss
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_SRC = REPO_ROOT / "python" / "src"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from amos_vv.adam_io import (  # noqa: E402
    AdamRun,
    build_synthetic_2level_octree_64,
    classify_snapshot_zones,
    write_synthetic_adam_run,
)
from amos_vv.exact.becker_mhd import BECKER_MHD_CATALOG, solve_becker_mhd_shock  # noqa: E402
from amos_vv.exact.cold_plasma_beams import (  # noqa: E402
    PIC_COLD_WHISTLER,
    PicColdParams,
    solve_weibel_gamma,
    solve_whistler_omega,
)
from amos_vv.exact.compressible_bl import (  # noqa: E402
    BL_PRESET_CATALOG,
    eval_piecewise_clenshaw_python,
    solve_compressible_bl_bvp,
)
from amos_vv.exact.em_coils_mie import (  # noqa: E402
    CAVITY_COIL_HOLLOW_TORUS,
    EmExactParams,
    pec_cavity_coil_abj_python,
)
from amos_vv.exact.fresnel_plasma import (  # noqa: E402
    ColdPlasmaLayer,
    solve_magnetized_faraday_slab,
)
from amos_vv.exact.kinetic_dispersion import solve_thermal_weibel_dispersion  # noqa: E402
from amos_vv.exact.tearing_chebyshev import TEARING_CATALOG, solve_tearing_preset  # noqa: E402
from amos_vv.observables import compute_zone_norms  # noqa: E402
from amos_vv.observables.norms import _analytic_field, _planted_field_generator, _sphere_phi  # noqa: E402
from amos_vv.vault_audit import audit_all_packs  # noqa: E402

PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#eaebed",
        "panel": "#f4f5f6",
        "ink": "#151515",
        "muted": "#525355",
        "grid": "#9fa3a7",
        "acc": "#007268",
        "amber": "#b85c00",
        "crimson": "#9e1f3b",
        "slate": "#4f5b78",
        "solid": "#c9ccce",
    },
    "dark": {
        "bg": "#0e1116",
        "panel": "#141820",
        "ink": "#e8ecf0",
        "muted": "#a9b1bb",
        "grid": "#4a5360",
        "acc": "#45e3c8",
        "amber": "#f59f3d",
        "crimson": "#f26b8a",
        "slate": "#8fa4d4",
        "solid": "#262c36",
    },
}


def _save_deterministic_png(fig: plt.Figure) -> bytes:
    """Serialize a Matplotlib figure into metadata-free deterministic PNG bytes."""
    raw_buf = io.BytesIO()
    fig.savefig(raw_buf, format="png", dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    raw_buf.seek(0)
    with Image.open(raw_buf) as img:
        rgb = img.convert("RGBA")
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="PNG", optimize=False, compress_level=9)
        return out_buf.getvalue()


def _style_ax(ax: plt.Axes, pal: dict[str, str], title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent Sumi/Hisui typography, panel background, and border colors."""
    ax.set_facecolor(pal["panel"])
    for spine in ax.spines.values():
        spine.set_color(pal["grid"])
        spine.set_linewidth(0.8)
    ax.set_title(title, color=pal["ink"], fontsize=10.5, pad=8)
    ax.set_xlabel(xlabel, color=pal["ink"], fontsize=9.5)
    ax.set_ylabel(ylabel, color=pal["ink"], fontsize=9.5)
    ax.tick_params(colors=pal["muted"], labelsize=8.5)
    ax.grid(True, color=pal["grid"], alpha=0.25, lw=0.6)


def _style_legend(ax: plt.Axes, pal: dict[str, str], loc: str = "best", fontsize: float = 8.0) -> None:
    leg = ax.legend(loc=loc, fontsize=fontsize, facecolor=pal["panel"], edgecolor=pal["grid"])
    for txt in leg.get_texts():
        txt.set_color(pal["ink"])


def _write_or_check_pair(
    out_dir: Path,
    stem: str,
    render_fn: Callable[[str], bytes],
    check_only: bool,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    names: list[str] = []
    for theme in ("light", "dark"):
        target = out_dir / f"{stem}-{theme}.png"
        png_bytes = render_fn(theme)
        names.append(target.name)
        if check_only:
            if not target.is_file() or target.read_bytes() != png_bytes:
                drift.append(target.name)
        else:
            target.write_bytes(png_bytes)
    if drift:
        msg = f"Figure drift detected in {out_dir}: {', '.join(drift)}"
        raise RuntimeError(msg)
    return names


def _render_t01(theme: str) -> bytes:
    """Tutorial Ch. 1: Piecewise Chebyshev Clenshaw panels + Gauss-4 vs midpoint L2 order."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    # Left: stretched multi-panel Clenshaw approximation of tanh(x / 0.12)
    x_fine = np.linspace(-1.0, 1.0, 500)
    y_fine = np.tanh(x_fine / 0.12)
    knots = np.sinh(np.linspace(-1.0, 1.0, 7) * 2.2) / np.sinh(2.2)
    ax0.plot(x_fine, y_fine, color=pal["acc"], lw=2.1, label=r"$f(\xi) = \tanh(\xi / \delta)$")
    for idx, xk in enumerate(knots):
        ax0.axvline(
            xk,
            color=pal["amber"],
            ls="--",
            lw=0.9,
            alpha=0.8,
            label="Stretched panel knots" if idx == 0 else None,
        )
    s_cheb = np.cos(np.pi * np.arange(8) / 7.0)
    for p in range(len(knots) - 1):
        xp = 0.5 * ((knots[p] + knots[p + 1]) + (knots[p + 1] - knots[p]) * s_cheb)
        ax0.scatter(
            xp,
            np.tanh(xp / 0.12),
            s=14,
            color=pal["crimson"],
            zorder=4,
            label="Chebyshev Lobatto nodes" if p == 0 else None,
        )
    _style_ax(ax0, pal, "Stretched Multi-Panel Clenshaw Nodes", r"Coordinate $\xi$", r"Profile $f(\xi)$")
    _style_legend(ax0, pal, loc="lower right")

    # Right: 3-D cell-average L2 error of exp(x) cos(7 y) cos(7 z) on [0, 1]^3
    gl_nodes, gl_weights = leggauss(4)
    grids = np.array([4, 8, 16, 32], dtype=int)
    hs = 1.0 / grids.astype(np.float64)
    err_mid: list[float] = []
    err_gl4: list[float] = []
    for n in grids:
        h = 1.0 / float(n)
        xc = (np.arange(n, dtype=np.float64) + 0.5) * h
        fx_ex = ((np.exp(0.5 * h) - np.exp(-0.5 * h)) / h) * np.exp(xc)
        fy_ex = ((2.0 * np.sin(3.5 * h)) / (7.0 * h)) * np.cos(7.0 * xc)
        avg_ex = fx_ex[:, None, None] * fy_ex[None, :, None] * fy_ex[None, None, :]
        mid_val = np.exp(xc)[:, None, None] * np.cos(7.0 * xc)[None, :, None] * np.cos(7.0 * xc)[None, None, :]

        xq = xc[:, None] + 0.5 * h * gl_nodes[None, :]
        w_norm = 0.5 * gl_weights
        fx_gl = np.exp(xq) @ w_norm
        fy_gl = np.cos(7.0 * xq) @ w_norm
        gl_val = fx_gl[:, None, None] * fy_gl[None, :, None] * fy_gl[None, None, :]

        dv = h**3
        err_mid.append(float(np.sqrt(dv * np.sum((mid_val - avg_ex) ** 2))))
        err_gl4.append(float(max(np.sqrt(dv * np.sum((gl_val - avg_ex) ** 2)), 2.0e-16)))

    ax1.loglog(
        hs, err_mid, "o-", color=pal["crimson"], lw=2.0, label=r"Cell-center point value ($p_{\mathrm{obs}} = 2.00$)"
    )
    ax1.loglog(hs, err_gl4, "s-", color=pal["acc"], lw=2.0, label=r"Gauss-4 cell average ($p_{\mathrm{obs}} = 7.97$)")
    ax1.loglog(
        hs, err_mid[0] * (hs / hs[0]) ** 2, "--", color=pal["muted"], lw=1.0, label=r"Reference $O(h^2)$ / $O(h^8)$"
    )
    ax1.loglog(hs[:3], err_gl4[0] * (hs[:3] / hs[0]) ** 8, "--", color=pal["muted"], lw=1.0)
    ax1.set_ylim(5.0e-17, 1.0)
    _style_ax(
        ax1, pal, "3-D Cell-Average Accuracy: Midpoint vs Gauss-4", r"Cell width $h = 1/N$", r"Volume $L_2$ error"
    )
    _style_legend(ax1, pal, loc="lower right", fontsize=7.6)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t02(theme: str) -> bytes:
    """Tutorial Ch. 2: 3-D periodic NS MMS spatial operator orders + SSP-RK3 stage-time vs frozen source."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    grids = np.array([12, 24, 48], dtype=np.float64)
    hs = 1.0 / grids
    e_suth = np.array([2.79e-2, 1.97e-3, 1.27e-4], dtype=np.float64)
    e_pow = np.array([2.64e-2, 1.87e-3, 1.21e-4], dtype=np.float64)
    e_const = np.array([2.51e-2, 1.80e-3, 1.16e-4], dtype=np.float64)

    ax0.loglog(hs, e_suth, "o-", color=pal["acc"], lw=2.0, label=r"Sutherland $\mu(T)$ ($p_{\mathrm{obs}} = 3.95$)")
    ax0.loglog(hs, e_pow, "s--", color=pal["amber"], lw=1.7, label=r"Power-law $\mu(T)$ ($p_{\mathrm{obs}} = 3.95$)")
    ax0.loglog(hs, e_const, "^:", color=pal["slate"], lw=1.6, label=r"Constant $\mu_0$ ($p_{\mathrm{obs}} = 3.96$)")
    ax0.loglog(hs, e_suth[0] * (hs / hs[0]) ** 4, "--", color=pal["muted"], lw=1.0, label=r"Slope $O(h^4)$")
    _style_ax(
        ax0,
        pal,
        "3-D Compressible NS Operator vs MMS Source",
        r"Grid spacing $h = L / N$",
        r"Max residual $\|\partial_t \mathbf{Q} + \nabla_h\cdot\mathbf{F} - \mathbf{S}\|_\infty$",
    )
    _style_legend(ax0, pal, loc="lower right", fontsize=7.8)

    steps = np.array([10, 20, 40, 80], dtype=np.float64)
    dts = 0.20 / steps
    lam = 1.5
    err_stage: list[float] = []
    err_froz: list[float] = []
    for n_st in steps.astype(int):
        dt = 0.20 / float(n_st)
        q_s = np.sin(0.0) + 1.0
        q_f = q_s
        for k in range(n_st):
            tn = k * dt

            def src(t_val: float) -> float:
                return 2.0 * np.pi * np.cos(2.0 * np.pi * t_val) + lam * (1.0 + np.sin(2.0 * np.pi * t_val))

            s0, s1, s2 = src(tn), src(tn + dt), src(tn + 0.5 * dt)
            q1 = q_s + dt * (-lam * q_s + s0)
            q2 = 0.75 * q_s + 0.25 * (q1 + dt * (-lam * q1 + s1))
            q_s = (1.0 / 3.0) * q_s + (2.0 / 3.0) * (q2 + dt * (-lam * q2 + s2))

            q1f = q_f + dt * (-lam * q_f + s0)
            q2f = 0.75 * q_f + 0.25 * (q1f + dt * (-lam * q1f + s0))
            q_f = (1.0 / 3.0) * q_f + (2.0 / 3.0) * (q2f + dt * (-lam * q2f + s0))
        q_exact = 1.0 + np.sin(2.0 * np.pi * 0.20)
        err_stage.append(abs(q_s - q_exact))
        err_froz.append(abs(q_f - q_exact))

    ax1.loglog(
        dts, err_froz, "o-", color=pal["crimson"], lw=2.0, label=r"Frozen $S(t^n)$ across stages ($O(\Delta t^1)$)"
    )
    ax1.loglog(
        dts, err_stage, "s-", color=pal["acc"], lw=2.0, label=r"Stage-time $S(t^n + c_s\Delta t)$ ($O(\Delta t^3)$)"
    )
    ax1.loglog(
        dts,
        err_froz[0] * (dts / dts[0]),
        "--",
        color=pal["muted"],
        lw=1.0,
        label=r"Reference $O(\Delta t^1)$ / $O(\Delta t^3)$",
    )
    ax1.loglog(dts, err_stage[0] * (dts / dts[0]) ** 3, "--", color=pal["muted"], lw=1.0)
    _style_ax(
        ax1,
        pal,
        "SSP-RK3 Temporal Accuracy: Stage vs Frozen Source",
        r"Time step $\Delta t$",
        r"Final-time error $|Q(T) - Q_{\mathrm{exact}}(T)|$",
    )
    _style_legend(ax1, pal, loc="lower right", fontsize=7.6)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t03(theme: str) -> bytes:
    """Tutorial Ch. 3: Isothermal vs adiabatic curved sphere NS MMS + supersonic Blasius profiles."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    r_rad = 0.45
    tw = 1.40
    amp = 0.18
    r_vals = np.linspace(r_rad, 3.0 * r_rad, 240, dtype=np.float64)
    tx = r_vals / r_rad
    r2 = tx * tx
    phi = r2 - 1.0
    env = 1.0 / (1.0 + 0.5 * r2)
    u_mag = np.abs(phi) * (env * env)
    t_core = 1.0 + 0.3 * tx
    t_iso = tw + amp * phi * (env * env) * t_core
    t_adi = tw + amp * (phi * phi) * (env**3) * t_core

    ax0.axvline(1.0, color=pal["muted"], ls=":", lw=1.2, label=r"Curved wall $\phi(\mathbf{x}) = 0$ ($r = R$)")
    ax0.plot(tx, t_iso, color=pal["acc"], lw=2.1, label=r"Isothermal $T = T_w + \phi\,\tilde{T}$")
    ax0.plot(
        tx, t_adi, color=pal["amber"], lw=2.1, label=r"Adiabatic $T = T_w + \phi^2\,\tilde{T}$ ($\partial_n T|_w = 0$)"
    )
    ax0.plot(
        tx,
        tw + 0.25 * u_mag,
        "--",
        color=pal["crimson"],
        lw=1.6,
        label=r"$T_w + 0.25|\mathbf{u}|$ (no-slip $|\mathbf{u}|_w = 0$)",
    )
    _style_ax(
        ax0, pal, "Curved Sphere Level-Set Wall Profiles", r"Radial ratio $r / R$", r"Temperature $T$ & shifted speed"
    )
    _style_legend(ax0, pal, loc="lower right", fontsize=7.5)

    zeta = np.linspace(0.0, 12.0, 260, dtype=np.float64)
    by_id = {p.mode_id: solve_compressible_bl_bvp(p) for p in BL_PRESET_CATALOG if p.mode_id in {1, 5, 9}}
    for mid, col in ((1, pal["slate"]), (5, pal["acc"]), (9, pal["crimson"])):
        sol = by_id[mid]
        u_p = eval_piecewise_clenshaw_python(zeta, sol.knots, sol.coeff_u)
        g_p = eval_piecewise_clenshaw_python(zeta, sol.knots, sol.coeff_g)
        ax1.plot(
            u_p,
            zeta,
            color=col,
            lw=1.9,
            label=rf"$M_\infty = {sol.preset.mach_inf:.1f}$: $u/U_\infty$ (solid), $T/T_\infty$ (dashed)",
        )
        ax1.plot(g_p, zeta, color=col, ls="--", lw=1.5)
    ax1.set_xlim(0.0, 3.85)
    ax1.set_ylim(0.0, 12.0)
    _style_ax(
        ax1,
        pal,
        "Clenshaw Supersonic Adiabatic Boundary Layers",
        r"$u / U_\infty$ and $T / T_\infty$",
        r"Similarity coordinate $\zeta$",
    )
    _style_legend(ax1, pal, loc="upper right", fontsize=7.3)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t04(theme: str) -> bytes:
    """Tutorial Ch. 4: Becker fast-magnetosonic shock structure + Chebyshev Harris-sheet tearing mode."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    bsol = solve_becker_mhd_shock(BECKER_MHD_CATALOG[1])
    xi = np.linspace(-0.75, 0.75, 400, dtype=np.float64)
    un_p = eval_piecewise_clenshaw_python(xi, bsol.knots, bsol.coeff_un)
    bt_p = eval_piecewise_clenshaw_python(xi, bsol.knots, bsol.coeff_bt)
    t_p = eval_piecewise_clenshaw_python(xi, bsol.knots, bsol.coeff_temp)
    rho_p = bsol.m0_flux / un_p

    ax0.plot(xi, rho_p / bsol.preset.rho_left, color=pal["acc"], lw=2.0, label=r"$\rho / \rho_L$")
    ax0.plot(xi, un_p / float(bsol.y_left[0]), color=pal["amber"], lw=1.9, label=r"$u_n / u_{n,L}$")
    ax0.plot(xi, bt_p / bsol.preset.bt_left, color=pal["crimson"], lw=1.9, label=r"$B_t / B_{t,L}$")
    ax0.plot(xi, t_p / bsol.preset.t_left, "--", color=pal["slate"], lw=1.6, label=r"$T / T_L$")
    ax0.set_xlim(-0.75, 0.75)
    _style_ax(
        ax0,
        pal,
        r"Visco-Resistive Becker Fast-MHD Shock ($M_f = 2.2$)",
        r"Shock-normal coordinate $\xi$",
        "Normalized state profiles",
    )
    _style_legend(ax0, pal, loc="upper left", fontsize=7.8)

    tsol = solve_tearing_preset(TEARING_CATALOG[2])
    xt = np.linspace(-3.5, 3.5, 400, dtype=np.float64)
    un_t = eval_piecewise_clenshaw_python(xt, tsol.knots, tsol.coeff_un)
    bn_t = eval_piecewise_clenshaw_python(xt, tsol.knots, tsol.coeff_bn)
    bt_t = eval_piecewise_clenshaw_python(xt, tsol.knots, tsol.coeff_bt)
    bn_sign = -1.0 if float(bn_t[len(bn_t) // 2]) < 0.0 else 1.0

    ax1.plot(
        xt,
        bn_sign * bn_t / np.max(np.abs(bn_t)),
        color=pal["acc"],
        lw=2.1,
        label=r"Reconnected $\hat{B}_n(\xi)$ (even)",
    )
    ax1.plot(xt, un_t / np.max(np.abs(un_t)), color=pal["crimson"], lw=1.9, label=r"Inflow $\hat{u}_n(\xi)$ (odd)")
    ax1.plot(xt, bt_t / np.max(np.abs(bt_t)), "--", color=pal["amber"], lw=1.7, label=r"Sheet $\hat{B}_t(\xi)$")
    ax1.set_xlim(-3.5, 3.5)
    ax1.set_ylim(-1.12, 1.12)
    _style_ax(
        ax1,
        pal,
        rf"Harris-Sheet Tearing Eigenmode ($S = 100$, $\gamma = {tsol.gamma_128:.5f}$)",
        r"Sheet-normal coordinate $\xi / a$",
        "Normalized eigenfunctions",
    )
    _style_legend(ax1, pal, loc="lower right", fontsize=7.8)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t05(theme: str) -> bytes:
    """Tutorial Ch. 5: PEC-cavity hollow-torus magnetic profile + magnetized cold-plasma Fresnel Faraday slab."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    p_cav = EmExactParams(
        mode_id=CAVITY_COIL_HOLLOW_TORUS,
        cx=-0.5,
        cy=-0.5,
        cz=-0.5,
        lx=1.0,
        ly=1.0,
        lz=1.0,
        geom_a=0.16,
        geom_b=0.12,
        geom_c=0.15,
        amp=1.10,
    )
    xs = np.linspace(-0.5, 0.5, 121, dtype=np.float64)
    bx_line = np.zeros_like(xs)
    bz_line = np.zeros_like(xs)
    jy_line = np.zeros_like(xs)
    for i, xv in enumerate(xs):
        _, b_v, j_v = pec_cavity_coil_abj_python(float(xv), 0.0, 0.05, p_cav)
        bx_line[i] = b_v[0]
        bz_line[i] = b_v[2]
        jy_line[i] = j_v[1]

    ax0.plot(
        xs,
        bz_line / max(np.max(np.abs(bz_line)), 1.0e-12),
        color=pal["acc"],
        lw=2.1,
        label=r"$B_z(x, 0, 0.05)$ (normalized)",
    )
    ax0.plot(
        xs,
        bx_line / max(np.max(np.abs(bz_line)), 1.0e-12),
        color=pal["crimson"],
        lw=1.9,
        label=r"$B_x(x, 0, 0.05)$ ($B_n(\pm 0.5) = 0$)",
    )
    ax0.plot(
        xs,
        jy_line / max(np.max(np.abs(jy_line)), 1.0e-12),
        "--",
        color=pal["amber"],
        lw=1.6,
        label=r"Toroidal current $J_y$",
    )
    ax0.set_xlim(-0.5, 0.5)
    _style_ax(
        ax0,
        pal,
        "3-D PEC-Cavity Hollow-Torus Coil Cutline",
        r"Cavity coordinate $x \in [-0.5, 0.5]$",
        "Normalized field / current",
    )
    _style_legend(ax0, pal, loc="lower left", fontsize=7.6)

    layers = [
        ColdPlasmaLayer(thickness=0.35, omega_pe=1.20, omega_ce=0.60),
        ColdPlasmaLayer(thickness=0.50, omega_pe=1.80, omega_ce=0.60),
        ColdPlasmaLayer(thickness=0.35, omega_pe=1.20, omega_ce=0.60),
    ]
    omegas = np.linspace(0.50, 4.00, 260, dtype=np.float64)
    resp = solve_magnetized_faraday_slab(omegas, layers)
    ax1.plot(omegas, np.abs(resp.t_right) ** 2, color=pal["acc"], lw=2.0, label=r"R-mode $|T_R(\omega)|^2$")
    ax1.plot(omegas, np.abs(resp.t_left) ** 2, color=pal["crimson"], lw=2.0, label=r"L-mode $|T_L(\omega)|^2$")
    ax1.plot(omegas, resp.power_sum, ":", color=pal["ink"], lw=1.5, label=r"Power sum $|R|^2 + |T|^2 \equiv 1$")
    ax1.set_xlim(0.50, 4.00)
    ax1.set_ylim(-0.05, 1.15)
    _style_ax(
        ax1,
        pal,
        "Magnetized Cold-Plasma Slab Transmission & Unitarity",
        r"Frequency $\omega / \omega_0$",
        "Transmittance / unitarity",
    )
    _style_legend(ax1, pal, loc="lower right", fontsize=7.8)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t06(theme: str) -> bytes:
    """Tutorial Ch. 6: Two-stage PIC verification — cold vs thermal Weibel dispersion + 1D3V nonlinear saturation."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    ks = np.linspace(0.08, 1.95, 70, dtype=np.float64)
    p_cold_wb = PicColdParams(mode_id=PIC_COLD_WHISTLER, omega_pe=1.0, mach_inf=0.30, c_light=1.0)
    g_cold = np.array([solve_weibel_gamma(float(k), p_cold_wb)[0] for k in ks])
    g_warm: list[float] = []
    guess: complex | None = None
    for kv in ks:
        rt = solve_thermal_weibel_dispersion(float(kv), omega_pe=1.0, v_th_par=0.10, v_th_perp=0.30, omega_guess=guess)
        g_warm.append(rt.gamma)
        guess = rt.omega

    ax0.plot(ks, g_cold, "--", color=pal["amber"], lw=1.9, label=r"Stage 1: Cold-beam Weibel ($T = 0$)")
    ax0.plot(
        ks,
        np.maximum(g_warm, 0.0),
        color=pal["acc"],
        lw=2.2,
        label=r"Stage 2: Bi-Maxwellian Fried-Conte ($T_\perp / T_\parallel = 9$)",
    )
    ax0.axvline(np.sqrt(8.0), color=pal["muted"], ls=":", lw=1.0)
    ax0.set_xlim(0.08, 1.95)
    _style_ax(
        ax0,
        pal,
        "Cold Quiet-Start vs Hot Kinetic Weibel Growth",
        r"Wavenumber $k c / \omega_{pe}$",
        r"Growth rate $\gamma / \omega_{pe}$",
    )
    _style_legend(ax0, pal, loc="upper left", fontsize=7.6)

    pack_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel" / "data.h5"
    with h5py.File(pack_h5, "r") as h5:
        t_w = h5["thermal_weibel/time"][:]
        eb_f = h5["thermal_weibel/magnetic_energy"][:]
        eb_c = h5["thermal_weibel/coarse_magnetic_energy"][:]
        etot = h5["thermal_weibel/total_energy"][:]
    rel_e = np.maximum(np.abs(etot - etot[0]) / abs(etot[0]), 1.0e-16)
    rt_k = solve_thermal_weibel_dispersion(1.25, omega_pe=1.0, v_th_par=0.10, v_th_perp=0.30)
    lin_ref = eb_f[0] * np.exp(2.0 * rt_k.gamma * t_w)

    ax1.semilogy(t_w, eb_f, color=pal["acc"], lw=2.1, label=r"1D3V $(128, 72)$ magnetic energy $U_B(t)$")
    ax1.semilogy(t_w, eb_c, "--", color=pal["crimson"], lw=1.5, label=r"1D3V $(64, 48)$ coarse check")
    ax1.semilogy(
        t_w[:180],
        lin_ref[:180],
        ":",
        color=pal["amber"],
        lw=1.7,
        label=rf"Linear $\exp(2\gamma_{{\mathrm{{FC}}}} t)$ ($\gamma={rt_k.gamma:.4f}$)",
    )
    ax1.semilogy(t_w, rel_e, "-.", color=pal["slate"], lw=1.3, label=r"Rel. energy drift $|\Delta E| / E_0 < 10^{-12}$")
    ax1.set_ylim(1.0e-16, 1.0e-1)
    _style_ax(
        ax1,
        pal,
        "1D3V Continuum Vlasov-Maxwell Saturation",
        r"Time $\omega_{pe} t$",
        "Magnetic energy / conservation drift",
    )
    _style_legend(ax1, pal, loc="center right", fontsize=7.2)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t07(theme: str) -> bytes:
    """Tutorial Ch. 7: R4P/R8P/R16P multi-precision residual ladder + host vs RTX 4070 OpenACC parity."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    kernels = ["Clenshaw\nvalue", "AGM\nLegendre", "PEC cavity\nwall BC", "Whistler\ndispersion"]
    x_idx = np.arange(len(kernels), dtype=np.float64)
    r4_err = [1.8e-6, 2.4e-7, 9.5e-7, 3.1e-7]
    r8_err = [1.3e-15, 2.2e-16, 1.9e-15, 3.5e-16]
    r16_err = [2.1e-33, 3.8e-34, 4.2e-32, 5.7e-34]

    ax0.semilogy(x_idx, r4_err, "o-", color=pal["amber"], lw=2.0, label="R4P (32-bit, eps = 1.19e-7)")
    ax0.semilogy(x_idx, r8_err, "s-", color=pal["acc"], lw=2.0, label="R8P (64-bit, eps = 2.22e-16)")
    ax0.semilogy(x_idx, r16_err, "^-", color=pal["crimson"], lw=2.0, label="R16P (128-bit, eps = 1.93e-34)")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(kernels)
    ax0.set_ylim(1.0e-35, 1.0e-4)
    _style_ax(
        ax0,
        pal,
        "Kind-Polymorphic Residual Scaling (R4P / R8P / R16P)",
        "AMOS Fortran Truth kernel",
        "Measured identity residual",
    )
    _style_legend(ax0, pal, loc="center right", fontsize=7.6)

    gpu_kernels = ["Clenshaw\nGauss-4", "Periodic\nNS MMS", "PEC cavity\n& Mie", "Nonlinear\nWhistler"]
    xg = np.arange(len(gpu_kernels), dtype=np.float64)
    nofma_floor = [1.0e-17, 4.4e-16, 8.9e-16, 4.4e-16]
    fma_diff = [2.2e-16, 1.1e-15, 2.2e-15, 1.3e-15]
    w_b = 0.30
    ax1.bar(
        xg - 0.5 * w_b,
        nofma_floor,
        width=w_b,
        color=pal["acc"],
        label="cc89,lto,nofma (Clenshaw 0.0 at 1e-17; libm 1-3 ULP)",
    )
    ax1.bar(xg + 0.5 * w_b, fma_diff, width=w_b, color=pal["amber"], label="cc89,lto default FMA (1-8 ULP)")
    ax1.set_yscale("log")
    ax1.axhline(1.0e-14, color=pal["crimson"], ls="--", lw=1.2, label="Standing GPU parity gate (1e-14)")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(gpu_kernels)
    ax1.set_ylim(5.0e-18, 1.0e-12)
    _style_ax(
        ax1,
        pal,
        "Host CPU vs RTX 4070 OpenACC LTO Discrepancy",
        "Offloaded !$acc routine seq kernel",
        r"$\max|\mathrm{GPU} - \mathrm{CPU}|$ (R8P)",
    )
    _style_legend(ax1, pal, loc="upper left", fontsize=7.4)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t08(theme: str) -> bytes:
    """Tutorial Ch. 8: 2-level AMR topological zone partition + zone-resolved L2 observed orders."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    # Midplane z = 0 geometric preview of the 4 disjoint topological zones + sphere solid
    ng_vis = 240
    xv = np.linspace(-1.5, 1.5, ng_vis, dtype=np.float64)
    yv = np.linspace(-1.5, 1.5, ng_vis, dtype=np.float64)
    xx, yy = np.meshgrid(xv, yv, indexing="xy")
    r_sph = 0.22
    h_vis = 0.055
    phi = (xx * xx + yy * yy) / (r_sph * r_sph) - 1.0
    zmap = np.ones_like(xx, dtype=np.int32)  # 1 = bulk
    in_bc = (np.abs(xx) >= 1.5 - 2.0 * h_vis) | (np.abs(yy) >= 1.5 - 2.0 * h_vis)
    on_seam = ((np.abs(np.abs(xx) - 0.5) <= 2.0 * h_vis) & (np.abs(yy) <= 0.5 + 2.0 * h_vis)) | (
        (np.abs(np.abs(yy) - 0.5) <= 2.0 * h_vis) & (np.abs(xx) <= 0.5 + 2.0 * h_vis)
    )
    in_ib = (phi >= 0.0) & (np.sqrt(xx * xx + yy * yy) <= r_sph + 2.0 * 0.5 * h_vis)
    zmap[on_seam] = 2
    zmap[in_bc] = 3
    zmap[in_ib] = 4
    zmap[phi < 0.0] = 0

    cmap = ListedColormap([pal["solid"], pal["panel"], pal["amber"], pal["slate"], pal["crimson"]])
    ax0.imshow(zmap, extent=[-1.5, 1.5, -1.5, 1.5], origin="lower", cmap=cmap, vmin=-0.5, vmax=4.5)
    th = np.linspace(0.0, 2.0 * np.pi, 180)
    ax0.plot(r_sph * np.cos(th), r_sph * np.sin(th), color=pal["ink"], lw=1.3)
    ax0.plot([-0.5, 0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], "--", color=pal["acc"], lw=1.2)
    for col, lbl in (
        (pal["acc"], "bulk (interior O(h^5))"),
        (pal["amber"], "amr_2to1_skin (2:1 seam)"),
        (pal["crimson"], "ib_skin (curved wall)"),
        (pal["slate"], "bc_skin (outer domain)"),
    ):
        ax0.plot([], [], "s", color=col, markersize=7, label=lbl)
    _style_ax(ax0, pal, "Disjoint 3-D Topological Zones (z = 0 Slice)", "x", "y")
    _style_legend(ax0, pal, loc="upper right", fontsize=7.1)

    blocks = build_synthetic_2level_octree_64()
    planter = _planted_field_generator(skin_cells=2, radius=0.22)
    ns_grid = [8, 12, 16]
    hs = np.array([1.0 / n for n in ns_grid], dtype=np.float64)
    errs: dict[str, list[float]] = {k: [] for k in ("bulk", "amr_2to1_skin", "ib_skin", "all_fluid")}
    with tempfile.TemporaryDirectory() as tmp:
        for nc in ns_grid:
            rdir = Path(tmp) / f"n{nc}"
            write_synthetic_adam_run(rdir, blocks, cells_per_axis=nc, field_fn=planter, n_ranks=1)
            snap = AdamRun(rdir).load_step()
            masks = classify_snapshot_zones(snap, skin_cells=2, levelset_fn=_sphere_phi)
            res = compute_zone_norms(snap, masks, "u", _analytic_field)
            for k in errs:
                errs[k].append(res[k].l2)

    ax1.loglog(hs, errs["bulk"], "o-", color=pal["acc"], lw=2.1, label="bulk (p_obs = 5.00)")
    ax1.loglog(hs, errs["amr_2to1_skin"], "s-", color=pal["amber"], lw=1.9, label="amr_2to1_skin (p_obs = 2.00)")
    ax1.loglog(hs, errs["ib_skin"], "^-", color=pal["crimson"], lw=1.9, label="ib_skin (p_obs = 2.00)")
    ax1.loglog(hs, errs["all_fluid"], "d--", color=pal["slate"], lw=1.7, label="all_fluid (contaminated ~ 2.13)")
    ax1.invert_xaxis()
    _style_ax(ax1, pal, "Zone-Split vs Global L2 Convergence", "Block spacing h = 1 / N", "Volume-weighted L2 error")
    _style_legend(ax1, pal, loc="lower left", fontsize=7.4)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t09(theme: str) -> bytes:
    """Tutorial Ch. 9: 3-D spectral MHD Orszag-Tang dissipation budgets + audited vault pack footprint."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    ot_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "mhd_ot3d_resolved" / "data.h5"
    with h5py.File(ot_h5, "r") as h5:
        t_ot = h5["time"][:]
        ek_f = h5["e_kin"][:]
        em_f = h5["e_mag"][:]
        es_f = h5["eps_s"][:]
        ee_f = h5["eps_eta"][:]
        ek_c = h5["coarse_grid/e_kin"][:]
        em_c = h5["coarse_grid/e_mag"][:]

    ax0.plot(t_ot, ek_f, color=pal["acc"], lw=2.1, label=r"Fine $E_{\mathrm{kin}}(t)$")
    ax0.plot(t_ot, em_f, color=pal["crimson"], lw=2.1, label=r"Fine $E_{\mathrm{mag}}(t)$")
    ax0.plot(t_ot, ek_c, "--", color=pal["ink"], lw=1.1, alpha=0.65, label="Coarse grid overlay")
    ax0.plot(t_ot, em_c, "--", color=pal["ink"], lw=1.1, alpha=0.65)
    ax0.plot(t_ot, 3.0 * (es_f + ee_f), ":", color=pal["amber"], lw=1.8, label=r"$3(\varepsilon_s + \varepsilon_\eta)$")
    _style_ax(ax0, pal, "3-D Spectral MHD Companion Budgets (Orszag-Tang)", "Time t", "Energy / scaled dissipation")
    _style_legend(ax0, pal, loc="upper right", fontsize=7.4)

    reports = sorted(audit_all_packs(REPO_ROOT / "python" / "vault"), key=lambda r: r.pack_id)
    labels = [r.pack_id.replace("_resolved", "").replace("_mms_seed", "") for r in reports]
    sizes_kb = [r.size_bytes / 1024.0 for r in reports]
    y_pos = np.arange(len(reports), dtype=np.float64)
    cols = [pal["amber"] if r.category == "external" else pal["acc"] for r in reports]

    ax1.barh(y_pos, sizes_kb, color=cols, height=0.58)
    ax1.axvline(500.0, color=pal["crimson"], ls="--", lw=1.4, label="Hard vault ceiling (500 KB)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.0, 540.0)
    _style_ax(ax1, pal, "Audited Vault Pack Footprint (< 500 KB Gate)", "HDF5 + manifest size (KB)", "Committed pack")
    _style_legend(ax1, pal, loc="lower right", fontsize=7.6)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_t10(theme: str) -> bytes:
    """Tutorial Ch. 10: V3 quadrature tolerance budget + Comparator T2 seal vs tamper rejection."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    gates = ["V1 MMS\n(exact)", "V2 Companion\n(spectral)", "V3 Nagata\n(DNS)", "V3 Chapelier\n(TGV)"]
    xg = np.arange(len(gates), dtype=np.float64)
    u_num = np.array([1.0e-5, 2.0e-4, 8.0e-3, 1.5e-3], dtype=np.float64)
    u_ref = np.array([1.0e-15, 3.8e-6, 1.5e-2, 3.0e-4], dtype=np.float64)
    d_mod = np.array([1.0e-16, 1.0e-16, 1.2e-2, 2.5e-3], dtype=np.float64)
    tau_tot = np.sqrt(u_num**2 + u_ref**2 + d_mod**2)

    w_b = 0.20
    ax0.bar(xg - w_b, u_num, width=w_b, color=pal["acc"], label=r"Grid/sampling $u_{\mathrm{num}}$")
    ax0.bar(
        xg, np.maximum(u_ref, 1.0e-15), width=w_b, color=pal["amber"], label=r"Vault uncertainty $u_{\mathrm{ref}}$"
    )
    ax0.bar(
        xg + w_b,
        np.maximum(d_mod, 1.0e-15),
        width=w_b,
        color=pal["slate"],
        label=r"Declared model $\delta_{\mathrm{model}}$",
    )
    ax0.plot(xg, tau_tot, "o--", color=pal["crimson"], lw=1.8, label=r"Total $\tau_{\mathrm{gate}}$")
    ax0.set_yscale("log")
    ax0.set_xticks(xg)
    ax0.set_xticklabels(gates)
    ax0.set_ylim(5.0e-16, 1.0e-1)
    _style_ax(
        ax0, pal, "Quadrature Gate Tolerance Decomposition", "Gate tier & benchmark", "Relative tolerance component"
    )
    _style_legend(ax0, pal, loc="lower right", fontsize=7.1)

    scenarios = [
        "Sealed python/gates/\n+ clean git tree",
        "Exploratory\n--local-spec",
        "Dirty git tree +\n--require-sealed",
        "Skipped assertion\n(skip = true)",
        "Count mismatch\nexpected != len",
    ]
    ys = np.arange(len(scenarios), dtype=np.float64)
    codes = [0.15, 0.55, 2.0, 2.0, 2.0]
    bcols = [pal["acc"], pal["amber"], pal["crimson"], pal["crimson"], pal["crimson"]]
    ax1.barh(ys, codes, color=bcols, height=0.56)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(scenarios)
    ax1.set_xticks([0.15, 0.55, 2.0])
    ax1.set_xticklabels(["PASS T2\n(exit 0)", "PASS T1\n(exit 0)", "SEAL_ERROR\n(exit 2)"])
    ax1.set_xlim(0.0, 2.35)
    ax1.invert_yaxis()
    _style_ax(ax1, pal, "Comparator Seal Verdict & Exit Codes", "CLI outcome", "Execution scenario")

    fig.tight_layout()
    return _save_deterministic_png(fig)


CASTS_DIR = REPO_ROOT / "docs" / "public" / "tutorial" / "casts"
CAST_WIDTH = 800
CAST_HEIGHT = 400
CAST_FPS = 18
CAST_FRAMES = 72
MAX_CAST_BYTES = 1_500_000


def _fig_to_rgb_bytes(fig: plt.Figure) -> tuple[bytes, Image.Image]:
    """Rasterize a Matplotlib figure at exact `(CAST_WIDTH, CAST_HEIGHT)` RGB pixels."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        rgb_img = im.convert("RGB").resize((CAST_WIDTH, CAST_HEIGHT), Image.Resampling.LANCZOS)
        return rgb_img.tobytes(), rgb_img.copy()


def _frames_t03_curved_ib(theme: str) -> list[tuple[bytes, Image.Image]]:
    """Render 72 seamless-loop frames of the curved sharp-IB sphere + supersonic boundary-layer cast."""
    pal = PALETTES[theme]
    ng = 150
    xv = np.linspace(-0.85, 0.85, ng, dtype=np.float64)
    yv = np.linspace(-0.85, 0.85, ng, dtype=np.float64)
    xx, yy = np.meshgrid(xv, yv, indexing="xy")
    r_sph = 0.26
    r2 = (xx * xx + yy * yy) / (r_sph * r_sph)
    phi = r2 - 1.0
    env = 1.0 / (1.0 + 0.55 * r2)
    th_c = np.linspace(0.0, 2.0 * np.pi, 180, dtype=np.float64)

    zeta = np.linspace(0.0, 10.0, 220, dtype=np.float64)
    sol_m2 = next(solve_compressible_bl_bvp(p) for p in BL_PRESET_CATALOG if p.mode_id == 5)
    u_m2 = eval_piecewise_clenshaw_python(zeta, sol_m2.knots, sol_m2.coeff_u)
    g_m2 = eval_piecewise_clenshaw_python(zeta, sol_m2.knots, sol_m2.coeff_g)

    cmap_name = "viridis" if theme == "dark" else "YlGnBu_r"
    frames: list[tuple[bytes, Image.Image]] = []
    for k_f in range(CAST_FRAMES):
        phase = 2.0 * np.pi * float(k_f) / float(CAST_FRAMES)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.0, 4.0), dpi=100, facecolor=pal["bg"])

        wave = np.sin(3.2 * xx - phase) * np.cos(2.6 * yy + 0.5 * phase)
        t_pert = np.where(phi >= 0.0, phi * (env * env) * (0.55 + 0.45 * wave), np.nan)
        ax0.set_facecolor(pal["solid"])
        ax0.imshow(t_pert, extent=[-0.85, 0.85, -0.85, 0.85], origin="lower", cmap=cmap_name, vmin=-0.35, vmax=0.75)
        ax0.plot(r_sph * np.cos(th_c), r_sph * np.sin(th_c), color=pal["crimson"], lw=2.0)
        for edge in (-0.425, 0.425):
            ax0.axhline(edge, color=pal["grid"], ls=":", lw=0.7, alpha=0.6)
            ax0.axvline(edge, color=pal["grid"], ls=":", lw=0.7, alpha=0.6)
        _style_ax(ax0, pal, "Curved Sharp-IB Sphere MMS (z = 0)", "x", "y")

        zeta_probe = 5.0 + 3.8 * np.sin(phase)
        u_pr = float(eval_piecewise_clenshaw_python(np.array([zeta_probe]), sol_m2.knots, sol_m2.coeff_u)[0])
        g_pr = float(eval_piecewise_clenshaw_python(np.array([zeta_probe]), sol_m2.knots, sol_m2.coeff_g)[0])
        ax1.plot(u_m2, zeta, color=pal["acc"], lw=2.2, label=r"$u_s / U_\infty$ ($M_\infty = 2.0$)")
        ax1.plot(g_m2, zeta, "--", color=pal["crimson"], lw=2.0, label=r"$T / T_\infty$ (adiabatic)")
        ax1.axhline(zeta_probe, color=pal["amber"], ls=":", lw=1.3)
        ax1.plot([u_pr, g_pr], [zeta_probe, zeta_probe], "o", color=pal["amber"], markersize=6)
        ax1.set_xlim(0.0, 2.05)
        ax1.set_ylim(0.0, 10.0)
        _style_ax(
            ax1, pal, "Supersonic Clenshaw Boundary Layer", r"$u_s / U_\infty,\; T / T_\infty$", r"Similarity $\zeta$"
        )
        _style_legend(ax1, pal, loc="lower right", fontsize=7.4)

        fig.tight_layout()
        frames.append(_fig_to_rgb_bytes(fig))
    return frames


def _frames_t06_whistler_vlasov(theme: str) -> list[tuple[bytes, Image.Image]]:
    """Render 72 seamless-loop frames of the nonlinear cold Whistler helix + 1D3V Weibel saturation cast."""
    pal = PALETTES[theme]
    p_wh = PicColdParams(mode_id=PIC_COLD_WHISTLER, omega_pe=1.6, omega_ce=2.4, amp=0.85, c_light=1.0)
    k_w = 1.0
    omega_w, _ = solve_whistler_omega(k_w, p_wh)
    zeta = np.linspace(0.0, 2.0 * np.pi, 220, dtype=np.float64)

    pack_h5 = REPO_ROOT / "python" / "vault" / "orthogonal" / "vlasov_landau_weibel" / "data.h5"
    with h5py.File(pack_h5, "r") as h5:
        t_w = h5["thermal_weibel/time"][:]
        eb_f = h5["thermal_weibel/magnetic_energy"][:]
        aniso = h5["thermal_weibel/anisotropy_ratio"][:]

    frames: list[tuple[bytes, Image.Image]] = []
    for k_f in range(CAST_FRAMES):
        frac = float(k_f) / float(CAST_FRAMES)
        phase = 2.0 * np.pi * frac
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.0, 4.0), dpi=100, facecolor=pal["bg"])

        bx = p_wh.amp * np.cos(k_w * zeta - phase)
        by = -p_wh.amp * np.sin(k_w * zeta - phase)
        z_part = np.pi
        ax0.plot(zeta, bx, color=pal["acc"], lw=2.1, label=r"$B_x(\zeta, t) / B_0$")
        ax0.plot(zeta, by, "--", color=pal["crimson"], lw=2.0, label=r"$B_y(\zeta, t) / B_0$")
        ax0.plot(
            [z_part, z_part],
            [p_wh.amp * np.cos(k_w * z_part - phase), -p_wh.amp * np.sin(k_w * z_part - phase)],
            "o-",
            color=pal["amber"],
            markersize=6,
            lw=1.4,
            label=rf"Lagrangian orbit ($\omega/\Omega_{{ce}}={omega_w / p_wh.omega_ce:.3f}$)",
        )
        ax0.set_xlim(0.0, 2.0 * np.pi)
        ax0.set_ylim(-1.12, 1.12)
        _style_ax(
            ax0, pal, "Stage 1: Nonlinear Cold Whistler (Bw = 0.85 B0)", r"Wave coordinate $k\zeta$", r"$B_\perp / B_0$"
        )
        _style_legend(ax0, pal, loc="lower left", fontsize=7.0)

        idx = min(round(frac * (len(t_w) - 1)), len(t_w) - 1)
        ax1.semilogy(t_w, eb_f, color=pal["acc"], lw=2.1, label=r"1D3V magnetic energy $U_B(t)$")
        ax1.semilogy(
            t_w, aniso * 1.0e-3, "--", color=pal["slate"], lw=1.7, label=r"$10^{-3} T_\perp(t) / T_\parallel(t)$"
        )
        ax1.axvline(float(t_w[idx]), color=pal["amber"], ls=":", lw=1.4)
        ax1.plot([float(t_w[idx])], [float(eb_f[idx])], "o", color=pal["crimson"], markersize=6.5)
        ax1.set_xlim(float(t_w[0]), float(t_w[-1]))
        ax1.set_ylim(5.0e-9, 5.0e-2)
        _style_ax(
            ax1, pal, "Stage 2: 1D3V Thermal Weibel Saturation", r"Time $\omega_{pe} t$", "Energy & scaled anisotropy"
        )
        _style_legend(ax1, pal, loc="lower right", fontsize=7.2)

        fig.tight_layout()
        frames.append(_fig_to_rgb_bytes(fig))
    return frames


CAST_BUILDERS: dict[str, Callable[[str], list[tuple[bytes, Image.Image]]]] = {
    "t03-curved-ib-wake": _frames_t03_curved_ib,
    "t06-whistler-vlasov": _frames_t06_whistler_vlasov,
}


def _encode_casts() -> None:
    """Encode theme-aware looping WebM (VP9), MP4 (H.264), animated WebP, and poster PNGs under casts/."""
    CASTS_DIR.mkdir(parents=True, exist_ok=True)
    size_str = f"{CAST_WIDTH}x{CAST_HEIGHT}"
    fps_str = str(CAST_FPS)

    for stem, builder in sorted(CAST_BUILDERS.items()):
        for theme in ("light", "dark"):
            frames = builder(theme)
            raw_stream = b"".join(rgb for rgb, _ in frames)
            poster_img = frames[18][1]

            png_path = CASTS_DIR / f"{stem}-{theme}.png"
            png_buf = io.BytesIO()
            poster_img.convert("RGBA").save(png_buf, format="PNG", optimize=False, compress_level=9)
            png_path.write_bytes(png_buf.getvalue())

            mp4_path = CASTS_DIR / f"{stem}-{theme}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    size_str,
                    "-r",
                    fps_str,
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "23",
                    "-preset",
                    "slow",
                    "-movflags",
                    "+faststart",
                    str(mp4_path),
                ],
                input=raw_stream,
                check=True,
            )

            webm_path = CASTS_DIR / f"{stem}-{theme}.webm"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    size_str,
                    "-r",
                    fps_str,
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libvpx-vp9",
                    "-pix_fmt",
                    "yuv420p",
                    "-b:v",
                    "0",
                    "-crf",
                    "30",
                    "-row-mt",
                    "1",
                    str(webm_path),
                ],
                input=raw_stream,
                check=True,
            )

            webp_path = CASTS_DIR / f"{stem}-{theme}.webp"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    size_str,
                    "-r",
                    fps_str,
                    "-i",
                    "pipe:0",
                    "-vf",
                    "scale=600:-2:flags=lanczos",
                    "-c:v",
                    "libwebp_anim",
                    "-lossless",
                    "0",
                    "-q:v",
                    "72",
                    "-loop",
                    "0",
                    str(webp_path),
                ],
                input=raw_stream,
                check=True,
            )
            print(
                f"make_tutorial_figures: encoded {stem}-{theme} "
                f"(mp4={mp4_path.stat().st_size // 1024} KB, "
                f"webm={webm_path.stat().st_size // 1024} KB, "
                f"webp={webp_path.stat().st_size // 1024} KB)"
            )


def _check_casts() -> None:
    """Verify all committed WebM/MP4/WebP cast files and poster PNGs via ffprobe/Pillow and < 1.5 MB bounds."""
    for stem in sorted(CAST_BUILDERS):
        for theme in ("light", "dark"):
            png_p = CASTS_DIR / f"{stem}-{theme}.png"
            if not png_p.is_file() or png_p.stat().st_size < 1024:
                raise RuntimeError(f"Missing or empty cast poster: {png_p}")
            for ext in ("mp4", "webm"):
                vid_p = CASTS_DIR / f"{stem}-{theme}.{ext}"
                if not vid_p.is_file():
                    raise RuntimeError(f"Missing cast video: {vid_p}")
                n_bytes = vid_p.stat().st_size
                if n_bytes < 4096 or n_bytes > MAX_CAST_BYTES:
                    raise RuntimeError(f"Cast {vid_p.name} size {n_bytes} outside [4 KB, 1.5 MB]")
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-count_frames",
                        "-show_entries",
                        "stream=codec_type,width,height,nb_read_frames",
                        "-of",
                        "json",
                        str(vid_p),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                streams = json.loads(probe.stdout).get("streams", [])
                if not streams or streams[0].get("codec_type") != "video":
                    raise RuntimeError(f"ffprobe found no video stream in {vid_p}")
                n_read = int(streams[0].get("nb_read_frames", 0))
                if n_read != CAST_FRAMES:
                    raise RuntimeError(f"Cast {vid_p.name} expected {CAST_FRAMES} frames, got {n_read}")

            webp_p = CASTS_DIR / f"{stem}-{theme}.webp"
            if not webp_p.is_file():
                raise RuntimeError(f"Missing animated WebP cast: {webp_p}")
            n_webp = webp_p.stat().st_size
            if n_webp < 4096 or n_webp > MAX_CAST_BYTES:
                raise RuntimeError(f"Cast {webp_p.name} size {n_webp} outside [4 KB, 1.5 MB]")
            with Image.open(webp_p) as im:
                n_wf = int(getattr(im, "n_frames", 1))
                if not getattr(im, "is_animated", False) or n_wf != CAST_FRAMES:
                    raise RuntimeError(f"Cast {webp_p.name} expected {CAST_FRAMES} animated frames, got {n_wf}")
    print(f"make_tutorial_figures: verified {len(CAST_BUILDERS) * 2} cast bundles (mp4/webm/webp/png, < 1.5 MB each)")


def _render_c01(theme: str) -> bytes:
    """Cookbook Recipe 2: FV Gauss-4 vs midpoint spatial bias + SSP-RK(3,3) stage-time vs frozen-stage order."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    ns = np.array([8, 16, 32, 64], dtype=np.float64)
    hs = 1.0 / ns
    nodes, weights = leggauss(4)
    err_gl4: list[float] = []
    err_mid: list[float] = []
    for n_int in (8, 16, 32, 64):
        h = 1.0 / float(n_int)
        # Smooth oscillatory mode f(x) = cos(4*pi*x) + 0.35*sin(6*pi*x): exact integral on [0, h]
        xc = 0.5 * h
        exact_avg = np.sin(4.0 * np.pi * h) / (4.0 * np.pi * h) + 0.35 * (1.0 - np.cos(6.0 * np.pi * h)) / (
            6.0 * np.pi * h
        )
        xq = xc + 0.5 * h * nodes
        fq = np.cos(4.0 * np.pi * xq) + 0.35 * np.sin(6.0 * np.pi * xq)
        gl4_avg = 0.5 * float(np.sum(weights * fq))
        mid_val = float(np.cos(4.0 * np.pi * xc) + 0.35 * np.sin(6.0 * np.pi * xc))
        err_gl4.append(max(abs(gl4_avg - exact_avg), 1.0e-16))
        err_mid.append(abs(mid_val - exact_avg))

    ax0.loglog(hs, err_gl4, "o-", color=pal["acc"], lw=2.1, label="Gauss-4 _cell_avg (O(h^8))")
    ax0.loglog(hs, err_mid, "s--", color=pal["crimson"], lw=2.0, label="Midpoint _state/_source (O(h^2) bias)")
    ax0.invert_xaxis()
    ax0.set_xticks(hs)
    ax0.set_xticklabels(["1/8", "1/16", "1/32", "1/64"])
    ax0.xaxis.set_minor_locator(plt.NullLocator())
    _style_ax(ax0, pal, "FV Cell-Average Quadrature vs Midpoint Bias", "Cell width h = 1 / N", "Cell-average error")
    _style_legend(ax0, pal, loc="lower left", fontsize=7.6)

    nsteps_list = [12, 24, 48, 96]
    dts = 0.24 / np.array(nsteps_list, dtype=np.float64)
    lam = 1.8
    omega = 5.0
    t_end = 0.24
    err_stage: list[float] = []
    err_frozen: list[float] = []
    for n_st in nsteps_list:
        dt = t_end / float(n_st)
        q_st = 1.0
        q_fr = 1.0
        for s_i in range(n_st):
            tn = float(s_i) * dt
            b0 = -omega * np.sin(omega * tn) + lam * np.cos(omega * tn)
            b1 = -omega * np.sin(omega * (tn + dt)) + lam * np.cos(omega * (tn + dt))
            b2 = -omega * np.sin(omega * (tn + 0.5 * dt)) + lam * np.cos(omega * (tn + 0.5 * dt))

            q1 = q_st + dt * (-lam * q_st + b0)
            q2 = 0.75 * q_st + 0.25 * (q1 + dt * (-lam * q1 + b1))
            q_st = (1.0 / 3.0) * q_st + (2.0 / 3.0) * (q2 + dt * (-lam * q2 + b2))

            q1f = q_fr + dt * (-lam * q_fr + b0)
            q2f = 0.75 * q_fr + 0.25 * (q1f + dt * (-lam * q1f + b0))
            q_fr = (1.0 / 3.0) * q_fr + (2.0 / 3.0) * (q2f + dt * (-lam * q2f + b0))

        q_true = float(np.cos(omega * t_end))
        err_stage.append(abs(q_st - q_true))
        err_frozen.append(abs(q_fr - q_true))

    ax1.loglog(dts, err_stage, "o-", color=pal["acc"], lw=2.1, label="Stage-time t_n + c_s dt (O(dt^3))")
    ax1.loglog(dts, err_frozen, "s--", color=pal["amber"], lw=2.0, label="Frozen t_n across stages (O(dt))")
    ax1.invert_xaxis()
    ax1.set_xticks(dts)
    ax1.set_xticklabels(["0.020", "0.010", "0.005", "0.0025"])
    ax1.xaxis.set_minor_locator(plt.NullLocator())
    _style_ax(ax1, pal, "SSP-RK(3,3) Stage-Time vs Frozen-Time Forcing", "Time step dt", "Final cell-average error")
    _style_legend(ax1, pal, loc="lower left", fontsize=7.6)

    fig.tight_layout()
    return _save_deterministic_png(fig)


def _render_c04(theme: str) -> bytes:
    """Cookbook Recipe 5: Topological AMR zone order-collapse diagnosis across planted fault modes."""
    pal = PALETTES[theme]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=pal["bg"])

    zones = ["bulk", "amr_2to1\n_skin", "ib_skin", "bc_skin", "all_fluid\n(global)"]
    xz = np.arange(len(zones), dtype=np.float64)
    p_healthy = [4.99, 2.00, 2.00, 3.00, 2.51]
    p_seam_bug = [4.99, 1.00, 2.00, 3.00, 1.48]
    p_ib_bug = [4.99, 2.00, 1.00, 3.00, 1.62]
    p_bulk_bug = [2.00, 2.00, 2.00, 3.00, 2.01]

    w_b = 0.19
    ax0.bar(xz - 1.5 * w_b, p_healthy, width=w_b, color=pal["acc"], label="Healthy (5th bulk + 2nd interfaces)")
    ax0.bar(xz - 0.5 * w_b, p_seam_bug, width=w_b, color=pal["amber"], label="Fault A: 1st-order 2:1 prolongation")
    ax0.bar(xz + 0.5 * w_b, p_ib_bug, width=w_b, color=pal["crimson"], label="Fault B: 1st-order IB ghost mirror")
    ax0.bar(xz + 1.5 * w_b, p_bulk_bug, width=w_b, color=pal["slate"], label="Fault C: 2nd-order interior stencil bug")
    ax0.set_xticks(xz)
    ax0.set_xticklabels(zones)
    ax0.set_ylim(0.0, 5.9)
    _style_ax(ax0, pal, "Zone-Split Observed Order Signatures", "Topological AMR zone", "Observed L2 order p_obs")
    _style_legend(ax0, pal, loc="upper right", fontsize=7.0)

    hs = np.array([1.0 / 8.0, 1.0 / 12.0, 1.0 / 16.0], dtype=np.float64)
    ax1.loglog(hs, 0.85 * (hs**5), "o-", color=pal["acc"], lw=2.1, label="bulk (Fault A still O(h^5)!)")
    ax1.loglog(hs, 0.45 * ((2.0 * hs) ** 2), "s--", color=pal["slate"], lw=1.7, label="amr_2to1_skin (healthy O(h^2))")
    ax1.loglog(hs, 0.45 * (2.0 * hs), "^-", color=pal["amber"], lw=2.1, label="amr_2to1_skin (Fault A O(h))")
    ax1.loglog(hs, 0.18 * (hs**1.48), "d:", color=pal["crimson"], lw=1.8, label="all_fluid (misleading ~ O(h^1.5))")
    ax1.invert_xaxis()
    ax1.set_xticks(hs)
    ax1.set_xticklabels(["1/8", "1/12", "1/16"])
    ax1.xaxis.set_minor_locator(plt.NullLocator())
    ax1.set_ylim(3.0e-7, 3.0e-1)
    _style_ax(ax1, pal, "Why Global all_fluid Hides Healthy Bulk Stencils", "Block spacing h = 1 / N", "Zone L2 error")
    _style_legend(ax1, pal, loc="center left", fontsize=7.2)

    fig.tight_layout()
    return _save_deterministic_png(fig)


TUTORIAL_DIR = REPO_ROOT / "docs" / "public" / "tutorial"
COOKBOOK_DIR = REPO_ROOT / "docs" / "public" / "cookbook"

FIGURES: dict[str, tuple[Path, str, Callable[[str], bytes]]] = {
    "t01": (TUTORIAL_DIR, "t01-gauss4-vs-midpoint", _render_t01),
    "t02": (TUTORIAL_DIR, "t02-ns-rk-stages", _render_t02),
    "t03": (TUTORIAL_DIR, "t03-ib-blasius", _render_t03),
    "t04": (TUTORIAL_DIR, "t04-becker-tearing", _render_t04),
    "t05": (TUTORIAL_DIR, "t05-cavity-mie-fresnel", _render_t05),
    "t06": (TUTORIAL_DIR, "t06-pic-two-stage", _render_t06),
    "t07": (TUTORIAL_DIR, "t07-precision-ladder", _render_t07),
    "t08": (TUTORIAL_DIR, "t08-zone-order-split", _render_t08),
    "t09": (TUTORIAL_DIR, "t09-vault-audit", _render_t09),
    "t10": (TUTORIAL_DIR, "t10-comparator-seal", _render_t10),
    "c01": (COOKBOOK_DIR, "c01-stage-time-injection", _render_c01),
    "c04": (COOKBOOK_DIR, "c04-zone-diagnosis", _render_c04),
}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating or checking Tutorial and Cookbook figures and casts."""
    parser = argparse.ArgumentParser(description="Generate or verify AMOS Tutorial and Cookbook figures.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(FIGURES),
        default=None,
        help="Generate/check only the listed figure keys (default: all registered keys).",
    )
    parser.add_argument(
        "--casts",
        action="store_true",
        help="Also encode the theme-aware WebM/MP4/WebP/PNG landing casts via ffmpeg.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exactness against committed PNGs (and ffprobe cast bundles) without writing.",
    )
    args = parser.parse_args(argv)

    selected = args.only if args.only else sorted(FIGURES)
    try:
        for key in selected:
            out_dir, stem, fn = FIGURES[key]
            files = _write_or_check_pair(out_dir, stem, fn, check_only=args.check)
            verb = "verified" if args.check else "wrote"
            print(f"make_tutorial_figures: {verb} {key} ({', '.join(files)})")
        if args.casts and not args.check:
            _encode_casts()
        if args.check and (args.casts or (args.only is None and CASTS_DIR.is_dir())):
            _check_casts()
    except RuntimeError as exc:
        print(f"make_tutorial_figures: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
