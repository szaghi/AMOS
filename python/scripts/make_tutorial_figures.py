#!/usr/bin/env python3
"""Deterministic theme-aware figure and cast generator for the AMOS Tutorial and Cookbook."""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_SRC = REPO_ROOT / "python" / "src"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from amos_vv.exact.becker_mhd import BECKER_MHD_CATALOG, solve_becker_mhd_shock  # noqa: E402
from amos_vv.exact.compressible_bl import (  # noqa: E402
    BL_PRESET_CATALOG,
    eval_piecewise_clenshaw_python,
    solve_compressible_bl_bvp,
)
from amos_vv.exact.tearing_chebyshev import TEARING_CATALOG, solve_tearing_preset  # noqa: E402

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


TUTORIAL_DIR = REPO_ROOT / "docs" / "public" / "tutorial"

FIGURES: dict[str, tuple[Path, str, Callable[[str], bytes]]] = {
    "t01": (TUTORIAL_DIR, "t01-gauss4-vs-midpoint", _render_t01),
    "t02": (TUTORIAL_DIR, "t02-ns-rk-stages", _render_t02),
    "t03": (TUTORIAL_DIR, "t03-ib-blasius", _render_t03),
    "t04": (TUTORIAL_DIR, "t04-becker-tearing", _render_t04),
}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating or checking Tutorial and Cookbook figures."""
    parser = argparse.ArgumentParser(description="Generate or verify AMOS Tutorial and Cookbook figures.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(FIGURES),
        default=None,
        help="Generate/check only the listed figure keys (default: all registered keys).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exactness against committed PNGs without writing.",
    )
    args = parser.parse_args(argv)

    selected = args.only if args.only else sorted(FIGURES)
    try:
        for key in selected:
            out_dir, stem, fn = FIGURES[key]
            files = _write_or_check_pair(out_dir, stem, fn, check_only=args.check)
            verb = "verified" if args.check else "wrote"
            print(f"make_tutorial_figures: {verb} {key} ({', '.join(files)})")
    except RuntimeError as exc:
        print(f"make_tutorial_figures: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
