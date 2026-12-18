"""AMOS's mark, Kabe ni sagefuri · Hisui 翡翠: the bowed wall and the plumb line (Amos 7:7-8). 64x64 viewBox.

The Sumi family's grammar (ADAM, SETH, SELAH, GIDEON, ELISHA, RUTH, HDFor): ink strokes on a sumi-dashed AMR ground,
one accent pigment, a carved seal lower right. On the left, one loaded haboku (broken-ink) masonry wall stroke bows
slightly out of vertical — the computed numerical solution under audit. From a short timber datum arm at its crest
hangs one taut, unwavering vertical plumb line and conical brass sagefuri (下げ振り) plumb-bob in Hisui 翡翠 (celadon
jade) — the incorruptible reference truth. The 3-level AMR ground refines to h=4 in the measurement gap between the
bowed wall belly and the plumb-bob.
"""
import math
import random
import numpy as np
from brush import Layer, dot, poly, stroke

AMR_OPS = (0.186, 0.384, 0.62)


def amr_dashed(L, r1, r2, seed=17):
    """Sumi-dashed 3-level AMR quadtree ground (GIDEON / RUTH construction)."""
    rng = random.Random(seed)

    def dash(p, q, w, op, dry):
        prof = (
            lambda t: (0.55 + 0.45 * np.clip(t / 0.18, 0, 1))
            * (1 + 0.25 * np.exp(-((t - 0.1) / 0.08) ** 2))
            * (1 - 0.75 * np.clip((t - 0.7) / 0.3, 0, 1))
        )
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        nx, ny = -(q[1] - p[1]), q[0] - p[0]
        ln = math.hypot(nx, ny) + 1e-9
        b = rng.uniform(-0.18, 0.18)
        m = (mx + nx / ln * b, my + ny / ln * b)
        L.add(
            "mesh",
            stroke(
                [p, m, q],
                w,
                seed=rng.randint(0, 10**6),
                step=0.3,
                profile=prof,
                wobble=0.12,
                bristles=3 if dry else 1,
                kasure=dry,
            ),
            op,
        )

    def edges(h, a0, b0, a1, b1, skip, per, gap, w, op, dry, horizontal):
        lines = [v for v in range((b0 if horizontal else a0), (b1 if horizontal else a1) + 1, h) if v not in skip]
        lo, hi = (a0, a1) if horizontal else (b0, b1)
        for v in lines:
            if v <= 0 or v >= 64:
                continue
            for s in range(lo, hi, h):
                seg = h / per
                for k in range(per):
                    u0 = s + k * seg + gap * rng.uniform(0.7, 1.3)
                    u1 = s + (k + 1) * seg - gap * rng.uniform(0.7, 1.3)
                    if rng.random() < 0.5:
                        u0, u1 = u1, u0
                    j = rng.uniform(-0.12, 0.12)
                    if horizontal:
                        dash((u0, v + j), (u1, v - j), w, op, dry)
                    else:
                        dash((v + j, u0), (v - j, u1), w, op, dry)

    for hz in (True, False):
        edges(16, 0, 0, 64, 64, set(), 2, 1.0, 0.7, AMR_OPS[0], 0.25, hz)
    a0, b0, a1, b1 = r1
    for hz in (True, False):
        edges(8, a0, b0, a1, b1, {v for v in range(0, 65, 16)}, 1, 0.8, 0.6, AMR_OPS[1], 0.0, hz)
    a0, b0, a1, b1 = r2
    for hz in (True, False):
        edges(4, a0, b0, a1, b1, {v for v in range(0, 65, 8)}, 1, 0.6, 0.5, AMR_OPS[2], 0.0, hz)


def seal(L, x=52.7, y=53.6, s=9.3, seed=5):
    """Carved rectilinear A seal, lower right (evenodd: square outer, A cut out, triangular counter filled)."""
    rng = random.Random(seed)
    j = lambda: rng.uniform(-0.16, 0.16)
    outer = [
        (x + j(), y + j()),
        (x + s + j(), y - 0.10 + j()),
        (x + s + 0.10 + j(), y + s + j()),
        (x + j() - 0.05, y + s + 0.10 + j()),
    ]
    a_glyph = [
        (0.41, 0.19),
        (0.59, 0.19),
        (0.82, 0.81),
        (0.65, 0.81),
        (0.59, 0.64),
        (0.41, 0.64),
        (0.35, 0.81),
        (0.18, 0.81),
    ]
    counter = [(0.45, 0.50), (0.55, 0.50), (0.50, 0.34)]
    jj = lambda u, v: (x + u * s + rng.uniform(-0.04, 0.04), y + v * s + rng.uniform(-0.04, 0.04))
    L.add(
        "acc",
        [np.array(outer), np.array([jj(u, v) for u, v in a_glyph]), np.array([jj(u, v) for u, v in counter])],
        None,
        evenodd=True,
    )


def _wall_profile(t):
    return (0.95 - 0.18 * t) * (1 + 0.10 * np.sin(np.pi * t * 3.0))


def mark_sagefuri():
    """The full 64x64 mark: AMR ground refined in the wall-to-plumb gap, haboku bowed wall, datum arm, Hisui plumb line
    and conical sagefuri bob, and the carved A seal."""
    L = Layer()
    amr_dashed(L, (16, 16, 48, 48), (24, 24, 48, 48), seed=17)

    wall_spine = [(17.5, 53.5), (19.6, 42.0), (21.6, 30.5), (19.4, 19.5), (17.2, 10.8)]
    L.add("ink", stroke(wall_spine, 8.6, seed=2204, step=0.3, profile=_wall_profile, wobble=0.06, bristles=9, kasure=0.34))
    L.add(
        "ink",
        stroke(
            [(10.5, 54.2), (18.0, 53.9), (24.5, 54.3)],
            1.9,
            seed=2215,
            step=0.3,
            rise=0.08,
            tail=0.3,
            tail_min=0.25,
            bristles=2,
            kasure=0.2,
        ),
    )
    L.add(
        "ink",
        stroke(
            [(14.0, 9.6), (28.0, 9.2), (42.2, 9.5)],
            2.4,
            seed=2300,
            step=0.3,
            rise=0.06,
            tail=0.25,
            tail_min=0.45,
            bristles=3,
            kasure=0.15,
        ),
    )

    px = 38.0
    L.add(
        "acc",
        stroke(
            [(px, 9.8), (px, 24.0), (px, 37.2)],
            1.5,
            seed=2400,
            step=0.25,
            wobble=0.012,
            rise=0.02,
            tail=0.04,
            tail_min=0.94,
        ),
    )
    L.add("acc", dot(px, 37.6, 1.35, seed=2405, squash=0.72, rough=0.05))
    bob = [
        (px - 4.5, 39.3),
        (px + 4.5, 39.3),
        (px + 3.8, 41.3),
        (px + 0.42, 50.8),
        (px - 0.42, 50.8),
        (px - 3.8, 41.3),
    ]
    L.add("acc", poly(bob, seed=2410, rough=0.07))
    L.add("acc", dot(px, 54.2, 0.85, seed=2415, squash=0.68, rough=0.08))

    seal(L)
    return L


def mark_small():
    """Navbar and favicon cut (16-32 px): bowed wall pillar + thickened plumb cord & conical bob, no ground or seal."""
    L = Layer()
    wall_spine = [(16.5, 53.0), (20.2, 32.0), (16.8, 11.0)]
    L.add("ink", stroke(wall_spine, 8.8, seed=2204, step=0.3, rise=0.05, tail=0.12, tail_min=0.78, wobble=0.04))
    px = 39.5
    L.add("acc", stroke([(px, 10.5), (px, 35.5)], 3.1, seed=2400, step=0.25, wobble=0.01, tail_min=0.95))
    bob = [(px - 6.6, 36.2), (px + 6.6, 36.2), (px + 0.75, 53.2), (px - 0.75, 53.2)]
    L.add("acc", poly(bob, seed=2410, rough=0.04))
    return L
