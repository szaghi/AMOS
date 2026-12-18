"""The six 24x24 brushed feature icons of AMOS's landing page.

Ink for the drawing, Hisui (acc) for the one stroke that carries the meaning, mesh for datum axes.
"""
import math
from brush import Layer, arc, dot, poly, stroke


def S(L, pts, w, role, seed, op=None, **kw):
    kw.setdefault("step", 0.18)
    kw.setdefault("tail_min", 0.35)
    L.add(role, stroke(pts, w, seed=seed, **kw), op)


def P(L, x, y, r, role, seed):
    L.add(role, dot(x, y, r, seed=seed, squash=0.80, angle=0.25, rough=0.10))


ICONS = [
    "Fortran Truth on CPU and GPU",
    "Piecewise Clenshaw and Gauss-4",
    "Curved Level-Set MMS",
    "Orthogonal Spectral Companions",
    "Physics-Audited Reference Vault",
    "Comparator-Sealed V0-V3 Gates",
]
NAMES = ["fortran-gpu", "clenshaw", "levelset-mms", "spectral", "vault", "comparator"]


def icon(i, wm=1.0):
    L = Layer()
    sd = 41 * i + 13
    if i == 0:  # GPU/CPU die with pins + miniature plumb-bob core in Hisui
        for a, b in (((5.8, 5.8), (18.2, 5.8)), ((18.2, 5.8), (18.2, 18.2)), ((18.2, 18.2), (5.8, 18.2)), ((5.8, 18.2), (5.8, 5.8))):
            S(L, [a, b], 1.4 * wm, "ink", sd + int(a[0] + b[1]), rise=0.05, tail_min=0.65)
        for v in (8.8, 12.0, 15.2):
            S(L, [(2.2, v), (4.6, v)], 1.0 * wm, "ink", sd + int(v * 3))
            S(L, [(19.4, v), (21.8, v)], 1.0 * wm, "ink", sd + int(v * 3) + 40)
        S(L, [(12.0, 7.6), (12.0, 12.2)], 1.2 * wm, "acc", sd + 90, wobble=0.02, tail_min=0.9)
        L.add("acc", poly([(9.7, 12.4), (14.3, 12.4), (12.25, 16.6), (11.75, 16.6)], seed=sd + 91, rough=0.04))
    elif i == 1:  # Chebyshev nodes clustering at interval ends + smooth Hisui interpolant
        S(L, [(2.4, 18.8), (21.6, 18.8)], 1.0 * wm, "mesh", sd, tail_min=0.6)
        curve = [(3.0 + 18.0 * k / 24, 12.2 - 5.2 * math.sin(math.pi * k / 24 * 1.45)) for k in range(25)]
        S(L, curve, 1.8 * wm, "acc", sd + 2, rise=0.06, tail_min=0.45)
        for k in range(7):
            u = 0.5 * (1 - math.cos(math.pi * k / 6))
            xk = 3.0 + 18.0 * u
            S(L, [(xk, 17.3), (xk, 20.3)], 1.1 * wm, "ink", sd + 10 + k, tail_min=0.7)
    elif i == 2:  # Curved immersed sphere phi=0 in ink + wall normal/tangent closure in Hisui
        S(L, arc(12.0, 13.0, 7.2, math.radians(-30), math.radians(225), 32), 1.8 * wm, "ink", sd, rise=0.06, tail_min=0.4)
        ang = math.radians(52)
        px, py = 12.0 + 7.2 * math.cos(ang), 13.0 - 7.2 * math.sin(ang)
        nx, ny = math.cos(ang), -math.sin(ang)
        S(L, [(px, py), (px + 5.2 * nx, py + 5.2 * ny)], 1.7 * wm, "acc", sd + 4, tail_min=0.55)
        P(L, px, py, 1.3, "acc", sd + 5)
    elif i == 3:  # Exponential spectral decay bars E(k) ~ exp(-alpha k), fundamental mode in Hisui
        S(L, [(2.4, 19.4), (21.6, 19.4)], 1.0 * wm, "mesh", sd, tail_min=0.6)
        heights = [14.2, 10.6, 7.2, 4.5, 2.5]
        xs = [4.8, 8.4, 12.0, 15.6, 19.2]
        for k, (xk, hk) in enumerate(zip(xs, heights)):
            role = "acc" if k == 0 else "ink"
            S(L, [(xk, 19.0), (xk, 19.0 - hk)], (2.1 if k == 0 else 1.6) * wm, role, sd + 10 + k, rise=0.04, tail_min=0.8)
    elif i == 4:  # Audited reference ledger scroll + carved verification seal stone in Hisui
        for a, b in (((4.8, 3.8), (16.8, 3.8)), ((16.8, 3.8), (16.8, 20.2)), ((16.8, 20.2), (4.8, 20.2)), ((4.8, 20.2), (4.8, 3.8))):
            S(L, [a, b], 1.35 * wm, "ink", sd + int(a[0] + b[1]), tail_min=0.65)
        for y in (7.8, 11.4, 15.0):
            S(L, [(7.4, y), (14.0, y)], 1.05 * wm, "ink", sd + int(y * 5), tail_min=0.5)
        L.add("acc", poly([(15.0, 14.8), (20.2, 14.8), (20.2, 20.0), (15.0, 20.0)], seed=sd + 77, rough=0.06))
    elif i == 5:  # Comparator gate: two pillar posts + sealed horizontal threshold bar in Hisui
        S(L, [(5.6, 4.5), (5.6, 19.8)], 1.8 * wm, "ink", sd + 1, tail_min=0.75)
        S(L, [(18.4, 4.5), (18.4, 19.8)], 1.8 * wm, "ink", sd + 2, tail_min=0.75)
        S(L, [(3.2, 10.6), (20.8, 10.4)], 2.2 * wm, "acc", sd + 3, rise=0.05, tail_min=0.7)
        P(L, 12.0, 15.6, 1.5, "acc", sd + 4)
    return L
