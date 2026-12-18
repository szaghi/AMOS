"""Colour contrast & palette fitting for AMOS (Similitudo grey by day, Silver ink by night)."""
import colorsys


def _lin(c):
    c = c / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def lum(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def cr(a, b):
    la, lb = sorted([lum(a), lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def hexs(r, g, b):
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in (r, g, b))


def shift(h, dl):
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    hue, lit, sat = colorsys.rgb_to_hls(r, g, b)
    lit = max(0.0, min(1.0, lit + dl))
    return hexs(*colorsys.hls_to_rgb(hue, lit, sat))


def fit(h, ground, target, direction):
    while cr(h, ground) < target:
        h = shift(h, 0.01 * direction)
    return h


# Day ground: similitudo.eu architectural grey (shared with HDFor)
SIMILITUDO = dict(
    ground="#eaebed",
    alt="#dfe1e3",
    raised="#f4f5f6",
    line="#c3c5c8",
    ink="#151515",
    muted="#525355",
    subtle="#67696b",
    mesh="#6a6d70",
)

# Night ground: Sumi family silver ink on slate
NIGHT = dict(
    ground="#0e1116",
    alt="#0a0d11",
    raised="#141820",
    line="#222831",
    ink="#e8ecf0",
    muted="#a9b1bb",
    subtle="#8b949e",
    mesh="#8b949e",
)
