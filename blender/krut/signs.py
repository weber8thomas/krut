"""Enseignes : lettres découpées en vrai relief, bandeaux, drapeaux, plaques de rue, textes peints.

Contours tirés de polices libres (SIL OFL 1.1) livrées dans `assets/fonts`, chacune avec sa licence. `KRUT_FONTS` désigne un autre
dossier à lire d'abord ; à défaut de fichier, une police du système.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely import LineString, Polygon, box, make_valid, unary_union

from . import ancien
from . import ornament as O
from .mesh import triangulate
from .ornament import rect, shade

ROOT = Path(__file__).resolve().parents[2]
FONTS = {  # premier trouvé ; les derniers noms sont ceux d'un Linux courant
    "gothique": ("UnifrakturMaguntia-Book.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"),
    "serif": ("OldStandard-Bold.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"),
    "sans": ("FjallaOne-Regular.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "script": ("Lobster-Regular.ttf", "LiberationSerif-BoldItalic.ttf", "DejaVuSerif-Bold.ttf"),
    "artdeco": ("Limelight-Regular.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
}
PLAQUE = "#1f3f86"


@lru_cache
def font(style):
    from fontTools.ttLib import TTFont

    dirs = [Path(p) for p in (os.environ.get("KRUT_FONTS"), ROOT / "assets" / "fonts") if p]
    for name in FONTS.get(style, FONTS["sans"]):
        for d in dirs:
            if (d / name).exists():
                return TTFont(d / name)
        for p in sorted(Path("/usr/share/fonts").rglob(name)):
            return TTFont(p)
    return None


@lru_cache
def glyph(style, ch, tol=0.012):
    """-> (avance, [contours (n,2)]) en cadratins, courbes aplaties à `tol` près."""
    from fontTools.pens.basePen import BasePen

    f = font(style)
    gs, em = f.getGlyphSet(), f["head"].unitsPerEm
    cmap = f.getBestCmap()
    name = cmap.get(ord(ch)) or cmap.get(ord({"’": "'", "–": "-", "—": "-"}.get(ch, " ")), ".notdef")

    class Pen(BasePen):
        def __init__(self, g):
            super().__init__(g)
            self.C = []

        def _moveTo(self, p):
            self.C.append([p])

        def _lineTo(self, p):
            self.C[-1].append(p)

        def _curve(self, pts):
            P = np.array(pts, "f8") / em
            n = max(1, min(8, math.ceil(math.sqrt(np.linalg.norm(np.diff(P, 2, axis=0), axis=1).max() / (4 * tol)))))
            for t in np.arange(1, n + 1) / n:
                Q = P
                while len(Q) > 1:
                    Q = Q[:-1] * (1 - t) + Q[1:] * t
                self.C[-1].append(tuple(Q[0] * em))

        def _curveToOne(self, a, b, c):
            self._curve([self.C[-1][-1], a, b, c])

        def _qCurveToOne(self, a, b):
            self._curve([self.C[-1][-1], a, b])

    p = Pen(gs)
    gs[name].draw(p)
    out = []
    for c in p.C:
        c = np.array(c, "f8") / em
        c = c[np.linalg.norm(c - np.roll(c, 1, 0), axis=1) > 1e-4]
        if len(c) > 2:
            out.append(c)
    return gs[name].width / em, out


def signed(c):
    x, y = c.T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def within(q, c):
    x, y = c.T
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    k = (y > q[1]) != (y2 > q[1])
    return int((q[0] < x[k] + (q[1] - y[k]) / (y2[k] - y[k]) * (x2[k] - x[k])).sum()) % 2 == 1


def shapes(style, text, tol=0.012, space=0.0):
    """-> [(extérieur, [trous])] de tout le texte, lettres côte à côte ; lignes séparées par « \\n »."""
    out = []
    for row, line in enumerate(text.split("\n")):
        x, line_shapes = 0.0, []
        for ch in line:
            adv, cs = glyph(style, ch, tol)
            depth = [sum(within(c[0], o) for o in cs if o is not c) for c in cs]
            for c, k in zip(cs, depth):
                if k % 2 == 0:
                    ext = c if signed(c) > 0 else c[::-1]
                    holes = [h if signed(h) < 0 else h[::-1] for h, j in zip(cs, depth) if j == k + 1 and within(h[0], c)]
                    line_shapes.append((ext + (x, 0), [h + (x, 0) for h in holes]))
            x += adv + space
        line_shapes = [(e - (x / 2, 1.15 * row), [h - (x / 2, 1.15 * row) for h in hs]) for e, hs in line_shapes]
        out += line_shapes
    return out


def text(G, s, style, u, z, w, h, d, depth, mat, tint, stretch=1.2):
    """Écrit s au mieux dans le rectangle (u, z, w, h) : u, z coin bas gauche. depth 0 : lettres peintes."""
    if G.lod >= 2 or not s.strip() or font(style) is None:
        return None
    big = h / (s.count("\n") + 1)
    sh = shapes(style, s, 0.03 if G.lod or big < 0.12 else 0.012 if big < 0.2 or len(s) > 18 else 0.006)
    if not sh:
        return None
    P = np.concatenate([e for e, _ in sh])
    lo, hi = P.min(0), P.max(0)
    ky = min(h / (hi[1] - lo[1]), w / (hi[0] - lo[0]))
    kx = min(w / (hi[0] - lo[0]), ky * stretch)
    c = np.array([u + w / 2, z + h / 2])

    def f(p):
        return (p - (lo + hi) / 2) * (kx, ky) + c
    for ext, holes in sh:
        rings = [f(ext), *(f(q) for q in holes)]
        try:
            v, t = triangulate(rings)
        except Exception:  # contour dégénéré d'une police
            continue
        t = v[t]
        a = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
        t[a < 0] = t[a < 0][:, ::-1]
        O.plane(G, t[np.abs(a) > 1e-10], d + depth, mat, tint)
        if depth > 0.003 and G.lod == 0:
            for r in rings:
                G.skin([np.c_[r, np.full(len(r), d)], np.c_[r, np.full(len(r), d + depth)]], mat, shade(tint, 0.86), 40, closed=True)
    return kx * (hi[0] - lo[0]), ky * (hi[1] - lo[1])


def bracket(G, u, z, p, c="#1f2124"):
    """Potence en fer forgé perpendiculaire au mur, dans un repère tourné vers la rue."""
    G.tube([(0, z, 0), (p, z, 0)], 0.012, "fer_forge", c, sides=4)
    if G.lod:
        return
    a = np.linspace(0, math.pi / 2, 7)
    G.tube([(0.7 * p * math.sin(x), z - 0.3 + 0.28 * (1 - math.cos(x)), 0) for x in a], 0.008, "fer_forge", c, sides=4, caps=False)
    q = O.spiral((p + 0.03, z + 0.045), 0.045, 0.012, -math.pi / 2, 1.7 * math.pi, 12)
    G.tube(np.c_[q, np.zeros(len(q))], 0.006, "fer_forge", c, sides=3)


def build(G, s, d):
    """Une enseigne de fiche, posée à la saillie d."""
    t, u, z, w, h = s["text"], s["u"], s["z"], s["w"], s["h"]
    kind = s.get("kind") or ("bandeau" if s.get("bg") else "lettres")
    style = s.get("font") or "sans"
    c, bg = s.get("color"), s.get("bg")
    bev = 0.008 if G.lod == 0 else 0
    if kind == "lettres":
        c = c or "#e8e4da"
        text(G, t, style, u, z, w, h, d + (0.012 if h > 0.12 else 0.004), 0.028 if h > 0.12 else 0.012, "enseigne", c)
    elif kind == "peint":
        if bg:
            O.plane(G, O.fill([("f", rect(u, u + w, z, z + h))])["f"], d + 0.005, "enduit_lisse", bg)
        text(G, t, style, u + 0.04 * w, z + 0.12 * h, 0.92 * w, 0.76 * h, d + (0.0101 if bg else 0.005), 0, "enseigne", c or "#3a3532")
    elif kind == "plaque_rue":
        bg, c = bg or PLAQUE, c or "#f2f2ee"
        G.box(u, u + w, z, z + h, d, d + 0.014, "enseigne", bg, bevel=0.004 if G.lod == 0 else 0)
        L = G.at(0, 0, d + 0.014)
        e = 0.07 * min(w, h)
        P = rect(u + e, u + w - e, z + e, z + h - e)[::-1]
        if G.lod == 0:
            L.skin([np.c_[O.offset(P, -0.25 * e), np.full(4, 0.0052)], np.c_[P, np.full(4, 0.0052)]], "enseigne", c, 0, closed=True)
        text(L, t, style, u + 2.4 * e, z + 2.6 * e, w - 4.8 * e, h - 5.2 * e, 0.0052, 0, "enseigne", c)
    elif kind == "drapeau":
        p = w + 0.16
        A = G.at(u, 0, d, math.pi / 2)  # u local : vers la rue ; face vers la gauche
        bracket(A, 0, z + h + 0.07, p)
        bg = bg or "#e6e0d2"
        A.box(0.12, 0.12 + w, z, z + h, -0.022, 0.022, "enseigne", bg, skip="", bevel=bev)
        for x in (0.2, 0.04 + w):
            A.box(x - 0.006, x + 0.006, z + h, z + h + 0.07, -0.006, 0.006, "fer_forge", O.IRON, skip="zZ")
        text(A, t, style, 0.12 + 0.07 * w, z + 0.12 * h, 0.86 * w, 0.76 * h, 0.0275, 0, "enseigne", c or "#2b2b2b")
        B = G.at(u, 0, d + 0.24 + w, -math.pi / 2)
        text(B, t, style, 0.12 + 0.07 * w, z + 0.12 * h, 0.86 * w, 0.76 * h, 0.0275, 0, "enseigne", c or "#2b2b2b")
    elif kind == "store":
        x = G.at(0, 0, 0)
        p, c0 = 1.0, bg or "#8c2f2b"
        zt, zb = z + h + 0.45, z + h
        x.quads([[(u, zb, d + p), (u + w, zb, d + p), (u + w, zt, d), (u, zt, d)], [(u, z, d + p), (u + w, z, d + p), (u + w, zb, d + p), (u, zb, d + p)],
                 [(u, zt - 0.012, d), (u + w, zt - 0.012, d), (u + w, zb - 0.012, d + p - 0.006), (u, zb - 0.012, d + p - 0.006)],
                 [(u + w, z, d + p - 0.006), (u, z, d + p - 0.006), (u, zb, d + p - 0.006), (u + w, zb, d + p - 0.006)]], "tissu", c0)
        x.box(u - 0.02, u + w + 0.02, zt - 0.03, zt + 0.09, d, d + 0.1, "metal_peint", "#d9d7d1", bevel=2 * bev)
        text(x, t, style, u + 0.06 * w, z + 0.16 * h, 0.88 * w, 0.66 * h, d + p + 0.005, 0, "enseigne", c or "#f1ede2")
    else:  # bandeau
        bg = bg or "#2f3437"
        G.box(u, u + w, z, z + h, d, d + 0.05, "enseigne", bg, bevel=bev)
        if G.lod == 0:
            P = rect(u + 0.02, u + w - 0.02, z + 0.02, z + h - 0.02)[::-1]
            G.skin([np.c_[O.offset(P, -0.022), np.full(4, d + 0.0505)], np.c_[O.offset(P, -0.018), np.full(4, d + 0.062)], np.c_[O.offset(P, -0.004), np.full(4, d + 0.062)], np.c_[P, np.full(4, d + 0.0505)]],
                   "enseigne", shade(bg, 1.12), 0, closed=True)
        text(G, t, style, u + 0.06 * w, z + 0.18 * h, 0.88 * w, 0.64 * h, d + 0.05, 0.014 if h > 0.2 else 0.006, "enseigne", c or "#ece6d8")


def cutouts(kind, w, h):
    """Découpes types d'un motif de vitrine, dans un cadre w x h posé en (0, 0) : [(polygone, part de la teinte)]."""
    at = lambda q: [(w / 2 + x * w / 2, h / 2 + y * h / 2) for x, y in q]  # noqa: E731  cadre de -1 à 1
    ring = lambda rx, ry, cx=0.0, cy=0.0, n=28: [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]  # noqa: E731
    if kind == "disque":
        return [(at(ring(1, 1)), 1.0)]
    if kind == "soleil":
        rays = [[(0.42 * math.cos(a - 0.11), 0.42 * math.sin(a - 0.11)), (math.cos(a), math.sin(a)), (0.42 * math.cos(a + 0.11), 0.42 * math.sin(a + 0.11))] for a in np.arange(16) * math.pi / 8]
        return [(at(q), 1.0) for q in (ring(0.36, 0.36), *rays)]
    if kind == "lotus":  # pétales en amande, ceux du milieu devant
        out = []
        for a, s in ((-72, 0.8), (72, 0.8), (-48, 0.9), (48, 0.9), (-24, 0.97), (24, 0.97), (0, 1.0)):
            t = np.linspace(0, 1, 9)
            side = np.c_[0.17 * np.sin(math.pi * t**0.8), t]
            q = np.r_[side, side[-2:0:-1] * (-1, 1)] * s
            c, n = math.cos(math.radians(a)), math.sin(math.radians(a))
            out.append(([(x * c + y * n, y * c - x * n) for x, y in q], 1.0 if a % 48 else 0.86))
        lo, hi = (f(np.concatenate([q for q, _ in out]), 0) for f in (np.min, np.max))  # ramené au cadre
        return [((np.array(q) - lo) / (hi - lo) * (w, h), k) for q, k in out]
    if kind == "main":
        f = lambda x, y0, y1, r, t: LineString([(x, y0), (x + t, y1)]).buffer(r, 5)  # noqa: E731
        g = unary_union([box(-0.5, -0.55, 0.5, 0.1).buffer(0.12, 4), box(-0.36, -0.95, 0.36, -0.5), f(-0.47, 0.1, 0.68, 0.13, -0.09), f(-0.16, 0.1, 0.86, 0.13, -0.03), f(0.16, 0.1, 0.82, 0.13, 0.04), f(0.47, 0.1, 0.6, 0.12, 0.12), f(-0.55, -0.35, 0.12, 0.14, -0.3)])
        return [(at(g.exterior.coords[:-1]), 1.0)]
    n = max(2, round(w / 0.06))  # film dépoli, au besoin à bord supérieur en vague
    amp = 0.1 * h if kind == "vagues" else 0.0
    top = [(w * i / n, h - amp * (1 - math.sin(2 * math.pi * w * i / n / max(0.9, 0.45 * w)))) for i in range(n, -1, -1)] if amp else [(w, h), (0, h)]
    return [([(0, 0), (w, 0), *top], 1.0)]


def motif(G, x, a, bays, cadre=None):
    """Découpe ou peinture sur vitre. `motif` : disque, soleil, lotus, main, vagues, depoli ; `formes` [{poly, color}] et `traits`
    [{ligne, e, color}] en mètres de façade. Les formes se recoupent au lieu de se superposer, et s'arrêtent au bord de la vitre."""
    c = x.get("color") or "#e9e6dc"
    z, w, h = cadre or (x["z"], x.get("w", 0.6), x.get("h", 0.6))
    kind = x.get("motif") if x.get("motif") in ("disque", "soleil", "lotus", "main", "vagues", "depoli") else {"film_vague": "vagues", "soleil_peint": "soleil"}.get(x.get("kind"))
    L = [(Polygon([(a + p, z + q) for p, q in r]), shade(c, k)) for r, k in (cutouts(kind, w, h) if kind else [])]
    L += [(Polygon(q["poly"]), q.get("color") or c) for q in x.get("formes", [])]
    L += [(LineString(q["ligne"]).buffer(q.get("e", 0.02) / 2, 3), q.get("color") or c) for q in x.get("traits", [])]
    for b, d in bays:
        hole, over = ancien.poly(b.path), []
        for g, t in L[::-1]:  # la dernière est devant
            g = make_valid(g).intersection(hole)
            if over:
                g = g.difference(unary_union(over))
            if G.lod:
                g = g.simplify(0.03)
            if g.area > (0.03 if G.lod else 2e-4):
                over.append(g)
                O.plane(G, ancien.mesh([g]), d, "enseigne", t)
