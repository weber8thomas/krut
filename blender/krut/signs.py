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


def text(G, s, style, u, z, w, h, d, depth, mat, tint, stretch=1.2, angle=0.0, back=False):
    """Écrit s au mieux dans le rectangle (u, z, w, h) : u, z coin bas gauche. depth 0 : lettres peintes ; angle : degrés, le texte
    monte vers la droite, le rectangle tourne avec lui ; back : lettres libres, vues aussi de dos."""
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
    c, t = np.array([u + w / 2, z + h / 2]), math.radians(angle)
    turn = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])

    def f(p):
        q = (p - (lo + hi) / 2) * (kx, ky)
        return q @ turn + c
    for ext, holes in sh:
        rings = [f(ext), *(f(q) for q in holes)]
        try:
            v, t = triangulate(rings)
        except Exception:  # contour dégénéré d'une police
            continue
        t = v[t]
        a = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
        t[a < 0] = t[a < 0][:, ::-1]
        t = t[np.abs(a) > 1e-10]
        O.plane(G, t, d + depth, mat, tint)
        if back:
            G.tris(np.concatenate([t[:, ::-1], np.full((*t.shape[:2], 1), d)], -1), t[:, ::-1], mat, shade(tint, 0.7))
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


def crown(G, s, style, c, r, h, d, mat, tint, at=0.0):
    """Écrit s en couronne autour de c, à la ligne de base r ; h : hauteur des capitales. Un `|` sépare le haut, lu dans le sens de
    la montre, et le bas, lu de gauche à droite. at : angle du milieu du texte, dans le sens de la montre depuis le haut."""
    if G.lod or font(style) is None:
        return
    cap = max(p[:, 1].max() for p in glyph(style, "H")[1])
    for part, up in zip(s.split("|"), (1, -1)):
        k = h / cap
        adv = [glyph(style, ch)[0] * k * 1.06 for ch in part]
        r0 = r if up > 0 else r + h
        most = (1.5 if "|" in s else 1.9) * math.pi * r0
        f = min(1.0, most / max(sum(adv), 1e-6))
        a = at - f * sum(adv) / 2 / r0
        for ch, w in zip(part, adv):
            m = a + f * w / 2 / r0
            a += f * w / r0
            t = np.array([math.cos(m), -math.sin(m) * up])
            n = np.array([math.sin(m), math.cos(m) * up])
            o = np.asarray(c) + n * r0
            for ext, holes in shapes(style, ch, 0.03):
                x = lambda p: o + (p[:, :1] * k * f) * t + (p[:, 1:] * k) * n * up  # noqa: E731,B023
                try:
                    v, i = triangulate([x(ext), *(x(q) for q in holes)])
                except Exception:  # contour dégénéré d'une police
                    continue
                q = v[i]
                e, g = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
                z = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]
                q[z < 0] = q[z < 0][:, ::-1]
                O.plane(G, q[np.abs(z) > 1e-10], d, mat, tint)


def roundel(G, s, c, r, d, lip=0.0, relief=True):
    """Disque peint de centre c et de rayons r, à la saillie d : bande extérieure, médaillon, jonc ou filet entre les deux, textes.
    La peinture est un peu passée. Sans texte lisible, rien n'est inventé."""
    near, (x, y), (rx, ry), R = G.lod == 0, c, r, min(r)
    bg, ink = s.get("bg") or "#6d6a5e", s.get("color") or "#cfc8b4"
    mid = s.get("centre") or shade(bg, 0.42)
    a = np.linspace(0, 2 * math.pi, (36 if near else 12) + 1)[:-1]
    ring = lambda k, q: np.c_[x + (rx - k) * np.cos(a), y + (ry - k) * np.sin(a), np.full(len(a), q)]  # noqa: E731
    n, band = ancien.Noise(G.seed + 11), 0.46 * R  # largeur de la bande, cercle compris

    def worn(X, tint):
        """Larges nuages, voile sombre vers le bas et un peu de rouille près du bord."""
        v = 0.6 * n(X[:, 0], X[:, 1], 0.42, 1) + 0.4 * n(X[:, 0], X[:, 1], 0.12, 2)
        q = np.hypot((X[:, 0] - x) / rx, (X[:, 1] - y) / ry)
        rust = np.clip(3.2 * (q - 0.72) + 0.8 * n(X[:, 0], 0.4 * X[:, 1], 0.1, 3) - 0.35, 0, 1) * (0.35 if relief else 0.0)
        t = np.clip(np.array(O.rgb(tint)) * (1 + 0.16 * v - 0.1 * np.clip((y - X[:, 1]) / ry, 0, 1))[:, None], 0, 1)
        return t + (np.array(O.rgb("#5d4433")) - t) * rust[:, None]
    m, e = band / 2 + lip / 2, (band + R) / 2
    for K, tint in (([lip, m, band] if near else [lip, band], bg), ([band, e, None] if near else [band, None], mid)):
        for k0, k1 in zip(K, K[1:]):  # None : fermé au centre
            o, i = ring(k0, d), ring(k1, d) if k1 is not None else np.tile([x, y, d], (len(a), 1))
            T = np.stack([o, np.roll(o, -1, 0), i], 1)
            if k1 is not None:
                T = np.concatenate([T, np.stack([np.roll(o, -1, 0), np.roll(i, -1, 0), i], 1)])
            G.tris(T, T[..., :2], "enseigne", worn(T.reshape(-1, 3), tint).reshape(-1, 3, 3) if near else tint)
    for k, q in ((band, 0.011), (lip + 0.03 * R, 0.006)) if near else ():
        L = [(k - q, d), (k - 0.5 * q, d + 0.006), (k + 0.5 * q, d + 0.006), (k + q, d)] if relief else [(k - q, d + 0.005), (k + q, d + 0.005)]
        G.skin([ring(*p) for p in L], "enseigne", shade(ink, 0.86), 25, closed=True)
    style = s.get("font") or "sans"
    if s.get("couronne"):
        crown(G, s["couronne"], style, c, R - band + 0.26 * (band - lip), 0.44 * (band - lip), d + 0.005, "enseigne", ink)
    q = 0.82 * (R - band)
    text(G, s["text"], style, x - q, y - 0.42 * q, 2 * q, 0.84 * q, d + 0.005, 0, "enseigne", ink)


def drum(G, s, d):
    """Enseigne ronde en drapeau : tambour ou disque épais cerclé de métal, sur potence ou sur deux bras."""
    u, z, w, h = s["u"], s["z"], s["w"], s["h"]
    near, e = G.lod == 0, max(s.get("e", 0.08), 0.04) / 2
    A = G.at(u, 0, d, math.pi / 2)  # u local : vers la rue ; face vers la gauche
    x, y, rx, ry = 0.12 + w / 2, z + h / 2, w / 2, h / 2
    a = np.linspace(0, 2 * math.pi, (36 if near else 12) + 1)[:-1]
    ring = lambda k, q: np.c_[x + (rx - k) * np.cos(a), y + (ry - k) * np.sin(a), np.full(len(a), q)]  # noqa: E731
    lip = min(0.03, 0.12 * min(rx, ry))
    P = [(lip, e - 0.012), (lip, e), (0.006, e), (0, e - 0.006), (0, 0.006 - e), (0.006, -e), (lip, -e), (lip, 0.012 - e)] if near else [(lip, e), (0, e), (0, -e), (lip, -e)]
    A.skin([ring(*p) for p in P[::-1]], "metal_peint", s.get("cercle") or shade(s.get("bg") or "#6d6a5e", 0.5), 40, closed=True)
    for L in (A, G.at(u, 0, d + 2 * x, -math.pi / 2)):
        roundel(L, s, (x, y), (rx, ry), e - (0.012 if near else 0), lip)
    iron, side = O.IRON, lambda t: x - rx * math.cos(t)  # bord du disque côté mur, à l'angle t de l'horizontale
    t = max(0.006, min(0.016, 0.02 * h + 0.002))

    def arm(q, z1):
        A.box(0.0, side(q) + 0.02, z1 - t, z1 + t, -t, t, "fer_forge", iron, skip="uU")
        A.box(0.0, 0.012, z1 - 0.07, z1 + 0.07, -0.035, 0.035, "fer_forge", iron, skip="u")
        if near:
            for v in (-0.05, 0.05):
                A.box(0.012, 0.02, z1 + v - 0.009, z1 + v + 0.009, -0.009, 0.009, "fer_forge", iron, skip="u")
    if s.get("attache") == "bras":
        for q in (0.52, -0.52):
            arm(q, y + ry * math.sin(q))
        return
    top = z + h + 0.09
    bracket(A, 0, top, w + 0.16)
    A.box(0.0, 0.012, top - (0.34 if near else 0.06), top + 0.05, -0.03, 0.03, "fer_forge", iron, skip="u")
    for q in (-0.45, 0.45):
        zz = y + ry * math.sqrt(1 - q * q) - 0.01
        A.box(x + q * rx - 0.006, x + q * rx + 0.006, zz, top, -0.006, 0.006, "fer_forge", iron, skip="zZ")
    arm(0.0, y)


def frame(G, u, w, z, h, d, down):
    """Châssis de fer derrière des lettres posées sur un toit ou un bandeau : deux lisses, montants et pieds de hauteur `down`."""
    for y in (z + 0.2 * h, z + 0.75 * h):
        G.box(u, u + w, y - 0.015, y + 0.015, d - 0.035, d - 0.005, "fer_forge", O.IRON, skip="")
    for x in np.linspace(u + 0.04, u + w - 0.04, max(2, round(w / 1.2) + 1)):
        G.box(x - 0.015, x + 0.015, z - down, z + 0.9 * h, d - 0.065, d - 0.035, "fer_forge", O.IRON, skip="z")
        if G.lod == 0:
            G.tube([(x, z + 0.7 * h, d - 0.06), (x, z - down, d - 0.06 - 0.5 * (h + down))], 0.01, "fer_forge", O.IRON, sides=4)


def build(G, s, d):
    """Une enseigne de fiche, posée à la saillie d."""
    if s.get("kind") == "drapeau" and s.get("forme") == "rond":
        return drum(G, s, d)
    t, u, z, w, h, turn = s["text"], s["u"], s["z"], s["w"], s["h"], s.get("angle", 0.0)
    kind = s.get("kind") or ("bandeau" if s.get("bg") else "lettres")
    style, wide = s.get("font") or "sans", 9 if s.get("etire") else 1.2
    if s.get("espace"):  # lettres écartées
        t = "\n".join(" ".join(q) for q in t.split("\n"))
    c, bg = s.get("color"), s.get("bg")
    bev = 0.008 if G.lod == 0 else 0
    if kind == "lettres":
        c = c or "#e8e4da"
        text(G, t, style, u, z, w, h, d + (0.012 if h > 0.12 else 0.004), 0.028 if h > 0.12 else 0.012, "enseigne", c, stretch=wide, angle=turn, back=s.get("pieds") is not None)
        if s.get("pieds") is not None:
            frame(G, u, w, z, h, d, s["pieds"])
    elif kind == "peint" and s.get("forme") == "rond":
        roundel(G, s, (u + w / 2, z + h / 2), (w / 2, h / 2), d + 0.005, relief=False)
    elif kind == "peint":
        if bg:
            O.plane(G, O.fill([("f", rect(u, u + w, z, z + h))])["f"], d + 0.005, "enduit_lisse", bg)
        text(G, t, style, u + 0.04 * w, z + 0.12 * h, 0.92 * w, 0.76 * h, d + (0.0101 if bg else 0.005), 0, "enseigne", c or "#3a3532", stretch=wide, angle=turn)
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
        bg, e, hung = bg or "#e6e0d2", max(s.get("e", 0.044), 0.02) / 2, s.get("attache")
        A.box(0.12, 0.12 + w, z, z + h, -e, e, "enseigne", bg, skip="", bevel=bev)
        if hung == "bras":  # caisson tenu par le côté : deux pattes au mur
            for y in (z + 0.22 * h, z + 0.78 * h):
                A.box(0, 0.12, y - 0.015, y + 0.015, -0.015, 0.015, "fer_forge", O.IRON, skip="uU")
        else:  # pendu à sa potence, ou à deux crochets sous un objet déjà en place
            top = z + h + (0.07 if hung != "crochets" else 0.12)
            if hung != "crochets":
                bracket(A, 0, top, p)
            for x in (0.2, 0.04 + w):
                A.box(x - 0.006, x + 0.006, z + h, top, -0.006, 0.006, "fer_forge", O.IRON, skip="zZ" if hung != "crochets" else "z")
        text(A, t, style, 0.12 + 0.07 * w, z + 0.12 * h, 0.86 * w, 0.76 * h, e + 0.0055, 0, "enseigne", c or "#2b2b2b")
        B = G.at(u, 0, d + 0.24 + w, -math.pi / 2)
        text(B, t, style, 0.12 + 0.07 * w, z + 0.12 * h, 0.86 * w, 0.76 * h, e + 0.0055, 0, "enseigne", c or "#2b2b2b")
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
        text(G, t, style, u + 0.06 * w, z + 0.18 * h, 0.88 * w, 0.64 * h, d + 0.05, 0.014 if h > 0.2 else 0.006, "enseigne", c or "#ece6d8", stretch=wide)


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
