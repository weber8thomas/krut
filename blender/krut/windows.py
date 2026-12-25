"""Baies d'une façade : fenêtres, portes, vitrines, passages, soupiraux.

`Bay` calcule les contours d'une baie ; `build(G, bay)` la dessine. Les menuiseries sont glissées derrière
le tableau : elles peuvent déborder du contour d'un arc sans se voir, ce qui évite de les découper.
"""
from __future__ import annotations

import math

import numpy as np
import shapely

from . import ancien, entree
from . import ornament as O
from .ornament import h01, offset, pick, rect, shade

STONE = {"gres_taille": "#b39482", "gres_moellon": "#a98a78", "pierre_claire": "#cdbfa6", "beton": "#b5b0a6"}
WHITE = "#e9e7e1"
ROOM = ("#6f675b", "#7d776c", "#57524c", "#837a69", "#6a6d69", "#8a8071", "#a39a88", "#b7ac97", "#8b9490")
GOODS = ("#8c5a46", "#c9b37e", "#5e7468", "#d8d0c0", "#6a5b73", "#a67c52", "#44525c", "#b98f86", "#e8e2d4", "#3f4a44")


# --------------------------------------------------------------------------- contours

def indoors(draw):
    """Ce qui est derrière la vitre reste à l'abri : pas de peinture écaillée."""
    def shelter(G, *a, **k):
        was, G.peel = G.peel, False
        try:
            return draw(G, *a, **k)
        finally:
            G.peel = was
    return shelter


def head_line(kind, w, r, tol=0.006):
    """Ligne de tête, de la naissance gauche à la naissance droite, dans un repère centré : (u, hauteur au-dessus de la naissance)."""
    a = w / 2
    if kind in (None, "droit") or r <= 0.005:
        return np.array([(-a, 0), (a, 0)], "f8")
    n = min(18, max(3, math.ceil(math.sqrt(r / tol))))  # flèche de chaque facette au-dessous de tol
    n += n % 2
    if kind == "segment":
        R = (a * a + r * r) / (2 * r)
        t = np.linspace(-1, 1, n + 1) * math.asin(min(1.0, a / R)) if r <= a else np.linspace(-1, 1, n + 1) * (math.pi - math.asin(a / R))
        return np.stack([R * np.sin(t), r - R + R * np.cos(t)], 1)
    if kind == "ogive" and r > a * 1.02:
        R = (a * a + r * r) / (2 * a)
        t = np.linspace(0, math.asin(min(1.0, r / R)), n // 2 + 1)
        left = np.stack([R - a - R * np.cos(t), R * np.sin(t)], 1)
        return np.concatenate([left, left[-2::-1] * (-1, 1)])
    t = np.linspace(math.pi, 0, n + 1)
    e = 0.82 if kind == "anse" else 1.0  # anse de panier : épaules plus pleines qu'une ellipse
    c, s = np.cos(t), np.sin(t)
    return np.stack([a * np.sign(c) * np.abs(c) ** e, r * s**e], 1)


def rise_of(o):
    k, w = o.get("head", "droit"), o["w"]
    if k == "droit":
        return 0.0
    r = o.get("rise") or {"segment": 0.13 * w, "plein_cintre": w / 2, "anse": 0.36 * w, "ogive": 0.95 * w}[k]
    return min(r, 0.95 * o["h"])


class Bay:
    """Une baie et ses contours. wl, wr : largeurs de chambranle, réduites entre deux baies jumelles."""

    def __init__(self, o, style, base=0.0, lod=0):
        self.o, self.S, self.d0, self.lod = o, style, base, lod  # style["wall"] : matière du mur ou de la zone percée
        self.t = t = o["t"]
        self.db = base - (0.012 if style.get("worn") else 0)  # sur un mur bombé, le chambranle s'enfonce un peu
        self.fine = lod == 0 and o["z"] < style["z0"] + 7.5  # plus haut, personne ne voit les millimètres
        self.u, self.w, self.h, self.zb, self.zt = o["u"], o["w"], o["h"], o["z"], o["z"] + o["h"]
        self.ul, self.ur = self.u - self.w / 2, self.u + self.w / 2
        self.rise = r = rise_of(o)
        if t == "oculus":
            a = np.linspace(-math.pi / 2, -2.5 * math.pi, 21 if lod == 0 else 11)[:-1]
            self.path = np.stack([self.u + self.w / 2 * np.cos(a), self.zb + self.h / 2 + self.h / 2 * np.sin(a)], 1)
        else:
            top = head_line(o.get("head"), self.w, r, 0.03 if lod else 0.006 if self.fine else 0.012) + (self.u, self.zt - r)
            self.path = np.concatenate([[(self.ul, self.zb)], top, [(self.ur, self.zb)]])
        s = o.get("surround")
        self.s = s
        self.sd = (s.get("d", 0.03) or 0.012) if s else 0.0
        self.wl = self.wr = self.wt = (s.get("w", 0.16) if s else 0.0)
        self.tl = self.tr = False  # chambranle commun avec la baie voisine
        self.smat = O.matter((s or {}).get("material") or ("gres_taille" if s else style["wall"][0]))
        self.stint = (s or {}).get("color") or (STONE.get(self.smat, style["wall"][1]) if s else style["wall"][1])
        self.wood = self.smat.startswith("bois")
        deep = {"porte": 0.24, "porte_cochere": 0.32, "vitrine": 0.14, "garage": 0.2, "soupirail": 0.16, "aveugle": 0.07, "oculus": 0.16}
        self.depth = 0.12 if style["timber"] and t in ("fenetre", "porte_fenetre") else deep.get(t, style["reveal"])
        if t == "aveugle" and o.get("guard") == "abat_son":
            self.depth = 0.2
        if o.get("recess") is not None:
            self.depth = max(float(o["recess"]), 0.03)
        self.deep = self.depth > 0.6  # loggia ou porche : joues, sol et plafond dans la matière du mur
        c = (s or {}).get("crown", "aucun")
        self.crown = None if c == "aucun" else c
        head = (s or {}).get("top")  # hauteur du linteau, si la fiche la donne
        carved = self.crown in ("fronton_triangle", "fronton_segment") and (style["eared"] or style["wall"][0] == "brique") or self.crown == "accolade"
        self.lintel = bool(s) and carved and not self.wood
        self.wh = head or ({"fronton_segment": min(0.4, max(0.3, 0.3 * self.w))}.get(self.crown, min(0.6, max(0.34, 0.46 * self.w))) if self.lintel else None)
        self.square = bool(s) and (r > 0 and (self.crown is not None or self.wood) or bool(head) and t != "oculus")  # dehors droit, dedans cintré
        self.belle = style["eared"] and not self.wood  # vers 1900 : crossettes, consoles cannelées sous l'appui
        # Encadrement taillé dans la pierre : chanfrein arrêté au pied, arc, fronton ou accolade en creux dans le linteau.
        self.cut_in = lod == 0 and bool(s) and not self.wood and r == 0 and (self.belle or self.crown == "accolade" or "pied" in s or bool(s.get("crossettes"))) and t in ("fenetre", "porte_fenetre", "porte", "aveugle")
        self.has_sill = bool(s and s.get("sill")) and s["sill"] != "incorpore" and t in ("fenetre", "oculus", "soupirail", "vitrine", "aveugle")
        self.closed = t in ("oculus",) or (t in ("fenetre", "soupirail", "aveugle", "vitrine") and bool(s) and not self.has_sill and s.get("bas") is not False and self.zb > style["z0"] + 0.25)

    @property
    def bracketed(self):
        """Appui sur consoles cannelées, vers 1900, aux étages."""
        return (bool(self.crown) or self.S["eared"]) and self.S["wall"][0] == "brique" and self.zb > self.S["z0"] + 2.2

    @property
    def sill_h(self):
        return 0.055 if self.wood else 0.116 if self.lod == 0 else 0.11

    @property
    def top(self):
        """Dessus du chambranle."""
        return self.zt + (self.wh or self.wt)

    def outer(self):
        """Contour extérieur du chambranle, mêmes sommets que `path` (ou droit si `square`)."""
        if self.square or self.lintel:
            b = self.zb - (self.wt if self.closed else 0)
            return np.array([(self.ul - self.wl, b), (self.ul - self.wl, self.top), (self.ur + self.wr, self.top), (self.ur + self.wr, b)])
        p = offset(self.path, self.wt, self.closed)
        p[:, 0] = np.clip(p[:, 0], self.ul - self.wl, self.ur + self.wr)
        return p

    def cut(self):
        """Trou à ouvrir dans le mur : l'extérieur du chambranle, qui recouvre donc un mur absent."""
        g = 0.004
        p = self.outer() if self.s else self.path
        p = np.array(p)
        if self.s:  # léger recouvrement, et languette de mur entre deux baies jumelles
            c = p.mean(0)
            p = p - np.sign(p - c) * g
            if not self.closed:
                p[[0, -1], 1] = self.zb - (0.02 if self.s.get("bas") is False else 0)  # le trou rejoint celui de la baie du dessous
        return p[::-1]

    @property
    def df(self):
        return self.d0 - self.depth


# --------------------------------------------------------------------------- encadrement et tableau

def reveal(G, b, back):
    """Tableau, chambranle, appui, clef et couronnement."""
    w, wt = b.S["wall"]
    m, c, d, s = b.smat, b.stint, b.d0 + b.sd, b.s
    I = b.path
    up = lambda p, z: np.c_[p, np.full(len(p), z)]  # noqa: E731
    big = b.t in ("passage", "porte_cochere", "garage", "vitrine")
    if b.deep and b.t != "passage":
        x = b.d0 - 0.22
        G.skin([up(I, back), up(I, x)], w, wt, closed=b.closed, lm=True)
        if not b.closed:
            G.quads([[(b.ul, b.zb, x), (b.ur, b.zb, x), (b.ur, b.zb, back), (b.ul, b.zb, back)]], "beton", "#a9a59c", lm=True)
        back = x
    if not s:
        G.skin([up(I, back), up(I, b.d0)], w, wt, closed=b.closed, lm=False)
    else:
        X = b.outer()
        if b.crown == "linteau_echancre":
            entree.stone(G, b, back)
        elif b.cut_in:
            carved(G, b, back)
        elif b.square or b.lintel:
            tri = O.fill([("s", X[::-1])], [I[::-1]] if not b.closed else [I[::-1]])["s"]
            O.plane(G, tri, d, m, c)
            e = min(0.012, b.sd * 0.6) if G.lod == 0 else 0
            G.skin([up(I, back), up(I, d - e), up(offset(I, e, b.closed), d + 0.0005)] if e else [up(I, back), up(I, d)], m, c, closed=b.closed)
            G.skin([up(X, d), up(X, b.db)], m, c, 0, closed=b.closed)
        else:
            f = lambda k: I + (X - I) * k  # noqa: E731
            sw = max(b.wt, 0.02)
            if s.get("voussures"):  # portail : arcs en retrait les uns derrière les autres, arête abattue
                n, y0 = s["voussures"], b.d0 - 0.75 * b.depth
                rows = [up(I, back)]
                for k in range(n):
                    y = y0 + (d - y0) * (k + 1) / n
                    rows += [up(f(k / n), y - 0.03), up(f((k + 0.03 * n / sw) / n), y)] if G.lod == 0 else [up(f(k / n), y)]
                    rows += [up(f((k + 0.55) / n), y), up(f((k + 0.68) / n), y - 0.022), up(f((k + 0.82) / n), y)] if G.lod == 0 else []
                    rows += [up(f((k + 1) / n), y)]
                rows += [up(X, b.db)]
            elif s.get("ebrasement"):  # joues biaises, du fond du tableau au nu du mur
                rows = [up(I, back), up(I, back + 0.03), up(f(0.985), d), up(X, d), up(X, b.db)]
            elif G.lod > 0:
                rows = [up(I, back), up(I, d), up(X, d), up(X, b.db)]
            elif b.wood:
                rows = [up(I, back), up(I, d - 0.012), up(f(0.012 / sw), d), up(f(1 - 0.008 / sw), d), up(X, d - 0.008), up(X, b.db)]
            elif b.S["ornate"] and b.sd >= 0.03:  # chambranle à deux ressauts
                y = b.d0 + b.sd * 0.55
                rows = [up(I, back), up(I, y), up(f(0.55), y), up(f(0.62), b.d0 + b.sd * 0.75), up(f(0.72), d - 0.004), up(f(0.78), d), up(X, d), up(X, b.db)]
            else:  # pierre : feuillure des volets et arête abattue
                k = min(0.3, 0.04 / sw)
                rows = [up(I, back), up(I, d - 0.016), up(f(k), d - 0.016), up(f(k), d), up(f(1 - 0.006 / sw), d), up(X, d - 0.006), up(X, b.db)]
                if not b.fine:
                    rows[4:6] = [up(X, d)]
            G.skin(rows, m, c, closed=b.closed)
    if b.t in ("passage",):
        return
    # Dessous de la baie, du fond du tableau au nu du mur ou de l'appui. Sous une porte, la pierre du seuil.
    a, z = (b.ul, b.ur), b.zb
    if ground_door(b):
        m, c = threshold(b)
    if not b.closed:
        y = b.d0 - 0.03 if s and s.get("bas") is False else d if s and not b.has_sill else b.d0
        if s and (s.get("voussures") or s.get("ebrasement")):
            a = (b.ul - b.wl, b.ur + b.wr)
        G.quads([[(a[0], z, y), (a[1], z, y), (a[1], z, back), (a[0], z, back)]], m, c)
        if s and not b.has_sill and not big and z > b.S["z0"] + 0.1 and s.get("bas") is not False:
            G.quads([[(a[0], z - 0.05, d), (a[1], z - 0.05, d), (a[1], z, d), (a[0], z, d)]], m, c)
    if s and s.get("sill") == "incorpore" and b.closed and not G.lod:  # petit appui mouluré pris dans le bas de l'encadrement
        x0, x1 = b.ul - 0.35 * b.wl, b.ur + 0.35 * b.wr
        L = G.at(0, 0, d)
        O.wrap(L, [(x0, 0), (x0, 0.045), (x1, 0.045), (x1, 0)], b.zb - 0.075, [(-0.036, 0.0), (-0.034, 0.012), *O.arc(-0.03, 0.016, -0.006, 0.042, 3, True), (0.0, 0.046), (0.0, 0.069), (-0.006, 0.075)], m, c, caps=(False, False))
        L.quads([[(x0 + 0.006, b.zb, 0.039), (x1 - 0.006, b.zb, 0.039), (x1 - 0.006, b.zb, 0), (x0 + 0.006, b.zb, 0)]], m, c)
    if b.has_sill or (not s and b.t == "fenetre"):
        sill(G, b, d)
    if s and s.get("keystone") and b.t != "oculus":
        keystone(G, b, d)
    if b.crown and b.crown != "linteau_echancre":
        crown(G, b)
    if s and G.lod == 0 and not b.cut_in and (b.lintel and b.crown != "accolade" or b.belle and not b.crown and b.t in ("fenetre", "porte_fenetre")):
        ears(G, b)


def carved(G, b, back):
    """Encadrement vers 1900 : linteau d'un bloc, crossettes et montants au même nu ; une moulure en creux suit les
    montants, s'arrête au-dessus de l'appui et dessine dans le linteau un arc, un fronton ou une accolade."""
    m, c, d, zt, H, first = b.smat, b.stint, b.d0 + b.sd, b.zt, b.top - b.zt, len(G.m.P)
    k = min(0.05, 0.36 * min(b.wl, b.wr))
    e = 0.9 * k  # profondeur du creux
    x0, x1, u0, u1 = b.ul - b.wl, b.ur + b.wr, b.ul - k, b.ur + k
    if b.crown == "fronton_triangle":
        y, f = zt + 0.2 * H, min(0.05, 0.05 * b.w)
        ln = [(u0, y), (u0 + f, y), (b.u, zt + 0.72 * H), (u1 - f, y), (u1, y)]
    elif b.crown == "fronton_segment":
        y = zt + k + 0.02
        f = min(max(0.68 * H - k - 0.02, 0.02), 0.16 * b.w)
        r = (b.w / 2 + k) ** 2 / (2 * f) + f / 2
        a = math.asin((b.w / 2 + k) / r)
        ln = [(b.u + r * math.sin(q), y + f - r + r * math.cos(q)) for q in np.linspace(-a, a, 11 if b.fine else 7)]
    elif b.crown == "accolade":
        y, t = zt + max(0.4 * H, k), np.linspace(-1, 1, 11 if b.fine else 7)
        ln = [(u0, y), *zip(b.u + 0.19 * b.w * t, y + 0.33 * H * (1 - np.abs(t)) ** 1.7), (u1, y)]
    else:
        y = zt + k
        ln = [(u0, y), (u1, y)]
    foot = (b.s or {}).get("pied") if b.fine else None  # bas des montants dans une autre pierre
    p = foot.get("arret", 0.13) if foot else 0.13 * min(1, b.h / 1.6)  # pied du chanfrein
    a, z = b.zb + p, b.zb + p + (2 if foot else 1.6) * k
    zr = max(b.zb + foot.get("h", 0.8), z + 0.05) if foot else 0.0
    J = np.array([(u0, z), *([(u0, zr)] if foot else []), *ln, *([(u1, zr)] if foot else []), (u1, z)])
    t = np.linspace(0, math.pi / 2, 3 if foot else 2)
    stop = [(a + (z - a) * (1 - math.cos(q)), math.sin(q)) for q in t[1:-1]]  # arrêt en congé
    # Face : linteau, puis crossettes et montants, une teinte par pierre et un joint fin entre elles.
    g, h, o = 0.0025 if b.fine else 0.0, min(0.32, 0.2 * b.h), [0.0, 0.0]
    if (b.s or {}).get("crossettes", b.S["wall"][0] == "brique" and b.crown != "accolade" and b.t in ("fenetre", "porte_fenetre")):
        o = [0.0 if tw or q - w <= 0.2 else min(0.13, q - w - 0.15) for tw, q, w in ((b.tl, b.gap[0], b.wl), (b.tr, b.gap[1], b.wr))]
    tone = lambda i: shade(c, 0.965 + 0.07 * h01(G.seed, "pierre", b.u, b.zb, i))  # noqa: E731
    low = b.zb < b.S["z0"] + 9
    q = [p for p in ln if p[0] < b.u - 1e-6], [p for p in ln if p[0] > b.u + 1e-6]
    q0 = float(np.interp(b.u, *np.array(ln).T))  # linteau en deux moitiés, pour un grain sans étirement
    G.poly([(x0, zt + g), (u0, zt + g), *q[0], (b.u, q0), (b.u, b.top), (x0, b.top)], m, tone(0), d=d)
    G.poly([(b.u, q0), *q[1], (u1, zt + g), (x1, zt + g), (x1, b.top), (b.u, b.top)], m, tone(0), d=d)
    zj, X = [], []
    for i, (x, u, w, v) in enumerate(((x0, u0, b.ul, o[0]), (x1, u1, b.ur, o[1]))):
        s = 1 if i == 0 else -1
        side = [(x, b.zb)]
        top = zt - g
        if v:
            G.poly([(x - s * v, zt - h + g), (u, zt - h + g), (u, zt - g), (x - s * v, zt - g)][::s], m, tone(3 + i), d=d)
            side += [(x, zt - h), (x - s * v, zt - h), (x - s * v, zt), (x, zt)]
            top = zt - h - g
            zj.append((x, u, zt - h))
        zj.append((x - s * v, u, zt))
        half = zr if foot else z + 0.5 * (top - z) if low else top
        gap = g if foot else 0.0
        G.poly([(x, b.zb), (w, b.zb), (w, a), *((w + (u - w) * q, y) for y, q in stop), (u, z), (u, half - gap), (x, half - gap)][::s], m, foot["color"] if foot else tone(1 + i), d=d)
        if low:
            G.poly([(x, half + gap), (u, half + gap), (u, top), (x, top)][::s], m, tone(1 + i), d=d)
        if foot:
            zj.append((x, u, zr))
        X.append([*side, (x, b.top)])
    if g:
        G.quads([[(min(x, u), v - 4 * g, d - 0.006), (max(x, u), v - 4 * g, d - 0.006), (max(x, u), v + 4 * g, d - 0.006), (min(x, u), v + 4 * g, d - 0.006)] for x, u, v in zj], m, shade(c, 0.55))
    if b.closed:  # traverse basse, sous une baie sans appui
        y = b.zb - b.wt
        G.quads([[(x0, y, d), (x1, y, d), (x1, b.zb, d), (x0, b.zb, d)]], m, tone(5))
        X = [[(x0, y), *X[0]], [(x1, y), *X[1]]]
    O.whole(G, first)
    first = len(G.m.P)
    X = np.array(X[0] + X[1][::-1])
    up = lambda q, v: np.c_[q, np.full(len(q), v)]  # noqa: E731
    G.skin([up(X, d), up(X, b.db)], m, c, 0, closed=b.closed)
    rows = [(0, 0), (0.14, 0.3), (0.55, 0.62), (0.62, 0.88), (1, 1)] if b.fine else [(0, 0), (0.5, 0.75), (1, 1)] if low else [(0, 0), (1, 1)]
    S = np.stack([up(offset(J, -k * i, False), d - e * j) for i, j in rows])
    S[:, [0, -1], 1] = z
    parts = lambda n: ((slice(0, n + 1), foot["color"]), (slice(n, -n), c), (slice(-n - 1, None), foot["color"])) if foot else ((slice(None), c),)  # noqa: E731
    for q, col in parts(1):
        G.skin(S[::-1, q], m, col, 20)
    for i, x in ((0, b.ul), (-1, b.ur)) if foot else ():  # arrêt en congé : le profil se referme en quart de rond
        Q = np.stack([np.c_[x + (S[:, i, 0] - x) * q, np.full(len(S), y), d + (S[:, i, 2] - d) * q] for y, q in ((a, 0.0), *stop, (z, 1.0))])
        G.skin(Q if i else Q[::-1], m, foot["color"], 40)
    for i, x in () if foot else ((0, b.ul), (-1, b.ur)):  # arrêt en biseau
        for q, r in zip(S[:-1, i], S[1:, i]):
            t = [(x, a, d), tuple(q), tuple(r)]
            G.poly(t if i else t[::-1], m, c)
    O.whole(G, first, each=True)
    first = len(G.m.P)
    T = S[-1, 2:-2, :2] if foot else S[-1, 1:-1, :2]
    if T[:, 1].max() > zt + 0.008:  # tympan, au fond du creux
        G.poly([(b.ul, zt), (b.ur, zt), *T[::-1]], m, shade(c, 0.98), d=d - e)
    O.whole(G, first)
    first = len(G.m.P)
    y = [zr] if foot else [0.5 * (z + zt)] if low else []
    R = [(b.zb, 0), (a, 0), *stop, (z, 1), *((v, 1) for v in y), (zt, 1)]
    R = np.array([(b.ul, *r) for r in R] + [(b.ur, *r) for r in R[::-1]])
    for q, col in parts(3 + len(stop)):
        G.skin([up(R[q, :2], back), np.c_[R[q, :2], d - e * R[q, 2]]], m, col, closed=b.closed and not foot)
    O.whole(G, first, each=True)
    if b.crown == "accolade" and b.belle:  # corniche droite au-dessus
        D = b.sd
        O.wrap(G.at(0, 0, b.d0), [(x0, 0), (x0, D), (x1, D), (x1, 0)], b.top - 0.005, [(0, 0), (0.02, 0.0), (0.02, 0.035), *O.arc(0.03, 0.045, 0.1, 0.115, 3, True), (0.13, 0.12), (0.13, 0.165), (0.0, 0.2)], m, shade(c, 0.97), caps=(False, False))
    if (b.s or {}).get("coussinets"):  # corbeaux en quart de rond sous le linteau d'une porte
        r, q = min(0.1, 0.12 * b.w), np.linspace(0, math.pi / 2, 5)
        for x, s in ((b.ul, 1), (b.ur, -1)):
            P = np.array([(x, zt - 1.7 * r), (x + s * 0.25 * r, zt - 1.7 * r), (x + s * 0.25 * r, zt - 1.45 * r), *zip(x + s * r * (1.1 - 0.85 * np.cos(q)), zt - 1.45 * r + 1.15 * r * np.sin(q)), (x + s * 1.1 * r, zt)])
            f0, f1 = back, d - e - 0.012
            G.poly([(x, zt), *P][::s], m, shade(c, 0.98), d=f1)
            G.skin([up(P, f0), up(P, f1)][::s], m, c, 30)


def ears(G, b):
    """Crossettes : la pierre du linteau déborde de part et d'autre du chambranle."""
    h, o = (min(0.32, 0.2 * b.h), 0.13) if b.belle else (0.2, 0.085)
    gap = (b.gap[0] - b.wl, b.gap[1] - b.wr)
    for x, s, tw, g in ((b.ul - b.wl, -1, b.tl, gap[0]), (b.ur + b.wr, 1, b.tr, gap[1])):
        if not tw and g > 0.2:
            u0, u1 = sorted((x - s * 0.02, x + s * min(o, g - 0.15)))
            G.box(u0, u1, b.zt + 0.01 - h, b.zt + 0.01, b.d0, b.d0 + b.sd + 0.012, b.smat, b.stint, bevel=0.01 if b.fine else 0)


def sill(G, b, d):
    m, c = b.smat, b.stint
    if not b.s:  # simple appui rapporté
        m, c = ("beton", shade(b.S["wall"][1], 0.9)) if b.S["wall"][0] in ("beton", "enduit_lisse", "enduit_gratte", "gravillon_lave", "carrelage") else (b.S["wall"][0], shade(b.S["wall"][1], 0.88))
        G.box(b.ul - 0.03, b.ur + 0.03, b.zb - 0.05, b.zb + 0.004, b.d0, b.d0 + 0.045, m, c, bevel=0.008 if G.lod == 0 else 0)
        return
    far = [min(0.17, max(0.05, g - w - 0.2)) if b.belle else 0.05 for g, w in zip(b.gap, (b.wl, b.wr))]
    o, D = (0.0 if b.tl else far[0], 0.0 if b.tr else far[1]), d - b.d0 + (0.08 if b.belle and not G.lod else 0.055)
    x0, x1 = b.ul - b.wl - o[0], b.ur + b.wr + o[1]
    if G.lod or b.wood:
        h = b.sill_h
        G.box(x0, x1, b.zb - h, b.zb, b.d0, b.d0 + D, m, c, bevel=0.01 if G.lod == 0 else 0)
        return
    L = G.at(0, 0, b.d0)
    e = 0.035
    pr = [(-0.035, 0), (-0.03, 0.02), (-0.012, 0.045), (0, 0.05), (0, 0.1), (-0.014, 0.116)]
    if not b.fine:
        pr = [(-0.035, 0), (0, 0.05), (0, 0.105), (-0.014, 0.116)]
    if b.belle and b.bracketed:  # dalle de 10 cm, larmier, puis une petite moulure
        e = 0.08
        pr = [(-e, -0.055), (-e + 0.012, -0.05), (-e + 0.016, -0.028), (-e + 0.036, -0.006), (-e + 0.036, 0.01), (0, 0.014), (0, 0.105), (-0.014, 0.116)] if b.fine else [(-e, -0.055), (-e + 0.036, 0.008), (0, 0.014), (0, 0.105), (-0.014, 0.116)]
    h = 0.116 - pr[0][1]
    plan = ([] if b.tl else [(x0, 0)]) + [(x0, D), (x1, D)] + ([] if b.tr else [(x1, 0)])  # appui continu entre baies jumelles
    O.wrap(L, plan, b.zb - 0.116, pr, m, c, caps=(False, False))
    e0, e1 = 0 if b.tl else 1, 0 if b.tr else 1
    L.quads([[(x0 + 0.014 * e0, b.zb, D - 0.014), (x1 - 0.014 * e1, b.zb, D - 0.014), (x1 - 0.014 * e1, b.zb, 0), (x0 + 0.014 * e0, b.zb, 0)],
             [(x0 + e * e0, b.zb - h, 0), (x1 - e * e1, b.zb - h, 0), (x1 - e * e1, b.zb - h, D - e), (x0 + e * e0, b.zb - h, D - e)]], m, c)
    if b.bracketed:  # consoles cannelées sous l'appui, au droit des montants
        at = [] if b.tl else [(b.ul - b.wl + 0.09, 0.1, 3)]
        at += [(b.ur + b.wr, 0.14, 5)] if b.tr else [(b.ur + b.wr - 0.09, 0.1, 3)]
        for x, w, n in at:
            first = len(G.m.P)
            O.fluted(G, x - w, x + w, b.zb - h - 0.24, b.zb - h, b.d0, b.d0 + D - e, m, shade(c, 1.03), n, 0.03, round_=b.fine)
            if b.fine:  # la moulure se retourne au-dessus de la console
                L.box(x - w - 0.012, x + w + 0.012, b.zb - h - 0.004, b.zb - h + 0.062, D - e, D - e + 0.045, m, c, skip="dZ")
            O.whole(G, first)


def keystone(G, b, d):
    m, c = b.smat, b.stint
    w, h = max(0.16, 0.17 * b.w), (b.top - b.zt)
    z0, z1, e = b.zt - 0.035, b.zt + h + (0.0 if b.crown else 0.03), d + 0.022
    p0 = np.array([(b.u - w * 0.4, z0), (b.u + w * 0.4, z0), (b.u + w * 0.56, z1), (b.u - w * 0.56, z1)])
    q = offset(p0, 0.012)
    U = lambda p, x: np.c_[p, np.full(4, x)]  # noqa: E731
    G.skin([U(p0, d - 0.03), U(p0, e - 0.012), U(q, e)], m, shade(c, 1.03), 0, closed=True)
    G.quads([U(q, e)], m, shade(c, 1.03))


def crown(G, b):
    L = G.at(0, 0, b.d0)
    w = b.w + b.wl + b.wr
    u = (b.ul - b.wl + b.ur + b.wr) / 2
    if b.cut_in:
        if not b.lintel:
            O.crown(L, b.crown, u, w, b.top, b.sd, b.smat, b.stint, "classique", b.s.get("crown_h"))
        return
    if not b.lintel:
        O.crown(L, b.crown, u, w, b.top, b.sd, b.smat, b.stint, "classique" if not b.wood else "bois", (b.s or {}).get("crown_h"))
        return
    # Vers 1900 : fronton sculpté dans le bloc du linteau, avec crossettes.
    m, c, zt, H = b.smat, b.stint, b.zt, b.top - b.zt
    x0, x1, y = b.ul - b.wl * 0.25, b.ur + b.wr * 0.25, zt + 0.12 * H
    if b.crown == "fronton_triangle":
        ln = [(x0, y), (x0 + 0.07, y + 0.05), (b.u, zt + 0.74 * H), (x1 - 0.07, y + 0.05), (x1, y)]
    elif b.crown == "accolade":  # arc en accolade et sa pointe, sous une corniche droite
        t = np.linspace(-1, 1, 13 if b.fine else 9)
        s = 0.3 * H * (1 - np.abs(t) ** 2.2) + 0.32 * H * np.clip(1 - np.abs(t) / 0.3, 0, 1) ** 1.8
        ln = list(zip(b.u + t * (b.ur - b.ul) / 2, zt + 0.06 * H + s))
        if G.lod == 0:
            O.crown(L, "corniche", u, w, b.top - 0.02, b.sd, m, c)
        else:
            G.box(u - w / 2 - 0.08, u + w / 2 + 0.08, b.top - 0.02, b.top + 0.1, b.d0, b.d0 + b.sd + 0.1, m, c)
    else:  # arc surbaissé, de l'arête du tableau jusque sous le dessus du bloc
        f = min(0.16 * b.w, 0.62 * H)
        y = max(zt + 0.012, b.top - 0.1 - f)
        R = (b.w * b.w / 4 + f * f) / (2 * f)
        a = math.asin(min(1.0, b.w / 2 / R))
        ln = [(b.u + R * math.sin(q), y + f - R + R * math.cos(q)) for q in np.linspace(-a, a, 11 if b.fine else 7)]
    if G.lod == 0:
        if not b.fine and b.crown == "fronton_triangle":
            ln = [ln[0], ln[2], ln[4]]
        O.rake(L, ln, [(0, b.sd), (0, b.sd + 0.045), (0.022, b.sd + 0.07), (0.055, b.sd + 0.07), (0.085, b.sd)], m, shade(c, 1.03))


# --------------------------------------------------------------------------- menuiseries

def joinery(sash):
    return "bois_peint" if sash.get("material", "bois") == "bois" else "metal_peint"


def casement(G, b, sash, df, bottom=None):
    """Châssis vitré : dormant et ouvrant suivent le contour, meneaux et petits bois sont des barres."""
    mat, c = joinery(sash), sash.get("color") or WHITE
    pvc = sash.get("material") in ("pvc", "metal")
    n = sash.get("leaves") or (1 if b.w < 0.75 else 2 if b.w < 1.9 else round(b.w / 0.8))
    k = min(1.0, b.w / (0.34 * (n + 1)))
    w1, w2 = (0.045 * k, 0.055 * k) if not pvc else (0.05 * k, 0.065 * k)
    if sash.get("material") == "metal":
        w1, w2 = 0.03 * k, 0.035 * k
    I = np.array(b.path)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    P1, P2 = offset(I, -w1), offset(I, -(w1 + w2))
    if bottom:
        P2[[0, -1], 1] = b.zb + bottom
    if G.lod:
        G.skin([up(P2, df), up(I, df)], mat, c, 0, closed=True)
    else:
        G.skin([up(P2, df - 0.034), up(P2, df - 0.004), up(P1, df - 0.004), up(P1, df + 0.012), up(I, df + 0.012)], mat, c, 0, closed=True)
    zb, zt = P2[0, 1], b.zt - w1 - w2
    x0, x1 = b.ul + w1, b.ur - w1
    tr = sash.get("transom") or 0.0
    zh = b.zt - tr if tr > 0.12 else None
    seg = [x0 + (x1 - x0) * i / n for i in range(n + 1)]
    for x in seg[1:-1]:
        G.box(x - w2, x + w2, zb, zt, df - 0.034, df - 0.002, mat, c, skip="dzZ" if G.lod == 0 else "duUzZ")
        if G.lod == 0:
            G.box(x - 0.017, x + 0.017, zb - w2 * 0.8, zt + w2 * 0.8, df - 0.002, df + 0.011, mat, c, skip="dzZ")
    if zh:
        G.box(x0, x1, zh - 0.045, zh + 0.045, df - 0.034, df + 0.018, mat, c, skip="duU" if G.lod == 0 else "duUzZ", bevel=0.008 if G.lod == 0 else 0)
    rows, cols = sash.get("rows", 1), sash.get("cols", 1)
    top = (zh - 0.045) if zh else zt
    at = sash.get("bars")  # petits bois à hauteurs données, en fraction ; vers 1900 une barre seule est aux deux tiers
    if not at:
        at = [0.66] if rows == 2 and cols == 1 and not zh and b.S["wall"][0] == "brique" and b.h > 1.5 else [i / rows for i in range(1, rows)]
    t = 0.011 if not pvc else 0.013
    front = df - 0.012 if G.lod == 0 else df - 0.002
    for q in at:
        z = zb + (top - zb) * q
        G.box(x0, x1, z - t, z + t, df - 0.034, front, mat, c, skip="duU" if G.lod == 0 else "duUzZ")
    for i in range(n):
        for j in range(1, cols):
            a, e = seg[i] + w2, seg[i + 1] - w2
            x = a + (e - a) * j / cols
            G.box(x - t, x + t, zb, zt, df - 0.034, front - 0.0015, mat, c, skip="dzZ" if G.lod == 0 else "duUzZ")
    if b.fine and n > 1 and b.h > 0.9:  # poignée de crémone
        x, z = seg[n // 2], zb + min(1.0, 0.5 * (top - zb))
        G.box(x - 0.012, x + 0.012, z - 0.05, z + 0.05, df + 0.011, df + 0.03, "metal", "#a8a598" if pvc else "#8c7a4e", bevel=0.005)
    glass(G, b, seg, zb, zt, df - 0.026, zh)
    return zb


def ajar(G, b, sash, df, wide):
    """Fenêtre ouverte vers l'intérieur : dormant, et vantaux tournés de `wide` (0 à 1, un quart de tour). -> bas du vitrage"""
    mat, c, near = joinery(sash), sash.get("color") or WHITE, G.lod == 0
    n, w1, e = sash.get("leaves") or (1 if b.w < 0.75 else 2), 0.045, 0.05
    I = np.array(b.path)
    P1 = offset(I, -w1)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    G.skin([up(P1, df - 0.034), up(P1, df), up(I, df)], mat, c, 0, closed=True)
    z0, z1, w = b.zb + w1, b.zt - w1 - (b.rise if b.rise < 0.25 * b.h else 0), (b.w - 2 * w1) / n
    at, a = sash.get("bars") or [i / sash.get("rows", 1) for i in range(1, sash.get("rows", 1))], math.radians(max(8, 100 * float(wide)))
    for i in range(min(n, 2)):
        L = G.at(b.ul + w1, 0, df - 0.02, -a) if i == 0 else G.at(b.ur - w1, 0, df - 0.02, math.pi + a)
        t = 0.004 if near else 0
        for u0, u1, y0, y1 in ((0, e, z0, z1), (w - e, w, z0, z1), (e, w - e, z0, z0 + e), (e, w - e, z1 - e, z1), *((e, w - e, z0 + q * (z1 - z0) - 0.011, z0 + q * (z1 - z0) + 0.011) for q in at)):
            L.box(u0, u1, y0, y1, -0.018, 0.018, mat, c, skip="", bevel=t)
        q = [(e, z0 + e, 0), (w - e, z0 + e, 0), (w - e, z1 - e, 0), (e, z1 - e, 0)]
        L.quads([q, [(u, y, -0.006) for u, y, _ in q[::-1]]], "verre", "#d5dedb")
    return z0


def glass(G, b, seg, z0, z1, d, zh=None, tint="#d5dedb"):
    """Vitres : une par vantail, orientation à peine différente pour des reflets vivants."""
    parts = [(z0, zh), (zh, z1)] if zh else [(z0, z1)]
    q, n = [], []
    tint = shade(tint, 0.74 + 0.3 * h01(G.seed, "verre", b.u, b.zb))  # ni la même vitre, ni le même jour, d'une baie à l'autre
    for i, (x0, x1) in enumerate(zip(seg, seg[1:])):
        for j, (a, e) in enumerate(parts):
            q.append([(x0, a, d), (x1, a, d), (x1, e, d), (x0, e, d)])
            t = [(h01(G.seed, "vitre", b.u, b.zb, i, j, k) - 0.5) * 0.055 for k in (0, 1)]
            n.append([(t[0], t[1], 1.0)] * 4)
    G.quads(q, "verre", tint, n=np.array(n) / np.linalg.norm(n, axis=2, keepdims=True))


@indoors
def room(G, b, d, depth=0.55, tint=None, z0=None, z1=None, wide=0.14):
    """Boîte sombre derrière une vitre : fond, joues, plafond, sol, vus de la rue."""
    a = b.ul - (wide if b.ul > b.S["u0"] + 0.4 else 0)
    e = b.ur + (wide if b.ur < b.S["u1"] - 0.4 else 0)
    z0, z1 = b.zb if z0 is None else z0, b.zt if z1 is None else z1
    c = tint or pick(ROOM, G.seed, "piece", b.u, b.zb)
    f = d - depth
    G.quads([[(a, z0, f), (e, z0, f), (e, z1, f), (a, z1, f)]], "enduit_lisse", c)
    G.quads([[(a, z0, d), (a, z0, f), (a, z1, f), (a, z1, d)], [(e, z0, f), (e, z0, d), (e, z1, d), (e, z1, f)],
             [(a, z1, f), (e, z1, f), (e, z1, d), (a, z1, d)]], "enduit_lisse", shade(c, 0.85))
    G.quads([[(a, z0, d), (e, z0, d), (e, z0, f), (a, z0, f)]], "bois_peint", shade(c, 0.6))


def cloth(G, b, x0, x1, z0, z1, d, col, pitch=0.13, amp=0.018):
    """Étoffe pendue à plis, entre x0 et x1."""
    n = max(3, round((x1 - x0) / pitch * (2 if b.fine else 1.2)))
    x = np.linspace(x0, x1, n + 1)
    y = d + amp * np.where(np.arange(n + 1) % 2, 1, -1) * (0.7 + 0.6 * np.array([h01(G.seed, "pli", b.u, b.zb, i) for i in range(n + 1)]))
    G.skin([np.c_[x, np.full(n + 1, z0), y], np.c_[x, np.full(n + 1, z1), y]], "tissu", col, 80)


@indoors
def curtains(G, b, d, z0):
    """Ce qui pend derrière la vitre : voilage, demi-voilage, pans, store enrouleur ou vénitien, ou rien. Renvoie la part cachée."""
    k = h01(G.seed, "rideau", b.u, b.zb)
    low = b.zb < b.S["z0"] + 2.6
    c = pick(("#efebe0", "#e9e2d2", "#f1efe9", "#e4dccb", "#d9d4cd"), G.seed, "voile", b.u, b.zb)
    strong = pick(("#a98f78", "#8f9a8f", "#b7a79a", "#7c8794", "#c9b28a", "#9b5f4f", "#5f6b62", "#d9cdb4"), G.seed, "drap", b.u, b.zb)
    x0, x1, z1, part = b.ul + 0.03, b.ur - 0.03, b.zt, 0.0
    if k < (0.4 if low else 0.22):  # voilage plein ou brise-bise
        part = 0.55 if low or k < 0.1 else 1.0
        cloth(G, b, x0, x1, z0, b.zb + part * b.h, d, c)
        if part < 1 and b.fine:
            G.tube([(x0, b.zb + part * b.h + 0.004, d), (x1, b.zb + part * b.h + 0.004, d)], 0.007, "metal", "#a8935c", sides=4, caps=False)
    elif k < 0.56:  # pans tirés de chaque côté, parfois un seul, parfois sur un voilage
        s = 0.17 + 0.17 * h01(G.seed, "pan", b.u, b.zb)
        col, one = c if k < 0.4 else strong, h01(G.seed, "seul", b.u, b.zb)
        if one > 0.12:
            cloth(G, b, x0, x0 + s * b.w, z0, z1, d, col, 0.1, 0.022)
        if one < 0.88:
            cloth(G, b, x1 - s * b.w, x1, z0, z1, d, col, 0.1, 0.022)
        if k > 0.48:
            cloth(G, b, x0, x1, z0, z1, d - 0.05, c)
            part = 1.0
    elif k < 0.7:  # store enrouleur, arrêté où l'on veut
        part = 0.22 + 0.6 * h01(G.seed, "store", b.u, b.zb) ** 1.4
        z = z1 - part * b.h
        G.quads([[(x0, z, d), (x1, z, d), (x1, z1, d), (x0, z1, d)]], "tissu", c if k < 0.64 else strong)
        G.box(x0, x1, z - 0.022, z, d - 0.008, d + 0.008, "tissu", shade(c, 0.85), skip="duU")
    elif k < 0.78:  # vénitien
        part = 0.35 + 0.65 * h01(G.seed, "venitien", b.u, b.zb)
        col = pick(("#e3e1db", "#cfcac0", "#b9a58a"), G.seed, "lames", b.u, b.zb)
        n = max(3, round(part * b.h / 0.055)) if b.fine else 0
        z = z1 - 0.055 * np.arange(n)
        G.quads(np.stack([np.stack([np.full(n, x), z - dz, np.full(n, d + dd)], -1) for x, dz, dd in ((x0, 0.034, 0.018), (x1, 0.034, 0.018), (x1, 0, -0.016), (x0, 0, -0.016))], 1), "metal_peint", col)
        if not n:
            G.quads([[(x0, z1 - part * b.h, d), (x1, z1 - part * b.h, d), (x1, z1, d), (x0, z1, d)]], "tissu", shade(col, 0.88))
    return part


@indoors
def furnish(G, b, d, z0, depth):
    """Un objet derrière une fenêtre dégagée : plante sur l'appui, suspension, cadre ou meuble."""
    k = h01(G.seed, "meuble", b.u, b.zb)
    x = b.u + (h01(G.seed, "meuble x", b.u, b.zb) - 0.5) * 0.45 * b.w
    f = d - depth
    if k < 0.2:
        O.pot(G, x, z0 + 0.005, d - 0.2, 0.09)
    elif k < 0.42 and b.h > 1.1:
        z = b.zt - 0.24 * b.h
        G.tube([(x, z + 0.14, d - 0.32), (x, b.zt, d - 0.32)], 0.004, "metal_peint", "#4a4640", sides=3, caps=False)
        G.lathe(x, z, d - 0.32, [(0.13, 0), (0.12, 0.05), (0.03, 0.15)], "tissu", pick(("#f4ead2", "#efe9df", "#d8a878"), G.seed, "abat-jour", b.u), sides=8)
    elif k < 0.62:
        w, h, z = 0.16 + 0.12 * h01(G.seed, "cadre", b.u), 0.2 + 0.1 * h01(G.seed, "cadre h", b.u), b.zb + 0.6 * b.h
        G.box(x - w, x + w, z - h, z + h, f, f + 0.03, "bois_peint", pick(("#3b342c", "#c8b48a", "#e6e1d6"), G.seed, "baguette", b.u))
        G.quads([[(x - w + 0.03, z - h + 0.03, f + 0.036), (x + w - 0.03, z - h + 0.03, f + 0.036), (x + w - 0.03, z + h - 0.03, f + 0.036), (x - w + 0.03, z + h - 0.03, f + 0.036)]], "tissu", pick(GOODS, G.seed, "toile", b.u))
    elif k < 0.76:
        w = 0.24 * b.w
        G.box(x - w, x + w, b.zb, b.zb + (0.45 + 0.35 * k) * b.h, f, f + 0.24, "bois_peint", pick(("#6b4d36", "#cfc6b4", "#8d6f50"), G.seed, "armoire", b.u))


def window(G, b):
    df = b.df
    sash = b.o.get("sash") or {}
    if b.o.get("meneau"):
        sash = {"leaves": b.o["meneau"].get("n", 1) + 1, **sash}
    reveal(G, b, df + (0.012 if G.lod == 0 else 0))
    if G.lod >= 2:
        return
    if b.o.get("remplage") is not None:
        tracery(G, b, b.o["remplage"])
        return
    tall = b.t == "porte_fenetre"
    bottom = max(0.12, 0.2 * b.h) if tall and joinery(sash) == "bois_peint" and sash.get("material") else 0.12 if tall else None
    zb = ajar(G, b, sash, df, sash["ouvert"]) if sash.get("ouvert") else casement(G, b, sash, df, bottom)
    if b.o.get("meneau"):
        mullions(G, b, df, b.o["meneau"])
    if G.lod:
        room(G, b, df - 0.03, 0.3, wide=0)
    else:
        room(G, b, df - 0.04, 0.9 if sash.get("ouvert") else 0.55)
        if sash.get("ouvert"):
            if sash.get("rideau"):  # un pan de voilage, tiré d'un côté et gonflé par l'air
                cloth(G, b, b.ul + 0.05, b.ul + 0.05 + 0.36 * b.w, zb + 0.02, b.zt - 0.06, df - 0.012, "#ece7da", 0.09, 0.022)
        elif sash.get("rideau") is True:
            cloth(G, b, b.ul + 0.03, b.ur - 0.03, zb, b.zt, df - 0.09, "#ebe6da")
        elif sash.get("rideau") is not False and curtains(G, b, df - 0.09, zb) < 0.5 and b.fine:
            furnish(G, b, df - 0.04, zb, 0.55)
    if b.o.get("shutters"):
        shutters(G, b, b.o["shutters"])
    if b.o.get("guard"):
        guard(G, b)


def mullions(G, b, df, M):
    """Meneaux ou trumeaux de pierre entre les lumières d'une baie, au besoin à chapiteau."""
    n, w, d = M.get("n", 1), M.get("w", 0.16), b.d0 + max(b.sd - 0.01, 0.0)
    mat = O.matter(M["material"]) if M.get("material") else b.smat if b.s else "gres_taille"
    c = M.get("color") or (b.stint if b.s else STONE.get(mat, "#b39482"))
    head, near = b.path[1:-1], G.lod == 0
    for i in range(1, n + 1):
        u = b.ul + b.w * i / (n + 1)
        zt = min(float(np.interp(x, head[:, 0], head[:, 1])) for x in (u - w / 2, u, u + w / 2))
        k = min(0.32, 0.16 * b.h) if M.get("chapiteau") else 0.0
        a = 0.04 if k else 0.0  # le fût est plus mince que son chapiteau
        G.box(u - w / 2 + a, u + w / 2 - a, b.zb, zt - k, df + 0.005, d - a, mat, c, skip="dzZ" if not k else "dz", bevel=min(0.03, 0.2 * w) if near else 0)
        first = len(G.m.P)
        if k and near:
            P = [(u - w / 2 + a, df + 0.02), (u - w / 2 + a, d - a), (u + w / 2 - a, d - a), (u + w / 2 - a, df + 0.02)]
            z = zt - k
            O.wrap(G, P, z, [(0, -0.01), (0.012, 0.0), (0.012, 0.025), (0.0, 0.035), *O.arc(0.002, 0.045, 0.7 * a, 0.62 * k, 4, True), (0.7 * a, 0.64 * k), (a, 0.68 * k), (a, k)], mat, c, caps=(False, False), crease=35)
            O.wrap(G, P, b.zb, [(0.7 * a, 0.0), (0.7 * a, 0.09), (0.012, 0.11), (0.016, 0.135), (0.0, 0.15)], mat, c, caps=(False, False), crease=35)
        elif k:
            G.box(u - w / 2, u + w / 2, zt - k, zt, df + 0.005, d, mat, c, skip="dZ")
        O.whole(G, first)


def tracery(G, b, R):
    """Fenêtre d'église : vitrail en losanges, lancettes et rosace découpées dans la pierre."""
    R = R if isinstance(R, dict) else {}
    df, n = b.df, R.get("lancettes", 1 if b.w < 0.9 else 2)
    m, c = (b.smat if b.s and not b.wood else "gres_taille"), R.get("color") or (b.stint if b.s and not b.wood else STONE["gres_taille"])
    hole = ancien.poly(b.path)
    ring = lambda q: np.asarray(shapely.geometry.polygon.orient(q).exterior.coords)[:-1]  # noqa: E731
    up = lambda p, y: np.c_[p, np.full(len(p), y)]  # noqa: E731
    G.poly(b.path[::-1], "verre", shade("#b9c0ae", 0.8 + 0.25 * h01(G.seed, "vitrail", b.u)), d=df)
    room(G, b, df - 0.03, 0.4, tint="#5a5348", wide=0)
    t = R.get("epaisseur", 0.055 if G.lod == 0 else 0.07)
    inner = hole.buffer(-t * 0.6, join_style="mitre")
    if n > 1:
        zs, w = b.zt - b.rise, (b.w - t * (n + 0.2)) / n
        lights = []
        for i in range(n):
            x = b.ul + 0.6 * t + (w + t) * i + w / 2
            r = 0.95 * w
            z = zs - (0.45 * r if n > 2 or b.rise < b.w * 0.8 else 0.1 * r)
            lights.append(ancien.poly(np.concatenate([[(x - w / 2, b.zb + 0.6 * t)], head_line("ogive", w, r, 0.012) + (x, z), [(x + w / 2, b.zb + 0.6 * t)]])))
        if R.get("rose", b.rise > 0.5 * b.w):
            q = 0.21 * b.w
            y = b.zt - max(0.52 * b.rise, q * 1.75)
            lobes = [shapely.Point(b.u + 0.45 * q * math.cos(a), y + 0.45 * q * math.sin(a)).buffer(0.56 * q, 5) for a in np.arange(4) * math.pi / 2 + math.pi / 4]
            lights.append(shapely.unary_union(lobes))
        if R.get("plein"):  # percements dans une dalle, sinon nervures ajourées
            inner = shapely.unary_union([g.intersection(inner) for g in lights])
        else:
            inner = inner.difference(shapely.unary_union([g.boundary.buffer(t / 2, join_style="mitre") for g in lights]))
            inner = shapely.MultiPolygon([q for q in ancien.polys(inner) if q.area > 0.0025])
    stone = hole.difference(inner)
    for q in ancien.polys(stone):
        q = shapely.geometry.polygon.orient(q)
        v, k = ancien.triangulate([np.asarray(r.coords)[:-1] for r in (q.exterior, *q.interiors)])
        k = v[k]
        a = (k[:, 1, 0] - k[:, 0, 0]) * (k[:, 2, 1] - k[:, 0, 1]) - (k[:, 1, 1] - k[:, 0, 1]) * (k[:, 2, 0] - k[:, 0, 0])
        k[a < 0] = k[a < 0][:, ::-1]
        O.plane(G, k[np.abs(a) > 1e-8], df + 0.07, m, c)
    for q in ancien.polys(inner):
        r = ring(q)[::-1]
        G.skin([up(r, df), up(r, df + 0.07)] if G.lod else [up(r, df), up(r, df + 0.05), up(offset(r, 0.018), df + 0.0705)], m, c, 30, closed=True)
    if G.lod == 0:  # plombs en losange et barlotières
        p, h = (0.17 if b.w > 0.6 else 0.13), b.h + b.w
        L = [((b.ul + s, b.zb), (b.ul + s + k * 0.6 * h, b.zb + h)) for k in (-1, 1) for s in np.arange(-0.6 * h, b.w + 0.6 * h, p)]
        L = shapely.MultiLineString(L).intersection(hole)
        for l in getattr(L, "geoms", [L]):
            if l.length > 0.05:
                P = np.array(l.coords)
                e = (P[-1] - P[0]) / l.length * 0.004
                e = np.array([-e[1], e[0]])
                G.quads([up(np.array([P[0] - e, P[-1] - e, P[-1] + e, P[0] + e]), df + 0.0055)], "metal", "#5c5b57")
        for z in np.arange(b.zb + 0.45, b.zt - 0.2, 0.45):
            for l in getattr(g := shapely.LineString([(b.ul, z), (b.ur, z)]).intersection(hole), "geoms", [g]):
                if l.length > 0.05:
                    G.box(l.bounds[0], l.bounds[2], z - 0.009, z + 0.009, df + 0.006, df + 0.022, "fer_forge", O.IRON, skip="duU")
    if b.o.get("guard"):
        guard(G, b)


def oculus(G, b):
    reveal(G, b, b.df)
    casement(G, b, {"leaves": 1, "rows": 2, "cols": 2, **(b.o.get("sash") or {})}, b.df)
    room(G, b, b.df - 0.04, 0.4)


# --------------------------------------------------------------------------- volets

def leaf(G, w, h, kind, c, boards, out=1, o_near=True, part=None, back=False, mid=0.45, echarpe=False, jour=None):
    """Vantail de volet, face vers +d, épaisseur 0 à 34 mm. out=-1 : lames vues par-dessous (volet rabattu).
    part : (bas, haut) de la zone à lames, en fraction de la hauteur ; le reste est en panneaux pleins.
    back : le dos se voit aussi, avec ses lames. mid : hauteur de la traverse, en fraction. echarpe : traverses et écharpe en Z ;
    jour : petit trou découpé en haut du vantail."""
    m, T = "bois_peint", 0.034
    if (echarpe or jour) and kind == "battants_pleins" and not G.lod:
        braced(G, w, h, T, c, echarpe, jour, o_near)
        return
    louvre = kind == "battants_persiennes" and not G.lod
    if not (louvre and back):
        G.quads([[(w, 0, 0), (0, 0, 0), (0, h, 0), (w, h, 0)]], m, shade(c, 0.8))
    if G.lod:
        G.box(0, w, 0, h, 0, T, m, c)
        return
    if kind == "boutique":  # panneau plein sur cadre, barre de fer en travers
        G.box(0, w, 0, h, 0, T * 0.6, m, c)
        s = min(0.09, w * 0.16)
        for a, e in ((0.03, 0.3), (0.34, 0.97)):
            p = rect(s, w - s, a * h + 0.03, e * h - 0.02)[::-1]
            up = lambda q, d: np.c_[q, np.full(4, d)]  # noqa: E731
            G.skin([up(O.offset(p, -0.012), T * 0.6 + 0.0055), up(p, T), up(rect(0.004, w - 0.004, (a - (0.03 if a < 0.1 else 0.02)) * h + 0.004, (e + (0.02 if e < 0.5 else 0.03)) * h - 0.004)[::-1], T)], m, c, 0, closed=True)
            G.quads([up(O.offset(p, -0.012), T * 0.6 + 0.0055)[::-1]], m, shade(c, 0.97))
        for z in (0.32 * h, 0.7 * h):
            G.box(0.01, w - 0.01, z - 0.02, z + 0.02, T, T + 0.009, "fer_forge", O.IRON, bevel=0.003 if o_near else 0)
        return
    if louvre:
        s, r = min(0.065, w * 0.16), 0.075
        lo, hi = part or (mid, mid)
        lo, hi = lo * h, hi * h
        full = [(r, lo - 0.035), (hi + 0.035, h - r)]  # au-dessus et au-dessous de la traverse, ou des lames
        zones = [(lo + 0.035, hi - 0.035)] if part else full
        up = lambda p, d: np.c_[p, np.full(4, d)]  # noqa: E731
        f = 0.014 if back else 0.007  # fond d'ombre derrière les lames
        G.skin([up(rect(s, w - s, r, h - r)[::-1], f - 0.001), up(rect(s, w - s, r, h - r)[::-1], T), up(rect(0, w, 0, h)[::-1], T), up(rect(0, w, 0, h)[::-1], 0)], m, c, 0, closed=True)
        for z in {lo, hi}:
            G.box(s, w - s, z - 0.035, z + 0.035, f - 0.001, T - 0.002, m, c, skip="duU")
        if part:
            for a, e in full:
                G.quads([[(s, a, 0.008), (w - s, a, 0.008), (w - s, e, 0.008), (s, e, 0.008)]], m, c)
                panel(G, s + 0.012, w - s - 0.012, a + 0.012, e - 0.012, 0.008, m, c, k=0.6, fine=o_near)

        def slats(a, e, d0, d1, side):
            """Lames de la zone a-e, du bas (d0) au haut (d1) ; entre deux, le fond d'ombre se voit sur 38 % du pas."""
            n = max(2, round((e - a) / ((0.055 if o_near else 0.08) / max(G.q, 0.75))))
            z = np.linspace(a, e, n + 1)
            q = np.empty((n, 4, 3))
            q[:, [0, 3], 0], q[:, [1, 2], 0] = s, w - s
            q[:, [0, 1], 1], q[:, [2, 3], 1] = z[:-1, None], (z[:-1] + 0.62 * (z[1] - z[0]))[:, None]
            q[:, [0, 1], 2], q[:, [2, 3], 2] = d0, d1
            G.quads(q[:, ::side], m, shade(c, 0.97))
        for a, e in zones:
            slats(a, e, *((T - 0.017, T - 0.007) if out < 0 else (T - 0.004, T - 0.013)), 1)
            G.quads([[(s, a, f), (w - s, a, f), (w - s, e, f), (s, e, f)]], m, shade(c, 0.42))
        if back:  # le dos : cadre ajouré, lames inclinées dans l'autre sens, son propre fond
            G.poly([(w, 0, 0), (0, 0, 0), (0, h, 0), (w, h, 0)], m, shade(c, 0.9), holes=[[(s, a, 0), (w - s, a, 0), (w - s, e, 0), (s, e, 0)] for a, e in zones])
            for a, e in zones:
                p = rect(s, w - s, a, e)
                G.skin([up(p, 0.0), up(p, 0.0195)], m, shade(c, 0.8), 0, closed=True)
                slats(a, e, *((0.013, 0.004) if out < 0 else (0.004, 0.013)), -1)
                G.quads([[(w - s, a, 0.0195), (s, a, 0.0195), (s, e, 0.0195), (w - s, e, 0.0195)]], m, shade(c, 0.42))
        return
    if boards:  # planches et traverses
        boarding(G, 0, w, 0, h, 0, T * 0.7, m, c, 0.15)
        for z in (0.13 * h, 0.8 * h):
            G.box(0.02, w - 0.02, z, z + 0.09, T * 0.7, T * 0.7 + 0.022, m, c, bevel=0.008 if o_near else 0)
        return
    G.box(0, w, 0, h, 0, T * 0.7, m, c)
    s = min(0.075, w * 0.17)
    for a, e in ((0.05 * h, 0.44 * h), (0.5 * h, 0.95 * h)):
        panel(G, s, w - s, a, e, T * 0.7, m, c, k=0.6, fine=o_near)


JOUR = dict(losange=[(0, -1), (0.62, 0), (0, 1), (-0.62, 0)], rond=[(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]],
            coeur=[(0, -1), (0.45, -0.45), (0.88, 0.05), (0.92, 0.5), (0.6, 0.78), (0.22, 0.7), (0, 0.42), (-0.22, 0.7), (-0.6, 0.78), (-0.92, 0.5), (-0.88, 0.05), (-0.45, -0.45)])


def braced(G, w, h, T, c, echarpe, jour, near):
    """Volet de planches : deux traverses, au besoin une écharpe entre elles, au besoin un jour qui traverse le bois."""
    m, d, r = "bois_peint", 0.7 * T, min(0.065, 0.16 * w)
    z = 0.9 * h if echarpe else 0.72 * h  # le jour, au-dessus de la traverse haute
    up = lambda q, e: np.c_[q, np.full(len(q), e)]  # noqa: E731
    back = [(w, 0, 0), (0, 0, 0), (0, h, 0), (w, h, 0)]
    if jour:
        p = np.array(JOUR[jour]) * r + (w / 2, z)
        a, e, y0, y1 = w / 2 - r - 0.004, w / 2 + r + 0.004, z - r - 0.004, z + r + 0.004
        G.poly(back, m, shade(c, 0.8), holes=[up(p, 0)])
        G.poly(up(rect(a, e, y0, y1), d), m, c, holes=[up(p, d)])
        G.skin([up(p, d), up(p, 0)], m, shade(c, 0.85), 30, closed=True)
        for b in ((0, a, 0, h), (e, w, 0, h), (a, e, 0, y0), (a, e, y1, h)):
            boarding(G, *b, 0, d, m, c, 0.13)
    else:
        G.quads([back], m, shade(c, 0.8))
        boarding(G, 0, w, 0, h, 0, d, m, c, 0.13)
    lo, hi, k = 0.1 * h, 0.76 * h, 0.09
    for y in (lo, hi):
        G.box(0.02, w - 0.02, y, y + k, d, d + 0.022, m, c, bevel=0.007 if near else 0)
    if echarpe:
        t = 0.09 * math.hypot(w - 0.08, hi - lo - k) / (hi - lo - k)
        q = [(0.04, lo + k), (0.04 + t, lo + k), (w - 0.04, hi), (w - 0.04 - t, hi)]
        G.poly(up(q, d + 0.018), m, shade(c, 0.98))
        for i in (1, 3):
            G.quads([[(*q[i], d), (*q[(i + 1) % 4], d), (*q[(i + 1) % 4], d + 0.018), (*q[i], d + 0.018)]], m, shade(c, 0.92))


def boarding(G, u0, u1, z0, z1, d0, d1, mat, c, pitch=0.13, v=0.006):
    """Planches verticales jointives à joints en V, d'un seul tenant."""
    n = max(2, round((u1 - u0) / pitch))
    x = np.linspace(u0, u1, n + 1)
    p = [(u0, d0)] + [q for a, b in zip(x, x[1:]) for q in ((a, d1 - v), (a + v, d1), (b - v, d1), (b, d1 - v))] + [(u1, d0)]
    p = np.array([q for i, q in enumerate(p) if i == 0 or q != p[i - 1]])
    G.skin([np.c_[p[:, 0], np.full(len(p), z), p[:, 1]] for z in (z0, z1)], mat, c, 0)
    G.quads([[(u0, z1, d1 - v), (u1, z1, d1 - v), (u1, z1, d0), (u0, z1, d0)], [(u0, z0, d0), (u1, z0, d0), (u1, z0, d1 - v), (u0, z0, d1 - v)]], mat, c)


def panel(G, u0, u1, z0, z1, d, mat, c, k=1.0, fine=True):
    """Panneau mouluré en relief sur un plan : cadre saillant puis champ bombé."""
    P = rect(u0, u1, z0, z1)[::-1]
    if u1 - u0 < 0.08 or z1 - z0 < 0.08:
        return
    s = min(1.0, (u1 - u0) / 0.3, (z1 - z0) / 0.3) * k
    r = [(0, 0.0), (0.01, 0.016), (0.028, 0.016), (0.044, 0.006), (0.07, 0.006), (0.105, 0.013)] if fine else [(0, 0.0), (0.012, 0.016), (0.04, 0.006)]
    g = [np.c_[offset(P, -a * s), np.full(4, d + e)] for a, e in r]
    G.skin(g[::-1], mat, c, 0, closed=True)
    G.quads([g[-1][::-1]], mat, c)


def shutters(G, b, s):
    kind, c = s["kind"], s.get("color") or "#6d7f76"
    o = s.get("open", 0.35 if kind == "store" else 0.0 if kind == "boutique" else 1.0)
    own = s.get("angles")  # degrés, un par vantail : 0 fermé, 180 rabattu au mur, None vantail disparu
    if kind == "roulant":
        roller(G, b, c, o)
        return
    if kind == "store":
        awning(G, b, c, 1 - o)
        return
    n = len(own) if own else 1 if b.w < 0.62 else 2
    here = [g for i, g in enumerate(b.gap[:n]) if not own or own[i] is not None] or [9.0]  # un vantail disparu ne gêne pas l'autre
    brise = bool(s.get("brises"))  # vantail en deux feuilles articulées, pli vers la rue
    w = b.w / n - 0.004
    full = slim = w  # vantail fermé ou en biais ; vantail rabattu, que le trumeau peut rétrécir
    h = b.h - 0.02 - 0.35 * b.rise
    d = b.d0 + max(b.sd, b.S["relief"]) + 0.012
    # Volets brisés repliés dans le tableau : trumeau trop étroit, ici ou dans la même rangée, ou linteau sculpté.
    tight = min(here) < w * 0.7 or getattr(b, "folded", False) or b.lintel
    room = [q for i, q in enumerate(b.room[:n]) if not own or own[i] is not None] or [9.0]  # mur libre, sans sortir de la façade
    if own:  # relevé sur photo : on suit la fiche, sauf si le trumeau n'offre vraiment aucune place
        tight = min(min(here), min(room)) < w * 0.35
    if s.get("replies"):  # rangés dans l'embrasure, comme relevé
        tight, brise, own, o = True, False, None, 1.0
    elif brise:
        tight = min(here) < w * 0.25
    elif (max((a or 0) for a in own) > 150 if own else o > 0.9) and not tight:
        # À côté de l'encadrement si le mur le permet, vantail aminci de 12 % au plus ; sinon il recouvre un peu la pierre.
        beside = min(q - x for i, (q, x) in enumerate(zip(b.room[:n], (b.wl, b.wr))) if not own or own[i] is not None) - 0.02
        slim = min(full, max(beside, min(0.88 * full, min(room) - 0.01)))
    for i in range(n):
        if own and own[i] is None:
            continue
        left = i == 0
        k = -1 if left else 1
        hinge = b.ul if left else b.ur
        eps = math.radians(1 + 4 * h01(G.seed, "volet", b.u, b.zb, i))
        phi = math.pi * o - eps if o > 0.9 else math.pi * o
        if own:
            phi = min(math.radians(own[i]), math.pi - eps)
        w = slim if phi > math.pi / 2 else full
        if tight and phi > math.pi * 0.52:
            fold(G, b, hinge, k, w, h, kind, c, s.get("lames"))
            continue
        dd = d if phi > 0.3 else b.d0 + b.sd - 0.045
        if b.s and phi > math.pi / 2 and not (left and b.tl or not left and b.tr):  # ouvert, il pivote au bord de l'encadrement et le laisse voir
            free = b.room[0 if left else 1] - w - 0.008
            hinge += k * min(max(free, 0.0), (b.wl if left else b.wr) + 0.008) * min((phi - math.pi / 2) / 0.6, 1.0)
        if brise:
            bifold(G, b, hinge, left, w / 2, h, phi, dd, kind, c, s)
            continue
        tip = (hinge + (w * math.cos(phi) if left else -w * math.cos(phi)), dd + w * math.sin(phi))
        boards = b.S["timber"] or b.S["old"]
        if phi > math.pi / 2:  # rabattu : face intérieure visible
            L = G.at(tip[0], b.zb + 0.01, tip[1], -(math.pi - phi)) if left else G.at(hinge, b.zb + 0.01, dd, math.pi - phi)
            leaf(L, w, h, kind, c, boards, -1, b.fine, s.get("lames"), phi < 2.7, s.get("traverse", 0.45), s.get("echarpe"), s.get("jour"))
        else:
            L = G.at(hinge, b.zb + 0.01, dd, phi) if left else G.at(tip[0], b.zb + 0.01, tip[1], -phi)
            leaf(L, w, h, kind, c, boards, 1, b.fine, s.get("lames"), phi > 0.3, s.get("traverse", 0.45), s.get("echarpe"), s.get("jour"))


def bifold(G, b, hinge, left, w, h, phi, d, kind, c, s):
    """Volet brisé : deux feuilles de largeur w. Jusqu'à 90 degrés la seconde revient vers le mur ; au-delà, le paquet plié tourne."""
    boards, k, z = b.S["timber"] or b.S["old"], 1 if left else -1, b.zb + 0.01
    own = (b.fine, s.get("lames"))
    mid = s.get("traverse", 0.45)
    tip = (hinge + k * w * math.cos(phi), d + w * math.sin(phi))
    if phi <= math.pi / 2:
        phi = min(phi, math.radians(88))
        end = tip[0] + k * w * math.cos(phi)
        A, B = (G.at(hinge, z, d, phi), G.at(tip[0], z, tip[1], -phi)) if left else (G.at(tip[0], z, tip[1], -phi), G.at(end, z, d, phi))
        for L in (A, B):
            leaf(L, w - 0.002, h, kind, c, boards, 1, *own, phi > 0.3, mid)
        return
    a = math.pi - phi  # plié : la feuille du dessus montre sa face extérieure
    L = G.at(tip[0], z, tip[1], -a) if left else G.at(hinge, z, d, a)
    if G.lod == 0:
        L.box(0, w, 0, h, 0, 0.034, "bois_peint", shade(c, 0.9))
    leaf(L.at(0, 0, 0.04), w, h, kind, c, boards, 1, *own, False, mid)


def fold(G, b, hinge, k, w, h, kind, c, part=None):
    """Volet brisé replié dans le tableau, quand le mur voisin manque de place."""
    p = min(b.depth + b.sd - 0.035, w / 2)
    if p < 0.05:
        return
    t = 0.05
    d1 = b.d0 + b.sd - 0.012
    a, e = (hinge + 0.004, hinge + t) if k < 0 else (hinge - t, hinge - 0.004)
    G.box(a, e, b.zb + 0.01, b.zb + h, d1 - p, d1, "bois_peint", c, skip="d", bevel=0.006 if G.lod == 0 else 0)
    if G.lod == 0 and kind == "battants_persiennes":
        x, y = (e + 0.002, 1) if k < 0 else (a - 0.002, -1)
        z = np.arange(b.zb + 0.1, b.zb + h - 0.1, 0.09)
        if part:  # lames au milieu, un panneau plein au-dessus et au-dessous
            z = np.arange(b.zb + part[0] * h, b.zb + part[1] * h, 0.05 if b.fine else 0.065)
            for v0, v1 in ((0.05, part[0] * h - 0.05), (part[1] * h + 0.05, h - 0.07)):
                if v1 - v0 > 0.12:
                    P = np.array([(d1 - p + 0.035, b.zb + v0), (d1 - 0.035, b.zb + v0), (d1 - 0.035, b.zb + v1), (d1 - p + 0.035, b.zb + v1)])
                    I = np.array([(d1 - p + 0.05, b.zb + v0 + 0.015), (d1 - 0.05, b.zb + v0 + 0.015), (d1 - 0.05, b.zb + v1 - 0.015), (d1 - p + 0.05, b.zb + v1 - 0.015)])
                    at = lambda g, t: [(x - y * 0.002 + y * t, v, q) for q, v in g]  # noqa: E731
                    G.quads([list(q)[::y] for q in ([*at(P[[i, (i + 1) % 4]], 0), *at(I[[(i + 1) % 4, i]], 0.007)][::-1] for i in range(4))] + [at(I, 0.007)[::-y]], "bois_peint", shade(c, 0.94))
        t = 0.018 if part else 0.03
        q = np.array([[(x, v, d1 - p + 0.03), (x, v, d1 - 0.03), (x, v + t, d1 - 0.03), (x, v + t, d1 - p + 0.03)][::-y] for v in z])
        G.quads(q, "bois_peint", shade(c, 0.55))


def roller(G, b, c, o):
    """Volet roulant : lames bombées, coulisses, lame finale ; toujours un peu visible sous le linteau."""
    d = b.df + 0.05
    drop = max(0.05 + 0.03 * h01(G.seed, "lame finale", b.u, b.zb), (1 - o) * b.h)
    z1, zc = b.zt, b.zt - drop
    m = "metal_peint"
    if G.lod:
        G.quads([[(b.ul, zc, d), (b.ur, zc, d), (b.ur, z1, d), (b.ul, z1, d)]], m, c)
        return
    n = max(1, round(drop / (0.05 if b.fine else 0.075 if b.zb < b.S["z0"] + 13 else 0.1)))
    z = np.linspace(zc + 0.03, z1, n + 1)
    x0, x1 = b.ul + 0.01, b.ur - 0.01
    q = np.empty((2 * n, 4, 3))
    zz = np.stack([z[:-1], z[:-1] + 0.72 * np.diff(z), z[1:]], 1)
    for i, (a, e, da, de) in enumerate(((0, 1, 0.0, 0.009), (1, 2, 0.009, 0.0))):
        r = q[i::2]
        r[:, [0, 3], 0], r[:, [1, 2], 0] = x0, x1
        r[:, [0, 1], 1], r[:, [2, 3], 1] = zz[:, a, None], zz[:, e, None]
        r[:, [0, 1], 2], r[:, [2, 3], 2] = d + da, d + de
    if n > 1:
        G.quads(q, m, c)
    G.box(x0, x1, zc, zc + 0.035, d - 0.008, d + 0.014, m, shade(c, 0.92), skip="duUZ")
    for x in (b.ul, b.ur - 0.022):
        G.box(x, x + 0.022, b.zb, z1, d - 0.012, d + 0.02, m, shade(c, 0.85) if o < 0.98 else (b.o.get("sash") or {}).get("color", WHITE), skip="dzZ")


def awning(G, b, c, out, text_drop=0.22):
    """Store banne : toile tendue, bras, lambrequin."""
    p = 0.3 + 0.9 * out if b.w > 1.6 else 0.15 + 0.65 * out
    d, z1 = b.d0 + b.sd + 0.03, b.zt + (0.12 if b.s else 0.05)
    x0, x1, z0 = b.ul - 0.08, b.ur + 0.08, z1 - 0.12 - 0.42 * p
    n = max(2, round((x1 - x0) / 0.3))
    x = np.linspace(x0, x1, n + 1)
    for i in range(n):
        col = c if i % 2 or b.w <= 1.6 else shade(c, 0.35, "#f2efe6")
        G.quads([[(x[i], z0, d + p), (x[i + 1], z0, d + p), (x[i + 1], z1, d), (x[i], z1, d)],
                 [(x[i], z0 - text_drop, d + p), (x[i + 1], z0 - text_drop, d + p), (x[i + 1], z0, d + p), (x[i], z0, d + p)],
                 [(x[i], z1 - 0.012, d), (x[i + 1], z1 - 0.012, d), (x[i + 1], z0 - 0.012, d + p - 0.006), (x[i], z0 - 0.012, d + p - 0.006)],
                 [(x[i + 1], z0 - text_drop, d + p - 0.006), (x[i], z0 - text_drop, d + p - 0.006), (x[i], z0, d + p - 0.006), (x[i + 1], z0, d + p - 0.006)]], "tissu", col)
    G.box(x0 - 0.02, x1 + 0.02, z1 - 0.03, z1 + 0.1, b.d0, d + 0.09, "metal_peint", "#d9d7d1", skip="d", bevel=0.02 if G.lod == 0 else 0)
    if G.lod == 0:
        for u in (x0 + 0.04, x1 - 0.04):
            G.tube([(u, z1 - 0.75 * p, d - 0.02), (u, z0 - 0.02, d + p - 0.03)], 0.012, "metal", "#a4a6a6", sides=4)
    return z0, d + p


def guard(G, b):
    """Garde-corps d'appui, ou grille de défense au rez-de-chaussée."""
    kind = b.o["guard"]
    appui = {"barre_appui": 0.06, "barre_appui_double": 0.2, "croisillons": 0.33}.get(kind)  # hauteur des fers
    kind = kind if appui or kind in ("barreaux", "fer_forge", "verre", "verre_depoli", "tole", "bois", "bois_decoupe", "pierre", "beton", "fonte_anneaux", "grillage") else "barreaux"
    s = b.o.get("shutters") or {}
    shut = s.get("kind", "").startswith("battants") and s.get("open", 1.0) < 0.1 and not s.get("angles") and not s.get("replies")
    d = b.d0 + b.sd + (0.03 if shut and kind in ("verre", "verre_depoli", "tole") else -0.04)  # panneau vissé au tableau, devant les volets fermés
    low = b.t == "fenetre" and b.zb < b.S["z0"] + 2.2 and kind in ("barreaux", "fer_forge")
    if appui:
        z = b.zb + (0.94 - appui if b.t == "porte_fenetre" else 0.3 if kind == "barre_appui" else 0.07)
        O.rail_panel(G.at(b.ul, z, d), b.w, appui, kind, b.o.get("guard_color"), near=b.fine, back=False)
        return
    if b.t == "porte_fenetre":
        h = min(0.98, 0.5 * b.h)
    elif low:
        h = b.h - 0.04 - 0.3 * b.rise
    else:
        h = min(0.42, 0.3 * b.h)
    h = min(b.o.get("guard_h", h), b.h - 0.04)
    O.rail_panel(G.at(b.ul + 0.005, b.zb + (0.02 if low else 0.03), d), b.w - 0.01, h, kind, b.o.get("guard_color") or (O.IRON if kind in ("barreaux", "fer_forge") else None), near=b.fine, back=False)


# --------------------------------------------------------------------------- portes

def door(G, b):
    D = b.o.get("door") or {}
    big = b.t == "porte_cochere"
    c = D.get("color") or ("#4d3a2c" if big else "#5b4636")
    style = D.get("style", "panneaux")
    metal = style == "moderne"
    m = "metal_peint" if metal else "bois_peint"
    n = D.get("leaves") or (2 if b.w > 1.35 else 1)
    df = b.df
    reveal(G, b, df)
    tr = D.get("transom") or 0.0
    full = b.rise > 0.03 and "transom" in D and not tr  # imposte nulle sous un arc : les vantaux montent jusqu'à la clef
    if not tr and not full and b.rise > 0.3 and b.o.get("head") in ("plein_cintre", "anse", "ogive"):
        tr = b.rise
    w1 = 0.075 if big else 0.1 * b.w if style == "vitree_cintree" else 0.055
    I = np.array(b.path)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    P1 = offset(I, -w1, False)
    G.skin([up(P1, df - 0.05), up(P1, df), up(I, df)] if G.lod == 0 else [up(P1, df), up(I, df)], m, c, 0)
    x0, x1, z0 = b.ul + w1, b.ur - w1, b.zb
    z1 = b.zt - tr - 0.035 if tr else b.zt
    if tr:
        G.box(x0, x1, z1, z1 + 0.07, df - 0.05, df + 0.012, m, c, skip="duU", bevel=0.012 if G.lod == 0 else 0)
        G.quads([[(x0, z1 + 0.07, df - 0.035), (x1, z1 + 0.07, df - 0.035), (x1, b.zt, df - 0.035), (x0, b.zt, df - 0.035)]], "verre", "#d5dedb")
        if G.lod == 0:
            if b.rise > 0.3 and tr > 0.7 * b.rise:  # éventail
                r = np.linspace(math.pi, 0, 5 if b.w < 1.6 else 7)[1:-1]
                for a in r:
                    e = (b.u + b.w * 0.55 * math.cos(a), z1 + 0.07 + 1.1 * tr * math.sin(a), df - 0.022)
                    G.tube([(b.u, z1 + 0.05, df - 0.022), e], 0.013, m, c, sides=4, caps=False)
            else:
                k = D.get("transom_cols") or max(2, round(b.w / 0.45))
                for i in range(1, k):
                    x = x0 + (x1 - x0) * i / k
                    G.box(x - 0.013, x + 0.013, z1 + 0.07, b.zt, df - 0.05, df - 0.01, m, c, skip="dzZ")
    dl = df - 0.012
    glazed = style in GLAZED
    if style == "chene_sculpte" and G.lod == 0:
        hall(G, b, df - 0.06, True, [x0, x1], z1)
        entree.oak(G, b, dl, D)
        steps(G, b)
        return
    if glazed or tr:
        hall(G, b, df - 0.06, glazed, [x0 + (x1 - x0) * i / n for i in range(n + 1)], z1)
    for i in range(n):
        a, e = x0 + (x1 - x0) * i / n + 0.002, x0 + (x1 - x0) * (i + 1) / n - 0.002
        if full:
            g = ancien.poly(P1).intersection(shapely.box(a, z0 + 0.008, e, b.zt))
            arched_leaf(G, g, z1 - b.rise, dl, style, m, c, big, D.get("portillon") and i == n - 1)
        else:
            door_leaf(G, a, e, z0 + 0.008, z1, dl, style, m, c, big, D)
        if i and G.lod == 0:
            G.box(a - 0.03, a + 0.026, z0 + 0.01, z1 - (0.03 if full else 0), dl, dl + 0.018, m, c, skip="dzZ", bevel=0.008)
    if G.lod == 0:
        x = x0 + (x1 - x0) * ((n // 2) / n if n > 1 else 0) + (0.07 if n > 1 else 0.06)
        if metal:
            G.tube([(x + 0.03, z0 + 0.55, dl + 0.06), (x + 0.03, z0 + 1.55, dl + 0.06)], 0.014, "metal", "#c2c4c4", sides=6)
            for z in (0.65, 1.45):
                G.box(x + 0.022, x + 0.038, z0 + z, z0 + z + 0.016, dl, dl + 0.055, "metal", "#c2c4c4")
        elif style == "vitree_cintree":  # plaque et poignée de laiton sur le montant
            x = x0 - 0.045
            G.box(x - 0.03, x + 0.03, z0 + 1.02, z0 + 1.36, df, df + 0.004, "metal", "#a88f52")
            G.tube([(x, z0 + 1.15, df), (x, z0 + 1.16, df + 0.04), (x, z0 + 1.27, df + 0.04), (x, z0 + 1.28, df)], 0.009, "metal", "#b89d58", sides=5)
        else:
            hc = "#8a7443" if style == "panneaux" else "#9c9d98"
            G.box(x - 0.02, x + 0.02, z0 + 0.95, z0 + 1.17, dl, dl + 0.008, "metal", hc, bevel=0.004)
            G.tube([(x, z0 + 1.08, dl), (x, z0 + 1.08, dl + 0.05), (x + 0.1, z0 + 1.075, dl + 0.055)], 0.009, "metal", hc, sides=5)
    steps(G, b)


@indoors
def hall(G, b, d, glazed, seg, z1):
    """Derrière une porte vitrée : entrée peu profonde et claire, porte du fond, puis voilage, affichettes ou store."""
    depth, z0 = 0.65, b.zb
    c = pick(("#efe7d8", "#e8e2d4", "#f2ede2", "#dcd8c8", "#e8d8bd"), G.seed, "entree", b.u)
    room(G, b, d, depth, tint=c if glazed else "#8b8474", wide=0)
    if G.lod or not glazed:
        return
    f, k, shop = d - depth, h01(G.seed, "porte vitree", b.u, b.zb), b.S.get("shop")
    x, w, h = b.u + (0.12 if k < 0.5 else -0.12) * b.w, min(0.4, 0.36 * b.w), min(2.02, 0.93 * (z1 - z0))
    leaf = pick(("#6e4f37", "#8d7a63", "#e4dfd3", "#54645c"), G.seed, "porte du fond", b.u)
    G.box(x - w - 0.06, x + w + 0.06, z0, z0 + h + 0.06, f, f + 0.03, "bois_peint", shade(leaf, 1.12), skip="dz")
    for a, e in ((0.08, 0.42), (0.48, 0.94)):
        G.box(x - w + 0.07, x + w - 0.07, z0 + a * h, z0 + e * h, f + 0.03, f + 0.045, "bois_peint", leaf)
    G.quads([[(b.ul + 0.12, z0 + 0.012, d - 0.1), (b.ur - 0.12, z0 + 0.012, d - 0.1), (b.ur - 0.12, z0 + 0.012, d - 0.55), (b.ul + 0.12, z0 + 0.012, d - 0.55)]], "tissu", "#6b5a48")
    for i, (a, e) in enumerate(zip(seg, seg[1:])):
        a, e = a + 0.07, e - 0.07
        if e - a < 0.2:
            continue
        if shop:  # horaires, affichettes, autocollants
            for j in range(1 + int(2.6 * h01(G.seed, "affiches", b.u, i))):
                q = [h01(G.seed, "affiche", b.u, i, j, t) for t in range(3)]
                w, h = ((0.105, 0.15), (0.075, 0.105), (0.06, 0.04))[int(2.99 * q[0])]
                w = min(w, (e - a) / 2 - 0.03)
                x, z = a + 0.05 + w + (e - a - 0.1 - 2 * w) * q[1], z0 + 1.02 + 0.33 * j + 0.1 * q[2]
                if z + h < z1 - 0.12:
                    G.quads([[(x - w, z - h, d + 0.016), (x + w, z - h, d + 0.016), (x + w, z + h, d + 0.016), (x - w, z + h, d + 0.016)]], "bois_peint", pick(("#f2efe6", "#f2efe6", "#e8d9a0", "#b8453a", "#3f6f8c"), G.seed, "encre", b.u, i, j))
        elif k < 0.55:  # voilage tendu sur l'ouvrant
            cloth(G, b, a, e, z0 + 0.3, z0 + (0.62 if k < 0.2 else 0.95) * (z1 - z0), d - 0.012, pick(("#efebe0", "#e6dfcf"), G.seed, "voile", b.u), 0.07, 0.008)


GLAZED = ("vitree", "moderne", "vitree_cintree", "petits_carreaux")


def arched_leaf(G, g, spring, d, style, m, c, big, wicket=None):
    """Vantail plein dont le haut suit l'arc : g, son contour. Planches jointives ou panneaux ; portillon découpé."""
    up = lambda p, y: np.c_[p, np.full(len(p), y)]  # noqa: E731
    ring = lambda q: np.asarray(shapely.geometry.polygon.orient(q).exterior.coords)[:-1][::-1]  # noqa: E731
    a, z0, e, z1 = g.bounds
    if style in GLAZED:  # vantail vitré : cadre suivant l'arc, vitre d'un seul tenant
        s = 0.055 if style == "moderne" else min(0.1, 0.16 * (e - a))
        low = z0 + (0.1 if style == "moderne" else 0.3 * (spring - z0))
        I = [q for q in ancien.polys(g.buffer(-s, join_style="mitre").intersection(shapely.box(a, low, e, z1))) if q.area > 0.02]
        O.plane(G, ancien.mesh([g.difference(shapely.unary_union(I))] if I else [g]), d, m, c)
        for q in I:
            r = ring(q)
            G.poly(r[::-1], "verre", "#d5dedb", d=d - 0.025)
            if not G.lod:
                G.skin([up(r, d - 0.04), up(r, d)], m, shade(c, 0.9), 30, closed=True)
        if style != "moderne" and not G.lod:
            panel(G, a + s, e - s, z0 + 0.09, low - 0.07, d, m, c)
        return
    if G.lod or style not in ("lames", "panneaux"):
        for q in ancien.polys(g):
            G.poly(ring(q)[::-1], m, c, d=d)
        return
    if style == "lames":
        for q in ancien.polys(g):
            G.poly(ring(q)[::-1], m, shade(c, 0.45), d=d - 0.011)
        n = max(2, round((e - a) / (0.17 if big else 0.13)))
        x = [a + (e - a) * (i + 0.12 * (h01(G.seed, "planche", a, i) - 0.5) * (0 < i < n)) / n for i in range(n + 1)]
        for i in range(n):
            t = shade(c, 0.93 + 0.14 * h01(G.seed, "teinte", a, i))
            for q in ancien.polys(g.intersection(shapely.box(x[i] + 0.004, z0, x[i + 1] - 0.004, z1))):
                r = ring(q)
                G.poly(r[::-1], m, t, d=d)
                G.skin([up(r, d - 0.011), up(r, d)], m, t, 0, closed=True)
        for z in (z0 + 0.12 * (spring - z0), spring - 0.12):  # pentures
            L = 0.8 * (e - a)
            G.box(a + 0.02, a + L, z, z + 0.055, d, d + 0.008, "fer_forge", O.IRON, bevel=0.003)
    else:
        for q in ancien.polys(g):
            G.poly(ring(q)[::-1], m, c, d=d)
        s, h = 0.12, spring - z0
        G.box(a, e, z0, z0 + 0.2, d, d + 0.014, m, shade(c, 0.93), skip="duUz", bevel=0.01)
        for y0, y1 in ((z0 + 0.28, z0 + 0.42 * h), (z0 + 0.42 * h + 0.09, spring - 0.06)):
            panel(G, a + s, e - s, y0, y1, d, m, c)
        for q in ancien.polys(g.buffer(-s, join_style="mitre").intersection(shapely.box(a, spring + 0.05, e, z1))):
            r = ring(q)
            if q.area > 0.03:
                P = [up(offset(r, -t), d + y) for t, y in ((0, 0), (0.01, 0.016), (0.028, 0.016), (0.044, 0.006))]
                G.skin(P[::-1], m, c, 0, closed=True)
                G.poly(P[-1][::-1, :2], m, c, d=d + 0.006)
    if wicket:
        w, h = min(0.8, 0.8 * (e - a)), min(1.95, 0.8 * (spring - z0))
        x = a + 0.06
        for y0, y1, v0, v1 in ((x, x + 0.022, z0 + 0.12, z0 + 0.12 + h), (x + w - 0.022, x + w, z0 + 0.12, z0 + 0.12 + h), (x, x + w, z0 + 0.12 + h, z0 + 0.142 + h), (x, x + w, z0 + 0.1, z0 + 0.12)):
            G.box(y0, y1, v0, v1, d, d + 0.017, m, shade(c, 0.8), bevel=0.005)
        G.tube([(x + 0.07, z0 + 1.1, d), (x + 0.07, z0 + 1.1, d + 0.045), (x + 0.16, z0 + 1.095, d + 0.05)], 0.008, "fer_forge", O.IRON, sides=5)


def scrollwork(G, a, e, z0, z1, d, c):
    """Grille de fer forgé relevée sur photo, moitié droite décrite puis retournée. Étroite (4 rue du Renard-Prêchant) : lyres et
    crosses, haut et bas symétriques. Large (n° 8) : grand arc, médaillon, crosses et fleuron. x : demi-largeurs, y : hauteurs."""
    W, H, m = (e - a) / 2, z1 - z0, (a + e) / 2
    tall = H > 5 * W
    if tall:
        H /= 2
    y = d + 0.012

    def curl(x, v, r, end, turns):  # de l'œil vers le dehors, jusqu'à l'angle `end`
        t = np.linspace(0, 1, max(5, round(9 * abs(turns))))
        k, p = math.radians(end) - 2 * math.pi * turns * (1 - t), r * W * (0.22 + 0.78 * t)
        return [(q[0] / W, q[1] / H) for q in np.c_[x * W + p * np.cos(k), v * H + p * np.sin(k)]]

    ring = lambda x, v, r, s: [(x + r * math.cos(t), v + s * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]  # noqa: E731
    if tall:
        L = [curl(0.72, 0.25, 0.23, 30, 1.25) + [(0.62, 0.385), (0.3, 0.33), (0.1, 0.16), (0.05, 0.0)],
             curl(0.36, 0.67, 0.2, 60, -1.2) + [(0.74, 0.7), (0.62, 0.55), (0.25, 0.42), (0.08, 0.34)],
             curl(0.72, 0.89, 0.21, 0, -1.3) + [(0.92, 0.8), (0.86, 0.62), (0.9, 0.45)],
             curl(0.17, 0.51, 0.1, 200, 1.0) + [(0.02, 0.44)]]
        rings, axis = [ring(0, 0.89, 0.17, 0.17 * W / H)], [(0.17, 0.89, 0.5), (0.0, 0.0, 0.9)]
    else:
        L = [curl(0.42, 0.75, 0.13, 20, 1.2) + [(0.52, 0.82), (0.3, 0.875), (0.0, 0.895)],
             curl(0.79, 0.765, 0.14, -20, 1.1) + [(0.97, 0.83), (0.8, 0.93), (0.42, 0.985)] + curl(0.17, 0.935, 0.12, 60, 1.0)[::-1],
             curl(0.84, 0.595, 0.12, 110, 1.0) + [(0.62, 0.575), (0.56, 0.53), (0.62, 0.475)] + curl(0.84, 0.465, 0.12, -110, -1.0)[::-1],
             curl(0.35, 0.365, 0.15, -10, 1.3) + [(0.5, 0.41), (0.33, 0.435), (0.12, 0.41), (0.03, 0.35), (0.1, 0.285), (0.26, 0.235), (0.29, 0.18), (0.15, 0.12), (0.0, 0.1)],
             curl(0.82, 0.29, 0.13, 200, 1.1) + [(0.72, 0.255), (0.93, 0.18), (0.95, 0.07), (0.75, 0.015), (0.5, 0.02)] + curl(0.45, 0.075, 0.17, 200, -1.0)[::-1],
             curl(0.17, 0.69, 0.08, 120, 1.0) + [(0.04, 0.69), (0.0, 0.66)]]
        rings, axis = [ring(0, 0.54, 0.53, 0.115), ring(0, 0.535, 0.19, 0.058)], []
    up = (lambda v: (z0 + H + v * H, z0 + H - v * H)) if tall else (lambda v: (z0 + v * H,))
    T = np.array
    for q in L:
        q = O.fer(T(q) * (W, H), 32) / (W, H)
        for s in (-1, 1):
            for z in zip(*(up(v) for v in q[:, 1])):
                G.tube(np.c_[m + s * W * q[:, 0], z, np.full(len(q), y)], 0.0055, "fer_forge", c, sides=3, caps=False)
    for q in rings:
        for z in zip(*(up(v) for _, v in q)):
            G.tube(np.c_[[m + W * x for x, _ in q], z, np.full(len(q), y)], 0.0055, "fer_forge", c, sides=3, closed=True)
    for x0, v, x1 in axis:
        for z in set(up(v)):
            for s in (-1, 1):
                G.box(*sorted((m + s * W * x0, m + s * W * x1)), z - 0.005, z + 0.005, y - 0.005, y + 0.005, "fer_forge", c, skip="uU")
    leaf_ = lambda x, v, w, h, k: G.quads([[(m + W * x, z, y + 0.006), (m + W * (x + w + k), z + 0.6 * h * H * t, y + 0.012), (m + W * (x + 2.2 * k), z + h * H * t, y + 0.006), (m + W * (x - w + k), z + 0.6 * h * H * t, y + 0.012)][::t] for z, t in zip(up(v), (1, -1))], "fer_forge", c)  # noqa: E731
    for q in ((0, 0.03, 0.09, 0.2, 0), (0, 0.42, 0.07, 0.2, 0)) if tall else ((0, 0.7, 0.13, 0.13, 0), (0, 0.7, 0.1, 0.11, 0.2), (0, 0.7, 0.1, 0.11, -0.2), (0, 0.44, 0.08, 0.05, 0), (0, 0.02, 0.1, 0.07, 0)):
        leaf_(*q)
    G.box(m - 0.005, m + 0.005, z0, z1, d + 0.002, d + 0.011, "fer_forge", c, skip="dzZ") if tall else None


def grille(G, I, d, c="#2a2a29", kind=None):
    """Grille de fonte devant la vitre d'une porte : montants, deux traverses, volutes affrontées. « volutes » : panneau
    rempli de volutes adossées et de cœurs, comme au 8 rue du Renard-Prêchant."""
    a, z0, e, z1 = *I.min(0), *I.max(0)
    if kind == "volutes":
        scrollwork(G, a, e, z0, z1, d, c)
        return
    n = max(2, round((e - a) / 0.085))
    for x in np.linspace(a, e, n + 1)[1:-1]:
        G.box(x - 0.006, x + 0.006, z0, z1, d, d + 0.012, "fer_forge", c, skip="dzZ")
    for t in (0.14, 0.86):
        G.box(a, e, z0 + t * (z1 - z0) - 0.007, z0 + t * (z1 - z0) + 0.007, d + 0.002, d + 0.017, "fer_forge", c, skip="duU")
    r = min(0.3 * (e - a), 0.12)
    for s in (-1, 1):
        for v in (-1, 1):
            q = O.spiral(((a + e) / 2 + s * r * 0.75, (z0 + z1) / 2 + v * r * 0.9), r * 0.7, r * 0.15, 0 if s < 0 else math.pi, s * v * 2.6 * math.pi, 14)
            G.tube(np.c_[q, np.full(len(q), d + 0.014)], 0.006, "fer_forge", c, sides=3, caps=False)


def round_glazed(G, a, e, z0, z1, d, m, c, D):
    """Vantail vers 1905 : vitre cintrée à petits carreaux dans un cadre à crossettes, corniche en accolade et palmette
    au-dessus, losange et panneau dessous. D : rows, cols, foot (bas de la vitre), head (« ogive »), barres (fers plats)."""
    w, h, x = e - a, z1 - z0, (a + e) / 2
    up = lambda p, y: np.c_[p, np.full(len(p), y)]  # noqa: E731
    k = "ogive" if D.get("head") == "ogive" else "anse"
    r, y0 = 0.36 * w, z0 + D.get("foot", 0.42) * h
    y1 = min(y0 + max(1.9 * r, 0.36 * h), z0 + 0.8 * h)
    rise = min(r * (1.3 if k == "ogive" else 0.85), 0.8 * (y1 - y0))
    I = np.concatenate([[(x - r, y0)], head_line(k, 2 * r, rise, 0.006) + (x, y1 - rise), [(x + r, y0)]])
    O.plane(G, O.fill([("v", rect(a, e, z0, z1))], [I[::-1]])["v"], d, m, c)
    G.skin([up(I, d - 0.036), up(I, d + 0.012), up(offset(I, 0.012), d + 0.02), up(offset(I, 0.034), d + 0.026), up(offset(I, 0.05), d + 0.014), up(offset(I, 0.056), d)], m, c, 25, closed=True)
    G.poly(I[::-1], "verre", "#c9d2c6", d=d - 0.026)
    rows, cols, ys, t = D.get("rows", 4), D.get("cols", 3), y1 - rise, 0.009
    for i in range(1, cols):
        v = x - r + 2 * r * i / cols
        G.box(v - t, v + t, y0, float(np.interp(v, *I[1:-1].T)), d - 0.034, d - 0.006, m, c, skip="dzZ", bevel=0.006)
    L = I[1:-1][: len(I) // 2]
    for i in range(1, rows):
        v = y0 + (y1 - 0.18 * rise - y0) * i / rows
        s = r if v < ys else x - float(np.interp(v, L[:, 1], L[:, 0]))
        G.box(x - s, x + s, v - t, v + t, d - 0.034, d - 0.0075, m, c, skip="duU", bevel=0.006)
    if D.get("guard"):
        grille(G, I, d - 0.003, D.get("guard_color") or "#2a2a29", D["guard"])
    q = offset(I[1:-1], 0.058, False)  # second cadre, plus large autour de l'arc
    O.rake(G, [(q[0, 0], ys - 0.07), *q, (q[-1, 0], ys - 0.07)], [(0, d), (0, d + 0.022), (0.012, d + 0.032), (0.03, d + 0.032), (0.036, d)], m, c)
    y = y1 + 0.075  # corniche en accolade à ressauts
    t, top = np.linspace(-1, 1, 11), min(0.075 * h, z1 - y1 - 0.2)
    ln = [(-0.5 * w, 0), (-0.32 * w, 0), (-0.32 * w, 0.3 * top), *zip(0.27 * w * t, 0.36 * top + 0.64 * top * (1 - np.abs(t)) ** 1.6), (0.32 * w, 0.3 * top), (0.32 * w, 0), (0.5 * w, 0)]
    O.rake(G, np.array(ln) + (x, y), [(0, d), (0.004, d + 0.018), (0.016, d + 0.03), (0.022, d + 0.055), (0.034, d + 0.058), (0.036, d)], m, shade(c, 1.06))
    for g, n in ((0, 1.0), (-0.75, 0.85), (0.75, 0.85), (-1.35, 0.95), (1.35, 0.95)):  # palmette
        f = np.array([(-0.18, 0.45), (0, 1), (0.18, 0.45), (0, 0)]) @ np.array([[math.cos(g), -math.sin(g)], [math.sin(g), math.cos(g)]])
        p = f * n * 0.15 * w + (x, y1 + 0.1)
        mid = (*p.mean(0), d + 0.03)
        for i in range(4):
            G.poly([(*p[i], d + 0.004), (*p[i - 1], d + 0.004), mid], m, shade(c, 1.1))
    b0, b1 = y0 - 0.1, y0 - 0.1 - 0.07 * h  # losange sculpté dans son cadre
    P = rect(a + 0.06 * w, e - 0.06 * w, b1, b0)[::-1]
    G.skin([up(offset(P, -0.018), d + 0.003), up(offset(P, -0.01), d + 0.014), up(P, d + 0.014), up(P, d)], m, c, 0, closed=True)
    z, hw, hh = (b0 + b1) / 2, 0.29 * w, 0.4 * (b0 - b1)
    lz = lambda s: np.array([(x - s * hw, z), (x, z + s * hh), (x + s * hw, z), (x, z - s * hh)])  # noqa: E731
    G.skin([up(lz(0.6), d + 0.01), up(lz(0.66), d + 0.026), up(lz(1), d + 0.004)], m, shade(c, 1.04), 0, closed=True)
    G.quads([up(lz(0.6), d + 0.01)[::-1]], m, shade(c, 0.85))
    t = np.linspace(0, 2 * math.pi, 17)[:-1]
    s = np.where(np.arange(16) % 2, 0.16, 0.5)
    G.poly(np.c_[x + s * hw * np.cos(t), z + s * hh * np.sin(t)], m, shade(c, 1.1), d=d + 0.018)
    f0, f1 = z0 + 0.14, b1 - 0.045  # panneau du bas, plinthe, fers plats
    if f1 - f0 > 0.15:
        panel(G, a + 0.06 * w, e - 0.06 * w, f0, f1, d, m, c)
    G.box(a, e, z0, z0 + 0.12, d, d + 0.012, m, shade(c, 0.45), skip="duUz", bevel=0.006)
    n = int(D.get("barres", 0))
    if n:
        v = np.linspace(z0 + 0.16, max(f1 - 0.1, z0 + 0.3), n)
        for i in v:
            G.box(a + 0.04, e - 0.04, i, i + 0.022, d + 0.045, d + 0.052, "fer_forge", O.IRON, skip="uU")
        for i in (a + 0.024, e - 0.04):
            G.box(i, i + 0.016, v[0] - 0.02, v[-1] + 0.04, d + 0.012, d + 0.05, "fer_forge", O.IRON)


def door_leaf(G, a, e, z0, z1, d, style, m, c, big=False, D=None):
    w, h, D = e - a, z1 - z0, D or {}
    if G.lod:
        if style in ("vitree", "moderne", "petits_carreaux"):
            s = 0.1
            G.quads([[(a + s, z0, d - 0.02), (e - s, z0, d - 0.02), (e - s, z1, d - 0.02), (a + s, z1, d - 0.02)]], "verre", "#d5dedb")
            for x in (a, e - s):
                G.box(x, x + s, z0, z1, d - 0.02, d, m, c, skip="dzZ")
            G.box(a + s, e - s, z0, z0 + 0.25 * h, d - 0.02, d, m, c, skip="duUz")
        else:
            G.quads([[(a, z0, d), (e, z0, d), (e, z1, d), (a, z1, d)]], m, c)
        return
    if style in ("vitree", "moderne", "petits_carreaux"):
        small = style == "petits_carreaux"
        s = 0.055 if style == "moderne" else min(0.085 if small else 0.12, 0.17 * w)
        foot = 0.1 if style == "moderne" else D.get("foot", 0.3) * h
        head = s
        I = rect(a + s, e - s, z0 + foot, z1 - head)[::-1]
        X = rect(a, e, z0, z1)[::-1]
        up = lambda p, y: np.c_[p, np.full(len(p), y)]  # noqa: E731
        G.skin([up(I, d - 0.04), up(I, d - 0.012), up(offset(I, 0.015), d), up(X, d)], m, c, 0, closed=True)
        G.quads([up(I, d - 0.025)[::-1]], "verre", "#d5dedb")
        rows, cols = D.get("rows", 4 if small else 1), D.get("cols", 3 if small else 1)
        y0, y1 = z0 + foot, z1 - head
        for i in range(1, rows):
            z = y0 + (y1 - y0) * i / rows
            G.box(a + s, e - s, z - 0.011, z + 0.011, d - 0.036, d - 0.008, m, c, skip="duU")
        for i in range(1, cols):
            x = a + s + (w - 2 * s) * i / cols
            G.box(x - 0.011, x + 0.011, y0, y1, d - 0.036, d - 0.0095, m, c, skip="dzZ")
        if D.get("head") == "ogive":  # arc brisé de bois devant une vitre droite, traverse à la naissance
            r, t = (w - 2 * s) / 2, 0.05
            H = min(1.84 * r, 0.7 * (y1 - y0))
            ln = head_line("ogive", 2 * r - t, H - t / 2, 0.006) + ((a + e) / 2, y1 - H)
            g = shapely.LineString(ln).buffer(t / 2, cap_style="flat", join_style="mitre").intersection(shapely.box(a + s, y0, e - s, y1))
            g = g.union(shapely.box(a + s, y1 - H - 0.022, e - s, y1 - H + 0.022))
            O.plane(G, ancien.mesh([g]), d - 0.008, m, c)
            for q in ancien.polys(g):
                for ring in (q.exterior, *q.interiors):
                    P = np.asarray(ring.coords)[:-1]
                    G.skin([up(P, d - 0.03), up(P, d - 0.008)] if ring.is_ccw == (ring is not q.exterior) else [up(P, d - 0.008), up(P, d - 0.03)], m, shade(c, 0.85), 40, closed=True)
        if D.get("rive"):  # petits-bois de rive : grand carreau au milieu, étroits autour
            for x in (a + s + 0.21 * (w - 2 * s), e - s - 0.21 * (w - 2 * s)):
                G.box(x - 0.011, x + 0.011, y0, y1, d - 0.036, d - 0.0125, m, c, skip="dzZ")
            for z in (0.11, 0.5, 0.89):
                G.box(a + s, e - s, y0 + z * (y1 - y0) - 0.011, y0 + z * (y1 - y0) + 0.011, d - 0.036, d - 0.0135, m, c, skip="duU")
        if D.get("guard"):
            grille(G, I, d - 0.011, D.get("guard_color") or "#2a2a29", D["guard"])
        if style != "moderne" and foot > 0.3:
            panel(G, a + s, e - s, z0 + 0.09, z0 + foot - 0.07, d, m, c)
        return
    if style == "vitree_cintree":
        round_glazed(G, a, e, z0, z1, d, m, c, D)
        return
    if style == "lames":
        boarding(G, a, e, z0, z1, d - 0.03, d, m, c)
        for z in (z0 + 0.16 * h, z0 + 0.78 * h) if D.get("pentures", True) else ():
            G.box(a + 0.02, a + 0.02 + 0.62 * w, z, z + 0.045, d, d + 0.007, "fer_forge", O.IRON, bevel=0.003)
        return
    G.quads([[(a, z0, d), (e, z0, d), (e, z1, d), (a, z1, d)]], m, c)
    if style == "pleine":
        for z in np.linspace(z0, z1, 5)[1:-1]:
            G.box(a + 0.08, e - 0.08, z - 0.008, z + 0.008, d, d + 0.007, m, shade(c, 0.82))
        return
    G.box(a, e, z0, z0 + (0.2 if big else 0.13), d, d + 0.014, m, shade(c, 0.93), skip="duUz", bevel=0.01)
    s = 0.11 if not big else 0.13
    cols = 2 if w > 1.25 else 1
    f = [(0.1, 0.36), (0.41, 0.52), (0.57, 0.955)] if h > 1.7 else [(0.14, 0.45), (0.52, 0.93)]
    for j in range(cols):
        p, q = a + s + (w - 2 * s + 0.08) / cols * j, a + s + (w - 2 * s + 0.08) / cols * (j + 1) - 0.08
        for y0, y1 in f:
            panel(G, p, q if cols > 1 else e - s, z0 + y0 * h, z0 + y1 * h, d, m, c)


def ground_door(b):
    """Porte ou garage de plain-pied, dont le dessous est un seuil."""
    return b.t in ("porte", "porte_cochere", "garage") and not b.S.get("haut") and b.zb < b.S["z0"] + 1.3


def threshold(b):
    """Pierre du seuil et des marches : celle du soubassement, sinon de l'encadrement, sinon du grès ; jamais un enduit ni une pierre claire."""
    for m, c in (getattr(b, "foot", b.S["wall"])[:2], (b.smat, b.stint) if b.s else (None, None)):
        if m in ("gres_taille", "gres_moellon", "dalle_granit"):
            lum = float(np.dot(shade(c, 1), (0.3, 0.59, 0.11)))
            return "gres_taille" if m == "gres_moellon" else m, shade(c, min(0.96, 0.6 / max(lum, 1e-3)))
    return "gres_taille", shade(STONE["gres_taille"], 0.92)


def steps(G, b):
    """Marches entre le trottoir et un seuil plus haut. Sans demande de la fiche, il faut que la rue soit au moins 22 cm plus bas ;
    en dessous, le seuil de pierre reste au nu de l'encadrement."""
    own = (b.o.get("door") or {}).get("marches", {})  # false, ou matière et couleur des marches
    if own is False or b.S.get("haut") or b.d0 < -0.3 or any(abs(u - b.u) < 0.8 for u in b.S.get("steps", ())):
        return
    rue = b.S["rue"](b.u, b.d0 + 0.6) if "rue" in b.S else b.S["z0"]  # le pied de façade de la fiche descend souvent sous la rue
    dz = b.zb - rue
    m, c = threshold(b)
    if 0.02 < dz < (0.225 if not own else 0.13):  # seuil d'une pierre, sous la porte et ses montants
        x0, x1 = b.ul - (0 if b.tl else b.wl), b.ur + (0 if b.tr else b.wr)
        G.box(x0, x1, rue - 0.05, b.zb, b.d0, max(b.d0 + max(b.sd, 0.008), getattr(b, "foot", (0, 0, -9))[2] + 0.004), m, c, skip="dz" if b.wl + b.wr > 0.02 else "dzZ")
        return
    if not 0.13 < dz < 1.3:
        return
    n = max(1, round(dz / 0.17))
    if isinstance(own, dict) and own:
        m, c = O.matter(own.get("material") or m), own.get("color") or c
    h = dz / n
    for i in range(n):
        slab = own.get("saillie") if n == 1 and isinstance(own, dict) else None  # dalle au nu du mur, à peine plus large que la porte
        p = slab or (0.3 * (n - i) if n > 1 else 0.28)
        x = b.wl if b.s and b.s.get("voussures") else 0.035 if slab else 0.12
        first, z, d1 = len(G.m.P), rue + (i + 1) * h - (0.004 if i + 1 == n else 0), b.d0 + b.sd + p
        lo = z - 0.075 if slab else rue + i * h - (0.12 if i == 0 else 0)
        t = shade(c, 0.96 - 0.03 * (i % 2))
        G.box(b.ul - x, b.ur + x, lo, z, b.d0 + 0.001, d1, m, t, skip="dz" if not slab else "d", bevel=0 if G.lod else 0.02 if slab else 0.012)
        if slab:  # nez arrondi, contremarche en retrait
            O.whole(G, first)
            G.box(b.ul - x + 0.02, b.ur + x - 0.02, rue - 0.12, lo, b.d0 + 0.001, d1 - 0.035, m, shade(c, 0.6), skip="dzZ")


def garage(G, b):
    c = (b.o.get("door") or {}).get("color") or "#c9c7c0"
    reveal(G, b, b.df)
    d = b.df
    if G.lod:
        G.quads([[(b.ul, b.zb, d), (b.ur, b.zb, d), (b.ur, b.zt, d), (b.ul, b.zt, d)]], "metal_peint", c)
        return
    n = max(3, round(b.h / 0.5))
    z = np.linspace(b.zb + 0.02, b.zt, n + 1)
    for i in range(n):
        G.box(b.ul, b.ur, z[i], z[i + 1], d - 0.03, d, "metal_peint", c, skip="duU", bevel=0.008)
        for k in (0.33, 0.66):
            y = z[i] + k * (z[i + 1] - z[i])
            G.box(b.ul + 0.05, b.ur - 0.05, y - 0.006, y + 0.006, d, d + 0.006, "metal_peint", shade(c, 0.9), skip="duU")
    G.box(b.ul, b.ur, b.zb - 0.01, b.zb + 0.03, d - 0.03, d + 0.012, "metal", "#4a4b4b")
    G.box(b.u - 0.07, b.u + 0.07, z[1] + 0.12, z[1] + 0.15, d, d + 0.035, "metal", "#6d6e6e", bevel=0.006)


# --------------------------------------------------------------------------- vitrines, passages, soupiraux

def shopfront(G, b):
    sash = b.o.get("sash") or {}
    c = sash.get("color") or "#2e3234"
    m = joinery({"material": "metal", **sash})
    df = b.d0 - b.depth
    n = sash.get("leaves") or max(1, round(b.w / 1.5))
    reveal(G, b, df)
    low = b.zb < b.S["z0"] + 0.4 and b.h > 1.9
    a = sash.get("allege", True)  # false : vitre jusqu'en bas ; nombre : hauteur du bas plein
    base = (0.42 if low else 0.0) if a is True else min(float(a or 0), 0.7 * b.h)
    s = 0.07 if m == "bois_peint" else 0.05
    I = np.array(b.path)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    P = offset(I, -s)
    D = b.o.get("porte")  # porte prise dans la devanture : son axe, sa largeur, sa hauteur
    P[[0, -1], 1] = b.zb + (0.02 if D else base + s)
    G.skin([up(P, df - 0.05), up(P, df), up(I, df)], m, c, 0, closed=True)
    z0, z1 = b.zb + base + s, b.zt - s
    seg = np.linspace(b.ul + s, b.ur - s, n + 1)
    if D:
        a, e = max(D["u"] - D["w"] / 2, b.ul + s), min(D["u"] + D["w"] / 2, b.ur - s)
        seg = np.array(sorted({b.ul + s, b.ur - s, a, e, *(x for x in seg if not a - 0.25 < x < e + 0.25)}))
        for p, q in zip(seg, seg[1:]):
            if a - 1e-6 < p < e - 1e-6:
                glazed_door(G, p, q, b.zb + 0.02, b.zb + D["h"], df, s, m, D.get("color") or c)
            elif base:
                G.box(p, q, b.zb + 0.02, z0, df - 0.05, df, m, c, skip="dzuU")
    for x in seg[1:-1]:
        G.box(x - s * 0.55, x + s * 0.55, b.zb + 0.02 if D else z0, b.zt, df - 0.05, df - 0.001 if not D else df + 0.012, m, c, skip="dzZ")
    tr = sash.get("transom") or 0.0
    zh = b.zt - tr if tr > 0.12 else None
    if zh:
        G.box(b.ul + s, b.ur - s, zh - s * 0.5, zh + s * 0.5, df - 0.05, df + 0.006, m, c, skip="duU", bevel=0.008 if G.lod == 0 else 0)
        if G.lod == 0 and sash.get("cols", 1) > 1:
            k = n * sash["cols"]
            for i in range(1, k):
                x = b.ul + s + (b.w - 2 * s) * i / k
                G.box(x - 0.012, x + 0.012, zh, b.zt, df - 0.05, df - 0.01, m, c, skip="dzZ")
    glass(G, b, seg.tolist(), b.zb + 0.1 if D else z0, b.zt, df - 0.03, zh)
    if G.lod == 0 and base:
        for p, q in ((b.ul, a), (e, b.ur)) if D else ((b.ul, b.ur),):  # le bas plein, coupé par la porte
            if q - p < 0.2:
                continue
            if base > 0.3:
                G.box(p + 0.02, q - 0.02, b.zb + 0.02, b.zb + 0.12, df, df + 0.02, m, shade(c, 0.85), bevel=0.008)
            G.box(p, q, z0 - s - 0.01, z0 - s + 0.035, df, df + 0.035, m, c, skip="duU", bevel=0.01)
        for p, q in zip(seg, seg[1:]) if base > 0.3 else ():
            if not D or q < a + 0.01 or p > e - 0.01:
                panel(G, p + 0.05, q - 0.05, b.zb + 0.16, b.zb + base - 0.01, df, m, c)
    if G.lod:
        room(G, b, df - 0.06, 0.4, tint="#8d8577", z0=b.zb + 0.02 if D else z0 - s, wide=0)
        return
    display(G, b, df - 0.06, b.zb + 0.02 if D else z0 - s)


def glazed_door(G, a, e, z0, z1, d, s, m, c):
    """Porte vitrée prise dans une devanture, entre deux poteaux : traverse haute, vantail à soubassement plein, poignée."""
    n = 0.004 if G.lod == 0 else 0
    G.box(a, e, z1, z1 + s, d - 0.05, d + 0.004, m, c, skip="duU")
    for p, q, y0, y1 in ((a + 0.03, a + 0.11, z0 + 0.01, z1 - 0.01), (e - 0.11, e - 0.03, z0 + 0.01, z1 - 0.01), (a + 0.11, e - 0.11, z0 + 0.01, z0 + 0.36), (a + 0.11, e - 0.11, z1 - 0.1, z1 - 0.01)):
        G.box(p, q, y0, y1, d - 0.05, d - 0.006, m, c, skip="d", bevel=n)
    if G.lod == 0:
        panel(G, a + 0.13, e - 0.13, z0 + 0.06, z0 + 0.33, d - 0.006, m, c, 0.5)
        G.box(e - 0.083, e - 0.057, z0 + 0.92, z0 + 1.18, d - 0.006, d + 0.004, "metal", "#a8935c", bevel=0.004)
        G.tube([(e - 0.07, z0 + 1.08, d), (e - 0.07, z0 + 1.08, d + 0.045), (e - 0.17, z0 + 1.08, d + 0.045)], 0.008, "metal", "#a8935c", sides=6)


@indoors
def display(G, b, d, z0):
    """Étalage : estrade et joues claires, fond à 70 cm (tablettes, demi-cloison ou tenture), objets tout près de la vitre."""
    k, a, e = h01(G.seed, "etalage", b.u, b.zb), b.ul, b.ur
    c = pick(("#efe6d4", "#e6dccb", "#e2e4de", "#ead9cc", "#d8cbb4"), G.seed, "fond", b.u)
    tall = b.zt - z0
    depth = 0.7 if k < 0.45 else 1.7 if k < 0.8 else 0.6
    room(G, b, d, depth, tint=c if k < 0.45 or k > 0.8 else "#a89c86", z0=z0, wide=0)
    f = d - depth
    G.box(a + 0.01, e - 0.01, z0 + 0.002, z0 + 0.05, d - min(depth, 0.72), d - 0.03, "bois_peint", "#b89a72" if k < 0.6 else "#ded6c6", skip="dzuU")
    if k < 0.45:  # tablettes garnies
        lev = [z for z in (0.5, 0.92, 1.34) if z < tall - 0.3]
        for i, z in enumerate(lev):
            G.box(a + 0.08, e - 0.08, z0 + z - 0.022, z0 + z, f, f + 0.24, "bois_peint", "#8f7356" if k < 0.25 else "#f1ece1")
            shelf(G, b, i, a + 0.12, e - 0.12, z0 + z, f + 0.03, tall)
    elif k < 0.8:  # demi-cloison, salle derrière, suspensions
        h, y = min(0.95, 0.5 * tall), d - 0.68
        G.box(a, e, z0, z0 + h, y - 0.03, y, "bois_peint", c, skip="dzuU")
        G.box(a, e, z0 + h, z0 + h + 0.03, y - 0.12, y + 0.02, "bois_peint", "#8f7356", skip="uU")
        shelf(G, b, 0, a + 0.12, e - 0.12, z0 + h + 0.03, y - 0.1, tall)
        n = max(1, round(b.w / 1.3))
        for i in range(n):
            x, z = a + b.w * (i + 0.5) / n, b.zt - 0.3 * tall
            G.tube([(x, z + 0.16, d - 0.42), (x, b.zt, d - 0.42)], 0.004, "metal_peint", "#3a3835", sides=3, caps=False)
            G.lathe(x, z, d - 0.42, [(0.15, 0), (0.14, 0.03), (0.05, 0.13), (0.02, 0.17)], "metal_peint", pick(("#f3ead2", "#c9b48a", "#e9e6de"), G.seed, "suspension", b.u), sides=10)
        G.box(a + 0.1 * b.w, a + 0.42 * b.w, z0 + 0.9, min(z0 + 1.75, b.zt - 0.1), f, f + 0.04, "bois_peint", "#efe9dc")
    else:
        cloth(G, b, a + 0.02, e - 0.02, z0, b.zt, f + 0.05, pick(("#8d3f3a", "#46584f", "#c9b894", "#3f4b5e", "#e4dccb"), G.seed, "tenture", b.u), 0.16, 0.03)
    n = max(1, min(8, int(b.w / 0.62)))
    for i in range(n):  # premier plan
        q = [h01(G.seed, "etal", b.u, i, j) for j in range(5)]
        x, y = a + b.w * (i + 0.5) / n + (q[1] - 0.5) * 0.16, d - 0.2 - 0.22 * q[4]
        w, h = 0.09 + 0.07 * q[2], 0.05 + 0.32 * q[3]
        G.box(x - w, x + w, z0 + 0.05, z0 + 0.05 + h, y - w, y + w, "bois_peint", pick(("#f3efe6", "#e2dccf", "#cbbfa8", "#9a8a74"), G.seed, "socle", b.u, i), skip="z", bevel=0.006)
        goods(G, b, i, x, z0 + 0.05 + h, y, w, q[0])


def goods(G, b, i, x, z, y, w, k):
    """Un objet d'étalage : vase, pile de boîtes, plante ou petit cadre."""
    c = pick(GOODS, G.seed, "objet", b.u, i)
    if k < 0.34:
        r = 0.6 * w
        G.lathe(x, z, y, [(0.6 * r, 0), (r, 0.7 * r), (0.95 * r, 1.6 * r), (0.4 * r, 2.5 * r), (0.45 * r, 2.9 * r)], "carrelage", c, sides=8)
    elif k < 0.62:
        for j in range(3):
            t = w * (0.86 - 0.16 * j)
            G.box(x - t, x + t, z + 0.07 * j, z + 0.07 * j + 0.066, y - 0.7 * t, y + 0.7 * t, "bois_peint", pick(GOODS, G.seed, "boite", b.u, i, j), skip="z")
    elif k < 0.78:
        O.pot(G, x, z, y, 0.6 * w)
    else:
        t = 0.8 * w
        G.box(x - t, x + t, z, z + 2.6 * t, y - 0.02, y, "bois_peint", "#e9e3d6", skip="z")
        G.quads([[(x - 0.8 * t, z + 0.25 * t, y + 0.006), (x + 0.8 * t, z + 0.25 * t, y + 0.006), (x + 0.8 * t, z + 2.35 * t, y + 0.006), (x - 0.8 * t, z + 2.35 * t, y + 0.006)]], "tissu", c)


def shelf(G, b, lev, a, e, z, y, tall):
    """Rangée de boîtes, livres et pots sur une tablette."""
    n = max(2, min(14, int((e - a) / 0.3)))
    for i in range(n):
        q = [h01(G.seed, "tablette", b.u, lev, i, j) for j in range(4)]
        if q[0] < 0.86:
            x, w = a + (e - a) * (i + 0.5) / n + (q[1] - 0.5) * 0.08, 0.05 + 0.07 * q[2]
            G.box(x - w, x + w, z, z + 0.1 + 0.2 * q[3], y + 0.02, y + 0.16, "bois_peint", pick(GOODS, G.seed, b.u, lev, i), skip="zd")


def passage(G, b):
    """Passage ouvert : galerie voûtée comme l'arc, sol, fond sombre."""
    reveal(G, b, b.d0 - 0.35)
    w, c = b.S["wall"]
    f = b.d0 - (4.5 if b.w > 1.8 else 3.0)
    s = 0.0 if b.w < 1.8 else 0.12  # galerie un peu plus large que l'arc
    P = offset(b.path, s, False) if s else b.path
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    n = 3 if G.lod == 0 else 1
    for i in range(n):  # la lumière du jour n'entre pas loin
        t = np.array([i, i + 1]) / n
        G.skin([up(P, f + (b.d0 - 0.35 - f) * q) for q in t], "enduit_ancien" if w != "beton" else "beton", shade(shade(c, 0.5, "#cfc8ba"), 0.42 + 0.4 * t.mean()), lm=True)
    if s:
        G.skin([up(P, b.d0 - 0.35), up(b.path, b.d0 - 0.35)][::-1], b.smat if b.s else w, b.stint if b.s else c, 0, flip=True)
    a, e = P[0, 0], P[-1, 0]
    G.quads([[(a, b.zb, b.d0), (e, b.zb, b.d0), (e, b.zb, f), (a, b.zb, f)]], "pave_gres", "#6b635a", lm=True)
    G.poly(P[::-1], "enduit_ancien", "#3a3530", d=f)
    if G.lod == 0:  # porte de cour au fond
        x, h = min(0.55, 0.3 * b.w), min(2.15, 0.7 * b.h)
        G.box(b.u - x, b.u + x, b.zb, b.zb + h, f, f + 0.05, "bois_peint", "#4a3f35", skip="dz")
        for i in (-1, 1):
            panel(G, b.u + (i - 1) * x / 2 + 0.06, b.u + (i + 1) * x / 2 - 0.06, b.zb + 0.15, b.zb + h * 0.5, f + 0.05, "bois_peint", "#4a3f35")
            G.quads([[(b.u + (i - 1) * x / 2 + 0.07, b.zb + h * 0.55, f + 0.056), (b.u + (i + 1) * x / 2 - 0.07, b.zb + h * 0.55, f + 0.056),
                      (b.u + (i + 1) * x / 2 - 0.07, b.zb + h * 0.94, f + 0.056), (b.u + (i - 1) * x / 2 + 0.07, b.zb + h * 0.94, f + 0.056)]], "verre", "#d9d6c4")


def vent(G, b):
    """Soupirail : ébrasement, fond noir, grille."""
    df = b.d0 - b.depth
    reveal(G, b, df - 0.1)
    G.quads([[(b.ul, b.zb, df - 0.1), (b.ur, b.zb, df - 0.1), (b.ur, b.zt, df - 0.1), (b.ul, b.zt, df - 0.1)]], "enduit_ancien", "#1d1b19")
    if G.lod:
        return
    d = b.d0 + b.sd - 0.045
    if b.o.get("guard") == "tole":
        G.box(b.ul, b.ur, b.zb, b.zt, d - 0.004, d, "metal", "#6f6b63")
        return
    if b.o.get("guard") == "lames_volutes":  # fers forgés devant les lames : deux traverses, un anneau, quatre volutes
        y, c = b.zb + 0.5 * b.h, "#3a332c"
        for t in (0.36, 0.64):
            G.box(b.ul, b.ur, b.zb + t * b.h - 0.007, b.zb + t * b.h + 0.007, d - 0.012, d + 0.002, "fer_forge", c, skip="duU")
        a = np.linspace(0, 2 * math.pi, 9)[:-1]
        G.tube(np.c_[b.u + 0.17 * b.w * np.sin(a), y + 0.42 * b.h * np.cos(a), np.full(8, d - 0.002)], 0.007, "fer_forge", c, sides=3, closed=True)
        q = np.array([(0.21, 0.38), (0.33, 0.38), (0.33, 0.2), (0.24, 0.14), (0.46, 0.16)]) * (b.w, b.h)
        for i in (-1, 1):
            for j in (-1, 1):
                G.tube(np.c_[q * (i, j) + (b.u, y), np.full(5, d - 0.002)], 0.006, "fer_forge", c, sides=3, caps=False)
    if b.o.get("guard") in ("lames", "lames_volutes"):  # volet métallique à lames inclinées
        n, c = max(3, round(b.h / 0.05)), "#75624f"
        z, p = b.zb + b.h * np.arange(n) / n, b.h / n
        d -= 0.035
        G.quads(np.stack([np.stack([np.full(n, x), z + dz, np.full(n, d + dd)], -1) for x, dz, dd in ((b.ul, 0, 0), (b.ur, 0, 0), (b.ur, 1.05 * p, -0.03), (b.ul, 1.05 * p, -0.03))], 1), "metal_peint", c)
        for x in (b.ul, b.ur - 0.03):
            G.box(x, x + 0.03, b.zb, b.zt, d - 0.03, d + 0.006, "metal_peint", c, skip="dzZ")
        return
    k = max(2, round(b.w / 0.1))
    for x in np.linspace(b.ul, b.ur, k + 1)[1:-1]:
        G.box(x - 0.008, x + 0.008, b.zb, b.zt, d - 0.016, d, "fer_forge", "#2a2724", skip="dzZ")
    for t in (0.3, 0.7) if b.h > 0.25 else (0.5,):
        z = b.zb + t * b.h
        G.box(b.ul, b.ur, z - 0.009, z + 0.009, d - 0.02, d + 0.006, "fer_forge", "#2a2724", skip="duU")


def louvres(G, b):
    """Abat-son : lames de bois fixes, inclinées vers la rue, dans un cadre ; noir derrière. Elles suivent le cintre de la baie."""
    c, I = b.o.get("guard_color") or "#6f6253", np.array(b.path)
    G.poly(b.path[::-1], "bois_brut", "#1d1916", d=b.df)
    e, d = min(0.06, 0.08 * b.w), b.d0 + min(b.sd, 0.0) - 0.03  # nez des lames, 3 cm derrière le nu du mur
    back = max(b.df + 0.01, d - 0.12)
    n = max(3, round(b.h / 0.16)) if G.lod == 0 else max(2, round(b.h / 0.32))
    J, q, t = np.roll(I, -1, 0), [], 0.022

    def span(y):
        """Bords du jour à la hauteur y."""
        k = (I[:, 1] - y) * (J[:, 1] - y) < 0
        x = I[k, 0] + (y - I[k, 1]) / (J[k, 1] - I[k, 1]) * (J[k, 0] - I[k, 0])
        return (x.min(), x.max()) if len(x) > 1 else None
    for i in range(n):
        z = b.zb + b.h * (i + 0.12) / n
        up = min(z + 0.62 * b.h / n, b.zt - 0.03)
        low, high = span(z + t), span(up + t)
        if not (low and high):
            continue
        (x0, x1), (y0, y1) = low, high
        q += [[(x0, z, d), (x1, z, d), (x1, z + t, d), (x0, z + t, d)],  # chant
              [(x0, z + t, d), (x1, z + t, d), (y1, up + t, back), (y0, up + t, back)],  # dessus
              [(y0, up, back), (y1, up, back), (x1, z, d), (x0, z, d)]]  # dessous, celui qu'on voit de la rue
    G.quads(q, "bois_peint", c)
    if G.lod == 0:  # cadre
        for x0, x1 in ((b.ul, b.ul + e), (b.ur - e, b.ur)):
            G.box(x0, x1, b.zb, min(I[I[:, 0] <= b.ul + 0.01, 1].max(), b.zt), back, d + 0.012, "bois_peint", shade(c, 0.94), skip="dzZ", bevel=0.006)
        G.box(b.ul + e, b.ur - e, b.zb, b.zb + e, back, d + 0.012, "bois_peint", shade(c, 0.94), skip="duUz", bevel=0.006)


def blind(G, b):
    """Baie aveugle : renfoncement dans la matière du mur."""
    reveal(G, b, b.df)
    if b.o.get("guard") == "abat_son":
        louvres(G, b)
        return
    G.poly(b.path[::-1], b.S["wall"][0], shade(b.S["wall"][1], 0.97), d=b.df)
    if b.o.get("shutters"):
        shutters(G, b, {"open": 0.0, **b.o["shutters"]})


BUILD = dict(fenetre=window, porte_fenetre=window, porte=door, porte_cochere=door, vitrine=shopfront, passage=passage,
             soupirail=vent, oculus=oculus, aveugle=blind, garage=garage)


def build(G, b):
    G.peel = b.S.get("peel", False)  # cadres, volets et portes d'une façade très usée
    BUILD[b.t](G, b)
    if b.t == "vitrine" and b.o.get("shutters"):
        shutters(G, b, b.o["shutters"])
    G.peel = False
