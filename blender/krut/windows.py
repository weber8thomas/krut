"""Baies d'une façade : fenêtres, portes, vitrines, passages, soupiraux.

`Bay` calcule les contours d'une baie ; `build(G, bay)` la dessine. Les menuiseries sont glissées derrière
le tableau : elles peuvent déborder du contour d'un arc sans se voir, ce qui évite de les découper.
"""
from __future__ import annotations

import math

import numpy as np

from . import ornament as O
from .ornament import h01, offset, pick, rect, shade

STONE = {"gres_taille": "#b39482", "gres_moellon": "#a98a78", "pierre_claire": "#cdbfa6", "beton": "#b5b0a6"}
WHITE = "#e9e7e1"
ROOM = ("#6f675b", "#7d776c", "#5d5750", "#837a69", "#6a6d69", "#8a8071")


# --------------------------------------------------------------------------- contours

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
        if o.get("recess") is not None:
            self.depth = max(float(o["recess"]), 0.03)
        self.deep = self.depth > 0.6  # loggia ou porche : joues, sol et plafond dans la matière du mur
        c = (s or {}).get("crown", "aucun")
        self.crown = None if c == "aucun" else c
        self.lintel = bool(self.crown and self.crown.startswith("fronton_") and self.crown != "fronton_plat" and style["wall"][0] == "brique" and not self.wood)
        self.square = r > 0 and bool(s) and (self.crown is not None or self.wood)  # dehors droit, dedans cintré
        self.has_sill = bool(s and s.get("sill")) and t in ("fenetre", "oculus", "soupirail", "vitrine", "aveugle")
        self.closed = t in ("oculus",) or (t in ("fenetre", "soupirail", "aveugle", "vitrine") and bool(s) and not self.has_sill and self.zb > style["z0"] + 0.25)

    @property
    def sill_h(self):
        return 0.055 if self.wood else 0.116 if self.lod == 0 else 0.11

    @property
    def top(self):
        """Dessus du chambranle."""
        return self.zt + (min(0.6, max(0.34, 0.46 * self.w)) if self.lintel else self.wt)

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
                p[[0, -1], 1] = self.zb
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
        if b.square or b.lintel:
            tri = O.fill([("s", X[::-1])], [I[::-1]] if not b.closed else [I[::-1]])["s"]
            O.plane(G, tri, d, m, c)
            e = min(0.012, b.sd * 0.6) if G.lod == 0 else 0
            G.skin([up(I, back), up(I, d - e), up(offset(I, e, b.closed), d + 0.0005)] if e else [up(I, back), up(I, d)], m, c, closed=b.closed)
            G.skin([up(X, d), up(X, b.d0)], m, c, 0, closed=b.closed)
        else:
            f = lambda k: I + (X - I) * k  # noqa: E731
            sw = max(b.wt, 0.02)
            if G.lod > 0:
                rows = [up(I, back), up(I, d), up(X, d), up(X, b.d0)]
            elif b.wood:
                rows = [up(I, back), up(I, d - 0.012), up(f(0.012 / sw), d), up(f(1 - 0.008 / sw), d), up(X, d - 0.008), up(X, b.d0)]
            elif b.S["ornate"] and b.sd >= 0.03:  # chambranle à deux ressauts
                y = b.d0 + b.sd * 0.55
                rows = [up(I, back), up(I, y), up(f(0.55), y), up(f(0.62), b.d0 + b.sd * 0.75), up(f(0.72), d - 0.004), up(f(0.78), d), up(X, d), up(X, b.d0)]
            else:  # pierre : feuillure des volets et arête abattue
                k = min(0.3, 0.04 / sw)
                rows = [up(I, back), up(I, d - 0.016), up(f(k), d - 0.016), up(f(k), d), up(f(1 - 0.006 / sw), d), up(X, d - 0.006), up(X, b.d0)]
                if not b.fine:
                    rows[4:6] = [up(X, d)]
            G.skin(rows, m, c, closed=b.closed)
    if b.t in ("passage",):
        return
    # Dessous de la baie, du fond du tableau au nu du mur ou de l'appui.
    a, z = (b.ul, b.ur), b.zb
    if not b.closed:
        y = d if s and not b.has_sill else b.d0
        G.quads([[(a[0], z, y), (a[1], z, y), (a[1], z, back), (a[0], z, back)]], m, c)
        if s and not b.has_sill and not big and z > b.S["z0"] + 0.1:
            G.quads([[(a[0], z - 0.05, d), (a[1], z - 0.05, d), (a[1], z, d), (a[0], z, d)]], m, c)
    if b.has_sill or (not s and b.t == "fenetre"):
        sill(G, b, d)
    if s and s.get("keystone") and b.t != "oculus":
        keystone(G, b, d)
    if b.crown:
        crown(G, b)
    if s and G.lod == 0 and (b.lintel or b.S["eared"] and not b.crown and b.t in ("fenetre", "porte_fenetre") and not b.wood):
        ears(G, b)


def ears(G, b):
    """Crossettes : la pierre du linteau déborde de part et d'autre du chambranle."""
    e = 0.12 * (b.top - b.zt) if b.lintel else 0.06
    for x, s, tw in ((b.ul - b.wl, -1, b.tl), (b.ur + b.wr, 1, b.tr)):
        if not tw:
            u0, u1 = sorted((x - s * 0.02, x + s * 0.085))
            G.box(u0, u1, b.zt - 0.2, b.zt + e, b.d0, b.d0 + b.sd + 0.012, b.smat, b.stint, bevel=0.01 if b.fine else 0)


def sill(G, b, d):
    m, c = b.smat, b.stint
    if not b.s:  # simple appui rapporté
        m, c = ("beton", shade(b.S["wall"][1], 0.9)) if b.S["wall"][0] in ("beton", "enduit_lisse", "carrelage") else (b.S["wall"][0], shade(b.S["wall"][1], 0.88))
        G.box(b.ul - 0.03, b.ur + 0.03, b.zb - 0.05, b.zb + 0.004, b.d0, b.d0 + 0.045, m, c, bevel=0.008 if G.lod == 0 else 0)
        return
    o, D = (0.0 if b.tl else 0.05, 0.0 if b.tr else 0.05), d - b.d0 + 0.055
    x0, x1 = b.ul - b.wl - o[0], b.ur + b.wr + o[1]
    if G.lod or b.wood:
        h = b.sill_h
        G.box(x0, x1, b.zb - h, b.zb, b.d0, b.d0 + D, m, c, bevel=0.01 if G.lod == 0 else 0)
        return
    L = G.at(0, 0, b.d0)
    pr = [(-0.035, 0), (-0.03, 0.02), (-0.012, 0.045), (0, 0.05), (0, 0.1), (-0.014, 0.116)]
    if not b.fine:
        pr = [(-0.035, 0), (0, 0.05), (0, 0.105), (-0.014, 0.116)]
    plan = ([] if b.tl else [(x0, 0)]) + [(x0, D), (x1, D)] + ([] if b.tr else [(x1, 0)])  # appui continu entre baies jumelles
    O.wrap(L, plan, b.zb - 0.116, pr, m, c, caps=(False, False))
    e0, e1 = 0 if b.tl else 1, 0 if b.tr else 1
    L.quads([[(x0 + 0.014 * e0, b.zb, D - 0.014), (x1 - 0.014 * e1, b.zb, D - 0.014), (x1 - 0.014 * e1, b.zb, 0), (x0 + 0.014 * e0, b.zb, 0)],
             [(x0 + 0.035 * e0, b.zb - 0.116, 0), (x1 - 0.035 * e1, b.zb - 0.116, 0), (x1 - 0.035 * e1, b.zb - 0.116, D - 0.035), (x0 + 0.035 * e0, b.zb - 0.116, D - 0.035)]], m, c)
    if (b.crown or b.S["eared"]) and b.S["wall"][0] == "brique":  # petites consoles sous l'appui, vers 1900
        for x, tw in ((b.ul - b.wl / 2, b.tl), (b.ur + b.wr / 2, b.tr)):
            if not tw:
                G.box(x - 0.075, x + 0.075, b.zb - 0.34, b.zb - 0.116, b.d0, b.d0 + D * 0.62, m, c, bevel=0.02 if b.fine else 0, skip="dZ")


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
    if not b.lintel:
        O.crown(L, b.crown, u, w, b.top, b.sd, b.smat, b.stint, "classique" if not b.wood else "bois")
        return
    # Vers 1900 : fronton sculpté dans le bloc du linteau, avec crossettes.
    m, c, zt, H = b.smat, b.stint, b.zt, b.top - b.zt
    x0, x1, y = b.ul - b.wl * 0.25, b.ur + b.wr * 0.25, zt + 0.12 * H
    if b.crown == "fronton_triangle":
        ln = [(x0, y), (x0 + 0.07, y + 0.05), (b.u, zt + 0.74 * H), (x1 - 0.07, y + 0.05), (x1, y)]
    else:
        ln = [(x0 + (x1 - x0) * t, y + 0.58 * H * math.sin(math.pi * t) ** 0.7) for t in np.linspace(0, 1, 9)]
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
        G.box(x - w2, x + w2, zb, zt, df - 0.034, df - 0.002, mat, c, skip="dzZ")
        if G.lod == 0:
            G.box(x - 0.017, x + 0.017, zb - w2 * 0.8, zt + w2 * 0.8, df - 0.002, df + 0.011, mat, c, skip="dzZ")
    if zh:
        G.box(x0, x1, zh - 0.045, zh + 0.045, df - 0.034, df + 0.018, mat, c, skip="duU", bevel=0.008 if G.lod == 0 else 0)
    rows, cols = sash.get("rows", 1), sash.get("cols", 1)
    top = (zh - 0.045) if zh else zt
    t = 0.011 if not pvc else 0.013
    front = df - 0.012 if G.lod == 0 else df - 0.002
    for i in range(1, rows):
        z = zb + (top - zb) * i / rows
        G.box(x0, x1, z - t, z + t, df - 0.034, front, mat, c, skip="duU")
    for i in range(n):
        for j in range(1, cols):
            a, e = seg[i] + w2, seg[i + 1] - w2
            x = a + (e - a) * j / cols
            G.box(x - t, x + t, zb, zt, df - 0.034, front - 0.0015, mat, c, skip="dzZ")
    if b.fine and n > 1 and b.h > 0.9:  # poignée de crémone
        x, z = seg[n // 2], zb + min(1.0, 0.5 * (top - zb))
        G.box(x - 0.012, x + 0.012, z - 0.05, z + 0.05, df + 0.011, df + 0.03, "metal", "#a8a598" if pvc else "#8c7a4e", bevel=0.005)
    glass(G, b, seg, zb, zt, df - 0.026, zh)
    return zb


def glass(G, b, seg, z0, z1, d, zh=None, tint="#d5dedb"):
    """Vitres : une par vantail, orientation à peine différente pour des reflets vivants."""
    parts = [(z0, zh), (zh, z1)] if zh else [(z0, z1)]
    q, n = [], []
    for i, (x0, x1) in enumerate(zip(seg, seg[1:])):
        for j, (a, e) in enumerate(parts):
            q.append([(x0, a, d), (x1, a, d), (x1, e, d), (x0, e, d)])
            t = [(h01(G.seed, "vitre", b.u, b.zb, i, j, k) - 0.5) * 0.035 for k in (0, 1)]
            n.append([(t[0], t[1], 1.0)] * 4)
    G.quads(q, "verre", tint, n=np.array(n) / np.linalg.norm(n, axis=2, keepdims=True))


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


def curtains(G, b, d, z0):
    """Rideaux : voilage plissé, demi-voilage, pans latéraux, store ou rien, selon la baie."""
    k = h01(G.seed, "rideau", b.u, b.zb)
    low = b.zb < b.S["z0"] + 2.6
    c = pick(("#efebe0", "#e9e2d2", "#f1efe9", "#e4dccb", "#d9d4cd"), G.seed, "voile", b.u, b.zb)
    x0, x1, z1 = b.ul + 0.03, b.ur - 0.03, b.zt

    def cloth(a, e, za, zb, col, pitch=0.13, amp=0.018):
        n = max(3, round((e - a) / pitch * (2 if b.fine else 1.2)))
        x = np.linspace(a, e, n + 1)
        y = d + amp * np.where(np.arange(n + 1) % 2, 1, -1) * (0.7 + 0.6 * np.array([h01(G.seed, "pli", b.u, b.zb, i) for i in range(n + 1)]))
        G.skin([np.c_[x, np.full(n + 1, za), y], np.c_[x, np.full(n + 1, zb), y]], "tissu", col, 80)

    if k < (0.42 if low else 0.3):
        cloth(x0, x1, z0, b.zb + (0.55 * b.h if low or k < 0.12 else b.h), c)
    elif k < 0.62:
        s = 0.2 + 0.14 * h01(G.seed, "pan", b.u, b.zb)
        col = c if k < 0.5 else pick(("#a98f78", "#8f9a8f", "#b7a79a", "#7c8794", "#c9b28a"), G.seed, "drap", b.u, b.zb)
        for a, e in ((x0, x0 + s * b.w), (x1 - s * b.w, x1)):
            cloth(a, e, z0, z1, col, 0.1, 0.022)
    elif k < 0.7:
        G.quads([[(x0, z1 - (0.25 + 0.4 * h01(G.seed, "store", b.u, b.zb)) * b.h, d), (x1, z1 - (0.25 + 0.4 * h01(G.seed, "store", b.u, b.zb)) * b.h, d), (x1, z1, d), (x0, z1, d)]], "tissu", c)


def window(G, b):
    df = b.df
    sash = b.o.get("sash") or {}
    reveal(G, b, df + (0.012 if G.lod == 0 else 0))
    if G.lod >= 2:
        return
    tall = b.t == "porte_fenetre"
    bottom = max(0.12, 0.2 * b.h) if tall and joinery(sash) == "bois_peint" and sash.get("material") else 0.12 if tall else None
    zb = casement(G, b, sash, df, bottom)
    if G.lod:
        room(G, b, df - 0.03, 0.3, wide=0)
    else:
        room(G, b, df - 0.04)
        curtains(G, b, df - 0.09, zb)
    if b.o.get("shutters"):
        shutters(G, b, b.o["shutters"])
    if b.o.get("guard"):
        guard(G, b)


def oculus(G, b):
    reveal(G, b, b.df)
    casement(G, b, {"leaves": 1, "rows": 2, "cols": 2, **(b.o.get("sash") or {})}, b.df)
    room(G, b, b.df - 0.04, 0.4)


# --------------------------------------------------------------------------- volets

def leaf(G, w, h, kind, c, boards, out=1, o_near=True):
    """Vantail de volet, face vers +d, épaisseur 0 à 34 mm. out=-1 : lames vues par-dessous (volet rabattu)."""
    m, T = "bois_peint", 0.034
    G.quads([[(w, 0, 0), (0, 0, 0), (0, h, 0), (w, h, 0)]], m, shade(c, 0.8))
    if G.lod:
        G.box(0, w, 0, h, 0, T, m, c)
        return
    if kind == "battants_persiennes":
        s, r = min(0.065, w * 0.16), 0.075
        mid = h * 0.45
        outer, inner = rect(0, w, 0, h)[::-1], rect(s, w - s, r, h - r)[::-1]
        up = lambda p, d: np.c_[p, np.full(4, d)]  # noqa: E731
        G.skin([up(inner, 0.006), up(inner, T), up(outer, T), up(outer, 0)], m, c, 0, closed=True)
        G.box(s, w - s, mid - 0.035, mid + 0.035, 0.006, T - 0.002, m, c, skip="duU")
        for a, e in ((r, mid - 0.035), (mid + 0.035, h - r)):
            n = max(2, round((e - a) / ((0.055 if o_near else 0.08) / max(G.q, 0.75))))
            z = np.linspace(a, e, n + 1)
            lo, hi = (T - 0.017, T - 0.007) if out < 0 else (T - 0.007, 0.007)
            q = np.empty((n, 4, 3))
            q[:, [0, 3], 0], q[:, [1, 2], 0] = s, w - s
            q[:, [0, 1], 1], q[:, [2, 3], 1] = z[:-1, None], (z[1:] - (0.36 * (z[1] - z[0]) if out < 0 else 0))[:, None]
            q[:, [0, 1], 2], q[:, [2, 3], 2] = lo, hi
            G.quads(q, m, shade(c, 0.97))
            if out < 0:  # volet rabattu : de la rue, on voit la tranche des lames sur un fond d'ombre
                G.quads([[(s, a, 0.007), (w - s, a, 0.007), (w - s, e, 0.007), (s, e, 0.007)]], m, shade(c, 0.42))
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
    o = s.get("open", 0.35 if kind == "store" else 1.0)
    if kind == "roulant":
        roller(G, b, c, o)
        return
    if kind == "store":
        awning(G, b, c, 1 - o)
        return
    n = 1 if b.w < 0.62 else 2
    w = b.w / n - 0.004
    h = b.h - 0.02 - 0.35 * b.rise
    d = b.d0 + max(b.sd, b.S["relief"]) + 0.012
    # Volets brisés repliés dans le tableau : trumeau trop étroit, ici ou dans la même rangée, ou linteau sculpté.
    tight = min(b.gap[:n]) < w * 0.7 or getattr(b, "folded", False) or b.lintel
    if o > 0.9 and not tight:
        w = min(w, max(min(b.gap[:n]) - 0.01, 0.2))
    for i in range(n):
        left = i == 0
        k = -1 if left else 1
        hinge = b.ul if left else b.ur
        eps = math.radians(1 + 4 * h01(G.seed, "volet", b.u, b.zb, i))
        phi = math.pi * o - eps if o > 0.9 else math.pi * o
        if tight and phi > math.pi * 0.52:
            fold(G, b, hinge, k, w, h, kind, c)
            continue
        dd = d if phi > 0.3 else b.d0 + b.sd - 0.045
        tip = (hinge + (w * math.cos(phi) if left else -w * math.cos(phi)), dd + w * math.sin(phi))
        boards = b.S["timber"] or b.S["old"]
        if phi > math.pi / 2:  # rabattu : face intérieure visible
            L = G.at(tip[0], b.zb + 0.01, tip[1], -(math.pi - phi)) if left else G.at(hinge, b.zb + 0.01, dd, math.pi - phi)
            leaf(L, w, h, kind, c, boards, -1, b.fine)
        else:
            L = G.at(hinge, b.zb + 0.01, dd, phi) if left else G.at(tip[0], b.zb + 0.01, tip[1], -phi)
            leaf(L, w, h, kind, c, boards, 1, b.fine)


def fold(G, b, hinge, k, w, h, kind, c):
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
        q = np.array([[(x, v, d1 - p + 0.03), (x, v, d1 - 0.03), (x, v + 0.03, d1 - 0.03), (x, v + 0.03, d1 - p + 0.03)][::-y] for v in z])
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
    n = max(1, round(drop / (0.05 if b.fine else 0.075)))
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
    kind = kind if kind in ("barreaux", "fer_forge", "verre", "tole", "bois", "pierre", "beton") else "barreaux"
    d = b.d0 + b.sd - 0.04
    low = b.t == "fenetre" and b.zb < b.S["z0"] + 2.2 and kind in ("barreaux", "fer_forge")
    if b.t == "porte_fenetre":
        h = min(0.98, 0.5 * b.h)
    elif low:
        h = b.h - 0.04 - 0.3 * b.rise
    else:
        h = min(0.42, 0.3 * b.h)
    O.rail_panel(G.at(b.ul + 0.005, b.zb + (0.02 if low else 0.03), d), b.w - 0.01, h, kind, O.IRON if kind in ("barreaux", "fer_forge") else None, near=b.fine)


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
    if not tr and b.rise > 0.3 and b.o.get("head") in ("plein_cintre", "anse", "ogive"):
        tr = b.rise
    w1 = 0.075 if big else 0.055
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
                for i in range(1, max(2, round(b.w / 0.45))):
                    x = x0 + (x1 - x0) * i / max(2, round(b.w / 0.45))
                    G.box(x - 0.013, x + 0.013, z1 + 0.07, b.zt, df - 0.05, df - 0.01, m, c, skip="dzZ")
    dl = df - 0.012
    glazed = style in ("vitree", "moderne")
    if glazed or tr:
        room(G, b, df - 0.06, 1.0, tint="#7b7468", wide=0)
    for i in range(n):
        a, e = x0 + (x1 - x0) * i / n + 0.002, x0 + (x1 - x0) * (i + 1) / n - 0.002
        door_leaf(G, a, e, z0 + 0.008, z1, dl, style, m, c, big)
        if i and G.lod == 0:
            G.box(a - 0.03, a + 0.026, z0 + 0.01, z1, dl, dl + 0.018, m, c, skip="dzZ", bevel=0.008)
    if G.lod == 0:
        x = x0 + (x1 - x0) * ((n // 2) / n if n > 1 else 0) + (0.07 if n > 1 else 0.06)
        if metal:
            G.tube([(x + 0.03, z0 + 0.55, dl + 0.06), (x + 0.03, z0 + 1.55, dl + 0.06)], 0.014, "metal", "#c2c4c4", sides=6)
            for z in (0.65, 1.45):
                G.box(x + 0.022, x + 0.038, z0 + z, z0 + z + 0.016, dl, dl + 0.055, "metal", "#c2c4c4")
        else:
            hc = "#8a7443" if style == "panneaux" else "#9c9d98"
            G.box(x - 0.02, x + 0.02, z0 + 0.95, z0 + 1.17, dl, dl + 0.008, "metal", hc, bevel=0.004)
            G.tube([(x, z0 + 1.08, dl), (x, z0 + 1.08, dl + 0.05), (x + 0.1, z0 + 1.075, dl + 0.055)], 0.009, "metal", hc, sides=5)
    steps(G, b)


def door_leaf(G, a, e, z0, z1, d, style, m, c, big=False):
    w, h = e - a, z1 - z0
    if G.lod:
        if style in ("vitree", "moderne"):
            s = 0.1
            G.quads([[(a + s, z0, d - 0.02), (e - s, z0, d - 0.02), (e - s, z1, d - 0.02), (a + s, z1, d - 0.02)]], "verre", "#d5dedb")
            for x in (a, e - s):
                G.box(x, x + s, z0, z1, d - 0.02, d, m, c, skip="dzZ")
            G.box(a + s, e - s, z0, z0 + 0.25 * h, d - 0.02, d, m, c, skip="duUz")
        else:
            G.quads([[(a, z0, d), (e, z0, d), (e, z1, d), (a, z1, d)]], m, c)
        return
    if style in ("vitree", "moderne"):
        s = 0.055 if style == "moderne" else min(0.12, 0.17 * w)
        foot = 0.1 if style == "moderne" else 0.3 * h
        head = s
        I = rect(a + s, e - s, z0 + foot, z1 - head)[::-1]
        X = rect(a, e, z0, z1)[::-1]
        up = lambda p, y: np.c_[p, np.full(4, y)]  # noqa: E731
        G.skin([up(I, d - 0.04), up(I, d - 0.012), up(offset(I, 0.015), d), up(X, d)], m, c, 0, closed=True)
        G.quads([up(I, d - 0.025)[::-1]], "verre", "#d5dedb")
        if style == "vitree":
            panel(G, a + s, e - s, z0 + 0.09, z0 + foot - 0.07, d, m, c)
        return
    if style == "lames":
        boarding(G, a, e, z0, z1, d - 0.03, d, m, c)
        for z in (z0 + 0.16 * h, z0 + 0.78 * h):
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


def steps(G, b):
    """Marches entre le trottoir et un seuil plus haut."""
    dz = b.zb - b.S["z0"]
    if not 0.13 < dz < 1.3 or b.d0 < -0.3 or any(abs(u - b.u) < 0.8 for u in b.S.get("steps", ())):
        return
    n = max(1, round(dz / 0.17))
    m, c = (b.smat, b.stint) if b.s and not b.wood else ("gres_taille", STONE["gres_taille"])
    h = dz / n
    for i in range(n):
        p = 0.3 * (n - i) if n > 1 else 0.28
        G.box(b.ul - 0.12, b.ur + 0.12, b.S["z0"] + i * h - (0.12 if i == 0 else 0), b.S["z0"] + (i + 1) * h - (0.004 if i + 1 == n else 0), b.d0 + 0.001, b.d0 + b.sd + p,
              m, shade(c, 0.96 - 0.03 * (i % 2)), skip="dz", bevel=0.012 if G.lod == 0 else 0)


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
    base = 0.42 if low else 0.0
    s = 0.07 if m == "bois_peint" else 0.05
    I = np.array(b.path)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    P = offset(I, -s)
    P[[0, -1], 1] = b.zb + base + s
    G.skin([up(P, df - 0.05), up(P, df), up(I, df)], m, c, 0, closed=True)
    z0, z1 = b.zb + base + s, b.zt - s
    seg = np.linspace(b.ul + s, b.ur - s, n + 1)
    for x in seg[1:-1]:
        G.box(x - s * 0.55, x + s * 0.55, z0, b.zt, df - 0.05, df - 0.001, m, c, skip="dzZ")
    tr = sash.get("transom") or 0.0
    zh = b.zt - tr if tr > 0.12 else None
    if zh:
        G.box(b.ul + s, b.ur - s, zh - s * 0.5, zh + s * 0.5, df - 0.05, df + 0.006, m, c, skip="duU", bevel=0.008 if G.lod == 0 else 0)
        if G.lod == 0 and sash.get("cols", 1) > 1:
            k = n * sash["cols"]
            for i in range(1, k):
                x = b.ul + s + (b.w - 2 * s) * i / k
                G.box(x - 0.012, x + 0.012, zh, b.zt, df - 0.05, df - 0.01, m, c, skip="dzZ")
    glass(G, b, seg.tolist(), z0, b.zt, df - 0.03, zh)
    if G.lod == 0 and base:
        G.box(b.ul + 0.02, b.ur - 0.02, b.zb + 0.02, b.zb + 0.12, df, df + 0.02, m, shade(c, 0.85), bevel=0.008)
        for a, e in zip(seg, seg[1:]):
            panel(G, a + 0.05, e - 0.05, b.zb + 0.16, b.zb + base - 0.01, df, m, c)
        G.box(b.ul, b.ur, z0 - s - 0.01, z0 - s + 0.035, df, df + 0.035, m, c, skip="duU", bevel=0.01)
    if G.lod:
        room(G, b, df - 0.06, 0.4, tint="#8d8577", z0=z0 - s, wide=0)
        return
    # Vitrine éclairée : estrade claire, étagères au fond, quelques objets neutres.
    dep, back = 1.25, "#b9ad98"
    room(G, b, df - 0.06, dep, tint=back, z0=z0 - s, wide=0)
    f = df - 0.06 - dep
    cols = ("#8c5a46", "#c9b37e", "#5e7468", "#d8d0c0", "#6a5b73", "#a67c52", "#44525c", "#b98f86")
    for lev in range(1 if b.h < 1.5 else 2):
        z = z0 + 0.62 + 0.5 * lev
        if z > b.zt - 0.35:
            break
        G.box(b.ul + 0.1, b.ur - 0.1, z - 0.02, z, f, f + 0.26, "bois_peint", "#8f7356")
        k = max(2, int((b.w - 0.3) / 0.42))
        for i in range(k):
            q = [h01(G.seed, "objet", b.u, lev, i, j) for j in range(4)]
            if q[0] < 0.85:
                x = b.ul + 0.2 + (b.w - 0.4) * (i + 0.5) / k + (q[1] - 0.5) * 0.1
                G.box(x - 0.06 - 0.07 * q[2], x + 0.06 + 0.07 * q[2], z, z + 0.12 + 0.2 * q[3], f + 0.04, f + 0.2, "bois_peint", pick(cols, G.seed, b.u, lev, i))
    k = max(1, int(b.w / 0.7))
    for i in range(k):
        q = [h01(G.seed, "etal", b.u, i, j) for j in range(4)]
        x = b.ul + b.w * (i + 0.5) / k + (q[1] - 0.5) * 0.15
        w, h = 0.11 + 0.08 * q[2], 0.14 + 0.3 * q[3]
        G.box(x - w, x + w, z0 - s, z0 - s + h, df - 0.75, df - 0.45, "bois_peint", pick(("#e2dccf", "#cbbfa8", "#9a8a74"), G.seed, "socle", b.u, i), bevel=0.01)
        G.lathe(x, z0 - s + h, df - 0.6, [(0.05, 0), (0.08, 0.05), (0.075, 0.13), (0.03, 0.2), (0.035, 0.24)], "carrelage", pick(cols, G.seed, "vase", b.u, i), sides=8)


def passage(G, b):
    """Passage ouvert : galerie voûtée comme l'arc, sol, fond sombre."""
    reveal(G, b, b.d0 - 0.35)
    w, c = b.S["wall"]
    f = b.d0 - (4.5 if b.w > 1.8 else 3.0)
    s = 0.0 if b.w < 1.8 else 0.12  # galerie un peu plus large que l'arc
    P = offset(b.path, s, False) if s else b.path
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    n = 3 if G.lod == 0 else 1
    G.skin([up(P, f + (b.d0 - 0.35 - f) * t) for t in np.linspace(0, 1, n + 1)], "enduit_ancien" if w != "beton" else "beton", shade(c, 0.5, "#cfc8ba"), lm=True)
    if s:
        G.skin([up(P, b.d0 - 0.35), up(b.path, b.d0 - 0.35)][::-1], b.smat if b.s else w, b.stint if b.s else c, 0, flip=True)
    a, e = P[0, 0], P[-1, 0]
    G.quads([[(a, b.zb, b.d0), (e, b.zb, b.d0), (e, b.zb, f), (a, b.zb, f)]], "pave_gres", "#8d8378", lm=True)
    G.poly(P[::-1], "enduit_ancien", "#57504a", d=f)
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
    k = max(2, round(b.w / 0.1))
    for x in np.linspace(b.ul, b.ur, k + 1)[1:-1]:
        G.box(x - 0.008, x + 0.008, b.zb, b.zt, d - 0.016, d, "fer_forge", "#2a2724", skip="dzZ")
    for t in (0.3, 0.7) if b.h > 0.25 else (0.5,):
        z = b.zb + t * b.h
        G.box(b.ul, b.ur, z - 0.009, z + 0.009, d - 0.02, d + 0.006, "fer_forge", "#2a2724", skip="duU")


def blind(G, b):
    """Baie aveugle : renfoncement dans la matière du mur."""
    reveal(G, b, b.df)
    G.poly(b.path[::-1], b.S["wall"][0], shade(b.S["wall"][1], 0.97), d=b.df)
    if b.o.get("shutters"):
        shutters(G, b, {"open": 0.0, **b.o["shutters"]})


BUILD = dict(fenetre=window, porte_fenetre=window, porte=door, porte_cochere=door, vitrine=shopfront, passage=passage,
             soupirail=vent, oculus=oculus, aveugle=blind, garage=garage)


def build(G, b):
    BUILD[b.t](G, b)
    if b.t == "vitrine" and b.o.get("shutters"):
        shutters(G, b, b.o["shutters"])
