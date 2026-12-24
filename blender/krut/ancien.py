"""Murs anciens : plaques d'enduit, taches et fissures, murs voilés ou courbes, étages en encorbellement.

Trois outils, appelés par `facade.py` :
    storeys(f)       une façade à encorbellements -> une façade par étage, avec son avancée
    Wear             teinte continue du mur (salissure, coulures, reprises fondues), murs mis à nu, bords cassés et fissures
    Shape            déforme après coup tout ce qu'une façade a posé : bombement, arêtes adoucies, plan courbe
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right

import numpy as np
import shapely
from shapely import LineString, Polygon, box, unary_union

from . import ornament as O
from .mesh import Frame, rgb, triangulate
from .ornament import h01, shade

PATCH = {"moellon": ("gres_moellon", "#9d8a74"), "torchis": ("torchis", "#a5855c"), "brique": ("brique_ancienne", "#9a6048"),
         "brique_ancienne": ("brique_ancienne", "#9a6048"), "enduit_vieux": ("enduit_vieux", "#bdb4a2"), "enduit_ancien": ("enduit_ancien", "#cbbfa8"), "enduit": ("enduit_ancien", "#cbbfa8")}
DAMP = "#69634f"  # teinte vers laquelle vire un mur humide
MASONRY = ("enduit", "brique", "gres", "pierre", "beton", "torchis")  # ce qui se fissure


# --------------------------------------------------------------------------- étages en encorbellement

def advance(f):
    """Avancée totale des étages sur le rez-de-chaussée, en mètres."""
    return sum(j["saillie"] for j in jetties(f))


def jetties(f):
    J = f.get("encorbellement") or []
    J = sorted([J] if isinstance(J, dict) else J, key=lambda j: j["z"])
    return [j for j in J if f["z0"] + 0.5 < j["z"] < f["z1"] - 0.5 and j.get("saillie", 0) > 0.03]


def raised(f):
    """La façade commence-t-elle loin du sol ? Demandé par la fiche (`pied`) ou trouvé par `facade.build_all`."""
    return f.get("pied") is False or "_pied" in f or bool(f.get("_haut"))


def storeys(f, J=None):
    """[(façade d'un étage, encorbellement qui le porte ou None), ...], de bas en haut. J : autres coupures que celles de la fiche."""
    J = jetties(f) if J is None else J
    if not J:
        return [(f, None)]
    out, adv = [], 0.0
    cuts = [-1e9, *[j["z"] for j in J], 1e9]
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        adv += J[i - 1]["saillie"] if i else 0.0
        g = {k: v for k, v in f.items() if k not in ("encorbellement", "cornice", "top", "quoins")}
        mid = lambda x: x["z"] + x.get("h", 0.0) / 2  # noqa: E731
        for k in ("openings", "balconies", "oriel", "signs"):
            g[k] = [x for x in f.get(k, []) if lo <= (x["z"] + 0.3 if k == "balconies" else mid(x)) < hi]
        g["extras"] = []
        for x in f.get("extras", []):
            if x["kind"] in ("descente", "gouttiere", "chaine_angle", "vigne", "lierre", "refends", "bossages") and x.get("h", 9) > 1:  # éléments hauts : coupés à l'étage
                a, b = max(x["z"], lo + 0.12), min(x["z"] + x["h"] if "h" in x else 1e9, hi - 0.3)
                if b - a > 0.3 and x["z"] < hi:
                    g["extras"].append({**x, "z": a, "h": b - a} if b < 1e8 else {k: v for k, v in {**x, "z": a}.items() if k != "h"})
            elif lo <= x["z"] + min(x.get("h", 0.0), 1.0) / 2 < hi:
                g["extras"].append(x)
        for k in ("zones", "bands"):
            g[k] = []
            for x in f.get(k, []):
                a, b = max(x["z"], lo), min(x["z"] + x["h"], hi)
                if b - a > (0.02 if k == "zones" else 0.6 * x["h"]):
                    g[k].append({**x, "z": a, "h": b - a})
        if f.get("timber"):
            g["timber"] = {**f["timber"], "members": [m for m in f["timber"]["members"] if lo <= (m[1] + m[3]) / 2 < hi]}
            if not g["timber"]["members"]:
                del g["timber"]
        q = f.get("quoins")
        if q:
            a, b = max(q.get("z0", f["z0"]), lo), min(q.get("z1", f["z1"]), hi)
            if b - a > 0.4:
                g["quoins"] = {**q, "z0": a, "z1": b}
        band = box(-9, max(lo, -900), 999, min(hi, 900))
        g["plaques"] = [{**x, "poly": np.asarray(p.exterior.coords)[:-1].tolist()} for x in f.get("plaques", []) for p in polys(poly(x["poly"]).intersection(band))]
        g["setback"] = (f.get("setback") or 0.0) - adv
        if i:
            g["z0"], g["_sol"] = lo, f["z0"]
        if i + 1 < len(cuts) - 1:
            g["z1"] = hi
        else:
            g.update({k: f[k] for k in ("cornice", "top") if f.get(k)})
        out.append((g, J[i - 1] if i else None))
    return out


def jetty(G, f, L, j, back, ends):
    """Dessous, poutre et abouts de solives d'un étage en avant, joues comprises. Repère : le mur de l'étage."""
    s, z = j["saillie"], f["z0"]
    e0, e1 = (ends[0] or 0.0), (ends[1] or 0.0)
    b = j.get("poutre", {})
    wood = (b or {}).get("color") or (f.get("timber") or {}).get("color") or "#54402f"
    m, c = O.matter(f["wall"]["material"]), f["wall"]["color"]
    y = s + 0.06  # le dessous passe un peu derrière le mur d'en bas, qui peut être bombé
    G.quads([[(y * e0, z, -y), (L - y * e1, z, -y), (L, z, 0), (0, z, 0)]], "bois_brut", shade(wood, 1.15), lm=True)
    for u, e, side in ((0.0, ends[0], -1), (L, ends[1], 1)):
        if e is None:  # joue entre le nu de l'étage et la ligne a-b
            top = O.top_at(f, u)
            q = [(u, z, back - 0.06), (u, z, 0), (u, top, 0), (u, top, back - 0.06)]
            G.quads([q if side < 0 else q[::-1]], m, c, lm=True)
    if b is not False and b is not None:
        h, w = b.get("h", 0.2), 0.022
        prof = [(0, 0), (w, 0.006), (w, h - 0.02), (0.006, h)]
        O.run(G, 0, L, z, [(0, 0), *prof[1:]], "bois_colombage", wood, end0=ends[0], end1=ends[1], step=1.5)
    if j.get("consoles") and s > 0.25:  # quart-de-rond de bois ou de pierre à chaque bout
        st = j["consoles"] if isinstance(j["consoles"], dict) else {}
        for u in (0.13, L - 0.13):
            O.corbel(G, u, z - 0.002, st.get("w", 0.2), st.get("h", 1.05 * s), -s, -0.05, st.get("material", "bois_colombage"), st.get("color") or wood)
    k = j.get("abouts", True)
    if not k:
        return
    k = k if isinstance(k, dict) else {}
    p, w, h = k.get("pas", 0.72), k.get("w", 0.16), k.get("h", 0.18)
    col = k.get("color") or wood
    n = max(2, round((L - 0.3) / p) + 1)
    for i in range(n):  # solives : nez arrondi, écartement et teinte un peu irréguliers
        r = [h01(G.seed, "solive", i, t) for t in range(3)]
        u = 0.15 + (L - 0.3) * i / (n - 1) + (0 if i in (0, n - 1) else (r[0] - 0.5) * 0.12)
        a, e, t = u - w / 2, u + w / 2, shade(col, 0.85 + 0.3 * r[1])
        end = -0.015 - 0.02 * r[2]
        nose = min(0.09, 0.4 * s)
        x = [(-y, z - h), (end - nose, z - h), *([(end - nose * 0.3, z - 0.72 * h), (end, z - 0.35 * h)] if G.lod == 0 else []), (end, z)]
        G.skin([[(a, y, d), (e, y, d)] for d, y in x], "bois_colombage", t, 45)
        for v, o in ((a, 1), (e, -1)):
            G.poly([(v, y, d) for d, y in (x + [(-y, z)])[::o]], "bois_colombage", shade(t, 0.92))


# --------------------------------------------------------------------------- plaques, taches et fissures

def poly(p):
    g = Polygon(np.asarray(p, "f8"))
    return g if g.is_valid else g.buffer(0)


def polys(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g] if g.area > 1e-5 else []
    return [q for h in getattr(g, "geoms", []) for q in polys(h)]


class Noise:
    """Bruit lisse à deux dimensions, sans répétition visible."""

    def __init__(self, seed):
        self.t = np.random.default_rng(seed % 2**32).random((97, 89)) * 2 - 1

    def __call__(self, x, y, scale, k=0):
        x, y = np.asarray(x) / scale + 13.7 * k + 40.3, np.asarray(y) / scale + 7.9 * k + 31.1
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        a, b = x - i, y - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        t = lambda p, q: self.t[(i + p) % 97, (j + q) % 89]  # noqa: E731
        return (t(0, 0) * (1 - a) + t(1, 0) * a) * (1 - b) + (t(0, 1) * (1 - a) + t(1, 1) * a) * b


def ragged(ring, noise, step, amp):
    """Contour subdivisé et cassé irrégulièrement, comme un bord d'enduit tombé."""
    p = np.asarray(ring, "f8")
    q = np.roll(p, -1, 0)
    out = []
    for a, b in zip(p, q):
        n = max(1, int(np.hypot(*(b - a)) / step))
        t = np.arange(n) / n
        out.append(a + (b - a) * t[:, None])
    r = np.concatenate(out)
    if len(r) < 3:
        return p
    if amp:  # angles du tracé à peine adoucis, puis dents de 1 à 5 cm
        r = 0.6 * r + 0.2 * (np.roll(r, 1, 0) + np.roll(r, -1, 0))
    n = O.offset(r, 1.0) - r
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    w = 0.04 * noise(r[:, 0], r[:, 1], 0.43, 1) + 0.045 * noise(r[:, 0], r[:, 1], 0.17, 2) + 0.03 * noise(r[:, 0], r[:, 1], 0.07, 3)
    return r + n * (w * amp)[:, None]


class Patch:
    """Plaque : un contour ébréché et, le long de ce contour, la largeur du fondu (w), la netteté du bord (k, nulle sur les trois
    quarts du tour), l'épaisseur de la cassure (e) et la largeur sur laquelle elle s'efface (t)."""

    def __init__(self, g, n, key, tint, creux, bare, soft=False):
        self.g, self.tint, self.creux, self.bare = g, np.array(tint), creux, bare
        P = np.asarray(shapely.geometry.polygon.orient(g).exterior.coords)
        self.ring, self.s = LineString(P), np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        x, z, size = *P.T, math.sqrt(g.area)
        self.w = np.minimum(np.clip(0.24 + 0.26 * n(x, z, 1.1, 21), 0.1, 0.4), 0.8 * size)
        v = n(x, z, 0.8, 22) + 0.5 * n(x, z, 0.3, 23)
        q = np.quantile(v, 0.68 + 0.1 * key)  # de 22 à 32 % du tour
        k = np.zeros(len(P)) if soft or size < 0.3 and not bare else np.clip((v - q) / max(0.3 * (v.max() - q), 1e-6), 0, 1)
        self.n, self.lip = n, np.minimum(0.17 + 0.08 * n(x, z, 0.5, 24), 0.35 * size)
        self.sharpen(k * k * (3 - 2 * k))
        shapely.prepare(self.g)

    def sharpen(self, k):
        c = self.creux
        self.k, self.e, self.t = k, k * (min(max(2 * abs(c), 0.005), 0.015) * (1 if c > 0 else -1) if c else 0), self.lip * np.sqrt(k)

    def near(self, X):
        """Distance au contour, positive dedans, et abscisse le long du contour."""
        p = shapely.points(X)
        d = shapely.distance(self.ring, p)
        return np.where(shapely.contains(self.g, p), d, -d), shapely.line_locate_point(self.ring, p)

    def mask(self, X, inside=False, sharp=True):
        """Part de la plaque dans la teinte en X. inside : un point du contour appartient à la plaque, et non au mur."""
        x0, z0, x1, z1 = self.g.bounds
        m, j = np.zeros(len(X)), np.flatnonzero((X[:, 0] > x0 - 0.3) & (X[:, 0] < x1 + 0.3) & (X[:, 1] > z0 - 0.3) & (X[:, 1] < z1 + 0.3))
        if len(j):
            x = X[j]
            s, l = self.near(x)
            w, k = np.interp(l, self.s, self.w), np.interp(l, self.s, self.k) * sharp
            half = 0.12 if self.bare else 0.5  # mur à nu : un reste de chaux pâlit la brique, la brique ne rougit pas l'enduit
            v = np.clip(half + s / w + (0.18 if self.bare else 0.35) * (1 - k) * self.n(x[:, 0], x[:, 1], 0.27, 25), 0, 1)
            v = v * v * (3 - 2 * v)
            m[j] = np.where((s > 1e-4) | inside, 1 - (1 - v) * (1 - k), v * (1 - k))
        return m

    def relief(self, X, q):
        """Retrait du fond aux points X de la partie visible q : la cassure au bord net, puis le fond d'un mur mis à nu."""
        s, l = self.near(X)
        x = shapely.distance(q.boundary, shapely.points(X))
        t = np.maximum(np.interp(l, self.s, self.t), 1e-6) if not self.bare else 0.2
        h = np.interp(l, self.s, self.e) * np.clip(1 - np.maximum(s, 0) / t, 0, 1)
        if self.bare:
            v = np.clip(x / 0.22, 0, 1)
            h = np.where(np.abs(h) > abs(self.creux) * v, h, self.creux * v * v * (3 - 2 * v))
        return np.where((x < 1e-6) & (np.abs(s) > 1e-4), 0, h)  # contre une baie ou au bout du fondu : à fleur

    def chips(self):
        """Creux au pied des bords nets, en croissants."""
        P, k = np.asarray(self.ring.coords)[:-1], self.k[:-1]
        if not (k > 0).any() or (k > 0).all():
            return Polygon()
        r = int(np.flatnonzero(k == 0)[0])
        P, k, t = np.roll(P, -r, 0), np.roll(k, -r), np.roll(self.t[:-1], -r)
        n = O.offset(P, 1.0) - P
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        out, i = [], 1
        while i < len(P):
            if k[i] > 0:
                j = i
                while j < len(P) and k[j] > 0:
                    j += 1
                a = np.arange(i - 1, j + 1) % len(P)
                out += polys(shapely.make_valid(Polygon(np.concatenate([P[a], (P[a] + n[a] * t[a, None])[-2:0:-1]]))))
                i = j
            i += 1
        return unary_union(out).intersection(self.g) if out else Polygon()


class Wear:
    """Usure d'une façade. La teinte du mur est un champ continu (`colour`) : salissure, coulures, reprises d'enduit fondues l'une dans
    l'autre. `region` le peint sur des mailles serrées là où il change ; seuls les bords nets et les fissures ont du relief."""

    def __init__(self, G, f, L, bays, top):
        self.k = float(f.get("usure") or 0.0)
        self.strip = L / math.ceil(L / pitch(f["_rayon"], G.lod)) if f.get("_rayon") else 0  # largeur des facettes d'un mur courbe
        self.whole = set()  # surfaces d'un seul tenant : elles se plient sans être recoupées
        self.G, self.f, self.L, self.sol = G, f, L, f.get("_sol", f["z0"])
        self.n = Noise(G.seed)
        self.upper = "_sol" in f or raised(f)  # loin du sol : ni remontée humide ni éclaboussures
        self.z1, self.top = f["z1"], top
        self.bays, self.P = bays, []
        self.solid = unary_union([poly(b.outer() if b.s else b.path) for b in bays]) if bays else Polygon()
        self.runs = self.streaks(f, bays) if self.k > 0 and G.lod == 0 else np.zeros((0, 5))

    def streaks(self, f, bays):
        """Coulures : (u, demi-largeur, z haut, longueur, force) sous les appuis, les bandeaux et l'égout, le long des descentes."""
        out, h = [], lambda *q: h01(self.G.seed, "coulure", *q)

        def drip(u, z, a, *q):  # a : 0 à 1, longueur et force
            if 0.02 < u < self.L - 0.02:
                out.append((u, 0.03 + 0.06 * h(*q, 1), z, (0.3 + 1.6 * a * a) * (0.7 + 0.5 * self.k), 0.45 + 0.6 * h(*q, 2)))
        for b in bays:
            if not self.upper and b.zb < self.sol + 0.6 or b.t in ("porte", "porte_cochere", "passage"):
                continue
            z = b.zb - (b.sill_h if b.has_sill else 0.03 if b.s else 0.05)
            for i, u in enumerate((b.ul - 0.04, b.ur + 0.04, b.ul + b.w * h(b.u, b.zb, 9))):
                a = h(b.u, b.zb, i)
                if a > (0.2 if i < 2 else 0.45):
                    drip(u, z, a, b.u, b.zb, i)
        for q in f.get("bands", []):
            u0, w = q.get("u", 0.0), q.get("w", self.L)
            for i in range(int(w / 0.55) + 1):
                a = h("b", q["z"], i)
                if a > 0.4:
                    drip(u0 + w * (i + h("b", q["z"], i, 3)) / (int(w / 0.55) + 1), q["z"], 0.8 * a, "b", q["z"], i)
        for i in range(int(self.L / 0.6)):  # sous la gouttière ou la rive
            u, a = self.L * (i + h("e", i, 3)) / int(self.L / 0.6), h("e", i)
            if a > 0.5:
                drip(u, O.top_at(f, u) - (f.get("cornice") or {}).get("h", 0.0), a, "e", i)
        for x in f.get("extras", []):
            if x["kind"].startswith("descente"):
                for i in range(3):
                    a = h("d", x["u"], i)
                    out.append((x["u"] + (a - 0.5) * 0.34, 0.07 + 0.09 * a, self.sol + 0.5 + 0.8 * (self.z1 - self.sol) * h("z", x["u"], i), 1.2 + 2.2 * h("l", x["u"], i), 0.3 + 0.5 * a))
        return np.array(out).reshape(-1, 5)

    def damp(self, u):
        """Hauteur de la remontée humide au-dessus du sol."""
        return (0.4 + 0.4 * self.k) * np.maximum(1 + self.fade(u) * (0.9 * self.n(u, 0 * u, 1.9, 4) + 0.5 * self.n(u, 0 * u, 0.6, 5)) + 0.2 * self.n(u, 0 * u, 0.25, 6), 0.15)

    def fade(self, u):
        """Le tirage s'efface aux bouts du mur : deux façades dans le prolongement l'une de l'autre se raccordent sans saut."""
        return np.clip(np.minimum(u, self.L - u) / 0.7, 0, 1)

    def field(self, u, z):
        """Salissure en un point : négatif, lavé ; positif, taché."""
        n = self.n
        v = self.fade(u) * (0.34 * n(u, z * 0.8, 2.6, 0) + 0.24 * n(u, z, 1.05, 7) + 0.09 * n(u, z * 0.7, 0.42, 8))
        if not self.upper:
            t = (z - self.sol) / self.damp(u)
            v = v + 0.95 * np.clip(1.35 - t, 0, 1) ** 1.3
        v = v + 0.3 * np.clip(1 - (self.z1 - z) / (0.5 + 0.3 * n(u, 0 * u, 1.1, 9)), 0, 1)
        for c, w, zt, l, a in self.runs:
            j = np.flatnonzero((np.abs(u - c) < 4 * w + 0.03) & (z < zt + 0.02) & (z > zt - l))
            if len(j):
                t = (zt - z[j]) / l
                x = (u[j] - c - 0.03 * n(0 * t + c, z[j], 0.5, 10)) / (w * (1 + 0.6 * t))
                v[j] += a * np.clip(1 - t, 0, 1) ** 0.7 * np.exp(-x * x)
        return v

    def colour(self, X, tint, own=None, marks=True, sharp=True):
        """Teinte (N,3) aux points X (N,2) d'un mur de teinte `tint`. own : plaque à laquelle appartiennent les points de son contour."""
        c = np.tile(rgb(tint), (len(X), 1))
        for p in self.P[::-1] if marks else ():  # la première de la fiche passe devant
            c += (p.tint - c) * p.mask(X, p is own, sharp)[:, None]
        if not self.k:
            return c
        v, k = self.field(*X.T)[:, None], 0.6 + 0.4 * self.k
        c = np.clip(c * (1 - 0.36 * k * v), 0, 1)
        return c + (rgb(DAMP) - c) * np.clip(0.5 * k * (v - 0.05), 0, 0.6)

    def quilt(self, g, colour):
        """Triangles (M,3,2) du polygone g : mailles serrées là où la teinte `colour` change, larges ailleurs, sommets partagés."""
        fine = self.G.lod == 0
        step = 0.04 if fine else 0.16
        hu, hz = self.strip or 16 * step, 16 * step
        nu = 2 ** min(max(round(math.log2(hu / step)), 0), 4)
        x0, z0, x1, z1 = g.bounds
        i, j = np.arange(math.floor(x0 / hu + 1e-9), math.ceil(x1 / hu - 1e-9)), np.arange(math.floor(z0 / hz + 1e-9), math.ceil(z1 / hz - 1e-9))
        U, Z = (i[0] + np.arange(len(i) * nu + 1) / nu) * hu, (j[0] + np.arange(len(j) * 16 + 1) / 16) * hz
        R = colour(np.stack(np.meshgrid(U, Z), -1).reshape(-1, 2)).reshape(len(Z), len(U), 3)
        start = np.array([(a * nu, b * 16, nu, 16) for a in range(len(i)) for b in range(len(j))])
        at = lambda C: shapely.box(U[C[:, 0]], Z[C[:, 1]], U[C[:, 0] + C[:, 2]], Z[C[:, 1] + C[:, 3]])  # noqa: E731
        shapely.prepare(g)
        start = start[shapely.intersects(g, at(start))]
        tol, limit = (0.018, 60 + 22 * g.area ** 0.8 + 8 * sum(p.ring.length for p in self.P if p.ring.intersects(g))) if fine else (0.07, 4 + g.area)
        while True:  # la finesse s'ajuste au nombre de mailles permis
            C = divide(start, R, tol)
            C = C[shapely.intersects(g, at(C))]
            if len(C) <= limit or tol > 0.3:
                break
            tol *= 1.25
        box_, col, row = at(C), {}, {}
        full = shapely.covers(g, box_)
        for a, b, l, h in C.tolist():
            for x in (a, a + l):
                for z in (b, b + h):
                    col.setdefault(x, set()).add(z)
                    row.setdefault(z, set()).add(x)
        col, row = ({k: sorted(v) for k, v in d.items()} for d in (col, row))
        between = lambda v, a, b: v[bisect_right(v, a):bisect_left(v, b)]  # noqa: E731
        out, part = [], []
        for (a, b, l, h), whole in zip(C.tolist(), full):
            c, d = a + l, b + h
            r = [(a, b), *((x, b) for x in between(row[b], a, c)), (c, b), *((c, z) for z in between(col[c], b, d)),
                 (c, d), *((x, d) for x in between(row[d], a, c)[::-1]), (a, d), *((a, z) for z in between(col[a], b, d)[::-1])]
            ends = ((a, b), (c, b), (c, d), (a, d))
            if not whole:
                part.append(Polygon([(U[x], Z[z]) for x, z in r]))
            elif len(r) > 4:  # sommets des mailles voisines sur les côtés : éventail depuis l'un d'eux, seul sur son côté, ou depuis le centre
                n, q = len(r), [(U[x], Z[z]) for x, z in r]
                v = next((i for i in range(n) if r[i] not in ends and r[i - 1] in ends and r[(i + 1) % n] in ends), None)
                if v is None:
                    m = ((U[a] + U[c]) / 2, (Z[b] + Z[d]) / 2)
                    out += [(x, y, m) for x, y in zip(q, q[1:] + q[:1])]
                else:
                    q = q[v:] + q[:v]
                    out += [(q[0], x, y) for x, y in zip(q[1:], q[2:])]
            else:
                p = [(U[x], Z[z]) for x, z in r]
                k = np.abs(R[b, a] - R[d, c]).sum() > np.abs(R[b, c] - R[d, a]).sum()  # diagonale le long de la teinte
                out += [(p[0], p[1], p[3]), (p[1], p[2], p[3])] if k else [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
        return np.concatenate([np.array(out).reshape(-1, 3, 2), mesh(shapely.intersection(g, part))]) if part else np.array(out).reshape(-1, 3, 2)

    def region(self, g, d, mat, tint, own=None, marks=True, turn=False, ends=(None, None)):
        """Peint le polygone g (trous compris) à la saillie d. own : plaque dont g est l'intérieur ; ends : onglets d'un relief qui file
        jusqu'à l'arête."""
        T = self.quilt(g, lambda X: self.colour(X, tint, own, marks, False)) if g.area > 1e-5 else ()
        if not len(T):
            return
        X, i = np.unique(T.reshape(-1, 2).round(7), axis=0, return_inverse=True)
        i = i.reshape(-1, 3)
        C, D = self.colour(X, tint, own, marks)[i], np.full(T.shape[:2], float(d))
        if own is not None and self.G.lod == 0:
            D -= own.relief(X, g)[i]
        uv = T[..., ::-1] if turn else T.copy()
        if d and (ends[0] or ends[1]):
            u = T[..., 0]
            T[..., 0] = u + np.where(u < 1e-4, -d * (ends[0] or 0), np.where(u > self.L - 1e-4, d * (ends[1] or 0), 0))
        self.whole.add(len(self.G.m.P))
        self.G.tris(np.concatenate([T, D[..., None]], -1), uv, mat, C, lm=True)

    def frayed(self, g, step, amp=1.0):
        """Polygones au bord ébréché."""
        amp = amp if self.G.lod == 0 else 0
        return [q for p in polys(g) for q in polys(shapely.make_valid(Polygon(ragged(np.asarray(shapely.geometry.polygon.orient(p).exterior.coords)[:-1], self.n, step, amp))))]

    def patches(self):
        """Plaques de la fiche. Une petite reprise d'enduit isolée sur deux ou trois est laissée de côté : le mur est fait de grandes masses."""
        fine = self.G.lod == 0
        lo, hi = np.array([0.0, self.f["z0"]]), np.array([self.L, self.z1])
        for i, x in enumerate(self.f.get("plaques", [])):
            m, c = PATCH.get(x.get("material", "enduit_ancien"), (O.matter(x.get("material", "enduit_ancien")), "#b9a98f"))
            p = np.asarray(x["poly"], "f8")
            p = np.where(p < lo + 0.06, p - 0.6, np.where(p > hi - 0.06, p + 0.6, p))  # une plaque qui touche le bord du mur le dépasse
            g, bare = poly(p), not m.startswith("enduit")
            for j, q in enumerate(self.frayed(g, max(0.05, g.length / 150) if fine else max(0.35, g.length / 20))):
                key = h01(self.G.seed, "plaque", i, j)
                if q.area > 0.004 and (bare or q.area > 0.25 or key < 0.4):
                    t = Patch(q, self.n, key, rgb(x.get("color") or c), x.get("creux", 0.015), bare, not fine)
                    t.mat = m
                    yield t

    def cracks(self):
        """Fissures fines : elles partent des angles de baies ou des rives et cheminent en se ramifiant."""
        if self.k < 0.15 or self.G.lod:
            return []
        h, out = lambda *q: h01(self.G.seed, "fissure", *q), []
        area = self.L * (self.z1 - self.f["z0"])
        n = int(round(self.k * area / 16 + h("n") * 1.4))
        ok = [b for b in self.bays if b.t in ("fenetre", "porte", "vitrine", "porte_fenetre", "porte_cochere")]
        for i in range(n):
            if ok and h(i, 0) < 0.72:
                b = ok[int(h(i, 1) * len(ok)) % len(ok)]
                s, v = (1 if h(i, 2) > 0.5 else -1), (1 if h(i, 3) > 0.4 or b.zb < self.f["z0"] + 0.5 else -1)
                p = np.array([(b.ur + b.wr if s > 0 else b.ul - b.wl) - s * 0.01, b.top if v > 0 else b.zb - 0.1])
                a = math.atan2(v * (0.7 + 1.1 * h(i, 4)), s * (0.25 + 0.6 * h(i, 5)))
            else:
                p, a = np.array([self.L * h(i, 6), self.f["z0"] + (self.z1 - self.f["z0"]) * (0.3 + 0.65 * h(i, 7))]), -math.pi / 2 + (h(i, 8) - 0.5) * 1.1
            out += self.walk(p, a, 0.5 + 1.7 * h(i, 9), 0.003 + 0.003 * self.k, (i,))
        g = unary_union(out) if out else Polygon()
        g = g.intersection(box(0.05, self.f["z0"] - 0.1, self.L - 0.05, self.z1 - 0.05))
        return polys(g.difference(self.solid.buffer(0.004)))

    def walk(self, p, a, length, w, key, depth=0):
        P, s, i, out = [p], 0.0, 0, []
        while s < length and i < 30:
            k = [h01(self.G.seed, "pas", *key, i, j) for j in range(3)]
            a2 = a + (k[0] - 0.5) * 1.5
            l = 0.05 + 0.11 * k[1]
            p = p + l * np.array([math.cos(a2), math.sin(a2)])
            P.append(p)
            s, i = s + l, i + 1
            if depth == 0 and k[2] > 0.9 and s < 0.8 * length:
                out += self.walk(p, a + (0.7 if k[0] > 0.5 else -0.7), 0.4 * (length - s), 0.7 * w, (*key, i), 1)
        P = np.array(P)
        if len(P) < 3:
            return out
        t = np.linspace(1, 0.15, len(P))[:, None] * w / 2
        n = O.offset(P, 1.0, False) - P
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return out + polys(poly(np.concatenate([P + n * t, (P - n * t)[::-1]])))

    def prepare(self, W):
        """Surfaces à peindre à part, coupées à ce qui se voit du mur (pignon, égout et baies déduits) : murs mis à nu, creux au pied
        des bords nets, fissures."""
        self.P, self.open, self.C = list(self.patches()), [], []
        for i, p in enumerate(self.P):  # une cassure entre deux zones de même teinte, ou sous une autre plaque, ne ferait qu'un trait
            X, c = np.asarray(p.ring.coords), np.tile(rgb(W.z[0][2]), (len(p.k), 1))
            for q in self.P[:i:-1]:
                c += (q.tint - c) * q.mask(X)[:, None]
            hid = np.max([q.mask(X) for q in self.P[:i]], 0) if i else 0
            gap = np.clip((np.abs(p.tint - c).mean(1) - 0.04) / 0.08, 0, 1) if not p.bare else 1
            p.sharpen(p.k * gap * np.clip(1 - 1.5 * hid, 0, 1))
        wall, taken = box(0.012, self.f["z0"] - 0.24, self.L - 0.012, self.z1 - 0.004), [self.solid.buffer(0.018)]
        for p in self.P:
            g = p.g if p.bare else p.chips()
            g = g.intersection(wall).difference(unary_union(taken))
            taken.append(p.g)
            for d, r in W.levels():
                for q in polys(g.intersection(r)):
                    x = q.representative_point()
                    m, c = W.z[W.label(x.x, x.y) or 0][1:3]
                    if q.area > 1e-3 and m.startswith(MASONRY):
                        self.open.append((shapely.geometry.polygon.orient(q), d, p, p.mat if p.bare else m, m, c))
        lost = unary_union([q[0] for q in self.open]) if self.open else Polygon()
        cracks = unary_union(self.cracks()).difference(lost)
        for d, r in W.levels():
            for p in polys(cracks.intersection(r)):
                q = p.representative_point()
                m, c = W.z[W.label(q.x, q.y) or 0][1:3]
                if m.startswith(MASONRY):
                    self.C.append((p, r, d, m, c))
        self.cut = unary_union([lost, *(q[0] for q in self.C)])

    def finish(self, W):
        """Murs mis à nu et bords cassés, fond des fissures."""
        G = self.G
        for q, d, p, m, mw, c in self.open:
            self.region(q, d, m, c, p)
            if G.lod:
                continue
            for r in (q.exterior, *q.interiors):  # tranche de l'enduit, là où le bord a une épaisseur
                X = np.asarray(r.coords)
                h = p.relief(X, q)
                a, b, e = np.c_[X, np.full(len(X), d)], np.c_[X, d - h], np.abs(h)
                j = np.flatnonzero(np.maximum(e[:-1], e[1:]) > 3e-4)
                G.quads(np.stack([a[j], a[j + 1], b[j + 1], b[j]], 1), mw, shade(c, 1.03))
        for p, r, d, m, c in self.C:  # fond débordant : on ne voit jamais à travers ; mais jamais hors du mur
            x = p.representative_point()
            c = self.colour(np.array([[x.x, x.y]]), c)[0] * 0.4
            for q in polys(p.buffer(0.012, quad_segs=1, join_style="mitre", mitre_limit=1.5).simplify(0.004).intersection(r)):
                q = shapely.geometry.polygon.orient(q)
                G.poly(np.asarray(q.exterior.coords)[:-1], m, c, d=d - 0.0055)


def area(T):
    """Double de l'aire signée des triangles (M,3,2)."""
    return (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])


def mesh(G):
    """Polygones shapely -> triangles (M,3,2) en sens direct."""
    out = [np.zeros((0, 3, 2))]
    for p in (q for g in G for q in polys(g)):
        v, t = triangulate([np.asarray(r.coords)[:-1] for r in (p.exterior, *p.interiors)])
        out.append(v[t])
    T = np.concatenate(out)
    a = area(T)
    T[a < 0] = T[a < 0][:, ::-1]
    return T[np.abs(a) > 1e-8]


def divide(C, R, tol):
    """Mailles (colonne, ligne, largeur, hauteur) du quadrillage de teintes R, coupées en deux dans le sens où la teinte varie le plus
    tant que leurs quatre coins ne la rendent pas à `tol` près."""
    out, todo = [np.zeros((0, 4), int)], C
    while len(todo):
        more = []
        for a, b in np.unique(todo[:, 2:], axis=0).tolist():
            c = todo[(todo[:, 2] == a) & (todo[:, 3] == b)]
            V = R[c[:, 1, None, None] + np.arange(b + 1)[:, None], c[:, 0, None, None] + np.arange(a + 1)]
            s, t = (np.arange(a + 1) / a)[:, None], (np.arange(b + 1) / b)[:, None, None]
            u, v = V[:, :, :1] * (1 - s) + V[:, :, -1:] * s, V[:, :1] * (1 - t) + V[:, -1:] * t
            e = lambda q: np.abs(V - q).mean(-1).max((1, 2))  # noqa: E731
            cut, eu, ev = e(u[:, :1] * (1 - t) + u[:, -1:] * t) > tol, e(u), e(v)
            x = cut & (a > 1) & ((eu * min(1, 2 * a / b) >= ev * min(1, 2 * b / a)) | (b <= 2))  # pas de maille trop effilée
            y = cut & ~x & (b > 2)
            out.append(c[~x & ~y])
            if x.any():
                more += [np.c_[c[x, :2], np.full((x.sum(), 1), a // 2), c[x, 3:]], np.c_[c[x, 0] + a // 2, c[x, 1], np.full(x.sum(), a - a // 2), c[x, 3]]]
            if y.any():
                more += [np.c_[c[y, :3], np.full((y.sum(), 1), b // 2)], np.c_[c[y, 0], c[y, 1] + b // 2, c[y, 2], np.full(y.sum(), b - b // 2)]]
        todo = np.concatenate(more) if more else ()
    return np.concatenate(out)


def even(m, first):
    """UV d'une même largeur pour tous les lots ajoutés depuis `first` : le module des toits et `Shape` les mettent bout à bout."""
    if any(u.shape[-1] > 2 for u in m.UV[first:]):
        for i in range(first, len(m.UV)):
            if m.UV[i].shape[-1] == 2:
                m.UV[i] = np.concatenate([m.UV[i], np.repeat(m.T[i][:, None], 3, 1)], -1)


# --------------------------------------------------------------------------- déformation

def arc(a, b, bow):
    """Arc de cercle de corde a-b et de flèche bow vers la rue -> (rayon, demi-angle, longueur développée)."""
    c = math.dist(a, b)
    s = max(abs(bow), 1e-6)
    R = (c * c / 4 + s * s) / (2 * s)
    h = math.asin(min(1.0, c / 2 / R))
    h = math.pi - h if s > c / 2 else h
    return R, h, 2 * R * h


def length(f):
    """Longueur d'une façade, développée si le mur est arrondi : c'est là que se mesurent les u."""
    return arc(f["a"], f["b"], f["arrondi"])[2] if f.get("arrondi") else math.dist(f["a"], f["b"])


def flat(f):
    """Façade arrondie mise à plat : même départ, même direction, longueur développée."""
    if not f.get("arrondi"):
        return f
    a, b = np.array(f["a"], "f8"), np.array(f["b"], "f8")
    return {**f, "b": (a + (b - a) / math.dist(a, b) * length(f)).tolist(), "_rayon": arc(a, b, f["arrondi"])[0]}


def pitch(R, lod):
    """Largeur des facettes d'un mur courbe de rayon R."""
    return min(0.5, math.sqrt(8 * R * 0.004)) if lod == 0 else min(1.0, math.sqrt(8 * R * 0.03))


def tangents(f):
    """Directions du mur à ses deux bouts."""
    a, b = np.array(f["a"], "f8"), np.array(f["b"], "f8")
    t = (b - a) / math.dist(a, b)
    if not f.get("arrondi"):
        return t, t
    h = arc(a, b, f["arrondi"])[1] * (1 if f["arrondi"] > 0 else -1)
    rot = lambda x: np.array([t[0] * math.cos(x) - t[1] * math.sin(x), t[0] * math.sin(x) + t[1] * math.cos(x)])  # noqa: E731
    return rot(-h), rot(h)


FAR = 0.5  # au-delà de cette saillie, plus de bombement : le garde-corps d'un balcon reste droit


class Shape:
    """Déformation d'une façade une fois dessinée. F : son repère à plat, L : sa longueur développée.
    bent : plan courbe seul ; sinon bombement et arêtes adoucies de l'usure."""

    def __init__(self, f, F, L, seed=0, ends=(None, None), soft=(0, 0), lod=0, bent=False):
        k = 0.0 if bent else float(f.get("usure") or 0.0)
        self.f, self.F, self.L, self.lod = f, F, L, lod
        self.arc = arc(f["a"], f["b"], f["arrondi"]) if bent else None
        self.pitch = pitch(self.arc[0], lod) if self.arc else 0
        self.sign = 1 if (f.get("arrondi") or 0) >= 0 else -1
        n = Noise(seed + 5)
        self.bow = 0.0 if k < 0.1 or L < 2 or f.get("oriel") else 0.008 + 0.022 * k
        g = np.linspace(0, L, max(3, int(L / 0.6) + 1))
        w = np.clip(np.minimum(g, L - g) / min(1.5, L / 3), 0, 1)  # nul aux bouts : pas de jour contre la maison voisine
        self.gu, self.fu = g, (n(g, 0 * g, 3.1, 1) + 0.35 * n(g, 0 * g, 1.3, 2)) * w * w * (3 - 2 * w)
        z = np.arange(f["z0"] - 0.6, f["z1"] + 1.6, 0.6)
        self.gz, self.fz = z, (0.9 * np.sin(np.clip((z - f["z0"]) / max(f["z1"] - f["z0"], 1), 0, 1) * math.pi) + 0.6 * n(z, 0 * z, 2.4, 3)) * np.clip((f["z1"] - z) / 0.8, 0, 1)
        self.gw, self.ww = g, w
        self.soft = [(e, s) if e is not None and e > 0.12 and s > 0.004 else None for e, s in zip(ends, soft)]

    @property
    def idle(self):
        return not (self.arc or self.bow or any(self.soft))

    def lines(self):
        """Coupes à faire avant de plier : assez serrées pour que la courbe reste lisse. -> (u, z, u des arêtes)"""
        u, v, k = [], [], 2 if self.lod == 0 else 6
        if self.arc:
            n = max(2, math.ceil(self.L / self.pitch))
            u += np.linspace(0, self.L, n + 1)[1:-1].tolist()
        elif self.bow:
            u += self.gu[k:-1:k].tolist()
        for i, q in enumerate(self.soft):
            if q:
                r = q[1] * np.array([0.34, 0.67, 1.0])
                v += (r if i == 0 else self.L - r).tolist()
        return u, self.gz[k:-1:k].tolist() if self.bow else [], v

    def apply(self, m, first, tri, whole=()):
        """Plie tout ce qui a été ajouté à m depuis `first` (listes) et `tri` (triangles). whole : listes à ne pas recouper."""
        if self.idle or len(m.P) == first:
            return
        even(m, first)
        P, N, UV, T, LM, B = (np.concatenate(getattr(m, k)[first:]) for k in ("P", "N", "UV", "T", "LM", "B"))
        M = np.array(m.M[tri:], object)
        o = np.array([*self.F.a[:2], 0.0])
        R = np.stack([self.F.t, [0, 0, 1.0], self.F.n])
        P, N = (P - o) @ R.T, N @ R.T
        U, Z, V = self.lines()
        A = np.concatenate([P, N, UV], -1)
        own = np.arange(len(A))
        one = np.concatenate([np.full(len(p), i in whole) for i, p in enumerate(m.P[first:], first)])
        for ax, vals in ((2, V), (0, U), (1, Z)):
            if ax == 2:
                for v in vals:
                    A, own = slice_at(A, own, 0, v)
                continue
            x = A[..., ax]  # le bombement est si doux que les petites pièces n'ont pas à être coupées
            big = (np.ptp(x, 1) > (0.7 * self.pitch if self.arc else 3.2 if self.lod == 0 else 6.0)) & ~one[own]
            if not self.arc:  # un balcon ne suit pas le bombement du mur
                big &= A[..., 2].min(1) < FAR
            keep, kept, A, own = A[~big], own[~big], A[big], own[big]
            for v in vals:
                A, own = slice_at(A, own, ax, v)
            A, own = np.concatenate([keep, A]), np.concatenate([kept, own])
        P, N = self.bend(A[..., :3], A[..., 3:6])
        for k in ("P", "N", "UV", "T", "LM", "B"):
            del getattr(m, k)[first:]
        m.P.append(P @ R + o)
        m.N.append(N @ R)
        m.UV.append(A[..., 6:])
        m.T.append(A[..., 8:].mean(1) if A.shape[-1] > 8 else T[own])
        m.LM.append(LM[own])
        m.B.append(B[own])
        m.M[tri:] = M[own].tolist()

    def bend(self, P, N):
        u, z, d = P[..., 0], P[..., 1], P[..., 2]
        n = N
        if self.bow:
            f, g, w = np.interp(u, self.gu, self.fu), np.interp(z, self.gz, self.fz), np.interp(u, self.gw, self.ww)
            k = self.bow * np.clip((FAR - d) / 0.35, 0, 1)
            d = d + k * (f + g * w)
            su = k * (np.interp(u + 0.3, self.gu, self.fu) - np.interp(u - 0.3, self.gu, self.fu)) / 0.6
            sz = k * w * (np.interp(z + 0.3, self.gz, self.fz) - np.interp(z - 0.3, self.gz, self.fz)) / 0.6
            n = np.stack([n[..., 0] - su * n[..., 2], n[..., 1] - sz * n[..., 2], n[..., 2]], -1)
        x, y, a = u, d, np.zeros_like(u)
        for i, q in enumerate(self.soft):
            if not q:
                continue
            e, r = q
            v = np.clip(u if i == 0 else self.L - u, 0, r)
            k = v < r - 1e-9
            t = (r - v) / r * math.atan(e)  # demi-angle du coin, réparti sur l'arête
            c, s = r if i == 0 else self.L - r, -1 if i == 0 else 1
            x, y = np.where(k, c + s * (r / e + d) * np.sin(t), x), np.where(k, -r / e + (r / e + d) * np.cos(t), y)
            a = np.where(k, s * t, a)
        if self.arc:
            R, h, La = self.arc
            t = (x / La * 2 - 1) * h
            c = 2 * R * math.sin(h)
            if self.sign > 0:
                x, y = c / 2 + (R + y) * np.sin(t), -R * math.cos(h) + (R + y) * np.cos(t)
            else:
                x, y = c / 2 + (R - y) * np.sin(t), R * math.cos(h) - (R - y) * np.cos(t)
                t = -t
            a = a + t
        c, s = np.cos(a), np.sin(a)
        n = np.stack([n[..., 0] * c + n[..., 2] * s, n[..., 1], n[..., 2] * c - n[..., 0] * s], -1)
        return np.stack([x, z, y], -1), n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def slice_at(A, own, ax, v, eps=2e-4):
    """Coupe par le plan (axe ax = v) les triangles (M,3,K) qu'il traverse, tous attributs interpolés."""
    x = A[..., ax] - v
    x = np.where(np.abs(x) < eps, 0, x)
    k = (x.min(1) < 0) & (x.max(1) > 0)
    if not k.any():
        return A, own
    t, w, j = A[k], x[k], own[k]
    out, idx = [A[~k]], [own[~k]]
    z = (w == 0).any(1)
    if z.any():  # le plan passe par un sommet : deux morceaux
        q, y, i = t[z], w[z], j[z]
        o = ((y == 0).argmax(1)[:, None] + np.arange(3)) % 3
        q, y = np.take_along_axis(q, o[..., None], 1), np.take_along_axis(y, o, 1)
        p = q[:, 1] + (q[:, 2] - q[:, 1]) * (y[:, 1] / (y[:, 1] - y[:, 2]))[:, None]
        out += [np.stack([q[:, 0], q[:, 1], p], 1), np.stack([q[:, 0], p, q[:, 2]], 1)]
        idx += [i, i]
    if (~z).any():
        q, y, i = t[~z], w[~z], j[~z]
        s = y > 0
        a = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1))  # sommet seul de son côté
        o = (a[:, None] + np.arange(3)) % 3
        q, y = np.take_along_axis(q, o[..., None], 1), np.take_along_axis(y, o, 1)
        b = q[:, 0] + (q[:, 1] - q[:, 0]) * (y[:, 0] / (y[:, 0] - y[:, 1]))[:, None]
        c = q[:, 0] + (q[:, 2] - q[:, 0]) * (y[:, 0] / (y[:, 0] - y[:, 2]))[:, None]
        out += [np.stack([q[:, 0], b, c], 1), np.stack([b, q[:, 1], q[:, 2]], 1), np.stack([b, q[:, 2], c], 1)]
        idx += [i, i, i]
    return np.concatenate(out), np.concatenate(idx)
