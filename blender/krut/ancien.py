"""Murs anciens : plaques d'enduit, taches et fissures, murs voilés ou courbes, étages en encorbellement.

Trois outils, appelés par `facade.py` :
    storeys(f)       une façade à encorbellements -> une façade par étage, avec son avancée
    Wear             taches, fissures et plaques, dessinées à la place du mur uni
    Shape            déforme après coup tout ce qu'une façade a posé : bombement, arêtes adoucies, plan courbe
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import MultiPolygon, Polygon, box, unary_union

from . import ornament as O
from .mesh import Frame, triangulate
from .ornament import h01, shade

PATCH = {"moellon": ("gres_moellon", "#9d8a74"), "torchis": ("enduit_ancien", "#a5855c"), "brique": ("brique", "#9a6048"), "enduit_ancien": ("enduit_ancien", "#cbbfa8"), "enduit": ("enduit_ancien", "#cbbfa8")}
DAMP = "#69634f"  # teinte vers laquelle vire un mur humide
LEVELS = (-0.13, -0.045, 0.045, 0.14, 0.25, 0.39, 0.58)


# --------------------------------------------------------------------------- étages en encorbellement

def storeys(f):
    """[(façade d'un étage, encorbellement qui le porte ou None), ...], de bas en haut."""
    J = f.get("encorbellement") or []
    J = sorted([J] if isinstance(J, dict) else J, key=lambda j: j["z"])
    J = [j for j in J if f["z0"] + 0.5 < j["z"] < f["z1"] - 0.5 and j.get("saillie", 0) > 0.03]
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


class Wear:
    """Usure d'une façade : `region` peint une surface en taches fondues, `patches` et `cracks` y creusent plaques et fissures."""

    def __init__(self, G, f, L, bays, top):
        self.k = float(f.get("usure") or 0.0)
        self.whole = set()  # surfaces d'un seul tenant : elles se plient sans être recoupées
        self.G, self.f, self.L, self.sol = G, f, L, f.get("_sol", f["z0"])
        self.n = Noise(G.seed)
        self.upper = "_sol" in f
        self.z1 = f["z1"]
        self.bays = bays
        self.solid = unary_union([poly(b.outer() if b.s else b.path) for b in bays]) if bays else Polygon()
        self.runs = self.streaks(f, bays) if self.k > 0 and G.lod == 0 else np.zeros((0, 5))

    def streaks(self, f, bays):
        """Coulures : (u, demi-largeur, z haut, longueur, force) sous les appuis, le long des descentes, au bout des bandeaux."""
        out, h = [], lambda *q: h01(self.G.seed, "coulure", *q)
        for b in bays:
            if b.zb < self.sol + 0.6 or b.t in ("porte", "porte_cochere", "passage"):
                continue
            z = b.zb - (b.sill_h if b.has_sill else 0.03 if b.s else 0.05)
            for i, u in enumerate((b.ul - 0.04, b.ur + 0.04, b.ul + b.w * h(b.u, b.zb, 9))):
                a = h(b.u, b.zb, i)
                if a > (0.25 if i < 2 else 0.55):
                    out.append((u, 0.035 + 0.07 * h(b.u, b.zb, i, 1), z, (0.35 + 1.5 * a * a) * (0.6 + 0.6 * self.k), 0.25 + 0.6 * h(b.u, b.zb, i, 2)))
        for x in f.get("extras", []):
            if x["kind"].startswith("descente"):
                for i in range(3):
                    a = h("d", x["u"], i)
                    out.append((x["u"] + (a - 0.5) * 0.34, 0.07 + 0.09 * a, self.sol + 0.5 + 0.8 * (self.z1 - self.sol) * h("z", x["u"], i), 1.2 + 2.2 * h("l", x["u"], i), 0.3 + 0.5 * a))
        for q in f.get("bands", []):
            for i, u in enumerate((q.get("u", 0.0) + 0.1, q.get("u", 0.0) + q.get("w", self.L) - 0.1)):
                if h("b", q["z"], i) > 0.5:
                    out.append((u, 0.06, q["z"], 0.5 + h("b", q["z"], i, 1), 0.4))
        return np.array(out).reshape(-1, 5)

    def damp(self, u):
        """Hauteur de la remontée humide au-dessus du sol."""
        return (0.25 + 0.45 * self.k) * np.maximum(1 + 0.75 * self.n(u, 0 * u, 1.9, 4) + 0.4 * self.n(u, 0 * u, 0.6, 5) + 0.18 * self.n(u, 0 * u, 0.22, 6), 0.15)

    def field(self, u, z):
        """Salissure en un point : négatif, lavé ; positif, taché."""
        n = self.n
        v = 0.17 * n(u, z * 0.8, 2.3, 0) + 0.15 * n(u, z, 0.95, 7) + 0.07 * n(u, z, 0.4, 8)
        if not self.upper:
            t = (z - self.sol) / self.damp(u)
            v = v + 0.75 * np.clip(1.35 - t, 0, 1) ** 1.3
        v = v + 0.3 * np.clip(1 - (self.z1 - z) / (0.5 + 0.3 * n(u, 0 * u, 1.1, 9)), 0, 1)
        for c, w, zt, l, a in self.runs:
            t = (zt - z) / l
            s = np.where((t > -0.02) & (t < 1), np.clip(1 - t, 0, 1) ** 0.7, 0)
            v = v + a * s * np.exp(-(((u - c - 0.03 * n(u * 0 + c, z, 0.5, 10)) / (w * (1 + 0.6 * np.clip(t, 0, 1)))) ** 2))
        return v

    def busy(self, a, b):
        """Une maille [a, b] touche-t-elle une coulure ou la limite de l'humidité ?"""
        r = self.runs
        if len(r) and ((r[:, 0] + 2 * r[:, 1] > a[0]) & (r[:, 0] - 2 * r[:, 1] < b[0]) & (r[:, 2] > a[1]) & (r[:, 2] - r[:, 3] < b[1])).any():
            return 2
        return 0 if self.upper or a[1] > self.sol + 1.5 * (0.25 + 0.45 * self.k) else 1

    def cells(self, g):
        """Mailles serrées là où la teinte varie vite, larges ailleurs."""
        x0, y0, x1, y1 = g.bounds
        h = 0.62 if self.G.lod == 0 else 1.6
        i, j = np.arange(math.floor(x0 / h), math.ceil(x1 / h)), np.arange(math.floor(y0 / h), math.ceil(y1 / h))
        todo, out = [(a * h, b * h, h) for a in i for b in j], []
        while todo:
            a, b, s = todo.pop()
            if self.k and self.G.lod == 0 and s > (0.2, 0.32, 0.16)[self.busy((a, b), (a + s, b + s))] and (s > 0.33 or self.busy((a, b), (a + s, b + s))):
                s /= 2
                todo += [(a, b, s), (a + s, b, s), (a, b + s, s), (a + s, b + s, s)]
            else:
                out.append((a, b, a + s, b + s))
        c = np.array(out)
        return shapely.box(*c.T)

    def region(self, g, d, mat, tint, lm=True, turn=False, ends=(None, None)):
        """Peint le polygone g (trous compris) à la saillie d. ends : onglets d'un relief qui file jusqu'à l'arête."""
        if g.is_empty:
            return

        def paint(T, c):
            if d and (ends[0] or ends[1]):
                u = T[..., 0]
                T[..., 0] = u + np.where(u < 1e-4, -d * (ends[0] or 0), np.where(u > self.L - 1e-4, d * (ends[1] or 0), 0))
            self.whole.add(len(self.G.m.P))
            O.plane(self.G, T, d, mat, c, lm=lm, turn=turn)
        g = g.segmentize(0.7)
        T = mesh(shapely.intersection(g, self.cells(g)) if self.k else [g])
        if not len(T):
            return
        if not self.k:
            paint(T, tint)
            return
        V, lv, bands = self.field(T[..., 0], T[..., 1]), LEVELS[1::2] if self.G.lod else LEVELS, []
        if not self.G.lod:  # un sommet presque sur une limite y est ramené : moins de triangles en aiguille
            j = np.abs(V[..., None] - lv).argmin(-1)
            V = np.where(np.abs(V - np.take(lv, j)) < 0.018, np.take(lv, j), V)
        for i, hi in enumerate((*lv, None)):
            lo, up, vu = split(T, V, hi) if hi is not None else (T, T[:0], V[:0])
            lo = lo[np.abs(area(lo)) > 1e-7]
            if len(lo):
                bands.append((lo, self.tone(tint, (lv[max(i - 1, 0)] + lv[min(i, len(lv) - 1)]) / 2)))
            T, V = up, vu
            if not len(T):
                break
        for t, c in merge(bands, 0.15 if self.G.lod else 0.045):
            paint(t, c)

    def tone(self, tint, v):
        k = 0.35 + 0.65 * self.k
        c = shade(tint, 1 - 0.34 * k * v)
        return shade(c, min(0.6, 0.55 * k * max(v - 0.05, 0)), DAMP) if v > 0.05 else c

    def patches(self, W):
        """Plaques de la fiche, bord cassé, baies évitées. -> [(polygone, saillie du fond, matière, teinte, creux), ...]"""
        out, taken = [], Polygon()
        keep = self.solid.buffer(0.018) if not self.solid.is_empty else self.solid
        wall = box(0.012, self.f["z0"] - 0.24, self.L - 0.012, self.z1 - 0.004)
        for x in self.f.get("plaques", []):
            m, c0 = PATCH.get(x.get("material", "enduit_ancien"), (O.matter(x.get("material", "enduit_ancien")), "#b9a98f"))
            creux = x.get("creux", 0.015)
            g = poly(x["poly"]).intersection(wall)
            step = max(0.045, g.length / 190) if self.G.lod == 0 else max(0.35, g.length / 20)
            parts = []
            for p in polys(g):
                r = ragged(np.asarray(shapely.geometry.polygon.orient(p).exterior.coords)[:-1], self.n, step, 1 if self.G.lod == 0 else 0)
                parts += polys(poly(r))
            g = unary_union(parts).intersection(wall).difference(keep).difference(taken.buffer(0.006)) if parts else Polygon()
            for d, r in W.levels():
                for p in polys(g.intersection(r)):
                    if p.area > 0.003:
                        out.append((p, d - creux, m, x.get("color") or c0, creux))
            taken = taken.union(g)
        return out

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
        self.P, self.C = self.patches(W), self.cracks()
        lost = unary_union([p for p, *_ in self.P]) if self.P else Polygon()
        self.C = [c for g in self.C for c in polys(g.difference(lost))]
        self.cut = unary_union([lost, *self.C]) if self.P or self.C else Polygon()

    def finish(self, W):
        """Fonds et tranches des plaques, fond des fissures."""
        G = self.G
        for p, d, m, c, creux in self.P:
            p = shapely.geometry.polygon.orient(p)
            if G.lod or abs(creux) < 0.004:
                self.region(p, d + creux if G.lod else d, m, c)
                continue
            inner = []
            for r in (p.exterior, *p.interiors):
                r = np.asarray(r.coords)[:-1]
                q = O.offset(r, min(0.007, 0.5 * abs(creux)))
                inner.append(q)
                edge = shade(W.z[W.label(*r.mean(0)) or 0][2] if creux > 0 else c, 1.1 if creux > 0 else 0.95)
                a, b = np.c_[r, np.full(len(r), d + creux)], np.c_[q, np.full(len(q), d)]
                G.skin([b, a], W.z[0][1] if creux > 0 else m, edge, 0, closed=True)
            g = Polygon(inner[0], inner[1:])
            self.region(g if g.is_valid else g.buffer(0), d, m, c)
        for p in self.C:
            r = shapely.geometry.polygon.orient(p.buffer(0.012, quad_segs=1, join_style="mitre", mitre_limit=1.5).simplify(0.004))  # fond débordant : on ne voit jamais à travers
            x = p.representative_point()
            d = W.base(x.x, x.y)
            G.poly(np.asarray(r.exterior.coords)[:-1], W.z[0][1], shade(W.z[W.label(x.x, x.y) or 0][2], 0.32), d=d - 0.0055)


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


def merge(bands, tol):
    """Taches de même teinte réunies, limites communes simplifiées ensemble : trois fois moins de triangles, aucun jour."""
    soup = [shapely.union_all(shapely.polygons(t), grid_size=1e-4) for t, _ in bands]
    if len(soup) < 2:
        return [(mesh(soup[:1]), bands[0][1])] if soup else []
    faces = np.array(polys(shapely.polygonize([shapely.union_all([g.boundary for g in soup], grid_size=1e-4)])), object)
    at = shapely.point_on_surface(faces)
    own = np.stack([shapely.contains_properly(g, at) for g in soup])
    ok = own.any(0)
    faces, own = faces[ok], own.argmax(0)[ok]
    faces = shapely.coverage_simplify(faces, tol, simplify_boundary=False)
    return [(t, bands[i][1]) for i in range(len(bands)) if len(t := mesh(faces[own == i]))]


def split(T, V, lv):
    """Partage des triangles (M,3,2) selon une valeur aux sommets. -> (dessous, dessus, valeurs dessus)"""
    s = V >= lv
    n = s.sum(1)
    lo, up, vu = [T[n == 0]], [T[n == 3]], [V[n == 3]]
    for one, many, k in ((up, lo, 1), (lo, up, 2)):  # un sommet seul d'un côté, deux de l'autre
        j = np.nonzero(n == k)[0]
        if not len(j):
            continue
        a = (s[j] if k == 1 else ~s[j]).argmax(1)
        o = (a[:, None] + np.arange(3)) % 3
        t, v = T[j[:, None], o], V[j[:, None], o]
        f = ((lv - v[:, :1]) / (v[:, 1:] - v[:, :1]))[..., None]
        p = t[:, :1] + (t[:, 1:] - t[:, :1]) * f
        L = np.full(len(j), lv)
        one.append(np.stack([t[:, 0], p[:, 0], p[:, 1]], 1))
        many += [np.stack([p[:, 0], t[:, 1], t[:, 2]], 1), np.stack([p[:, 0], t[:, 2], p[:, 1]], 1)]
        if k == 1:
            vu.append(np.stack([v[:, 0], L, L], 1))
        else:
            vu += [np.stack([L, v[:, 1], v[:, 2]], 1), np.stack([L, v[:, 2], L], 1)]
    return np.concatenate(lo), np.concatenate(up), np.concatenate(vu)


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
    return {**f, "b": (a + (b - a) / math.dist(a, b) * length(f)).tolist()}


def tangents(f):
    """Directions du mur à ses deux bouts."""
    a, b = np.array(f["a"], "f8"), np.array(f["b"], "f8")
    t = (b - a) / math.dist(a, b)
    if not f.get("arrondi"):
        return t, t
    h = arc(a, b, f["arrondi"])[1] * (1 if f["arrondi"] > 0 else -1)
    rot = lambda x: np.array([t[0] * math.cos(x) - t[1] * math.sin(x), t[0] * math.sin(x) + t[1] * math.cos(x)])  # noqa: E731
    return rot(-h), rot(h)


class Shape:
    """Déformation d'une façade une fois dessinée. F : son repère à plat, L : sa longueur développée.
    bent : plan courbe seul ; sinon bombement et arêtes adoucies de l'usure."""

    def __init__(self, f, F, L, seed=0, ends=(None, None), soft=(0, 0), lod=0, bent=False):
        k = 0.0 if bent else float(f.get("usure") or 0.0)
        self.f, self.F, self.L, self.lod = f, F, L, lod
        self.arc = arc(f["a"], f["b"], f["arrondi"]) if bent else None
        self.sign = 1 if (f.get("arrondi") or 0) >= 0 else -1
        n = Noise(seed + 5)
        self.bow = 0.0 if k < 0.1 or L < 2 or f.get("oriel") else 0.008 + 0.022 * k
        g = np.linspace(0, L, max(3, int(L / 0.6) + 1))
        far = np.full(len(g), 9.0)
        w = np.clip(np.minimum(far if ends[0] is None else g, far if ends[1] is None else L - g) / min(1.5, L / 3), 0, 1)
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
            s = min(0.5, math.sqrt(8 * self.arc[0] * (0.004 if self.lod == 0 else 0.03)))
            n = max(2, math.ceil(self.L / s))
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
            big = (np.ptp(x, 1) > (0.12 if self.arc else 3.2 if self.lod == 0 else 6.0)) & ~one[own]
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
        m.T.append(T[own])
        m.LM.append(LM[own])
        m.B.append(B[own])
        m.M[tri:] = M[own].tolist()

    def bend(self, P, N):
        u, z, d = P[..., 0], P[..., 1], P[..., 2]
        n = N
        if self.bow:
            f, g, w = np.interp(u, self.gu, self.fu), np.interp(z, self.gz, self.fz), np.interp(u, self.gw, self.ww)
            d = d + self.bow * (f + g * w)
            su = self.bow * (np.interp(u + 0.3, self.gu, self.fu) - np.interp(u - 0.3, self.gu, self.fu)) / 0.6
            sz = self.bow * w * (np.interp(z + 0.3, self.gz, self.fz) - np.interp(z - 0.3, self.gz, self.fz)) / 0.6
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
