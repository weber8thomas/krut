"""Façade complète à partir d'une fiche (partie `facade` du schéma).

    build(m, facade, lod=0)                une façade isolée
    build_all(m, facades, lod=0)           toutes les façades d'un état : UV continus, corniches et chaînes en onglet

Le mur est découpé autour des baies, des zones et des oriels par `ornament.fill`. Niveau 2 : rien, la coque du
bâtiment (`roof.py`, `param.py`) porte alors la couleur.
"""
from __future__ import annotations

import math

import numpy as np

from . import ornament as O
from . import extras, signs, timber, windows
from .mesh import Frame, Mesh
from .ornament import Local, fill, h01, rect, shade

SKIRT = 0.25  # le mur descend un peu sous le trottoir, qui n'est jamais tout à fait plat
TINT = {"enduit_lisse": "#d9d0bf", "enduit_ancien": "#d6cbb5", "brique": "#a9694f", "gres_taille": "#b39482", "gres_moellon": "#a98a78", "pierre_claire": "#cdbfa6",
        "beton": "#b5b0a6", "bardage_bois": "#8d6c4e", "metal": "#8f979b", "metal_peint": "#8f979b", "verre": "#d5dedb", "carrelage": "#c9c3b4", "bois_peint": "#6f5442", "zinc": "#8d9296"}
REVEAL = {"brique": 0.2, "gres_taille": 0.22, "gres_moellon": 0.24, "pierre_claire": 0.22, "enduit_ancien": 0.2, "enduit_lisse": 0.17, "beton": 0.17, "bardage_bois": 0.14,
          "metal": 0.12, "verre": 0.12, "carrelage": 0.15}


def style(f, L):
    w = f["wall"]
    op, co = f.get("openings", []), (f.get("cornice") or {}).get("profile")
    rich = any((o.get("surround") or {}).get("crown", "aucun") != "aucun" for o in op) or co in ("denticules", "modillons")
    return dict(wall=(O.matter(w["material"]), w["color"]), steps=[x["u"] for x in f.get("extras", []) if x["kind"] == "marches"], timber=bool(f.get("timber")), old=w["material"] in ("enduit_ancien", "gres_moellon") or bool(f.get("timber")),
                ornate=rich and w["material"].startswith(("enduit", "pierre")),
                eared=w["material"] == "brique" and any((o.get("surround") or {}).get("crown") in ("fronton_triangle", "fronton_segment") for o in op), reveal=REVEAL.get(w["material"], 0.18), z0=f["z0"], u0=0.0, u1=L,
                relief=timber.relief(f.get("timber")))


def finesse(f):
    """De 0,45 à 1 : grandes façades répétitives, ferronneries nombreuses, un peu moins de facettes par élément."""
    n = len(f.get("openings", [])) + 0.6 * sum(b["w"] + 2 * b["d"] for b in f.get("balconies", []) if b.get("rail", "fer_forge") in ("fer_forge", "pierre"))
    return min(1.0, max(0.45, 24 / max(n, 1)))


# --------------------------------------------------------------------------- mur

class Wall:
    """Plan du mur : zones superposées, trous, saillie de base en tout point."""

    def __init__(self, f, L, z0, z1, holes):
        self.z = [(rect(0, L, z0, z1), O.matter(f["wall"]["material"]), f["wall"]["color"], 0.0)]
        for q in f.get("zones", []):
            u, w = max(q.get("u", 0.0), 0.0), q.get("w", L)
            a, b = q["z"], q["z"] + q["h"]
            a = z0 if a <= f["z0"] + 0.03 else a
            u1 = min(u + w, L)
            u, u1 = 0.0 if u < 0.02 else u, L if u1 > L - 0.02 else u1
            if u1 - u > 0.01 and b - a > 0.01:
                m = q["material"]
                self.z.append((rect(u, u1, max(a, z0), min(b, z1)), O.matter(m), q.get("color") or (f["wall"]["color"] if m == f["wall"]["material"] else TINT.get(m, f["wall"]["color"])), q.get("d", 0.0)))
        self.L, self.holes, self.lid = L, holes, None  # lid : trou au-dessus d'un haut en ligne brisée

    def hole(self, u, z):
        """Indice du trou qui contient le point, ou None."""
        for i, h in enumerate(self.holes):
            if (h.min(0) <= (u, z)).all() and (h.max(0) >= (u, z)).all() and signs.within((u, z), h):
                return i
        return None

    def label(self, u, z):
        """Zone la plus haute en ce point, trous ignorés ; None hors du mur."""
        k = None
        for i, (r, *_) in enumerate(self.z):
            if r[0, 0] <= u <= r[2, 0] and r[0, 1] <= z <= r[2, 1]:
                k = i
        return k

    def base(self, u, z):
        """Saillie du nu du mur, sans tenir compte des trous."""
        d = 0.0
        for r, _, _, e in self.z:
            if r[0, 0] <= u <= r[2, 0] and r[0, 1] <= z <= r[2, 1]:
                d = e
        return d

    def draw(self, G, ends):
        T = fill([(i, r) for i, (r, *_) in enumerate(self.z)], self.holes)
        for i, t in T.items():
            _, m, c, d = self.z[i]
            if d and (ends[0] or ends[1]):  # une zone en saillie va jusqu'à l'arête du bâtiment
                t = t.copy()
                t[..., 0] += np.where(t[..., 0] < 1e-4, -d * (ends[0] or 0), np.where(t[..., 0] > self.L - 1e-4, d * (ends[1] or 0), 0))
            O.plane(G, t, d, m, c, lm=True, turn=m == "bois_peint")  # boiseries : planches debout
        for i, (r, _, _, d) in enumerate(self.z):
            if i:
                self.edges(G, i, r, d, ends)

    def edges(self, G, i, r, d, ends):
        """Retours entre une zone et ce qui l'entoure, là où la saillie change."""
        (u0, z0), (u1, z1) = r[0], r[2]
        e = 1e-3
        for ax, at, s in ((1, z0, -1), (1, z1, 1), (0, u0, -1), (0, u1, 1)):
            lo, hi = (u0, u1) if ax else (z0, z1)
            k = {lo, hi}
            for q in [x[0] for x in self.z] + self.holes:
                r, side = np.roll(q, -1, 0), q[:, ax] - at  # croisements d'un bord en biais
                j = np.nonzero(side * np.roll(side, -1) < 0)[0]
                x = q[j, 1 - ax] + (r[j, 1 - ax] - q[j, 1 - ax]) * side[j] / (side[j] - np.roll(side, -1)[j])
                c = np.concatenate([q[:, 1 - ax], x])
                k.update(c[(c > lo) & (c < hi)].tolist())
            k, runs = sorted(k), []
            for a, b in zip(k, k[1:]):
                if b - a < 2e-4:
                    continue
                m = (a + b) / 2
                pin, pout = ((m, at - s * e), (m, at + s * e)) if ax else ((at - s * e, m), (at + s * e, m))
                hole = self.hole(*pin), self.hole(*pout)
                if self.label(*pin) != i or hole[0] is not None and hole[0] == hole[1] or self.lid is not None and self.lid in hole:
                    continue  # à travers une baie qui déborde de la zone : pas de retour
                j = self.label(*pout)
                if j is None:
                    side = 0 if s < 0 else 1
                    if ax or not (u0 < e if s < 0 else u1 > self.L - e) or ends[side] is not None:
                        continue
                    dj = 0.0  # bout de façade : on ferme la tranche
                else:
                    dj = self.z[j][3]
                if abs(dj - d) < 1e-4 or (d < dj and j is not None and j > i):
                    continue
                look = (d, dj, i) if d > dj else (dj, d, j or 0)
                if runs and runs[-1][1] == a and runs[-1][2] == look:
                    runs[-1][1] = b
                else:
                    runs.append([a, b, look])
            for a, b, (front, back, src) in runs:
                flip = (s > 0) == (front == d)
                p = [(a, at), (b, at)] if ax else [(at, b), (at, a)]
                quad = [(*p[0], front), (*p[1], front), (*p[1], back), (*p[0], back)]
                x0 = [ends[0] or 0, ends[1] or 0]
                quad = [(u - q * x0[0] if u < 1e-4 else u + q * x0[1] if u > self.L - 1e-4 else u, z, q) for u, z, q in quad]
                G.quads([quad if flip else quad[::-1]], self.z[src][1], self.z[src][2], lm=front - back > 0.3)


def neighbours(bays, S, L):
    """Partage les trumeaux : chambranles jumelés réduits, place libre pour les volets."""
    for b in bays:
        b.gap = [b.ul - S["u0"] + 0.12, S["u1"] - b.ur + 0.12]
    for i, p in enumerate(bays):
        for q in bays[i + 1:]:
            a, b = (p, q) if p.u < q.u else (q, p)
            if min(a.zt, b.zt) - max(a.zb, b.zb) < 0.05 or abs(a.u - b.u) < 0.05:
                continue
            g = b.ul - a.ur
            if a.s and b.s and g < a.wr + b.wl:
                x = max(g, 0.02) * a.wr / (a.wr + b.wl)
                a.wr, b.wl = min(a.wr, x), min(b.wl, max(g, 0.02) - x)
                a.tr = b.tl = True
            both = a.o.get("shutters") and b.o.get("shutters")
            a.gap[1], b.gap[0] = min(a.gap[1], g / 2 if both else g), min(b.gap[0], g / 2 if both else g)
    for b in bays:  # volets : une rangée se replie d'un bloc
        if b.o.get("shutters", {}).get("kind", "").startswith("battants"):
            w = b.w / (1 if b.w < 0.62 else 2)
            if min(b.gap) < w * 0.7:
                for q in bays:
                    if abs(q.zb - b.zb) < 0.4 and q.o.get("shutters", {}).get("kind") == b.o["shutters"]["kind"] == "battants_persiennes":
                        q.folded = True
    for b in bays:  # un chambranle ne dépasse pas la façade
        b.wl, b.wr = min(b.wl, max(b.ul - S["u0"], 0.005)), min(b.wr, max(S["u1"] - b.ur, 0.005))


def face(G, f, L, S, ends=(None, None), extra=(), skirt=SKIRT):
    """Mur, baies, bandeaux et colombages d'une face plane. extra : trous supplémentaires (oriels)."""
    ops = f.get("openings", [])
    top = O.skyline(f, L)
    lid = [O.lid(top, f["z1"])] if top else []
    w0 = Wall(f, L, f["z0"] - skirt, f["z1"], [])
    bays = []
    for o in ops:
        k = w0.label(o["u"], o["z"] + o["h"] / 2) or 0
        _, m, c, d = w0.z[k]
        bays.append(windows.Bay(o, {**S, "wall": (m, c)} if k else S, d, G.lod))
    neighbours(bays, S, L)
    W = Wall(f, L, f["z0"] - skirt, f["z1"], [b.cut() for b in bays] + [np.asarray(h) for h in extra] + lid)
    W.lid = len(W.holes) - 1 if lid else None
    W.draw(G, ends)
    for b in bays:
        windows.build(G, b)
    for q in f.get("bands", []):
        band(G, q, L, S, bays, W, ends, extra, O.above(top, q["z"] + q["h"]) if top else ())
    if f.get("timber"):
        holes = []
        for b in bays:
            X = b.outer() if b.s else b.path
            holes.append((X[:, 0].min(), X[:, 0].max(), min(X[:, 1].min(), b.zb - (b.sill_h if b.has_sill else 0.05 if not b.s else 0.0)), X[:, 1].max()))
        holes += [(np.min(h, 0)[0], np.max(h, 0)[0], np.min(h, 0)[1], np.max(h, 0)[1]) for h in extra]
        timber.build(G.m, Frame((0, 0), (L, 0)), f, G.lod, holes, G)
    return bays, W


def band(G, q, L, S, bays, W, ends, extra, cut=()):
    """Bandeau. q peut porter u et w (assises de refend) ; cut : parties à laisser libres."""
    z, h, d = q["z"], q["h"], max(q["d"], 0.006)
    u0, u1 = max(q.get("u", 0.0), 0.0), min(q.get("u", 0.0) + q.get("w", L), L)
    m = q.get("material") or ("gres_taille" if S["wall"][0] == "brique" else S["wall"][0])
    c = q.get("color") or (TINT.get(m) if m != S["wall"][0] else shade(S["wall"][1], 1.04))
    cut = list(cut)
    for b in bays:
        X = b.outer() if b.s else b.path
        if X[:, 1].max() > z + 0.03 and b.zb < z + h - 0.03:
            if b.zt > z + 0.03 or b.sd >= d * 0.9:
                cut.append((X[:, 0].min(), X[:, 0].max()))
    cut += [(np.min(h_, 0)[0], np.max(h_, 0)[0]) for h_ in extra if np.min(h_, 0)[1] < z + h and np.max(h_, 0)[1] > z]
    prof = O.band_profile(q.get("profile", "plat"), h, d) if q.get("profile") != "refend" else [(0, 0), (d, 0.008), (d, h - 0.008), (0, h)]
    if G.lod:
        prof = [(0, 0), (d, 0), (d, h), (0, h)]
    for a, b in O.free(u0, u1, cut):
        follow(G, contour(W, a, b, z + h / 2), z, prof, m, c, ends[0] if a == 0 else None, ends[1] if b == L else None)


def contour(W, a, b, z, plans=()):
    """Tracé en plan du nu du mur entre a et b à l'altitude z, ressauts et oriels compris : [(u, d), ...]."""
    k = sorted({a, b, *(x for r, *_ in W.z for x in (r[0, 0], r[2, 0]) if a + 0.01 < x < b - 0.01 and r[0, 1] < z < r[2, 1])})
    out = []
    for p, q in zip(k, k[1:]):
        d = W.base((p + q) / 2, z)
        d = 0.0 if d < -0.3 else d  # devant une loggia, on passe tout droit
        out += [(p, d)] if not out or abs(out[-1][1] - d) > 1e-4 else []
        if len(out) > 1 and out[-1][0] == p and out[-2][0] != p:
            out.insert(-1, (p, out[-2][1]))
        out.append((q, d))
    for P in plans:
        out = [x for x in out if x[0] < P[0][0] + 0.01] + list(P) + [x for x in out if x[0] > P[-1][0] - 0.01]
    res = []
    for p in out:
        if res and math.dist(res[-1], p) < 0.012:
            continue
        if len(res) > 1 and abs(res[-1][1] - p[1]) < 1e-6 and abs(res[-2][1] - p[1]) < 1e-6:
            res.pop()
        res.append(p)
    return res


def follow(G, path, z, prof, m, c, end0, end1):
    """Moulure le long d'un contour : droite si le mur l'est, sinon avec ressauts en onglet."""
    if len(path) == 2:
        d = path[0][1]
        O.run(G, path[0][0], path[1][0], z, [(p + d, y) for p, y in prof] if d else prof, m, c, end0=end0, end1=end1)
        return
    mx = max(p for p, _ in prof)
    path = [(path[0][0] - (end0 or 0) * mx, path[0][1]), *path[1:-1], (path[-1][0] + (end1 or 0) * mx, path[-1][1])]
    O.wrap(G, path, z, prof, m, c)


# --------------------------------------------------------------------------- oriels

def plan(o, ops):
    """Tracé en plan d'un oriel : [(u, d), ...] du mur au mur."""
    u, w, d = o["u"], o["w"], o["d"]
    k = o.get("shape", "rectangle")
    if k == "rectangle":
        return [(u, 0.0), (u, d), (u + w, d), (u + w, 0.0)]
    if k == "trapeze":
        i = min(d, 0.29 * w)
        for x in ops:  # une baie du pan de face ne mord pas sur l'arête
            s = x["w"] / 2 + (x.get("surround") or {}).get("w", 0) + 0.03
            if u + i < x["u"] < u + w - i:
                i = max(0.05, min(i, x["u"] - s - u, u + w - x["u"] - s))
        return [(u, 0.0), (u + i, d), (u + w - i, d), (u + w, 0.0)]
    cut = {u, u + w}  # rond : une facette par baie, les autres courtes
    for x in ops:
        s = x["w"] / 2 + (x.get("surround") or {}).get("w", 0) + 0.02
        cut |= {round(max(u, x["u"] - s), 4), round(min(u + w, x["u"] + s), 4)}
    cut = sorted(cut)
    pts = [cut[0]]
    f = lambda x: d * math.sqrt(max(0.0, 1 - ((x - u - w / 2) / (w / 2)) ** 2.0))  # noqa: E731
    for a, b in zip(cut, cut[1:]):
        if b - a < 0.03:
            continue
        glazed = any(a < x["u"] < b for x in ops)
        t = [1.0] if glazed else np.linspace(0, 1, max(1, math.ceil(math.hypot(b - a, f(b) - f(a)) / 0.25)) + 1)[1:]
        pts += [a + (b - a) * y for y in t]
    return [(x, f(x)) for x in pts]


def oriel(G, o, f, S, z1, cover):
    """Oriel : faces percées, culot mouluré, larmier et petit toit."""
    ops = [x for x in f.get("openings", []) if inside(o, x)]
    P = plan(o, ops)
    z, h = o["z"], o["h"]
    wall = dict(material=o.get("material") or f["wall"]["material"], color=o.get("color") or f["wall"]["color"])
    grounded = z < f["z0"] + 0.5
    for i, ((ua, da), (ub, db)) in enumerate(zip(P, P[1:])):
        Li = math.hypot(ub - ua, db - da)
        turn = math.atan2(db - da, ub - ua)
        L = G.at(ua, 0, da, turn, uv=G.uv + (ua + 0.7 * i, 0))
        mine = []
        for x in ops:
            if abs(ub - ua) > 0.05 and ua <= x["u"] < ub:
                k = Li / (ub - ua)
                mine.append({**x, "u": (x["u"] - ua) * k, "w": min(x["w"] * (k if o.get("shape") != "rectangle" else 1), Li - 0.1)})
        for x in f.get("extras", []):  # baies latérales d'un oriel carré : {"kind": "fenetre_laterale", u, z, w, h}
            if x["kind"] == "fenetre_laterale" and abs(ub - ua) < 0.05 and o["u"] - 0.1 <= x["u"] <= o["u"] + o["w"] + 0.1 and z <= x["z"] < z + h:
                ref = next((y for y in ops if abs(y["z"] - x["z"]) < 0.3), {})
                mine.append({**{k: v for k, v in ref.items() if k not in ("shutters", "guard")}, "t": "fenetre", "u": Li / 2, "z": x["z"], "w": min(x.get("w", 0.6), Li - 0.2), "h": x["h"]})
        sub = {**{k: f[k] for k in ("a", "b", "certainty", "sources")}, "z0": z, "z1": z + h, "wall": wall, "openings": mine}
        if f.get("bands"):
            sub["bands"] = [q for q in f["bands"] if q["z"] > z + 0.05 and q["z"] + q["h"] < z + h + 0.02]
        if f.get("timber") and abs(da - db) < 0.02:
            t = f["timber"]
            sub["timber"] = {**t, "members": [[a - ua, y0, b - ua, y1, *r] for a, y0, b, y1, *r in t["members"] if ua - 0.05 <= min(a, b) and max(a, b) <= ub + 0.05 and z - 0.05 <= min(y0, y1) and max(y0, y1) <= z + h + 0.05]}
        ang = [0.0 if j in (0, len(P) - 1) else math.tan(turn_at(P, j) / 2) for j in (i, i + 1)]
        SS = {**S, "u0": 0.0, "u1": Li, "z0": z if grounded else z - 9, "wall": (wall["material"], wall["color"]), "reveal": min(S["reveal"], 0.14)}
        face(L, sub, Li, SS, ang, skirt=SKIRT if grounded else 0.0)
    m, c = wall["material"], wall["color"]
    if m == "brique":
        m, c = "gres_taille", TINT["gres_taille"]
    d, w = o["d"], o["w"]
    q = min(0.9 * d, 0.42 * w)
    n = 3 if G.lod == 0 else 1
    if not grounded:
        H = min(1.1, 0.9 * d + 0.15)
        pr = [(-q, -H), (-0.96 * q, -0.97 * H), *O.arc(-0.96 * q, -0.93 * H, -0.45 * q, -0.45 * H, n, True), (-0.4 * q, -0.43 * H), (-0.4 * q, -0.36 * H),
              *O.arc(-0.38 * q, -0.34 * H, 0.0, -0.1, n), (0.035, -0.09), (0.035, 0.0), (0.0, 0.02)]
        O.wrap(G, P, z, pr, m, c, caps=(False, False), crease=40)
        ln = O.offset(P, -q, False)
        G.poly([(u, z - H, y) for u, y in ln], m, shade(c, 0.8))
    zt = z + h
    if zt > z1 - 0.15:
        return P
    s = 0.13
    O.wrap(G, P, zt - 0.17, [(0, 0), (0.02, 0.0), (0.02, 0.05), *O.arc(0.03, 0.06, 0.8 * s, 0.12, n, True), (s, 0.125), (s, 0.17)], m, c, caps=(False, False))
    ring = O.offset(P, s, False)
    if any(b["u"] < o["u"] + w and b["u"] + b["w"] > o["u"] and abs(b["z"] - zt) < 0.6 for b in f.get("balconies", [])) or cover == "terrasse":
        G.poly([(u, zt, y) for u, y in ring], m, shade(c, 0.95))
        return P
    H = min(0.55, 0.45 * d + 0.12)
    top = O.offset(P, -0.55 * q, False)
    top[:, 1] = np.maximum(top[:, 1], 0.0)
    G.skin([np.c_[ring[:, 0], np.full(len(P), zt), ring[:, 1]], np.c_[top[:, 0], np.full(len(P), zt + H), top[:, 1] * 0.2]], "zinc", "#7f878b", 25)
    G.poly([(u, zt + H, y * 0.2) for u, y in top], "zinc", "#7f878b")
    return P


def turn_at(P, j):
    a, b = np.subtract(P[j], P[j - 1]), np.subtract(P[j + 1], P[j])
    return -math.atan2(a[0] * b[1] - a[1] * b[0], float(np.dot(a, b)))


def inside(o, x):
    return o["u"] - 0.02 <= x["u"] <= o["u"] + o["w"] + 0.02 and o["z"] - 0.05 <= x["z"] + x["h"] / 2 <= o["z"] + o["h"]


# --------------------------------------------------------------------------- façade

def build(m: Mesh, facade: dict, lod: int = 0, u0: float = 0.0, ends=(None, None)):
    """Ajoute une façade à m. u0 : abscisse de départ des UV. ends : tangentes des onglets d'angle (voir build_all)."""
    if lod >= 2:
        return
    back = facade.get("setback") or 0.0
    if abs(back) > 0.005:
        facade = retreat(facade, back, ends)
    F = Frame(facade["a"], facade["b"])
    L = F.L
    f = courses(recesses(facade, L), L, lod)
    top = O.skyline(f, L)
    seed = int(h01(*map(float, (*f["a"], *f["b"]))) * 2**32)
    G = Local.of(m, F, lod, q=finesse(f) if lod == 0 else 0.45, uv=(u0, 0.0), seed=seed)
    S = style(f, L)
    G.z0, G.iron = f["z0"], iron_budget(f)
    ors = f.get("oriel", [])
    main = {**f, "openings": [o for o in f.get("openings", []) if not any(inside(q, o) for q in ors)]}
    if ors and f.get("timber"):
        t = f["timber"]
        main["timber"] = {**t, "members": [x for x in t["members"] if not any(q["u"] - 0.05 <= min(x[0], x[2]) and max(x[0], x[2]) <= q["u"] + q["w"] + 0.05 and q["z"] <= (x[1] + x[3]) / 2 <= q["z"] + q["h"] for q in ors)]}
    bays, W = face(G, main, L, S, ends, [rect(max(0.004, q["u"]), min(L - 0.004, q["u"] + q["w"]), q["z"], min(q["z"] + q["h"], f["z1"])) for q in ors])
    plans = [oriel(G, q, f, S, f["z1"], None) for q in ors]
    if back > 0.05:
        niche(G, f, L, back, ends)
    if top and (len(top) > 5 or any(q[0] - p[0] < 0.25 * abs(q[1] - p[1]) for p, q in zip(top, top[1:]))):
        O.parapet(G, top, L, S["wall"][0], S["wall"][1])
    c = f.get("cornice")
    ce = ends if isinstance(ends[0], (float, int, type(None))) else (None, None)
    if c:
        mat = c.get("material") or ("bois_peint" if c.get("profile") == "bois" else "gres_taille" if f["wall"]["material"] == "brique" else f["wall"]["material"])
        tint = c.get("color") or (TINT.get(mat) if mat != f["wall"]["material"] else shade(f["wall"]["color"], 1.03))
        high = [P for q, P in sorted(zip(ors, plans), key=lambda x: x[0]["u"]) if q["z"] + q["h"] > f["z1"] - 0.15]
        path = contour(W, 0.0, L, f["z1"] - c["h"] / 2, high)
        bd = [d for _, d in path]
        if not high and max(bd) - min(bd) < max(0.15, 0.25 * c["d"]):  # petits ressauts noyés sous la corniche
            path = [(0.0, min(bd)), (L, min(bd))]
        if top:
            O.crest(G, top, L, c, mat, tint, ce)
        elif len(path) == 2:
            base = path[0][1]
            O.cornice(G.at(0, 0, base, uv=G.uv) if base else G, L, f["z1"], c, mat, tint, ce)
        else:  # la corniche contourne avant-corps et oriels
            kind = c.get("profile", "simple")
            follow(G, path, f["z1"] - c["h"], O.cornice_profile(kind, c["h"], c["d"], lod), mat, tint, *ce)
            if kind in ("denticules", "modillons") and lod == 0:
                for (a, da), (b, db) in zip(path, path[1:]):
                    if b - a > 0.6 and abs(da - db) < 0.01:
                        O.cornice_blocks(G.at(0, 0, da, uv=G.uv), a, b, f["z1"], c, mat, tint)
    q = f.get("quoins")
    if q:
        mat = q.get("material") or "gres_taille"
        high = q.get("z1", f["z1"] - (c["h"] if c else 0))
        bot = q.get("z0", f["z0"])
        for side, u in (("left", 0.02), ("right", L - 0.02)):
            if q.get(side):
                O.quoins(G, L, {side: True}, bot, min(high, O.top_at(f, u) - (c["h"] if c else 0)), mat, q.get("color") or TINT.get(mat, "#b39482"), ends, base=W.base)
    rounds = [x for x in f.get("extras", []) if x["kind"] == "balcon_demi_rond"]
    for b in f.get("balconies", []):
        r = any(abs(x["z"] - b["z"]) < 0.4 and b["u"] - 0.1 < x["u"] < b["u"] + b["w"] + 0.1 for x in rounds)
        O.balcony(G, {**b, "round": True} if r else b, L, f["wall"]["material"], stones(f), 0.0)
    cloth = [x for x in f.get("extras", []) if x["kind"] == "store_banne" and "w" in x and "h" in x]
    for s in f.get("signs", []):
        on = next((x for x in cloth if s.get("kind") == "store" and extras.left(x, f, L) - 0.1 < s["u"] + s["w"] / 2 < extras.left(x, f, L) + x["w"] + 0.1 and abs(x["z"] - s["z"]) < 1.2), None)
        if on:  # inscription sur le lambrequin d'un store déjà décrit
            z, h, d = extras.valance(on)
            signs.build(G, {**s, "kind": "peint", "bg": None, "z": z + 0.1 * h, "h": 0.8 * h, "color": s.get("color") or "#f1ede2"}, d)
            continue
        signs.build(G, s, seat(s, f, bays, W, ors))
    for x in f.get("extras", []):
        extras.build(G, x, f, W, S)


def retreat(f, back, ends):
    """Façade reculée de `back` derrière la ligne a-b. Aux angles en onglet, elle se raccourcit avec ses voisines reculées."""
    F = Frame(f["a"], f["b"])
    e0, e1 = back * (ends[0] or 0.0), back * (ends[1] or 0.0)
    out = {**f, "a": F(e0, 0, -back)[:2].tolist(), "b": F(F.L - e1, 0, -back)[:2].tolist()}
    if e0:
        for k in ("openings", "balconies", "oriel", "signs", "extras", "zones"):
            out[k] = [{**x, "u": x["u"] - e0} if "u" in x else x for x in f.get(k, [])]
        if f.get("top"):
            out["top"] = [[u - e0, z] for u, z in f["top"]]
        if f.get("timber"):
            out["timber"] = {**f["timber"], "members": [[x[0] - e0, x[1], x[2] - e0, *x[3:]] for x in f["timber"]["members"]]}
    return out


def niche(G, f, L, back, ends):
    """Joues et sol entre un mur en recul et la ligne a-b."""
    m, c = O.matter(f["wall"]["material"]), f["wall"]["color"]
    e, z0 = 0.02, f["z0"] - SKIRT  # joue décalée de 2 cm : jamais dans le plan de la façade voisine
    if ends[0] is None:
        z = O.top_at(f, 0.0)
        G.quads([[(e, z0, back), (e, z0, 0), (e, z, 0), (e, z, back)], [(0, z0, back), (e, z0, back), (e, z, back), (0, z, back)]], m, c, lm=True)
    if ends[1] is None:
        z = O.top_at(f, L)
        G.quads([[(L - e, z0, 0), (L - e, z0, back), (L - e, z, back), (L - e, z, 0)], [(L - e, z0, back), (L, z0, back), (L, z, back), (L - e, z, back)]], m, c, lm=True)
    a, b = -back * (ends[0] or 0), L + back * (ends[1] or 0)
    G.quads([[(a, f["z0"], back), (b, f["z0"], back), (L, f["z0"], 0), (0, f["z0"], 0)]], "beton", "#a9a59c", lm=True)


def courses(f, L, lod):
    """Refends et bossages notés dans `extras` : une assise par bandeau, séparées par un joint creux."""
    rec = [x for x in f.get("extras", []) if x["kind"] in ("refends", "bossages") and "w" in x and "h" in x] if lod == 0 else []
    out = []
    for x in rec:
        n = max(1, round(x["h"] / x.get("pas", 0.32)))
        p, u = x["h"] / n, extras.left(x, f, L)
        q = [y for y in f.get("zones", []) if y["z"] <= x["z"] + x["h"] / 2 <= y["z"] + y["h"] and y.get("u", 0) <= u + x["w"] / 2 <= y.get("u", 0) + y.get("w", L)]
        m, c = (q[0]["material"], q[0].get("color")) if q else (f["wall"]["material"], f["wall"]["color"])
        out += [{"u": u, "w": x["w"], "z": x["z"] + i * p + 0.009, "h": p - 0.018, "d": 0.016, "profile": "refend", "material": m, "color": x.get("color") or c} for i in range(n)]
    return {**f, "bands": [*f.get("bands", []), *out]} if out else f


def recesses(f, L):
    """Loggias et retraits notés dans `extras` : zones en creux ; la baie aveugle qui les remplaçait disparaît."""
    rec = [x for x in f.get("extras", []) if x["kind"] in ("loggia", "retrait") and x.get("d", 0) > 0.2]
    if not rec:
        return f
    ops, zones = list(f.get("openings", [])), list(f.get("zones", []))
    for x in rec:
        u = extras.left(x, f, L)
        a, b, z, h = max(u, 0.0), min(u + x["w"], L), x["z"], x["h"]
        ops = [o for o in ops if not (o["t"] == "aveugle" and abs(o["u"] - (a + b) / 2) < 0.5 and abs(o["z"] - z) < 0.5 and o["h"] > 0.6 * h)]
        zones.append({"u": a, "w": b - a, "z": z, "h": h, "d": -x["d"], "material": f["wall"]["material"], "color": x.get("color") or shade_hex(f["wall"]["color"], 0.97)})
        if x["kind"] == "loggia" and not any(a < o["u"] < b and z - 0.1 < o["z"] < z + h for o in ops):  # fond vitré plausible
            w = min(2.4, 0.62 * (b - a))
            ops.append({"t": "porte_fenetre", "u": a + 0.16 * (b - a) + w / 2, "z": z + 0.02, "w": w, "h": min(2.15, h - 0.12), "sash": {"leaves": 2 if w < 1.9 else 3, "color": "#e4e2dc", "material": "pvc"}})
    return {**f, "openings": ops, "zones": zones}


def shade_hex(c, k):
    return "#" + "".join(f"{round(255 * x):02x}" for x in shade(c, k))


def iron_budget(f):
    """Triangles permis par motif de volutes : les balcons d'un immeuble en partagent environ 5000."""
    n = sum((b["w"] + 2 * b["d"]) / 0.4 for b in f.get("balconies", []) if b.get("rail", "fer_forge") == "fer_forge")
    n += sum(max(1, round(o["w"] / 0.4)) * 0.6 for o in f.get("openings", []) if o.get("guard") == "fer_forge")
    return 5000 / max(n, 1)


def stones(f):
    """Teinte de chaque pierre de la façade, d'après ses encadrements, chaînes et moulures."""
    out = {}
    for x in [o.get("surround") for o in f.get("openings", [])] + [f.get("quoins"), f.get("cornice"), *f.get("bands", []), *f.get("zones", [])]:
        if x and x.get("color") and x.get("material") in ("gres_taille", "gres_moellon", "pierre_claire", "beton"):
            out.setdefault(x["material"], x["color"])
    return out


def seat(s, f, bays, W, ors):
    """Saillie sur laquelle pose une enseigne : mur, bois, bandeaux et chambranles qu'elle recouvre."""
    u, z, w, h = s["u"], s["z"], s["w"], s["h"]
    if s.get("kind") == "drapeau":
        w = 0.1
    d = W.base(u + w / 2, z + h / 2)
    for b in bays:  # inscription collée sur une vitre
        if b.t in ("vitrine", "porte", "fenetre", "porte_fenetre") and b.ul - 0.05 < u and u + w < b.ur + 0.05 and b.zb < z + h / 2 < b.zt:
            return b.df - (0.028 if b.t == "porte" else 0.02)
    for q in ors:
        if q["u"] <= u + w / 2 <= q["u"] + q["w"] and q["z"] <= z + h / 2 <= q["z"] + q["h"]:
            d = max(d, q["d"])
    if any(max(a, b) + 0.08 > u and min(a, b) - 0.08 < u + w and max(p, q) + 0.08 > z and min(p, q) - 0.08 < z + h for a, p, b, q, *_ in (f.get("timber") or {}).get("members", [])):
        d += timber.relief(f["timber"])
    for q in f.get("bands", []):
        if q["z"] < z + h and q["z"] + q["h"] > z:
            d = max(d, q["d"])
    for b in bays:
        if b.s and b.ul - b.wl < u + w and b.ur + b.wr > u and b.zb < z + h and b.top > z:
            d = max(d, b.d0 + b.sd)
    return d


def build_all(m: Mesh, facades: list, lod: int = 0):
    """Toutes les façades d'un état. Celles qui se suivent (b de l'une = a de l'autre) partagent angles et UV."""
    def near(p, q):
        return math.dist(p, q) < 0.08

    def pick(i, p, end):  # parmi les façades superposées, celle qui partage le plus de hauteur
        f = facades[i]
        c = [(min(f["z1"], g["z1"]) - max(f["z0"], g["z0"]), -j) for j, g in enumerate(facades) if j != i and near(p, g[end])]
        return -max(c)[1] if c and max(c)[0] > 0.3 else None
    nxt = [pick(i, f["b"], "a") for i, f in enumerate(facades)]
    prv = [pick(i, f["a"], "b") for i, f in enumerate(facades)]
    fr = [Frame(f["a"], f["b"]) for f in facades]

    def tan(i, j):
        if None in (i, j) or abs((facades[i].get("setback") or 0) - (facades[j].get("setback") or 0)) > 0.02:
            return None
        a, b = fr[i].t[:2], fr[j].t[:2]
        phi = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
        return max(-1.8, min(1.8, math.tan(phi / 2)))
    u = [None] * len(facades)
    for i in sorted(range(len(facades)), key=lambda i: prv[i] is not None):
        j, s = i, 0.0
        while j is not None and u[j] is None:
            u[j], s, j = s, s + fr[j].L, nxt[j]
    for i, f in enumerate(facades):
        build(m, f, lod, u[i] or 0.0, (tan(prv[i], i), tan(i, nxt[i])))
