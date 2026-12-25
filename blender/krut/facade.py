"""Façade complète à partir d'une fiche (partie `facade` du schéma).

    build(m, facade, lod=0)                une façade isolée
    build_all(m, facades, lod=0)           toutes les façades d'un état : UV continus, corniches et chaînes en onglet

Le mur est découpé autour des baies, des zones et des oriels par `ornament.fill`. Niveau 2 : rien, la coque du
bâtiment (`roof.py`, `param.py`) porte alors la couleur.
"""
from __future__ import annotations

import math

import numpy as np

from shapely import unary_union

from . import ornament as O
from . import ancien, extras, signs, terrain, timber, windows
from .mesh import Frame, Mesh
from .ornament import Local, fill, h01, rect, shade

SKIRT = 0.25  # le mur descend un peu sous le trottoir, qui n'est jamais tout à fait plat
TINT = {"enduit_lisse": "#d9d0bf", "enduit_gratte": "#d2c8b6", "gravillon_lave": "#a59b8c", "enduit_ancien": "#d6cbb5", "brique": "#a9694f", "gres_taille": "#b39482", "gres_moellon": "#a98a78", "pierre_claire": "#cdbfa6",
        "beton": "#b5b0a6", "bardage_bois": "#8d6c4e", "metal": "#8f979b", "metal_peint": "#8f979b", "verre": "#d5dedb", "carrelage": "#c9c3b4", "bois_peint": "#6f5442", "zinc": "#8d9296",
        "enduit_vieux": "#bdb4a2", "enduit_tombe": "#b5a994", "enduit_torchis": "#bfb196", "torchis": "#a5855c", "brique_ancienne": "#8d5f4b", "planche_noircie": "#5b5148", "bois_ecaille": "#6d675b"}
REVEAL = {"brique": 0.2, "gres_taille": 0.22, "gres_moellon": 0.24, "pierre_claire": 0.22, "enduit_ancien": 0.2, "enduit_lisse": 0.17, "enduit_gratte": 0.17, "gravillon_lave": 0.14, "beton": 0.17, "bardage_bois": 0.14,
          "metal": 0.12, "verre": 0.12, "carrelage": 0.15, "enduit_vieux": 0.2, "enduit_tombe": 0.22, "enduit_torchis": 0.16, "torchis": 0.16, "brique_ancienne": 0.2, "planche_noircie": 0.12}
OLD = ("enduit_ancien", "enduit_vieux", "enduit_tombe", "enduit_torchis", "torchis", "gres_moellon", "planche_noircie")
BOARDS = ("bois_peint", "bois_ecaille")  # boiseries en zone : planches debout


def aged(f, L):
    """Matières d'un mur usé : l'enduit ancien vieillit s'il est très dégradé (`enduit_vieux` a ses propres îles, cernées) ; les enduits très
    abîmés, qui se répètent, restent sur de petits pans."""
    def old(m, w, h):
        big = m in ("enduit_tombe", "enduit_torchis") and max(w, h) > 6
        return "enduit_vieux" if big or m == "enduit_ancien" and (f.get("usure") or 0) >= 0.7 else m
    w = f["wall"]
    return {**f, "wall": {**w, "material": old(w["material"], L, f["z1"] - f["z0"])},
            "zones": [{**q, "material": old(q["material"], q.get("w", L), q["h"])} for q in f.get("zones", [])]}


def style(f, L):
    w = f["wall"]
    op, co = f.get("openings", []), (f.get("cornice") or {}).get("profile")
    rich = any((o.get("surround") or {}).get("crown", "aucun") != "aucun" for o in op) or co in ("denticules", "modillons")
    return dict(worn=bool(f.get("usure")), peel=(f.get("usure") or 0) >= 0.5, wall=(O.matter(w["material"]), w["color"]), shop=any(o["t"] == "vitrine" for o in op) or bool(f.get("signs")), steps=[x["u"] for x in f.get("extras", []) if x["kind"] in ("marches", "degres")], timber=bool(f.get("timber")), old=w["material"] in OLD or bool(f.get("timber")),
                ornate=rich and w["material"].startswith(("enduit", "pierre")),
                eared="brique" in {w["material"], *(q["material"] for q in f.get("zones", []))} and any((o.get("surround") or {}).get("crown") in ("fronton_triangle", "fronton_segment") for o in op), reveal=REVEAL.get(w["material"], 0.18), z0=f.get("_sol", f["z0"]), u0=0.0, u1=L,
                relief=timber.relief(f.get("timber")))


def finesse(f):
    """De 0,45 à 1 : grandes façades répétitives, ferronneries nombreuses, un peu moins de facettes par élément."""
    n = len(f.get("openings", [])) + 0.6 * sum(b["w"] + 2 * b["d"] for b in f.get("balconies", []) if b.get("rail", "fer_forge") in ("fer_forge", "fer_forge_galbe", "pierre"))
    return min(1.0, max(0.45, 24 / max(n, 1)))


# --------------------------------------------------------------------------- mur

class Wall:
    """Plan du mur : zones superposées, trous, saillie de base en tout point."""

    def __init__(self, f, L, z0, z1, holes):
        self.z = [(rect(0, L, z0, z1), O.matter(f["wall"]["material"]), f["wall"]["color"], 0.0)]
        self.turn = [O.matter(f["wall"]["material"]) in BOARDS or bool(f["wall"].get("vertical"))]  # lames debout
        for q in f.get("zones", []):
            u, w = max(q.get("u", 0.0), 0.0), q.get("w", L)
            a, b = q["z"], q["z"] + q["h"]
            a = z0 if a <= f["z0"] + 0.03 else a
            u1 = min(u + w, L)
            u, u1 = 0.0 if u < 0.02 else u, L if u1 > L - 0.02 else u1
            if u1 - u > 0.01 and b - a > 0.01:
                m = q["material"]
                self.z.append((rect(u, u1, max(a, z0), min(b, z1)), O.matter(m), q.get("color") or (f["wall"]["color"] if m == f["wall"]["material"] else TINT.get(m, f["wall"]["color"])), q.get("d", 0.0)))
                self.turn.append(O.matter(m) in BOARDS or bool(q.get("vertical")))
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

    def visible(self):
        """Partie visible de chaque zone, trous ôtés, en polygones shapely."""
        P = [ancien.poly(r) for r, *_ in self.z]
        no = unary_union([ancien.poly(h) for h in self.holes]) if self.holes else ancien.Polygon()
        return [p.difference(unary_union([*P[i + 1:], no])) for i, p in enumerate(P)]

    def levels(self):
        """[(saillie, polygone), ...] : surfaces du mur réunies par saillie."""
        out = {}
        for (_, _, _, d), g in zip(self.z, self.visible()):
            out.setdefault(round(d, 4), []).append(g)
        return [(d, unary_union(g)) for d, g in out.items()]

    def draw(self, G, ends, mate=None, wear=None):
        T = fill([(i, r) for i, (r, *_) in enumerate(self.z)], self.holes) if wear is None else {}
        at = [meet(ends, mate, alike("zones", r[0, 1], r[2, 1], d)) if i and d else ends for i, (r, _, _, d) in enumerate(self.z)]
        for i, t in T.items():
            _, m, c, d = self.z[i]
            ends = at[i]
            if d and (ends[0] or ends[1]):  # une zone en saillie va jusqu'à l'arête du bâtiment
                t = t.copy()
                t[..., 0] += np.where(t[..., 0] < 1e-4, -d * (ends[0] or 0), np.where(t[..., 0] > self.L - 1e-4, d * (ends[1] or 0), 0))
            O.plane(G, t, d, m, c, lm=True, turn=self.turn[i])  # boiseries : planches debout
        if wear is not None:  # mur ancien : taches, plaques, fissures
            wear.prepare(self)
            for i, ((_, m, c, d), g) in enumerate(zip(self.z, self.visible())):
                wear.region(g.difference(wear.cut), d, m, c, marks=m.startswith(ancien.MASONRY), turn=self.turn[i], ends=at[i])
            wear.finish(self)
            self.whole = wear.whole
        for i, (r, _, _, d) in enumerate(self.z):
            if i:
                self.edges(G, i, r, d, at[i])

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
                    if ax or not (u0 < e if s < 0 else u1 > self.L - e) or not O.closed(ends[side]):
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


def meet(ends, mate, same):
    """Bouts d'un relief aux angles du bâtiment, selon ce que porte la façade voisine : onglet ouvert si c'est le même
    relief, onglet fermé s'il diffère, coupe droite s'il n'y a rien (sinon on verrait à l'intérieur du relief)."""
    out = []
    for side, e in enumerate(ends):
        g = mate[side] if mate else None
        k = same(g, side) if e is not None and g else 2
        if k == 0:
            phi = 2 * math.atan(e)  # angle rentrant : le relief file jusqu'au mur voisin
            e = O.Cut(max(-1.5, min(1.5, 1 / math.tan(-phi)))) if phi < -0.35 else None
        out.append(O.Cut(e) if k == 1 else e)
    return out


def alike(field, z0, z1, d, profile=None):
    """Test pour `meet` : la façade voisine g porte-t-elle dans g[field] le même relief (2), un autre (1) ou aucun (0) ?"""
    def test(g, side):
        L, best = ancien.length(g), 0
        for q in g.get(field, []):
            u = q.get("u", 0.0)
            if q.get("d", 0.0) * d <= 0 or (u + q.get("w", L) < L - 0.02 if side == 0 else u > 0.02):
                continue
            a, b = q["z"], q["z"] + q["h"]
            if abs(b - z1) < 0.012 and (abs(a - z0) < 0.012 or field == "zones" and a < g["z0"] + 0.03) and abs(q["d"] - d) < 0.004 and q.get("profile") == profile:
                return 2
            if min(b, z1) - max(a, z0) > 0.4 * min(b - a, z1 - z0) and d > 0:
                best = 1
        return best
    return test


def neighbours(bays, S, L):
    """Partage les trumeaux : chambranles jumelés réduits, place libre pour les volets."""
    def gone(b, side):  # vantail disparu (`null` dans `angles`) : sa place revient au voisin
        own = b.o["shutters"].get("angles")
        return bool(own) and len(own) == 2 and own[side] is None
    for b in bays:
        b.gap = [b.ul - S["u0"] + 0.12, S["u1"] - b.ur + 0.12]
        b.room = [b.ul - S["u0"], S["u1"] - b.ur]  # mur réellement libre pour un volet : ni hors de la façade, ni sur l'encadrement voisin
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
            a.gap[1] = min(a.gap[1], g / 2 if both and not gone(b, 0) else g)
            b.gap[0] = min(b.gap[0], g / 2 if both and not gone(a, 1) else g)
            a.room[1] = min(a.room[1], g / 2 if both and not gone(b, 0) else g - b.wl)
            b.room[0] = min(b.room[0], g / 2 if both and not gone(a, 1) else g - a.wr)
    for b in bays:  # volets : une rangée se replie d'un bloc
        if b.o.get("shutters", {}).get("kind", "").startswith("battants"):
            w = b.w / (1 if b.w < 0.62 else 2)
            if min([x for i, x in enumerate(b.gap) if not gone(b, i)] or [9.0]) < w * 0.7:
                for q in bays:
                    if abs(q.zb - b.zb) < 0.4 and q.o.get("shutters", {}).get("kind") == b.o["shutters"]["kind"] == "battants_persiennes":
                        q.folded = True
    for b in bays:  # un chambranle ne dépasse pas la façade
        b.wl, b.wr = min(b.wl, max(b.ul - S["u0"], 0.005)), min(b.wr, max(S["u1"] - b.ur, 0.005))


def joints(G, bays, most=0.1):
    """Entre une vitrine et la porte ou la vitrine voisine, un reste de mur de moins de 10 cm devient un poteau : pierre de
    l'encadrement s'il y en a un, sinon menuiserie de la devanture."""
    shop = sorted((b for b in bays if b.t in ("vitrine", "porte", "porte_cochere")), key=lambda b: b.u)
    for i, a in enumerate(shop):
        b = next((q for q in shop[i + 1:] if min(a.zt, q.zt) - max(a.zb, q.zb) > 0.5), None)
        if b is None or "vitrine" not in (a.t, b.t) or a.d0 != b.d0:
            continue
        x0, x1 = a.ur + a.wr, b.ul - b.wl
        if not 0.009 < x1 - x0 <= most:
            continue
        stone = max((q for q in (a, b) if q.s), key=lambda q: q.sd, default=None)
        v = a if a.t == "vitrine" else b
        sash = v.o.get("sash") or {}
        m, c, e = (stone.smat, stone.stint, stone.sd) if stone else (windows.joinery({"material": "metal", **sash}), sash.get("color") or "#2e3234", 0.012)
        back = 0.0 if stone else min(a.depth, b.depth)  # sans encadrement, le poteau habille aussi les deux tableaux
        G.box(x0 - 0.003, x1 + 0.003, max(a.zb, b.zb), min(a.top, b.top), a.d0 - back, a.d0 + e, m, c, skip="d")


def face(G, f, L, S, ends=(None, None), extra=(), skirt=SKIRT, mate=None):
    """Mur, baies, bandeaux et colombages d'une face plane. extra : trous supplémentaires (oriels). mate : façades voisines."""
    ops = f.get("openings", [])
    top = O.skyline(f, L)
    lid = [O.lid(top, f["z1"])] if top else []
    w0 = Wall(f, L, f["z0"] - skirt, f["z1"], [])
    bays = []
    for o in ops:
        k = w0.label(o["u"], o["z"] + o["h"] / 2) or 0
        _, m, c, d = w0.z[k]
        bays.append(windows.Bay(o, {**S, "wall": (m, c)} if k else S, d, G.lod))
        if o["t"] in ("porte", "porte_cochere", "garage"):  # pierre au pied du mur, à côté de la porte
            b = bays[-1]
            j = [w0.label(u, o["z"] + 0.12) or 0 for u in (b.ul - b.wl - 0.08, b.ur + b.wr + 0.08)]
            b.foot = w0.z[j[0] or j[1]][1:]  # matière, teinte, saillie
    neighbours(bays, S, L)
    W = Wall(f, L, f["z0"] - skirt, f["z1"], [b.cut() for b in bays] + [np.asarray(h) for h in extra] + lid)
    W.lid = len(W.holes) - 1 if lid else None
    W.draw(G, ends, mate, ancien.Wear(G, f, L, bays, top) if f.get("usure") or f.get("plaques") else None)
    for b in bays:
        windows.build(G, b)
    joints(G, bays)
    for q in f.get("bands", []):
        band(G, q, L, S, bays, W, meet(ends, mate, alike("bands", q["z"], q["z"] + q["h"], q["d"], q.get("profile"))), extra, O.above(top, q["z"] + q["h"]) if top else ())
    if f.get("timber"):
        holes = []
        for b in bays:
            X = b.outer() if b.s else b.path
            holes.append((X[:, 0].min(), X[:, 0].max(), min(X[:, 1].min(), b.zb - (b.sill_h if b.has_sill else 0.05 if not b.s else 0.0)), X[:, 1].max()))
        holes += [(np.min(h, 0)[0], np.max(h, 0)[0], np.min(h, 0)[1], np.max(h, 0)[1]) for h in extra]
        timber.build(G.m, Frame((0, 0), (L, 0)), f, G.lod, holes, G)
    return bays, W


def band(G, q, L, S, bays, W, ends, extra, cut=()):
    """Bandeau. q peut porter u et w (assises de refend, corniche d'une baie) ; cut : parties à laisser libres.
    Il s'arrête à une baie et au bord d'une zone en retrait de 10 à 30 cm (porte creusée) ; au-delà, c'est une loggia, il passe."""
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
    for r, _, _, k in W.z:
        if -0.301 < k < -0.1 and r[0, 1] < z + h - 0.03 and r[2, 1] > z + 0.03 and (r[0, 0] > u0 + 0.05 or r[2, 0] < u1 - 0.05):
            cut.append((r[0, 0], r[2, 0]))
    cut += [(np.min(h_, 0)[0], np.max(h_, 0)[0]) for h_ in extra if np.min(h_, 0)[1] < z + h and np.max(h_, 0)[1] > z]
    prof = O.band_profile(q.get("profile", "plat"), h, d) if q.get("profile") != "refend" else [(0, 0), (d, 0.008), (d, h - 0.008), (0, h)]
    if G.lod:
        prof = [(0, 0), (d, 0), (d, h), (0, h)]
    for a, b in O.free(u0, u1, cut):
        if b - a < 0.12 and b - a < u1 - u0 and q.get("profile") != "refend" and (a == 0 and O.closed(ends[0]) or b == L and O.closed(ends[1])):
            continue  # bout perdu entre une porte et l'angle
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
    O.wrap(G, path, z, prof, m, c, caps=(O.closed(end0), O.closed(end1)), ends=(end0, end1))


# --------------------------------------------------------------------------- oriels

def plan(o, ops):
    """Tracé en plan d'un oriel : [(u, d), ...] du mur au mur. `plan` : tracé relevé, sinon forme type."""
    u, w, d = o["u"], o["w"], o["d"]
    if o.get("plan"):
        return O.outline(o["plan"])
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


def span(q, a, b, k):
    """Part d'une zone ou d'un bandeau d'oriel qui tombe sur le pan [a, b] ; sans `u`, tout le tour. k : échelle du pan."""
    if "u" not in q:
        return [{x: y for x, y in q.items() if x != "w"}]
    s, e = max(q["u"], a), min(q["u"] + q.get("w", b - a), b)
    return [{**q, "u": (s - a) * k, "w": (e - s) * k}] if b - a > 0.05 and e - s > 0.03 else []


def oriel(G, o, f, S, z1, cover):
    """Oriel : faces percées, bandeaux et allèges par étage (`bands`, `zones`), larmier et petit toit. `dessous` : culot
    mouluré, plat, ou consoles sous une dalle plate."""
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
        mid = o["u"] + o["w"] / 2
        for x in f.get("extras", []):  # baies des côtés, droits ou en biais : {"kind": "fenetre_laterale", u, z, w, h}, u à gauche ou à droite du milieu
            if x["kind"] == "fenetre_laterale" and abs(db - da) > abs(ub - ua) and (x["u"] < mid) == (ua + ub < 2 * mid) and o["u"] - 0.1 <= x["u"] <= o["u"] + o["w"] + 0.1 and z <= x["z"] < z + h:
                ref = next((y for y in ops if abs(y["z"] - x["z"]) < 0.3), {})
                mine.append({**{k: v for k, v in ref.items() if k not in ("shutters", "guard")}, "t": "fenetre", "u": Li / 2, "z": x["z"], "w": min(x.get("w", 0.6), Li - 0.2), "h": x["h"]})
        sub = {**{k: f[k] for k in ("a", "b", "certainty", "sources")}, "z0": z, "z1": z + h, "wall": wall, "openings": mine}
        k = Li / (ub - ua) if ub - ua > 0.05 else 1.0
        own = [y for q in o.get("bands", []) for y in span(q, ua, ub, k)]
        if f.get("bands") or own:
            sub["bands"] = [q for q in f.get("bands", []) if q["z"] > z + 0.05 and q["z"] + q["h"] < z + h + 0.02 and not ("u" in q and own)] + own
        if o.get("zones"):
            sub["zones"] = [y for q in o["zones"] for y in span(q, ua, ub, k)]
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
    under = o.get("dessous", "culot")
    if not grounded and under != "culot":  # dessous plat, au besoin porté par des consoles
        G.poly([(u, z, y) for u, y in P], m, shade(c, 0.9))
        far = [p[0] for p in P if p[1] > 0.75 * max(q[1] for q in P)]  # sous la face, pas sous les pans coupés
        for x in np.linspace(far[0] + 0.2, far[-1] - 0.2, o.get("consoles") or max(2, round(w / 1.6))) if under == "consoles" else ():
            D = 0.85 * float(np.interp(x, [p[0] for p in P], [p[1] for p in P]))
            if D > 0.1:
                O.corbel(G, x, z, 0.24, min(1.0, 0.9 * D + 0.2), 0, D, m, c, n=5 if G.lod == 0 else 2)
    elif not grounded:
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
    """Ajoute une façade isolée à m. u0 : abscisse de départ des UV. ends : tangentes des onglets d'angle."""
    for f, j in ancien.storeys(facade):
        level(m, f, lod, u0, ends, jetty=j)


def level(m, facade, lod=0, u0=0.0, ends=(None, None), mate=None, roof=None, jetty=None):
    """Une façade, ou un étage de façade à encorbellement (jetty). mate : façades voisines ; roof : triangles du toit
    déjà posé (voir build_all)."""
    if lod >= 2:
        return
    first, tri = len(m.P), len(m.M)
    whole, facade = facade, ancien.flat(facade)
    flat = Frame(facade["a"], facade["b"])
    back = facade.get("setback") or 0.0
    if abs(back) > 0.005:
        facade = retreat(facade, back, ends)
    F = Frame(facade["a"], facade["b"])
    L = F.L
    f = courses(recesses(aged(facade, L), L), L, lod)
    top = O.skyline(f, L)
    seed = int(h01(*map(float, (x for p in f.get("_ab", (f["a"], f["b"])) for x in p))) * 2**32)
    G = Local.of(m, F, lod, q=finesse(f) if lod == 0 else 0.45, uv=(u0, 0.0), seed=seed)
    S = style(f, L)
    G.z0, G.iron, G.worn = S["z0"], iron_budget(f), S["worn"]
    S["haut"] = ancien.raised(f)
    if getattr(m, "epoch", None):
        S["rue"] = street(m.epoch, whole, flat, G, S["z0"])
    ors = f.get("oriel", [])
    main = {**f, "openings": [o for o in f.get("openings", []) if not any(inside(q, o) for q in ors)]}
    if ors and f.get("timber"):
        t = f["timber"]
        main["timber"] = {**t, "members": [x for x in t["members"] if not any(q["u"] - 0.05 <= min(x[0], x[2]) and max(x[0], x[2]) <= q["u"] + q["w"] + 0.05 and q["z"] <= (x[1] + x[3]) / 2 <= q["z"] + q["h"] for q in ors)]}
    bays, W = face(G, main, L, S, ends, [rect(max(0.004, q["u"]), min(L - 0.004, q["u"] + q["w"]), q["z"], min(q["z"] + q["h"], f["z1"])) for q in ors], mate=mate, skirt=0.0 if "_sol" in f else foot(f))
    plans = [oriel(G, q, f, S, f["z1"], None) for q in ors]
    if back > 0.05:
        niche(G, f, L, back, ends)
    if "_coupe" in f and lod == 0:  # mur coupé à mi-hauteur : une lèvre derrière chaque bord, les deux bombements n'étant pas tout à fait les mêmes
        x, z = np.linspace(0, L, max(3, int(L / 0.6) + 1)), f["z1"] if f["_coupe"] else f["z0"]
        q = [[(a, z, -0.06), (b, z, -0.06), (b, z, 0), (a, z, 0)] for a, b in zip(x, x[1:])]
        G.quads([p[::-1] for p in q] if f["_coupe"] else q, O.matter(f["wall"]["material"]), f["wall"]["color"])
    if jetty:
        ancien.jetty(G, f, L, jetty, back, ends)
    if top and (len(top) > 5 or any(q[0] - p[0] < 0.25 * abs(q[1] - p[1]) for p, q in zip(top, top[1:]))):
        O.parapet(G, top, L, S["wall"][0], S["wall"][1])
    c = f.get("cornice")
    if c:
        ce = meet(ends, mate, same_cornice(c, f["z1"]))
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
            part = [(max(c.get("u", 0.0), 0.0), min(c.get("u", 0.0) + c.get("w", L), L))] if "u" in c or "w" in c else None
            O.cornice(G.at(0, 0, base, uv=G.uv) if base else G, L, f["z1"], c, mat, tint, ce, part)
        else:  # la corniche contourne avant-corps et oriels
            kind = c.get("profile", "simple")
            follow(G, path, f["z1"] - c["h"], O.cornice_profile(kind, c["h"], c["d"], lod), mat, tint, *ce)
            if kind in ("denticules", "modillons") and lod == 0:
                for (a, da), (b, db) in zip(path, path[1:]):
                    if b - a > 0.6 and abs(da - db) < 0.01:
                        O.cornice_blocks(G.at(0, 0, da, uv=G.uv), a, b, f["z1"], c, mat, tint)
        if roof is not None and not top and not back:
            soffit(G, F, L, f["z1"], c, mat, tint, ce, roof, bent=ancien.Shape(whole, flat, flat.L, lod=lod, bent=True) if whole.get("arrondi") else None)
    q = f.get("quoins")
    if q:
        mat = q.get("material") or "gres_taille"
        high = q.get("z1", f["z1"] - (c["h"] if c else 0))
        bot = q.get("z0", f["z0"])
        qe = meet(ends, mate, lambda g, side: 2 if (g.get("quoins") or {}).get(("right", "left")[side]) else 0)
        for side, u in (("left", 0.02), ("right", L - 0.02)):
            own = q.get(side)
            if own:  # un côté peut avoir ses longueurs de blocs et ses altitudes
                own = own if isinstance(own, dict) else {}
                O.quoins(G, L, {side: True, "w": own.get("w") or q.get("w")}, max(bot, own.get("z0", bot)), min(high, own.get("z1", high), O.top_at(f, u) - (c["h"] if c else 0)), mat, q.get("color") or TINT.get(mat, "#b39482"), qe, base=W.base)
    rounds = [x for x in f.get("extras", []) if x["kind"] == "balcon_demi_rond"]
    for b in f.get("balconies", []):
        r = any(abs(x["z"] - b["z"]) < 0.4 and b["u"] - 0.1 < x["u"] < b["u"] + b["w"] + 0.1 for x in rounds)
        O.balcony(G, {**b, "round": True} if r else b, L, f["wall"]["material"], stones(f), 0.0, S["eared"])
    cloth = [x for x in f.get("extras", []) if x["kind"] == "store_banne" and "w" in x and "h" in x]
    for s in f.get("signs", []):
        on = next((x for x in cloth if s.get("kind") == "store" and extras.left(x, f, L) - 0.1 < s["u"] + s["w"] / 2 < extras.left(x, f, L) + x["w"] + 0.1 and abs(x["z"] - s["z"]) < 1.2), None)
        if on:  # inscription sur le lambrequin d'un store déjà décrit
            z, h, d = extras.valance(on)
            signs.build(G, {**s, "kind": "peint", "bg": None, "z": z + 0.1 * h, "h": 0.8 * h, "color": s.get("color") or "#f1ede2"}, d)
            continue
        signs.build(G, s, seat(s, f, bays, W, ors))
    for x in f.get("extras", []):
        extras.build(G, x, f, W, S, bays)
    if f.get("salissure"):
        O.grime(G, first, tri, f, L, float(f["salissure"]))
    us = float(f.get("usure") or 0.0)
    if us:
        soft = [0.02 + 0.05 * min(us, float(g.get("usure") or 0.0)) if g and g.get("usure") and lod == 0 and not braced(facade, g, p) else 0
                for g, p in zip(mate or (None, None), (facade["a"], facade["b"]))]  # de loin, l'arête adoucie ne se voit pas
        ancien.Shape(f, F, L, seed, ends, soft, lod).apply(m, first, tri, getattr(W, "whole", ()))
    if whole.get("arrondi"):
        ancien.Shape(whole, flat, flat.L, lod=lod, bent=True).apply(m, first, tri)


def braced(f, g, p):
    """Angle p de deux façades dont une étroite (tourelle), tenu par un poteau de colombage : son arête reste vive, sinon l'arrondi
    recoupe chaque bois."""
    def post(q):
        L = math.dist(q["a"], q["b"])
        e = 0.0 if math.dist(q["a"], p) < math.dist(q["b"], p) else L
        return any(abs(x[0] - x[2]) < 0.05 and abs(x[1] - x[3]) > 0.6 and abs(x[0] - e) < 0.2 for x in (q.get("timber") or {}).get("members", []))
    return min(math.dist(f["a"], f["b"]), math.dist(g["a"], g["b"])) < 2.5 and (post(f) or post(g))


def street(epoch, whole, flat, G, z0):
    """Altitude de la rue de l'époque en (u, d) de la façade ; z0, le pied de la fiche, là où le sol n'est pas connu."""
    def at(u, d):
        p = G.o + np.array([[u, 0.0, d]]) @ G.R
        if whole.get("arrondi"):
            R, o = np.stack([flat.t, [0, 0, 1.0], flat.n]), np.array([*flat.a[:2], 0.0])
            p = ancien.Shape(whole, flat, flat.L, bent=True).bend((p - o) @ R.T, np.array([[0, 0, 1.0]]))[0] @ R + o
        z = float(terrain.soil(epoch, p[:, :2])[0])
        return z if math.isfinite(z) else z0
    return at


def same_cornice(c, z1):
    def test(g, side):
        q = g.get("cornice")
        if not q or min(z1, g["z1"]) - max(z1 - c["h"], g["z1"] - q["h"]) < 0.3 * min(c["h"], q["h"]):
            return 0
        same = abs(z1 - g["z1"]) < 0.012 and abs(c["h"] - q["h"]) < 0.012 and abs(c["d"] - q["d"]) < 0.012 and c.get("profile") == q.get("profile") and not g.get("top")
        return 2 if same else 1
    return test


def soffit(G, F, L, z1, c, mat, tint, ends, roof, limit=1.3, bent=None):
    """Coffre entre la corniche et un égout plus haut ou en pente : sans lui, un pan de mur nu apparaît dessous.
    bent : courbure appliquée plus tard à la façade ; l'égout se cherche à l'aplomb du mur déjà courbé."""
    d, r = 0.88 * c["d"], min(0.035, 0.2 * c["d"])
    u, z = np.linspace(0.06, L - 0.06, max(5, int(L / 0.6))), []
    for e in (d, d + r):  # au nu de la planche et au nez du listel : le toit y est déjà plus bas
        x, y = u, np.full(len(u), e)
        if bent:
            x, _, y = bent.bend(np.stack([u, 0 * u, y], -1), np.tile((0.0, 0.0, 1.0), (len(u), 1)))[0].T
        z.append(overhead(roof, F, x, y, z1 - 0.05))
    z = np.where(np.isinf(z[1]), z[0], np.minimum(*z))
    ok = z < z1 + limit
    if ok.mean() < 0.6:
        return
    z = np.maximum(np.interp(u, u[ok], z[ok]), z1)
    if z.max() < z1 + 0.04:
        return
    p = np.c_[u, z]
    p[[0, -1], 0] = 0.0, L
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]  # ligne simplifiée à 1 cm près
    while todo:
        i, j = todo.pop()
        if j > i + 1:
            e = np.abs(p[i:j + 1, 1] - np.interp(p[i:j + 1, 0], p[[i, j], 0], p[[i, j], 1]))
            k = i + int(e.argmax())
            if e.max() > 0.01:
                keep.add(k)
                todo += [(i, k), (k, j)]
    p = p[sorted(keep)]
    p[:, 1] -= max(0.0, (np.interp(u, *p.T) - z).max())  # jamais au-dessus de la couverture
    rows = []
    for y, a in ((None, d), (-0.075, d), (-0.06, d + r), (0.0, d + r)):  # planche, puis listel sous l'égout
        h = np.full(len(p), z1 - 0.01) if y is None else np.maximum(p[:, 1] + y, z1 - 0.009 + 0.001 * a)
        x = p[:, 0].copy()
        x[0], x[-1] = -a * (ends[0] or 0), L + a * (ends[1] or 0)
        rows.append(np.c_[x, h, np.full(len(p), a)])
    G.skin(np.stack(rows), mat, tint, 20)
    for s, e in ((0, ends[0]), (-1, ends[1])):
        if O.closed(e):
            a, b, h = rows[0][s], rows[-1][s], [(rows[0][s][0], z1 - 0.01, 0.0), (rows[0][s][0], p[s, 1], 0.0)]
            q = [h[0], tuple(a), (a[0], b[1], a[2]), h[1]]
            G.quads([q if s == 0 else q[::-1]], mat, tint)


def overhead(tris, F, u, d, z0):
    """Altitude du premier triangle au-dessus de z0, à l'aplomb des points (u, d) ; infini s'il n'y en a pas."""
    d = np.broadcast_to(d, len(u))
    o = np.asarray(F(0, 0, 0)[:2])
    t, n = np.asarray(F.t[:2]), np.asarray(F.n[:2])
    q = tris[..., :2] - o
    U, D, Z = q @ t, q @ n, tris[..., 2]
    k = (U.min(1) < u.max()) & (U.max(1) > u.min()) & (D.min(1) < d.max()) & (D.max(1) > d.min()) & (Z.max(1) > z0)
    U, D, Z = U[k], D[k], Z[k]
    s = (U[:, 1] - U[:, 0]) * (D[:, 2] - D[:, 0]) - (U[:, 2] - U[:, 0]) * (D[:, 1] - D[:, 0])
    k = np.abs(s) > 1e-6  # les faces verticales ne comptent pas
    U, D, Z, s = U[k], D[k], Z[k], s[k]
    out = np.full(len(u), np.inf)
    for i, x in enumerate(u):
        a = ((x - U[:, 0]) * (D[:, 2] - D[:, 0]) - (U[:, 2] - U[:, 0]) * (d[i] - D[:, 0])) / s
        b = ((U[:, 1] - U[:, 0]) * (d[i] - D[:, 0]) - (x - U[:, 0]) * (D[:, 1] - D[:, 0])) / s
        j = (a >= 0) & (b >= 0) & (a + b <= 1)
        z = Z[j, 0] + a[j] * (Z[j, 1] - Z[j, 0]) + b[j] * (Z[j, 2] - Z[j, 0])
        z = z[z > z0]
        if len(z):
            out[i] = z.min()
    return out


def retreat(f, back, ends):
    """Façade reculée de `back` derrière la ligne a-b. Aux angles en onglet, elle se raccourcit avec ses voisines reculées."""
    F = Frame(f["a"], f["b"])
    c0, c1 = f.get("_coin", (0.0, 0.0))
    e0, e1 = back * (ends[0] or 0.0) + c0, back * (ends[1] or 0.0) + c1
    return shift({**f, "a": F(e0, 0, -back)[:2].tolist(), "b": F(F.L - e1, 0, -back)[:2].tolist()}, e0)


def shift(f, e0):
    """La même façade, ses abscisses comptées depuis un point e0 plus loin."""
    out = {**f}
    if e0:
        for k in ("openings", "balconies", "oriel", "signs", "extras", "zones"):
            out[k] = [{**x, "u": x["u"] - e0} if "u" in x else x for x in f.get(k, [])]
        if f.get("top"):
            out["top"] = [[u - e0, z] for u, z in f["top"]]
        if f.get("plaques"):
            out["plaques"] = [{**x, "poly": [[u - e0, z] for u, z in x["poly"]]} for x in f["plaques"]]
        if f.get("timber"):
            out["timber"] = {**f["timber"], "members": [[x[0] - e0, x[1], x[2] - e0, *x[3:]] for x in f["timber"]["members"]]}
    return out


def niche(G, f, L, back, ends):
    """Joues et sol entre un mur en recul et la ligne a-b."""
    m, c = O.matter(f["wall"]["material"]), f["wall"]["color"]
    e, z0 = 0.02, f["z0"] - foot(f)  # joue décalée de 2 cm : jamais dans le plan de la façade voisine
    free = f.get("_ouvert", ())
    if ends[0] is None and "gauche" not in free:
        z = O.top_at(f, 0.0)
        G.quads([[(e, z0, back), (e, z0, 0), (e, z, 0), (e, z, back)], [(0, z0, back), (e, z0, back), (e, z, back), (0, z, back)]], m, c, lm=True)
    if ends[1] is None and "droite" not in free:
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
    n = sum((b["w"] + 2 * b["d"]) / 0.4 for b in f.get("balconies", []) if b.get("rail", "fer_forge").startswith("fer_forge"))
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
    if "d" in s:  # relevée : au-dessus d'un fronton, sur un auvent...
        return s["d"]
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
        if q["z"] < z + h and q["z"] + q["h"] > z and q.get("u", 0.0) < u + w and q.get("u", 0.0) + q.get("w", 99.0) > u:
            d = max(d, q["d"])
    for b in bays:
        if b.s and b.ul - b.wl < u + w and b.ur + b.wr > u and b.zb < z + h:
            W_ = b.w + b.wl + b.wr
            if b.top > z:
                d = max(d, b.d0 + b.sd)
            if b.crown and b.top + 0.1 + {"fronton_triangle": 0.24, "fronton_segment": 0.2}.get(b.crown, 0.08) * W_ > z:  # devant la moulure du fronton
                d = max(d, b.d0 + b.sd + 0.13)
    on = [q for q in f.get("signs", []) if q is not s and s.get("kind") != "bandeau" and not s.get("bg") and (q.get("kind") or ("bandeau" if q.get("bg") else "")) == "bandeau"
          and q["u"] <= u + w / 2 <= q["u"] + q["w"] and q["z"] <= z + h / 2 <= q["z"] + q["h"]]
    return seat(on[0], f, bays, W, ors) + 0.05 if on else d  # deuxième inscription sur un même panneau


def dated(facades, e, bati):
    """Ce qui dépend de l'état, noté par le toit déjà posé : teinte des descentes, et lignes aériennes, coupées aujourd'hui."""
    if e.get("bati") != bati:
        return facades

    def now(x):
        if x["kind"] in ("descente", "gouttiere"):
            return {**x, "color": x.get("color") or e["zinc"]}
        return {"coupe": True, **x} if x["kind"] == "support_cables" and e["actuel"] and "fils" not in x else x
    return [{**f, "extras": [now(x) for x in f["extras"]]} if f.get("extras") else f for f in facades]


def foot(f):
    """Descente du mur sous z0 : 25 cm jusque dans le sol, ou seulement jusqu'au haut de la façade du dessous."""
    return 0.0 if f.get("pied") is False else f.get("_pied", SKIRT)


def over(f, g):
    """f commence-t-elle au-dessus de g, à moins de 2 m en avant ou en arrière ? Son pied n'est alors pas au sol."""
    if not (f["z0"] > g["z0"] + 1.8 and g["z1"] > f["z0"] - 1.5):
        return False
    a, b, p, q = (np.array(x, "f8") for x in (f["a"], f["b"], g["a"], g["b"]))
    t, s = (b - a) / math.dist(a, b), (q - p) / math.dist(p, q)
    u = sorted(((p - a) @ t, (q - a) @ t))
    return t @ s > 0.95 and abs((p - a) @ (-t[1], t[0])) < 2.0 and min(u[1], math.dist(a, b)) - max(u[0], 0) > 0.5 * math.dist(a, b)


def crossing(g, f, s, end):
    """Point où la façade f rencontre le mur de g reculé de s, au bout `end` de g (0 : début, 1 : fin), et ce qu'il ôte à la longueur de g."""
    a, b, p = (np.array(x, "f8") for x in (g["a"], g["b"], f["a"]))
    L = math.dist(a, b)
    t, v = (b - a) / L, np.array(f["b"], "f8") - p
    o = a - s * np.array([t[1], -t[0]])
    k = t[0] * v[1] - t[1] * v[0]
    x = ((p - o)[0] * v[1] - (p - o)[1] * v[0]) / k if abs(k) > 0.3 * math.hypot(*v) else L * end
    return o + t * x, L - x if end else x


def hollow(f, facades):
    """Étages d'une façade. Sous un encorbellement voisin marqué `ouvert`, le rez-de-chaussée s'arrête au mur en recul au lieu de
    fermer le vide par une joue."""
    out = ancien.storeys(f)
    own = {s for j in ancien.jetties(f)[:1] for s in j.get("ouvert", ())}
    if own:
        s, coin = min(ancien.jetties(f)[0]["saillie"], f.get("setback") or 0.0), [0.0, 0.0]
        for i, (side, p, q) in enumerate((("gauche", "a", "b"), ("droite", "b", "a"))):
            g = next((g for g in facades if g is not f and math.dist(g[q], f[p]) < 0.08), None) if side in own and s > 0.1 else None
            if g:
                coin[i] = crossing(f, g, s, i)[1]
        out[0] = ({**out[0][0], "_ouvert": own, "_coin": coin}, None)
    for g in facades:
        for j in ancien.jetties(g)[:1] if g is not f else ():
            s = min(j["saillie"], g.get("setback") or 0.0)
            for side, p, q in (("gauche", "a", "b"), ("droite", "b", "a")):  # le bout gauche de g touche le bout droit de f
                if side not in j.get("ouvert", ()) or s < 0.1 or math.dist(g[p], f[q]) > 0.08 or not f["z0"] + 0.5 < j["z"] < out[0][0]["z1"] + 0.6:
                    continue
                low = out[0][0]
                if low["z1"] > j["z"] + 0.05:
                    ab = (low["a"], low["b"])  # même bombement au-dessus et au-dessous de la coupe
                    (low, _), (up, _) = ancien.storeys(low, [{"z": j["z"], "saillie": 0.0}])
                    low, up = {**low, "_ab": ab, "_coupe": 1}, {**up, "_ab": ab, "_coupe": 0}
                    out[:1] = [(low, None), (up, None)]
                p = crossing(g, f, s, "ab".index(p))[0].tolist()
                low = {**low, "b": p} if q == "b" else shift({**low, "a": p}, math.dist(low["a"], p))
                out[0] = (low, None)
    return out


def build_all(m: Mesh, facades: list, lod: int = 0):
    """Toutes les façades d'un état. Celles qui se suivent (b de l'une = a de l'autre) partagent angles et UV.
    Si le toit du bâtiment est déjà dans m, l'espace entre corniche et égout est fermé."""
    facades = dated(facades, getattr(m, "etat", None) or {}, m.bati)
    jet = [(g, j) for f in facades for g, j in hollow(f, facades)]
    facades = [g for g, _ in jet]
    under = [[g["z1"] for g in facades if "pied" not in f and over(f, g)] for f in facades]
    facades = [{**f, "_pied": min(SKIRT, max(0.0, f["z0"] - max(z)))} if z else f for f, z in zip(facades, under)]
    e = getattr(m, "etat", None) or {}
    if e.get("bati") == m.bati and e.get("sol") is not None:  # à un étage au-dessus du pied du bâtiment, le mur n'est plus éclaboussé ; plus bas, ce peut être une cour ou un quai
        facades = [{**f, "_haut": True} if f["z0"] > e["sol"] + 2.4 and "_sol" not in f else f for f in facades]

    def near(p, q):
        return math.dist(p, q) < 0.08

    def pick(i, p, end):  # parmi les façades superposées, celle qui partage le plus de hauteur
        f = facades[i]
        c = [(min(f["z1"], g["z1"]) - max(f["z0"], g["z0"]), -j) for j, g in enumerate(facades) if j != i and near(p, g[end])]
        return -max(c)[1] if c and max(c)[0] > 0.3 else None
    nxt = [pick(i, f["b"], "a") for i, f in enumerate(facades)]
    for i, j in enumerate(nxt):  # deux murs alignés à quelques centimètres l'un de l'autre : le premier va jusqu'au second
        if j is not None:
            p, q, r = (np.array(x, "f8") for x in (facades[i]["a"], facades[i]["b"], facades[j]["a"]))
            t, v = (q - p) / math.dist(p, q), r - q
            if v @ t > 0.004 and abs(v[0] * t[1] - v[1] * t[0]) < 0.03 and ancien.tangents(facades[j])[0] @ t > 0.995 and not facades[i].get("plan"):
                facades[i] = {**facades[i], "b": (q + (v @ t) * t).tolist()}
    prv = [pick(i, f["a"], "b") for i, f in enumerate(facades)]
    size = [ancien.length(f) for f in facades]
    dirs = [ancien.tangents(f) for f in facades]

    def tan(i, j):
        if None in (i, j) or abs((facades[i].get("setback") or 0) - (facades[j].get("setback") or 0)) > 0.02:
            return None
        a, b = dirs[i][1], dirs[j][0]
        phi = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
        return max(-1.8, min(1.8, math.tan(phi / 2)))
    u = [None] * len(facades)
    for i in sorted(range(len(facades)), key=lambda i: prv[i] is not None):
        j, s = i, 0.0
        while j is not None and u[j] is None:
            u[j], s, j = s, s + size[j], nxt[j]
    mine = [p for p, b in zip(m.P, m.B) if len(b) and b[0] == m.bati] if lod < 2 else []
    roof = np.concatenate(mine) if mine else None
    full = [courses(recesses(f, r), r, lod) for f, r in zip(facades, size)]
    first = len(m.P)
    for i, f in enumerate(facades):
        level(m, f, lod, u[i] or 0.0, (tan(prv[i], i), tan(i, nxt[i])), [None if j is None else full[j] for j in (prv[i], nxt[i])], roof, jet[i][1])
    ancien.even(m, first)
