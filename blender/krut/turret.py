"""Tourelles d'angle : étage en surplomb sur consoles, corniche, flèche à arêtiers.

Décrites dans la fiche par un extra « tourelle » posé sur la façade qui les porte :
    u       milieu, le long de la façade          w, depth  largeur et profondeur du corps
    d       saillie du corps sur la façade         z, z1     dessous des consoles, dessus de la corniche
    faite   pointe de la couverture                epi       pointe de l'épi
    consoles nombre de consoles de face            wall, stone, roof  { material, color }
    openings  baies de la face, u depuis le milieu
Un extra « balcon_angle » pose un balcon qui tourne autour du pan coupé : z dessus de dalle, d saillie, retour longueur
sur chaque façade voisine.
Repère : u le long de la façade, z altitude, d vers la rue ; les moulures se mesurent depuis le nu du corps.
"""
from __future__ import annotations

import math

import numpy as np
from shapely import Polygon, unary_union

from . import facade as FA
from . import ornament as O
from .furniture import lathe
from .mesh import Frame

COVER = ("ardoise", "tuile_plate", "tuile_mecanique", "bac_acier", "bitume", "gravier")
BASE = [(-0.30, -0.78), (-0.25, -0.78), (-0.25, -0.70), (-0.27, -0.68), (-0.27, -0.22), (-0.23, -0.20), (-0.17, -0.13),
        (0.10, -0.13), (0.10, -0.10), (0.13, -0.09), (0.18, 0.00), (0.19, 0.00), (0.19, 0.05), (0.0, 0.12)]
CROWN = [(0.0, -0.62), (0.035, -0.62), (0.035, -0.50), (0.06, -0.485), (0.06, -0.44), (0.075, -0.40), (0.115, -0.355), (0.115, -0.335),
         (0.21, -0.325), (0.21, -0.20), (0.225, -0.19), (0.235, -0.12), (0.29, -0.05), (0.32, -0.035), (0.32, 0.0), (0.20, 0.04)]
CONSOLE = [(0.0, 0.0), (0.0, -0.46), (0.035, -0.475), (0.075, -0.46), (0.095, -0.425), (0.09, -0.38), (0.10, -0.33), (0.14, -0.27),
           (0.21, -0.225), (0.29, -0.215), (0.335, -0.18), (0.345, -0.13), (0.32, -0.085), (0.32, 0.0)]


def specs(state):
    """[(façade, extra), ...] des tourelles d'un état."""
    return [(f, x) for f in state.get("facades", []) for x in f.get("extras", []) if x["kind"] == "tourelle"]


def plan(f, x, grow=0.0):
    """Anneau direct du corps en plan : devant gauche, devant droit, derrière droit, derrière gauche."""
    F = Frame(f["a"], f["b"])
    u0, u1, d1, d0 = x["u"] - x["w"] / 2, x["u"] + x["w"] / 2, x["d"], x["d"] - x["depth"]
    g = grow
    return F, [F(u, 0, d)[:2] for u, d in ((u0 - g, d1 + g), (u1 + g, d1 + g), (u1 + g, d0 - g), (u0 - g, d0 - g))]


def clear(r, state):
    """Retire du toit relevé les pans qui sont ceux de la tourelle et prolonge les voisins dessous."""
    for f, x in specs(state):
        _, q = plan(f, x, 0.45)
        zone = Polygon(q)
        mine = [i for i, (c, _) in enumerate(r.cells) if c.intersection(zone).area > 0.6 * c.area]
        if not mine:
            continue
        hole = unary_union([r.cells[i][0] for i in mine]).buffer(0.02)
        keep = [(c, k) for i, (c, k) in enumerate(r.cells) if i not in mine]
        near = sorted({k for c, k in keep if c.distance(hole) < 0.15})
        if not near:
            continue
        for k in near:  # enveloppe basse des pans voisins
            part, a = hole, np.asarray(r.planes[k].abc, "f8")
            for j in near:
                g = a - np.asarray(r.planes[j].abc, "f8")
                if j != k and np.hypot(*g[:2]) > 1e-9:
                    c = np.array(hole.centroid.coords[0])
                    n = g[:2] / np.hypot(*g[:2])
                    o = c - n * (g[:2] @ c + g[2]) / np.hypot(*g[:2])
                    t = np.array([-n[1], n[0]]) * 200
                    part = part.intersection(Polygon([o - t, o + t, o + t - n * 400, o - t - n * 400]))
            old = [i for i, (_, q) in enumerate(keep) if q == k]
            if part.area > 1e-4:
                for g in getattr(part, "geoms", [part]):
                    i = max(old, key=lambda i: keep[i][0].buffer(0.05).intersection(g).area)
                    u = unary_union([keep[i][0], g.buffer(0.001)]).buffer(0)
                    keep[i] = (max(getattr(u, "geoms", [u]), key=lambda s: s.area), k)
        r.cells[:] = keep
        r.chimneys[:] = [c for c in r.chimneys if not zone.contains(_point(c))]
        r.dormers[:] = [d for d in r.dormers if not zone.contains(_point(d))]
    return r


def _point(o):
    from shapely import Point
    get = o.get if isinstance(o, dict) else lambda k: getattr(o, k, None)
    for k in ("o", "p", "c", "at", "xy", "center"):  # lucarnes : « o »
        if (v := get(k)) is not None:
            return Point(float(v[0]), float(v[1]))
    if get("x") is not None and get("y") is not None:  # souches
        return Point(float(get("x")), float(get("y")))
    return Point(1e9, 1e9)


def carve(m, state):
    """Volumes à ôter : ce qui, déjà construit, traverse la tourelle : gouttières, rives et acrotères du toit voisin."""
    for f, x in specs(state):
        _, q = plan(f, x, 0.02)
        c = np.asarray(q)
        e = np.roll(c, -1, 0) - c
        N = np.c_[e[:, 1], -e[:, 0], np.zeros(4)]  # vers l'extérieur
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        planes = [(n, float(n[:2] @ p)) for n, p in zip(N, c)] + [(np.array([0, 0, 1.0]), x["z1"]), (np.array([0, 0, -1.0]), -(x["z"] - 0.12))]
        # Tout sauf la couverture (gouttière, coffre, rive) est coupé aussi sur 50 cm de débord, et plus bas.
        _, g = plan(f, x, 0.5)
        c = np.asarray(g)
        wide = [(n, float(n[:2] @ p)) for n, p in zip(N, c)] + [planes[4], (planes[5][0], -(x["z"] - 0.9))]
        first = np.r_[0, np.cumsum([len(p) for p in m.P])]
        front = wide[:2] + [(-wide[0][0], -(planes[0][1] - 0.05)), wide[3], *wide[4:]]
        for i, P in enumerate(m.P):
            if not len(P):
                continue
            # Devant le corps, plus rien du toit ; derrière, la couverture vient buter contre lui.
            for cut in ((planes, front) if m.M[first[i]] in COVER else (wide,)):
                yield i, cut


def cut_out(m, state):
    """Applique carve : chaque triangle touché devient ses morceaux hors du volume."""
    ops = list(carve(m, state))
    if not ops:
        return
    first = np.r_[0, np.cumsum([len(p) for p in m.P])]
    M = np.array(m.M, object)
    mats = [list(M[a:b]) for a, b in zip(first, first[1:])]
    for i, cut in ops:
        P, N, U = m.P[i], m.N[i], m.UV[i]
        D = np.stack([P @ n - d for n, d in cut], -1)  # (K, 3 sommets, plans)
        hit = (D.min(1) < -1e-4).all(1)
        if not hit.any():
            continue
        out = [[], [], [], []]
        for k in np.flatnonzero(hit):
            poly = [np.r_[P[k, j], N[k, j], U[k, j]] for j in range(3)]
            for n, d in cut:
                h = [v[:3] @ n - d for v in poly]
                outer, inner = [], []
                for a, b, ha, hb in zip(poly, poly[1:] + poly[:1], h, h[1:] + h[:1]):
                    (outer if ha > 0 else inner).append(a)
                    if (ha > 0) != (hb > 0):
                        v = a + (b - a) * ha / (ha - hb)
                        outer.append(v), inner.append(v)
                for j in range(1, len(outer) - 1):
                    t = np.array([outer[0], outer[j], outer[j + 1]])
                    out[0].append(t[:, :3]), out[1].append(t[:, 3:6]), out[2].append(t[:, 6:]), out[3].append(k)
                poly = inner
                if len(poly) < 3:
                    break
        keep, src = ~hit, np.array(out[3], int)
        glue = lambda a, b, s: np.concatenate([a[keep], np.array(b).reshape(-1, *s)]) if len(src) else a[keep]
        m.P[i], m.N[i], m.UV[i] = glue(P, out[0], (3, 3)), glue(N, out[1], (3, 3)), glue(U, out[2], U.shape[1:])
        for key in ("T", "LM", "B"):
            a = getattr(m, key)[i]
            getattr(m, key)[i] = np.concatenate([a[keep], a[src]])
        mats[i] = [v for v, ok in zip(mats[i], keep) if ok] + [mats[i][k] for k in src]
    m.M = [v for q in mats for v in q]


def offset(path, d):
    """Ligne décalée de d vers la droite, angles en onglet."""
    p = np.asarray(path, "f8")
    t = np.diff(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.c_[t[:, 1], -t[:, 0]]
    out = [p[0] + n[0] * d]
    for i in range(1, len(p) - 1):
        b = n[i - 1] + n[i]
        b /= np.linalg.norm(b)
        out.append(p[i] + b * d / (b @ n[i]))
    return np.array([*out, p[-1] + n[-1] * d])


def corner_balcony(m, f, x, state, lod):
    """Balcon qui tourne autour d'un pan coupé et revient sur les deux façades voisines."""
    near = lambda p, q: math.dist(p, q) < 0.08
    prv = next((g for g in state["facades"] if near(g["b"], f["a"])), None)
    nxt = next((g for g in state["facades"] if near(g["a"], f["b"])), None)
    wall = [np.array(f["a"], "f8"), np.array(f["b"], "f8")]
    if prv:
        A = Frame(prv["a"], prv["b"])
        wall.insert(0, wall[0] - A.t[:2] * x["retour"])
    if nxt:
        B = Frame(nxt["a"], nxt["b"])
        wall.append(wall[-1] + B.t[:2] * x["retour"])
    z, d, mat, tint = x["z"], x["d"], x.get("slab", "gres_taille"), x["color"]
    P3 = lambda p, h: np.array([p[0], p[1], h])
    lip = 0.06
    rim = offset(wall, d - lip)
    # Les flancs rentrent de la moulure, pour que son nez tombe à la longueur voulue.
    rim[0] += (rim[1] - rim[0]) / np.linalg.norm(rim[1] - rim[0]) * lip
    rim[-1] += (rim[-2] - rim[-1]) / np.linalg.norm(rim[-2] - rim[-1]) * lip
    foot = lambda e, w, s: w + s / np.linalg.norm(s) * lip
    w0, w1 = foot(rim[0], wall[0], wall[1] - wall[0]), foot(rim[-1], wall[-1], wall[-2] - wall[-1])
    path = [w0, *rim, w1]
    if lod == 0:  # chant profilé dans le repère de la façade ; la sous-face s'arrête au pied de la moulure
        F = Frame(f["a"], f["b"])
        flat = lambda P: [((np.asarray(p) - f["a"]) @ F.t[:2], (np.asarray(p) - f["a"]) @ F.n[:2]) for p in P]  # noqa: E731
        O.slab(O.Local.of(m, F, lod).at(0, z, 0), flat(path), {**x, "nez": x.get("nez")}, 0.2, mat, tint, flat(wall[1:-1]))
    else:
        m.sweep([P3(p, z) for p in path], [(0, -0.2), (0, 0)], mat, tint, caps=False)
        inner = [p for p in wall[1:-1]][::-1]
        m.poly([P3(p, z) for p in [*path, *inner]], mat, tint, lm=False)
        m.poly([P3(p, z - 0.20) for p in [*path, *inner]][::-1], mat, O.shade(tint, 0.95), lm=False)
    k = x.get("console_u", 0.22)
    for W, u in ((A, A.L - k) if prv else (None, 0), (B, k) if nxt else (None, 0)):
        if W is None:
            continue
        G = O.Local.of(m, W, lod)
        G.z0 = f["z0"]
        if lod == 0:
            O.corbel(G, u, z - 0.2, 0.27, 1.05, 0, d * 0.86, mat, tint, n=6, ribs=x.get("rail") == "fer_forge_galbe")
        else:
            G.box(u - 0.13, u + 0.13, z - 0.65, z - 0.2, 0, d * 0.5, mat, tint)
    rail = offset(wall, d - 0.11)
    rail[0] += (rail[1] - rail[0]) / np.linalg.norm(rail[1] - rail[0]) * 0.11
    rail[-1] += (rail[-2] - rail[-1]) / np.linalg.norm(rail[-2] - rail[-1]) * 0.11
    s = np.diff(np.asarray(wall), axis=0)
    line = [wall[0] + s[0] / np.linalg.norm(s[0]) * 0.11, *rail, wall[-1] - s[-1] / np.linalg.norm(s[-1]) * 0.11]
    if x.get("rail") == "fer_forge_galbe" and lod == 0:  # d'un seul tenant : pas de jour entre deux pans
        F = Frame(f["a"], f["b"])
        G = O.Local.of(m, F, lod)
        G.z0 = f["z0"]
        flat = [((np.asarray(p) - f["a"]) @ F.t[:2], (np.asarray(p) - f["a"]) @ F.n[:2]) for p in line]
        O.swell(G.at(0, z, 0), flat, 0.98, x.get("rail_color") or O.IRON)
        return
    for a, b in zip(line, line[1:]):
        G = O.Local.of(m, Frame(a, b), lod)
        L = float(np.linalg.norm(np.asarray(b) - a))
        G.z0, G.iron = f["z0"], getattr(G, "iron", 1.0)
        O.rail_panel(G.at(0, z, 0), L, 0.98, x.get("rail", "fer_forge"), x.get("rail_color"), n=max(1, round(L / G.pitch)), near=z < f["z0"] + 9)


def extrude(m, F, u, z, prof, w, mat, tint, d=0.0):
    """Profil (d, z) épaissi de w autour de u."""
    L, R = [[F(s, z + b, d + a) for a, b in prof] for s in (u - w / 2, u + w / 2)]
    for i in range(len(prof)):
        j = (i + 1) % len(prof)
        if prof[i][0] > 1e-6 or prof[j][0] > 1e-6:
            m.quad(L[i], R[i], R[j], L[j], mat, tint)
    m.poly(R[::-1], mat, tint, lm=False)
    m.poly(L, mat, tint, lm=False)


def spire(m, F, x, uc, dc, hu, hd, lod):
    """Flèche à quatre pans : coyau à la base, arêtiers de zinc à ressauts, poinçon et épi."""
    z0, z1 = x["z1"] + 0.03, x["faite"]
    mat, tint = x["roof"]["material"], x["roof"]["color"]
    H = z1 - z0
    # Demi-largeurs relevées au LiDAR sur l'immeuble pilote : pente raide, évasée sur le dernier mètre.
    rise = [(0.985, 0.0), (0.83, 0.06), (0.695, 0.155), (0.545, 0.34), (0.375, 0.53), (0.205, 0.72), (0.04, 0.95)]
    ring = [[F(uc + su * hu * r, z0 + H * h, dc + sd * hd * r) for su, sd in ((-1, 1), (1, 1), (1, -1), (-1, -1))] for r, h in rise]
    for i in range(4):
        j, v = (i + 1) % 4, 0.0
        for A, B in zip(ring, ring[1:]):
            a, b, c, d = A[i], A[j], B[j], B[i]
            w0, w1 = math.dist(a, b), math.dist(d, c)
            s = math.dist((a + b) / 2, (c + d) / 2)
            U = np.array([[-w0 / 2, v], [w0 / 2, v], [w1 / 2, v + s], [-w1 / 2, v + s]])
            P = np.array([a, b, c, d])
            m.tris(P[[[0, 1, 2], [0, 2, 3]]], U[[[0, 1, 2], [0, 2, 3]]], mat, tint, lm=True)
            v += s
    if lod >= 2:
        return
    zinc = x.get("zinc", "#8f979c")
    for i in range(4):
        run = 0.0
        for A, B in zip(ring, ring[1:]):
            p, q = A[i], B[i]
            e = (q - p) / np.linalg.norm(q - p)
            for j, s in (((i + 1) % 4, 1), ((i - 1) % 4, -1)):  # une bavette sur chaque pan
                f = A[j] - p
                f = f - e * (f @ e)
                f /= np.linalg.norm(f)
                n = np.cross(f, e) * s
                w, t = min(0.10, 0.45 * math.dist(B[i], B[j])), 0.028
                a, b, c, d = p + n * t, p + f * w + n * t, q + f * w + n * t, q + n * t
                quad = (a, b, c, d) if s > 0 else (b, a, d, c)
                m.quad(*quad, "zinc", zinc)
                edge = (b - n * t, c - n * t, c, b)
                m.quad(*(edge if s > 0 else edge[::-1]), "zinc", zinc)
                if lod == 0:  # joints à recouvrement tous les 33 cm
                    L, k = np.linalg.norm(q - p), 0.33 - run % 0.33
                    while k < L:
                        o = p + e * k + n * t
                        m.box(o, f * (w + 0.006), e * 0.035, n * 0.014, "zinc", zinc, skip="z") if s > 0 else \
                            m.box(o + f * (w + 0.006), -f * (w + 0.006), e * 0.035, n * 0.014, "zinc", zinc, skip="z")
                        k += 0.33
            run += np.linalg.norm(q - p)
    top = F(uc, 0, dc)
    s = 12 if lod == 0 else 6
    lathe(m, [(0.15, z1 - 0.42), (0.125, z1 - 0.40), (0.075, z1 - 0.1), (0.05, z1), (0.075, z1 + 0.02), (0.05, z1 + 0.05), (0.035, z1 + 0.08),
              (0.09, z1 + 0.13), (0.105, z1 + 0.19), (0.085, z1 + 0.25), (0.03, z1 + 0.29), (0.022, z1 + 0.33),
              (0.012, x["epi"] - 0.02), (0.0, x["epi"])], "zinc", zinc, s, at=(top[0], top[1], 0))


def build(m, state, lod=0):
    if lod < 2:
        for f in state.get("facades", []):
            for x in f.get("extras", []):
                if x["kind"] == "balcon_angle":
                    corner_balcony(m, f, x, state, lod)
    for f, x in specs(state):
        F, q = plan(f, x)
        wall, stone = x["wall"], x["stone"]
        sm, sc = stone["material"], stone["color"]
        zb, z1 = x["z"], x["z1"]  # zb : lit de pose du corps, au-dessus de la mouluration basse
        ring = [np.array([*p, 0.0]) for p in q]
        u0, u1, d1 = x["u"] - x["w"] / 2, x["u"] + x["w"] / 2, x["d"]
        quo = dict(left=True, right=True, material=sm, color=sc, z0=zb + 0.1, z1=z1 - 0.6)
        ops = [{**o, "u": o["u"] + x["w"] / 2} for o in x.get("openings", [])]
        sides = [dict(key=f"tourelle_{i}", a=list(q[i]), b=list(q[(i + 1) % 4]), z0=zb + FA.SKIRT, z1=z1 - 0.3, certainty=f.get("certainty", 3), wall=wall, quoins=quo,
                      openings=ops if i == 0 else []) for i in range(4)]
        if lod < 2:
            FA.build_all(m, sides, lod)
            lift = lambda p, dz: [(a, b + dz) for a, b in p]
            m.sweep(ring, lift(BASE, zb), sm, sc, closed=True)
            m.sweep(ring, lift(CROWN, z1), sm, sc, closed=True)
            z = zb - 0.13
            if lod == 0:
                n = x.get("consoles", 4)
                c = 0.20
                for k in range(n):
                    extrude(m, F, u0 + 0.13 + (x["w"] - 0.26) * k / (n - 1), z, CONSOLE, c, sm, sc, d1 - 0.27)
                for a, b, s in ((q[1], q[2], 0.13), (q[3], q[0], x["depth"] - 0.13)):
                    extrude(m, Frame(a, b), s, z, CONSOLE, c, sm, sc, -0.27)
        else:
            for i in range(4):
                a, b = ring[i], ring[(i + 1) % 4]
                up = np.array([0, 0, 1.0])
                m.quad(a + up * zb, b + up * zb, b + up * z1, a + up * z1, wall["material"], wall["color"], lm=True)
        uc, dc = x["u"], d1 - x["depth"] / 2
        hu, hd = x["w"] / 2 + 0.22, x["depth"] / 2 + 0.22
        up = [F(uc + s * (x["w"] / 2 + 0.21), z1 + 0.035, dc + t * (x["depth"] / 2 + 0.21)) for s, t in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        m.poly(up, "zinc", x.get("zinc", "#8f979c"), lm=False)
        spire(m, F, x, uc, dc, hu, hd, lod)
