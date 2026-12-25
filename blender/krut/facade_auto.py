"""Fenêtres des murs vus de loin : murs sans relevé (data/auto/<îlot>.json) et murs relevés, dont seul le détail de près était construit.

Niveau 2 : une vitre de deux triangles, collée au mur déjà construit, sur une plaque de deux triangles qui figure l'encadrement ou les volets.
Une baie n'est posée que si le mur existe bien derrière elle : un voisin accolé, un autre toit ou un mur disparu l'effacent.
Niveaux 0 et 1 : `dress` rend ces murs au kit de façade, qui les construit en version simple.
"""
from __future__ import annotations

import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .mesh import rgb
from .terrain import foot, raised, wall_base

DATA = Path(__file__).resolve().parents[2] / "data" / "auto"
FRAME = "#e6e3da"
STONE = "#cfc5b4"
WOOD = "#6d5a48"
BUDGET = 90  # triangles par façade, au niveau 2, pour 15 m de long
FRONT, BACK = 0.05, 0.025  # avancée de la vitre et de la plaque sur le mur, en mètres
WINDOW = ("fenetre", "porte_fenetre", "vitrine", "oculus", "passage")
DOOR = ("porte", "porte_cochere", "garage")
RECENT = 2000  # avant cette année, une maison a pu être peinte autrement et avoir d'autres volets
# Devantures supposées : menuiserie, fond de l'enseigne, lettres. Teintes courantes relevées sur les photos de rue de 2026.
BOUTIQUE = (("#3b3f42", "#3b3f42", "#ece8df"), ("#4a2528", "#4a2528", "#ece6da"), ("#2f4238", "#2f4238", "#e9e4d6"), ("#5a4338", "#e9e4d8", "#4a3a34"), ("#8b8f90", "#dedbd2", "#3a3d3f"), ("#2c3a4c", "#2c3a4c", "#e8e6df"))
SHOP = 2.4  # largeur à partir de laquelle une baie du rez est une vitrine
EACH = 55  # triangles d'une fenêtre au niveau 1, à peu près
NEAR = 2300  # triangles de façades d'une maison sans fiche au niveau 1


@lru_cache(maxsize=4)
def table(block):
    f = DATA / f"{block}.json"
    return json.loads(f.read_text()).get("walls", {}) if f.exists() else {}


@lru_cache(maxsize=1)
def rez():
    """Portes et vitrines de 2026 que la texture ne montre pas (pipeline/rez.py) : {(bâtiment, a, b): baies}."""
    f = DATA.parent / "rez.json"
    walls = json.loads(f.read_text())["walls"] if f.exists() else {}
    return {(b, *w["a"], *w["b"]): w["ops"] for b, W in walls.items() for w in W}


def chance(*key):
    return zlib.crc32("|".join(map(str, key)).encode()) % 1000 / 1000


def cells(wall):
    """Baies d'un mur automatique : [(u, z du bas, w, h, certitude)]"""
    return [(q[k], q[0], q[k + 1], q[1], q[k + 2]) for q in wall["rows"] for k in range(2, len(q) - 2, 3)]


def pane(frame=FRAME):
    """Teinte d'une fenêtre vue de loin : ce que donnent ensemble la vitre et la menuiserie des niveaux 0 et 1.

    Le site n'affiche que 35 % de la couleur du verre ; mesuré sur ces niveaux : 30 % de menuiserie, et une vitre à 0,19 de clarté."""
    from .roof import linear, srgb

    return srgb(np.clip((0.3 * linear(np.array(rgb(frame))) + 0.7 * 0.19) / 0.35 * 0.95, 0, 1))


@lru_cache(maxsize=256)
def kit_walls(of):
    from types import SimpleNamespace

    import shell

    from .roof import wall_colors

    r = SimpleNamespace(walls=[])
    wall_colors(r, shell.load(of))
    return r


def kit_tint(state, bid, a, b):
    """Teinte que le kit des toits donne à ce mur : la règle des époques où la maison a pu être peinte autrement."""
    from .roof import repaint, wall_tint

    if state.get("mass", {}).get("type") != "lod2":
        return None
    r = kit_walls(state["mass"].get("of", bid))
    if state.get("enduit"):
        r = type(r)(walls=repaint(r.walls, state["enduit"]))
    c = wall_tint(r, np.asarray(a, "f8"), np.asarray(b, "f8"))
    return "#%02x%02x%02x" % tuple(int(round(255 * min(max(x, 0), 1))) for x in c)


# ---------------------------------------------------------------- murs à garnir


def from_auto(w, year):
    """Mur automatique -> description commune aux deux sources."""
    now = year >= RECENT
    out = dict(a=w["a"], b=w["b"], color=w.get("color") if now else None, foot=w.get("foot") if now else None, ops=[])
    plate, kind = w.get("surround"), "tour"
    if not now:  # la teinte d'aujourd'hui ne remonte pas le temps
        plate = STONE if plate else None
    g = w["z"][0]
    for u, z, ww, h, _ in cells(w):
        door = z < g + 0.45 and h > 1.75 and ww < 1.7
        shop = z < g + 1.3 and ww > SHOP
        out["ops"].append((u, z, ww, h, WOOD if door else None, None if door or shop else plate, "vitrine" if shop else kind, FRAME))
    if w.get("rez"):
        teinte = BOUTIQUE[int(chance(*w["a"], "boutique") * len(BOUTIQUE))]
        for u, z, ww, h, t, *metier in w["rez"]:
            if t in "vb":
                out["ops"].append((u, z, ww, h, teinte[0] if t == "b" else None, None, "vitrine" if t == "v" else "boutique", teinte[0]))
                if metier and metier[0]:
                    out.setdefault("metiers", []).append((u, z + h, ww, metier[0], teinte))
            else:
                out["ops"].append((u, z, ww, h, WOOD if t == "p" else None, plate if t == "f" else None, kind, FRAME))
    return out


def from_record(f):
    """Façade relevée -> description commune."""
    ops = []
    for o in f.get("openings") or ():
        s, v = o.get("surround") or {}, o.get("shutters") or {}
        if o["t"] not in WINDOW + DOOR or o["w"] * o["h"] < 0.25:
            continue
        plate, kind = s.get("color"), "tour"
        if str(v.get("kind", "")).startswith("battants") and o["t"] in ("fenetre", "porte_fenetre"):
            if v.get("open") == 0 and not v.get("angles"):  # volets clos : ils cachent la vitre
                ops.append((o["u"], o["z"], o["w"], o["h"], v.get("color"), plate, "tour", FRAME))
                continue
            plate, kind = v.get("color"), "volets"
        skin = (o.get("door") or {}).get("color") or WOOD if o["t"] in DOOR else None
        ops.append((o["u"], o["z"], o["w"], o["h"], skin, plate, kind, (o.get("sash") or {}).get("color") or FRAME))
    return dict(a=f["a"], b=f["b"], color=None, ops=ops, reach=1.4)  # le volume de loin suit l'emprise, pas les avancées relevées


def merged(ops, room):
    """Trop de baies pour le budget : plus de plaques d'abord, puis les baies les plus proches d'un même étage se rejoignent."""
    if sum(4 if o[5] else 2 for o in ops) <= room:
        return ops
    ops = [(*o[:5], None, *o[6:]) for o in ops]
    while 2 * len(ops) > room:
        ops.sort(key=lambda o: (round(o[1], 1), o[0]))
        gaps = [(q[0] - q[2] / 2 - p[0] - p[2] / 2, i) for i, (p, q) in enumerate(zip(ops, ops[1:])) if abs(p[1] - q[1]) < 0.3]
        if not gaps or min(gaps)[0] > 1.2:
            break
        i = min(gaps)[1]
        p, q = ops[i], ops[i + 1]
        x0, x1 = p[0] - p[2] / 2, q[0] + q[2] / 2
        ops[i:i + 2] = [((x0 + x1) / 2, p[1], x1 - x0, p[3], p[4], None, *p[6:])]
    return ops


def measured(state, block, bid, year, built):
    """Murs lus sur la maquette, si c'est bien la même maison : ni avant sa construction, ni sur un volume ancien reconstitué."""
    mass = state.get("mass") or {}
    if built and year < built or mass.get("type", "lod2") != "lod2" and year < RECENT:
        return ()
    walls = table(block).get(mass.get("of", bid), ())
    top = kit_top(mass.get("of", bid), json.dumps([mass.get("sans_cellules"), (state.get("roof") or {}).get("releve")])) if walls and mass else None
    if year >= RECENT and walls:
        walls = [{**w, "rez": o} if (o := rez().get((mass.get("of", bid), *w["a"], *w["b"]))) else w for w in walls]
    return [capped(under(w, top), top) for w in walls] if top else walls


@lru_cache(maxsize=256)
def kit_top(of, spec):
    """Hauteur du toit construit par le kit au-dessus d'un point, tel que l'état le garde ; None sans relevé."""
    from shapely import STRtree
    from shapely.geometry import Point

    import shell

    from . import roof as R

    gone, ridge = json.loads(spec)
    try:
        s = shell.load(of)
    except KeyError:  # hors de la maquette
        return None
    r = R.tailor(R.fit(s), {"mass": {"sans_cellules": gone}, "roof": {"releve": ridge}})
    if not r.cells:
        return None
    tree, planes = STRtree([c for c, _ in r.cells]), [r.planes[k] for _, k in r.cells]
    return lambda p: max((float(planes[i].z(*p)) for i in tree.query(Point(p), "intersects")), default=None)


def capped(w, top, margin=0.3):
    """Mur ramené sous le toit du kit : la maquette monte parfois ses murs jusqu'à la hauteur moyenne du toit, et la façade dépasserait des tuiles."""
    a, b = np.asarray(w["a"], "f8"), np.asarray(w["b"], "f8")
    t = (b - a) / max(math.dist(a, b), 1e-9)
    n = np.array([-t[1], t[0]])
    under_tiles = 0.12  # sans quoi l'arête du mur affleure dans les tuiles
    z = [min(q) - under_tiles for u in np.linspace(0.08, 0.92, 9) if (q := [h for d in (0.0, 0.1, -0.1) if (h := top(tuple(a + u * (b - a) + n * d))) is not None])]
    if len(z) < 7 or (h := float(np.quantile(z, 0.9))) > w["z"][1] - margin or h < w["z"][0] + 2:
        return w
    return {**w, "z": [w["z"][0], round(h, 2), max(round(h, 2), w["z"][2] if max(z) > w["z"][1] else round(h, 2))]}


def under(w, top, margin=0.25):
    """Mur dont les baies plus hautes que le toit du kit sont retirées : une aile y est plus basse que sur la maquette, et elles flotteraient."""
    a, b = np.asarray(w["a"], "f8"), np.asarray(w["b"], "f8")
    t = (b - a) / max(math.dist(a, b), 1e-9)
    n = np.array([-t[1], t[0]])

    def high(u, h):  # le côté bâti n'est pas toujours à gauche du mur
        z = [q for d in (0.45, -0.45) if (q := top(tuple(a + t * u + n * d))) is not None]
        return not z or h <= max(z) + margin

    rows = []
    for q in w["rows"]:
        keep = [x for k in range(2, len(q) - 2, 3) if high(q[k], q[0] + 0.85 * q[1]) for x in q[k:k + 3]]
        if keep:
            rows.append([*q[:2], *keep])
    return w if rows == w["rows"] else {**w, "rows": rows}


def usual(state, bid, roofs, context, known, epoch):
    """Fenêtres que le kit des toits suppose de près sur un mur que rien ne décrit : les mêmes, pour le niveau 2."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from . import roof as R

    mass, out = state.get("mass") or {}, []
    add = lambda a, b, ops: out.append(dict(a=a, b=b, color=None, ops=[(u, z, w, h, WOOD if k == "porte" else None, None, "tour") for u, z, w, h, k in ops]))
    if context is None and mass.get("type") == "lod2":
        import shell

        context = R.neighbours(shell.load(mass.get("of", bid)))
    context = context or ()
    for r in roofs:
        if r is None or not r.cells or r.info.get("aveugle"):
            continue
        edges = R.half_edges(r)
        for c in R.runs(edges, lambda e: e.other < 0):
            a, b, low = c[0].p, c[-1].q, r.ground - 1
            L = math.dist(a, b)
            if L <= 1.6 or any(along(a, b, w) > 0.5 for w in known):
                continue
            t = (b - a) / L
            if any(blind for *_, blind in R.skins(r, a, t, L)):
                continue
            top = [(min(max(float((p - a) @ t), 0), L), z) for e in c for p, z in ((e.p, e.z[0]), (e.q, e.z[1]))]
            V = Polygon([(0, low), (L, low), *top[::-1]]).buffer(0)
            V = V.difference(unary_union([Polygon([(u0 - 0.01, low - 1), (u1 + 0.01, low - 1), (u1 + 0.01, z1 - 0.2), (u0 - 0.01, z0 - 0.2)]) for u0, z0, u1, z1 in R.outside_profile(context, a, b)]))
            add(a, b, R.plan_openings(V, L, wall_base(epoch, a, b, r.ground), min(z for _, z in top), a, t, context, r))
        if any(f["kind"] == "mur" for f in r.info.get("libres") or ()):
            continue
        for e in edges:  # mur qui domine une partie basse du même bâtiment
            if e.other < 0 or min(e.z[0] - e.zo[0], e.z[1] - e.zo[1]) <= 1.3 or e.L <= 1.4 or any(along(e.p, e.q, w) > 0.5 for w in known):
                continue
            V = Polygon([(0, e.zo[0]), (e.L, e.zo[1]), (e.L, e.z[1]), (0, e.z[0])])
            add(e.p, e.q, R.plan_openings(V, e.L, max(e.zo), min(e.z), e.p, e.t, (), r, attic=True))
    return out


# ---------------------------------------------------------------- pose sur le mur construit


class Skin:
    """Triangles verticaux déjà construits du bâtiment, pour y poser les baies."""

    def __init__(self, m, i0):
        self.m, self.i0 = m, i0
        sizes = [len(p) for p in m.P[i0:]]
        self.lot = np.repeat(np.arange(len(sizes)), sizes)
        self.row = np.concatenate([np.arange(n) for n in sizes]) if sizes else np.zeros(0, int)
        P = np.concatenate(m.P[i0:]) if sizes else np.zeros((0, 3, 3))
        N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        k = np.linalg.norm(N, axis=1)
        ok = (k > 1e-6) & (np.abs(N[:, 2]) < 0.12 * k)
        self.P, self.N, self.lot, self.row = P[ok], N[ok] / k[ok, None], self.lot[ok], self.row[ok]

    def facing(self, a, b, reach=0.75):
        """Triangles du mur a-b : (indices, sommets en (u, z), écart au plan)"""
        a, b = np.asarray(a[:2], "f8"), np.asarray(b[:2], "f8")
        L = math.dist(a, b)
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        d, u = (self.P[:, :, :2] - a) @ n, (self.P[:, :, :2] - a) @ t
        k = np.flatnonzero((self.N[:, :2] @ n > 0.96) & (np.abs(d).max(1) < reach) & (u.max(1) > 0) & (u.min(1) < L))
        return k, np.stack([u[k], self.P[k, :, 2]], -1), d[k]


def holds(T, D, u, z):
    """Écart au plan du mur en chaque point (u, z), ou nan si aucun triangle ne le porte."""
    p = np.stack([u, z], -1)[:, None]
    A, B, C = T[None, :, 0], T[None, :, 1], T[None, :, 2]
    cross = lambda o, a, b: (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])
    s = cross(A, B, C)
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    wa, wb = cross(p, B, C) / s, cross(p, C, A) / s
    wc = 1 - wa - wb
    inside = (wa > -0.01) & (wb > -0.01) & (wc > -0.01)
    d = np.where(inside, wa * D[None, :, 0] + wb * D[None, :, 1] + wc * D[None, :, 2], -np.inf)
    d = d.max(1)
    return np.where(np.isfinite(d), d, np.nan)


def dress_wall(m, skin, wall, epoch=None):
    """Pose les baies d'un mur ; -> nombre de baies posées."""
    a, b = np.asarray(wall["a"][:2], "f8"), np.asarray(wall["b"][:2], "f8")
    L = math.dist(a, b)
    k, T, D = skin.facing(a, b, wall.get("reach", 0.75))
    if not len(k):
        return 0
    if wall["color"]:
        c = np.array(rgb(wall["color"]))
        for i in k:
            lot = skin.i0 + skin.lot[i]
            if m.UV[lot].shape[-1] == 2:  # pas une teinte fondue
                m.T[lot][skin.row[i]] = c
    if not wall["ops"]:
        return 0
    t, up = np.array([*(b - a) / L, 0.0]), np.array([0, 0, 1.0])
    n, o = np.array([t[1], -t[0], 0.0]), np.array([*a, 0.0])
    done = 0
    sx, sz = np.array([0, -0.44, 0.44, 0.44, -0.44]), np.array([0.5, 0.06, 0.06, 0.94, 0.94])

    def plate(u, z, w, h, d, tint, mat):
        """Rectangle devant le mur ; d : écart à gauche et à droite."""
        q = [o + t * (u - w / 2) + up * z + n * d[0], o + t * (u + w / 2) + up * z + n * d[1], o + t * (u + w / 2) + up * (z + h) + n * d[1], o + t * (u - w / 2) + up * (z + h) + n * d[0]]
        m.quad(*q, mat, tint)

    low = foot(epoch, a, b, float(T[..., 1].min()))
    zb, base = wall.get("foot") or (-99, None)
    if base:  # rez-de-chaussée d'une autre teinte ; ses baies se passent alors d'encadrement
        z = float(low(L / 2))
        e = holds(T, D, np.array([0.1, L - 0.1]), np.array([zb - 0.2] * 2))
        if np.isfinite(e).all() and zb > z + 1:
            plate(L / 2, z, L, zb - z, e + BACK, base, "enduit_lisse")
        else:
            zb = -99
    for u, z, w, h, door, back, kind, *frame in merged(raised(wall["ops"], low), BUDGET * max(1.0, L / 15)):
        back = None if z < zb else back
        d = holds(T, D, u + sx * w, z + sz * h)
        if not np.isfinite(d).all() or np.ptp(d) > 0.3:
            continue
        slope = (d[2] + d[3] - d[1] - d[4]) / 2 / 0.88
        e = np.array([d[0] - slope / 2, d[0] + slope / 2])
        if back:
            wide, tall = (2 * w, h) if kind == "volets" else (w + 0.3, h + 0.3)
            f = holds(T, D, u + np.array([-0.5, 0.5]) * wide, np.array([z + h / 2] * 2))
            x0, x1 = (u - wide / 2 if np.isfinite(f[0]) else u - w / 2), (u + wide / 2 if np.isfinite(f[1]) else u + w / 2)
            plate((x0 + x1) / 2, z - (tall - h) / 2, x1 - x0, tall, e + BACK, back, "bois_peint" if kind == "volets" else "enduit_lisse")
        if door:
            plate(u, z, w, h, e + FRONT, door, "bois_peint")
        else:
            c = pane(*frame) * (0.82 + 0.3 * chance(round(u, 1), round(z, 1), round(a[0], 1)))  # ni le même jour ni le même rideau
            plate(u, z, w, h, e + FRONT, tuple(np.clip(c, 0, 1)), "verre")
        done += 1
    return done


def build(m, i0, block, bid, state, year, epoch=None, built=None, lod=2, roofs=(), context=None):
    """Baies de loin d'un bâtiment dont les murs sont dans m depuis i0. roofs, context : ses toits et ses voisins. -> nombre de baies posées"""
    if state.get("ruin") or state.get("mass", {}).get("module"):
        return 0
    if lod < 2:  # murs que le plafond du niveau 1 laisse sans menuiserie
        far = [dict(a=f["a"], b=f["b"], color=None, ops=f["_loin"], reach=0.3) for f in state.get("facades") or () if f.get("_loin")]
        skin = Skin(m, i0) if far else None
        return sum(dress_wall(m, skin, w, epoch) for w in far)
    skin, n = Skin(m, i0), 0
    done = [from_record(f) for f in state.get("facades") or ()]
    walls = [from_auto(w, year) for w in measured(state, block, bid, year, built) if not any(same(w, f) for f in done)]
    walls += usual(state, bid, roofs, context, done + walls, epoch)
    for w in done + walls:
        n += dress_wall(m, skin, w, epoch)
    return n


def dress(state, block, bid, year, epoch=None, built=None, lod=0):
    """État dont les murs sans relevé reçoivent une façade simple pour le kit (niveaux 0 et 1). Les façades relevées gardent la priorité."""
    if lod > 1 or state.get("ruin") or state.get("mass", {}).get("module"):
        return state
    old, extra = state.get("facades") or [], []
    for w in measured(state, block, bid, year, built):
        if any(same(w, f) for f in old):
            continue
        d = from_auto(w, year)
        L, (base, eave, _) = math.dist(d["a"], d["b"]), w["z"]
        low = foot(epoch, d["a"], d["b"], base)
        ground = float(np.min(low(np.linspace(0, L, 9))))
        z0 = ground - 0.3  # sous le trottoir, pour ne pas laisser de jour
        joint = {"leaves": 2, "rows": 3 if year < 1970 else 1, "color": "#e6e3da", "material": "bois" if year < 1970 else "pvc"}
        f = dict(key=f"{bid}_auto{len(extra)}", a=[*w["a"]], b=[*w["b"]], z0=z0, z1=eave, certainty=1 if w.get("rez") else w["certainty"] if year >= 2020 else 2, sources=["maquette-2022"],
                 wall={"material": "enduit_ancien" if year < 1970 else "enduit_lisse", "color": d["color"] or kit_tint(state, bid, d["a"], d["b"]) or "#cfc6b6"}, openings=[], extras=[])
        if d["foot"] and d["foot"][0] > ground + 1:
            f["zones"] = [{"z": z0, "h": round(d["foot"][0] - z0, 2), "material": f["wall"]["material"], "color": d["foot"][1], "d": 0.02}]
        for u, z, ww, h, door, plate, kind, frame, *_ in raised(d["ops"], low):
            if u - ww / 2 < 0.05 or u + ww / 2 > L - 0.05:
                continue
            if z + 0.6 * h < eave - 0.1 < z + h:  # touche l'égout : l'avant-toit en cache le haut
                h = eave - 0.1 - z
            if z + h > eave - 0.09:  # baie de pignon, au-dessus de l'égout
                f["extras"].append(dict(kind="baie_comble", u=u, z=z, w=ww, h=h))
            elif door:
                f["openings"].append(dict(t="porte", u=u, z=z, w=ww, h=h, door={"style": "vitree" if kind == "boutique" else "panneaux", "color": door}))
            elif kind == "vitrine":
                f["openings"].append(dict(t="vitrine", u=u, z=z, w=ww, h=h, sash={**joint, "leaves": max(2, round(ww / 1.3)), "rows": 1, "color": (frame if frame != FRAME else "#6f7274") if year >= RECENT else "#7d6a52"}))
                if year < RECENT:
                    f["certainty"] = 1  # la vitrine de 2022 est supposée avoir été là
            else:
                o = dict(t="fenetre", u=u, z=z, w=ww, h=h, sash={**joint, "leaves": max(1, min(4, round(ww / 0.6)))}, surround={"w": 0.13, "d": 0.02, "material": "enduit_lisse", "color": plate or STONE, "sill": True})
                f["openings"].append(o)
        for u, z, ww, metier, (_, fond, lettre) in d.get("metiers", ()):  # le métier seul, jamais le nom du commerce
            w = min(max(ww, 0.17 * len(metier) + 0.5), 3.2, 2 * u - 0.3, 2 * (L - u) - 0.3)
            if w > 1.0:
                f.setdefault("signs", []).append(dict(text=metier, u=round(u - w / 2, 2), z=round(z + 0.08, 2), w=round(w, 2), h=0.42, kind="bandeau", color=lettre, bg=fond, font="sans", d=0.08))
        if lod == 0 and (u := clear(f, L)) is not None:  # la descente du toit évite les fenêtres
            f["extras"].append(dict(kind="descente_fonte", material="zinc", u=u, z=ground, h=eave - ground - 0.1))
        extra.append(f)
    if lod == 1 and not old:  # plafond : les murs les plus percés gardent leurs menuiseries, les autres ont des baies de loin
        room = NEAR
        for f in sorted(extra, key=lambda f: -len(f["openings"])):
            cost = EACH * (len(f["openings"]) + len(f["extras"]))
            if cost <= room:
                room -= cost
            else:
                f["_loin"] = [(o["u"], o["z"], o["w"], o["h"], (o.get("door") or {}).get("color"), None, "tour", FRAME) for o in f["openings"] + f["extras"]]
                f["openings"], f["extras"] = [], []
    if not extra:
        return state
    state = {**state, "facades": [*old, *extra]}
    if lod == 0 and not old:  # les descentes sont déjà sur les façades
        state["roof"] = {**(state.get("roof") or {}), "gutter": "sans_descente"}
    return state


def clear(f, L, gap=0.14):
    """Place d'une descente d'eau, au plus près d'un bout du mur et loin de toute baie, ou None."""
    busy = [(o["u"] - o["w"] / 2 - 0.13 - gap, o["u"] + o["w"] / 2 + 0.13 + gap) for o in f["openings"]]
    free = [u for u in np.arange(0.18, L - 0.17, 0.05) if not any(p < u < q for p, q in busy)]
    return round(float(min(free, key=lambda u: min(u, L - u))), 2) if free and busy else None


def along(a, b, f):
    """Longueur du mur a-b que longe la façade f, en mètres ; 0 si elle est ailleurs."""
    a, b, p, q = (np.asarray(x[:2], "f8") for x in (a, b, f["a"], f["b"]))
    L = math.dist(p, q)
    if L < 0.5:
        return 0.0
    t = (q - p) / L
    n = np.array([t[1], -t[0]])
    u = (a - p) @ t, (b - p) @ t
    if u[1] < u[0] or abs((b - a) @ n) > 0.25 * math.dist(a, b) or max(abs((a - p) @ n), abs((b - p) @ n)) > 1.3:
        return 0.0
    return max(min(u[1], L) - max(u[0], 0), 0.0)


def same(w, f):
    """Le mur automatique w est-il celui de la façade relevée f ?"""
    return along(w["a"], w["b"], f) > 0.4 * min(math.dist(f["a"][:2], f["b"][:2]), math.dist(w["a"], w["b"]))
