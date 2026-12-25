"""Volumes paramétriques : bâtiments disparus, ailes ajoutées, ruines.

`mass` = emprise, sol, égout, type de toit, faîtage. On en tire un `Roof` (pans exacts, cellules, souches, lucarnes)
que `roof.finish` habille comme un toit relevé au LiDAR.

Chaque pan part d'un côté de l'emprise. Le toit est l'enveloppe basse des pans, limitée aux angles rentrants par la
bissectrice : c'est le toit en squelette droit, calculé par découpes de demi-plans, donc sans cas particulier.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import Point, Polygon, box, unary_union
from shapely.geometry.polygon import orient

from . import roof as R
from .mesh import triangulate
from .roof import Covered, Plane, Roof, half_plane, partition, polys, relayed, srgb

STEEP = 2.6  # brisis : 69 degrés
FLAT = {"bitume", "gravier", "vegetal"}


def h01(*k):
    """Tirage déterministe entre 0 et 1."""
    x = math.sin(sum(float(v) * c for v, c in zip(k, (12.9898, 78.233, 37.719, 4.581)))) * 43758.5453
    return x - math.floor(x)


def footprint(mass):
    q = Polygon(mass["footprint"])
    q = q if q.is_valid else q.buffer(0)
    q = max(polys(q), key=lambda g: g.area, default=None)
    return None if q is None or q.area < 0.5 else orient(Polygon(q.exterior))


def sides(U, tol=0.25):
    """Côtés utiles de l'emprise, sans les petits décrochements : [(a, b, t, n, L)], anneau direct, n vers l'extérieur."""
    S = U.simplify(tol)
    S = orient(S) if S.is_valid and S.geom_type == "Polygon" and S.area > 0.8 * U.area else U
    c = np.asarray(S.exterior.coords)
    out = []
    for a, b in zip(c, c[1:]):
        L = float(np.hypot(*(b - a)))
        if L > 0.02:
            t = (b - a) / L
            out.append((a, b, t, np.array([t[1], -t[0]]), L))
    return out


def axis_of(mass, U, S):
    """Direction du faîtage : azimut donné, sinon grand axe de l'emprise recalé sur son plus long côté."""
    if mass.get("ridge_dir") is not None:
        a = math.radians(mass["ridge_dir"])
        ax = np.array([math.sin(a), math.cos(a)])
    else:
        c = np.asarray(U.minimum_rotated_rectangle.exterior.coords)[:3]
        d = np.diff(c, axis=0)
        ax = d[int(np.argmax(np.hypot(*d.T)))]
        ax = ax / np.hypot(*ax)
    best = max(S, key=lambda s: s[4] * (abs(float(s[2] @ ax)) > 0.94))
    if abs(float(best[2] @ ax)) > 0.94:
        ax = best[2] * np.sign(float(best[2] @ ax))
    return ax


def region(S, i, grads, U):
    """Domaine d'un côté : limité aux angles rentrants par la noue, ou par la perpendiculaire à côté d'un pignon."""
    a, b, t, _, _ = S[i]
    g, m = U, len(S)
    for j, v, out in (((i - 1) % m, a, -t), ((i + 1) % m, b, t)):
        turn = float(S[j][2][0] * t[1] - S[j][2][1] * t[0]) if out is not t else float(t[0] * S[j][2][1] - t[1] * S[j][2][0])
        if turn > -0.05:  # angle saillant ou côtés alignés
            continue
        k = grads[j] - grads[i] if j in grads else out
        if np.hypot(*k) < 1e-6:
            k = out
        g = g.intersection(half_plane(v, k if k @ out >= 0 else -k))
    return g


def envelope(S, U, planes):
    """Cellules de l'enveloppe basse. planes : [(indice du côté, Plane)]"""
    grads = {}
    for i, p in planes:
        grads.setdefault(i, p.abc[:2])
    dom = {i: region(S, i, grads, U) for i in grads}
    cells = []
    for x, (i, p) in enumerate(planes):
        g = dom[i]
        for y, (j, q) in enumerate(planes):
            if x == y or g.is_empty:
                continue
            d = q.abc - p.abc  # q plus bas : d.(x, y, 1) < 0
            if np.hypot(*d[:2]) < 1e-6:
                low = dom[j] if d[2] < -1e-6 or abs(d[2]) <= 1e-6 and y < x else None
            else:
                low = half_plane(-d[2] * d[:2] / (d[:2] @ d[:2]), d[:2]).intersection(dom[j])
            if low is not None and not low.is_empty:
                g = g.difference(low)
        cells += [(q, x) for q in polys(g) if q.area > 1e-3]
    rest = U.difference(unary_union([c for c, _ in cells]).buffer(1e-4)) if cells else U
    for q in polys(rest):  # hors de tout domaine : pan le plus bas en ce point
        if q.area > 0.01:
            c = q.representative_point().coords[0]
            cells.append((q, int(np.argmin([p.z(*c) for _, p in planes]))))
    return cells


def slab(a, n, z, s):
    """Plan qui monte vers l'intérieur depuis le côté passant par a, à l'altitude z, de pente s."""
    return Plane(np.array([*(-n * s), z + s * float(n @ a)]), "", "")


def crest(cells, planes, top):
    """Un pan sans vis-à-vis dépasserait le faîte : au-delà, il redescend de l'autre côté."""
    out, planes = [], list(planes)
    for g, k in cells:
        p = planes[k]
        c = np.asarray(g.exterior.coords)
        if p.slope < 0.05 or p.z(c[:, 0], c[:, 1]).max() < top + 0.8:
            out.append((g, k))
            continue
        d = p.abc[:2]
        low = half_plane((top - p.abc[2]) * d / (d @ d), d)
        planes.append(Plane(np.array([*-d, 2 * top - p.abc[2]]), "", ""))
        out += [(q, k) for q in polys(g.intersection(low)) if q.area > 1e-3]
        out += [(q, len(planes) - 1) for q in polys(g.difference(low)) if q.area > 1e-3]
    return out, planes


def shape(mass, facades=(), brisis=None):
    """(emprise, [(polygone, pan)], [Plane]) du toit d'un volume. brisis : {h, avance} de la fiche, pour un toit mansardé."""
    U = footprint(mass)
    if U is None:
        return None, [], []
    S = sides(U)
    kind, z = mass.get("roof") or "deux_pans", float(mass["eaves"])
    ridge = mass.get("ridge")
    if kind == "plat" or ridge is not None and ridge - z < 0.25:
        return U, [(U, 0)], [Plane(np.array([0.0, 0.0, z]), "", "")]
    ax = axis_of(mass, U, S)
    px = np.array([-ax[1], ax[0]])
    P = np.array([s[0] for s in S])
    lo, hi = float((P @ px).min()), float((P @ px).max())
    half = (hi - lo) / 2
    rise = float(ridge) - z if ridge is not None else min(max(1.12 * half, 1.0), 9.0)
    if kind == "appentis":
        # L'égout suit le côté parallèle au faîtage qui porte une façade relevée ; à défaut, le plus long.
        def score(s):
            fac = any(f.span(s[0], s[1]) for f in facades)
            return (abs(float(s[2] @ ax)) > 0.8) * (s[4] + 100 * fac)
        s = max(S, key=score)
        if score(s) <= 0:
            s = max(S, key=lambda s: s[4])
        depth = max(float((s[0] - q) @ s[3]) for q in P)
        return U, [(U, 0)], [slab(s[0], s[3], z, rise / max(depth, 0.5))]
    hip = kind in ("croupe", "pavillon")
    run = [i for i, s in enumerate(S) if hip or abs(float(s[3] @ ax)) < 0.72]
    if kind == "mansarde":  # un bout de toit sur rue porte aussi un brisis ; ailleurs, pignon mitoyen
        run = [i for i, s in enumerate(S) if abs(float(s[3] @ ax)) < 0.72 or s[4] > 3 and any((q := f.span(s[0], s[1])) and q[1] - q[0] > 0.6 for f in facades)]
    if not run:
        run = list(range(len(S)))
        hip = True
    if hip:
        slopes = {i: rise / max(float(shapely.maximum_inscribed_circle(U).length), 0.3) for i in run}
    else:
        mid = (lo + hi) / 2
        slopes = {}
        for i in run:
            a, b, _, n, L = S[i]
            D = abs(float((a + b) / 2 @ px) - mid)
            slopes[i] = rise / max(D, 0.45 * half, 0.4) * max(abs(float(n @ px)), 0.7)
            if abs(float(n @ ax)) >= 0.72:
                slopes[i] = 1.35 * rise / max(half, 0.4)
    planes = []
    if kind == "mansarde":
        brisis = brisis or {}
        h, out = min(0.62 * rise, 3.0), float(brisis.get("avance") or 0)
        h = min(float(brisis["h"]), 0.92 * rise) if brisis.get("h") else h
        w = max(h / STEEP - out, 0.1)
        steep = STEEP if w > 0.1 else h / (w + out)
        for i in run:
            a, b, _, n, L = S[i]
            D = rise / slopes[i]
            up = max((rise - h) / max(D - w, 0.3), 0.18)
            planes += [(i, slab(a + n * out, n, z, steep)), (i, slab(a, n, z + h - up * w, up))]
    else:
        planes = [(i, slab(S[i][0], S[i][3], z, slopes[i])) for i in run]
    cells, flat = envelope(S, U, planes), [p for _, p in planes]
    return U, *crest(cells, flat, z + rise)


def _grid(U, n=24):
    x0, y0, x1, y1 = U.bounds
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    ok = shapely.contains_xy(U, X, Y)
    return np.stack([X[ok], Y[ok]], 1)


def flat_faces(pts):
    """Pan donné par ses sommets : lui-même s'il est plan à 2 cm près, sinon ses triangles."""
    P = np.array([p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 1e-3])
    if len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-3:
        P = P[:-1]
    if len(P) < 3:
        return []
    n = sum(np.cross(P[i] - P[0], P[(i + 1) % len(P)] - P[0]) for i in range(1, len(P)))
    if np.linalg.norm(n) < 1e-6:
        return []
    n = n / np.linalg.norm(n)
    if len(P) == 3 or np.abs((P - P.mean(0)) @ n).max() < 0.02:
        return [(P, n)]
    ux = np.cross([0, 0, 1.0], n) if abs(n[2]) < 0.999 else np.array([1.0, 0, 0])
    ux = ux / np.linalg.norm(ux)
    Q = np.stack([P @ ux, P @ np.cross(n, ux)], 1)
    out = []
    for i in triangulate([Q])[1]:
        out += flat_faces(P[i])
    return out


def libre(mass, spec, facades=()):
    """Volume donné pan par pan : `faces` = [{kind: toit | mur | pignon, pts: [[x, y, z], ...], material, color}].

    Les pans de toit posent l'emprise, arrêtés au nu des murs ; les débords et les murs manquants s'ajoutent seuls."""
    r = Roof(planes=[], cells=[], ground=float(mass["ground"]), source="libre")
    main, cells, walls = spec.get("material") or "tuile_plate", [], []
    for f in mass["faces"]:
        for P, n in flat_faces(np.array(f["pts"], "f8")):
            if f["kind"] == "toit" and abs(n[2]) > 0.03:
                P, n = (P, n) if n[2] > 0 else (P[::-1], -n)
                g = Polygon(P[:, :2])
                if not g.is_valid or g.area < 0.02:
                    continue
                c = P.mean(0)
                abc = np.array([-n[0] / n[2], -n[1] / n[2], float(n @ c) / n[2]])
                mat = f.get("material") or main
                tint = f.get("color") or (spec.get("color") if mat == main else None) or tuple(srgb(np.array(R.TYPICAL.get(mat, R.TYPICAL["zinc"]))))
                fixed = bool(f.get("material") or f.get("color"))
                cells.append((g, Plane(abc, mat, R.hexcolor(tint) if isinstance(tint, str) else tint, fixed, bool(f.get("lisse"))), P, n))
            else:
                walls.append((f, P, n))
    # Pan qui passe sous un autre (auvent, avant-toit) : posé à part, le plus haut garde l'emprise.
    top, under = [], []
    for i, c in enumerate(cells):
        cover = [d for j, d in enumerate(cells) if j != i and (o := c[0].intersection(d[0])).area > 0.1 * c[0].area
                 and (d[1].z(*o.centroid.coords[0]), -j) > (c[1].z(*o.centroid.coords[0]), -i)]
        (under if cover else top).append(c)
    r.planes = [p for _, p, *_ in top]
    r.cells = partition([(g, k) for k, (g, *_) in enumerate(top)])
    r.info["aveugle"] = bool(mass.get("aveugle"))
    murs, back, free = [], [], [dict(kind="toit", pts=P, n=n, mat=p.mat, tint=p.tint) for _, p, P, n in under]
    U = unary_union([g for g, _ in r.cells]) if r.cells else Polygon()
    for f, P, n in walls:
        mat = f.get("material") or (main if f["kind"] == "toit" else "enduit_ancien")
        tint = R.hexcolor(f["color"]) if f.get("color") else tuple(srgb(np.array(R.TYPICAL[mat]))) if mat in R.TYPICAL else (0.79, 0.74, 0.66)
        q = dict(kind="mur", pts=P, n=n, mat=mat, tint=tint, blind=bool(f.get("aveugle", f["kind"] == "pignon")), pres=bool(f.get("pres")))
        line = shapely.LineString(P[:, :2])
        if abs(n[2]) < 0.05 and r.cells and U.boundary.buffer(0.2).contains(line):
            if f.get("retrait"):  # loggia : le mur recule sous le toit, qui garde son bord
                n = n if U.distance(Point(P[:, :2].mean(0) + n[:2] * 0.3)) > U.distance(Point(P[:, :2].mean(0) - n[:2] * 0.3)) else -n
                back.append(dict(q, n=n, d=float(f["retrait"])))
                continue
            murs.append(q)
            i, j = max(((i, j) for i in range(len(P)) for j in range(i)), key=lambda k: np.hypot(*(P[k[0], :2] - P[k[1], :2])))
            if mat.startswith("enduit"):
                r.walls.append((P[i, :2].tolist(), P[j, :2].tolist(), tint, float(np.hypot(*(P[i, :2] - P[j, :2])))))
        else:
            free.append(q)
    r.info.update(murs=murs, libres=[g for F in near_only(free) for g in outward(F, U, r)] + [x for f in back for x in loggia(f, r)])
    if back:
        r.info["retraits"] = back
    return r


def loggia(f, r):
    """Mur de pignon en retrait : fond, sol, joues et dessous du toit. f : face au bord du pan, sa normale vers la rue et son retrait `d`."""
    n, D = f["n"], f["n"] * f["d"]
    P = f["pts"] if sum(np.cross(f["pts"][i] - f["pts"][0], f["pts"][i + 1] - f["pts"][0]) @ n for i in range(1, len(f["pts"]) - 1)) > 0 else f["pts"][::-1]
    Q = P - D
    h = r.height(Q[:, 0], Q[:, 1])
    Q[:, 2] = np.where(np.isfinite(h), np.minimum(Q[:, 2], h - 0.05), Q[:, 2])
    out, low = [dict(f, pts=Q)], P[:, 2].min()
    for i in range(len(P)):
        j = (i + 1) % len(P)
        q = np.array([P[i], P[j], Q[j], Q[i]])  # vu de l'intérieur de la loggia
        k = np.cross(q[1] - q[0], q[2] - q[0])
        if np.linalg.norm(k) < 1e-6:
            continue
        floor, side = max(P[i][2], P[j][2]) < low + 0.05, np.hypot(*(P[i] - P[j])[:2]) < 0.05
        mat, tint = (f["mat"], f["tint"]) if side or floor else ("bois_brut", R.hexcolor("#6b5a49"))
        for t in flat_faces(q):
            out.append(dict(f, pts=t[0], n=t[1], mat=mat, tint=tint))
    return out


def closed(polys):
    """Vrai si chaque arête sert à deux faces, sauf au pied (clocheton posé sur un toit) : le volume a un dedans.

    Un fût debout (poteau, colonne, balustre) en a un aussi quand il n'est ouvert qu'à plat : à ses bouts, ou entre son socle et sa tige."""
    V = np.concatenate([np.asarray(P, float) for P in polys])
    n, low, D = {}, V[:, 2].min() * 200 + 4, np.ptp(V, axis=0)
    for P in polys:
        K = [tuple(k) for k in np.round(np.asarray(P) * 200).astype(int).tolist()]
        for a, b in zip(K, K[1:] + K[:1]):
            if a != b:
                e = (min(a, b), max(a, b))
                n[e] = n.get(e, 0) + 1
    free = [(a[2], b[2]) for (a, b), v in n.items() if v % 2]
    return all(max(z) <= low for z in free) or max(D[:2]) < 0.6 * D[2] and all(abs(a - b) <= 4 for a, b in free)


def near_only(faces):
    """(faces de tous les niveaux, faces vues de près seulement) : chaque lot est jugé ouvert ou fermé sans l'autre. Une face `pres` qui ferme un volume avec des faces ordinaires reste à tous les niveaux : son absence y ferait un trou."""
    P = {i: f["pts"] for i, f in enumerate(faces) if f["kind"] != "toit"}
    if any(faces[i].get("pres") for i in P):
        for part in joined(P):
            if 0 < sum(bool(faces[i].get("pres")) for i in part) < len(part) and closed([P[i] for i in part]):
                for i in part:
                    faces[i]["pres"] = False
    return [f for f in faces if not f.get("pres")], [f for f in faces if f.get("pres")]


def joined(polys):
    """Faces {numéro: contour} regroupées par bords communs : une colonne se juge sans la poutre qu'elle touche."""
    up, first, out = {i: i for i in polys}, {}, {}
    for i, P in polys.items():
        K = [tuple(k) for k in np.round(np.asarray(P) * 200).astype(int).tolist()]
        for a, b in zip(K, K[1:] + K[:1]):
            if a != b:
                up[R.root(up, i)] = R.root(up, first.setdefault((min(a, b), max(a, b)), i))
    for i in polys:
        out.setdefault(R.root(up, i), []).append(i)
    return list(out.values())


def outward(faces, U, r):
    """Retourne vers l'extérieur les faces hors du pourtour, sauf doute. Une face isolée, vue des deux côtés, reçoit un envers.

    Un objet ouvert (enseigne sans dos, corniche posée au mur) n'a ni dedans ni dehors : la face à retourner garde aussi son sens dessiné."""
    todo, out = [], [f for f in faces if f["kind"] == "toit"]
    sets = [frozenset(tuple(np.round(p, 2) + 0.0) for p in f["pts"]) for f in faces]
    for i, f in enumerate(faces):
        if f["kind"] != "toit":  # endroit et envers donnés tous les deux : on n'y touche pas
            twin = any(j != i and sets[j] == sets[i] and faces[j]["n"] @ f["n"] < -0.9 for j in range(len(faces)))
            (out if twin else todo).append(f)
    keys, groups = [{tuple(np.round(p, 1)) for p in f["pts"]} for f in todo], []
    for i, k in enumerate(keys):  # faces qui se touchent par un sommet : même objet
        near = [g for g in groups if any(k & keys[j] for j in g)]
        groups = [g for g in groups if g not in near] + [sum(near, []) + [i]]
    turn = lambda f: {**f, "pts": f["pts"][::-1], "n": -f["n"]}
    for g in groups:
        T = np.concatenate([[(f["pts"][0], f["pts"][i], f["pts"][i + 1]) for i in range(1, len(f["pts"]) - 1)] for f in (todo[i] for i in g)])
        V = np.concatenate([todo[i]["pts"] for i in g])
        mid, size = (V.min(0) + V.max(0)) / 2, np.ptp(V, axis=0).max()
        shut = {i: closed([todo[j]["pts"] for j in part]) for part in joined({i: todo[i]["pts"] for i in g}) for i in part}
        for i in g:
            f = todo[i]
            c, n = f["pts"].mean(0), f["n"]
            if f["mat"].startswith("tuile") and abs(n[2]) > 0.05:  # une tuile regarde le ciel
                out.append(turn(f) if n[2] < 0 else f)
                continue
            if len(g) > 2:  # du dehors, on traverse le volume un nombre pair de fois
                front, back = hits(T, c, n), hits(T, c, -n)
                wrong = front % 2 > back % 2 or front == back == 0 and (c - mid) @ n < -0.1 * size
                out += [f] if not wrong else [turn(f)] if shut[i] else [f, turn(f)]
                continue
            d = [U.distance(Point(c[:2] + s * n[:2] * 0.3)) if not U.is_empty else 0.0 for s in (1, -1)]
            if abs(d[0] - d[1]) > 0.05:
                out.append(f if d[0] > d[1] else turn(f))
            elif any(r.planes[k].z(*c[:2]) > c[2] and h.contains(Point(c[:2])) for h, k in r.cells):  # sous le toit : un seul côté se voit
                out.append(f)
            else:
                b = turn(f)
                out += [f, {**b, "pts": b["pts"] - n * 0.012}]
    return out


def hits(T, o, d):
    """Nombre médian de triangles traversés depuis o vers d, pour quelques directions voisines."""
    e1, e2, s, res = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], o - T[:, 0], []
    for k in ((0.031, 0.047, 0.019), (-0.053, 0.023, 0.037), (0.041, -0.029, -0.043)):
        v = d + np.array(k)
        h, q = np.cross(v, e2), np.cross(s, e1)
        det = np.einsum("ij,ij->i", e1, h)
        det = np.where(np.abs(det) < 1e-12, np.inf, det)
        a, b, t = np.einsum("ij,ij->i", s, h) / det, q @ v / det, np.einsum("ij,ij->i", e2, q) / det
        res.append(int(((a > 0) & (b > 0) & (a + b < 1) & (t > 1e-3)).sum()))
    return sorted(res)[1]


def fit(state, mass=None):
    """Relevé (`Roof`) d'un volume paramétrique ou libre, dans le même format que `roof.fit`. Sert aussi de voisin (`context`)."""
    mass = mass or state["mass"]
    spec = R.own({**state, "mass": mass}).get("roof") or {}
    facades = relayed([Covered(f) for f in state.get("facades") or []])
    if mass["type"] == "libre":
        r = libre(mass, spec, facades)
        if r.cells:
            U = max(polys(unary_union([g for g, _ in r.cells])), key=lambda g: g.area)
            if not r.walls:
                r.walls = plaster(U, facades)
            if spec.get("chimneys") is None and U.area > 28 and any(p.slope > 0.3 for p in r.planes):
                r.chimneys = stacks(r, orient(Polygon(U.exterior)), mass)
        return r
    U, cells, planes = shape(mass, facades, spec.get("brisis"))
    r = Roof(planes=[], cells=[], ground=float(mass["ground"]), source="param")
    if U is None:
        return r
    flat = mass.get("roof") == "plat"
    main = spec.get("material") or ("gravier" if flat else "tuile_plate")
    for p in planes:
        mat = "zinc" if main == "tuile_plate" and p.slope < 0.35 and not flat and mass.get("roof") != "appentis" else main
        if flat and mat not in FLAT:
            mat = "gravier"
        tint = spec["color"] if spec.get("color") and mat == main else tuple(srgb(np.array(R.TYPICAL.get(mat, R.TYPICAL["zinc"]))))
        r.planes.append(Plane(p.abc, mat, R.hexcolor(tint) if isinstance(tint, str) else tint))
    r.cells = partition(cells) or [(U, 0)]
    if r.planes and len(r.cells) > 1:
        r.cells = R.absorb(r.cells, 0.12, 0.04)
    r.walls = plaster(U, facades)
    if not flat and spec.get("chimneys") is None and U.area > 28 and mass.get("roof") != "appentis":
        r.chimneys = stacks(r, U, mass)
    if not flat and mass.get("roof") != "appentis":
        r.dormers = lucarnes(r, facades, mass)
    return r


def plaster(U, facades):
    """Teinte des murs qu'aucune façade ne décrit : voisine de celle des façades relevées."""
    walls = [(f.a, f.b, R.hexcolor(f.color), f.L) for f in facades if f.wall["material"].startswith("enduit")]
    mean = np.average([w[2] for w in walls], 0, [w[3] for w in walls]) if walls else np.array([0.79, 0.74, 0.66])
    k = 0.93 + 0.1 * h01(*U.centroid.coords[0])
    ring = np.asarray(U.exterior.coords)
    tint = tuple(np.clip((0.6 * mean + 0.4 * np.array([0.77, 0.72, 0.64])) * k, 0, 0.95))
    return [(a.tolist(), b.tolist(), tint, float(np.hypot(*(b - a)))) for a, b in zip(ring, ring[1:])]


def stacks(r, U, mass):
    """Une ou deux souches plausibles près du faîte."""
    P = _grid(U.buffer(-0.7), 30) if not U.buffer(-0.7).is_empty else np.zeros((0, 2))
    if not len(P):
        return []
    z = r.height(P[:, 0], P[:, 1])
    top = float(np.nanmax(z))
    S = sides(U)
    ax = axis_of(mass, U, S)
    near = P[np.nan_to_num(z, nan=-99) > top - 1.1]
    if not len(near):
        return []
    s = near @ ax
    c = U.centroid.coords[0]
    want = [0.2 + 0.1 * h01(*c)] + ([0.78 + 0.1 * h01(c[1], c[0])] if U.area > 75 else [])
    out = []
    for i, q in enumerate(want):
        o = near[int(np.argmin(np.abs(s - np.quantile(s, q)) + 0.35 * np.abs((near - np.median(near, 0)) @ [-ax[1], ax[0]] - 0.5)))]
        l = 0.6 + 0.5 * h01(o[0], o[1])
        out.append(dict(x=float(o[0]), y=float(o[1]), w=0.48, l=round(l, 2), d=np.array([-ax[1], ax[0]]), top=top + 0.7 + 0.35 * h01(o[1], i), kind="souche", plane=0,
                        mat=("brique", "enduit_ancien")[int(h01(o[0], 3) > 0.6)], tint=("#96614c", "#b3a792")[int(h01(o[0], 3) > 0.6)]))
    return out


def lucarnes(r, facades, mass):
    """Petites lucarnes rampantes sur les versants de cour, qu'aucune façade ne décrit."""
    from . import dormers as D

    out = []
    for e in R.half_edges(r):
        if e.other >= 0 or e.L < 4.5:
            continue
        g, k = r.cells[e.cell]
        p = r.planes[k]
        if p.slope < 0.75 or p.slope > 2 or float(p.down @ e.n) < 0.95 or any(f.covers(e) > 0.2 for f in facades):
            continue
        if h01(*e.p, 5) < 0.45:
            continue
        n = max(1, int(e.L / 4.2))
        t, up = D.frame_of(p)
        for i in range(n):
            o = e.p + e.t * e.L * (i + 0.5) / n - e.n * 0.75
            h = float(p.z(*o))
            if h + 2.2 > np.nanmax(r.height(*_grid(g, 12).T), initial=-99) or not g.buffer(-0.9).contains(Point(o - e.n * 1.2)):
                continue
            out.append(dict(kind="appentis", eave=h + 1.05, ridge=h + 1.05, slope=0.28, plane=k, o=o, t=t, up=up, uc=float(o @ t), v0=float(o @ up), w=0.95, base=h, err=0.0, area=1.5, mat=p.mat, tint=p.tint, invente=True))
    return out


def build(m, state, lod=0, context=()):
    """Volume `param` : mêmes finitions qu'un bâtiment de la maquette. `context` : relevés (`Roof`) des voisins de l'époque."""
    state = R.own({**state, "facades": state.get("facades") or []})
    r = fit(state)
    if not r.cells and not r.info.get("libres"):
        return r
    if state.get("ruin") and r.cells:
        U, z = unary_union([c for c, _ in r.cells]), state["mass"].get("eaves")
        if z is None:  # volume libre : altitude moyenne des pieds de pans
            z = np.mean([p.z(*np.asarray(g.exterior.coords).T).min() for g, k in r.cells for p in [r.planes[k]]])
        return ruin(m, r, state, lod, context, U, float(z))
    if lod >= 2:
        return R.simple(m, r, state, None, context)
    return R.finish(m, r, state, lod, context)


# ---------------------------------------------------------------- ruines


def noise(x, seed=0.0):
    """Bruit de valeur lissé à une dimension, entre 0 et 1."""
    i = math.floor(x)
    f = x - i
    f = f * f * (3 - 2 * f)
    return h01(i, seed) * (1 - f) + h01(i + 1, seed) * f


def noise2(x, y, seed=0.0):
    i, j = np.floor(x), np.floor(y)
    f, g = x - i, y - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    h = lambda a, b: np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233 + seed * 37.719) * 43758.5453))[0]
    return (h(i, j) * (1 - f) + h(i + 1, j) * f) * (1 - g) + (h(i, j + 1) * (1 - f) + h(i + 1, j + 1) * f) * g


SOOT, RUBBLE = "#8a8074", "#9c8b7c"
THICK = 0.45


def ruin(m, r, state, lod, context, U, z):
    """Bâtiment détruit : pans de murs déchiquetés, sans toit, gravats dans l'emprise."""
    from . import dormers as D
    from .terrain import wall_base

    g0, zb = r.ground, r.ground - 0.3
    H = max(z - g0, 2.0)
    facades = relayed([Covered(f) for f in state.get("facades") or []])
    best = (-1.0, None)
    for q in polys(U.simplify(0.1)):
        S = sides(orient(q), 0.0)
        n = len(S)
        s0 = 0.0
        for i, (a, b, t, nn, L) in enumerate(S):
            turn = lambda s, o: math.atan2(float(s[2][0] * o[2][1] - s[2][1] * o[2][0]), float(s[2] @ o[2]))
            ma, mb = (THICK * math.tan(min(max(x, -1.9), 1.9) / 2) for x in (turn(S[i - 1], S[i]), turn(S[i], S[(i + 1) % n])))
            step = (0.35, 0.7, 2.0)[min(lod, 2)]
            us = np.linspace(0, L, max(2, int(L / step)) + 1)
            us[1:-1] += [(h01(s0 + u, 7) - 0.5) * 0.7 * (us[1] - us[0]) for u in us[1:-1]]
            top = []
            for u in us:
                x = s0 + u
                k = 0.18 + 0.95 * noise(x / 4.5, q.area) ** 1.4 + 0.16 * noise(x / 0.9, 3.0) + 0.22 * max(0.0, 1 - min(u, L - u) / 1.6)
                f = next((f for f in facades if (s := f.span(a, b)) and s[0] * L - 0.05 <= u <= s[1] * L + 0.05), None)
                top.append(f.ztop(float((a + t * u - f.a) @ f.t)) if f is not None else g0 + H * min(max(k, 0.12), 1.04))
            s0 += L
            hi = int(np.argmax(top))
            best = max(best, (top[hi], (a + t * us[hi], t, nn)), key=lambda c: c[0])
            pts = [(us[0], top[0])]
            for j in range(1, len(us)):  # arrachement en escalier de briques
                if lod == 0 and abs(top[j] - top[j - 1]) > 0.12:
                    pts.append((us[j] - 0.04, top[j - 1] + 0.05))
                pts.append((us[j], top[j]))
            W = Polygon([(0, zb), (L, zb), *pts[::-1]])
            W = W if W.is_valid else W.buffer(0)
            hid = [h for f in facades if (h := f.hides(a, t, L)) is not None]
            free = L - sum(h.bounds[2] - h.bounds[0] for h in hid)
            ops = R.plan_openings(box(0, zb, L, z), L, wall_base(getattr(m, "epoch", None), a, b, g0), z, a, t, context, r) if free > 0.7 * L and L > 1.6 and lod < 2 else []
            if ops:
                W = W.difference(unary_union([box(u - w / 2, y, u + w / 2, y + h) for u, y, w, h, _ in ops]))
            tint = tuple(np.clip(np.array(R.wall_tint(r, a, b)) * 0.72 + 0.03, 0, 1))

            def at(u, y, d):
                if d:  # onglet : aux angles rentrants la face intérieure s'allonge
                    u = ma if u < 1e-6 else L - mb if u > L - 1e-6 else min(max(u, ma), L - mb) if L > ma + mb else L / 2
                p = a + t * u - nn * d
                return np.array([p[0], p[1], y])
            for g in polys(W):
                if g.area < 0.15 or g.bounds[1] > zb + 0.1:
                    continue
                g = orient(g)
                out = g.difference(unary_union(hid)) if hid else g
                for o in polys(out):
                    o = orient(o)
                    rings = [np.asarray(c.coords)[:-1] for c in (o.exterior, *o.interiors)]
                    uv = [c.copy() for c in rings]
                    P = [np.array([at(u, y, 0) for u, y in c]) for c in rings]
                    if o.area > 0.01:
                        m.poly(P[0], "enduit_ancien", tint, uv=uv if len(uv) > 1 else uv[0], lm=True, holes=P[1:])
                if L <= ma + mb + 0.05:
                    continue
                for o in polys(g.intersection(box(max(ma, 0), zb - 1, L - max(mb, 0), z + H))):  # face intérieure
                    if o.area < 0.01:
                        continue
                    o = orient(o)
                    rings = [np.asarray(c.coords)[:-1][::-1] for c in (o.exterior, *o.interiors)]
                    uv = [c * (-1, 1) for c in rings]
                    P = [np.array([at(u, y, THICK) for u, y in c]) for c in rings]
                    m.poly(P[0], "brique", "#8f7464", uv=uv if len(uv) > 1 else uv[0], lm=True, holes=P[1:])
                for c in (g.exterior, *g.interiors):
                    c = np.asarray(c.coords)
                    for (u0, y0), (u1, y1) in zip(c, c[1:]):
                        if max(y0, y1) < zb + 0.02 or abs(u1 - u0) < 1e-6 and (min(u0, u1) < 1e-6 or max(u0, u1) > L - 1e-6):
                            continue
                        m.quad(at(u0, y0, 0), at(u0, y0, THICK), at(u1, y1, THICK), at(u1, y1, 0), "brique", "#94715f", lm=False)
    if best[1] is not None and lod < 2 and U.area > 30:  # souche restée debout contre le plus haut pan
        c, t, nn = best[1]
        o = c - nn * (THICK + 0.26)
        if U.buffer(-0.5).contains(Point(o)):
            m.box(np.array([*(o - t * 0.5 - nn * 0.25), g0]), np.r_[t, 0], np.r_[nn * 0.5, 0], (0, 0, min(best[0] - g0 + 1.3, H + 2.5)), "brique", "#86604f", "z")
    rubble(m, U, g0, min(max(0.17 * H, 0.6), 2.3), lod)
    return Roof(planes=[], cells=[], ground=g0, walls=r.walls, source="ruine")


def rubble(m, U, g0, amp, lod):
    """Tas de gravats : relief continu, blocs et poutres noircies."""
    V = U.buffer(-THICK + 0.02)
    if V.is_empty:
        return
    x0, y0, x1, y1 = V.bounds
    st = (0.55, 0.95, 1.9)[min(lod, 2)]

    def f(x, y):
        x, y = np.asarray(x, "f8"), np.asarray(y, "f8")
        d = np.minimum(shapely.distance(U.exterior, shapely.points(x, y)) / 3.0, 1.0)
        k = noise2(x / 3.7, y / 3.7) * 0.75 + noise2(x / 1.3, y / 1.3, 1) * 0.3 + noise2(x / 0.5, y / 0.5, 2) * 0.1 * (lod == 0)
        return g0 + 0.12 + amp * k * (1.25 - 0.55 * d)
    nx, ny = int((x1 - x0) / st) + 2, int((y1 - y0) / st) + 2
    X, Y = np.meshgrid(x0 + st * (np.arange(nx) - 0.3), y0 + st * (np.arange(ny) - 0.3))
    Z = f(X.ravel(), Y.ravel()).reshape(X.shape)
    shapely.prepare(V)
    G = np.stack([X, Y, Z], -1)
    T = np.concatenate([np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([G[:-1, :-1], G[1:, 1:], G[1:, :-1]], 2).reshape(-1, 3, 3)])
    pg = shapely.polygons(T[:, :, :2])
    ins, hit = shapely.contains(V, pg), shapely.intersects(V, pg)
    A = [T[ins]]
    for t, q in zip(T[hit & ~ins], pg[hit & ~ins]):
        c = np.linalg.solve(np.c_[t[:, :2], np.ones(3)], t[:, 2])
        for g in polys(q.intersection(V)):
            c2 = np.asarray(orient(g).exterior.coords)[:-1]
            P = np.c_[c2, c2 @ c[:2] + c[2]]
            A.append(np.array([[P[0], P[i], P[i + 1]] for i in range(1, len(P) - 1)]))
    A = np.concatenate([a for a in A if len(a)] or [np.zeros((0, 3, 3))])
    if not len(A):
        return
    e = 0.12
    gx = (f(A[..., 0].ravel() + e, A[..., 1].ravel()) - f(A[..., 0].ravel() - e, A[..., 1].ravel())) / (2 * e)
    gy = (f(A[..., 0].ravel(), A[..., 1].ravel() + e) - f(A[..., 0].ravel(), A[..., 1].ravel() - e)) / (2 * e)
    N = np.stack([-gx, -gy, np.ones_like(gx)], 1)
    N /= np.linalg.norm(N, axis=1)[:, None]
    m.tris(A, A[..., :2] * 1.0, "gravier", RUBBLE, n=N.reshape(-1, 3, 3), lm=True)
    if lod >= 2:
        return
    n = min(int(V.area * (1.6 if lod == 0 else 0.3)), 420 if lod == 0 else 60)
    kinds = [("brique", "#94604c"), ("brique", "#a57a66"), ("gres_moellon", "#a08474"), ("enduit_ancien", "#b7ab99"), ("beton", "#928c83")]

    def put(i, dims, mat, tint, tilt, sink):
        x, y = x0 + (x1 - x0) * h01(i, 1.7), y0 + (y1 - y0) * h01(i, 9.1)
        a, k = math.pi * h01(i, 4.2), tilt * (h01(i, 6.6) - 0.5)
        u = np.array([math.cos(a) * math.cos(k), math.sin(a) * math.cos(k), math.sin(k)])
        v = np.cross([0, 0, 1.0], u)
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        l, b, h = dims
        c = np.array([x, y, float(f(x, y)) - sink * h])
        E = [c[:2] + s * u[:2] * l / 2 + q * v[:2] * b / 2 for s in (-1, 1) for q in (-1, 1)]
        if not all(V.contains(Point(p)) for p in E):
            return
        m.box(c - u * l / 2 - v * b / 2, u * l, v * b, w * h, mat, tint, "z")
    for i in range(n):
        s = 0.14 + 0.42 * h01(i, 2.2) ** 3
        put(i + 1, (s * 1.5, s, s * (0.5 + 0.4 * h01(i, 3.3))), *kinds[int(h01(i, 5.5) * 5) % 5], 1.3, 0.35)
    for i in range(min(int(V.area / (9 if lod == 0 else 30)) + 1, 36)):
        put(i + 5000, (1.6 + 3.0 * h01(i, 8.8), 0.16, 0.18), "bois_brut", ("#3a322b", "#5c4c3e", "#4a4038")[i % 3], 0.75, -0.2)
