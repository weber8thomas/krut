"""Lucarnes, souches de cheminée, édicules et châssis de toit : relevé dans le LiDAR et construction.

Une lucarne est un dictionnaire posé sur un pan : o (milieu du nu de la façade, 2D), t (gauche -> droite
vu de face), up (vers le faîtage), w (largeur du corps), kind, base, eave, ridge, slope, mat, tint.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .mesh import Frame

RES = 0.1
WOOD = "#e8e2d2"
GLASS = "#3b4650"
ZINC = "#8b9091"
ZINC_DARK = "#73797a"  # petites couvertures cintrées, zinc encrassé
TERRACOTTA = "#a9674a"


def frame_of(plane):
    d = plane.down
    return np.array([-d[1], d[0]]), -d  # t, up


# ---------------------------------------------------------------- relevé


def rect(pts):
    """Rectangle orienté minimal d'un nuage de cases : centre, largeur, longueur, direction de la longueur."""
    import cv2

    (cx, cy), (a, b), ang = cv2.minAreaRect(((pts - pts.mean(0)) * 100).astype("f4"))
    a, b, ang = a / 100 + RES, b / 100 + RES, math.radians(ang)
    if a > b:
        a, b, ang = b, a, ang - math.pi / 2
    d = np.array([-math.sin(ang), math.cos(ang)])  # axe b
    return pts.mean(0) + np.array([cx, cy]) / 100, a, b, d


def find_chimneys(r, g, lab, dz):
    from .roof import components

    out, used = [], np.zeros(dz.shape, bool)
    L, area = components(np.nan_to_num(dz) > 0.45)
    for q in range(1, len(area)):
        if area[q] < 9 or area[q] > 4000:
            continue
        m = L == q
        i, j = np.nonzero(m)
        P = np.stack([g.gx[m], g.gy[m]], 1)
        c, w, l, d = rect(P)
        k = np.bincount(lab[m][lab[m] >= 0]).argmax() if (lab[m] >= 0).any() else -1
        if k < 0:
            continue
        pl = r.planes[k]
        z = g.any[m]
        top = float(np.percentile(z, 80))
        fill = area[q] * RES**2 / (w * l)
        h = float(np.median(dz[m]))
        if pl.slope < 0.2:  # toit plat : cheminées, ventilations, édicules
            if fill > 0.45 and w > 0.25 and l < 9 and 0.45 < h < 4 and np.ptp(np.percentile(z, [25, 80])) < 0.6:
                out.append(dict(x=float(c[0]), y=float(c[1]), w=float(w), l=float(l), d=d, top=top, kind="edicule" if w > 1.1 else "souche", plane=int(k), mask=m))
                used |= m
            continue
        if not (0.25 <= w <= 1.45 and l <= 4.5 and fill > 0.5):
            continue
        t, up = frame_of(pl)
        v = P @ up
        back = v > v.max() - 0.12
        jump = float(np.median(dz[m][back]))
        ii = np.clip(((P[back] + up * 0.3)[:, 1] - g.y0) / RES, 0, g.ny - 1).astype(int)
        jj = np.clip(((P[back] + up * 0.3)[:, 0] - g.x0) / RES, 0, g.nx - 1).astype(int)
        after = np.nan_to_num(dz[ii, jj])
        flat = (z > top - 0.4).mean()
        # Une lucarne s'amortit dans le toit vers le haut ; une souche s'arrête net.
        if jump > 0.5 + 0.25 * pl.slope and jump - np.median(after) > 0.45 and flat > 0.45 and h > 0.6:
            out.append(dict(x=float(c[0]), y=float(c[1]), w=float(min(w, 1.2)), l=float(l), d=d, top=top, kind="souche", plane=int(k), mask=m))
            used |= m
    return out, used


def fit_top(u, v, z, hw):
    """Forme du dessus d'une lucarne : appentis, bâtière, croupe ou cintre."""
    def ls(A):
        w = np.ones(len(z))
        for _ in range(5):
            s = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
            e = z - A @ s
            w = 1 / np.sqrt(np.maximum(np.abs(e), 0.03))
        return s, float(np.median(np.abs(e)))
    one = np.ones(len(z))
    s, e = ls(np.c_[one, v, u])
    best = dict(kind="appentis", z0=float(s[0]), slope=float(s[1]), err=e)
    if len(z) < 30:
        return best
    for uc in (0.0, -0.12, 0.12):
        s, e2 = ls(np.c_[one, -np.abs(u - uc)])
        if s[1] > 0.22 and e2 < min(0.72 * best["err"], 0.16):
            best = dict(kind="batiere", ridge=float(s[0]), k=float(s[1]), err=e2, uc=uc)
    s, e3 = ls(np.c_[one, -((u) ** 2)])
    if 0.18 < s[1] * hw**2 < 0.62 * hw and e3 < 0.75 * best["err"]:  # plus haut, c'est une croupe lissée par la mesure
        best = dict(kind="cintre", ridge=float(s[0]), k=float(s[1]), err=e3, uc=0.0)
    if best["kind"] == "batiere":
        f = (v < v.min() + 0.25) & (np.abs(u) < 0.35 * hw)
        b = (v > v.min() + 0.6) & (np.abs(u) < 0.35 * hw)
        if f.sum() > 3 and b.sum() > 3 and np.median(z[b]) - np.median(z[f]) > 0.28:
            best["kind"] = "croupe"
            best["ridge"] = float(np.percentile(z[b], 75))
    return best


def find_dormers(r, g, lab, dz, tex, used):
    import cv2

    from .roof import components, neutral, roof_material, srgb, tame

    # Cellules sans point : médiane des voisines, sinon la grille de mesure troue les volumes.
    full = np.nan_to_num(dz).astype("f4")
    k3 = np.ones((3, 3), "f4")
    ok = np.isfinite(dz).astype("f4")
    n = cv2.filter2D(ok, -1, k3, borderType=cv2.BORDER_CONSTANT)
    full = np.where(ok > 0, full, np.where(n > 2, cv2.filter2D(full, -1, k3, borderType=cv2.BORDER_CONSTANT) / np.maximum(n, 1), 0))
    m0 = (full > 0.2) & ~(cv2.dilate(used.astype("u1"), np.ones((3, 3))) > 0)
    m0 = cv2.morphologyEx(cv2.morphologyEx(m0.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3))), cv2.MORPH_OPEN, np.ones((4, 4))) > 0
    slope = np.array([p.slope for p in r.planes])
    m0 &= (lab >= 0) & (slope[lab] > 0.3)
    out = []
    todo = [(m0, 0)]
    while todo:
        mask, level = todo.pop()
        L, area = components(mask, 4)
        for q in range(1, len(area)):
            if area[q] * RES**2 < 0.45:
                continue
            m = (L == q) & np.isfinite(dz)
            if m.sum() < 25:
                continue
            k = int(np.bincount(lab[m]).argmax())
            size = blob(r.planes[k], g, m, area[q])
            w, dep, fill = size[:3]
            # Lucarnes reliées par un acrotère ou trop proches : on remonte le seuil jusqu'à les séparer.
            if level == 0 and w > 4.2:  # rangée soudée par un coyau : on ôte ce qui règne le long de l'égout
                sub = (L == q) & (full - along(r.planes[k], g, full, lab == k, size) > 0.2)
                sub = cv2.morphologyEx(sub.astype("u1"), cv2.MORPH_OPEN, np.ones((4, 4))) > 0
                if (components(sub, 4)[1][1:] * RES**2 > 0.45).sum() > 1:
                    todo.append((sub, 1))
                    continue
            if level < 4:
                t = (0.45, 0.7, 1.0, 1.4)[level]
                sub = cv2.morphologyEx(((L == q) & (full > t)).astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
                loose = fill < 0.6 or w > 4.2 and fill < 0.82 or w > 9
                if sub.any() and (loose or w > 1.5 and (components(sub, 4)[1][1:] * RES**2 > 0.4).sum() > 1):
                    todo.append((sub, level + 1))
                    continue
            d = read_dormer(r, g, m, dz, tex, k, size, area[q] * RES**2)
            if d:
                out.append(d)
    regular(out)
    for d in out:
        pl = r.planes[d["plane"]]
        t, up = frame_of(pl)
        d["t"], d["up"], d["o"] = t, up, t * d["uc"] + up * d["v0"]
        a = d.pop("alb")
        if a is None or pl.mat.startswith("tuile") and a[0] / a[2] > 1.45:
            d["mat"], d["tint"] = pl.mat, pl.tint
        else:
            mat = "zinc" if a[0] / a[2] < 1.35 and (float(a @ [0.2126, 0.7152, 0.0722]) > 0.13 or pl.mat == "zinc") else pl.mat
            d["mat"], d["tint"] = mat, tuple(srgb(tame(a, mat, 0.5))) if mat != pl.mat else pl.tint
    return out


def along(pl, g, full, zone, size):
    """Hauteur courante le long de l'égout (quantile glissant sur 6 m) : corniche, coyau, bandeau."""
    t, up = frame_of(pl)
    u, v = g.x * t[0] + g.y * t[1], g.x * up[0] + g.y * up[1]
    _, _, _, u0, u1, v0, v1 = size
    s = zone & (u > u0 - 0.3) & (u < u1 + 0.3) & (v > v0 - 0.3) & (v < v1 + 0.3)
    i, j = ((u[s] - u0 + 0.3) / 0.4).astype(int), ((v[s] - v0 + 0.3) / RES).astype(int)
    n = np.zeros((i.max() + 1, j.max() + 1))
    h = n.copy()
    np.add.at(n, (i, j), 1)
    np.add.at(h, (i, j), full[s])
    h = np.where(n > 0, h / np.maximum(n, 1), np.nan)
    k = 8
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = np.array([np.nanpercentile(h[max(0, a - k):a + k + 1], 22, axis=0) for a in range(len(h))])
    out = np.zeros(full.shape)
    out[s] = np.nan_to_num(b[i, j])
    return out


def blob(pl, g, m, n):
    """Encombrement d'un volume posé sur un pan : largeur, profondeur, remplissage, bornes u0 u1 v0 v1."""
    t, up = frame_of(pl)
    P = np.stack([g.x[m], g.y[m]], 1)
    u, v = P @ t, P @ up
    v0, v1 = np.percentile(v, [1.5, 99])
    fr = v < v0 + 0.65 * (v1 - v0)
    u0, u1 = np.percentile(u[fr], [2.5, 97.5])
    return u1 - u0 + 0.06, v1 - v0, n * RES**2 / max((u1 - u0 + RES) * (v1 - v0 + RES), 1e-3), u0, u1, v0, v1


def read_dormer(r, g, m, dz, tex, k, size, A):
    from .roof import neutral

    pl = r.planes[k]
    t, up = frame_of(pl)
    w, dep, fill, u0, u1, v0, v1 = size
    if w < 0.6 or w > 9 or dep < 0.4 or fill < 0.5 or A > 45 or dep > 6 or dep > 3.2 * w:
        return None
    P = np.stack([g.x[m], g.y[m]], 1)
    u, v, z, h = P @ t, P @ up, g.z[m], dz[m]
    uc = (u0 + u1) / 2
    inn = (np.abs(u - uc) < w / 2 - 0.12) & (v > v0 + 0.08) & (h > 0.15)
    if inn.sum() < 12:
        return None
    f = fit_top(u[inn] - uc, v[inn] - v0, z[inn], w / 2)
    base = float(pl.z(*(t * uc + up * v0)))
    if f["kind"] == "appentis":
        b = min(max(f["slope"], -0.03), pl.slope - 0.12)
        z0 = float(np.median(z[inn] - b * (v[inn] - v0)))
        d = dict(kind="appentis", eave=z0, ridge=z0, slope=b)
    else:
        hw = w / 2
        drop = f["k"] * hw if f["kind"] != "cintre" else f["k"] * hw**2
        d = dict(kind="cintre" if f["kind"] == "batiere" and f["k"] < 0.36 else f["kind"], ridge=f["ridge"], eave=f["ridge"] - min(drop, hw * 1.7), slope=0.0)
    if d["eave"] - base < 0.25:
        if d["ridge"] - base < 0.7:
            return None
        d["eave"] = base + 0.25
    tall = d["eave"] - base
    if d["ridge"] - base < 0.5 or tall > 4.2 or tall > 2.8 * w or f["err"] > 0.2 or w < 0.95 and tall < 0.6:
        return None
    # Retrait du mur sous le débord de la petite couverture.
    back = 0.20 if d["kind"] == "appentis" and pl.mat.startswith("tuile") else 0.10
    d.update(plane=k, uc=float(uc), v0=float(v0 + back), w=float(w - 0.16), base=base + (back - 0.10) * pl.slope, err=f["err"], area=A)
    if d["kind"] == "appentis":
        d["eave"] = d["ridge"] = d["eave"] + (back - 0.10) * d["slope"]
    px = tex[m & (dz > 0.3)]
    px = px[np.isfinite(px[:, 0])]
    d["alb"] = neutral(np.median(px, 0), np.array([0, 0, 1.0])) if len(px) > 10 else None
    return d


def settle(ds, r):
    """Ramène le devant des lucarnes au droit du mur quand le relevé déborde de l'emprise."""
    from shapely import contains_xy, unary_union

    U = unary_union([c for c, _ in r.cells]).buffer(-0.03)
    for d in ds:
        hw = d["w"] / 2 - 0.05
        us = np.linspace(-hw, hw, max(3, int(d["w"] / 0.1)))
        best = None
        for s in np.arange(0, 1.6, 0.05):
            P = d["o"] + d["t"] * us[:, None] + d["up"] * s
            ok = contains_xy(U, P[:, 0], P[:, 1])
            cut = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            if not len(cut):
                continue
            i, j = max(zip(cut[::2], cut[1::2]), key=lambda c: c[1] - c[0])
            sc = (j - i) / len(us) - 0.25 * s
            if best is None or sc > best[0] + 1e-9:
                best = (sc, s, us[i], us[j - 1])
            if ok.all():
                break
        if best is None:
            d["ridge"] = d["base"]
            continue
        _, s, a, b = best
        if b - a < us[-1] - us[0] - 1e-6:
            d["o"], d["w"] = d["o"] + d["t"] * (a + b) / 2, b - a + 0.1
        if s:
            d["o"] = d["o"] + d["up"] * s
            h = r.height(*d["o"])
            d["base"] = float(h) if np.isfinite(h) else d["base"] + s * r.planes[d["plane"]].slope
            d["eave"] += s * d["slope"]
            if d["kind"] == "appentis":
                d["ridge"] = d["eave"]
    return [d for d in ds if d["ridge"] - d["base"] > 0.4 and d["w"] > 0.55]


def sound(ds, r):
    """Écarte les volumes dont la géométrie ne ressemble pas au relevé, et les doublons."""
    from shapely.geometry import Polygon

    out = []
    for d in sorted(ds, key=lambda d: -d["area"]):
        geo = outline(d, r.height)
        c, e = Polygon(geo["cut"]), geo["ends"]
        if not c.is_valid or not 0.4 < c.area / max(d["area"], 0.3) < 3.0 or c.length > 26 or abs(e[0] - e[1]) > 0.8 + 0.4 * min(e) or min(e) < 0.25:
            continue
        a, b = np.sort(np.linalg.norm(np.diff(np.asarray(c.minimum_rotated_rectangle.exterior.coords)[:3], axis=0), axis=1))
        if a < 0.5 or b > 6 * a:
            continue
        if any(c.intersection(q).area > 0.25 * min(c.area, q.area) for _, q in out):
            continue
        out.append((d, c))
    return [d for d, _ in out]


FORMS = dict(rampant="appentis", appentis="appentis", batiere="batiere", fronton="batiere", pignon="batiere", croupe="croupe", capucine="croupe", pavillon="croupe", cintre="cintre")
FRONTED = {"lucarne", "lucarne_fronton", "belvedere_fronton", "lucarne_triangulaire"}


def listed(r, spec):
    """Lucarnes données par la fiche du toit, sur un versant qu'aucune façade ne décrit : [{x, y, w, h, toit, color}]"""
    if spec is None:
        return r
    from shapely.geometry import Point

    r = copy.copy(r)
    r.dormers = []
    for x in spec:
        o = np.array([x["x"], x["y"]], "f8")
        g, k = min(r.cells, key=lambda c: c[0].distance(Point(o)))
        p = r.planes[k]
        if g.distance(Point(o)) > 0.3 or p.slope < 0.2:
            continue
        t, up = frame_of(p)
        z, h, w, kind = float(p.z(*o)), x["h"], x["w"], FORMS.get(x.get("toit"), "appentis")
        d = dict(kind=kind, base=z, eave=z + h, ridge=z + h, slope=min(0.28, p.slope - 0.15), plane=k, o=o, t=t, up=up, uc=float(o @ t), v0=float(o @ up),
                 w=w, err=0.0, area=w * h, mat=p.mat, tint=p.tint)
        if kind != "appentis":
            d.update(ridge=z + h + (0.14 if kind == "cintre" else 0.45) * w, slope=0.0)
        if x.get("color"):
            d["front"] = x["color"]
        d.update({q: x[q] for q in ("niveaux", "epi", "auvent") if x.get(q) is not None}, baie=dict(x.get("baie") or {}))
        flatten(d, x)
        r.dormers.append(d)
    return r


def recorded(r, facades, far=(), done=None):
    """Lucarnes et châssis notés par le relevé des façades : complètent ou corrigent ceux du LiDAR, sans doublon.

    far : façades d'un autre volume dont les lucarnes tombent peut-être sur celui-ci ; done : lucarnes déjà posées, complété ici."""
    done = set() if done is None else done
    todo = [(f, x) for f in (*facades, *far) for x in f.extras if x.get("kind") in FRONTED and x.get("w") and x.get("h") and id(x) not in done]
    panes = [(f, x) for f in facades for x in f.extras if x.get("kind") == "chassis_toit"]
    if not todo and not panes:
        return r
    r = copy.copy(r)
    r.dormers, r.skylights = [dict(d) for d in r.dormers], list(r.skylights)
    pairs = []
    for i, (f, x) in enumerate(todo):
        for j, d in enumerate(r.dormers):
            v = d["o"] - f.a
            if float(d["up"] @ f.n) > -0.7 or not -8 < float(v @ f.n) < 0.8:
                continue
            du, z = abs(float(v @ f.t) - x["u"]), x["z"] + x["h"] / 2
            if du < max(0.7, 0.5 * max(d["w"], x["w"])) and d["base"] - 0.7 < z < d["ridge"] + 0.9:
                pairs.append((du + 0.3 * abs(z - (d["base"] + d["ridge"]) / 2), i, j))
    seen, taken = {}, set()
    for _, i, j in sorted(pairs):
        if i not in seen and j not in taken:
            seen[i] = j
            taken.add(j)
    ranks = {}
    for i, j in seen.items():
        f, x = todo[i]
        ranks.setdefault((id(f), x.get("rang"), round(x["w"], 1)), []).append((f, x, r.dormers[j]))
    for row in ranks.values():
        obey(row, r)
    lost = 0
    for i, (f, x) in enumerate(todo):
        d = r.dormers[seen[i]] if i in seen else place(r, f, x, any(f is g for g in far))
        if d is None:
            lost += 1
            continue
        done.add(id(x))
        d["cote"] = True  # altitudes lues sur la photo : un coyau ne les change pas
        if i not in seen:
            d["sans_d"] = x.get("d") is None
            r.dormers.append(d)
        attire(d, x, r)
        twin = next((r.dormers[seen[j]] for j, (g, y) in enumerate(todo) if j in seen and i not in seen and g is f and y.get("rang") == x.get("rang") and abs(y["w"] - x["w"]) < 0.1), None)
        if twin is not None and twin["plane"] == d["plane"]:  # même rangée qu'une lucarne mesurée : mêmes cotes
            up = float((np.asarray(twin["o"]) - d["o"]) @ d["up"])
            d.update({k: twin[k] for k in ("kind", "w", "eave", "ridge", "base", "slope", "mat", "tint")}, o=d["o"] + d["up"] * up)
    rows = {}
    for i, (f, x) in enumerate(todo):  # lucarnes notées pareilles dans une rangée : largeur commune
        if i in seen:
            rows.setdefault((id(f), x.get("rang"), round(x["w"], 1)), []).append(r.dormers[seen[i]])
    for ds in rows.values():
        w = float(np.median([d["w"] for d in ds]))
        for d in ds:
            if d.get("baie") and d["baie"].get("w"):
                d["baie"]["w"] *= w / d["w"]
            d["w"] = w
    for f, x in panes:
        pane(r, f, x)
    r.info = {**r.info, "releve": (len(seen), len(todo) - len(seen) - lost, lost)}
    return r


def obey(row, r, tol=0.3):
    """Forme et base écrites dans la fiche pour une rangée de lucarnes vues par le LiDAR : il ne garde que leur place.

    row : [(façade, extra, lucarne)]. Le haut mesuré reste à `tol` près. Une grande lucarne bien mesurée garde ses cotes."""
    near = lambda v, ref: min(max(v, ref - tol), ref + tol)
    sure = [x["w"] > 2.5 and d["err"] <= 0.06 for _, x, d in row]
    hits = [None if s else slope_at(r, f, x["u"] if f.round else float((d["o"] - f.a) @ f.t), 0.0, x["z"]) for s, (f, x, d) in zip(sure, row)]
    gap = [h[2] - d["base"] for h, (_, _, d) in zip(hits, row) if h is not None]
    move = bool(gap) and abs(float(np.median(gap))) > tol
    for h, s, (f, x, d) in zip(hits, sure, row):
        kind, was = "batiere" if x["kind"] != "lucarne" else FORMS.get(x.get("toit"), d["kind"]), d["kind"]
        lean = "appentis" in (kind, was) and kind != was  # un seul des deux est en appentis : le LiDAR a mal lu le dessus
        if s and lean:
            continue
        if move and h is not None:
            o, k, z = h
            t, up = frame_of(r.planes[k])
            e = d["eave"] + float((o - d["o"]) @ d["up"]) * d["slope"]
            d.update(o=o, plane=k, t=t, up=up, base=z, eave=e, ridge=e if d["kind"] == "appentis" else d["ridge"], fiche=True)
        elif not lean:
            d["kind"] = kind
            continue
        slope, front, top = r.planes[d["plane"]].slope, x["z"] + x["h"], x.get("faite")
        if kind == "appentis":
            e = max(near(front, d["eave"]), d["base"] + 0.3)
            d.update(eave=e, ridge=e, slope=max(min(0.32 if lean else d["slope"], slope - 0.15), 0.0))
        else:
            rise = (0.15 if kind == "cintre" else 0.42 if d["w"] < 2 else 0.32) * d["w"]
            zr = near(top or (front + rise if lean else d["ridge"]), d["ridge"])
            d.update(ridge=zr, eave=max(min(front if lean else near(front, d["eave"]), zr - 0.12 * d["w"]), d["base"] + 0.3), slope=0.0)
            d["ridge"] = max(d["ridge"], d["eave"] + 0.12 * d["w"])
        d["kind"] = kind


def attire(d, x, r):
    """Applique à une lucarne les couleurs et la baie relevées ; sa forme est déjà celle de la fiche."""
    if d["kind"] == "cintre":  # segment surbaissé : flèche d'un sixième de la largeur au plus
        d["eave"] = d["ridge"] - min(max(d["ridge"] - d["eave"], 0.12 * d["w"]), 0.16 * d["w"])
    p = r.planes[d["plane"]]
    cover = x.get("couverture", "")
    if cover.startswith("tuile"):
        d["mat"], d["tint"] = (p.mat, p.tint) if p.mat.startswith("tuile") else ("tuile_plate", "#8d5f4a")
    elif cover == "zinc":
        d["mat"], d["tint"] = "zinc", ZINC_DARK if d["kind"] == "cintre" else d["tint"] if d["mat"] == "zinc" else ZINC
    elif cover == "ardoise":
        d["mat"], d["tint"] = "ardoise", p.tint if p.mat == "ardoise" else "#55585d"
    if x.get("couverture_color"):
        d["tint"] = x["couverture_color"]
    if x.get("color"):
        d["front"] = x["color"]
    if x.get("joues"):
        d["cheek"] = ("enduit_ancien", x["joues"])
    if x.get("baies"):
        d["baies"] = [(b["u"] - x["u"], b["w"], b["h"], b["z"] - x["z"]) for b in x["baies"]]
    if d["err"] and x["w"] < 2.5:  # le relevé photographique borne la largeur, un peu gonflée par la maille du LiDAR
        d["w"] = min(max(d["w"], 0.85 * x["w"]), 1.2 * x["w"])
    d["baie"] = dict(x.get("baie") or {})
    if d["baie"].get("w") and d["baie"].get("h") and not d.pop("fiche", False):  # mesurée en raccourci depuis la rue : elle suit la façade vue par le LiDAR
        b, tall = d["baie"], d["eave"] - d["base"]
        b["w"] = b["w"] * min(max((d["w"] - 0.05) / x["w"], 1.0), 1.5)
        b["h"] = b["h"] * min(max(tall / x["h"], 1.0), 1.5)
    d["epaules"] = [(e["u"] - x["u"], e["w"], e["h"]) for e in x.get("epaulements") or []]
    d["oculus"] = (x.get("oculus") or {}).get("diametre")
    d.update({q: x[q] for q in ("niveaux", "epi", "auvent") if x.get(q) is not None})
    flatten(d, x)


def flatten(d, x):
    """Hauteur de fronton écrite dans la fiche : elle l'emporte sur `faite`, sur le LiDAR et sur la pente d'office."""
    if x.get("fronton") is not None and d["kind"] != "appentis":
        d["ridge"] = d["eave"] + max(float(x["fronton"]), 0.05)


def tuck(dormers, height, planes):
    """Le toit d'une lucarne en appentis s'arrête au pied de celles du rang au-dessus : il se couche moins, jamais au travers."""
    out = []
    for d in dormers:
        if d["kind"] == "appentis":
            room = 99.0
            for q in dormers:
                if q is d or float(planes[q["plane"]].down @ planes[d["plane"]].down) < 0.95:
                    continue
                v = np.asarray(q["o"]) - d["o"]
                if float(v @ d["up"]) > 0.4 and abs(float(v @ d["t"])) < (d["w"] + q["w"]) / 2 + 0.1:
                    room = min(room, float(v @ d["up"]) - 0.04)
            reach = lambda s: max(outline({**d, "slope": s}, height)["ends"])
            if d["slope"] > 0.02 and reach(d["slope"]) > room + 0.05:
                a, b = 0.02, d["slope"]
                for _ in range(12 if reach(0.02) <= room + 0.05 else 0):
                    c = (a + b) / 2
                    a, b = (c, b) if reach(c) <= room + 0.05 else (a, c)
                d = {**d, "slope": a}
        out.append(d)
    return out


def slope_at(r, f, u, back, z, aim=0.0):
    """(point, pan, altitude) du versant qui descend vers la façade, à l'altitude z au moins ; z + aim : l'altitude relevée.

    Le recul `back` ferait monter de 1 à 2 m une lucarne posée sur un brisis, ou la renverrait sur le terrasson : là, c'est
    l'altitude relevée qui l'emporte, au besoin en avant du mur quand le pied du brisis y est."""
    from shapely.geometry import LineString

    hit = rise_to(r, f, u, back, z)
    if hit is not None and hit[2] < z + aim + 0.2:
        return hit
    a, n = f.stand(u)
    for g, k in r.cells:
        pl = r.planes[k]
        if pl.slope < 1.35 or float(pl.down @ n) < 0.7:
            continue
        inside = g.intersection(LineString([a + n * 1.5, a - n * 9.0]))
        if inside.geom_type != "LineString" or inside.is_empty:
            continue
        lo, hi = sorted(float((a - np.array(q)) @ n) for q in inside.coords)
        s = float(z + aim - pl.z(*a)) / (pl.slope * float(pl.down @ n))  # recul où ce pan passe à l'altitude relevée
        if lo <= max(back, 0.0) + 0.1 and s < hi - 0.02:  # brisis de cette façade, non celui d'un volume en retrait
            q = a - n * max(s, lo - getattr(r, "avance", 0.0))
            if hit is None or float(pl.z(*q)) < hit[2]:
                return q, k, float(pl.z(*q))
    return hit


def rise_to(r, f, u, back, z):
    """Premier point du versant, à partir du recul `back`, où il atteint z."""
    from shapely.geometry import Point

    a, n = f.stand(u)
    for s in np.arange(max(back, 0.0), 9.0, 0.1):
        p = a - n * s
        for g, k in r.cells:
            pl = r.planes[k]
            if pl.slope > 0.35 and float(pl.down @ n) > 0.7 and g.covers(Point(p)):
                h = float(pl.z(*p))
                if h > z:  # sur un brisis, un pas de 10 cm vaut 70 cm de hauteur : on revient au point exact
                    s2 = max(s - (h - z) / (pl.slope * float(pl.down @ n)), max(back, 0.0))
                    q = a - n * s2
                    return (q, k, float(pl.z(*q))) if g.buffer(0.02).covers(Point(q)) else (p, k, h)
                break
    return None


def place(r, f, x, far=False):
    """Lucarne relevée que le LiDAR n'a pas vue, ou bâtiment sans LiDAR : posée sur le versant de la rue.

    far : la façade longe un autre volume ; le versant doit alors passer à l'altitude notée."""
    from shapely.geometry import Polygon

    hit = slope_at(r, f, x["u"], -min(x.get("d", -0.3) or 0, 0), x["z"] - 0.15, 0.15)
    if hit is None or far and hit[2] - x["z"] > 0.7:
        return None
    o, k, h = hit
    pl = r.planes[k]
    t, up = frame_of(pl)
    lift = max(h - x["z"], 0.0) if h - x["z"] > 0.35 else 0.0
    form = "batiere" if x["kind"] != "lucarne" else FORMS.get(x.get("toit"), "appentis")
    w, z1 = float(x["w"]), x["z"] + x["h"] + lift
    d = dict(plane=k, o=o, t=t, up=up, w=w, base=h, err=0.0, area=w * 1.6, uc=float(o @ t), v0=float(o @ up), kind=form, mat=pl.mat, tint=pl.tint, slope=0.0)
    if x["kind"] == "lucarne_triangulaire":
        d.update(eave=h + 0.04, ridge=max(z1, h + 0.4), tri=True)
    elif form == "appentis":
        d.update(eave=z1, ridge=z1, slope=min(0.32, pl.slope - 0.25))
    elif form == "cintre":
        d.update(ridge=z1 + 0.22, eave=z1 + 0.22 - 0.15 * w)
    else:
        top = x.get("faite")
        d.update(eave=z1, ridge=top + lift if top and top + lift > z1 + 0.15 else z1 + (0.42 if w < 2 else 0.32) * w)
    for b in (d["slope"], 0.05):  # couverture trop longue, posée en travers d'un arêtier : on l'aplatit, sinon on renonce
        d["slope"] = min(b, d["slope"])
        geo = outline(d, r.height)
        c, e = Polygon(geo["cut"]), geo["ends"]
        ok = c.is_valid and max(e) < 1.2 + 2.2 * x["h"] and abs(e[0] - e[1]) < 1.2
        if ok:
            break
    if not ok:
        return None
    over = lambda q: Polygon(outline(q, r.height)["cut"]).intersection(c).area > 0.2 * c.area
    r.dormers[:] = [q for q in r.dormers if not (q.get("invente") and over(q))]
    if any(over(q) for q in r.dormers):  # deux rangs serrés : la couverture du bas s'arrête au pied de celle du haut
        *L, d = tuck([*r.dormers, d], r.height, r.planes)
        c = Polygon(outline(d, r.height)["cut"])
        if any(over(q) for q in L):
            return None
        r.dormers[:] = L
    r.chimneys = [q for q in r.chimneys if np.hypot(q["x"] - o[0], q["y"] - o[1]) > 0.6 * w]
    r.skylights = [q for q in r.skylights if not c.buffer(0.1).intersects(Polygon([q["o"] + q["t"] * a * q["w"] / 2 + q["up"] * b * q["h"] / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))]
    return d


def pane(r, f, x):
    """Châssis de toit relevé : ajouté s'il manque."""
    hit = slope_at(r, f, x["u"], 0.0, x["z"] + x.get("h", 0.8) * 0.4)
    if hit is None:
        return
    o, k, _ = hit
    t, up = frame_of(r.planes[k])
    if any(np.hypot(*(np.asarray(s["o"]) - o)) < 0.9 for s in r.skylights) or any(np.hypot(*(np.asarray(d["o"]) + d["up"] * 0.7 - o)) < 0.7 * d["w"] for d in r.dormers):
        return
    r.skylights.append(dict(o=o, t=t, up=up, w=float(x.get("w", 0.7)), h=float(min(x.get("h", 0.9), 1.4)), plane=k))


def regular(ds):
    """Les lucarnes d'une même rangée prennent des cotes communes."""
    left = sorted(range(len(ds)), key=lambda i: -ds[i]["area"])
    while left:
        i = left.pop(0)
        a = ds[i]
        grp = [i] + [j for j in left if ds[j]["plane"] == a["plane"] and abs(ds[j]["v0"] - a["v0"]) < 0.4
                     and (abs(ds[j]["w"] - a["w"]) < 0.3 and abs(ds[j]["ridge"] - a["ridge"]) < 0.35 and (ds[j]["kind"] == "appentis") == (a["kind"] == "appentis")
                          or abs(ds[j]["w"] - a["w"]) < 0.45 and 0.6 < ds[j]["area"] / a["area"] < 1.65)]
        left = [j for j in left if j not in grp]
        if len(grp) < 2:
            continue
        kinds = [ds[j]["kind"] for j in grp]
        kind = max(sorted(set(kinds)), key=kinds.count)
        ref = [ds[j] for j in grp if ds[j]["kind"] == kind]
        med = {k: float(np.median([d[k] for d in ref])) for k in ("w", "v0", "ridge", "eave", "slope", "base")}
        albs = [ds[j]["alb"] for j in grp if ds[j]["alb"] is not None]
        for j in grp:
            ds[j].update(med, kind=kind, alb=np.median(albs, 0) if albs else None)


def find_skylights(r, g, lab, tex, busy):
    """Châssis de toit : taches rectangulaires grises ou bleutées sur un toit de tuiles."""
    import cv2

    from .roof import components

    out = []
    rb = tex[..., 0] / np.maximum(tex[..., 2], 1e-3)
    for k, p in enumerate(r.planes):
        if not p.mat.startswith("tuile") or p.slope < 0.3:
            continue
        m = (lab == k) & ~busy & np.isfinite(rb)
        if m.sum() < 400:
            continue
        ref = np.median(rb[m])
        s = m & (rb < 0.72 * ref)
        s = cv2.morphologyEx(s.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        L, area = components(s, 4)
        t, up = frame_of(p)
        for q in range(1, len(area)):
            if not 20 <= area[q] <= 160:
                continue
            c = L == q
            P = np.stack([g.gx[c], g.gy[c]], 1)
            u, v = P @ t, P @ up
            w, h = np.ptp(u) + RES, np.ptp(v) + RES
            if area[q] * RES**2 / (w * h) < 0.62 or not (0.4 < w < 1.6 and 0.3 < h < 1.6):
                continue
            hh = min(max(h / p.nz, 0.6), 1.6)
            w = min(max(w, 0.55), 1.3)
            o = t * (u.min() + u.max()) / 2 + up * (v.min() + v.max()) / 2
            out.append(dict(plane=k, o=o, t=t, up=up, w=float(round(w / 0.1) * 0.1), h=float(round(hh / 0.1) * 0.1)))
    return out


# ---------------------------------------------------------------- construction


def window(m, f, u, z, w, h, d, color, leaves=2, rows=2, lod=0, glass=GLASS):
    """Fenêtre à cadre simple dans une baie : u milieu, z bas, d fond de la feuillure (négatif)."""
    x0, x1, z1 = u - w / 2, u + w / 2, z + h
    if lod == 1 and w > 0.5 and h > 0.5:  # vitres et montants côte à côte, dans le même plan : sinon la baie n'est qu'un trou sombre
        n = max(2, leaves)
        s = 0.13 if n == 2 else 0.1  # le cadre, plus fin qu'un pixel, est compté dans les montants
        g = (w - (n - 1) * s) / n
        for i in range(2 * n - 1):
            a = x0 + (i + 1) // 2 * g + i // 2 * s
            b = a + (s if i % 2 else g)
            m.quad(f(a, z, d), f(b, z, d), f(b, z1, d), f(a, z1, d), *(("bois_peint", color) if i % 2 else ("verre", glass)))
        return
    m.quad(f(x0, z, d), f(x1, z, d), f(x1, z1, d), f(x0, z1, d), "verre", glass)
    if lod:
        return
    e, s, p = 0.055, 0.03, d + 0.035  # largeur des bois, petits-bois, plan avant des bois

    def bar(a, b, c, e_, skip):  # les chants contre la maçonnerie ne se voient pas
        f.box(m, a, b, c, e_, d + 0.004, p, "bois_peint", color, "Y" + skip)
    bar(x0, z, w, e, "xXz"), bar(x0, z1 - e, w, e, "xXZ")
    bar(x0, z + e, e, h - 2 * e, "xzZ"), bar(x1 - e, z + e, e, h - 2 * e, "XzZ")
    n = max(1, leaves)
    for i in range(1, n):
        bar(x0 + w * i / n - 0.045, z + e, 0.09, h - 2 * e, "zZ")
    lw = (w - 2 * e - (n - 1) * 0.09) / n
    for i in range(n):
        a = x0 + e + i * (lw + 0.09)
        for j in range(1, rows):
            m.quad(f(a, z + h * j / rows - s / 2, d + 0.012), f(a + lw, z + h * j / rows - s / 2, d + 0.012),
                   f(a + lw, z + h * j / rows + s / 2, d + 0.012), f(a, z + h * j / rows + s / 2, d + 0.012), "bois_peint", color)


def hole(m, f, u, z, w, h, d, mat, tint, lod=0):
    """Tableaux d'une baie rectangulaire creusée jusqu'à d (négatif)."""
    x0, x1, z1 = u - w / 2, u + w / 2, z + h
    m.quad(f(x0, z, 0), f(x0, z, d), f(x0, z1, d), f(x0, z1, 0), mat, tint)
    m.quad(f(x1, z, d), f(x1, z, 0), f(x1, z1, 0), f(x1, z1, d), mat, tint)
    m.quad(f(x0, z1, 0), f(x0, z1, d), f(x1, z1, d), f(x1, z1, 0), mat, tint)
    m.quad(f(x0, z, d), f(x0, z, 0), f(x1, z, 0), f(x1, z, d), mat, tint)


def meet(height, p, up, zf, reach=9.0, step=0.04):
    """Distance vers le faîtage où la surface z = zf(s) rentre dans le toit."""
    s = np.arange(0.0, reach, step)
    q = p + up * s[:, None]
    h = height(q[:, 0], q[:, 1])
    first = np.flatnonzero(np.isfinite(h))
    if not len(first):
        return 0.0
    ok = np.arange(len(s)) >= first[0]
    out = ~np.isfinite(h)
    gap = np.convolve(out, np.ones(4), "full")[3:] >= 4  # une couture de quelques centimètres entre pans n'arrête rien
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(ok & (gap | (h >= zf(s) - 0.01)))
    return float(s[hit[0]] if len(hit) else s[-1])


def outline(d, height, soft=False):
    """Géométrie d'une lucarne : pans [(polygone 2D, plan)], profil avant [(u, z)], emprise à ôter du toit.

    soft : toit déformé, dont la rencontre avec la lucarne se cherche en plusieurs points."""
    from .roof import Plane

    t, up, o = np.asarray(d["t"]), np.asarray(d["up"]), np.asarray(d["o"])
    hw, so, fo = d["w"] / 2, 0.12, 0.27 if d["kind"] == "appentis" and d["mat"].startswith("tuile") else 0.16  # demi-largeur, débords latéral et frontal
    if d.get("tri"):  # petit triangle de métal : les versants s'arrêtent au nu de la façade
        so, fo = 0.0, 0.03
    W = hw + so
    at = lambda u, v: o + t * u + up * v

    def plane(z0, ku, kv):  # z = z0 + ku*u + kv*v
        g2 = t * ku + up * kv
        return Plane(np.array([g2[0], g2[1], z0 - g2 @ o]), d["mat"], d["tint"])
    ze, zr, kind = d["eave"], d["ridge"], d["kind"]
    faces = []
    if kind == "appentis":
        b = d["slope"]
        e = [meet(height, at(u, 0), up, lambda s: ze + b * s) + 0.06 for u in (-hw, hw)]
        if soft:
            back = [(u, meet(height, at(u, 0), up, lambda s: ze + b * s)) for u in np.linspace(hw, -hw, 7)]
            e = [max(v for _, v in back) + 0.1] * 2
        p = plane(ze, 0, b)
        faces.append((np.array([at(-W, -fo), at(W, -fo), at(W, e[1]), at(-W, e[0])]), p))
        front = [(-hw, ze), (hw, ze)]
        cut = np.array([at(-hw, 0), at(hw, 0), at(hw, e[1] - 0.06), at(-hw, e[0] - 0.06)])
        if soft:
            cut = np.array([at(-hw, 0), at(hw, 0), *[at(u, max(v, 0.02)) for u, v in back]])
        ends = e
    else:
        n = 1 if kind != "cintre" else 4
        us = np.linspace(0, W, n + 1)
        prof = (lambda u: zr - (zr - ze) * (np.abs(u) / hw)) if kind != "cintre" else (lambda u: zr - (zr - ze) * (np.abs(u) / hw) ** 2)
        lap = 0.14 if soft else 0.06
        vr = meet(height, at(0, 0), up, lambda s: zr + 0 * s) + lap
        vs = {0.0: vr}
        for sg in (-1, 1):
            for u in us[1:]:
                vs[sg * u] = min(meet(height, at(sg * min(u, hw), 0), up, lambda s: float(prof(u)) + 0 * s) + lap, vr)
        vh = -fo
        if kind == "croupe":
            k = (zr - ze) / hw
            vh = min(W - fo, vr - 0.05)
            zf = zr - k * W
            faces.append((np.array([at(-W, -fo), at(W, -fo), at(0, vh)]), plane(zf + (zr - zf) / (vh + fo) * fo, 0, (zr - zf) / (vh + fo))))
        for sg in (1, -1):
            for a, b in zip(us, us[1:]):
                za, zb = float(prof(a)), float(prof(b))
                p = plane(za + (za - zb) / (b - a) * a, -sg * (za - zb) / (b - a), 0)
                fa = vh if a == 0 else -fo
                q = [at(sg * a, fa), at(sg * b, -fo), at(sg * b, max(vs[sg * b], -fo + 0.02)), at(sg * a, vs[sg * a])]
                faces.append((np.array(q if sg > 0 else q[::-1]), p))
        front = [(-hw, ze), (0, zr), (hw, ze)] if kind == "batiere" else [(-hw, ze), (hw, ze)] if kind == "croupe" else \
            [(u, float(prof(u))) for u in np.linspace(-hw, hw, 9)]
        ends = [vs[-W], vs[W]]
        cut = np.array([at(-hw, 0), at(hw, 0), at(hw, max(ends[1] - 0.06, 0.02)), at(0, vr - 0.06), at(-hw, max(ends[0] - 0.06, 0.02))])
        if soft:
            back = [(u, meet(height, at(u, 0), up, lambda s: float(prof(u)) + 0 * s)) for u in np.linspace(hw, -hw, 9)]
            cut = np.array([at(-hw, 0), at(hw, 0), *[at(u, max(v, 0.02)) for u, v in back]])
    return dict(faces=faces, front=front, cut=cut, ends=ends, at=at, hw=hw, W=W, fo=fo)


def build_dormer(m, d, geo, height, color=WOOD, lod=0, cheek=None):
    from .roof import lift

    f = Frame(geo["at"](-geo["hw"], 0), geo["at"](geo["hw"], 0))
    w, hw = d["w"], geo["hw"]
    foot = np.array([geo["at"](u, 0.05) for u in np.linspace(-hw, hw, 5)])
    zb = float(np.nanmin(np.r_[d["base"], height(*foot.T)])) - 0.06
    ze = d["eave"]
    top = [(u + hw, z - 0.03) for u, z in geo["front"]]
    # Façade : planche de bois, baies réparties, allège.
    n = 1 if w < 1.75 else max(2, int(round(w / 1.45)))
    pitch = w / n
    ww = min(pitch - 0.30, 1.35) if w > 0.95 else w - 0.24
    zs = d["base"] + 0.12
    zt = ze - 0.12 if d["kind"] != "batiere" or ze - zs > 0.75 else ze + 0.35 * (d["ridge"] - ze)
    arc, pw = d["kind"] == "cintre", min(0.13, 0.11 * w) if d["kind"] == "cintre" else min(0.09, 0.09 * w)
    if arc:  # fronton en segment : la baie s'arrête sous l'entablement
        zt, zs = ze - 0.16, d["base"] + 0.04
    if zt - zs < 0.3:
        zs = d["base"] + 0.05
    sill = max(zs, zt - 1.5)
    wins = [(pitch * (i + 0.5), sill, ww, zt - sill) for i in range(n)] if zt - sill > 0.16 and ww > 0.25 else []
    wc, lv, rw = color if color == WOOD else "#e6e3dc", 0, 0
    if d.get("baies"):
        wins = [(hw + u * min(1, w / max(2 * abs(u) + a + 0.2, 0.1)), min(max(zs, d["base"] + z), ze - 0.4), a, h) for u, a, h, z in d["baies"]]
        wins = [(u, z, a, min(h, ze - 0.1 - z)) for u, z, a, h in wins if u - a / 2 > 0.05 and u + a / 2 < w - 0.05 and ze - z > 0.5]
    elif d.get("baie") and wins:
        b = d["baie"]
        a, h = min(b.get("w", ww), w - 0.16), min(b.get("h", 1.0), zt + 0.06 - d["base"] - 0.05)
        if arc:
            a, h = min(a, w - 2 * pw - 0.04), min(max(h, 1.45 * a), zt - d["base"] - 0.04)
        z = zt - h if arc else max(zt - h, d["base"] + 0.05)
        if h > 0.2 and b.get("w", ww) < w + 0.3:
            wins = [(hw, z, a, min(h, zt + (0 if arc else 0.06) - z))]
        wc, lv, rw = b.get("color", color), b.get("leaves", 0), b.get("rows", 0)
    if d.get("appui"):  # sur un brisis de tuiles, la vitre commence au-dessus du rang qui bute contre la lucarne
        lift_ = lambda z, h: max(min(d["base"] + d["appui"] - z, h - 0.4), 0.0)  # noqa: E731
        wins = [(u, z + lift_(z, h), a, h - lift_(z, h)) for u, z, a, h in wins]
    rows = int(d.get("niveaux") or 1) if wins and not d.get("baies") else 1
    low, step = d["base"] + 0.10, (zt - d["base"] - 0.10) / rows
    if rows > 1 and step > 0.5:  # fenêtres l'une sur l'autre
        tall = min(wins[0][3] if d.get("baie") else 9, step - 0.2)
        wins = [(u, low + step * (i + 1) - 0.06 - tall, a, tall) for i in range(rows) for u, _, a, _ in wins]
    else:
        rows = 1
    ring = [f(0, zb), f(w, zb), *[f(u, z) for u, z in top[::-1]]]
    if d.get("tri"):
        gablet(m, f, d, zb, color, lod)
        wins, hs, ring = [], [], None
    hs = [[f(u - a / 2, z), f(u + a / 2, z), f(u + a / 2, z + h), f(u - a / 2, z + h)] for u, z, a, h in wins]
    if ring:
        m.poly(ring, "bois_peint", color, lm=False, holes=hs if lod < 2 else ())
    dep = -0.09
    for u, z, a, h in wins if lod < 2 else ():
        if lod == 0:
            hole(m, f, u, z, a, h, dep, "bois_peint", color)
        window(m, f, u, z, a, h, dep if lod == 0 else -0.004, wc, leaves=lv or (2 if a > 0.75 else 1), rows=rw or (3 if h > 1.1 else 2), lod=lod)
        if lod == 0:
            f.box(m, u - a / 2 - 0.05, z - 0.05, a + 0.1, 0.05, 0, 0.05, "bois_peint", color)
        if (d.get("baie") or {}).get("shutters"):
            shut(m, f, u, z, a, h, d["baie"]["shutters"], lod, d.get("old"), 0.06 if arc else 0.03)
    if rows > 1 and d.get("auvent") is not False and lod < 2:
        for i in range(1, rows):
            canopy(m, d, geo, low + step * i, lod)
    if d.get("epi") and lod < 2:
        finial(m, d, geo, lod)
    if lod == 0 and not d.get("baies") and not d.get("tri"):
        trim(m, f, d, w, zb, pw, color, arc)
    if lod == 0 and d["kind"] == "appentis" and geo["fo"] > 0.2:  # abouts de chevrons sous le débord de tuiles
        n, L, h = max(2, int(round(w / 0.45))), geo["fo"] - 0.05, 0.075
        up, zu = np.r_[d["up"] * L, d["slope"] * L], ze - 0.07 - h
        for i in range(n):
            u = -hw + 0.03 + (w - 0.13) * i / (n - 1)
            m.box(np.r_[geo["at"](u, -L), zu - d["slope"] * L], np.r_[d["t"] * 0.07, 0], up, (0, 0, h), "bois_peint", color, "YZ")
        f.box(m, -0.08, zu - 0.02, w + 0.16, 0.06, 0, 0.035, "bois_peint", color)
    if lod == 0 and d.get("oculus"):
        a, z = 2 * d["oculus"], (ze + d["ridge"]) / 2 - 0.05
        f.box(m, hw - a / 2, z - a / 2, a, a, 0, 0.015, "verre", GLASS)
    for u, a, h in d.get("epaules") or ():
        if lod < 2:
            f.box(m, hw + u - a / 2, zb, a, h, -0.25, -0.02, "enduit_lisse", color)
    # Joues.
    cm, ct = cheek or (d["mat"], d["tint"])
    for sg, e in ((-1, geo["ends"][0]), (1, geo["ends"][1])):
        s = np.linspace(0, max(e, 0.05), 2)
        A, B = geo["at"](sg * hw, 0), geo["at"](sg * hw, s[1])
        zt_ = lambda v: ze + (d["slope"] * v if d["kind"] == "appentis" else 0) - 0.03
        hb = height(*B)
        P = [np.r_[A, zb], np.r_[B, min(zt_(s[1]), float(hb) if np.isfinite(hb) else zt_(s[1])) - 0.06], np.r_[B, zt_(s[1])], np.r_[A, zt_(0)]]
        w5 = np.linspace(0, 1, 6)[1:-1, None]  # versant creusé : le bas de la joue descend sous le point le plus bas
        sink = np.nanmax(np.r_[0, (P[0] * (1 - w5) + P[1] * w5)[:, 2] + 0.05 - height(*(A * (1 - w5) + B * w5).T)])
        if sink > 0:
            P[0], P[1] = P[0] - (0, 0, sink), P[1] - (0, 0, sink)
        if np.linalg.norm(P[1] - P[2]) < 0.02:
            P = [P[0], P[1], P[3]]
        P = np.array(P if sg > 0 else P[::-1])
        uv = np.stack([(P[:, :2] - A) @ d["up"], P[:, 2]], 1)
        m.poly(P, cm, ct, uv=uv, lm=False)
        if lod == 0 and s[1] > 0.3 and not d.get("old"):  # bavette de zinc sur le versant
            e = s[1] - 0.16
            q = [geo["at"](sg * u, v) for u, v in ((hw, 0.0), (hw + 0.075, 0.0), (hw + 0.075, e), (hw, e))]
            h = height(*np.array(q).T)
            if np.isfinite(h).all() and abs((h[1] - h[0]) + (h[2] - h[3])) < 0.1:
                P = np.c_[q, h + 0.014]
                m.quad(*(P if sg > 0 else P[::-1]), "zinc", ZINC)
    # Couverture : dessus, chant, sous-face du débord.
    th = 0.02 if d.get("tri") else 0.07 if d["mat"].startswith("tuile") else 0.045
    from shapely.geometry import Polygon

    body = Polygon([geo["at"](-hw, 0.0), geo["at"](hw, 0.0), geo["at"](hw, 9), geo["at"](-hw, 9)])
    for q, p in geo["faces"]:
        if lod < 2:
            lift(m, Polygon(q), p, d["mat"], d["tint"], lm=False, dz=0.0)
        if lod == 0:
            for g in getattr(Polygon(q).difference(body), "geoms", [Polygon(q).difference(body)]):
                if g.geom_type == "Polygon" and g.area > 1e-4:
                    lift(m, g, p, "bois_peint", color, lm=False, dz=-th, flip=True)
    if lod < 2:
        edge = ("zinc", ZINC) if d["mat"] in ("zinc", "ardoise") and not d.get("tri") else (d["mat"], d["tint"])
        rim(m, geo, th, *edge)
        if lod == 0 and d["kind"] in ("batiere", "croupe"):
            a = [q for q, p in geo["faces"]][-1 if d["kind"] == "batiere" else 1]
            p0 = np.r_[geo["at"](0, -geo["fo"] if d["kind"] == "batiere" else min(geo["W"] - geo["fo"], 9)), d["ridge"]]
            p1 = np.r_[geo["at"](0, max(meet(height, geo["at"](0, 0), d["up"], lambda s: d["ridge"] + 0 * s), 0.1)), d["ridge"]]
            if np.linalg.norm(p1 - p0) > 0.2:
                r = 0.025 if d.get("tri") else 0.075
                m.sweep([p0, p1], [(r * math.cos(x), r * math.sin(x) - 0.02) for x in np.linspace(0, math.pi, 5)], *(edge if edge[0] == "zinc" else (d["mat"], d["tint"])))


def gablet(m, f, d, zb, color, lod=0):
    """Façade d'une lucarne triangulaire : tout le triangle, une ouverture en ogive au milieu, un liseré clair le long des rives."""
    from .roof import hexcolor

    w, hw, z0, H, b = d["w"], d["w"] / 2, d["eave"] - 0.02, d["ridge"] - d["eave"], d.get("baie") or {}
    a, h, k = float(b.get("w", 0.4 * w)), float(b.get("h", 0.45 * H)), 0.035
    x = np.linspace(0, 1, 6)[:-1]
    for _ in range(20):  # l'ogive tient entre les deux liserés
        R = (h * h + a * a / 4) / a
        half = [(a / 2 - R + math.sqrt(R * R - (h * s) ** 2), z0 + 0.05 + h * s) for s in x]
        if all((z - z0) / H + (u + k * math.hypot(hw, H) / H + 0.01) / hw < 1 for u, z in [*half, (0, z0 + 0.05 + h)]):
            break
        a, h = 0.93 * a, 0.93 * h
    og = [(hw - half[0][0], half[0][1]), *[(hw + u, z) for u, z in half], (hw, z0 + 0.05 + h), *[(hw - u, z) for u, z in half[:0:-1]]]
    ring = [f(0, zb), f(w, zb), f(w, z0), f(hw, z0 + H), f(0, z0)]
    m.poly(ring, "bois_peint", color, lm=False, holes=[[f(u, z) for u, z in og]] if lod < 2 else ())
    if lod > 1:
        return
    dep = -0.05 if lod == 0 else -0.004
    c = np.array(hexcolor(color) if isinstance(color, str) else color, float)
    m.poly([f(u, z, dep) for u, z in og], *(("bois_peint", b["color"]) if b.get("color") else ("verre", GLASS)), lm=False)
    if lod:
        return
    for (u0, z_0), (u1, z_1) in zip(og, og[1:] + og[:1]):
        m.quad(f(u0, z_0, 0), f(u1, z_1, 0), f(u1, z_1, dep), f(u0, z_0, dep), "bois_peint", color)
    s = k * math.hypot(hw, H) / hw  # largeur du liseré mesurée à la verticale
    pale = tuple(np.clip(c * 1.25 + 0.06, 0, 1))
    for sg in (-1, 1):
        q = [f(hw + sg * hw, z0, 0.012), f(hw, z0 + H, 0.012), f(hw, z0 + H - s, 0.012), f(hw + sg * hw * (1 - s / H), z0, 0.012)]
        m.quad(*(q if sg > 0 else q[::-1]), "bois_peint", pale)


def shut(m, f, u, z, w, h, s, lod=0, old=False, d=0.03):
    """Volets battants d'une baie de comble, avec les clés des volets de façade. f : repère du mur ; u, z : milieu et bas de la baie ; d : nu de la menuiserie."""
    from .ornament import Local
    from .windows import leaf

    kind = s.get("kind", "battants_pleins")
    if not kind.startswith("battants"):
        return
    own = s.get("angles") or [180 * float(s.get("open", 1.0))] * (1 if w < 0.62 else 2)
    G, lw = Local.of(m, f, lod, q=0.75), w / len(own) - 0.004
    for i, a in enumerate(own):
        if a is None:
            continue
        k, phi = 1 if i == 0 else -1, math.radians(min(max(float(a), 0.0), 177.0))
        hinge = u - k * w / 2
        tip = hinge + k * lw * math.cos(phi), d + lw * math.sin(phi)
        if phi > math.pi / 2:  # rabattu : face intérieure visible
            L, out = G.at(tip[0], z, tip[1], phi - math.pi) if k > 0 else G.at(hinge, z, d, math.pi - phi), -1
        else:
            L, out = G.at(hinge, z, d, phi) if k > 0 else G.at(tip[0], z, tip[1], -phi), 1
        leaf(L, lw, h, kind, s.get("color") or "#6d7f76", bool(old), out)


def canopy(m, d, geo, z, lod=0, deep=0.30, th=0.05):
    """Petit auvent couvert comme la lucarne, entre deux niveaux de fenêtres."""
    from shapely.geometry import Polygon

    from .roof import Plane, lift

    at, W, k = geo["at"], geo["W"], 0.4
    up = np.asarray(d["up"])
    p = Plane(np.array([*(up * k), z + k * deep - float(up @ at(0, 0)) * k]), d["mat"], d["tint"])
    q = np.array([at(-W, -deep), at(W, -deep), at(W, 0), at(-W, 0)])
    lift(m, Polygon(q), p, d["mat"], d["tint"], lm=False)
    if lod == 0:
        lift(m, Polygon(q), p, "bois_peint", "#6b5342", lm=False, dz=-th, flip=True)
    P, dz = np.c_[q, p.z(*q.T)], np.array([0, 0, th])
    for a, b in ((0, 1), (1, 2), (3, 0)):
        m.quad(P[a] - dz, P[b] - dz, P[b], P[a], d["mat"], tuple(np.array(d["tint"]) * 0.85) if not isinstance(d["tint"], str) else d["tint"])


def finial(m, d, geo, lod=0):
    """Épi au bout du faîte d'une lucarne : douille, boule et pointe. d["epi"] : {h, color, chapeau}

    chapeau : diamètre d'une coupelle large à mi-hauteur, à la place de la boule."""
    e = d["epi"] if isinstance(d["epi"], dict) else {}
    h, c = float(e.get("h", 0.6)), e.get("color") or ZINC_DARK
    v = min(geo["W"] - geo["fo"], 9) if d["kind"] == "croupe" else 0.06 - geo["fo"]
    p, r = np.r_[geo["at"](0, v), d["ridge"] - 0.03], min(max(0.09 * h, 0.03), 0.09)
    if lod:
        cyl(m, p, 0.6 * r, 0.004, h, "zinc", c, n=4)
        return
    if e.get("chapeau"):
        R = float(e["chapeau"]) / 2
        r = min(r, 0.35 * R)
        for z, a, b, t in ((0, r, 0.75 * r, 0.42), (0.42, 0.75 * r, R, 0.07), (0.49, R, 0.85 * R, 0.05), (0.54, 0.85 * R, 0.3 * r, 0.05), (0.59, 0.3 * r, 0.004, 0.41)):
            cyl(m, p + (0, 0, z * h), a, b, t * h, "zinc", c)
        return
    cyl(m, p, r, 0.45 * r, 0.30 * h, "zinc", c)
    cyl(m, p + (0, 0, 0.30 * h), 0.45 * r, r, 0.07 * h, "zinc", c)
    cyl(m, p + (0, 0, 0.37 * h), r, 0.4 * r, 0.09 * h, "zinc", c)
    cyl(m, p + (0, 0, 0.46 * h), 0.4 * r, 0.004, 0.54 * h, "zinc", c)


def trim(m, f, d, w, zb, pw, color, arc):
    """Menuiserie de façade : montants, linteau, et pour un cintre l'entablement et l'archivolte moulurés."""
    ze, zr, hw = d["eave"], d["ridge"], w / 2
    top = ze - (0.14 if arc else 0.03)
    if top - zb < 0.4:
        return
    for u in (0.0, w - pw):
        f.box(m, u, zb, pw, top - zb, 0, 0.035 if arc else 0.018, "bois_peint", color, "zZ")
        if arc:
            f.box(m, u - 0.02, top - 0.09, pw + 0.04, 0.05, 0, 0.055, "bois_peint", color)
    if not arc:
        f.box(m, pw, top - 0.07, w - 2 * pw, 0.07, 0, 0.018, "bois_peint", color, "xXZ")
        return
    f.box(m, -0.02, top, w + 0.04, 0.08, 0, 0.05, "bois_peint", color, "z")
    f.box(m, -0.07, top + 0.08, w + 0.14, 0.045, 0, 0.11, "bois_peint", color)
    z = lambda u, k: zr - (zr - ze) * (u / hw) ** 2 - k
    us = np.linspace(-hw - 0.05, hw + 0.05, 9)
    for a, b in zip(us, us[1:]):  # archivolte sous le débord de zinc
        m.quad(f(hw + a, z(a, 0.10), 0.09), f(hw + b, z(b, 0.10), 0.09), f(hw + b, z(b, 0.035), 0.09), f(hw + a, z(a, 0.035), 0.09), "bois_peint", color)
        m.quad(f(hw + a, z(a, 0.10), 0.0), f(hw + b, z(b, 0.10), 0.0), f(hw + b, z(b, 0.10), 0.09), f(hw + a, z(a, 0.10), 0.09), "bois_peint", color)


def rim(m, geo, th, mat, tint):
    """Chant de la petite couverture : bords avant et latéraux."""
    at, W, fo = geo["at"], geo["W"], geo["fo"]
    for q, p in geo["faces"]:
        for a, b in zip(q, np.roll(q, -1, 0)):
            loc = np.array([((x - at(0, 0)) @ (at(1, 0) - at(0, 0)), (x - at(0, 0)) @ (at(0, 1) - at(0, 0))) for x in (a, b)])
            front = np.all(np.abs(loc[:, 1] + fo) < 1e-6)
            side = np.all(np.abs(np.abs(loc[:, 0]) - W) < 1e-6)
            if front or side:
                A, B = np.r_[a, p.z(*a)], np.r_[b, p.z(*b)]
                dz = np.array([0, 0, th])
                m.quad(A - dz, B - dz, B, A, mat, tint)


def cyl(m, c, r0, r1, h, mat, tint, n=8, cap=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    A = np.stack([c[0] + r0 * np.cos(a), c[1] + r0 * np.sin(a), np.full(n, c[2])], 1)
    B = np.stack([c[0] + r1 * np.cos(a), c[1] + r1 * np.sin(a), np.full(n, c[2] + h)], 1)
    k = (np.arange(n) + 1) % n
    P = np.stack([np.stack([A, A[k], B[k]], 1), np.stack([A, B[k], B], 1)], 1).reshape(-1, 3, 3)
    s = np.arange(n) * 2 * math.pi * r0 / n
    e = 2 * math.pi * r0 / n
    U = np.stack([np.stack([np.c_[s, 0 * s], np.c_[s + e, 0 * s], np.c_[s + e, 0 * s + h]], 1),
                  np.stack([np.c_[s, 0 * s], np.c_[s + e, 0 * s + h], np.c_[s, 0 * s + h]], 1)], 1).reshape(-1, 3, 2)
    na, nb = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([np.cos(a[k]), np.sin(a[k]), 0 * a], 1)
    N = np.stack([np.stack([na, nb, nb], 1), np.stack([na, nb, na], 1)], 1).reshape(-1, 3, 3)
    m.tris(P, U, mat, tint, n=N)
    if cap:
        m.poly(B, cap[0], cap[1], lm=False)


def build_chimney(m, c, height, lod=0):
    """Souche : corps, couronnement, dalle, mitrons. c : x y w l d top kind mat tint pots."""
    o, d = np.array([c["x"], c["y"]]), np.asarray(c["d"], "f8")
    e = np.array([d[1], -d[0]])  # largeur ; (e, d) direct
    w, l, top = c["w"], c["l"], c["top"]
    pts = np.array([o + e * a * w / 2 + d * b * l / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0))])
    h = height(pts[:, 0], pts[:, 1])
    if not np.isfinite(h).any():
        return
    z0 = float(np.nanmin(h)) - 0.08
    if top - z0 < 0.3:
        top = z0 + 0.9
    mat, tint = c.get("mat", "brique"), c.get("tint", "#9a6350")
    E, D = np.r_[e, 0], np.r_[d, 0]

    def block(g, za, zb, ma, ti, skip="z"):
        p = np.r_[o - e * (w / 2 + g) - d * (l / 2 + g), za]
        m.box(p, E * (w + 2 * g), D * (l + 2 * g), (0, 0, zb - za), ma, ti, skip)
    if c.get("kind") == "edicule":
        block(0, z0, top - 0.06, c.get("mat", "beton"), c.get("tint", "#a9a59c"), "zZ")
        block(0.06, top - 0.06, top, "zinc", ZINC, "" if lod == 0 else "z")
        return
    kind = c.get("coiffe")
    if lod >= 1:
        block(0, z0, top, mat, tint)
        if kind and lod == 1:
            block(-0.2 * w, top, top + (0.6 if kind == "lanternon" else 0.45), mat, tint)
        return
    cap, g = min(0.07, 0.04 + 0.05 * w), min(0.075, max(0.12 * w, 0.03))  # dalle plus fine sur un conduit étroit
    block(0, z0, top - cap - 0.1, mat, tint, "zZ")
    block(0.45 * g, top - cap - 0.1, top - cap, mat, tint, "Z")
    block(g, top - cap, top, "beton", "#8d8880", "")
    zf = float(np.nanmax(h)) + 0.1  # solin de zinc
    if zf < top - 0.35:
        q = [o + e * a * (w / 2 + 0.018) + d * b * (l / 2 + 0.018) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for a, b in zip(q, q[1:] + q[:1]):
            ha, hb = (float(np.nan_to_num(height(*p), nan=z0)) for p in (a, b))
            up = 0.09 if c.get("old") else 0.16
            m.quad(np.r_[a, ha - 0.05], np.r_[b, hb - 0.05], np.r_[b, hb + up], np.r_[a, ha + up], *(("enduit_ancien", "#a59b8a") if c.get("old") else ("zinc", ZINC)))
    n = c.get("pots", 0 if c.get("material") else None)
    if kind == "mitre":
        cowls(m, o, e, d, w, l, top, n or (2 if l >= 0.8 else 1), c.get("mitre_color") or (0.47, 0.35, 0.28))
        return
    if kind == "lanternon":
        lantern(m, block, o, E, D, w, l, top, float(c.get("jour", 0.28)), mat, tint, c.get("mitre_color") or (0.47, 0.34, 0.27))
        return
    if c.get("jour") or c.get("cap") == "dalle" and not c.get("auto") and "pots" not in c:  # dalle posée sur des piliers, à la hauteur écrite
        high, p, k = float(c.get("jour", 0.13)), min(0.1, 0.25 * w), max(int(c.get("jours", 1)), 1)
        for a in (-1, 1):
            for b in np.linspace(-1, 1, k + 1):
                q = o + e * a * (w / 2 - p / 2 - 0.01) + d * b * (l / 2 - p / 2 - 0.01)
                m.box(np.r_[q - e * p / 2 - d * p / 2, top], E * p, D * p, (0, 0, high), mat, tint, "zZ")
        block(0.8 * g, top + high, top + high + 0.06, "beton", "#8d8880", "")
        return
    if c.get("cap") == "tuiles" and not n:  # deux grandes tuiles appuyées l'une contre l'autre
        h, th = min(0.62 * w, 0.42), 0.032
        for s in (-1, 1):
            foot, rise = np.r_[o + e * s * (w / 2 - 0.02), top], np.r_[-e * s * (w / 2 - 0.02), h]
            nn = np.cross(D, rise) * s
            nn = nn / np.linalg.norm(nn) * th
            a, L = foot - D * (l / 2 - 0.05), D * (l - 0.1)
            m.box(a, *((L, rise) if np.cross(L, rise) @ nn > 0 else (rise, L)), nn, "enduit_lisse", tuple(np.array([0.52, 0.36, 0.29]) * (0.95 + 0.05 * s)))
        return
    if c.get("cap") == "aucun":
        return
    if n == 0 and w > 0.35:
        for a in (-1, 1):
            for b in (-1, 1):
                p = o + e * a * (w / 2 - 0.05) + d * b * (l / 2 - 0.05)
                m.box(np.r_[p - e * 0.04 - d * 0.04, top], E * 0.08, D * 0.08, (0, 0, 0.13), "brique", tint, "zZ")
        block(0.05, top + 0.13, top + 0.19, "beton", "#8d8880", "")
    n = max(1, int((l - 0.1) / 0.42)) if n is None else n
    r = min(0.12, w / 2 - 0.06)
    seed = int(abs(o[0] * 131 + o[1] * 71))
    for i in range(n):
        p = o + d * ((i + 0.5) / n - 0.5) * (l - 0.12)
        k = (seed + i * 7) % 5
        if k == 4 and n > 1:
            continue
        ph = 0.28 + 0.07 * k
        cyl(m, (*p, top - 0.01), r, r * 0.82, ph, "enduit_lisse", TERRACOTTA, cap=("bitume", "#17130f"))
        if k == 1:  # chapeau de tôle
            cyl(m, (*p, top + ph + 0.09), r * 1.35, 0.01, 0.12, "zinc", ZINC)
            cyl(m, (*p, top + ph - 0.01), r * 0.45, r * 0.45, 0.11, "zinc", ZINC, n=5)


def cowls(m, o, e, d, w, l, top, n, tint, th=0.06):
    """Mitres anciennes : deux dalles de terre cuite courbes appuyées en ogive, ouvertes de part en part, n côte à côte sur la longueur."""
    step = l / n
    h, hw = min(max(1.3 * step, 0.42), 0.78), step / 2 - 0.008
    out = np.array([(1.0, 0.0), (0.97, 0.3), (0.80, 0.58), (0.48, 0.82), (0.0, 1.0)]) * (hw, h)
    inn = np.array([(1.0, 0.0), (0.97, 0.29), (0.80, 0.54), (0.48, 0.74), (0.0, 0.86)]) * (hw - th, h)
    W = np.r_[e * (w / 2 - 0.02), 0]
    for i in range(n):
        c = np.r_[o + d * ((i + 0.5) * step - l / 2), top - 0.005]
        for s in (1, -1):
            at = lambda q: c + np.r_[d * s * q[0], q[1]]
            for a, b, A, B in zip(out, out[1:], inn, inn[1:]):
                p, q, P, Q = at(a), at(b), at(A), at(B)
                for quad, v, t in (((p - W, p + W, q + W, q - W), np.r_[d * s, 0.3], 1.0), ((P - W, P + W, Q + W, Q - W), np.r_[-d * s, -0.3], 0.55),
                                   ((p + W, P + W, Q + W, q + W), np.r_[e, 0], 0.95), ((p - W, P - W, Q - W, q - W), np.r_[-e, 0], 0.95)):
                    n_ = np.cross(np.subtract(quad[1], quad[0]), np.subtract(quad[2], quad[0]))
                    m.quad(*(quad if n_ @ v > 0 else quad[::-1]), "enduit_lisse", tuple(np.array(_rgb(tint)) * t))


def lantern(m, block, o, E, D, w, l, top, high, mat, tint, cover):
    """Lanternon : mitre maçonnée ouverte sur ses quatre côtés, coiffée d'un petit toit de tuiles."""
    p, e, d = min(0.11, 0.27 * w), E[:2], D[:2]
    n = max(1, int(round(l / 0.7)))
    for a in (-1, 1):
        for b in np.linspace(-1, 1, n + 1):
            q = o + e * a * (w / 2 - p / 2 - 0.02) + d * b * (l / 2 - p / 2 - 0.02)
            m.box(np.r_[q - e * p / 2 - d * p / 2, top], E * p, D * p, (0, 0, high), mat, tint, "zZ")
    z = top + high
    block(0.0, z, z + 0.05, mat, tint, "")
    a, b, z, h = w / 2 + 0.05, l / 2 + 0.05, z + 0.05, 0.34 * w + 0.06
    k = max(b - a, 0.0)
    P = lambda x, y, zz: np.r_[o + e * x + d * y, zz]
    c, r = [P(-a, -b, z), P(a, -b, z), P(a, b, z), P(-a, b, z)], [P(0, -k, z + h), P(0, k, z + h)]
    col = _rgb(cover)
    for q in ((c[1], c[2], r[1], r[0]), (c[3], c[0], r[0], r[1]), (c[0], c[1], r[0]), (c[2], c[3], r[1])):
        m.poly(np.array(q), "tuile_plate", col, lm=False)


def _rgb(c):
    from .roof import hexcolor

    return hexcolor(c) if isinstance(c, str) else tuple(c)


def build_skylight(m, s, plane, lod=0):
    """Châssis de toit posé sur la couverture : cadre de zinc et vitre."""
    t, up = np.asarray(s["t"]), np.asarray(s["up"])
    n = np.array([-plane.abc[0], -plane.abc[1], 1.0]) * plane.nz
    T, V = np.r_[t, 0], np.r_[up, plane.slope] * plane.nz
    c = np.r_[s["o"], plane.z(*s["o"])]
    w, h, e, k = s["w"], s["h"], 0.07, 0.09
    P = lambda a, b, d: c + T * a + V * b + n * d
    a, b = w / 2, h / 2
    ai, bi = a - e, b - e
    out, inn = [(-a, -b), (a, -b), (a, b), (-a, b)], [(-ai, -bi), (ai, -bi), (ai, bi), (-ai, bi)]
    m.poly([P(*q, k) for q in out], "zinc", "#5d6166", lm=False, holes=[[P(*q, k) for q in inn]])
    for q in (out,):
        for x, y in zip(q, q[1:] + q[:1]):
            m.quad(P(*x, -0.02), P(*y, -0.02), P(*y, k), P(*x, k), "zinc", "#5d6166")
    m.quad(*(P(*q, k - 0.025) for q in inn), "verre", GLASS)
    if lod == 0:
        for x, y in zip(inn, inn[1:] + inn[:1]):
            m.quad(P(*y, k - 0.025), P(*x, k - 0.025), P(*x, k), P(*y, k), "zinc", "#5d6166")


def tube(m, path, r, mat, tint, n=7):
    """Tuyau le long d'un chemin 3D quelconque."""
    P = [np.asarray(p, "f8") for p in path]
    P = [p for i, p in enumerate(P) if i == 0 or np.linalg.norm(p - P[i - 1]) > 1e-4]
    if len(P) < 2:
        return
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    dirs = [(q - p) / np.linalg.norm(q - p) for p, q in zip(P, P[1:])]
    tan = [dirs[0]] + [(u + v) / max(np.linalg.norm(u + v), 1e-6) for u, v in zip(dirs, dirs[1:])] + [dirs[-1]]
    ref = np.array([1.0, 0.1, 0.0]) if abs(dirs[0][0]) < 0.9 else np.array([0.0, 1.0, 0.1])
    rows, nor = [], []
    for p, t in zip(P, tan):
        x = ref - (ref @ t) * t
        x /= np.linalg.norm(x)
        y = np.cross(t, x)
        N = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
        nor.append(N)
        rows.append(p + N * r)
        ref = x
    k = (np.arange(n) + 1) % n
    s = 0.0
    for i in range(len(P) - 1):
        A, B, NA, NB = rows[i], rows[i + 1], nor[i], nor[i + 1]
        L = float(np.linalg.norm(P[i + 1] - P[i]))
        T = np.stack([np.stack([A, A[k], B[k]], 1), np.stack([A, B[k], B], 1)], 1).reshape(-1, 3, 3)
        N = np.stack([np.stack([NA, NA[k], NB[k]], 1), np.stack([NA, NB[k], NB], 1)], 1).reshape(-1, 3, 3)
        w = 2 * math.pi * r / n
        j = np.arange(n) * w
        z = 0 * j
        U = np.stack([np.stack([np.c_[j, z + s], np.c_[j + w, z + s], np.c_[j + w, z + s + L]], 1),
                      np.stack([np.c_[j, z + s], np.c_[j + w, z + s + L], np.c_[j, z + s + L]], 1)], 1).reshape(-1, 3, 2)
        m.tris(T, U, mat, tint, n=N)
        s += L


def build_belfry(m, r, f, x, lod=0):
    """Clocheton de bois sur le faîte : socle, poteaux, flèche de tuiles, girouette."""
    S = [(float(np.nan_to_num(r.height(*(f.a + f.t * x["u"] - f.n * s)), nan=-99)), s) for s in np.arange(0, 14, 0.1)]
    zr, s = max(S)
    if zr < 0:
        return
    o = f.a + f.t * x["u"] - f.n * s
    w, H = x["w"], x["h"]
    pl = r.planes[0]
    col = x.get("color", WOOD)
    A, U, V = o - f.t * w / 2 - f.n * w / 2, f.t * w, f.n * w
    z = lambda q, h: np.array([q[0], q[1], h])
    v = lambda q: np.array([q[0], q[1], 0.0])
    z0, z1, z2 = zr - 0.45, zr + 0.18 * H, zr + 0.48 * H
    m.box(z(A, z0), v(U), v(V), (0, 0, z1 - z0), "bois_peint", col, "z")
    if lod == 0:
        e = 0.09 / w
        for a in (0, 1 - e):
            for b in (0, 1 - e):
                m.box(z(A + U * a + V * b, z1), v(U * e), v(V * e), (0, 0, z2 - z1), "bois_peint", col, "zZ")
    else:
        m.box(z(A, z1), v(U), v(V), (0, 0, z2 - z1), "bois_peint", col, "zZ")
    C = [z(o + f.t * a * w * 0.66 + f.n * b * w * 0.66, z2 - 0.05) for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    if np.cross(C[1] - C[0], C[2] - C[0])[2] < 0:
        C = C[::-1]
    T = z(o, zr + 0.92 * H)
    for i in range(4):
        m.tris([[C[i], C[(i + 1) % 4], T]], [[(0, 0), (1.3 * w, 0), (0.65 * w, T[2] - z2)]], pl.mat if pl.mat.startswith("tuile") else "tuile_plate", pl.tint)
    m.quad(*C[::-1], "bois_peint", col)
    if lod == 0:
        m.box(T - np.array([0.012, 0.012, 0.05]), (0.024, 0, 0), (0, 0.024, 0), (0, 0, 0.08 * H + 0.05), "metal", "#4a4c4e")
        m.box(z(o - f.t * 0.02, zr + 0.96 * H), v(f.t * 0.24), v(f.n * 0.008), (0, 0, 0.1), "metal", "#4a4c4e")
