"""Toits et masses des bâtiments de la maquette 2022.

    build(m, shell, state, lod=0)      shell : pipeline/shell.load(id)

Deux étapes :
1. `fit(shell)` relève le toit : plans segmentés dans le LiDAR 2025 à l'intérieur de l'emprise
   de la maquette, partition nette par droites d'intersection, puis lucarnes, souches et châssis
   (dormers.py). Sans LiDAR exploitable, on garde les plans de la maquette. Résultat en cache.
2. `finish(m, roof, state, lod)` habille ce relevé : couverture épaisse, débords, gouttières,
   faîtières, noues, murs restants. param.py s'en sert aussi pour les bâtiments disparus.
"""
from __future__ import annotations

import colorsys
import hashlib
import copy
import math
import pickle
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from .ancien import advance, arc

RES = 0.1  # pas des grilles d'analyse, mètres
VERSION = 15  # à augmenter quand le relevé change : invalide le cache


@dataclass
class Plane:
    """z = a x + b y + c"""
    abc: np.ndarray
    mat: str = "tuile_plate"
    tint: tuple = (0.6, 0.4, 0.32)
    fixed: bool = False  # matière et couleur données pan par pan : la fiche ne les remplace pas
    smooth: bool = False  # facette d'une surface courbe : ni faîtière ni noue avec ses pareilles

    def z(self, x, y):
        return self.abc[0] * np.asarray(x) + self.abc[1] * np.asarray(y) + self.abc[2]

    @property
    def slope(self):
        return float(math.hypot(self.abc[0], self.abc[1]))

    @property
    def nz(self):
        return 1 / math.sqrt(1 + self.slope**2)

    @property
    def down(self):
        """Direction horizontale de la plus grande pente, vers le bas."""
        s = self.slope
        return -self.abc[:2] / s if s > 1e-6 else np.array([0.0, -1.0])


@dataclass
class Roof:
    planes: list
    cells: list  # [(Polygon, indice de plan)] : partition de l'emprise, sans recouvrement
    ground: float
    dormers: list = field(default_factory=list)
    chimneys: list = field(default_factory=list)
    skylights: list = field(default_factory=list)
    walls: list = field(default_factory=list)  # couleurs d'enduit [(a, b, rgb)]
    source: str = "maquette"
    info: dict = field(default_factory=dict)

    def height(self, x, y):
        """Altitude du toit (sans lucarnes) ; NaN hors emprise."""
        x, y = np.broadcast_arrays(np.asarray(x, "f8"), np.asarray(y, "f8"))
        out = np.full(x.shape, np.nan)
        for g, k in self.cells:
            i = shapely.contains_xy(g, x, y)
            if i.any():
                out[i] = np.fmax(out[i], self.planes[k].z(x[i], y[i]))
        if np.isnan(out).any():  # points posés sur une arête
            for g, k in self.cells:
                i = np.isnan(out) & shapely.intersects_xy(g, x, y)
                if i.any():
                    out[i] = self.planes[k].z(x[i], y[i])
        return out


# ---------------------------------------------------------------- lecture de la maquette


def polys(g):
    """Polygones d'une géométrie quelconque."""
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for p in getattr(g, "geoms", []) for q in polys(p)]


def face_normal(P):
    n = np.zeros(3)
    for k in range(1, len(P) - 1):
        n += np.cross(P[k] - P[0], P[k + 1] - P[0])
    a = np.linalg.norm(n)
    return (n / a if a > 1e-12 else n), a / 2


def lstsq_plane(x, y, z, w=None):
    x0, y0 = x.mean(), y.mean()
    A = np.c_[x - x0, y - y0, np.ones(len(x))]
    if w is not None:
        A, z = A * w[:, None], z * w
    s = np.linalg.lstsq(A, z, rcond=None)[0]
    return np.array([s[0], s[1], s[2] - s[0] * x0 - s[1] * y0])


def shell_roof(shell):
    """Relevé direct de la maquette : faces coplanaires fusionnées."""
    v, tops = shell["v"], []
    for i, f in enumerate(shell["faces"]):
        P = v[f]
        n, a = face_normal(P)
        if n[2] < 0.02 or a * n[2] < 1e-3:
            continue
        g = Polygon(P[:, :2])
        g = g if g.is_valid else g.buffer(0)
        if g.area > 1e-3:
            tops.append((g, np.array([-n[0] / n[2], -n[1] / n[2], P[0] @ n / n[2]]), a, i))
    planes, groups = [], []
    for g, abc, a, i in sorted(tops, key=lambda t: -t[2]):
        c = np.asarray(g.exterior.coords)
        for k, p in enumerate(planes):
            if np.abs(p.z(c[:, 0], c[:, 1]) - (abc[0] * c[:, 0] + abc[1] * c[:, 1] + abc[2])).max() < 0.05 + 0.02 * p.slope:
                groups[k].append((g, i))
                break
        else:
            planes.append(Plane(abc))
            groups.append([(g, i)])
    cells = []
    for k, gs in enumerate(groups):
        u = unary_union([g.buffer(0.01, join_style="mitre") for g, _ in gs]).buffer(-0.01, join_style="mitre")
        cells += [(q, k) for q in polys(u) if q.area > 0.05]
    r = Roof(planes, partition(cells), float(v[:, 2].min()))
    r.info["faces"] = [[i for _, i in gs] for gs in groups]
    return r


def snap(g, r=1e-3):
    try:
        return shapely.set_precision(g, r)
    except shapely.errors.GEOSException:
        return g.buffer(0).simplify(r)


def merge(gs, r=1e-3):
    """Union sur une grille d'un millimètre ; se replie sur une union ordinaire si la topologie coince."""
    gs = list(gs)
    try:
        return shapely.union_all(gs, grid_size=r)
    except shapely.errors.GEOSException:
        return shapely.union_all([g if g.geom_type.endswith("LineString") else g.buffer(0) for g in gs])


def partition(cells):
    """Rend les cellules disjointes et nouées entre elles (mêmes sommets de part et d'autre)."""
    cells = [(q, k) for g, k in cells for q in polys(snap(g)) if q.area > 0.02]
    if not cells:
        return []
    lines = shapely.node(merge(g.boundary for g, _ in cells))
    out = {}
    for c in polygonize(shapely.get_parts(lines)):
        if c.area < 1e-4:
            continue
        p = c.representative_point()
        best = [(g.area, k) for g, k in cells if g.distance(p) < 1e-3]
        if best:
            out.setdefault(min(best)[1], []).append(c)
    res = []
    for k, cs in sorted(out.items()):
        res += [(q, k) for q in polys(merge(cs)) if q.area > 0.02]
    return res


# ---------------------------------------------------------------- relevé LiDAR


class Grid:
    """Surface haute du LiDAR au pas RES : un point (x, y, z) par case, classe et couleur."""

    def __init__(self, poly, pts, margin=1.2):
        x0, y0, x1, y1 = poly.bounds
        self.x0, self.y0 = x0 - margin, y0 - margin
        self.nx, self.ny = int((x1 - x0 + 2 * margin) / RES) + 1, int((y1 - y0 + 2 * margin) / RES) + 1
        gx, gy = np.meshgrid(self.x0 + (np.arange(self.nx) + 0.5) * RES, self.y0 + (np.arange(self.ny) + 0.5) * RES)
        self.gx, self.gy = gx, gy
        self.inside = shapely.contains_xy(poly, gx, gy)
        self.near = shapely.contains_xy(poly.buffer(0.45), gx, gy)
        cls, z = pts["cls"], pts["z"]
        i, j = ((pts["y"] - self.y0) / RES).astype(int), ((pts["x"] - self.x0) / RES).astype(int)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)
        self.x, self.y, self.z = gx.copy(), gy.copy(), np.full(gx.shape, np.nan)
        self.any = np.full(gx.shape, np.nan)  # point le plus haut hors végétation
        self.veg = np.zeros(gx.shape, bool)
        self.rgb = np.zeros((*gx.shape, 3), "u1")
        self.ground = np.full(gx.shape, np.nan)
        for sel, what in ((cls == 2, "g"), (cls == 6, "r"), (np.isin(cls, (1, 6)), "a"), (np.isin(cls, (3, 4, 5)), "v")):
            k = np.flatnonzero(ok & sel)
            k = k[np.argsort(z[k], kind="stable")]
            if what == "g":
                self.ground[i[k], j[k]] = z[k]
            elif what == "r":
                self.x[i[k], j[k]], self.y[i[k], j[k]], self.z[i[k], j[k]] = pts["x"][k], pts["y"][k], z[k]
                self.rgb[i[k], j[k]] = pts["rgb"][k]
            elif what == "a":
                self.any[i[k], j[k]] = z[k]
            else:
                self.veg[i[k], j[k]] = True
        self.mask = np.isfinite(self.z) & self.near


def local_planes(g, m, k=5):
    """Plan local robuste par case : pente a, b, constante c, écart type ; fenêtre la plus plane du voisinage."""
    import cv2

    cx, cy = g.gx.mean(), g.gy.mean()
    x, y, z = np.where(m, g.x - cx, 0), np.where(m, g.y - cy, 0), np.where(m, np.nan_to_num(g.z), 0)
    f = lambda a: cv2.boxFilter(a.astype("f8"), -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    n = f(m)
    sx, sy, sz, xx, yy, xy, xz, yz, zz = map(f, (x, y, z, x * x, y * y, x * y, x * z, y * z, z * z))
    n1 = np.maximum(n, 1)
    mx, my, mz = sx / n1, sy / n1, sz / n1
    cxx, cyy, cxy = xx / n1 - mx**2, yy / n1 - my**2, xy / n1 - mx * my
    cxz, cyz, czz = xz / n1 - mx * mz, yz / n1 - my * mz, zz / n1 - mz**2
    det = cxx * cyy - cxy**2
    ok = (n >= 0.4 * k * k) & (det > 1e-7)
    det = np.where(ok, det, 1)
    a, b = (cxz * cyy - cyz * cxy) / det, (cyz * cxx - cxz * cxy) / det
    r = np.sqrt(np.maximum(czz - a * cxz - b * cyz, 0) / (1 + a * a + b * b))
    r = np.where(ok, r, 9.0)
    c = mz - a * mx - b * my - a * cx - b * cy
    best = [r, a, b, c]
    h = k // 2
    for di in (-h, 0, h):
        for dj in (-h, 0, h):
            if di or dj:
                s = [np.roll(q, (di, dj), (0, 1)) for q in (r, a, b, c)]
                w = s[0] < best[0] * 0.8
                best = [np.where(w, p, q) for p, q in zip(s, best)]
    return best


def segment(g, min_area=1.2, tol=0.09, seed=0):
    """Plans du toit par consensus répété. -> plans (P,3), étiquettes (-1 : rien)."""
    import cv2

    rng = np.random.default_rng(seed)
    m = g.mask
    r, a, b, c = local_planes(g, m)
    lab = np.full(m.shape, -1, int)
    free = m.copy()
    smooth = m & (r < 0.045)
    nz = 1 / np.sqrt(1 + a * a + b * b)
    out = []
    cell = RES * RES
    fails = 0
    while fails < 6 and len(out) < 80:
        s = np.flatnonzero((smooth & free).ravel())
        if len(s) * cell < min_area * 0.6:
            break
        h = rng.choice(s, min(70, len(s)), replace=False)
        fi = np.flatnonzero(free.ravel())
        if len(fi) > 20000:
            fi = fi[rng.choice(len(fi), 20000, replace=False)]
        X, Y, Z, A, B, N = (q.ravel()[fi] for q in (g.x, g.y, g.z, a, b, nz))
        Hs = np.stack([a.ravel()[h], b.ravel()[h], c.ravel()[h]], 1)
        hn = 1 / np.sqrt(1 + (Hs[:, :2] ** 2).sum(1))
        d = np.abs(Hs[:, :1] * X + Hs[:, 1:2] * Y + Hs[:, 2:] - Z) * hn[:, None]
        cs = (Hs[:, :1] * A + Hs[:, 1:2] * B + 1) * N * hn[:, None]
        score = ((d < tol) & (cs > 0.965)).sum(1)
        best = None
        for q in np.argsort(-score, kind="stable")[:4]:
            abc = Hs[q]
            for it in range(3):
                dd = np.abs(abc[0] * g.x + abc[1] * g.y + abc[2] - g.z) / math.sqrt(1 + abc[0] ** 2 + abc[1] ** 2)
                cc = (abc[0] * a + abc[1] * b + 1) * nz / math.sqrt(1 + abc[0] ** 2 + abc[1] ** 2)
                inl = free & (dd < tol) & ((cc > 0.965) | (r > 0.06))
                op = cv2.morphologyEx(cv2.morphologyEx(inl.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3))), cv2.MORPH_OPEN, np.ones((3, 3)))
                nc, L, st, _ = cv2.connectedComponentsWithStats(op, connectivity=4)
                if nc < 2:
                    break
                keep = np.flatnonzero(st[:, 4] * cell > 0.6)
                keep = keep[keep > 0]
                big = 1 + int(np.argmax(st[1:, 4]))
                sel = inl & (L == big) if it < 2 else inl & np.isin(L, keep)
                if sel.sum() < 20:
                    break
                abc = lstsq_plane(g.x[sel], g.y[sel], g.z[sel])
            else:
                area = st[big, 4] * cell
                if best is None or area > best[0]:
                    best = (area, abc, sel)
        if best is None or best[0] < min_area:
            fails += 1
            smooth.ravel()[h] &= rng.random(len(h)) < 0.5
            continue
        fails = 0
        area, abc, sel = best
        lab[sel] = len(out)
        free &= ~sel
        out.append(abc)
    return np.array(out).reshape(-1, 3), lab


def components(mask, conn=8):
    import cv2

    n, L, st, _ = cv2.connectedComponentsWithStats(mask.astype("u1"), connectivity=conn)
    return L, st[:, 4]


def raised(g, planes, lab, tol=0.12):
    """Sépare toitures principales et volumes posés dessus (lucarnes). -> liste (masque, plan porteur, plan propre)."""
    import cv2

    ins = g.inside
    size = np.bincount(lab[(lab >= 0) & ins], minlength=len(planes)) * RES**2
    out = []
    P = [Plane(a) for a in planes]
    for k in np.argsort(size, kind="stable"):
        L, area = components((lab == k) & g.near)
        for q in range(1, len(area)):
            if area[q] * RES**2 < 0.3:
                continue
            c = L == q
            i0, i1 = np.flatnonzero(c.any(1))[[0, -1]]
            j0, j1 = np.flatnonzero(c.any(0))[[0, -1]]
            s = np.s_[max(i0 - 8, 0):i1 + 9, max(j0 - 8, 0):j1 + 9]
            c = c[s]
            ring = (cv2.dilate(c.astype("u1"), np.ones((11, 11))) > 0) & ~c & g.mask[s] & (lab[s] != k) & ins[s]
            if ring.sum() < 8:
                continue
            best = None
            for h in np.unique(lab[s][ring]):
                if h < 0 or h == k or size[h] < 1.5 * area[q] * RES**2 or planes_angle(P[k], P[h]) < 4:
                    continue
                dz = (g.z[s] - P[h].z(g.x[s], g.y[s]))
                if np.median(dz[c]) * P[h].nz < 0.12:
                    continue
                f = (np.abs(dz[ring]) * P[h].nz < tol).mean()
                if best is None or f > best[0]:
                    best = (f, h)
            # Sur un toit peu pentu, un grand volume est un étage de plus, pas une lucarne.
            if best and best[0] > 0.33 and area[q] * RES**2 < (45 if P[best[1]].slope > 0.5 else 7):
                full = np.zeros(lab.shape, bool)
                full[s] = c
                out.append((full, int(best[1]), int(k)))
    return out


def planes_angle(p, q):
    n = [np.array([-p.abc[0], -p.abc[1], 1]) * p.nz, np.array([-q.abc[0], -q.abc[1], 1]) * q.nz]
    return math.degrees(math.acos(min(1.0, float(n[0] @ n[1]))))


def nearest_fill(lab, bad):
    from scipy.ndimage import distance_transform_edt

    if (~bad).sum() == 0:
        return lab
    ij = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return lab[tuple(ij)]


def majority(lab, ins, k=5, it=2):
    import cv2

    for _ in range(it):
        ids = np.unique(lab[ins])
        sc = np.stack([cv2.boxFilter(((lab == i) & ins).astype("f4"), -1, (k, k), normalize=False) for i in ids])
        lab = np.where(ins, ids[sc.argmax(0)], lab)
    return lab


def fit_line(p, w=None):
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    return c, vt[0]


def main_directions(poly):
    """Directions des grands côtés de l'emprise, modulo 180 degrés."""
    out = []
    for q in polys(poly.simplify(0.3)):
        c = np.asarray(q.exterior.coords)
        d = np.diff(c, axis=0)
        ln = np.hypot(*d.T)
        out += [(l, math.atan2(v[1], v[0]) % math.pi) for l, v in zip(ln, d) if l > 2.5]
    return [a for _, a in sorted(out, reverse=True)[:8]]


def snap_dir(t, dirs, tol=9.0):
    a = math.atan2(t[1], t[0]) % math.pi
    best = min(((abs((a - d + math.pi / 2) % math.pi - math.pi / 2), d) for d in dirs), default=(9, a))
    a = best[1] if math.degrees(best[0]) < tol else a
    return np.array([math.cos(a), math.sin(a)])


def split_lines(g, U, planes, lab):
    """Droites de séparation entre plans voisins : arêtes (intersections) et ressauts. -> [(p, t, s0, s1, genre)]"""
    import cv2

    ins = g.inside
    P = {i: Plane(planes[i]) for i in np.unique(lab[ins])}
    dirs = main_directions(U)
    dirs = dirs + [(d + math.pi / 2) % math.pi for d in dirs]
    pairs = {}
    for di, dj in ((0, 1), (1, 0)):
        A, B = lab[:lab.shape[0] - di, :lab.shape[1] - dj], lab[di:, dj:]
        IA, IB = ins[:lab.shape[0] - di, :lab.shape[1] - dj], ins[di:, dj:]
        i, j = np.nonzero((A != B) & IA & IB)
        for a, b, ii, jj in zip(A[i, j], B[i, j], i, j):
            pairs.setdefault((min(a, b), max(a, b)), []).append((ii + di / 2, jj + dj / 2))
    lines = []
    for (a, b), ij in sorted(pairs.items()):
        ij = np.array(ij)
        im = np.zeros(lab.shape, "u1")
        im[ij[:, 0].astype(int), ij[:, 1].astype(int)] = 1
        L, _ = components(cv2.dilate(im, np.ones((5, 5))))
        cc = L[ij[:, 0].astype(int), ij[:, 1].astype(int)]
        pts = np.stack([g.x0 + (ij[:, 1] + 0.5) * RES, g.y0 + (ij[:, 0] + 0.5) * RES], 1)
        pa, pb = P[a], P[b]
        for q in np.unique(cc):
            p = pts[cc == q]
            if len(p) < 5:
                continue
            d = pa.abc - pb.abc
            nd = math.hypot(d[0], d[1])
            e = (p @ d[:2] + d[2]) / max(nd, 1e-9)
            if nd > 0.09 and np.median(np.abs(e)) < 0.35 and np.percentile(np.abs(e), 85) < 0.8:
                t = np.array([-d[1], d[0]]) / nd
                c = p.mean(0)
                c = c - d[:2] / nd * ((c @ d[:2] + d[2]) / nd)
                s = (p - c) @ t
                lines.append((c, t, *np.percentile(s, [1, 99]), "arete"))
                continue
            # Pans d'une même courbe : une seule droite suffit, même si la limite ondule.
            dz = np.abs(pa.z(p[:, 0], p[:, 1]) - pb.z(p[:, 0], p[:, 1]))
            c, t = fit_line(p)
            off = np.abs((p - c) @ np.array([-t[1], t[0]]))
            if np.median(dz) < 0.25 and planes_angle(pa, pb) < 14 and np.percentile(off, 80) < 0.7 and np.ptp((p - c) @ t) > 3 * np.percentile(off, 80):
                t = snap_dir(t, dirs, 6)
                s = (p - c) @ t
                lines.append((c, t, *np.percentile(s, [1, 99]), "arete"))
                continue
            # Ressaut : contour de la zone, simplifié puis redressé.
            for s0 in chain(p):
                c, t = fit_line(s0)
                loc = [math.atan2(v[1], v[0]) % math.pi for v in (pa.abc[:2], pb.abc[:2]) if np.hypot(*v) > 0.15]
                t = snap_dir(t, dirs + loc + [(x + math.pi / 2) % math.pi for x in loc])
                nrm = np.array([-t[1], t[0]])
                c = c + nrm * np.median((s0 - c) @ nrm)
                s = (s0 - c) @ t
                lines.append((c, t, s.min(), s.max(), "ressaut"))
    return lines


def chain(p, tol=0.22, min_pts=5):
    """Découpe un nuage de points de contour en tronçons rectilignes (consensus successifs)."""
    rng = np.random.default_rng(len(p))
    out, left = [], p
    while len(left) >= min_pts and len(out) < 12:
        best = None
        for _ in range(60):
            i, j = rng.choice(len(left), 2, replace=False)
            v = left[j] - left[i]
            L = np.hypot(*v)
            if L < 0.25:
                continue
            v = v / L
            d = np.abs((left - left[i]) @ np.array([-v[1], v[0]]))
            k = d < tol / 2
            s = np.sort((left[k] - left[i]) @ v)
            run = np.split(s, np.flatnonzero(np.diff(s) > 0.6) + 1)
            r = max(run, key=len)
            if best is None or len(r) > best[0]:
                sv = (left - left[i]) @ v
                best = (len(r), k & (sv >= r[0] - 1e-6) & (sv <= r[-1] + 1e-6))
        if best is None or best[0] < min_pts:
            break
        out.append(left[best[1]])
        left = left[~best[1]]
    return out


def arrange(g, U, lines, lab):
    """Découpe l'emprise par les droites, étiquette chaque case à la majorité et fusionne."""
    import cv2

    ins = g.inside
    best = None
    B = U.boundary
    for ext in (0.5, 1.2, 2.5, 5.0, 12.0):
        ls = [LineString([c + t * (s0 - ext), c + t * (s1 + ext)]) for c, t, s0, s1, _ in lines]
        ls = [x for l in ls for x in shapely.get_parts(shapely.intersection(l, U.buffer(0.05))) if x.length > 0.05]
        net = merge([B, *ls])
        cs = [c for c in polygonize(shapely.get_parts(shapely.node(net))) if c.area > 1e-4 and U.buffer(0.01).contains(c.representative_point())]
        idx = np.zeros(lab.shape, "i4")
        for k, c in enumerate(cs):
            q = [np.round((np.asarray(r.coords) - (g.x0, g.y0)) / RES * 16 - 8).astype("i4") for r in (c.exterior, *c.interiors)]
            cv2.fillPoly(idx, q, k + 1, shift=4)
        ok = ins & (idx > 0)
        pairs, cnt = np.unique(np.stack([idx[ok], lab[ok]], 1), axis=0, return_counts=True)
        lb, tot, top = {}, {}, {}
        for (k, a), n in zip(pairs, cnt):
            tot[k] = tot.get(k, 0) + n
            if n > top.get(k, 0):
                top[k], lb[k] = n, a
        bad = sum(tot[k] - top[k] for k in tot) / max(ok.sum(), 1)
        worst = max((tot[k] - top[k] for k in tot), default=0) * RES**2
        if best is None or bad < best[0] - 0.012:
            best = (bad, cs, lb, ext)
        if bad < 0.02 and worst < 0.6:
            break
    bad, cs, lb, ext = best
    out = {}
    for k, c in enumerate(cs):
        a = lb.get(k + 1)
        if a is None or c.area < 0.02:
            p = c.representative_point()
            i, j = int((p.y - g.y0) / RES), int((p.x - g.x0) / RES)
            a = lab[min(max(i, 0), g.ny - 1), min(max(j, 0), g.nx - 1)]
        out.setdefault(int(a), []).append(c)
    cells = [(q, k) for k, c in sorted(out.items()) for q in polys(merge(c))]
    return absorb(cells), bad


def absorb(cells, min_area=0.45, min_width=0.22):
    """Rattache les miettes au voisin avec lequel elles partagent le plus long bord."""
    cells = list(cells)
    while len(cells) > 1:
        bad = [(g.area, i) for i, (g, _) in enumerate(cells) if g.area < min_area or 2 * g.area / g.length < min_width]
        if not bad:
            break
        done = False
        for _, i in sorted(bad):
            g = cells[i][0]
            s = [(shapely.intersection(g.boundary, h.boundary, grid_size=1e-3).length, j) for j, (h, _) in enumerate(cells) if j != i and h.distance(g) < 1e-3]
            if s and max(s)[0] > 0.02:
                j = max(s)[1]
                u = merge([g, cells[j][0]])
                if u.geom_type == "Polygon":
                    cells[j] = (u, cells[j][1])
                    del cells[i]
                    done = True
                    break
        if not done:
            break
    return cells


def patches(g, planes, full, up, iv, min_area=3.5):
    """Zones étendues loin de leur plan (terrasses encombrées, petits combles) : leur donne un plan à elles."""
    import cv2

    A = np.array(planes)
    zp = np.where(full >= 0, A[full, 0] * g.x + A[full, 1] * g.y + A[full, 2], np.nan)
    bad = g.inside & g.mask & (full != iv) & (np.abs(g.z - zp) > 0.4)
    for c, _, _ in up:
        bad &= ~c
    bad = cv2.morphologyEx(cv2.morphologyEx(bad.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((9, 9))) > 0
    L, area = components(bad)
    for q in range(1, len(area)):
        if area[q] * RES**2 < min_area:
            continue
        m = (L == q) & g.mask
        x, y, z = g.x[m], g.y[m], g.z[m]
        w = np.ones(len(x))
        for _ in range(8):
            abc = lstsq_plane(x, y, z, w)
            e = z - (abc[0] * x + abc[1] * y + abc[2])
            w = 1 / np.maximum(np.abs(e), 0.05) ** 0.5
        if np.median(np.abs(e)) > 0.25 or math.hypot(*abc[:2]) > 1.5:
            abc = np.array([0, 0, float(np.median(z))])
        planes = [*planes, abc]
        full[L == q] = len(planes) - 1
    return planes


def fuse(g, planes, full, up, iv, tol=0.085):
    """Réunit les pans voisins qu'un seul plan décrit aussi bien : un vieux comble affaissé n'est pas un escalier.

    Tolérance : écart médian de 8,5 cm pour un grand pan, le double pour une pièce de quelques m². -> (plans, étiquette finale)"""
    planes, to = [np.asarray(p, "f8") for p in planes], list(range(len(planes)))
    ok = g.inside & g.mask & np.isfinite(g.z) & (full >= 0) & (full != iv)
    for c, _, _ in up:
        ok &= ~c
    A = np.array(planes)
    ok &= np.abs(g.z - (A[full, 0] * g.x + A[full, 1] * g.y + A[full, 2])) < 0.22
    pts, size = {}, {}
    for k in np.unique(full[ok]):
        i = np.flatnonzero((ok & (full == k)).ravel())
        size[k] = len(i) * RES**2
        i = i[:: max(1, len(i) // 3000)]
        pts[k] = (g.x.ravel()[i], g.y.ravel()[i], g.z.ravel()[i], size[k] / len(i))
    n = np.zeros((len(planes),) * 2, int)
    for a, b in ((full[1:], full[:-1]), (full[:, 1:], full[:, :-1])):
        m = (a != b) & (a >= 0) & (b >= 0)
        np.add.at(n, (a[m], b[m]), 1)
    n += n.T
    nrm = lambda p: np.array([-p[0], -p[1], 1]) / math.sqrt(1 + p[0] ** 2 + p[1] ** 2)
    cost = {}

    def test(a, b):
        if n[a, b] < 5 or a not in pts or b not in pts or nrm(planes[a]) @ nrm(planes[b]) < math.cos(math.radians(14)):
            return
        if min(np.hypot(*planes[a][:2]), np.hypot(*planes[b][:2])) < 0.12 and min(size[a], size[b]) > 6:
            return  # terrasses : leurs ressauts sont voulus
        x, y, z = (np.concatenate([pts[a][i], pts[b][i]]) for i in range(3))
        w = np.r_[np.full(len(pts[a][0]), pts[a][3]), np.full(len(pts[b][0]), pts[b][3])] ** 0.5
        q = lstsq_plane(x, y, z, w)
        c = 0
        for k in (a, b):
            e = np.abs(pts[k][2] - (q[0] * pts[k][0] + q[1] * pts[k][1] + q[2]))
            lim = tol * (1 + min(max((14 - size[k]) / 10, 0), 1))
            c = max(c, float(np.median(e)) / lim, float(np.percentile(e, 90)) / (2.6 * lim))
        if c < 1:
            cost[a, b] = (c, q)
    K = sorted(pts)
    for i, a in enumerate(K):
        for b in K[i + 1:]:
            test(a, b)
    while cost:
        a, b = min(cost, key=lambda k: (cost[k][0], k))
        q = cost[a, b][1]
        if size[b] > size[a]:
            a, b = b, a
        planes[a] = q
        full[full == b] = a
        to = [a if k == b else k for k in to]
        pts[a] = tuple(np.concatenate([pts[a][i], pts[b][i]]) for i in range(3)) + ((size[a] + size[b]) / (len(pts[a][0]) + len(pts[b][0])),)
        size[a] += size.pop(b)
        del pts[b]
        n[a] += n[b]
        n[:, a] += n[:, b]
        n[a, a] = n[b] = n[:, b] = 0
        cost = {k: v for k, v in cost.items() if a not in k and b not in k}
        for k in sorted(pts):
            if k != a:
                test(min(a, k), max(a, k))
    return planes, to


def survey(shell, pts, base):
    """Relevé LiDAR complet : partition en plans principaux. -> (Roof, Grid, étiquettes, volumes posés) ou None"""
    import cv2

    U = unary_union([c.buffer(0.005, join_style="mitre") for c, _ in base.cells]).buffer(-0.005, join_style="mitre").simplify(0.03)
    U = MultiPolygon([Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 0.3]) for q in polys(U) if q.area > 0.5])
    if U.is_empty:
        return None
    g = Grid(U, pts)
    ins = g.inside
    cover = g.mask[ins].mean()
    if cover < 0.25:
        return None
    planes, lab = segment(g)
    if not len(planes):
        return None
    up = raised(g, planes, lab)
    main = lab.copy()
    for c, h, k in up:
        main[c] = h
    # Écarte les bandes étroites (acrotères, égouts) et les miettes : traitées à part.
    for k in range(len(planes)):
        m = (main == k) & ins
        cl = cv2.morphologyEx(m.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5)))
        op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, np.ones((7, 7)))
        L, area = components(op > 0)
        keep = np.isin(L, [q for q in range(1, len(area)) if area[q] * RES**2 > 1.0])
        keep = cv2.dilate(keep.astype("u1"), np.ones((5, 5))) > 0
        main[(main == k) & ~keep] = -1
    # Trous : le LiDAR y voit le sol.
    void = ins & ~np.isfinite(g.z) & np.isfinite(g.ground)
    void = cv2.morphologyEx(cv2.morphologyEx(void.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((11, 11))) > 0
    planes = list(planes)
    if void.sum() * RES**2 > 3:
        planes.append(np.array([0, 0, float(np.nanmedian(g.ground[void]))]))
        main[void] = len(planes) - 1
        iv = len(planes) - 1
    else:
        iv = -9
    if not ((main >= 0) & ins).any():
        return None
    full = nearest_fill(main, (main < 0) | ~ins)
    full = np.where(ins, full, -1)
    full = majority(full, ins)
    planes = patches(g, planes, full, up, iv)
    planes, to = fuse(g, planes, full, up, iv)
    up = [(c, to[h], k) for c, h, k in up]
    lines = split_lines(g, U, planes, full)
    cells, bad = arrange(g, U, lines, full)
    used = sorted({k for _, k in cells})
    cells = [(c, used.index(k)) for c, k in cells if k != iv]
    r = Roof([Plane(planes[k]) for k in used], cells, base.ground, source="lidar")
    r.info.update(cover=float(cover), impure=float(bad), void=float(void.sum() * RES**2), veg=float((g.veg & ins).sum() / ins.sum()))
    up = [(c, used.index(h), k) for c, h, k in up if h in used]
    return r, g, full, up, planes


# ---------------------------------------------------------------- couleurs et matières

# Éclairage des textures aériennes de 2022, étalonné sur 1 882 versants du quartier (deux pans d'un
# même toit ont la même couleur) : ciel bleuté relatif au soleil, azimut 241, hauteur 42 degrés.
SKY = np.array([0.238, 0.262, 0.393])
SUN = np.array([math.sin(math.radians(241.4)) * math.cos(math.radians(41.7)),
                math.cos(math.radians(241.4)) * math.cos(math.radians(41.7)), math.sin(math.radians(41.7))])
KEY = 0.72  # exposition des textures vers un albédo


def linear(c):
    c = np.asarray(c, "f8")
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(np.asarray(c, "f8"), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lum(c):
    return np.asarray(c) @ np.array([0.2126, 0.7152, 0.0722])


def neutral(c, n, shade=False, boost=1.6):
    """Couleur relevée (linéaire) -> albédo : retire l'ombre bleutée et rend la saturation perdue dans la brume."""
    e = SKY + (0 if shade else max(0.0, float(np.dot(n, SUN))))
    a = np.maximum(np.asarray(c) / e * KEY, 1e-4)
    L = np.maximum(lum(a), 1e-4)[..., None]
    return np.clip(L * (a / L) ** boost, 0.01, 0.85)


def ortho(shell, g):
    """Texture aérienne redressée à plat sur la grille g (RVB linéaire, NaN hors toit)."""
    import cv2

    out = np.full((g.ny, g.nx, 3), np.nan, "f4")
    if shell.get("tex") is None:
        return out
    th, tw = shell["tex"].shape[:2]
    small = cv2.blur(shell["tex"], (2, 2))
    for f, uv in zip(shell["faces"], shell["uv"]):
        P = shell["v"][f]
        n, a = face_normal(P)
        if n[2] < 0.05:
            continue
        q = np.stack([(P[:, 0] - g.x0) / RES - 0.5, (P[:, 1] - g.y0) / RES - 0.5], 1).astype("f4")
        s = np.stack([uv[:, 0] * tw, (1 - uv[:, 1]) * th], 1).astype("f4")
        for k in range(1, len(f) - 1):
            t = [0, k, k + 1]
            if abs(np.linalg.det(np.c_[q[t], np.ones(3)])) < 1:
                continue
            X, Y = np.maximum(np.floor(q[t].min(0)).astype(int), 0)
            X2, Y2 = np.minimum(np.ceil(q[t].max(0)).astype(int) + 1, (g.nx, g.ny))
            if X2 <= X or Y2 <= Y:
                continue
            m = np.zeros((Y2 - Y, X2 - X), "u1")
            cv2.fillConvexPoly(m, np.round(q[t] - (X, Y)).astype(int), 1)
            w = cv2.warpAffine(small, cv2.getAffineTransform(s[t], (q[t] - (X, Y)).astype("f4")), (int(X2 - X), int(Y2 - Y)))
            out[Y:Y2, X:X2][m > 0] = linear(w[m > 0][:, ::-1] / 255)
    return out


def plane_albedo(px, n):
    """Albédo d'un pan d'après ses pixels : le soleil d'abord, l'ombre portée si tout le pan y est."""
    px = px[np.isfinite(px[:, 0])]
    if len(px) < 15:
        return None, 0
    L = lum(px)
    lit = float(np.dot(n, SUN)) > 0.12
    q = px[L >= np.percentile(L, 45 if lit else 25)]
    c = np.median(q, 0)
    a = neutral(c, n)
    if lit and lum(a) < 0.055:  # trop sombre pour un pan au soleil : ombre portée
        a = neutral(c, n, shade=True)
    return a, len(px)


def roof_material(a, slope_deg, code=""):
    """Matière probable d'un pan : albédo linéaire, pente, code BD TOPO (1 tuile, 2 ardoise, 3 zinc)."""
    r, g_, b = a
    code = "".join(ch for ch in str(code or "") if ch.isdigit())
    L = float(lum(a))
    if g_ > 1.12 * r and g_ > 1.25 * b and slope_deg < 25:
        return "vegetal"
    if slope_deg < 7:
        if r / b > 1.9 and slope_deg > 4:
            return "tuile_mecanique"
        return "gravier" if L > 0.16 else "bitume"
    if r / b > 1.62 or (r / b > 1.35 and "1" in code and "2" not in code[:1]):
        return "tuile_plate" if slope_deg > 31 else "tuile_mecanique"
    if slope_deg < 17:
        return "zinc" if L > 0.12 else "bac_acier"
    if "2" in code[:1] and L < 0.3:
        return "ardoise"
    if "3" in code[:1] and L > 0.16:
        return "zinc"
    return "zinc" if L > 0.26 else "ardoise"


TYPICAL = dict(tuile_plate=(0.29, 0.118, 0.066), tuile_ancienne=(0.20, 0.10, 0.064), tuile_mecanique=(0.33, 0.125, 0.066), ardoise=(0.085, 0.09, 0.1), zinc=(0.36, 0.38, 0.4),
               bitume=(0.10, 0.10, 0.10), gravier=(0.33, 0.31, 0.28), vegetal=(0.13, 0.17, 0.07), bac_acier=(0.3, 0.31, 0.32), verre=(0.25, 0.3, 0.32))
RANGE = dict(tuile_plate=(0.09, 0.30), tuile_mecanique=(0.10, 0.32), ardoise=(0.045, 0.15), zinc=(0.22, 0.5), bitume=(0.05, 0.16),
             gravier=(0.16, 0.42), vegetal=(0.07, 0.2), bac_acier=(0.12, 0.45), verre=(0.1, 0.4))


def tame(a, mat, k=0.5):
    """Rapproche une couleur relevée de la plage crédible de la matière."""
    a = np.asarray(a, "f8")
    lo, hi = RANGE[mat]
    L = float(lum(a))
    a = a * (min(max(L, lo), hi) / max(L, 1e-4))
    t = np.array(TYPICAL[mat])
    t = t * (lum(a) / lum(t))
    return np.clip(a * k + t * (1 - k), 0.01, 0.8)


def hexcolor(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def dress(r, g, tex, hide, code=""):
    """Donne à chaque pan sa matière et sa teinte ; les pans d'une même matière restent proches."""
    recut(r, g)
    lab = np.full(g.inside.shape, -1)
    for c, k in r.cells:
        lab[shapely.contains_xy(c, g.gx, g.gy)] = k
    raw = []
    for k, p in enumerate(r.planes):
        m = (lab == k) & ~hide
        n = np.array([-p.abc[0], -p.abc[1], 1]) * p.nz
        a, w = plane_albedo(tex[m], n)
        if a is None:
            a, w = plane_albedo(tex[lab == k], n)
        raw.append((a, w))
    mats = {}
    for k, (p, (a, w)) in enumerate(zip(r.planes, raw)):
        s = math.degrees(math.atan(p.slope))
        p.mat = roof_material(a, s, code) if a is not None else ("tuile_plate" if s > 31 else "tuile_mecanique" if s > 10 else "gravier")
        if a is not None:
            mats.setdefault(p.mat, []).append((w, a))
    # Un petit pan incliné suit la matière dominante des pans inclinés.
    steep = {}
    for p, (a, w) in zip(r.planes, raw):
        if p.slope > 0.35:
            steep[p.mat] = steep.get(p.mat, 0) + w + 1
    if steep:
        top = max(steep, key=steep.get)
        for p, (a, w) in zip(r.planes, raw):
            if p.slope > 0.35 and p.mat != top and w < 0.12 * sum(steep.values()):
                p.mat = top
    for p, (a, w) in zip(r.planes, raw):
        ref = mats.get(p.mat)
        ref = np.average([q for _, q in ref], 0, [q for q, _ in ref]) if ref else np.array(TYPICAL[p.mat])
        own = a if a is not None else ref
        p.tint = tuple(srgb(tame(0.65 * ref + 0.35 * own, p.mat)))
    return lab


def vieilles_tuiles(r):
    """Tuiles ramenées à leur vraie teinte : le relevé aérien de 2022, renforcé contre la brume, les donnait deux fois trop vives et
    presque toutes de même clarté. Mesuré sur 265 versants : saturation médiane de 26 à 19, clarté de 53 à 46, plus étalée."""
    def old(c):
        a = linear(c)
        L = max(float(lum(a)), 1e-4)
        return tuple(srgb(0.153 * (L / 0.21) ** 1.34 * (a / L) ** 0.85))

    for p in r.planes:
        if p.mat.startswith("tuile"):
            p.tint = old(p.tint)
    for d in r.dormers:
        if d.get("tint") is not None and str(d.get("mat")).startswith("tuile"):
            d["tint"] = old(d["tint"])
    return r


def fit(shell, lidar=True, cache=True):
    """Relevé du toit d'un bâtiment de la maquette (Roof), depuis le cache s'il existe ; le cache garde les teintes brutes."""
    row = shell.get("row")
    path = None
    if lidar and cache and row is not None:
        from config import WORK

        path = WORK / "roofs" / f"{shell['id']}_{VERSION}.pkl"
        if path.exists():
            return vieilles_tuiles(pickle.loads(path.read_bytes()))
    r = _fit(shell, lidar and row is not None)
    if path is not None:
        import os

        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}")
        tmp.write_bytes(pickle.dumps(r))
        tmp.replace(path)
    return vieilles_tuiles(r)


def _fit(shell, lidar):
    from . import dormers as D

    base = shell_roof(shell)
    res, pts = None, None
    v = shell["v"]
    if lidar:
        from lidar import read_window

        pts = read_window(v[:, 0].min() - 1.5, v[:, 1].min() - 1.5, v[:, 0].max() + 1.5, v[:, 1].max() + 1.5)
        if (pts["cls"] == 6).sum() > 200:
            res = survey(shell, pts, base)
    code = shell["row"].get("bt_materiaux_de_la_toiture") if shell.get("row") is not None else ""
    if res is not None and res[0].cells:
        r, g, full, up, _ = res
        # Démoli ou refait depuis 2022 : l'emprise ne porte presque plus rien.
        gone = r.info["void"] > 0.6 * g.inside.sum() * RES**2
        veg = r.info["veg"] > 0.45 and base.planes and np.nanmedian(np.abs(base.height(g.x, g.y) - g.z)[g.inside & g.mask]) > 1.5
        r.info["suspect"] = "vegetation" if veg else "demoli" if gone else ""
    if res is None or not res[0].cells or r.info["suspect"] == "demoli":
        info = {} if res is None else {"suspect": "demoli"}
        r = base
        r.info.update(info)
        if shell.get("tex") is not None:
            U = unary_union([c for c, _ in r.cells])
            if U.is_empty:
                return r
            e = np.zeros(0)
            g = Grid(U, dict(x=e, y=e, z=e, cls=e, rgb=np.zeros((0, 3), "u1")))
            dress(r, g, ortho(shell, g), np.zeros(g.inside.shape, bool), code)
        else:
            for p in r.planes:
                s = math.degrees(math.atan(p.slope))
                p.mat = "tuile_plate" if s > 31 else "tuile_mecanique" if s > 7 else "gravier"
                p.tint = tuple(srgb(np.array(TYPICAL[p.mat])))
        wall_colors(r, shell)
        return r
    lab = np.full(g.inside.shape, -1)
    for c, k in r.cells:
        lab[shapely.contains_xy(c, g.gx, g.gy)] = k
    inner = lab >= 0
    lab = np.where(g.near, nearest_fill(lab, ~inner), -1) if inner.any() else lab
    A = np.array([p.abc for p in r.planes])
    zr = np.where(lab >= 0, A[lab, 0] * g.x + A[lab, 1] * g.y + A[lab, 2], np.nan)
    zc = np.where(lab >= 0, A[lab, 0] * g.gx + A[lab, 1] * g.gy + A[lab, 2], np.nan)
    d6, da = g.z - zr, np.fmax(g.any - zc, g.z - zr)
    tex = ortho(shell, g)
    far = g.inside & (np.abs(d6) > 0.2)
    dress(r, g, tex, far, code)
    r.chimneys, used = D.find_chimneys(r, g, np.where(g.inside, lab, -1), np.where(g.inside, da, np.nan))
    for c in r.chimneys:
        px = tex[c.pop("mask")]
        px = px[np.isfinite(px[:, 0])]
        a = neutral(np.median(px, 0), np.array([0, 0, 1.0])) if len(px) else np.array([0.3, 0.2, 0.15])
        if c["kind"] == "edicule":
            c["mat"], a = "beton", tame(a, "gravier", 0.5)
        elif a[0] / a[2] > 1.4:
            c["mat"], a = "brique", tame(a, "tuile_plate", 0.45)
        else:
            c["mat"], a = "enduit_ancien", tame(a, "gravier", 0.5)
        c["tint"] = tuple(srgb(a))
    r.dormers = D.sound(D.settle(D.find_dormers(r, g, lab, d6, tex, used), r), r)
    import cv2

    busy = cv2.dilate(cv2.morphologyEx((far | used).astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3))), np.ones((9, 9))) > 0
    r.skylights = D.find_skylights(r, g, np.where(g.inside, lab, -1), tex, busy)
    r.info["parapets"] = find_parapets(r, g, d6)
    r.info["coping"] = [stone_tint(g, tex, a, b) for a, b, _ in r.info["parapets"]]
    q = np.abs(d6[g.inside & g.mask])
    r.info["dev"] = float(np.median(q))
    wall_colors(r, shell)
    return r


def recut(r, g):
    """Rend au pan voisin les languettes d'un pan qui dépassent le faîtage ou l'arêtier commun."""
    cells = [list(c) for c in r.cells]
    for i in range(len(cells)):
        for j in range(len(cells)):
            (c, k), (o, q) = cells[i], cells[j]
            if k == q or c.is_empty or c.distance(o) > 0.01:
                continue
            d = r.planes[k].abc - r.planes[q].abc
            if np.hypot(*d[:2]) < 0.3:
                continue
            up = half_plane(-d[2] * d[:2] / (d[:2] @ d[:2]), -d[:2])
            for x in polys(c.intersection(up)):
                P = np.asarray(x.exterior.coords)[:-1]
                h = float((P @ d[:2] + d[2]).max())
                if not 0.02 < x.area < min(1.5, 0.3 * c.area) or not 0.12 < h < 1.2 or x.buffer(0.005).intersection(o.boundary).length < 0.15:
                    continue
                s = shapely.contains_xy(x.buffer(0.05), g.x, g.y) & g.mask
                if s.sum() > 3:
                    e = [float(np.median(np.abs(g.z[s] - r.planes[a].z(g.x[s], g.y[s])))) for a in (k, q)]
                    if e[1] > e[0] + 0.05:
                        continue
                rest = max(polys(cells[i][0].difference(x)), key=lambda a: a.area)
                if x.area + rest.area < cells[i][0].area - 0.02:
                    continue
                cells[i][0], cells[j][0] = rest, max(polys(unary_union([cells[j][0].buffer(1e-4), x])), key=lambda a: a.area)
                o = cells[j][0]
    r.cells = partition([(c, k) for c, k in cells])


def find_parapets(r, g, dz):
    """Murs coupe-feu et acrotères : bande étroite, plus haute que le toit, le long de l'emprise."""
    out = []
    U = unary_union([c for c, _ in r.cells])
    for q in polys(U.simplify(0.08)):
        if not q.exterior.is_ccw:
            q = shapely.geometry.polygon.orient(q)
        c = np.asarray(q.exterior.coords)
        for a, b in zip(c, c[1:]):
            L = math.dist(a, b)
            if L < 1.8:
                continue
            t = (b - a) / L
            n = np.array([t[1], -t[0]])
            u, d = (g.x - a[0]) * t[0] + (g.y - a[1]) * t[1], (g.x - a[0]) * n[0] + (g.y - a[1]) * n[1]
            s = (u > 0.25) & (u < L - 0.25) & np.isfinite(dz)
            band, inn, ext = s & (d > -0.28) & (d <= 0.02), s & (d > -0.85) & (d < -0.5), s & (d > 0.25)
            if (s & (d > 0.36)).sum() > 12:  # mur à cheval sur la limite : on compare au-delà de son épaisseur
                ext = s & (d > 0.36)
            if band.sum() < 12 * L * 0.28 or inn.sum() < 5:
                continue
            prof = [np.median(dz[band & (u >= x) & (u < x + 0.5)]) for x in np.arange(0.25, L - 0.5, 0.5) if (band & (u >= x) & (u < x + 0.5)).sum() > 3]
            if len(prof) < 3:
                continue
            h, hi = float(np.median(prof)), float(np.median(dz[inn]))
            he = float(np.median(dz[ext])) if ext.sum() > 20 else -9
            if 0.14 < h < 1.3 and h - hi > 0.12 and h - he > 0.12 and np.mean(np.array(prof) > 0.1) > 0.75:
                out.append((a.tolist(), b.tolist(), min(h, 0.9)))
    return out


def stone_tint(g, tex, a, b):
    """Couleur claire d'un couronnement de pierre, d'après la vue aérienne ; None pour du zinc ou de la tuile."""
    a, b = np.array(a), np.array(b)
    L = np.hypot(*(b - a))
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    u, d = (g.x - a[0]) * t[0] + (g.y - a[1]) * t[1], (g.x - a[0]) * n[0] + (g.y - a[1]) * n[1]
    s = (u > 0.3) & (u < L - 0.3) & (d > -0.30) & (d < 0.02) & np.isfinite(tex[..., 0])
    if s.sum() < 15:
        return None
    k = neutral(np.percentile(tex[s], 65, 0), np.array([0, 0, 1.0]))
    if lum(k) < 0.24 or k[0] / k[2] > 1.75:
        return None
    k = k * min(max(float(lum(k)), 0.38), 0.6) / float(lum(k))
    return tuple(srgb(0.5 * k + 0.5 * np.array([0.52, 0.49, 0.43]) * float(lum(k)) / 0.49))


def wall_colors(r, shell):
    """Couleur d'enduit des murs, d'après les faces verticales de la maquette : [(a, b, teinte, clarté)]"""
    from shell import face_color

    if shell.get("tex") is None:
        return
    for i, f in enumerate(shell["faces"]):
        P = shell["v"][f]
        n, a = face_normal(P)
        if abs(n[2]) > 0.1 or a < 4:
            continue
        t = np.array([-n[1], n[0]])
        s = P[:, :2] @ t
        c = linear(np.array(face_color(shell, i, 60)))
        sun = float(np.dot(n, SUN))
        e1, e0 = SKY * 0.7 + max(sun, 0), SKY * 0.7 + 0.04
        k1, k0 = c / e1 * KEY, c / e0 * KEY
        k = k1 if sun > 0.1 and lum(k1) > 0.16 else k0
        L = float(lum(k))
        k = L * (k / max(L, 1e-4)) ** 0.8
        k = k * min(max(L, 0.36), 0.62) / max(L, 1e-4)
        k = 0.6 * k + 0.4 * np.array([0.55, 0.49, 0.40]) * lum(k) / 0.5
        r.walls.append((P[s.argmin(), :2].tolist(), P[s.argmax(), :2].tolist(), k, a))
    if r.walls:  # un bâtiment a une couleur d'enduit, nuancée d'un mur à l'autre
        mean = np.average([w[2] for w in r.walls], 0, [w[3] for w in r.walls])
        r.walls = [(p, q, tuple(srgb(0.72 * mean + 0.28 * c)), a) for p, q, c, a in r.walls]


def repaint(walls, color):
    """Murs ramenés à une teinte donnée ; l'écart d'un mur à l'autre reste, adouci."""
    if not walls:
        return walls
    c = np.array([linear(np.array(w[2])) for w in walls])
    k = (c / np.average(c, 0, [w[3] for w in walls])) ** 0.6 * linear(np.array(hexcolor(color)))
    return [(p, q, tuple(srgb(np.clip(x, 0, 1))), a) for (p, q, _, a), x in zip(walls, k)]


def wall_tint(r, a, b):
    m, best = (np.asarray(a) + b) / 2, None
    t = np.asarray(b) - a
    t = t / max(np.linalg.norm(t), 1e-9)
    for p, q, c, w in r.walls:
        p, q = np.array(p), np.array(q)
        d = q - p
        L = np.linalg.norm(d)
        if L < 0.3 or abs(d @ t) / L < 0.9:
            continue
        dist = LineString([p, q]).distance(Point(m))
        if best is None or dist < best[0]:
            best = (dist, c)
    if best and best[0] < 1.0:
        return best[1]
    if r.walls:
        w = np.array([x[3] for x in r.walls])
        return tuple(np.average([x[2] for x in r.walls], 0, w))
    return (0.80, 0.76, 0.69)


# ---------------------------------------------------------------- construction


def lift(m, g, p, mat, tint, lm=True, dz=0.0, flip=False):
    """Pose un polygone 2D sur un plan. UV : u le long de l'égout, v dans la pente, en mètres."""
    t = np.array([-p.down[1], p.down[0]])
    for q in polys(g):
        if q.area < 1e-5:
            continue
        q = shapely.geometry.polygon.orient(q)
        rings, uvs = [], []
        for r in (q.exterior, *q.interiors):
            c = np.asarray(r.coords)[:-1]
            if flip:
                c = c[::-1]
            rings.append(np.c_[c, p.z(c[:, 0], c[:, 1]) + dz])
            uvs.append(np.stack([c @ t, -(c @ p.down) / p.nz], 1))
        m.poly(rings[0], mat, tint, uv=uvs if len(rings) > 1 else uvs[0], lm=lm, holes=rings[1:])


@dataclass
class Edge:
    p: np.ndarray
    q: np.ndarray
    cell: int  # cellule à gauche
    other: int  # cellule à droite, -1 dehors
    z: tuple  # altitudes à gauche en p et q
    zo: tuple  # altitudes à droite (NaN dehors)
    kind: str = ""
    off: float = 0.0
    out: list = None  # points extérieurs du débord en p et q (2D)
    zout: list = None
    zeg: list = None
    slope: float = 0.0
    grad: np.ndarray = None
    fac: object = None  # façade décrite qui couvre ce bord
    par: float = 0.0  # acrotère ou mur coupe-feu : hauteur au-dessus du toit
    coping: object = None  # teinte de la pierre de couronnement, sinon zinc ou tuile
    cap: list = None  # bouts de débord à fermer
    straight: bool = False  # le débord prolonge le pan, sans pente adoucie
    wide: bool = False  # débord écrit dans la fiche au-delà d'une corniche
    pts: tuple = None  # bande de débord : quatre points, si elle diffère du bord entier
    bowed: object = None  # façade arrondie dont ce morceau d'égout suit l'arc
    inn: list = None  # haut du coyau qui rattrape une corniche plus haute que le pan, en p et q
    knee: list = None  # rive au bout d'un tel coyau : (angle relevé, pied du coyau) en p et q

    @property
    def t(self):
        d = self.q - self.p
        return d / np.linalg.norm(d)

    @property
    def n(self):
        t = self.t
        return np.array([t[1], -t[0]])

    @property
    def L(self):
        return float(np.linalg.norm(self.q - self.p))

    @property
    def band(self):
        """Bande de débord : pieds sur le mur en p et q, bords extérieurs en p et q."""
        return self.pts or (p3(self.p, self.z[0]), p3(self.q, self.z[1]), p3(self.out[0], self.zout[0]), p3(self.out[1], self.zout[1]))


def verges(edges, r):
    """Bords à habiller. Une rive droite suit son pan jusqu'au nu du mur, puis se plie vers l'angle de l'égout, moins pentu."""
    out = []
    for e in edges:
        if e.kind != "rive" or e.off < 0.015 or e.inn is not None:
            out.append(e)
            continue
        A, B, QA, QB = e.band
        p, cap, extra = r.planes[r.cells[e.cell][1]], list(e.cap), []
        ends = [QA, QB]
        for i, (a, q) in enumerate(((A, QA), (B, QB))):
            if e.knee and e.knee[i]:  # la rive suit le coyau
                corner, foot = e.knee[i]
                ends[i] = foot + p3(e.n * e.off, float(e.grad @ (e.n * e.off)))
                f = copy.copy(e)
                f.pts, f.cap = ((corner, foot, q, ends[i]), [cap[0], False]) if i == 0 else ((foot, corner, ends[i], q), [False, cap[1]])
                extra.append(f)
                cap[i] = False
                A, B = (foot, B) if i == 0 else (A, foot)
            elif abs(float(p.z(*q[:2])) - q[2]) > 0.03 and np.hypot(*(q - a)[:2]) > e.off + 0.05:
                c = e.p if i == 0 else e.q
                ends[i] = p3(c + e.n * e.off, a[2] + float(e.grad @ (e.n * e.off)))
                f = copy.copy(e)
                f.pts, f.cap = ((a, a, q, ends[i]), [cap[0], False]) if i == 0 else ((a, a, ends[i], q), [False, cap[1]])
                extra.append(f)
                cap[i] = False
        if extra:
            e = copy.copy(e)
            e.pts, e.cap = (A, B, *ends), cap
        out += [e, *extra]
    return out


def half_edges(r):
    """Demi-arêtes orientées, cellule à gauche, avec la cellule d'en face et les altitudes."""
    if not r.cells:
        return []
    net = shapely.node(merge(g.boundary for g, _ in r.cells))
    seg = set()
    for l in shapely.get_parts(shapely.line_merge(net) if net.geom_type != "LineString" else net):
        c = np.round(np.asarray(l.coords), 4)
        for a, b in zip(c, c[1:]):
            if np.hypot(*(b - a)) > 2e-3:
                seg.add((tuple(a), tuple(b)) if tuple(a) < tuple(b) else (tuple(b), tuple(a)))
    seg = sorted(seg)
    if not seg:
        return []
    S = np.array(seg)
    a, b = S[:, 0], S[:, 1]
    d = b - a
    L = np.hypot(*d.T)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]
    mid = (a + b) / 2
    side = []
    for s in (-1, 1):
        P = mid + s * n * np.minimum(0.006, L / 4)[:, None]
        w = np.full(len(P), -1)
        for k, (g, _) in enumerate(r.cells):
            w[shapely.contains_xy(g, P[:, 0], P[:, 1])] = k
        side.append(w)
    out = []
    zz = lambda k, p: float(r.planes[r.cells[k][1]].z(*p)) if k >= 0 else math.nan
    for i in range(len(seg)):
        l, rr = int(side[0][i]), int(side[1][i])
        if l == rr:
            continue
        parts = [(a[i], b[i])]
        if l >= 0 and rr >= 0:  # le signe du ressaut change : coupe au croisement
            d0, d1 = zz(l, a[i]) - zz(rr, a[i]), zz(l, b[i]) - zz(rr, b[i])
            if d0 * d1 < 0 and max(abs(d0), abs(d1)) > 0.12:
                x = a[i] + (b[i] - a[i]) * d0 / (d0 - d1)
                if min(np.hypot(*(x - a[i])), np.hypot(*(b[i] - x))) > 0.01:
                    parts = [(a[i], x), (x, b[i])]
        for p, q in parts:
            zl, zr = (zz(l, p), zz(l, q)), (zz(rr, p), zz(rr, q))
            if l >= 0:
                out.append(Edge(p, q, l, rr, zl, zr))
            if rr >= 0:
                out.append(Edge(q, p, rr, l, zr[::-1], zl[::-1]))
    return out


def surface(shell_or_roof):
    """Relevé réduit à ses pans, à passer dans `context` pour les bâtiments voisins."""
    return shell_or_roof if isinstance(shell_or_roof, Roof) else fit(shell_or_roof)


def own_facades(r, state):
    """Façades de l'état qui longent ce volume ; les autres appartiennent à un volume voisin du même bâtiment."""
    B = unary_union([c for c, _ in r.cells]).boundary if r.cells else None
    out = []
    for f in relayed([Covered(f) for f in state.get("facades") or []]):
        if f.round and r.ground > f.z1 - 0.3:  # simple toit posé au-dessus de l'arc
            continue
        if B is not None and LineString(f.path).buffer(0.5 + f.back, cap_style="flat").intersection(B).length > min(0.35 * f.L + 0.3, 0.8 * f.L):
            out.append(f)
    return out


def epoch_context(items):
    """Voisinage d'une époque. items : [(id, état)] ; renvoie une fonction id -> relevés des voisins présents.

    À passer en `context` à `build` pour les époques passées : sans cela, un mur mitoyen serait supprimé
    derrière un voisin d'aujourd'hui qui n'existait pas encore."""
    from . import param

    made = {}
    for bid, st in items:
        if st.get("ruin"):
            continue
        if st["mass"]["type"] == "lod2":
            import shell as S

            rs = [tailor(fit(S.load(st["mass"].get("of", bid))), st)]
        else:
            rs = [param.fit(st)]
        rs += [param.fit(st, x) for x in st.get("extra_masses") or []]
        made[bid] = [(q, unary_union([c for c, _ in q.cells])) for q in rs if q.cells]

    def near(bid):
        own = unary_union([u for _, u in made.get(bid, [])]).buffer(1.0)
        return [q for i, v in made.items() if i != bid for q, u in v if own.is_empty or u.intersects(own)]
    return near


def neighbours(shell):
    """Relevés des bâtiments mitoyens d'aujourd'hui."""
    row = shell.get("row")
    if row is None:
        return []
    import shell as S

    g = S.table()
    near = g.geometry.values.intersects(row.geometry.buffer(1.0))
    return [fit(S.load(i)) for i in g.index[near] if i != shell["id"]]


class Around:
    """Voisins d'un bâtiment : distance, et règle pour ne fermer un joint qu'une fois."""

    def __init__(self, r, context):
        self.U = unary_union([g for g, _ in r.cells])
        self.c = self.U.centroid.coords[0]
        near = self.U.buffer(1.0)
        self.items = [(g, q) for q in context for g, _ in q.cells if g.intersects(near)]
        own = {id(q): unary_union([g for g, _ in q.cells]).centroid.coords[0] for _, q in self.items}
        self.first = {i: self.c < c for i, c in own.items()}

    def nearest(self, p, reach=0.6):
        """(distance, toit voisin, point le plus proche) à moins de reach, sinon None."""
        P, best = Point(p), None
        for g, q in self.items:
            d = g.distance(P)
            if d < reach and (best is None or d < best[0]):
                best = (d, q, g)
        if best is None:
            return None
        d, q, g = best
        return d, q, np.array(shapely.ops.nearest_points(P, g)[1].coords[0])


def outside_profile(context, a, b, gap=0.15):
    """Toits voisins au droit du mur a-b : [(u0, z0, u1, z1)]"""
    t = b - a
    L = float(np.hypot(*t))
    t = t / L
    n = np.array([t[1], -t[0]])
    out = []
    for d in (gap, gap + 0.25):
        l = LineString([a + n * d, b + n * d])
        for r in context:
            for g, k in r.cells:
                if g.distance(l) > 0:
                    continue
                for s in shapely.get_parts(shapely.intersection(g, l)):
                    if s.geom_type != "LineString" or s.length < 0.05:
                        continue
                    c = np.asarray(s.coords)
                    u = sorted(float((c[i] - a) @ t) for i in (0, -1))
                    pz = [float(r.planes[k].z(*(a + n * d + t * x))) for x in u]
                    out.append((u[0], pz[0], u[1], pz[1]))
    return out


def classify(edges, r, context, facades, flat=0.12):
    """Nature de chaque bord : egout, rive, tete, plat, solin, mitoyen, faitage, aretier, noue, bris, joint."""
    for e in edges:
        p = r.planes[r.cells[e.cell][1]]
        g = e.grad = p.abc[:2]
        e.slope, e.cap = p.slope, [True, True]
        if e.other >= 0:
            d = np.array(e.z) - np.array(e.zo)
            if np.abs(d).max() < 0.12:
                o = r.planes[r.cells[e.other][1]]
                sl, sr = float(g @ -e.n), float(o.abc[:2] @ e.n)  # pentes en s'éloignant du bord
                if p.smooth and o.smooth:
                    e.kind = "joint"
                elif sl + sr < -0.12:
                    lev = abs(e.z[1] - e.z[0]) / e.L
                    e.kind = ("faitage" if lev < 0.12 else "aretier") if sl < 0.05 and sr < 0.05 else "bris"
                    if lev > 0.25:
                        e.kind = "aretier"
                elif sl + sr > 0.12:  # pli creux d'un même versant (coyau, pied de brisis) : l'eau le traverse, ce n'est pas une noue
                    e.kind = "joint" if min(sl, sr) < -0.05 and float(p.down @ o.down) > 0.8 else "noue"
                else:
                    e.kind = "joint"
                continue
            if d.mean() < 0:
                e.kind = "solin"
                continue
            free = 0.25
            if d.mean() < 0.5 and p.slope >= flat:
                e.kind, e.off = "rive", 0.03
                continue
        else:
            prof = outside_profile(context, e.p, e.q)
            free = 0.45
            if prof:
                cov = sum(min(x[2], e.L) - max(x[0], 0) for x in prof) / 2 / e.L
                zn = np.mean([(x[1] + x[3]) / 2 for x in prof])
                ze = np.mean(e.z)
                if cov > 0.25:
                    if zn > ze + 0.35:
                        e.kind = "solin"
                        continue
                    if zn > ze - 0.35:
                        e.kind = "mitoyen"
                        continue
                    free = 0.12
        if p.slope < flat:
            e.kind, e.off = "plat", 0.0 if free < 0.2 else 0.04
            continue
        c = float(p.down @ e.n)
        if c > 0.5:
            e.kind, e.off = "egout", min(free, 0.42 if e.other < 0 else 0.25)
        elif c < -0.8:
            e.kind, e.off = "tete", min(free, 0.10)
        else:
            e.kind, e.off = "rive", min(free, 0.14)
        for f in facades:
            if e.other < 0 and f.covers(e) > 0.6:
                dn = f.offset(e)
                if e.kind == "egout" and free > 0.2:
                    e.off = 0.07 if f.cheneau else max(0.34, f.cornice + 0.05)
                e.off = max(0.02, e.off + dn)
                e.fac = f
                break


class Covered:
    """Façade décrite : segment, hauteurs, haut en ligne brisée, retrait, saillie de corniche."""

    def __init__(self, f):
        self.back = float(f.get("setback") or 0)  # retrait du mur derrière la ligne a-b
        if f.get("encorbellement") and self.back > 0:  # le toit repose sur le dernier étage, que l'encorbellement ramène vers la ligne
            self.back = max(self.back - advance(f), 0.0)
        a, b = np.array(f["a"], "f8"), np.array(f["b"], "f8")
        self.L = float(np.hypot(*(b - a)))
        self.t = (b - a) / max(self.L, 1e-9)
        self.n = np.array([self.t[1], -self.t[0]])
        self.a, self.b = a - self.n * self.back, b - self.n * self.back
        self.z0, self.z1 = f["z0"], f["z1"]
        top = [(float(u), float(z)) for u, z in f.get("top") or []]
        top = sorted(top[::-1] if top and top[0][0] > top[-1][0] else top, key=lambda p: p[0])  # à une marche verticale, l'ordre écrit dit si elle monte ou descend
        self.top = np.array(top if len(top) > 1 else [(0, self.z1), (self.L, self.z1)], "f8")
        c = f.get("cornice") or {}
        self.cornice = float(c.get("d", 0))
        self.color = f["wall"]["color"]
        self.under = self.z1 - float(c.get("h", 0))
        self.extras = f.get("extras") or []
        self.meet = (0.02, 0.02)  # débord du masque à chaque bout ; relayed() l'ôte aux bouts libres
        self.round = bool(f.get("arrondi"))
        self.path = np.array([self.a, self.b])  # ligne du mur en plan : la corde, ou l'arc
        if self.round:
            R, h, _ = arc(f["a"], f["b"], f["arrondi"])
            x = np.linspace(-h, h, max(5, int(2 * R * h / 0.2) + 1))
            s = math.copysign(1.0, f["arrondi"])
            self.path = self.a + self.t * (self.L / 2 + R * np.sin(x))[:, None] + self.n * (s * R * (np.cos(x) - math.cos(h)))[:, None]
            self.tilt = math.cos(min(h + 0.35, 1.45))  # écart admis entre un bord et la corde : le demi-angle de l'arc et vingt degrés
        self.pipes = [x for x in self.extras if x.get("kind") in ("descente", "gouttiere") and x["z"] < self.z1 - 2.5]
        self.wall, self.src = f["wall"], f
        # Corniche de pierre profonde : chéneau encaissé derrière une rive de zinc, au lieu d'une gouttière pendante.
        self.cheneau = self.cornice >= 0.28 and c.get("profile") in ("classique", "modillons", "denticules") and not f.get("top") and self.has("tourelle") is None

    def ztop(self, u):
        """Altitude du haut du mur en u."""
        return float(np.interp(u, self.top[:, 0], self.top[:, 1]))

    def has(self, kind):
        return next((x for x in self.extras if x.get("kind") == kind), None)

    def bulge(self, u):
        """Avancée du mur devant sa corde, à u mètres de `a` le long d'elle : 0 pour un mur droit."""
        return np.interp(u, (self.path - self.a) @ self.t, (self.path - self.a) @ self.n) if self.round else 0.0

    def stand(self, u):
        """(point du mur, normale vers la rue) à u mètres de `a`, comptés sur la longueur développée d'un mur arrondi."""
        if not self.round:
            return self.a + self.t * u, self.n
        d = np.diff(self.path, axis=0)
        l = np.hypot(*d.T)
        s = np.r_[0, np.cumsum(l)]
        i = min(max(int(np.searchsorted(s, u)) - 1, 0), len(l) - 1)
        t = d[i] / l[i]
        return self.path[i] + t * (u - s[i]), np.array([t[1], -t[0]])

    def span(self, p, q):
        """Partie de p-q couverte, en fraction [s0, s1] de p-q, ou None. Devant un mur arrondi, un bord compte dès qu'il tient entre la corde et l'arc."""
        d = q - p
        L = np.hypot(*d)
        if L < 1e-6 or (d @ self.t) / L < (-0.5 if L <= 0.6 else self.tilt if self.round else 0.94):
            return None
        up, uq = (p - self.a) @ self.t, (q - self.a) @ self.t
        off = [(p - self.a) @ self.n, (q - self.a) @ self.n]
        out, back = (max(self.bulge(up), self.bulge(uq), 0.0), min(self.bulge(up), self.bulge(uq), 0.0)) if self.round else (0.0, 0.0)
        if max(off) > 0.45 + self.back + out or min(off) < back - 0.45:
            return None
        if abs(uq - up) < 1e-6:
            return (0.0, 1.0) if -0.05 < up < self.L + 0.05 else None
        s = sorted(((-0.02 - up) / (uq - up), (self.L + 0.02 - up) / (uq - up)))
        s0, s1 = max(s[0], 0.0), min(s[1], 1.0)
        return (s0, s1) if s1 - s0 > 1e-3 else None

    def covers(self, e):
        s = self.span(e.p, e.q)
        return 0.0 if s is None else s[1] - s[0]

    def hides(self, a, t, L):
        """Partie cachée du mur qui part de a, en coordonnées (u, z) de ce mur ; suit le haut en ligne brisée.

        Elle déborde de 2 cm là où une autre façade prend la suite ; ailleurs le mur nu reprend au ras, sans quoi il resterait un jour."""
        s = self.span(a, a + t * L)
        if s is None:
            return None
        k = max(float(self.t @ t), 0.5)
        U = lambda u: float((self.a + self.t * u - a) @ t)
        us = sorted({0.0, self.L, *[u for u in self.top[:, 0] if 0 < u < self.L]})
        P = [(U(u) + (-self.meet[0] / k if u == 0 else self.meet[1] / k if u == self.L else 0), z) for u in us for z in self.levels(u)]
        g = Polygon([(P[0][0], self.z0 - 1), *P, (P[-1][0], self.z0 - 1)])
        g = g if g.is_valid else g.buffer(0)
        return g.intersection(box(s[0] * L - 1e-4, -1e3, s[1] * L + 1e-4, 1e4))

    def levels(self, u):
        """Altitudes du haut en u : deux valeurs à une marche verticale."""
        z = [z for x, z in self.top if abs(x - u) < 1e-6]
        return z if len(z) > 1 else [self.ztop(u)]

    def offset(self, e):
        """Distance de l'emprise au nu de la façade, vers la rue."""
        m = (e.p + e.q) / 2
        return float((self.a - m) @ self.n) + float(self.bulge((m - self.a) @ self.t))


def relayed(facades, near=0.3):
    """Façades couvrantes qui savent, à chaque bout, si une autre y prend la suite."""
    for f in facades:
        f.meet = tuple(0.02 if any(g is not f and min(np.hypot(*(p - g.a)), np.hypot(*(p - g.b))) < near + g.back + f.back for g in facades) else 0.0 for p in (f.a, f.b))
    return facades


BORDER = ("egout", "rive", "tete", "plat")


def eaves(edges, soft=None):
    """Points extérieurs des débords, angles en onglet, égouts de niveau."""
    start = {}
    for e in edges:
        if e.kind in BORDER + ("solin", "mitoyen"):
            start.setdefault(tuple(np.round(e.p, 3)), []).append(e)
    for e in edges:
        if e.kind in BORDER:
            e.out, e.zout = [None, None], [None, None]
            if e.kind == "egout":
                z = np.mean(e.z) if abs(e.z[0] - e.z[1]) < 0.4 else None
                s = min(e.slope, 9 if e.straight else 0.62, soft.foot(e.cell) if soft and (soft.creux or soft.coyau) else 9)
                e.zeg = [(z if z is not None else zz) - e.off * s for zz in e.z]
                if e.fac is not None and e.fac.cornice > 0.05:
                    top = e.fac.ztop(float(((e.p + e.q) / 2 - e.fac.a) @ e.fac.t)) + 0.05
                    if e.wide and max(e.z) > top:  # débord écrit, plus long que la corniche : il ne la franchit qu'à son nez
                        top = max(e.z) - (max(e.z) - top) * e.off / max(e.fac.cornice, 0.05)
                    if top - max(e.z) < 0.6:
                        e.zeg = [max(v, top) for v in e.zeg]
    # Une gouttière est de niveau, même sous un versant un peu biais par rapport au mur : le débord rattrape l'écart.
    for c in runs(edges, lambda e: e.kind == "egout"):
        z, L = [v for e in c for v in e.zeg], sum(e.L for e in c)
        if 0.01 < max(z) - min(z) < min(0.9, 0.12 * L):
            for e in c:
                e.zeg = [min(z), min(z)]

    def following(e):
        c = [f for f in start.get(tuple(np.round(e.q, 3)), []) if f is not e]
        if not c:
            return None
        back = math.atan2(*(e.p - e.q)[::-1])
        return min(c, key=lambda f: (back - math.atan2(*(f.q - f.p)[::-1])) % (2 * math.pi) or 9)
    for e in edges:
        if e.kind not in BORDER:
            continue
        f = following(e)
        o1 = e.q + e.n * e.off
        z1 = e.zeg[1] if e.kind == "egout" else e.z[1] + float(e.grad @ (e.n * e.off))
        if f is None or f.kind not in BORDER:
            e.out[1], e.zout[1] = o1, z1
            continue
        cr = float(e.t[0] * f.t[1] - e.t[1] * f.t[0])
        o2 = f.p + f.n * f.off
        z2 = f.zeg[0] if f.kind == "egout" else f.z[0] + float(f.grad @ (f.n * f.off))
        if abs(cr) < 0.2:
            if abs(e.off - f.off) < 0.03 or np.hypot(*(o1 - o2)) < 0.05:
                e.out[1] = f.out[0] = (o1 + o2) / 2
                e.cap[1] = f.cap[0] = False
                z = (z1 + z2) / 2 if abs(z1 - z2) < 0.25 else None
                e.zout[1], f.zout[0] = (z, z) if z is not None else (z1, z2)
            else:
                e.out[1], f.out[0], e.zout[1], f.zout[0] = o1, o2, z1, z2
            continue
        x = np.linalg.solve(np.array([e.n, f.n]), np.array([e.off, f.off]))
        lim = 1.9 * max(e.off, f.off, 0.02)
        L = np.hypot(*x)
        x = x * min(1, lim / max(L, 1e-9))
        Q = e.q + x
        e.out[1] = f.out[0] = Q
        e.cap[1] = f.cap[0] = False
        zq = [z for k, z in ((e.kind, z1), (f.kind, z2)) if k == "egout"]
        if zq and max(zq) - min(zq) < 0.3:
            z = float(np.mean(zq))
            e.zout[1] = f.zout[0] = z
        elif zq:
            e.zout[1], f.zout[0] = z1, z2
        else:
            e.zout[1] = e.z[1] + float(e.grad @ x)
            f.zout[0] = f.z[0] + float(f.grad @ x)
    for e in edges:
        if e.kind in BORDER and e.out[0] is None:
            e.out[0] = e.p + e.n * e.off
            e.zout[0] = e.zeg[0] if e.kind == "egout" else e.z[0] + float(e.grad @ (e.n * e.off))


def bow(edges):
    """Devant un mur arrondi, l'égout suit l'arc et non les facettes de la maquette : chaque bord y est recoupé en petits morceaux."""
    out = []
    for e in edges:
        f = e.fac
        if e.kind != "egout" or e.other >= 0 or f is None or not f.round or f.cheneau:
            out.append(e)
            continue
        rim, u = max(e.off - f.offset(e), 0.02), np.array([(e.p - f.a) @ f.t, (e.q - f.a) @ f.t])
        k = max(2, math.ceil(e.L / 0.35))
        s = np.linspace(0, 1, k + 1)
        U = u[0] + (u[1] - u[0]) * s
        lo, hi = np.clip(U - 0.05, 0, f.L), np.clip(U + 0.05, 0, f.L)
        slope = (f.bulge(hi) - f.bulge(lo)) / np.maximum(hi - lo, 1e-6)
        N = f.n - f.t * slope[:, None]
        N /= np.hypot(*N.T)[:, None]
        O = f.a + f.t * U[:, None] + f.n * f.bulge(U)[:, None] + N * rim
        z = np.interp(s, [0, 1], e.zout)
        for i, (c, end) in enumerate(((e.p, "q"), (e.q, "p"))):  # raccord avec l'égout voisin
            g = next((g for g in edges if g.kind == "egout" and g.other < 0 and g.fac is not f and np.hypot(*(getattr(g, end) - c)) < 0.01), None)
            if g is None:
                continue
            if g.n @ N[-i] > 0.9:
                O[-i] = (O[-i] + c + g.n * g.off) / 2
            else:
                x = np.linalg.lstsq(np.array([N[-i], g.n]), np.array([N[-i] @ (O[-i] - c), g.off]), rcond=None)[0]
                O[-i] = c + x * min(1, 1.9 * max(rim, g.off) / max(np.hypot(*x), 1e-9))
            g.out[1 - i], e.cap[i], g.cap[1 - i] = O[-i], False, False
            if abs(z[-i] - g.zout[1 - i]) < 0.3:
                z[-i] = g.zout[1 - i] = (z[-i] + g.zout[1 - i]) / 2
        P, zi = e.p + (e.q - e.p) * s[:, None], np.interp(s, [0, 1], e.z)
        for j in range(k):
            g = copy.copy(e)
            g.p, g.q, g.z, g.out, g.zout = P[j], P[j + 1], (zi[j], zi[j + 1]), [O[j], O[j + 1]], [float(z[j]), float(z[j + 1])]
            g.off, g.bowed = max(float(((O[j] + O[j + 1] - P[j] - P[j + 1]) / 2) @ e.n), 0.02), f
            g.cap = [e.cap[0] and j == 0, e.cap[1] and j == k - 1]
            out.append(g)
    return out


def overhangs(edges, r, debord, soft=None):
    """Bas du haut du toit au-dessus d'un brisis, en débord de `debord` mètres : bords à habiller comme un égout."""
    out = []
    for e in edges if debord else ():
        if e.kind == "bris" and e.slope <= 1.35 < r.planes[r.cells[e.other][1]].slope:
            e = copy.copy(e)
            for f in edges:  # jusqu'au bord des rives
                if f.kind == "rive" and f.other < 0 and f.off > 0.015 and abs(float(f.n @ e.t)) > 0.9:
                    if min(np.hypot(*(f.p - e.p)), np.hypot(*(f.q - e.p))) < 0.01 and f.n @ e.t < 0:
                        e.p = e.p - e.t * f.off
                    elif min(np.hypot(*(f.p - e.q)), np.hypot(*(f.q - e.q))) < 0.01 and f.n @ e.t > 0:
                        e.q = e.q + e.t * f.off
            e.kind, e.off, e.other, e.fac, e.straight, e.cap = "egout", float(debord), -1, None, True, [True, True]
            out.append(e)
    eaves(out, soft)
    return out


def runs(edges, pick, dev=0.02):
    """Chaînes de bords alignés consécutifs satisfaisant pick, pour des murs et profils continus."""
    todo = [e for e in edges if pick(e)]
    start, end = {}, {}
    for e in todo:
        start.setdefault(tuple(np.round(e.p, 3)), []).append(e)
        end.setdefault(tuple(np.round(e.q, 3)), []).append(e)
    seen, out = set(), []
    ali = lambda a, b: float(a.t @ b.t) > 0.985

    def follow(c):
        a, t = c[0].p, c[0].t if c[0].L > 0.5 else (c[-1].q - c[0].p) / np.hypot(*(c[-1].q - c[0].p))
        for f in start.get(tuple(np.round(c[-1].q, 3)), []):
            if id(f) not in seen and ali(c[-1], f):
                pts = np.array([x.q for x in c])
                t = (f.q - a) / np.hypot(*(f.q - a))
                if np.abs((pts - a) @ np.array([-t[1], t[0]])).max() < dev:
                    return f
    heads = [e for e in todo if not any(ali(h, e) for h in end.get(tuple(np.round(e.p, 3)), []) if h is not e)]
    for e in heads + todo:
        if id(e) in seen:
            continue
        c = [e]
        seen.add(id(e))
        while (f := follow(c)) is not None:
            c.append(f)
            seen.add(id(f))
        out.append(c)
    return out


def kinks(chains, dz=0.05):
    """Recoupe des chaînes de bords alignés en plan là où leur pente change : une faîtière droite flotterait au-dessus du toit."""
    out = []
    for c in chains:
        while len(c) > 1:
            s = np.r_[0, np.cumsum([e.L for e in c])]
            z = np.array([max(c[0].z[0], c[0].zo[0]), *(max(e.z[1], e.zo[1]) for e in c)])
            gap = np.abs(z - np.interp(s, s[[0, -1]], z[[0, -1]]))
            k = int(gap.argmax())
            if gap[k] <= dz:
                break
            out += kinks([c[:k]], dz)
            c = c[k:]
        out.append(c)
    return out


def facing(m, pts, n, mat, tint, lm=False):
    """Petit polygone plan tourné vers n."""
    pts = np.array(pts, "f8")
    if face_normal(pts)[0] @ np.asarray(n) < 0:
        pts = pts[::-1]
    m.poly(pts, mat, tint, lm=lm)


def p3(p, z):
    return np.array([p[0], p[1], z])


SOFFIT = "#d9d0bd"
WOOD_DARK = "#6b5342"


def build(m, shell, state, lod=0, context=None):
    """Toit et murs non décrits d'un bâtiment de la maquette.

    context : relevés (Roof) des voisins à l'époque voulue ; par défaut, les mitoyens d'aujourd'hui."""
    state = own(state or {})
    r = tailor(fit(shell), state)
    if state.get("enduit"):  # époque ancienne : la teinte d'aujourd'hui ne remonte pas le temps
        r = copy.copy(r)
        r.walls = repaint(r.walls, state["enduit"])
    if any(x["kind"] == "tourelle" for f in state.get("facades", []) for x in f.get("extras", [])):
        from .turret import clear

        r = clear(copy.deepcopy(r), state)
    if context is None:
        context = neighbours(shell)
    if state.get("ruin"):
        from .param import ruin

        U = unary_union([c for c, _ in r.cells])
        z = [p.z(*c.centroid.coords[0]) for c, k in r.cells for p in [r.planes[k]]]
        return ruin(m, r, state, lod, context, U, float(np.median(z)) if z else r.ground + 6)
    if lod >= 2:
        return simple(m, r, state, shell, context)
    return finish(m, r, state, lod, context)


def own(state):
    """État vu par un volume : les réglages de toit écrits dans sa masse (`mass.comble`) passent avant ceux de `roof`."""
    c = (state.get("mass") or {}).get("comble")
    return {**state, "roof": {**(state.get("roof") or {}), **c}} if c else state


def tailor(r, state):
    """Relevé d'aujourd'hui ramené à un état daté : parties retirées (`mass.sans_cellules`), faîtages changés (`roof.releve`)."""
    gone, spec = (state.get("mass") or {}).get("sans_cellules"), (state.get("roof") or {}).get("releve")
    if gone and r.cells:
        r = without(r, gone)
    if spec is not None and r.cells:
        r = relevel(r, [{"faitage": spec}] if isinstance(spec, (int, float)) else spec)
    return r


def without(r, gone, reach=0.3):
    """Ôte du relevé la cellule sous chaque point [x, y], ou tout ce que couvre un contour [[x, y], ...], avec ce qui y est posé."""
    r, cells = copy.copy(r), list(r.cells)
    for q in gone:
        if isinstance(q[0], (list, tuple)):
            zone = Polygon(q)
            zone = zone if zone.is_valid else zone.buffer(0)
            cells = [(p, k) for g, k in cells for p in polys(g.difference(zone)) if p.area > 0.02]
        elif cells:
            i = min(range(len(cells)), key=lambda i: cells[i][0].distance(Point(q)))
            if cells[i][0].distance(Point(q)) <= reach:
                del cells[i]
    r.cells = partition(cells) if cells else []
    U = unary_union([g for g, _ in r.cells]) if r.cells else Polygon()
    on = lambda p: U.buffer(0.02).covers(Point(p))
    r.dormers = [d for d in r.dormers if on(np.asarray(d["o"]) + 0.3 * np.asarray(d["up"]))]
    r.skylights = [s for s in r.skylights if on(s["o"])]
    r.chimneys = [c for c in r.chimneys if on((c["x"], c["y"]))]
    return r


def slopes_of(r):
    """(versant de chaque cellule, altitude d'égout de chaque versant) : cellules contiguës qui descendent du même côté."""
    E, n = half_edges(r), len(r.cells)
    P, group, low = [r.planes[k] for _, k in r.cells], list(range(n)), {}
    for e in E:
        if e.other >= 0 and np.abs(np.array(e.z) - np.array(e.zo)).max() < 0.15 and min(P[e.cell].slope, P[e.other].slope) > 0.12 and float(P[e.cell].down @ P[e.other].down) > 0.8:
            a, b = group[e.cell], group[e.other]
            group = [a if g == b else g for g in group]
    for e in E:
        if P[e.cell].slope > 0.12 and float(P[e.cell].down @ e.n) > 0.6 and (e.other < 0 or np.mean(e.z) > np.mean(e.zo) + 0.15):
            low.setdefault(group[e.cell], []).append((np.mean(e.z), e.L))
    return group, {g: float(np.average([z for z, _ in v], weights=[l for _, l in v])) for g, v in low.items()}


def relevel(r, spec):
    """Change la hauteur du faîtage d'un toit relevé, chaque versant pivotant autour de son égout.

    spec : [{faitage, x, y, egout}] ; x, y : un point du versant, sinon tous ; egout : son altitude nouvelle si elle change aussi.
    Lucarnes, souches et châssis relevés suivent leur pan."""
    s, n = Souple(r, {}), len(r.cells)
    side, eave = slopes_of(r)
    tops = [float((np.c_[np.asarray(g.exterior.coords)[:-1], np.ones(len(g.exterior.coords) - 1)] @ r.planes[k].abc).max()) for g, k in r.cells]
    turn = {}
    for q in spec:
        if q.get("x") is not None:
            P = Point(q["x"], q["y"])
            i = min(range(n), key=lambda i: r.cells[i][0].distance(P))
            I = [j for j in range(n) if side[j] == side[i] and r.planes[r.cells[j][1]].slope > 0.12]
            top = max((tops[j] for j in I), default=0.0)
        else:
            I, top = [j for j in range(n) if r.planes[r.cells[j][1]].slope > 0.12], None
        for j in I:
            ze, zt = (float(s.ze[j]), float(s.zr[j])) if top is None else (eave.get(side[j], float(s.ze[j])), top)
            if zt - ze > 0.4:
                low = float(q.get("egout", ze))
                k = max((float(q["faitage"]) - low) / (zt - ze), 0.05)
                turn[j] = (round(k, 9), round(low - k * ze, 9))
    if not turn:
        return r
    r, old, made = copy.copy(r), r, {}
    r.planes, r.cells = list(r.planes), list(r.cells)
    for j, (k, c) in turn.items():
        g, i = r.cells[j]
        if (i, k, c) not in made:
            p = copy.copy(old.planes[i])
            p.abc = np.array([p.abc[0] * k, p.abc[1] * k, p.abc[2] * k + c])
            made[i, k, c] = len(r.planes)
            r.planes.append(p)
        r.cells[j] = (g, made[i, k, c])
    # Deux versants voisins qui ne changent pas pareil se rejoignent ailleurs : l'arête commune est retracée.
    seen = set()
    for e in half_edges(old):
        i, j = e.cell, e.other
        if j < 0 or (j, i) in seen or (i, j) in seen or (i not in turn and j not in turn) or np.abs(np.array(e.z) - np.array(e.zo)).max() > 0.12:
            continue
        seen.add((i, j))
        p, q = r.planes[r.cells[i][1]], r.planes[r.cells[j][1]]
        if max(abs(float(p.z(*v)) - float(q.z(*v))) for v in (e.p, e.q)) < np.abs(np.array(e.z) - np.array(e.zo)).max() + 0.05:
            continue
        a, b = old.planes[old.cells[i][1]], old.planes[old.cells[j][1]]
        d = p.abc - q.abc if float((a.abc - b.abc)[:2] @ -e.n) < 0 or float(a.abc[:2] @ -e.n) + float(b.abc[:2] @ e.n) < 0 else q.abc - p.abc
        if np.hypot(*d[:2]) < 1e-6:
            continue
        both, mine = unary_union([r.cells[i][0], r.cells[j][0]]), half_plane(-d[2] * d[:2] / (d[:2] @ d[:2]), d[:2])
        x, y = polys(both.intersection(mine)), polys(both.difference(mine))
        if len(x) == len(y) == 1 and x[0].area > 0.3 * r.cells[i][0].area and y[0].area > 0.3 * r.cells[j][0].area:
            r.cells[i], r.cells[j] = (x[0], r.cells[i][1]), (y[0], r.cells[j][1])
    r.cells = partition(r.cells)

    def moved(o):
        """(pan, écart d'altitude) sous le point o."""
        j = min(range(n), key=lambda j: (old.cells[j][0].distance(Point(o)), j))
        a, i = old.planes[old.cells[j][1]], next((made[q, *turn[j]] for q in (old.cells[j][1],) if j in turn), old.cells[j][1])
        return i, float(r.planes[i].z(*o)) - float(a.z(*o))
    r.dormers, r.chimneys, r.skylights = [dict(d) for d in r.dormers], [dict(c) for c in r.chimneys], [dict(x) for x in r.skylights]
    from .dormers import outline

    for d in r.dormers:
        was, ends = old.planes[d["plane"]].slope, max(outline(d, old.height)["ends"])
        d["plane"], dz = moved(d["o"])
        now = r.planes[d["plane"]].slope
        d.update({k: d[k] + dz for k in ("base", "eave", "ridge")}, slope=min(d["slope"] * now / max(was, 0.1), now - 0.12))
        for _ in range(8):  # près d'un arêtier, la couverture doit encore rejoindre son pan
            if max(outline(d, r.height)["ends"]) < 1.4 * ends + 0.4:
                break
            d["slope"] *= 0.75
    for c in r.chimneys:
        c["plane"], dz = moved((c["x"], c["y"]))
        c["top"] += dz
    for x in r.skylights:
        x["plane"], _ = moved(x["o"])
    return r


def half_plane(c, d):
    """Demi-plan {p : d.(p - c) <= 0}, en grand carré."""
    d = np.asarray(d) / np.hypot(*d)
    t = np.array([-d[1], d[0]]) * 500
    return Polygon([c - t, c + t, c + t - d * 1000, c - t - d * 1000])


def mansard(r, facades, context, spec):
    """Rend au toit le brisis que le LiDAR, vu d'en haut, ne montre pas.

    Quand la façade relevée s'arrête nettement plus bas que le toit mesuré au droit du mur, et que la fiche note un brisis
    ou des lucarnes entre les deux, un pan raide relie l'égout au toit."""
    if not r.cells or not any(f.z1 for f in facades):
        return r
    edges, brisis = half_edges(r), spec.get("brisis") or {}
    classify(edges, r, context, facades)
    runs_ = []
    for f in facades:
        low = [x for x in f.extras if x.get("kind", "").startswith("lucarne") and x["z"] > f.z1 - 0.6]
        if not spec.get("brisis") and not low or f.has("tourelle"):
            continue
        for c in runs(edges, lambda e: e.other < 0 and f.covers(e) > 0.6 and e.kind in ("egout", "plat", "rive") and e.par == 0):
            a, b = c[0].p, c[-1].q
            L = float(np.hypot(*(b - a)))
            if L < 0.5 or r.source in ("param", "libre") and max(e.slope for e in c) > 1.35:  # brisis déjà décrit
                continue
            t = (b - a) / L
            n = np.array([t[1], -t[0]])
            u = float(((a + b) / 2 - f.a) @ f.t)
            z0 = f.ztop(u) + 0.02
            H = sum(np.mean(e.z) * e.L for e in c) / sum(e.L for e in c) - z0
            if not 0.9 < H < 4.5 or not spec.get("brisis") and not any(x["z"] < z0 + H for x in low):
                continue
            w, out = min(max(0.16 * H, 0.26), 0.45), 0.0
            k = (H + 0.6 * w) / w
            if brisis.get("h"):  # cassure à h au-dessus de l'égout : là où le toit mesuré passe à cette altitude
                s = max(float(np.mean([float(r.planes[r.cells[e.cell][1]].abc[:2] @ -n) for e in c])), 0.05)
                w = min(max((float(brisis["h"]) - H) / s, 0.12), 2.5)
                k = (H + s * w) / w
            if brisis.get("avance"):  # pied en avant du mur
                out = float(brisis["avance"]) + sum(f.offset(e) * e.L for e in c) / sum(e.L for e in c)
                k *= w / max(w + out, 0.1)
            runs_.append((a, b, t, n, Plane(np.array([*(-n * k), z0 + k * float(n @ a) + k * out]), "", ""), max(1.6, w + 0.5)))
    if not runs_:
        return r
    import copy

    r = copy.copy(r)
    r.planes, cells, kept = list(r.planes), list(r.cells), []
    base = len(r.planes)
    for a, b, t, n, p, _ in runs_:
        ref = min(cells, key=lambda c: c[0].distance(Point((a + b) / 2)))[1]
        r.planes.append(Plane(p.abc, r.planes[ref].mat, r.planes[ref].tint))
    strips = []
    for i, (a, b, t, n, p, deep) in enumerate(runs_):
        ext = [next((True for j, o in enumerate(runs_) if j != i and np.hypot(*(o[1 - s] - q)) < 0.05), False) for s, q in ((0, a), (1, b))]
        A, B = a - t * (1.0 if ext[0] else 0), b + t * (1.0 if ext[1] else 0)
        strips.append(Polygon([A + n * 0.05, B + n * 0.05, B - n * deep, A - n * deep]))
    for g, k in cells:
        rest = g
        for i, (a, b, t, n, p, _) in enumerate(runs_):
            if not strips[i].intersects(g):
                continue
            q = strips[i].intersection(g)
            for j, o in [(-1, r.planes[k])] + [(j, x[4]) for j, x in enumerate(runs_) if j != i and strips[j].intersects(strips[i])]:
                d = p.abc - o.abc  # côté où ce brisis est le plus bas : d.(x, y, 1) < 0
                if np.hypot(*d[:2]) > 1e-9:
                    low = half_plane(-d[2] * d[:2] / (d[:2] @ d[:2]), -d[:2])
                    q = q.difference(low if j < 0 else low.intersection(strips[j]))
                elif d[2] > 0:
                    q = Polygon() if j < 0 else q.difference(strips[j])
            for x in polys(q):
                if x.area > 0.01:
                    kept.append((x, base + i))
                    rest = rest.difference(x)
        kept += [(x, k) for x in polys(rest) if x.area > 0.004]
    r.cells = partition(kept)
    r.info = {**r.info, "brisis": len(runs_)}
    return r


def paint(r, spec):
    """Applique la matière et la couleur imposées par la fiche."""
    if not spec:
        return r
    import copy

    r = copy.copy(r)
    r.planes = [copy.copy(p) for p in r.planes]
    r.dormers = [dict(d) for d in r.dormers]
    mans = any(p.slope > 1.35 for p in r.planes) and any(0.12 < p.slope <= 1.35 for p in r.planes)
    old = {}
    for p in r.planes:
        if p.fixed:
            continue
        s = spec
        if mans and p.slope > 1.35 and spec.get("brisis"):
            s = {**spec, **spec["brisis"]}
        pitched = s.get("material") not in ("bitume", "gravier", "vegetal")
        if (p.slope > 0.12) != pitched and s.get("material") and p.slope < 0.12:
            continue
        old[p.tint] = p
        if s.get("material"):
            if s["material"] != p.mat and not s.get("color"):
                p.tint = tuple(srgb(np.array(TYPICAL.get(s["material"], TYPICAL["zinc"]))))
            p.mat = s["material"]
        if s.get("color"):
            p.tint = hexcolor(s["color"])
    for d in r.dormers:
        if d["mat"].startswith("tuile") or d["mat"] == "ardoise":
            d["mat"], d["tint"] = r.planes[d["plane"]].mat, r.planes[d["plane"]].tint
    if spec.get("chimneys") is not None:
        r.chimneys = []
        for c in spec["chimneys"]:
            a = math.radians(c.get("dir", 0))
            mat = c.get("material", "brique")
            r.chimneys.append(dict(c, d=np.array([math.sin(a), math.cos(a)]), kind="souche", mat=mat,
                                   tint="#94604c" if mat == "brique" else "#b5ada0"))
    return r


def strays(r, state, facades, done):
    """Façades d'un autre volume dont une lucarne n'a trouvé place nulle part : un volume ajouté peut la porter."""
    added = state.get("extra_masses") or []
    i = next((i for i, x in enumerate(added) if x is state.get("mass")), None)
    if i is None:
        return []
    from .dormers import FRONTED
    from .param import fit as survey_

    own = {id(f.src) for f in facades}
    left = [f for f in state.get("facades") or [] if id(f) not in own and any(x.get("kind") in FRONTED and id(x) not in done for x in f.get("extras") or [])]
    if left:  # un volume suivant qui longe la façade passe avant
        later = {id(f.src) for x in added[i + 1:] for f in own_facades(survey_(state, x), state)}
        left = [f for f in left if id(f) not in later]
    return [Covered(f) for f in left]


def placed(m, state):
    """Lucarnes déjà posées sur le bâtiment en cours ; le volume principal, construit le premier, repart de zéro."""
    if not any(x is state.get("mass") for x in state.get("extra_masses") or ()) or getattr(m, "lucarnes", None) is None:
        m.lucarnes = set()
    return m.lucarnes


def prepare(r, state, context, lod, done=None):
    """Relevé complété par la fiche, façades qui le longent, et déformation d'un vieux comble."""
    from . import dormers as D

    spec, old = state.get("roof") or {}, wear(state)
    facades = own_facades(r, state)
    r = paint(mansard(r, facades, context, spec), spec)
    if not r.cells:
        return r, facades, None
    s = souple(r, old, lod)
    if spec.get("chassis") is False or (state.get("to") or 9999) <= 1970:  # châssis relevés sur la photo d'aujourd'hui
        r = copy.copy(r)
        r.skylights = []
    done = set() if done is None else done
    r = copy.copy(r)
    r.avance = float((spec.get("brisis") or {}).get("avance") or 0)
    r = D.recorded(D.listed(r, spec.get("dormers")), facades, strays(r, state, facades, done), done)
    r = weather(r, Style(old, spec), spec)
    if s is not None:
        r = copy.copy(r)
        r.info = {**r.info, "souple": s}
        if r.dormers:
            O = [d["o"] for d in r.dormers]
            dz = high = s.at(O)
            if s.creux or s.coyau:  # le pied du pan descend ; le haut d'une lucarne relevée sur photo garde son altitude
                q = copy.copy(s)
                q.creux, q.coyau = 0.0, {}
                high = q.at(O)
            L = []
            for d, a, b in zip(r.dormers, dz, high):
                d = dict(d)
                if d.get("sans_d") and b - a > 0.02:  # la fiche ne donne pas de retrait : reculée jusqu'où le toit creusé atteint son altitude
                    o = d["o"] + d["up"] * np.arange(0.05, 1.6, 0.05)[:, None]
                    i = np.flatnonzero(s.height(*o.T) >= d["base"] + b)
                    if len(i) and shapely.covers(r.cells[int(s.cell(s.onto(np.r_[d["o"], 1e3][None]))[0])][0].buffer(0.02), shapely.Point(o[i[0]])):
                        d["o"], a = o[i[0]], float(s.height(*o[i[0]])) - d["base"]
                        d["v0"] = float(d["o"] @ d["up"])
                L.append({**d, "base": d["base"] + float(a), **{k: d[k] + float(b if d.get("cote") else a) for k in ("eave", "ridge")}})
            r.dormers = L
    if len(r.dormers) > 1:
        r = copy.copy(r)
        r.dormers = D.tuck(r.dormers, s.height if s is not None else r.height, r.planes)
    return r, facades, s


def finish(m, r, state, lod=0, context=()):
    """Habille un relevé : couverture, débords, zinguerie, lucarnes, souches et murs."""
    from . import dormers as D

    spec = state.get("roof") or {}
    st = Style(wear(state), spec)
    old = getattr(m, "etat", None) or {}
    sol = old["sol"] if old.get("bati") == m.bati and "sol" in old else min([r.ground, *(f["z0"] for f in state.get("facades") or [] if "z0" in f)])
    # Lu par le module des façades. sol : pied du volume principal, ou des façades quand il est posé sur des étages décrits à part.
    m.etat = {"bati": m.bati, "zinc": gutter_tint(state), "actuel": state.get("to") is None, "sol": float(sol)}
    r, facades, soft = prepare(r, state, context, lod, placed(m, state))
    if not r.cells:
        explicit(m, r, lod)
        return r
    i0, height = len(m.P), soft.height if soft else r.height
    edges = half_edges(r)
    classify(edges, r, context, facades)
    parapet_edges(edges, r)
    if spec.get("acrotere"):
        for e in edges:
            if e.kind == "plat" and e.other < 0 and not e.par:
                e.par, e.kind, e.off, e.coping = float(spec["acrotere"].get("h", 0.4)), "mitoyen", 0.0, hexcolor(spec["acrotere"].get("color", "#b9b4a8"))
    st.fit(edges)
    eaves(edges, soft)
    whole, edges = edges, bow(edges)
    caps = overhangs(edges, r, (spec.get("brisis") or {}).get("debord"), soft)
    wood = hexcolor(spec["dormer_color"]) if spec.get("dormer_color") else D.WOOD
    dark = hexcolor(WOOD_DARK)

    # Lucarnes, souches et châssis : emprises à ôter de la couverture.
    cuts, geos = [], []
    for d in r.dormers:
        geo = D.outline(d, height, soft is not None)
        geos.append(geo)
        c = Polygon(geo["cut"]).buffer(-0.04)
        cuts += polys(c)
        if r.planes[d["plane"]].slope > 1.35:  # sur un brisis, ces 4 cm laisseraient 30 cm de tuiles derrière la vitre
            cuts.append(Polygon([geo["at"](u, v) for u, v in ((0.04 - geo["hw"], -0.01), (geo["hw"] - 0.04, -0.01), (geo["hw"] - 0.04, 0.06), (0.04 - geo["hw"], 0.06))]))
            if r.planes[d["plane"]].mat.startswith("tuile"):  # l'épaisseur des tuiles monte devant le pied de la lucarne
                d["appui"] = min(0.022 * r.planes[d["plane"]].slope, 0.18)
    for c in r.chimneys:
        d = np.asarray(c["d"])
        e = np.array([d[1], -d[0]])
        o = np.array([c["x"], c["y"]])
        cuts += polys(Polygon([o + e * a * c["w"] / 2 + d * b * c["l"] / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).buffer(-0.04))
    clear = unary_union(cuts) if cuts else None
    cuts += kick(edges + caps, r)
    cut, redone, green = unary_union(cuts) if cuts else None, [], canopies(r, state) if st.old and lod < 2 else ()
    for g, k in r.cells:
        p = r.planes[k]
        g2 = g if cut is None or not g.intersects(cut) else g.difference(cut)
        for q, tint in repairs(p, g2, st, lod):
            lift(m, q, p, p.mat, tint)
            redone.append(q)
            g2 = g2.difference(q)
        for q, tint in moss(p, g2, st, lod, green):
            lift(m, q, p, p.mat, tint)
            redone.append(q)
            g2 = g2.difference(q)
        n = len(m.N)
        lift(m, g2, p, p.mat, p.tint)
        if p.smooth:
            soften(m, n, r)

    around = Around(r, context)
    border(m, r, edges + caps, lod, dark, st)
    joints(m, r, edges, around)
    ridges(m, r, [e for e in edges if e.kind != "bris"] if caps else edges, lod, st.old)
    if lod == 0:
        flashings(m, r, edges, st.old)
        if st.old:
            old_tiles(m, r, edges + caps, unary_union(cuts + redone), st)
    explicit(m, r, lod)
    for s in r.skylights:
        D.build_skylight(m, s, r.planes[s["plane"]], lod)
    if facades:
        close_facades(m, r, facades, state, lod, soft)
    if soft:
        soft.apply(m, i0, (0.005, 0.015)[min(lod, 1)] * min(max(soft.U.area / 250, 1), 3))  # grand toit : pas plus fin que nécessaire
    if lod == 0:
        i0 = len(m.P)
        snow_guards(m, r, [e for e in edges if e.other < 0 and np.mean(e.z) > r.ground + 4 and spec.get("snow_guard") or e.fac is not None and e.fac.has("garde_neige")], clear)
        if st.gutter:
            gutters(m, r, edges, r.ground, m.etat["zinc"], spec.get("gutter") != "sans_descente")
            cheneaux(m, edges, m.etat["zinc"])
        if soft:  # une gouttière fléchit, mais n'ondule pas
            soft.apply(m, i0, 0.03)
    walls(m, r, whole, facades, context, lod, soft)

    for d, geo in zip(r.dormers, geos):
        cheek = d.get("cheek")
        if cheek is None and r.planes[d["plane"]].mat == "ardoise":
            cheek = ("ardoise", r.planes[d["plane"]].tint)
        if cheek is None and d["mat"].startswith("tuile"):
            cheek = (("enduit_ancien", wall_tint(r, d["o"], d["o"] + d["t"])) if d["w"] > 2.4 else (d["mat"], d["tint"]))
        D.build_dormer(m, d, geo, height, d.get("front") or wood, lod, cheek)
    for c in r.chimneys:
        D.build_chimney(m, c, height, lod)
    for f in facades:
        x = f.has("clocheton")
        if x and lod < 2:
            D.build_belfry(m, r, f, x, lod)
    return r


def soften(m, first, r):
    """Éclairage continu d'une surface courbe : aux sommets communs des facettes `lisse`, la moyenne de leurs normales."""
    G = [(g, np.array([-p.abc[0], -p.abc[1], 1.0]) * p.nz) for g, k in r.cells for p in [r.planes[k]] if p.smooth]
    tree = shapely.STRtree([g for g, _ in G])
    for j in range(first, len(m.N)):
        P = m.P[j].reshape(-1, 3)
        i, c = tree.query(shapely.points(P[:, :2]), predicate="dwithin", distance=0.005)
        N = np.zeros((len(P), 3))
        np.add.at(N, i, np.array([n for _, n in G])[c])
        l = np.linalg.norm(N, axis=1)
        m.N[j] = np.where(l[:, None] > 1e-6, N / np.maximum(l, 1e-6)[:, None], m.N[j].reshape(-1, 3)).reshape(m.N[j].shape)


def parapet_edges(edges, r):
    stones = r.info.get("coping") or []
    for j, (a, b, h) in enumerate(r.info.get("parapets", [])):
        a, b = np.array(a), np.array(b)
        L = np.hypot(*(b - a))
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        on = [e for e in edges if e.other < 0 and float(e.t @ t) > 0.99 and e.kind not in ("egout", "solin")
              and max(abs((e.p - a) @ n), abs((e.q - a) @ n)) < 0.12 and 0 <= ((e.p + e.q) / 2 - a) @ t <= L]
        size = {}
        for e in on:
            size[e.cell] = size.get(e.cell, 0) + e.L
        for e in on:
            if size[e.cell] > min(0.7, 0.9 * max(size.values())):  # pas de retour de 40 cm au-delà du faîtage
                e.par, e.kind, e.off, e.coping = h, "mitoyen", 0.0, stones[j] if j < len(stones) else None


def border(m, r, edges, lod, dark, st):
    """Débords : bande de couverture, chant et sous-face."""
    for e in verges(edges, r):
        if e.kind == "plat" and e.other < 0 and e.par == 0 and lod == 0 and st.strip:  # bandeau de zinc
            n, h = p3(e.n, 0), 0.07
            a, b = p3(e.p, e.z[0]), p3(e.q, e.z[1])
            up = np.array([0, 0, h])
            o, i = n * 0.03, -n * 0.16
            m.quad(a + o - up, b + o - up, b + o + up, a + o + up, "zinc", "#8f979c")
            m.quad(a + o + up, b + o + up, b + i + up, a + i + up, "zinc", "#8f979c")
            m.quad(b + i, a + i, a + i + up, b + i + up, "zinc", "#8f979c")
            continue
        if e.kind not in BORDER or e.off < 0.015 or e.kind == "plat":
            continue
        k = r.cells[e.cell][1]
        p = r.planes[k]
        A, B, QA, QB = e.band
        t = np.array([-p.down[1], p.down[0]])
        if e.inn is not None:
            A, B = p3(e.p, max(A[2], QA[2] + 0.12)), p3(e.q, max(B[2], QB[2] + 0.12))
            quad_uv(m, (A, B, e.inn[1], e.inn[0]), t, p, p.mat, p.tint, True)
        quad_uv(m, (A, QA, QB, B), t, p, p.mat, p.tint, True)
        if lod:
            if lod == 1:
                fringe(m, r, e, p, dark, st)
            continue
        box_ = e.kind == "egout" and e.fac is not None and e.fac.cheneau
        th, tile = 0.06 if box_ else 0.13 if e.kind == "egout" else 0.15, 0.035
        dz = lambda v: np.array([0, 0, v])
        m.quad(QA - dz(tile), QB - dz(tile), QB, QA, p.mat if p.mat != "verre" else "zinc", tuple(np.array(p.tint) * 0.85))
        if st.old and e.kind == "egout" and not (e.straight and e.slope > 1.35) and not (e.fac is not None and e.fac.cornice > 0.15):
            open_eave(m, e, A, B, QA, QB, tile)
            continue
        if st.rive == "maconnee" and e.kind == "rive" and p.mat.startswith("tuile"):
            mortar_verge(m, r, e, A, B, QA, QB, tile)
            continue
        board, bm = SOFFIT if e.kind == "egout" else dark, "bois_peint"
        if box_ or e.kind == "rive" and p.mat in ("ardoise", "zinc", "bitume", "bac_acier"):
            board, bm = "#8b9091", "zinc"
        zr = e.fac.has("rive_zinc") if e.fac is not None and e.kind == "rive" else None
        if zr:
            board, bm = zr.get("color", "#8f979c"), "zinc"
        m.quad(QA - dz(th), QB - dz(th), QB - dz(tile), QA - dz(tile), bm, board)
        sa, sb = (QA[2] - th, QB[2] - th) if e.kind == "egout" else (A[2] - th, B[2] - th)
        if not (e.fac is not None and e.kind == "egout" and e.fac.cornice > 0.15):
            m.quad(p3(A, sa), p3(B, sb), QB - dz(th), QA - dz(th), "bois_peint", board)
            if e.kind == "egout" and e.other < 0 and e.fac is None and e.L > 0.8:  # chevrons apparents côté cour
                n = max(1, int(e.L / 0.75))
                for i in range(n):
                    c = e.p + e.t * e.L * (i + 0.5) / n
                    w = e.off - 0.05
                    z = sa + (sb - sa) * (i + 0.5) / n
                    m.box(p3(c - e.t * 0.04 + e.n * w, z - 0.09), p3(e.t * 0.08, 0), p3(-e.n * w, 0), (0, 0, 0.088), "bois_peint", dark, "YZ")
        for i, (a, q, s) in enumerate(((A, QA, -1), (B, QB, 1))):
            if e.cap[i]:
                zb = q[2] - th if e.kind == "egout" else a[2] - th
                side = ("enduit_ancien", wall_tint(r, e.p, e.q)) if e.straight and e.slope > 1.35 else ("bois_peint", board)  # joue d'un brisis avancé
                facing(m, [a, q, q - dz(th), p3(a, zb)], p3(e.t * s, 0), *side)


def kick(edges, r):
    """Coyaux qui rattrapent une corniche plus haute que le pan : prolonge chacun jusqu'à son pied sur le pan (`e.inn`). Rend la bande de pan qu'ils recouvrent."""
    start, hidden = {}, []
    for e in edges:
        e.inn = None
        p = r.planes[r.cells[e.cell][1]]
        if e.kind != "egout" or e.off < 0.015 or p.slope <= 0.5:
            continue
        A, B, QA, QB = e.band
        if max(QA[2] - A[2], QB[2] - B[2]) > -0.05:
            zi = np.array([max(A[2], QA[2] + 0.12), max(B[2], QB[2] + 0.12)])
            x = np.clip((zi - [A[2], B[2]]) / (p.slope - 0.3), 0.0, 2.5)
            e.inn = [p3(q - e.n * d, z + d * p.slope * max(float(p.down @ e.n), 0.5) + 0.004) for q, d, z in ((e.p, x[0], A[2]), (e.q, x[1], B[2]))]
            start[tuple(np.round(e.p, 3)), r.cells[e.cell][1]] = e
    for e in edges:
        f = start.get((tuple(np.round(e.q, 3)), r.cells[e.cell][1])) if e.inn is not None else None
        if f is not None and f is not e and float(e.t @ f.t) > 0.7:  # mur plié ou arrondi sous un même pan : pas de fente entre deux coyaux
            c = (e.inn[1][:2] + f.inn[0][:2]) / 2
            e.inn[1] = f.inn[0] = p3(c, float(r.planes[r.cells[e.cell][1]].z(*c)) + 0.004)
    foot = {}
    for e in edges:
        if e.inn is not None:
            for i, c in enumerate((e.p, e.q)):
                foot[tuple(np.round(c, 3)), e.cell, i] = p3(c, max(e.band[i][2], e.band[i + 2][2] + 0.12)), e.inn[i]
    for e in edges:  # une rive tourne dans le sens du contour : son bout q touche le début d'un égout
        if e.kind == "rive":
            e.knee = [None, None]
            ends = [foot.get((tuple(np.round(c, 3)), e.cell, 1 - i), (None, None)) for i, c in enumerate((e.p, e.q))]
            if e.L < 0.5 and all(x[1] is not None for x in ends):  # petit décrochement entre deux coyaux
                e.inn = [x[1] for x in ends]
                continue
            for i, (c, s) in enumerate(((e.p, 1), (e.q, -1))):
                corner, top = ends[i]
                d = 0.0 if top is None else float((top[:2] - c) @ e.t) * s
                if 0.05 < d < 0.8 * e.L:
                    x = c + e.t * s * d
                    e.knee[i] = corner, p3(x, float(r.planes[r.cells[e.cell][1]].z(*x)) + 0.004)
    for e in edges:
        if e.inn is not None:
            g = Polygon([e.p, e.q, e.inn[1][:2], e.inn[0][:2]])
            hidden += polys((g if g.is_valid else g.buffer(0)).difference(LineString([e.inn[0][:2], e.inn[1][:2]]).buffer(0.02)))
    return hidden


def fringe(m, r, e, p, dark, st):
    """Chant et dessous d'un débord, vus de loin : sans eux, on voit d'en bas l'envers des tuiles, ou le ciel au travers."""
    A, B, QA, QB = e.band
    up, tile = np.array([0, 0, 1.0]), 0.035
    old = st.old and e.kind == "egout" and not (e.straight and e.slope > 1.35) and not (e.fac is not None and e.fac.cornice > 0.15)
    if old:
        th, mat, col = tile + 0.028, "bois_brut", hexcolor("#7c6a56")
    elif st.rive == "maconnee" and e.kind == "rive" and p.mat.startswith("tuile"):
        wall = hexcolor(e.fac.color) if e.fac is not None else wall_tint(r, e.p, e.q)
        th, mat, col = tile + 0.06, "enduit_ancien", np.array(wall) * 0.55 + np.array([0.73, 0.69, 0.61]) * 0.45
    else:
        box_ = e.kind == "egout" and e.fac is not None and e.fac.cheneau
        zr = e.fac.has("rive_zinc") if e.fac is not None and e.kind == "rive" else None
        th = 0.06 if box_ else 0.13 if e.kind == "egout" else 0.15
        metal = box_ or zr or e.kind == "rive" and p.mat in ("ardoise", "zinc", "bitume", "bac_acier")
        mat, col = ("zinc", hexcolor((zr or {}).get("color", "#8b9091"))) if metal else ("bois_peint", hexcolor(SOFFIT) if e.kind == "egout" else dark)
    k = tile / th  # part du chant tenue par les tuiles
    face = ("zinc", hexcolor(m.etat["zinc"])) if st.gutter and e.kind == "egout" and e.off > 0.15 else (mat, col)  # la gouttière cache la planche
    m.quad(QA - up * th, QB - up * th, QB, QA, face[0], tuple(np.array(p.tint) * 0.85 * k + np.array(face[1]) * (1 - k)))
    if e.off > 0.3 and not (e.fac is not None and e.kind == "egout" and e.fac.cornice > 0.15):
        flat = not old and e.kind == "egout"  # caisson de niveau, sinon dessous rampant
        a, b = (p3(e.p, QA[2] - th), p3(e.q, QB[2] - th)) if flat else (A - up * th, B - up * th)
        m.quad(a, b, QB - up * th, QA - up * th, mat, tuple(col))


def open_eave(m, e, A, B, QA, QB, tile):
    """Égout ouvert : voliges rampantes sur chevrons apparents, sans planche de rive ni caisson."""
    lo, up = tile + 0.028, np.array([0, 0, 1.0])
    m.quad(QA - up * lo, QB - up * lo, QB - up * tile, QA - up * tile, "bois_brut", "#6b5a49")
    m.quad(A - up * lo, B - up * lo, QB - up * lo, QA - up * lo, "bois_brut", "#7c6a56")
    for i, (a, q, s) in enumerate(((A, QA, -1), (B, QB, 1))):
        if e.cap[i]:
            facing(m, [a, q, q - up * lo, a - up * lo], p3(e.t * s, 0), "bois_brut", "#6b5a49")
    if e.off < 0.16 or e.L < 0.5:
        return
    w, h = e.off - 0.06, 0.105
    n = max(2, int(round(e.L / 0.68)))
    for i in range(n):
        k = (i + 0.35 + 0.3 * math.sin(i * 7.1 + e.p[0]) ** 2) / n
        z0, z1 = A[2] + (B[2] - A[2]) * k - lo, QA[2] + (QB[2] - QA[2]) * k - lo
        z1 = z0 + (z1 - z0) * w / e.off
        c = e.p + e.t * e.L * k
        m.box(p3(c - e.t * 0.045 + e.n * w, z1 - h), p3(e.t * 0.09, 0), p3(-e.n * w, z0 - z1), up * h, "bois_brut", "#5f4f40", "YZ")


def mortar_verge(m, r, e, A, B, QA, QB, tile):
    """Rive de pignon : tuiles en faible saillie, calées au mortier au ras du mur."""
    up, tint = np.array([0, 0, 1.0]), hexcolor(e.fac.color) if e.fac is not None else wall_tint(r, e.p, e.q)
    tint = tuple(np.array(tint) * 0.55 + np.array([0.73, 0.69, 0.61]) * 0.45)
    k, lo = max(1 - 0.045 / max(e.off, 0.05), 0.2), tile + 0.06
    a, b = A + (QA - A) * k, B + (QB - B) * k
    m.quad(a - up * tile, b - up * tile, QB - up * tile, QA - up * tile, "enduit_ancien", tint)
    m.quad(a - up * lo, b - up * lo, b - up * tile, a - up * tile, "enduit_ancien", tint)
    m.quad(A - up * lo, B - up * lo, b - up * lo, a - up * lo, "enduit_ancien", tint)
    for i, (x, y, q, s) in enumerate(((A, a, QA, -1), (B, b, QB, 1))):
        if e.cap[i]:
            facing(m, [x, q, q - up * tile, y - up * tile, y - up * lo, x - up * lo], p3(e.t * s, 0), "enduit_ancien", tint)


# Écaille de la texture tuile_ancienne (toits.py) : largeur, pureau, creux du bout arrondi.
TILE_W, TILE_V, TILE_SAG = 4.08 / 24, 4.08 / 28, 0.030


def scales(m, O, T, S, tint, mat, dy=0.0, yaw=0.0, lift=0.012, length=0.17, cell=None, sides=True, half=False):
    """Écailles posées une à une : O milieu du bout bas, T le long de l'égout, S vers le faîte (vecteurs 3D unitaires).

    dy : glissement vers le bas ; yaw : rotation ; lift : relief du bout ; cell : case (rang, colonne) de la texture."""
    n = len(O)
    if not n:
        return
    full = lambda v: np.broadcast_to(np.asarray(v, "f8"), n).copy()
    dy, yaw, lift, length = full(dy), full(yaw), full(lift), full(length)
    hw = TILE_W / 2 - 0.0025
    x = np.array([-1.0, 1.0]) * hw * 0.6 if half else np.array([-1, -0.5, 0.5, 1.0]) * hw
    R = (hw * hw + TILE_SAG**2) / (2 * TILE_SAG)
    y0 = 0 * x if half else R - np.sqrt(np.maximum(R * R - x * x, 0))
    K = len(x)
    N = np.cross(T, S)
    c, d = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    X, Y = T * c + S * d, S * c - T * d
    bow = 0.005 * (1 - (x / hw) ** 2)
    base = O - S * dy[:, None]
    at = lambda i, y, h: base + X * x[i] + Y * y[:, None] + N * h[:, None]
    lo = np.stack([at(i, full(y0[i]), lift + 0.009 + bow[i]) for i in range(K)], 1)  # bord bas, dessus
    un = np.stack([at(i, full(y0[i]), lift - 0.010 + bow[i]) for i in range(K)], 1)  # bord bas, dessous
    hi = np.stack([at(i, length, full(-0.004)) for i in range(K)], 1)
    row, col = (np.zeros(n), np.arange(n) % 24) if cell is None else cell
    u = ((col + 0.5 + 0.5 * (row % 2)) * TILE_W)[:, None] + x
    v0, v1 = (row * TILE_V)[:, None] + y0, np.repeat((row * TILE_V + np.minimum(length, 0.145))[:, None], K, 1)
    P, U = [], []

    def quad(a, b, c, d, ua, ub, uc, ud):
        P.append(np.stack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 1))
        U.append(np.stack([np.stack([ua, ub, uc], 1), np.stack([ua, uc, ud], 1)], 1))
    q = lambda a, b: np.stack([a, b], -1)
    for i in range(K - 1):
        quad(lo[:, i], lo[:, i + 1], hi[:, i + 1], hi[:, i], q(u[:, i], v0[:, i]), q(u[:, i + 1], v0[:, i + 1]), q(u[:, i + 1], v1[:, i]), q(u[:, i], v1[:, i]))
        e = 0.012  # tranche : teinte prise juste au-dessus du bout
        quad(un[:, i], un[:, i + 1], lo[:, i + 1], lo[:, i], *[q(u[:, j], v0[:, j] + e) for j in (i, i + 1, i + 1, i)])
    if sides:
        for a, b, i in ((lo, hi, 0), (hi, lo, K - 1)):
            w = q(u[:, i], v0[:, i] + 0.04)
            g, h = a[:, i], b[:, i]
            quad(h - N * 0.024, g - N * 0.024, g, h, w, w, w, w)
    P, U = np.stack(P, 1).reshape(n, -1, 3, 3), np.stack(U, 1).reshape(n, -1, 3, 2)
    for key in sorted(set(tint)):
        k = np.array([t == key for t in tint])
        m.tris(P[k].reshape(-1, 3, 3), U[k].reshape(-1, 3, 2), mat, key)


def old_tiles(m, r, edges, cut, st):
    """Relief d'une vieille couverture : bouts d'écailles à l'égout et en rive, tuiles glissées, relevées, remplacées."""
    def h(a, b, s):
        return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233 + s * 37.719) * 43758.5453))[0]

    def shade(p, x):
        """Teinte d'une tuile parmi cinq, pour grouper l'émission."""
        k = np.array([0.84, 0.93, 1.0, 1.07, 1.16])[np.minimum((x * 5).astype(int), 4)]
        return [tuple(np.round(np.clip(np.array(p.tint) * v, 0, 1), 3)) for v in k]
    axes = lambda p: (np.array([-p.down[1], p.down[0], 0.0]), np.array([*(-p.down * p.nz), p.slope * p.nz]))
    for e in verges(edges, r):
        p = r.planes[r.cells[e.cell][1]]
        if p.mat != "tuile_ancienne" or p.slope < 0.3 or e.kind not in ("egout", "rive") or e.off < 0.015 or e.L < 0.3:
            continue
        T, S = axes(p)
        A, B, QA, QB = e.band
        L = float(np.linalg.norm(QB - QA))
        if e.kind == "egout":
            k = max(1, int(L / TILE_W))
            s = (np.arange(k) + 0.5) / k
            O = QA + (QB - QA) * s[:, None]
            up = (A + B - QA - QB) / 2  # le long du débord réel, plus plat que le pan
            up = up - (up @ (QB - QA)) * (QB - QA) / L**2
            if np.linalg.norm(up) < 0.02:
                continue
            up, t = up / np.linalg.norm(up), (QB - QA) / L
            i = np.arange(k)
            scales(m, O, np.tile(t, (k, 1)), np.tile(up, (k, 1)), shade(p, h(O[:, 0], O[:, 1], 2)), p.mat, dy=0.022 + 0.022 * (h(O[:, 0], O[:, 1], 1) - 0.4) * st.age,
                   yaw=(h(i, O[:, 1], 3) - 0.5) * 0.09 * st.age, lift=0.004 + 0.008 * h(i, O[:, 0], 4), cell=(2 * (i % 7), i % 24), sides=False)
        else:
            d = (QB - QA) / L
            if d[2] < 0:
                QA, QB, d = QB, QA, -d
            if d[2] < 0.25:
                continue
            k = max(1, int(L / TILE_V))
            i = np.arange(k)
            N = np.cross(T, S)
            inw = -p3(e.n, 0) + d * float(e.n @ d[:2])
            inw = inw - N * (inw @ N)
            inw /= np.linalg.norm(inw)
            O = QA + d * ((i + 0.1) * TILE_V)[:, None] + inw * (TILE_W * 0.3 - 0.012 + 0.014 * (h(i, QA[0], 5) - 0.5) * st.age)[:, None]
            t = inw if np.cross(inw, d) @ N > 0 else -inw
            scales(m, O, np.tile(t, (k, 1)), np.tile(d, (k, 1)), shade(p, h(i, QA[1], 6)), p.mat, lift=0.003 + 0.006 * h(i, QA[0], 7), cell=(i % 28, i % 24), half=True)
    room, whole = 260, sum(g.area for g, k in r.cells if r.planes[k].mat == "tuile_ancienne")
    for j, (g, k) in enumerate(r.cells):
        p = r.planes[k]
        if p.mat != "tuile_ancienne" or p.slope < 0.3 or g.area < 3:
            continue
        T, S = axes(p)
        q = g.difference(cut).buffer(-0.16) if cut is not None and g.intersects(cut) else g.buffer(-0.16)
        if q.is_empty:
            continue
        c = np.asarray(g.exterior.coords)
        u, v = c @ T[:2], -(c @ p.down) / p.nz
        rr, cc = np.meshgrid(np.arange(math.floor(v.min() / TILE_V), math.ceil(v.max() / TILE_V)), np.arange(math.floor(u.min() / TILE_W) - 1, math.ceil(u.max() / TILE_W)))
        rr, cc = rr.ravel(), cc.ravel()
        x = h(rr + 0.0, cc + 0.0, j + 1)
        most = room * g.area / whole / (g.area / p.nz / (TILE_W * TILE_V))  # part des tuiles modelées une à une, au plus
        lim = np.cumsum(np.array([0.010, 0.020, 0.010]) * st.age)  # glissées, relevées, remplacées
        lim *= min(1.0, most / (lim[-1] + 0.055 * north(p) * st.age))
        o = x < lim[2]
        rr, cc, x = rr[o], cc[o], x[o]
        xy = T[:2] * ((cc + 0.5 + 0.5 * (rr % 2)) * TILE_W)[:, None] - p.down * (rr * TILE_V * p.nz)[:, None]
        o = shapely.contains_xy(q, xy[:, 0], xy[:, 1])
        rr, cc, x, xy = (y[o] for y in (rr, cc, x, xy))
        if not len(x):
            continue
        what = np.searchsorted(lim, x)
        a, b = h(xy[:, 0], xy[:, 1], 1), h(xy[:, 0], xy[:, 1], 2)
        O = np.c_[xy, p.z(xy[:, 0], xy[:, 1])]
        base = np.array(p.tint)
        col = [base * (0.9 + 0.25 * f) if w < 2 else np.clip(base * ((1.14, 0.98, 0.90) if f < 0.5 else (0.74, 0.72, 0.74)), 0, 1)
               for w, f in zip(what, np.round(a * 4) / 4)]
        dy, yaw = np.where(what == 0, 0.03 + 0.07 * a, 0.004 * a), (b - 0.5) * np.where(what == 0, 0.22, np.where(what == 1, 0.10, 0.03))
        lift, length = np.where(what == 1, 0.008 + 0.011 * a, np.where(what == 0, 0.004, 0.001)), np.where(what == 0, 0.20, 0.155)
        for i, sides in ((np.flatnonzero(what < 2), True), (np.flatnonzero(what >= 2), False)):
            n = len(i)
            scales(m, O[i], np.tile(T, (n, 1)), np.tile(S, (n, 1)), [tuple(np.round(col[j], 3)) for j in i], p.mat, dy=dy[i], yaw=yaw[i], lift=lift[i], length=length[i],
                   cell=(rr[i] % 28, cc[i] % 24), sides=sides)


def joints(m, r, edges, around):
    """Ferme les joints de quelques centimètres entre bâtiments mitoyens : dessus et bouts."""
    if not around.items:
        return
    zb = r.ground - 0.3
    free = {}
    for e in edges:
        if e.other >= 0:
            continue
        near = around.nearest((e.p + e.q) / 2 + e.n * 0.02)
        side = near is not None and e.kind in ("solin", "mitoyen")
        for v in (e.p, e.q):
            free.setdefault(tuple(np.round(v, 3)), []).append((e, side))
        if side and near[0] > 0.0 and (e.kind == "solin" or around.first[id(near[1])]):
            g = max([near[0]] + [x[0] for x in (around.nearest(e.p), around.nearest(e.q)) if x]) + 0.03
            p = r.planes[r.cells[e.cell][1]]
            t = np.array([-p.down[1], p.down[0]])
            q = [p3(v, float(p.z(*v))) for v in (e.p, e.p + e.n * g, e.q + e.n * g, e.q)]
            quad_uv(m, q, t, p, p.mat, p.tint, False)
    for v, es in free.items():
        near = around.nearest(v)
        if near is None or near[0] < 0.012 or not around.first[id(near[1])] or len(es) < 2:
            continue
        fr = [e for e, s in es if not s]
        if not fr:
            continue
        v, c = np.array(v), near[2]
        zs = [z for z in (max(es[0][0].z[0], es[0][0].z[1]), np.nanmax(np.r_[near[1].height(*(c + (c - v) / near[0] * 0.05)), -99])) if z > -90]
        top = min(zs) + 0.05
        if top > zb + 0.5:
            tint = wall_tint(r, fr[0].p, fr[0].q)
            for s in (1, -1):
                facing(m, [p3(v, zb), p3(c, zb), p3(c, top), p3(v, top)], p3(fr[0].n * s, 0), "enduit_ancien", tint)


def quad_uv(m, P, t, p, mat, tint, lm):
    P = np.array(P)
    U = np.stack([P[:, :2] @ t, -(P[:, :2] @ p.down) / p.nz], 1)
    m.tris(P[[[0, 1, 2], [0, 2, 3]]], U[[[0, 1, 2], [0, 2, 3]]], mat, tint, lm=lm)


def gutter_tint(state):
    """Teinte des gouttières et des descentes : celle de la fiche, sinon zinc clair, ou terni avant 1970 et sous un vieux toit."""
    from .dormers import ZINC

    c = (state.get("roof") or {}).get("gutter_color")
    return c or ("#5a5d5b" if (state.get("to") or 9999) <= 1970 or float(wear(state).get("age") or 0) >= 0.4 else ZINC)


def fan(edges):
    """Suites d'égouts courts qui tournent doucement : le bord d'une croupe ronde."""
    E = [e for e in edges if e.kind == "egout" and e.other < 0 and e.off > 0.15 and e.bowed is None and e.L < 1.6 and not (e.fac is not None and e.fac.cheneau)]
    start = {tuple(np.round(e.p, 3)): e for e in E}
    after = {}
    for e in E:
        f = start.get(tuple(np.round(e.q, 3)))
        if f is not None and f is not e and 0.7 < float(e.t @ f.t) < 0.995 and abs(e.zout[1] - f.zout[0]) < 0.15:
            after[id(e)] = f
    heads = [e for e in E if id(e) in after and id(e) not in {id(f) for f in after.values()}]
    out = []
    for e in heads:
        c = [e]
        while (f := after.get(id(c[-1]))) is not None and f is not e:
            c.append(f)
        if len(c) > 2:
            out.append(c)
    return out


def gutters(m, r, edges, ground, tint, auto=True):
    """Gouttières demi-rondes en zinc, naissances et descentes. auto : descente posée d'office si la fiche n'en décrit pas."""
    from .dormers import tube

    R = 0.075
    ang = np.linspace(-math.pi, 0, 6)
    prof = [(R * math.cos(a), R * math.sin(a)) for a in ang] + [((R - 0.008) * math.cos(a), (R - 0.008) * math.sin(a)) for a in ang[::-1]]

    def pipe(w, n, o, z, under, written, c):
        """Descente au point w du mur, sous une gouttière tenue à o mètres devant lui."""
        zc = max(min(z - 0.25, under + 0.02), z - 1.6)
        zlow = zc - o * 0.8 - 0.12 if written else ground + 0.12
        path = [p3(w + n * o, z - R + 0.01), p3(w + n * o, zc), p3(w + n * 0.09, zc - o * 0.8), p3(w + n * 0.09, zlow)]
        tube(m, path, 0.045, "zinc", c, n=7)
        tube(m, [path[0], path[0] - np.array([0, 0, 0.13])], 0.062, "zinc", c, n=7)
        zz = path[2][2] - 0.4
        while zz > path[3][2] + 0.3:
            tube(m, [p3(path[3][:2], zz), p3(path[3][:2], zz - 0.04)], 0.053, "zinc", c, n=7)
            zz -= 2.4

    turned = fan(edges)
    for c in turned:  # croupe ronde : une seule gouttière, pas un bout par facette
        Q, F = np.array([c[0].out[0], *(e.out[1] for e in c)]), np.array([c[0].p, *(e.q for e in c)])
        Z = np.array([c[0].zout[0], *((e.zout[1] + (c[i + 1].zout[0] if i + 1 < len(c) else e.zout[1])) / 2 for i, e in enumerate(c))]) - 0.015
        Q = Q + (Q - F) / np.maximum(np.hypot(*(Q - F).T), 1e-6)[:, None] * (R + 0.005)
        m.sweep([p3(q, z) for q, z in zip(Q, Z)], prof, "zinc", tint, caps=False)
    turned = {id(e) for c in turned for e in c}
    for f in {id(e.bowed): e.bowed for e in edges if e.bowed is not None}.values():  # d'un seul tenant le long de l'arc
        c = sorted((e for e in edges if e.bowed is f and e.off > 0.15), key=lambda e: (e.p - f.a) @ f.t)
        if not c:
            continue
        Q, Z = np.array([c[0].out[0], *(e.out[1] for e in c)]), np.array([c[0].zout[0], *(e.zout[1] for e in c)]) - 0.015
        F = np.array([c[0].p, *(e.q for e in c)])
        Q = Q + (Q - F) / np.maximum(np.hypot(*(Q - F).T), 1e-6)[:, None] * (R + 0.005)
        m.sweep([p3(q, z) for q, z in zip(Q, Z)], prof, "zinc", tint, caps=False)
        for x in f.pipes:
            w, n = f.stand(min(max(x["u"], 0.1), f.L))
            j = int(np.argmin(np.hypot(*(Q - w).T)))
            pipe(w, n, float(np.abs((Q[j] - w) @ n)), Z[j], f.under, True, x.get("color") or tint)
    for c in runs(edges, lambda e: e.kind == "egout" and e.off > 0.15 and e.bowed is None and id(e) not in turned and not (e.fac is not None and e.fac.cheneau)):
        L = sum(e.L for e in c)
        if L < 0.7 or max(abs(a.zout[1] - b.zout[0]) for a, b in zip(c, c[1:] + c[-1:]) if a is not b or len(c) == 1) > 0.05 and len(c) > 1:
            pieces = [[e] for e in c if e.L > 0.7]
        else:
            pieces = [c]
        for q in pieces:
            a, b = q[0], q[-1]
            k = (R + 0.005)
            A = a.out[0] + (a.n * k if a.cap[0] else (a.out[0] - a.p) * k / a.off)
            B = b.out[1] + (b.n * k if b.cap[1] else (b.out[1] - b.q) * k / b.off)
            za, zb = a.zout[0] - 0.015, b.zout[1] - 0.015
            if np.hypot(*(B - A)) < 0.4 or abs(zb - za) > 0.25 * np.hypot(*(B - A)):  # trop courte, ou bord incliné
                continue
            t = p3(a.t, 0)
            box_ = a.fac.has("chaineau_zinc") if a.fac is not None else None
            if box_:  # chéneau de zinc en caisson, à la place de la demi-ronde
                h, d = min(box_.get("h", 0.3), 0.6), min(max(box_.get("d", 0.4) - a.off, 0.12), 0.35)
                q = [(-0.02, 0.02 - h), (d, 0.06 - h), (d, 0.02), (d - 0.03, 0.02), (d - 0.03, -0.1), (-0.02, -0.1)]
                m.sweep([p3(a.out[0], za), p3(b.out[1], zb)], q + q[:1], "zinc", box_.get("color", tint), caps=True)
                continue
            m.sweep([p3(A, za), p3(B, zb)], prof, "zinc", tint, caps=False)
            for end, P, s in ((a.cap[0], p3(A, za), -1), (b.cap[1], p3(B, zb), 1)):
                if end:
                    facing(m, [P + p3(a.n * x, z) for x, z in prof[:6]], t * s, "zinc", tint)
            if a.other >= 0 or L < 2.5:
                continue
            fac = a.fac
            pos = [(min(max(x["u"], 0.1), fac.L), x.get("color") or tint) for x in fac.pipes] if fac is not None and fac.pipes else None
            if pos is None:
                if not auto:
                    continue
                s = 0.18
                spots = [(a.p + a.t * s, za, tint)] if not (len(edges) and a.cap[0] is False and b.cap[1]) else [(b.q - b.t * s, zb, tint)]
            else:
                spots = [(fac.stand(u)[0], za + (zb - za) * min(max(((fac.stand(u)[0] - a.p) @ a.t) / L, 0), 1), c) for u, c in pos]
            dn = fac.offset(a) if fac is not None else 0.0
            for P, z, c in spots:
                w = P - a.n * ((P - a.p) @ a.n) + a.n * dn  # nu du mur
                pipe(w, a.n, a.off - dn + k, z, fac.under if fac is not None else z, pos is not None, c)


def cheneaux(m, edges, tint):
    """Chéneaux encaissés : rive de zinc à bourrelet posée sur la corniche, fond en pente vers le toit."""
    F = []
    for e in edges:
        if e.kind == "egout" and e.fac is not None and e.fac.cheneau and e.fac not in F:
            F.append(e.fac)
    # Contre une tourelle en surplomb, le chéneau file jusqu'à son socle.
    T = [q for f in {id(e.fac): e.fac for e in edges if e.fac is not None}.values() if f.has("tourelle") for q in (f.a, f.b)]
    reach = lambda p: 0.33 if any(np.hypot(*(p - q)) < 0.06 for q in T) else 0.0
    chains = []
    for f in F:
        if not any(np.hypot(*(g.b - f.a)) < 0.06 and abs(g.z1 - f.z1) < 0.1 for g in F if g is not f):
            chains.append([f])
    for c in chains:
        while (f := next((g for g in F if g not in c and np.hypot(*(c[-1].b - g.a)) < 0.06 and abs(g.z1 - c[-1].z1) < 0.1), None)) is not None:
            c.append(f)
        D = min(f.cornice for f in c) - 0.02
        prof = [(D, -0.02), (D, 0.10), (D + 0.018, 0.112), (D + 0.014, 0.138), (D - 0.012, 0.142), (D - 0.024, 0.118), (D - 0.03, 0.03), (-0.04, 0.045)]
        A, B = (c[0].a + c[0].t * -reach(c[0].a), c[-1].b + c[-1].t * reach(c[-1].b))
        P = [p3(q, f.z1) for f in c for q in f.path[1:]]
        m.sweep([p3(A, c[0].z1), *P[:-1], p3(B, c[-1].z1)], prof, "zinc", tint, caps=True)


def ridges(m, r, edges, lod, old=False):
    """Faîtières et arêtiers : tuiles demi-rondes, ou bande de zinc sur ardoise et métal. old : tuiles calées au mortier."""
    from .dormers import ZINC

    for c in kinks(runs(edges, lambda e: e.kind in ("faitage", "aretier", "bris") and e.cell < e.other)):
        a, b = c[0], c[-1]
        p, q = r.planes[r.cells[a.cell][1]], r.planes[r.cells[a.other][1]]
        z = lambda e, i: max(e.z[i], e.zo[i])
        A, B = p3(a.p, z(a, 0)), p3(b.q, z(b, 1))
        if any(e.kind == "bris" for e in c):
            if lod == 0 and not (old and p.mat.startswith("tuile") and q.mat.startswith("tuile")):  # vieux toit : tuile sur tuile
                R = 0.05
                d = min(0.09, 0.12 / math.hypot(1, p.slope))  # au plus 12 cm de zinc sur un brisis raide
                m.sweep([A, B], [(-d, -d * abs(p.slope) + 0.01), (-min(R, d), 0.01), (-R * 0.7, 0.045), (0, 0.06), (R * 0.7, 0.045), (R, 0.01)][::-1], "zinc", ZINC, caps=False)
            continue
        if B[2] < A[2]:
            A, B = B, A
        L = np.linalg.norm(B - A)
        if L < 0.15:
            continue
        s = (B - A) / L
        n1 = np.array([-p.abc[0], -p.abc[1], 1]) * p.nz + np.array([-q.abc[0], -q.abc[1], 1]) * q.nz
        up = n1 - (n1 @ s) * s
        up /= np.linalg.norm(up)
        side = np.cross(s, up)
        if not p.mat.startswith("tuile"):
            w = 0.085 if a.kind == "faitage" else 0.065
            sl = math.tan(math.acos(min(1.0, float(p.nz * 1.0 * up[2] + (np.array([-p.abc[0], -p.abc[1]]) * p.nz) @ up[:2]))))
            P = [(-w, -w * sl + 0.012), (0, 0.022), (w, -w * sl + 0.012)]
            rows = [np.array([X + side * d + up * h for d, h in P]) for X in (A, B)]
            for i in (0, 1):
                m.quad(rows[0][i + 1], rows[1][i + 1], rows[1][i], rows[0][i], "zinc", ZINC)
            if lod == 0:  # ourlet du faîte et pattes d'attache
                R = 0.022
                m.sweep([A + up * 0.02, B + up * 0.02], [(R * math.cos(x), R * math.sin(x)) for x in np.linspace(0, math.pi, 5)], "zinc", ZINC, caps=False)
            continue
        tint = np.clip(np.array(p.tint) * (0.97, 0.93, 0.92), 0, 1)
        ang = np.linspace(-0.08, math.pi + 0.08, 6 if lod == 0 else 4)
        n = max(1, int(round(L / 0.37))) if lod == 0 else 1
        r0, r1 = (0.118, 0.098) if lod == 0 else (0.11, 0.11)
        ring = lambda X, R, h: X + side * (R * np.cos(ang))[:, None] + up * (R * np.sin(ang) - 0.035 + h)[:, None]
        if old and lod == 0:  # solin de mortier irrégulier de part et d'autre
            for pl in (p, q):
                nn = np.array([-pl.abc[0], -pl.abc[1], 1]) * pl.nz
                w = np.cross(nn, s)
                w = w * -np.sign(w @ up)
                e = [0.135 + 0.035 * math.sin(i * 5.3 + A[1]) ** 2 for i in range(n + 1)]
                for i in range(n):
                    X, Y = A + s * L * i / n, A + s * L * (i + 1) / n
                    c = [X + w * 0.085 + nn * 0.045, X + w * e[i] + nn * 0.004, Y + w * e[i + 1] + nn * 0.004, Y + w * 0.085 + nn * 0.045]
                    facing(m, c, nn, "enduit_ancien", tuple(np.array([0.63, 0.59, 0.52]) * (0.9 + 0.12 * math.sin(i * 2.9 + A[0]) ** 2)))
        for i in range(n):
            j = 1 + (0.16 if old else 0.05) * math.sin(i * 12.9898 + A[0] * 7.1)
            X, Y = A + s * L * i / n, A + s * (L * (i + 1) / n + (0.03 if i < n - 1 else 0))
            if old and lod == 0:
                X = X + up * 0.012 * math.sin(i * 4.1 + A[1]) + side * 0.010 * math.sin(i * 6.7)
                Y = Y + up * 0.012 * math.sin(i * 4.9 + A[0]) + side * 0.010 * math.sin(i * 7.9)
            F, G = ring(X, r0, 0.0), ring(Y, r1, 0.0)
            P = np.stack([np.stack([F[1:], F[:-1], G[:-1]], 1), np.stack([F[1:], G[:-1], G[1:]], 1)], 1).reshape(-1, 3, 3)
            rad = lambda V, X: (V - X + up * 0.035)
            NF, NG = (x / np.linalg.norm(x, axis=1)[:, None] for x in (rad(F, X), rad(G, Y)))
            N = np.stack([np.stack([NF[1:], NF[:-1], NG[:-1]], 1), np.stack([NF[1:], NG[:-1], NG[1:]], 1)], 1).reshape(-1, 3, 3)
            fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            fl = np.einsum("ij,ij->i", fn, N.mean(1)) < 0
            P[fl], N[fl] = P[fl][:, ::-1], N[fl][:, ::-1]
            U = np.stack([(P - A) @ s, np.arctan2((P - A) @ side, (P - A) @ up) * r0], -1)
            m.tris(P, U, "enduit_lisse", np.clip(tint * j, 0, 1), n=N)
            if lod == 0:  # tranche visible de la tuile
                I = ring(X, r0 - 0.018, 0.0)
                T = np.stack([np.stack([F[:-1], F[1:], I[1:]], 1), np.stack([F[:-1], I[1:], I[:-1]], 1)], 1).reshape(-1, 3, 3)
                fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
                fl = fn @ s > 0
                T[fl] = T[fl][:, ::-1]
                m.tris(T, np.zeros((len(T), 3, 2)), "enduit_lisse", tint * 0.7)


def flashings(m, r, edges, old=False):
    """Noues et solins de zinc, couronnement des murs coupe-feu. old : solins de mortier, zinc terni dans les seules noues."""
    from .dormers import ZINC

    lead = ("enduit_ancien", (0.68, 0.64, 0.56)) if old else ("zinc", ZINC)

    for e in edges:
        p = r.planes[r.cells[e.cell][1]]
        i = -e.n
        z = lambda q, d: float(p.z(*(q + i * d)))
        if e.kind == "noue":
            w = 0.07 if old else 0.13
            m.quad(p3(e.p, e.z[0] + 0.012), p3(e.q, e.z[1] + 0.012), p3(e.q + i * w, z(e.q, w) + 0.012), p3(e.p + i * w, z(e.p, w) + 0.012), "zinc", "#6f6b64" if old else ZINC)
        elif e.kind == "solin" and p.slope > 0.1:
            w, k = 0.09, 0.012
            a, b = e.p + i * k, e.q + i * k
            m.quad(p3(e.p, e.z[0] + k), p3(e.q, e.z[1] + k), p3(e.q + i * w, z(e.q, w) + k), p3(e.p + i * w, z(e.p, w) + k), *lead)
            m.quad(p3(b, e.z[1]), p3(a, e.z[0]), p3(a, e.z[0] + 0.14), p3(b, e.z[1] + 0.14), *lead)
        elif e.par:
            w, h = 0.30, e.par
            tint = wall_tint(r, e.p, e.q)
            a, b, c, d = e.p + e.n * 0.0, e.q + e.n * 0.0, e.q + i * w, e.p + i * w
            m.quad(p3(c, z(c, 0) - 0.03), p3(d, z(d, 0) - 0.03), p3(d, z(d, 0) + h), p3(c, z(c, 0) + h), "enduit_ancien", tint)
            za, zb, zc_, zd = e.z[0] + h, e.z[1] + h, z(c, 0) + h, z(d, 0) + h
            if e.coping is not None:
                mt = ("pierre_claire", e.coping)
            elif p.mat.startswith("tuile"):
                mt = ("enduit_lisse", tuple(np.array(p.tint) * 0.95))
            else:
                mt = ("zinc", ZINC)
            o = 0.035
            coping(m, d + i * o, c + i * o, b + e.n * o, a + e.n * o, (zd, zc_, zb, za), 0.07 if e.coping is not None else 0.05, *mt)
            if e.coping is not None and p.slope > 0.45 and e.L > 0.8:  # crossette au pied du rampant
                for q, zq, out in ((e.p, za, -e.t), (e.q, zb, e.t)):
                    if float(p.down @ out) > 0.7 and not any(f is not e and f.par and min(np.hypot(*(f.p - q)), np.hypot(*(f.q - q))) < 0.05 for f in edges):
                        kneeler(m, q, out, i, zq, w, *mt)
            for q, zq, s in ((e.p, e.z[0], -1), (e.q, e.z[1], 1)):
                facing(m, [p3(q, zq - 0.03), p3(q + i * w, z(q, w) - 0.03), p3(q + i * w, z(q, w) + h), p3(q, zq + h)], p3(e.t * s, 0), "enduit_ancien", tint)


def kneeler(m, q, out, i, z, w, mat, tint):
    """Crossette : dé de pierre à petit pignon qui arrête le rampant au-dessus de l'égout. out : vers le bas, i : vers le toit."""
    A = q - i * 0.05 - out * 0.26
    X, Y = p3(i * (w + 0.1), 0), p3(out * 0.44, 0)
    if np.cross(X, Y)[2] < 0:
        A, Y = A + out * 0.44, -Y
    o, h = p3(A, z - 0.42), 0.40 + 0.09
    m.box(o, X, Y, (0, 0, h), mat, tint, "Z")
    e = 0.035
    X0, Y0 = X / np.linalg.norm(X), Y / np.linalg.norm(Y)
    B = o + (0, 0, h) - X0 * e - Y0 * e
    X, Y = X + 2 * e * X0, Y + 2 * e * Y0
    m.box(B, X, Y, (0, 0, 0.05), mat, tint, "Z")
    B = B + (0, 0, 0.05)
    R0, R1 = B + X / 2 + (0, 0, 0.15), B + X / 2 + Y + (0, 0, 0.15)
    m.quad(B, R0, R1, B + Y, mat, tint)
    m.quad(R0, B + X, B + X + Y, R1, mat, tint)
    m.tris([[B, B + X, R0], [B + X + Y, B + Y, R1]], np.zeros((2, 3, 2)), mat, tint)


def coping(m, d, c, b, a, zs, h, mat, tint):
    """Dalle de couronnement : quatre points au sol, altitudes, épaisseur."""
    lo = np.array([p3(q, z) for q, z in zip((a, b, c, d), (zs[3], zs[2], zs[1], zs[0]))])
    hi = lo + (0, 0, h)
    m.quad(*hi, mat, tint)
    for i in range(4):
        j = (i + 1) % 4
        m.quad(lo[i], lo[j], hi[j], hi[i], mat, tint)


def snow_guards(m, r, edges, cut):
    """Garde-neige : grille basse de fers galvanisés, debout au bord du toit, sur équerres."""
    for e in edges:
        if e.kind != "egout" or e.L < 1.5 or e.slope < 0.35:
            continue
        x = (e.fac.has("garde_neige") if e.fac is not None else None) or {}
        H, col = min(max(x.get("h", 0.28), 0.18), 0.45), x.get("color", "#8f9698")
        p = r.planes[r.cells[e.cell][1]]
        back = e.off - 0.14
        l = LineString([e.p + e.t * 0.1 + e.n * back, e.q - e.t * 0.1 + e.n * back])
        l = l if cut is None else l.difference(cut.buffer(0.05))
        for s in shapely.get_parts(l):
            if s.geom_type != "LineString" or s.length < 0.8:
                continue
            c = np.asarray(s.coords)
            if (c[-1] - c[0]) @ e.t < 0:
                c = c[::-1]
            if abs(e.zout[0] - e.zout[1]) > 0.1:
                continue
            z = max(e.zout) + (float(np.mean(e.z)) - max(e.zout)) * 0.14 / max(e.off, 0.14)
            a, L = p3(c[0], z), s.length
            t, n, up = p3(e.t, 0), p3(e.n, 0), np.array([0, 0, 1.0])
            for h in (0.07, H - 0.02):
                m.box(a + up * h + n * 0.006, t * L, -n * 0.012, up * 0.02, "metal_peint", col)
            k = max(2, int(round(L / 0.17)))
            for i in range(k + 1):
                big = i % 5 == 0  # équerre fixée au versant toutes les cinq barres
                w = 0.022 if big else 0.012
                m.box(a + t * (min(max(L * i / k, w / 2), L - w / 2) - w / 2) + up * (-0.02 if big else 0.07) + n * 0.01, t * w, -n * 0.008, up * (H - (0 if big else 0.07) + 0.02), "metal_peint", col, "z")
                if big and i < k:
                    q = c[0] + e.t * L * i / k - e.n * 0.3
                    top, foot = a + t * (L * i / k) + up * (H - 0.05), p3(q, z + 0.3 * (float(np.mean(e.z)) - z) / max(e.off - 0.14, 0.14))
                    m.sweep([top, foot], [(-0.008, -0.006), (0.008, -0.006), (0.008, 0.006), (-0.008, 0.006), (-0.008, -0.006)], "metal_peint", col, caps=False)


# ---------------------------------------------------------------- murs


def walls(m, r, edges, facades, context, lod, soft=None):
    """Murs de l'emprise non couverts par une façade décrite, et murs des ressauts.

    soft : le haut des murs suit le toit déformé ; leurs baies restent droites."""
    def rim(e, z, cell):
        """Haut du mur le long d'un bord : [(fraction, altitude)]"""
        if soft is None:
            return [(0.0, z[0]), (1.0, z[1])]
        s = np.linspace(0, 1, max(2, int(e.L / 0.25) + 1))
        P = np.c_[e.p + (e.q - e.p) * s[:, None], z[0] + (z[1] - z[0]) * s]
        c = LineString(np.c_[s * e.L, P[:, 2] + soft.value(P, np.full(len(P), cell)) + (-0.002 if e.off > 0.015 and lod < 2 else 0.003)]).simplify((0.003, 0.012, 0.05)[min(lod, 2)])
        return [(u / e.L, v) for u, v in c.coords]
    from .terrain import wall_base

    slack = 0.2 + (soft.max if soft else 0)
    U = 0.0
    zb = r.ground - 0.3
    for c in runs(edges, lambda e: e.other < 0, 0.02 if lod < 2 else 0.2):
        a, b = c[0].p, c[-1].q
        L = float(np.hypot(*(b - a)))
        if L < 0.01:
            continue
        t = (b - a) / L
        top = []
        for e in c:
            top += [(float((e.p + (e.q - e.p) * s - a) @ t), z + e.par) for s, z in rim(e, e.z, e.cell)]
        top = [q for i, q in enumerate(top) if i == 0 or q[0] > top[i - 1][0] + 1e-6 or abs(q[1] - top[i - 1][1]) > 1e-6]
        W = Polygon([(0, zb), (L, zb), *[(min(max(u, 0), L), z) for u, z in top[::-1]]])
        W = W if W.is_valid else W.buffer(0)
        hid, blind = [], []
        for u0, z0, u1, z1 in outside_profile(context, a, b):
            q = Polygon([(u0 - 0.01, zb - 1), (u1 + 0.01, zb - 1), (u1 + 0.01, z1 - slack), (u0 - 0.01, z0 - slack)])
            hid.append(q)
        for f in facades if lod < 2 else ():
            # Mur arrondi : ses premières facettes prolongent presque le mur voisin et s'y trouvent fondues ; on les teste une à une.
            for p, d, l in [(a, t, L)] if not f.round or len(c) == 1 else [(e.p, (e.q - e.p) / e.L, e.L) for e in c]:
                q = f.hides(p, d, l)
                if q is not None:
                    q = affinity.translate(q, float((p - a) @ t))
                    hid.append(q if soft is None else soft.bend(f, q, a, t, L))
        hid = [h.buffer(0) for h in hid]  # un masque peut se croiser d'un cheveu
        tint, mat = wall_tint(r, a, b), "enduit_ancien"
        own = [f for f in facades if (s := f.span(a, b)) and s[1] - s[0] > 0.5]
        if own:
            tint = hexcolor(own[0].color)
            mat = own[0].wall["material"] if own[0].wall["material"] in ("enduit_lisse", "enduit_gratte", "enduit_ancien", "brique", "beton") else "enduit_ancien"
        if lod >= 2:
            W, hid = W.simplify(0.15), [unary_union(hid).simplify(0.2)] if hid else []
        V = W.difference(unary_union(hid)) if hid else W
        for f in r.info.get("retraits") or ():
            if np.abs((f["pts"][:, :2] - a) @ np.array([t[1], -t[0]])).max() < 0.25 and abs(float(f["n"][:2] @ t)) < 0.25:
                hid.append(Polygon(np.c_[(f["pts"][:, :2] - a) @ t, f["pts"][:, 2]]).buffer(0.03, join_style="mitre").intersection(box(-1e3, f["pts"][:, 2].min(), 1e3, 1e4)))
        V = W.difference(unary_union(hid)) if hid else W
        ops, sk = [], skins(r, a, t, L)
        if lod < 2 and not own and L > 1.6 and not r.info.get("aveugle") and not any(blind for *_, blind in sk):
            ops = plan_openings(V, L, wall_base(getattr(m, "epoch", None), a, b, r.ground), min(z for _, z in top), a, t, context, r)
        for f in own if lod < 2 else ():  # baies de comble relevées au-dessus de l'égout
            for x in f.extras:
                if x.get("kind") == "baie_comble" and x.get("w") and x.get("h"):
                    u = float((f.a + f.t * x["u"] - a) @ t)
                    if V.buffer(-0.02).contains(box(u - x["w"] / 2, x["z"], u + x["w"] / 2, x["z"] + x["h"])):
                        ops.append((u, x["z"], x["w"], x["h"], "fenetre"))
        emit_wall(m, V, a, t, U, mat, tint, ops, lod, sk)
        U += L
    for c in runs(edges, lambda e: e.other >= 0 and e.kind in BORDER):
        for e in c:
            L = e.L
            hi, lo = rim(e, e.z, e.cell), rim(e, [min(o - 0.06, z) for o, z in zip(e.zo, e.z)], e.other)
            W = Polygon([*[(s * L, z) for s, z in lo], *[(s * L, z) for s, z in hi[::-1]]])
            if W.is_valid and W.area > (1e-3 if lod < 2 else 0.2 * L):
                h = min(e.z[0] - e.zo[0], e.z[1] - e.zo[1])
                bare = r.info.get("aveugle") or any(f["kind"] == "mur" and abs(float(f["n"][:2] @ e.n)) > 0.97 and np.abs((f["pts"][:, :2] - e.p) @ e.n).max() < 0.3
                                                    and np.ptp(np.clip((f["pts"][:, :2] - e.p) @ e.t, 0, L)) > 0.3 for f in r.info.get("libres") or ())  # mur de ressaut écrit dans la fiche
                ops = plan_openings(W, L, max(e.zo), min(e.z), e.p, e.t, (), r, attic=True) if lod < 2 and h > 1.3 and L > 1.4 and not bare else []
                p, o = r.planes[r.cells[e.cell][1]], r.planes[r.cells[e.other][1]]
                step = max(e.z[0] - e.zo[0], e.z[1] - e.zo[1]) < 0.5 and min(p.slope, o.slope) > 0.3  # petite marche entre deux pans : le toit la couvre, un enduit clair y ferait un trait
                emit_wall(m, W, e.p, e.t, 0.0, p.mat if step else "enduit_ancien", p.tint if step else wall_tint(r, e.p, e.q), ops, lod)
    for e in edges:  # joints imparfaits entre pans : ferme la fente
        if e.kind in ("joint", "faitage", "aretier", "noue", "bris"):
            d = np.array(e.z) - np.array(e.zo)
            if d.mean() > 0.004:
                p = r.planes[r.cells[e.cell][1]]
                P = np.array([p3(e.p, e.zo[0] - 0.01), p3(e.q, e.zo[1] - 0.01), p3(e.q, e.z[1]), p3(e.p, e.z[0])])
                m.poly(P if soft is None else P + soft(P)[:, None] * (0, 0, 1), p.mat, p.tint, lm=False)


def skins(r, a, t, L):
    """Murs décrits sommet par sommet au droit du mur qui part de a : [(polygone (u, z), matière, teinte, aveugle)]"""
    n, out = np.array([t[1], -t[0]]), []
    for f in r.info.get("murs") or ():
        P = f["pts"]
        if np.abs((P[:, :2] - a) @ n).max() > 0.25 or abs(float(f["n"][:2] @ n)) < 0.97:
            continue
        u = (P[:, :2] - a) @ t
        q = Polygon(np.c_[u, P[:, 2]]).buffer(0)
        if u.max() > 0.05 and u.min() < L - 0.05 and q.area > 0.01:
            out.append((q.buffer(0.03, join_style="mitre"), f["mat"], f["tint"], f["blind"]))
    return out


FINE = {1: 0.06, 2: 0.15}  # plus petit détail gardé dans les pièces écrites sommet par sommet, en mètres


def explicit(m, r, lod=0):
    """Pans et murs donnés sommet par sommet qui ne sont pas sur le pourtour : encorbellements, auvents, sous-faces."""
    F = [f for f in r.info.get("libres") or () if not (lod and f.get("pres"))]
    for f in lighten(F, FINE[lod]) if lod in FINE else F:
        P, n = f["pts"], f["n"]
        t = np.cross([0, 0, 1.0], n)
        t = t / np.linalg.norm(t) if np.linalg.norm(t) > 1e-3 else np.array([1.0, 0, 0])
        uv = np.c_[P @ t, P @ np.cross(n, t)]
        area = Polygon(np.c_[(P - P[0]) @ t, (P - P[0]) @ np.cross(n, t)]).area
        m.poly(P, f["mat"], f["tint"], uv=uv, lm=area > 1.0)
        if f["kind"] == "toit" and lod < 2:  # auvent : dalle fermée, dessous en planches
            low = P - n * 0.07
            m.poly(low[::-1], "bois_peint", WOOD_DARK, lm=False)
            for i in range(len(P)):
                j = (i + 1) % len(P)
                m.quad(low[i], low[j], P[j], P[i], f["mat"], tuple(np.array(f["tint"]) * 0.85))


def spread(P):
    """Étendues d'un nuage de points sur ses trois directions principales, de la plus petite à la plus grande."""
    if len(P) < 3:
        return np.zeros(3)
    Q = P - P.mean(0)
    return np.sort(np.ptp(Q @ np.linalg.svd(Q, full_matrices=False)[2].T, axis=0))


def lighten(faces, eps):
    """Pièces écrites sommet par sommet, vues de loin : une arête se referme tant qu'aucune face d'origine ne bouge de plus de eps / 2.

    Un poteau tourné devient un poteau carré (`stakes`). Le chant d'une planche disparaît sans laisser de fente : ses deux grandes faces se rejoignent. Une pièce fine (poteau, barreau)
    garde sa section, sinon elle s'effacerait. Deux pièces qui partagent un sommet bougent ensemble."""
    from heapq import heapify, heappop, heappush

    if not len(faces):
        return []
    faces = stakes(faces, eps)
    if not faces:
        return []
    V, inv = np.unique(np.round(np.concatenate([f["pts"] for f in faces]) * 200).astype(int), axis=0, return_inverse=True)
    X, inv = V / 200.0, inv.ravel()
    ring, i = [], 0
    for f in faces:
        R = inv[i:i + len(f["pts"])].tolist()
        i += len(R)
        ring.append([v for q, v in enumerate(R) if v != R[q - 1]])
    side, at = {}, [set() for _ in X]
    for k, R in enumerate(ring):
        for a, b in zip(R, R[1:] + R[:1]):
            side.setdefault((min(a, b), max(a, b)), []).append(k)
            at[a].add(k)

    # Tolérance d'une pièce : ce qui se referme reste petit devant elle.
    tol = [0.0] * len(X)
    for I in {id(I): I for I in pieces(ring, len(X)).values()}.values():
        d = spread(X[I])
        for v in I:
            tol[v] = min(eps / 2, (0.25 if d[0] < 0.01 else 0.15) * float(d[1]))
    held = slim(X, ring, side, eps)
    # Plans à respecter autour de chaque sommet : ses faces, et un plan dressé sur chaque bord libre.
    planes = [set() for _ in X]
    for k, (f, R) in enumerate(zip(faces, ring)):
        n = np.asarray(f["n"], float)
        w = (*np.round(n, 4).tolist(), round(float(n @ X[R].mean(0)), 4)) if R else None
        for v in R:
            planes[v].add(w)
    inward = {}  # de quel côté de chaque arête s'étendent ses faces
    for f, R in zip(faces, ring):
        for a, b in zip(R, R[1:] + R[:1]):
            t = np.cross(f["n"], X[b] - X[a])
            inward.setdefault((min(a, b), max(a, b)), []).append(t / max(np.linalg.norm(t), 1e-9))
    for (a, b), T in inward.items():
        t = T[0]
        if all(float(t @ q) > 0.9 for q in T):  # bord libre, même si la face est dessinée des deux côtés
            w = (*np.round(t, 4).tolist(), round(float(t @ X[a]), 4))
            planes[a].add(w)
            planes[b].add(w)
    X = [tuple(x) for x in X.tolist()]
    near = [set() for _ in X]
    for a, b in side:
        near[a].add(b)
        near[b].add(a)
    age = [0] * len(X)

    def cost(a, b):
        """Meilleure place d'une arête refermée : (écart, longueur, a, b, place)."""
        A, B, P = X[a], X[b], planes[a] | planes[b]
        best = None
        for w in ((0.5, 0.0, 1.0) if len(P) < 60 else (0.5,)):
            q = tuple(A[i] * (1 - w) + B[i] * w for i in range(3))
            e = max(abs(n[0] * q[0] + n[1] * q[1] + n[2] * q[2] - n[3]) for n in P)
            if best is None or e < best[0] - 1e-4:
                best = (e, q)
        return best[0], math.dist(A, B), a, b, best[1], age[a], age[b]
    heap = [c for a, b in side if (c := cost(a, b))[0] <= min(tol[a], tol[b])]
    heapify(heap)
    while heap:
        _, _, a, b, q, ka, kb = heappop(heap)
        if age[a] != ka or age[b] != kb or not held[a].isdisjoint({b}):
            continue
        moved = {}
        for k in at[a] | at[b]:
            R = tidy([a if v == b else v for v in ring[k]])
            if len(R) > 2:
                n = newell([q if v == a else X[v] for v in R])
                f = faces[k]["n"]
                L = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
                if L < 4e-4:
                    R = [] if len(R) == 3 else R
                elif n[0] * f[0] + n[1] * f[1] + n[2] * f[2] < 0.5 * L:  # face retournée ou trop penchée
                    break
            moved[k] = R if len(R) > 2 else []
        else:
            for k, R in moved.items():
                for v in ring[k]:
                    at[v].discard(k)
                ring[k] = R
                for v in R:
                    at[v].add(k)
            X[a], planes[a], held[a] = q, planes[a] | planes[b], held[a] | held[b]
            for v in held[b]:
                held[v].add(a)
            age[a] += 1
            age[b] = -1
            near[a] = {v for v in near[a] | near[b] if v not in (a, b) and age[v] >= 0}
            for v in near[a]:
                near[v].discard(b)
                near[v].add(a)
                c = cost(a, v)
                if c[0] <= min(tol[a], tol[v]):
                    heappush(heap, c)
    out = []
    for f, R in zip(faces, ring):
        if len(R) > 2:
            P = np.array([X[v] for v in R])
            n = np.array(newell(P.tolist()))
            L = float(np.linalg.norm(n))
            if L > 4e-4 and float(n @ f["n"]) > 0:
                out.append(dict(f, pts=P, n=n / L))
    return out


def root(up, a):
    while up[a] != a:
        up[a] = a = up[up[a]]
    return a


def pieces(ring, n):
    """Pièces d'un seul tenant : {sommet racine: sommets}. ring : contours en numéros de sommets, n : nombre de sommets."""
    up, out = list(range(n)), {}
    for R in ring:
        for v in R[1:]:
            up[root(up, v)] = root(up, R[0])
    for v in range(n):
        out.setdefault(root(up, v), []).append(v)
    return out


def stakes(faces, eps):
    """Poteaux, barreaux et balustres tournés ou moulurés : même longueur, largeur moyenne, quatre faces. Les miettes disparaissent."""
    V, inv = np.unique(np.round(np.concatenate([f["pts"] for f in faces]) * 200).astype(int), axis=0, return_inverse=True)
    X, inv, ring, i = V / 200.0, inv.ravel(), [], 0
    for f in faces:
        ring.append(inv[i:i + len(f["pts"])].tolist())
        i += len(f["pts"])
    of, own = {v: g for g, I in pieces(ring, len(X)).items() for v in I}, {}
    for k, R in enumerate(ring):
        own.setdefault(of[R[0]], []).append(k)
    out, todo = [], [(K, True) for K in own.values()]
    while todo:
        K, whole = todo.pop()
        L = [faces[k] for k in K]
        P = X[sorted({v for k in K for v in ring[k]})]
        d = spread(P)
        if whole and d[1] * d[2] < eps * eps:  # moins d'un pixel, à la distance où ce niveau s'affiche
            continue
        if whole and len(K) > 24 and (T := shafts(faces, ring, K)):  # colonnettes en faisceau, balustres sur un socle : chacun pour soi
            todo += [(k, False) for k in T]
            continue
        if len(K) <= 6 or not eps < d[1] < 4 * eps or d[2] < 3 * d[1] or d[0] < 0.4 * d[1] or len({f["mat"] for f in L}) > 1 or any(f["kind"] == "toit" for f in L):
            out += L
            continue
        c = P.mean(0)
        t = np.linalg.svd(P - c, full_matrices=False)[2][0]
        t = np.array([0, 0, 1.0]) if abs(t[2]) > 0.995 else t
        s = (P - c) @ t
        cuts = [P[q] for q in np.split(np.argsort(s), np.flatnonzero(np.diff(np.sort(s)) > 0.01) + 1)]
        mid = np.array([(q.min(0) + q.max(0)) / 2 for q in cuts if len(q) > 2])
        flat = [f for f in L if abs(float(f["n"] @ t)) < 0.3]
        if len(mid) < 2 or not flat or np.linalg.norm(np.cross(mid - mid.mean(0), t), axis=1).max() > 0.15 * d[1]:  # pièce courbe
            out += L
            continue
        big = max(flat, key=lambda f: np.linalg.norm(newell(f["pts"].tolist())))
        u = big["n"] - (big["n"] @ t) * t
        u /= np.linalg.norm(u)
        v, h = np.cross(t, u), np.ptp(s)
        shade = [shapely.union_all([shapely.convex_hull(shapely.MultiPoint(np.c_[(f["pts"] - c) @ t, (f["pts"] - c) @ w])) for f in L]) for w in (u, v)]
        a, b = (q.area / h / 2 for q in shade)
        skew = max(q.symmetric_difference(shapely.transform(q, lambda p, y=q.centroid.y: np.c_[p[:, 0], 2 * y - p[:, 1]])).area / max(q.area, 1e-9) for q in shade)
        if d[1] > 3.6 * max(a, b) or skew > 0.25:  # boule sur une tige (épi de toit), console découpée : c'est leur silhouette qui compte
            out += L
            continue
        o = mid.mean(0)
        o = o + t * (s.min() - (o - c) @ t)
        q = [o + u * i * a + v * j * b for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
        T = t * h
        box = [([q[0], q[1], q[1] + T, q[0] + T], u), ([q[1], q[2], q[2] + T, q[1] + T], v), ([q[2], q[3], q[3] + T, q[2] + T], -u), ([q[3], q[0], q[0] + T, q[3] + T], -v)]
        for e, R in ((1, [p + T for p in q]), (-1, q[::-1])):  # bouts, seulement s'ils sont dessinés
            if any(float(f["n"] @ t) * e > 0.95 and abs((f["pts"].mean(0) - o) @ t - (h if e > 0 else 0)) < 0.02 for f in L):
                box.append((R, t * e))
        out += [dict(big, pts=np.array(p), n=n) for p, n in box]
    return out


def shafts(faces, ring, K):
    """Fûts debout d'une pièce composée, plus le reste ; [] s'il n'y en a pas au moins deux. Faces reliées par un bord, sans compter les faces à plat."""
    up, first = {k: k for k in K}, {}
    for k in K:
        if abs(faces[k]["n"][2]) < 0.8 and faces[k]["kind"] != "toit":
            for a, b in zip(ring[k], ring[k][1:] + ring[k][:1]):
                j = first.setdefault((min(a, b), max(a, b)), k)
                up[root(up, k)] = root(up, j)
    parts = {}
    for k in K:
        parts.setdefault(root(up, k), []).append(k)
    out = [p for p in parts.values() if len(p) > 6]
    return [*out, [k for p in parts.values() if len(p) <= 6 for k in p]] if len(out) > 1 else []


def slim(X, ring, side, eps):
    """Côtés à garder : {sommet: sommets dont il ne doit pas se rapprocher}. Bandes de faces étroites sans grande face contre elles."""
    width, size = [float(spread(X[R])[1]) if R else 0.0 for R in ring], {e: float(np.linalg.norm(X[e[0]] - X[e[1]])) for e in side}
    up, broad = list(range(len(ring))), []
    for e, K in side.items():
        thin = [k for k in K if width[k] < eps and size[e] > 1.2 * width[k]]  # par leurs longs côtés
        if thin:
            for a in thin[1:]:
                up[root(up, a)] = root(up, thin[0])
            broad += [a for a in thin if any(width[b] >= max(eps, 3.5 * width[a]) for b in K)]
    broad, band, held = {root(up, a) for a in broad}, {}, [set() for _ in X]
    for k in range(len(ring)):
        if width[k] < eps and ring[k]:
            band.setdefault(root(up, k), []).append(k)
    for g, K in band.items():
        P = X[sorted({v for k in K for v in ring[k]})]
        d = spread(P)
        if g not in broad and d[1] < (eps if d[0] < 0.01 else 2 * eps):
            t = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
            for k in K:
                for a, b in zip(ring[k], ring[k][1:] + ring[k][:1]):
                    if abs(float((X[b] - X[a]) @ t)) < 0.6 * np.linalg.norm(X[b] - X[a]):  # en travers de la pièce
                        held[a].add(b)
                        held[b].add(a)
    return held


def tidy(R):
    """Contour sans sommet répété ni aller-retour."""
    R = [v for j, v in enumerate(R) if v != R[j - 1]]
    while len(R) > 2:
        j = next((j for j in range(len(R)) if R[j - 2] == R[j]), None)
        if j is None:
            break
        R = [v for q, v in enumerate(R) if q not in (j, (j - 1) % len(R))]
    return R


def newell(P):
    """Normale non normée d'un contour, longueur double de l'aire."""
    x = y = z = 0.0
    for a, b in zip(P, P[1:] + P[:1]):
        x += (a[1] - b[1]) * (a[2] + b[2])
        y += (a[2] - b[2]) * (a[0] + b[0])
        z += (a[0] - b[0]) * (a[1] + b[1])
    return x, y, z


def emit_wall(m, V, a, t, U, mat, tint, ops, lod, skin=()):
    """Mur en coordonnées (u, z), percé des baies ops : [(u, z, w, h, genre)]. skin : parties d'une autre matière."""
    from . import dormers as D
    from .mesh import Frame

    f = Frame(a, a + t)
    holes = [box(u - w / 2, z, u + w / 2, z + h) for u, z, w, h, _ in ops]
    if holes:
        V = V.difference(unary_union(holes))
    parts = []
    for q, mt, ti, _ in skin:
        parts += [(g, mt, ti) for g in polys(V.intersection(q))]
        V = V.difference(q)
    for g, mt, ti in (*parts, *((g, mat, tint) for g in polys(V))):
        if g.area < (1e-4 if skin else 0.01):
            continue
        g = shapely.geometry.polygon.orient(g)
        rings = [np.asarray(q.coords)[:-1] for q in (g.exterior, *g.interiors)]
        uv = [q + (U, 0) for q in rings]
        P = [np.array([f(u, z) for u, z in q]) for q in rings]
        m.poly(P[0], mt, ti, uv=uv if len(uv) > 1 else uv[0], lm=True, holes=P[1:])
    frame = [D.WOOD, "#f0eee8", "#7c6a58", "#dfe0dc"][int(abs(a[0] * 3 + a[1])) % 4]
    stone = tuple(np.clip(np.array(hexcolor(tint) if isinstance(tint, str) else tint) * 1.08, 0, 0.95))
    for u, z, w, h, kind in ops:
        dep = -0.16 if lod == 0 else -0.10
        D.hole(m, f, u, z, w, h, dep, mat, tint)
        if kind == "porte":
            m.quad(f(u - w / 2, z, dep), f(u + w / 2, z, dep), f(u + w / 2, z + h, dep), f(u - w / 2, z + h, dep), "bois_peint", "#6d5a48")
            if lod == 0:
                for x in (-0.25, 0.25):
                    for y, k in ((0.12, 0.3), (0.5, 0.4)):
                        f.box(m, u + x * w - 0.18 * w, z + y * h, 0.36 * w, k * h, dep, dep + 0.02, "bois_peint", "#64523f")
            continue
        D.window(m, f, u, z, w, h, dep, frame, leaves=2 if w > 0.7 else 1, rows=3 if h > 1.3 else 2, lod=lod)
        if lod == 0:
            f.box(m, u - w / 2 - 0.08, z - 0.09, w + 0.16, 0.09, 0, 0.06, "gres_taille", "#b8a08c")
            for x, y, ww, hh in ((u - w / 2 - 0.1, z, 0.1, h), (u + w / 2, z, 0.1, h), (u - w / 2 - 0.1, z + h, w + 0.2, 0.12)):
                f.box(m, x, y, ww, hh, 0, 0.012, "enduit_lisse", stone, "xXzZ")


def plan_openings(W, L, ground, top, a, t, context, r, attic=False):
    """Percements plausibles d'un mur nu : travées et étages réguliers, déterminés par la géométrie.

    attic : mur qui domine une partie basse du même bâtiment, donc sans porte ; une seule rangée basse s'il fait moins de 3,60 m."""
    n = np.array([t[1], -t[0]])
    low = attic and top - ground < 3.6

    def blocked(u, z):  # mur aveugle si un autre volume est à moins de 2 m devant la baie
        P = np.array([a + t * u + n * d for d in (0.7, 1.9)])
        for q in (*context, *(() if low else (r,))):
            h = q.height(P[:, 0], P[:, 1])
            if (np.nan_to_num(h, nan=-99) > z).any():
                return True
        return False
    H = top - ground
    seed = int(abs(a[0] * 17.3 + a[1] * 31.7 + L * 11))
    if H < (1.3 if attic else 2.3):
        return []
    fl = 1 if low else max(1, int(round((H - 0.3) / 3.05)))
    fh = H / fl
    ww = (0.95, 1.05, 1.0, 1.1)[seed % 4]
    pitch = (2.3, 2.5, 2.75, 2.6)[(seed // 4) % 4]
    k = max(1, int((L - 0.5) / pitch))
    if L < 1.9:
        ww = 0.7
    ops = []
    inner = W.buffer(-0.22)
    for i in range(fl):
        z0 = ground + fh * i
        sill = 0.35 if low else 0.95 if fh > 2.7 else 0.85
        h = min(1.6, fh - sill - 0.45) if fh > 2.7 else fh - sill - 0.35
        if h < 0.5:
            continue
        for j in range(k):
            u = L * (j + 0.5) / k
            if (seed * 7 + i * 3 + j * 5) % 11 == 0 and not low:
                continue
            if i == 0 and not attic and L > 3.5 and j == seed % k and fh > 2.4:
                op = (u, z0 + 0.12, 1.0, 2.05, "porte")
            else:
                op = (u, z0 + sill, ww, h, "fenetre")
            if inner.contains(box(op[0] - op[2] / 2, max(op[1], z0 + 0.3), op[0] + op[2] / 2, op[1] + op[3])) and not blocked(op[0], op[1]):
                ops.append(op)
    return ops


def closers(m, r, state, facades):
    """(façades que ce volume referme, volumes empilés ou accolés). Une façade qui longe plusieurs volumes revient à celui qui la porte le plus."""
    added = [x for x in state.get("extra_masses") or () if x.get("footprint")]
    if not added:
        return facades, []
    zs = lambda x: [p[2] for f in x["faces"] for p in f["pts"]] if x.get("faces") else [x.get("ridge") or x.get("eaves") or x["ground"] + 3]
    solid = [x for x in added if x["type"] != "libre" or any(f["kind"] == "toit" for f in x["faces"])]
    here = next((i for i, x in enumerate(solid) if x is state.get("mass")), None)
    V = [(Polygon(x["footprint"]).buffer(0), float(x["ground"]), float(max(zs(x)))) for x in solid]
    if here is None:  # le volume principal, construit le premier, se fait connaître des autres
        U = unary_union([g for g, _ in r.cells])
        m.principal = U, float(r.ground), max(float(np.nanmax(r.planes[k].z(*np.asarray(g.exterior.coords).T))) for g, k in r.cells)
    V, here = [getattr(m, "principal", (Polygon(), 0.0, 0.0)), *V], 0 if here is None else here + 1

    def share(f, v):
        G, z0, z1 = v
        L = LineString(f.path).buffer(0.5 + f.back, cap_style="flat").intersection(G.boundary).length if not G.is_empty else 0.0
        return max(min(z1, f.z1) - max(z0, f.z0), 0.0) * L if L > min(0.35 * f.L + 0.3, 0.8 * f.L) else 0.0
    out = []
    for f in facades:
        S = [share(f, v) for v in V]
        if S[here] >= max(S) - 1e-6 and S.index(max(S)) == here or max(S) == 0:
            out.append(f)
    return out, [v for i, v in enumerate(V) if i != here]


def close_facades(m, r, facades, state=None, lod=0, soft=None):
    """Retours et dessus entre le nu des façades décrites (simplifié, ou en retrait) et l'emprise réelle."""
    state = state or {}
    mine, others = closers(m, r, state, facades)
    own = {id(f.src) for f in facades}
    far = [Covered(f) for f in state.get("facades") or () if id(f) not in own]
    ends = [(q, f) for f in (*facades, *far) for q in (f.a, f.b)]
    level = lambda f, g: id(g.src) in own or min(f.z1, g.z1) - max(f.z0, g.z0) > 0.5 * min(f.z1 - f.z0, g.z1 - g.z0)
    U0 = unary_union([g for g, _ in r.cells])
    for f in mine:
        U = unary_union([U0, *(G for G, z0, z1 in others if z0 < f.z1 - 0.3 <= z1 + 0.05)]) if others else U0
        B = U.boundary
        f = soft.unbend(f) if soft else f
        if lod and len(f.top) > 2:
            f = copy.copy(f)
            f.top = np.array(LineString(f.top).simplify(0.015 if lod == 1 else 0.06).coords)
        near = LineString(f.path)
        if near.distance(U) > 0.6:  # façade d'un autre volume
            continue
        reach = 0.45 + f.back
        for q, s, u in ((f.a, -1, 0.0), (f.b, 1, f.L)):
            if any(g.src is not f.src and np.hypot(*(p - q)) < 0.06 and level(f, g) for p, g in ends):
                continue
            c = q + f.n * f.back if f.back > 0.05 else np.array(shapely.ops.nearest_points(Point(q), B)[1].coords[0])
            if 0.015 < np.hypot(*(c - q)) < reach + 0.2:
                z = f.ztop(u)
                k = -s if f.back > 0.05 else s  # en retrait, le retour regarde vers la façade
                facing(m, [p3(q, f.z0), p3(c, f.z0), p3(c, z), p3(q, z)], p3(f.t * k, 0), f.wall["material"], f.color, lm=True)
        gap = []
        side = Polygon([*f.path, *(f.path[::-1] - f.n * 0.45)])
        gap += [(q, 1) for q in polys(side.difference(U)) if q.area > 0.01 and q.intersects(near.buffer(0.02))]
        side = Polygon([*f.path[::-1], *(f.path + f.n * reach)])
        gap += [(q, -1) for q in polys(side.intersection(U)) if q.area > 0.01]
        us = sorted({-1.0, f.L + 1.0, *[u for u in f.top[:, 0] if 0.01 < u < f.L - 0.01]})
        for g, s in gap:
            for u0, u1 in zip(us, us[1:]):
                cell = g if len(us) == 2 else g.intersection(Polygon([f.a + f.t * u + f.n * d for u, d in ((u0, -2), (u1, -2), (u1, 2 + reach), (u0, 2 + reach))]))
                for q in polys(cell):
                    if q.area < 0.004:
                        continue
                    q = shapely.geometry.polygon.orient(q)
                    c = np.asarray(q.exterior.coords)[:-1]
                    e = 1e-5
                    m.poly([p3(x, f.ztop(min(max(float((x - f.a) @ f.t), u0 + e), u1 - e))) for x in (c if s > 0 else c[::-1])], f.wall["material"], f.color, lm=False)


# ---------------------------------------------------------------- vieux combles : flèche, ondulation, coyau, pan creusé

WEAR = ("fleche", "fleche_egout", "ondulation", "coyau", "creux", "age", "rive", "debord", "forget")


def wear(state):
    """Réglages d'un toit ancien. Ceux de la masse l'emportent sur ceux du toit."""
    spec, mass = state.get("roof") or {}, state.get("mass") or {}
    return {k: v for k in WEAR if (v := mass.get(k, spec.get(k))) is not None}


class Style:
    """Façon de couvrir, tirée des réglages : à partir de 0,4 d'`age`, ni zinc ni planche ajoutés d'office."""

    def __init__(self, o, spec):
        self.age = float(o.get("age") or 0)
        self.old = self.age >= 0.4
        rive = o.get("rive")
        self.rive = rive if isinstance(rive, str) else "maconnee" if self.old else None
        self.verge = float(rive) if isinstance(rive, (int, float)) and not isinstance(rive, bool) else 0.06 if self.rive == "maconnee" else None
        self.gutter = spec.get("gutter") is not False
        self.debord = o.get("debord")
        self.straight = o.get("forget") == "droit"
        self.strip = spec.get("bandeau") is not False
        self.avance = float((spec.get("brisis") or {}).get("avance") or 0)

    def fit(self, edges):
        """Débords propres au style, après `classify`."""
        for e in edges:
            free = e.kind == "egout" and e.other < 0 and (e.off > 0.2 or e.fac is not None and e.off > 0.1)
            e.straight = free and self.straight
            if free and self.avance and e.slope > 1.35:  # pied de brisis en avant du mur
                e.off, e.straight = max(self.avance + (e.fac.offset(e) if e.fac is not None else 0.0), 0.02), True
            elif free and self.debord is not None and e.fac is not None and e.fac.cornice >= 0.05 and not e.fac.cheneau:
                e.off, e.wide = max(float(self.debord), e.fac.cornice + 0.05) + e.fac.offset(e), float(self.debord) > e.fac.cornice + 0.1
            elif e.kind == "egout" and self.debord is not None and e.other < 0 and e.off > 0.2 and (e.fac is None or e.fac.cornice < 0.05):
                e.off = max(e.off + float(self.debord) - (0.42 if e.fac is None else 0.34), 0.02)
            elif e.kind == "rive" and self.verge is not None and e.off > 0.1:
                e.off = max(e.off + self.verge - 0.14, 0.02)


def patina(tint, mat, age):
    """Rose ou orange d'une couverture d'aujourd'hui -> brun-gris d'une vieille. L'écart de clarté entre maisons reste."""
    t = np.array(hexcolor(tint) if isinstance(tint, str) else tint, "f8")
    goal = np.array([0.50, 0.355, 0.285]) * (1 - age) + np.array([0.425, 0.355, 0.285]) * age
    w = (0.6 + 0.4 * age) * (0.8 if mat == "tuile_mecanique" else 1.0)
    return tuple(t * (1 - w) + goal * min(max(float(t.mean() / 0.507) ** 0.5, 0.88), 1.12) * w)


def repairs(p, g, st, lod):
    """Reprises : carrés de tuiles plus claires, calés sur le rang. [(polygone, teinte)]"""
    if not st.old or lod > 1 or not p.mat.startswith("tuile") or p.slope < 0.3 or g.area < 12:
        return []
    x0, y0, x1, y1 = g.bounds
    rng = np.random.default_rng([int(abs(x0 * 100)), int(abs(y0 * 100)), int(g.area * 100)])
    room, out = g.buffer(-0.25), []
    T, U = np.array([-p.down[1], p.down[0]]), -p.down * p.nz
    for _ in range(min(int(rng.random() + g.area / 45 * (0.5 + st.age)), 4)):
        o, n, w = rng.uniform((x0, y0), (x1, y1)), int(rng.integers(3, 9)), int(rng.integers(4, 14))
        r0, c0 = round(float(-(o @ p.down) / p.nz) / TILE_V), round(float(o @ T) / TILE_W)
        gain = rng.uniform(1.10, 1.24)
        jag = np.zeros((n, 2), int) if lod else rng.integers(-1, 2, (n, 2))
        L = [(((c0 + a + 0.5 * (r % 2) * (not lod)) * TILE_W, (c0 + w + b + 0.5 * (r % 2) * (not lod)) * TILE_W), r) for r, (a, b) in zip(range(r0, r0 + n), jag)]
        ring = [(u[1], (r + k) * TILE_V) for u, r in L for k in (0, 1)] + [(u[0], (r + k) * TILE_V) for u, r in L[::-1] for k in (1, 0)]
        q = Polygon([T * u + U * v for u, v in ring]).simplify(1e-6)
        if q.is_valid and room.contains(q) and not any(q.distance(z) < 0.3 for z, _ in out):
            out.append((q, tuple(np.clip(np.array(p.tint) * gain + 0.012, 0, 1))))
    return out


def canopies(r, state):
    """Arbres de l'époque qui montent jusqu'au toit ou le dominent : [(x, y, rayon)]. L'époque est la première que couvre l'état."""
    lo, hi = state.get("from") or -9999, state.get("to") or 9999
    e = next((e for e in (1895, 1913, 1932, 1945, 1978, 2026) if lo <= e < hi), None)
    try:
        from .trees import table

        t = table(str(e)) if e else None
    except (ImportError, OSError, KeyError):
        t = None
    if t is None or not len(t["x"]):
        return ()
    x0, y0, x1, y1 = unary_union([g for g, _ in r.cells]).buffer(8).bounds
    z = min(float(r.planes[k].z(*np.asarray(g.exterior.coords).T).min()) for g, k in r.cells)
    k = (t["x"] > x0) & (t["x"] < x1) & (t["y"] > y0) & (t["y"] < y1) & (r.ground + t["h"] > z)
    return tuple(zip(t["x"][k].astype(float), t["y"][k].astype(float), t["w"][k].astype(float) / 2))


def moss(p, g, st, lod, trees=()):
    """Mousse d'une vieille couverture : plaques sourdes au bord dentelé par les tuiles, au nord et sous les arbres. [(polygone, teinte)]"""
    if not st.old or lod > 1 or not p.mat.startswith("tuile") or p.slope < 0.3 or g.area < 6:
        return []
    from .param import noise2

    T, U = np.array([-p.down[1], p.down[0]]), -p.down * p.nz
    c = np.asarray(g.envelope.exterior.coords)
    u, v = c @ T / TILE_W, -(c @ p.down) / p.nz / TILE_V
    a, b = (3, 2) if lod == 0 else (6, 4)  # maille : tuiles, rangs
    i, k = (q.ravel() for q in np.meshgrid(np.arange(math.floor(u.min() / a), math.ceil(u.max() / a) + 1), np.arange(math.floor(v.min() / b), math.ceil(v.max() / b) + 1)))
    x, y = (i + 0.5) * a * TILE_W, (k + 0.5) * b * TILE_V
    P = T * x[:, None] + U * y[:, None]
    shade = np.zeros(len(P))
    for tx, ty, w in trees:
        shade = np.maximum(shade, np.clip(1 - (np.hypot(P[:, 0] - tx, P[:, 1] - ty) - w) / 3, 0, 1))
    key = float(abs(p.abc[0] * 7.1 + p.abc[1] * 3.3) % 50)
    damp = 0.68 * noise2(x / 1.9, y / 1.3, key) + 0.32 * noise2(x / 0.7, y / 0.6, key + 5)
    edge = 0.88 - 0.30 * np.minimum(st.age * north(p) + 0.6 * shade, 1.2)
    room, out, base = g.buffer(-0.1), [], np.array(hexcolor(p.tint) if isinstance(p.tint, str) else p.tint)
    inner = None
    for more, mix in ((0.075, 0.42), (0.0, 0.22)) if lod == 0 else ((0.0, 0.3),):
        o = damp > edge + more
        if not o.any():
            continue
        R = np.arange(b)  # demi-tuiles et rangs entiers : les bords communs coïncident exactement
        r_, i_ = (k[o][:, None] * b + R).ravel(), np.repeat(i[o], b)
        s = r_ % 2 if lod == 0 else 0 * r_
        z = unary_union(shapely.box(2 * a * i_ + s, r_, 2 * a * (i_ + 1) + s, r_ + 1))
        z = unary_union([Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > 12]) for q in polys(z)])
        z = shapely.transform(z, lambda q: T * (q[:, :1] * TILE_W / 2) + U * (q[:, 1:] * TILE_V)).intersection(room)
        z = unary_union([q for q in polys(z) if q.area > 0.35])
        whole = z
        if inner is not None:
            z = z.difference(inner)
        tint = tuple(np.round(base * (1 - mix) + np.array([0.27, 0.27, 0.17]) * mix, 3))
        out += [(q, tint) for q in polys(z) if q.area > 0.02]
        inner = whole
    return out


def weather(r, st, spec=None):
    """Tuiles neuves remplacées par de vieilles écailles, ramenées au brun-gris ; les versants nord verdissent. Une couleur de la fiche reste."""
    if not st.old:
        return r
    r = copy.copy(r)
    r.planes = [copy.copy(p) for p in r.planes]
    spec, before = spec or {}, [(p.mat, p.tint) for p in r.planes]
    r.chimneys = [{"cap": ("tuiles", "dalle")[int(abs(c["x"] * 7.3 + c["y"] * 3.1)) % 2] if c["w"] < 0.8 else "dalle", **({} if c.get("cap") else {"auto": True}), **c, "old": True, "tint": sooty(c, st.age)} for c in r.chimneys]
    aged = lambda fs: [{**f, "mat": "tuile_ancienne"} if f["mat"] == "tuile_plate" else f for f in fs or ()]
    r.info = {**r.info, "murs": aged(r.info.get("murs")), "libres": aged(r.info.get("libres"))}
    for p in r.planes:
        given = p.fixed or spec.get("color") or p.slope > 1.35 and (spec.get("brisis") or {}).get("color")
        if p.mat in ("tuile_plate", "tuile_mecanique") and not given:
            p.tint = patina(p.tint, p.mat, st.age)
        if p.mat in ("tuile_plate", "tuile_ancienne"):
            p.mat = "tuile_ancienne"
            k = 0.16 * st.age * north(p)
            p.tint = tuple(np.array(hexcolor(p.tint) if isinstance(p.tint, str) else p.tint) * (1 - k) + np.array([0.30, 0.31, 0.19]) * k)
    D = []
    for d in r.dormers:  # même tuile que le versant, sinon vieillie à part
        d, p = {**d, "old": True}, r.planes[d["plane"]]
        if d["mat"].startswith("tuile"):
            d["tint"] = p.tint if (d["mat"], d["tint"]) == before[d["plane"]] or p.mat.startswith("tuile") and d["mat"] == before[d["plane"]][0] else patina(d["tint"], d["mat"], st.age)
        d["mat"] = "tuile_ancienne" if d["mat"] == "tuile_plate" else d["mat"]
        D.append(d)
    r.dormers = D
    return r


def sooty(c, age):
    """Teinte d'une vieille souche : la brique et l'enduit tirent vers la suie."""
    t = c.get("tint", "#9a6350")
    t = np.array(hexcolor(t) if isinstance(t, str) else t, "f8")
    return tuple(t) if c.get("mat", "brique") == "metal" else tuple(np.round(t + (np.array([0.36, 0.31, 0.27]) - t) * 0.38 * age, 4))


def north(p):
    """1 pour un versant plein nord, 0 au sud."""
    return float((p.down[1] + 1) / 2) ** 1.5 if p.slope > 0.1 else 0.5


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def souple(r, o, lod=0):
    """Champ de déformation d'un toit, ou None si les réglages `o` n'en demandent pas."""
    if not r.cells or not any(o.get(k) for k in ("fleche", "fleche_egout", "ondulation", "coyau", "creux")):
        return None
    return Souple(r, {**o, "ondulation": 0} if lod >= 2 else o)


class Souple:
    """Déformation verticale dz(x, y, z), continue et déterministe, appliquée à un bâtiment construit droit.

    Tout suit ainsi sans raccord : tuiles, faîtières, rives, gouttières, hauts de murs. Souches et lucarnes restent
    d'aplomb : elles se posent sur `height`, le toit déformé."""

    def __init__(self, r, o):
        self.r = copy.copy(r)
        self.r.info = {k: v for k, v in r.info.items() if k != "souple"}
        self.f, self.fe, self.amp = (float(o.get(k) or 0) for k in ("fleche", "fleche_egout", "ondulation"))  # au faîtage, à l'égout
        self.creux, self.coyau = float(o.get("creux") or 0), o.get("coyau") or {}
        n = len(r.cells)
        self.ground, self.poly = r.ground, [g for g, _ in r.cells]
        self.U = unary_union(self.poly)
        shapely.prepare(self.U)
        self.tree = shapely.STRtree(self.poly)
        self.abc = np.array([r.planes[k].abc for _, k in r.cells])
        slope = np.hypot(self.abc[:, 0], self.abc[:, 1])
        area = np.array([g.area for g in self.poly])
        whole, side = list(range(n)), list(range(n))  # même volume ; mêmes versants, soit tout sauf le faîtage

        def root(t, i):
            while t[i] != i:
                i = t[i]
            return i
        low, ridge = {}, []
        for e in half_edges(r):
            down = r.planes[r.cells[e.cell][1]].down
            level = abs(e.z[1] - e.z[0]) < 0.2 * e.L
            if e.other >= 0 and np.abs(np.array(e.z) - np.array(e.zo)).max() < 0.15:
                whole[root(whole, e.cell)] = root(whole, e.other)
                if level and float(down @ e.n) < -0.4 and float(r.planes[r.cells[e.other][1]].down @ e.n) > 0.4:
                    ridge.append((e.cell, e.q - e.p))
                else:
                    side[root(side, e.cell)] = root(side, e.other)
            elif level and slope[e.cell] > 0.15 and float(down @ e.n) > 0.6 and (e.other < 0 or np.mean(e.z) > np.mean(e.zo)):
                low.setdefault(e.cell, []).extend(((*e.p, e.z[0], e.L), (*e.q, e.z[1], e.L)))
        W, V = np.array([root(whole, i) for i in range(n)]), np.array([root(side, i) for i in range(n)])
        ends = [np.asarray(g.exterior.coords)[:-1] for g in self.poly]
        zs = [np.c_[c, np.ones(len(c))] @ a for c, a in zip(ends, self.abc)]
        self.ze, self.zr, self.m, self.ax, self.lo, self.hi = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, 2)), np.zeros(n), np.ones(n)
        self.tilt = np.zeros((n, 3))
        for w in set(W):
            I = np.flatnonzero(W == w)
            self.zr[I] = max(zs[i].max() for i in I)
            seg = [d for c, d in ridge if W[c] == w]
            if not seg:  # sans faîtage : le grand côté
                b = np.asarray(unary_union([self.poly[i] for i in I]).minimum_rotated_rectangle.exterior.coords)[:3]
                seg = [max(np.diff(b, axis=0), key=lambda d: np.hypot(*d))]
            ax = np.linalg.eigh(sum(np.outer(d, d) / max(np.hypot(*d), 1e-9) for d in seg))[1][:, -1]
            s = np.concatenate([ends[i] @ ax for i in I])
            self.ax[I], self.lo[I], self.hi[I] = ax, s.min(), max(s.max(), s.min() + 0.5)
        for v in set(V):
            I = np.flatnonzero(V == v)
            L = [x for i in I for x in low.get(i, [])]
            if L:  # égout moyen, incliné si ses bouts ne sont pas à la même altitude
                L = np.array(L)
                c, z = np.average(L[:, :3], axis=0, weights=L[:, 3])[[0, 1]], np.average(L[:, 2], weights=L[:, 3])
                w = np.sqrt(L[:, 3])[:, None]
                g = np.linalg.lstsq(np.r_[(L[:, :2] - c) * w, np.eye(2) * 0.3], np.r_[(L[:, 2] - z) * w[:, 0], 0, 0], rcond=None)[0]
                if np.abs((L[:, :2] - c) @ g + z - L[:, 2]).max() < 0.1 and np.hypot(*g) < 0.1:
                    self.tilt[I] = np.r_[g, -c @ g]
                self.ze[I] = z
            else:
                self.ze[I] = min(zs[i].min() for i in I)
            k = slope[I] > 0.15
            self.m[I] = np.average(slope[I][k], weights=area[I][k]) if k.any() else 0.0
        self.zr = np.maximum(self.zr, self.ze + 1e-3)
        self.max = max(self.f, self.fe) + self.amp + 0.3 * bool(self.creux or self.coyau)

    def onto(self, P):
        """Points ramenés à l'aplomb de l'emprise : un débord suit le mur qui le porte."""
        P = np.array(P, "f8").reshape(-1, 3)
        k = np.flatnonzero(~shapely.intersects_xy(self.U, P[:, 0], P[:, 1]))
        if len(k):
            l = shapely.shortest_line(self.U, shapely.points(P[k, :2]))
            P[k, :2] = shapely.get_coordinates(shapely.get_point(l, 0))
        return P

    def cell(self, P):
        """Cellule sous chaque point de l'emprise ; sur une arête ou un ressaut, celle dont l'altitude est la plus proche."""
        q, inv = np.unique(np.round(P, 3), axis=0, return_inverse=True)
        i, c = self.tree.query(shapely.points(q[:, :2]), predicate="dwithin", distance=0.012)
        gap = np.round(np.abs((self.abc[c, :2] * q[i, :2]).sum(1) + self.abc[c, 2] - q[i, 2]), 2)
        o = np.lexsort((c, gap, i))
        idx = np.full(len(q), -1)
        u, first = np.unique(i[o], return_index=True)
        idx[u] = c[o][first]
        lost = np.flatnonzero(idx < 0)
        if len(lost):
            j, c = self.tree.query_nearest(shapely.points(q[lost, :2]), all_matches=False)
            idx[lost[j]] = c
        return idx[inv.ravel()]

    def eave(self, x, y, i):
        """Altitude de l'égout du versant de la cellule i, au droit de x, y."""
        k = self.tilt[i]
        return np.minimum(self.ze[i] + k[:, 0] * x + k[:, 1] * y + k[:, 2], self.zr[i] - 1e-3)

    def profile(self, z, i, ze=None):
        """Coyau et creux : écart au plan droit pour l'altitude z du plan de la cellule i. Égout et faîtage ne bougent pas."""
        ze = self.ze[i] if ze is None else ze
        H, m = self.zr[i] - ze, self.m[i]
        t = np.clip((z - ze) / H, 0.0, 1.0)
        out, ok = np.zeros(len(t)), (m > 0.15) & (H > 0.4)
        h = float(self.coyau.get("h") or 0)
        if h > 0:
            S, tan = H / np.maximum(m, 0.15), math.tan(math.radians(min(float(self.coyau.get("pente", 25)), 80)))
            d = np.minimum(h / tan, 0.6 * S)
            hh = np.minimum(d * tan, 0.8 * H)
            s, k = t * S, 0.12  # k : raccord arrondi, comme sur des lattes un peu souples
            up, lo = hh + (s - d) * (H - hh) / np.maximum(S - d, 1e-6), s * hh / np.maximum(d, 1e-6)
            y = np.maximum(up, lo) + k * 0.25 * np.maximum(1 - np.abs(up - lo) / k, 0) ** 2 * smooth(t * 12) * smooth((1 - t) * 12)
            out += np.where(ok & (tan < m * 0.98), y - t * H, 0.0)
        if self.creux:
            out -= np.where(ok, 4 * np.minimum(self.creux, 0.19 * H) * t * (1 - t), 0.0)
        return out

    def foot(self, i):
        """Pente réelle du pied de la cellule i : celle que prolonge le débord."""
        i = np.array([i])
        z = self.ze[i] + 0.02 * (self.zr[i] - self.ze[i])
        return max(float(self.m[i][0] * (1 + self.profile(z, i)[0] / (z - self.ze[i])[0])), 0.05)

    def value(self, P, i):
        """dz de points P de l'emprise commandés par les cellules i."""
        x, y, z = P.T
        a, ze = self.abc[i], self.eave(x, y, i)
        zt = a[:, 0] * x + a[:, 1] * y + a[:, 2]
        under = np.maximum(zt - 0.06 - z, 0.0)  # profondeur sous la couverture
        s = np.clip((x * self.ax[i, 0] + y * self.ax[i, 1] - self.lo[i]) / (self.hi[i] - self.lo[i]), 0, 1)
        zl = self.ground + 0.3 * (ze - self.ground)  # le bas des murs ne bouge pas
        w = np.where(under > 0, smooth((z - zl) / np.maximum(np.minimum(ze, zt - 0.06) - zl, 0.3)), 1.0)
        d = self.profile(zt, i, ze) if self.creux or self.coyau else np.zeros(len(x))
        if self.amp:
            from .param import noise2

            d = d + self.amp * 1.35 * (noise2(x / 1.9, y / 1.9, 4.0) + 0.5 * noise2(x / 0.8, y / 0.8, 8.0) - 0.75)
        H = self.zr[i] - ze
        sag = self.fe + (self.f - self.fe) * np.where(H > 0.4, np.clip((zt - ze - 0.05) / np.maximum(H - 0.05, 0.2), 0, 1), 0.0)
        return d * smooth(1 - under / np.maximum(0.9, 2.2 * np.abs(d))) - sag * 4 * s * (1 - s) * w

    def __call__(self, P):
        P = self.onto(P)
        return self.value(P, self.cell(P))

    def at(self, xy):
        """dz de la couverture en plan."""
        P = self.onto(np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), 1e3)])
        i = self.cell(P)
        P[:, 2] = (self.abc[i, :2] * P[:, :2]).sum(1) + self.abc[i, 2]
        return self.value(P, i)

    def height(self, x, y):
        """Altitude du toit déformé ; NaN hors emprise."""
        x, y = np.broadcast_arrays(np.asarray(x, "f8"), np.asarray(y, "f8"))
        z = np.array(self.r.height(x, y))
        k = np.isfinite(z)
        if k.any():
            z[k] += self.at(np.c_[x[k], y[k]])
        return z

    def bend(self, f, q, a, t, L):
        """Partie q du mur a, t, L cachée par la façade f : son haut fléchit avec elle, sauf celui d'un pignon relevé."""
        if len(f.top) > 2 or q.is_empty:
            return q
        u0, zb, u1, z1 = q.bounds
        u = np.linspace(u0, u1, max(2, int((u1 - u0) / 0.25) + 1))
        P = np.c_[a + t * np.clip(u, 0, L)[:, None], np.interp((a + t * u[:, None] - f.a) @ f.t, f.top[:, 0], f.top[:, 1])]
        return Polygon([(u1, zb), *np.c_[u, P[:, 2] + self(P)][::-1], (u0, zb)])

    def unbend(self, f):
        """Façade à pignon : son haut est dessiné d'après la photo, donc déjà déformé. Le ramène au toit droit."""
        if len(f.top) < 3:
            return f
        g = copy.copy(f)
        u = np.setdiff1d(np.linspace(0, f.L, max(2, int(f.L / 0.3)) + 1).round(4), f.top[:, 0].round(4))
        T = np.r_[f.top, np.c_[u, np.interp(u, f.top[:, 0], f.top[:, 1])]]
        T = T[np.argsort(T[:, 0], kind="stable")]  # les deux points d'une marche verticale restent, dans leur ordre
        g.top = np.c_[T[:, 0], T[:, 1] - self.at(f.a + f.t * T[:, :1])]
        return g

    def apply(self, m, i0, tol=0.005, keep=None):
        """Déforme les triangles ajoutés à m depuis le lot i0, subdivisés là où la courbure l'exige.

        keep(P) : triangles à laisser tels quels."""
        if i0 >= len(m.P):
            return
        n0 = sum(len(p) for p in m.P[:i0])
        P, N, U, T, LM, B = (np.concatenate(getattr(m, k)[i0:]) for k in ("P", "N", "UV", "T", "LM", "B"))
        src, mat = np.arange(len(P)), np.array(m.M[n0:], dtype=object)
        still = np.zeros(len(P), bool) if keep is None else keep(P)
        rest = [X[still] for X in (P, N, U)], src[still]
        P, N, U, src = (X[~still] for X in (P, N, U, src))
        if not len(P):
            return
        P, N, U, src = knit(P, N, U, src)
        for _ in range(8):
            D = self(P.reshape(-1, 3)).reshape(-1, 3)
            S = np.zeros((len(P), 3), bool)
            for k in range(3):
                a, b, da, db = P[:, k], P[:, (k + 1) % 3], D[:, k], D[:, (k + 1) % 3]
                j = np.flatnonzero(np.linalg.norm(b - a, axis=1) > 0.3)
                if len(j):
                    w = np.array([0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875])[:, None]
                    q = a[j] * (1 - w[..., None]) + b[j] * w[..., None]
                    S[j, k] = np.abs(self(q.reshape(-1, 3)).reshape(len(w), -1) - da[j] * (1 - w) - db[j] * w).max(0) > tol
            if not S.any():
                break
            P, N, U, src = split(P, N, U, src, S)
        D = self(P.reshape(-1, 3)).reshape(-1, 3)
        # Normales : gradient pris dans la cellule du triangle, pour garder vives les arêtes du toit.
        h, f = 0.02, self.onto(P.reshape(-1, 3))
        i = np.repeat(self.cell(self.onto(P.mean(1))), 3)
        g = np.stack([(self.value(f + d, i) - self.value(f - d, i)) / (2 * h) for d in np.eye(3) * h], 1).reshape(-1, 3, 3)
        nz = N[..., 2] / np.maximum(1 + g[..., 2], 0.2)
        N = np.stack([N[..., 0] - g[..., 0] * nz, N[..., 1] - g[..., 1] * nz, nz], -1)
        N /= np.maximum(np.linalg.norm(N, axis=-1), 1e-9)[..., None]
        P = np.concatenate([P[..., :2], (P[..., 2] + D)[..., None]], -1)
        P, N, U = (np.concatenate([x, y]) for x, y in zip(rest[0], (P, N, U)))
        src = np.r_[rest[1], src]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        ok, k = np.linalg.norm(fn, axis=1) > 1e-9, N.mean(1)
        back = np.where(np.abs(k[:, 2]) > 0.2, fn[:, 2] * k[:, 2], np.einsum("ij,ij->i", fn, k)) < 0  # tout bouge à la verticale : vu du ciel, le sens ne change pas
        for X in (P, N, U):  # éclat retourné par la déformation
            X[back] = X[back][:, [0, 2, 1]]
        P, N, U, src = (X[ok] for X in (P, N, U, src))
        m.P[i0:], m.N[i0:], m.UV[i0:], m.T[i0:], m.LM[i0:], m.B[i0:] = [P], [N], [U], [T[src]], [LM[src]], [B[src]]
        m.M[n0:] = mat[src].tolist()


def knit(P, N, U, src, near=0.0015, short=0.3):
    """Recoupe les longs côtés sur lesquels tombe un sommet voisin : sans sommets communs, deux bords qui fléchissent laissent une fente."""
    from scipy.spatial import cKDTree

    k = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2] > 0.06  # morceaux de couverture : ni tuiles, ni chants, ni sous-faces
    if k.sum() < 2:
        return P, N, U, src
    V = np.unique(P[k].reshape(-1, 3).round(4), axis=0)
    tree, todo, done = cKDTree(V), tuple(X[k] for X in (P, N, U, src)), [[X[~k] for X in (P, N, U, src)]]
    for _ in range(40):
        p, src_ = todo[0], todo[3]
        a, b = p, np.roll(p, -1, 1)
        L = np.linalg.norm(b - a, axis=2)
        hit, at = np.full(len(p), -1), np.zeros((len(p), 3))
        for k in range(3):
            j = np.flatnonzero((hit < 0) & (L[:, k] > short))
            if not len(j):
                continue
            mid, t = (a[j, k] + b[j, k]) / 2, (b[j, k] - a[j, k]) / L[j, k][:, None]
            C = tree.query_ball_point(mid, L[j, k] / 2)
            n = np.array([len(c) for c in C])
            i, v = np.repeat(np.arange(len(j)), n), np.concatenate([np.asarray(c, int) for c in C]) if n.sum() else np.zeros(0, int)
            d = V[v] - mid[i]
            s = np.einsum("ij,ij->i", d, t[i])
            ok = (np.linalg.norm(d - s[:, None] * t[i], axis=1) < near) & (np.abs(s) < L[j, k][i] / 2 - 0.01)
            i, v, s = i[ok], v[ok], np.abs(s[ok])
            o = np.lexsort((s, i))
            i, first = np.unique(i[o], return_index=True)
            hit[j[i]], at[j[i]] = k, V[v[o][first]]
        cut = hit >= 0
        done.append([X[~cut] for X in todo])
        if not cut.any():
            break
        roll = (np.arange(3) + hit[cut][:, None]) % 3  # le côté coupé devient ab
        A, B, C3 = ([np.take_along_axis(X[cut], roll[..., None], 1)[:, q] for X in todo[:3]] for q in range(3))
        w = (np.linalg.norm(at[cut] - A[0], axis=1) / np.linalg.norm(B[0] - A[0], axis=1))[:, None]
        M = [at[cut], *(x * (1 - w) + y * w for x, y in zip(A[1:], B[1:]))]
        todo = [np.concatenate([np.stack([x, m_, c], 1), np.stack([m_, y, c], 1)]) for x, y, c, m_ in zip(A, B, C3, M)] + [np.r_[src_[cut], src_[cut]]]
    else:
        done.append(todo)
    return tuple(np.concatenate(x) for x in zip(*done))


def split(P, N, U, src, S):
    """Coupe au milieu les côtés marqués dans S (ab, bc, ca). Deux triangles voisins coupent pareil leur côté commun."""
    # Triangles obtenus : 0-2 sommets, 3-5 milieux de ab, bc, ca.
    CASE = {0: [(0, 1, 2)], 1: [(0, 3, 2), (3, 1, 2)], 2: [(0, 1, 4), (0, 4, 2)], 4: [(0, 1, 5), (5, 1, 2)],
            3: [(3, 1, 4), (0, 3, 4), (0, 4, 2)], 6: [(4, 2, 5), (0, 1, 4), (0, 4, 5)], 5: [(0, 3, 5), (3, 1, 2), (3, 2, 5)],
            7: [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]}
    out, code = [[], [], [], []], S @ [1, 2, 4]
    for c, T in CASE.items():
        j = np.flatnonzero(code == c)
        if len(j):
            full = [np.concatenate([X[j], (X[j] + np.roll(X[j], -1, 1)) / 2], 1) for X in (P, N, U)]
            for t in T:
                for q, X in zip(out, full):
                    q.append(X[:, list(t)])
                out[3].append(src[j])
    P, N, U, src = (np.concatenate(x) for x in out)
    return P, N / np.maximum(np.linalg.norm(N, axis=-1), 1e-9)[..., None], U, src


def follow(m, i0, roofs, facades=(), lod=0):
    """Fait suivre aux façades relevées, lots de m depuis i0, la flèche de l'égout qu'elles portent (l'ondulation reste au-dessus).

    roofs : ce que renvoient `roof.build` et `param.build`. Un pignon (`top`) est dessiné d'après photo : il ne bouge pas."""
    roofs = [(r.info.get("souple"), unary_union([g for g, _ in r.cells])) for r in roofs if r is not None and r.cells]
    if i0 >= len(m.P) or not any(s for s, _ in roofs):
        return
    F = [Covered(f) for f in facades]
    span = lambda fs: [LineString([f.a, f.b]) for f in fs]
    fixed, free = span([f for f in F if len(f.top) > 2]), span([f for f in F if len(f.top) <= 2])

    def owner(P):
        c = shapely.points(P[..., :2].mean(1))
        d = np.array([shapely.distance(g, c) for _, g in roofs])
        o = np.argmin(np.round(d, 2), 0)
        if fixed:
            near = lambda G: np.min([shapely.distance(g, c) for g in G], 0) if G else np.inf
            o[near(fixed) < near(free) - 1e-3] = -1
        return o
    for j, (s, _) in enumerate(roofs):
        if s and s.fe:
            s = copy.copy(s)
            s.amp, s.creux, s.coyau = 0.0, 0.0, {}
            s.apply(m, i0, (0.008, 0.02, 0.06)[min(lod, 2)], lambda P: owner(P) != j)


# ---------------------------------------------------------------- niveau 2


def simple(m, r, state, shell, context=()):
    """Volume et couleurs : pans réunis, murs visibles, lucarnes réduites à une boîte si le compte le permet."""
    from . import dormers as D

    r, facades, soft = prepare(r, state, context, 2, placed(m, state))
    if not r.cells:
        explicit(m, r, 2)
        return r
    edges = half_edges(r)
    classify(edges, r, context, facades)
    n0, i0, height = m.ntris, len(m.P), soft.height if soft else r.height
    cells = [g for g, _ in r.cells]
    small = shapely.coverage_simplify(cells, 0.3, simplify_boundary=False) if len(cells) > 6 and shapely.coverage_is_valid(cells) else cells
    for g, (_, k) in zip(small, r.cells):
        p = r.planes[k]
        lift(m, g, p, p.mat, p.tint)
    joints(m, r, edges, Around(r, context))
    explicit(m, r, 2)
    if soft:
        soft.apply(m, i0, 0.06)
    walls(m, r, edges, facades, context, 2, soft)
    boxes = sorted([*r.dormers], key=lambda d: -d["w"] * (d["ridge"] - d["base"]))
    for d in boxes:
        if m.ntris - n0 > 135:
            break
        geo = D.outline(d, height, soft is not None)
        box_dormer(m, d, geo)
    for c in r.chimneys:
        if m.ntris - n0 > 138:
            break
        D.build_chimney(m, c, height, 2)
    return r


def box_dormer(m, d, geo):
    """Lucarne lointaine : dessus, façade et joues d'une pièce."""
    at, hw = geo["at"], geo["hw"]
    zb, ze, zr = d["base"] - 0.05, d["eave"], d["ridge"]
    e = max(np.mean(geo["ends"]), 0.1)
    A, B = at(-hw, 0), at(hw, 0)
    if d["kind"] == "appentis":
        zz = ze + d["slope"] * e
        C, D_ = at(hw, e), at(-hw, e)
        m.quad(p3(A, ze), p3(B, ze), p3(C, zz), p3(D_, zz), d["mat"], d["tint"])
        front = [p3(A, zb), p3(B, zb), p3(B, ze), p3(A, ze)]
    else:
        R0, R1 = at(0, 0), at(0, max(e, Polygon(geo["cut"]).length / 5))
        C, D_ = at(hw, e), at(-hw, e)
        m.quad(p3(B, ze), p3(C, ze), p3(R1, zr), p3(R0, zr), d["mat"], d["tint"])
        m.quad(p3(D_, ze), p3(A, ze), p3(R0, zr), p3(R1, zr), d["mat"], d["tint"])
        zz = ze
        front = [p3(A, zb), p3(B, zb), p3(B, ze), p3(R0, zr), p3(A, ze)]
    m.poly(front, "bois_peint", "#8b8780", lm=False)
    m.tris([[p3(B, zb), p3(C, zz), p3(B, ze)], [p3(D_, zz), p3(A, zb), p3(A, ze)]], np.zeros((2, 3, 2)), d["mat"], d["tint"])
