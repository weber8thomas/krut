"""Sols d'un îlot ou d'un secteur : chaussées, trottoirs, bordures, cours, quais et eau.

    build(m, polygon, epoch, lod=0)

Les faces, matières et altitudes viennent de data/work/ground/<époque>.npz (pipeline/ground_data.py).
Deux polygones voisins construits séparément se raccordent : sommets, altitudes et coutures ne
dépendent que du plan commun, jamais du polygone demandé.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon

WORK = Path(__file__).resolve().parents[2] / "data" / "work" / "ground"
STEP = 2.0
WATER = 0.03
FLUSH = 0.035  # en dessous, deux faces voisines se raccordent sans ressaut
SKIRT = 0.3  # jupe sous le bord du polygone : cache les jours entre niveaux de détail
NOSE = 0.025  # arrondi des bordures
PAVED = {"pave_beton", "pave_gres", "dalle_granit"}
PAVER = 0.2  # longueur des pavés de béton dans la texture ; une face peut en demander de plus longs
ROW = {"pave_gres": 0.205}  # pas des rangs dans la texture, mesuré sur l'image
BASE, TOL, LEAF = (4.0, 8.0, 16.0), (0.012, 0.035, 0.12), (1.0, 2.0, 8.0)


def polys_of(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-4]


# ---------------------------------------------------------------- plan

class Plan:
    """Faces et champs d'altitude d'une époque."""

    def __init__(self, epoch):
        self.epoch = epoch
        with np.load(WORK / f"{epoch}.npz") as f:
            d = {k: f[k] for k in f.files}
        self.x0, _, _, self.y1 = d["extent"]
        self.res = float(d["res"])
        self.z_, a = {}, 0
        for i, pos, sh in zip(d["champ_ids"], d["champ_pos"], d["champ_shape"]):
            z = d["champ_z"][a:a + sh[0] * sh[1]].reshape(sh)
            a += sh[0] * sh[1]
            self.z_[int(i)] = (int(pos[0]), int(pos[1]), z)
        self.axes, self.axe = {}, []
        if "axes" in d:
            off = d["axes_off"]
            for k, n in enumerate(d["axes_nom"]):
                self.axe.append(extend(smooth(d["axes"][off[k]:off[k + 1]])))
                self.axes.setdefault(str(n), []).append(self.axe[-1])
        off = d["culees_off"]
        self.banks = {}
        for k, n in enumerate(d["culees_pont"]):
            self.banks.setdefault(int(n), []).append(LineString(d["culees"][off[k]:off[k + 1]]))
        self.banks = {n: shapely.unary_union(ls) for n, ls in self.banks.items()}
        self.d, self.lod_, self.pave_, self.angle_, self.rue_ = d, {}, {}, {}, {}

    def deck(self, n, xy):
        """Épaisseur du tablier du pont n : arche surbaissée, plus haute au milieu de la rivière."""
        t = shapely.distance(shapely.points(np.asarray(xy, "f8").reshape(-1, 2)), self.banks[n])
        half = max(self.half(n), 1.0)
        return 0.55 + min(0.07 * half, 1.1) * np.clip(1 - t / half, 0, 1) ** 2

    @lru_cache(maxsize=32)
    def half(self, n):
        g = getattr(self.banks[n], "geoms", [self.banks[n]])
        g = sorted(g, key=lambda q: -q.length)
        return g[0].distance(g[1]) / 2 if len(g) > 1 else 6.0

    def paving(self, k, i):
        """Repère du pavage d'une face : (axe de rue, None) ou (None, angle)."""
        if (k, i) in self.pave_:
            return self.pave_[k, i]
        polys, _, att = self.lod(k)
        q, name = polys[i], str(att["nom"][i])
        lines = self.axes.get(name)
        out = None
        if np.isfinite(att["ang"][i]):  # relevé sur photo
            out = (None, math.radians(float(att["ang"][i])))
        elif att["axe"][i] >= 0:  # époques passées : une face par rue, dont l'axe est connu
            out = (self.rue(int(att["axe"][i])), None)
        elif lines and 2 * q.area / q.length <= 7:
            c = q.representative_point()
            l = min(lines, key=lambda g: g.distance(c))
            r = stretch(l, shapely.get_coordinates(shapely.segmentize(q.exterior, 1.0)))
            if np.abs(r - 1).max() < 0.12:
                out = (l, None)
            elif l.distance(c) < 12:
                s = l.project(c)
                e = np.subtract(l.interpolate(s + 1).coords[0], l.interpolate(s - 1).coords[0])
                out = (None, float(np.round(np.arctan2(e[1], e[0]) % np.pi, 2)))
        self.pave_[k, i] = out or (None, self.angle(k, int(att["champ"][i]), name))
        return self.pave_[k, i]

    def rue(self, axe):
        """Axe d'une rue, lissé juste assez pour que ses pavés gardent leur taille à 20 % près ; une droite s'il le faut."""
        if axe not in self.rue_:
            polys, _, att = self.lod(0)
            faces = polys[(att["axe"] == axe) & (att["cls"] != "caniveau")]
            tours = [shapely.get_coordinates(shapely.segmentize(q.exterior, 1.0)) for q in faces]
            for s in (0, 4, 8, 16, 32):
                l = lisse(self.axe[axe], s)
                if max(np.abs(stretch(l, t) - 1).max() for t in tours) < 0.2:
                    break
            else:
                zone = shapely.union_all(faces)
                d = np.diff(shapely.get_coordinates(shapely.segmentize(self.axe[axe], 1.0).intersection(zone.buffer(1))), axis=0)
                d = d[np.hypot(*d.T) < 1.01]
                a = np.angle(np.sum(np.hypot(*d.T) * np.exp(2j * np.arctan2(d[:, 1], d[:, 0])))) / 2 if len(d) else 0.0
                c, v = np.asarray(zone.centroid.coords[0]), 1000 * np.array([np.cos(a), np.sin(a)])
                l = LineString([c - v, c + v])
            self.rue_[axe] = l
        return self.rue_[axe]

    def angle(self, k, champ, name):
        """Direction commune d'une surface d'origine, même coupée en carreaux : grand côté de son rectangle englobant."""
        if (k, champ, name) not in self.angle_:
            polys, _, att = self.lod(k)
            g = polys[(att["champ"] == champ) & (att["nom"] == name) & np.isin(att["mat"], list(PAVED))]
            r = np.asarray(shapely.minimum_rotated_rectangle(shapely.multipolygons(g)).exterior.coords)
            e = max((r[1] - r[0], r[2] - r[1]), key=lambda v: np.hypot(*v))
            self.angle_[k, champ, name] = float(np.round(np.arctan2(e[1], e[0]) % np.pi, 2))
        return self.angle_[k, champ, name]

    def lod(self, k):
        if k not in self.lod_:
            d = self.d
            p = shapely.from_ragged_array(shapely.GeometryType.POLYGON, d[f"coords{k}"], (d[f"rings{k}"], d[f"polys{k}"]))
            att = {a: d[f"{a}{k}"] for a in ("cls", "mat", "tint", "nom", "champ", "pont")}
            n = len(p)
            att["ang"], att["lon"], att["rang"], att["axe"] = (d.get(f"{a}{k}", np.full(n, v)) for a, v in (("ang", np.nan), ("lon", 0.0), ("rang", 0.0), ("axe", -1)))
            self.lod_[k] = (p, STRtree(p), att)
        return self.lod_[k]

    def z(self, champ, xy):
        """Altitude du champ aux points xy (interpolation bilinéaire, valeurs prolongées au bord)."""
        xy = np.asarray(xy, "f8").reshape(-1, 2)
        if champ < 0:
            return np.full(len(xy), WATER if champ == -1 else WATER + 0.61)
        i0, j0, z = self.z_[int(champ)]
        h, w = z.shape
        u = np.clip((xy[:, 0] - self.x0) / self.res - 0.5 - j0, 0, w - 1.001)
        v = np.clip((self.y1 - xy[:, 1]) / self.res - 0.5 - i0, 0, h - 1.001)
        i, j = v.astype(int), u.astype(int)
        a, b = v - i, u - j
        i1, j1 = np.minimum(i + 1, h - 1), np.minimum(j + 1, w - 1)
        q = np.stack([z[i, j], z[i, j1], z[i1, j], z[i1, j1]], 1).astype("f8")
        c = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], 1)
        ok = np.isfinite(q)
        s = (c * ok).sum(1)
        out = np.where(s > 1e-6, (np.where(ok, q, 0) * c).sum(1) / np.maximum(s, 1e-9), np.nan)
        if np.isnan(out).any():
            ii, jj = np.nonzero(np.isfinite(z))
            for k in np.nonzero(np.isnan(out))[0]:
                n = np.argmin((ii - v[k]) ** 2 + (jj - u[k]) ** 2)
                out[k] = z[ii[n], jj[n]]
        return out

    def normal(self, champ, xy, e=0.4):
        if champ < 0:
            return np.tile([0.0, 0, 1], (len(xy), 1))
        gx = (self.z(champ, xy + (e, 0)) - self.z(champ, xy - (e, 0))) / (2 * e)
        gy = (self.z(champ, xy + (0, e)) - self.z(champ, xy - (0, e))) / (2 * e)
        n = np.stack([-np.clip(gx, -2, 2), -np.clip(gy, -2, 2), np.ones(len(xy))], 1)
        return n / np.linalg.norm(n, axis=1)[:, None]


def extend(c, by=300.0):
    a, b = c[0] - c[1], c[-1] - c[-2]
    return LineString(np.vstack([c[0] + a / np.linalg.norm(a) * by, c, c[-1] + b / np.linalg.norm(b) * by]))


@lru_cache(maxsize=4)
def plan(epoch):
    return Plan(str(epoch))


def ground_z(x, y, epoch, clearance=0.0):
    """Altitude du sol fini en un ou plusieurs points (mobilier, arbres)."""
    P = plan(epoch)
    polys, tree, att = P.lod(0)
    xy = np.stack([np.atleast_1d(x), np.atleast_1d(y)], 1).astype("f8")
    pts = shapely.points(xy)
    out = np.full(len(xy), np.nan)
    i, j = tree.query(pts, predicate="intersects")
    far = np.setdiff1d(np.arange(len(xy)), i)
    if len(far):
        q = tree.query_nearest(pts[far], all_matches=False)
        i, j = np.r_[i, far[q[0]]], np.r_[j, q[1]]
    for a, b in zip(i, j):
        z = P.z(att["champ"][b], xy[a:a + 1])[0]
        out[a] = z if np.isnan(out[a]) else max(out[a], z)
    return out + clearance


# ---------------------------------------------------------------- triangulation

def jitter(p):
    """Décalage infime et reproductible : earcut ne supprime plus les sommets alignés."""
    k = np.round(p * 1e3).astype("i8")
    h = (k[:, 0] * 73856093 ^ k[:, 1] * 19349663) & 0xFFFF
    return p + np.stack([(h & 255) / 255 - 0.5, (h >> 8) / 255 - 0.5], 1) * 2e-5


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def lawson(P, T, rounds=200):
    """Bascule les diagonales jusqu'à la triangulation de Delaunay contrainte (les bords ne bougent pas)."""
    T = T.copy()
    for _ in range(rounds):
        n = len(T)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        opp, tri = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]), np.tile(np.arange(n), 3)
        lo, hi = e.min(1), e.max(1)
        o = np.lexsort((hi, lo))
        same = (lo[o][1:] == lo[o][:-1]) & (hi[o][1:] == hi[o][:-1])
        a, b = o[:-1][same], o[1:][same]
        i, j, c, d, ta, tb = e[a, 0], e[a, 1], opp[a], opp[b], tri[a], tri[b]
        A, B, C, D = P[i], P[j], P[c], P[d]
        # Triangles (i, j, c) et (j, i, d) : cotangentes des angles opposés.
        ca, cb = cross2(A - C, B - C), cross2(B - D, A - D)
        da, db = ((A - C) * (B - C)).sum(1), ((B - D) * (A - D)).sum(1)
        bad = da * cb + db * ca < -1e-9
        n1, n2 = cross2(D - C, B - C), cross2(A - C, D - C)  # aires des triangles après bascule
        bad &= (n1 > 1e-9) & (n2 > 1e-9)
        k = np.nonzero(bad)[0]
        if not len(k):
            break
        # Ensemble indépendant : chaque triangle n'est touché qu'une fois par passe.
        rank = (k * 2654435761) % 4294967291
        r = np.full(n, np.iinfo("i8").max)
        np.minimum.at(r, ta[k], rank)
        np.minimum.at(r, tb[k], rank)
        s = k[(r[ta[k]] == rank) & (r[tb[k]] == rank)]
        T[ta[s]] = np.stack([c[s], d[s], j[s]], 1)
        T[tb[s]] = np.stack([d[s], c[s], i[s]], 1)
    return T


def triangulate(q, inner=()):
    """Polygone à trous et points intérieurs -> sommets (N,2), triangles (M,3) en sens direct."""
    rings = [np.asarray(r.coords)[:-1, :2] for r in (q.exterior, *q.interiors)]
    P = np.vstack([*rings, np.asarray(inner, "f8").reshape(-1, 2)])
    ends = np.r_[np.cumsum([len(r) for r in rings]), len(P) - np.arange(len(inner))[::-1]].astype("u4")
    o = P.mean(0)
    J = jitter(P) - o
    T = earcut.triangulate_float64(J, ends).reshape(-1, 3).astype(int)
    if cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).sum() < 0:
        T = T[:, ::-1]
    return P, lawson(J, T)


def lattice(P, champ, q, lod):
    """Points intérieurs : carrés de la grille commune, divisés là où le terrain se courbe."""
    b, tol, leaf = BASE[lod], TOL[lod], LEAF[lod]
    if champ < 0 or q.area < 3:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = q.bounds
    X, Y = np.meshgrid(np.arange(np.floor(x0 / b), np.ceil(x1 / b)) * b, np.arange(np.floor(y0 / b), np.ceil(y1 / b)) * b)
    cell, out, h = np.stack([X.ravel(), Y.ravel()], 1), [], b
    shapely.prepare(q)
    while len(cell):
        cell = cell[shapely.intersects(q, shapely.box(cell[:, 0], cell[:, 1], cell[:, 0] + h, cell[:, 1] + h))]
        if not len(cell):
            break
        c = [cell, cell + (h, 0), cell + (h, h), cell + (0, h)]
        out += c
        if h <= leaf:
            break
        z = np.stack([P.z(champ, p) for p in c], 1)
        dev = np.zeros(len(cell))
        for s, t in ((0.5, 0.5), (0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5), (0.25, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25)):
            w = np.array([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t])
            dev = np.maximum(dev, np.abs(P.z(champ, cell + (s * h, t * h)) - z @ w))
        cell = cell[dev > tol]
        h /= 2
        cell = np.concatenate([cell, cell + (h, 0), cell + (h, h), cell + (0, h)]) if len(cell) else cell
    p = np.unique(np.concatenate(out), axis=0) if out else np.zeros((0, 2))
    pt = shapely.points(p)
    p = p[shapely.contains(q, pt) & (shapely.distance(q.boundary, pt) > 0.12 * b)]
    return p


# ---------------------------------------------------------------- construction

def border_on_grid(polygon, step=STEP):
    """Ajoute au contour les points où il croise la grille commune : mêmes sommets pour les deux voisins."""
    def ring(r):
        c = np.round(np.asarray(r.coords)[:, :2], 4)
        out = []
        for a, b in zip(c[:-1], c[1:]):
            rev = tuple(b) < tuple(a)
            p, q = (b, a) if rev else (a, b)
            d, t = q - p, [0.0]
            k = int(np.argmax(np.abs(d)))
            if abs(d[k]) > 1e-6:
                g = np.arange(np.ceil(min(p[k], q[k]) / step - 1e-9), np.floor(max(p[k], q[k]) / step + 1e-9) + 1) * step
                t += [v for v in sorted((g - p[k]) / d[k]) if 1e-3 < v < 1 - 1e-3]
            s = np.round(p + d * np.array([*t, 1.0])[:, None], 4)
            out.append((s[::-1] if rev else s)[:-1])
        return np.vstack(out)
    return Polygon(ring(polygon.exterior), [ring(r) for r in polygon.interiors])


def rounded(q):
    """Coordonnées au dixième de millimètre, sommets doublés retirés."""
    def ring(r):
        c = np.round(np.asarray(r.coords)[:-1, :2], 4)
        c = c[np.any(c != np.roll(c, 1, 0), axis=1)]
        return c
    e = ring(q.exterior)
    if len(e) < 3:
        return None
    p = Polygon(e, [h for h in map(ring, q.interiors) if len(h) > 2])
    return shapely.geometry.polygon.orient(p) if p.area > 1e-4 else None


def key(p):
    k = np.round(np.asarray(p) * 1e4).astype("i8")
    return k[:, 0] * 100_000_000_0 + k[:, 1]


def frame_uv(P, k, att, i, xy):
    """UV en mètres. Pavages : dans l'axe de la rue ; places et grandes surfaces : un seul repère par surface d'origine.

    Rien ne dépend du polygone demandé : le motif continue d'un îlot à l'autre."""
    mat = str(att["mat"][i])
    uv = xy
    if mat in PAVED:
        line, angle = P.paving(k, i)
        uv = along(line, xy) if line is not None else xy @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        if att["lon"][i] > 0:  # pavés plus longs que ceux de la texture
            uv = uv * (PAVER / float(att["lon"][i]), 1.0)
        if mat == "pave_gres" and str(att["cls"][i]) != "caniveau":  # rangs en travers de la rue, sauf au caniveau
            uv = np.stack([uv[:, 1], -uv[:, 0]], 1)
        if att["rang"][i] > 0:  # pas des rangs mesuré sur photo
            uv = uv * (ROW.get(mat, float(att["rang"][i])) / float(att["rang"][i]))
    # Décalage d'un nombre entier de dalles : petites valeurs, sans couture.
    s = tile_size(mat)
    return uv - np.round(uv.mean(0) / s) * s


@lru_cache(maxsize=64)
def tile_size(mat):
    f = Path(__file__).resolve().parents[2] / "web" / "public" / "textures" / "materials.json"
    try:
        return float(json.loads(f.read_text(encoding="utf-8"))[mat]["size"])
    except (OSError, KeyError, ValueError):
        return 1.0


def smooth(c, rounds=3):
    """Arrondit les coudes d'un axe (Chaikin), pour que le pavage tourne sans s'étirer."""
    for _ in range(rounds):
        c = np.vstack([c[:1], np.stack([0.75 * c[:-1] + 0.25 * c[1:], 0.25 * c[:-1] + 0.75 * c[1:]], 1).reshape(-1, 2), c[-1:]])
    return c


def lisse(l, s):
    """Axe adouci sur une longueur s (mètres)."""
    if not s:
        return l
    c = shapely.get_coordinates(shapely.line_interpolate_point(l, np.arange(0, l.length, 1.0)))
    n = 3 * s
    a, b = c[0] - c[1], c[-1] - c[-2]
    c = np.vstack([c[0] + a * np.arange(n, 0, -1)[:, None], c, c[-1] + b * np.arange(1, n + 1)[:, None]])
    g = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2)
    return LineString(np.stack([np.convolve(c[:, i], g / g.sum(), "valid") for i in (0, 1)], 1))


def stretch(line, xy):
    """Étirement du repère de la rue le long d'un contour : 1 sans déformation."""
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    e = np.linalg.norm(np.diff(along(line, xy), axis=0), axis=1)
    r = (e / np.maximum(d, 1e-9))[d > 0.25]
    return r if len(r) else np.ones(1)


def along(l, xy):
    s = shapely.line_locate_point(l, shapely.points(xy))
    a = shapely.get_coordinates(shapely.line_interpolate_point(l, np.maximum(s - 0.05, 0)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(l, np.minimum(s + 0.05, l.length)))
    t = b - a
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    return np.stack([s, cross2(t, xy - (a + b) / 2)], 1)


def build(m, polygon, epoch, lod=0):
    P = plan(epoch)
    polys, tree, att = P.lod(lod)
    zone = border_on_grid(polygon)
    shapely.prepare(zone)
    hit = np.sort(tree.query(zone, predicate="intersects"))
    whole = shapely.contains_properly(zone, polys[hit])
    F = []
    for i, w in zip(hit, whole):
        for q in [polys[i]] if w else polys_of(shapely.intersection(polys[i], zone)):
            q = rounded(q)
            if q is not None:
                F += [(int(i), p) for p in polys_of(q if q.is_valid else q.buffer(0))]
    if not F:
        return m
    # Triangulation de chaque face.
    mesh = []
    for i, q in F:
        v, t = triangulate(q, lattice(P, att["champ"][i], q, lod))
        mesh.append((v, t, sum(len(r.coords) - 1 for r in (q.exterior, *q.interiors))))
    Z = heights(P, att, polys, tree, F, mesh)
    edges = walls(m, P, att, polys, tree, zone, F, mesh, Z, lod)
    for k, ((i, q), (v, t, nb)) in enumerate(zip(F, mesh)):
        cls, mat = str(att["cls"][i]), str(att["mat"][i])
        xy, z = v.copy(), Z[k]
        n = P.normal(att["champ"][i], v)
        chain = edges.get(k)
        if chain is not None and cls in ("bordure", "caniveau"):
            lines, move = chain
            mid = v[t].mean(1)
            near = nearest(lines, mid)
            uvt = np.empty((len(t), 3, 2))
            for j in np.unique(near):
                uvt[near == j] = along(lines[j], v)[t[near == j]]
            # Loin de toute bordure, ou au bout d'une ligne qui écrase la texture : le repère de la rue.
            a, b = (np.abs(cross2(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])) for q in (v[t], uvt))
            loin = (shapely.distance(shapely.multilinestrings(lines), shapely.points(mid)) > 0.45) | (b < 0.5 * a)
            uvt[loin] = frame_uv(P, lod, att, i, v)[t[loin]]
            if cls == "bordure" and lod == 0:
                xy[:nb] += move
                L = np.linalg.norm(move, axis=1)
                r = L > 1e-6
                n[:nb][r] -= np.c_[move[r] / L[r, None] * 0.45, np.zeros(r.sum())]
                n[:nb][r] /= np.linalg.norm(n[:nb][r], axis=1)[:, None]
        else:
            uvt = frame_uv(P, lod, att, i, v)[t]
        p3 = np.c_[xy, z]
        m.tris(p3[t], uvt, mat, str(att["tint"][i]), n=n[t], lm=cls not in ("bordure", "caniveau", "marquage", "rail"))
        if att["pont"][i]:
            # Sous le tablier : l'eau continue, et la sous-face de l'arche.
            w = np.c_[v, np.full(len(v), WATER)]
            m.tris(w[t], v[t], "eau", "#3a4139", lm=False)
            u = np.c_[v, z - P.deck(int(att["pont"][i]), v)]
            m.tris(u[t][:, ::-1], v[t][:, ::-1], "metal_peint", "#6b746c", lm=False)
    culees(m, P, zone)
    return m


def culees(m, P, zone):
    """Culées des ponts : parement de grès entre l'eau et le tablier, tourné vers la rivière."""
    for n, g in P.banks.items():
        g = shapely.intersection(shapely.segmentize(g, 2.0), zone)
        for l in getattr(g, "geoms", [g]):
            if l.geom_type != "LineString" or l.length < 0.05:
                continue
            c = np.asarray(l.coords)[:, :2]
            for a, b in zip(c[:-1], c[1:]):
                d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
                # Le parement regarde l'autre culée.
                far = max(getattr(P.banks[n], "geoms", [P.banks[n]]), key=lambda q: q.distance(Point(a)))
                if np.dot(np.array([d[1], -d[0]]), np.asarray(far.centroid.coords[0]) - a) < 0:
                    a, b = b, a
                top = ground_z(*np.stack([a, b]).T, P.epoch) - P.deck(n, np.stack([a, b]))
                L = float(np.hypot(*(b - a)))
                p = np.array([[*a, WATER - 0.6], [*b, WATER - 0.6], [*b, top[1]], [*a, top[0]]])
                u = np.array([[0, 0], [L, 0], [L, top[1] - WATER + 0.6], [0, top[0] - WATER + 0.6]])
                m.tris(p[[[0, 1, 2], [0, 2, 3]]], u[[[0, 1, 2], [0, 2, 3]]], *WALL["quai"], lm=False)


def heights(P, att, polys, tree, F, mesh):
    """Altitudes par face ; les faces voisines presque de niveau partagent la moyenne de leurs champs."""
    own = [P.z(att["champ"][i], v) for (i, _), (v, _, _) in zip(F, mesh)]
    xy = np.vstack([v[:nb] for v, _, nb in mesh])
    ks = key(xy)
    u, first, inv = np.unique(ks, return_index=True, return_inverse=True)
    pts = shapely.points(xy[first])
    a, b = tree.query(pts, predicate="dwithin", distance=1.5e-3)
    ch = att["champ"][b]
    pair = np.unique(np.stack([a, ch], 1), axis=0)
    # Seuls les sommets touchant plusieurs champs demandent un accord.
    cnt = np.bincount(pair[:, 0], minlength=len(u))
    pair = pair[cnt[pair[:, 0]] > 1]
    val = {}
    for c in np.unique(pair[:, 1]):
        s = pair[pair[:, 1] == c, 0]
        for q, z in zip(s, P.z(c, xy[first][s])):
            val.setdefault(int(q), []).append((float(z), int(c)))
    fixed = {}
    for q, zs in val.items():
        zs = sorted(z for z in zs if z[1] >= 0)
        if not zs:
            continue  # rien que de l'eau autour de ce sommet
        run = zs[:1]
        for z in zs[1:] + [(1e9, 0)]:
            if z[0] - run[-1][0] < FLUSH:
                run.append(z)
                continue
            if len(run) > 1:
                w = sum(r[0] for r in run) / len(run)
                fixed.update({(q, r[1]): w for r in run})
            run = [z]
    s = 0
    for (i, _), z, (_, _, nb) in zip(F, own, mesh):
        c = int(att["champ"][i])
        for k in range(nb):
            w = fixed.get((int(inv[s + k]), c))
            if w is not None:
                z[k] = w
        s += nb
    return own


MODERN = ("beton", "#b3aea4")  # murets et margelles d'après-guerre
WALL = {"bordure": ("bordure_granit", "#a6a39d"), "quai": ("gres_taille", "#a5897a"), "mur": ("gres_taille", "#9c8c80")}


def walls(m, P, att, polys, tree, zone, F, mesh, Z, lod):
    """Faces verticales : bordures, quais, murets, et jupe au bord. Renvoie {face: (ligne de bordure, retrait des sommets)}."""
    A, B, own = [], [], []
    za, zb, ia, ib = [], [], [], []
    for k, ((i, q), (v, _, nb)) in enumerate(zip(F, mesh)):
        s = 0
        for r in (q.exterior, *q.interiors):
            n = len(r.coords) - 1
            a = np.arange(s, s + n)
            b = np.r_[a[1:], s]
            A.append(v[a])
            B.append(v[b])
            za.append(Z[k][a])
            zb.append(Z[k][b])
            own.append(np.full(n, k))
            ia.append(a)
            ib.append(b)
            s += n
    A, B, za, zb, own, ia, ib = (np.concatenate(x) for x in (A, B, za, zb, own, ia, ib))
    ka, kb = key(A), key(B)
    lo, hi = np.minimum(ka, kb), np.maximum(ka, kb)
    o = np.lexsort((hi, lo))
    lo, hi = lo[o], hi[o]
    new = np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])]
    start = np.nonzero(new)[0]
    size = np.diff(np.r_[start, len(o)])
    face_i = np.array([i for i, _ in F])
    champ, cls = att["champ"][face_i], att["cls"][face_i]
    quads = []  # (arête haute, z bas a, z bas b, type)
    for s in start[size >= 2]:
        e, f = o[s], o[s + 1]
        fa, fb = za[f] if ka[f] == ka[e] else zb[f], zb[f] if ka[f] == ka[e] else za[f]
        if za[e] + zb[e] < fa + fb:
            e, f = f, e
            fa, fb = za[f] if ka[f] == ka[e] else zb[f], zb[f] if ka[f] == ka[e] else za[f]
        if max(za[e] - fa, zb[e] - fb) > 0.004:
            quads.append((e, min(fa, za[e]), min(fb, zb[e]), own[f]))
    # Bord du polygone : jupe, et mur si la face d'en face, dans l'autre îlot, est plus basse.
    single = o[start[size == 1]]
    if len(single):
        mid = (A[single] + B[single]) / 2
        on = shapely.dwithin(zone.boundary, shapely.points(mid), 1e-3)
        d = B[single] - A[single]
        out = mid + np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None] * 0.02
        q = dict(zip(*map(np.ndarray.tolist, tree.query(shapely.points(out), predicate="within"))))
        for r, e in enumerate(single):
            if not on[r]:
                continue
            c = champ[own[e]]
            low = [za[e], zb[e]]
            j = q.get(r)
            if j is not None and att["champ"][j] != c:
                low = [float(x) for x in P.z(att["champ"][j], np.stack([A[e], B[e]]))]
            if max(za[e] - low[0], zb[e] - low[1]) > FLUSH:
                quads.append((e, min(low[0], za[e]), min(low[1], zb[e]), None))
            elif cls[own[e]] != "eau":
                quads.append((e, za[e] - SKIRT, zb[e] - SKIRT, "jupe"))
    # Sommets retirés pour l'arrondi de la bordure.
    push = {}
    chain = {}
    for e, la, lb, f in quads:
        k = own[e]
        if cls[k] == "bordure" and f != "jupe":
            chain.setdefault(k, []).append(e)
            if f is not None and cls[f] == "caniveau":
                chain.setdefault(f, []).append(e)
            if za[e] - la > 0.03 or zb[e] - lb > 0.03:
                d = B[e] - A[e]
                n = np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-9)
                for idx in (ia[e], ib[e]):
                    push.setdefault((k, int(idx)), []).append(n)
    for s in start[size >= 2]:  # caniveau contre bordure abaissée : garde un axe pour les UV
        e, f = o[s], o[s + 1]
        for x, y in ((e, f), (f, e)):
            if cls[own[x]] == "bordure" and cls[own[y]] in ("caniveau", "chaussee"):
                chain.setdefault(own[x], []).append(x)
                chain.setdefault(own[y], []).append(x)
    nose = NOSE if lod == 0 else 0.0

    def moved(k, idx):
        n = push.get((k, int(idx)))
        if not n:
            return np.zeros(2)
        n = np.mean(n, 0)
        return -n / max(float(n @ n), 0.4) * nose
    res = {}
    for k, es in chain.items():
        es = list(dict.fromkeys(es))
        nb = mesh[k][2]
        res[k] = (stitched(A[es], B[es]), np.array([moved(k, j) for j in range(nb)]))
    batch = {}
    for e, la, lb, f in quads:
        k = own[e]
        a, b, ha, hb = A[e], B[e], za[e], zb[e]
        d = b - a
        L = np.hypot(*d)
        if L < 1e-4:
            continue
        nrm = np.array([d[1], -d[0], 0]) / L
        wet = f is not None and f != "jupe" and cls[f] == "eau" or f is None and min(la, lb) <= WATER + 0.01
        drop = max(ha - la, hb - lb)
        if f == "jupe":
            mat = (str(att["mat"][F[k][0]]), str(att["tint"][F[k][0]]))
        else:
            kind = "quai" if wet else "bordure" if drop < 0.3 or cls[k] == "bordure" else "mur"
            mat = MODERN if kind == "mur" and P.epoch in ("1978", "2026") else WALL[kind]
        pont = int(att["pont"][F[k][0]])
        if wet and pont:
            mat = ("metal_peint", "#7f8a80")
            la, lb = ha - float(P.deck(pont, a)[0]), hb - float(P.deck(pont, b)[0])
        elif wet:
            la, lb = WATER - 0.6, WATER - 0.6
        ls = res[k][0] if k in res else None
        u0 = float(ls[nearest(ls, (a + b)[None] / 2)[0]].project(Point(a))) if ls else float(a @ (d / L))
        na = nb_ = nrm
        if cls[k] == "bordure" and nose and f != "jupe":
            ma, mb = moved(k, ia[e]), moved(k, ib[e])
            ra, rb = min(nose, 0.5 * max(ha - la, 0)), min(nose, 0.5 * max(hb - lb, 0))
            if ra + rb > 0.01:
                p = np.array([[*a, ha - ra], [*b, hb - rb], [*(b + mb), hb], [*(a + ma), ha]])
                t1 = nrm * 0.75 + (0, 0, 0.45)
                t2 = nrm * 0.45 + (0, 0, 0.9)
                t1, t2 = t1 / np.linalg.norm(t1), t2 / np.linalg.norm(t2)
                add(batch, mat, p, [[u0, -ra], [u0 + L, -rb], [u0 + L, 0.02], [u0, 0.02]], [t1, t1, t2, t2])
                ha, hb = ha - ra, hb - rb
        p = np.array([[*a, la], [*b, lb], [*b, hb], [*a, ha]])
        add(batch, mat, p, [[u0, la - ha], [u0 + L, lb - hb], [u0 + L, 0], [u0, 0]], [na, nb_, nb_, na])
    for (mat, tint), (p, uv, n) in batch.items():
        m.tris(np.array(p), np.array(uv), mat, tint, n=np.array(n), lm=False)
    return res


def add(batch, mat, p, uv, n):
    P, U, N = batch.setdefault(mat, ([], [], []))
    p, uv, n = np.asarray(p, "f8"), np.asarray(uv, "f8"), np.asarray(n, "f8")
    for t in ([0, 1, 2], [0, 2, 3]):
        P.append(p[t])
        U.append(uv[t])
        N.append(n[t])


def stitched(A, B):
    """Lignes formées par des arêtes bout à bout (axes des UV d'une bordure), sans les miettes."""
    g = shapely.line_merge(shapely.multilinestrings(np.stack([A, B], 1)))
    ls = sorted(getattr(g, "geoms", [g]), key=lambda q: -q.length)
    return [q for q in ls if q.length > 0.25] or ls[:1]


def nearest(lines, xy):
    """Rang de la ligne la plus proche de chaque point."""
    if len(lines) == 1:
        return np.zeros(len(xy), int)
    return np.argmin([shapely.distance(l, shapely.points(xy)) for l in lines], axis=0)
