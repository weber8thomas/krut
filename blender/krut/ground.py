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
PAVED = {"pave_beton", "pave_gres", "pave_gres_roule", "pave_eventail", "dalle_granit", "potager"}
PAVER = 0.2  # longueur des pavés de béton dans la texture ; une face peut en demander de plus longs
ROW = {"pave_gres": 0.205, "pave_gres_roule": 0.205}  # pas des rangs dans la texture, mesuré sur l'image
BASE, TOL, LEAF = (4.0, 8.0, 16.0), (0.012, 0.035, 0.12), (1.0, 2.0, 8.0)


def polys_of(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-4]


# ---------------------------------------------------------------- plan

def sans_languette(polys, k):
    """Bordures (masque k) sans les languettes de moins de 4 mm laissées par la découpe, qui casseraient leur nez arrondi.

    Renvoie les faces et, pour chacune, le rang de la face d'origine : une bordure peut finir en plusieurs morceaux."""
    out = polys.copy()
    out[k] = shapely.buffer(shapely.buffer(polys[k], -0.002, join_style="mitre"), 0.002, join_style="mitre", mitre_limit=200)
    out = np.where(shapely.area(polys) - shapely.area(out) < 1e-7, polys, out)
    part, own = shapely.get_parts(out, return_index=True)
    ok = shapely.area(part) > 1e-4
    return part[ok], own[ok]


def accord(polys, tol=1.5e-3):
    """Sommets partagés : tout sommet posé sur le côté d'une face voisine y est ajouté, sinon le sol s'ouvre à cet endroit."""
    rings, own = shapely.get_rings(polys, return_index=True)
    c, r = shapely.get_coordinates(rings, return_index=True)
    a = np.nonzero(r[:-1] == r[1:])[0]
    pts = np.unique(np.round(c, 4), axis=0)
    s, k = STRtree(shapely.points(pts)).query(shapely.linestrings(np.stack([c[a], c[a + 1]], 1)), predicate="dwithin", distance=tol)
    a, X = a[s], pts[k]
    A, B = c[a], c[a + 1]
    k = (np.linalg.norm(X - A, axis=1) > 2 * tol) & (np.linalg.norm(X - B, axis=1) > 2 * tol)
    a, X, A, B = a[k], X[k], A[k], B[k]
    touched = np.unique(own[r[a]])
    o = np.argsort(np.r_[np.arange(len(c), dtype="f8"), a + ((X - A) * (B - A)).sum(1) / ((B - A) ** 2).sum(1)], kind="stable")
    c, r = np.vstack([c, X])[o], np.r_[r, r[a]][o]
    out = polys.copy()
    for i in touched:
        e = [c[slice(*np.searchsorted(r, (n, n + 1)))] for n in np.nonzero(own == i)[0]]  # contour, puis trous
        q = Polygon(e[0], e[1:])
        if q.is_valid:
            out[i] = q
    return out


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
        self.minces = set(d["minces"].tolist()) if "minces" in d else set()  # quais en encorbellement : dalle sur poutres, sans arche
        self.colonnes = d["colonnes"] if "colonnes" in d else np.zeros((0, 4))
        self.droits = {int(n): float(e) for n, e in d["droits"]} if "droits" in d else {}  # ponts anciens à tablier droit : épaisseur
        self.piles = d["piles"] if "piles" in d else np.zeros((0, 6))
        self.escaliers = d["escaliers"] if "escaliers" in d else np.zeros((0, 8))
        self.d, self.lod_, self.pave_, self.angle_, self.rue_, self.route = d, {}, {}, {}, {}, {}

    def deck(self, n, xy):
        """Épaisseur du tablier du pont n : arche surbaissée, plus haute au milieu de la rivière."""
        t = shapely.distance(shapely.points(np.asarray(xy, "f8").reshape(-1, 2)), self.banks[n])
        if n in self.minces:
            return np.full(len(t), 0.33)
        if n in self.droits:
            return np.full(len(t), self.droits[n])
        half = max(self.half(n), 1.0)
        return 0.55 + min(0.07 * half, 1.1) * np.clip(1 - t / half, 0, 1) ** 2

    def soffit(self, n, xy):
        """Sous-face du pont n : une seule surface sous la chaussée et les trottoirs, sans la marche des bordures."""
        if n not in self.route:
            polys, _, att = self.lod(0)
            k = np.nonzero(att["pont"] == n)[0]
            k = k[att["cls"][k] == "chaussee"] if (att["cls"][k] == "chaussee").any() else k
            self.route[n] = int(att["champ"][k[np.argmax(shapely.area(polys[k]))]])
        return self.z(self.route[n], xy) - self.deck(n, xy)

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
                if max((np.abs(stretch(l, t) - 1).max() for t in tours), default=0) < 0.2:  # sans face fine : un éclat, l'axe tel quel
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

    @lru_cache(maxsize=None)
    def centre(self, champ, name):
        """Milieu d'une surface d'origine, le même pour tous les îlots et tous les niveaux de détail."""
        polys, _, att = self.lod(0)
        g = polys[(att["champ"] == champ) & (att["nom"] == name)]
        x0, y0, x1, y1 = shapely.total_bounds(g) if len(g) else (0, 0, 0, 0)
        return (x0 + x1) / 2, (y0 + y1) / 2

    def lod(self, k):
        if k not in self.lod_:
            d = self.d
            p = shapely.from_ragged_array(shapely.GeometryType.POLYGON, d[f"coords{k}"], (d[f"rings{k}"], d[f"polys{k}"]))
            att = {a: d[f"{a}{k}"] for a in ("cls", "mat", "tint", "nom", "champ", "pont")}
            n = len(p)
            att["ang"], att["lon"], att["rang"], att["axe"] = (d.get(f"{a}{k}", np.full(n, v)) for a, v in (("ang", np.nan), ("lon", 0.0), ("rang", 0.0), ("axe", -1)))
            p, own = sans_languette(p, att["cls"] == "bordure")
            p, att = accord(p), {a: v[own] for a, v in att.items()}
            self.lod_[k] = (p, STRtree(p), att)
            # Une berge ou une rampe qui longe le pont en contrebas n'est pas portée par lui.
            for i in np.nonzero(att["pont"] > 0)[0]:
                c = shapely.get_coordinates(p[i].representative_point())
                if self.z(att["champ"][i], c)[0] < self.soffit(int(att["pont"][i]), c)[0]:
                    att["pont"][i] = 0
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


@lru_cache(maxsize=1)
def mesure():
    """Sol relevé au LiDAR : (x0, y1, pas, altitudes, NaN là où aucun point n'est tombé). Rien si le relevé n'est pas là."""
    f = WORK / "sol.npz"
    if not f.exists():
        return None
    with np.load(f) as d:
        z = d["z"]
        return d["extent"][0], d["extent"][3], (d["extent"][2] - d["extent"][0]) / z.shape[1], np.where(d["n"] > 0, z, np.nan).astype("f4")


def hors_plan(xy):
    """Altitude mesurée autour de chaque point, dans un carré d'environ un mètre ; NaN sans mesure."""
    out, M = np.full(len(xy), np.nan), mesure()
    if M is not None:
        x0, y1, pas, z = M
        for k, (i, j) in enumerate(np.c_[(y1 - xy[:, 1]) / pas, (xy[:, 0] - x0) / pas].astype(int)):
            v = z[max(i - 2, 0):max(i + 3, 0), max(j - 2, 0):max(j + 3, 0)]
            if np.isfinite(v).any():
                out[k] = np.nanmedian(v)
    return out


def ground_z(x, y, epoch, clearance=0.0):
    """Altitude du sol fini en un ou plusieurs points (mobilier, arbres). À plus d'un mètre du plan : le sol mesuré aujourd'hui."""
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
    if len(far):
        loin = far[shapely.distance(pts[far], polys[q[1][np.argsort(q[0])]]) > 1]
        z = hors_plan(xy[loin])
        out[loin] = np.where(np.isfinite(z), z, out[loin])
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
    """Polygone à trous et points intérieurs -> sommets (N,2), triangles (M,3) en sens direct.

    Le contour d'abord, puis les points intérieurs, un par triangle et par passe : aucun n'est perdu, même alignés."""
    rings = [np.asarray(r.coords)[:-1, :2] for r in (q.exterior, *q.interiors)]
    nb = sum(map(len, rings))
    P = np.vstack([*rings, np.asarray(inner, "f8").reshape(-1, 2)])
    J = jitter(P) - P.mean(0)
    T = earcut.triangulate_float64(J[:nb], np.cumsum([len(r) for r in rings]).astype("u4")).reshape(-1, 3).astype(int)
    if cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).sum() < 0:
        T = T[:, ::-1]
    T = lawson(J, T)
    todo = np.arange(nb, len(P))
    while len(todo):
        a, b = shapely.STRtree(shapely.polygons(J[T])).query(shapely.points(J[todo]), predicate="intersects")
        if not len(a):
            break
        a, first = np.unique(a, return_index=True)
        b = b[first]
        o = np.lexsort((np.linalg.norm(J[todo[a]] - J[T[b]].mean(1), axis=1), b))
        a, b = a[o], b[o]
        o = np.r_[True, b[1:] != b[:-1]]
        a, b = a[o], b[o]
        k, t = todo[a], T[b]
        T[b] = np.c_[t[:, :2], k]
        T = lawson(J, np.vstack([T, np.c_[t[:, 1:], k], np.c_[t[:, 2], t[:, 0], k]]))
        todo = np.delete(todo, a)
    return P, T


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
    if mat not in PAVED:
        return xy
    line, angle = P.paving(k, i)
    if line is not None:  # première ligne : le milieu de la rue ou de la surface, qui sert au décalage final
        uv = np.vstack([(line.length / 2, 0.0), along(line, xy)])
    else:
        uv = np.vstack([P.centre(int(att["champ"][i]), str(att["nom"][i])), xy]) @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    if att["lon"][i] > 0:  # pavés plus longs que ceux de la texture
        uv = uv * (PAVER / float(att["lon"][i]), 1.0)
    if mat in ROW and str(att["cls"][i]) != "caniveau":  # rangs en travers de la rue, sauf au caniveau
        uv = np.stack([uv[:, 1], -uv[:, 0]], 1)
    if att["rang"][i] > 0:  # pas des rangs mesuré sur photo
        uv = uv * (ROW.get(mat, float(att["rang"][i])) / float(att["rang"][i]))
    # Petites valeurs, pour la compression : un nombre entier de dalles, le même pour toute la rue ou toute la surface. Un décalage propre à
    # chaque îlot ferait sauter à sa limite le motif, et la nuance à grande échelle du site, qui suit ces coordonnées.
    s = tile_size(mat)
    return uv[1:] - np.round(uv[0] / s) * s


@lru_cache(maxsize=64)
def tile_size(mat):
    """Taille réelle du motif, en mètres. Une matière absente de la bibliothèque est une faute : pas de valeur de secours."""
    f = Path(__file__).resolve().parents[2] / "data" / "materials.json"
    return float(json.loads(f.read_text(encoding="utf-8"))["materials"][mat]["size"])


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
            u = np.c_[v, P.soffit(int(att["pont"][i]), v)]
            m.tris(u[t][:, ::-1], v[t][:, ::-1], "metal_peint", "#6b746c", lm=False)
    for x, y, ang, n in P.colonnes if lod < 2 else ():
        if shapely.contains_xy(zone, x, y):
            colonne(m, P, int(n), np.array([x, y]), ang, lod)
    for x, y, ang, long, larg, n in P.piles:
        if shapely.contains_xy(zone, x, y):
            pile(m, P, int(n), np.array([x, y]), ang, long, larg, lod)
    for e in P.escaliers if lod < 2 else ():
        if shapely.contains_xy(zone, e[0], e[1]):
            escalier(m, P, e, lod)
    return m


FONTE = ("metal_peint", "#4a514d")


def barre(m, a, b, r, mat, tint):
    """Barre carrée de a à b, sans ses bouts."""
    a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    c = [u * r + v * r, -u * r + v * r, -u * r - v * r, u * r - v * r]
    for p, q in zip(c, c[1:] + c[:1]):
        m.quad(a + p, a + q, b + q, b + p, mat, tint)


def pile(m, P, n, c, ang, long, larg, lod):
    """Pile de pont en grès, aux deux bouts arrondis : base, fût, bandeau, puis dé en retrait sous le tablier."""
    haut = float(P.soffit(n, c)[0])
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    v = np.array([-u[1], u[0]])
    t = np.linspace(-np.pi / 2, np.pi / 2, (9, 6, 4)[lod])
    def tour(r):
        d = (long - larg) / 2
        return np.array([c + u * (d + r * math.cos(a)) + v * r * math.sin(a) for a in t] + [c - u * (d + r * math.cos(a)) - v * r * math.sin(a) for a in t])
    r = larg / 2
    pierre, prof = WALL["quai"], [(WATER - 0.6, r + 0.1), (WATER + 0.12, r + 0.1), (WATER + 0.12, r), (haut - 0.55, r), (haut - 0.55, r + 0.1), (haut - 0.32, r + 0.1), (haut - 0.32, r - 0.12), (haut + 0.02, r - 0.12)]
    s = None
    for (z0, r0), (z1, r1) in zip(prof[:-1], prof[1:]):
        a, b = tour(r0), tour(r1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([a, a[:1]]), axis=0), axis=1))] if s is None else s
        for i in range(len(a)):
            j = (i + 1) % len(a)
            q = np.array([[*a[i], z0], [*a[j], z0], [*b[j], z1], [*b[i], z1]])
            m.tris(q[[[0, 1, 2], [0, 2, 3]]], np.array([[s[i], z0 - r0], [s[i + 1], z0 - r0], [s[i + 1], z1 - r1], [s[i], z1 - r1]])[[[0, 1, 2], [0, 2, 3]]], *pierre, lm=False)


def colonne(m, P, n, c, ang, lod):
    """Colonne de fonte sous un quai en encorbellement : fût, bague, tête plus épaisse et deux consoles ajourées dans le sens du quai."""
    haut = float(P.soffit(n, c)[0])
    bague = haut - 0.72
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0.0])
    k = np.linspace(0, 2 * np.pi, 9 if lod == 0 else 6)
    for z0, z1, r in ((WATER - 0.6, bague, 0.105), (bague, bague + 0.07, 0.16), (bague + 0.07, haut, 0.125)):
        o = np.c_[c[0] + r * np.cos(k), c[1] + r * np.sin(k)]
        for p, q in zip(o[:-1], o[1:]):
            m.quad([*p, z0], [*q, z0], [*q, z1], [*p, z1], *FONTE)
        if r > 0.15:
            m.poly([[*p, z1] for p in o[:-1]], *FONTE, lm=False)
    pied = np.array([*c, bague])
    for s in (-1, 1):
        # Quart de cercle qui quitte le fût à la verticale et arrive à plat sous le tablier ; un anneau remplit l'écoinçon.
        t = np.linspace(0, np.pi / 2, 7 if lod == 0 else 4)
        arc = pied + s * u * (0.11 + 0.75 * (1 - np.cos(t)))[:, None] + np.array([0, 0, 0.7]) * np.sin(t)[:, None]
        for a, b in zip(arc[:-1], arc[1:]):
            barre(m, a, b, 0.03, *FONTE)
        if lod == 0:
            g = np.linspace(0, 2 * np.pi, 9)
            r = pied + s * u * (0.27 + 0.12 * np.cos(g))[:, None] + np.array([0, 0, 1.0]) * (0.56 + 0.12 * np.sin(g))[:, None]
            for a, b in zip(r[:-1], r[1:]):
                barre(m, a, b, 0.016, *FONTE)


def escalier(m, P, e, lod):
    """Escalier de bois d'un quai en encorbellement : palier devant l'ouverture du garde-corps, volée le long du quai jusqu'à l'eau, planches derrière."""
    a, b, c, w, n = e[:2], e[2:4], e[4:6], e[6], int(e[7])
    bois, fer = ("bois_brut", "#8d8371"), ("fer_forge", "#3f4643")
    haut, bas = float(P.soffit(n, a)[0] + P.deck(n, a)[0]), WATER + 0.22
    u = np.array([*(b - a), 0.0]) / np.hypot(*(b - a))
    v = np.array([-u[1], u[0], 0.0])
    v = v if P.banks[n].distance(Point(a + v[:2])) > P.banks[n].distance(Point(a - v[:2])) else -v
    a3, b3, c3 = np.array([*a, haut]), np.array([*b, haut]), np.array([*c, bas])

    def dalle(o, long, h, tint):
        x, y = (u * long, v * w) if np.cross(u, v)[2] > 0 else (v * w, u * long)
        m.box(o - np.array([0, 0, h]), x, y, np.array([0, 0, h]), "bois_brut", tint)
    dalle(a3, np.hypot(*(b - a)), 0.10, "#8d8371")
    nb = max(round((haut - bas) / 0.185), 2)
    run = (c3 - b3) / nb
    pas = np.hypot(*run[:2])
    for i in range(1, nb + 1) if lod == 0 else ():
        dalle(b3 + u * pas * (i - 1) + np.array([0, 0, run[2] * i]), pas + 0.03, 0.045, "#9a917f")
    f, ep = np.array([0, 0, 0.24]), v * 0.025
    for d in (0.0, w):  # limons
        o = [x + v * d + k for x in (b3, c3) for k in (ep, -ep, -ep - f, ep - f)]
        for i in range(4):
            q = np.array([o[i], o[(i + 1) % 4], o[(i + 1) % 4 + 4], o[i + 4]])
            sens = np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - np.mean(o, 0)) > 0
            m.quad(*(q if sens else q[::-1]), *bois)
    if lod:  # de loin, la volée est une rampe
        q = [b3 + v * w, b3, c3, c3 + v * w]
        m.quad(*(q if np.cross(q[1] - q[0], q[2] - q[0])[2] > 0 else q[::-1]), *bois)
    ext = v * (w - 0.04)
    for q in (a3 + ext, b3 + ext):  # appuis du palier
        barre(m, [*q[:2], WATER - 0.6], q - (0, 0, 0.1), 0.06, *bois)
    pots = [a3 + ext, b3 + ext, (b3 + c3) / 2 + ext, c3 + ext]
    for q in pots:
        barre(m, q, q + (0, 0, 0.95), 0.02, *fer)
    barre(m, a3 + (0, 0, 0.95), a3 + ext + (0, 0, 0.95), 0.018, *fer)
    for h in (0.95, 0.62, 0.3) if lod == 0 else (0.95,):
        for p, q in zip(pots[:-1], pots[1:]):
            barre(m, p + (0, 0, h), q + (0, 0, h), 0.018 if h > 0.9 else 0.012, *fer)
    # Planches verticales sous le tablier, derrière la volée.
    fond, long = b3 - v * 0.12, np.hypot(*(c - b)) + 1.0
    nb = max(round(long / 0.25), 1) if lod == 0 else 1
    dv = -v * 0.03
    for i in range(nb):
        p, q = fond + u * long * i / nb, fond + u * (long * (i + 1) / nb - (0.03 if nb > 1 else 0))
        o, x = np.array([*p[:2], WATER - 0.3]), q - p
        if np.cross(x, dv)[2] < 0:
            o, x = o + x, -x
        m.box(o, x, dv, np.array([0, 0, min(float(P.soffit(n, k[:2])[0]) for k in (p, q)) - o[2]]), "bois_brut", "#b0a793", skip="zZ")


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
    champ, cls, pont = att["champ"][face_i], att["cls"][face_i], att["pont"][face_i]
    quads = []  # (arête haute, z bas a, z bas b, type)
    rives = []  # (arête de terre ferme au bout d'un pont, pont)
    voisin = np.full(len(A), -1)  # la même arête, vue de la face d'en face
    # Deux faces par arête ; trois ou quatre quand des faces se recouvrent au bout d'un pont.
    for e, f in [(o[s + u], o[s + v]) for s, n in zip(start, size) if n >= 2 for u in range(n) for v in range(u + 1, n)]:
        fa, fb = za[f] if ka[f] == ka[e] else zb[f], zb[f] if ka[f] == ka[e] else za[f]
        if za[e] + zb[e] < fa + fb:
            e, f = f, e
            fa, fb = za[f] if ka[f] == ka[e] else zb[f], zb[f] if ka[f] == ka[e] else za[f]
        if max(za[e] - fa, zb[e] - fb) > 0.004:
            quads.append((e, min(fa, za[e]), min(fb, zb[e]), own[f]))
        if max(fa - za[e], fb - zb[e]) > 0.004:  # les deux faces se croisent en hauteur : l'autre ferme son bout
            ea, eb = (za[e], zb[e]) if ka[f] == ka[e] else (zb[e], za[e])
            quads.append((f, min(ea, za[f]), min(eb, zb[f]), own[e]))
        for x, y in ((e, f), (f, e)):
            voisin[x] = y
            if pont[own[y]] and not pont[own[x]] and cls[own[x]] != "eau":
                rives.append((x, int(pont[own[y]])))
    # Bord du polygone : jupe, et mur si la face d'en face, dans l'autre îlot, est plus basse.
    single = o[start[size == 1]]
    if len(single):
        mid = (A[single] + B[single]) / 2
        on = shapely.dwithin(zone.boundary, shapely.points(mid), 1e-3)
        d = B[single] - A[single]
        out = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        q = {}
        for far in (0.02, 0.005):  # la face d'en face : la plus proche l'emporte
            q.update(zip(*map(np.ndarray.tolist, tree.query(shapely.points(mid + out * far), predicate="within"))))
        rang = {i: k for k, (i, _) in enumerate(F)}

        def voisine(j, x, h, meme):
            """Niveau de la face j au point x, moins un centimètre : celui de ses sommets tout proches, sinon celui de son champ."""
            if j in rang:
                v = mesh[rang[j]][0]
                d = np.hypot(*(v - x).T)
                if d.min() < 0.01:
                    return float(Z[rang[j]][d < 0.01].min()) - 0.01
            return h if meme else float(P.z(att["champ"][j], x)[0]) - 0.01
        for r, e in enumerate(single):
            c = champ[own[e]]
            low = [za[e], zb[e]]
            j = q.get(r)
            if j is not None and att["pont"][j] and not pont[own[e]] and cls[own[e]] != "eau":
                rives.append((e, int(att["pont"][j])))
            if not on[r]:
                # Sommet que la face voisine n'a pas : la contremarche se dresse quand même, un centimètre sous le niveau d'en bas.
                if j is not None:
                    low = [voisine(j, x, h, att["champ"][j] == c) for x, h in ((A[e], za[e]), (B[e], zb[e]))]
                    if max(za[e] - low[0], zb[e] - low[1]) > 0.02:
                        quads.append((e, min(low[0], za[e]), min(low[1], zb[e]), None))
                continue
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
                for idx in (ia[e], ib[e]):
                    push.setdefault((k, int(idx)), set()).add(int(e))
    for s in start[size >= 2]:  # caniveau contre bordure abaissée : garde un axe pour les UV
        e, f = o[s], o[s + 1]
        for x, y in ((e, f), (f, e)):
            if cls[own[x]] == "bordure" and cls[own[y]] in ("caniveau", "chaussee"):
                chain.setdefault(own[x], []).append(x)
                chain.setdefault(own[y], []).append(x)
    nose = NOSE if lod == 0 else 0.0

    first = np.r_[0, np.cumsum([nb for _, _, nb in mesh])]  # l'arête partant du sommet i de la face k a le rang first[k] + i
    before = np.empty(len(A), int)
    before[first[own] + ib] = np.arange(len(A))

    def moved(k, idx):
        """Recul du dessus de la pierre au sommet idx. Au bout d'une arête, il glisse le long de la limite voisine : pas de fente."""
        es = push.get((k, idx), ())
        if not es:
            return np.zeros(2)
        d = np.array([B[e] - A[e] for e in es])
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        if len(es) > 1:
            n = n.mean(0)
            return -n / max(float(n @ n), 0.4) * nose
        i = first[k] + idx
        w = B[i] - A[i] if before[i] in es else A[before[i]] - A[i]
        L = max(np.hypot(*w), 1e-9)
        s = -float(n[0] @ w) / L
        return w / L * min(nose / s, 0.8 * L, 4 * nose) if s > 0.05 else np.zeros(2)
    res = {}
    for k, es in chain.items():
        es = list(dict.fromkeys(es))
        v, t, nb = mesh[k]
        mv = np.array([moved(k, i) for i in range(nb)])
        area = cross2(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        for turn in range(8):  # là où la pierre est plus étroite que son nez, le recul se réduit
            x = v.copy()
            x[:nb] += mv
            bad = np.unique(t[(cross2(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]) < 0.02 * area)])
            bad = bad[bad < nb]
            if not len(bad) or not mv[bad].any():
                break
            mv[bad] *= 0.5 if turn < 6 else 0.0
        res[k] = (stitched(A[es], B[es]), mv)
    batch, bouts = {}, []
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
        if pont[k] and f != "jupe":
            # Rive du tablier : elle s'arrête à la sous-face, au-dessus de l'eau comme au-dessus d'une berge.
            sa, sb = P.soffit(int(pont[k]), np.stack([a, b]))
            if wet or max(la, lb) < min(sa, sb):
                mat = ("metal_peint", "#7f8a80")
                la, lb = sa, sb
                if pont[k] in P.droits:  # pont Sainte-Madeleine de 1907 : dalle claire en saillie sur une poutre sombre
                    p = np.array([[*a, ha - 0.16], [*b, hb - 0.16], [*b, hb], [*a, ha]])
                    add(batch, ("beton", "#b3ab9b"), p, [[0, 0], [L, 0], [L, 0.16], [0, 0.16]], [nrm] * 4)
                    mat, ha, hb = ("metal_peint", "#565d58"), ha - 0.16, hb - 0.16
                if pont[k] in P.minces:  # nez arrondi sombre au-dessus d'un bandeau clair
                    p = np.array([[*a, ha - 0.07], [*b, hb - 0.07], [*b, hb], [*a, ha]])
                    add(batch, ("metal_peint", "#5d605a"), p, [[0, 0], [L, 0], [L, 0.07], [0, 0.07]], [nrm] * 4)
                    mat, ha, hb = ("beton", "#b3ab9b"), ha - 0.07, hb - 0.07
        elif wet:
            la, lb = WATER - 0.6, WATER - 0.6
        ls = res[k][0] if k in res else None
        u0 = float(ls[nearest(ls, (a + b)[None] / 2)[0]].project(Point(a))) if ls else float(a @ (d / L))
        na = nb_ = nrm
        if cls[k] == "bordure" and nose and f != "jupe":
            ma, mb = res[k][1][ia[e]], res[k][1][ib[e]]
            ra, rb = min(nose, 0.5 * max(ha - la, 0)), min(nose, 0.5 * max(hb - lb, 0))
            if ra + rb > 0.01:
                p = np.array([[*a, ha - ra], [*b, hb - rb], [*(b + mb), hb], [*(a + ma), ha]])
                t1 = nrm * 0.75 + (0, 0, 0.45)
                t2 = nrm * 0.45 + (0, 0, 0.9)
                t1, t2 = t1 / np.linalg.norm(t1), t2 / np.linalg.norm(t2)
                add(batch, mat, p, [[u0, -ra], [u0 + L, -rb], [u0 + L, 0.02], [u0, 0.02]], [t1, t1, t2, t2])
                for c, h, r, mv, side, sens in ((a, ha, ra, ma, before[first[k] + ia[e]], 1), (b, hb, rb, mb, first[k] + ib[e], -1)):
                    # Bout du nez arrondi contre une face qui ne recule pas avec lui : petit triangle qui ferme le profil.
                    y = voisin[side]
                    if np.hypot(*mv) < 1e-3 or len(push.get((k, int(ia[e] if sens > 0 else ib[e])), ())) != 1:
                        continue
                    autre = res[own[y]][1][ia[y] if ka[y] == key(c[None])[0] else ib[y]] if y >= 0 and own[y] in res else np.zeros(2)
                    if np.hypot(*(mv - autre)) > 1e-3:
                        t = np.array([[*c, h - r], [*(c + mv), h], [*c, h]])
                        nt = np.array([*(d / L * sens), 0.0])
                        bouts.append((t if np.cross(t[1] - t[0], t[2] - t[0]) @ nt > 0 else t[::-1], nt))
                ha, hb = ha - ra, hb - rb
        p = np.array([[*a, la], [*b, lb], [*b, hb], [*a, ha]])
        add(batch, mat, p, [[u0, la - ha], [u0 + L, lb - hb], [u0 + L, 0], [u0, 0]], [na, nb_, nb_, na])
    for e, n in rives:
        # Culées des ponts : parement de grès entre l'eau et le tablier, tourné vers la rivière.
        a, b, low = A[e], B[e], WATER - 0.6
        d = b - a
        L = np.hypot(*d)
        ha, hb = np.minimum(P.soffit(n, np.stack([a, b])), [za[e], zb[e]])
        if L > 1e-4 and max(ha, hb) > low:
            nrm = np.array([d[1], -d[0], 0]) / L
            u = float(a @ (d / L))
            add(batch, WALL["quai"], np.array([[*a, low], [*b, low], [*b, hb], [*a, ha]]), [[u, 0], [u + L, 0], [u + L, hb - low], [u, ha - low]], [nrm] * 4)
    if bouts:
        t = np.array([b[0] for b in bouts])
        m.tris(t, t[..., [0, 2]], *WALL["bordure"], n=np.repeat(np.array([b[1] for b in bouts])[:, None], 3, 1), lm=False)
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
