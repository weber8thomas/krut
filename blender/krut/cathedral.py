"""Cathédrale Notre-Dame, vue de loin : massif occidental, octogone et flèche ajourés, nef, transept, tour de croisée, chevet.

    build(m, state, lod, year)

Cotes relevées sur le maillage photographique d'octobre 2017 et le LiDAR de mars 2025. Repère du monument, en mètres :
    u  le long de la nef, vers le chevet        v  vers le nord        z  altitude locale du projet
    origine : axe de la flèche (x = -438,75, y = 381,80), nef tournée de 32,9 degrés vers le nord.
Rien n'est posé à l'intérieur : derrière une baie vitrée, un fond sombre ; dans l'octogone et la flèche, le vide.

États selon l'année : tour de croisée entière, ou sous un toit provisoire sombre de 1944 à 1992 ; cuivre assombri de 1943 à 1955 ; maisonnette
de la plateforme à toit plat avant 1986 ; galerie basse du sud couverte avant 1982 ; grès plus noir avant 1960.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from shapely import LineString, MultiPolygon, Point, Polygon, box, unary_union
from shapely.affinity import translate
from shapely.geometry.polygon import orient

from .mesh import triangulate

ORIGIN, ANGLE = (-438.75, 381.80), 32.9
SOL = 6.0  # pied des murs, sous le sol le plus bas (6,2 au sud du transept)
PIERRE, TOIT, VITRE = "gres_taille", "cuivre", "metal_peint"
C8 = math.cos(math.pi / 8)

# Couleurs relevées sur le maillage de 2017, ramenées à une lumière neutre ; le grès est plus gris et plus sombre en hauteur.
GRES, GRES_HAUT, GRES_NOIR, GRES_CLAIR = "#a8907f", "#988275", "#6a5d56", "#b39d8d"
FOND, VITRAIL = "#2b2827", "#3a4147"


def rgb(c):
    return np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]) if isinstance(c, str) else np.asarray(c, "f8")


class Atelier:
    """Écrit dans le Mesh, depuis le repère du monument. lod : 0 complet, 1 sans dos ni moulure, 2 lointain."""

    def __init__(self, m, lod, year, o=ORIGIN, angle=ANGLE):
        a = math.radians(angle)
        self.m, self.lod, self.year, self.o, self.angle = m, lod, year, np.array(o, "f8"), angle
        self.R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])  # lignes : axes u et v
        self.suie = 0.86 if year < 1960 else 1.0  # fumées de charbon

    def sub(self, u, v, deg):
        """Même atelier, origine déplacée en (u, v) et tournée de deg."""
        return Atelier(self.m, self.lod, self.year, self.o + np.array([u, v]) @ self.R, self.angle + deg)

    def tris(self, p, mat, tint, uv=None, lm=None):
        """p (K,3,3) dans le repère du monument. UV en mètres, projetées dans le plan de chaque triangle."""
        p = np.asarray(p, "f8").reshape(-1, 3, 3)
        if not len(p):
            return
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        s = np.linalg.norm(n, axis=1)
        ok = s > 1e-3 * np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1)  # ni triangle nul, ni éclat de moins de 1 mm
        p, n = p[ok], n[ok] / s[ok, None]
        if not len(p):
            return
        if uv is None:
            n = np.round(n, 5)
            h = np.stack([-n[:, 1], n[:, 0], 0 * n[:, 0]], 1)
            k = np.linalg.norm(h, axis=1)
            flat = k < 0.02
            h[flat], h[~flat] = (1, 0, 0), h[~flat] / k[~flat, None]
            w = np.cross(n, h)
            uv = np.stack([np.einsum("kij,kj->ki", p, h), np.einsum("kij,kj->ki", p, w)], -1)
        else:
            uv = np.asarray(uv, "f8").reshape(-1, 3, 2)[ok]
        t = rgb(tint) * (self.suie if mat == PIERRE else 1)
        if mat == PIERRE:  # noirci par places : chaque élément prend sa valeur, selon l'endroit
            u, v, z = p.reshape(-1, 3).mean(0)
            k = math.sin(u * 0.37 + z * 0.21) * math.sin(v * 0.41 - z * 0.17 + 1.3) + 0.6 * math.sin(u * 0.93 - v * 0.71 + 2.1) * math.sin(z * 0.52 + 0.4)
            t = t * (1 + 0.1 * k) * np.array([1, 1 - 0.012 * math.sin(k * 3 + 1), 1 - 0.024 * math.sin(k * 3 + 1)])
        q = p.copy()
        q[..., :2] = p[..., :2] @ self.R + self.o
        self.m.tris(q, uv, mat, tuple(t), lm=self.lod < 2 and mat != VITRE if lm is None else lm)

    # --- volumes -------------------------------------------------------------------------------------------------

    def loft(self, a, b, mat, tint, lm=None, skip=()):
        """Paroi entre deux anneaux directs de même nombre de sommets, a en bas."""
        a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
        i = [k for k in range(len(a)) if k not in skip]
        j = [(k + 1) % len(a) for k in i]
        self.tris(np.concatenate([np.stack([a[i], a[j], b[j]], 1), np.stack([a[i], b[j], b[i]], 1)]), mat, tint, lm=lm)

    def dalle(self, shape, z, mat, tint, up=True, lm=None):
        """Surface horizontale, trous permis."""
        for g in getattr(shape, "geoms", [shape]):
            if g.is_empty or g.area < 1e-3:
                continue
            v, f = triangulate([np.array(r.coords)[:-1] for r in (g.exterior, *g.interiors)])
            t = np.c_[v, np.full(len(v), z)][f]
            d = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] > 0
            t[d != up] = t[d != up][:, ::-1]
            self.tris(t, mat, tint, lm=lm)

    def prisme(self, ring, z0, z1, mat=PIERRE, tint=GRES, top=True, bottom=False, haut=None, skip=(), lm=None):
        """Mur d'un contour direct de z0 à z1 ; haut : contour du sommet s'il diffère."""
        r = np.array(orient(ring).exterior.coords)[:-1, :2] if hasattr(ring, "exterior") else np.asarray(ring, "f8")
        h = r if haut is None else np.asarray(haut, "f8")
        at = lambda q, z: np.c_[q, np.full(len(q), z)] if np.ndim(z) == 0 else np.c_[q, z]
        self.loft(at(r, z0), at(h, z1), mat, tint, lm, skip)
        if top and np.ndim(z1) == 0:
            self.dalle(Polygon(h), z1, mat, tint, lm=lm)
        if bottom:
            self.dalle(Polygon(r), z0, mat, tint, up=False, lm=lm)

    def pave(self, u0, v0, u1, v1, z0, z1, mat=PIERRE, tint=GRES, top=True, bottom=False, lm=False):
        self.prisme([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], z0, z1, mat, tint, top, bottom, lm=lm)

    def pointe(self, u, v, z0, z1, r, n=4, mat=PIERRE, tint=GRES, rot=None, base=None, lm=False):
        """Pyramide à n pans, r : rayon du cercle inscrit. base : altitude du pied d'un fût droit dessous."""
        a = np.arange(n) * 2 * math.pi / n + (math.pi / n if rot is None else rot)
        q = np.stack([u + r / math.cos(math.pi / n) * np.cos(a), v + r / math.cos(math.pi / n) * np.sin(a)], 1)
        if base is not None:
            self.prisme(q, base, z0, mat, tint, top=False, lm=lm)
        c = np.array([u, v, z1])
        q = np.c_[q, np.full(n, z0)]
        self.tris([[q[i], q[(i + 1) % n], c] for i in range(n)], mat, tint, lm=lm)

    def tour(self, u, v, prof, n=8, mat=PIERRE, tint=GRES, rot=None, lm=False):
        """Empilement de couronnes à n pans : prof = [(rayon inscrit, z), ...] de bas en haut."""
        a = np.arange(n) * 2 * math.pi / n + (math.pi / n if rot is None else rot)
        e = np.stack([np.cos(a), np.sin(a)], 1) / math.cos(math.pi / n)
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            A, B = [np.c_[np.array([u, v]) + e * max(r, 1e-4), np.full(n, z)] for r, z in ((r0, z0), (r1, z1))]
            self.loft(A, B, mat, tint, lm)

    def toit(self, tri, mat, tint):
        """Triangle isolé, retourné si besoin pour regarder vers le haut."""
        p = np.array(tri, "f8")
        self.tris(p[None] if np.cross(p[1] - p[0], p[2] - p[0])[2] > 0 else p[None, ::-1], mat, tint)

    def cadre(self, a, b):
        return Cadre(self, a, b)

    def anneau(self, shape):
        """[Cadre] des côtés d'un contour, chacun lu de gauche à droite depuis l'extérieur."""
        r = np.array(orient(shape).exterior.coords)[:, :2]
        return [Cadre(self, p, q) for p, q in zip(r, r[1:]) if math.dist(p, q) > 0.02]


class Cadre:
    """Plan debout : s de gauche à droite vu de dehors, z altitude, d vers le dehors."""

    def __init__(self, A, a, b):
        self.A, self.a = A, np.asarray(a, "f8")
        self.L = math.dist(a, b)
        self.t = (np.asarray(b, "f8") - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])

    def __call__(self, s, z, d=0.0):
        """d peut être une fonction de z : plan penché."""
        s, z = np.broadcast_arrays(np.asarray(s, "f8"), np.asarray(z, "f8"))
        d = np.broadcast_to(d(z) if callable(d) else d, s.shape)
        return np.concatenate([self.a + s[..., None] * self.t + d[..., None] * self.n, z[..., None]], -1)

    def s(self, p):
        """Abscisse de la projection d'un point (u, v)."""
        return float((np.asarray(p) - self.a) @ self.t)

    def face(self, shape, d=0.0, mat=PIERRE, tint=GRES, dos=False, lm=None):
        """Surface plane d'un contour (s, z) ; dos : tournée vers l'intérieur."""
        for g in getattr(shape, "geoms", [shape]):
            if g.is_empty or g.area < 1e-3 or g.geom_type != "Polygon":
                continue
            v, f = triangulate([np.array(r.coords)[:-1] for r in (g.exterior, *g.interiors)])
            t = v[f]
            e, h = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            back = (e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0] > 0) == dos
            f[back] = f[back][:, ::-1]
            self.A.tris(self(v[:, 0], v[:, 1], d)[f], mat, tint, lm=lm)

    def tranche(self, ring, d0, d1, mat=PIERRE, tint=GRES, lm=False):
        """Épaisseur le long d'un contour, de d0 (dedans) à d1 (dehors) ; la matière est à gauche du sens de marche."""
        r = np.asarray(ring, "f8")
        p, q = r[:-1], r[1:]
        a, b, c, e = (self(x[:, 0], x[:, 1], d) for x, d in ((p, d1), (p, d0), (q, d0), (q, d1)))
        self.A.tris(np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, e], 1)]), mat, tint, lm=lm)

    def plaque(self, shape, d0, d1, mat=PIERRE, tint=GRES, dos=True, bords=True, dehors=True, lm=None):
        """Dalle debout percée. bords : tranches des trous ; dehors : aussi celles du pourtour."""
        self.face(shape, d1, mat, tint, lm=lm)
        if dos:
            self.face(shape, d0, mat, tint, dos=True, lm=lm)
        for g in getattr(shape, "geoms", [shape]):
            if g.geom_type == "Polygon" and not g.is_empty:
                g = orient(g)
                for r in ([g.exterior] if dehors else []) + (list(g.interiors) if bords else []):
                    self.tranche(r.coords, d0, d1, mat, tint, lm=lm if lm is not None else False)

    def lame(self, s, w, z0, z1, d0, d1, mat=PIERRE, tint=GRES, top=True):
        """Montant : devant et deux flancs."""
        P = lambda a, z, d: self(a, z, d)
        a, b = s - w / 2, s + w / 2
        f = [(P(a, z0, d1), P(b, z0, d1), P(b, z1, d1), P(a, z1, d1)), (P(a, z0, d0), P(a, z0, d1), P(a, z1, d1), P(a, z1, d0)),
             (P(b, z0, d1), P(b, z0, d0), P(b, z1, d0), P(b, z1, d1))]
        if top:
            f.append((P(a, z1, d1), P(b, z1, d1), P(b, z1, d0), P(a, z1, d0)))
        f = np.array(f)
        self.A.tris(np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]), mat, tint, lm=False)


# --- contours -------------------------------------------------------------------------------------------------------

@functools.lru_cache(4096)
def ogive(s, w, z0, zs, zt, n=5):
    """Baie en arc brisé (ou plein cintre si zt - zs = w / 2) : naissance zs, clef zt, n segments par côté."""
    h, a = zt - zs, w / 2
    c = (a * a - h * h) / (2 * a)  # centre du côté droit, sur la ligne de naissance
    r, end = a - c, math.atan2(h, -c)
    arc = [(c + r * math.cos(end * k / n), zs + r * math.sin(end * k / n)) for k in range(n + 1)]
    pts = [(s - a, z0), (s + a, z0)] + [(s + x, z) for x, z in arc] + [(s - x, z) for x, z in arc[-2::-1]]
    return Polygon(pts)


def rond(s, z, r, n=12, rot=0.0):
    a = np.arange(n) * 2 * math.pi / n + rot
    return Polygon(np.stack([s + r * np.cos(a), z + r * np.sin(a)], 1))


@functools.lru_cache(4096)
def lobes(s, z, r, k=4, n=5):
    """Trèfle, quatrefeuille... inscrit dans un cercle de rayon r."""
    d = r * (0.52 if k <= 4 else 0.6)
    p = [rond(s + d * math.cos(a), z + d * math.sin(a), r - d, n * 2, a) for a in (np.arange(k) * 2 * math.pi / k + math.pi / 2)]
    return unary_union([*p, rond(s, z, d * 0.8, 2 * k)]).simplify(0.02 * r)


def rect(s0, z0, s1, z1):
    return box(min(s0, s1), min(z0, z1), max(s0, s1), max(z0, z1))


# --- baies ----------------------------------------------------------------------------------------------------------

def remplage(A, s, w, z0, zs, zt, lancettes=2, k=4):
    """Nervures d'une baie : contour moins ses jours. Rose de tête à k lobes, lancettes en arc brisé."""
    n = (5, 3, 2)[A.lod]
    e = max(0.11, w * 0.028)
    out = ogive(s, w, z0, zs, zt, n + 1)
    lw = (w - 2 * e - (lancettes - 1) * e) / lancettes
    zl = zs - lw * 0.15
    jours = []
    for i in range(lancettes):
        x = s - w / 2 + e + lw / 2 + i * (lw + e)
        jours.append(ogive(x, lw, z0 + 0.05, zl, zl + lw * 0.95, n - 1 or 1))
    h = zt - zs
    if lancettes >= 4:
        r = w * 0.215
        c = zt - r * 1.62
        jours.append(lobes(s, c, r, 6, 3) if A.lod == 0 else rond(s, c, r * 0.9, 8))
        for q in (-1, 1):
            jours.append(lobes(s + q * w * 0.235, zl + lw * 0.95 + w * 0.145, w * 0.12, 4, 3) if A.lod == 0 else rond(s + q * w * 0.235, zl + lw * 0.95 + w * 0.14, w * 0.1, 6))
    elif lancettes >= 2:
        r = min(w * 0.24, h * 0.27)
        jours.append(lobes(s, zt - r * 2.05, r, k, 3) if A.lod == 0 else rond(s, zt - r * 2.05, r * 0.9, 6))
    ok = out.buffer(-e * 0.8, join_style="mitre")
    return out.difference(unary_union([j.intersection(ok) for j in jours]))


def baie(A, F, s, w, z0, zs, zt, prof=0.8, lancettes=2, ebrase=0.0, fond=VITRAIL, d=0.0, k=4, bord=True, epais=0.3):
    """Baie d'un mur : renvoie le trou à percer ; pose l'ébrasement, le remplage et le vitrail.

    ebrase : élargissement de l'ouverture au nu du mur, de chaque côté."""
    if A.lod == 2:
        F.face(ogive(s, w + ebrase * 0.8, z0, zs, zt + ebrase * 0.4, 1), d + 0.03, VITRE, fond)
        return Polygon()
    n = (6, 3)[A.lod]
    zb = z0 - ebrase * 0.6
    trou = ogive(s, w + 2 * ebrase, zb, zs, zt + ebrase * 1.05, n)
    jour = ogive(s, w, z0, zs, zt, n)
    a, b = (np.array(orient(g, -1).exterior.coords) for g in (trou, jour))
    pas = [(0.0, 0.0), (1.0, 1.0)] if not ebrase or A.lod else [(0, 0), (0.3, 0.12), (0.36, 0.45), (0.66, 0.55), (0.72, 0.9), (1, 1)]
    prof_ = [a + (b - a) * t if len(a) == len(b) else a for t, _ in pas]
    for (t0, e0), (t1, e1), p, q in zip(pas, pas[1:], prof_, prof_[1:]):
        P, Q = F(p[:, 0], p[:, 1], d - e0 * prof), F(q[:, 0], q[:, 1], d - e1 * prof)
        A.tris(np.concatenate([np.stack([P[:-1], Q[:-1], Q[1:]], 1), np.stack([P[:-1], Q[1:], P[1:]], 1)]), PIERRE, GRES, lm=False)
    F.face(jour, d - prof - (epais if lancettes else 0), VITRE, fond, lm=False)
    if lancettes:
        F.plaque(remplage(A, s, w, z0, zs, zt, lancettes, k), d - prof - epais, d - prof, dos=False, bords=False, dehors=False, tint=GRES_CLAIR, lm=False)
    if bord and A.lod == 0:  # archivolte
        F.plaque(ogive(s, w + 2 * ebrase + 0.44, zs - 0.2, zs, zt + ebrase * 1.05 + 0.26, n).difference(ogive(s, w + 2 * ebrase, zs - 0.3, zs, zt + ebrase * 1.05, n)),
                 d, d + 0.14, dos=False, lm=False)
    return trou


# --- couronnements --------------------------------------------------------------------------------------------------

def balustrade(A, shape, z0, z1, pas=0.72, ep=0.16, tint=GRES, cotes=None):
    """Garde-corps à jour le long d'un contour ; cotes(cadre) choisit les côtés. Percé en lod 0 et 1."""
    h = z1 - z0
    for F in A.anneau(shape):
        if cotes and not cotes(F):
            continue
        if A.lod == 2 or F.L < 0.8:
            F.plaque(rect(0, z0 - (0.3 if A.lod == 2 else 0), F.L, z1), -ep, 0, tint=tint, dos=A.lod < 2, dehors=False, lm=False)
            continue
        p = pas if A.lod == 0 else pas * 2.5
        n = max(1, round((F.L - 0.2) / p))
        q, a = (F.L - 0.2) / n, 0.2 * h
        trous = []
        for i in range(n):
            c, m = 0.1 + (i + 0.5) * q, (z0 + z1) / 2
            trous.append(Polygon([(c - q * 0.4, m), (c, z0 + a * 0.8), (c + q * 0.4, m), (c, z1 - a * 0.8)]))
        F.plaque(rect(0, z0, F.L, z1).difference(MultiPolygon(trous)), -ep, 0, tint=tint, dos=A.lod == 0, bords=False, dehors=False, lm=False)
        G = np.array([[F(0, z1, 0), F(F.L, z1, 0), F(F.L, z1, -ep), F(0, z1, -ep)]])
        A.tris(np.concatenate([G[:, [0, 1, 2]], G[:, [0, 2, 3]]]), PIERRE, tint, lm=False)


def corniche(A, shape, prof, tint=GRES, mat=PIERRE):
    """Moulure [(saillie, z), ...] de bas en haut autour d'un contour."""
    r = np.array(orient(shape).exterior.coords)[:-1, :2]
    if A.lod == 2:
        prof = [prof[0], max(prof), prof[-1]] if len(prof) > 3 else prof
    e = np.roll(r, -1, 0) - r
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    n = np.c_[e[:, 1], -e[:, 0]]
    b = n + np.roll(n, 1, 0)
    b /= np.maximum((b * n).sum(1), 0.35)[:, None]
    rows = [np.c_[r + b * d, np.full(len(r), z)] for d, z in prof]
    for p, q in zip(rows, rows[1:]):
        A.loft(p, q, mat, tint, lm=False)


def pinacle(A, u, v, z0, z1, w, tint=GRES, fut=0.45, rot=None):
    """Pinacle carré de côté w : fût, gâbles, pyramide à crochets réduite à ses quatre pans, fleuron."""
    zm = z0 + (z1 - z0) * fut
    if A.lod == 0 and w > 0.35:
        A.pointe(u, v, zm, z1 - 0.25, w * 0.42, 4, tint=tint, base=z0, rot=rot)
        A.tour(u, v, [(w * 0.5, zm - 0.25), (w * 0.62, zm - 0.05), (w * 0.38, zm + 0.22)], 4, tint=tint, rot=rot)
        A.tour(u, v, [(0.03, z1 - 0.62), (0.13, z1 - 0.42), (0.04, z1 - 0.24), (0.075, z1 - 0.1), (0, z1)], 4, tint=tint, rot=rot)
    else:
        A.pointe(u, v, zm, z1, w * 0.45, 4, tint=tint, base=z0, rot=rot)


def dais(A, F, s, z0, z1, w, sail, tint=GRES):
    """Tabernacle de contrefort : socle, niche sous un dais à gâble. Statue réduite à un volume."""
    h = z1 - z0
    if A.lod == 2:
        return
    P = lambda s0, s1, a, b, d: A.tris(_boite(F, s0, s1, a, b, 0, d), PIERRE, tint, lm=False)
    P(s - w / 2, s + w / 2, z0, z0 + h * 0.18, sail)
    if A.lod == 0:
        P(s - w * 0.2, s + w * 0.2, z0 + h * 0.18, z0 + h * 0.52, sail * 0.6)
        for q in (-1, 1):
            F.lame(s + q * w * 0.44, 0.12, z0 + h * 0.18, z0 + h * 0.6, sail - 0.14, sail, tint=tint, top=False)
    zg = z0 + h * 0.6
    c, a, b = F(s, z1, sail * 0.35), F(s - w / 2, zg, sail), F(s + w / 2, zg, sail)
    e, g = F(s + w / 2, zg, 0), F(s - w / 2, zg, 0)
    A.tris([[a, b, c], [b, e, c], [g, a, c], [a, g, e], [a, e, b]], PIERRE, tint, lm=False)


def _boite(F, s0, s1, z0, z1, d0, d1):
    a = np.array([F(s, z, d) for d in (d0, d1) for s, z in ((s0, z0), (s1, z0), (s1, z1), (s0, z1))])
    q = np.array([(4, 5, 6, 7), (0, 4, 7, 3), (5, 1, 2, 6), (7, 6, 2, 3), (0, 1, 5, 4)])
    return np.concatenate([a[q[:, [0, 1, 2]]], a[q[:, [0, 2, 3]]]])


# --- massif occidental ----------------------------------------------------------------------------------------------

def etages():
    """Contours des trois étages, contreforts compris : [(contour, z0, z1)]. Le nu du mur ne change pas à l'intérieur d'un étage."""
    R = lambda *q: box(min(q[0], q[2]), min(q[1], q[3]), max(q[0], q[2]), max(q[1], q[3]))
    ouest, out = (6.3, -6.1, -22.6, -35.2), []

    def etage(z0, z1, coeur, dw, hw, nord, sud, plus=()):
        g = [R(*c) for c in coeur] + [R(coeur[0][0] + 1, v - hw, dw, v + hw) for v in ouest]
        g += [R(a, 6.0, b, e) for a, b, e in nord] + [R(a, -34.4, b, e) for a, b, e in sud] + list(plus)
        out.append((unary_union(g).buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre"), z0, z1))

    esc = [Point(-5.6, -36.8).buffer(1.5, 2), Point(-5.4, 8.3).buffer(1.5, 2)]
    coin = [R(5, 4.4, 9.9, 7.35), R(5, -36.1, 9.7, -33.2)]
    bas = [(-8.8, -36.1, 7.5, 7.35)]
    etage(SOL, 17.2, bas, -13.0, 1.25, [(-8.8, -6.5, 11.1), (4.3, 6.6, 11.3)], [(-8.8, -6.7, -39.9), (4.1, 6.3, -39.9)], esc + coin)
    etage(17.2, 27.2, bas, -12.9, 1.02, [(-8.8, -6.6, 11.0), (4.4, 6.5, 11.2)], [(-8.8, -6.8, -39.8), (4.2, 6.2, -39.8)], esc + coin)
    etage(27.2, 31.0, bas, -12.45, 0.95, [(-8.6, -6.7, 10.9), (4.6, 6.4, 11.1)], [(-8.8, -6.8, -39.5), (4.3, 6.1, -39.6)], esc + coin)
    est = [Point(8.1, 5.6).buffer(1.75, 2), Point(7.6, -34.1).buffer(1.75, 2)]
    etage(31.0, 39.6, [(-8.4, -36.3, 7.6, 7.45)], -12.4, 0.95, [(-8.5, -6.6, 10.9), (4.7, 6.4, 11.3)], [(-8.8, -6.7, -39.7), (4.3, 6.2, -39.8)], esc + est)
    etage(39.6, 48.8, [(-8.4, -36.3, 7.6, 7.45)], -11.2, 0.72, [(-8.4, -6.7, 9.9), (4.9, 6.3, 10.2)], [(-8.7, -6.9, -38.6), (4.5, 6.0, -38.7)], est)
    haut = [(-7.4, -35.5, 6.7, -22.0), (-7.4, -6.5, 6.9, 7.0), (-7.75, -23.0, 6.0, -5.8)]
    dos = [R(5, -6.7, 8.4, -5.3), R(5, -23.65, 8.35, -22.2)]
    etage(50.2, 60.4, haut, -10.55, 0.74, [(-8.05, -6.9, 9.5), (5.1, 6.4, 9.75)], [(-8.3, -6.9, -38.3), (4.9, 6.2, -38.4)], est + dos)
    etage(60.4, 73.0, haut, -9.85, 0.68, [(-8.0, -6.95, 8.8), (5.15, 6.3, 9.0)], [(-8.3, -7.0, -37.4), (4.95, 6.1, -37.5)], est + dos)
    return out


def rose(A, F, s, z, r):
    """Grande rose : seize paires de pétales autour d'un œil, écoinçons à jours aveugles."""
    d = -0.9
    n = (32, 24, 12)[A.lod]
    trou = rond(s, z, r, n, math.pi / n)
    if A.lod == 2:
        F.face(trou, 0.03, VITRE, VITRAIL, lm=False)
        return Polygon()
    F.face(trou, d - 0.3, VITRE, VITRAIL, lm=False)
    F.tranche(orient(trou, -1).exterior.coords, d - 0.3, 0)
    if A.lod < 2:
        k = 32 if A.lod == 0 else 16
        jours = [rond(s, z, r * 0.1, 8)]
        for i in range(k):
            a = (i + 0.5) * 2 * math.pi / k
            w = math.pi * 2 * r * 0.8 / k * 0.36
            c, e = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            p = lambda x, y: np.array([s, z]) + c * x * r + e * y
            tete = [p(0.8, w), p(0.86, w * 0.75), p(0.9, 0), p(0.86, -w * 0.75), p(0.8, -w)] if A.lod == 0 else [p(0.8, w), p(0.9, 0), p(0.8, -w)]
            jours.append(Polygon([p(0.17, -0.05), *tete[::-1], p(0.17, 0.05)]))
        F.plaque(trou.difference(unary_union(jours)), d - 0.3, d, dos=False, bords=A.lod == 0, dehors=False, tint=GRES_CLAIR, lm=False)
    return trou


def harpe(A, F, s0, s1, z0, z1, pas=1.6, d=0.45, larg=0.24, gables=0.0):
    """Meneaux libres devant le mur, liés en tête par une arcature ; gables : hauteur des gâbles aigus qui la dépassent."""
    if A.lod == 2:
        return
    n = max(1, round((s1 - s0) / pas))
    q = (s1 - s0) / n
    zn = z1 - q * 0.95
    for i in range(n + 1):
        F.lame(s0 + i * q, larg, z0, zn, d - 0.22, d, top=False)
    arcs = unary_union([ogive(s0 + (i + 0.5) * q, q - larg, zn - 0.4, zn, zn + q * 0.62, 3 if A.lod == 0 else 2) for i in range(n)])
    F.plaque(rect(s0 - larg / 2, zn - 0.1, s1 + larg / 2, z1).difference(arcs), d - 0.22, d, dos=False, bords=False, lm=False)
    if gables and A.lod == 0:
        for i in range(n):
            c = s0 + (i + 0.5) * q
            F.plaque(LineString([(c - q * 0.42, z1 - 0.5), (c, z1 + gables), (c + q * 0.42, z1 - 0.5)]).buffer(0.07, cap_style="flat", join_style="mitre"), d + 0.01, d + 0.12, dos=False, lm=False)


def gable(A, F, s, w, z0, z1, d0, d1, jour=True):
    """Fronton aigu à jour."""
    e = max(0.16, w * 0.07)
    t = Polygon([(s - w / 2, z0), (s + w / 2, z0), (s, z1)])
    if jour and A.lod < 2:
        h = (z1 - z0)
        i = Polygon([(s - w / 2 + e * 2.2, z0 + e), (s + w / 2 - e * 2.2, z0 + e), (s, z1 - e * 2.2 * h / (w / 2))])
        if not i.is_empty and i.area > 0.05:
            c = z0 + h * 0.3
            t = t.difference(i.difference(rond(s, c, w * 0.16, 8).difference(rond(s, c, w * 0.11, 8))) if A.lod == 0 else i)
    F.plaque(t, d0, d1, dos=False, bords=A.lod == 0, lm=False)


def portail(A, F, s, w, zs, zt, prof):
    """Portail à voussures en retrait, vantaux sombres."""
    if A.lod == 2:
        F.face(ogive(s, w * 0.9, SOL, zs, zt, 1), 0.03, PIERRE, GRES_NOIR)
        return Polygon()
    n = (6, 4)[A.lod]
    trou = ogive(s, w, SOL, zs, zt, n)
    k = (4, 2, 1)[A.lod]
    prev = trou
    for i in range(1, k + 1):
        g = ogive(s, w * (1 - 0.42 * i / k), SOL, zs, zt - (zt - zs) * 0.3 * i / k, n)
        F.tranche(orient(prev, -1).exterior.coords, -prof * i / k, -prof * (i - 1) / k)
        F.face(prev.difference(g) if i < k else prev, -prof * i / k, PIERRE if i < k else PIERRE, GRES if i < k else GRES_NOIR, lm=False)
        prev = g
    F.face(rect(s - w * 0.24, SOL, s + w * 0.24, zs + 0.2), -prof + 0.04, "bois_peint", "#6b3b2c", lm=False)
    return trou


def beffroi(A, F, s, z0=52.3):
    """Trois hautes baies ouvertes sur la chambre des cloches, sous des gâbles."""
    out = []
    for q, w, zs, zt, zg in ((-3.95, 1.45, 66.0, 67.9, 71.6), (-0.1, 2.9, 66.4, 69.4, 72.7), (3.8, 1.45, 66.0, 67.9, 71.6)):
        out.append(baie(A, F, s + q, w, z0, zs, zt, prof=1.1, lancettes=2 if w < 2 else 3, fond=FOND, ebrase=0.25, bord=False))
        if A.lod < 2:
            gable(A, F, s + q, w + 1.0, zt - 1.6, zg, 0.05, 0.22)
    if A.lod < 2:
        for q in (-2.45, 2.25):
            F.lame(s + q, 0.42, z0, 68.2, 0, 0.35)
            pinacle(A, *(F.a + F.t * (s + q) + F.n * 0.2), 68.2, 73.0, 0.4)
    return out


def massif(A):
    W, E, N, S = (-1, 0), (1, 0), (0, 1), (0, -1)
    lots = etages()
    vit = lambda w, z0, zs, zt, **k: lambda F, s: baie(A, F, s, w, z0, zs, zt, **k)
    niveau1 = [((-8.8, 0), W, lambda F, s: portail(A, F, s, 6.2, 14.5, 19.2, 2.2)), ((-8.8, -14.4), W, lambda F, s: portail(A, F, s, 10.2, 15.0, 22.3, 2.9)),
               ((-8.8, -29), W, lambda F, s: portail(A, F, s, 6.2, 14.5, 19.2, 2.2)),
               ((0, 7.35), N, vit(5.2, 15.6, 22.2, 26.6, prof=1.0, lancettes=4, ebrase=0.7)), ((-0.6, -36.1), S, vit(5.2, 15.6, 22.2, 26.6, prof=0.8, lancettes=4, ebrase=0.7))]
    haute = lambda F, s: baie(A, F, s, 4.1, 32.8, 40.8, 44.6, prof=1.6, lancettes=3, ebrase=1.6, fond=FOND)
    niveau2 = [((-8.4, 0), W, haute), ((-8.4, -29), W, haute), ((-8.4, -14.35), W, lambda F, s: rose(A, F, s, 38.3, 6.55)),
               ((-0.3, 7.45), N, haute), ((-0.55, -36.3), S, haute), ((7.6, -0.4), E, haute), ((7.6, -28.6), E, haute)]
    bef = lambda F, s: beffroi(A, F, s)
    niveau3 = [((-7.4, -0.1), W, bef), ((-7.4, -29.1), W, bef), ((-0.9, 7.0), N, bef), ((-0.4, -35.5), S, bef), ((6.9, -0.9), E, bef), ((6.7, -28.4), E, bef),
               ((-7.75, -11.45), W, vit(3.2, 53.4, 61.6, 64.6, prof=0.9, lancettes=2, ebrase=0.45)), ((-7.75, -17.05), W, vit(3.2, 53.4, 61.6, 64.6, prof=0.9, lancettes=2, ebrase=0.45)),
               ((6.0, -14.5), E, vit(1.5, 53.6, 61.6, 63.6, prof=0.7, lancettes=2, ebrase=0.55))]
    if A.lod == 2:  # un seul contour par étage
        lots = [(lots[1][0].simplify(0.9), SOL, 31.0)], [(lots[4][0].simplify(0.7), 31.0, 48.8)], [(lots[6][0].simplify(0.7), 50.2, 73.0)]
    else:
        lots = lots[:3], lots[3:5], lots[5:]
    for a, b in zip(lots, (niveau1, niveau2, niveau3)):
        etage_perce(A, a, b)
    galeries(A)
    decor(A)
    plateforme(A)


def etage_perce(A, lots, baies):
    """Étage à contreforts en retraits successifs, percé : baies = [(point du mur, normale, fonction(cadre, s) -> trou ou liste)].

    Une baie peut traverser plusieurs retraits : elle est posée une fois, son trou est retiré de chaque assise du même mur."""
    poses = {}
    for k, (g, a, b) in enumerate(lots):
        for F in A.anneau(g):
            mur, trous = rect(0, a, F.L, b), []
            for i, (p, n, f) in enumerate(baies):
                s = F.s(p)
                if F.n @ np.asarray(n, "f8") < 0.98 or not 0 < s < F.L or abs((np.asarray(p) - F.a) @ F.n) > 0.3:
                    continue
                if i not in poses:
                    q = f(F, s)
                    poses[i] = s, unary_union(q if isinstance(q, list) else [q])
                trous.append(translate(poses[i][1], s - poses[i][0], 0))
            F.face(mur.difference(unary_union(trous)) if trous else mur, 0)
        if k + 1 < len(lots):
            A.dalle(g.buffer(0.01, join_style="mitre").difference(lots[k + 1][0]), b, PIERRE, GRES, lm=False)
    if len(poses) < len(baies):
        raise ValueError(f"baies sans mur : {[baies[i][0] for i in range(len(baies)) if i not in poses]}")


def _tete(base, blocs):
    return unary_union([base, *[box(min(a, c), min(b, d), max(a, c), max(b, d)) for a, b, c, d in blocs]])


def galeries(A):
    """Galerie sous la rose, galerie des apôtres, encorbellement et garde-corps à 50 m."""
    ouest = (6.35, -6.1, -22.55, -35.25)
    g = _tete(box(-8.9, -36.9, 8.1, 7.9), [(-11.75, v - 1.35, -6, v + 1.35) for v in ouest]
              + [(-9.1, 5, -6.0, 10.9), (3.9, 5, 7.1, 11.0), (-9.3, -39.4, -6.3, -30), (3.8, -39.5, 6.8, -30), (5, 3.4, 10.4, 7.9), (5, -36.4, 10.0, -32.2)])
    if A.lod == 2:
        g = g.simplify(0.9)
    s = lambda d: g.buffer(-d, join_style="mitre")
    corniche(A, g, [(-0.75, 47.6), (-0.6, 48.3), (-0.1, 48.75), (0, 48.8), (0, 49.0)] if A.lod < 2 else [(-0.75, 47.6), (0, 48.8)])
    A.dalle(g, 49.0, PIERRE, GRES, lm=False)
    A.dalle(s(0.7), 47.7, PIERRE, GRES_NOIR, up=False, lm=False) if A.lod == 0 else None
    # à l'est, le comble de la nef vient buter contre le massif : pas de garde-corps
    nef = lambda F: not (F.n[0] > 0.9 and -22 < F.a[1] < -5 and F.L > 8)
    balustrade(A, g, 49.0, 50.2, cotes=nef)
    A.prisme(lots_bas(A), 49.0, 50.2, top=False)
    if A.lod < 2:
        F = A.cadre((-8.4, 5.3), (-8.4, -34.2))
        for a, b in ((0.2, 10.2), (12.9, 25.7), (29.0, 38.2)):
            F.plaque(rect(a, 30.4, b, 31.9), 0.45, 0.62, dos=False, lm=False) if A.lod else _garde(A, F, a, b, 30.6, 31.9, 0.5)
            q = _boite(F, a, b, 30.2, 30.6, 0, 0.66)
            A.tris(q, PIERRE, GRES, lm=False)
        n = 15 if A.lod == 0 else 8  # galerie des apôtres
        a, b = 12.95, 25.7
        w = (b - a) / n
        F.plaque(rect(a, 45.6, b, 49.4).difference(unary_union([ogive(a + (i + 0.5) * w, w * 0.72, 45.9, 47.9, 48.6, 2) for i in range(n)])), 0.35, 0.6,
                 dos=False, bords=A.lod == 0, lm=False)
        A.tris(_boite(F, a, b, 45.2, 45.6, 0, 0.7), PIERRE, GRES, lm=False)


def lots_bas(A):
    """Assise entre les galeries et l'étage du beffroi."""
    return etages()[5][0].simplify(0.35 if A.lod == 2 else 0)


def _garde(A, F, a, b, z0, z1, d):
    n = max(1, round((b - a) / 0.7))
    w = (b - a) / n
    m = (z0 + z1) / 2
    t = [Polygon([(a + (i + 0.12) * w, m), (a + (i + 0.5) * w, z0 + 0.16), (a + (i + 0.88) * w, m), (a + (i + 0.5) * w, z1 - 0.16)]) for i in range(n)]
    F.plaque(rect(a, z0, b, z1).difference(MultiPolygon(t)), d, d + 0.14, lm=False)


def decor(A):
    """Dais des contreforts, gâbles des portails, meneaux libres, pinacles d'escalier."""
    ouest = (6.35, -6.1, -22.55, -35.25)
    haut = [((-10.55, v + 0.75), (-10.55, v - 0.75)) for v in ouest] + [((-8.35, -38.3), (-6.85, -38.3)), ((4.8, -38.4), (6.3, -38.4)),
                                                                       ((-6.75, 9.5), (-8.25, 9.5)), ((6.5, 9.75), (5.0, 9.75))]
    if A.lod == 2:
        A.pointe(-5.7, -37.4, 39.6, 48.6, 0.75, 4, base=31)
        for a, b in haut:  # premier retrait des contreforts du beffroi
            F = A.cadre(a, b)
            F.face(rect(0, 50.2, F.L, 60.4), 0)
            F.tranche([(F.L, 50.2), (F.L, 60.4), (0, 60.4), (0, 50.2)], -0.75, 0)
        return
    fronts = [((-12.4, v + 1), (-12.4, v - 1)) for v in ouest] + [((-8.75, -39.7), (-6.75, -39.7)), ((4.25, -39.8), (6.25, -39.8)),
                                                                 ((-6.55, 10.95), (-8.55, 10.95)), ((6.45, 11.3), (4.65, 11.3))]
    for a, b in fronts:
        F = A.cadre(a, b)
        dais(A, F, 1.0, 29.6, 40.4, 1.5, 0.55)
        dais(A, F, 1.0, 15.0, 20.0, 1.7, 0.75) if a[0] < -12 else None
    for a, b in haut:
        dais(A, A.cadre(a, b), 0.75, 53.4, 61.8, 1.3, 0.3)
    if A.lod == 0:  # colonnettes d'angle et meneau aveugle sur la face des contreforts
        for lot, w, bandes in ((fronts, 2.0, ((20.6, 29.2), (31.2, 39.2))), (haut, 1.5, ((50.4, 60.2),))):
            for a, b in lot:
                G = A.cadre(a, b)
                for z0, z1 in bandes:
                    for s in (0.09, G.L - 0.09):
                        G.lame(s, 0.18, z0, z1, 0, 0.12)
                G.lame(G.L / 2, 0.14, 40.8 if w > 1.8 else 62.4, 47.2 if w > 1.8 else 71.2, 0 if w > 1.8 else -0.6, 0.02, top=False) if w < 1.8 else None
    F = A.cadre((-8.8, 7.0), (-8.8, -36.0))
    at = lambda v: 7.0 - v
    gable(A, F, at(-14.4), 8.6, 21.0, 31.6, 0.75, 0.95)
    A.pointe(-10.0, -14.4, 33.0, 39.4, 0.32, 4, base=30.0)
    for q in (-3.4, -2.1, 2.1, 3.4):
        A.pointe(-10.0, -14.4 + q, 30.6 + 2.2 / abs(q), 34.6 + 6 / abs(q), 0.2, 4, base=22.0 + 14 / abs(q))
    for v in (0.0, -29.0):
        gable(A, F, at(v), 5.6, 18.4, 24.6, 0.5, 0.7)
        harpe(A, F, at(v) - 4.7, at(v) - 1.5, 17.5, 30.4)
        harpe(A, F, at(v) + 1.5, at(v) + 4.7, 17.5, 30.4)
        harpe(A, F, at(v) - 0.75, at(v) + 0.75, 25.0, 30.36, 1.5)
    for q in (-1, 1):
        harpe(A, F, at(-14.4) + (3.9 if q > 0 else -7.1), at(-14.4) + (7.1 if q > 0 else -3.9), 17.5, 30.4)
    F = A.cadre((-8.4, 7.0), (-8.4, -36.0))
    for v in (0.0, -29.0):  # devant les grandes baies du deuxième étage
        harpe(A, F, at(v) - 4.8, at(v) + 4.8, 31.9, 48.7, gables=2.6)
    # vis d'escalier à l'angle sud-ouest et nord-ouest, terminées en flèche
    for u, v in ((-5.7, -37.4), (-5.5, 8.9)):
        A.tour(u, v, [(0.95, 39.6), (0.8, 40.2), (0.72, 44.6), (0.0, 49.0)], 6)


def plateforme(A):
    """Garde-corps et sol de la plateforme, à 66 m du parvis : 74,1 au nord, 73,3 sous la maisonnette."""
    ouest = ((6.4, 1), (-6.1, 1), (-22.55, 0), (-35.25, 0))
    nord = _tete(box(-8.35, -21.1, 7.2, 7.5), [(-10.35, v - 1.42, -6, v + 1.42) for v, n in ouest if n]
                 + [(-8.9, 5, -6.0, 9.45), (3.3, 5, 7.2, 9.8), (5, 3.4, 10.1, 7.6), (5, -7.5, 9.15, -4.6)])
    sud = _tete(box(-7.75, -36.35, 7.35, -21.1), [(-10.35, v - 1.4, -6, v + 1.4) for v, n in ouest if not n]
                + [(-9.1, -38.1, -6.4, -30), (4.05, -38.2, 6.85, -30), (5, -36.4, 9.6, -32.1), (5, -24.0, 9.2, -21.1)])
    for g, z, zb, tint in ((nord, 74.1, 75.2, GRES_HAUT), (sud, 73.3, 74.4, GRES_HAUT)):
        if A.lod == 2:
            g = g.simplify(0.9)
        r = g.difference(box(-12, -21.1, 12, 20) if z < 74 else box(-12, -50, 12, -21.1))
        corniche(A, r, [(-0.75, 71.9), (-0.55, 72.6), (-0.08, z - 0.35), (0, z - 0.3), (0, z)] if A.lod < 2 else [(-0.75, 71.9), (0, z - 0.3)], tint)
        A.dalle(r, z, "dalle_granit", "#a89c8f")
        balustrade(A, r, z, zb, tint=tint, cotes=lambda F: abs(F.a[1] + F.t[1] * F.L / 2 + 21.1) > 0.3 or abs(F.n[1]) < 0.5)
    maisonnette(A)
    if A.lod < 2:  # orifice de la voûte, au milieu de la plateforme
        A.tour(-1.0, -14.2, [(1.25, 74.1), (1.25, 74.6), (0.0, 75.0)], 12, tint=GRES_CLAIR)


def maisonnette(A):
    u0, v0, u1, v1, z0 = -6.6, -34.8, 5.8, -21.4, 73.3
    old = A.year < 1986
    ze, zr = (77.15, 77.55) if old else (77.0, 78.65)
    mur = "#d3c6ae" if not old else "#c9bda8"
    zb, zl, e = (75.0, 76.45, 0.38) if old else (74.5, 76.0, 0.45)  # fenêtres : appui, linteau, demi-largeur
    r = box(u0, v0, u1, v1)
    for F in A.anneau(r):
        n = 5
        w = F.L / n
        trous = []
        if A.lod < 2:
            for i in range(n):
                s = (i + 0.5) * w
                q = rect(s - e, zb, s + e, zl)
                trous.append(q)
                F.tranche(orient(q, -1).exterior.coords, -0.15, 0, "enduit_ancien", mur)
                F.face(q, -0.15, VITRE, "#333a3f", lm=False)
                if A.lod == 0:
                    F.plaque(q.buffer(0.14, join_style="mitre").difference(q), 0, 0.03, tint=GRES_CLAIR, dos=False, bords=False, lm=False)
                    F.plaque(rect(s - e, zb, s + e, zl).difference(MultiPolygon([rect(s + a, zb + z, s + a + e - 0.09, zb + z + 0.42) for a in (0.05 - e, 0.04) for z in (0.04, 0.52, 1.0)])),
                             -0.13, -0.09, "bois_peint", "#e4e0d6", dos=False, bords=False, dehors=False, lm=False)
        F.face(rect(0, z0, F.L, ze).difference(unary_union(trous)), 0, "enduit_ancien", mur)
    d = 0.42
    A.dalle(r.buffer(d, join_style="mitre"), ze, "bois_peint", "#8f8a7d", up=False, lm=False)
    a = [(u0 - d, v0 - d), (u1 + d, v0 - d), (u1 + d, v1 + d), (u0 - d, v1 + d)]
    b = [(-2.2, -30.2), (1.4, -30.2), (1.4, -26.0), (-2.2, -26.0)]
    zinc, tint = ("zinc", "#a9aba6") if old else (TOIT, "#8aa096")
    A.loft(np.c_[a, [ze] * 4], np.c_[a, [ze + 0.14] * 4], zinc, tint)
    A.loft(np.c_[a, [ze + 0.14] * 4], np.c_[b, [zr] * 4], zinc, tint)
    A.dalle(Polygon(b), zr, zinc, tint)
    if A.lod < 2:
        A.pave(-1.0, -28.8, 0.2, -27.5, zr, zr + 0.55, "zinc", "#8a908f")
    A.pave(-3.0, -21.4, 5.0, -20.2, 74.1, 75.9, "enduit_ancien", mur)


# --- octogone -------------------------------------------------------------------------------------------------------

def ring8(a, u=0.0, v=0.0):
    """Octogone à pans tournés vers les axes, a : distance des pans au centre."""
    return Polygon([(u + a / C8 * math.cos((k + 0.5) * math.pi / 4), v + a / C8 * math.sin((k + 0.5) * math.pi / 4)) for k in range(8)])


def _face8(A, k, a, w=None):
    """Cadre du pan k (normale à 45 k degrés), à la distance a de l'axe, milieu en s = w / 2."""
    p = k * math.pi / 4
    n, t = np.array([math.cos(p), math.sin(p)]), np.array([-math.sin(p), math.cos(p)])  # t : vers la droite vu de dehors
    w = w or 2 * a * math.tan(math.pi / 8)
    return A.cadre(n * a - t * w / 2, n * a + t * w / 2)


def _pile(k, moitie):
    """Plan d'une pile d'angle, au-dessus de l'arête k, d'après la moitié de son contour (x le long de la normale du pan, y vers l'arête)."""
    p = (k + 0.5) * math.pi / 4
    c, s = math.cos(math.pi / 8), math.sin(math.pi / 8)
    q = [(x * c + y * s, x * s - y * c) if y is not None else (x, t) for x, y, *r in moitie for t in (r or [0])]
    full = [*q, *[(r, -t) for r, t in q[::-1] if abs(t) > 1e-6]]
    e, f = np.array([math.cos(p), math.sin(p)]), np.array([-math.sin(p), math.cos(p)])
    return orient(Polygon([e * r + f * t for r, t in full]).buffer(0))


def octogone(A):
    """Tour octogonale : huit piles, hautes baies à deux jours superposés, vides de part en part."""
    if A.lod == 2:
        return octogone_loin(A)
    lo, h = A.lod, GRES_HAUT
    n = (6, 3)[lo]
    m0 = [(4.35, 1.3), (4.95, 1.0), (5.15, 1.0)] + ([(5.6, 1.45), (5.75, 1.75), (6.25, 2.05)] if lo == 0 else []) + [(6.5, 2.28)]
    tip = lambda r, w=0.38: [(r, None, w)]
    haut = [(4.6, 1.2), (5.25, 1.2), (5.45, 1.9)]
    etage = [(74.0, 90.3, m0, 7.5), (90.3, 97.4, m0, 7.25), (97.4, 103.4, m0, 6.98), (103.4, 110.15, haut, 6.7)] if lo == 0 else [(74.0, 95.0, m0, 7.4), (95.0, 110.15, m0, 6.8)]
    for k in range(8):
        for i, (a, b, moitie, r) in enumerate(etage):
            w = 0.38 if i < len(etage) - 1 else 0.3
            inner = [(4.35 / C8 if moitie is m0 else 4.6 / C8, None, 0.0)]
            g = _pile(k, inner + moitie + tip(r, w))
            A.prisme(g, a, b, tint=h, top=True)
    F8 = [_face8(A, k, 5.0, 3.0) for k in range(8)]
    for k, F in enumerate(F8):
        c = 1.5
        # allège et glacis
        F.plaque(rect(c - 1.25, 74.0, c + 1.25, 78.4), -0.65, 0.15, tint=h, bords=False, dehors=False)
        q = np.array([F(c - 2.35, 77.0, 1.5), F(c + 2.35, 77.0, 1.5), F(c + 1.05, 78.4, 0.0), F(c - 1.05, 78.4, 0.0)])
        A.tris(q[[[0, 1, 2], [0, 2, 3]]], PIERRE, h, lm=False)
        F.face(rect(c - 2.35, 74.0, c + 2.35, 77.0), 1.5, tint=h)
        q = np.array([F(c - 1.2, 78.4, 0.0), F(c + 1.2, 78.4, 0.0), F(c + 1.2, 78.4, -0.65), F(c - 1.2, 78.4, -0.65)])
        A.tris(q[[[0, 1, 2], [0, 2, 3]]], PIERRE, h, lm=False)
        # tête des grandes baies : trois rouleaux
        for d0, d1, w, hw, zt in ((-0.65, 0.15, 1.35, 1.0, 100.5), (0.15, 0.95, 1.95, 1.5, 101.1), (0.95, 1.5, 2.35, 2.0, 101.7)):
            F.plaque(rect(c - w, 95.5, c + w, 103.4).difference(ogive(c, 2 * hw, 95.0, 97.2, zt, n)), d0, d1, tint=h, dehors=False, dos=d0 < 0 or lo == 0)
        # remplage : meneau, barlotières, arcature à mi-hauteur, trèfle
        jour = ogive(c, 2.0, 78.4, 97.2, 100.5, n)
        z = [78.45, 81.2, 84.0, 86.9, 89.7, 92.4, 95.1] if lo == 0 else [78.45, 89.7]
        pan = [rect(c + q * 0.5 - 0.375, a + 0.05, c + q * 0.5 + 0.375, b - 0.05) for q in (-1, 1) for a, b in zip(z, z[1:])]
        pan += [ogive(c + q * 0.5, 0.75, z[-1] + 0.05, 97.6, 98.35, 3) for q in (-1, 1)]
        pan += [lobes(c, 99.0, 0.42, 3, 3) if lo == 0 else rond(c, 99.0, 0.36, 6)]
        F.plaque(jour.difference(unary_union(pan)), -0.2, 0.0, tint=h, bords=False, dehors=False, lm=False)
        for q in (-1, 0, 1):  # meneau et piédroits, en épaisseur
            F.lame(c + q * 0.93, 0.18, 78.4, 97.4 if q else 98.6, -0.34, 0.1, tint=h, top=False)
        if lo == 0:
            for q in (-1, 1):  # petits gâbles à 90 m
                F.plaque(Polygon([(c + q * 0.5 - 0.44, 89.6), (c + q * 0.5 + 0.44, 89.6), (c + q * 0.5, 91.3)]).difference(rond(c + q * 0.5, 90.05, 0.17, 6)), -0.16, -0.04, tint=h, bords=False, lm=False)
        # galerie en accolade entre les deux étages
        G = _face8(A, k, 6.5, 5.0)
        if lo < 2:
            b = rect(0.15, 102.1, 4.85, 103.6)
            nn = 6 if lo == 0 else 3
            w = 4.7 / nn
            b = b.difference(MultiPolygon([Polygon([(0.15 + (i + 0.1) * w, 102.85), (0.15 + (i + 0.5) * w, 102.28), (0.15 + (i + 0.9) * w, 102.85), (0.15 + (i + 0.5) * w, 103.42)]) for i in range(nn)]))
            G.plaque(b, 0.0, 0.16, tint=h, bords=lo == 0, dehors=False, lm=False)
            for q in (-1, 1):  # nervures croisées du gâble
                G.plaque(LineString([(2.5 + q * 2.2, 98.9), (2.5 + q * 1.5, 100.6), (2.5 + q * 0.45, 102.0), (2.5, 103.6), (2.5 - q * 0.05, 104.4)]).buffer(0.1, cap_style="flat", join_style="mitre"),
                         0.02 if q > 0 else 0.06, 0.2 if q > 0 else 0.24, tint=h, dos=lo == 0, dehors=lo == 0, lm=False)
            p = G.a + G.t * 2.5 + G.n * 0.1
            pinacle(A, *p, 103.6, 106.9, 0.42, tint=h, rot=k * math.pi / 4 + math.pi / 4)
            A.dalle(Polygon([G(0.1, 0, 0.0)[:2], G(4.9, 0, 0.0)[:2], F(2.9, 0, 0.3)[:2], F(0.1, 0, 0.3)[:2]]), 102.1, PIERRE, h, lm=False)
        # étage haut
        H = _face8(A, k, 5.0, 4.0)
        H.plaque(rect(0.2, 103.4, 3.8, 110.2).difference(ogive(2.0, 2.3, 103.0, 107.3, 109.1, n)), -0.4, 0.3, tint=h, dehors=False)
        if lo < 2:
            H.plaque(ogive(2.0, 3.0, 107.0, 107.3, 109.6, n).difference(ogive(2.0, 2.45, 106.9, 107.3, 109.2, n)), 0.3, 0.45, tint=h, dos=False, lm=False)
        # pinacle d'arête
        e = (k + 0.5) * math.pi / 4
        r = 6.72 if lo < 2 else 6.8
        A.pointe(r * math.cos(e), r * math.sin(e), 104.8, 108.3, 0.24, 4, tint=h, base=103.4, rot=e + math.pi / 4)
        if lo == 0:  # dais et statues au droit des piles
            for zz, rr in ((83.6, 7.55), (87.4, 7.5)):
                A.tour(rr * math.cos(e), rr * math.sin(e), [(0.02, zz - 0.5), (0.3, zz), (0.26, zz + 1.9), (0.36, zz + 2.1), (0.0, zz + 3.4)], 6, tint=h)
    A.dalle(ring8(5.5), 110.2, PIERRE, h, lm=False)  # voûte sous la flèche
    A.dalle(ring8(4.6), 109.6, PIERRE, h, up=False, lm=False)


def octogone_loin(A):
    """lod 2 : piles, linteaux percés, meneaux. Les parois n'ont pas de dos : on voit le ciel de part en part."""
    h = GRES_HAUT
    for k in range(8):
        for a, b, r in ((74.0, 103.4, 7.15), (103.4, 110.1, 6.6)):
            A.prisme(_pile(k, [(4.4 / C8, None, 0.0), (4.95, 1.0), (r, None, 0.42)]), a, b, tint=h)
        F, c = _face8(A, k, 5.0, 2.8), 1.4
        F.face(rect(0, 95.0, 2.8, 110.2).difference(unary_union([ogive(c, 1.9, 94.0, 97.2, 100.5, 2), ogive(c, 1.9, 103.6, 107.3, 109.0, 2)])), 0.12, tint=h)
        F.face(rect(0, 74.0, 2.8, 78.4), 0.5, tint=h)
        F.lame(c, 0.24, 78.0, 99.8, -0.25, 0.0, tint=h, top=False)
    A.dalle(ring8(5.5), 110.2, PIERRE, h)


# hauteurs où passe le bas d'une fenêtre de tourelle, tour après tour de vis
VIS = [76.4, 79.2, 82.1, 85.2, 88.0, 90.9, 93.8, 96.8, 99.8, 102.3, 104.6, 106.9, 109.2]
TOURELLES = [(-5.78, 5.95, 0), (6.2, 5.85, 1), (5.62, -6.1, 2), (-6.05, -5.85, 3)]


def tourelle(A, u, v, q):
    """Tourelle d'escalier à jour : six pans, bandeaux qui montent avec la vis, marches visibles à travers."""
    h, lo, R = GRES_HAUT, A.lod, 1.24
    rot = math.atan2(v, u) + math.pi / 6
    ring = lambda r: [(u + r * math.cos(rot + i * math.pi / 3), v + r * math.sin(rot + i * math.pi / 3)) for i in range(6)]
    P = np.array(ring(R))
    zv = lambda t: np.interp(t, np.arange(len(VIS)), VIS)  # t en tours
    d = np.array([u, v]) / math.hypot(u, v)
    e = np.array([-d[1], d[0]])
    az = math.atan2(d[1], d[0]) + math.pi / 4
    if lo == 2:  # un pan sur deux percé, sans dos : le ciel passe
        for i in range(6):
            F, trous = A.cadre(P[i], P[(i + 1) % 6]), []
            if i % 2 == 0:
                for k in range(2, len(VIS) - 1):
                    z0, z1 = float(zv(k + i / 6)), min(float(zv(min(k + i / 6 + 1, len(VIS) - 1))) - 1.0, 108.3)
                    if z1 - z0 > 0.6:
                        trous.append(rect(0.36, z0, F.L - 0.36, z1))
            F.face(rect(0, 73.9, F.L, 108.8).difference(unary_union(trous)), 0, tint=h)
        A.tour(u, v, [(1.08, 108.4), (1.42, 109.1), (1.42, 110.4)], 6, tint=h, rot=rot)
        A.dalle(Polygon(ring(1.6)), 109.6, PIERRE, h)
        A.pointe(*(np.array([u, v]) + d * 1.25), 86.0, 94.0, 0.4, 4, tint=h, base=74.0, rot=az)
        return
    A.prisme(P, 73.9, 76.2, tint=h, top=False)
    ep, band = 0.2, 0.95
    for i in range(6):
        F = A.cadre(P[i], P[(i + 1) % 6])
        trous = []
        for k in range(0 if lo == 0 else 2, len(VIS) - 1):
            a0, a1, b0, b1 = (float(zv(min(k + (i + x) / 6 + y, len(VIS) - 1))) for y, x in ((0, 0.14), (0, 0.86), (1, 0.14), (1, 0.86)))
            b0, b1 = min(b0, 108.6 + band), min(b1, 108.6 + band)
            s0, s1, c = 0.17 * F.L, 0.83 * F.L, F.L / 2
            if b0 - band - a0 < 0.4:
                continue
            am, bm = (a0 + a1) / 2, (b0 + b1) / 2 - band
            if lo == 0:
                w = 0.06
                trous += [Polygon([(s0, a0), (c - w, am), (c - w, bm - 0.22), ((s0 + c) / 2, bm + 0.02), (s0, b0 - band - 0.22)]),
                          Polygon([(c + w, am), (s1, a1), (s1, b1 - band - 0.22), ((s1 + c) / 2, bm + 0.1), (c + w, bm - 0.22)])]
            else:
                trous.append(Polygon([(s0, a0), (s1, a1), (s1, b1 - band), (s0, b0 - band)]))
        F.plaque(rect(0, 76.2, F.L, 108.6).difference(unary_union([t for t in trous if t.is_valid])), -ep, 0, tint=h, bords=False, dehors=False, lm=False)
        if lo == 0:  # rampe : filet qui suit la vis
            t = np.arange(0, len(VIS) - 1) + i / 6
            t = t[t + 1 / 6 < len(VIS) - 1]
            a, b = zv(t) - 0.12, zv(t + 1 / 6) - 0.12
            q0, q1 = [np.stack([F(0 * a, a + dz, dd), F(0 * a + F.L, b + dz, dd)], 1) for dz, dd in ((0, 0.09), (0.16, 0.0))]
            A.tris(np.concatenate([np.stack([q0[:, 0], q0[:, 1], q1[:, 1]], 1), np.stack([q0[:, 0], q1[:, 1], q1[:, 0]], 1)]), PIERRE, h, lm=False)
        F.lame(0.0, 0.2, 76.2, 108.6, -0.05, 0.07, tint=h, top=False) if lo == 0 else None
    if lo == 0:  # marches : ruban en hélice entre le noyau et le mur
        k = 6
        t = np.linspace(0, len(VIS) - 1.6, int((len(VIS) - 1.6) * k) + 1)
        a = rot + t * 2 * math.pi
        z = zv(t) - 0.25
        o = np.stack([u + 1.0 * np.cos(a), v + 1.0 * np.sin(a), z], 1)
        c = np.stack([u + 0.12 * np.cos(a), v + 0.12 * np.sin(a), z], 1)
        up = np.concatenate([np.stack([c[:-1], o[:-1], o[1:]], 1), np.stack([c[:-1], o[1:], c[1:]], 1)])
        A.tris(up, PIERRE, h, lm=False)
        A.tris(up[:, ::-1] - [0, 0, 0.18], PIERRE, h, lm=False)
    A.tour(u, v, [(0.15, 74), (0.15, 109)], 4, tint=h)
    # couronne
    g = Polygon(ring(1.62))
    corniche(A, g, [(-0.36, 108.3), (-0.06, 109.0), (0, 109.05), (0, 109.3)], h)
    A.dalle(g, 109.3, PIERRE, h, lm=False)
    A.dalle(Polygon(ring(1.3)), 108.4, PIERRE, h, up=False, lm=False)
    balustrade(A, g, 109.3, 110.45, 0.55, 0.12, tint=h)
    # contreforts et pinacles qui épaulent la tourelle vers l'angle, ponts vers l'octogone
    for s, r, z1 in ((-1, 0.75, 97.0), (1, 0.75, 97.0), (0, 1.42, 91.5)):
        p = np.array([u, v]) + d * r + e * s * 1.18
        w = 0.42 if s else 0.5
        if lo == 0:
            pinacle(A, *p, 74.0, 84.5 if s else 82.5, w + 0.22, tint=h, fut=0.72, rot=az)
        A.pointe(*p, z1 - 4.2, z1, w * 0.55, 4, tint=h, base=74.0, rot=az)
    for z0, z1 in ((74.0, 79.2), (102.0, 103.6), (109.0, 109.5)):
        a, b, w = np.array([u, v]) - d * 1.0, d * 6.2, e * 0.4
        A.prisme(orient(Polygon([b - w, a - w, a + w, b + w])), z0, z1, tint=h, bottom=True, lm=False)


# --- flèche ---------------------------------------------------------------------------------------------------------

# (sommet, distance de la face extérieure à l'axe) des tourelles étagées de chaque arête
GRADINS = [(116.2, 5.92), (119.2, 5.18), (122.2, 4.55), (125.2, 3.95), (128.2, 3.35), (131.1, 2.8), (136.8, 2.15)]


def fleche(A):
    """Huit arêtes qui portent chacune sept petites tourelles à escalier, entre lesquelles on voit le ciel."""
    h, lo = GRES_HAUT, A.lod
    T8 = math.tan(math.pi / 8)
    ap = lambda z: np.interp(z, [110.2, 137.0], [3.95, 0.85])  # pyramide intérieure : distance des pans à l'axe
    dz = lambda z: ap(z) - 1.0
    hw = lambda z: ap(z) * T8
    trap = lambda a, b, f: Polygon([(0.5 - hw(a) + f, a), (0.5 + hw(a) - f, a), (0.5 + hw(b) - f, b), (0.5 - hw(b) + f, b)])
    A.prisme(ring8(5.42), 110.2, 111.7, tint=h)
    if lo < 2:
        balustrade(A, ring8(5.62), 109.9, 111.1, 0.75, 0.14, tint=h)
    for k in range(8):
        # première galerie : arcade aiguë sous un bandeau à jour
        F = _face8(A, k, 5.42)
        c = F.L / 2
        if lo == 2:
            F.face(rect(0.3, 111.7, F.L - 0.3, 114.9).difference(unary_union([rect(c + q * 0.95 - 0.7, 111.8, c + q * 0.95 + 0.7, 114.1) for q in (-1, 1)])), 0, tint=h)
        else:
            n, w = (7, 0.54) if lo == 0 else (4, 0.94)
            jours = [ogive(c + (i - (n - 1) / 2) * w, w * 0.68, 111.8, 113.5, 113.5 + w * 0.7, 2) for i in range(n)]
            if lo == 0:
                jours += [Polygon([(c + (i - (n - 1) / 2) * w + a * w * 0.34, 114.45 + b) for a, b in ((-1, 0), (0, -0.28), (1, 0), (0, 0.3))]) for i in range(n)]
            F.plaque(rect(0.2, 111.7, F.L - 0.2, 114.9).difference(unary_union(jours)), -0.16, 0, tint=h, bords=False, dehors=False, lm=False)
        # pan de la pyramide intérieure : lancettes serrées, un bandeau plein à chaque gradin
        G = _face8(A, k, 1.0, 1.0)
        z = [112.0, 116.6, 119.6, 122.5, 125.5, 128.5, 131.5, 134.2, 136.8]
        jours = []
        for a, b in zip(z, z[1:]):
            if lo == 2:
                if hw(b) > 0.45:
                    jours.append(trap(a + 0.25, b - 0.6, 0.4))
                continue
            half = (hw(b) - 0.14)
            n = max(1, round(2 * half / (0.42 if lo == 0 else 0.75)))
            w = 2 * half / n
            for i in range(n):
                s, zt = 0.5 + (i - (n - 1) / 2) * w, b - 0.34
                e = min(w * 0.36, 0.2)
                jours.append(Polygon([(s - e, a + 0.12), (s + e, a + 0.12), (s + e, zt - 0.4), (s, zt), (s - e, zt - 0.4)]) if lo == 0 else rect(s - e, a + 0.12, s + e, zt - 0.2))
        pan = trap(111.7, 137.0, 0).difference(unary_union(jours))
        if lo == 2:
            G.face(pan, dz, tint=h)
        else:
            G.plaque(pan, lambda z: dz(z) - 0.16, dz, tint=h, bords=False, dehors=False, lm=False)
    # tourelles étagées
    for k in range(8):
        e = (k + 0.5) * math.pi / 4
        d, t = np.array([math.cos(e), math.sin(e)]), np.array([-math.sin(e), math.cos(e)])
        z0 = 110.2
        for i, (z1, r) in enumerate(GRADINS):
            R = 0.54 if i < 6 else 0.46
            gradin(A, d * (r - R), e, R, z0 - (0.5 if lo < 2 else -0.1) * (i > 0), z1, h, long=i == 6)
            a, b = d * (r - 2 * R + 0.1), d * (ap(z0) / C8 - 0.2)  # voile qui la relie à la pyramide
            if (a - b) @ d > 0.1 and lo < 2:
                w = t * 0.14
                A.prisme([b - w, a - w, a + w, b + w], z0 - 0.3, z1 - 1.0, tint=h, lm=False)
            z0 = z1 - 0.1
    lanterne(A, h)


def gradin(A, p, e, R, z0, z1, tint, long=False):
    """Petite tourelle à six pans : jours en bas, bandeau ajouré en tête."""
    a = e + np.arange(6) * math.pi / 3 + math.pi / 6
    q = np.stack([p[0] + R * np.cos(a), p[1] + R * np.sin(a)], 1)
    zb = z1 - 1.15
    if A.lod == 2:
        a = e + np.arange(4) * math.pi / 2 + math.pi / 4
        A.prisme(np.stack([p[0] + R * 1.08 * np.cos(a), p[1] + R * 1.08 * np.sin(a)], 1), z0, z1, tint=tint)
        return
    for i in range(6):
        F = A.cadre(q[i], q[(i + 1) % 6])
        w, c = F.L, F.L / 2
        shape = rect(0, z0, w, z1)
        cuts = [rect(0.1, z1 - 2.75, w - 0.1, zb - 0.02)]
        if long:
            cuts.append(rect(0.1, z1 - 5.0, w - 0.1, z1 - 3.4))
        if A.lod == 0:
            cuts[0] = Polygon([(0.09, z1 - 2.75), (w - 0.09, z1 - 2.75), (w - 0.09, zb - 0.22), (c, zb - 0.02), (0.09, zb - 0.22)])
            cuts.append(Polygon([(c - 0.17, z1 - 0.62), (c, z1 - 0.98), (c + 0.17, z1 - 0.62), (c, z1 - 0.24)]))
            shape = shape.difference(unary_union([Polygon([(0.08, z1 + 1), (c, z1 - 0.16), (w - 0.08, z1 + 1)])]))  # crénelage aigu
        F.plaque(shape.difference(unary_union(cuts)), -0.09, 0, tint=tint, dos=A.lod == 0, bords=False, dehors=False, lm=False)
    A.dalle(Polygon(q), z1 - 1.12, PIERRE, tint, lm=False)
    if A.lod == 0:
        A.dalle(Polygon(q), z1 - 2.75, PIERRE, tint, lm=False)


def lanterne(A, h):
    """Colonne, couronne, lanterne, croix : de 136 m à la pointe."""
    lo = A.lod
    if lo == 2:
        A.tour(0, 0, [(0.86, 135.6), (0.86, 140.0), (1.42, 140.6), (1.42, 142.0)], 6, tint=h)
        A.dalle(Point(0, 0).buffer(1.5, 2), 141.0, PIERRE, h)
        A.tour(0, 0, [(0.9, 141.0), (1.02, 144.4), (0.33, 146.2)], 6, tint=h)
        A.tour(0, 0, [(0.33, 146.1), (0.2, 149.7), (0.0, 151.4)], 4, tint=h)
        for a in (0, math.pi / 2):
            d = np.array([math.cos(a), math.sin(a)])
            A.cadre(-d * 0.62, d * 0.62).plaque(Polygon([(0, 148.3), (0.62, 147.9), (1.24, 148.3), (0.62, 148.7)]), -0.05, 0.05, tint=h, bords=False, dehors=False)
        return
    for k in range(8):
        e = (k + 0.5) * math.pi / 4
        if lo < 2:
            A.pointe(0.93 * math.cos(e), 0.93 * math.sin(e), 140.1, 140.11, 0.13, 4, tint=h, base=135.6, rot=e + math.pi / 4)
            A.pointe(1.02 * math.cos(e), 1.02 * math.sin(e), 144.1, 145.0, 0.11, 4, tint=h, base=141.6, rot=e + math.pi / 4)
    A.tour(0, 0, [(0.42, 135.5), (0.42, 140.2)], 8, tint=h)
    A.tour(0, 0, [(0.98, 137.9), (0.98, 138.4)], 8, tint=h)
    A.tour(0, 0, [(0.7, 139.9), (1.0, 140.0), (1.42, 140.55), (1.5, 140.6), (1.5, 140.75)], 8, tint=h)
    ring = Polygon([(1.5 / C8 * math.cos((k + 0.5) * math.pi / 4), 1.5 / C8 * math.sin((k + 0.5) * math.pi / 4)) for k in range(8)])
    A.dalle(ring, 140.75, PIERRE, h, lm=False)
    if lo == 0:
        for F in A.anneau(ring):
            n, w = 2, F.L / 2
            g = rect(0, 140.75, F.L, 141.55).union(MultiPolygon([Polygon([(i * w, 141.55), ((i + 1) * w, 141.55), ((i + 0.5) * w, 142.1)]) for i in range(n)]))
            g = g.difference(MultiPolygon([Polygon([((i + 0.2) * w, 141.2), ((i + 0.5) * w, 140.9), ((i + 0.8) * w, 141.2), ((i + 0.5) * w, 141.62)]) for i in range(n)]))
            F.plaque(g, -0.1, 0, tint=h, bords=False, lm=False)
    else:
        balustrade(A, ring, 140.75, 141.95, 0.6, 0.1, tint=h)
    A.tour(0, 0, [(0.3, 140.75), (0.3, 143.6)], 6, tint=h)
    A.tour(0, 0, [(0.6, 143.55), (1.08, 143.6), (1.1, 144.45), (0.85, 144.5), (0.55, 145.3), (0.33, 146.2), (0.25, 146.95), (0.4, 147.1), (0.4, 147.35), (0.2, 147.5),
                  (0.17, 148.9), (0.14, 149.6), (0.26, 149.95), (0.2, 150.3), (0.0, 150.6)], 8 if lo == 0 else 6, tint=h)
    for a in (0, math.pi / 2):  # croix
        d, t = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        F = A.cadre(-d * 0.62, d * 0.62)
        F.plaque(Polygon([(0, 148.3), (0.5, 148.02), (0.74, 148.02), (1.24, 148.3), (0.74, 148.58), (0.5, 148.58)]), -0.09, 0.09, tint=h, lm=False)
    A.tour(0, 0, [(0.025, 150.3), (0.02, 151.4)], 3, "fer_forge", "#3a3a3a")


# --- nef ------------------------------------------------------------------------------------------------------------

CULEES = [0.5, 8.8, 17.1, 25.4, 34.1, 42.7]  # axes des arcs-boutants, dans le repère de la nef
TRAVEES = [(4.6, 7.3), (12.95, 7.3), (21.3, 7.3), (29.75, 7.5), (38.4, 7.5), (47.2, 7.5)]


def cuivre(A, nord=False):
    """Teinte et matière des toits selon l'époque : cuivre de 1873, sombre et rapiécé après la guerre."""
    if 1943 <= A.year < 1955:
        return TOIT, "#7c8279"
    if A.year < 1943:
        return TOIT, "#86a394"
    return TOIT, "#9ab4a5"


def nef(A0):
    """Haut vaisseau et bas-côtés. Repère tourné de 0,74 degré : la nef n'est pas tout à fait dans l'axe du massif."""
    A = A0.sub(15.0, -14.1, 0.74)
    lo = A.lod
    mat, ver = cuivre(A)
    x0, x1 = -6.8, 53.2
    for sg in (-1, 1):  # sud, nord
        cad = (lambda d, a=x0, b=x1: A.cadre((a, -d), (b, -d))) if sg < 0 else (lambda d, a=x0, b=x1: A.cadre((b, d), (a, d)))
        F = cad(8.35)
        at = lambda x: x - x0 if sg < 0 else x1 - x
        trous = [baie(A, F, at(c), w - 0.5, 27.7, 34.6, 39.3, prof=0.28, lancettes=4, ebrase=0.15, k=6, epais=0.16) for c, w in TRAVEES]
        trous.append(baie(A, F, at(-2.7), 2.4, 27.7, 35.5, 38.4, prof=0.28, lancettes=2, epais=0.16))
        F.face(rect(0, 26.0, F.L, 40.5).difference(unary_union(trous)), 0)
        # corniche, garde-corps, chéneau
        for p, q, zz in (((0, 40.3), (0.55, 40.75), 0), ((0.55, 40.75), (0.55, 41.0), 0), ((0.55, 41.0), (-0.9, 41.0), 0)):
            a = np.array([F(0, p[1], p[0]), F(F.L, p[1], p[0]), F(F.L, q[1], q[0]), F(0, q[1], q[0])])
            A.tris(a[[[0, 1, 2], [0, 2, 3]]], PIERRE, GRES, lm=False)
        _bande(A, F, 0, F.L, 41.0, 41.95, 0.45)
        # bas-côté
        G = cad(19.75, -5.6, 34.3)
        sb = (lambda x: x + 5.6) if sg < 0 else (lambda x, L=G.L: L - (x + 5.6))
        tr = [baie(A, G, sb(c), 5.6, 13.6, 17.8, 21.6, prof=0.5, lancettes=4, ebrase=0.1) for c, w in TRAVEES[:4]]
        tr.append(baie(A, G, sb(-2.5), 3.4, 13.6, 18.4, 21.0, prof=0.5, lancettes=2, ebrase=0.1))
        G.face(rect(0, SOL, G.L, 22.3).difference(unary_union(tr)), 0)
        a = np.array([G(0, 22.1, 0), G(G.L, 22.1, 0), G(G.L, 22.4, 0.4), G(0, 22.4, 0.4), G(G.L, 22.55, 0.4), G(0, 22.55, 0.4), G(G.L, 22.55, -1.2), G(0, 22.55, -1.2)])
        A.tris(a[[[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5], [5, 4, 6], [5, 6, 7]]], PIERRE, GRES, lm=False)
        _bande(A, G, 0, G.L, 22.55, 23.55, 0.3)
        # toit à deux versants du bas-côté : faîte à 27,6, noue contre le mur du vaisseau
        e = 50.3
        K = cad(0.0, -7.4, e)
        for (d0, z0), (d1, z1) in (((18.7, 22.6), (14.1, 27.6)), ((14.1, 27.6), (9.6, 23.4))):
            f = 18.7 if d0 > 15 else 9.6
            lo_, hi_ = ((d0, z0), (d1, z1)) if d0 > 15 else ((d1, z1), (d0, z0))
            r = (0, K.L - 3) if sg < 0 else (3, K.L)
            _pan(A, K, 0, K.L, *lo_, *hi_, mat, ver, *r)
        A.toit([(e, -18.7 * -sg, 22.6), (e, -9.6 * -sg, 23.4), (e - 3, 14.1 * sg, 27.6)], mat, ver)
        for i, x in enumerate(CULEES):
            culee(A, x + (0.3 if sg > 0 else 0), sg, i)
        if lo < 2:
            for c, _ in TRAVEES[:4]:
                lucarne(A, K, c + 7.4 if sg < 0 else K.L - c - 7.4, 16.9, 24.5, 0.75, 1.5, (18.7, 22.6), (14.1, 27.6), mat, ver)
    # grand comble
    S, N = A.cadre((x0, 0), (x1, 0)), A.cadre((x1, 0), (x0, 0))
    for F in (S, N):
        _pan(A, F, 0, F.L, 8.0, 41.3, 0.0, 49.5, mat, ver)
        if lo < 2:
            for c in (-3.4, 4.5, 12.9, 21.3, 29.7, 38.4, 47.1):
                x = c - x0 if F is S else x1 - c
                lucarne(A, F, x, 6.9, 42.5, 0.75, 1.35, (8.0, 41.3), (0, 49.5), mat, ver)
                if c > 0:
                    lucarne(A, F, x, 3.35, 46.1, 0.55, 0.9, (8.0, 41.3), (0, 49.5), mat, ver)
    A.pave(x0, -0.08, x1, 0.08, 49.4, 49.58, mat, ver)
    _pignon(A, x1, 8.0, 41.3, 49.5, mat, ver)


def _bande(A, F, s0, s1, z0, z1, d, ep=0.14):
    """Garde-corps le long d'un cadre."""
    if A.lod:
        F.plaque(rect(s0, z0, s1, z1), d - ep, d, dos=A.lod == 1, dehors=False, lm=False)
        return
    p = 0.85
    n = max(1, round((s1 - s0) / p))
    w, m, a = (s1 - s0) / n, (z0 + z1) / 2, 0.14
    t = [Polygon([(s0 + (i + 0.12) * w, m), (s0 + (i + 0.5) * w, z0 + a), (s0 + (i + 0.88) * w, m), (s0 + (i + 0.5) * w, z1 - a)]) for i in range(n)]
    F.plaque(rect(s0, z0, s1, z1).difference(MultiPolygon(t)), d - ep, d, bords=False, dehors=False, lm=False)
    q = np.array([F(s0, z1, d), F(s1, z1, d), F(s1, z1, d - ep), F(s0, z1, d - ep)])
    A.tris(q[[[0, 1, 2], [0, 2, 3]]], PIERRE, GRES, lm=False)


def _pan(A, F, s0, s1, d0, z0, d1, z1, mat, tint, s2=None, s3=None):
    """Versant : bord (d0, z0) de s0 à s1, bord haut (d1, z1) de s2 à s3. UV : u le long de l'égout, v dans la pente."""
    s2, s3 = s0 if s2 is None else s2, s1 if s3 is None else s3
    a = np.array([F(s0, z0, d0), F(s1, z0, d0), F(s3, z1, d1), F(s2, z1, d1)])
    r = math.hypot(d1 - d0, z1 - z0)
    uv = np.array([[s0, 0], [s1, 0], [s3, r], [s2, r]])
    i = np.array([[0, 1, 2], [0, 2, 3]])
    p, uv = a[i], uv[i]
    if np.cross(p[0, 1] - p[0, 0], p[0, 2] - p[0, 0])[2] < 0:  # versant tourné vers l'intérieur du cadre
        p, uv = p[:, ::-1], uv[:, ::-1]
    A.tris(p, mat, tint, uv=uv)
    if A.lod == 0 and mat in (TOIT, "zinc"):  # joints debout
        n = int((s1 - s0) / 0.72)
        up = np.cross(a[1] - a[0], a[3] - a[0])
        up = up / np.linalg.norm(up) * (1 if up[2] > 0 else -1)
        for k in range(1, n):
            t = k / n
            b, c = a[0] + (a[1] - a[0]) * t, a[3] + (a[2] - a[3]) * t
            e = (a[1] - a[0]) / (s1 - s0) * 0.03
            q = np.array([b - e, b + up * 0.05, b + e, c - e, c + up * 0.05, c + e])
            o = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
            f = q[o]
            nn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
            f[nn @ up < 0] = f[nn @ up < 0][:, ::-1]
            A.tris(f, mat, tint, lm=False)


def _pignon(A, x, d, z0, z1, mat, tint):
    """Bout de comble, vers l'est."""
    A.tris([[(x, -d, z0), (x, d, z0), (x, 0, z1)]], mat, tint)


def lucarne(A, F, s, d, z, w, h, p0, p1, mat, tint):
    """Petite lucarne de cuivre à pignon aigu, posée sur le versant p0-p1, face à la distance d de l'axe."""
    (da, za), (db, zb) = p0, p1
    k = (zb - za) / (da - db)
    dos = lambda zz: da - (zz - za) / k  # où l'altitude zz perce le versant
    a = [F(s - w / 2, z, d), F(s + w / 2, z, d), F(s + w / 2, z + h * 0.62, d), F(s, z + h, d), F(s - w / 2, z + h * 0.62, d)]
    zz = z + h * 0.62
    e, g, c = F(s + w / 2, zz, dos(zz)), F(s - w / 2, zz, dos(zz)), F(s, z + h, dos(z + h))
    b0, b1 = F(s - w / 2, z, dos(z)), F(s + w / 2, z, dos(z))
    A.tris([[a[0], a[1], a[2]], [a[0], a[2], a[4]], [a[4], a[2], a[3]], [a[1], b1, e], [a[1], e, a[2]], [b0, a[0], a[4]], [b0, a[4], g],
            [a[2], e, c], [a[2], c, a[3]], [g, a[4], a[3]], [g, a[3], c]], mat, tint, lm=False)
    F.face(rect(s - w * 0.28, z + 0.1, s + w * 0.28, z + h * 0.6), d + 0.02, VITRE, FOND, lm=False)


def culee(A, x, sg, i):
    """Contrefort du bas-côté, culée à pinacle, arc-boutant percé d'un rond, pilastre et pinacle du haut vaisseau."""
    h = 0.62
    lo = A.lod
    y = lambda d: sg * d
    r = lambda d0, d1: (x - h, min(y(d0), y(d1)), x + h, max(y(d0), y(d1)))
    haut = [36.2, 36.2, 39.6, 38.6, 35.3, 34.9][i]
    bas = SOL if i < 4 else 22.0  # les deux derniers sont pris dans les chapelles
    F = A.cadre((x, y(8.0)), (x, y(30.0)))  # plan de l'arc ; s compte depuis le haut mur
    ds = lambda d: d - 8.0
    if lo == 2:
        c = [(ds(17.4), bas), (ds(22.2), bas), (ds(22.0), 24.0), (ds(20.6), 31.4), (ds(17.4), 31.4)]
        F.plaque(Polygon(c), -h, h, dehors=False)
        F.tranche(orient(Polygon(c)).exterior.coords[1:5] if orient(Polygon(c)).exterior.coords[0] == c[0] else c[1:5], -h, h)
        for q in (-1, 1):
            F.face(Polygon([(ds(17.4), 28.4), (ds(13.2), 32.1), (ds(8.3), 32.1), (ds(8.3), 38.0), (ds(17.4), 30.3)]), q * 0.3, dos=q < 0)
        a = np.array([F(ds(17.4), 30.3, 0.3), F(ds(17.4), 30.3, -0.3), F(ds(8.3), 38.0, -0.3), F(ds(8.3), 38.0, 0.3)])
        for i in ((0, 1, 2), (0, 2, 3)):
            A.toit(a[list(i)], PIERRE, GRES)
        A.pointe(x, y(19.3), 31.4, haut, 0.6, 4)
        A.pointe(x, y(8.72), 40.5, 46.2, 0.3, 4)
        return
    g = Polygon([(ds(17.4), bas), (ds(22.2), bas), (ds(22.2), 23.4), (ds(21.0), 28.8), (ds(20.6), 31.4), (ds(17.4), 31.4)])
    F.plaque(g, -h, h, tint=GRES)
    arc = [(ds(17.4), 28.2), (ds(16.3), 29.7), (ds(15.0), 31.0), (ds(13.2), 32.0), (ds(11.4), 32.35), (ds(10.1), 32.0), (ds(9.2), 30.6), (ds(8.9), 27.5), (ds(8.3), 27.5)]
    g = Polygon([*arc, (ds(8.3), 38.2), (ds(9.1), 37.3), (ds(17.4), 30.3)])
    g = g.difference(rond(ds(10.35), 33.9, 0.62, 8))
    F.plaque(g, -0.32, 0.32, tint=GRES, bords=lo == 0)
    A.pave(*r(17.9, 20.6), 31.4, 32.2, top=True)
    pinacle(A, x, y(19.3), 31.4, haut, 1.15, fut=0.35)
    for q in (-1, 1) if lo == 0 else ():
        pinacle(A, x + q * 0.42, y(18.0), 31.4, 34.0, 0.4)
    A.pave(x - 0.35, min(y(8.3), y(9.1)), x + 0.35, max(y(8.3), y(9.1)), 38.0, 41.9)
    pinacle(A, x, y(8.72), 41.9, 46.2, 0.52)


# --- chapelles, transept, croisée, chevet -------------------------------------------------------------------------

def chapelles(A):
    """Sainte-Catherine au sud, Saint-Laurent au nord."""
    mat, ver = cuivre(A)
    lo = A.lod
    # Sainte-Catherine
    g = box(48.6, -41.0, 66.4, -33.0)
    fen = [(50.9, 1.1), (53.6, 2.2), (56.5, 1.1), (59.6, 1.2), (62.6, 2.2), (65.2, 0.9)]
    F = A.cadre((48.6, -41.0), (66.4, -41.0))
    tr = [baie(A, F, u - 48.6, w, 13.6, 19.7 if w > 2 else 20.2, 21.0, prof=0.45, lancettes=2 if w > 2 or lo == 0 else 0, bord=False) for u, w in fen]
    F.face(rect(0, SOL, F.L, 23.2).difference(unary_union(tr)), 0)
    for a, b in (((48.6, -33.0), (48.6, -41.0)), ((66.4, -41.0), (66.4, -33.0))):
        E = A.cadre(a, b)
        E.face(rect(0, SOL, E.L, 23.2), 0)
    if lo < 2:
        for u, w in fen:
            gable(A, F, u - 48.6, w + 0.9, 20.3, 24.4 if w > 2 else 23.6, 0.05, 0.2)
        for u in (49.0, 52.0, 55.3, 58.1, 61.0, 64.2):
            A.pave(u - 0.4, -42.0, u + 0.4, -41.0, SOL, 21.4)
            pinacle(A, u, -41.5, 21.4, 24.7, 0.62)
    _bande(A, F, 0, F.L, 23.1, 24.1, 0.1)
    A.dalle(g, 23.2, PIERRE, GRES, lm=False)
    _croupe(A, (49.2, -40.4, 66.0, -33.2), 23.3, 26.5, 3.0, mat, ver)
    # Saint-Laurent
    g = box(48.6, 5.0, 67.4, 17.4)
    F = A.cadre((67.4, 17.4), (48.6, 17.4))
    fen = [67.4 - u for u in (64.0, 59.8, 55.5, 51.2)]
    tr = [baie(A, F, s, 2.7, 12.5, 18.2, 19.9, prof=0.45, lancettes=3, bord=False) for s in fen]
    F.face(rect(0, SOL, F.L, 22.6).difference(unary_union(tr)), 0)
    for a, b in (((67.4, 5.0), (67.4, 17.4)), ((48.6, 17.4), (48.6, 5.0))):
        E = A.cadre(a, b)
        E.face(rect(0, SOL, E.L, 22.6), 0)
    if lo < 2:
        for s in fen:
            gable(A, F, s, 3.6, 19.0, 22.4, 0.05, 0.2)
        for s in (5.5, 9.8, 14.1, 18.2):
            p = F.a + F.t * s
            A.pave(p[0] - 0.4, 17.4, p[0] + 0.4, 18.5, SOL, 20.4)
            pinacle(A, p[0], 17.95, 20.4, 24.4, 0.62)
    _bande(A, F, 0, F.L, 22.5, 23.4, 0.1)
    A.dalle(g, 22.6, PIERRE, GRES, lm=False)
    _croupe(A, (49.0, 5.6, 67.0, 17.0), 22.8, 30.7, 4.6, mat, ver)


def _croupe(A, b, z0, z1, k, mat, tint, faite=None):
    """Toit à quatre pans sur le rectangle b ; k : retrait du faîte aux deux bouts."""
    u0, v0, u1, v1 = b
    vm = (v0 + v1) / 2
    d = (v1 - v0) / 2
    S, N = A.cadre((u0, vm), (u1, vm)), A.cadre((u1, vm), (u0, vm))
    for F in (S, N):
        _pan(A, F, 0, F.L, d, z0, 0, z1, mat, tint, k, F.L - k)
    for F, L in ((A.cadre((u1 - k, v0), (u1 - k, v1)), 1), (A.cadre((u0 + k, v1), (u0 + k, v0)), 1)):
        a = np.array([F(0, z0, k), F(F.L, z0, k), F(F.L / 2, z1, 0)])
        A.tris(a[None], mat, tint)


def tourelle_transept(A, u, v, z0, z1):
    """Clocheton d'angle octogonal sur socle carré."""
    if A.lod == 2:
        A.pointe(u, v, 43.4, z1, 0.88, 4, base=33.0)
        return
    A.pave(u - 0.93, v - 0.93, u + 0.93, v + 0.93, z0, 36.2)
    A.tour(u, v, [(1.0, 36.2), (0.88, 36.5), (0.86, 42.0), (1.05, 42.4), (1.05, 42.7), (0.8, 42.8), (0.1, z1 - 0.7), (0.2, z1 - 0.5), (0.0, z1)], 8)
    if A.lod == 0:
        for k in range(8):
            F = A.cadre(*[(u + 0.87 / C8 * math.cos((k + q) * math.pi / 4), v + 0.87 / C8 * math.sin((k + q) * math.pi / 4)) for q in (-0.5, 0.5)])
            F.face(ogive(F.L / 2, 0.3, 37.2, 40.8, 41.3, 2), 0.02, VITRE, FOND, lm=False)
            gable(A, F, F.L / 2, F.L, 42.4, 43.9, 0.02, 0.14, jour=False)


def oculus(A, F, s, z, r, prof=0.7, k=8):
    """Fenêtre ronde : rayons et cercle."""
    n = (20, 12, 8)[A.lod]
    t = rond(s, z, r, n, math.pi / n)
    if A.lod == 2:
        F.face(t, 0.03, VITRE, VITRAIL, lm=False)
        return Polygon()
    p = prof
    F.tranche(orient(t, -1).exterior.coords, -p, 0)
    F.face(t, -p, VITRE, VITRAIL, lm=False)
    if A.lod == 0 and r > 1.2:
        j = [rond(s, z, r * 0.24, 8)]
        for i in range(12):
            a = (i + 0.5) * math.pi / 6
            q = lambda x, y: (s + r * x * math.cos(a) - r * y * math.sin(a), z + r * x * math.sin(a) + r * y * math.cos(a))
            j.append(Polygon([q(0.32, -0.05), q(0.8, -0.17), q(0.92, 0), q(0.8, 0.17), q(0.32, 0.05)]))
        F.plaque(t.difference(unary_union(j)), -p + 0.03, -p + 0.2, dos=False, dehors=False, tint=GRES_CLAIR, lm=False)
        F.plaque(rond(s, z, r + 0.3, n, math.pi / n).difference(t), 0, 0.12, dos=False, bords=False, lm=False)
    return t


def transept(A):
    """Bras nord et sud, pignons, clochetons, contreforts rampants, horloge du bras sud."""
    mat, ver = cuivre(A)
    lo = A.lod
    um = 76.7
    # bras nord : murs ouest, nord, est
    O, N, E = A.cadre((67.8, 17.0), (67.8, -4.0)), A.cadre((85.8, 17.0), (67.8, 17.0)), A.cadre((85.8, -4.0), (85.8, 17.0))
    O.face(rect(0, SOL, O.L, 34.3).difference(baie(A, O, 14.5, 2.0, 24.0, 28.4, 29.6, prof=0.6, lancettes=0)), 0)
    tr = [baie(A, E, s, 2.1, 17.0, 26.6, 28.0, prof=0.7, lancettes=0, ebrase=0.2) for s in (5.5, 15.0)]
    E.face(rect(0, SOL, E.L, 34.3).difference(unary_union(tr)), 0)
    tr = [oculus(A, N, 85.8 - u, 27.0, 2.25) for u in (81.0, 72.5)] + [baie(A, N, 85.8 - u, 1.9, 17.6, 21.7, 22.8, prof=0.8, lancettes=0, ebrase=0.35) for u in (81.0, 73.2)]
    N.face(rect(0, SOL, N.L, 35.4).difference(unary_union(tr)), 0)
    pignon_transept(A, N, 85.8 - um, 35.4, 7.1, 41.5)
    if lo < 2:
        arcature(A, N, 1.8, 16.2, 31.9, 34.2, 14)
    # bras sud
    O, S, E = A.cadre((67.9, -22.2), (67.9, -42.5)), A.cadre((67.9, -42.5), (85.2, -42.5)), A.cadre((85.2, -42.5), (85.2, -22.2))
    O.face(rect(0, SOL, O.L, 34.3).difference(unary_union([baie(A, O, s, 1.9, 24.6, 30.4, 31.4, prof=0.6, lancettes=0) for s in (4.2, 7.4)])), 0)
    tr = [baie(A, E, s, 2.3, 19.0, 29.2, 30.7, prof=0.7, lancettes=0, ebrase=0.2) for s in (6.4, 14.6)] + [oculus(A, E, s, 31.6 + 0.6, 0.9, 0.4) for s in (10.5,)]
    E.face(rect(0, SOL, E.L, 34.3).difference(unary_union(tr)), 0)
    rs = [oculus(A, S, u - 67.9, 28.6, 2.55) for u in (72.9, 80.6)]
    fb = [baie(A, S, u - 67.9, 1.9, 18.6, 23.0, 24.0, prof=0.8, lancettes=0, ebrase=0.3) for u in (72.9, 80.6)]
    pt = [ogive(u - 67.9, 3.9, SOL, 13.4, 15.35, (6, 4, 2)[lo]) for u in (73.4, 79.6)]
    for t in pt:  # double portail
        F = S
        F.tranche(orient(t, -1).exterior.coords, -1.5, 0)
        F.face(t, -1.5, tint=GRES_NOIR, lm=False)
        c = t.centroid.x
        F.face(rect(c - 1.1, SOL, c + 1.1, 11.6), -1.45, "bois_peint", "#5a3527", lm=False)
    S.face(rect(0, SOL, S.L, 36.0).difference(unary_union(rs + fb + pt)), 0)
    pignon_transept(A, S, um - 67.9, 36.0, 7.9, 44.3)
    if lo < 2:
        arcature(A, S, 1.6, 15.7, 31.8, 34.2, 13)
        horloge(A, S, 76.6 - 67.9, 20.6)
        A.tris(_boite(S, 0.3, S.L - 0.3, 25.0, 25.6, 0, 0.5), PIERRE, GRES, lm=False)
        A.tris(_boite(S, 0.3, S.L - 0.3, 16.8, 17.3, 0, 0.5), PIERRE, GRES, lm=False)
    # corniches et toits
    for (u0, v0, u1, v1), dv in (((67.8, -4.0, 85.8, 17.0), 1), ((67.9, -42.5, 85.2, -22.2), -1)):
        for F in (A.cadre((u0, v1), (u0, v0)), A.cadre((u1, v0), (u1, v1))):
            q = _boite(F, 0.05, F.L - 0.05, 34.0, 34.5, -0.3, 0.45)
            A.tris(q, PIERRE, GRES, lm=False)
            _bande(A, F, 0, F.L, 34.5, 35.3, 0.35)
        L = (v1 - v0)
        a, b = (v0 - 2.0, v1 - 0.5) if dv > 0 else (v0 + 0.5, v1 + 2.0)
        for F in (A.cadre((um, a), (um, b)), A.cadre((um, b), (um, a))):
            _pan(A, F, 0, F.L, 8.6, 34.5, 0, 39.25, mat, ver)
    for u, v, z in ((68.8, 16.1, 47.4), (85.0, 16.1, 47.4), (68.6, -42.1, 48.4), (84.7, -42.1, 48.4)):
        tourelle_transept(A, u, v, 31.0, z)
    # contreforts rampants
    for u, w, v0, v1, v2, zt in ((68.6, 1.6, 17.0, 18.2, 21.6, 31.5), (85.2, 1.4, 17.0, 18.2, 21.2, 30.5)):
        rampant(A, (u, v0), (0, 1), w, v1 - v0, v2 - v0, zt)
    rampant(A, (68.3, -42.0), (-0.45, -0.893), 2.1, 1.6, 6.4, 31.8)
    rampant(A, (85.2, -42.5), (0, -1), 2.0, 1.4, 5.2, 31.5)
    # tourelles rondes dans les angles de la nef
    pointe = [(1.1, 43.3), (0.08, 47.0), (0.18, 47.2), (0.0, 47.6)] if A.year >= 1992 else [(0.7, 43.9), (0.0, 44.1)]  # flèches absentes en 1903, 1947 et 1959
    for u, v in ((67.7, -22.2), (68.0, -4.3)):
        A.tour(u, v, [(1.2, 27.0), (1.2, 42.4), (1.4, 42.8), (1.4, 43.2), *pointe] if lo < 2 else [(1.25, 34.0), (1.25, 43.2), (0.0, pointe[-1][1])], (10, 8, 5)[lo])
    for v in (-41.6, -32.5):
        rampant(A, (85.2, v), (1, 0), 1.7, 1.2, 4.2, 31.5)
    rampant(A, (67.9, -41.5), (-1, 0), 1.7, 0.8, 1.9, 31.5)


def rampant(A, p, n, w, d1, d2, z1):
    """Contrefort en talus : épaisseur d1 en tête, d2 au pied."""
    p, n = np.array(p, "f8"), np.array(n, "f8")
    F = A.cadre(p, p + n * d2)
    c = [(0, SOL), (d2, SOL), (d2, 17.5), (d1, z1 - 1.2), (0, z1)]
    F.plaque(Polygon(c), -w / 2, w / 2, dehors=False)
    F.tranche(c[1:], -w / 2, w / 2)


def arcature(A, F, s0, s1, z0, z1, n):
    """Arcs plaqués sous une corniche."""
    if A.lod:
        n = n // 2
    w = (s1 - s0) / n
    g = rect(s0, z0, s1, z1).difference(unary_union([ogive(s0 + (i + 0.5) * w, w * 0.74, z0 - 0.1, z1 - 0.3 - w * 0.55, z1 - 0.3 - w * 0.13, 3) for i in range(n)]))
    F.plaque(g, 0, 0.22, dos=False, bords=A.lod == 0, lm=False)


def horloge(A, F, s, z):
    """Cadran extérieur de l'horloge astronomique, entre les fenêtres du bras sud."""
    F.plaque(rond(s, z, 1.35, 24 if A.lod == 0 else 12), 0, 0.14, "metal_peint", "#46597a", dos=False, lm=False)
    if A.lod == 0:
        F.plaque(rond(s, z, 1.35, 24).difference(rond(s, z, 1.18, 24)), 0.14, 0.2, "metal", "#b08d3f", dos=False, lm=False)
        F.plaque(rond(s, z, 0.42, 12), 0.14, 0.18, "metal", "#b08d3f", dos=False, lm=False)
        for i in range(12):
            a = i * math.pi / 6
            c, e = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            o = np.array([s, z])
            F.face(Polygon([o + c * 0.9 - e * 0.03, o + c * 1.14 - e * 0.04, o + c * 1.14 + e * 0.04, o + c * 0.9 + e * 0.03]), 0.15, "metal", "#c9a54e", lm=False)
        for a, r in ((2.2, 1.05), (0.9, 0.7)):
            c, e, o = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]), np.array([s, z])
            F.face(Polygon([o - c * 0.2 - e * 0.05, o + c * r, o - c * 0.2 + e * 0.05]), 0.21, "metal", "#c9a54e", lm=False)


def pignon_transept(A, F, s, z0, w, zt):
    """Fronton du bras, demi-largeur w à l'altitude z0 : corniche des rampants, rond ajouré, croix."""
    g = Polygon([(s - w, z0), (s + w, z0), (s, zt)])
    r = rond(s, z0 + 1.3, 0.95, 12 if A.lod == 0 else 8)
    if A.lod == 2:
        F.plaque(g, -0.7, 0.0, bords=False)
        F.face(r, 0.03, VITRE, FOND, lm=False)
        return
    F.plaque(g.difference(r), -0.7, 0.0, bords=False)
    F.face(r, -0.35, VITRE, FOND, lm=False)
    F.tranche(orient(r, -1).exterior.coords, -0.35, 0)
    F.plaque(g.difference(Polygon([(s - w + 0.9, z0 - 0.1), (s + w - 0.9, z0 - 0.1), (s, zt - 0.62)])), 0, 0.14, dos=False, bords=False, lm=False)
    A.tour(*(F.a + F.t * s - F.n * 0.35), [(0.16, zt - 0.3), (0.12, zt + 1.4), (0.0, zt + 1.7)], 4)
    F.plaque(rect(s - 0.5, zt + 0.75, s + 0.5, zt + 1.0), -0.42, -0.28, lm=False)


def croisee(A0):
    """Tour de croisée : galerie romane basse, étage de seize baies et comble de Klotz (1878-1879), endommagés en 1944, rétablis de 1988 à 1992."""
    A = A0.sub(76.85, -13.15, 0.4)
    lo = A.lod
    ring = ring8
    ruine = 1944 <= A.year < 1992
    # tambour roman : mur, galerie d'arcades, glacis de plomb
    A.prisme(ring(8.95), 33.0, 40.2, tint=GRES, top=False)
    mat, ver = cuivre(A)
    for k in range(1, 8, 2):  # trompes : du carré à l'octogone, un pan triangulaire dans chaque angle
        a = k * math.pi / 4
        c = np.array([math.copysign(8.9, math.cos(a)), math.copysign(8.9, math.sin(a))])
        F = _face8(A, k, 8.95)
        A.toit([(*c, 34.4), F(0, 39.6), F(F.L, 39.6)], mat, ver)
    for k in range(8):
        F = _face8(A, k, 9.15)
        n = (9, 6)[min(lo, 1)]
        w = (F.L - 0.8) / n
        if lo == 2:
            F.face(rect(0, 40.2, F.L, 43.3), 0)
            F.face(rect(0.7, 40.7, F.L - 0.7, 42.3), 0.03, tint=GRES_NOIR)
            continue
        t = [ogive(0.4 + (i + 0.5) * w, w * 0.66, 40.5, 41.9, 41.9 + w * 0.33, (3, 2)[lo]) for i in range(n)]
        F.plaque(rect(0, 40.2, F.L, 43.3).difference(unary_union(t)), -0.35, 0, dos=False, bords=lo == 0, lm=False if lo else None)
        F.face(rect(0, 40.2, F.L, 43.3), -0.95, tint=GRES_NOIR)
    corniche(A, ring(9.15), [(0, 42.9), (0.65, 43.3), (0.65, 43.5)] if lo < 2 else [(0, 42.9), (0.65, 43.5)])
    A.loft(np.c_[np.array(ring(9.8).exterior.coords)[:-1], np.full(8, 43.5)], np.c_[np.array(ring(8.4).exterior.coords)[:-1], np.full(8, 44.1)], *(("zinc", "#8d9294") if not ruine else (PIERRE, GRES_NOIR)), lm=False)
    # étage de Klotz : deux baies par pan
    zt = 55.0
    for k in range(8):
        F = _face8(A, k, 8.35)
        c = F.L / 2
        trous = []
        for q in (-1.62, 1.62):
            trous.append(baie(A, F, c + q, 1.95, 45.1, 49.0, 49.975, prof=1.1, lancettes=0, ebrase=0.35, fond="#4a4a49" if A.year >= 1992 else FOND, bord=False))
            if lo == 0:
                F.plaque(ogive(c + q, 3.2, 49.0, 49.0, 50.6, 6).difference(ogive(c + q, 2.66, 48.9, 49.0, 50.33, 6)), 0, 0.16, tint=GRES_CLAIR, dos=False, lm=False)
        F.face(rect(0, 44.0, F.L, 51.8 if lo < 2 or not ruine else zt).difference(unary_union(trous)), 0)
        if lo < 2:
            for s in (0.0, c):  # colonnettes
                p = F.a + F.t * s
                A.tour(*(p + F.n * 0.05), [(0.17, 44.6), (0.13, 45.0), (0.13, 48.4), (0.26, 48.8), (0.26, 49.0)] if lo == 0 else [(0.15, 44.6), (0.14, 48.4), (0.26, 49.0)], 6 if lo == 0 else 4)
        if lo < 2:
            n = 8 if lo == 0 else 5
            w = (F.L - 1.1) / n
            t = [ogive(0.55 + (i + 0.5) * w, w * 0.62, 52.3, 53.6, 53.6 + w * 0.31, 3 - lo) for i in range(n)]
            F.plaque(rect(0, 51.8, F.L, 54.6).difference(unary_union(t)), -0.4, 0.05, dos=False, bords=lo == 0)
            F.face(rect(0.4, 52.2, F.L - 0.4, 54.2), -0.4, tint=GRES_NOIR, lm=False)
        elif not ruine:
            F.face(rect(0, 51.8, F.L, 54.6), 0)
            F.face(rect(0.6, 52.3, F.L - 0.6, 53.9), 0.02, tint=GRES_NOIR)
    corniche(A, ring(8.35), [(0, 51.5), (0.22, 51.75), (0, 51.95)]) if lo < 2 else None
    corniche(A, ring(8.35), [(0.05, 54.2), (0.42, 54.75), (0.42, 55.05), (-0.2, 55.1)] if lo < 2 else [(0, 54.2), (0.42, 55.0)])
    A.dalle(ring(8.7), zt, PIERRE, GRES, lm=False)
    if ruine:  # toit provisoire mesuré sur la vue oblique de 1959 : tronc de pyramide raide et chapeau presque plat, sombres
        for a, b, z0, z1 in ((8.6, 4.3, 55.05, 61.1), (4.3, 0.05, 61.1, 61.6)):
            A.loft(np.c_[np.array(ring(a).exterior.coords)[:-1], np.full(8, z0)], np.c_[np.array(ring(b).exterior.coords)[:-1], np.full(8, z1)], "bitume", "#5b5752")
        return
    if A.year < 1944:
        mat, ver = TOIT, "#8f9a8c"
    else:
        mat, ver = TOIT, "#8f968e"
    prof = [(8.15, 55.05), (7.35, 56.1), (0.42, 65.9)]
    for k in range(8):
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            F = _face8(A, k, 1.0, 1.0)
            t = math.tan(math.pi / 8)
            a = np.array([F(0.5 - r0 * t, z0, r0 - 1), F(0.5 + r0 * t, z0, r0 - 1), F(0.5 + r1 * t, z1, r1 - 1), F(0.5 - r1 * t, z1, r1 - 1)])
            A.tris(a[[[0, 1, 2], [0, 2, 3]]], mat, ver)
            if lo == 0 and z0 > 56:  # côtes de la couverture
                for j in range(-7, 8):
                    x = j * 0.42
                    zz = z1 if abs(x) < r1 * t else z0 + (z1 - z0) * (r0 - abs(x) / t) / (r0 - r1)
                    if zz - z0 < 0.6:
                        continue
                    rr = r0 + (r1 - r0) * (zz - z0) / (z1 - z0)
                    b, c = F(0.5 + x, z0, r0 - 1), F(0.5 + x, zz, rr - 1)
                    n = np.r_[F.n * 0.82, 0.57] * 0.06
                    e = np.r_[F.t, 0] * 0.04
                    A.tris([[b - e, b + n, c + n], [b - e, c + n, c - e], [b + n, b + e, c + e], [b + n, c + e, c + n]][:4], mat, ver, lm=False)
        # lucarne de pierre au pied, petite lucarne de métal en haut
        F = _face8(A, k, 7.95, 4.0)
        g = Polygon([(1.33, 55.05), (2.67, 55.05), (2.67, 57.2), (2.0, 58.35), (1.33, 57.2)])
        j = ogive(2.0, 0.62, 55.3, 56.6, 56.95, 2)
        if lo < 2:
            F.plaque(g.difference(j), -0.3, 0, dos=False, dehors=False)
            F.face(j, -0.25, VITRE, FOND, lm=False)
            q = [F(s, z, d) for s, z, d in ((1.33, 57.2, 0), (2.0, 58.35, 0), (2.67, 57.2, 0), (1.33, 57.2, -2.2), (2.0, 58.35, -2.6), (2.67, 57.2, -2.2), (1.33, 55.05, 0), (2.67, 55.05, 0), (1.33, 55.05, -0.6), (2.67, 55.05, -0.6))]
            A.tris([[q[0], q[4], q[1]], [q[0], q[3], q[4]], [q[2], q[1], q[4]], [q[2], q[4], q[5]]][::1], mat, ver, lm=False)
            A.tris([[q[8], q[6], q[0]], [q[8], q[0], q[3]], [q[7], q[9], q[5]], [q[7], q[5], q[2]]], PIERRE, GRES, lm=False)
            pinacle(A, *(F.a + F.t * 2 - F.n * 0.15), 58.1, 59.0, 0.26)
        else:
            F.face(g, 0)
            F.tranche(list(orient(g).exterior.coords)[1:5], -1.6, 0)
        H = _face8(A, k, 2.72, 2.0)
        z, w = 62.6, 0.42
        if lo < 2:
            q = [H(1 - w, z, 0), H(1 + w, z, 0), H(1 + w, z + 0.8, 0), H(1, z + 1.3, 0), H(1 - w, z + 0.8, 0), H(1 + w, z + 0.8, -1.0), H(1, z + 1.3, -1.3), H(1 - w, z + 0.8, -1.0), H(1 - w, z, -0.3), H(1 + w, z, -0.3)]
            A.tris([[q[0], q[1], q[2]], [q[0], q[2], q[4]], [q[4], q[2], q[3]], [q[1], q[9], q[5]], [q[1], q[5], q[2]], [q[8], q[0], q[4]], [q[8], q[4], q[7]], [q[2], q[5], q[6]], [q[2], q[6], q[3]],
                    [q[7], q[4], q[3]], [q[7], q[3], q[6]]], mat, ver, lm=False)
            H.face(rect(0.78, z + 0.12, 1.22, z + 0.75), 0.02, VITRE, FOND, lm=False)
        if lo < 2:  # boules aux angles du chéneau
            e = (k + 0.5) * math.pi / 4
            r = 8.45 / C8
            A.tour(r * math.cos(e), r * math.sin(e), [(0.34, 55.05), (0.36, 55.35), (0.0, 55.75)], 6)
    A.tour(0, 0, [(0.42, 65.9), (0.2, 66.05), (0.34, 66.4), (0.12, 66.75), (0.16, 67.3), (0.1, 67.5), (0.03, 67.7), (0.02, 69.3)] if lo < 2 else [(0.34, 65.7), (0.0, 69.3)], 6 if lo < 2 else 3, "cuivre", "#8fa597")


def chevet(A):
    """Abside à mur droit, deux tourelles rondes, pignon ; chapelles Saint-André et Saint-Jean-Baptiste, sacristie, galerie du cloître."""
    mat, ver = cuivre(A)
    lo = A.lod
    g = box(85.0, -22.1, 98.5, -4.0)
    for F in A.anneau(g):
        if F.n[0] < -0.9:
            continue
        mur = rect(0, SOL, F.L, 30.2)
        if F.n[0] > 0.9:
            mur = mur.difference(baie(A, F, F.L / 2, 3.6, 19.8, 24.6, 28.2, prof=1.9, lancettes=2 if lo < 2 else 0, ebrase=0.7))
            if lo < 2:
                for s, z in ((3.4, 25.0), (6.0, 21.5), (13.2, 17.4), (14.6, 21.0)):
                    F.face(rect(s - 0.12, z, s + 0.12, z + 2.0), 0.01, VITRE, FOND, lm=False)
        F.face(mur, 0)
    corniche(A, g, [(0, 29.7), (0.4, 30.1), (0.4, 30.3)])
    A.dalle(g.buffer(0.4, join_style="mitre"), 30.3, PIERRE, GRES, lm=False)
    balustrade(A, g.buffer(0.3, join_style="mitre"), 30.3, 31.3, 0.7, cotes=lambda F: F.n[0] > -0.5)
    # étage en retrait, pignon, comble
    h = box(84.5, -19.6, 97.7, -6.7)
    for F in A.anneau(h):
        if F.n[0] > -0.9:
            F.face(rect(0, 30.3, F.L, 34.2), 0)
    F = A.cadre((97.7, -19.6), (97.7, -6.7))
    c = F.L / 2
    p = Polygon([(c - 5.6, 34.2), (c + 5.6, 34.2), (c + 5.6, 35.6), (c, 41.7), (c - 5.6, 35.6)])
    r = rond(c, 36.3, 1.15, 12)
    F.plaque(p.difference(r), -0.8, 0, bords=False)
    F.face(r, -0.3, VITRE, FOND, lm=False)
    if lo < 2:
        F.tranche(orient(r, -1).exterior.coords, -0.3, 0)
        F.plaque(rond(c, 36.3, 1.35, 16).difference(rond(c, 36.3, 1.12, 16)), 0, 0.12, dos=False, lm=False)
        A.tris(_boite(F, 0.8, F.L - 0.8, 34.0, 34.3, 0, 0.18), PIERRE, GRES, lm=False)
        for s in (c - 4.0, c, c + 4.0):
            F.face(ogive(s, 0.28, 31.8, 32.8, 33.0, 2), 0.01, VITRE, FOND, lm=False)
        pinacle(A, 97.3, -13.15, 41.5, 43.4, 0.4)
    for G in (A.cadre((84.0, -13.15), (97.0, -13.15)), A.cadre((97.0, -13.15), (84.0, -13.15))):
        _pan(A, G, 0, G.L, 8.7, 34.2, 0, 39.2, mat, ver)
    for v in (-22.0, -4.3):  # mur gouttereau sous le toit
        F = A.cadre((84.8, v), (94.5, v)) if v < -13 else A.cadre((94.5, v), (84.8, v))
        F.face(rect(0, 30.3, F.L, 34.3), 0)
    for v in (-19.65, -6.65):
        n = (16, 8, 6)[lo]
        A.tour(95.71, v, [(1.95, 30.3), (1.95, 38.0), (2.05, 38.2), (1.72, 38.5), (1.7, 42.8), (1.95, 43.2), (1.95, 43.6)] if lo < 2 else [(1.8, 30.3), (1.8, 43.5)], n)
        A.tour(95.71, v, [(1.98, 43.6), (1.5, 45.0), (0.62, 47.6), (0.14, 49.2), (0.24, 49.5), (0.0, 50.0)] if lo < 2 else [(1.95, 43.5), (0.66, 47.4), (0.0, 50.0)], n, tint=GRES_NOIR)
        if lo < 2:
            for i in range(8):
                a = (i + 0.5) * math.pi / 4
                q = [np.array([95.75 + 1.73 * math.cos(a + e), v + 1.73 * math.sin(a + e)]) for e in (-0.11, 0.11)]
                F = A.cadre(*q)
                F.face(rect(0, 39.4, F.L, 42.2), 0.06, VITRE, FOND, lm=False)
    # chapelles basses, de part et d'autre
    tuile, t = "tuile_plate", "#8b6550"
    for (u0, v0, u1, v1), z, zr, k in (((85.8, -4.0, 98.4, 6.2), 19.7, 24.9, 3.0), ((85.2, -32.9, 97.9, -22.1), 20.3, 24.6, 4.0)):
        b = box(u0, v0, u1, v1)
        for F in A.anneau(b):
            mur = rect(0, SOL, F.L, z)
            if F.n[0] > 0.9:
                mur = mur.difference(unary_union([baie(A, F, F.L * q, 1.5, 15.2, 17.4, 18.4, prof=0.4, lancettes=0) for q in (0.3, 0.7)]))
            F.face(mur, 0)
        A.dalle(b, z, PIERRE, GRES, lm=False)
        _bande(A, A.cadre((u1, v0), (u1, v1)), 0, v1 - v0, z, z + 0.9, 0.05)
        _croupe(A, (u0, v0 + 0.3, u1 - 0.4, v1 - 0.3), z + 0.1, zr, k, tuile, t)
    # sacristie de 1744, comble brisé à pans
    s = Polygon([(85.8, 6.2), (97.6, 6.2), (97.6, 11.0), (97.0, 17.6), (94.0, 21.0), (85.8, 21.0)])
    A.prisme(s, SOL, 14.6)
    s = Polygon([(85.8, 10.9), (94.4, 10.9), (97.0, 13.6), (97.0, 17.6), (94.0, 21.0), (85.8, 21.0)])
    A.prisme(s, 14.6, 16.8, top=False)
    corniche(A, s, [(0, 16.4), (0.3, 16.8), (0.3, 17.2)]) if lo < 2 else None
    q = np.array(orient(s).exterior.coords)[:-1]
    c = np.array([90.4, 16.0])
    for a, b, z0, z1 in ((1.0, 0.62, 16.9, 19.1), (0.62, 0.0, 19.1, 19.4)):
        A.loft(np.c_[c + (q - c) * a, np.full(len(q), z0)], np.c_[c + (q - c) * b, np.full(len(q), z1)], "ardoise", "#565a60")
    # galerie est du petit cloître
    b = box(98.6, -31.2, 104.8, 5.4)
    for F in A.anneau(b):
        if F.n[0] > 0.9:  # arcade ouverte sur la cour
            w = F.L / 11
            arcs = unary_union([ogive((i + 0.5) * w, 2.6, 6.2, 11.0, 12.3, (5, 3, 1)[lo]) for i in range(11)])
            if lo == 2:
                F.face(arcs, 0.03, tint="#3f3834")
            else:
                F.face(arcs, -0.6, tint="#3f3834", lm=False)
                for g in arcs.geoms:
                    F.tranche(orient(g, -1).exterior.coords, -0.6, 0)
            F.face(rect(0, SOL - 1.5, F.L, 13.4).difference(arcs if lo < 2 else Polygon()), 0)
        elif F.n[0] > -0.9:
            F.face(rect(0, SOL - 1.5, F.L, 13.4), 0)
    for G in (A.cadre((101.7, -31.4), (101.7, 5.6)), A.cadre((101.7, 5.6), (101.7, -31.4))):
        _pan(A, G, 0, G.L, 3.4, 13.4, 0, 16.0, tuile, t)
    for v, q in ((-31.2, 1), (5.4, -1)):
        A.tris([[(98.4, v, 13.4), (104.9, v, 13.4), (101.7, v, 15.95)][::q]], PIERRE, GRES)


def annexes(A):
    """Portail Saint-Laurent, galeries néogothiques de Goetz (1772-1776) de part et d'autre de la nef."""
    lo = A.lod
    # portail et bâtiment bas au pied du bras nord
    for b, zt, jours in ((box(67.0, 17.0, 86.5, 24.4), 16.6, [(3.4, 3.2, 14.6), (9.4, 4.6, 15.2), (15.4, 3.2, 14.6)]),
                         (box(45.4, 17.4, 67.0, 23.0), 14.2, [(s, 1.7, 13.0) for s in (2.0, 5.6, 9.2, 12.8, 16.4, 20.0)])):
        for F in A.anneau(b):
            if F.n[1] > -0.9 and not (F.n[0] > 0.9 and b.bounds[2] < 70):
                mur = rect(0, SOL, F.L, zt)
                if F.n[1] > 0.9:
                    for s, w, z in jours:
                        mur = mur.difference(baie(A, F, s, w, SOL if w > 4 else 9.4, z - w * 0.7, z, prof=0.5, lancettes=0, fond=FOND, bord=w > 3))
                F.face(mur, 0)
        A.dalle(b, zt, PIERRE, GRES)
        u0, v0, u1, v1 = b.bounds
        _bande(A, A.cadre((u1, v1), (u0, v1)), 0, u1 - u0, zt, zt + 0.9, 0.0)
    # galeries : arcade, garde-corps, pinacles ; au sud, couvertes en appentis avant la restauration de 1982-2001
    for F, L, zt, dos in ((A.cadre((8.0, -43.2), (45.2, -42.6)), 37.2, 14.6, 8.6), (A.cadre((-9.0, -40.1), (8.0, -40.1)), 17.0, 14.4, 3.9), (A.cadre((41.4, 14.6), (7.8, 14.3)), 33.6, 14.4, 8.4)):
        n = round(L / 3.55)
        w = L / n
        s = [(i + 0.5) * w for i in range(n)]
        t = [ogive(q, 1.9, 9.6, 12.2, 13.3, (3, 2, 1)[lo]) for q in s]
        ouvert = A.year >= 1982 or F.n[1] > 0
        if lo == 2:
            F.face(rect(0, SOL, L, zt), 0)
            F.face(unary_union(t), 0.03, VITRE, FOND)
        else:
            F.plaque(rect(0, SOL, L, zt).difference(unary_union(t)), -0.7, 0, dos=ouvert, dehors=False)
            F.face(unary_union(t), -0.7 if not ouvert else -0.4, VITRE, FOND, lm=False) if not ouvert or dos < 5 or F.n[1] > 0 else None
        _bande(A, F, 0, L, zt, zt + 0.85, 0.05)
        if lo < 2:
            if lo == 0:
                for q in s:
                    F.plaque(remplage(A, q, 1.9, 9.6, 12.2, 13.3, 2), -0.4, -0.25, bords=False, dehors=False, dos=ouvert, lm=False)
            for i in range(n + 1):
                p = F.a + F.t * i * w + F.n * 0.15
                A.pave(p[0] - 0.3, p[1] - 0.3, p[0] + 0.3, p[1] + 0.3, SOL, zt) if lo == 0 else None
                pinacle(A, *p, zt, zt + 2.3, 0.5)
        if not ouvert or dos < 5:
            q = np.array([F(0, zt + 0.1, -0.6), F(L, zt + 0.1, -0.6), F(L, zt + (0.6 if dos < 5 else 2.0), -dos), F(0, zt + (0.6 if dos < 5 else 2.0), -dos)])
            A.tris(q[[[0, 1, 2], [0, 2, 3]]], "zinc", "#8a8c88")
    p = A.cadre((45.2, -42.6), (45.2, -34.0))
    p.plaque(rect(0, SOL, p.L, 14.6), -0.5, 0, dehors=False, bords=False)


def build(m, state, lod=0, year=2026):
    """Toute la cathédrale dans m. state : état de la fiche, seule son année compte ici."""
    A = Atelier(m, lod, year)
    massif(A)
    octogone(A)
    for u, v, q in TOURELLES:
        tourelle(A, u, v, q)
    fleche(A)
    nef(A)
    chapelles(A)
    transept(A)
    croisee(A)
    chevet(A)
    annexes(A)
