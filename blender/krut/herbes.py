"""Herbes folles : touffes, rosettes et orties, au pied des murs, des clôtures et des arbres, et en semis dans les prés et les terres.

    build(m, polygon, epoch)       premier niveau de détail seulement ; appelé par trees.build
    plantes(polygon, epoch)        -> tableau des plantes du polygone, sans géométrie

Le sol décide. Chaque face de `ground.plan(epoch)` donne sa matière et sa classe, d'où une densité par défaut (`SEMIS`, `PIED`, `CLASSE`).
Une face peut la corriger par l'attribut facultatif `herbe` : 0 aucune herbe, 1 la valeur par défaut, 2 deux fois plus.
Les murs viennent des emprises de web/scripts/plan.json, comme dans pipeline/ground_data.py ; les clôtures et les arbres de data/work/ground.

Les brins sont de vrais triangles : ils prennent la matière `feuillage`, sur une foliole pleine de l'atlas. Aucune image de plus.
Le semis est attaché au repère local, jamais au polygone demandé : deux îlots voisins posent chacun leur part des mêmes plantes.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from . import ground
from .mesh import rgb

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work" / "ground"
ENTRETIEN = {"2026": 0.6, "1978": 0.5, "1945": 1.6, "1932": 1.0, "1913": 0.8, "1895": 1.0}  # abondance supposée, selon le soin des rues et des cours
# Plantes par mètre carré en semis, le long des rues ; plantes par mètre de mur ou de clôture ; part gardée selon l'usage du sol.
SEMIS = {"herbe": 2.0, "terre_herbe": 1.2, "terre": 0.20, "gravier": 0.08, "pave_gres": 0.05}
RUE, FOND = ("chaussee", "trottoir", "ruelle", "quai", "pieton"), (10.0, 28.0, 0.18)  # le semis s'éclaircit de 10 à 28 m d'une rue, jusqu'à 18 %
PIED = {"herbe": 1.8, "terre_herbe": 1.7, "terre": 1.5, "gravier": 1.2, "pave_gres": 0.9, "potager": 0.6}
PIED_DUR = 0.35  # dalles, asphalte, béton
CLASSE = {"cour": 1.0, "ilot": 1.0, "quai": 0.8, "ruelle": 0.7, "pieton": 0.3, "trottoir": 0.25}  # absent : aucune herbe
MAX, MAILLE = 300, 10 ** 0.5  # triangles au plus dans chaque carreau de 10 m²

RAS, HAUTE, ROSETTE, TIGE = range(4)
TRIS = np.array([8, 24, 12, 19])
EN_SEMIS, AU_PIED, AU_DUR = (0.78, 0.09, 0.11, 0.02), (0.42, 0.26, 0.14, 0.18), (0.66, 0.02, 0.28, 0.04)
# Foliole de marronnier entière et droite dans l'atlas (u0, v0, u1, v1 en mètres), et sa couleur linéaire moyenne.
FOLIOLE = (0.2995, 1.4100, 0.3340, 1.5300)
VERT, SEC = np.array([0.165, 0.180, 0.070]), np.array([0.360, 0.300, 0.165])


# ---------------------------------------------------------------- où

@lru_cache(maxsize=6)
def murs(epoch):
    """Emprises des bâtiments d'une époque : (polygones, index)."""
    d = json.loads((ROOT / "web" / "scripts" / "plan.json").read_text())
    k = [str(e) for e in d["epochs"]].index(epoch)
    ring = lambda r: np.array(r, float).reshape(-1, 2)  # noqa: E731
    P = [shapely.Polygon(ring(p[0]), [ring(r) for r in p[1:]]).buffer(0) for b in d["buildings"] if int(b["e"]) >> k & 1 for p in b["p"]]
    return np.array(P), shapely.STRtree(P)


@lru_cache(maxsize=6)
def lignes(epoch):
    """Lignes au pied desquelles l'herbe pousse : murs, garde-corps, haies. [(ligne, décalages possibles)]"""
    out = [(shapely.LineString(r.coords), 1) for p in murs(epoch)[0] for q in ground.polys_of(p) for r in (shapely.geometry.polygon.orient(q).exterior, *q.interiors)]
    for nom, cle in (("mobilier.npz", "ligne"), ("arbres.npz", "haie")):
        with np.load(WORK / nom) as f:
            c, off = f[f"{cle}_{epoch}"], f[f"{cle}_off_{epoch}"]
        out += [(shapely.LineString(c[a:b]), 0) for a, b in zip(off[:-1], off[1:]) if b - a > 1]
    return np.array([l for l, _ in out]), np.array([k for _, k in out]), shapely.STRtree([l for l, _ in out])


def _graine(epoch, *k):
    return np.random.default_rng([int(epoch), *(int(round(v)) + 100000 for v in k)])


def _tirage(rng, n):
    """Ce qui ne dépend que de la plante : seuil, sorte, taille, sécheresse, azimut, graine."""
    return rng.random((n, 6))


def _faces(epoch, xy):
    """Face du sol sous chaque point, -1 hors du plan : (indices, attributs)."""
    _, tree, att = ground.plan(epoch).lod(0)
    out = np.full(len(xy), -1)
    i, j = tree.query(shapely.points(xy), predicate="intersects")
    out[i[::-1]] = j[::-1]
    return out, att


def _poids(f, att, table, defaut, epoch):
    mat, cls = att["mat"][f], att["cls"][f]
    w = np.array([table.get(str(a), defaut) * CLASSE.get(str(b), 0.0) for a, b in zip(mat, cls)]) * (f >= 0) * ENTRETIEN[epoch]
    return w * att["herbe"][f] if "herbe" in att else w


def _plages(xy):
    """Densité par plages de quelques mètres, de 0,2 à 1,8 : l'herbe ne pousse pas en semis régulier."""
    x, y = xy.T
    return 1 + 0.8 * np.sin(0.9 * x + 1.7 * np.sin(0.43 * y)) * np.sin(0.8 * y + 1.3 * np.sin(0.37 * x))


@lru_cache(maxsize=6)
def _rues(epoch):
    polys, _, att = ground.plan(epoch).lod(0)
    return shapely.STRtree(polys[np.isin(att["cls"], RUE)])


def _pres_des_rues(epoch, xy):
    """1 le long des rues, moins au fond des grands terrains : le promeneur ne les voit que de loin."""
    out = np.full(len(xy), FOND[2])
    i, d = _rues(epoch).query_nearest(shapely.points(xy), max_distance=FOND[1], return_distance=True, all_matches=False)
    out[i[0]] = np.interp(d, FOND[:2], (1.0, FOND[2]))
    return out


def plantes(polygon, epoch):
    """Plantes du polygone : tableau (n, 8) x, y, sorte, hauteur, sec, azimut, graine, face."""
    epoch = str(epoch)
    x0, y0, x1, y1 = np.array(polygon.bounds) + (-MAILLE, -MAILLE, MAILLE, MAILLE)
    P, U, W, S = [], [], [], []

    def ajoute(xy, u, w, sortes):
        P.append(xy), U.append(u), W.append(w), S.append(sortes)

    # En semis, par carreaux de quatre mètres.
    for i in range(int(np.floor(x0 / 4)), int(np.floor(x1 / 4)) + 1):
        for j in range(int(np.floor(y0 / 4)), int(np.floor(y1 / 4)) + 1):
            rng = _graine(epoch, i, j)
            u = _tirage(rng, 80)  # cinq plantes au plus par mètre carré
            ajoute((np.array([i, j]) + rng.random((80, 2))) * 4, u, None, None)
    if P:
        xy, u = np.vstack(P), np.vstack(U)
        f, att = _faces(epoch, xy)
        w = _poids(f, att, SEMIS, 0.0, epoch) * _plages(xy) * _pres_des_rues(epoch, xy) / 5
        P, U, W, S = [xy], [u], [w], [np.tile(EN_SEMIS, (len(xy), 1))]
    # Au pied des murs, des clôtures et des haies.
    L, un, tree = lignes(epoch)
    for k in np.sort(tree.query(shapely.box(x0, y0, x1, y1), predicate="intersects")):
        l = L[k]
        c = shapely.get_coordinates(l)
        rng = _graine(epoch, *(c.mean(0) * 100), len(c))
        n = int(l.length * 3.0) + 1  # trois plantes au plus par mètre
        s, u = np.sort(rng.uniform(0, l.length, n)), _tirage(rng, n)
        a, b = (shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d, 0, l.length))) for d in (-0.05, 0.05))
        t = b - a
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        d = 0.02 + 0.09 * rng.random(n) ** 1.5
        cote = np.ones(n) if un[k] else np.where(rng.random(n) < 0.5, 1, -1)
        xy = (a + b) / 2 + np.stack([t[:, 1], -t[:, 0]], 1) * (d * cote)[:, None]
        ok = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        if ok.any():
            xy, u = xy[ok], u[ok]
            f, att = _faces(epoch, xy)
            dur = np.array([str(v) not in PIED for v in att["mat"][f]])
            ajoute(xy, u, _poids(f, att, PIED, PIED_DUR, epoch) / 3.0, np.where(dur[:, None], AU_DUR, AU_PIED))
    # Autour des troncs.
    with np.load(WORK / "arbres.npz") as t:
        X, H = np.stack([t[f"x_{epoch}"], t[f"y_{epoch}"]], 1).reshape(-1, 2), t[f"h_{epoch}"]
    for c, h in zip(X, H):
        if x0 - 1 < c[0] < x1 + 1 and y0 - 1 < c[1] < y1 + 1:
            rng = _graine(epoch, *(c * 100))
            a, u = rng.uniform(0, 6.283, 9), _tirage(rng, 9)
            r = 0.02 * h + 0.03 + 0.30 * rng.random(9)
            xy = c + np.stack([np.cos(a), np.sin(a)], 1) * r[:, None]
            f, att = _faces(epoch, xy)
            nu = np.array([str(v) in PIED for v in att["mat"][f]])
            ajoute(xy, u, np.where(nu, 0.9, 0.5) * np.minimum(ENTRETIEN[epoch], 1) * (f >= 0) * (att["cls"][f] != "eau") * (att["herbe"][f] if "herbe" in att else 1), np.tile(AU_PIED, (9, 1)))
    if not P:
        return np.zeros((0, 8))
    xy, u, w, s = (np.concatenate(v) for v in (P, U, W, S))
    k = np.flatnonzero(u[:, 0] < w)
    dedans = murs(epoch)[1].query(shapely.points(xy[k]), predicate="dwithin", distance=0.012)[0]
    k = np.delete(k, np.unique(dedans))
    xy, u, s = xy[k], u[k], s[k]
    if not len(k):
        return np.zeros((0, 8))
    f, att = _faces(epoch, xy)
    sorte = (u[:, 1:2] > np.cumsum(s, 1)[:, :3]).sum(1)
    dur = np.array([str(v) not in PIED or str(c) in ("trottoir", "pieton") for v, c in zip(att["mat"][f], att["cls"][f])])
    h = np.array([[0.07, 0.17], [0.20, 0.45], [0.05, 0.10], [0.16, 0.42]])[sorte]
    h = (h[:, 0] + (h[:, 1] - h[:, 0]) * u[:, 2] ** 1.6) * np.where(dur, 0.6, 1.0)
    # Budget : dans chaque carreau de 10 m² du repère local, les plantes au plus petit tirage passent d'abord.
    maille = np.floor(xy / MAILLE).astype("i8")
    ordre = np.lexsort((u[:, 0], maille[:, 1], maille[:, 0]))
    m = maille[ordre]
    neuf = np.r_[True, (m[1:] != m[:-1]).any(1)]
    total = np.cumsum(TRIS[sorte[ordre]])
    debut = np.maximum.accumulate(np.where(neuf, total - TRIS[sorte[ordre]], 0))
    k = np.sort(ordre[total - debut <= MAX])
    out = np.c_[xy, sorte, h, u[:, 3], u[:, 4] * 6.283, u[:, 5], f][k]
    return out[shapely.intersects_xy(polygon, out[:, 0] + 1.3e-4, out[:, 1] + 1.7e-4)]


# ---------------------------------------------------------------- quoi

@lru_cache(maxsize=1)
def ton():
    """Couleur linéaire moyenne de la foliole, doublée comme sur le site."""
    from PIL import Image

    from .trees import TILE

    im = np.asarray(Image.open(ROOT / "assets" / "textures" / "feuillage_albedo.webp").convert("RGB"), "f8") / 255
    n = len(im)
    u0, v0, u1, v1 = np.array(FOLIOLE) / TILE * n
    c = im[int(n - v1):int(n - v0), int(u0):int(u1)]
    return 2 * np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean((0, 1))


def teinte(lin):
    """Teinte sRGB qui donne cette couleur linéaire une fois multipliée par la foliole."""
    c = np.clip(lin / ton(), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _tris(m, p, uv, col, n):
    """Triangles de feuillage, tournés du côté de leur normale : sinon la lumière précalculée les voit par-dessous, donc noirs."""
    dos = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), n[:, 0]) < 0
    p, uv, col, n = (np.where(dos[:, None, None], a[:, ::-1], a) for a in (p, uv, col, n))
    m.tris(p, uv, "feuillage", col, n=n)


def brins(m, p, d, pente, L, large, col, courbe=False):
    """Brins pointus : p pied, d azimut (radians), pente depuis la verticale, longueur, largeur au pied, couleur linéaire.

    Droits : un triangle. Courbes : trois, la pointe retombe."""
    n = len(p)
    D = np.stack([np.cos(d), np.sin(d), np.zeros(n)], 1)
    c = np.stack([-np.sin(d), np.cos(d), np.zeros(n)], 1) * (large / 2)[:, None]
    dir_ = lambda a: D * np.sin(a)[:, None] + np.array([0, 0, 1.0]) * np.cos(a)[:, None]  # noqa: E731
    dessus = lambda a: -D * np.cos(a)[:, None] + np.array([0, 0, 1.0]) * np.sin(a)[:, None]  # noqa: E731
    u0, v0, u1, v1 = FOLIOLE
    um = (u0 + u1) / 2
    k = np.minimum(large / (u1 - u0), 1)[:, None] * (u1 - u0) / 2  # un brin fin ne prend que le milieu de la foliole
    uv = lambda s, t: np.stack(np.broadcast_arrays(um + s * k[:, 0], v0 + (v1 - v0) * t), -1)  # noqa: E731
    pied, corps, pointe = (teinte(col * g) for g in (0.60, 1.0, 1.25))

    def pose(q, t, C, a):
        nrm = dessus(a) * 0.45 + (0, 0, 1.0)
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        _tris(m, np.stack(q, 1), np.stack(t, 1), np.stack(C, 1), np.repeat(nrm[:, None], 3, 1))

    if not courbe:
        pose([p - c, p + c, p + dir_(pente) * L[:, None]], [uv(-1, 0), uv(1, 0), uv(0, 1)], [pied, pied, pointe], pente)
        return
    h = p + dir_(pente * 0.6) * (0.55 * L)[:, None]
    e = h + dir_(np.minimum(pente * 2.4, 1.9)) * (0.45 * L)[:, None]
    pose([p - c, p + c, h + c * 0.8], [uv(-1, 0), uv(1, 0), uv(0.8, 0.55)], [pied, pied, corps], pente * 0.6)
    pose([p - c, h + c * 0.8, h - c * 0.8], [uv(-1, 0), uv(0.8, 0.55), uv(-0.8, 0.55)], [pied, corps, corps], pente * 0.6)
    pose([h - c * 0.8, h + c * 0.8, e], [uv(-0.8, 0.55), uv(0.8, 0.55), uv(0, 1)], [corps, corps, pointe], np.minimum(pente * 2.4, 1.9))


def rosettes(m, p, rng, h, col):
    """Pissenlits et plantains : six feuilles entières, couchées en étoile."""
    n = len(p)
    a = np.repeat(rng.uniform(0, 6.283, n), 6) + np.tile(np.arange(6) * 1.0472, n) + rng.normal(0, 0.22, n * 6)
    L, e = np.repeat(h * 1.5, 6) * rng.uniform(0.7, 1.15, n * 6), rng.uniform(0.15, 0.55, n * 6)
    D, S = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
    q0 = np.repeat(p, 6, 0)
    up = lambda s: np.array([0, 0, 1.0]) * s[:, None]  # noqa: E731
    mi, bout = q0 + D * (0.5 * L * np.cos(e))[:, None] + up(0.5 * L * np.sin(e)), q0 + D * (0.95 * L * np.cos(e))[:, None] + up(0.55 * L * np.sin(e))
    g = S * (0.17 * L)[:, None]
    u0, v0, u1, v1 = FOLIOLE
    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    T = lambda *k: np.tile(np.array(k), (n * 6, 1, 1))  # noqa: E731
    C = np.repeat(col, 6, 0) * rng.uniform(0.8, 1.2, (n * 6, 1))
    b, c = teinte(C * 0.6), teinte(C * 1.1)
    N = np.repeat((-D * 0.25 + (0, 0, 1.0))[:, None], 3, 1) / 1.0308
    _tris(m, np.stack([q0, mi - g, bout], 1), T((um, v0), (u0, vm), (um, v1)), np.stack([b, c, c], 1), N)
    _tris(m, np.stack([q0, mi + g, bout], 1), T((um, v0), (u1, vm), (um, v1)), np.stack([b, c, c], 1), N)


def tiges(m, p, rng, h, col):
    """Orties et pariétaires : une tige, quatre étages de deux feuilles opposées, tournés d'un quart de tour, et une pointe."""
    n = len(p)
    u0, v0, u1, v1 = FOLIOLE
    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    a0, a1, pli = rng.uniform(0, 6.283, n), rng.uniform(0, 6.283, n), rng.uniform(0.02, 0.16, n)
    axe = np.stack([np.cos(a1) * np.sin(pli), np.sin(a1) * np.sin(pli), np.cos(pli)], 1)
    c = np.stack([-np.sin(a0), np.cos(a0), 0 * a0], 1) * 0.0035
    bout = p + axe * h[:, None]
    haut = np.repeat(np.array([[[0.0, 0.0, 1.0]]]), 3, 1)
    _tris(m, np.stack([p - c, p + c, bout], 1), np.tile([[um - 0.004, v0], [um + 0.004, v0], [um, v1]], (n, 1, 1)), np.stack([teinte(col * 0.55)] * 2 + [teinte(col)], 1), np.repeat(haut, n, 0))
    for e, t in enumerate((0.22, 0.44, 0.64, 0.82)):
        for s in (0, 1):
            a = a0 + e * 1.5708 + s * 3.1416 + rng.normal(0, 0.25, n)
            L, tombe = h * (0.42 - 0.24 * t) * rng.uniform(0.85, 1.15, n), rng.uniform(-0.45, 0.25, n)
            D, S = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
            q0 = p + axe * (h * t)[:, None]
            mi = q0 + (D + (0, 0, 0.30)) * (0.5 * L)[:, None]
            q1 = q0 + D * L[:, None] + np.array([0, 0, 1.0]) * (L * tombe)[:, None]
            g = S * (0.26 * L)[:, None]
            N = np.repeat((-D * 0.3 + (0, 0, 1.0))[:, None], 3, 1) / 1.044
            C = [teinte(col * (0.62 + 0.45 * t) * k) for k in (0.8, 1.05, 1.15)]
            _tris(m, np.stack([mi - g, q0, q1], 1), np.tile([[u0, vm], [um, v0], [um, v1]], (n, 1, 1)), np.stack([C[1], C[0], C[2]], 1), N)
            _tris(m, np.stack([q0, mi + g, q1], 1), np.tile([[um, v0], [u1, vm], [um, v1]], (n, 1, 1)), np.stack([C[0], C[1], C[2]], 1), N)
    # Dernier étage : deux petites feuilles dressées.
    for s in (0, 1):
        a = a0 + 0.8 + s * 3.1416
        D, S = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([-np.sin(a), np.cos(a), 0 * a], 1) * (0.045 * h)[:, None]
        q0 = p + axe * (h * 0.90)[:, None]
        _tris(m, np.stack([q0 - S, q0 + S, q0 + D * (0.10 * h)[:, None] + (axe * (0.12 * h)[:, None])], 1), np.tile([[u0, vm], [u1, vm], [um, v1]], (n, 1, 1)), np.repeat(teinte(col * 1.15)[:, None], 3, 1), np.repeat(haut, n, 0))


def build(m, polygon, epoch, lod=0):
    if lod:
        return m
    T = plantes(polygon, epoch)
    if not len(T):
        return m
    xy, sorte, h, sec, azim, graine = T[:, :2], T[:, 2].astype(int), T[:, 3], T[:, 4], T[:, 5], T[:, 6]
    p = np.c_[xy, ground.ground_z(xy[:, 0], xy[:, 1], epoch) - 0.006]
    # Une graine par plante : sa forme ne dépend pas de l'îlot qui la pose.
    for i, (a, b, c, d) in {RAS: (8, 0, 0.0070, 0.045), HAUTE: (9, 5, 0.0085, 0.050)}.items():
        k = np.flatnonzero(sorte == i)
        if not len(k):
            continue
        r = np.stack([np.random.default_rng(int(g * 2**31)).random((a + b, 6)) for g in graine[k]]).reshape(-1, 6)
        n = a + b
        q, H = np.repeat(p[k], n, 0), np.repeat(h[k], n)
        d0 = r[:, 0] * 6.283
        q = q + np.c_[np.cos(d0), np.sin(d0), 0 * d0] * (d * np.sqrt(r[:, 1]))[:, None]
        az = d0 + (r[:, 2] - 0.5) * 1.6
        pente = 0.12 + 0.62 * r[:, 3] + 0.25 * np.cos(az - np.repeat(azim[k], n))
        pente = np.abs(pente) + 0.03
        paille = r[:, 4] < np.where(np.repeat(sec[k], n) < 0.3, 0.75, 0.12)
        col = np.where(paille[:, None], SEC, VERT) * (0.75 + 0.5 * r[:, 5:]) * (1 + (r[:, 4:5] - 0.5) * [0.25, 0.0, -0.2])
        L = H * (0.6 + 0.5 * r[:, 1]) / np.cos(np.minimum(pente, 0.9))
        ha = np.tile(np.arange(n) >= a, len(k))
        for s, courbe in ((~ha, False), (ha, True)):
            if s.any():
                brins(m, q[s], az[s], pente[s], L[s], np.full(s.sum(), c) * (0.8 + 0.5 * r[s, 5]), col[s], courbe)
    for i, f, t in ((ROSETTE, rosettes, (0.95, 1.0, 1.0)), (TIGE, tiges, (0.85, 0.95, 0.95))):
        for j in np.flatnonzero(sorte == i):
            f(m, p[j:j + 1], np.random.default_rng(int(graine[j] * 2**31)), h[j:j + 1], (VERT * t * (0.8 + 0.4 * sec[j]))[None])
    return m
