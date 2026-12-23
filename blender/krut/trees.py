"""Arbres et haies.

    build(m, polygon, epoch, lod=0)                     ajoute tous les arbres et haies au maillage
    instances(polygon, epoch, lod=0)                    -> (variantes, placements), pour l'instanciation dans le site

`variantes` : liste de Mesh, tronc à l'origine, Z vers le haut, taille réelle.
`placements` : liste de (indice de variante, matrice 4x4 colonne, repère local).
Les positions viennent de data/work/ground/arbres.npz (pipeline/ground_data.py arbres).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from . import ground
from .mesh import Mesh, rgb

WORK = Path(__file__).resolve().parents[2] / "data" / "work" / "ground"
VARIANTS = 4
TILE = 1.6  # taille réelle de l'atlas « feuillage »
ATLAS = {"tilleul": (0, 0), "platane": (0.5, 0), "marronnier": (0, 0.5), "saule": (0.5, 0.5)}

# h, w : hauteur et largeur de la variante ; base : première fourche ; d : diamètre du tronc ; n : charpentières ; sinue : ondulation ;
# port : profil du houppier ; carte : côté des rameaux feuillus ; bouquets, touffe : nombre et rayon des amas ; creux : cœur dégarni.
SPECIES = {
    "sophora": dict(h=12.5, w=11.5, base=2.9, d=0.42, n=4, sinue=0.9, port="parasol", feuille="saule", carte=0.55, bouquets=120, touffe=0.42, bosse=0.20, creux=0.42,
                    tint="#64783c", ecorce="#75685a", penche=9),
    "platane": dict(h=11.0, w=7.5, base=3.4, d=0.40, n=5, sinue=0.5, port="boule", feuille="platane", carte=0.52, bouquets=110, touffe=0.36, bosse=0.14, creux=0.35,
                    tint="#738645", ecorce="#a39c86", penche=3),
    "erable": dict(h=14.0, w=8.0, base=2.8, d=0.38, n=8, port="ovale", feuille="platane", carte=0.52, bouquets=120, touffe=0.40, bosse=0.16, creux=0.40,
                   tint="#5f7540", ecorce="#6f675d", penche=3),
    "tilleul": dict(h=12.0, w=7.0, base=2.6, d=0.33, n=9, port="ovale", feuille="tilleul", carte=0.50, bouquets=120, touffe=0.36, bosse=0.10, creux=0.42,
                    tint="#647b3c", ecorce="#6b6257", penche=2),
    "marronnier": dict(h=14.0, w=10.0, base=2.7, d=0.46, n=8, port="dome", feuille="marronnier", carte=0.58, bouquets=130, touffe=0.42, bosse=0.10, creux=0.45,
                       tint="#577038", ecorce="#6a5d50", penche=2),
    "colonne": dict(h=15.0, w=4.2, base=1.6, d=0.36, n=12, port="fuseau", feuille="tilleul", carte=0.48, bouquets=120, touffe=0.30, bosse=0.08, creux=0.30,
                    tint="#5f7440", ecorce="#746b60", penche=1),
    "petit": dict(h=5.5, w=3.6, base=1.7, d=0.12, n=6, port="boule", feuille="tilleul", carte=0.32, cartes=1250, bouquets=70, touffe=0.24, bosse=0.14, creux=0.35,
                  tint="#6c8143", ecorce="#6d5a4d", penche=3, n2=22, n3=30),
    "conifere": dict(h=10.0, w=5.5, base=0.9, d=0.30, n=14, port="cone", feuille="saule", carte=0.46, bouquets=150, touffe=0.26, bosse=0.08, creux=0.35,
                     tint="#3f5334", ecorce="#6b5345", penche=1),
}
GENUS = {"Styphnolobium": "sophora", "Sophora": "sophora", "Robinia": "sophora", "Gleditsia": "sophora", "Albizia": "sophora", "Koelreuteria": "sophora",
         "Platanus": "platane", "Acer": "erable", "Liquidambar": "erable", "Liriodendron": "erable", "Fraxinus": "erable", "Quercus": "erable", "Juglans": "erable",
         "Ailanthus": "erable", "Celtis": "tilleul", "Tilia": "tilleul", "Pyrus": "tilleul", "Ulmus": "tilleul", "Alnus": "tilleul", "Morus": "tilleul",
         "Ginkgo": "tilleul", "Betula": "tilleul", "Aesculus": "marronnier", "Populus": "colonne", "Taxus": "conifere", "Cedrus": "conifere", "Pinus": "conifere",
         "Picea": "conifere", "Chamaecyparis": "conifere", "Thuja": "conifere", "Prunus": "petit", "Malus": "petit", "Cornus": "petit", "Crataegus": "petit",
         "Cercis": "petit", "Magnolia": "petit", "Sambucus": "petit", "Sambuscus": "petit", "Amelanchier": "petit", "Sorbus": "petit", "Parrotia": "petit",
         "Diospyros": "petit", "Cedrela": "petit", "Carpinus": "tilleul", "Salix": "sophora"}


def habit(genus, name="", h=10.0):
    """Port d'un arbre d'après son genre, son cultivar et sa taille."""
    if any(k in name for k in ("Fastigiat", "Columnar", "Italica")):
        return "colonne"
    k = GENUS.get(genus, "tilleul")
    return "petit" if h < 6.5 and k != "conifere" else k


def profile(port, t):
    """Rayon relatif du houppier selon la hauteur relative t (0 en bas, 1 au sommet)."""
    t = np.clip(t, 0, 1)
    if port == "parasol":
        return np.sin(np.pi * np.clip(t * 0.80 + 0.17, 0, 1)) ** 0.62
    if port == "dome":
        return np.sin(np.pi * np.clip(t * 0.84 + 0.14, 0, 1)) ** 0.55
    if port == "boule":
        return np.sin(np.pi * np.clip(t * 0.94 + 0.04, 0, 1)) ** 0.6
    if port == "fuseau":
        return np.sin(np.pi * np.clip(t * 0.9 + 0.09, 0, 1) ** 0.8) ** 0.7
    if port == "cone":
        return np.clip(1.02 - t, 0, 1) ** 0.85
    return np.sin(np.pi * np.clip(t * 0.88 + 0.10, 0, 1) ** 0.85) ** 0.65


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def grow(rng, p, d, length, r0, r1, seg, wave, up):
    """Branche courbe : points et rayons. up : redressement vers le ciel (négatif : retombée)."""
    pts, rad, d = [p], [r0], unit(d)
    for k in range(seg):
        d = unit(d + rng.normal(0, wave, 3) * (0.6 + 0.4 * k / seg) + np.array([0, 0, up]))
        pts.append(pts[-1] + d * length / seg)
        rad.append(r0 + (r1 - r0) * ((k + 1) / seg) ** 0.8)
    return np.array(pts), np.array(rad)


def crown(s, t, phi, rho):
    """Point du houppier : hauteur relative t, azimut phi, rayon relatif rho."""
    z0 = s["base"] * 0.86
    r = s["w"] / 2 * profile(s["port"], t) * rho
    return np.stack([np.cos(phi) * r, np.sin(phi) * r, z0 + (s["h"] - z0) * t], -1)


def spread(rng, s, n, inner, lump):
    """n points bien répartis dans le houppier (tirage puis éloignement maximal), bosselé par un bruit lent."""
    k = n * 14
    t = rng.uniform(0.02, 0.985, k)
    t = t[rng.random(k) < 0.25 + 0.75 * profile(s["port"], t)]
    phi = rng.uniform(0, 2 * np.pi, len(t))
    f = rng.uniform(0, 6.28, 4)
    bump = 1 + lump * (np.sin(2 * phi + f[0] + 5 * t) * 0.5 + np.sin(3 * phi + f[1] - 7 * t) * 0.5 + 0.6 * np.sin(5 * phi + f[2] + 11 * t))
    rho = rng.uniform(inner, 1, len(t)) ** 0.6 * np.clip(bump, 0.55, 1.12)
    p = crown(s, t, phi, rho)
    i = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[i[0]], axis=1)
    while len(i) < min(n, len(p)):
        i.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(p - p[i[-1]], axis=1))
    return p[i]


def reach(rng, bones, radii, target, sag, seg, thin, end, back=0.45):
    """Branche qui va de la charpente existante à un point du houppier, en partant plus bas que lui."""
    p, r = np.concatenate(bones), np.concatenate(radii)
    d = np.linalg.norm(p - target, axis=1) + back * np.maximum(p[:, 2] - target[2] + 0.35 * np.hypot(*(p - target)[:, :2].T), 0) * 2
    i = int(np.argmin(d))
    a, L = p[i], np.linalg.norm(target - p[i])
    t = np.linspace(0, 1, seg + 1)[:, None]
    mid = (a + target) / 2 + np.array([0, 0, sag * L]) + rng.normal(0, 0.07 * L, 3)
    pts = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * target
    r0 = min(r[i] * thin, 0.012 + 0.012 * L)
    return pts, r0 + (end - r0) * t[:, 0] ** 0.8


def skeleton(name, seed):
    """Charpente : liste de (points, rayons, ordre), et centres des bouquets de feuilles."""
    s = SPECIES[name]
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    H, base = s["h"], s["base"]
    lean, az = math.radians(rng.uniform(0.2, 1) * s["penche"]), rng.uniform(0, 2 * np.pi)
    d0 = np.array([math.sin(lean) * math.cos(az), math.sin(lean) * math.sin(az), math.cos(lean)])
    r0 = s["d"] / 2
    leader = name not in ("sophora", "platane")
    top = H * 0.9 if leader else base
    trunk, tr = grow(rng, np.zeros(3), d0, top, r0, r0 * (0.10 if leader else 0.80), 10 if leader else 5, 0.03 if leader else 0.045, 0.05)
    trunk = np.vstack([trunk[:1], trunk[0] + (trunk[1] - trunk[0]) * 0.18, trunk[1:]])
    out = [(trunk, np.r_[tr[0] * 1.32, tr[0] * 1.02, tr[1:]], 0)]
    ok = trunk[:, 2] >= base * 0.93
    bones, radii = [trunk[ok]], [out[0][1][ok]]
    # Charpentières : vers le milieu du houppier, réparties en azimut.
    phi = rng.uniform(0, 6.28)
    for k in range(s["n"]):
        phi += 2.39996 + rng.normal(0, 0.2) if leader else 2 * np.pi / s["n"] + rng.normal(0, 0.18)
        t = (0.12 + 0.62 * (k + 0.5) / s["n"]) if leader else rng.uniform(0.42, 0.72)
        g = crown(s, np.array(t), np.array(phi), rng.uniform(0.66, 0.84))
        if leader:
            pts, rad = reach(rng, bones[:1], radii[:1], g, 0.05 if s["port"] != "cone" else -0.05, 6, 0.62, 0.022, 0.9)
        else:
            q = trunk[-1] - (trunk[-1] - trunk[-2]) * rng.uniform(0, 0.35)
            L, t_ = np.linalg.norm(g - q), np.linspace(0, 1, 9)[:, None]
            side = np.cross(unit(g - q), (0, 0, 1.0))
            w = np.sin(t_ * rng.uniform(5, 7.5) + rng.uniform(0, 6)) * s["sinue"] * 0.16 * L * t_ * (1.15 - t_)
            mid = q + (g - q) * 0.42 + np.array([0, 0, 0.10 * L])
            pts = (1 - t_) ** 2 * q + 2 * t_ * (1 - t_) * mid + t_ ** 2 * g + w * side + w[::-1] * (0, 0, 0.5)
            pts[0] = q
            ra = r0 * rng.uniform(0.52, 0.66)
            rad = ra + (0.03 - ra) * t_[:, 0] ** 0.75
        out.append((pts, rad, 1))
        bones.append(pts[2:])
        radii.append(rad[2:])
    for g in sorted(spread(rng, s, s.get("n2", 40), 0.35, s["bosse"]).tolist(), key=lambda q: q[2]):
        pts, rad = reach(rng, bones, radii, np.array(g), -0.04 if s["port"] in ("parasol", "cone") else 0.05, 3, 0.6, 0.009)
        out.append((pts, rad, 2))
        bones.append(pts[1:])
        radii.append(rad[1:])
    tufts = spread(rng, s, s["bouquets"], s["creux"], s["bosse"])
    for g in tufts[: s.get("n3", 60)]:
        out.append((*reach(rng, bones, radii, g, 0.0, 2, 0.7, 0.004), 3))
    return out, tufts


def tube(m, pts, rad, sides, mat, tint):
    pts, rad = np.asarray(pts), np.asarray(rad)
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    ref = np.array([1.0, 0, 0]) if abs(t[0][2]) > 0.7 else np.array([0, 0, 1.0])
    u = np.cross(ref, t[0])
    A, B = [], []
    for k in range(len(pts)):
        u = unit(u - t[k] * (u @ t[k]))
        A.append(u)
        B.append(np.cross(t[k], u))
    A, B = np.array(A), np.array(B)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(a)[None, :, None] * A[:, None] + np.sin(a)[None, :, None] * B[:, None]
    p = pts[:, None] + n * rad[:, None, None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    c = max(2 * np.pi * float(rad.max()), 0.2)
    uv = np.stack(np.broadcast_arrays((a / (2 * np.pi) * c)[None], L[:, None]), -1)

    def quads(x):
        q = np.stack([x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]], 2).reshape(-1, 4, x.shape[-1])
        return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    m.tris(quads(p), quads(uv), mat, tint, n=quads(n))


def tris_tinted(m, p, uv, mat, tints, n):
    """Comme Mesh.tris, avec une teinte par triangle."""
    m.tris(p, uv, mat, "#ffffff", n=n)
    m.T[-1] = np.asarray(tints)[: len(m.T[-1])]


def leaves(m, name, tufts, seed, count, size, dark=0.62):
    """Rameaux feuillus groupés en bouquets, dressés vers la lumière, face tournée vers l'extérieur."""
    s = SPECIES[name]
    rng = np.random.default_rng([seed, 7, sum(map(ord, name))])
    H, R, z0 = s["h"], s["w"] / 2, s["base"] * 0.86
    k = rng.permutation(np.arange(count) % len(tufts))
    g = s["touffe"] * max(1.0, (len(tufts) and size / s["carte"]) ** 0.4)
    p = tufts[k] + rng.normal(0, 1, (count, 3)) * (g, g, g * 0.62)
    c = np.array([0, 0, z0 + (H - z0) * 0.42])
    o = (p - c) / (R, R, (H - z0) / 2)
    out = o / np.maximum(np.linalg.norm(o, axis=1), 1e-6)[:, None]
    grow_dir = out * 0.8 + (p - tufts[k]) / g * 0.35 + rng.normal(0, 0.45, (count, 3))
    if s["feuille"] == "saule":  # feuilles composées retombantes : l'atlas pend vers le bas
        grow_dir = out * 0.55 + rng.normal(0, 0.45, (count, 3)) + (0, 0, 0.55 if name != "conifere" else 0.15)
    v = grow_dir / np.linalg.norm(grow_dir, axis=1)[:, None]
    f = out + (0, 0, 0.55) + rng.normal(0, 0.45, (count, 3))
    f -= v * (f * v).sum(1)[:, None]
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-6)[:, None]
    u = np.cross(v, f)
    sz = size * rng.uniform(0.78, 1.22, count)[:, None]
    # Un rameau sur sept, plus grand et rentré vers le tronc, ferme le cœur du houppier.
    core = np.arange(count) % 7 == 0
    p[core] = c + (p[core] - c) * 0.72
    o[core] *= 0.72
    sz[core] *= 1.6
    hang = s["feuille"] == "saule"
    a, b = (p - v * sz * 0.72, p + v * sz * 0.28) if hang else (p - v * sz * 0.12, p + v * sz * 0.88)
    q = np.stack([a - u * sz / 2, a + u * sz / 2, b + u * sz / 2, b - u * sz / 2], 1)
    x, y = ATLAS[s["feuille"]]
    e = 0.004
    t = np.array([[x + e, y + e], [x + 0.5 - e, y + e], [x + 0.5 - e, y + 0.5 - e], [x + e, y + 0.5 - e]]) * TILE
    t = np.tile(t, (count, 1, 1))
    flip = rng.random(count) < 0.5
    t[flip] = t[flip][:, [1, 0, 3, 2]]
    nrm = out * 0.75 + f * 0.45 + (0, 0, 0.25)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    # Plus sombre au cœur et dessous, un peu plus jaune au soleil.
    depth = np.clip(np.linalg.norm(o, axis=1), 0, 1.1) / 1.1
    lum = dark + (1 - dark) * depth ** 1.5 + 0.10 * np.clip(out[:, 2], -1, 1) + rng.normal(0, 0.07, count)
    col = np.clip(np.array(rgb(s["tint"])) * lum[:, None] * (1 + np.outer(rng.normal(0, 0.05, count), (1.0, 0.2, -0.8))), 0, 1)
    i = [0, 1, 2, 0, 2, 3]
    tris_tinted(m, q[:, i].reshape(-1, 3, 3), t[:, i].reshape(-1, 3, 2), "feuillage", np.repeat(col, 2, 0), np.repeat(nrm, 6, 0).reshape(-1, 3, 3))


@lru_cache(maxsize=256)
def variant(name, k, lod=0):
    """Un arbre modèle, tronc à l'origine."""
    s, m = SPECIES[name], Mesh()
    bones, tufts = skeleton(name, k)
    if lod == 0:
        for pts, rad, order in bones:
            tube(m, pts if order < 3 else pts[[0, -1]], rad if order < 3 else rad[[0, -1]], (9, 6, 3, 3)[order], "ecorce", s["ecorce"])
        leaves(m, name, tufts, k, (5960 - m.ntris) // 2 if name != "petit" else s["cartes"], s["carte"])
    elif lod == 1:
        for pts, rad, order in bones:
            if order < 2:
                tube(m, pts[:: (2 if order else 1)] if len(pts) > 4 else pts, rad[:: (2 if order else 1)] if len(pts) > 4 else rad, 5 if order == 0 else 3, "ecorce", s["ecorce"])
        leaves(m, name, tufts, k, max((590 - m.ntris) // 2, 120), s["carte"] * 2.7)
    else:
        pts, rad, _ = bones[0]
        tube(m, pts[[0, len(pts) - 1]], rad[[0, len(pts) - 1]], 4, "ecorce", s["ecorce"])
        leaves(m, name, tufts, k, 26, s["w"] * 0.42, dark=0.72)
    return m


# ---------------------------------------------------------------- placements

@lru_cache(maxsize=8)
def table(epoch):
    """Arbres d'une époque : dict de tableaux x, y, h, w, port, seed."""
    with np.load(WORK / "arbres.npz") as f:
        return {k: f[f"{k}_{epoch}"] for k in ("x", "y", "h", "w", "port", "haie", "haie_off", "haie_dim")}


def inside(polygon, x, y):
    # Un arbre sur la limite n'appartient qu'à un seul des deux polygones.
    return shapely.intersects_xy(polygon, np.asarray(x) + 1.3e-4, np.asarray(y) + 1.7e-4)


def placements(polygon, epoch):
    t = table(str(epoch))
    k = np.nonzero(inside(polygon, t["x"], t["y"]))[0] if len(t["x"]) else np.zeros(0, int)
    if not len(k):
        return []
    z = ground.ground_z(t["x"][k], t["y"][k], epoch)
    out = []
    for i, zi in zip(k, z):
        name, s = str(t["port"][i]), SPECIES[str(t["port"][i])]
        seed = int(round(t["x"][i] * 10)) * 7919 ^ int(round(t["y"][i] * 10)) * 104729
        rng = np.random.default_rng(abs(seed))
        sz = float(np.clip(t["h"][i] / s["h"], 0.45, 1.8))
        sx = float(np.clip(t["w"][i] / s["w"], sz * 0.6, sz * 1.5))
        a = rng.uniform(0, 2 * np.pi)
        M = np.eye(4)
        M[:3, :3] = np.array([[math.cos(a) * sx, -math.sin(a) * sx, 0], [math.sin(a) * sx, math.cos(a) * sx, 0], [0, 0, sz]])
        M[:3, 3] = t["x"][i], t["y"][i], zi - 0.03
        out.append((name, int(rng.integers(VARIANTS)), M))
    return out


def instances(polygon, epoch, lod=0):
    """Variantes utiles et placements : ([Mesh, ...], [(indice, matrice 4x4), ...])."""
    ps = placements(polygon, epoch)
    names = sorted({p[:2] for p in ps})
    return [variant(n, k, lod) for n, k in names], [(names.index(p[:2]), p[2]) for p in ps]


def stamp(m, src, M):
    """Ajoute une copie transformée d'un maillage."""
    a = src.arrays() if isinstance(src, Mesh) else src
    if a is None:
        return
    R = M[:3, :3]
    n = a["N"] @ np.linalg.inv(R)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    m.P.append(a["P"] @ R.T + M[:3, 3])
    m.N.append(n)
    m.UV.append(a["UV"])
    m.T.append(a["T"])
    m.M += a["M"].tolist()
    m.LM.append(a["LM"])
    m.B.append(np.full(len(a["P"]), m.bati, "u2"))


def hedge(m, line, width, height, z, seed, lod=0, tint="#4d6030"):
    """Haie taillée : volume sombre et feuillage serré en surface."""
    line = shapely.segmentize(line, 2.0)
    c = np.asarray(line.coords)[:, :2]
    zs = z(c)
    w, h = width / 2 - 0.06, height - 0.05
    m.sweep(np.c_[c, zs], [(w, 0), (w, h), (-w, h), (-w, 0)], "herbe", "#2c361d", lm=False)
    rng = np.random.default_rng(seed)
    L = line.length
    n = int(L * (2 * height + width) * (34, 7, 1.2)[lod])
    s = np.sort(rng.uniform(0, L, n))
    pt = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + 0.05, L))) - shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - 0.05, 0)))
    t = np.c_[q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None], np.zeros(n)]
    side = np.stack([t[:, 1], -t[:, 0], np.zeros(n)], 1)
    a = rng.uniform(0, 2 * height + width, n)
    left, top = a < height, (a >= height) & (a < height + width)
    o = np.where(left[:, None], side, np.where(top[:, None], (0, 0, 1.0), -side))
    p = np.c_[pt, z(pt)] + side * np.where(left, w, np.where(top, a - height - w, -w))[:, None]
    p[:, 2] += np.where(left, a, np.where(top, h, a - height - width))
    f = o + rng.normal(0, 0.35, (n, 3))
    f /= np.linalg.norm(f, axis=1)[:, None]
    v = np.cross(f, rng.normal(0, 1, (n, 3)))
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    u = np.cross(v, f)
    r = (0.15, 0.34, 0.8)[lod] * rng.uniform(0.8, 1.3, n)[:, None]
    quad = np.stack([p - (u + v) * r, p + (u - v) * r, p + (u + v) * r, p + (v - u) * r], 1)
    uv = np.array([[0.004, 0.004], [0.496, 0.004], [0.496, 0.496], [0.004, 0.496]]) * TILE
    i = [0, 1, 2, 0, 2, 3]
    lum = 0.62 + 0.38 * np.clip(p[:, 2] - z(pt), 0, height) / height + rng.normal(0, 0.09, n)
    col = np.clip(np.array(rgb(tint)) * lum[:, None], 0, 1)
    tris_tinted(m, quad[:, i].reshape(-1, 3, 3), np.tile(uv[i].reshape(2, 3, 2), (n, 1, 1)), "feuillage", np.repeat(col, 2, 0), np.repeat(o * 0.7 + f * 0.4, 6, 0).reshape(-1, 3, 3))


def leaves_ball(m, c, r, count, size, seed, tint):
    """Boule de feuillage libre : plantes en bac, buissons."""
    rng = np.random.default_rng(seed)
    o = rng.normal(0, 1, (count, 3))
    o /= np.linalg.norm(o, axis=1)[:, None]
    o[:, 2] = np.abs(o[:, 2]) * 1.2 - 0.25
    p = np.asarray(c) + o * r * rng.uniform(0.45, 1, count)[:, None]
    f = o + rng.normal(0, 0.5, (count, 3))
    f /= np.linalg.norm(f, axis=1)[:, None]
    v = np.cross(f, rng.normal(0, 1, (count, 3)))
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    u = np.cross(v, f)
    s = size * rng.uniform(0.7, 1.2, count)[:, None]
    q = np.stack([p - (u + v) * s / 2, p + (u - v) * s / 2, p + (u + v) * s / 2, p + (v - u) * s / 2], 1)
    uv = np.array([[0.004, 0.004], [0.496, 0.004], [0.496, 0.496], [0.004, 0.496]]) * TILE
    i = [0, 1, 2, 0, 2, 3]
    col = np.clip(np.array(rgb(tint)) * (0.8 + 0.25 * o[:, 2:] + rng.normal(0, 0.08, (count, 1))), 0, 1)
    tris_tinted(m, q[:, i].reshape(-1, 3, 3), np.tile(uv[i].reshape(2, 3, 2), (count, 1, 1)), "feuillage", np.repeat(col, 2, 0), np.repeat(o * 0.7 + f * 0.4 + (0, 0, 0.2), 6, 0).reshape(-1, 3, 3))


def build(m, polygon, epoch, lod=0):
    vs, ps = instances(polygon, epoch, lod)
    arr = [v.arrays() for v in vs]
    for k, M in ps:
        stamp(m, arr[k], M)
    t = table(str(epoch))
    off = t["haie_off"]
    for k in range(len(off) - 1):
        g = shapely.intersection(shapely.linestrings(t["haie"][off[k]:off[k + 1]]), polygon)
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "LineString" and q.length > 0.3:
                hedge(m, q, *t["haie_dim"][k], lambda c: ground.ground_z(c[:, 0], c[:, 1], epoch) - 0.02, 1000 + k, lod)
    return m
