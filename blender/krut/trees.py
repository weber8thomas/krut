"""Arbres et haies.

    build(m, polygon, epoch, lod=0)                     ajoute tous les arbres, les haies et les herbes folles (herbes.py) au maillage
    instances(polygon, epoch, lod=0)                    -> (variantes, placements), pour l'instanciation dans le site

`variantes` : liste de Mesh, tronc à l'origine, Z vers le haut, taille réelle.
`placements` : liste de (indice de variante, matrice 4x4, translation en dernière colonne, repère local).
Les positions viennent de data/work/ground/arbres.npz (pipeline/ground_data.py arbres).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from . import ground, herbes
from .mesh import Mesh, rgb

WORK = Path(__file__).resolve().parents[2] / "data" / "work" / "ground"
VARIANTS = 3
DESSOUS = 0.22  # éclaircissement de la teinte des feuilles sous le houppier
TILE = 1.6  # taille réelle de l'atlas « feuillage » : quatre rameaux de 0,8 m
# Coin de chaque quart de l'atlas, et découpes de petits rameaux (x0, y0, x1, y1 en fraction du quart, tige en bas).
ATLAS = {"tilleul": (0, 0), "platane": (0.5, 0), "marronnier": (0, 0.5), "saule": (0.5, 0.5)}
CROPS = {
    "tilleul": ((.078, .035, .496, .316), (.469, .629, .805, .883), (.156, .309, .438, .727), (.43, .113, .93, .668), (.273, .531, .609, .785), (.059, .117, .312, .59)),
    "platane": ((.586, .047, .922, .355), (.059, .004, .559, .531), (.273, .504, .527, .785), (.547, .727, .801, .98), (.449, .352, .895, .824), (.117, .352, .371, .824)),
    "marronnier": ((.039, .023, .375, .551), (.293, .707, .547, .961), (.742, .023, .996, .277), (.039, .508, .293, .844), (.566, .328, .957, .883), (.469, .074, .75, .355)),
    "saule": ((.078, .445, .387, 1), (.059, .055, .367, .609), (.723, .477, .977, .922), (.352, .074, .742, .629), (.742, .223, .996, .668), (.41, .664, .883, 1)),
}
# Modèles par classe de taille : un arbre posé n'est jamais étiré de plus d'une quinzaine de pour cent, tronc et feuilles gardent leur vraie taille.
HEIGHTS = (3.2, 4.2, 5.6, 7.4, 9.8, 13.0, 17.0, 22.0, 28.0)
RATIOS = (0.32, 0.46, 0.64, 0.88, 1.15)

# h, w : taille type ; base : hauteur dégagée sous le houppier (part de h) ; d : diamètre du tronc (part de h) ; n : charpentières (0 : flèche continue) ;
# port : profil ; sinue : ondulation des branches ; f : taille des feuilles par rapport à l'atlas ; gmax : échelle la plus grande de l'atlas, pour des feuilles
# à leur vraie taille (tilleul 6 à 10 cm, érable 10 à 15, platane 12 à 18) ; amas : nombre à 13 m ; plein : densité ; penche : inclinaison (degrés).
SPECIES = {
    "sophora": dict(h=13.0, w=11.5, base=0.21, d=0.032, n=4, sinue=0.13, port="parasol", feuille="tilleul", f=0.62, gmax=0.75, amas=24, plein=0.80, tint="#6b8040", ecorce="#75685a", penche=7),
    "platane": dict(h=13.0, w=8.5, base=0.27, d=0.036, n=5, sinue=0.07, port="boule", feuille="platane", f=0.95, gmax=0.95, amas=22, plein=1.0, tint="#738645", ecorce="#a39c86", penche=3),
    "erable": dict(h=13.0, w=8.3, base=0.20, d=0.029, n=4, sinue=0.06, port="ovale", feuille="platane", f=0.72, gmax=0.74, amas=23, plein=1.0, tint="#64793f", ecorce="#6f675d", penche=3),
    "tilleul": dict(h=13.0, w=8.3, base=0.20, d=0.029, n=0, sinue=0.05, port="ovale", feuille="tilleul", f=0.85, gmax=0.84, amas=24, plein=1.05, tint="#667c3d", ecorce="#6b6257", penche=2),
    "marronnier": dict(h=13.0, w=10.0, base=0.20, d=0.035, n=0, sinue=0.05, port="dome", feuille="marronnier", f=1.0, gmax=0.95, amas=22, plein=1.1, tint="#577038", ecorce="#6a5d50", penche=2),
    "colonne": dict(h=17.0, w=5.4, base=0.10, d=0.022, n=0, sinue=0.03, port="fuseau", feuille="tilleul", f=0.7, gmax=0.68, amas=26, plein=1.05, tint="#5f7440", ecorce="#746b60", penche=1),
    "petit": dict(h=5.6, w=3.6, base=0.30, d=0.023, n=3, sinue=0.09, port="boule", feuille="tilleul", f=0.62, gmax=0.66, amas=17, plein=0.85, tint="#6c8143", ecorce="#6d5a4d", penche=4),
    "conifere": dict(h=9.8, w=4.5, base=0.07, d=0.026, n=0, sinue=0.03, port="cone", feuille="saule", f=0.8, gmax=0.80, amas=34, plein=1.25, tint="#3f5334", ecorce="#6b5345", penche=1),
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


def dims(name, h=None, w=None):
    """Mesures d'un modèle : hauteur, largeur, hauteur dégagée, bas du houppier, rayon du tronc."""
    s = SPECIES[name]
    h, w = h or s["h"], w or s["w"]
    base = min(max(s["base"] * h, min(2.1, 0.36 * h)), 0.42 * h) if name != "conifere" else s["base"] * h
    return s, h, w, base, base * 0.9, s["d"] * h / 2 * min(max((w / h) / (s["w"] / s["h"]), 0.75), 1.25) ** 0.5


def amas(rng, name, h, w):
    """Centres et rayons des amas de feuillage : bien répartis dans un houppier bosselé, quelques-uns manquent."""
    s, h, w, _, z0, _ = dims(name, h, w)
    n = int(round(s["amas"] * min(max((w * w * h / (s["w"] ** 2 * s["h"])) ** 0.22, 0.6), 1.25)))
    k = 900
    t = rng.uniform(0.06, 0.95, k)
    t = t[rng.random(k) < 0.2 + 0.8 * profile(s["port"], t)]
    phi = rng.uniform(0, 2 * np.pi, len(t))
    f = rng.uniform(0, 6.28, 3)
    bosse = 1 + 0.16 * np.sin(2 * phi + f[0] + 4 * t) + 0.13 * np.sin(3 * phi + f[1] - 6 * t) + 0.08 * np.sin(5 * phi + f[2] + 9 * t)
    r = np.sqrt(rng.uniform(0.12, 1, len(t))) * 0.80 * bosse * w / 2 * profile(s["port"], t)
    p = np.stack([np.cos(phi) * r, np.sin(phi) * r, z0 + (h - z0) * t], 1)
    e = np.array([1, 1, 1.25])  # amas un peu plus larges que hauts
    i = [int(np.argmax(p[:, 2]))]
    q = np.linalg.norm((p - p[i[0]]) * e, axis=1)
    while len(i) < n:
        i.append(int(np.argmax(q)))
        q = np.minimum(q, np.linalg.norm((p - p[i[-1]]) * e, axis=1))
    p = p[i]
    vol = np.pi / 6 * w * w * (h - z0) * {"cone": 0.55, "fuseau": 0.8}.get(s["port"], 0.9)
    R = (1.05 * vol / n * 0.2387) ** (1 / 3) * rng.uniform(0.8, 1.2, n)
    # L'amas reste dans la silhouette, et un sur quatorze manque : on voit le ciel et les branches.
    p[:, 2] = np.minimum(p[:, 2], h - R * 0.72)
    keep = np.ones(n, bool)
    keep[rng.choice(np.arange(1, n), max(n // 14, 1), replace=False)] = False
    return p[keep], R[keep]


def skeleton(name, seed, h=None, w=None):
    """Charpente : branches [(points, rayons, ordre)], centres et rayons des amas de feuillage."""
    s, h, w, base, z0, r0 = dims(name, h, w)
    rng = np.random.default_rng([seed, sum(map(ord, name)), int(h * 10), int(w * 10)])
    C, R = amas(rng, name, h, w)
    P, up, br = [np.zeros(3)], [-1], []  # sommets, parent, branches

    def add(pts, i, order):
        ids = [i]
        for p in pts:
            P.append(np.asarray(p, float))
            up.append(ids[-1])
            ids.append(len(P) - 1)
        br.append((ids, order))
        return ids

    def limb(i, target, seg, order, rise):
        """Branche courbe du sommet i à la cible : part dans l'élan de son parent, puis s'en écarte."""
        a = P[i]
        L = np.linalg.norm(target - a)
        d = unit(a - P[up[i]]) if up[i] >= 0 else np.array([0, 0, 1.0])
        mid = a + (target - a) * 0.45 + d * L * 0.16 + np.array([0, 0, rise * L])
        t = np.linspace(0, 1, seg + 1)[1:, None]
        side = unit(np.cross(target - a, rng.normal(0, 1, 3)))
        wave = side * np.sin(t * rng.uniform(4, 8) + rng.uniform(0, 6)) * s["sinue"] * L * t * (1 - t) * 2.2
        return add((1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * target + wave, i, order)

    lean, az = math.radians(rng.uniform(0.2, 1) * s["penche"]), rng.uniform(0, 2 * np.pi)
    d0 = np.array([math.sin(lean) * math.cos(az), math.sin(lean) * math.sin(az), 1.0])
    top = base if s["n"] else z0 + (h - z0) * 0.84
    zs = np.r_[np.linspace(0, base, 5)[1:], np.linspace(base, top, 9)[1:]] if not s["n"] else np.linspace(0, base, 6)[1:]
    # Le fût ondule en courbes longues, sans coude : deux ondes lentes, nulles au pied.
    A, F, O = rng.normal(0, 0.010 * h, (2, 2)), rng.uniform(1.6, 2.8, (2, 1)) * [[1.0], [2.0]], rng.uniform(0, 2 * np.pi, (2, 2))
    bend = sum(A[i] / (i + 1) * (np.sin(F[i] * zs[:, None] / h * 2 + O[i]) - np.sin(O[i])) for i in range(2))
    trunk = add([np.array([d0[0] * z * min(1, 1.6 * base / max(z, 1e-6)) + b[0], d0[1] * z * min(1, 1.6 * base / max(z, 1e-6)) + b[1], z]) for z, b in zip(zs, bend)], 0, 0)
    free = {i for i in trunk if P[i][2] >= base * 0.92}
    if s["n"]:  # charpentières qui partent de la fourche
        phi = rng.uniform(0, 6.28)
        for k in range(s["n"]):
            phi += 2 * np.pi / s["n"] + rng.normal(0, 0.22)
            t = rng.uniform(0.36, 0.62)
            r = w / 2 * profile(s["port"], t) * rng.uniform(0.34, 0.52)
            g = np.array([math.cos(phi) * r, math.sin(phi) * r, z0 + (h - z0) * t]) + P[trunk[-1]] * (1, 1, 0)
            ids = limb(trunk[-1] if k % 2 else trunk[-2], g, 5, 1, 0.05)
            free |= set(ids[2:])
    c0 = np.array([0, 0, base])
    ends = {}
    for k in np.argsort(np.linalg.norm((C - c0) * (1, 1, 0.6), axis=1)):
        ids = np.array(sorted(free))
        q = np.array([P[i] for i in ids])
        v = C[k] - q
        flat = np.hypot(v[:, 0], v[:, 1])
        want = 0.12 if s["port"] == "cone" else 0.55  # une branche monte vers son amas
        cost = np.linalg.norm(v, axis=1) + 1.5 * np.maximum(want * flat - v[:, 2], 0)
        new = limb(int(ids[np.argmin(cost)]), C[k] - np.array([0, 0, 0.25 * R[k]]), 3 if flat.min() < 0.3 * w else 4, 2, -0.02 if s["port"] in ("cone", "parasol") else 0.03)
        free |= set(new[2:])
        ends[int(k)] = new[-1]
    # Section conservée à chaque fourche : r^2,3 du parent = somme des enfants.
    a = np.zeros(len(P))
    for i in range(len(P) - 1, 0, -1):
        a[i] = a[i] or 1.0
        a[up[i]] += a[i]
    rad = np.maximum(r0 * (a / a[0]) ** (1 / 2.3), 0.007)
    out, porteurs = [], set(up)
    for ids, order in br:
        x, y = np.array([P[i] for i in ids]), rad[ids].copy()
        if order:
            y[0] = min(y[0], y[1] * 1.12)
            if ids[-1] not in porteurs:  # bout de branche effilé, d'où partent les brindilles
                y[-2:] *= (0.8, 0.3)
        else:  # courbe douce, et pied qui s'évase sur les quarante derniers centimètres
            x, y = souple(x, y, 2)
            pied = np.array([0, 0.06, 0.16, 0.34])
            z = x[:, 2] - x[0, 2]
            q = np.stack([np.interp(pied, z, x[:, i]) for i in range(3)], 1)
            k = z > 0.5
            x, y = np.vstack([q, x[k]]), np.r_[np.interp(pied, z, y), y[k]]
            y = y * (1 + 0.55 * np.exp(-(x[:, 2] - x[0, 2]) / 0.13))
        out.append((x, y, order))
    twig = []
    for k, i in ends.items():
        for _ in range(4):
            d = unit(rng.normal(0, 1, 3) + unit(C[k] - (0, 0, z0 + 0.35 * (h - z0))) * 0.7 + (0, 0, 0.35))
            twig.append((np.array([P[i], C[k] + d * R[k] * (0.8, 0.8, 0.6)]), np.array([min(rad[i], 0.018), 0.004]), 3))
    return out + twig, C, R


def souple(x, y, n):
    """Ligne et rayons repris en courbe (Catmull-Rom), n fois plus de points."""
    p = np.vstack([2 * x[0] - x[1], x, 2 * x[-1] - x[-2]])
    t = np.arange(n)[:, None] / n
    q = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    u = np.arange(len(x))
    return np.vstack([*q, x[-1:]]), np.interp(np.arange((len(x) - 1) * n + 1) / n, u, y)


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


def cards(rng, feuille, n, side, f, gmax=9.0):
    """Rameaux tirés de l'atlas : UV (n, 4, 2) en mètres et tailles réelles (largeur, hauteur) pour un côté moyen voulu.

    Petites cartes : découpes, feuilles à leur vraie taille ; grandes cartes : le rameau entier."""
    x, y = ATLAS[feuille]
    if side <= 0.46 * f:
        c = np.array(CROPS[feuille])[rng.integers(0, 6, n)]
        g = np.clip(side / (0.32 * f), 0.75, 1.35) * f
    else:
        c = np.tile((0.004, 0.004, 0.996, 0.996), (n, 1))
        g = side / 0.8
    g = min(g, gmax)
    size = (c[:, 2:] - c[:, :2]) * 0.8 * g * rng.uniform(0.85, 1.15, n)[:, None]
    c = (c * 0.5 + (x, y, x, y)) * TILE
    uv = np.stack([c[:, [0, 1]], c[:, [2, 1]], c[:, [2, 3]], c[:, [0, 3]]], 1)
    flip = rng.random(n) < 0.5
    uv[flip] = uv[flip][:, [1, 0, 3, 2]]
    return uv, size


def put_cards(m, p, v, f, uv, size, nrm, col, hang=False):
    """Cartes de feuillage : p attache de la tige, v sens de la pousse, f face visible."""
    f = f - v * (f * v).sum(1)[:, None]
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-6)[:, None]
    f *= np.where((f * nrm).sum(1) < 0, -1.0, 1.0)[:, None]  # face et normale du même côté, sinon la lumière calculée est noire
    u = np.cross(v, f) * size[:, :1] / 2
    a, b = (p - v * size[:, 1:] * 0.8, p + v * size[:, 1:] * 0.2) if hang else (p - v * size[:, 1:] * 0.15, p + v * size[:, 1:] * 0.85)
    q = np.stack([a - u, a + u, b + u, b - u], 1)
    i = [0, 1, 2, 0, 2, 3]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-6)[:, None]
    tris_tinted(m, q[:, i].reshape(-1, 3, 3), uv[:, i].reshape(-1, 3, 2), "feuillage", np.repeat(np.clip(col, 0, 1), 2, 0), np.repeat(nrm, 6, 0).reshape(-1, 3, 3))


def leaves(m, name, C, R, seed, count, h=None, w=None, lod=0):
    """Feuillage en amas : cartes sur l'enveloppe de chaque amas, quelques-unes sombres au cœur."""
    s, h, w, _, z0, _ = dims(name, h, w)
    rng = np.random.default_rng([seed, 7 + lod, sum(map(ord, name)), int(h * 10), int(w * 10)])
    k = np.sort(rng.choice(len(C), count, p=R ** 2 / (R ** 2).sum()))
    c0 = np.array([0, 0, z0 + (h - z0) * 0.38])
    out = (C[k] - c0) / (w / 2, w / 2, (h - z0) / 2)
    out /= np.maximum(np.linalg.norm(out, axis=1), 0.3)[:, None]
    d = rng.normal(0, 1, (count, 3)) + out * 0.85 + (0, 0, 0.45)
    d /= np.linalg.norm(d, axis=1)[:, None]
    core = rng.random(count) < 0.10
    rho = np.where(core, rng.uniform(0.1, 0.45, count), rng.uniform(0.62, 1.0, count) ** 0.7)[:, None]
    p = C[k] + d * rho * R[k][:, None] * (1, 1, 0.76)
    # Rameaux couchés sur l'amas plutôt que dressés : la surface se ferme, les pointes ne dépassent qu'au bord.
    v = d * 0.35 + rng.normal(0, 0.75, (count, 3)) + (0, 0, 0.12)
    if s["feuille"] == "saule":
        v = d * 0.45 + rng.normal(0, 0.35, (count, 3)) + (0, 0, 0.35)
    v /= np.linalg.norm(v, axis=1)[:, None]
    face = d + (0, 0, 0.5) + rng.normal(0, 0.4, (count, 3))
    shell = float((2 * np.pi * (R * 0.86) ** 2 * 1.35).sum())
    uv, size = cards(rng, s["feuille"], count, math.sqrt(s["plein"] * (3.4, 3.0, 2.2)[lod] * shell / count), s["f"], s["gmax"] * max(h / 17, 1) if lod == 0 else 9.0)
    # Couleur propre des feuilles, un peu de jaune au hasard : l'ombre du houppier vient de la lumière calculée, pas de la teinte.
    lum = 0.88 + 0.08 * np.clip(0.5 + 0.5 * out[:, 2], 0, 1) + rng.normal(0, 0.075, count)
    # Sauf dessous : les cartes y sont plus serrées que de vraies feuilles, et le bas du houppier virait au noir.
    lum *= 1 + DESSOUS * np.clip(0.3 - out[:, 2], 0, 1)
    amas = 1 + rng.normal(0, 0.05, len(C))[k]
    col = np.array(rgb(s["tint"])) * (lum * amas)[:, None] * (1 + np.outer(rng.normal(0, 0.05, count), (1.0, 0.2, -0.8)))
    put_cards(m, p, v, face, uv, size, d * 0.65 + out * 0.35 + (0, 0, 0.2), col, hang=s["feuille"] == "saule")


@lru_cache(maxsize=512)
def variant(name, k, lod=0, h=None, w=None):
    """Un arbre modèle, tronc à l'origine : moins de 6 000 triangles de près, 600 à distance moyenne, 60 au loin."""
    s, m = SPECIES[name], Mesh()
    bones, C, R = skeleton(name, k, h, w)
    if lod == 0:
        for pts, rad, order in bones:
            if order == 1:
                pts, rad = souple(pts, rad, 2)
            tube(m, pts, rad, (12, 7, 4, 3)[order], "ecorce", s["ecorce"])
        leaves(m, name, C, R, k, (5960 - m.ntris) // 2, h, w)
    elif lod == 1:
        for pts, rad, order in bones:
            if order < 2:
                j = np.unique(np.r_[np.arange(0, len(pts), 1 if len(pts) < 5 else 2), len(pts) - 1])
                tube(m, pts[j], rad[j], 5 if order == 0 else 3, "ecorce", s["ecorce"])
            elif order == 2 and m.ntris < 190:
                tube(m, pts[[0, -1]], rad[[0, -1]], 3, "ecorce", s["ecorce"])
        leaves(m, name, C, R, k, (596 - m.ntris) // 2, h, w, 1)
    else:
        pts, rad, _ = bones[0]
        tube(m, pts[[0, -1]], rad[[3, -1]], 4, "ecorce", s["ecorce"])
        leaves(m, name, C, R, k, 26, h, w, 2)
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


def model_size(h, w):
    """Classe de taille la plus proche : (hauteur, largeur) du modèle."""
    H = min(HEIGHTS, key=lambda v: abs(math.log(v / h)))
    return H, round(H * min(RATIOS, key=lambda v: abs(math.log(v * h / w))), 2)


def placements(polygon, epoch):
    """[((espèce, graine, hauteur, largeur du modèle), matrice 4x4)] des arbres du polygone."""
    t = table(str(epoch))
    k = np.nonzero(inside(polygon, t["x"], t["y"]))[0] if len(t["x"]) else np.zeros(0, int)
    if not len(k):
        return []
    z = ground.ground_z(t["x"][k], t["y"][k], epoch)
    out = []
    for i, zi in zip(k, z):
        seed = int(round(t["x"][i] * 10)) * 7919 ^ int(round(t["y"][i] * 10)) * 104729
        rng = np.random.default_rng(abs(seed))
        h, w = float(t["h"][i]), float(t["w"][i])
        H, W = model_size(h, w)
        sz, sx = min(max(h / H, 0.8), 1.25), min(max(w / W, 0.8), 1.25)
        a = rng.uniform(0, 2 * np.pi)
        M = np.eye(4)
        M[:3, :3] = np.array([[math.cos(a) * sx, -math.sin(a) * sx, 0], [math.sin(a) * sx, math.cos(a) * sx, 0], [0, 0, sz]])
        M[:3, 3] = t["x"][i], t["y"][i], zi - 0.03
        out.append(((str(t["port"][i]), int(rng.integers(VARIANTS)), H, W), M))
    return out


def instances(polygon, epoch, lod=0):
    """Variantes utiles et placements : ([Mesh, ...], [(indice, matrice 4x4), ...])."""
    ps = placements(polygon, epoch)
    names = sorted({p[0] for p in ps})
    return [variant(n, k, lod, h, w) for n, k, h, w in names], [(names.index(p[0]), p[1]) for p in ps]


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
    uv, size = cards(rng, "tilleul", n, (0.30, 0.68, 1.6)[lod], 0.75)
    lum = 0.62 + 0.38 * np.clip(p[:, 2] - z(pt), 0, height) / height + rng.normal(0, 0.09, n)
    col = np.clip(np.array(rgb(tint)) * lum[:, None], 0, 1)
    put_cards(m, p - v * size[:, 1:] * 0.35, v, f, uv, size, o * 0.7 + f * 0.4, col)


BUISSON = 3.2  # en dessous, en mètres, une « haie » relevée au laser est presque toujours un buisson isolé
VERTS = ("#4d6030", "#59693a", "#48592f", "#66713f", "#55684a")


def bush(m, line, width, height, z, seed, lod=0):
    """Buisson isolé : deux à cinq touffes rondes qui se recouvrent, cœur sombre, feuillage libre."""
    rng = np.random.default_rng(seed)
    L, height = line.length, min(height, 2.6)
    n = int(np.clip(round((L + width) / 0.9), 2, 5))
    s = (np.arange(n) + rng.uniform(0.25, 0.75, n)) / n * L
    c = shapely.get_coordinates(shapely.line_interpolate_point(line, s)) + rng.normal(0, 0.12 * width, (n, 2))
    h = height * rng.uniform(0.68, 1.0, n)
    h[rng.integers(n)] = height
    tint = np.array(rgb(VERTS[rng.integers(len(VERTS))]))
    for k, (x, y), hk, g in zip(range(n), c, h, z(c)):
        w = max(min(width, L + width, 1.7) * rng.uniform(0.44, 0.58), 0.3)
        r, o = np.array([w, w, hk * 0.60]), np.array([x, y, g + hk * 0.40])
        i, j = np.meshgrid(np.linspace(0, 2 * np.pi, (9, 7, 6)[lod]), np.linspace(-1, 1, (6, 5, 4)[lod]))
        q = np.stack([np.cos(i) * np.sqrt(1 - j * j), np.sin(i) * np.sqrt(1 - j * j), j], -1) * r * (0.62, 0.62, 0.68) + o
        A, B, C, D = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
        T = np.concatenate([np.stack([A, B, C], 2).reshape(-1, 3, 3), np.stack([A, C, D], 2).reshape(-1, 3, 3)])
        T = T[np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-6]
        m.tris(T, np.zeros((len(T), 3, 2)), "herbe", "#2c361d", lm=False)
        aire = 4 * np.pi * ((2 * (w * r[2]) ** 1.6 + (w * w) ** 1.6) / 3) ** (1 / 1.6)
        nf = max(int(aire * (36, 7, 1.4)[lod]), 4)
        e = rng.normal(0, 1, (nf, 3))
        e /= np.linalg.norm(e, axis=1)[:, None]
        e[:, 2] = np.maximum(e[:, 2], -0.55 + 0.1 * rng.random(nf))  # rien sous terre
        bosse = 1 + 0.10 * np.sin(3 * np.arctan2(e[:, 1], e[:, 0]) + 6 * k + 5 * e[:, 2])
        p = o + e * r * (rng.uniform(0.66, 1.0, nf) * bosse)[:, None]
        f = e + rng.normal(0, 0.45, (nf, 3))
        f /= np.linalg.norm(f, axis=1)[:, None]
        v = np.cross(f, rng.normal(0, 1, (nf, 3)))
        v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
        uv, wh = cards(rng, "tilleul", nf, (0.22, 0.50, 1.1)[lod], 0.7)
        lum = 0.60 + 0.42 * np.clip((p[:, 2] - g) / hk, 0, 1) + rng.normal(0, 0.09, nf)
        put_cards(m, p - v * wh[:, 1:] * 0.35, v, f, uv, wh, e * 0.7 + f * 0.4 + (0, 0, 0.15), np.clip(tint * lum[:, None], 0, 1))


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
    uv, wh = cards(rng, "tilleul", count, size, 0.55)
    col = np.clip(np.array(rgb(tint)) * (0.8 + 0.25 * o[:, 2:] + rng.normal(0, 0.08, (count, 1))), 0, 1)
    put_cards(m, p - v * wh[:, 1:] * 0.35, v, f, uv, wh, o * 0.7 + f * 0.4 + (0, 0, 0.2), col)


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
                pose = bush if shapely.linestrings(t["haie"][off[k]:off[k + 1]]).length < BUISSON else hedge
                pose(m, q, *t["haie_dim"][k], lambda c: ground.ground_z(c[:, 0], c[:, 1], epoch) - 0.02, 1000 + k, lod)
    return herbes.build(m, polygon, epoch, lod)
