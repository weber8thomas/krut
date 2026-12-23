"""Matières d'avant-guerre, d'après les photos d'archives du quartier (assets/archives/).

Repères : grand mur aveugle, enduits et toits de la rue du Jeu-de-Paume vers 1920 (deux vues calées), vues de 1930 et 1950.
Les photos donnent le motif et l'échelle, pas la couleur : elles sont en noir et blanc, les teintes sont supposées.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .divers import bombe, scan
from .outils import add_slopes, blur, grid, mix, mono, noise, normal, occlusion, smooth
from .pieces import reteinte
from .scans import ph, resize, tile


def _slopes(N):
    return N[..., :2] / np.maximum(N[..., 2:], 0.1)


def _crepi(px, k, seed):
    """Vieil enduit à la chaux : mur écaillé de 1,5 m recomposé sur k fois sa taille, coupé de plages lissées à la taloche."""
    n = px // k
    s = scan(ph("rough_plaster_broken"), n, keep=0.30, flat=0.75, k=0.8, rough=(0.92, 0.03), relief=1.6)
    s = resize(bombe(s, k, seed, cells=1, sharp=9.0), px)
    c = scan(ph("grey_plaster_02"), px, keep=0.30, flat=0.8, k=0.8, rough=(0.92, 0.03), relief=1.2)
    w = smooth(-0.35, 0.35, noise(px, 2, 14, seed + 7, 0.8))
    A = mix(s["A"] / s["A"].mean((0, 1)), c["A"] / c["A"].mean((0, 1)), w)
    N = mix(s["N"], c["N"], w)
    return dict(s, A=A, N=N / np.linalg.norm(N, axis=-1, keepdims=True), O=mix(s["O"], c["O"], w))


def _taches(px, size, seed, lo, share, cell=0.05, mini=0.004):
    """Plages aux bords cassés couvrant une part donnée du carré -> distance signée au bord en mètres, positive dedans.

    L'enduit se casse en éclats anguleux : on garde ou on enlève des éclats entiers (cellules de `cell` mètres),
    puis on efface les îlots et les trous de moins de `mini` mètres carrés."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, size, (int((size / cell) ** 2), 2))
    U, V = grid(px, size)
    w1, w2 = (0.10 * cell * noise(px, size / cell, size / cell * 12, seed + i, 0.9) for i in (1, 2))
    q = np.stack([(U + w1) % size, (V + w2) % size], -1).reshape(-1, 2)
    I = cKDTree(pts, boxsize=size).query(q, workers=-1)[1].reshape(px, px)
    f = noise(px, lo, lo * 5, seed + 3, 0.8)
    x, y = (pts[:, 0] / size * px).astype(int) % px, (px - 1 - (pts[:, 1] / size * px).astype(int)) % px
    f = 0.25 * f + 0.75 * f[y, x][I]
    m = f > np.quantile(f, 1 - share)
    for etat in (True, False):
        g = np.tile(m == etat, (2, 2))  # doublé : une plage à cheval sur le bord compte entière
        lab, n = ndimage.label(g)
        petit = np.bincount(lab.ravel(), minlength=n + 1) < mini * (px / size) ** 2
        petit[0] = False
        m = np.where(petit[lab].reshape(2, px, 2, px).all((0, 2)), not etat, m)
    m = blur(m.astype("f4"), 0.0025 / size * px) > 0.5
    k = 160
    g = np.pad(m, k, mode="wrap")
    d = ndimage.distance_transform_edt(g) - ndimage.distance_transform_edt(~g)
    return (d[k:-k, k:-k] * size / px).astype("f4")


def enduit_vieux(px=2048, seed=201):
    """Enduit à la chaux taché et repris : couches de plusieurs âges, coulures, cloques et éclats."""
    size = 4.5
    s = _crepi(px, 2, seed)
    # Couche sombre plus ancienne laissée en place, et raccords clairs plus récents.
    d1, d2 = _taches(px, size, seed + 10, 2, 0.30, 0.09, 0.02), _taches(px, size, seed + 20, 3, 0.10, 0.14, 0.03)
    a = smooth(-0.004, 0.004, d1)
    b = smooth(-0.02, 0.02, d2) * (1 - a)
    f = noise(px, 3, 30, seed + 31, 1.2)
    cou = noise(px, 5, 60, seed + 30, 0.8, aspect=0.09)
    A = s["A"] * (1 - 0.27 * a + 0.13 * b)[..., None] * (1 + 0.06 * f + 0.05 * cou)[..., None]
    A = A * (1 + 0.10 * np.exp(-((d1 + 0.008) / 0.010) ** 2) - 0.12 * np.exp(-((d1 - 0.004) / 0.008) ** 2))[..., None]
    H = 0.004 * a + 0.0015 * b + 0.0009 * f + 0.0002 * noise(px, 40, 300, seed + 32, 0.8)
    N = add_slopes(s["N"], _slopes(normal(H, size / px)), 1.0)
    O = s["O"] * occlusion(H, size / px, 0.05)
    return size, dict(A=A * 0.5, N=N, O=O, R=s["R"], M=s["M"], H=H)


def _tombe(px, size, seed, dessous, coul, share, ep=0.020, cell=0.06):
    """Enduit tombé par plaques. coul : couleur du mur mis à nu, rapportée à celle de l'enduit ; ep : épaisseur en mètres."""
    s = _crepi(px, 2, seed)
    d = _taches(px, size, seed + 10, 2, share, cell)
    trou = smooth(-0.002, 0.003, d)
    large = 0.022 * np.clip(0.5 + noise(px, 5, 50, seed + 12, 0.9), 0, 2)  # la couche de finition est tombée un peu plus loin
    fin = smooth(0.002, -0.002, d + large)
    f = noise(px, 3, 30, seed + 31, 1.2)
    A = s["A"] * (1 + 0.06 * f + 0.05 * noise(px, 5, 60, seed + 30, 0.8, aspect=0.09))[..., None]
    A = A * (0.80 + 0.20 * fin)[..., None]
    B = dessous["A"] / dessous["A"].mean((0, 1)) * np.array(coul, "f4")
    B = B * (1 - 0.30 * np.exp(-np.maximum(d, 0) / 0.03))[..., None]  # crasse et ombre sous le bord
    gob = smooth(0.9, 1.5, noise(px, 6, 70, seed + 40, 0.9)) * smooth(0.0, 0.03, d)  # restes de mortier collés au mur
    B = mix(B, A * 0.80, gob * 0.7)
    A = mix(A, B, trou)
    H = (ep - 0.005) * (1 - trou) + 0.005 * fin + 0.3 * ep * gob
    N = np.where(trou[..., None] > 0.5, dessous["N"], s["N"])
    N = add_slopes(N, _slopes(normal(blur(H, 1.0), size / px)), 0.8)
    O = mix(s["O"], dessous["O"], trou) * occlusion(H, size / px, 0.10)
    return size, dict(A=A * 0.5 * (0.6 + 0.4 * O)[..., None], N=N, O=O, R=mix(s["R"], np.full((px, px), 0.95, "f4"), trou), M=s["M"], H=H)


def enduit_tombe(px=1024, seed=221):
    """Enduit tombé sur un mur de moellons et de briques, moellons de 10 à 30 cm."""
    m = tile(scan(ph("yellow_stone_wall"), px // 2, keep=0.45, flat=0.8, k=0.9, relief=1.3), 2)
    return _tombe(px, 3.0, seed, m, (0.60, 0.53, 0.47), 0.32)


def torchis(px=1024, seed=241):
    """Torchis mis à nu : terre et paille, bois fendus en travers tous les 9 cm."""
    size, n = 2.4, px * 2
    U, V = grid(n, size)
    f1, f2, f3 = noise(n, 200, 1000, seed + 1, 0.4), noise(n, 20, 200, seed + 2, 0.9), noise(n, 3, 24, seed + 3, 1.1)
    rng = np.random.default_rng(seed)
    pail = np.zeros((n, n), "f4")
    for _ in range(9000):  # brins de 2 à 7 cm, couchés plutôt que debout
        L, a = rng.uniform(0.02, 0.07) / size * n, rng.normal(0, 0.7)
        x, y = rng.uniform(0, n, 2)
        d, e = np.array([np.cos(a), np.sin(a)]) * L, float(rng.uniform(0.4, 1))
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                p = np.array([x + ox, y + oy])
                cv2.line(pail, tuple(int(q * 16) for q in p), tuple(int(q * 16) for q in p + d), e, 2, cv2.LINE_AA, 4)
    lat = np.cos((V + 0.022 * noise(n, 1, 12, seed + 4, 0.9)) / (size / 27) * 2 * np.pi)
    lat = lat * smooth(-0.4, 1.4, noise(n, 1, 9, seed + 6, 0.8))  # les lattes ne se devinent que par endroits
    ridge = np.abs(noise(n, 6, 60, seed + 5, 1.1))
    cr = smooth(0.045, 0.0, ridge) * smooth(-0.2, 0.9, f3)
    H = 0.0022 * lat + 0.0026 * f3 + 0.0007 * f2 + 0.0002 * f1 + 0.0008 * pail - 0.004 * cr
    c = np.array([0.36, 0.24, 0.14], "f4") * (1 + 0.10 * f2 + 0.08 * f3 + 0.07 * f1)[..., None]
    c = mix(c, np.array([0.62, 0.50, 0.30], "f4"), np.clip(pail, 0, 1) * 0.55)
    c = c * (1 - 0.6 * cr)[..., None]
    O = occlusion(H, size / n, 0.04)
    A = c * (0.6 + 0.4 * O)[..., None]
    return size, resize(dict(A=mono(A, 0.45) * 0.4, N=normal(H, size / n), O=O, R=np.full((n, n), 0.96, "f4"), M=np.zeros((n, n), "f4"), H=H), px)


def enduit_torchis(px=1024, seed=301):
    """Enduit tombé sur torchis."""
    size, d = torchis(px)
    return _tombe(px, size, seed, d, (0.60, 0.46, 0.33), 0.38, 0.015)


def brique_ancienne(px=2048, seed=261):
    """Brique ancienne encrassée, d'après le grand mur aveugle du 8 rue du Jeu-de-Paume : boutisses, assises de 8,3 cm, mortier bavé."""
    size = 3.65  # 44 assises de 8,3 cm : le scan en compte 22, posé deux fois
    s = tile(scan(ph("worn_brick_wall"), px // 2, keep=0.40, flat=0.75, k=0.85, rough=(0.93, 0.03), relief=1.7), 2)
    A, w = reteinte(s, seed, part=0.45, val=0.13, chaud=0.06, pct=45, lim=(-0.20, 0.30))
    f3 = noise(px, 3, 24, seed + 3, 1.1)
    bave = smooth(0.3, 1.4, noise(px, 20, 260, seed + 4, 0.8, aspect=3.5) + 0.4 * f3)  # mortier étalé en traits couchés
    A = A / A.mean((0, 1))
    A = mix(A, np.array([1.30, 1.32, 1.30], "f4") * (1 + 0.10 * noise(px, 60, 700, seed + 5, 0.5))[..., None], bave * 0.45)
    suie = smooth(-0.6, 1.6, f3 + 0.6 * noise(px, 10, 120, seed + 6, 0.9, aspect=0.3))
    A = A * (1 - 0.28 * suie)[..., None]
    N = add_slopes(s["N"], -_slopes(s["N"]) * (0.4 * bave)[..., None], 1.0)
    return size, dict(s, A=A * 0.5, N=N)


def planche_noircie(px=1024, seed=281):
    """Planches de pignon posées debout, 22 cm de large, noircies par la pluie et la suie."""
    s = scan(ph("weathered_planks"), px, keep=0.25, flat=0.85, k=0.75, rough=(0.86, 0.05), relief=1.8)
    cou = noise(px, 8, 200, seed, 0.8, aspect=0.05)
    A = s["A"] * (1 + 0.13 * cou + 0.05 * noise(px, 3, 30, seed + 1, 1.1))[..., None]
    A = mix(A, A * 0.45, smooth(0.80, 0.55, s["O"]) * 0.7)
    return 2.0, dict(s, A=A)


def bois_ecaille(px=1024, seed=321):
    """Peinture écaillée sur bois, fil le long de u : volets, portes, huisseries. Le bois nu, plus clair, paraît par plages."""
    s = scan(ph("wood_peeling_paint_weathered"), px // 2, keep=0.35, flat=0.6, k=0.62, rough=(0.74, 0.08), relief=1.4)
    s = bombe(s, 2, seed, cells=2, sharp=6.0)
    w = smooth(-0.15, 0.75, noise(px, 2, 16, seed + 1, 0.9, aspect=1.8))
    fil = noise(px, 20, 400, seed + 2, 0.9, aspect=12.0)
    peint = np.quantile(s["A"], 0.30, axis=(0, 1)) * (1 + 0.05 * fil + 0.05 * noise(px, 3, 30, seed + 3, 1.0))[..., None]
    A = mix(peint, s["A"], w)
    N = add_slopes(s["N"], -_slopes(s["N"]) * (0.6 * (1 - w))[..., None], 1.0)
    return 1.5, dict(s, A=A, N=N, R=s["R"] - 0.10 * (1 - w))


def dalle_usee(px=1024):
    """Dalles de trottoir en grès, environ 65 x 50 cm, usées et creusées."""
    return 2.0, scan(ph("stone_pavers"), px, keep=0.25, flat=0.65, k=1.05, rough=(0.80, 0.05), relief=1.5)
