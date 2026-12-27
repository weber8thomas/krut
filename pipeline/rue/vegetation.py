"""Arbres, prunier pourpre et arbustes du tronçon témoin, silhouettes tirées du LiDAR -> build/rue/vegetation.glb

    nice -n 5 python pipeline/rue/vegetation.py [--an 1932] [--sortie fichier.glb] [--seul A D ...]

Chaque arbre : les points LiDAR de son houppier sont reliés au pied par les plus courts chemins (charpente), puis portent des bouquets
(un rameau et une dizaine de brins feuillus) partagés entre tous les arbres d'une espèce. Feuilles et écorces : scans CC0, voir data/rue/sources-vegetation.json.
Niveaux de détail : nœuds jumeaux _lod0, _lod1, _lod2, distances min et max en extras.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
TIERS = ROOT / "data" / "work" / "tiers" / "vegetation"
R = np.random.default_rng(2025)
A3 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # local (x est, y nord, z haut) -> glTF (y haut)

# ---------------------------------------------------------------- ce qui est planté : pied relevé au LiDAR, espèce reconnue sur les photos d'octobre 2025
ARBRES = [
    ("A", (49.10, 138.85), "argente", 0.18), ("B", (50.82, 149.32), "argente", 0.20), ("D", (47.00, 124.53), "rouge", 0.13),
    ("E", (45.18, 114.94), "argente", 0.19), ("F", (52.70, 114.46), "argente", 0.22), ("G", (56.33, 105.10), "argente", 0.24),
    ("H", (43.40, 105.20), "argente", 0.24), ("J", (74.26, 106.22), "tilleul", 0.21),
]
# Rang de la place, hors emprise : mêmes arbres repris (arbre, pied, rotation, échelle)
COPIES = [("B", (45.1, 162.2), 70, 0.92), ("A", (61.8, 163.1), 200, 0.93), ("B", (74.2, 163.5), 310, 0.80)]
MURS = [((56.855, 151.423), (71.242, 152.651)), ((55.65, 149.724), (56.855, 151.423)), ((55.65, 149.724), (59.296, 139.515)), ((59.296, 139.515), (62.693, 129.441)),
        ((62.942, 129.289), (69.459, 110.73)), ((69.459, 110.73), (77.595, 113.836))]
EST = np.array([(52.0, 134.9), (53.2, 140.39), (54.46, 141.01), (56.8, 140.46), (59.43, 133.59), (59.35, 132.4), (57.75, 133.3), (56.05, 133.8), (53.85, 134.3)], "f4")  # bordures lues sur l'orthophoto
OUEST = np.array([(49.2, 137.7), (51.2, 137.5), (51.5, 149), (48.9, 149)], "f4")
MASSIF = np.array([(48.9, 149), (55.3, 148), (58.9, 139), (59.8, 132.4), (55, 134.0), (51.5, 135.6), (49.0, 137.6)], "f4")
ILOT = np.array([(47.5, 103.5), (52.8, 103), (54.2, 109), (52.7, 114), (51, 118.5), (47.5, 118.5)], "f4")
# Haie taillée de la terrasse, tracé et hauteurs relevés au LiDAR (x, y, hauteur), entrée sous une arche de feuillage
HAIE = [[(46.6, 99.5, 1.50), (46.6, 101.2, 1.55), (47.3, 101.45, 1.60), (55.2, 100.35, 1.66)], [(56.95, 100.45, 1.68), (59.0, 100.4, 1.68), (62.2, 101.05, 1.64), (63.3, 98.95, 1.90), (64.0, 97.4, 2.10)]]

# ---------------------------------------------------------------- feuilles : jeux scannés, rotation (quarts de tour) pour mettre la pointe en haut
JEUX = {"010": 0, "027": 0, "028": 1, "015": 0, "024": 0, "009": 0, "014": 0, "006": 1}
# espèce : (jeux, longueur de feuille m, étroitesse, [(poids, couleur linéaire)], opposées, nombre par brin, revers)
ESPECES = {
    "argente": (("argent", "argent", "argent", "argent_or"), 0.056, 0.92, [(6, (0.100, 0.122, 0.038)), (5, (0.150, 0.165, 0.046)), (2, (0.23, 0.225, 0.044)), (0.5, (0.42, 0.31, 0.055))], True, 150, (0.24, 0.27, 0.19)),
    "rouge": (("028", "027", "010"), 0.045, 0.92, [(5, (0.130, 0.088, 0.034)), (4, (0.165, 0.074, 0.034)), (3, (0.105, 0.104, 0.034)), (2, (0.24, 0.056, 0.036))], True, 150, (0.24, 0.15, 0.10)),
    "tilleul": (("coeur",), 0.054, 1.0, [(6, (0.092, 0.106, 0.030)), (5, (0.140, 0.150, 0.036)), (2.4, (0.215, 0.205, 0.042)), (0.5, (0.36, 0.27, 0.05))], False, 130, (0.21, 0.25, 0.12)),
    "pourpre": (("015", "024", "006"), 0.044, 1.0, [(5, (0.024, 0.0085, 0.014)), (3, (0.036, 0.012, 0.017)), (1.5, (0.058, 0.020, 0.018)), (0.8, (0.040, 0.030, 0.016))], False, 190, (0.040, 0.021, 0.026)),
    "arbuste": (("024", "014", "006"), 0.042, 1.0, [(5, (0.165, 0.195, 0.042)), (3, (0.250, 0.260, 0.050)), (1.5, (0.34, 0.30, 0.055)), (0.7, (0.28, 0.17, 0.05))], False, 165, (0.20, 0.22, 0.11)),
    "dore": (("014", "006"), 0.044, 0.8, [(4, (0.30, 0.285, 0.055)), (3, (0.40, 0.33, 0.060)), (2, (0.22, 0.235, 0.050)), (1.2, (0.38, 0.21, 0.06))], False, 170, (0.28, 0.27, 0.13)),
    "bas": (("010", "027"), 0.058, 1.1, [(3, (0.23, 0.255, 0.050)), (4, (0.36, 0.34, 0.060)), (2, (0.48, 0.40, 0.070))], True, 62, (0.22, 0.24, 0.12)),
    "haie": (("014", "015"), 0.062, 0.95, [(6, (0.036, 0.056, 0.018)), (4, (0.062, 0.084, 0.026)), (2, (0.110, 0.125, 0.040)), (0.6, (0.150, 0.072, 0.036))], False, 120, (0.12, 0.14, 0.09)),
    # grand arbre de la place en 1932 : érable sycomore, essence supposée, ocre et brun d'octobre
    "erable": (("028", "027", "010"), 0.062, 1.0, [(5, (0.090, 0.098, 0.028)), (4, (0.135, 0.118, 0.032)), (3, (0.062, 0.078, 0.025)), (1, (0.15, 0.078, 0.030))], True, 130, (0.22, 0.21, 0.12)),
    "mortes": (("argent", "027", "028", "010"), 0.095, 1.0, [(4, (0.36, 0.28, 0.10)), (3, (0.23, 0.145, 0.065)), (3, (0.14, 0.088, 0.045)), (0.4, (0.24, 0.07, 0.045))], False, 6, (0.32, 0.25, 0.16)),
    "herbe": ((), 0.30, 1.0, [(4, (0.150, 0.200, 0.050)), (3, (0.215, 0.250, 0.066)), (1.4, (0.36, 0.32, 0.14))], False, 46, (0, 0, 0)),
}
NF = {"argente": 14, "tilleul": 16, "erable": 14, "rouge": 14, "haie": 18}  # feuilles détachées par brin, de près
DORES = {"erable": [(4, (0.215, 0.140, 0.032)), (3, (0.165, 0.118, 0.030)), (2, (0.19, 0.080, 0.028)), (1, (0.100, 0.052, 0.026))],
         "tilleul": [(3, (0.32, 0.265, 0.046)), (3, (0.235, 0.225, 0.042)), (1.5, (0.33, 0.18, 0.045)), (1, (0.19, 0.12, 0.05))],
         "rouge": [(5, (0.185, 0.016, 0.022)), (4, (0.140, 0.015, 0.018)), (2, (0.185, 0.036, 0.024)), (1, (0.150, 0.066, 0.026))]}  # paquets jaunis par branche, vus fin septembre 2026
HAUT = {"erable": (1.4, 0.95), "tilleul": (2.0, 1.15), "rouge": (4.0, 0.75)}  # poids de la hauteur, seuil : cime de l'érable rouge, le bas brun-vert
PETIOLE = {"argente": 0.028, "erable": 0.028, "tilleul": 0.016, "rouge": 0.024, "pourpre": 0.008, "arbuste": 0.008}  # m : aère les brins
# Tilleuls de 1932 en octobre (teintes supposées) : olive et or, la forme de ceux de 2026.
ESPECES["tilleul_dore"] = (*ESPECES["tilleul"][:3], [(5, (0.120, 0.092, 0.026)), (4, (0.165, 0.122, 0.030)), (2.5, (0.230, 0.155, 0.036)), (1, (0.30, 0.18, 0.045))], *ESPECES["tilleul"][4:])
DORES["tilleul_dore"] = [(3, (0.34, 0.215, 0.040)), (3, (0.26, 0.18, 0.036)), (1.5, (0.33, 0.16, 0.040)), (1, (0.19, 0.11, 0.045))]
HAUT["tilleul_dore"] = (1.8, 1.0)
for _d in NF, PETIOLE:
    _d["tilleul_dore"] = _d["tilleul"]
PRES = 10  # m : au-delà, des cartes
BRIN = 0.36  # côté d'une carte de brin, en mètres
CELL = 512


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def lineaire(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def feuilles(jeu, rot):
    """Feuilles séparées d'un scan : liste de (couleur linéaire, opacité, normale), pointe en haut."""
    d, n = TIERS / f"LeafSet{jeu}_1K-PNG", f"LeafSet{jeu}_1K-PNG"
    c = lineaire(cv2.imread(str(d / f"{n}_Color.png"))[..., ::-1].astype("f4") / 255).astype("f4")
    o = cv2.imread(str(d / f"{n}_Opacity.png"), 0).astype("f4") / 255
    N = cv2.imread(str(d / f"{n}_NormalGL.png"))[..., ::-1].astype("f4") / 127.5 - 1
    l, k = label(o > 0.5)
    L = []
    for i in range(1, k + 1):
        ys, xs = np.where(l == i)
        if len(ys) < 0.0035 * o.size:
            continue
        s = np.s_[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - 2, 0):xs.max() + 3]
        m = o[s] * (cv2.dilate((l[s] == i).astype("u1"), np.ones((3, 3))) > 0)
        t = [np.rot90(a, rot) for a in (c[s], m, N[s])]
        n2 = t[2].copy()
        if rot == 1:
            n2[..., 0], n2[..., 1] = -t[2][..., 1], t[2][..., 0]
        L.append((t[0].copy(), t[1].copy(), n2))
    return L


def decoupe(L, puiss=2.6):
    """Feuille d'érable plane retaillée en érable argenté : mêmes pointes, creux entre les lobes bien plus profonds."""
    S = []
    for c, o, n in L:
        h, w = o.shape
        y, x = np.mgrid[:h, :w].astype("f4")
        large = (o > 0.5).sum(1)
        base = int(np.where(large > 0.16 * large.max())[0].max())  # attache du pétiole
        cx, cy = float(np.median(np.where(o[max(base - 4, 0)] > 0.5)[0])), base - 0.05 * h
        a = ((np.degrees(np.arctan2(x - cx, cy - y)) + 180) * 2).astype("i4") % 720
        d = np.hypot(x - cx, y - cy)
        ok = (o > 0.5) & (y <= base)
        ray = np.zeros(720, "f4")
        np.maximum.at(ray, a[ok], d[ok])
        env = np.array([np.roll(ray, 64 - k)[:128].max() for k in range(720)], "f4")
        env = cv2.GaussianBlur(np.tile(env, 3)[None], (0, 0), 12)[0, 720:1440]
        q = np.clip(ray / np.maximum(env, 1), 0, 1)
        lim = ray * np.maximum(q, 0.2) ** (puiss - 1)
        lim = cv2.GaussianBlur(np.tile(lim, 3)[None], (0, 0), 2.0)[0, 720:1440]
        m = np.where(y <= base, np.clip(lim[a] - d + 0.5, 0, 1), 1)
        S.append(tuple(a[:base + int(0.10 * h)] for a in (c, (o * m).astype("f4"), n)))  # pétiole raccourci : il mangerait la case
    return S


def entieres(L, lobee=False):
    """Sans les feuilles trouées ou mangées, ni les rameaux scannés d'un bloc."""
    S = []
    for f in L:
        o = (f[1] > 0.5).astype("u1")
        c = max(cv2.findContours(o, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        a = cv2.contourArea(c)
        if binary_fill_holes(o).sum() - o.sum() < 0.004 * a and (lobee or a / cv2.contourArea(cv2.convexHull(c)) > 0.955):
            S.append(f)
    return S or L


def courbee(f, r, coeur=False):
    """Une autre feuille du même arbre : largeur, courbure et pointe changées ; `coeur` : base échancrée et pointe effilée du tilleul."""
    h, w = f[1].shape
    H, W = int(h * 1.12), int(w * 1.5)
    y, x = np.mgrid[:H, :W].astype("f4")
    u, v = (x - W / 2) / (w / 2), 1 - (y - 0.02 * h) / h  # v : 0 à la base, 1 à la pointe
    u = u / r.uniform(0.86, 1.12) - r.uniform(-0.22, 0.22) * (v - 0.2) ** 2 * np.sign(v - 0.2) - r.uniform(-0.07, 0.07) * np.sin(3 * v)
    if coeur:
        a, k = np.abs(u), r.uniform(0.10, 0.17)
        v = v + k * np.sin(np.pi * np.clip(a / 1.05, 0, 1)) * np.clip(1 - 1.7 * v, 0, 1) ** 0.7
        t = np.clip((v - 0.66) / 0.34, 0, 1)
        u = u * (1 - 0.13 * np.clip(1 - np.abs(v - 0.3) / 0.3, 0, 1)) * (1 + r.uniform(1.3, 2.4) * t * t)
    mx, my = ((u + 1) * w / 2).astype("f4"), ((1 - v) * h).astype("f4")
    c, o, n = (cv2.remap(np.ascontiguousarray(a), mx, my, cv2.INTER_LINEAR, borderMode=b) for a, b in zip(f, (cv2.BORDER_REPLICATE, cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE)))
    lab, nb = label(o > 0.5)
    o = np.where((lab == 0) | (lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])), o, 0)  # sans miettes de découpe
    ys, xs = np.where(o > 0.5)
    s = np.s_[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - 2, 0):xs.max() + 3]
    return c[s], o[s], n[s]


def formes(esp, F, n=24):
    """Au moins n feuilles différentes pour une espèce."""
    r, L = np.random.default_rng([3, *esp.encode()]), []
    for j in ESPECES[esp][0]:
        L.append(entieres(F["024"]) + entieres(F["009"]) + entieres(F["014"])[:2] if j == "coeur" else decoupe(F["010"]) if j == "argent" else decoupe(F["027"], 2.2) if j == "argent_or" else entieres(F[j], j in ("010", "027", "028")))
    vus, S = {}, []
    for k in range(n):
        i = ESPECES[esp][0][k % len(L)]
        S.append(L[k % len(L)][vus.get(i, 0) % len(L[k % len(L)])])
        vus[i] = vus.get(i, 0) + 1
    L = S
    return [courbee(f, r, "coeur" in ESPECES[esp][0]) for f in L]


def teinte(c, o, ton):
    """Feuille ramenée à un ton : ses nervures et ses taches restent."""
    e = max(o.shape) * 0.16
    b = cv2.GaussianBlur(c.max(-1) * o, (0, 0), e) / np.maximum(cv2.GaussianBlur(o, (0, 0), e), 1e-3)
    c = c / np.maximum(b, 1e-3)[..., None] ** 0.75  # sans l'ombrage du scan, qui la gonfle comme un fruit
    g = c / max(float((c.max(-1) * o).sum() / o.sum()), 1e-3)
    return ton * (0.72 * g.max(-1, keepdims=True) + 0.28 * g / np.maximum(g.mean((0, 1), keepdims=True), 1e-3) * 0.8)


def etale(C, A):
    """Couleur étendue sous le bord transparent, pour des contours sans liseré."""
    f, s = C * A[..., None], A.copy()
    for e in (2, 5, 14, 60):
        b, d = cv2.GaussianBlur(C * A[..., None], (0, 0), e), cv2.GaussianBlur(A, (0, 0), e)
        u = np.clip(1 - s, 0, 1)[..., None]
        f += u * b / np.maximum(d, 1e-4)[..., None]
        s = np.clip(s + (d > 1e-3), 0, 1)
    return f


def detachees(esp, P):
    """Quart de planche : 16 feuilles, chacune en diagonale de sa case (base en bas à gauche), du ton le plus courant au plus rare."""
    r, tons, n = np.random.default_rng([5, *esp.encode()]), ESPECES[esp][3], CELL // 4
    w = np.cumsum([t[0] for t in tons]) / sum(t[0] for t in tons)
    C, A = np.zeros((CELL, CELL, 3), "f4"), np.zeros((CELL, CELL), "f4")
    for i in range(16):
        if esp in DORES and i == 11:  # cinq cases jaunies
            tons = DORES[esp]
        c, o, _ = P[i % len(P)]
        h, l = o.shape
        a, b = tons[int(np.searchsorted(w, (i + 0.5) / 16)) if i < 11 or esp not in DORES else (i - 11) % len(tons)][1], tons[int(r.integers(len(tons) - 1))][1]
        k = teinte(c, o, 0.86 * (0.78 * np.array(a) + 0.22 * np.array(b)) * r.uniform(0.8, 1.2))
        ys, xs = np.where(o > 0.5)
        X, Y = (h - 2 - ys + xs - l / 2) / 1.4142, (h - 2 - ys - xs + l / 2) / 1.4142
        m0 = min(X.min(), Y.min())
        e = (n - 10) / (max(X.max(), Y.max()) - m0)  # la feuille tournée tient dans la case, nervure sur la diagonale
        v, d = e / 1.4142, 5 - e * m0
        W = np.array([[v, -v, v * (h - 2 - l / 2) + d], [v, v, n - d - v * (h - 2 + l / 2)]], "f4")
        q = cv2.warpAffine(np.dstack([k * o[..., None], o]).astype("f4"), W, (n, n), flags=cv2.INTER_AREA)
        q[:2] = q[-2:] = q[:, :2] = q[:, -2:] = 0
        z = np.s_[i // 4 * n:(i // 4 + 1) * n, i % 4 * n:(i % 4 + 1) * n]
        C[z], A[z] = etale(q[..., :3] / np.maximum(q[..., 3:], 1e-3), np.clip(q[..., 3] * 1.1, 0, 1)), np.clip(q[..., 3] * 1.1, 0, 1)
    return C, A


def brins(esp, F, pres=False):
    """Planche de 4 brins feuillus : couleur (avec opacité), normale, rugosité. Chaque feuille garde son inclinaison dans la normale.
    `pres` : le dernier quart porte des feuilles détachées, pour les rameaux vus de près."""
    jeux, lg, etr, tons, opp, nb, rev = ESPECES[esp]
    R = np.random.default_rng([7, *esp.encode()])
    P = formes(esp, F) if jeux else []
    ppm = CELL / BRIN
    col, alp, nor = np.zeros((2 * CELL, 2 * CELL, 3), "f4"), np.zeros((2 * CELL, 2 * CELL), "f4"), np.zeros((2 * CELL, 2 * CELL, 3), "f4")
    for q in range(3 if pres else 4):
        C, A, N = np.zeros((CELL, CELL, 3), "f4"), np.zeros((CELL, CELL), "f4"), np.zeros((CELL, CELL, 3), "f4")
        N[..., 2] = 1
        x0 = CELL / 2
        courbe = R.uniform(-0.18, 0.18)
        tige = lambda t: (x0 + courbe * CELL * t * t, CELL * (1 - 0.86 * t))
        T, cotes_ = [], []
        for k in range(9):  # rameaux secondaires
            t, a = 0.08 + 0.085 * k + R.uniform(-0.03, 0.03), (1 if k % 2 else -1) * math.radians(R.uniform(38, 58))
            p, l2 = tige(t), CELL * R.uniform(0.32, 0.46) * (1 - 0.6 * t)
            cotes_.append((p, (p[0] + math.sin(a) * l2, p[1] - math.cos(a) * l2), a))
        for i in range(nb):
            t = 0.10 + 0.88 * (i // 2 * 2 if opp else i) / max(nb - 1, 1)
            cote = 1 if i % 2 else -1
            a = cote * R.uniform(38, 78) * (1 - 0.55 * t) + R.normal(0, 12) if i < nb - 1 else R.normal(0, 14)
            T.append((tige(min(t, 0.98)), a, R.random(), t))
            if i % 5 and i > 1:  # quatre feuilles sur cinq portées par un rameau secondaire
                p, e, b = cotes_[(i // 2) % 9]
                u = R.uniform(0.25, 1.0)
                T[-1] = ((p[0] + (e[0] - p[0]) * u, p[1] + (e[1] - p[1]) * u), math.degrees(b) + (R.choice([-1, 1]) * R.uniform(20, 65) if u < 0.9 else 0), R.random(), t)
        tons = DORES[esp] if q == 2 and esp in DORES else ESPECES[esp][3]
        w = np.array([t[0] for t in tons], float)
        nappe, herbe = esp == "mortes", esp == "herbe"
        if nappe:
            T = [((R.uniform(0.17, 0.83) * CELL, R.uniform(0.17, 0.83) * CELL), R.uniform(0, 360), R.random(), 0.4) for _ in range(nb)]
        # rameau et pétioles
        def trait(p, r, e, z):
            m = np.zeros((CELL, CELL), "u1")
            cv2.line(m, tuple(int(v * 16) for v in p), tuple(int(v * 16) for v in r), 255, e, cv2.LINE_AA, 4)
            m = m.astype("f4")[..., None] / 255
            C[:] = C * (1 - m) + np.array(z) * m
            A[:] = np.maximum(A, m[..., 0])
        bois = (0.10, 0.065, 0.045) if esp != "rouge" else (0.16, 0.05, 0.045)
        if herbe:
            for k in range(nb):
                p, inc, hb = R.uniform(0.18, 0.82) * CELL, R.normal(0, 0.30), CELL * R.uniform(0.35, 0.92)
                ton = np.array(tons[R.choice(len(tons), p=w / w.sum())][1]) * R.uniform(0.6, 1.2)
                t = np.linspace(0, 1, 15)
                q0 = np.stack([p + hb * (inc * t + 0.8 * inc * t ** 2.2), CELL - 4 - hb * t * (1 - 0.18 * abs(inc) * t)], 1)
                for e in range(14):
                    trait(q0[e], q0[e + 1], max(1, round(7 * (1 - t[e]) ** 0.7)), ton * (0.62 + 0.48 * t[e]))
        for k in range(0 if nappe or herbe else 12):
            trait(tige(k / 12), tige((k + 1) / 12), 4 if k < 7 else 3, bois)
        for p, e, _ in [] if nappe or herbe else cotes_:
            trait(p, e, 2, bois)
        for (bx, by), a, prof, t in sorted([] if herbe else T, key=lambda v: v[2]):
            c, o, n = P[R.integers(len(P))]
            h, l = o.shape
            ech = lg * ppm * R.uniform(0.72, 1.18) * (0.75 + 0.25 * math.sin(math.pi * min(t + 0.15, 1))) / h * {"argente": 0.84, "rouge": 1.12, "tilleul": 0.80, "bas": 1.15, "pourpre": 0.72, "arbuste": 0.84, "dore": 0.88}.get(esp.split("_")[0], 1.0)
            fx, fy = ech * etr * R.uniform(0.55, 1.0) * R.choice([-1, 1]), ech * R.uniform(0.72, 1.0)
            r = math.radians(a)
            if esp in PETIOLE:
                e = PETIOLE[esp] * ppm * R.uniform(0.5, 1.4)
                q0, bx, by = (bx, by), bx + math.sin(r) * e, by - math.cos(r) * e
                trait(q0, (bx, by), 1, bois)
            if nappe:
                fx, fy = fx * 1.1, fy * 1.1
            M = np.array([[fx * math.cos(r), -fy * math.sin(r)], [fx * math.sin(r), fy * math.cos(r)]])
            W = np.hstack([M, (np.array([bx, by]) - M @ np.array([l / 2, h - 2]))[:, None]]).astype("f4")
            dessous = R.random() < 0.18
            k = teinte(c, o, np.array(rev if dessous else tons[R.choice(len(tons), p=w / w.sum())][1])) * R.uniform(0.78, 1.22)
            k = k * (0.62 + 0.38 * prof)  # feuilles du fond un peu plus sombres : elles sont à l'abri
            cc = cv2.warpAffine(np.dstack([k * o[..., None], o]).astype("f4"), W, (CELL, CELL), flags=cv2.INTER_AREA)
            nn = cv2.warpAffine(n, W, (CELL, CELL))
            m = cc[..., 3:4]
            kk = cc[..., :3] / np.maximum(m, 1e-3)
            incl = np.array([R.normal(0, 0.42), R.normal(-0.1, 0.38), 1.0])
            nn = nn * np.array([0.7, 0.7, 0]) + incl
            nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
            m = np.clip(m * 1.15, 0, 1)
            ombre = cv2.GaussianBlur(np.roll(m[..., 0], 5, 0), (0, 0), 6)[..., None]
            C = C * (1 - 0.22 * ombre)
            C = C * (1 - m) + kk * m
            N = N * (1 - m) + nn * m
            A = np.maximum(A, m[..., 0])
        C, A, N = C.astype("f4"), A, N.astype("f4")
        f = etale(C, A)
        A[:3] = A[:, :3] = A[:, -3:] = 0
        z = np.s_[q // 2 * CELL:(q // 2 + 1) * CELL, q % 2 * CELL:(q % 2 + 1) * CELL]
        col[z], alp[z], nor[z] = f, A, N
    if pres:
        z = np.s_[CELL:, CELL:]
        col[z], alp[z] = detachees(esp, P)
        nor[z] = (0, 0, 1)
    rgba = np.dstack([srgb(col), alp])
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    return rgba, nor * 0.5 + 0.5


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def bouquet(graine, n=26, lg=0.9, ecart=0.2, larg=1.0, segs=2, serre=1.0, cases=4):
    """Une petite branche (axe +z) : n cartes de brins réparties sur l'axe et ses rameaux ; positions, normales, UV, indices, et départs des rameaux."""
    r = np.random.default_rng(graine)
    P, N, U, I, C = [], [], [], [], []
    for k in range(n):
        t = 0.04 + 0.96 * (k + 0.5 * r.random()) / n
        az = 2.39996 * k + r.normal(0, 0.3)
        inc = math.radians(r.uniform(22, 75) * (1 - 0.6 * t ** 2) * serre)
        rad = np.array([math.cos(az), math.sin(az), 0])
        d = rad * math.sin(inc) + np.array([0, 0, math.cos(inc)])
        o = np.array([0, 0, t * lg - 0.08]) + rad * ecart * r.uniform(0.0, 1.0) * (1 - 0.7 * t) + np.array([0, 0, 0.05])
        s = unit(np.cross(d, r.normal(size=3) * 0.8 + np.array([0, 0, 1.0])))
        m = np.cross(s, d)
        h = BRIN * r.uniform(0.85, 1.15) * larg
        o = o - d * h * 0.5 * (larg - 1) / max(larg, 1)
        C.append(o)
        c, i0 = r.integers(cases) if isinstance(cases, int) else cases[r.integers(len(cases))], len(P)
        u0, v0 = c % 2 * 0.5, c // 2 * 0.5
        fl = r.uniform(0.05, 0.22)
        for j in range(segs + 1):
            v = j / segs
            ctr = o + d * h * v - m * h * fl * v * v
            for e in (0, 1):
                P.append(ctr + s * h * (e - 0.5))
                N.append(unit(m * 0.8 + 0.75 * unit(ctr + s * h * (e - 0.5) * 0.5 - np.array([0, 0, lg * 0.35])) * np.sign(m @ ctr + 1e-6) + s * (e - 0.5) * 0.4))
                U.append((u0 + 0.5 * e, v0 + 0.5 * (1 - v)))
        for j in range(0, 2 * segs, 2):
            I += [i0 + j, i0 + j + 1, i0 + j + 2, i0 + j + 1, i0 + j + 3, i0 + j + 2]
    return (np.array(P, "f4"), np.array(N, "f4"), np.array(U, "f4"), np.array(I, "u4")), C


def rameau(graine, esp, n, lg, ecart, serre, nf, dore=False):
    """Le même bouquet vu de près : nf feuilles détachées par brin, deux triangles pliés le long de la nervure, face du dessus vers le dehors."""
    r = np.random.default_rng(graine)
    P, N, U, I, C = [], [], [], [], []
    lf, opp, coul = ESPECES[esp][1] * (1.58 if ESPECES[esp][0][0] in ("010", "028", "argent") else 1.30), ESPECES[esp][4], np.array([0, 0, lg * 0.35])
    for k in range(n):
        t = 0.04 + 0.96 * (k + 0.5 * r.random()) / n
        az = 2.39996 * k + r.normal(0, 0.3)
        inc = math.radians(r.uniform(22, 75) * (1 - 0.6 * t ** 2) * serre)
        rad = np.array([math.cos(az), math.sin(az), 0])
        d = rad * math.sin(inc) + np.array([0, 0, math.cos(inc)])
        o = np.array([0, 0, t * lg - 0.08]) + rad * ecart * r.uniform(0.0, 1.0) * (1 - 0.7 * t) + np.array([0, 0, 0.05])
        s = unit(np.cross(d, r.normal(size=3) * 0.8 + np.array([0, 0, 1.0])))
        m = np.cross(s, d)
        L = BRIN * r.uniform(0.75, 1.0)
        C.append((o, o + d * L * 0.8))
        for i in range(nf):
            v = 0.12 + 0.88 * (i // 2 * 2 if opp else i) / max(nf - 1, 1)
            c = 1 if i % 2 else -1
            e = c * L * r.uniform(0.0, 0.30) * (1 - 0.6 * v)  # écart porté par un rameau secondaire
            b = o + d * (L * v * 0.86 + abs(e) * 0.5) + s * e + m * r.normal(0, 0.055)
            a = math.radians(c * r.uniform(25, 80) * (1 - 0.45 * v) + r.normal(0, 14))
            y = unit(d * math.cos(a) + s * math.sin(a) + m * r.normal(-0.1, 0.62))
            h = unit(b - coul)
            z = unit(m * np.sign(m @ h + 1e-6) * 0.35 + 0.4 * h + r.normal(0, 0.55, 3))
            z = unit(z - y * (z @ y))
            x, g = np.cross(y, z), lf * r.uniform(0.72, 1.16)
            q, i0, pli = int(r.integers(16) if esp not in DORES else r.integers(11, 16) if r.random() < (0.72 if dore else 0.03) else r.integers(11)), len(P), r.uniform(0.08, 0.42)
            u0, v0, w = 0.5 + q % 4 * 0.125, 0.5 + q // 4 * 0.125, g / 2
            b = b + y * 0.012
            P += [b, b + y * w + x * w * math.cos(pli) + z * w * math.sin(pli), b + y * g * 0.97 - z * g * r.uniform(-0.05, 0.28), b + y * w - x * w * math.cos(pli) + z * w * math.sin(pli)]
            nz = unit(z + 0.55 * h)
            N += [nz, unit(nz - 0.42 * x), unit(nz + 0.2 * y), unit(nz + 0.42 * x)]
            U += [(u0, v0 + 0.125), (u0 + 0.125, v0 + 0.125), (u0 + 0.125, v0), (u0, v0)]
            I += [i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 3]
    return (np.array(P, "f4"), np.array(N, "f4"), np.array(U, "f4"), np.array(I, "u4")), C


def touffe(graine, esp, n):
    """Touffe d'herbe (cartes debout) ou jonchée (cartes au sol)."""
    r = np.random.default_rng(graine)
    P, N, U, I = [], [], [], []
    for k in range(n):
        c, i0 = r.integers(4), len(P)
        u0, v0 = c % 2 * 0.5, c // 2 * 0.5
        a = r.uniform(0, 6.28)
        x = np.array([math.cos(a), math.sin(a), 0])
        if esp == "herbe":
            y, h, l = np.array([0, 0, 1.0]) + 0.35 * r.normal(size=3) * [1, 1, 0], r.uniform(0.24, 0.36), 0.32
            o = np.array([*r.uniform(-0.16, 0.16, 2), 0.0]) - x * l / 2
        else:
            x = unit(x + [0, 0, r.normal(0, 0.05)])
            y = unit(np.cross([0, 0, 1.0], x) + [0, 0, r.normal(0, 0.05)])
            h = l = 0.40
            o = np.array([*r.uniform(-0.30, 0.30, 2), 0.012 + 0.004 * k]) - x * l / 2 - y * h / 2
        n0 = np.array([0, 0, 1.0]) + 0.4 * np.cross(x, y)
        for v in (0, 1):
            for e in (0, 1):
                P.append(o + x * l * e + y * h * v)
                N.append(unit(n0))
                U.append((u0 + 0.5 * e, v0 + 0.5 * (1 - v)))
        I += [i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2]
    return np.array(P, "f4"), np.array(N, "f4"), np.array(U, "f4"), np.array(I, "u4")


def tube(P, rad, cotes, tuile=0.6):
    """Tube le long d'une ligne, repère transporté, UV d'écorce continues."""
    T = unit(np.gradient(P, axis=0))
    a = unit(np.cross(T[0], [0.3, 0.9, 0.2]))
    k = max(1, round(2 * math.pi * float(rad.max()) / tuile))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / tuile
    g = np.linspace(0, 2 * math.pi, cotes + 1)
    V, N, U = [], [], []
    for i in range(len(P)):
        a = unit(a - T[i] * (a @ T[i]))
        b = np.cross(T[i], a)
        n = np.cos(g)[:, None] * a + np.sin(g)[:, None] * b
        V.append(P[i] + n * rad[i])
        N.append(n)
        U.append(np.stack([g / (2 * math.pi) * k, np.full(cotes + 1, s[i])], 1))
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(cotes), indexing="ij")
    q = (i * (cotes + 1) + j).ravel()
    I = np.stack([q, q + 1, q + cotes + 1, q + 1, q + cotes + 2, q + cotes + 1], 1).ravel()
    return np.vstack(V), np.vstack(N), np.vstack(U), I


# ---------------------------------------------------------------- LiDAR

def dans(poly, xy):
    return np.array([cv2.pointPolygonTest(poly, (float(a), float(b)), False) >= 0 for a, b in xy], bool) if len(xy) else np.zeros(0, bool)


def mur(xy, d):
    m = np.full(len(xy), 1e9)
    for a, b in MURS:
        a, b = np.array(a), np.array(b)
        t = np.clip(((xy - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        m = np.minimum(m, np.linalg.norm(xy - a - t[:, None] * (b - a), axis=1))
    return m > d


def voxel(P, v):
    _, i, n = np.unique(np.floor(P / v).astype("i8"), axis=0, return_inverse=True, return_counts=True)
    i = i.ravel()
    return np.stack([np.bincount(i, P[:, k]) for k in range(3)], 1) / n[:, None], n


def eclaircit(P, r, ordre):
    """Sous-ensemble de points distants d'au moins r."""
    t, libre, G = cKDTree(P), np.ones(len(P), bool), []
    for i in ordre:
        if libre[i]:
            G.append(i)
            libre[t.query_ball_point(P[i], r)] = False
    return np.array(G)


def charpente(P, racines, saut=1.5, puiss=1.9):
    """Plus courts chemins depuis les pieds : parent et racine de chaque point."""
    t = cKDTree(P)
    d, j = t.query(P, k=14, distance_upper_bound=saut)
    i = np.repeat(np.arange(len(P)), 14)
    d, j = d.ravel(), j.ravel()
    ok = np.isfinite(d) & (d > 0)
    i, j, d = i[ok], j[ok], d[ok]
    u = np.abs(P[j, 2] - P[i, 2]) / d
    G = coo_matrix((d ** puiss * (1.25 - 0.4 * u), (i, j)), shape=(len(P),) * 2).tocsr()
    D, par, src = dijkstra(G, directed=False, indices=racines, return_predecessors=True, min_only=True)
    return D, par, src


def branches(P, par, ancres, racine, r_pied, sol):
    """Union des chemins des ancres au pied : tubes d'écorce, et direction d'arrivée à chaque ancre."""
    n = np.zeros(len(P))
    for a in ancres:
        k = a
        while k >= 0:
            n[k] += 1
            k = par[k] if k != racine else -1
    use = np.where(n > 0)[0]
    Q = P.copy()
    enf = {}
    for k in use:
        if k != racine:
            enf.setdefault(par[k], []).append(k)
    fixe = {racine}
    for _ in range(9):  # lisse les zigzags des chemins
        S = Q.copy()
        for k in use:
            if k in fixe or k not in enf:
                continue
            c = enf[k]
            w = n[c] / n[c].sum()
            S[k] = 0.45 * Q[k] + 0.275 * Q[par[k]] + 0.275 * (w[:, None] * Q[c]).sum(0)
        Q = S
    rad = np.maximum(r_pied * (n / n[racine]) ** (1 / 2.15), 0.007)
    for k in use:  # le tronc garde sa section jusqu'aux premières fourches
        if Q[k, 2] - sol < 2.0 and n[k] > 0.5 * n[racine]:
            rad[k] = r_pied * (1 + 0.55 * math.exp(-(Q[k, 2] - sol + 0.1) / 0.35)) * (1 - 0.04 * (Q[k, 2] - sol))
    B, pile = ([], [], []), [(racine, None)]
    while pile:
        k, pere = pile.pop()
        L = [pere] if pere is not None else []
        while True:
            L.append(k)
            c = sorted(enf.get(k, []), key=lambda e: -n[e])
            if not c:
                break
            pile += [(e, k) for e in c[1:]]
            k = c[0]
        p, r = Q[L], rad[L].copy()
        if pere is not None:
            r[0] = min(r[0], r[1] * 1.25)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if n[L[-1 if len(L) < 2 else 1]] < 2 and s[-1] < 0.7 or s[-1] < 0.12:
            continue
        m = max(2, int(math.ceil(s[-1] / max(0.42, 2.2 * r.mean()))) + 1)
        t = np.linspace(0, s[-1], m)
        p2, r2 = np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1), np.interp(t, s, r)
        r2[-1] *= 0.5
        z = r2.max()
        B[0].append(tube(p2, r2, 12 if z > 0.12 else 7 if z > 0.055 else 5 if z > 0.022 else 3))
        k = np.unique(np.r_[0:len(p2):2, len(p2) - 1])
        if z > 0.016:
            B[1].append(tube(p2[k], r2[k], 7 if z > 0.12 else 5 if z > 0.055 else 3))
        k = np.unique(np.r_[0:len(p2):3, len(p2) - 1])
        if z > 0.035:
            B[2].append(tube(p2[k], r2[k], 5 if z > 0.12 else 3))
    return B, Q, rad


def orientation(d, roulis):
    """Matrice qui amène l'axe +z du bouquet sur d."""
    d = unit(np.asarray(d, float))
    x = unit(np.cross(d, [0.31, 0.2, 0.93] if abs(d[2]) < 0.9 else [1, 0, 0]))
    y = np.cross(d, x)
    c, s = math.cos(roulis), math.sin(roulis)
    return np.stack([x * c + y * s, y * c - x * s, d], 1)


def hauteur_sol(x0=44, x1=62, y0=100, y1=152, noms=("sol_", "bordure"), lot="rue"):
    """Altitude du sol modélisé par le lot sol (la face la plus haute à la verticale) ; à défaut, sol LiDAR."""
    f = ROOT / "build" / lot / "sol.glb"
    b = f.read_bytes()
    k = struct.unpack("<I", b[12:16])[0]
    g, B, T = json.loads(b[20:20 + k]), b[28 + k:], []
    from scipy.spatial.transform import Rotation

    def lit(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        c = {5126: "f4", 5125: "u4", 5123: "u2"}[a["componentType"]]
        return np.frombuffer(B, c, a["count"] * {"SCALAR": 1, "VEC3": 3}[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], -1)
    for n in g["nodes"]:
        if not n.get("name", "").startswith(noms):
            continue
        for p in g["meshes"][n["mesh"]]["primitives"]:
            P = lit(p["attributes"]["POSITION"]).astype("f8") * n.get("scale", [1, 1, 1])
            P = Rotation.from_quat(n.get("rotation", [0, 0, 0, 1])).apply(P) + n.get("translation", [0, 0, 0])
            T.append((P @ A3)[lit(p["indices"]).ravel().astype("i8").reshape(-1, 3)])
    T = np.concatenate(T)
    T = T[(T[:, :, 0].max(1) > x0) & (T[:, :, 0].min(1) < x1) & (T[:, :, 1].max(1) > y0) & (T[:, :, 1].min(1) < y1)]
    a, u, v = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    ok = np.abs(det) > 1e-9
    a, u, v, det = a[ok], u[ok], v[ok], det[ok]

    def z(x, y):
        dx, dy = x - a[:, 0], y - a[:, 1]
        s, t = (dx * v[:, 1] - dy * v[:, 0]) / det, (u[:, 0] * dy - u[:, 1] * dx) / det
        i = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
        return float((a[i, 2] + s[i] * u[i, 2] + t[i] * v[i, 2]).max()) if i.any() else float("nan")
    return z


# ---------------------------------------------------------------- GLB

class Ecrit:
    zone = (44, 98, 72, 152)

    def __init__(self):
        self.b, self.g = bytearray(), dict(asset=dict(version="2.0", generator="krut vegetation"), scene=0, scenes=[dict(name="vegetation", nodes=[])], nodes=[], meshes=[], materials=[],
                                           textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], accessors=[], bufferViews=[], buffers=[{}])

    def vue(self, d, cible=None):
        while len(self.b) % 4:
            self.b.append(0)
        v = dict(buffer=0, byteOffset=len(self.b), byteLength=len(d))
        if cible:
            v["target"] = cible
        self.b += d
        self.g["bufferViews"].append(v)
        return len(self.g["bufferViews"]) - 1

    def acc(self, a, idx=False):
        a = np.ascontiguousarray(a)
        if idx:
            a = a.astype("u2" if a.max() < 65535 else "u4")
            d = dict(componentType=5123 if a.dtype == np.uint16 else 5125, count=len(a), type="SCALAR")
        else:
            a = a.astype("f4")
            d = dict(componentType=5126, count=len(a), type=f"VEC{a.shape[1]}", min=[float(v) for v in a.min(0)], max=[float(v) for v in a.max(0)])
        d["bufferView"] = self.vue(a.tobytes(), 34963 if idx else 34962)
        self.g["accessors"].append(d)
        return len(self.g["accessors"]) - 1

    def image(self, nom, a, png=False):
        a = np.clip(a * 255 + 0.5, 0, 255).astype("u1")
        a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
        ok, d = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 9]) if png else cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.g["images"].append(dict(name=nom, mimeType="image/png" if png else "image/jpeg", bufferView=self.vue(d.tobytes())))
        self.g["textures"].append(dict(source=len(self.g["images"]) - 1, sampler=0))
        return dict(index=len(self.g["textures"]) - 1)

    def matiere(self, nom, coul, nor, orm=None, feuille=False, rug=0.62):
        m = dict(name=nom, pbrMetallicRoughness=dict(baseColorTexture=coul, metallicFactor=0, roughnessFactor=1 if orm else rug), normalTexture=nor)
        if orm:
            m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = orm
            m["occlusionTexture"] = orm
        if feuille:
            m.update(alphaMode="MASK", alphaCutoff=0.42, doubleSided=True)
        self.g["materials"].append(m)
        return len(self.g["materials"]) - 1

    def maille(self, nom, prims):
        L = [dict(attributes=dict(POSITION=self.acc(P @ A3.T), NORMAL=self.acc(unit(N) @ A3.T), TEXCOORD_0=self.acc(U)), indices=self.acc(I, True), material=m) for P, N, U, I, m in prims]
        self.g["meshes"].append(dict(name=nom, primitives=L))
        return len(self.g["meshes"]) - 1

    def niveaux(self, nom, L, M, t, e=1.0):
        """Nœuds jumeaux, un par niveau de détail : L = [(maillage, distance max)]."""
        d0 = 0
        x, y, z = t  # distance la plus courte à un œil qui se promène dans le tronçon : les niveaux jamais atteints ne sont pas écrits
        x0, y0, x1, y1 = self.zone
        pres = math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1), max(z - 5.6, 0))
        for k, (m, d1) in enumerate(L):
            if d1 < pres and k < len(L) - 1:
                continue
            self.noeud(f"{nom}_lod{k}", m, M, t, e, dict(lod=k, min=d0, max=d1))
            d0 = d1

    def noeud(self, nom, mesh, M, t, e=1.0, extras=None):
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(A3 @ M @ A3.T).as_quat()
        n = dict(name=nom, mesh=mesh, rotation=[round(float(v), 4) for v in q], translation=[round(float(v), 3) for v in A3 @ np.asarray(t, float)])
        if abs(e - 1) > 1e-3:
            n["scale"] = [round(float(e), 4)] * 3
        if extras:
            n["extras"] = extras
        self.g["scenes"][0]["nodes"].append(len(self.g["nodes"]))
        self.g["nodes"].append(n)

    def fin(self, f):
        g, b = self.g, bytes(self.b)
        g["buffers"][0]["byteLength"] = len(b)
        j = json.dumps(g, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        b += b"\0" * (-len(b) % 4)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b)
        tri = [sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in g["meshes"]]
        print(f"{f} : {f.stat().st_size / 1e6:.1f} Mo, {sum(tri)} triangles uniques, {sum(tri[n['mesh']] for n in g['nodes'])} affichés, {len(g['nodes'])} nœuds")


# ---------------------------------------------------------------- plantation

def haie(E, bouquets, sol, beton):
    """Haie taillée de la terrasse : deux faces, un dessus, un cœur, dans des jardinières de béton lavé ; arche de feuillage au-dessus de l'entrée."""
    r = np.random.default_rng(31)
    pose = lambda n, esp, p, e: E.niveaux("bouquet_haie", bouquets(esp)[int(r.integers(3))], orientation(n, r.uniform(0, 6.28)), np.array(p) - unit(np.array(n, float)) * 0.30 * e, e)
    bac = E.maille("jardiniere_haie", [(*boite(1.24, 0.46, 0.42), beton)])
    for l in HAIE:
        for (xa, ya, ha), (xb, yb, hb) in zip(l, l[1:]):
            a, d = np.array([xa, ya]), np.array([xb - xa, yb - ya])
            lg = float(np.hypot(*d))
            d /= lg
            n, k = np.array([-d[1], d[0]]), max(1, round(lg / 1.32))
            for i in range(k):
                c = a + d * lg * (i + 0.5) / k
                E.noeud("jardiniere_haie", bac, np.array([[d[0], -d[1], 0], [d[1], d[0], 0], [0, 0, 1]]), [*c, float(sol(c)[0]) - 0.02], lg / k / 1.32)
            for u in np.arange(0.12, lg, 0.29):
                h = ha + (hb - ha) * u / lg + 0.05 * math.sin(3.1 * (xa + u)) + r.normal(0, 0.035)
                m = lambda z: "arbuste" if math.sin(1.3 * (xa * d[0] + ya * d[1] + u) + 0.8 * z) > (0.1 if xb > 62.5 else 0.86) else "haie"
                z0 = float(sol(a + d * u)[0])
                for s in (-1, 1):
                    for z in np.arange(0.38, h - 0.10, 0.25):
                        zz = z + r.uniform(-0.09, 0.09)
                        q = a + d * (u + r.uniform(-0.1, 0.1)) + n * s * (0.33 + r.uniform(-0.05, 0.05) - 0.06 * (z < 0.5))
                        pose([*(n * s + d * r.normal(0, 0.35)), r.uniform(0.1, 0.9)], m(z), [*q, z0 + zz], r.uniform(0.50, 0.72))
                for w in (-0.2, 0.03, 0.22):
                    pose([*(n * w * 1.5 + d * r.normal(0, 0.3)), 1.0], m(h), [*(a + d * u + n * w), z0 + h + r.uniform(-0.05, 0.03)], r.uniform(0.44, 0.62) * (1.25 if r.random() < 0.06 else 1))
                for z in np.arange(0.40, h - 0.25, 0.24):  # cœur : cartes seules, pour qu'on ne voie pas au travers
                    E.niveaux("bouquet_haie", [(bouquets("haie")[int(r.integers(3))][1][0], 1000)], orientation([*(n * r.choice((-1, 1)) + d * r.normal(0, 0.6)), 0.7], r.uniform(0, 6.28)), [*(a + d * u), z0 + z], 0.8)
    a, b = np.array(HAIE[0][-1][:2]), np.array(HAIE[1][0][:2])  # arche : plante grimpante sur armature, 2,7 m au LiDAR
    c, z0, d = (a + b) / 2, float(sol((a + b) / 2)[0]), unit(b - a)
    for t in np.linspace(-0.25, math.pi + 0.25, 24):
        for w in (-0.34, -0.12, 0.12, 0.34):
            for e in (0.10, -0.12):
                o = np.array([*(d * math.cos(t)), 0.9 * max(math.sin(t), 0) + 0.1])
                v = np.array([*(-d[1] * w, d[0] * w), 0])
                pose([*(o + v * 1.6 + r.normal(0, 0.25, 3) + [0, 0, -0.15])], "haie" if r.random() < 0.45 else "arbuste", [*(c + d * math.cos(t) * (0.92 + e) + v[:2]), z0 + 1.66 + math.sin(t) * (0.88 + e)], r.uniform(0.55, 0.8))


def gravillon(n=256, k=2600):
    """Gravillon lavé : galets semés au hasard, dessinés ici (0,8 m par image)."""
    r = np.random.default_rng(5)
    C, H = np.full((n, n, 3), (0.105, 0.095, 0.080), "f4"), np.zeros((n, n), "f4")
    for _ in range(k):
        x, y, a, b = *r.uniform(0, n, 2), r.uniform(2, 5), r.uniform(1.6, 3.6)
        t = np.array([0.235, 0.205, 0.165]) * r.uniform(0.55, 1.35) * r.uniform(0.92, 1.08, 3)
        for dx in (-n, 0, n):
            for dy in (-n, 0, n):
                p = (int(x + dx), int(y + dy)), (round(a), round(b)), r.uniform(0, 180), 0, 360
                if -9 < p[0][0] < n + 9 and -9 < p[0][1] < n + 9:
                    cv2.ellipse(C, *p, tuple(map(float, t)), -1, cv2.LINE_AA)
                    cv2.ellipse(H, *p, float(r.uniform(0.5, 1)), -1, cv2.LINE_AA)
    H = cv2.GaussianBlur(H, (0, 0), 1.0)
    N = np.dstack([np.roll(H, 1, 1) - np.roll(H, -1, 1), np.roll(H, -1, 0) - np.roll(H, 1, 0), np.full((n, n), 0.9, "f4")])
    return srgb(C), N / np.linalg.norm(N, axis=-1, keepdims=True) * 0.5 + 0.5


def boite(lx, ly, lz):
    P, N, U, I = [], [], [], []
    for n, s, t in (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0))):
        n, s, t = map(np.array, (n, s, t))
        dm, o = np.array([lx, ly, lz]) / 2, np.array([0, 0, lz / 2])
        i0 = len(P)
        for u, v in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            P.append(o + (n + s * u + t * v) * dm)
            N.append(n)
            U.append((u * abs(s @ dm) / 0.8, -v * abs(t @ dm) / 0.8))
        I += [i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2]
    return np.array(P, "f4"), np.array(N, "f4"), np.array(U, "f4"), np.array(I, "u4")


# ---------------------------------------------------------------- 1932 : pieds de data/ground/1932.json et de l'orthophoto, essences et tailles supposées

ARBRES32 = [(44.6, 73.5, 6.3, 4.3, 1.6, "tilleul_dore"), (52.6, 163.6, 15, 14, 3.6, "erable"),
            *[(x, y, 3.7, 2.3, 1.5, "tilleul_dore") for x, y in ((15.3, 173.3), (20.3, 169.3), (25.3, 165.7), (29.7, 162.4), (34.8, 158.7), (29.8, 156.7), (41.6, 193.6), (45.2, 188.1), (51.2, 183.4), (60.3, 181.2), (38.2, 199.1), (19.2, 184.0))],
            (72, 199, 10.5, 9.5, 2.2, "tilleul_dore")]


def pousse(r, H, W, nu):
    """Un arbre sans relevé : tronc un peu courbe, charpentières qui montent puis s'ouvrent, masses de feuillage inégales séparées de vides ; points du bois, points du feuillage."""
    grand = W > 6
    dt = 0.32 if grand else 0.2
    t = np.arange(-0.1, H * 0.80, dt)
    pen, ph = r.normal(0, 0.022, 2), r.uniform(0, 6.28, 2)
    axe = lambda z: np.stack([pen[k] * z + 0.012 * H * np.sin(z * 4.5 / H + ph[k]) - 0.012 * H * math.sin(ph[k]) for k in (0, 1)] + [z], -1)
    bois, feuil = [axe(t)], []

    def masse(c, a):
        n = round(260 * a ** 1.6) if grand else round(420 * a ** 1.4)
        q = unit(r.normal(size=(n, 3))) * r.uniform(0.35, 1, (n, 1)) ** 0.5
        q[:, 2] = np.where(q[:, 2] < 0, 0.55, 0.85) * q[:, 2]
        q = c + q * a * r.uniform(0.8, 1.2, 3)
        feuil.append(q[q[:, 2] > nu * 0.80])

    n = 13 if grand else 8 if W > 3 else 6
    for k in range(n):
        u = (k + r.uniform(0, 0.7)) / n
        z0 = nu + (H * 0.74 - nu) * u ** 1.15
        env = W / 2 * (math.sin(math.pi * min(0.30 + 0.62 * u, 1)) ** 0.7) * r.uniform(0.72, 1.14)
        az = 2.39996 * k + r.normal(0, 0.35)
        d = np.array([math.cos(az), math.sin(az), 0])
        mont = r.uniform(0.35, 0.65) * (1 + 0.8 * u) - (0.35 if u < 0.2 else 0)
        s = np.linspace(0, 1, max(4, round(env / dt)))
        cb = r.normal(0, 0.12) * env
        L = axe(np.array([z0])) + d * env * s[:, None] + np.cross(d, [0, 0, 1]) * (cb * np.sin(math.pi * s))[:, None] + [0, 0, 1] * (env * mont * np.sin(s * 1.9) / math.sin(1.9) * 1.0)[:, None]
        L += np.cumsum(r.normal(0, 0.05 * dt, L.shape), 0)
        a = (0.155 if grand else 0.27) * W
        L[:, 2] = np.minimum(L[:, 2] + max(nu + 0.55 * a - L[-1, 2], 0) * s, H * 0.97)
        bois.append(L[1:])
        masse(L[-1] - d * 0.4 * a, a * r.uniform(0.7, 1.1))
        for f in ((0.72, 0.45) if grand else (0.6,)):  # masses portées en chemin, d'un côté ou de l'autre
            if r.random() < 0.85:
                e = unit(np.cross(d, [0, 0, 1])) * r.choice((-1, 1)) * env * r.uniform(0.18, 0.42) + [0, 0, env * r.uniform(-0.05, 0.25)]
                c = L[int(f * (len(L) - 1))] + e
                c[2] = max(c[2], nu + 0.4 * a)
                bois.append(np.linspace(L[int(f * 0.8 * (len(L) - 1))], c, max(3, round(np.linalg.norm(e) / dt) + 1))[1:])
                masse(c, a * r.uniform(0.5, 0.95))
    masse(axe(np.array([H * 0.86]))[0], (0.14 if grand else 0.22) * W)
    return np.vstack(bois), len(t), np.vstack(feuil)


def rue32(E, plante, bouquets, sol):
    zs = hauteur_sol(15, 90, 65, 215, lot="rue-1932")
    pose = lambda p: (lambda h: h if h == h else float(sol(p)[0]))(zs(*p))
    for k, (x, y, H, W, nu, esp) in enumerate(ARBRES32):
        r = np.random.default_rng(700 + k)
        z0 = float(sol((x, y))[0])
        B, _, X = pousse(r, H, W, nu)
        X = voxel(X, 0.34 if W > 6 else 0.2 if W > 3 else 0.17)[0]
        P = np.vstack([X, B]) + [x, y, z0]
        D, par, _ = charpente(P, [len(X)], 1.5, 2.6)
        me = np.where(np.isfinite(D) & (np.arange(len(P)) < len(X)))[0]
        pas, eb = (0.62, 1.15) if W > 6 else (0.40, 0.80) if W > 3 else (0.30, 0.62)
        plante(f"p{k}", esp, P, par, me, len(X), 0.0165 * H + 0.012, pas, z0, 0.3 if W > 6 else 0.1, eb, "ecorce_erable")
        # feuilles tombées sous l'arbre, brins d'herbe au pied
        for _ in range(round(1.1 * W ** 1.6)):
            a, d = r.uniform(0, 6.28), W * 0.62 * r.random() ** 0.6
            p = (x + d * math.cos(a), y + d * math.sin(a))
            E.niveaux("feuilles_mortes", bouquets("mortes")[int(r.integers(3))], orientation([0, 0, 1], r.uniform(0, 6.28)), [*p, pose(p)], r.uniform(0.6, 1.0))
        for _ in range(7):
            a = r.uniform(0, 6.28)
            p = (x + (0.05 + 0.02 * H) * math.cos(a), y + (0.05 + 0.02 * H) * math.sin(a))
            E.niveaux("herbe", bouquets("herbe")[int(r.integers(3))], orientation([0, 0, 1], r.uniform(0, 6.28)), [*p, pose(p) - 0.01], r.uniform(0.35, 0.7))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sortie", type=Path)
    p.add_argument("--seul", nargs="*")
    p.add_argument("--an", type=int, default=2026)
    q = p.parse_args()
    q.sortie = q.sortie or ROOT / "build" / ("rue-1932" if q.an == 1932 else "rue") / "vegetation.glb"
    L = np.load(ROOT / "data/work/calage/lidar.npy")
    G = L[L[:, 3] == 2][:, :3]
    ts = cKDTree(G[:, :2])
    sol = lambda xy: np.median(G[ts.query(np.atleast_2d(xy), 8)[1], 2], 1)
    E = Ecrit()
    F = {j: feuilles(j, r) for j, r in JEUX.items()}
    eco = {}
    for nom, src, teinte in (("ecorce_erable", "bark_willow_02", 0.40), ("ecorce_prunier", "sakura_bark", 0.45)):
        c = lineaire(cv2.imread(str(TIERS / "ecorce" / f"{src}_Diffuse.jpg"))[..., ::-1] / 255.0)
        c = c * 0.75 + c.mean(-1, keepdims=True) * 0.25
        o = cv2.imread(str(TIERS / "ecorce" / f"{src}_arm.jpg"))[..., ::-1] / 255.0
        o[..., 2] = 0
        eco[nom] = E.matiere(nom, E.image(nom, srgb(c * teinte)), E.image(nom + "_n", cv2.imread(str(TIERS / "ecorce" / f"{src}_nor_gl.jpg"))[..., ::-1] / 255.0), E.image(nom + "_orm", o))
    BQ = {}

    def bouquets(esp):
        if esp not in BQ:
            pres = esp not in ("mortes", "herbe")
            c, n = brins(esp, F, pres)
            m = E.matiere(f"feuillage_{esp}", E.image(f"feuillage_{esp}", c, True), E.image(f"feuillage_{esp}_n", n), feuille=True, rug=0.78)
            b = eco["ecorce_prunier" if esp in ("pourpre", "arbuste", "bas", "dore", "haie") else "ecorce_erable"]
            BQ[esp] = []
            if esp in ("mortes", "herbe"):
                D = {"mortes": (4, 4, 2), "herbe": (7, 4, 2)}[esp]
                for k in range(3):
                    BQ[esp].append([(E.maille(f"{esp}_{k}_lod{v}", [(*touffe(10 * k + 3, esp, D[v]), m)]), d) for v, d in ((0, 9), (1, 50))])
                return BQ[esp]
            petit = esp in ("arbuste", "pourpre", "bas", "haie")
            lg, ec, sr = (0.95, 0.20, 0.8) if esp == "argente" else (0.52, 0.16, 1.0) if petit else (0.68, 0.20, 0.85)
            n0 = {"argente": 26, "rouge": 22, "erable": 22, "tilleul": 20}.get(esp.split("_")[0], 15)
            for k in range(3):
                g = 10 * k + len(esp)
                or_ = esp in DORES and k == 2
                cs = 3 if esp not in DORES else (2,) if or_ else (0, 1)
                f, C = rameau(g, esp, n0, lg, ec, sr, NF.get(esp, 12), or_)
                z = np.linspace(-0.08, lg * 0.85, 4)
                ax = lambda z: np.stack([0.02 * np.sin(5 * z) * (z > 0), 0.02 * np.cos(4 * z) - 0.02, z], 1)
                fond, _ = bouquet(g + 2, max(3, round(n0 * 0.16)), lg * 0.8, ec * 0.5, 1.0, 1, sr, cs)  # quelques brins à plat au cœur, pour l'épaisseur
                L0 = [(*(np.vstack([p, q]) for p, q in zip(f[:3], fond[:3])), np.r_[f[3], fond[3] + len(f[0])], m), (*tube(ax(z), np.linspace(0.0065, 0.0022, 4), 3), b)]
                for p, e in C:  # rameaux qui portent les feuilles
                    L0.append((*tube(np.stack([ax(np.array([max(p[2] - 0.12, -0.05)]))[0], p, e]), np.array([0.0032, 0.0022, 0.0009]), 3), b))
                q = [(m, L0[:1])] + [(b, L0[1:])]
                L0 = []
                for mt, l in q:
                    dec = np.cumsum([0] + [len(a[0]) for a in l])
                    L0.append((*(np.vstack([a[v] for a in l]) for v in range(3)), np.concatenate([a[3] + d for a, d in zip(l, dec)]), mt))
                f1, _ = bouquet(g + 1, round(n0 * (0.42 if esp == "argente" else 0.52)), lg, ec, 1.14, 1, sr, cs)  # même couvert que de près : le passage ne se voit pas
                BQ[esp].append([(E.maille(f"bouquet_{esp}_{k}_lod0", L0), PRES), (E.maille(f"bouquet_{esp}_{k}_lod1", [(*f1, m)]), 1000)])
        return BQ[esp]

    faits = {}
    total = {}

    def plante(nom, esp, P, par, membres, racine, r_pied, pas, z0, retombe, ech_b, ecorce, mini=0.0):
        """Charpente + bouquets d'une plante ; renvoie de quoi la recopier ailleurs."""
        cand = membres[(P[membres, 2] - z0 > mini)]
        o = R.permutation(len(cand))
        anc = cand[eclaircit(P[cand], pas, o)]
        B, Q, rad = branches(P, par, anc, racine, r_pied, z0)
        if not B[0]:
            return
        m = []
        for v, (b, d) in enumerate(zip(B, (16, 32, 1000) if esp not in ("arbuste", "dore", "bas") else (9, 20, 1000))):
            b = b or B[0][:1]
            n = np.cumsum([0] + [len(a[0]) for a in b])
            m.append((E.maille(f"bois_{nom}_lod{v}", [(np.vstack([a[0] for a in b]) - [*P[racine][:2], z0], np.vstack([a[1] for a in b]), np.vstack([a[2] for a in b]),
                                                np.concatenate([a[3] + k for a, k in zip(b, n)]), eco[ecorce])]), d))
        E.niveaux(f"bois_{nom}", m, np.eye(3), [*P[racine][:2], z0])
        c = P[membres].mean(0)
        J = []
        for a in anc:
            d = unit(Q[a] - Q[par[a]]) if par[a] >= 0 else np.array([0, 0, 1.0])
            dehors = unit((Q[a] - c) * np.array([1, 1, 0.6]))
            v = 0.55 * d + 0.45 * dehors + np.array([0, 0, -retombe * R.uniform(0.3, 1.3)]) + R.normal(0, 0.22, 3)
            M = orientation(v, R.uniform(0, 6.28))
            e = ech_b * R.uniform(0.85, 1.2)
            t = Q[a] - M[:, 2] * 0.16 * e
            k = int(R.integers(3))
            if esp in DORES:  # jauni par paquets d'une branche, surtout vers le haut
                x, y, z = Q[a]
                u = math.sin(1.9 * x + 1.3 * z) + math.sin(2.3 * y - 1.1 * z + 1.7) + 0.5 * math.sin(3.7 * (x + y))
                k = 2 if u + HAUT[esp][0] * (z - c[2]) / max(np.ptp(P[membres, 2]), 1) > HAUT[esp][1] else k % 2
            E.niveaux(f"bouquet_{nom}", bouquets(esp)[k], M, t, e)
            J.append((k, M, t - [*P[racine][:2], z0], e))
        total[nom] = (esp, len(anc), sum(len(b[3]) // 3 for b in B[0]))
        faits[nom] = (m, esp, J)

    if q.an == 1932:
        E.zone = (40, 80, 88, 158)
        rue32(E, plante, bouquets, sol)
        print("plante : espèce, bouquets, triangles de bois", total)
        return E.fin(q.sortie)

    # points de végétation
    V = L[(L[:, 3] == 5) & (L[:, 0] > 34) & (L[:, 0] < 84) & (L[:, 1] > 94) & (L[:, 1] < 156)][:, :3]
    V = V[mur(V[:, :2], 0.55)]
    h = V[:, 2] - sol(V[:, :2])
    pourp = (V[:, 0] > 53.6) & (V[:, 1] > 131.8) & (V[:, 1] < 138.9) & (h < 8.0)
    bas = dans(MASSIF, V[:, :2]) & (h < 6.2) & (V[:, 0] > 50.8)
    H = V[(h > 2.6) & ~pourp & ~bas]
    H = np.vstack([H, V[(h > 1.7) & (h <= 2.6) & (np.hypot(V[:, 0] - 47.0, V[:, 1] - 124.53) < 4.5)]])  # érable rouge : branches basses
    # rideau retombant du premier arbre : presque jusqu'au sol, du côté de la chaussée
    ri = L[np.isin(L[:, 3], (4, 5)) & (np.hypot(L[:, 0] - 49.1, L[:, 1] - 138.85) < 2.6) & (L[:, 0] > 47.6) & (L[:, 0] < 51.2) & (L[:, 1] < 139.6)][:, :3]
    zr = ri[:, 2] - sol(ri[:, :2])
    H = np.vstack([H, ri[(zr > 1.3) & (zr <= 2.6)]])
    X, _ = voxel(H, 0.34)
    pieds, noms = [], []
    for nom, xy, esp, r in ARBRES:
        z0 = float(sol(xy)[0])
        k = H[(np.hypot(H[:, 0] - xy[0], H[:, 1] - xy[1]) < 3.0)]
        # tronc : colonne jusqu'au premier point du houppier, suivie d'après le LiDAR
        haut = 4.0 if esp != "rouge" else 3.0
        T = []
        c = np.array(xy, float)
        for z in np.arange(-0.15, haut, 0.4):
            s = L[(np.abs(L[:, 2] - z0 - z) < 0.3) & (np.hypot(L[:, 0] - c[0], L[:, 1] - c[1]) < 0.55) & (L[:, 3] != 2)]
            if z > 1 and len(s) > 4:
                c = 0.6 * c + 0.4 * np.median(s[:, :2], 0)
            T.append([c[0], c[1], z0 + z])
        pieds.append(np.array(T))
    deb = len(X)
    ech = []
    for T in pieds:
        ech.append(deb)
        deb += len(T)
    P = np.vstack([X, *pieds])
    P0 = P + 0
    P0[: len(X)] += R.normal(0, 0.06, X.shape)
    D, par, src = charpente(P0, ech)
    for i, (nom, xy, esp, r) in enumerate(ARBRES):
        if q.seul and nom not in q.seul:
            continue
        me = np.where((src == ech[i]) & np.isfinite(D) & (np.arange(len(P)) < len(X)))[0]
        me = me[np.hypot(P[me, 0] - xy[0], P[me, 1] - xy[1]) < 11]
        z0 = float(sol(xy)[0])
        pas, ret, eb = {"argente": (0.60, 1.1, 1.0), "rouge": (0.40, -0.35, 0.90), "tilleul": (0.46, 0.25, 1.0)}[esp]
        plante(nom, esp, P, par, me, ech[i], r, pas, z0, ret, eb, "ecorce_erable")
    if not q.seul or "K" in q.seul:  # pruniers pourpres : troncs multiples
        W = V[pourp & (h > 1.0)]
        X2, _ = voxel(W, 0.26)
        S = [np.array([[x, y, float(sol((x, y))[0]) + z] for z in np.arange(-0.1, 1.3, 0.3)]) for x, y in ((57.88, 134.70), (56.26, 135.42), (55.75, 136.9))]
        rac = [len(X2) + 5 * k for k in range(3)]
        P2 = np.vstack([X2, *S])
        D2, par2, src2 = charpente(P2 + R.normal(0, 0.03, P2.shape), rac)
        for k, r in enumerate((0.10, 0.085, 0.07)):
            me = np.where((src2 == rac[k]) & np.isfinite(D2) & (np.arange(len(P2)) < len(X2)))[0]
            if len(me) > 10:
                plante(f"K{k + 1}", "pourpre", P2, par2, me, rac[k], r, 0.43, float(S[k][0, 2]) + 0.1, 0.1, 0.98, "ecorce_prunier", 1.0)
    if not q.seul or "L" in q.seul:  # arbustes du massif, de l'îlot et haie du restaurant
        s4 = L[np.isin(L[:, 3], (1, 4)) & (L[:, 0] > 44) & (L[:, 0] < 66) & (L[:, 1] > 97) & (L[:, 1] < 149)][:, :3]
        z4 = s4[:, 2] - sol(s4[:, :2])
        s4 = s4[(z4 > 0.22) & (z4 < 1.9)]
        W = np.vstack([V[bas & ~pourp & (h > 0.3)], s4])
        W = W[mur(W[:, :2], 0.45)]
        hw = W[:, 2] - sol(W[:, :2])
        W = W[~dans(MASSIF, W[:, :2]) | (hw > 1.9) | dans(EST, W[:, :2]) | dans(OUEST, W[:, :2])]
        for nom, poly, pas, eb in (("massif", MASSIF, 0.50, 0.95), ("ilot", ILOT, 0.33, 0.95)):
            Z = W[dans(poly, W[:, :2])]
            if not len(Z):
                continue
            X3, _ = voxel(Z, 0.24)
            z = sol(X3[:, :2])
            f = X3[eclaircit(X3, 1.0, R.permutation(len(X3)))]
            if nom == "massif":  # un pied par plante, dans la terre et non sur le passage
                f = f[dans(EST, f[:, :2]) | dans(OUEST, f[:, :2])]
            f = np.stack([f[:, 0], f[:, 1], sol(f[:, :2])], 1)
            f = f[eclaircit(f, 0.85, np.arange(len(f)))]
            Pz = np.vstack([X3, f])
            rac = list(range(len(X3), len(Pz)))
            # un pied peut être loin du premier point : saut plus grand
            D3, par3, src3 = charpente(Pz, rac, 1.8, 1.4)
            for k in rac:
                me = np.where((src3 == k) & np.isfinite(D3) & (np.arange(len(Pz)) < len(X3)))[0]
                if len(me) > 3:
                    plante(f"{nom}_{k - len(X3)}", R.choice(["arbuste", "dore", "bas"], p=[0.5, 0.32, 0.18]), Pz, par3, me, k, 0.018, pas, float(Pz[k, 2]), -0.35, eb, "ecorce_prunier")
                    for _ in range(3):  # touffe au pied : feuillage bas vu sur les photos
                        a = R.uniform(0, 6.28)
                        M = orientation([math.cos(a), math.sin(a), R.uniform(0.5, 1.6)], R.uniform(0, 6.28))
                        E.niveaux("bouquet_pied", bouquets("arbuste")[int(R.integers(3))], M, Pz[k] + [0.12 * math.cos(a), 0.12 * math.sin(a), 0.02], eb * R.uniform(0.75, 1.1))
        haie(E, bouquets, sol, E.matiere("beton_lave", E.image("beton_lave", (c := gravillon())[0]), E.image("beton_lave_n", c[1]), rug=0.9))
        for poly, bord in ((EST, 0.35), (OUEST, 0.30)):  # couvert bas continu, vu sur les photos, trop bas pour le LiDAR : semis régulier
            g = np.stack(np.meshgrid(np.arange(48, 61, 0.56), np.arange(131, 150, 0.56)), -1).reshape(-1, 2) + R.uniform(-0.2, 0.2, (24 * 34, 2))[: len(np.arange(48, 61, 0.56)) * len(np.arange(131, 150, 0.56))]
            for x, y in g:
                d = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
                if d < bord:
                    continue
                esp = "bas" if (x < 53.9 and poly is EST) or (x > 57.6 and y < 135) or R.random() < 0.2 else str(R.choice(["arbuste", "dore"], p=[0.6, 0.4]))
                H1 = R.uniform(0.45, 0.95) if d < 0.8 else R.uniform(0.5, 1.45)
                if R.random() < 0.3:
                    continue
                o = np.array([x, y, float(sol((x, y))[0])])
                for k in range(4):
                    a = R.uniform(0, 6.28)
                    M = orientation([math.cos(a), math.sin(a), R.uniform(0.6, 2.2)], R.uniform(0, 6.28))
                    E.niveaux("bouquet_bas", bouquets(esp)[k % 3], M, o + [0, 0, 0.02 + 0.10 * k * H1], H1 * R.uniform(0.85, 1.15))
        zs0, terre = hauteur_sol(), hauteur_sol(noms=("sol_terre",))
        zs = lambda x, y: (lambda h: h if h == h else float(sol((x, y))[0]))(zs0(x, y))
        lignes = [EST, OUEST, ILOT]
        for poly in lignes:
            for a, b in zip(poly, np.roll(poly, -1, 0)):
                lg = float(np.linalg.norm(b - a))
                nn = np.array([-(b - a)[1], (b - a)[0]]) / lg
                if cv2.pointPolygonTest(poly, tuple(float(v) for v in (a + b) / 2 + nn * 0.1), False) < 0:
                    nn = -nn
                rue = poly is EST and min(a[1], b[1]) < 135 and max(a[1], b[1]) < 135.2
                for _ in range(int(lg * (9 if rue else 3.5))):  # herbe : surtout le long de la bordure sud du massif
                    p = a + (b - a) * R.random() + nn * (0.13 + abs(R.normal(0, 0.16)))
                    if not terre(*p) >= zs0(*p) - 0.03:  # seulement sur la terre, jamais sur la pierre
                        continue
                    E.niveaux("herbe", bouquets("herbe")[int(R.integers(3))], orientation([0, 0, 1], R.uniform(0, 6.28)), [*p, zs(*p) - 0.01], R.uniform(0.55, 1.1))
                for _ in range(int(lg * 4)):  # feuilles mortes poussées contre la bordure et sous les arbustes
                    p = a + (b - a) * R.random() + nn * R.normal(0.12, 0.26)
                    E.niveaux("feuilles_mortes", bouquets("mortes")[int(R.integers(3))], orientation([0, 0, 1], R.uniform(0, 6.28)), [*p, zs(*p)], R.uniform(0.7, 1.1))
    if not q.seul:
        for a, xy, rot, e in COPIES:
            m, esp, J = faits[a]
            z0, g = float(sol(xy)[0]), math.radians(rot)
            Mz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
            o = np.array([*xy, z0])
            E.niveaux(f"bois_{a}_place", m, Mz, o, e)
            for k, M, t, eb in J:
                E.niveaux(f"bouquet_{a}_place", bouquets(esp)[k], Mz @ M, o + Mz @ t * e, e * eb)
    gr = {}
    for k, v in total.items():
        c = gr.setdefault(k.split("_")[0], [v[0], 0, 0])
        c[1] += v[1]
        c[2] += v[2]
    print("plante : espèce, bouquets, triangles de bois", gr)
    E.fin(q.sortie)


if __name__ == "__main__":
    main()
