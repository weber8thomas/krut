"""Arbres, prunier pourpre et arbustes du tronçon témoin, silhouettes tirées du LiDAR -> build/rue/vegetation.glb

    nice -n 5 python pipeline/rue/vegetation.py [--sortie fichier.glb] [--seul A D ...]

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
from scipy.ndimage import label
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
HAIE = np.array([(45.5, 98), (45.5, 102.4), (63.2, 102.2), (64.5, 98)], "f4")

# ---------------------------------------------------------------- feuilles : jeux scannés, rotation (quarts de tour) pour mettre la pointe en haut
JEUX = {"010": 0, "027": 0, "028": 1, "015": 0, "024": 0, "009": 0, "014": 0, "029": 1, "017": 0}
# espèce : (jeux, longueur de feuille m, étroitesse, [(poids, couleur linéaire)], opposées, nombre par brin, revers)
ESPECES = {
    "argente": (("argent", "argent", "argent", "argent_or"), 0.080, 0.92, [(5, (0.150, 0.165, 0.030)), (4, (0.235, 0.225, 0.036)), (2.6, (0.38, 0.31, 0.046)), (1, (0.52, 0.38, 0.06))], True, 38, (0.27, 0.28, 0.17)),
    "rouge": (("028", "027", "010"), 0.062, 0.92, [(5, (0.50, 0.030, 0.050)), (3, (0.37, 0.020, 0.034)), (2, (0.58, 0.075, 0.075)), (0.6, (0.46, 0.13, 0.04))], True, 44, (0.46, 0.11, 0.10)),
    "tilleul": (("009", "024"), 0.066, 1.0, [(4, (0.165, 0.160, 0.034)), (3, (0.27, 0.20, 0.042)), (2, (0.29, 0.145, 0.042)), (1, (0.42, 0.29, 0.05))], False, 32, (0.23, 0.22, 0.11)),
    "pourpre": (("015", "024"), 0.060, 1.0, [(5, (0.075, 0.046, 0.046)), (3, (0.120, 0.076, 0.070)), (1.5, (0.160, 0.086, 0.052)), (0.6, (0.09, 0.09, 0.035))], False, 34, (0.14, 0.10, 0.10)),
    "arbuste": (("024", "009", "014"), 0.056, 1.0, [(5, (0.120, 0.148, 0.028)), (3, (0.195, 0.208, 0.036)), (1.5, (0.29, 0.27, 0.045))], False, 32, (0.16, 0.18, 0.08)),
    "bas": (("010", "024"), 0.080, 1.1, [(3, (0.21, 0.235, 0.040)), (4, (0.36, 0.34, 0.055)), (2, (0.50, 0.42, 0.065))], True, 22, (0.20, 0.22, 0.10)),
    "lierre": (("029", "017"), 0.062, 1.0, [(5, (0.050, 0.078, 0.022)), (3, (0.080, 0.110, 0.028)), (0.7, (0.17, 0.16, 0.04))], False, 40, (0.10, 0.13, 0.06)),
    "mortes": (("argent", "027", "028", "010"), 0.095, 1.0, [(4, (0.36, 0.28, 0.10)), (3, (0.23, 0.145, 0.065)), (3, (0.14, 0.088, 0.045)), (0.4, (0.24, 0.07, 0.045))], False, 6, (0.32, 0.25, 0.16)),
    "herbe": ((), 0.30, 1.0, [(4, (0.095, 0.150, 0.026)), (3, (0.150, 0.200, 0.038)), (1, (0.30, 0.27, 0.10))], False, 46, (0, 0, 0)),
}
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
        S.append((c, (o * m).astype("f4"), n))
    return S


def brins(esp, F):
    """Planche de 4 brins feuillus : couleur (avec opacité), normale, rugosité. Chaque feuille garde son inclinaison dans la normale."""
    jeux, lg, etr, tons, opp, nb, rev = ESPECES[esp]
    P = [f for j in jeux for f in F[j]]
    w = np.array([t[0] for t in tons], float)
    ppm = CELL / BRIN
    col, alp, nor = np.zeros((2 * CELL, 2 * CELL, 3), "f4"), np.zeros((2 * CELL, 2 * CELL), "f4"), np.zeros((2 * CELL, 2 * CELL, 3), "f4")
    for q in range(4):
        C, A, N = np.zeros((CELL, CELL, 3), "f4"), np.zeros((CELL, CELL), "f4"), np.zeros((CELL, CELL, 3), "f4")
        N[..., 2] = 1
        x0 = CELL / 2
        courbe = R.uniform(-0.18, 0.18)
        tige = lambda t: (x0 + courbe * CELL * t * t, CELL * (1 - 0.86 * t))
        T, cotes_ = [], []
        for k in range(5):  # rameaux secondaires
            t, a = 0.14 + 0.13 * k + R.uniform(-0.03, 0.03), (1 if k % 2 else -1) * math.radians(R.uniform(38, 58))
            p, l2 = tige(t), CELL * R.uniform(0.20, 0.32) * (1 - 0.6 * t)
            cotes_.append((p, (p[0] + math.sin(a) * l2, p[1] - math.cos(a) * l2), a))
        for i in range(nb):
            t = 0.10 + 0.88 * (i // 2 * 2 if opp else i) / max(nb - 1, 1)
            cote = 1 if i % 2 else -1
            a = cote * R.uniform(38, 78) * (1 - 0.55 * t) + R.normal(0, 12) if i < nb - 1 else R.normal(0, 14)
            T.append((tige(min(t, 0.98)), a, R.random(), t))
            if i % 2 and i > 1:  # une feuille sur deux portée par un rameau secondaire
                p, e, b = cotes_[(i // 2) % 5]
                u = R.uniform(0.35, 1.0)
                T[-1] = ((p[0] + (e[0] - p[0]) * u, p[1] + (e[1] - p[1]) * u), math.degrees(b) + (R.choice([-1, 1]) * R.uniform(20, 65) if u < 0.9 else 0), R.random(), t)
        nappe, herbe = esp in ("lierre", "mortes"), esp == "herbe"
        if nappe:
            T = [((R.uniform(0.17, 0.83) * CELL, R.uniform(0.17, 0.83) * CELL), R.uniform(0, 360) if esp == "mortes" else R.normal(0, 60), R.random(), 0.4) for _ in range(nb)]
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
                    trait(q0[e], q0[e + 1], max(1, round(7 * (1 - t[e]) ** 0.7)), ton * (0.45 + 0.65 * t[e]))
        for k in range(0 if nappe or herbe else 12):
            trait(tige(k / 12), tige((k + 1) / 12), 4 if k < 7 else 3, bois)
        for p, e, _ in [] if nappe or herbe else cotes_:
            trait(p, e, 2, bois)
        for (bx, by), a, prof, t in sorted([] if herbe else T, key=lambda v: v[2]):
            c, o, n = P[R.integers(len(P))]
            h, l = o.shape
            ech = lg * ppm * R.uniform(0.72, 1.18) * (0.75 + 0.25 * math.sin(math.pi * min(t + 0.15, 1))) / h * (1.28 if jeux[0] in ("010", "028", "argent") else 1.0)
            fx, fy = ech * etr * R.uniform(0.55, 1.0) * R.choice([-1, 1]), ech * R.uniform(0.72, 1.0)
            r = math.radians(a)
            if nappe:
                fx, fy = fx * 1.1, fy * 1.1
            M = np.array([[fx * math.cos(r), -fy * math.sin(r)], [fx * math.sin(r), fy * math.cos(r)]])
            W = np.hstack([M, (np.array([bx, by]) - M @ np.array([l / 2, h - 2]))[:, None]]).astype("f4")
            g = c / max(float((c.max(-1) * o).sum() / o.sum()), 1e-3)
            dessous = R.random() < 0.18
            ton = np.array(rev if dessous else tons[R.choice(len(tons), p=w / w.sum())][1])
            lum = g.max(-1, keepdims=True)
            k = ton * (0.72 * lum + 0.28 * g / np.maximum(g.mean((0, 1), keepdims=True), 1e-3) * 0.8) * R.uniform(0.82, 1.18)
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
            C = C * (1 - 0.45 * ombre)
            C = C * (1 - m) + kk * m
            N = N * (1 - m) + nn * m
            A = np.maximum(A, m[..., 0])
        C, A, N = C.astype("f4"), A, N.astype("f4")
        # couleur étendue sous le bord transparent, pour des contours sans liseré
        f, s = C * A[..., None], A.copy()
        for e in (2, 5, 14, 60):
            b, d = cv2.GaussianBlur(C * A[..., None], (0, 0), e), cv2.GaussianBlur(A, (0, 0), e)
            u = np.clip(1 - s, 0, 1)[..., None]
            f += u * b / np.maximum(d, 1e-4)[..., None]
            s = np.clip(s + (d > 1e-3), 0, 1)
        A[:3] = A[:, :3] = A[:, -3:] = 0
        z = np.s_[q // 2 * CELL:(q // 2 + 1) * CELL, q % 2 * CELL:(q % 2 + 1) * CELL]
        col[z], alp[z], nor[z] = f, A, N
    rgba = np.dstack([srgb(col), alp])
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    return rgba, nor * 0.5 + 0.5


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def bouquet(graine, n=26, lg=0.9, ecart=0.2, larg=1.0, segs=2, serre=1.0):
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
        c, i0 = r.integers(4), len(P)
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


def touffe(graine, esp, n):
    """Touffe d'herbe (cartes debout), jonchée (cartes au sol) ou plaque de lierre (cartes contre l'écorce, +z vers l'extérieur)."""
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
            pl = 0.05 if esp == "mortes" else 0.35
            x = unit(x + [0, 0, r.normal(0, pl)])
            y = unit(np.cross([0, 0, 1.0], x) + [0, 0, r.normal(0, pl)])
            h = l = 0.40 if esp == "mortes" else 0.30
            o = np.array([*r.uniform(-0.30, 0.30, 2) * (1 if esp == "mortes" else 0.35), 0.012 + 0.004 * k if esp == "mortes" else 0.015 + 0.02 * k]) - x * l / 2 - y * h / 2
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


def hauteur_sol(x0=44, x1=62, y0=100, y1=152, noms=("sol_", "bordure")):
    """Altitude du sol modélisé par le lot sol (la face la plus haute à la verticale) ; à défaut, sol LiDAR."""
    f = ROOT / "build" / "rue" / "sol.glb"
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
        pres = math.hypot(max(44 - x, 0, x - 72), max(98 - y, 0, y - 152), max(z - 5.6, 0))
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sortie", type=Path, default=ROOT / "build" / "rue" / "vegetation.glb")
    p.add_argument("--seul", nargs="*")
    q = p.parse_args()
    L = np.load(ROOT / "data/work/calage/lidar.npy")
    G = L[L[:, 3] == 2][:, :3]
    ts = cKDTree(G[:, :2])
    sol = lambda xy: np.median(G[ts.query(np.atleast_2d(xy), 8)[1], 2], 1)
    E = Ecrit()
    F = {j: feuilles(j, r) for j, r in JEUX.items()}
    F["argent"], F["argent_or"] = decoupe(F["010"]), decoupe(F["027"], 2.2)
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
            c, n = brins(esp, F)
            m = E.matiere(f"feuillage_{esp}", E.image(f"feuillage_{esp}", c, True), E.image(f"feuillage_{esp}_n", n), feuille=True, rug=0.78)
            b = eco["ecorce_prunier" if esp in ("pourpre", "arbuste", "bas") else "ecorce_erable"]
            BQ[esp] = []
            if esp in ("lierre", "mortes", "herbe"):
                D = {"lierre": (5, 3, 2), "mortes": (4, 4, 2), "herbe": (7, 4, 2)}[esp]
                for k in range(3):
                    BQ[esp].append([(E.maille(f"{esp}_{k}_lod{v}", [(*touffe(10 * k + 3, esp, D[v]), m)]), d) for v, d in ((0, 9), (1, 1000 if esp == "lierre" else 50))])
                return BQ[esp]
            petit = esp in ("arbuste", "pourpre", "bas")
            lg, ec, sr = (0.95, 0.20, 0.8) if esp == "argente" else (0.52, 0.16, 1.0) if petit else (0.68, 0.20, 0.85)
            n0 = {"argente": 24, "rouge": 20, "tilleul": 20}.get(esp, 15)
            for k in range(3):
                g = 10 * k + len(esp)
                f, C = bouquet(g, n0, lg, ec, 0.92 if petit else 1.0, 2, sr)
                z = np.linspace(-0.08, lg * 0.85, 4)
                ax = lambda z: np.stack([0.02 * np.sin(5 * z) * (z > 0), 0.02 * np.cos(4 * z) - 0.02, z], 1)
                L0 = [(*f, m), (*tube(ax(z), np.linspace(0.0065, 0.0022, 4), 3), b)]
                for c in C[1::3]:  # rameaux qui portent les cartes
                    L0.append((*tube(np.stack([ax(np.array([max(c[2] - 0.12, -0.05)]))[0], c]), np.array([0.0035, 0.002]), 3), b))
                q = [(m, L0[:1])] + [(b, L0[1:])]
                L0 = []
                for mt, l in q:
                    dec = np.cumsum([0] + [len(a[0]) for a in l])
                    L0.append((*(np.vstack([a[v] for a in l]) for v in range(3)), np.concatenate([a[3] + d for a, d in zip(l, dec)]), mt))
                f1, _ = bouquet(g + 1, round(n0 * 0.46), lg, ec, 1.42, 1, sr)
                BQ[esp].append([(E.maille(f"bouquet_{esp}_{k}_lod0", L0), 8), (E.maille(f"bouquet_{esp}_{k}_lod1", [(*f1, m)]), 1000)])
        return BQ[esp]

    # points de végétation
    V = L[(L[:, 3] == 5) & (L[:, 0] > 34) & (L[:, 0] < 84) & (L[:, 1] > 94) & (L[:, 1] < 156)][:, :3]
    V = V[mur(V[:, :2], 0.55)]
    h = V[:, 2] - sol(V[:, :2])
    pourp = (V[:, 0] > 53.6) & (V[:, 1] > 131.8) & (V[:, 1] < 138.9) & (h < 8.0)
    bas = dans(MASSIF, V[:, :2]) & (h < 6.2) & (V[:, 0] > 50.8)
    H = V[(h > 2.6) & ~pourp & ~bas]
    # rideau retombant de l'arbre au lierre : presque jusqu'au sol, du côté de la chaussée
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
        for v, (b, d) in enumerate(zip(B, (16, 32, 1000) if esp != "arbuste" else (9, 20, 1000))):
            b = b or B[0][:1]
            n = np.cumsum([0] + [len(a[0]) for a in b])
            m.append((E.maille(f"bois_{nom}_lod{v}", [(np.vstack([a[0] for a in b]) - [*P[racine][:2], z0], np.vstack([a[1] for a in b]), np.vstack([a[2] for a in b]),
                                                np.concatenate([a[3] + k for a, k in zip(b, n)]), eco[ecorce])]), d))
        E.niveaux(f"bois_{nom}", m, np.eye(3), [*P[racine][:2], z0])
        if nom == "A":  # lierre du tronc et des charpentières, vu sur la photo
            for a in np.where((rad > 0.085) & (Q[:, 2] - z0 < 7.5) & (Q[:, 2] - z0 > -0.1) & (np.arange(len(Q)) != racine))[0]:
                if par[a] < 0:
                    continue
                d = Q[a] - Q[par[a]]
                for _ in range(max(1, int(np.linalg.norm(d) * 34 * (1.0 if Q[a, 2] - z0 < 3.5 else 0.6)))):
                    t, az = R.random(), R.uniform(0, 6.28)
                    T = orientation(d, 0)
                    e = T[:, 0] * math.cos(az) + T[:, 1] * math.sin(az)
                    E.niveaux("lierre", bouquets("lierre")[int(R.integers(3))], orientation(e, R.uniform(0, 6.28)), Q[par[a]] + d * t + e * (rad[a] + R.uniform(-0.01, 0.05)), R.uniform(0.75, 1.15))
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
            E.niveaux(f"bouquet_{nom}", bouquets(esp)[k], M, t, e)
            J.append((k, M, t - [*P[racine][:2], z0], e))
        total[nom] = (esp, len(anc), sum(len(b[3]) // 3 for b in B[0]))
        faits[nom] = (m, esp, J)

    for i, (nom, xy, esp, r) in enumerate(ARBRES):
        if q.seul and nom not in q.seul:
            continue
        me = np.where((src == ech[i]) & np.isfinite(D) & (np.arange(len(P)) < len(X)))[0]
        me = me[np.hypot(P[me, 0] - xy[0], P[me, 1] - xy[1]) < 11]
        z0 = float(sol(xy)[0])
        pas, ret, eb = {"argente": (0.60, 1.1, 1.0), "rouge": (0.47, -0.35, 0.90), "tilleul": (0.46, 0.25, 1.0)}[esp]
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
        for nom, poly, pas, eb in (("massif", MASSIF, 0.50, 0.95), ("ilot", ILOT, 0.33, 0.95), ("haie", HAIE, 0.30, 0.72)):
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
                    plante(f"{nom}_{k - len(X3)}", "arbuste", Pz, par3, me, k, 0.018, pas, float(Pz[k, 2]), -0.35, eb, "ecorce_prunier")
                    for _ in range(3 if nom != "haie" else 2):  # touffe au pied : feuillage bas vu sur les photos
                        a = R.uniform(0, 6.28)
                        M = orientation([math.cos(a), math.sin(a), R.uniform(0.5, 1.6)], R.uniform(0, 6.28))
                        E.niveaux("bouquet_pied", bouquets("arbuste")[int(R.integers(3))], M, Pz[k] + [0.12 * math.cos(a), 0.12 * math.sin(a), 0.02], eb * R.uniform(0.75, 1.1))
        for poly, bord in ((EST, 0.35), (OUEST, 0.30)):  # couvert bas continu, vu sur les photos, trop bas pour le LiDAR : semis régulier
            g = np.stack(np.meshgrid(np.arange(48, 61, 0.56), np.arange(131, 150, 0.56)), -1).reshape(-1, 2) + R.uniform(-0.2, 0.2, (24 * 34, 2))[: len(np.arange(48, 61, 0.56)) * len(np.arange(131, 150, 0.56))]
            for x, y in g:
                d = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
                if d < bord:
                    continue
                esp = "bas" if (x < 53.9 and poly is EST) or (x > 57.6 and y < 135) or R.random() < 0.2 else "arbuste"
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
