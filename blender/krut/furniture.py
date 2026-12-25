"""Mobilier de rue : lampadaires, bancs, vélos, terrasses, fontaines, garde-corps...

    build(m, polygon, epoch, lod=0)              ajoute tout le mobilier au maillage
    instances(polygon, epoch, lod=0)             -> (modèles, placements), pour l'instanciation dans le site

Un modèle est un Mesh posé à l'origine : X vers la droite, Y vers l'avant (le côté qu'il regarde), Z vers le haut.
Les positions viennent de data/work/ground/mobilier.npz (pipeline/ground_data.py mobilier).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from . import ground
from .mesh import Mesh
from .trees import hedge, leaves_ball, stamp, tube

WORK = Path(__file__).resolve().parents[2] / "data" / "work" / "ground"
X, Y, Z = np.eye(3)
FONTE, GRIS, ACIER, BOIS = "#26302b", "#7f8588", "#a9adb0", "#8a6846"


# ---------------------------------------------------------------- formes simples

def lathe(m, prof, mat, tint, sides=12, at=(0, 0, 0), smooth=True):
    """Solide de révolution, profil [(rayon, z), ...] de bas en haut."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    c, s = np.cos(a), np.sin(a)
    r, z = np.array([p[0] for p in prof]), np.array([p[1] for p in prof])
    P = np.stack([np.outer(r, c) + at[0], np.outer(r, s) + at[1], np.repeat(z[:, None], sides + 1, 1) + at[2]], -1)
    d = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]
    uv = np.stack(np.broadcast_arrays((a * max(r.max(), 0.02))[None], d[:, None]), -1)
    dr, dz = np.diff(r), np.diff(z)
    ln = np.maximum(np.hypot(dr, dz), 1e-9)
    N = np.stack([np.outer(dz / ln, c), np.outer(dz / ln, s), np.repeat((-dr / ln)[:, None], sides + 1, 1)], -1)
    for k in range(len(prof) - 1):
        if ln[k] < 1e-6:
            continue
        i = np.arange(sides)
        q = np.stack([P[k, i], P[k, i + 1], P[k + 1, i + 1], P[k + 1, i]], 1)
        u = np.stack([uv[k, i], uv[k, i + 1], uv[k + 1, i + 1], uv[k + 1, i]], 1)
        n = np.stack([N[k, i], N[k, i + 1], N[k, i + 1], N[k, i]], 1)
        t = [0, 1, 2, 0, 2, 3]
        m.tris(q[:, t].reshape(-1, 3, 3), u[:, t].reshape(-1, 3, 2), mat, tint, n=n[:, t].reshape(-1, 3, 3) if smooth else None)


def rod(m, a, b, r, mat, tint, sides=6, r1=None):
    tube(m, np.array([a, b], "f8"), np.array([r, r if r1 is None else r1]), sides, mat, tint)


def pipe(m, pts, r, mat, tint, sides=6):
    tube(m, np.asarray(pts, "f8"), np.full(len(pts), float(r)), sides, mat, tint)


def arc(c, r, a0, a1, n, u=X, v=Z):
    return [np.asarray(c, "f8") + u * r * math.cos(t) + v * r * math.sin(t) for t in np.linspace(math.radians(a0), math.radians(a1), n + 1)]


def bar(m, c, size, mat, tint, skip=""):
    """Boîte centrée en x, y, posée à la cote c[2]."""
    w, d, h = size
    m.box((c[0] - w / 2, c[1] - d / 2, c[2]), X * w, Y * d, Z * h, mat, tint, skip=skip)


def disc(m, c, r, mat, tint, sides=16, normal=Y):
    u = np.cross(Z, normal) if abs(normal[2]) < 0.9 else X
    v = np.cross(normal, u)
    m.poly([np.asarray(c, "f8") + (u * math.cos(a) + v * math.sin(a)) * r for a in np.linspace(0, 2 * np.pi, sides, endpoint=False)], mat, tint, lm=False)


# ---------------------------------------------------------------- éclairage

def mat_routier(m, lod, h=8.0):
    """Mât gris à crosse courbe, vu dans les rues larges."""
    s = (10, 6, 4)[lod]
    lathe(m, [(0.11, 0), (0.11, 0.9), (0.085, 1.0), (0.05, h - 1.2)], "metal_peint", GRIS, s)
    if lod == 0:
        lathe(m, [(0.16, 0), (0.16, 0.03), (0.11, 0.03)], "metal_peint", GRIS, s)
        bar(m, (0, 0.108, 0.45), (0.09, 0.012, 0.3), "metal_peint", "#6f7578")
    c = arc((0, 1.25, h - 1.2), 1.25, 180, 95, (6, 3, 2)[lod], u=Y)
    pipe(m, c, 0.035, "metal_peint", GRIS, s if lod else 6)
    e = c[-1]
    m.box((e[0] - 0.14, e[1] - 0.05, e[2] - 0.05), X * 0.28, Y * 0.62 + Z * 0.02, Z * 0.09, "metal_peint", "#8d9396")
    m.box((e[0] - 0.11, e[1] + 0.04, e[2] - 0.06), X * 0.22, Y * 0.48 + Z * 0.015, Z * 0.012, "verre", "#e8ecec")


def lanterne(m, c, lod, tint=FONTE, w=0.30, h=0.46):
    """Lanterne à quatre pans posée en c (bas) : verre, montants, chapeau."""
    c = np.asarray(c, "f8")
    a, b = w * 0.30, w * 0.5
    k = [np.array([x * a, y * a, 0]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    t = [np.array([x * b, y * b, h]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        j = (i + 1) % 4
        m.quad(c + k[i], c + k[j], c + t[j], c + t[i], "verre", "#f3efdc")
        if lod == 0:
            rod(m, c + k[i], c + t[i], 0.009, "fer_forge", tint, 4)
        m.quad(c + t[i] * (1.12, 1.12, 1), c + t[j] * (1.12, 1.12, 1), c + t[j] * (0.3, 0.3, 1) + Z * h * 0.34, c + t[i] * (0.3, 0.3, 1) + Z * h * 0.34, "metal_peint", tint)
    m.poly([c + q for q in k[::-1]], "metal_peint", tint, lm=False)
    if lod == 0:
        lathe(m, [(0.05, h * 1.34), (0.055, h * 1.46), (0.02, h * 1.5), (0.028, h * 1.58), (0, h * 1.66)], "metal_peint", tint, 8, at=c)
        m.poly([c + q * (1.12, 1.12, 1) for q in t][::-1], "metal_peint", tint, lm=False)


def reverbere_gaz(m, lod, h=3.3):
    """Candélabre à gaz en fonte, colonne cannelée, barre d'échelle et lanterne carrée."""
    s = (12, 8, 4)[lod]
    lathe(m, [(0.19, 0), (0.19, 0.12), (0.15, 0.16), (0.14, 0.55), (0.16, 0.6), (0.10, 0.7), (0.062, 0.95), (0.075, 1.0), (0.055, 1.05), (0.040, h - 0.35), (0.06, h - 0.3), (0.03, h - 0.2), (0.05, h)]
          if lod < 2 else [(0.17, 0), (0.12, 0.6), (0.05, 0.9), (0.04, h)], "metal_peint", FONTE, s)
    if lod == 0:
        rod(m, (-0.32, 0, h - 0.42), (0.32, 0, h - 0.42), 0.014, "metal_peint", FONTE, 6)
        for x in (-0.33, 0.33):
            lathe(m, [(0, -0.03), (0.026, 0), (0, 0.03)], "metal_peint", FONTE, 6, at=(x, 0, h - 0.42))
        for a in range(4):
            u = np.array([math.cos(a * math.pi / 2 + math.pi / 4), math.sin(a * math.pi / 2 + math.pi / 4), 0])
            pipe(m, [Z * (h - 0.05) + u * 0.02, Z * (h + 0.01) + u * 0.09, Z * (h + 0.09) + u * 0.12], 0.01, "metal_peint", FONTE, 4)
    lanterne(m, (0, 0, h + 0.08), lod, w=0.40, h=0.52)


def candelabre_pont(m, lod, h=3.75):
    """Candélabre du pont Sainte-Madeleine (photos de 1907 et 1968) : socle ajouré, fût cannelé, croisillon à volutes, grande lanterne couronnée."""
    s = (10, 6, 4)[lod]
    bar(m, (0, 0, 0), (0.46, 0.46, 0.14), "gres_taille", "#a5897a", "z")
    lathe(m, [(0.17, 0.14), (0.17, 0.24), (0.13, 0.3), (0.13, 0.95), (0.18, 1.0), (0.18, 1.08), (0.11, 1.16), (0.085, 1.3), (0.06, h - 0.75), (0.1, h - 0.7), (0.06, h - 0.62), (0.05, h - 0.12), (0.1, h)]
          if lod < 2 else [(0.17, 0.14), (0.15, 1.08), (0.06, 1.4), (0.05, h)], "metal_peint", FONTE, s)
    for a in range(4 if lod < 2 else 0):
        u = np.array([math.cos(a * math.pi / 2), math.sin(a * math.pi / 2), 0])
        pipe(m, arc(u * 0.2 + Z * (h - 0.42), 0.13, 180, -90, (9, 4)[lod], u=u), 0.014, "metal_peint", FONTE, (5, 3)[lod])  # volutes du croisillon
        if lod == 0:
            pipe(m, arc(u * 0.12 + Z * 0.62, 0.32, -90, 90, 7, u=u * 0.5), 0.018, "metal_peint", FONTE, 4)  # consoles du socle
            pipe(m, [Z * (h - 0.02) + u * 0.05, Z * (h + 0.06) + u * 0.14, Z * (h + 0.16) + u * 0.15], 0.012, "metal_peint", FONTE, 4)
    lanterne(m, (0, 0, h + 0.05), lod, w=0.5, h=0.62)


def applique_gaz(m, lod):
    """Lanterne à gaz sur console, contre un mur : origine au mur, 3,4 m de haut."""
    z = 3.4
    if lod < 2:
        pipe(m, [(0, 0, z - 0.45), (0, 0.18, z - 0.42), (0, 0.42, z - 0.22), (0, 0.62, z - 0.02)], 0.016, "fer_forge", FONTE, 5)
        pipe(m, [(0, 0, z), (0, 0.62, z)], 0.014, "fer_forge", FONTE, 5)
        bar(m, (0, 0.015, z - 0.55), (0.07, 0.03, 0.65), "fer_forge", FONTE)
    lanterne(m, (0, 0.62, z + 0.02), lod, w=0.36, h=0.46)


def reverbere_1932(m, lod, h=5.6):
    """Mât de fonte et acier, crosse courte et réflecteur émaillé : éclairage électrique d'entre-deux-guerres."""
    s = (10, 7, 4)[lod]
    lathe(m, [(0.17, 0), (0.17, 0.1), (0.13, 0.15), (0.12, 0.95), (0.14, 1.0), (0.08, 1.12), (0.045, h)], "metal_peint", "#4a5450", s)
    c = [np.array(q) for q in ((0, 0, h - 0.05), (0, 0.08, h + 0.32), (0, 0.42, h + 0.52), (0, 0.85, h + 0.45), (0, 0.95, h + 0.28))]
    pipe(m, c, 0.022, "metal_peint", "#4a5450", 5)
    e = c[-1]
    lathe(m, [(0.17, -0.19), (0.24, -0.15), (0.20, -0.08), (0.06, 0.0), (0.03, 0.05)], "metal_peint", "#d8dad6", (12, 8, 6)[lod], at=e)
    lathe(m, [(0, -0.31), (0.08, -0.28), (0.12, -0.21), (0.10, -0.14)], "verre", "#fbf6e6", (10, 7, 4)[lod], at=e)


def reverbere_anneau(m, lod, h=6.3, r=0.5):
    """Mât fin portant un grand anneau vertical, la lampe pendue au centre. Mesuré sur trois photos de la rue des Bouchers (1930, 1941, 1942).

    L'anneau est dans le plan X-Z du modèle, donc parallèle à la rue.
    """
    t, s = "#39413e", (10, 6, 4)[lod]
    bas = h - r
    lathe(m, [(0.14, 0), (0.14, 0.08), (0.10, 0.13), (0.09, 0.95), (0.105, 1.0), (0.05, 1.12), (0.034, bas - 0.36), (0.052, bas - 0.32), (0.052, bas - 0.08), (0.03, bas)]
          if lod < 2 else [(0.12, 0), (0.09, 1.0), (0.035, 1.2), (0.035, bas)], "metal_peint", t, s)
    pipe(m, arc((0, 0, h), r, -90, 270, (32, 18, 10)[lod]), 0.024, "metal_peint", t, (6, 4, 3)[lod])
    lathe(m, [(0.17, 0.02), (0.165, 0.05), (0.06, 0.10), (0.05, 0.16), (0.055, 0.32), (0.022, 0.38), (0.018, r)], "metal_peint", t, (14, 8, 5)[lod], at=(0, 0, h))
    lathe(m, [(0, -0.17), (0.06, -0.15), (0.095, -0.08), (0.09, 0.0), (0.05, 0.03)], "verre", "#fbf6e6", (12, 8, 5)[lod], at=(0, 0, h))
    if lod == 0:
        lathe(m, [(0.05, 0.03), (0.17, 0.02)], "metal_peint", "#d8dad6", 14, at=(0, 0, h))  # dessous émaillé du réflecteur


def applique_moderne(m, lod):
    z = 6.2
    pipe(m, [(0, 0, z), (0, 0.55, z + 0.18), (0, 1.0, z + 0.22)], 0.024, "metal_peint", GRIS, (6, 4, 3)[lod])
    m.box((-0.12, 0.85, z + 0.16), X * 0.24, Y * 0.55, Z * 0.09, "metal_peint", "#8d9396")
    m.box((-0.1, 0.9, z + 0.148), X * 0.2, Y * 0.42, Z * 0.01, "verre", "#e8ecec")
    if lod == 0:
        bar(m, (0, 0.02, z - 0.12), (0.1, 0.04, 0.26), "metal_peint", GRIS)


def mat_1978(m, lod, h=8.0):
    s = (8, 6, 4)[lod]
    lathe(m, [(0.09, 0), (0.09, 1.1), (0.065, 1.2), (0.045, h)], "metal", "#b5b9ba", s)
    pipe(m, arc((0, 0.7, h - 0.02), 0.7, 180, 100, 4 if lod == 0 else 2, u=Y), 0.03, "metal", "#b5b9ba", 5)
    e = np.array([0, 0.58, h + 0.67])
    m.box(e - X * 0.13, X * 0.26, Y * 0.72 + Z * 0.05, Z * 0.13, "metal_peint", "#c3c6c4")
    lathe(m, [(0, -0.13), (0.09, -0.08), (0.11, 0.0)], "verre", "#efeee6", 8, at=e + Y * 0.4 + Z * 0.03)


# ---------------------------------------------------------------- mobilier d'aujourd'hui

def potelet(m, lod):
    lathe(m, [(0.045, 0), (0.045, 0.80), (0.052, 0.805), (0.052, 0.93), (0.045, 0.935), (0.045, 1.04), (0.052, 1.06), (0.03, 1.10), (0, 1.11)] if lod < 2 else [(0.045, 0), (0.045, 1.1), (0, 1.1)],
          "metal_peint", "#6b7276", (10, 6, 4)[lod])
    if lod == 0:
        lathe(m, [(0.0525, 0.835), (0.0525, 0.90)], "metal_peint", "#e4e4e0", 10)


def borne_beton(m, lod):
    lathe(m, [(0.17, 0), (0.17, 0.62), (0.13, 0.70), (0, 0.72)], "beton", "#9a958d", (14, 8, 5)[lod])


def borne_pierre(m, lod):
    """Chasse-roue de grès au coin des rues et des porches."""
    lathe(m, [(0.21, 0), (0.19, 0.28), (0.15, 0.52), (0.09, 0.62), (0, 0.65)], "gres_taille", "#a08474", (12, 7, 5)[lod])


def banc(m, lod):
    """Banc à dossier, lattes de bois sur piètements d'acier ; on s'assoit face à Y."""
    L = 1.9
    for x in (-0.72, 0.72):
        if lod < 2:
            pipe(m, [(x, 0.24, 0), (x, 0.2, 0.42), (x, -0.2, 0.40), (x, -0.36, 0.86)], 0.022, "metal_peint", "#3c4245", 5)
            pipe(m, [(x, -0.28, 0), (x, -0.2, 0.40)], 0.022, "metal_peint", "#3c4245", 5)
    if lod < 2:
        n = 5 if lod == 0 else 2
        w = 0.44 / n
        for k in range(n):
            m.box((-L / 2, -0.2 + k * w, 0.425), X * L, Y * (w - 0.012), Z * 0.03, "bois_brut", BOIS)
        for k in range(3 if lod == 0 else 1):
            z = 0.55 + k * 0.115
            m.box((-L / 2, -0.262 - k * 0.04, z), X * L, Y * 0.028, -Y * 0.035 + Z * (0.095 if lod == 0 else 0.33), "bois_brut", BOIS)
    else:
        m.box((-L / 2, -0.2, 0.40), X * L, Y * 0.42, Z * 0.05, "bois_brut", BOIS)
        m.box((-L / 2, -0.3, 0.5), X * L, Y * 0.03, Z * 0.36, "bois_brut", BOIS)


def banc_ancien(m, lod):
    """Banc public d'autrefois : pieds de fonte, lattes peintes."""
    L = 2.0
    for x in (-0.75, 0.75):
        pipe(m, [(x, 0.25, 0), (x, 0.2, 0.2), (x, 0.24, 0.42), (x, -0.18, 0.40), (x, -0.30, 0.82)], 0.024, "fer_forge", FONTE, 5 if lod == 0 else 3)
        pipe(m, [(x, -0.34, 0), (x, -0.22, 0.22), (x, -0.18, 0.40)], 0.024, "fer_forge", FONTE, 5 if lod == 0 else 3)
    n = (4, 2, 1)[lod]
    for k in range(n):
        m.box((-L / 2, -0.16 + k * 0.42 / n, 0.425), X * L, Y * (0.42 / n - 0.015), Z * 0.035, "bois_peint", "#56664f")
    for k in range((3, 1, 1)[lod]):
        m.box((-L / 2, -0.235 - k * 0.03, 0.54 + k * 0.105), X * L, Y * 0.03, Z * (0.09, 0.3, 0.3)[lod], "bois_peint", "#56664f")


def arceau(m, lod):
    """Arceau à vélos, dans le plan YZ."""
    if lod == 2:
        m.box((-0.02, -0.38, 0), X * 0.04, Y * 0.76, Z * 0.76, "metal", ACIER, skip="z")
        return
    c = [(0, -0.38, 0), (0, -0.38, 0.62), (0, -0.33, 0.73), (0, -0.22, 0.78), (0, 0.22, 0.78), (0, 0.33, 0.73), (0, 0.38, 0.62), (0, 0.38, 0)]
    pipe(m, c, 0.024, "metal", ACIER, (7, 4)[lod])


def wheel(m, c, r, lod, spokes=10):
    n = (18, 10, 8)[lod]
    ring = [np.array(c) + Y * r * math.cos(a) + Z * r * math.sin(a) for a in np.linspace(0, 2 * np.pi, n + 1)]
    pipe(m, ring, 0.018, "metal_peint", "#1f2021", (5, 3, 3)[lod])
    if lod == 0:
        for k in range(spokes):
            a = 2 * np.pi * k / spokes
            e = np.array(c) + Y * (r - 0.01) * math.cos(a) + Z * (r - 0.01) * math.sin(a)
            rod(m, np.array(c) + X * (0.02 if k % 2 else -0.02), e, 0.0035, "metal", ACIER, 3)
        rod(m, np.array(c) - X * 0.05, np.array(c) + X * 0.05, 0.02, "metal", ACIER, 6)


def velo(m, lod, tint="#2f5d8a", dame=False, panier=False):
    """Vélo de ville le long de Y, roue avant vers +Y."""
    r = 0.34
    A, V = np.array([0, -0.52, r]), np.array([0, 0.54, r])
    if lod == 2:
        for c in (A, V):
            wheel(m, c, r, 2, 0)
        rod(m, A + Z * 0.12, V + Z * 0.4, 0.03, "metal_peint", tint, 3)
        return
    wheel(m, A, r, lod)
    wheel(m, V, r, lod)
    P, S, D = np.array([0, -0.08, 0.29]), np.array([0, -0.24, 0.80]), np.array([0, 0.36, 0.86])
    F = D - Z * 0.16 + Y * 0.045
    s = (6, 4)[lod]
    for a, b, q in ((P, S, 0.016), (P, F, 0.019), (P + Z * 0.16 - Y * 0.05 if dame else S - Z * 0.05, F + Z * 0.08, 0.017), (D + Z * 0.03, F, 0.018), (S, S + Z * 0.12 - Y * 0.035, 0.013), (D, D + Z * 0.14 - Y * 0.04, 0.013)):
        rod(m, a, b, q, "metal_peint", tint, s)
    for x in (-0.055, 0.055):
        rod(m, F + X * x * 0.5, V + X * x, 0.011, "metal_peint", tint, 4)
        if lod == 0:
            rod(m, P + X * x * 0.6, A + X * x, 0.009, "metal_peint", tint, 4)
            rod(m, S + X * x * 0.4 - Z * 0.08, A + X * x, 0.008, "metal_peint", tint, 4)
    g = D + Z * 0.14 - Y * 0.04
    pipe(m, [g + X * x + Y * y for x, y in ((-0.29, -0.16), (-0.24, -0.02), (0, 0.03), (0.24, -0.02), (0.29, -0.16))], 0.012, "metal", ACIER, s)
    m.box(S + Z * 0.115 - Y * 0.17 - X * 0.065, X * 0.13, Y * 0.25 + Z * 0.01, Z * 0.05, "tissu", "#1d1c1b")
    if lod == 0:
        lathe_x(m, P, 0.085, 0.03, "metal", ACIER)
        for sx, a in ((1, 0.6), (-1, 0.6 + math.pi)):
            e = P + X * 0.07 * sx + (Y * math.cos(a) + Z * math.sin(a)) * 0.165
            rod(m, P + X * 0.06 * sx, e, 0.009, "metal", ACIER, 4)
            m.box(e + X * (0.0 if sx > 0 else -0.085) - Y * 0.035 - Z * 0.01, X * 0.085, Y * 0.07, Z * 0.02, "metal_peint", "#222222")
        for c, a0, a1 in ((A, 20, 175), (V, 45, 160)):
            pipe(m, arc(c, r + 0.035, a0, a1, 6, u=Y), 0.014, "metal_peint", "#2a2b2c", 3)
        m.box((-0.06, -0.80, 0.735), X * 0.12, Y * 0.42, Z * 0.012, "metal", ACIER)
        for x in (-0.055, 0.055):
            rod(m, (x, -0.72, 0.735), A + X * x, 0.005, "metal", ACIER, 3)
    if panier:
        o = np.array([-0.17, 0.42, 0.90])
        m.box(o, X * 0.34, Y * 0.26, Z * 0.22, "fer_forge", "#3a3632", skip="Z")
        m.quad(o + (0.02, 0.02, 0.04), o + (0.32, 0.02, 0.04), o + (0.32, 0.24, 0.04), o + (0.02, 0.24, 0.04), "bois_brut", "#6d5a45")


def lathe_x(m, c, r, w, mat, tint, sides=14):
    """Petit disque d'axe X (plateau de pédalier, moyeu)."""
    p = [np.asarray(c, "f8") + X * w + Y * r * math.cos(a) + Z * r * math.sin(a) for a in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
    m.poly(p, mat, tint, lm=False)
    m.poly([q - X * 0.004 for q in p][::-1], mat, tint, lm=False)


def corbeille(m, lod):
    s = (14, 8, 5)[lod]
    lathe(m, [(0.17, 0.12), (0.21, 0.15), (0.21, 0.80), (0.17, 0.86), (0.10, 0.87)], "metal_peint", "#4f585a", s)
    lathe(m, [(0.05, 0), (0.05, 0.13)], "metal_peint", "#3c4245", 6)
    if lod == 0:
        lathe(m, [(0.213, 0.62), (0.213, 0.68)], "metal_peint", "#8a9396", s)
        lathe(m, [(0.10, 0.87), (0.10, 0.70)], "metal_peint", "#1c1e1f", 10, smooth=False)


def conteneur(m, lod, tint="#4b4f50", cover="#2d5f9a"):
    """Bac roulant de 660 litres."""
    w, d = 1.25, 0.74
    b = [np.array(q) for q in ((-w / 2 + 0.07, -d / 2 + 0.09, 0.16), (w / 2 - 0.07, -d / 2 + 0.09, 0.16), (w / 2 - 0.07, d / 2 - 0.09, 0.16), (-w / 2 + 0.07, d / 2 - 0.09, 0.16))]
    t = [np.array(q) for q in ((-w / 2, -d / 2, 1.0), (w / 2, -d / 2, 1.0), (w / 2, d / 2, 1.0), (-w / 2, d / 2, 1.0))]
    for i in range(4):
        j = (i + 1) % 4
        m.quad(b[i], b[j], t[j], t[i], "metal_peint", tint)
    m.poly(b[::-1], "metal_peint", tint, lm=False)
    m.sweep([(-w / 2 - 0.02, 0, 1.0), (w / 2 + 0.02, 0, 1.0)], [(d / 2 + 0.03, 0), (d / 2 + 0.02, 0.05), (0.1, 0.15), (-0.15, 0.15), (-d / 2 - 0.02, 0.06), (-d / 2 - 0.02, 0)], "metal_peint", cover)
    if lod == 0:
        for x in (-w / 2 + 0.14, w / 2 - 0.14):
            for y in (-d / 2 + 0.16, d / 2 - 0.16):
                m.box((x - 0.02, y - 0.08, 0), X * 0.04, Y * 0.16, Z * 0.16, "metal_peint", "#1f2021")
        for x in (-0.35, 0.35):
            pipe(m, [(x - 0.1, d / 2, 0.93), (x - 0.1, d / 2 + 0.05, 0.93), (x + 0.1, d / 2 + 0.05, 0.93), (x + 0.1, d / 2, 0.93)], 0.012, "metal_peint", "#1f2021", 4)


def borne_verre(m, lod):
    """Colonne à verre."""
    s = (16, 9, 6)[lod]
    lathe(m, [(0.70, 0.02), (0.76, 0.1), (0.76, 1.25), (0.62, 1.62), (0.30, 1.78), (0, 1.8)], "metal_peint", "#4d7a58", s)
    if lod == 0:
        for a in (-0.35, 0.35):
            n = np.array([math.sin(a), math.cos(a), 0])
            disc(m, n * 0.72 + Z * 1.38, 0.11, "metal_peint", "#1b201d", 12, normal=n)


# Lettres du panneau STOP : (x, z, largeur, hauteur) de chaque trait, x vers la droite du lecteur.
_H, _V = (0.10, 0.026), (0.026, 0.17)
STOP = [[(0, 0.072, *_H), (0, 0, *_H), (0, -0.072, *_H), (-0.037, 0.036, 0.026, 0.09), (0.037, -0.036, 0.026, 0.09)],
        [(0, 0.072, *_H), (0, 0, *_V)],
        [(0, 0.072, *_H), (0, -0.072, *_H), (-0.037, 0, *_V), (0.037, 0, *_V)],
        [(0, 0.072, *_H), (0, 0, *_H), (-0.037, 0, *_V), (0.037, 0.036, 0.026, 0.09)]]


def panneau(m, lod, forme="disque", fond="#c8352c", dessin="#f2f2ee", h=2.45):
    s = (8, 5, 4)[lod]
    lathe(m, [(0.03, 0), (0.03, h + 0.35), (0, h + 0.36)], "metal", "#9ea3a5", s)
    c = np.array([0, 0.045, h])
    if forme == "disque":
        P = [c + X * 0.3 * math.cos(a) + Z * 0.3 * math.sin(a) for a in np.linspace(0, 2 * np.pi, (20, 10, 8)[lod], endpoint=False)]
    elif forme == "octogone":
        P = [c + X * 0.33 * math.cos(a) + Z * 0.33 * math.sin(a) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + np.pi / 8]
    elif forme == "triangle":
        P = [c + X * 0.36 * math.cos(a) + Z * 0.36 * math.sin(a) for a in (-np.pi / 2, np.pi / 6, 5 * np.pi / 6)]
    else:
        P = [c + np.array(q) for q in ((0.27, 0, -0.27), (0.27, 0, 0.27), (-0.27, 0, 0.27), (-0.27, 0, -0.27))][::-1]
    P = np.array(P)
    if np.cross(P[1] - P[0], P[2] - P[0])[1] < 0:
        P = P[::-1]
    m.poly(P, "metal_peint", fond, lm=False)
    m.poly((P - Y * 0.02)[::-1], "metal", "#8f9496", lm=False)
    if lod == 0:
        g = P.mean(0)
        if forme in ("triangle", "disque"):
            m.poly(g + (P - g) * (0.72 if forme == "disque" else 0.66) + Y * 0.006, "metal_peint", dessin, lm=False)
        elif forme == "octogone":
            for k, segs in enumerate(STOP):
                for x, z, w, h in segs:
                    c = g + X * (0.21 - 0.14 * k - x) + Z * z + Y * 0.006
                    m.quad(c + X * w / 2 - Z * h / 2, c - X * w / 2 - Z * h / 2, c - X * w / 2 + Z * h / 2, c + X * w / 2 + Z * h / 2, "metal_peint", dessin)
        else:
            m.tris([[g + (0.2, 0.004, -0.17), g + (-0.2, 0.004, -0.17), g + (0, 0.004, 0.19)]], [[(0, 0), (0.4, 0), (0.2, 0.36)]], "metal_peint", dessin)
            m.box(g + (-0.025, 0.006, -0.12), X * 0.05, Y * 0.004, Z * 0.18, "metal_peint", "#1c1d1f", skip="y")


def feu(m, lod):
    lathe(m, [(0.09, 0), (0.09, 0.7), (0.05, 0.8), (0.05, 3.3), (0, 3.32)], "metal_peint", "#4a5154", (10, 6, 4)[lod])
    m.box((-0.13, 0.07, 2.35), X * 0.26, Y * 0.2, Z * 0.86, "metal_peint", "#1c1e1f")
    for k, t in enumerate(("#3b7a4b", "#8a6a2c", "#c23a2c")):
        disc(m, (0, 0.276, 2.50 + 0.28 * k), 0.095, "verre", t, (14, 8, 6)[lod])
        if lod == 0:
            pipe(m, [np.array([0, 0.30, 2.50 + 0.28 * k]) + X * 0.105 * math.cos(a) + Z * 0.105 * math.sin(a) for a in np.linspace(0.2, np.pi - 0.2, 6)], 0.02, "metal_peint", "#1c1e1f", 3)


def chaise(m, lod, tint="#8d2f2a", at=(0, 0, 0), cap=0.0):
    k = Mesh()
    if lod < 2:
        for x in (-0.2, 0.2):
            pipe(k, [(x, 0.2, 0), (x, 0.19, 0.45), (x, -0.19, 0.45), (x, -0.25, 0.88)], 0.011, "metal_peint", tint, 4 if lod == 0 else 3)
            rod(k, (x, -0.24, 0), (x, -0.17, 0.45), 0.011, "metal_peint", tint, 4 if lod == 0 else 3)
    if lod == 0:
        for j in range(5):
            k.box((-0.2, -0.19 + j * 0.077, 0.455), X * 0.4, Y * 0.06, Z * 0.012, "metal_peint", tint)
        for j in range(3):
            k.box((-0.2, -0.212 - j * 0.018, 0.60 + j * 0.09), X * 0.4, Y * 0.012, Z * 0.06, "metal_peint", tint)
    else:
        k.box((-0.2, -0.2, 0.44), X * 0.4, Y * 0.39, Z * 0.03, "metal_peint", tint)
        k.box((-0.2, -0.25, 0.55), X * 0.4, Y * 0.02, Z * 0.32, "metal_peint", tint)
    c, s = math.cos(cap), math.sin(cap)
    M = np.eye(4)
    M[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    M[:3, 3] = at
    stamp(m, k, M)


def tablee(m, lod, tint="#8d2f2a", plateau="#c9c4b8", n=4, seed=0):
    """Table de café et ses chaises."""
    rng = np.random.default_rng(seed)
    lathe(m, [(0.20, 0), (0.18, 0.025), (0.03, 0.04), (0.025, 0.72)], "metal_peint", "#2c2f31", (10, 6, 4)[lod])
    lathe(m, [(0.34, 0.72), (0.345, 0.745), (0, 0.746)], "metal_peint", plateau, (18, 10, 8)[lod])
    disc(m, (0, 0, 0.72), 0.33, "metal_peint", "#5a5c5c", 8, normal=-Z)
    for k in range(n):
        a = 2 * np.pi * k / n + rng.normal(0, 0.14) + 0.4
        r = 0.62 + rng.uniform(0, 0.14)
        chaise(m, lod, tint, (math.cos(a) * r, math.sin(a) * r, 0), a + np.pi / 2 + rng.normal(0, 0.18))


def parasol(m, lod, tint="#d9cfb8", w=2.6):
    lathe(m, [(0.28, 0), (0.28, 0.06), (0.03, 0.08), (0.024, 2.62)], "metal", "#8e9294", (10, 6, 4)[lod])
    a = [np.array([x * w / 2, y * w / 2, 2.18]) for x, y in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0))]
    top = Z * 2.72
    for i in range(8):
        p, q = a[i], a[(i + 1) % 8]
        m.tris([[p, q, top]], [[(0, 0), (w / 2, 0), (w / 4, w / 2)]], "tissu", tint)
        m.tris([[q - Z * 0.006, p - Z * 0.006, top - Z * 0.006]], [[(0, 0), (w / 2, 0), (w / 4, w / 2)]], "tissu", tint)
        if lod == 0:
            m.quad(p - Z * 0.17, q - Z * 0.17, q, p, "tissu", tint)
            m.quad(q - Z * 0.17, p - Z * 0.17, p, q, "tissu", tint)
            rod(m, Z * 2.0 + p * (0.03, 0.03, 0), p * (0.62, 0.62, 0) + Z * 2.38, 0.007, "metal", "#8e9294", 3)


def jardiniere(m, lod, w=1.2, d=0.5, h=0.5, mat="bois_brut", tint="#8f7455", seed=0):
    """Bac planté devant une façade ou une terrasse."""
    m.box((-w / 2, -d / 2, 0.02), X * w, Y * d, Z * h, mat, tint, skip="zZ")
    if lod == 0:
        for z in (0.17, 0.34):
            for y in (-d / 2 - 0.004, d / 2):
                m.box((-w / 2, y, z), X * w, Y * 0.004, Z * 0.008, mat, "#3b2f24")
    m.quad((-w / 2, -d / 2, h - 0.05), (w / 2, -d / 2, h - 0.05), (w / 2, d / 2, h - 0.05), (-w / 2, d / 2, h - 0.05), "terre", "#4c3d2f")
    leaves_ball(m, (0, 0, h + 0.28), (w * 0.52, d * 0.62, 0.42), (150, 40, 10)[lod], (0.20, 0.36, 0.6)[lod], seed, "#5f7538")


def sucette(m, lod):
    """Panneau d'information sur pied."""
    bar(m, (0, 0, 0), (0.95, 0.20, 0.55), "metal_peint", "#4d5456")
    m.box((-0.62, -0.09, 0.55), X * 1.24, Y * 0.18, Z * 1.95, "metal_peint", "#4d5456")
    for y, n in ((0.093, 1), (-0.093, -1)):
        m.quad((0.55 * n, y, 0.68), (-0.55 * n, y, 0.68), (-0.55 * n, y, 2.38), (0.55 * n, y, 2.38), "enseigne", "#c9d2d0")


def colonne_morris(m, lod, ancien=False):
    """Colonne d'affichage : fût couvert d'affiches, chapeau de zinc ou de tôle."""
    s = (20, 12, 8)[lod]
    r, h = (0.62, 2.9) if ancien else (0.70, 3.1)
    pied = "#6d6a63" if ancien else "#33413b"
    lathe(m, [(r + 0.08, 0), (r + 0.08, 0.22), (r + 0.02, 0.30), (r, 0.32)], "metal_peint", pied, s)
    lathe(m, [(r, 0.32), (r, h)], "enduit_lisse", "#b9b09c", s)
    prof = [(r + 0.10, h - 0.02), (r + 0.14, h + 0.06), (r + 0.02, h + 0.14), (r * 0.6, h + 0.42), (0.12, h + 0.62), (0.05, h + 0.66), (0.09, h + 0.74), (0, h + 0.92)] if ancien else [(r + 0.12, h - 0.02), (r + 0.16, h + 0.08), (r - 0.05, h + 0.22), (r * 0.75, h + 0.5), (0.25, h + 0.78), (0.06, h + 0.86), (0, h + 1.15)]
    lathe(m, [(r, h - 0.02), *prof], "zinc" if ancien else "metal_peint", "#7c8486" if ancien else "#33413b", s)
    rng = np.random.default_rng(3 + ancien)
    pal = ["#c2b594", "#94654f", "#cfc7ac", "#6d7b77", "#a58a55", "#8b8f72", "#c7bfae", "#76697a"] if ancien else ["#a8574a", "#4d6f86", "#c4ae62", "#dcd9cf", "#64836f", "#7b6078", "#b98556", "#bcc6c9"]
    n = 7
    for row in range((3, 2, 1)[lod]):
        z0 = 0.42 + row * (h - 0.6) / (3, 2, 1)[lod]
        a = rng.uniform(0, 0.4)
        for k in range(n):
            wa, hz = 2 * np.pi / n * rng.uniform(0.72, 0.95), (h - 0.6) / (3, 2, 1)[lod] * rng.uniform(0.75, 0.96)
            g = np.linspace(a, a + wa, 4)
            teinte = pal[int(rng.integers(len(pal)))]
            for u, v in zip(g[:-1], g[1:]):
                p, q = np.array([math.cos(u), math.sin(u), 0]) * (r + 0.006), np.array([math.cos(v), math.sin(v), 0]) * (r + 0.006)
                m.quad(p + Z * z0, q + Z * z0, q + Z * (z0 + hz), p + Z * (z0 + hz), "enseigne", teinte)
            a += 2 * np.pi / n


def boite_lettres(m, lod):
    bar(m, (0, 0, 0), (0.12, 0.10, 0.75), "metal_peint", "#caa21a")
    bar(m, (0, 0, 0.75), (0.48, 0.34, 0.62), "metal_peint", "#e3b71c")
    if lod < 2:
        bar(m, (0, 0.172, 1.18), (0.34, 0.012, 0.035), "metal_peint", "#1f2021")
        bar(m, (0, 0.172, 0.92), (0.26, 0.006, 0.12), "enseigne", "#f0eee4")


def abribus(m, lod):
    """Abri vitré, toit plat, banc."""
    w, d, h = 4.0, 1.5, 2.45
    for x in (-w / 2, w / 2):
        for y in (-d / 2, d / 2):
            bar(m, (x, y, 0), (0.08, 0.08, h), "metal_peint", "#4d5456")
    bar(m, (0, 0.1, h), (w + 0.3, d + 0.5, 0.12), "metal_peint", "#4d5456")
    for x0, x1 in ((-w / 2 + 0.05, -0.02), (0.02, w / 2 - 0.05)):
        m.quad((x1, -d / 2, 0.2), (x0, -d / 2, 0.2), (x0, -d / 2, h - 0.15), (x1, -d / 2, h - 0.15), "verre", "#cfe0de")
        m.quad((x0, -d / 2 + 0.01, 0.2), (x1, -d / 2 + 0.01, 0.2), (x1, -d / 2 + 0.01, h - 0.15), (x0, -d / 2 + 0.01, h - 0.15), "verre", "#cfe0de")
    m.box((-1.2, -d / 2 + 0.15, 0.43), X * 2.4, Y * 0.36, Z * 0.04, "bois_brut", BOIS)
    m.box((w / 2 - 0.06, -0.62, 0.35), X * 0.12, Y * 1.2, Z * 1.75, "enseigne", "#c9d2d0")


def sanisette(m, lod):
    s = (20, 12, 8)[lod]
    lathe(m, [(1.15, 0), (1.15, 2.3), (1.28, 2.35), (1.28, 2.5), (0.5, 2.75), (0, 2.8)], "metal_peint", "#5d6a63", s)
    if lod == 0:
        m.box((-0.45, 1.10, 0.05), X * 0.9, Y * 0.06, Z * 2.05, "metal", "#8e9498")


def armoire(m, lod):
    bar(m, (0, 0, 0), (0.95, 0.38, 0.10), "beton", "#8f8b84")
    bar(m, (0, 0, 0.10), (0.9, 0.34, 1.15), "metal_peint", "#8b9087")
    if lod == 0:
        bar(m, (0, 0.172, 0.14), (0.012, 0.004, 1.06), "metal_peint", "#5a5e58")


def hydrant(m, lod):
    lathe(m, [(0.12, 0), (0.12, 0.05), (0.085, 0.07), (0.085, 0.62), (0.115, 0.66), (0.115, 0.80), (0.06, 0.90), (0, 0.92)], "metal_peint", "#b5281f", (12, 7, 5)[lod])
    if lod == 0:
        for sx in (-1, 1):
            rod(m, (0.08 * sx, 0, 0.5), (0.17 * sx, 0, 0.5), 0.045, "metal", ACIER, 8)


def borne_recharge(m, lod):
    bar(m, (0, 0, 0), (0.32, 0.24, 1.55), "metal_peint", "#e4e7e4")
    if lod < 2:
        bar(m, (0, 0.122, 1.15), (0.2, 0.006, 0.22), "verre", "#33414a")
        pipe(m, [(0.17, 0.05, 1.05), (0.26, 0.1, 0.6), (0.22, 0.12, 0.35), (0.17, 0.05, 0.75)], 0.014, "metal_peint", "#1f2021", 4)


def bouee(m, lod):
    lathe(m, [(0.03, 0), (0.03, 1.4)], "metal_peint", "#b5281f", 6)
    pipe(m, [np.array([0, 0.06, 1.25]) + X * 0.27 * math.cos(a) + Z * 0.27 * math.sin(a) for a in np.linspace(0, 2 * np.pi, 13)], 0.05, "metal_peint", "#d9562a", 6)


def toboggan(m, lod):
    for x in (-0.25, 0.25):
        pipe(m, [(x, 0, 0), (x, 0.25, 1.4), (x, 0.25, 2.1), (x, -0.25, 2.1), (x, -0.25, 1.4)], 0.025, "metal_peint", "#c4452f", 5)
    for k in range(4):
        rod(m, (-0.25, 0.05 + 0.05 * k, 0.3 + 0.28 * k), (0.25, 0.05 + 0.05 * k, 0.3 + 0.28 * k), 0.018, "metal", ACIER, 5)
    bar(m, (0, 0, 1.38), (0.5, 0.5, 0.04), "metal", ACIER)
    p = [(0, -0.25, 1.4), (0, -1.6, 0.55), (0, -2.2, 0.35), (0, -2.6, 0.33)]
    m.sweep(p, [(0.25, 0.14), (0.25, -0.02), (-0.25, -0.02), (-0.25, 0.14)], "metal", "#b7bcbf", caps=False)
    m.sweep(p, [(-0.24, 0.14), (-0.24, 0.0), (0.24, 0.0), (0.24, 0.14)], "metal", "#b7bcbf", caps=False)


def ressort(m, lod):
    a = np.linspace(0, 8 * np.pi, 40 if lod == 0 else 14)
    pipe(m, np.stack([0.09 * np.cos(a), 0.09 * np.sin(a), 0.05 + a / (8 * np.pi) * 0.33], 1), 0.014, "metal_peint", "#33383a", 4)
    m.box((-0.03, -0.35, 0.38), X * 0.06, Y * 0.7, Z * 0.32, "bois_peint", "#d0a32c")
    m.box((-0.15, -0.12, 0.62), X * 0.3, Y * 0.24, Z * 0.04, "bois_peint", "#b8402f")
    rod(m, (-0.2, 0.22, 0.75), (0.2, 0.22, 0.75), 0.016, "metal", ACIER, 5)


def table_pingpong(m, lod):
    bar(m, (0, 0, 0.68), (1.52, 2.74, 0.08), "beton", "#8fa39a")
    for y in (-0.8, 0.8):
        bar(m, (0, y, 0), (0.9, 0.18, 0.68), "beton", "#9a958d")
    bar(m, (0, 0, 0.76), (1.6, 0.02, 0.16), "metal", ACIER)


def fontaine_eau(m, lod):
    """Borne-fontaine d'aujourd'hui."""
    lathe(m, [(0.14, 0), (0.12, 0.05), (0.09, 0.9), (0.11, 0.95), (0, 1.02)], "metal_peint", "#2f4a40", (12, 7, 5)[lod])
    rod(m, (0, 0.08, 0.72), (0, 0.18, 0.70), 0.016, "metal", ACIER, 6)


# ---------------------------------------------------------------- mobilier d'autrefois

def pompe(m, lod):
    """Pompe publique en fonte, bras latéral et auge de grès."""
    s = (12, 8, 5)[lod]
    lathe(m, [(0.24, 0), (0.24, 0.12), (0.17, 0.2), (0.15, 0.95), (0.19, 1.0), (0.13, 1.1), (0.12, 1.65), (0.17, 1.7), (0.15, 1.8), (0.05, 1.98), (0.06, 2.06), (0, 2.14)], "metal_peint", "#2c3a34", s)
    pipe(m, [(0, 0.12, 1.15), (0, 0.34, 1.2), (0, 0.44, 1.12), (0, 0.45, 1.02)], 0.035, "metal_peint", "#2c3a34", 6)
    pipe(m, [(0.1, 0, 1.55), (0.3, 0, 1.62), (0.42, 0, 1.45), (0.46, 0, 0.8)], 0.02, "fer_forge", "#262a28", 5)
    o = np.array([-0.38, 0.22, 0])
    for a, b in (((0, 0), (0.76, 0.09)), ((0, 0.47), (0.76, 0.09)), ((0, 0.09), (0.09, 0.38)), ((0.67, 0.09), (0.09, 0.38))):
        m.box(o + (a[0], a[1], 0), X * b[0], Y * b[1], Z * 0.46, "gres_taille", "#a08474")
    m.quad(o + (0.05, 0.05, 0.36), o + (0.7, 0.05, 0.36), o + (0.7, 0.5, 0.36), o + (0.05, 0.5, 0.36), "eau", "#4b574b")


def fontaine_place(m, lod):
    """Fontaine de place du XIXe siècle : bassin de grès, fût, vasque et quatre bornes."""
    s = (24, 14, 8)[lod]
    g = "#ab8f80"
    lathe(m, [(1.75, 0), (1.75, 0.10), (1.45, 0.10), (1.45, 0.16), (1.38, 0.2), (1.38, 0.55), (1.48, 0.60), (1.48, 0.72), (1.22, 0.72), (1.22, 0.30)], "gres_taille", g, s)
    lathe(m, [(1.23, 0.60), (0, 0.601)], "eau", "#46534a", s)
    lathe(m, [(0.36, 0.3), (0.36, 0.95), (0.42, 1.0), (0.30, 1.08), (0.22, 1.2), (0.20, 1.9), (0.26, 1.98), (0.62, 2.18), (0.66, 2.26), (0.58, 2.26), (0.2, 2.16)], "gres_taille", g, s)
    lathe(m, [(0.16, 2.16), (0.12, 2.5), (0.2, 2.62), (0.2, 2.8), (0.12, 2.9), (0.05, 3.2), (0.09, 3.28), (0, 3.4)], "gres_taille", g, max(s // 2, 5))
    if lod < 2:
        for k in range(4):
            a = k * np.pi / 2 + np.pi / 4
            u = np.array([math.cos(a), math.sin(a), 0])
            pipe(m, [u * 0.24 + Z * 1.45, u * 0.40 + Z * 1.5, u * 0.48 + Z * 1.42], 0.022, "metal_peint", "#3b4a42", 5)
            pipe(m, [u * 0.48 + Z * 1.42, u * 0.60 + Z * 1.1, u * 0.66 + Z * 0.6], 0.012, "verre", "#dfe9e8", 4)
            lathe(m, [(0.16, 0), (0.15, 0.5), (0.10, 0.62), (0, 0.66)], "gres_taille", g, max(s // 3, 5), at=u * 2.25)


def fontaine_fischart(m, lod):
    """Fontaine de 1884 en mémoire du voyage des Zurichois : bassin polygonal de grès, pilier et buste."""
    s = 8
    g = "#a98672"
    lathe(m, [(1.35, 0), (1.35, 0.14), (1.12, 0.14), (1.05, 0.22), (1.05, 0.68), (1.15, 0.74), (1.15, 0.84), (0.92, 0.84), (0.92, 0.35)], "gres_taille", g, s, smooth=False)
    lathe(m, [(0.93, 0.70), (0, 0.701)], "eau", "#46534a", s)
    bar(m, (0, 0, 0.3), (0.72, 0.72, 0.9), "gres_taille", g)
    bar(m, (0, 0, 1.2), (0.86, 0.86, 0.12), "gres_taille", g)
    bar(m, (0, 0, 1.32), (0.58, 0.58, 1.25), "gres_taille", g)
    bar(m, (0, 0, 2.57), (0.74, 0.74, 0.14), "gres_taille", g)
    lathe(m, [(0.18, 2.71), (0.12, 2.82), (0.28, 2.95), (0.30, 3.1), (0.12, 3.24), (0.10, 3.3), (0.145, 3.4), (0.14, 3.55), (0.07, 3.64), (0, 3.66)], "cuivre", "#5f6f62", (12, 8, 5)[lod])
    if lod < 2:
        for k in range(4):
            u = np.array([math.cos(k * np.pi / 2), math.sin(k * np.pi / 2), 0])
            pipe(m, [u * 0.36 + Z * 1.02, u * 0.52 + Z * 1.04, u * 0.55 + Z * 0.98], 0.02, "cuivre", "#5f6f62", 5)


def charrette(m, lod):
    """Charrette à bras, timon posé au sol ; roues à rayons."""
    r = 0.52
    n = (20, 12, 8)[lod]
    for sx in (-1, 1):
        c = np.array([0.62 * sx, 0, r])
        ring = [c + Y * r * math.cos(a) + Z * r * math.sin(a) for a in np.linspace(0, 2 * np.pi, n + 1)]
        pipe(m, ring, 0.028, "bois_brut", "#6f5238", 5 if lod == 0 else 3)
        if lod < 2:
            for k in range(10 if lod == 0 else 6):
                a = 2 * np.pi * k / (10 if lod == 0 else 6)
                rod(m, c, c + (Y * math.cos(a) + Z * math.sin(a)) * (r - 0.02), 0.016, "bois_brut", "#6f5238", 4 if lod == 0 else 3)
            rod(m, c - X * 0.08, c + X * 0.08, 0.06, "bois_brut", "#5b432e", 8)
    rod(m, (-0.62, 0, r), (0.62, 0, r), 0.03, "bois_brut", "#5b432e", 6)
    t = math.atan2(-0.34, 1.6)
    d, u = Y * math.cos(t) + Z * math.sin(t), Z * math.cos(t) - Y * math.sin(t)
    o = np.array([0, 0, r + 0.05])
    for k in range(5 if lod == 0 else 1):
        w = 0.98 if lod else 0.186
        m.box(o + X * (-0.49 + k * 0.198) - d * 0.8, X * w, d * 1.6, u * 0.03, "bois_brut", "#85694a")
    for sx in (-1, 1):
        m.box(o + X * (0.49 * sx - 0.015) - d * 0.8 + u * 0.03, X * 0.03, d * 1.6, u * 0.24, "bois_brut", "#7a5f43")
        rod(m, o + X * 0.42 * sx + d * 0.75, o + X * 0.36 * sx + d * 2.15 - u * 0.02, 0.026, "bois_brut", "#6f5238", 6, 0.018)
    m.box(o - X * 0.49 - d * 0.83 + u * 0.03, X * 0.98, d * 0.03, u * 0.24, "bois_brut", "#7a5f43")
    rod(m, o + X * -0.4 + d * 1.95, o + X * 0.4 + d * 1.95, 0.02, "bois_brut", "#6f5238", 5)
    if lod < 2:
        rng = np.random.default_rng(5)
        for k in range(3):
            p = o + X * (-0.25 + 0.25 * k) + d * rng.uniform(-0.45, 0.3) + u * 0.03
            lathe(m, [(0.14, 0), (0.17, 0.1), (0.16, 0.3), (0.08, 0.4), (0.09, 0.46), (0, 0.47)], "tissu", ("#a8987a", "#978668", "#b0a184")[k], 9, at=p)


def auto_1920(m, lod):
    """Conduite intérieure des années 1920, avant vers +Y : capot étroit, ailes libres, marchepied, roue de secours à l'arrière."""
    noir, caisse, creme = "#1d1e20", "#2a3036", "#b9ad92"
    r, w = 0.38, 0.045
    A, V = -1.32, 1.32
    for y in (A, V):
        for x in (-0.66, 0.66):
            roue(m, (x, y, r), r, w, lod, noir, creme)
    m.box((-0.36, -1.9, 0.50), X * 0.72, Y * 3.75, Z * 0.10, "metal_peint", noir)  # châssis
    # Caisse : panneaux jusqu'à la ceinture, vitrage en retrait, toit à visière.
    m.box((-0.64, -1.72, 0.58), X * 1.28, Y * 2.12, Z * 0.60, "metal_peint", caisse)
    m.box((-0.62, -1.70, 1.18), X * 1.24, Y * 2.08, Z * 0.50, "verre", "#39434a")
    m.box((-0.66, -1.76, 1.68), X * 1.32, Y * 2.34, Z * 0.05, "metal_peint", noir)
    m.box((-0.58, -1.68, 1.73), X * 1.16, Y * 2.08, Z * 0.05, "metal_peint", noir)
    if lod < 2:
        for y in (-1.71, -1.02, -0.30, 0.36):
            for x in (-0.645, 0.605):
                m.box((x, y, 1.18), X * 0.04, Y * 0.05, Z * 0.50, "metal_peint", caisse)
        for y in (-1.725, 0.385):
            for x in (-0.60, -0.02, 0.56):
                m.box((x, y, 1.18), X * 0.045, Y * 0.02, Z * 0.50, "metal_peint", caisse)
    # Capot : section en ogive, radiateur nickelé.
    k = [(-0.33, 0.60), (-0.34, 0.92), (-0.22, 1.06), (0, 1.10), (0.22, 1.06), (0.34, 0.92), (0.33, 0.60)]
    for (a, b), (c, d) in zip(k, k[1:]):
        m.quad((c, 0.40, d), (a, 0.40, b), (a * 0.9, 1.52, b), (c * 0.9, 1.52, d), "metal_peint", caisse)
    m.poly([(x * 0.94, 1.56, z) for x, z in k], "metal", "#9a968c", lm=False)
    if lod < 2:
        for x in (-0.42, 0.42):  # phares
            c = np.array([x, 1.50, 0.86])
            rod(m, c - Y * 0.16, c, 0.05, "metal", "#8d897f", 8 if lod == 0 else 6, 0.115)
            disc(m, c + Y * 0.004, 0.105, "verre", "#e8e4d2", 8 if lod == 0 else 6, normal=Y)
        rod(m, (-0.44, 1.44, 0.72), (0.44, 1.44, 0.72), 0.014, "metal_peint", noir, 4)
        rod(m, (-0.62, 1.86, 0.52), (0.62, 1.86, 0.52), 0.022, "metal", "#8d897f", 6)
        roue(m, (0, -1.92, 0.86), r, w, lod, noir, creme, dos=True)
    n = (6, 4, 2)[lod]
    for x in (-0.66, 0.66):  # ailes et marchepied
        for y, a0, a1 in ((V, 18, 172), (A, 8, 162)):
            q = arc((x, y, r), r + 0.09, a0, a1, n, u=Y)
            for a, b in zip(q, q[1:]):
                m.quad(a - X * 0.13, b - X * 0.13, b + X * 0.13, a + X * 0.13, "metal_peint", noir)
                m.quad(a + X * 0.13, b + X * 0.13, b - X * 0.13, a - X * 0.13, "metal_peint", noir)
        m.box((x - 0.14, A + 0.45, 0.40), X * 0.28, Y * (V - A - 0.86), Z * 0.03, "bois_brut", "#4a4038")


def coque(m, coupes, mat, tint, n=10):
    """Volume lisse tendu sur des coupes [(y, demi-largeur, z bas, z haut, arrondi en haut), ...], fermé aux deux bouts."""
    P = []
    for y, w, a, b, r in coupes:
        t = np.linspace(0, np.pi / 2, n // 2)
        d = np.r_[[[w * 0.94, a]], np.c_[w - r + r * np.cos(t), b - r + r * np.sin(t)]]
        P.append([(x, y, z) for x, z in d] + [(-x, y, z) for x, z in d[::-1]])
    P = np.array(P)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    N *= np.sign((N * (P - P.mean(1, keepdims=True))).sum((1, 2)))[:, None, None]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[len(P) // 2], axis=0), axis=1))]
    f = lambda A, i, j: np.stack([A[i, j], A[i, j + 1], A[i + 1, j + 1], A[i + 1, j]])[[0, 1, 2, 0, 2, 3]].reshape(2, 3, -1)
    U = np.stack(np.broadcast_arrays(s[None], P[:, :1, 1]), -1)
    for i in range(len(P) - 1):
        for j in range(P.shape[1] - 1):
            q, k = f(P, i, j), f(N, i, j)
            if np.dot(np.cross(q[0, 1] - q[0, 0], q[0, 2] - q[0, 0]), k[0].sum(0)) < 0:
                q, k, u = q[:, ::-1], k[:, ::-1], f(U, i, j)[:, ::-1]
            else:
                u = f(U, i, j)
            m.tris(q, u, mat, tint, n=k)
    m.poly(P[0][::-1] if coupes[0][0] > coupes[-1][0] else P[0], mat, tint, lm=False)
    m.poly(P[-1] if coupes[0][0] > coupes[-1][0] else P[-1][::-1], mat, tint, lm=False)


def auto_1935(m, lod):
    """Conduite intérieure du milieu des années 1930, avant vers +Y : caisse arrondie, ailes enveloppantes, roue de secours derrière. Photo de 1942."""
    noir, caisse, nickel, vitre = "#17181a", "#202326", "#a5a29a", "#39434a"
    r, n = 0.35, (12, 8, 6)[lod]
    A, V = -1.30, 1.40
    for y in (A, V):
        for x in (-0.66, 0.66):
            roue(m, (x, y, r), r, 0.06, max(lod, 1), noir, nickel)
            for k in (-1, 1) if lod < 2 else ():
                disc(m, (x + 0.045 * k, y, r), r - 0.10, "metal_peint", caisse, 12, normal=X * k)
    coque(m, [(-1.98, 0.36, 0.42, 0.70, 0.12), (-1.88, 0.55, 0.36, 0.90, 0.16), (-1.55, 0.67, 0.34, 1.02, 0.10), (-0.6, 0.72, 0.34, 1.04, 0.06), (0.35, 0.70, 0.34, 1.04, 0.07),
              (0.72, 0.60, 0.36, 1.04, 0.22), (1.3, 0.42, 0.40, 1.00, 0.24), (1.72, 0.31, 0.44, 0.96, 0.22)], "metal_peint", caisse, n)
    coque(m, [(-1.72, 0.50, 0.96, 1.08, 0.08), (-1.46, 0.60, 0.98, 1.40, 0.14), (-1.18, 0.63, 0.98, 1.53, 0.16), (-0.5, 0.65, 0.98, 1.58, 0.16), (0.12, 0.63, 0.98, 1.54, 0.15),
              (0.34, 0.62, 0.98, 1.44, 0.12), (0.62, 0.60, 0.98, 1.05, 0.05)], "metal_peint", caisse, n)
    for x in (-1, 1):  # glaces latérales, à 4 mm de la tôle
        for a, b, c, d in ((-1.14, -0.60, -1.04, -0.60), (-0.53, 0.02, -0.53, 0.02), (0.08, 0.40, 0.08, 0.24)):
            q = [np.array((x * 0.654, a, 1.10)), np.array((x * 0.654, b, 1.10)), np.array((x * 0.654, d, 1.38)), np.array((x * 0.654, c, 1.38))]
            m.quad(*(q if x > 0 else q[::-1]), "verre", vitre)
    m.quad((0.50, 0.575, 1.12), (-0.50, 0.575, 1.12), (-0.50, 0.385, 1.39), (0.50, 0.385, 1.39), "verre", vitre)
    m.quad((-0.30, -1.685, 1.16), (0.30, -1.685, 1.16), (0.30, -1.50, 1.37), (-0.30, -1.50, 1.37), "verre", vitre)
    m.quad((0.24, 1.735, 0.46), (-0.24, 1.735, 0.46), (-0.24, 1.735, 0.92), (0.24, 1.735, 0.92), "metal", nickel)  # calandre
    k = (7, 5, 3)[lod]
    for x in (-0.68, 0.68):
        for y, a0, a1 in ((V, 5, 178), (A, 2, 176)):
            q = arc((x, y, r), r + 0.10, a0, a1, k, u=Y)
            if y == V:  # l'aile avant file en pente jusqu'au marchepied
                q.append(np.array([x, y - r - 0.42, 0.36]))
            for a, b in zip(q, q[1:]):
                m.quad(a - X * 0.15, b - X * 0.15, b + X * 0.15, a + X * 0.15, "metal_peint", noir)
                m.quad(a + X * 0.15, b + X * 0.15, b - X * 0.15, a - X * 0.15, "metal_peint", noir)
        bar(m, (x, 0.0, 0.33), (0.26, 1.5, 0.03), "metal_peint", noir)
        if lod < 2:
            c = np.array([x * 0.66, 1.62, 0.84])
            rod(m, c - Y * 0.18, c, 0.05, "metal", nickel, 8, 0.10)
            disc(m, c + Y * 0.004, 0.092, "verre", "#e8e4d2", 10, normal=Y)
    for y, z in ((1.96, 0.46), (-2.16, 0.46)):  # pare-chocs
        rod(m, (-0.72, y, z), (0.72, y, z), 0.035, "metal", nickel, (6, 5, 3)[lod])
        for x in (-0.35, 0.35):
            bar(m, (x, y * 0.95, z - 0.02), (0.05, 0.24, 0.04), "metal_peint", noir)
    if lod < 2:
        roue(m, (0, -2.04, 0.74), r - 0.02, 0.06, 1, noir, nickel, dos=True)
        disc(m, (0, -2.09, 0.74), r - 0.10, "metal_peint", caisse, 14, normal=-Y)


def roue(m, c, r, w, lod, pneu, rayons, dos=False):
    """Roue à rayons de bois : axe X, ou axe Y si dos (roue de secours)."""
    c = np.asarray(c, "f8")
    u, ax = (X, Y) if dos else (Y, X)
    n = (16, 12, 8)[lod]
    pipe(m, arc(c, r - w, 0, 360, n, u=u), w, "metal_peint", pneu, (5, 4, 3)[lod])
    k = (7, 6, 0)[lod]
    for i in range(k):
        a = 2 * np.pi * i / k
        rod(m, c, c + (u * math.cos(a) + Z * math.sin(a)) * (r - w), 0.022, "bois_brut", rayons, 3)
    if lod < 2:
        rod(m, c - ax * 0.06, c + ax * 0.06, 0.055, "metal", "#8d897f", 6)
    else:
        disc(m, c, r - w, "metal_peint", rayons, 8, normal=ax)
        disc(m, c, r - w, "metal_peint", rayons, 8, normal=-ax)


def tonneau(m, lod):
    s = (14, 9, 6)[lod]
    lathe(m, [(0.24, 0), (0.29, 0.22), (0.30, 0.42), (0.29, 0.62), (0.24, 0.84), (0.22, 0.82), (0, 0.82)], "bois_brut", "#7c603f", s)
    if lod == 0:
        for z, r in ((0.12, 0.272), (0.3, 0.299), (0.54, 0.299), (0.72, 0.272)):
            lathe(m, [(r + 0.004, z - 0.02), (r + 0.006, z + 0.02)], "fer_forge", "#3a3835", s)


def vespasienne(m, lod):
    """Urinoir public de fonte, écran circulaire."""
    a = np.linspace(-0.4, 2 * np.pi - 1.1, 14)
    for u, v in zip(a[:-1], a[1:]):
        p, q = np.array([math.cos(u), math.sin(u), 0]) * 1.05, np.array([math.cos(v), math.sin(v), 0]) * 1.05
        m.quad(p + Z * 0.3, q + Z * 0.3, q + Z * 1.95, p + Z * 1.95, "metal_peint", "#3a4a40")
        m.quad(q * 0.97 + Z * 0.3, p * 0.97 + Z * 0.3, p * 0.97 + Z * 1.95, q * 0.97 + Z * 1.95, "metal_peint", "#46564c")
    lathe(m, [(1.2, 2.25), (1.22, 2.32), (0.7, 2.6), (0.15, 2.72), (0.1, 2.9), (0, 3.0)], "zinc", "#7c8486", (18, 10, 8)[lod])
    for t in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        rod(m, (math.cos(t) * 1.05, math.sin(t) * 1.05, 0), (math.cos(t) * 1.05, math.sin(t) * 1.05, 2.3), 0.035, "metal_peint", "#2c3a34", 6)


def kiosque_ajoure(m, lod):
    """Édicule de la place du Corbeau en août 1944, vu de la cathédrale : socle, montants nus, toit plat débordant, 1,95 m de large et 2,65 m de haut ; un mât de 7,4 m derrière lui."""
    s, bois = (8, 8, 6)[lod], "#4c4a44"
    lathe(m, [(0.98, 0), (0.98, 0.12), (0.92, 0.14), (0, 0.14)], "pierre_claire", "#8d867a", s, smooth=False)
    for i in range(8):
        a = math.radians(45 * i + 22.5)
        b = math.radians(45 * i + 67.5)
        p, q = np.array([math.cos(a), math.sin(a), 0]) * 0.84, np.array([math.cos(b), math.sin(b), 0]) * 0.84
        rod(m, p + Z * 0.13, p + Z * 2.48, 0.04, "bois_peint", bois, (6, 4, 3)[lod])
        for z in (0.85, 2.05)[: (2, 2, 0)[lod]]:
            rod(m, p + Z * z, q + Z * z, 0.025, "bois_peint", bois, 4)
        if i % 3 and lod < 2:  # quelques panneaux de soubassement restent en place
            m.quad(p + Z * 0.14, q + Z * 0.14, q + Z * 0.85, p + Z * 0.85, "bois_peint", bois)
            p, q = p * 0.98, q * 0.98
            m.quad(q + Z * 0.14, p + Z * 0.14, p + Z * 0.85, q + Z * 0.85, "bois_peint", bois)
    lathe(m, [(0, 2.46), (0.98, 2.46), (0.98, 2.56), (0.8, 2.62), (0, 2.66)], "zinc", "#a19f98", s, smooth=False)
    rod(m, (0.39, -1.35, 0), (0.39, -1.35, 7.4), 0.075, "metal_peint", "#4d5250", (8, 6, 4)[lod], r1=0.045)
    disc(m, (0.39, -1.35, 7.4), 0.045, "metal_peint", "#4d5250", 6, normal=Z)


def cabine_1978(m, lod):
    """Cabine téléphonique vitrée des années 1970."""
    for x in (-0.44, 0.44):
        for y in (-0.44, 0.44):
            bar(m, (x, y, 0), (0.05, 0.05, 2.2), "metal", "#9a9ea0")
    bar(m, (0, 0, 2.2), (0.98, 0.98, 0.18), "metal_peint", "#c9c7be")
    for a in range(4):
        c, s = round(math.cos(a * np.pi / 2)), round(math.sin(a * np.pi / 2))
        n, t = np.array([c, s, 0]), np.array([-s, c, 0])
        m.quad(n * 0.44 - t * 0.42 + Z * 0.15, n * 0.44 + t * 0.42 + Z * 0.15, n * 0.44 + t * 0.42 + Z * 2.15, n * 0.44 - t * 0.42 + Z * 2.15, "verre", "#cfe0de")
    bar(m, (0, -0.33, 1.0), (0.34, 0.16, 0.55), "metal_peint", "#5a5e60")


# ---------------------------------------------------------------- catalogue

VELOS = [("#2f5d8a", False, False), ("#2a2c2e", True, True), ("#8c2f2b", False, False), ("#3f6b4a", True, True), ("#b9b6ad", False, False), ("#35424f", True, False)]
PARASOLS = ["#d9cfb8", "#8d2f2a", "#4a5a4f", "#c9a24a"]
CHAISES = ["#8d2f2a", "#3f6f63", "#c98d2c", "#4d5558", "#7a5a3c"]
CATALOGUE = {
    "mat": mat_routier, "applique": applique_moderne, "potelet": potelet, "borne_beton": borne_beton, "borne_pierre": borne_pierre, "banc": banc, "banc_ancien": banc_ancien, "arceau": arceau,
    "corbeille": corbeille, "conteneur": conteneur, "borne_verre": borne_verre, "stop": lambda m, d: panneau(m, d, "octogone", "#c8352c", "#f2f2ee"),
    "cedez": lambda m, d: panneau(m, d, "triangle", "#c8352c", "#f2f2ee"), "interdit": lambda m, d: panneau(m, d, "disque", "#c8352c", "#f2f2ee"), "stationnement": lambda m, d: panneau(m, d, "disque", "#c8352c", "#2f5da8"),
    "passage": lambda m, d: panneau(m, d, "carre", "#2f5da8", "#f2f2ee"), "feu": feu, "jardiniere": jardiniere, "sucette": sucette, "colonne": colonne_morris, "boite_lettres": boite_lettres, "abribus": abribus,
    "sanisette": sanisette, "armoire": armoire, "hydrant": hydrant, "recharge": borne_recharge, "bouee": bouee, "toboggan": toboggan, "ressort": ressort, "pingpong": table_pingpong, "borne_fontaine": fontaine_eau,
    "gaz": reverbere_gaz, "candelabre_pont": candelabre_pont, "applique_gaz": applique_gaz, "electrique": reverbere_1932, "anneau": reverbere_anneau, "mat_1978": mat_1978, "colonne_ancienne": lambda m, d: colonne_morris(m, d, True), "pompe": pompe, "fontaine": fontaine_place,
    "fischart": fontaine_fischart, "charrette": charrette, "tonneau": tonneau, "vespasienne": vespasienne, "kiosque_ajoure": kiosque_ajoure, "cabine": cabine_1978,
    "auto_1920": auto_1920, "auto_1935": auto_1935, "velo_1920": lambda m, d: velo(m, d, "#191a1c"),
    **{f"velo{k}": (lambda m, d, a=a: velo(m, d, *a)) for k, a in enumerate(VELOS)},
    **{f"tablee{k}": (lambda m, d, k=k, c=c: tablee(m, d, c, n=(4, 2, 4, 3, 4)[k], seed=k)) for k, c in enumerate(CHAISES)},
    **{f"parasol{k}": (lambda m, d, c=c: parasol(m, d, c)) for k, c in enumerate(PARASOLS)},
}


@lru_cache(maxsize=512)
def model(name, lod=0):
    m = Mesh()
    CATALOGUE[name](m, lod)
    return m


@lru_cache(maxsize=8)
def table(epoch):
    with np.load(WORK / "mobilier.npz") as f:
        return {k: f[f"{k}_{epoch}"] for k in ("type", "x", "y", "cap", "z", "ligne", "ligne_off", "ligne_type")}


def placements(polygon, epoch):
    t = table(str(epoch))
    if not len(t["x"]):
        return []
    k = np.nonzero(shapely.intersects_xy(polygon, t["x"] + 1.3e-4, t["y"] + 1.7e-4))[0]
    if not len(k):
        return []
    z = np.where(np.isfinite(t["z"][k]), t["z"][k], ground.ground_z(t["x"][k], t["y"][k], epoch))
    out = []
    for i, zi in zip(k, z):
        a = -math.radians(t["cap"][i])  # cap : azimut du regard, 0 au nord, sens horaire
        M = np.eye(4)
        M[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        M[:3, 3] = t["x"][i], t["y"][i], zi
        out.append((str(t["type"][i]), M))
    return out


def instances(polygon, epoch, lod=0):
    """Modèles utiles et placements : ([(nom, Mesh), ...], [(indice, matrice 4x4), ...])."""
    ps = placements(polygon, epoch)
    names = sorted({n for n, _ in ps})
    return [(n, model(n, lod)) for n in names], [(names.index(n), M) for n, M in ps]


# ---------------------------------------------------------------- garde-corps

RAILS = {"quai": (1.02, 1.5, "#2f3634"), "pont": (1.08, 2.2, "#54695c"), "basse": (0.42, 1.6, "#6b7276"), "barriere": (0.95, 1.5, "#4d5456"), "croix": (0.98, 1.6, "#55504b"),
         "trois_lisses": (0.95, 1.5, "#3f4643"),  # quai des Bateliers vers 1930
         "volutes": (0.95, 1.5, "#4b514c")}  # pont Sainte-Madeleine, photos de 1907 et 1968


def garde_corps(m, line, kind, epoch, lod):
    """Garde-corps de fer le long d'une ligne : poteaux, lisses et barreaux."""
    h, pas, tint = RAILS[kind]
    L = line.length
    n = max(round(L / pas), 1)
    s = np.linspace(0, L, n + 1)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    P = np.c_[p, ground.ground_z(p[:, 0], p[:, 1], epoch)]
    k = (6, 4, 3)[lod]
    for q in P:
        rod(m, q, q + Z * h, 0.024 if kind != "pont" else 0.04, "fer_forge", tint, k)
    lisses = {"basse": (h,), "barriere": (h, 0.5), "croix": (h, 0.14), "trois_lisses": (h, 0.62, 0.3)}.get(kind, (h, h - 0.14, 0.12))
    for z in lisses:
        pipe(m, P + Z * z, 0.022 if z == h else 0.013, "fer_forge", tint, k)
    if kind == "croix" and lod < 2:
        for a, b in zip(P[:-1], P[1:]):
            rod(m, a + Z * 0.14, b + Z * h, 0.012, "fer_forge", tint, 4)
            rod(m, a + Z * h, b + Z * 0.14, 0.012, "fer_forge", tint, 4)
    if kind == "volutes" and lod < 2:  # deux ondes croisées et un anneau au milieu du panneau
        for a, b in zip(P[:-1], P[1:]):
            u = np.linspace(0, 1, (15, 7)[lod])
            c = a + (b - a) * u[:, None]
            for s in (-1, 1):
                pipe(m, c + Z * (h * 0.5 + s * 0.26 * np.sin(2 * np.pi * u))[:, None], 0.009, "fer_forge", tint, 3)
            if lod == 0:
                d = (b - a) / np.linalg.norm(b - a)
                for q in (0.25, 0.75):
                    pipe(m, arc(a + (b - a) * q + Z * h * 0.5, 0.11, 0, 360, 10, u=d), 0.008, "fer_forge", tint, 3)
    if lod == 0 and kind in ("quai", "pont"):
        for a, b in zip(P[:-1], P[1:]):
            c = max(int(np.linalg.norm(b - a) / (0.14 if kind == "quai" else 0.30)), 2)
            for t in np.arange(1, c) / c:
                q = a + (b - a) * t
                rod(m, q + Z * 0.12, q + Z * (h - 0.14), 0.007, "fer_forge", tint, 3)
            if kind == "pont":
                d = (b - a) / np.linalg.norm(b - a)
                for t in np.arange(0.5, c) / c:
                    o = a + (b - a) * t + Z * (h * 0.5)
                    pipe(m, [o + (d * math.cos(u) + Z * math.sin(u)) * 0.13 for u in np.linspace(0, 2 * np.pi, 9)], 0.008, "fer_forge", tint, 3)


def cloture(m, line, kind, epoch, lod):
    """Clôture relevée sur photo, hauteur dans le nom : « planches_2.6 », palissade de chantier, ses poteaux à gauche du tracé ; « mur_3.7 », mur enduit ; « muret_0.5 », muret de pierre sous une rambarde de fer."""
    kind, h = kind.split("_")
    h, L = float(h), line.length
    pas = {"planches": (0.17, 2.0, 4.0), "mur": (2.0, 4.0, 8.0), "muret": (1.6, 1.6, 3.2)}[kind][lod]
    c = shapely.get_coordinates(line)
    if kind == "planches":
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, L, max(round(L / pas), 1) + 1)))
    else:  # un mur garde ses angles
        p = np.vstack([c[:1], *[a + (b - a) * np.linspace(0, 1, max(round(math.dist(a, b) / pas), 1) + 1)[1:, None] for a, b in zip(c[:-1], c[1:])]])
    n = len(p) - 1
    droit = [k in (0, n) or abs(ground.cross2(p[k] - p[k - 1], p[k + 1] - p[k])) < 1e-3 for k in range(n + 1)]
    z = ground.ground_z(p[:, 0], p[:, 1], epoch)
    for k, (a, b) in enumerate(zip(p[:-1], p[1:])):
        d = np.r_[b - a, 0]
        g = np.array([-d[1], d[0], 0]) / np.linalg.norm(d)  # à gauche du tracé
        o = np.r_[a, min(z[k], z[k + 1]) - 0.05]

        def pan(e, haut, bas, mat, tint, **x):
            """Morceau de demi-largeur e, prolongé d'autant à chaque angle."""
            u = d / np.linalg.norm(d) * e
            m.box(o - g * e - u * (not droit[k]) + Z * bas, d + u * ((not droit[k]) + (not droit[k + 1])), g * 2 * e, Z * haut, mat, tint, **x)
        if kind == "mur":
            pan(0.15, h + 0.05, 0, "enduit_vieux", "#a39b8d", skip="z")
            pan(0.21, 0.09, h + 0.05, "gres_taille", "#8f7f74")
            continue
        if kind == "muret":
            pan(0.13, h - 0.03, 0, "gres_taille", "#93847a", skip="z")
            pan(0.17, 0.08, h - 0.03, "gres_taille", "#a08f84")
            for s in ((0, 1) if k == n - 1 else (0,)):
                rod(m, o + d * s + Z * h, o + d * s + Z * (h + 0.5), 0.016, "fer_forge", "#3f4643", 6 if lod == 0 else 3)
            for q in (0.26, 0.5):
                rod(m, o + Z * (h + q), o + d + Z * (h + q), 0.016, "fer_forge", "#3f4643", 6 if lod == 0 else 3)
            continue
        r = math.sin(a[0] * 71.3 + a[1] * 37.7)  # planches un peu inégales, les mêmes à chaque calcul
        m.box(o, d * (0.94 if lod == 0 else 1), g * 0.025, Z * (h + 0.05 + 0.025 * r), "bois_brut", ("#7d766b", "#878073", "#746d63")[int((r + 1) * 1.49)], skip="z")
    if kind == "planches" and lod < 2:
        s = np.linspace(0, L, max(round(L / 2.4), 1) + 1)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        for a, b in zip(p[:-1], p[1:]):
            d = np.r_[b - a, 0]
            u = d / np.linalg.norm(d)
            g = np.array([-u[1], u[0], 0])
            o = np.r_[a, float(ground.ground_z(a[:1], a[1:], epoch)[0])] + g * 0.027
            m.box(o - Z * 0.05, u * 0.1, g * 0.1, Z * (h - 0.1), "bois_brut", "#6f685e", skip="z")
            for q in (0.45, h - 0.5):
                m.box(o + Z * q, d, g * 0.05, Z * 0.1, "bois_brut", "#6f685e")


def build(m, polygon, epoch, lod=0):
    vs, ps = instances(polygon, epoch, lod)
    arr = [v.arrays() for _, v in vs]
    for k, M in ps:
        stamp(m, arr[k], M)
    t = table(str(epoch))
    off = t["ligne_off"]
    for k in range(len(off) - 1):
        g = shapely.intersection(shapely.linestrings(t["ligne"][off[k]:off[k + 1]]), polygon)
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "LineString" and q.length > 0.5:
                kind = str(t["ligne_type"][k])
                if kind.startswith(("planches_", "mur_", "muret_")):
                    cloture(m, q, kind, epoch, lod)
                elif kind == "haie_basse":
                    hedge(m, q, 0.6, 0.7, lambda c: ground.ground_z(c[:, 0], c[:, 1], epoch) - 0.02, k, lod)
                else:
                    garde_corps(m, q, kind, epoch, lod)
    return m

from . import transports; CATALOGUE.update(transports.CATALOGUE)  # noqa: E402, E702 - véhicules, étals, vélos, cafés
