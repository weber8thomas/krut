"""Transports et vie de la rue avant-guerre : automobiles, camionnettes, voitures à cheval dételées, étals, vélos, cafés.

Mêmes conventions que furniture.py : modèle(m, lod), posé à l'origine, X vers la droite, Y vers l'avant, Z vers le haut.
Les carrosseries sont des formes courantes du début des années 1930, sans marque ni insigne.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .mesh import Mesh
from .trees import stamp, tube

X, Y, Z = np.eye(3)
NOIR, PNEU, NICKEL, VITRE, CUIR, ACIER, FER = "#17181a", "#2a2a2b", "#b3b0a6", "#39434a", "#4a2f24", "#a9adb0", "#3b3a38"


# ---------------------------------------------------------------- surfaces lisses

def vec(c):
    return np.asarray(c, "f8")


def rod(m, a, b, r, mat, tint, sides=6, r1=None):
    tube(m, np.array([a, b], "f8"), np.array([r, r if r1 is None else r1]), sides, mat, tint)


def pipe(m, pts, r, mat, tint, sides=6):
    tube(m, vec(pts), np.full(len(pts), float(r)), sides, mat, tint)


def courbe(pts, n):
    """Points d'une courbe lisse passant par `pts`."""
    p = vec(pts)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(t, p)(np.linspace(0, t[-1], n))


def lisse(P):
    """Normales d'une grille de points (I, J, 3), continues d'une maille à l'autre."""
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n = np.linalg.norm(N, axis=2, keepdims=True)
    N = N / np.maximum(n, 1e-9)
    for _ in range(2):  # points confondus, aux pôles ou aux bouts : la normale des voisins
        nul = np.linalg.norm(N, axis=2) < 0.5
        if not nul.any():
            break
        Q = np.pad(N, ((1, 1), (1, 1), (0, 0)), mode="edge")
        M = sum(Q[1 + a:Q.shape[0] - 1 + a, 1 + b:Q.shape[1] - 1 + b] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        N[nul] = (M / np.maximum(np.linalg.norm(M, axis=2, keepdims=True), 1e-9))[nul]
    return N


def nappe(m, P, mat, tint, N=None, garde=None, envers=False, coeur=None):
    """Grille de points (I, J, 3) en surface continue.

    N : normales, ou une direction ; coeur : point intérieur dont la surface s'éloigne ; garde : mailles à dessiner ; envers : double face."""
    P, N = vec(P), None if N is None else vec(N)
    if np.ndim(N) == 1:
        d, N = vec(N), lisse(P)
        N = -N if (N @ d).sum() < 0 else N
    elif N is None:
        N = lisse(P)
        if coeur is not None and ((P - vec(coeur)) * N).sum() < 0:
            N = -N
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    I, J = P.shape[:2]
    i, j = [a.ravel() for a in np.meshgrid(np.arange(I - 1), np.arange(J - 1), indexing="ij")]
    if garde is not None:
        k = np.asarray(garde, bool).ravel()
        i, j = i[k], j[k]
    if not len(i):
        return
    su = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, J // 2], axis=0), axis=1))]
    sv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[I // 2], axis=0), axis=1))]
    U = np.stack(np.meshgrid(su, sv, indexing="ij"), -1)
    f = lambda A: np.stack([A[i, j], A[i, j + 1], A[i + 1, j + 1], A[i, j], A[i + 1, j + 1], A[i + 1, j]], 1).reshape(-1, 3, A.shape[-1])
    p, n, u = f(P), f(np.broadcast_to(N, P.shape)), f(U)
    s = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * n.sum(1)).sum(1) < 0
    p[s], n[s], u[s] = p[s][:, ::-1], n[s][:, ::-1], u[s][:, ::-1]
    m.tris(p, u, mat, tint, n=n)
    if envers:
        m.tris(p[:, ::-1] - n[:, ::-1] * 0.006, u[:, ::-1], mat, tint, n=-n[:, ::-1])


def tour(m, c, prof, mat, tint, n=12, axe=Z, net=False, envers=False):
    """Solide de révolution autour de `axe`, profil [(rayon, cote), ...] dehors à droite ; net : arêtes vives."""
    c, axe = vec(c), vec(axe)
    k = int(np.argmax(np.abs(axe)))
    u = np.eye(3)[(k + 1) % 3]
    v = np.cross(axe, u)
    a = np.linspace(0, 2 * np.pi, n + 1)
    d = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    prof = vec(prof)
    for q in (np.stack([prof[:-1], prof[1:]], 1) if net else prof[None]):
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        nappe(m, c + d[:, None] * q[None, :, :1] + axe * q[None, :, 1:], mat, tint, N=d[:, None] * t[None, :, 1:] - axe * t[None, :, :1], envers=envers)


def disque(m, c, r, mat, tint, n=12, axe=Y):
    tour(m, c, [(r, 0), (0, 0)], mat, tint, n, axe)


def cadre(m, pts, mat, tint, sens, **k):
    """Polygone plan tourné vers la direction `sens`."""
    p = vec(pts)
    n = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
    m.poly(p if n @ vec(sens) > 0 else p[::-1], mat, tint, lm=False, **k)


def boite(m, x, y, z, mat, tint, skip=""):
    """Boîte par ses bornes (x0, x1), (y0, y1), (z0, z1)."""
    m.box((min(x), min(y), min(z)), X * abs(x[1] - x[0]), Y * abs(y[1] - y[0]), Z * abs(z[1] - z[0]), mat, tint, skip=skip)


def pose(m, k, at=(0, 0, 0), cap=0.0, roulis=0.0, tangage=0.0):
    """Copie d'un maillage : cap en degrés, sens horaire ; roulis : penche vers +X ; tangage : l'avant se lève."""
    c, s = math.cos(-math.radians(cap)), math.sin(-math.radians(cap))
    a, b = math.cos(math.radians(roulis)), math.sin(math.radians(roulis))
    p, q = math.cos(math.radians(tangage)), math.sin(math.radians(tangage))
    M = np.eye(4)
    M[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, p, -q], [0, q, p]]) @ np.array([[a, 0, b], [0, 1, 0], [-b, 0, a]])
    M[:3, 3] = at
    stamp(m, k, M)


# ---------------------------------------------------------------- roues

def roue(m, c, r, lod, jante, cote=1, rayons="fil", w=0.062, axe=X):
    """Roue d'automobile : pneu à flancs ronds, jante, rayons de fil, de bois, ou voile plein. `cote` : face visible."""
    c, axe = vec(c), vec(axe) * cote
    if lod == 2:
        disque(m, c + axe * w, r, "metal_peint", PNEU, 6, axe)
        disque(m, c + axe * (w + 0.01), r * 0.6, "metal_peint", jante, 6, axe)
        return
    n = (18, 7)[lod]
    q = r - 0.118
    tour(m, c, [(q, -w * 0.62), (r - 0.07, -w), (r - 0.014, -w * 0.82), (r, 0), (r - 0.014, w * 0.82), (r - 0.07, w), (q, w * 0.62)] if lod == 0 else [(r - 0.05, -w), (r, -w * 0.5), (r, w * 0.5), (r - 0.05, w), (q, w * 0.6)], "metal_peint", PNEU, n, axe)
    if lod == 0:
        tour(m, c, [(q + 0.004, w * 0.66), (q - 0.012, w * 0.62), (q - 0.026, 0), (q - 0.012, -w * 0.62)], "metal_peint", jante, n, axe, envers=False)
    if lod or rayons == "plein":
        tour(m, c, [(q + 0.004, w * 0.62), (q * 0.72, 0.012), (q * 0.45, 0.03), (0, 0.034)] if lod == 0 else [(q, w * 0.5), (0, 0.02)], "metal_peint", jante, n, axe)
        disque(m, c - axe * 0.01, q, "metal_peint", NOIR, 6, -axe)
    else:
        k = int(np.argmax(np.abs(axe)))
        u, v = np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]
        for i in range(20 if rayons == "fil" else 10):
            t = 2 * np.pi * i / (20 if rayons == "fil" else 10)
            e = c + (u * math.cos(t) + v * math.sin(t)) * (q - 0.02)
            if rayons == "fil":
                d = t + 0.5 * (1 if i % 2 else -1)
                rod(m, c + axe * (0.055 if i % 4 < 2 else -0.045) + (u * math.cos(d) + v * math.sin(d)) * 0.04, e, 0.0036, "metal_peint", jante, 3)
            else:
                rod(m, c, e, 0.022, "bois_peint", jante, 4)
        tour(m, c, [(0.05, -0.06), (0.05, 0.03)], "metal_peint", jante, 8, axe)
    if lod == 0:
        tour(m, c, [(0.062, 0.028), (0.058, 0.06), (0.034, 0.076), (0, 0.08)], "metal", NICKEL, 10, axe)


def roue_charron(m, c, r, lod, bois="#7a4a30", n=12, w=0.032):
    """Roue de charron d'axe X : jante de bois cerclée de fer, rais, moyeu tourné."""
    c = vec(c)
    if lod == 2:
        s = 1 if c[0] > 0 else -1
        tour(m, c + X * w * s, [(r, 0), (r - 0.09, 0)], "bois_peint", bois, 6, X * s)
        return
    k = (24, 10)[lod]
    tour(m, c, [(r - 0.012, -w), (r, -w), (r, w), (r - 0.012, w)] if lod == 0 else [(r, -w), (r, w)], "fer_forge", "#4a4540", k, X, net=True)
    tour(m, c, [(r - 0.075, -w), (r - 0.012, -w)], "bois_peint", bois, k, X, net=True)
    tour(m, c, [(r - 0.012, w), (r - 0.075, w)] + ([(r - 0.075, -w)] if lod == 0 else []), "bois_peint", bois, k, X, net=True)
    for i in range(n if lod == 0 else 8):
        t = 2 * np.pi * (i + 0.5) / (n if lod == 0 else 8)
        d = Y * math.cos(t) + Z * math.sin(t)
        rod(m, c + d * 0.05, c + d * (r - 0.07), 0.021, "bois_peint", bois, 5 if lod == 0 else 3, 0.016)
    tour(m, c, [(0, -0.13), (0.045, -0.13), (0.062, -0.1), (0.082, 0), (0.062, 0.1), (0.045, 0.13), (0, 0.13)] if lod == 0 else [(0.045, -0.13), (0.08, 0), (0.045, 0.13), (0, 0.13)], "bois_peint", bois, (10, 5)[lod], X)


# ---------------------------------------------------------------- automobiles

def aile(m, lod, x, pts, w, tint, ep=0.055, bavolet=0.0):
    """Aile bombée : crête relevée de profil [(y, z), ...], lissée, bord extérieur retombant ; bavolet : demi-largeur du châssis à rejoindre."""
    y, z = vec(pts).T
    s = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(z)))]
    t = np.linspace(0, s[-1], (12, 6)[lod])
    y, z = CubicSpline(s, y)(t), CubicSpline(s, z)(t)
    ty, tz = np.gradient(y), np.gradient(z)
    n = np.stack([np.zeros(len(t)), -tz, ty], 1) / np.hypot(ty, tz)[:, None]
    n *= np.sign(n[len(n) // 2, 2])
    sx = math.copysign(1, x)
    prof = ((-0.50, -0.3), (-0.30, 0.5), (0.06, 0.75), (0.34, 0.44), (0.49, -0.25), (0.51, -1.1)) if lod == 0 else ((-0.5, 0), (0, 0.7), (0.5, -0.7))
    P = np.array([[np.array([x + sx * u * w, yy, zz]) + q * d * ep for u, d in prof] for yy, zz, q in zip(y, z, n)])
    N = lisse(P)
    nappe(m, P, "metal_peint", tint, N=N * np.sign((N * n[:, None]).sum()), envers=True)
    if lod == 0:
        pipe(m, P[:, -1], 0.008, "metal_peint", tint, 3)
    if bavolet:
        k = [i for i in range(len(t)) if z[i] > 0.46]
        nappe(m, [[P[i, 0], np.array([sx * bavolet, y[i], max(0.44, z[i] - 0.30)])] for i in k], "metal_peint", tint, N=X * sx, envers=True)


def phare(m, c, lod, r=0.105, tint=NICKEL):
    """Phare obus, verre bombé tourné vers l'avant."""
    n = (14, 7)[min(lod, 1)]
    tour(m, c, [(0, -0.2), (r * 0.42, -0.185), (r * 0.78, -0.12), (r * 0.98, -0.03), (r * 1.05, 0.004), (r * 0.94, 0.018)] if lod == 0 else [(0, -0.2), (r * 0.8, -0.12), (r, 0)], "metal", tint, n, Y)
    tour(m, c, [(r * 0.95, 0.012), (r * 0.6, 0.03), (0, 0.038)] if lod == 0 else [(r, 0), (0, 0.02)], "verre", "#e4e0cf", n, Y)


def calandre(m, y, w, z0, z1, lod, tint="#4b4e4f"):
    """Radiateur : coquille nickelée arrondie en haut, faisceau sombre, volets fins, bouchon."""
    r = w * 0.55
    haut = [(w - r + r * math.cos(a), z1 - r * 0.7 + r * 0.7 * math.sin(a)) for a in np.linspace(0, np.pi / 2, (5, 3)[lod])]
    p = [(w * 0.94, z0)] + haut + [(-x, z) for x, z in haut[::-1]] + [(-w * 0.94, z0)]
    cadre(m, [(x, y + 0.012, z) for x, z in p], "metal_peint", tint, Y)
    n = np.array([(x, 0, max(z - z0 - 0.3, 0) * 0.9) for x, z in p])
    n /= np.linalg.norm(n, axis=1)[:, None]
    prof = (((0.012, -0.06), (1, 0)), ((0.018, 0.012), (0.9, 0.4)), ((0.006, 0.032), (0.1, 1)), ((-0.026, 0.024), (-0.5, 0.86)), ((-0.03, 0.012), (-1, 0))) if lod == 0 else (((0.014, -0.06), (1, 0)), ((0.006, 0.03), (0.4, 0.9)), ((-0.026, 0.014), (-0.5, 0.86)))
    P = [[np.array([q[0], y, q[1]]) + n[i] * a + Y * b for (a, b), _ in prof] for i, q in enumerate(p)]
    nappe(m, P, "metal", NICKEL, N=np.array([[n[i] * u + Y * v for _, (u, v) in prof] for i in range(len(p))]))
    if lod == 0:
        for x in np.linspace(-w * 0.8, w * 0.8, 12):
            zt = z1 - 0.03 - (0 if abs(x) < w - r else r * 0.7 - 0.7 * math.sqrt(max(r * r - (abs(x) - w + r) ** 2, 0)))
            boite(m, (x - 0.003, x + 0.003), (y + 0.012, y + 0.02), (z0 + 0.02, zt), "metal", "#8f8d86", skip="yzZ")
        tour(m, (0, y - 0.02, z1), [(0.03, 0.01), (0.034, 0.03), (0.03, 0.045), (0, 0.05)], "metal", NICKEL, 10)


def capot(m, a, b, lod, tint, ouies=True):
    """Capot entre deux coupes (y, demi-largeur, z bas, z haut, bombé), charnière au milieu et ouïes sur les flancs."""
    def coupe(y, w, z0, z1, r):
        d = [(w * 0.985, z0)] + [(w - r + r * math.cos(q), z1 - r * 0.62 - 0.02 + r * 0.62 * math.sin(q)) for q in np.linspace(0, np.pi / 2, (6, 3)[lod])] + [(0, z1)]
        return [(x, y, z) for x, z in d] + [(-x, y, z) for x, z in d[-2::-1]]
    P = np.array([coupe(*(vec(a) + (vec(b) - vec(a)) * t)) for t in np.linspace(0, 1, 3 if lod == 0 else 2)])
    nappe(m, P, "metal_peint", tint, coeur=(0, (a[0] + b[0]) / 2, a[2]))
    if lod or not ouies:
        return
    pipe(m, P[:, P.shape[1] // 2] + Z * 0.002, 0.006, "metal", NICKEL, 4)
    w = lambda y: a[1] + (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0])
    za, zb = max(a[2], b[2]) + 0.1, min(a[3], b[3]) - 0.19
    for y in np.linspace(a[0] + 0.14, b[0] - 0.12, 9):
        for s in (-1, 1):
            u, v = s * (w(y) + 0.001), s * (w(y) + 0.013)
            cadre(m, [(u, y - 0.012, za), (v, y + 0.014, za), (v, y + 0.014, zb), (u, y - 0.012, zb)], "metal_peint", tint, X * s)
            cadre(m, [(v, y + 0.014, za), (u - s * 0.004, y + 0.015, za), (u - s * 0.004, y + 0.015, zb), (v, y + 0.014, zb)], "metal_peint", "#0c0c0d", Y)


def train(m, lod, V, A, voie, r, ailes, jante, rayons="fil", w=0.27):
    """Roues, essieux, ailes d'une pièce avec le marchepied, longerons."""
    for y in (V, A):
        for s in (-1, 1):
            roue(m, (s * voie / 2, y, r), r, lod, jante, s, rayons)
        rod(m, (-voie / 2, y, r), (voie / 2, y, r), 0.03, "metal_peint", NOIR, 4)
    xa, h = voie / 2 + 0.03, 2 * r + 0.115
    for s in (-1, 1):
        aile(m, lod, s * xa, [(V + r + 0.13, r - 0.02), (V + 0.31, r + 0.36), (V + 0.01, h), (V - 0.31, r + 0.355), (V - 0.55, 0.46), (V - 0.74, 0.35)], w, ailes, bavolet=0.40)
        aile(m, lod, s * xa, [(A + 0.62, 0.35), (A + 0.47, 0.50), (A + 0.28, r + 0.375), (A - 0.03, h), (A - 0.33, r + 0.32), (A - 0.47, r - 0.05)], w, ailes)
        boite(m, (s * (xa - w / 2), s * (xa + w / 2)), (A + 0.60, V - 0.72), (0.325, 0.353), "metal_peint", ailes)
        boite(m, (s * 0.40, s * (xa - w / 2 + 0.01)), (A + 0.45, V - 0.6), (0.34, 0.47), "metal_peint", ailes, skip="z")  # bas de caisse
        if lod == 0:
            for k in range(5):
                boite(m, (s * (xa - 0.09 + k * 0.045) - 0.006, s * (xa - 0.09 + k * 0.045) + 0.006), (A + 0.64, V - 0.76), (0.353, 0.357), "metal_peint", "#2e2f30", skip="xXyYz")
        boite(m, (s * 0.34, s * 0.40), (A - 0.42, V + 0.45), (0.36, 0.47), "metal_peint", NOIR)


def caisse(m, lod, coupes, tint, toit, vitres, z0v, z1v, n=(6, 2), arrondi=0):
    """Caisse fermée d'une seule nappe : flancs, montants et pavillon ; glaces en retrait dans leurs baies.

    coupes, d'arrière en avant : (y, demi-largeur en bas, à la ceinture, au toit, z bas, z ceinture, z toit). vitres : [(y0, y1), ...], hauteur z0v à z1v.
    arrondi : nombre d'intervalles, depuis l'arrière, à lisser par une coupe de plus."""
    C = vec(coupes)
    if arrondi and lod == 0:
        y = np.sort(np.r_[C[:, 0], (C[:arrondi, 0] + C[1:arrondi + 1, 0]) / 2])
        C = np.c_[y, PchipInterpolator(C[:, 0], C[:, 1:])(y)]
    ys = sorted({*C[:, 0], *(y for v in vitres for y in v)})
    P = []
    for y in ys:
        w0, w1, w2, z0, zc, zt = (float(np.interp(y, C[:, 0], C[:, j])) for j in range(1, 7))
        r = min(0.15, zt - zc - 0.02)
        a = min(max((z0v - zc) / (zt - zc), 0.05), 0.9)
        b = min(max((z1v - zc) / (zt - zc), a + 0.05), 0.95)
        d = [(w0, z0), (w0 + (w1 - w0) * 0.75, z0 + (zc - z0) * 0.4), (w1, zc), (w1 + (w2 - w1) * a, zc + (zt - zc) * a), (w1 + (w2 - w1) * b, zc + (zt - zc) * b)]
        d += [(w2 - r + r * math.cos(q), zt - 0.035 - r * 0.62 + r * 0.62 * math.sin(q)) for q in np.linspace(0.15, np.pi / 2, n[lod])] + [(0, zt)]
        P.append([(x, y, z) for x, z in d] + [(-x, y, z) for x, z in d[-2::-1]])
    P = np.array(P)
    J = P.shape[1]
    N = lisse(P)
    N = N if N[:, J // 2, 2].mean() > 0 else -N
    jour = np.zeros((len(ys) - 1, J - 1), bool)
    for i, (a, b) in enumerate(zip(ys, ys[1:])):
        if any(a >= u - 1e-6 and b <= v + 1e-6 for u, v in vitres):
            jour[i, 3] = jour[i, J - 5] = True
    pav = np.zeros_like(jour)
    pav[:, 5:J - 6] = True
    nappe(m, P, "metal_peint", tint, N=N, garde=~jour & ~pav)
    nappe(m, P, *toit, N=N, garde=pav)
    for u, v in vitres:
        i0, i1 = ys.index(u), ys.index(v)
        for s, lo, hi in ((1, 3, 4), (-1, J - 4, J - 5)):
            q = vec([P[i0, lo], P[i1, lo], P[i1, hi], P[i0, hi]])
            k = q - X * s * 0.022
            cadre(m, k, "verre", VITRE, X * s)
            for a in range(4 if lod == 0 else 0):
                b = (a + 1) % 4
                cadre(m, [q[a], q[b], k[b], k[a]], "metal_peint", tint, k.mean(0) - (q[a] + q[b]) / 2)
            if lod:
                cadre(m, q - X * s * 0.003, "verre", VITRE, X * s)
    cadre(m, P[0], "metal_peint", tint, -Y)
    cadre(m, P[-1], "metal_peint", tint, Y)


def loin(m, tint, ailes, jante, toit, corps, cabine, vitre, roues, r, voie):
    """Automobile vue de loin (niveau 2). corps et cabine : [(y, demi-largeur, z bas, z haut), ...] d'arrière en avant ; vitre : (z0, z1)."""
    for S, dessus in ((corps, ("metal_peint", tint)), (cabine, toit)):
        P = [vec([(w, y, a), (w, y, b), (-w, y, b), (-w, y, a)]) for y, w, a, b in S]
        for p, q in zip(P, P[1:]):
            m.quad(p[0], q[0], q[1], p[1], "metal_peint", tint)
            m.quad(p[1], q[1], q[2], p[2], *dessus)
            m.quad(p[2], q[2], q[3], p[3], "metal_peint", tint)
        cadre(m, P[0], "metal_peint", tint, -Y)
        cadre(m, P[-1], "metal_peint", tint, Y)
    if vitre:
        i = [k for k in range(len(cabine) - 1) if min(cabine[k][3], cabine[k + 1][3]) > vitre[1]]
        (y0, w0), (y1, w1) = cabine[i[0]][:2], cabine[i[-1] + 1][:2]
        for s in (-1, 1):
            cadre(m, [(s * (w0 + 0.006), y0 + 0.1, vitre[0]), (s * (w1 + 0.006), y1 - 0.06, vitre[0]), (s * (w1 + 0.006), y1 - 0.06, vitre[1]), (s * (w0 + 0.006), y0 + 0.1, vitre[1])], "verre", VITRE, X * s)
        y, w = cabine[-1][:2]
        cadre(m, [(-w * 0.86, y + 0.02, vitre[0]), (w * 0.86, y + 0.02, vitre[0]), (w * 0.86, y + 0.008, vitre[1]), (-w * 0.86, y + 0.008, vitre[1])], "verre", VITRE, Y)
    for s in (-1, 1):
        for y in roues:
            roue(m, (s * voie / 2, y, r), r, 2, jante, s)
            q = [(y + r + 0.12, r), (y + 0.24, 2 * r + 0.05), (y - 0.24, 2 * r + 0.05), (y - r - 0.16, r)]
            for a, b in zip(q, q[1:]):
                u, v = s * voie / 2 - 0.12, s * voie / 2 + 0.16
                cadre(m, [(u, *a), (v, *a), (v, *b), (u, *b)], "metal_peint", ailes, (0, 0, 1) if a[1] == b[1] else (0, np.sign((a[0] + b[0]) / 2 - y), 0.5))
        x = s * voie / 2
        cadre(m, [(x - 0.13, roues[1] + r, 0.35), (x + 0.13, roues[1] + r, 0.35), (x + 0.13, roues[0] - r, 0.35), (x - 0.13, roues[0] - r, 0.35)], "metal_peint", ailes, Z)


def pare_brise(m, lod, y0, y1, w0, w1, z0, z1, tint):
    """Pare-brise plat légèrement incliné, cadre, essuie-glace, visière."""
    a, b, c, d = vec((w0, y0, z0)), vec((-w0, y0, z0)), vec((-w1, y1, z1)), vec((w1, y1, z1))
    n = np.cross(b - a, d - a)
    n /= np.linalg.norm(n)
    n = n if n[1] > 0 else -n
    cadre(m, [p + n * 0.004 for p in (a, b, c, d)], "verre", VITRE, Y)
    if lod == 0:
        for p, q in ((a, b), (b, c), (c, d), (d, a)):
            rod(m, p + n * 0.006, q + n * 0.006, 0.012, "metal_peint", tint, 4)
        o = (c + d) / 2 + X * 0.22 + n * 0.02 - Z * 0.01
        rod(m, o, o - Z * 0.24 + X * 0.09, 0.004, "metal_peint", NOIR, 3)
    m.box((-w1 - 0.03, y1 - 0.02, z1 + 0.012), X * (2 * w1 + 0.06), Y * 0.13 - Z * 0.03, Z * 0.018, "metal_peint", tint)


def details(m, cotes, traits, feu):
    """Jours de portière (traits minces sur la tôle), poignées nickelées, feu arrière et plaque sans chiffres."""
    for s in (-1, 1):
        for p in traits:
            pipe(m, [(s * x, y, z) for x, y, z in p], 0.0045, "metal_peint", "#0b0b0c", 3)
        for x, y, z in cotes:
            c = vec((s * x, y, z))
            rod(m, c, c + X * s * 0.04, 0.008, "metal", NICKEL, 4)
            rod(m, c + X * s * 0.04 + Y * 0.012, c + X * s * 0.034 - Y * 0.09, 0.009, "metal", NICKEL, 5, 0.006)
    if feu:
        x, y, z = feu
        tour(m, (x, y, z), [(0.035, 0), (0.035, 0.05), (0, 0.055)], "metal_peint", "#7a1f1a", 8, -Y)
        boite(m, (x - 0.16, x + 0.16), (y - 0.03, y - 0.018), (z - 0.17, z - 0.06), "metal_peint", "#1b1c1e")


def pare_chocs(m, lod, y, z, w=0.72, sens=1):
    """Deux lames nickelées, bouts repliés, sur leurs ferrures."""
    x = np.linspace(-w, w, 7 if lod == 0 else 2)
    for dz, h in ((0, 0.045), (0.07, 0.045)) if lod == 0 else ((0, 0.1),):
        f = lambda q: y - sens * 0.10 * (abs(q) / w) ** 3
        nappe(m, [[(q, f(q), z + dz), (q, f(q), z + dz + h)] for q in x], "metal", NICKEL, N=np.tile(Y * sens, (len(x), 2, 1)), envers=lod == 0)
    for s in (-0.37, 0.37):
        boite(m, (s - 0.02, s + 0.02), (y - sens * 0.006, y - sens * 0.30), (z + 0.03, z + 0.08), "metal_peint", NOIR)


def nez(m, lod, y, bas=0.5, w=0.29, z=1.06, zp=0.83, plaque=True):
    """Calandre, phares sur leur barre, cornes de châssis, avertisseur, plaque."""
    calandre(m, y, w, bas, z, lod)
    for s in (-1, 1):
        phare(m, (s * 0.43, y + 0.05, zp), lod)
        rod(m, (s * 0.43, y - 0.02, zp - 0.09), (s * 0.40, y - 0.03, 0.60), 0.016, "metal", NICKEL, (5, 3)[lod])
        pipe(m, [(s * 0.37, y - 0.3, 0.44), (s * 0.37, y + 0.1, 0.43), (s * 0.37, y + 0.24, 0.37)], 0.03, "metal_peint", NOIR, (5, 3)[lod])
    if lod == 0:
        rod(m, (-0.43, y - 0.02, zp - 0.1), (0.43, y - 0.02, zp - 0.1), 0.013, "metal", NICKEL, 6)
        tour(m, (0.345, y - 0.04, 0.63), [(0.012, 0), (0.014, 0.10), (0.03, 0.16), (0.052, 0.19), (0.03, 0.17)], "metal", NICKEL, 10, Y)
        if plaque:
            boite(m, (-0.22, 0.22), (y + 0.37, y + 0.382), (0.29, 0.40), "metal_peint", "#1b1c1e")


def berline(m, lod, tint="#1c1d20", ailes=NOIR, jante="#8a8578", toit=("tissu", "#26241f"), rayons="fil", filet="#a9a18c"):
    """Conduite intérieure à quatre portes, vers 1930 : 3,95 m hors tout, caisse haute à angles ronds, ailes tombantes, roue de secours derrière."""
    r, V, A, voie = 0.36, 1.28, -1.22, 1.28
    if lod == 2:
        loin(m, tint, ailes, jante, toit, [(-1.60, 0.56, 0.42, 1.02), (0.50, 0.60, 0.42, 1.06), (0.60, 0.42, 0.45, 1.06), (1.44, 0.29, 0.5, 1.02)], [(-1.56, 0.53, 1.0, 1.45), (-1.35, 0.60, 1.0, 1.64), (0.36, 0.59, 1.0, 1.62)], (1.12, 1.48), (V, A), r, voie)
        return
    train(m, lod, V, A, voie, r, ailes, jante, rayons)
    capot(m, (0.52, 0.42, 0.50, 1.09, 0.20), (1.40, 0.29, 0.50, 1.04, 0.17), lod, tint)
    nez(m, lod, 1.42)
    C = [(-1.64, 0.42, 0.48, 0.42, 0.46, 0.98, 1.34), (-1.59, 0.48, 0.565, 0.50, 0.44, 1.00, 1.53), (-1.42, 0.52, 0.615, 0.56, 0.42, 1.02, 1.62), (-1.05, 0.55, 0.65, 0.595, 0.40, 1.03, 1.655), (-0.42, 0.60, 0.665, 0.61, 0.40, 1.04, 1.67),
         (0.10, 0.60, 0.65, 0.60, 0.40, 1.04, 1.66), (0.34, 0.58, 0.63, 0.585, 0.40, 1.05, 1.625)]
    caisse(m, lod, C, tint, toit, [(-0.98, -0.46), (-0.38, 0.26)], 1.11, 1.50)
    capot(m, (0.33, 0.625, 0.42, 1.10, 0.20), (0.53, 0.43, 0.48, 1.095, 0.20), lod, tint, ouies=False)  # auvent
    pare_brise(m, lod, 0.385, 0.35, 0.53, 0.51, 1.115, 1.50, tint)
    cadre(m, [(-0.26, -1.652, 1.16), (0.26, -1.652, 1.16), (0.26, -1.650, 1.31), (-0.26, -1.650, 1.31)], "verre", VITRE, -Y)
    for s in (-1, 1):  # moulure de ceinture
        y = np.linspace(-1.60, 0.33, 9 if lod == 0 else 3)
        pipe(m, np.c_[s * (np.interp(y, *vec(C)[:, [0, 2]].T) + 0.002), y, np.interp(y, *vec(C)[:, [0, 5]].T)], 0.010, "metal_peint", filet, 4 if lod == 0 else 3)
    roue(m, (0, -1.79, 0.80), r - 0.01, lod, jante, 1, rayons, axe=-Y)
    if lod == 0:
        rod(m, (0, -1.60, 0.80), (0, -1.80, 0.80), 0.04, "metal_peint", NOIR, 6)
        details(m, [(0.655, y, 0.96) for y in (-0.33, -0.50)], [[(0.602, -0.42, 0.42), (0.654, -0.42, 0.66), (0.668, -0.42, 1.03), (0.655, -0.42, 1.10), (0.614, -0.42, 1.52)], [(0.585, 0.30, 0.42), (0.622, 0.30, 0.66), (0.636, 0.30, 1.05)],
                                                                  [(0.632, -1.02, 0.80), (0.654, -1.02, 1.03), (0.643, -1.02, 1.10), (0.603, -1.02, 1.52)]], (-0.50, -1.66, 0.66))
    pare_chocs(m, lod, 1.82, 0.40)
    pare_chocs(m, lod, -2.06, 0.42, sens=-1)


def coach(m, lod, tint="#5b2126", ailes=NOIR, jante="#b9ad92"):
    """Coach à deux portes de 1933-1934 : pavillon de tôle fuyant, coffre arrondi, roues à voile plein, calandre inclinée."""
    r, V, A, voie = 0.34, 1.24, -1.16, 1.26
    toit = ("metal_peint", tint)
    if lod == 2:
        loin(m, tint, ailes, jante, toit, [(-1.78, 0.42, 0.44, 0.80), (-1.35, 0.58, 0.42, 1.00), (0.48, 0.60, 0.42, 1.03), (1.42, 0.29, 0.5, 0.98)], [(-1.45, 0.46, 0.96, 1.12), (-1.0, 0.58, 0.96, 1.55), (0.32, 0.58, 0.96, 1.54)], (1.08, 1.42), (V, A), r, voie)
        return
    train(m, lod, V, A, voie, r, ailes, jante, "plein")
    capot(m, (0.50, 0.44, 0.48, 1.05, 0.24), (1.38, 0.30, 0.48, 0.99, 0.20), lod, tint)
    nez(m, lod, 1.40, bas=0.46, w=0.30, z=1.01, zp=0.80)
    C = [(-1.86, 0.36, 0.42, 0.36, 0.46, 0.70, 0.84), (-1.80, 0.44, 0.52, 0.42, 0.44, 0.76, 1.00), (-1.62, 0.48, 0.58, 0.47, 0.42, 0.86, 1.20), (-1.36, 0.52, 0.62, 0.52, 0.41, 0.95, 1.40), (-1.02, 0.55, 0.645, 0.565, 0.40, 1.00, 1.53), (-0.40, 0.60, 0.66, 0.60, 0.40, 1.01, 1.585),
         (0.10, 0.60, 0.65, 0.595, 0.40, 1.01, 1.57), (0.34, 0.58, 0.63, 0.58, 0.40, 1.015, 1.53)]
    caisse(m, lod, C, tint, toit, [(-1.00, -0.52), (-0.43, 0.26)], 1.08, 1.42, arrondi=4)
    capot(m, (0.33, 0.625, 0.42, 1.06, 0.24), (0.51, 0.45, 0.46, 1.055, 0.24), lod, tint, ouies=False)
    pare_brise(m, lod, 0.40, 0.335, 0.53, 0.50, 1.075, 1.42, tint)
    cadre(m, [(-0.24, -1.55, 1.265), (0.24, -1.55, 1.265), (0.24, -1.385, 1.392), (-0.24, -1.385, 1.392)], "verre", VITRE, -Y + Z)
    if lod == 0:
        details(m, [(0.652, -0.36, 0.94)], [[(0.602, -0.47, 0.42), (0.648, -0.47, 0.64), (0.663, -0.47, 1.01), (0.650, -0.47, 1.08), (0.610, -0.47, 1.44)], [(0.585, 0.30, 0.42), (0.622, 0.30, 0.64), (0.634, 0.30, 1.01)]], (-0.42, -1.83, 0.62))
        pipe(m, [(-0.40, -1.835, 0.80), (0, -1.865, 0.82), (0.40, -1.835, 0.80)], 0.0045, "metal_peint", "#0b0b0c", 3)  # malle
    pare_chocs(m, lod, 1.80, 0.38)
    pare_chocs(m, lod, -2.08, 0.40, sens=-1)


def torpedo(m, lod, tint="#5a1f22", ailes=NOIR, jante="#8a8578", capote=True):
    """Torpédo à quatre places des années 1920, encore courant vers 1930 : caisse basse ouverte, pare-brise droit, capote de toile levée ou repliée."""
    r, V, A, voie, toile = 0.36, 1.26, -1.18, 1.28, "#4d483d"
    if lod == 2:
        loin(m, tint, ailes, jante, ("tissu", toile), [(-1.58, 0.52, 0.42, 1.02), (0.45, 0.60, 0.42, 1.03), (0.55, 0.40, 0.5, 1.03), (1.40, 0.28, 0.5, 0.98)], [(-1.60, 0.56, 1.0, 1.5), (-1.35, 0.60, 1.0, 1.64), (0.32, 0.60, 1.48, 1.56)] if capote else [(-1.62, 0.6, 1.0, 1.16), (-1.35, 0.6, 1.0, 1.16)], None, (V, A), r, voie)
        return
    train(m, lod, V, A, voie, r, ailes, jante, "bois")
    capot(m, (0.50, 0.40, 0.50, 1.03, 0.18), (1.36, 0.28, 0.50, 0.99, 0.16), lod, tint)
    nez(m, lod, 1.38, z=1.01, zp=0.80)
    capot(m, (0.22, 0.60, 0.42, 1.07, 0.16), (0.51, 0.41, 0.48, 1.035, 0.18), lod, tint, ouies=False)
    # Baignoire : tôle dehors, bord roulé, garniture dedans, fond arrière arrondi, en une seule nappe
    n = (9, 3)[lod]
    a = np.linspace(0, np.pi / 2, n)
    plan = [(0.60, 0.24), (0.62, -0.4), (0.61, -0.95)] + [(0.61 - 0.24 + 0.24 * math.cos(q), -1.34 - 0.24 * math.sin(q)) for q in a] + [(0, -1.60)]
    plan = vec(plan + [(-x, y) for x, y in plan[-2::-1]])
    t = np.gradient(plan, axis=0)
    e = np.stack([-t[:, 1], t[:, 0]], 1) / np.hypot(*t.T)[:, None]
    e *= np.sign((e * (plan - (0, -0.6))).sum())
    for prof, mat, c in (([(-0.07, 0.42), (-0.015, 0.64), (0, 0.86), (0, 1.0), (-0.012, 1.03), (-0.035, 1.03)], "metal_peint", tint), ([(-0.035, 1.03), (-0.05, 1.01), (-0.055, 0.52)], "tissu", CUIR)):
        P = np.array([[(*(p + q * d), z) for d, z in prof] for p, q in zip(plan, e)])
        nappe(m, P, mat, c, **({"coeur": (0, -0.6, 0.6)} if mat == "metal_peint" else {"N": np.array([[(*(-q), 0.2)] * len(prof) for q in e])}))
    cadre(m, [(-0.56, -1.5, 0.53), (0.56, -1.5, 0.53), (0.56, 0.24, 0.53), (-0.56, 0.24, 0.53)], "bois_brut", "#3a332c", Z)
    boite(m, (-0.56, 0.56), (0.20, 0.24), (0.5, 1.04), "bois_peint", "#3b2a20")
    for y, z in ((-0.42, 0.58), (-1.26, 0.62)):  # banquettes de cuir
        boite(m, (-0.55, 0.55), (y - 0.05, y + 0.41), (z, z + 0.16), "tissu", CUIR)
        x = np.linspace(-0.55, 0.55, 9 if lod == 0 else 2)
        P = np.array([[(q, y - 0.05 - 0.10 * u, z + 0.12 + 0.36 * u) for u in (0, 0.5, 1)] for q in x])
        nappe(m, P, "tissu", CUIR, N=Y)
        nappe(m, P - Y * 0.10, "tissu", CUIR, N=-Y)
        nappe(m, [[P[i, -1], P[i, -1] - Y * 0.05 + Z * 0.025, P[i, -1] - Y * 0.10] for i in range(len(x))], "tissu", CUIR, N=Z)
    if lod == 0:
        k = Mesh()
        pipe(k, [(0.19 * math.cos(q), 0.19 * math.sin(q), 0) for q in np.linspace(0, 2 * np.pi, 17)], 0.011, "bois_brut", "#2a211b", 5)
        for q in (0.5, 2.6, 4.7):
            rod(k, (0, 0, -0.01), (0.19 * math.cos(q), 0.19 * math.sin(q), 0), 0.007, "metal", NICKEL, 4)
        rod(k, (0, 0, -0.5), (0, 0, 0), 0.016, "metal_peint", NOIR, 6)
        pose(m, k, (-0.27, -0.02, 1.06), tangage=43)
    for s in (-1, 1):  # pare-brise droit à cadre nickelé
        cadre(m, [(0.55, 0.30 + 0.004 * s, 1.07), (-0.55, 0.30 + 0.004 * s, 1.07), (-0.54, 0.25 + 0.004 * s, 1.47), (0.54, 0.25 + 0.004 * s, 1.47)], "verre", "#76858a", Y * s)
        rod(m, (s * 0.555, 0.31, 0.96), (s * 0.545, 0.25, 1.48), 0.012, "metal", NICKEL, (5, 3)[lod])
    for z, y in ((1.07, 0.30), (1.48, 0.25)):
        rod(m, (-0.55, y, z), (0.55, y, z), 0.011, "metal", NICKEL, (5, 3)[lod])
    if capote:
        P = []
        for i, (y, h) in enumerate(((-1.72, 1.12), (-1.62, 1.50), (-1.34, 1.66), (-0.75, 1.70), (-0.15, 1.68), (0.34, 1.54))):
            d = [(1.0, -0.17 if i else -0.05), (0.99, -0.06), (0.88, -0.012), (0.5, 0.0), (0, 0.012)] if lod == 0 else [(1.0, -0.15), (0.9, -0.01), (0, 0.01)]
            w = 0.62 if i else 0.54
            P.append([(w * u, y, h + v) for u, v in d] + [(-w * u, y, h + v) for u, v in d[-2::-1]])
        nappe(m, P, "tissu", toile, coeur=(0, -0.6, 1.2), envers=True)
        for s in (-1, 1):  # joues arrière et arceaux de frêne
            cadre(m, [(s * 0.61, -1.50, 1.04), (s * 0.62, -1.20, 1.04), (s * 0.615, -1.10, 1.56), (s * 0.615, -1.34, 1.52), (s * 0.60, -1.60, 1.38)], "tissu", toile, X * s)
            cadre(m, [(s * 0.605, -1.50, 1.04), (s * 0.615, -1.20, 1.04), (s * 0.61, -1.10, 1.56), (s * 0.61, -1.34, 1.52), (s * 0.595, -1.60, 1.38)], "tissu", toile, -X * s)
            for y, z in ((-0.72, 1.66), (-0.15, 1.63)):
                rod(m, (s * 0.60, -0.95, 1.04), (s * 0.595, y, z), 0.011, "bois_brut", "#7d6446", (4, 3)[lod])
        cadre(m, [(-0.22, -1.688, 1.27), (0.22, -1.688, 1.27), (0.22, -1.652, 1.42), (-0.22, -1.652, 1.42)], "verre", VITRE, -Y)
    else:
        a = np.linspace(-0.9, math.pi + 0.9, (9, 5)[lod])
        P = np.array([[(x, -1.50 - 0.15 * math.cos(q) * (1 if abs(x) < 0.5 else 0.8), 1.10 + 0.085 * math.sin(q)) for q in a] for x in np.linspace(-0.62, 0.62, (7, 3)[lod])])
        nappe(m, P, "tissu", toile, coeur=(0, -1.50, 1.10))
        cadre(m, P[-1], "tissu", toile, X)
        cadre(m, P[0], "tissu", toile, -X)
    roue(m, (0, -1.79, 0.74), r - 0.01, lod, jante, 1, "bois", axe=-Y)
    if lod == 0:
        details(m, [(0.618, y, 0.93) for y in (-0.48, 0.08)], [[(0.555, y, 0.44), (0.602, y, 0.64), (0.618, y, 0.86), (0.618, y, 1.0)] for y in (-0.93, -0.38, -0.30, 0.16)], (-0.48, -1.60, 0.66))
    pare_chocs(m, lod, 1.78, 0.40)


def camionnette(m, lod, tint="#3c4a3f", ailes=NOIR, jante="#6d685d", bachee=False):
    """Camionnette de livraison de 4,3 m sur châssis d'automobile : fourgon de tôle, ou plateau à ridelles bâché."""
    r, V, A, voie = 0.37, 1.28, -1.42, 1.32
    if lod == 2:
        w = 0.76 if bachee else 0.74
        loin(m, tint, ailes, jante, ("tissu", "#7c7560") if bachee else ("metal_peint", "#8d8674"), [(-2.16, w, 0.55, 1.12), (0.45, 0.64, 0.45, 1.1), (0.55, 0.42, 0.5, 1.1), (1.44, 0.3, 0.5, 1.04)], [(-2.16, w, 1.1, 1.95), (-0.64, w, 1.1, 1.95), (-0.60, 0.64, 1.1, 1.80), (0.36, 0.63, 1.1, 1.76)], None, (V, A), r, voie)
        for s in (-1, 1):
            cadre(m, [(s * 0.66, -0.42, 1.16), (s * 0.66, 0.26, 1.16), (s * 0.66, 0.26, 1.58), (s * 0.66, -0.42, 1.58)], "verre", VITRE, X * s)
        cadre(m, [(-0.55, 0.37, 1.16), (0.55, 0.37, 1.16), (0.55, 0.37, 1.6), (-0.55, 0.37, 1.6)], "verre", VITRE, Y)
        return
    train(m, lod, V, A, voie, r, ailes, jante, "bois" if bachee else "plein")
    capot(m, (0.52, 0.42, 0.52, 1.11, 0.18), (1.40, 0.30, 0.52, 1.06, 0.16), lod, tint)
    nez(m, lod, 1.42, z=1.08)
    C = [(-0.62, 0.62, 0.66, 0.63, 0.44, 1.06, 1.78), (-0.20, 0.62, 0.67, 0.64, 0.44, 1.07, 1.80), (0.34, 0.60, 0.65, 0.62, 0.44, 1.08, 1.75)]
    caisse(m, lod, C, tint, ("metal_peint", tint), [(-0.42, 0.24)], 1.14, 1.60)
    capot(m, (0.33, 0.645, 0.44, 1.125, 0.18), (0.53, 0.43, 0.50, 1.115, 0.18), lod, tint, ouies=False)
    pare_brise(m, lod, 0.385, 0.35, 0.57, 0.55, 1.14, 1.62, tint)
    if bachee:
        bache(m, lod, -2.18, -0.68, 0.76, 0.72, 1.12, 1.98, tint)
    else:
        C = [(-2.18, 0.62, 0.70, 0.64, 0.50, 1.10, 1.84), (-2.10, 0.64, 0.735, 0.68, 0.50, 1.12, 1.92), (-1.4, 0.66, 0.75, 0.70, 0.50, 1.12, 1.96), (-0.60, 0.70, 0.74, 0.69, 0.50, 1.12, 1.92)]
        caisse(m, lod, C, tint, ("metal_peint", "#8d8674"), [], 1.2, 1.7)
        y = np.linspace(-2.16, -0.62, 6 if lod == 0 else 2)
        for s in (-1, 1):
            cadre(m, [(s * 0.30 - 0.19, -2.186, 1.28), (s * 0.30 + 0.19, -2.186, 1.28), (s * 0.30 + 0.19, -2.186, 1.58), (s * 0.30 - 0.19, -2.186, 1.58)], "verre", VITRE, -Y)
            pipe(m, np.c_[s * (np.interp(y, *vec(C)[:, [0, 2]].T) + 0.002), y, np.full(len(y), 1.12)], 0.011, "metal_peint", "#a9a18c", (4, 3)[lod])
            for z in (0.7, 1.15, 1.6) if lod == 0 else ():
                boite(m, (s * 0.55, s * 0.65), (-2.20, -2.18), (z, z + 0.03), "metal_peint", NOIR)
        if lod == 0:
            rod(m, (0, -2.185, 0.52), (0, -2.185, 1.76), 0.006, "metal_peint", "#0b0b0c", 3)
            rod(m, (0.05, -2.21, 1.05), (0.05, -2.21, 1.2), 0.009, "metal", NICKEL, 5)
    if lod == 0:
        details(m, [(0.665, -0.40, 1.0)], [[(0.622, y, 0.46), (0.655, y, 0.69), (0.672, y, 1.07)] for y in (-0.50, 0.29)], (-0.5, -2.20, 0.60))
    pare_chocs(m, lod, 1.82, 0.42)


def bache(m, lod, y0, y1, w, z0, z1, z2, tint, toile="#7c7560", arceaux=4, plis=0.02, r=0.34):
    """Plateau de bois à ridelles, sous une bâche tendue sur arceaux ; la toile creuse entre deux arceaux."""
    boite(m, (-w, w), (y0, y1), (z0 - 0.07, z0), "bois_brut", "#6b563f")
    n = (4, 1)[lod]
    h = (z1 - z0) / n
    for k in range(n):
        z = (z0 + k * h, z0 + (k + 1) * h - 0.012 * (lod == 0))
        for s in (-1, 1):
            boite(m, (s * (w - 0.03), s * w), (y0, y1), z, "bois_peint", tint)
        boite(m, (-w, w), (y0 - 0.03, y0), z, "bois_peint", tint)
    for y in np.linspace(y0 + 0.05, y1 - 0.05, arceaux) if lod == 0 else ():
        for s in (-1, 1):
            boite(m, (s * w, s * (w + 0.024)), (y - 0.03, y + 0.03), (z0 - 0.05, z1 - 0.02), "fer_forge", FER)
    P = []
    for i, y in enumerate(np.linspace(y0 - 0.02, y1 + 0.02, 4 * (arceaux - 1) + 1 if lod == 0 else 2)):
        c = plis * (1 - math.cos(math.pi * i / 2)) if lod == 0 else 0
        d = [(w + 0.022, z1 - 0.09), (w + 0.02 - c, (z1 + z2) / 2)] + [(w + 0.015 - c - r + r * math.cos(q), z2 - r * 0.8 - c + r * 0.8 * math.sin(q)) for q in np.linspace(0.1, math.pi / 2, (6, 3)[lod])] + [(0, z2 + 0.03 - c)]
        P.append([(x, y, z) for x, z in d] + [(-x, y, z) for x, z in d[-2::-1]])
    P = np.array(P)
    nappe(m, P, "tissu", toile, coeur=(0, (y0 + y1) / 2, z1))
    cadre(m, P[-1], "tissu", toile, Y)
    cadre(m, P[0] - Y * 0.004, "tissu", "#6d6654", -Y)
    if lod == 0:
        for s in (-1, 1):
            rod(m, (s * w * 0.4, y0 - 0.03, z1 - 0.1), (s * w * 0.4, y0 - 0.03, z2 - 0.2), 0.012, "tissu", "#5d5748", 4)
            for y in np.linspace(y0 + 0.1, y1 - 0.1, 6):
                rod(m, (s * (w + 0.026), y, z1 - 0.08), (s * (w + 0.03), y, z1 - 0.22), 0.005, "tissu", "#b3a88c", 3)


def camion_bache(m, lod, tint="#4b3a2c", jante="#6d685d"):
    """Camion léger bâché, 5,5 m sur 2,1 : cabine de tôle, roues jumelées derrière ; gabarit de ceux de la rue des Bouchers (1930)."""
    r = 0.42
    if lod == 2:
        loin(m, tint, NOIR, jante, ("tissu", "#7c7560"), [(-2.95, 1.02, 0.8, 1.36), (0.95, 0.84, 0.66, 1.36), (1.0, 0.48, 0.66, 1.36), (1.95, 0.36, 0.66, 1.3)], [(-2.95, 1.04, 1.3, 2.38), (-0.22, 1.04, 1.3, 2.38), (-0.12, 0.84, 1.3, 2.14), (0.82, 0.82, 1.3, 2.1)], None, (1.75, -1.55), r, 1.66)
        for s in (-1, 1):
            cadre(m, [(s * 0.86, 0.06, 1.42), (s * 0.86, 0.72, 1.42), (s * 0.86, 0.72, 1.9), (s * 0.86, 0.06, 1.9)], "verre", VITRE, X * s)
        cadre(m, [(-0.72, 0.83, 1.42), (0.72, 0.83, 1.42), (0.72, 0.83, 1.92), (-0.72, 0.83, 1.92)], "verre", VITRE, Y)
        return
    for y, xs in ((1.75, (-0.80, 0.80)), (-1.55, (-0.92, -0.72, 0.72, 0.92))):
        for x in xs:
            roue(m, (x, y, r), r, max(lod, int(abs(x) == 0.72)), jante, 1 if x > 0 else -1, "plein", w=0.085)
        rod(m, (-0.8, y, r), (0.8, y, r), 0.05, "metal_peint", NOIR, 5)
    for s in (-1, 1):
        aile(m, lod, s * 0.82, [(2.30, 0.46), (2.10, 0.78), (1.76, 0.95), (1.43, 0.82), (1.14, 0.58), (0.92, 0.47)], 0.32, NOIR, bavolet=0.46)
        boite(m, (s * 0.67, s * 0.97), (0.14, 0.95), (0.44, 0.47), "metal_peint", NOIR)
        boite(m, (s * 0.38, s * 0.46), (-2.9, 2.05), (0.62, 0.76), "metal_peint", NOIR)
        phare(m, (s * 0.56, 2.02, 1.02), lod, 0.115)
        rod(m, (s * 0.56, 1.95, 0.94), (s * 0.46, 1.9, 0.72), 0.02, "metal_peint", NOIR, (5, 3)[lod])
    capot(m, (0.98, 0.48, 0.66, 1.36, 0.20), (1.92, 0.36, 0.66, 1.30, 0.18), lod, tint)
    calandre(m, 1.94, 0.36, 0.64, 1.33, lod)
    caisse(m, lod, [(-0.12, 0.80, 0.84, 0.82, 0.62, 1.32, 2.12), (0.30, 0.80, 0.85, 0.83, 0.62, 1.33, 2.14), (0.80, 0.78, 0.83, 0.80, 0.62, 1.34, 2.08)], tint, ("bitume", "#33312e"), [(0.06, 0.70)], 1.40, 1.92)
    capot(m, (0.79, 0.82, 0.62, 1.38, 0.20), (0.99, 0.50, 0.64, 1.37, 0.20), lod, tint, ouies=False)
    pare_brise(m, lod, 0.85, 0.81, 0.74, 0.72, 1.41, 1.92, tint)
    if lod == 0:
        details(m, [(0.842, 0.10, 1.24)], [[(0.80, y, 0.66), (0.833, y, 0.91), (0.852, y, 1.33)] for y in (0.0, 0.75)], (-0.6, -2.98, 0.74))
    bache(m, lod, -2.95, -0.20, 1.02, 0.86, 1.34, 2.42, tint, arceaux=5, plis=0.03, r=0.42)
    pare_chocs(m, lod, 2.42, 0.52, 0.86)


# ---------------------------------------------------------------- voitures à cheval

def caissette(m, c, size, lod, tint="#8a6f4e", pleine=None, seed=0):
    """Caissette à claire-voie, vide ou pleine de légumes ronds."""
    w, d, h = size
    c = vec(c)
    x, y, z = (c[0] - w / 2, c[0] + w / 2), (c[1] - d / 2, c[1] + d / 2), c[2]
    if lod:
        boite(m, x, y, (z, z + h), "bois_brut", tint, skip="zZ" if pleine else "z")
        if pleine:
            cadre(m, [(x[0], y[0], z + h), (x[1], y[0], z + h), (x[1], y[1], z + h), (x[0], y[1], z + h)], "vegetal", pleine, Z)
        return
    e, n = 0.012, 2 if h < 0.2 else 3
    for k in range(n):
        q = (z + 0.01 + k * (h - 0.01) / n, z + 0.01 + (k + 1) * (h - 0.01) / n - 0.018)
        for a in (x[0], x[1] - e):
            boite(m, (a, a + e), y, q, "bois_brut", tint, skip="yY")
        for a in (y[0], y[1] - e):
            boite(m, x, (a, a + e), q, "bois_brut", tint, skip="xX")
    f = z + (h * 0.72 if pleine else 0.02)
    cadre(m, [(x[0], y[0], f), (x[1], y[0], f), (x[1], y[1], f), (x[0], y[1], f)], "terre" if pleine else "bois_brut", pleine or tint, Z)
    if pleine:
        rng = np.random.default_rng(seed)
        r = 0.055 if h < 0.2 else 0.085
        nx, ny = max(int((w - 0.04) / (2 * r)), 1), max(int((d - 0.04) / (2 * r)), 1)
        base = np.array([int(pleine[i:i + 2], 16) for i in (1, 3, 5)], float)
        for i in range(nx):
            for j in range(ny):
                q = r * rng.uniform(0.85, 1.06)
                t = "#%02x%02x%02x" % tuple(int(v) for v in (base * rng.uniform(0.82, 1.14)).clip(0, 255))
                tour(m, (c[0] + ((i + 0.5) / nx - 0.5) * (w - 0.04), c[1] + ((j + 0.5) / ny - 0.5) * (d - 0.04), f + r * rng.uniform(-0.05, 0.4)), [(q * 0.95, q * 0.2), (q * 0.78, q * 0.85), (0, q * 1.12)], "vegetal", t, 7)


def sac(m, c, lod, tint="#a8987a", e=1.0):
    tour(m, c, vec([(0.16, 0), (0.205, 0.10), (0.20, 0.38), (0.13, 0.54), (0.06, 0.60), (0.10, 0.68), (0, 0.67)] if lod < 2 else [(0.2, 0), (0.18, 0.45), (0, 0.6)]) * e, "tissu", tint, (10, 6, 4)[lod])


def brancards(m, lod, y, w, z, bois, L=2.1):
    """Paire de brancards dont les bouts reposent au sol."""
    for s in (-1, 1):
        p = [(s * w, y, z), (s * (w + 0.03), y + 0.7, z * 0.62), (s * (w + 0.02), y + 1.4, z * 0.28), (s * (w - 0.10), y + L, 0.045)]
        pipe(m, p if lod < 2 else [p[0], p[-1]], 0.036, "bois_peint", bois, (7, 5, 3)[lod])
    if lod == 0:
        rod(m, (-w, y + 0.12, z * 0.93), (w, y + 0.12, z * 0.93), 0.03, "bois_peint", bois, 6)


def ressort(m, c, lod, L=0.7, h=0.08):
    """Ressort à lames le long de Y."""
    c = vec(c)
    for k in range(4 if lod == 0 else 1):
        y = np.linspace(-1, 1, 7 if lod == 0 else 3) * L * (1 - 0.2 * k) / 2
        nappe(m, [[c + (x, v, h * (2 * v / L) ** 2 - 0.011 * k) for x in (-0.028, 0.028)] for v in y], "fer_forge", FER, N=Z, envers=True)


def chariot(m, lod, bois="#6e3b2c", planche="#7b664b", bachee=False, seed=0, vide=False):
    """Voiture à cheval à quatre roues, dételée, brancards au sol : chargée de caisses et de sacs, bâchée ou vide."""
    V, A, rv, ra, z, h = 1.05, -1.05, 0.40, 0.52, 0.74, 0.30
    for y, r in ((V, rv), (A, ra)):
        for s in (-1, 1):
            roue_charron(m, (s * 0.80, y, r), r, lod, bois, 12 if r > 0.45 else 10)
            if lod < 2:
                ressort(m, (s * 0.52, y, r + 0.05), lod)
        if lod < 2:
            rod(m, (-0.80, y, r), (0.80, y, r), 0.034, "fer_forge", FER, 5)
    if lod < 2:
        for s in (-1, 1):
            boite(m, (s * 0.48, s * 0.56), (-1.85, 1.75), (z - 0.13, z - 0.03), "bois_peint", bois)
        tour(m, (0, V, z - 0.17), [(0.34, 0), (0.34, 0.03), (0, 0.03)], "fer_forge", FER, (18, 8)[lod], net=True)
        for y in (V - 0.28, V + 0.28, A - 0.1, A + 0.1):
            boite(m, (-0.62, 0.62), (y - 0.04, y + 0.04), (z - 0.2, z - 0.13), "bois_peint", bois)
    n = (7, 1, 1)[lod]
    for k in range(n):
        boite(m, (-0.76 + k * 1.52 / n, -0.76 + (k + 1) * 1.52 / n - 0.006 * (lod == 0)), (-1.9, 1.85), (z - 0.03, z + 0.005), "bois_brut", planche)
    for s in (-1, 1):  # ridelles
        for a, b in ((0.03, 0.10), (0.13, 0.20), (0.23, 0.30)) if lod == 0 else ((0.03, 0.30),):
            boite(m, (s * 0.756, s * 0.784), (-1.9, 1.4), (z + a, z + b), "bois_peint", bois)
        for y in np.linspace(-1.85, 1.35, 6) if lod == 0 else ():
            boite(m, (s * 0.784, s * 0.82), (y - 0.025, y + 0.025), (z - 0.08, z + h + 0.06), "bois_peint", bois)
    boite(m, (-0.76, 0.76), (-1.93, -1.902), (z, z + h), "bois_peint", bois)
    boite(m, (-0.62, 0.62), (1.42, 1.80), (z + 0.42, z + 0.46), "bois_peint", bois)
    if lod < 2:  # siège du cocher et garde-pieds
        boite(m, (-0.62, 0.62), (1.40, 1.43), (z + 0.46, z + 0.70), "bois_peint", bois)
        for s in (-1, 1):
            boite(m, (s * 0.56, s * 0.60), (1.43, 1.78), (z, z + 0.42), "bois_peint", bois)
        boite(m, (-0.62, 0.62), (1.85, 2.13), (z - 0.10, z - 0.07), "bois_brut", planche)
        boite(m, (-0.62, 0.62), (2.13, 2.16), (z - 0.10, z + 0.16), "bois_peint", bois)
    brancards(m, lod, 1.45, 0.42, 0.52, bois, 2.3)
    if bachee:
        w, z1 = 0.80, z + h
        a = np.linspace(0, math.pi, (13, 7, 5)[lod])
        ex, ez = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.55, np.sin(a).clip(0) ** 0.62  # arceaux aplatis, flancs presque droits
        P = []
        for i, y in enumerate(np.linspace(-1.98, 1.32, (17, 5, 2)[lod])):
            c = 0.018 * (1 - math.cos(math.pi * i / 2)) if lod == 0 else 0
            P.append([(w + 0.03 - c, y, z1 - 0.12)] + [((w + 0.03 - c) * u, y, z1 + 0.35 + (0.62 - c) * v) for u, v in zip(ex, ez)] + [(-w - 0.03 + c, y, z1 - 0.12)])
        P = np.array(P)
        nappe(m, P, "tissu", "#a49a80", coeur=(0, 0, z1), envers=lod < 2)
        for i, s in ((0, -1), (-1, 1)):  # fonds froncés, ouverts au milieu
            c = np.array([0, P[i][0, 1] - s * 0.05, z1 + 0.30])
            nappe(m, [[c + (p - c) * f for p in P[i][1:-1]] for f in ((1, 0.8, 0.55) if lod == 0 else (1, 0.55))], "tissu", "#8f866e", N=Y * s, envers=lod < 2)
        for y in np.linspace(-1.85, 1.2, 7) if lod == 0 else ():
            for s in (-1, 1):
                rod(m, (s * (w + 0.032), y, z1 - 0.12), (s * (w + 0.025), y, z - 0.02), 0.005, "tissu", "#c4b89a", 3)
        return
    if vide:
        return
    rng = np.random.default_rng(seed)
    for k, (x, y, q, w, d, e) in enumerate(((-0.34, 0.8, 0, 0.62, 0.55, 0.45), (0.34, 0.72, 0, 0.60, 0.62, 0.38), (-0.30, 0.10, 0, 0.55, 0.60, 0.40), (0.30, -0.05, 0, 0.62, 0.50, 0.50), (-0.05, 0.62, 0.46, 0.66, 0.50, 0.36))[:5 if lod < 2 else 2]):
        j = Mesh()
        boite(j, (-w / 2, w / 2), (-d / 2, d / 2), (0, e), "bois_brut", ("#8c7350", "#7d6748", "#99805c")[k % 3], skip="z")
        for u in (-w / 2 - 0.012, w / 2) if lod == 0 else ():  # tasseaux
            boite(j, (u, u + 0.012), (-d / 2, d / 2), (0.03, 0.09), "bois_brut", "#6f5a3e")
            boite(j, (u, u + 0.012), (-d / 2, d / 2), (e - 0.09, e - 0.03), "bois_brut", "#6f5a3e")
        pose(m, j, (x, y, z + 0.006 + q), rng.uniform(-7, 7))
    for k in range(3 if lod < 2 else 0):
        sac(m, (-0.42 + 0.42 * k, -1.0 - 0.1 * (k % 2), z + 0.01), lod, ("#a8987a", "#978668", "#b0a184")[k])


def fourgon_livraison(m, lod, tint="#2f4438", creme="#c3b695", train_="#8c6a35"):
    """Voiture de livraison fermée à un cheval, dételée : caisse de bois peinte, toit bombé débordant, banquette, lanternes."""
    V, A, rv, ra, w, z0, zc, z1 = 0.85, -0.78, 0.42, 0.54, 0.62, 0.72, 1.22, 2.06
    for y, r in ((V, rv), (A, ra)):
        for s in (-1, 1):
            roue_charron(m, (s * 0.74, y, r), r, lod, train_, 12)
            if lod < 2:
                ressort(m, (s * 0.5, y, r + 0.05), lod, h=0.09)
        if lod < 2:
            rod(m, (-0.74, y, r), (0.74, y, r), 0.03, "fer_forge", FER, 5)
    boite(m, (-w, w), (-1.35, 0.60), (z0, zc), "bois_peint", tint)
    boite(m, (-w, w), (-1.35, 0.60), (zc, z1), "bois_peint", creme, skip="zZ")
    x = np.linspace(-0.72, 0.72, (9, 5, 3)[lod])
    dessus = np.array([[(q, y, z1 + 0.12 * (1 - (q / 0.72) ** 2)) for q in x] for y in (-1.45, 0, 1.28)])
    nappe(m, dessus[[0, 2]], "tissu", "#5b564b", N=lisse(dessus)[[0, 2]] * np.sign(lisse(dessus)[0, 0, 2]), envers=lod < 2)
    for y, s, k in ((-1.45, -1, 0), (1.28, 1, 2)):
        cadre(m, [(-0.72, y, z1 - 0.03), (0.72, y, z1 - 0.03)] + [tuple(p) for p in dessus[k][::-1]], "bois_peint", tint, Y * s)
    if lod < 2:
        for s in (-1, 1):
            for y in (-1.35, -0.40, 0.56):
                boite(m, (s * w, s * (w + 0.02)), (y, y + 0.04), (z0, z1), "bois_peint", tint)
            boite(m, (s * w, s * (w + 0.024)), (-1.35, 0.60), (zc - 0.02, zc + 0.025), "bois_peint", "#a98a4a")
            boite(m, (s * 0.66, s * 0.70), (1.22, 1.26), (z0 + 0.05, z1 - 0.01), "bois_peint", tint)
            cadre(m, [(s * 0.29 + a, -1.356, z) for a, z in ((-0.20, 1.35), (0.20, 1.35), (0.20, 1.85), (-0.20, 1.85))], "verre", VITRE, -Y)
            if lod == 0:
                q = s * (w + 0.075)
                boite(m, (q - 0.05, q + 0.05), (0.62, 0.72), (1.45, 1.62), "metal_peint", NOIR)
                cadre(m, [(q - 0.04, 0.724, 1.47), (q + 0.04, 0.724, 1.47), (q + 0.04, 0.724, 1.60), (q - 0.04, 0.724, 1.60)], "verre", "#d9d3bc", Y)
        boite(m, (-w, w), (0.60, 1.02), (1.16, 1.21), "tissu", CUIR)
        boite(m, (-w, w), (0.60, 0.98), (z0 + 0.05, 1.16), "bois_peint", tint)
        boite(m, (-w, w), (0.60, 1.40), (z0, z0 + 0.05), "bois_brut", "#6b563f")
        boite(m, (-w, w), (1.40, 1.43), (z0, z0 + 0.42), "bois_peint", tint)
        boite(m, (-0.008, 0.008), (-1.362, -1.35), (z0 + 0.03, z1 - 0.03), "bois_peint", tint)
    brancards(m, lod, 1.25, 0.40, 0.60, train_, 2.2)


# ---------------------------------------------------------------- marché et trottoir

LEGUMES = ["#6f8a3f", "#b8692f", "#a83e2c", "#d6c48a", "#7a4f63", "#8fa05a"]


def etal(m, lod, toile="#c9c0a6", raie=None, seed=0, L=2.6):
    """Étal de marché : planches sur tréteaux, toile en appentis sur quatre perches, caissettes et sacs. Le devant regarde +Y."""
    rng = np.random.default_rng(seed)
    d, h, za, zb, s = 1.05, 0.78, 2.28, 1.98, (6, 4, 3)[lod]
    ya, yb = d / 2 + 0.42, -d / 2 - 0.22
    for x in (-L / 2 + 0.35, L / 2 - 0.35) if lod < 2 else ():
        rod(m, (x, -d / 2 + 0.08, h - 0.05), (x, d / 2 - 0.08, h - 0.05), 0.03, "bois_brut", "#7d6446", 4)
        for y in (-1, 1):
            for q in (-0.14, 0.14):
                rod(m, (x, y * (d / 2 - 0.14), h - 0.05), (x + q, y * (d / 2 - 0.08), 0), 0.02, "bois_brut", "#7d6446", 4)
    n = (4, 1, 1)[lod]
    for k in range(n):
        o = rng.uniform(-0.04, 0.04) * (lod == 0)
        boite(m, (-L / 2 + o, L / 2 + o), (-d / 2 + k * d / n, -d / 2 + (k + 1) * d / n - 0.012 * (lod == 0)), (h - 0.02, h + 0.008), "bois_brut", "#8f7857")
    for x in (-L / 2 - 0.05, L / 2 + 0.05):
        for y, z in ((ya - 0.05, za), (yb + 0.05, zb)):
            rod(m, (x, y, 0), (x, y, z + 0.05), 0.02, "bois_brut", "#8a7150", s)
    I, J = ((17, 5), (5, 3), (2, 2))[lod]  # toile creuse entre les perches, lambrequin devant
    P = np.array([[(-L / 2 - 0.1 + (L + 0.2) * a, yb + (ya - yb) * b, zb + (za - zb) * b - 0.40 * a * (1 - a) * (0.4 + 2.4 * b * (1 - b)) * (lod < 2)) for b in np.linspace(0, 1, J)] for a in np.linspace(0, 1, I)])
    lam = np.array([[p[-1] + (0, 0.004, -0.004), p[-1] + (0, 0.012, -0.17)] for p in P])
    g = np.ones((I - 1, J - 1), bool)
    if raie and lod < 2:
        g[1::2] = False
        nappe(m, P, "tissu", raie, garde=~g, envers=True, N=Z)
        nappe(m, lam, "tissu", raie, garde=~g[:, :1], envers=True, N=Y)
    nappe(m, P, "tissu", toile, garde=g, envers=True, N=Z)
    nappe(m, lam, "tissu", toile, garde=g[:, :1], envers=True, N=Y)
    if lod == 2:
        cadre(m, [(-L / 2 + 0.1, -0.4, h + 0.12), (L / 2 - 0.1, -0.4, h + 0.12), (L / 2 - 0.1, 0.42, h + 0.10), (-L / 2 + 0.1, 0.42, h + 0.10)], "vegetal", LEGUMES[seed % 6], Z)
        return
    nx = int(L // 0.52)
    for i in range(nx):
        for j in range(2):
            if rng.random() < 0.12:
                continue
            k = Mesh()
            caissette(k, (0, 0, 0), (0.48, 0.36, 0.15), lod, ("#a08760", "#8f7550")[(i + j) % 2], LEGUMES[(i * 2 + j * 3 + seed) % 6], seed * 31 + i * 7 + j)
            pose(m, k, (-L / 2 + 0.30 + i * (L - 0.6) / max(nx - 1, 1), -0.24 + j * 0.46, h + 0.05 - j * 0.01), rng.uniform(-3, 3), tangage=-9)
    for i in range(2):
        sac(m, (L / 2 - 0.35 - i * 0.44, d / 2 + 0.16 + 0.05 * i, 0), lod, ("#a8987a", "#978668")[i], 0.85)
    k = Mesh()
    caissette(k, (0, 0, 0), (0.50, 0.38, 0.28), lod, "#8f7550", LEGUMES[(seed + 3) % 6], seed)
    pose(m, k, (-L / 2 + 0.45, d / 2 + 0.18, 0), rng.uniform(-12, 12))


def charrette_primeurs(m, lod, seed=0, bois="#5e6f52"):
    """Charrette à bras du marchand des quatre-saisons, à plat sur sa béquille, chargée de caissettes."""
    r, z = 0.46, 0.68
    for s in (-1, 1):
        roue_charron(m, (s * 0.56, 0, r), r, lod, bois, 10, 0.022)
        boite(m, (s * 0.448, s * 0.472), (-0.85, 0.85), (z + 0.03, z + 0.17), "bois_peint", bois)
        rod(m, (s * 0.38, 0.6, z - 0.02), (s * 0.34, 1.55, z + 0.16), 0.022, "bois_brut", "#6f5238", (6, 4, 3)[lod], 0.017)
        if lod < 2:
            rod(m, (s * 0.34, -0.72, z), (s * 0.30, -0.80, 0), 0.022, "bois_brut", "#6f5238", 4)
            boite(m, (s * 0.335, s * 0.385), (-0.8, 0.8), (z - 0.07, z), "bois_peint", bois)
    if lod < 2:
        rod(m, (-0.56, 0, r), (0.56, 0, r), 0.024, "fer_forge", FER, 5)
    boite(m, (-0.46, 0.46), (-0.85, 0.85), (z, z + 0.03), "bois_brut", "#85694a")
    rod(m, (-0.36, 1.45, z + 0.14), (0.36, 1.45, z + 0.14), 0.018, "bois_brut", "#6f5238", (6, 4, 3)[lod])
    if lod == 2:
        boite(m, (-0.42, 0.42), (-0.8, 0.8), (z + 0.03, z + 0.2), "vegetal", LEGUMES[seed % 6], skip="z")
        return
    rng = np.random.default_rng(seed)
    for i in range(4):
        for j in range(2):
            k = Mesh()
            caissette(k, (0, 0, 0), (0.42, 0.36, 0.14), lod, "#a08760", LEGUMES[(i + 2 * j + seed) % 6], seed * 13 + i * 5 + j)
            pose(m, k, (-0.22 + j * 0.44, -0.62 + i * 0.41, z + 0.035), rng.uniform(-3, 3))


def poubelles(m, lod, n=2, seed=0):
    """Boîtes à ordures de tôle galvanisée devant une porte (rue du Brochet et rue du Jeu-de-Paume, 1942)."""
    rng = np.random.default_rng(seed)
    s = (18, 9, 6)[lod]
    for k in range(n):
        c = np.array([k * 0.44 - (n - 1) * 0.22, rng.uniform(-0.04, 0.04), 0])
        tour(m, c, [(0.15, 0), (0.155, 0.015), (0.185, 0.42), (0.198, 0.43), (0.198, 0.45), (0.18, 0.455)] if lod < 2 else [(0.155, 0), (0.19, 0.45)], "zinc", "#7d8182", s)
        tour(m, c, [(0.20, 0.44), (0.20, 0.465), (0.12, 0.505), (0, 0.515)] if lod < 2 else [(0.20, 0.45), (0, 0.51)], "zinc", "#74797b", s)
        if lod == 0:
            pipe(m, [c + (x, 0, z) for x, z in ((-0.05, 0.505), (-0.045, 0.545), (0.045, 0.545), (0.05, 0.505))], 0.007, "zinc", "#74797b", 5)
            for z in (0.14, 0.29):
                r = 0.155 + 0.03 * z / 0.42
                tour(m, c, [(r, z - 0.012), (r + 0.008, z), (r, z + 0.012)], "zinc", "#7d8182", s)
            for q in (-1, 1):
                pipe(m, [c + (q * x, y, z) for x, y, z in ((0.18, -0.05, 0.36), (0.205, -0.045, 0.31), (0.205, 0.045, 0.31), (0.18, 0.05, 0.36))], 0.006, "zinc", "#6c7072", 4)


def bidons(m, lod, n=3):
    """Bidons de lait et seau de fer étamé, au pas d'une porte."""
    s = (18, 9, 5)[lod]
    for k in range(n):
        c = np.array((k * 0.36 - (n - 1) * 0.18, 0.05 * (k % 2), 0))
        if k < 2:
            tour(m, c, [(0.15, 0), (0.16, 0.02), (0.16, 0.36), (0.10, 0.45), (0.09, 0.50), (0.115, 0.52), (0.115, 0.55), (0, 0.57)], "zinc", "#8d9190", s, net=lod == 0)
        else:
            tour(m, c, [(0.10, 0), (0.14, 0.27), (0.146, 0.275), (0.136, 0.27), (0.10, 0.03), (0, 0.03)], "zinc", "#85898a", s, net=lod == 0)
        if lod == 0 and k < 2:
            for q in (-1, 1):
                pipe(m, [c + (q * x, 0, z) for x, z in ((0.10, 0.46), (0.155, 0.47), (0.17, 0.42), (0.155, 0.36))], 0.008, "zinc", "#8d9190", 5)


def caisses_trottoir(m, lod, seed=0):
    """Caisses et cageots vides empilés contre un mur."""
    rng = np.random.default_rng(seed)
    for k, (x, z, w, d, h) in enumerate(((-0.32, 0, 0.60, 0.42, 0.32), (0.30, 0, 0.52, 0.40, 0.28), (-0.28, 0.325, 0.54, 0.40, 0.28), (0.72, 0, 0.30, 0.30, 0.38))[:4 if lod < 2 else 2]):
        j = Mesh()
        caissette(j, (0, 0, 0), (w, d, h), lod, ("#8f7550", "#a08760", "#84693f")[k % 3])
        pose(m, j, (x, 0, z), rng.uniform(-6, 6))


def pigeons(m, lod, n=4, seed=0, etendue=1.6):
    """Quelques pigeons de 31 cm, en groupe irrégulier : debout, tête au sol, ou en marche (rue du Renard-Prêchant, vers 1930)."""
    rng = np.random.default_rng(seed)
    amas = rng.uniform(-0.5, 0.5, (2, 2)) * etendue
    s, gris = (8, 4, 3)[lod], ("#6f7680", "#5c626c", "#7f8388", "#575a63", "#8a7f78")
    corps = (((-0.130, 0.100), (-0.085, 0.110), (-0.025, 0.121), (0.030, 0.138), (0.058, 0.176), (0.066, 0.200), (0.078, 0.215), (0.094, 0.214), (0.102, 0.211), (0.122, 0.206)),   # debout
             ((-0.130, 0.136), (-0.085, 0.130), (-0.025, 0.118), (0.032, 0.104), (0.068, 0.078), (0.080, 0.056), (0.090, 0.042), (0.099, 0.030), (0.103, 0.023), (0.110, 0.006)),   # picore
             ((-0.130, 0.112), (-0.085, 0.116), (-0.025, 0.121), (0.034, 0.134), (0.070, 0.164), (0.086, 0.186), (0.100, 0.197), (0.116, 0.195), (0.124, 0.192), (0.143, 0.186)))  # marche
    rayons = (0.013, 0.034, 0.048, 0.043, 0.024, 0.0175, 0.0205, 0.0165, 0.0055, 0.002)
    for k in range(n):
        j, t, q = Mesh(), gris[int(rng.integers(5))], int(rng.choice(3, p=(0.35, 0.4, 0.25)))
        P = [(0.0, y, z) for y, z in corps[q]]
        R = rayons
        if lod == 2:
            P, R = [P[a] for a in (0, 2, 6)], [R[a] for a in (0, 2, 6)]
        tube(j, np.array(P, "f8"), np.array(R), s, "bois_peint", t)
        z = P[0][2]
        for d, h in ((Z, 0.0), (-Z, -0.002)):  # queue
            cadre(j, [(-0.022, -0.195, z - 0.022 + h), (0.022, -0.195, z - 0.022 + h), (0.018, -0.10, z + 0.006 + h), (-0.018, -0.10, z + 0.006 + h)], "bois_peint", "#454a52", d)
        if lod == 0:
            for c, u in ((-1, 0.0), (1, 0.045 if q == 2 else 0.006)):
                rod(j, (c * 0.018, 0.0, 0.085), (c * 0.020, u, 0.0), 0.0035, "bois_peint", "#a35a4a", 3)
        c = amas[int(rng.integers(2))] + rng.normal(0, 0.28, 2) * etendue
        pose(m, j, (c[0], c[1], 0), rng.uniform(0, 360))


# ---------------------------------------------------------------- affiches

ANNONCES = ("GRAND\nBAL", "CIRQUE", "CONCERT", "VENTE\nAUX\nENCHÈRES")
ANNONCES_DE = ("GROSSES\nKONZERT", "TURN-\nFEST", "VERSTEI-\nGERUNG", "THEATER")  # avant 1918


def affiches(m, lod, r=0.62, seed=0, annonces=ANNONCES, styles=("sans",), rangs=(4, 4)):
    """Affiches typographiques collées sur la colonne d'affichage ancienne : fût blanchi, papiers pâlis, filets, mots génériques sans nom ni marque ; rangs : affiches en bas, en haut."""
    from .signs import shapes
    from .mesh import triangulate
    rng = np.random.default_rng(seed)
    ordre = [int(k) for k in rng.permutation(len(annonces))]
    ordre += ordre[2:] + ordre[:2]
    encres, papiers = ("#22201d", "#6e221d", "#22201d", "#27364f"), ("#d8cfb4", "#cdbf98", "#d6c7b9", "#c7cbb8", "#ddd6c4")
    i = 0
    tour(m, (0, 0, 0), [(r + 0.009, 0.36), (r + 0.009, 2.84)], "enseigne", "#bdb49d", (40, 12, 8)[lod])  # couvre les aplats du fût
    for row, z0 in enumerate((0.46, 1.62)):
        a, n = rng.uniform(0, 1), 4
        for k in range(rangs[row]):
            wa, h, c = 2 * np.pi / n * rng.uniform(0.72, 0.86), rng.uniform(0.95, 1.12), a + 2 * np.pi * k / n
            w, z, encre, mot = wa * r, z0 + rng.uniform(0, 0.04), encres[int(rng.integers(4))], annonces[ordre[i % len(ordre)]]
            i += 1

            def point(u, v, d):  # u : largeur depuis le milieu, positif à droite du lecteur
                t = c + np.asarray(u) / r
                return np.stack([np.cos(t) * (r + d), np.sin(t) * (r + d), np.asarray(v) + z], -1)

            def colle(T, d, tint):  # triangles (n, 3, 2) dans le plan de l'affiche
                p = point(T[..., 0], T[..., 1], d)
                e = np.stack([np.cos(c + T[..., 0] / r), np.sin(c + T[..., 0] / r), 0 * T[..., 0]], -1)
                g = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * e.sum(1)).sum(1) < 0
                p[g], e[g] = p[g][:, ::-1], e[g][:, ::-1]
                m.tris(p, T, "enseigne", tint, n=e)

            def bande(u0, u1, v0, v1, d, tint, k):
                g = np.linspace(u0, u1, max(k, math.ceil((u1 - u0) / 0.07)) + 1 if lod == 0 else k + 1)
                colle(np.array([t for a0, b0 in zip(g, g[1:]) for t in (((a0, v0), (b0, v0), (b0, v1)), ((a0, v0), (b0, v1), (a0, v1)))]), d, tint)
            bande(-w / 2, w / 2, 0, h, 0.014, papiers[int(rng.integers(5))], (6, 3, 2)[lod])
            if lod == 2:
                continue
            L = mot.split("\n")
            haut = h * 0.90 - 0.02
            for q, ligne in enumerate(L):  # chaque ligne à la largeur de l'affiche
                S = shapes(styles[ordre[(i - 1) % len(ordre)] % len(styles)], ligne, 0.03)
                E = np.concatenate([e for e, _ in S])
                lo, hi = E.min(0), E.max(0)
                kx = min(w * 0.84 / (hi[0] - lo[0]), 0.34)
                ky = min(kx * 1.5, h * 0.5 / len(L) / (hi[1] - lo[1]))
                f = lambda p: np.c_[(p[:, 0] - (lo[0] + hi[0]) / 2) * kx, haut + (p[:, 1] - hi[1]) * ky]
                if lod == 1:
                    bande(-(hi[0] - lo[0]) * kx / 2, (hi[0] - lo[0]) * kx / 2, haut - (hi[1] - lo[1]) * ky * 0.85, haut - (hi[1] - lo[1]) * ky * 0.15, 0.018, encre, 2)
                else:
                    for e, trous in S:
                        v, t = triangulate([f(e), *map(f, trous)])
                        colle(np.asarray(v)[t], 0.018, encre)
                haut -= (hi[1] - lo[1]) * ky + h * 0.045
            if lod == 0:
                bande(-w * 0.42, w * 0.42, h * 0.945, h * 0.955, 0.018, encre, 4)
            bas = haut - 0.01
            while bas > h * 0.10:  # petites lignes : traits gris, illisibles à dessein
                u = w * rng.uniform(0.18, 0.40)
                bande(-u, u, bas - 0.022, bas, 0.018, encre, 3 if lod == 0 else 1)
                bas -= rng.uniform(0.05, 0.085) * (1 if lod == 0 else 2)


# ---------------------------------------------------------------- vélos

def velo_ancien(m, lod, tint="#191a1c", dame=False, porte=True):
    """Bicyclette d'avant-guerre : cadre droit ou de dame, garde-boue, frein à tringle, selle de cuir à ressorts, porte-bagages, phare."""
    r = 0.35
    A, V = np.array([0, -0.54, r]), np.array([0, 0.57, r])
    if lod == 2:
        for c in (A, V):
            for s in (-1, 1):
                tour(m, c + X * 0.01 * s, [(r, 0), (r - 0.04, 0)], "metal_peint", "#33302c", 8, X * s)
        rod(m, A + Z * 0.12, V + Z * 0.42, 0.025, "metal_peint", tint, 3)
        rod(m, (0, -0.07, 0.29), (0, -0.28, 0.95), 0.02, "metal_peint", tint, 3)
        rod(m, (-0.27, 0.35, 1.0), (0.27, 0.35, 1.0), 0.015, "metal", ACIER, 3)
        return
    n, s = (24, 12)[lod], (7, 4)[lod]
    for c in (A, V):
        a = np.linspace(0, 2 * np.pi, n + 1)
        d = np.cos(a)[:, None] * Y + np.sin(a)[:, None] * Z
        pipe(m, c + d * (r - 0.018), 0.018, "metal_peint", "#33302c", (6, 3)[lod])
        rod(m, c - X * 0.055, c + X * 0.055, 0.017, "metal", ACIER, 6)
        if lod == 0:
            pipe(m, c + d * (r - 0.042), 0.008, "metal", ACIER, 3)
            for k in range(18):
                t = 2 * np.pi * k / 18
                rod(m, c + X * (0.022 if k % 2 else -0.022), c + (Y * math.cos(t) + Z * math.sin(t)) * (r - 0.045), 0.0018, "metal", ACIER, 3)
    P, S, D = np.array([0, -0.07, 0.29]), np.array([0, -0.26, 0.80]), np.array([0, 0.40, 0.90])
    G = D - Z * 0.17 + Y * 0.05
    haut = [S * 0.45 + P * 0.55, S * 0.30 + P * 0.35 + G * 0.35 - Z * 0.03, G + Z * 0.02] if dame else [S - Z * 0.03, G + Z * 0.13]
    for q, w in (([P, S], 0.015), ([P, G], 0.0165), (haut, 0.0145), ([D + Z * 0.02, G], 0.018)):
        pipe(m, q, w, "metal_peint", tint, s)
    g = D + Z * 0.10 - Y * 0.03
    rod(m, S, S + Z * 0.13 - Y * 0.045, 0.012, "metal", ACIER, s)
    rod(m, D, g, 0.012, "metal", ACIER, s)
    for x in (-0.052, 0.052):
        pipe(m, [G + X * x * 0.7, G * 0.45 + V * 0.55 + X * x, V + X * x], 0.0105, "metal_peint", tint, (5, 3)[lod])
        rod(m, P + X * x * 0.7, A + X * x, 0.009, "metal_peint", tint, (4, 3)[lod])
        rod(m, S + X * x * 0.4 - Z * 0.05, A + X * x, 0.007, "metal_peint", tint, (4, 3)[lod])
    pipe(m, [g + q for q in ((-0.27, -0.21, 0.0), (-0.255, -0.08, 0.02), (-0.18, 0.0, 0.03), (0, 0.045, 0), (0.18, 0.0, 0.03), (0.255, -0.08, 0.02), (0.27, -0.21, 0.0))], 0.0115, "metal", ACIER, s)
    o = S + Z * 0.15 - Y * 0.045  # selle : nez étroit, assise large
    nappe(m, [[o + (x * w, y, z - 0.035 * x * x) for x in (-1, -0.6, 0, 0.6, 1)] for y, w, z in ((-0.13, 0.085, 0.022), (-0.08, 0.10, 0.012), (0.0, 0.055, 0.0), (0.08, 0.026, 0.0), (0.15, 0.018, -0.006))], "tissu", "#3a271c", envers=True, N=Z)
    if lod:
        return
    for x in (-0.055, 0.055):
        tour(m, o + (x, -0.10, -0.045), [(0.013, 0), (0.017, 0.012), (0.013, 0.024), (0.017, 0.036), (0.013, 0.048)], "metal", ACIER, 6)
        rod(m, (x, -0.72, 0.765), A + X * x, 0.005, "metal", ACIER, 3)
    for x in (-0.268, 0.268):
        rod(m, g + (x, -0.21, 0), g + (x * 0.985, -0.10, 0.018), 0.017, "metal_peint", "#1d1b19", 6)
    tour(m, P + X * 0.045, [(0.092, -0.004), (0.096, 0), (0.092, 0.004), (0.078, 0.004), (0.078, -0.004)], "metal", ACIER, 20, X)  # plateau et chaîne
    for k in range(5):
        t = 2 * np.pi * k / 5
        rod(m, P + X * 0.045, P + X * 0.045 + (Y * math.cos(t) + Z * math.sin(t)) * 0.082, 0.005, "metal", ACIER, 3)
    for sx, t in ((1, 0.5), (-1, 0.5 + math.pi)):
        e = P + X * 0.075 * sx + (Y * math.cos(t) + Z * math.sin(t)) * 0.17
        rod(m, P + X * 0.06 * sx, e, 0.009, "metal", ACIER, 5)
        boite(m, (e[0], e[0] + 0.09 * sx), (e[1] - 0.04, e[1] + 0.04), (e[2] - 0.012, e[2] + 0.012), "metal_peint", "#1d1b19")
    for q, w in ((0.09, 0.04), (-0.09, -0.04)):
        rod(m, P + (0.045, 0, q), A + (0.045, 0, w), 0.006, "metal_peint", "#2c2a27", 4)
    if dame:  # carter plein
        cadre(m, [A + (0.055, 0, -0.055), P + (0.055, 0, -0.105), P + (0.055, 0.10, 0), P + (0.055, 0, 0.105), A + (0.055, 0, 0.055)], "metal_peint", tint, X)
    for c, a0, a1 in ((A, 15, 178), (V, 38, 168)):  # garde-boue creux
        Q = np.array([[c + (Y * math.cos(t) + Z * math.sin(t)) * (r + 0.024 - 0.012 * x * x) + X * 0.028 * x for x in (-1, 0, 1)] for t in np.radians(np.linspace(a0, a1, 10))])
        nappe(m, Q, "metal_peint", tint, envers=True, coeur=c)
        for x in (-0.03, 0.03):
            rod(m, c + X * x * 1.6, Q[7 if c is A else 2, 1] + X * x, 0.0025, "metal", ACIER, 3)
    rod(m, g + (0.02, -0.03, -0.02), V + (0.03, -0.02, r + 0.03), 0.004, "metal", ACIER, 4)
    phare(m, D + (0, 0.16, 0.02), 1, 0.04)
    if porte:
        for x in (-0.055, 0, 0.055):
            rod(m, (x, -0.38, 0.765), (x, -0.82, 0.765), 0.005, "metal", ACIER, 4)
        for y in (-0.40, -0.60, -0.80):
            rod(m, (-0.055, y, 0.765), (0.055, y, 0.765), 0.005, "metal", ACIER, 4)


def velo_appuye(m, lod, **k):
    """Vélo penché de 9 degrés contre un mur situé du côté -X, à 45 cm de ses roues."""
    q = Mesh()
    velo_ancien(q, lod, **k)
    pose(m, q, roulis=-9)


# ---------------------------------------------------------------- café

def chaise_bistrot(m, lod, bois="#5a3522"):
    """Chaise de bois courbé : assise ronde cannée, dossier en arceau double."""
    if lod == 2:
        tour(m, (0, 0, 0), [(0.2, 0.44), (0.2, 0.47), (0, 0.47)], "bois_peint", bois, 6)
        boite(m, (-0.18, 0.18), (-0.21, -0.19), (0, 0.88), "bois_peint", bois, skip="zxX")
        return
    s = (6, 4)[lod]
    tour(m, (0, 0, 0), [(0.185, 0.435), (0.205, 0.45), (0.2, 0.472), (0.17, 0.476)], "bois_peint", bois, (16, 8)[lod])
    disque(m, (0, 0, 0.470), 0.172, "tissu", "#b59b6c", (16, 8)[lod], Z)
    arc = [(-0.215, -0.24, 0), (-0.18, -0.16, 0.44), (-0.185, -0.215, 0.66), (-0.13, -0.25, 0.84), (0, -0.262, 0.90), (0.13, -0.25, 0.84), (0.185, -0.215, 0.66), (0.18, -0.16, 0.44), (0.215, -0.24, 0)]
    pipe(m, np.r_[arc[:1], courbe(arc[1:-1], 15), arc[-1:]] if lod == 0 else arc, 0.0155, "bois_peint", bois, s)
    if lod == 0:
        pipe(m, courbe([(-0.10, -0.175, 0.46), (-0.115, -0.215, 0.62), (-0.07, -0.238, 0.77), (0, -0.244, 0.80), (0.07, -0.238, 0.77), (0.115, -0.215, 0.62), (0.10, -0.175, 0.46)], 13), 0.011, "bois_peint", bois, 5)
        pipe(m, [(0.165 * math.cos(t), 0.165 * math.sin(t), 0.20) for t in np.linspace(0, 2 * np.pi, 13)], 0.009, "bois_peint", bois, 4)
    for x in (-1, 1):
        rod(m, (x * 0.14, 0.13, 0.44), (x * 0.185, 0.18, 0), 0.0155, "bois_peint", bois, s, 0.012)


def table_cafe(m, lod, seed=0, n=3, bois="#5a3522"):
    """Guéridon de café, pied de fonte et plateau de marbre cerclé, chaises de bois courbé autour."""
    rng = np.random.default_rng(seed)
    tour(m, (0, 0, 0), [(0.045, 0.10), (0.03, 0.16), (0.042, 0.24), (0.024, 0.34), (0.024, 0.62), (0.05, 0.69), (0.12, 0.715)] if lod < 2 else [(0.05, 0), (0.03, 0.71)], "fer_forge", "#26282a", (12, 6, 4)[lod])
    for k in range(3 if lod < 2 else 0):
        t = 2 * np.pi * k / 3 + 0.3
        d = X * math.cos(t) + Y * math.sin(t)
        pipe(m, [d * 0.03 + Z * 0.14, d * 0.12 + Z * 0.12, d * 0.23 + Z * 0.04, d * 0.29 + Z * 0.012], 0.017, "fer_forge", "#26282a", (6, 3)[lod])
    s = (18, 9, 6)[lod]
    tour(m, (0, 0, 0), [(0, 0.715), (0.295, 0.715)], "pierre_claire", "#d5cfc4", s)
    tour(m, (0, 0, 0), [(0.30, 0.713), (0.306, 0.725), (0.30, 0.742)], "metal", "#9b8553", s)
    disque(m, (0, 0, 0.742), 0.30, "pierre_claire", "#d5cfc4", s, Z)
    for k in range(n):
        t = 2 * np.pi * k / n + rng.normal(0, 0.2)
        r = 0.56 + rng.uniform(0, 0.16)
        j = Mesh()
        chaise_bistrot(j, lod, bois)
        pose(m, j, (math.cos(t) * r, math.sin(t) * r, 0), 270 - math.degrees(t) + rng.normal(0, 12))


# ---------------------------------------------------------------- tramway et bateaux

def motrice(m, lod, creme="#cdc3a4", bas="#2a2b29", panneau="#6b3a2c", filet="#5a4a34", perche=True):
    """Motrice à deux essieux de la Compagnie des tramways strasbourgeois, voie métrique, d'après une photo de la n° 114 publiée en 1928.

    Plateformes ouvertes, trois grandes baies, lanterneau, perche à roulette. Livrée supposée : la photo est en noir et blanc. perche=False : remorque."""
    W, S, B = 1.05, 2.35, 3.95  # demi-largeur, demi-longueur du compartiment, bout de caisse
    BOIS, OMBRE = "#5b3a26", "#26221e"

    def bout(n, w=W, y0=3.36, b=B):  # arrondi du tablier en plan, de +X à -X
        t = np.linspace(0, np.pi, n)
        c, s = np.cos(t), np.sin(t)
        return np.c_[np.sign(c) * w * 0.97 * np.abs(c) ** 0.72, y0 + (b - y0) * s ** 0.85]

    def contour(n, d=0.0):  # tour complet, débord d
        a = bout(n, W + d, b=B + d)
        d0 = np.array([[W + d, -S], [W + d, S]])
        q = np.r_[d0, a, -d0, -a]
        return np.r_[q, q[:1]]

    if lod == 2:
        for s in (-1, 1):
            for p, mat, c in ((((0.55, S), (0.55, -S), 0, 0), None, None), ((0.62, 1.02), "metal_peint", bas), ((1.02, 1.52), "metal_peint", creme), ((1.52, 2.56), "verre", VITRE), ((2.56, 2.80), "metal_peint", creme)):
                if mat:
                    cadre(m, [(s * W, -S, p[0]), (s * W, S, p[0]), (s * W, S, p[1]), (s * W, -S, p[1])], mat, c, X * s)
            cadre(m, [(s * W, S * s, 0.62), (-s * W, S * s, 0.62), (-s * W, S * s, 2.7), (s * W, S * s, 2.7)], "bois_peint", BOIS, Y * s)
            q = bout(5) * s
            for a, b in zip(q, q[1:]):
                e = np.array([a[0] + b[0], (a[1] + b[1]) * 0.3, 0])
                for z0, z1, mat, c in ((0.66, 1.50, "metal_peint", creme), (1.55, 2.55, "verre", VITRE)):
                    cadre(m, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], mat, c, e)
            boite(m, (s * 0.44, s * 0.56), (-1.3, 1.3), (0.05, 0.60), "metal_peint", NOIR, skip="zZ")
            cadre(m, [(s * 0.95, -S, 2.82), (s * 0.95, S, 2.82), (s * 0.95, S, 3.22), (s * 0.95, -S, 3.22)], "metal_peint", panneau, X * s)
        q = contour(5, 0.05)
        cadre(m, [(x, y, 2.80) for x, y in q[:-1]], "tissu", "#8d8878", Z)
        boite(m, (-0.62, 0.62), (-3.1, 3.1), (2.80, 3.28), "tissu", "#8d8878", skip="z")
        if perche:
            rod(m, (0, 0.1, 3.4), (0, -4.1, 5.4), 0.03, "metal", ACIER, 3)
        return

    n = (13, 5)[lod]
    # Châssis et truck : roues sous la caisse, boîtes d'essieu, longeron, ressorts, frein.
    boite(m, (-0.94, 0.94), (-S, S), (0.66, 0.80), "metal_peint", NOIR)
    for s in (-1, 1):
        for y in (-0.95, 0.95):
            c = vec((s * 0.5, y, 0.40))
            k = (16, 6)[lod]
            tour(m, c, [(0.40, 0.05), (0.375, 0.052), (0.33, 0.03), (0.10, 0.03), (0, 0.05)] if lod == 0 else [(0.40, 0.05), (0, 0.03)], "metal", "#57544e", k, X * s)
            if lod == 0:
                tour(m, c, [(0.40, -0.06), (0.385, 0.05)], "metal", "#8a8c8c", k, X * s, net=True)
            boite(m, (s * 0.64, s * 0.80), (y - 0.13, y + 0.13), (0.28, 0.54), "metal_peint", "#2d2b28")
            if lod == 0:
                tour(m, (s * 0.80, y, 0.41), [(0.09, 0), (0.09, 0.02), (0, 0.03)], "metal_peint", "#3b3833", 8, X * s)
                for d in (-0.24, 0.24):
                    tour(m, (s * 0.72, y + d, 0.42), [(0.055, 0.0), (0.06, 0.04), (0.045, 0.08), (0.06, 0.12), (0.045, 0.16), (0.055, 0.24)], "metal_peint", "#35322e", 7)
        boite(m, (s * 0.69, s * 0.75), (-1.72, 1.72), (0.34, 0.42), "metal_peint", "#2d2b28")
        rod(m, (s * 0.72, -1.7, 0.38), (s * 0.72, -2.1, 0.68), 0.03, "metal_peint", "#2d2b28", 4)
        rod(m, (s * 0.72, 1.7, 0.38), (s * 0.72, 2.1, 0.68), 0.03, "metal_peint", "#2d2b28", 4)
    boite(m, (-0.38, 0.38), (-0.45, 0.45), (0.20, 0.62), "metal_peint", "#24221f")  # moteurs
    # Compartiment : bas de caisse, panneaux crème, trois baies, attique.
    ys = np.array([-S, S])
    for s in (-1, 1):
        for z, mat, c in ([((0.93, 0.64), (0.985, 0.80), (1.02, 1.03))], "metal_peint", bas), ([((1.024, 1.03), (1.05, 1.16), (1.05, 1.50))], "metal_peint", creme):
            P = np.array([[(s * x, y, h) for x, h in z[0]] for y in ys])
            nappe(m, P, mat, c, N=X * s)
        bord = lambda y0, y1, z0, z1, x0, x1: [(s * x0, y0, z0), (s * x0, y1, z0), (s * x1, y1, z1), (s * x1, y0, z1)]
        cadre(m, bord(-S + 0.08, S - 0.08, 0.70, 0.98, 0.972, 1.026), "metal_peint", creme, X * s)  # bande claire du bas
        boite(m, (s * 1.03, s * 1.075), (-S, S), (1.50, 1.545), "bois_peint", filet)
        boite(m, (s * 1.0, s * W), (-S, S), (2.52, 2.64), "metal_peint", creme)
        baies = [(-2.23, -0.84), (-0.70, 0.70), (0.84, 2.23)]
        for a, b in zip([-S] + [v for _, v in baies], [u for u, _ in baies] + [S]):
            boite(m, (s * 0.99, s * W), (a, b), (1.54, 2.53), "metal_peint", creme, skip="zZ")
        for u, v in baies:
            cadre(m, [(s * 1.0, u, 1.54), (s * 1.0, v, 1.54), (s * 1.0, v, 2.53), (s * 1.0, u, 2.53)], "verre", VITRE, X * s)
            if lod == 0:
                for y, d in ((u, 1), (v, -1)):  # angles hauts arrondis
                    q = [(s * 1.046, y, 2.525)] + [(s * 1.046, y + d * 0.12 * (1 - math.cos(t)), 2.525 - 0.12 * (1 - math.sin(t))) for t in np.linspace(0, np.pi / 2, 5)]
                    cadre(m, q, "metal_peint", creme, X * s)
                boite(m, (s * 1.0, s * 1.012), (u, v), (2.14, 2.17), "bois_peint", BOIS)
        if lod == 0:
            for z0, z1, x0, x1 in ((0.72, 0.96, 0.980, 1.026), (1.08, 1.44, 1.040, 1.054)):  # filets
                pipe(m, bord(-S + 0.14, S - 0.14, z0, z1, x0, x1) + bord(-S + 0.14, S - 0.14, z0, z1, x0, x1)[:1], 0.006, "metal_peint", filet, 3)
            t = np.linspace(0, 2 * np.pi, 13)
            pipe(m, np.c_[np.full(13, s * 1.054), np.cos(t) * 0.26, 1.265 + np.sin(t) * 0.15], 0.006, "metal_peint", filet, 3)
        # Panneaux de toiture, sans réclame.
        boite(m, (s * 0.955, s * 0.985), (-S, S), (2.86, 3.24), "metal_peint", panneau)
        if lod == 0:
            pipe(m, [(s * 0.97, -S - 0.05, 3.27), (s * 0.97, S + 0.05, 3.27)], 0.018, "bois_peint", creme, 5)
            for y in np.linspace(-S + 0.1, S - 0.1, 5):
                rod(m, (s * 0.95, y, 3.18), (s * 0.66, y, 3.10), 0.010, "metal_peint", NOIR, 3)
    for s in (-1, 1):  # plateformes, tournées bout pour bout
        r = lambda p: (s * p[0], s * p[1], *p[2:])
        cadre(m, [r(p) for p in ((W - 0.01, S, 0.70), (-W + 0.01, S, 0.70), (-W + 0.01, S, 2.62), (W - 0.01, S, 2.62))], "bois_peint", BOIS, Y * s)
        cadre(m, [r(p) for p in ((0.36, S + 0.012, 0.80), (-0.36, S + 0.012, 0.80), (-0.36, S + 0.012, 2.45), (0.36, S + 0.012, 2.45))], "bois_peint", "#744a30", Y * s)
        for x0, x1, z0 in ((-0.27, 0.27, 1.5), (0.47, 0.90, 1.6), (-0.90, -0.47, 1.6)):
            cadre(m, [r(p) for p in ((x1, S + 0.02, z0), (x0, S + 0.02, z0), (x0, S + 0.02, 2.36), (x1, S + 0.02, 2.36))], "verre", VITRE, Y * s)
        q = bout(n)
        sol = [(0.96, S - 0.02), *(q * 0.985), (-0.96, S - 0.02)]
        cadre(m, [r((x, y, 0.72)) for x, y in sol], "bois_brut", "#6d5a45", Z)
        cadre(m, [r((x, y, 0.62)) for x, y in sol], "metal_peint", NOIR, -Z)
        f = np.array([[r((x, y, z)) for z in (0.62, 0.72)] for x, y in sol])
        nappe(m, f, "metal_peint", NOIR, coeur=r((0, 3.0, 0.6)))
        # Tablier : échancré à hauteur de main du côté de la porte.
        zs = (0.70, 0.76, 0.86, 1.34, 1.44, 1.50) if lod == 0 else (0.70, 1.50)
        ech = (0.0, 0.02, 0.12, 0.12, 0.02, 0.0) if lod == 0 else (0.0, 0.0)
        g = np.r_[[(0.968 * W, 3.18)], q, [(-0.968 * W, 3.18)]]
        P = np.array([[r((x, y + (e if i in (0, len(g) - 1) else 0), z)) for z, e in zip(zs, ech)] for i, (x, y) in enumerate(g)])
        nappe(m, P, "metal_peint", creme, coeur=r((0, 3.0, 1.1)), envers=lod == 0)
        for z, w in ((1.505, 0.022), (0.70, 0.016))[:2 - lod]:
            pipe(m, [r((x, y, z)) for x, y in g], w, "bois_peint", filet, (5, 3)[lod])
        if lod == 0:
            pipe(m, [r((x * 1.004, y + 0.008, 0.80)) for x, y in q[2:-2]] + [r((x * 1.004, y + 0.008, 1.42)) for x, y in q[2:-2][::-1]] + [r((q[2][0] * 1.004, q[2][1] + 0.008, 0.80))], 0.006, "metal_peint", filet, 3)
        for x in (1, -1):  # joue contre le compartiment et marchepied
            P = np.array([[r((x * 0.97 * W, y, z)) for z in zs] for y in (S, S + 0.16)])
            if lod == 0:
                P[1, 2:4, 1] -= s * 0.09
            nappe(m, P, "metal_peint", creme, N=X * x * s, envers=lod == 0)
            boite(m, r((x * 0.80, 0))[0:1] + r((x * 1.08, 0))[0:1], (s * 2.52, s * 3.22), (0.355, 0.385), "bois_brut", "#6d5a45")
            for y in (2.58, 3.16) if lod == 0 else ():
                rod(m, r((x * 0.92, y, 0.37)), r((x * 0.92, y, 0.66)), 0.014, "metal_peint", NOIR, 4)
            if lod == 0:
                for y in (S + 0.05, 3.28):
                    rod(m, r((x * 1.045, y, 0.95)), r((x * 1.045, y, 1.95)), 0.013, "metal", "#a48a4c", 5)
        # Montants et glaces du pare-brise, posés sur le tablier.
        i = [0, 3, 4, 8, 9, 12] if lod == 0 else [0, 2, 4, 6]
        v = [q[k] for k in i] if lod == 0 else [q[0], q[1], q[-2], q[-1]]
        v = v if lod else [q[0], q[3], q[9], q[12]]
        for a, b in zip(v, v[1:]):
            e = r((a[0] + b[0], a[1] + b[1] - 6.0, 0))
            cadre(m, [r((*a, 1.51)), r((*b, 1.51)), r((*b, 2.55)), r((*a, 2.55))], "verre", VITRE, e)
            cadre(m, [r((*(a * 0.996), 1.51)), r((*(b * 0.996), 1.51)), r((*(b * 0.996), 2.55)), r((*(a * 0.996), 2.55))], "verre", VITRE, -vec(e))
        for a in v:
            rod(m, r((*a, 1.5)), r((*a, 2.6)), 0.034, "metal_peint", creme, (6, 3)[lod])
        phare(m, r((0, B + 0.12, 1.12)), 1, 0.11) if s > 0 else tour(m, r((0, B + 0.12, 1.12)), [(0, -0.2), (0.09, -0.12), (0.11, 0)], "metal", NICKEL, 7, -Y)
        if s < 0:
            tour(m, r((0, B + 0.12, 1.12)), [(0.11, 0), (0, 0.02)], "verre", "#e4e0cf", 7, -Y)
        boite(m, r((-0.05, 0))[0:1] + r((0.05, 0))[0:1], (s * 3.6, s * 4.22), (0.50, 0.58), "metal_peint", NOIR)
        tour(m, r((0, 4.22, 0.54)), [(0.04, -0.03), (0.15, -0.01), (0.15, 0.02), (0, 0.045)], "metal_peint", "#37342f", (10, 6)[lod], Y * s)
        for x in (-0.55, 0.55):  # chasse-corps
            rod(m, r((x, 3.45, 0.64)), r((x, 3.62, 0.14)), 0.014, "metal_peint", NOIR, 4)
        boite(m, (-0.78, 0.78), (s * 3.60, s * 3.64), (0.10, 0.22), "bois_brut", "#5d4b3a")
        if lod == 0:  # poste de conduite : manivelle et frein à main
            boite(m, r((0.12, 0))[0:1] + r((0.42, 0))[0:1], (s * 3.42, s * 3.70), (0.72, 1.62), "metal_peint", "#2b2a27")
            tour(m, r((-0.35, 3.52, 0.72)), [(0.025, 0), (0.025, 0.92), (0, 0.93)], "metal", "#a48a4c", 6)
            pipe(m, [r((-0.35, 3.52, 1.64)), r((-0.52, 3.44, 1.66)), r((-0.53, 3.43, 1.78))], 0.013, "metal", "#a48a4c", 5)
    # Corniche, pavillon bas, lanterneau, pavillon haut.
    c0, c1 = contour(n, 0.0), contour(n, 0.055)
    nappe(m, np.array([[(*a, 2.55), (*a, 2.70), (*b, 2.735), (*b, 2.79)] for a, b in zip(c0, c1)]), "metal_peint", creme, coeur=(0, 0, 2.6))
    cadre(m, [(x, y, 2.56) for x, y in c0[:-1]], "bois_peint", "#b8ad90", -Z)
    P = np.array([[(x * k, y * j, z) for k, j, z in ((1.05, 1.013, 2.79), (0.98, 0.985, 2.835), (0.80, 0.93, 2.90), (0.58, 0.84, 2.95))] for x, y in c0])
    nappe(m, P, "tissu", "#8d8878", N=Z)
    for s in (-1, 1):
        cadre(m, [(s * 0.60, -S, 2.90), (s * 0.60, S, 2.90), (s * 0.60, S, 3.24), (s * 0.60, -S, 3.24)], "bois_peint", creme, X * s)
        cadre(m, [(-0.60, s * S, 2.90), (0.60, s * S, 2.90), (0.60, s * S, 3.24), (-0.60, s * S, 3.24)], "bois_peint", creme, Y * s)
        for a in np.linspace(-S + 0.12, S - 0.70, 7) if lod == 0 else ():
            cadre(m, [(s * 0.606, a, 2.98), (s * 0.606, a + 0.58, 2.98), (s * 0.606, a + 0.58, 3.18), (s * 0.606, a, 3.18)], "verre", VITRE, X * s)
    y = np.linspace(-3.62, 3.62, (13, 7)[lod])
    x = np.linspace(-1, 1, (7, 5)[lod])
    f = np.clip((np.abs(y) - S) / (3.62 - S), 0, 1)
    P = np.array([[(u * 0.70 * (1 - 0.30 * q * q), b, 3.36 - 0.07 * u * u - 0.40 * q ** 1.8) for u in x] for b, q in zip(y, f)])
    nappe(m, P, "tissu", "#8d8878", N=Z, envers=lod == 0)
    for s in (0, -1):
        pipe(m, P[:, s] - Z * 0.02, 0.022, "bois_peint", creme, (5, 3)[lod])
    if not perche:
        return
    # Perche à roulette, tirée vers l'arrière, et sa corde.
    boite(m, (-0.22, 0.22), (-0.55, 0.55), (3.35, 3.42), "bois_brut", "#6d5a45")
    tour(m, (0, 0, 3.42), [(0.13, 0), (0.13, 0.05), (0.06, 0.08), (0.05, 0.2), (0, 0.22)], "metal_peint", NOIR, (10, 6)[lod])
    rod(m, (0, 0.08, 3.56), (0, -4.35, 5.46), 0.030, "metal_peint", "#2f2d2a", (6, 4)[lod], 0.016)
    if lod == 0:
        for s in (-0.09, 0.09):
            rod(m, (s, 0.45, 3.50), (s * 0.4, -0.35, 3.72), 0.02, "metal_peint", "#3b3833", 5)
        tour(m, (-0.02, -4.40, 5.50), [(0.0, 0), (0.055, 0.0), (0.03, 0.02), (0.055, 0.04), (0, 0.04)], "cuivre", "#9a6b45", 10, X)
        pipe(m, [(0, -4.30, 5.42), (0.02, -4.12, 4.1), (0.05, -4.02, 2.72)], 0.006, "tissu", "#6d6351", 3)


def barque(m, lod, bois="#3e3a31", L=7.2, W=0.68, avirons=True):
    """Barque à fond plat de l'Ill : bordés droits évasés, bouts relevés et coupés, membrures, deux bancs, avirons."""
    y = np.linspace(-1, 1, (13, 7, 4)[lod])
    w = W * np.clip(1 - np.abs(y) ** 2.6 * 0.74, 0.1, 1)
    fond = -0.14 + 0.36 * np.abs(y) ** 3
    haut = 0.30 + 0.26 * np.abs(y) ** 2.4
    y = y * L / 2
    f = lambda k, d=0.0: np.array([[(w[i] * k, y[i], haut[i]), (w[i] * k * 0.76, y[i], fond[i] + d)] for i in range(len(y))])
    for s in (-1, 1):
        nappe(m, f(s), "bois_peint", bois, N=X * s)
        nappe(m, f(s * 0.95, 0.03), "bois_brut", "#6b5b45", N=-X * s)
        nappe(m, np.array([[(w[i] * s * 1.02, y[i], haut[i] + 0.012), (w[i] * s * 0.90, y[i], haut[i] + 0.012)] for i in range(len(y))]), "bois_brut", "#7d6a50", N=Z)
    nappe(m, np.array([[(w[i] * s * 0.74, y[i], fond[i] + 0.035) for s in (-1, 1)] for i in range(len(y))]), "bois_brut", "#5d4f3c", N=Z)
    for i, s in ((0, -1), (-1, 1)):
        a, b = w[i], w[i] * 0.76
        cadre(m, [(a, y[i], haut[i]), (-a, y[i], haut[i]), (-b, y[i], fond[i]), (b, y[i], fond[i])], "bois_peint", bois, Y * s)
        cadre(m, [(a, y[i] - s * 0.03, haut[i]), (-a, y[i] - s * 0.03, haut[i]), (-b, y[i] - s * 0.03, fond[i]), (b, y[i] - s * 0.03, fond[i])], "bois_brut", "#6b5b45", -Y * s)
        cadre(m, [(a, y[i], haut[i] + 0.013), (-a, y[i], haut[i] + 0.013), (-w[i - s if s < 0 else i - 1] * 0.9, y[i] - s * 0.55, haut[i] - 0.06), (w[i - s if s < 0 else i - 1] * 0.9, y[i] - s * 0.55, haut[i] - 0.06)], "bois_brut", "#7d6a50", Z)
    if lod == 2:
        return
    for q in (-0.9, 0.95):
        k = float(np.interp(q, y, w)) * 0.88
        boite(m, (-k, k), (q - 0.13, q + 0.13), (0.17, 0.205), "bois_brut", "#87745a")
    if lod:
        return
    for q in np.linspace(-L * 0.36, L * 0.36, 7):
        k, g, h = (float(np.interp(q, y, v)) for v in (w, fond, haut))
        for s in (-1, 1):
            rod(m, (s * k * 0.73, q, g + 0.05), (s * k * 0.94, q, h - 0.02), 0.022, "bois_brut", "#5d4f3c", 4)
        boite(m, (-k * 0.72, k * 0.72), (q - 0.025, q + 0.025), (g + 0.03, g + 0.075), "bois_brut", "#5d4f3c", skip="z")
    if avirons:
        for s in (-1, 1):
            rod(m, (s * 0.22, -1.7, 0.225), (s * 0.12, 1.2, 0.225), 0.02, "bois_brut", "#a08a66", 6)
            cadre(m, [(s * 0.12 - 0.07, 1.85, 0.235), (s * 0.12 + 0.07, 1.85, 0.235), (s * 0.12 + 0.05, 1.18, 0.235), (s * 0.12 - 0.05, 1.18, 0.235)], "bois_brut", "#a08a66", Z)
    pipe(m, [(0, L / 2 - 0.15, haut[-1] + 0.02), (0.10, L / 2 - 0.45, 0.46), (-0.08, L / 2 - 0.55, 0.44), (0.05, L / 2 - 0.35, 0.47)], 0.012, "tissu", "#8d7c5c", 4)
    tour(m, (0.2, -2.3, fond[3] + 0.04), [(0.10, 0), (0.13, 0.24), (0.12, 0.24), (0.09, 0.02)], "metal", ACIER, 10)  # écope


def kiosque_presse(m, lod, tint="#3d4a3f"):
    """Kiosque octogonal à toit débordant bas, d'après une vue de la place d'Austerlitz datée de 1941 ; vitrines sans titres."""
    R, n = 1.05, 8
    a = np.radians(np.arange(n + 1) * 45 + 22.5)
    d = np.c_[np.cos(a), np.sin(a), 0 * a]
    if lod == 2:
        tour(m, (0, 0, 0), [(R, 0), (R, 2.35)], "bois_peint", tint, 6)
        tour(m, (0, 0, 0), [(1.5, 2.35), (0.2, 2.9), (0, 3.05)], "zinc", "#8b8f8c", 6)
        return
    for i in range(n):
        p, q = d[i] * R, d[i + 1] * R
        nn, u = (d[i] + d[i + 1]) / 1.848, (d[i + 1] - d[i])
        pan = lambda k, z0, z1, o: [p + u * R * k + nn * o + Z * z0, q - u * R * k + nn * o + Z * z0, q - u * R * k + nn * o + Z * z1, p + u * R * k + nn * o + Z * z1]
        cadre(m, pan(0, 0, 2.4, 0), "bois_peint", tint, nn)
        if i in (2, 1, 3, 5, 6, 0):
            cadre(m, pan(0.12, 0.98, 2.05, 0.006), "verre", VITRE, nn)
            if lod == 0:  # revues en rang : rectangles clairs, sans texte
                for z in (1.06, 1.40, 1.74):
                    for k, c in zip((0.16, 0.39, 0.62), ("#c9c0a8", "#b3a78d", "#d3ccb8") if (i + int(z * 3)) % 2 else ("#a9ab9f", "#cfc6ae", "#9c8f78")):
                        b = p + u * R * k + nn * 0.010
                        cadre(m, [b + Z * z, b + u * R * 0.2 + Z * z, b + u * R * 0.2 + Z * (z + 0.26), b + Z * (z + 0.26)], "tissu", c, nn)
        if lod == 0:
            cadre(m, pan(0.12, 0.16, 0.78, 0.008), "bois_peint", "#34403a", nn)
            rod(m, p * 1.0, p + Z * 2.4, 0.035, "bois_peint", tint, 6)
    tour(m, (0, 0, 0), [(R + 0.06, 0.0), (R + 0.06, 0.12), (R + 0.02, 0.14)], "pierre_claire", "#8d867a", 8 if lod else 16)
    k = (24, 8)[lod]
    tour(m, (0, 0, 0), [(R + 0.12, 0.84), (R + 0.12, 0.88), (R, 0.89)], "bois_peint", tint, k)
    tour(m, (0, 0, 0), [(R, 2.30), (1.42, 2.36), (1.50, 2.36), (1.50, 2.43)], "bois_peint", tint, k, net=True)
    tour(m, (0, 0, 0), [(1.52, 2.42), (1.25, 2.55), (0.75, 2.74), (0.30, 2.93), (0.16, 3.02), (0.10, 3.16), (0.04, 3.30), (0, 3.36)], "zinc", "#8b8f8c", k)
    if lod == 0:
        for i in range(n):
            pipe(m, [d[i] * r + Z * z for r, z in ((1.51, 2.44), (1.25, 2.565), (0.75, 2.755), (0.30, 2.945))], 0.014, "zinc", "#7a7e7b", 4)


# ---------------------------------------------------------------- ligne aérienne du tramway

def portee(m, lod, d):
    """Une portée de ligne aérienne : fils de contact, haubans, isolateurs, rosaces de façade, poteaux.

    d : points locaux lus dans data/decor/fils ; les fils sont des prismes à trois faces, visibles de tous côtés."""
    def fil(a, b, r, creux, tint):
        t = np.linspace(0, 1, (7, 4, 2)[lod])[:, None]
        pipe(m, vec(a) * (1 - t) + vec(b) * t - Z * creux * 4 * t * (1 - t), r, "metal_peint", tint, 3)
    for a, b in d["fils"]:
        fil(a, b, 0.008, 0.12, "#3a2c22")
    for x, y, z0, z1 in d["poteaux"]:
        c = (x, y, z0)
        h = z1 - z0
        if lod == 2:
            tour(m, c, [(0.10, 0), (0.07, h)], "metal_peint", "#46504a", 4)
            continue
        tour(m, c, [(0.17, 0), (0.17, 0.10), (0.145, 0.14), (0.135, 0.85), (0.15, 0.90), (0.115, 0.98), (0.105, h * 0.55), (0.115, h * 0.55 + 0.03), (0.115, h * 0.55 + 0.10), (0.085, h * 0.55 + 0.14), (0.072, h - 0.08), (0.10, h - 0.05), (0.08, h + 0.03), (0, h + 0.09)] if lod == 0 else [(0.15, 0), (0.12, 0.9), (0.075, h), (0, h + 0.08)], "metal_peint", "#46504a", (12, 6)[lod])
    if lod == 2 and (d["fils"] or d["poteaux"]):
        return
    for a, b in d["haubans"]:
        fil(a, b, 0.006, 0.0, "#2f2c28")
    if lod == 2:
        return
    for x, y, z, u, v in d["ancres"]:
        n = vec((u, v, 0))
        rod(m, vec((x, y, z)) - n * 0.02, vec((x, y, z)) + n * 0.24, 0.016, "fer_forge", "#2f2c28", (6, 3)[lod])
        if lod == 0:
            e = vec((x, y, z)) + n * 0.015
            w = np.cross(Z, n)
            t = np.linspace(0, 2 * np.pi, 13)[:-1]
            cadre(m, [e + (w * math.cos(k) + Z * math.sin(k)) * 0.085 for k in t], "fer_forge", "#2f2c28", n)
    for p in d["isolateurs"]:
        tour(m, vec(p), [(0, -0.07), (0.03, -0.06), (0.042, -0.03), (0.024, 0), (0.042, 0.03), (0.03, 0.06), (0, 0.07)] if lod == 0 else [(0, -0.07), (0.04, 0), (0, 0.07)], "metal_peint", "#6b4a35", (8, 4)[lod])


FILS = {k: v for f in sorted((Path(__file__).resolve().parents[2] / "data" / "decor" / "fils").glob("*.json")) for k, v in json.loads(f.read_text())["portees"].items()}


# ---------------------------------------------------------------- vers 1900 : bateaux-lavoirs, voitures à cheval et à bras, automobile

LINGE, CHAULE, GRIS = "#d8d4c7", "#c3bba6", "#8f887a"


def bateau_lavoir(m, lod, L=20.0, tuyaux=False, porte=False, seed=0):
    """Bateau-lavoir de l'Ill vers 1900 : ponton, toit de planches à deux pans bordé d'un lambrequin festonné, flanc ouvert côté rivière (-X).

    Largeur, égout et faîtage mesurés sur deux photos calées ; long de L mètres dans l'axe Y, ligne d'eau à z = 0."""
    W, E, ze, zf, h = 1.72, 2.08, 1.62, 2.76, L / 2  # demi-largeur, demi-toit, égout, faîtage, demi-longueur
    pente = (zf - ze) / E
    zt = lambda x: zf - 0.04 - pente * abs(x)
    rng = np.random.default_rng(seed)
    clos = min(1.9, 0.10 * L)  # longueur fermée de planches à chaque bout du flanc ouvert
    boite(m, (-W - 0.04, W + 0.04), (-h, h), (-0.35, 0.26), "bois_peint", "#a39b88", skip="z")
    cadre(m, [(W, -h, 1.9), (W, h, 1.9), (W, h, 0.26), (W, -h, 0.26)], "bois_peint", GRIS, X)
    if lod == 2:
        for s in (-1, 1):
            cadre(m, [(-W, s * h, 0.26), (W, s * h, 0.26), (W, s * h, zt(W)), (0, s * h, zf - 0.04), (-W, s * h, zt(W))], "bois_peint", CHAULE, Y * s)
            cadre(m, [(0, -h - 0.35, zf), (0, h + 0.35, zf), (s * E, h + 0.35, ze), (s * E, -h - 0.35, ze)], "bois_brut", GRIS, X * s + Z * 2)
            cadre(m, [(-W, s * h, 0.26), (-W, s * (h - clos), 0.26), (-W, s * (h - clos), zt(W)), (-W, s * h, zt(W))], "bois_peint", CHAULE, -X)
        cadre(m, [(-W + 0.05, -h, 0.26), (-W + 0.05, h, 0.26), (-W + 0.05, h, 1.75), (-W + 0.05, -h, 1.75)], "bois_brut", "#2c2721", -X)
        cadre(m, [(-W - 0.02, -h + clos, 1.36), (-W - 0.02, h - clos, 1.36), (-W - 0.02, h - clos, 1.12), (-W - 0.02, -h + clos, 1.12)], "tissu", LINGE, -X)
        return
    # Plancher, dedans des parois
    cadre(m, [(-W, -h, 0.27), (W, -h, 0.27), (W, h, 0.27), (-W, h, 0.27)], "bois_brut", "#5c5141", Z)
    cadre(m, [(W - 0.04, -h, 1.9), (W - 0.04, h, 1.9), (W - 0.04, h, 0.26), (W - 0.04, -h, 0.26)], "bois_brut", "#3d362d", -X)
    for s in (-1, 1):
        fond = [(-W, 0.26), (W, 0.26), (W, zt(W)), (0, zf - 0.04), (-W, zt(W))]
        cadre(m, [(x, s * h, z) for x, z in fond], "bois_peint", CHAULE, Y * s)
        cadre(m, [(x, s * (h - 0.04), z) for x, z in fond], "bois_brut", "#4a4136", -Y * s)
        for d, mat, c, sens in ((0, "bois_peint", CHAULE, -X), (0.04, "bois_brut", "#4a4136", X)):  # bouts fermés du flanc
            cadre(m, [(-W + d, s * h, 0.26), (-W + d, s * (h - clos), 0.26), (-W + d, s * (h - clos), zt(W)), (-W + d, s * h, zt(W))], mat, c, sens)
        cadre(m, [(-W, s * (h - clos), 0.26), (-W + 0.04, s * (h - clos), 0.26), (-W + 0.04, s * (h - clos), zt(W)), (-W, s * (h - clos), zt(W))], "bois_peint", CHAULE, -Y * s)
        for x in (-0.62, 0.62):  # petites fenêtres du pignon
            if porte and s < 0 and x > 0:
                continue
            y = s * (h + 0.006)
            cadre(m, [(x - 0.17, y, 1.32), (x + 0.17, y, 1.32), (x + 0.17, y, 1.64), (x - 0.17, y, 1.64)], "verre", "#23211e", Y * s)
            for a, b, c, d in ((-0.21, 0.21, 1.64, 1.68), (-0.21, 0.21, 1.28, 1.32), (-0.21, -0.17, 1.32, 1.64), (0.17, 0.21, 1.32, 1.64)) if lod == 0 else ():
                boite(m, (x + a, x + b), (min(y, y + s * 0.02), max(y, y + s * 0.02)), (c, d), "bois_peint", CHAULE)
        if lod == 0:  # couvre-joints des planches
            for x in np.linspace(-W + 0.02, W - 0.02, 13):
                boite(m, (x - 0.014, x + 0.014), tuple(sorted((s * h, s * (h + 0.012)))), (0.26, zt(x) - 0.01), "bois_peint", CHAULE, skip="zZ" + ("Y" if s < 0 else "y"))
            for y in np.arange(h - clos + 0.14, h - 0.05, 0.28):
                boite(m, (-W - 0.012, -W), (s * y - 0.014, s * y + 0.014), (0.26, zt(W)), "bois_peint", CHAULE, skip="zZX")
    if lod == 0:
        for y in np.arange(-h + 0.35, h - 0.2, 0.7):
            boite(m, (W, W + 0.014), (y - 0.02, y + 0.02), (0.26, zt(W)), "bois_peint", GRIS, skip="zZx")
    if porte:  # porte ouverte sur le pignon amont
        y = -h - 0.008
        cadre(m, [(0.25, y, 0.27), (1.0, y, 0.27), (1.0, y, 1.92), (0.25, y, 1.92)], "bois_brut", "#26211c", -Y)
        boite(m, (1.0, 1.035), (-h - 0.72, -h - 0.02), (0.29, 1.9), "bois_peint", CHAULE)
    # Porte et planche d'accès côté quai
    cadre(m, [(W + 0.016, 0.42, 0.28), (W + 0.016, -0.42, 0.28), (W + 0.016, -0.42, 1.72), (W + 0.016, 0.42, 1.72)], "bois_brut", "#2a251f", X)
    boite(m, (W, W + 0.95), (-0.32, 0.32), (0.27, 0.32), "bois_brut", "#84775f")
    # Toit de planches
    a = h + 0.35
    for s in (-1, 1):
        N = np.array([s * pente, 0, 1.0])
        cadre(m, [(0, -a, zf), (0, a, zf), (s * E, a, ze), (s * E, -a, ze)], "bois_brut", "#8d8676", N)
        cadre(m, [(0, -a, zf - 0.035), (0, a, zf - 0.035), (s * E, a, ze - 0.035), (s * E, -a, ze - 0.035)], "bois_brut", "#453d33", -N)
        for y in np.arange(-a + 0.02, a, 0.92) if lod == 0 else ():  # couvre-joints, un sur trois plus sombre
            p, q = np.array([s * 0.03, y, zf - 0.03 * pente]), np.array([s * (E - 0.01), y, ze + 0.01 * pente])
            c = ("#7a7465", "#8d8676", "#9a9383")[int(rng.integers(3))]
            u, w = Y * 0.022, N / np.linalg.norm(N) * 0.02
            cadre(m, [p - u + w, p + u + w, q + u + w, q - u + w], "bois_brut", c, N)
            cadre(m, [p + u, p + u + w, q + u + w, q + u], "bois_brut", c, Y)
            cadre(m, [p - u, p - u + w, q - u + w, q - u], "bois_brut", c, -Y)
    boite(m, (-0.07, 0.07), (-a, a), (zf - 0.02, zf + 0.025), "bois_brut", "#857e6e")

    def feston(p, q, sens, n):  # lambrequin : planche découpée en demi-ronds, deux faces
        p, q = vec(p), vec(q)
        for k in range(n if lod == 0 else 1):
            u, v = p + (q - p) * k / (n if lod == 0 else 1), p + (q - p) * (k + 1) / (n if lod == 0 else 1)
            for d, o in ((sens, 0.008), (-sens, -0.008)):
                b = [u, v, v - Z * 0.09, v + (u - v) * 0.25 - Z * 0.155, v + (u - v) * 0.75 - Z * 0.155, u - Z * 0.09] if lod == 0 else [u, v, v - Z * 0.14, u - Z * 0.14]
                cadre(m, [c + vec(sens) * o for c in b], "bois_peint", CHAULE, d)
    pas = 0.30
    feston((-E - 0.01, -a, ze), (-E - 0.01, a, ze), -X, int(2 * a / pas))
    boite(m, (E, E + 0.02), (-a, a), (ze - 0.12, ze), "bois_peint", GRIS)
    for s in (-1, 1):
        for t in (-1, 1):
            feston((0, s * a, zf), (t * E, s * a, ze), Y * s, 8)
    # Flanc ouvert : poteaux, sablière, barre à linge, planche à laver
    n = max(3, round((2 * h - 2 * clos) / 2.4))
    y = np.linspace(-h + clos, h - clos, n + 1)
    boite(m, (-W, -W + 0.09), (-h + clos, h - clos), (zt(W) - 0.14, zt(W) - 0.02), "bois_peint", CHAULE)
    boite(m, (-W - 0.26, -W + 0.12), (-h + 0.25, h - 0.25), (0.26, 0.31), "bois_brut", "#9d917a")
    boite(m, (-W - 0.02, -W + 0.03), (-h + clos, h - clos), (0.42, 0.50), "bois_peint", CHAULE)
    rod(m, (-W + 0.02, -h + clos, 1.40), (-W + 0.02, h - clos, 1.40), 0.022, "bois_peint", LINGE, (6, 3)[lod])
    for i, b in enumerate(y):
        if 0 < i < n:
            boite(m, (-W, -W + 0.09), (b - 0.045, b + 0.045), (0.31, zt(W) - 0.1), "bois_peint", GRIS, skip="zZ")
    for i, (b, c) in enumerate(zip(y, y[1:])):
        for k in range(2 if lod == 0 else 1):  # selles des laveuses : deux planches en V
            o = b + (c - b) * ((k + 0.5) / 2 if lod == 0 else 0.5)
            for s in (-1, 1):
                p = [(-W + 0.14, o + s * 0.10, 0.32), (-W + 0.62, o + s * 0.10, 0.32), (-W + 0.62, o + s * 0.40, 0.86), (-W + 0.14, o + s * 0.40, 0.86)]
                for d in (-1, 1):
                    cadre(m, [vec(q) + Y * d * 0.009 for q in p], "bois_peint", ("#c9c2af", "#a89d86")[k], Y * d)
                if lod == 0:
                    cadre(m, [p[0], p[3], vec(p[3]) + Y * 0.03, vec(p[0]) + Y * 0.03], "bois_peint", "#d5cfbe", -X)
        if lod == 0 and rng.random() < 0.6:  # corbeille de linge
            o = float(rng.uniform(b + 0.3, c - 0.3))
            tour(m, (-0.55, o, 0.27), [(0.20, 0), (0.27, 0.26), (0.25, 0.27)], "bois_brut", "#8d744d", 9)
            tour(m, (-0.55, o, 0.27), [(0.25, 0.24), (0.16, 0.34), (0, 0.37)], "tissu", LINGE, 7)
        for k in range(int(rng.integers(0, 3)) if lod == 0 else 1):  # linge pendu à la barre
            w, g = rng.uniform(0.24, 0.62), rng.uniform(0.38, 0.78)
            o = rng.uniform(b + 0.1, max(b + 0.11, c - 0.1 - w))
            u = np.linspace(0, 1, (5, 2)[lod])
            f = rng.uniform(0, 6)
            P = [[(-W - 0.012 + (0.03 * math.sin(7 * t + f) * (1 - v) if lod == 0 else 0), o + w * t * (1 - 0.06 * (1 - v)), 1.42 - g * (1 - v)) for v in ((0, 0.5, 1) if lod == 0 else (0, 1))] for t in u]
            nappe(m, P, "tissu", (LINGE, "#cbc6ba", "#b9c0c6", "#d8d4c7")[int(rng.integers(4))], N=-X, envers=True)
    # Pieux d'amarrage et tuyaux de la chaudière
    for x, b, z in ((-W - 0.24, -h + 0.05, 3.5), (-W - 0.24, h - 0.4, 3.2), (W + 0.26, -h + 0.6, 3.7), (W + 0.26, h - 0.5, 3.4)):
        rod(m, (x, b, -0.6), (x, b, z), 0.115, "bois_brut", "#4b443a", (9, 5)[lod], 0.095)
    for x in (-0.98, 1.05) if tuyaux else ():
        b, c = -h - 0.17, "#8b867b"
        pipe(m, [(x, -h, 0.80), (x, b, 0.86), (x, b, 1.1), (x, b, 3.05)], 0.065, "metal_peint", c, (8, 5)[lod])
        tour(m, (x, b, 3.05), [(0.13, 0.03), (0, 0.15)], "metal_peint", c, (9, 5)[lod])


def ponton_lavoir(m, lod):
    """Seconde plateforme du lavoir, devant le n° 22 : plancher sur pieux, garde-corps de bois, abri clair au toit bas (carte postale vers 1900)."""
    a, b, z = 1.45, 1.78, 0.90  # demi-profondeur vers la rive, demi-longueur, plancher
    c, p = "#c6bfab", "#5a5145"
    boite(m, (-a, a), (-b, b), (z - 0.10, z), "bois_brut", "#8a7f6b")
    x0, x1, y0, y1, h = 0.05, a - 0.05, -b + 0.05, 1.05, 1.32
    boite(m, (x0, x1), (y0, y1), (z, z + h), "bois_peint", c, skip="zZ")
    cadre(m, [(x0 - 0.12, y0 - 0.1, z + h - 0.08), (x0 - 0.12, y1 + 0.1, z + h - 0.08), (x1 + 0.1, y1 + 0.1, z + h + 0.14), (x1 + 0.1, y0 - 0.1, z + h + 0.14)], "bois_brut", "#a59d8a", Z)
    cadre(m, [(x0 - 0.12, y0 - 0.1, z + h - 0.12), (x0 - 0.12, y1 + 0.1, z + h - 0.12), (x1 + 0.1, y1 + 0.1, z + h + 0.10), (x1 + 0.1, y0 - 0.1, z + h + 0.10)], "bois_brut", "#4d4539", -Z)
    for y in (y0, y1):  # triangles sous le toit
        cadre(m, [(x0, y, z + h - 0.1), (x1, y, z + h - 0.1), (x1, y, z + h + 0.12)], "bois_peint", c, Y * np.sign(y - y0 - 0.1))
    for x in (-a + 0.12, a - 0.12):
        for y in (-b + 0.12, 0, b - 0.12):
            if lod < 2 or y:
                rod(m, (x, y, -0.6), (x, y, z - 0.08), 0.09, "bois_brut", p, (8, 5, 3)[lod])
    if lod == 2:
        return
    cadre(m, [(x0 - 0.004, -0.55, z + 0.02), (x0 - 0.004, 0.10, z + 0.02), (x0 - 0.004, 0.10, z + 1.15), (x0 - 0.004, -0.55, z + 1.15)], "bois_brut", "#2b2620", -X)
    P = [(x1, b - 0.06), (-a + 0.06, b - 0.06), (-a + 0.06, 0), (-a + 0.06, -b + 0.06), (x0, -b + 0.06)]
    for q in P:
        boite(m, (q[0] - 0.035, q[0] + 0.035), (q[1] - 0.035, q[1] + 0.035), (z, z + 0.95), "bois_peint", c, skip="z")
    for q, r in zip(P, P[1:]):
        for k in (0.45, 0.92) if lod == 0 else (0.92,):
            rod(m, (*q, z + k), (*r, z + k), 0.028, "bois_peint", c, (6, 4)[lod])
    if lod == 0:
        for q in np.linspace(-b + 0.35, b - 0.35, 9):
            boite(m, (-a, a), (q - 0.004, q + 0.004), (z, z + 0.003), "bois_brut", "#544b3e", skip="xXyYz")
        tour(m, (-0.8, 0.9, z), [(0.22, 0), (0.29, 0.28), (0.27, 0.29)], "bois_brut", "#8d744d", 10)
        tour(m, (-0.8, 0.9, z), [(0.27, 0.25), (0.18, 0.36), (0, 0.40)], "tissu", LINGE, 8)


def fiacre(m, lod, tint="#1a1b1d", bois="#3a1f1a", filet="#7d2b25"):
    """Fiacre fermé vers 1900 (landau à capote de cuir relevée), dételé, brancards au sol : silhouette de la photo du 8, quai des Bateliers."""
    V, A, rv, ra, cuir = 1.18, -0.86, 0.43, 0.54, "#1c1a19"
    for y, r in ((V, rv), (A, ra)):
        for s in (-1, 1):
            roue_charron(m, (s * 0.72, y, r), r, lod, bois, 14 if r > 0.5 else 12, 0.022)
            if lod < 2:
                ressort(m, (s * 0.46, y, r + 0.10), lod, 0.86, 0.10)
        if lod < 2:
            rod(m, (-0.72, y, r), (0.72, y, r), 0.026, "fer_forge", FER, 5)
    if lod == 2:
        C = [(-0.92, 0.50, 0.92, 1.70), (-0.5, 0.55, 0.60, 1.90), (0.5, 0.55, 0.60, 1.90), (0.86, 0.50, 0.92, 1.70)]
        P = [vec([(w, y, a), (w, y, b), (-w, y, b), (-w, y, a)]) for y, w, a, b in C]
        for p, q in zip(P, P[1:]):
            m.quad(p[0], q[0], q[1], p[1], "metal_peint", tint)
            m.quad(p[1], q[1], q[2], p[2], "tissu", cuir)
            m.quad(p[2], q[2], q[3], p[3], "metal_peint", tint)
        cadre(m, P[0], "metal_peint", tint, -Y)
        cadre(m, P[-1], "metal_peint", tint, Y)
        for s in (-1, 1):
            cadre(m, [(s * 0.556, -0.24, 1.16), (s * 0.556, 0.24, 1.16), (s * 0.556, 0.24, 1.66), (s * 0.556, -0.24, 1.66)], "verre", VITRE, X * s)
        boite(m, (-0.42, 0.42), (0.95, 1.45), (0.86, 1.24), "metal_peint", tint, skip="z")
        brancards(m, lod, 1.40, 0.34, 0.52, bois, 2.2)
        return
    caisse(m, lod, [(-0.94, 0.42, 0.47, 0.44, 0.98, 1.12, 1.62), (-0.82, 0.47, 0.53, 0.49, 0.78, 1.12, 1.82), (-0.45, 0.50, 0.56, 0.52, 0.62, 1.12, 1.90), (0.0, 0.51, 0.565, 0.525, 0.56, 1.12, 1.90), (0.45, 0.50, 0.56, 0.52, 0.62, 1.12, 1.90), (0.76, 0.47, 0.53, 0.49, 0.78, 1.12, 1.82), (0.88, 0.42, 0.47, 0.44, 0.98, 1.12, 1.62)], tint, ("tissu", cuir), [(-0.25, 0.25)], 1.18, 1.68, n=(4, 2))
    fonds = [(-0.94, 0.98), (-0.82, 0.78), (-0.45, 0.62), (0, 0.56), (0.45, 0.62), (0.76, 0.78), (0.88, 0.98)]
    nappe(m, [[(x, y, z) for x in (-0.44, 0.44)] for y, z in fonds], "metal_peint", NOIR, N=-Z)
    boite(m, (-0.05, 0.05), (A, V), (0.46, 0.54), "bois_peint", bois)  # flèche du train
    tour(m, (0, V, 0.60), [(0.30, 0), (0.30, 0.03), (0, 0.03)], "fer_forge", FER, (16, 8)[lod], net=True)
    # Siège du cocher, coffre et planche aux pieds
    boite(m, (-0.40, 0.40), (0.95, 1.40), (0.66, 1.16), "metal_peint", tint)
    boite(m, (-0.43, 0.43), (0.93, 1.42), (1.16, 1.27), "tissu", CUIR)
    cadre(m, [(-0.40, 0.955, 1.27), (0.40, 0.955, 1.27), (0.40, 0.90, 1.50), (-0.40, 0.90, 1.50)], "tissu", CUIR, Y)
    cadre(m, [(-0.40, 0.945, 1.27), (0.40, 0.945, 1.27), (0.40, 0.89, 1.50), (-0.40, 0.89, 1.50)], "tissu", CUIR, -Y)
    for s, d in ((1, Y - Z), (-1, Z - Y)):
        cadre(m, [(-0.40, 1.40, 0.70 - 0.012 * s), (0.40, 1.40, 0.70 - 0.012 * s), (0.40, 1.86, 0.96 - 0.012 * s), (-0.40, 1.86, 0.96 - 0.012 * s)], "bois_peint", tint, d)
    for s in (-1, 1):
        # garde-boue de cuir, marchepied, lanterne, poignée
        for y, r, e in ((A, ra, 0.62), (V, rv, 0.55)):
            q = np.linspace(0.45, 2.55, (9, 4)[lod])
            P = np.array([[(s * (0.72 + d), y + (r + 0.10) * math.cos(t), r + (r + 0.10) * math.sin(t)) for d in (-0.13, 0.13)] for t in q])
            nappe(m, P, "tissu", cuir, coeur=(s * 0.72, y, r), envers=True)
        boite(m, (s * 0.60 - 0.13, s * 0.60 + 0.13), (-0.16, 0.16), (0.40, 0.425), "fer_forge", NOIR)
        rod(m, (s * 0.50, 0, 0.62), (s * 0.60, 0, 0.42), 0.012, "fer_forge", NOIR, 4)
        if lod == 0:
            boite(m, (s * 0.53 - 0.05, s * 0.53 + 0.05), (0.98, 1.08), (1.20, 1.36), "verre", "#d9d2b4")
            boite(m, (s * 0.53 - 0.06, s * 0.53 + 0.06), (0.97, 1.09), (1.17, 1.20), "metal", "#a98a4c")
            tour(m, (s * 0.53, 1.03, 1.36), [(0.075, 0), (0.03, 0.06), (0.03, 0.12), (0, 0.13)], "metal", "#a98a4c", 8)
            rod(m, (s * 0.575, 0.20, 1.06), (s * 0.575, 0.12, 1.06), 0.010, "metal", "#a98a4c", 5)
            for y in (-0.28, 0.28):
                rod(m, (s * 0.52, y, 0.62), (s * 0.568, y, 1.12), 0.004, "metal_peint", filet, 3)
            pipe(m, [(s * 0.40, -1.0, 0.98), (s * 0.42, -1.18, 0.86), (s * 0.44, -1.12, 0.70), (s * 0.46, -0.98, 0.66)], 0.016, "fer_forge", NOIR, 5)  # ressort en C
    brancards(m, lod, 1.40, 0.34, 0.52, bois, 2.2)


def charrette_bras(m, lod, L=2.5, w=0.52, r=0.60, bois="#b3a68c", planche="#a2957c", bord="barreaux", charge=None, seed=0):
    """Charrette à bras à deux grandes roues, posée sur ses brancards (place du Corbeau, 1897 et vers 1903). bord : barreaux, planches ou rien ; charge : tonneaux ou sacs."""
    for s in (-1, 1):
        roue_charron(m, (s * (w + 0.13), 0, r), r, lod, bois, 12, 0.026)
    if lod < 2:
        rod(m, (-w - 0.13, 0, r), (w + 0.13, 0, r), 0.028, "fer_forge", FER, 5)
    j, a, b, z = Mesh(), -L * 0.52, L * 0.48, 0.10  # repère de l'essieu, avant l'inclinaison
    n = (5, 1, 1)[lod]
    for k in range(n):
        boite(j, (-w + 2 * w * k / n, -w + 2 * w * (k + 1) / n - 0.006 * (lod == 0)), (a, b), (z, z + 0.028), "bois_brut", planche)
    bout = b + 1.05
    for s in (-1, 1):
        boite(j, (s * (w - 0.12) - 0.03, s * (w - 0.12) + 0.03), (a, b), (z - 0.08, z), "bois_peint", bois)
        rod(j, (s * (w - 0.12), b - 0.1, z - 0.04), (s * (w - 0.16), bout, z - 0.02), 0.030, "bois_peint", bois, (6, 4, 3)[lod], 0.02)
        if bord == "planches":
            boite(j, (s * (w + 0.012) - 0.012, s * (w + 0.012) + 0.012), (a, b), (z, z + 0.36), "bois_brut", planche)
            for y in np.linspace(a + 0.08, b - 0.08, 5) if lod == 0 else ():
                boite(j, (s * (w + 0.042) - 0.018, s * (w + 0.042) + 0.018), (y - 0.03, y + 0.03), (z - 0.06, z + 0.40), "bois_peint", bois)
        elif bord:
            rod(j, (s * (w + 0.05), a - 0.05, z + 0.34), (s * (w + 0.05), b + 0.05, z + 0.34), 0.022, "bois_peint", bois, (6, 4, 3)[lod])
            for y in np.linspace(a + 0.05, b - 0.05, (10, 4)[lod]) if lod < 2 else ():
                rod(j, (s * w, y, z), (s * (w + 0.05), y, z + 0.34), 0.012, "bois_peint", bois, (4, 3)[lod])
    if bord == "planches":
        boite(j, (-w, w), (a - 0.024, a), (z, z + 0.36), "bois_brut", planche)
        boite(j, (-w, w), (b, b + 0.024), (z, z + 0.36), "bois_brut", planche)
    if lod < 2:
        rod(j, (-w + 0.14, bout - 0.12, z - 0.02), (w - 0.14, bout - 0.12, z - 0.02), 0.018, "bois_peint", bois, 5)
        for y in (a + 0.1, 0, b - 0.1):
            boite(j, (-w, w), (y - 0.035, y + 0.035), (z - 0.06, z), "bois_peint", bois, skip="Z")
    if charge == "tonneaux":
        for k, y in enumerate((a + 0.42, a + 1.05, a + 1.68)):
            t = [(0, -0.42), (0.23, -0.42), (0.28, -0.2), (0.295, 0), (0.28, 0.2), (0.23, 0.42), (0, 0.42)]
            tour(j, (0, y, z + 0.32), t, "bois_brut", ("#8a7150", "#7b6446", "#94805c")[k], (14, 8, 5)[lod], X)
            for u in (-0.30, -0.12, 0.12, 0.30) if lod == 0 else ():
                q = float(np.interp(abs(u), (0, 0.2, 0.42), (0.295, 0.28, 0.23))) + 0.004
                tour(j, (0, y, z + 0.32), [(q, u - 0.018), (q, u + 0.018)], "fer_forge", "#3a3835", 14, X, net=True)
    elif charge == "sacs":
        for k, (x, y) in enumerate(((-0.24, a + 0.4), (0.24, a + 0.5), (-0.2, a + 1.1), (0.25, a + 1.2), (0.0, a + 0.8))[:5 if lod < 2 else 2]):
            sac(j, (x, y, z + 0.03 + (0.30 if k == 4 else 0)), min(lod, 1), ("#a8987a", "#978668", "#b0a184")[k % 3], 0.9)
    pose(m, j, (0, 0, r), tangage=-math.degrees(math.asin(min(0.9, (r + z - 0.05) / bout))))


def auto_1910(m, lod, tint="#1d2023", filet="#8c7a4c", jante="#6b5636"):
    """Automobile fermée vers 1910 (coupé de ville) : capot bas, châssis haut, caisse arrière vitrée, toit prolongé sur le chauffeur (rue des Bouchers, vers 1910)."""
    V, A, r, voie, LAITON, T = 1.42, -1.18, 0.42, 1.30, "#b0904f", ("tissu", "#8f8a7c")
    if lod == 2:
        loin(m, tint, NOIR, jante, T, [(-1.62, 0.56, 0.62, 1.25), (0.42, 0.56, 0.55, 1.15), (0.52, 0.34, 0.55, 1.08), (1.36, 0.30, 0.55, 1.04)], [(-1.62, 0.54, 1.2, 2.06), (-0.12, 0.60, 1.2, 2.12), (0.52, 0.60, 2.04, 2.10)], (1.28, 1.92), (V, A), r, voie)
        return
    for y in (V, A):
        for s in (-1, 1):
            roue(m, (s * voie / 2, y, r), r, lod, jante, s, "bois", 0.045)
        rod(m, (-voie / 2, y, r), (voie / 2, y, r), 0.03, "metal_peint", NOIR, 4)
    for s in (-1, 1):
        x = s * (voie / 2 + 0.02)
        aile(m, lod, x, [(V + 0.52, 0.66), (V + 0.28, 0.93), (V - 0.02, 0.985), (V - 0.34, 0.88), (V - 0.62, 0.62), (V - 0.80, 0.44)], 0.25, NOIR, 0.02, bavolet=0.40)
        aile(m, lod, x, [(A + 0.66, 0.44), (A + 0.50, 0.66), (A + 0.28, 0.90), (A - 0.04, 0.985), (A - 0.34, 0.90), (A - 0.52, 0.70)], 0.25, NOIR, 0.02)
        boite(m, tuple(sorted((x - 0.13, x + 0.13))), (A + 0.62, V - 0.76), (0.40, 0.43), "bois_brut", "#3b342b")
        boite(m, (s * 0.37 - 0.035, s * 0.37 + 0.035), (A - 0.42, V + 0.30), (0.46, 0.58), "metal_peint", NOIR)
        ressort(m, (s * 0.37, V, r + 0.06), lod)
        ressort(m, (s * 0.37, A, r + 0.06), lod)
    capot(m, (0.52, 0.36, 0.56, 1.10, 0.10), (1.34, 0.30, 0.56, 1.04, 0.10), lod, tint)
    calandre(m, 1.36, 0.30, 0.52, 1.06, lod)
    for s in (-1, 1):
        phare(m, (s * 0.44, 1.56, 0.84), lod, 0.115, LAITON)
        rod(m, (s * 0.38, 1.44, 0.58), (s * 0.44, 1.46, 0.76), 0.014, "metal_peint", NOIR, 4)
    # Caisse arrière, plancher et flancs bas du chauffeur
    caisse(m, lod, [(-1.66, 0.50, 0.55, 0.52, 0.66, 1.24, 1.98), (-1.52, 0.53, 0.60, 0.57, 0.60, 1.24, 2.10), (-0.9, 0.54, 0.62, 0.60, 0.56, 1.24, 2.13), (-0.12, 0.54, 0.62, 0.60, 0.56, 1.24, 2.13)], tint, T, [(-1.34, -0.86), (-0.76, -0.26)], 1.30, 1.95, n=(4, 2))
    boite(m, (-0.54, 0.54), (-0.12, 0.54), (0.56, 0.62), "bois_brut", "#4a4034")
    for s in (-1, 1):
        for d in (-1, 1):
            cadre(m, [(s * 0.58 + d * 0.008, -0.12, 0.60), (s * 0.55 + d * 0.008, 0.24, 0.60), (s * 0.55 + d * 0.008, 0.22, 0.86), (s * 0.59 + d * 0.008, -0.12, 1.18)], "metal_peint", tint, X * d)
        rod(m, (s * 0.56, 0.50, 0.62), (s * 0.57, 0.44, 2.05), 0.016, "metal", LAITON, (6, 4)[lod])  # montants du pare-brise
    boite(m, (-0.52, 0.52), (-0.10, 0.18), (0.62, 0.92), "metal_peint", tint)
    boite(m, (-0.52, 0.52), (-0.10, 0.20), (0.92, 1.04), "tissu", CUIR)
    boite(m, (-0.50, 0.50), (0.50, 0.56), (0.58, 1.16), "bois_peint", "#4a2e1e")
    for d in (-1, 1):
        cadre(m, [(-0.55, 0.49 + d * 0.004, 1.18), (0.55, 0.49 + d * 0.004, 1.18), (0.56, 0.44 + d * 0.004, 2.02), (-0.56, 0.44 + d * 0.004, 2.02)], "verre", "#76858a", Y * d)
    for z, y in ((1.18, 0.49), (1.60, 0.465), (2.03, 0.44)):
        rod(m, (-0.56, y, z), (0.56, y, z), 0.011, "metal", LAITON, (5, 3)[lod])
    for z, n in ((2.115, 1), (2.075, -1)):  # avancée du toit
        nappe(m, [[(x, y, z - 0.05 * abs(x / 0.62) ** 3) for x in (-0.62, -0.5, 0, 0.5, 0.62)] for y in (-0.13, 0.60)], *(T if n > 0 else ("bois_brut", "#5b4c39")), N=Z * n)
    for s in (-1, 1):
        cadre(m, [(s * 0.62, -0.13, 2.065), (s * 0.62, 0.60, 2.065), (s * 0.62, 0.60, 2.025), (s * 0.62, -0.13, 2.025)], "metal_peint", tint, X * s)
    cadre(m, [(-0.62, 0.60, 2.025), (0.62, 0.60, 2.025), (0.62, 0.60, 2.065), (0.5, 0.60, 2.10), (-0.5, 0.60, 2.10), (-0.62, 0.60, 2.065)], "metal_peint", tint, Y)
    if lod == 0:
        k = Mesh()
        pipe(k, [(0.20 * math.cos(q), 0.20 * math.sin(q), 0) for q in np.linspace(0, 2 * np.pi, 17)], 0.012, "bois_brut", "#3a2a1c", 5)
        for q in (0.5, 2.1, 3.7, 5.2):
            rod(k, (0, 0, 0), (0.20 * math.cos(q), 0.20 * math.sin(q), 0), 0.007, "metal", LAITON, 4)
        rod(k, (0, 0, -0.42), (0, 0, 0), 0.017, "metal", LAITON, 6)
        pose(m, k, (-0.26, 0.28, 1.20), tangage=38)
        for s in (-1, 1):  # lanternes de caisse, poignées, filets
            tour(m, (s * 0.60, 0.52, 1.10), [(0, 0), (0.05, 0.02), (0.06, 0.16), (0.03, 0.20), (0.03, 0.25), (0, 0.26)], "metal", LAITON, 8)
            rod(m, (s * 0.632, -0.72, 1.12), (s * 0.632, -0.62, 1.12), 0.010, "metal", LAITON, 5)
            for y in (-0.81, -0.21):
                rod(m, (s * 0.548, y, 0.60), (s * 0.623, y, 1.22), 0.004, "metal_peint", filet, 3)
            rod(m, (s * 0.622, -1.5, 1.235), (s * 0.622, -0.13, 1.245), 0.006, "metal_peint", filet, 3)


# ---------------------------------------------------------------- années 1970

def voiture(m, lod, tint, L, w, dessus, vitrage, essieux, r=0.295, sill=0.23, jante="#9a9c9b", baies=(), phares="ronds", bande=None, wt=0.78, portes=(), feux=(0.52, 0.70), pare=0.42, sombre="#1b1c1e", epaule=0.925, battants=False, actuelle=False):
    """Automobile des années 1970 ou d'aujourd'hui (`actuelle`), de forme générique et sans marque : caisse d'une nappe à passages de roue découpés, pavillon vitré.

    dessus : ligne haute de la caisse [(y, z), ...] d'arrière en avant ; vitrage : (y bas arrière, y haut arrière, y haut avant, y bas avant, z toit) ;
    baies : [(y0, y1), ...] glaces latérales à la ceinture ; portes : joints ; battants : portes arrière à deux petites vitres ; feux : hauteurs des feux arrière ; pare : axe des pare-chocs."""
    D = vec(dessus)
    y0, y1 = D[0, 0], D[-1, 0]
    g0, h0, h1, g1, H = vitrage
    haut = lambda y: float(np.interp(y, D[:, 0], D[:, 1]))
    demi = lambda y: w * float(np.interp(y, [y0, y0 + 0.05, y0 + 0.35, 0, y1 - 0.45, y1 - 0.06, y1], [0.90, 0.95, 0.985, 1, 0.985, 0.94, 0.88]))
    cote = lambda y, z: demi(y) * float(np.interp((z - sill) / max(haut(y) - sill, 0.05), [0, 0.35, 0.80, 0.93, 1], [0.945, 1, 0.985, 0.96, 0.915]))
    R = r + 0.065
    if lod == 2:
        ks = [0, *(int(np.argmin(np.abs(D[:, 0] - q))) for q in (g0, g1)), len(D) - 1]
        S = [vec([(demi(D[k, 0]) * 0.98, D[k, 0], sill), (demi(D[k, 0]) * 0.96, D[k, 0], D[k, 1] if 0 < k < len(D) - 1 else D[k - 1 if k else 1, 1]), (-demi(D[k, 0]) * 0.96, D[k, 0], D[k, 1] if 0 < k < len(D) - 1 else D[k - 1 if k else 1, 1]), (-demi(D[k, 0]) * 0.98, D[k, 0], sill)]) for k in sorted({*ks})]
        T = [vec([(q * w * 0.92, y, haut(y)) for q in (1, -1)]) for y in (g0, g1)], [vec([(q * w * wt, y, H) for q in (1, -1)]) for y in (h0, h1)]
        for p, q in zip(S, S[1:]):
            for a in range(3):
                cadre(m, [p[a], q[a], q[a + 1], p[a + 1]], "metal_peint", tint, ((1, 0, 0), (0, 0, 1), (-1, 0, 0))[a])
        cadre(m, S[0], "metal_peint", tint, -Y)
        cadre(m, S[-1], "metal_peint", tint, Y)
        cadre(m, [*T[1][0], *T[1][1][::-1]], "metal_peint", tint, Z)
        cadre(m, [*T[0][0], *T[1][0][::-1]], "verre", VITRE, (0, -1, 0.5))
        cadre(m, [*T[0][1], *T[1][1][::-1]], "verre", VITRE, (0, 1, 0.5))
        for i, s in enumerate((1, -1)):
            cadre(m, [T[0][0][i], T[0][1][i], T[1][1][i], T[1][0][i]], "verre" if baies else "metal_peint", VITRE if baies else tint, X * s)
            for y in essieux:
                disque(m, (s * w * 1.005, y, r), r, "metal_peint", PNEU, 6, X * s)
        return
    # caisse
    ys = {y0, y0 + 0.02, y0 + 0.06, y1 - 0.02, y1 - 0.07, *(float(q) for q in D[:, 0])}
    if lod == 0:
        ys |= set(np.linspace(y0 + 0.1, y1 - 0.12, 15).round(3))
    ys = {y for y in ys if all(abs(y - e) > R + 0.02 for e in essieux)}
    for e in essieux:
        ys |= {e - R - 0.004, e + R + 0.004, *(e + R * math.cos(a) for a in np.linspace(0, math.pi, (13, 5)[lod]))}
    ys = sorted(ys)

    def bas(y):
        for e in essieux:
            if abs(y - e) <= R + 1e-9:
                return max(sill, r + math.sqrt(max(R * R - (y - e) ** 2, 0)))
        return sill
    P = []
    for y in ys:
        zb, zh = bas(y), haut(y)
        z = [zb + (zh - zb) * t for t in ((0, 0.18, 0.35, 0.6, 0.8, 0.93, 1) if lod == 0 else (0, 0.35, 0.85, 1))]
        c = [(cote(y, q), q) for q in z] + ([(demi(y) * 0.80, zh + 0.012), (demi(y) * 0.42, zh + 0.022)] if lod == 0 else []) + [(0, zh + 0.025)]
        P.append([(x, y, q) for x, q in c] + [(-x, y, q) for x, q in c[-2::-1]])
    P = vec(P)
    nappe(m, P, "metal_peint", tint, coeur=(0, 0, 0.4))
    for p, d in ((P[0], -Y), (P[-1], Y)):
        cadre(m, p, "metal_peint", tint, d)
    boite(m, (-w + 0.24, w - 0.24), (y0 + 0.12, y1 - 0.12), (0.19, max(0.5, sill + 0.2)), "metal_peint", NOIR)
    for e in essieux:
        for s in (-1, 1):
            a = np.linspace(0.02, math.pi - 0.02, (9, 5)[lod])
            Q = [[(s * v, e + R * math.cos(t), r + R * math.sin(t)) for v in (cote(e, r + R * math.sin(t)) - 0.003, w - 0.25)] for t in a]
            nappe(m, Q, "metal_peint", NOIR, N=np.array([[(0, -math.cos(t), -math.sin(t))] * 2 for t in a]))
            roue(m, (s * (w - 0.105), e, r), r, lod, jante, s, "plein", w=0.075)
    # pavillon
    pav = lambda y: H - 0.02 * abs((y - (h0 + h1) / 2) / ((h1 - h0) / 2)) ** 2
    zt = lambda y: float(np.interp(y, [g0, h0, (h0 + h1) / 2, h1, g1], [haut(g0), H - 0.02, H, H - 0.02, haut(g1)])) if not h0 < y < h1 else pav(y)
    bord = lambda y, z: w * (epaule + (wt - epaule) * max(z - haut(y), 0) / max(H - haut(y), 0.05))
    n = 4 if lod == 0 else 2
    G = sorted({g0, h0, h1, g1, *np.linspace(h0, h1, n + 1), *((h0 + 0.03 * (g0 - h0), h1 + 0.03 * (g1 - h1)) if lod == 0 else ())})
    V = []
    for y in G:
        zc, z = haut(y) - 0.01, zt(y)
        rr = min(0.09, (z - zc) * 0.4)
        b = bord(y, z)
        c = [(bord(y, zc), zc), (bord(y, z - rr), z - rr)] + ([(b - rr * 0.18, z - rr * 0.42), (b - rr * 0.55, z - rr * 0.1)] if lod == 0 else []) + [(b - rr * 1.2, z), (0, z + 0.015 * (z - zc))]
        V.append([(x, y, q) for x, q in c] + [(-x, y, q) for x, q in c[-2::-1]])
    nappe(m, V, "metal_peint", tint, coeur=(0, (g0 + g1) / 2, haut(0) - 0.2))

    def glace(q, sens, trim=True):
        q = vec(q)
        cadre(m, q, "verre", VITRE, sens)
        if lod == 0 and trim:
            pipe(m, [*q, q[0]], 0.007, *(("metal_peint", NOIR) if actuelle else ("metal", "#8d8f8e")), 3)
    for a, b, d in ((g0, h0, -1), (g1, h1, 1)):  # lunette arrière et pare-brise
        if abs(a - b) < 0.02:
            a, b = a, b + d * 1e-3
        if d < 0 and battants:
            z0, z1 = haut(a) + (H - haut(a)) * 0.22, H - 0.22
            for s in (-1, 1):
                glace([(s * w * u, a - 0.02 + (b - a) * (z - haut(a)) / (H - haut(a)), z) for u, z in ((0.12, z0), (0.70, z0), (0.70, z1), (0.12, z1))], -Y)
            rod(m, (0, y0 - 0.008, sill + 0.05), (0, y0 - 0.008, haut(y0 + 0.05) - 0.03), 0.006, "metal_peint", "#1a1a1b", 3)
            rod(m, (0, a - 0.008, haut(a) + 0.02), (0, b - 0.012, H - 0.10), 0.006, "metal_peint", "#1a1a1b", 3)
            continue
        t = lambda k: (a + (b - a) * k, haut(a) + (H - 0.02 - haut(a)) * k)
        (ya, za), (yb, zb) = t(0.10), t(0.93)
        N = vec((0, d * (H - haut(a)), abs(a - b)))
        N /= np.linalg.norm(N)
        glace([vec((s * bord(y, z) * 0.90, y, z)) + N * 0.022 for s, y, z in ((-1, ya, za), (1, ya, za), (1, yb, zb), (-1, yb, zb))], N)
    for u, v in baies:  # glaces latérales, coupées par les montants inclinés
        za, zb = max(haut(u), haut(v)) + 0.045, H - 0.085
        k = lambda z, y: float(np.clip(y, g0 + (h0 - g0) * (z - haut(g0)) / (H - haut(g0)) + 0.07, g1 + (h1 - g1) * (z - haut(g1)) / (H - haut(g1)) - 0.07))
        for s in (-1, 1):
            glace([(s * (bord(y, z) + 0.008), k(z, y), z) for y, z in ((u, za), (v, za), (v, zb), (u, zb))], X * s)
    # faces avant et arrière
    zf, zr = haut(y1 - 0.06), haut(y0 + 0.06)
    if actuelle:
        return face_actuelle(m, lod, tint, w, y0, y1, zf, sill, haut, cote, bord, bas, vitrage, feux, portes, battants, essieux, r)
    cadre(m, [(x, y1 + 0.012, z) for x, z in ((-w * 0.80, zf - 0.20), (w * 0.80, zf - 0.20), (w * 0.80, zf - 0.06), (-w * 0.80, zf - 0.06))], "metal_peint", sombre, Y)
    for s in (-1, 1):
        if phares == "ronds":
            tour(m, (s * w * 0.66, y1 + 0.012, zf - 0.13), [(0.082, 0), (0.082, 0.02), (0.05, 0.034), (0, 0.04)], "verre", "#d9d6c8", (14, 6)[lod], Y)
        else:
            cadre(m, [(s * w * a, y1 + 0.02, zf - b) for a, b in ((0.52, 0.19), (0.79, 0.19), (0.79, 0.07), (0.52, 0.07))], "verre", "#d9d6c8", Y)
        cadre(m, [(s * w * a, y1 + 0.016, zf - b) for a, b in ((0.60, 0.27), (0.78, 0.27), (0.78, 0.225), (0.60, 0.225))], "verre", "#b9732a", Y)
        cadre(m, [(s * w * a, y0 - 0.012, b) for a, b in ((0.60, feux[0]), (0.82, feux[0]), (0.82, feux[1]), (0.60, feux[1]))], "verre", "#7d1f1c", -Y)
        if lod == 0:
            cadre(m, [(s * w * a, y0 - 0.015, b) for a, b in ((0.74, feux[0] + 0.01), (0.81, feux[0] + 0.01), (0.81, feux[1] - 0.01), (0.74, feux[1] - 0.01))], "verre", "#b56a28", -Y)
    for y, d in ((y1 + 0.05, 1), (y0 - 0.05, -1)):  # pare-chocs et plaques, sans numéro
        b = [(-w * 0.99, y - d * 0.26, pare), (-w * 0.97, y - d * 0.05, pare), (-w * 0.80, y, pare), (w * 0.80, y, pare), (w * 0.97, y - d * 0.05, pare), (w * 0.99, y - d * 0.26, pare)]
        for q in ((-0.026, 0.026) if lod == 0 else (0,)):
            pipe(m, [(x, v, z + q) for x, v, z in b], 0.034 if lod == 0 else 0.055, "metal_peint" if bande == "noir" else "metal", "#2b2c2d" if bande == "noir" else "#a7a9a8", 5 if lod == 0 else 3)
        cadre(m, [(-0.26, y + d * 0.045, pare - 0.05), (0.26, y + d * 0.045, pare - 0.05), (0.26, y + d * 0.045, pare + 0.05), (-0.26, y + d * 0.045, pare + 0.05)], "metal_peint", "#18191a", Y * d)
    if lod:
        return
    for z in (0.05, 0.085, 0.12, 0.155):  # lames de la grille
        boite(m, (-w * 0.50, w * 0.50), (y1 + 0.012, y1 + 0.022), (zf - 0.20 + z - 0.004, zf - 0.20 + z + 0.004), "metal", "#8b8d8c", skip="yxX")
    for y in portes:
        for s in (-1, 1):
            pipe(m, [(s * (cote(y, z) + 0.0005), y, z) for z in np.linspace(max(bas(y), sill) + 0.01, haut(y) - 0.02, 7)], 0.0045, "metal_peint", "#1a1a1b", 3)
    for y in portes[1:]:
        for s in (-1, 1):
            z = haut(y) - 0.11
            boite(m, (s * (cote(y, z) - 0.01), s * (cote(y, z) + 0.026)), (y + 0.05, y + 0.18), (z - 0.012, z + 0.012), "metal", "#b0b1ae")
    e0, e1 = min(essieux) + R + 0.05, max(essieux) - R - 0.05
    for s in (-1, 1):
        z = sill + (haut(0) - sill) * 0.42
        pipe(m, [(s * (cote(y, z) + 0.004), y, z) for y in np.linspace(e0, e1, 5)], 0.009, "metal", "#8d8f8e", 3)
        yr = g1 - 0.32
        rod(m, (s * bord(yr, haut(yr)), yr, haut(yr) + 0.02), (s * (w + 0.05), yr + 0.02, haut(yr) + 0.09), 0.008, "metal", "#9a9c9b", 4)
        boite(m, (s * (w + 0.02), s * (w + 0.14)), (yr - 0.005, yr + 0.03), (haut(yr) + 0.06, haut(yr) + 0.15), "metal_peint", "#232425")
        rod(m, (s * 0.12, g1 - 0.01, haut(g1) + 0.05), (s * 0.12 + 0.30, g1 + (h1 - g1) * 0.33, haut(g1) + (H - haut(g1)) * 0.33 + 0.03), 0.005, "metal_peint", "#1a1a1b", 3)
    rod(m, (w * 0.55, y0 + 0.2, 0.24), (w * 0.55, y0 - 0.05, 0.24), 0.02, "metal", "#6d6a64", 6)


FORMES_78 = {
    # trois volumes, quatre portes
    "berline": dict(L=4.24, w=0.81, dessus=((-2.12, 0.58), (-2.10, 0.86), (-1.98, 0.92), (-1.18, 0.95), (0.0, 0.945), (0.92, 0.93), (1.10, 0.905), (1.95, 0.80), (2.10, 0.74), (2.12, 0.55)), vitrage=(-1.42, -0.86, 0.36, 0.98, 1.39), essieux=(-1.24, 1.27), baies=((-1.22, -0.30), (-0.22, 0.94)), portes=(-0.98, -0.26, 0.80), feux=(0.60, 0.80)),
    # petite voiture à hayon, deux portes
    "compacte": dict(L=3.52, w=0.76, dessus=((-1.76, 0.55), (-1.745, 0.82), (-1.66, 0.90), (-1.0, 0.915), (0.0, 0.905), (0.74, 0.885), (0.90, 0.86), (1.62, 0.77), (1.74, 0.71), (1.76, 0.52)), vitrage=(-1.62, -1.20, 0.20, 0.80, 1.38), essieux=(-1.20, 1.19), baies=((-1.40, -0.52), (-0.44, 0.76)), portes=(-0.50, 0.66), feux=(0.56, 0.74), phares="carres", r=0.275, bande="noir"),
    # break
    "break": dict(L=4.30, w=0.81, dessus=((-2.15, 0.55), (-2.13, 0.86), (-2.04, 0.93), (-1.1, 0.95), (0.0, 0.945), (0.92, 0.93), (1.10, 0.905), (1.97, 0.80), (2.13, 0.74), (2.15, 0.55)), vitrage=(-2.06, -1.78, 0.36, 0.98, 1.43), essieux=(-1.26, 1.29), baies=((-1.94, -1.06), (-0.98, -0.28), (-0.20, 0.94)), portes=(-0.98, -0.24, 0.80), feux=(0.58, 0.82), phares="carres"),
    # fourgonnette dérivée d'une petite voiture
    "livraison": dict(L=3.86, w=0.77, dessus=((-1.93, 0.50), (-1.925, 0.95), (-1.90, 1.0), (-0.30, 1.0), (0.05, 0.96), (0.90, 0.93), (1.06, 0.90), (1.80, 0.80), (1.91, 0.73), (1.93, 0.52)), vitrage=(-1.90, -1.84, 0.40, 0.98, 1.74), essieux=(-1.28, 1.30), baies=((-0.26, 0.92),), portes=(-0.24, 0.78), feux=(0.62, 0.82), wt=0.88, r=0.285, epaule=0.96, battants=True),
    # fourgon de livraison à cabine avancée
    "fourgon": dict(L=4.60, w=0.94, dessus=((-2.30, 0.60), (-2.295, 1.18), (-2.26, 1.22), (0.8, 1.22), (1.2, 1.20), (1.88, 1.16), (2.18, 1.08), (2.28, 0.98), (2.30, 0.60)), vitrage=(-2.27, -2.20, 1.42, 1.86, 2.14), essieux=(-1.45, 1.42), baies=((0.72, 1.80),), portes=(0.66, 1.70), feux=(0.70, 0.98), wt=0.88, r=0.31, epaule=0.97, battants=True, sill=0.30, pare=0.46, phares="ronds", bande="noir"),
}


def auto_78(m, lod, forme, tint, **k):
    voiture(m, lod, tint, **{**FORMES_78[forme], **k})


def face_actuelle(m, lod, tint, w, y0, y1, zf, sill, haut, cote, bord, bas, vitrage, feux, portes, battants, essieux, r):
    """Avant, arrière et détails d'une voiture actuelle : pare-chocs dans la caisse, optiques en amande, plaques blanches sans numéro."""
    g0, h0, h1, g1, H = vitrage
    for y, d in ((y1, 1), (y0, -1)):  # bouclier peint, bas noir
        G = [(-1.0, 0.30), (-0.985, 0.16), (-0.93, 0.07), (-0.78, 0.015), (-0.40, -0.005)] if lod == 0 else [(-1.0, 0.28), (-0.92, 0.06)]
        G += [(-x, q) for x, q in G[::-1]]
        S = [(-0.03, 0.0), (0.0, 0.045), (0.10, 0.055), (0.12, 0.055), (0.26, 0.055), (0.36, 0.035), (0.41, -0.02)] if lod == 0 else [(-0.03, 0.02), (0.11, 0.05), (0.40, 0.0)]
        k = 3 if lod == 0 else 1
        for (i, j), c in (((0, k), NOIR), ((k, len(S) - 1), tint)):
            nappe(m, [[(x * (w + q * 0.35), y - d * (v - q), sill + z) for x, v in G] for z, q in S[i:j + 1]], "metal_peint", c, coeur=(0, 0, sill + 0.2))
        z = sill + (0.20 if d > 0 else 0.52)
        cadre(m, [(x, y + d * (0.068 if d > 0 else 0.018), z + q) for x, q in ((-0.26, -0.055), (0.26, -0.055), (0.26, 0.055), (-0.26, 0.055))], "metal_peint", "#dcdcd6", Y * d)
    cadre(m, [(x, y1 + 0.016, z) for x, z in ((-w * 0.46, zf - 0.17), (w * 0.46, zf - 0.17), (w * 0.52, zf - 0.07), (-w * 0.52, zf - 0.07))], "metal_peint", "#141517", Y)
    for s in (-1, 1):
        cadre(m, [(s * w * a, y1 + c, zf - b) for a, b, c in ((0.54, 0.17, 0.02), (0.86, 0.15, -0.05), (0.90, 0.02, -0.08), (0.54, 0.07, 0.02))], "verre", "#c9cdcf", (s * 0.3, 1, 0))
        i = 0.76 if feux[1] - feux[0] > 0.3 else 0.58
        cadre(m, [(s * w * a, y0 - 0.014, b) for a, b in ((i + 0.03, feux[0] + 0.04), (0.885, feux[0]), (0.885, feux[1] - 0.03), (i, feux[1] - 0.05))], "metal_peint", "#8f1a18", -Y)
        cadre(m, [(s * (w + 0.002), y0 + q, b) for q, b in ((0.03, feux[0] + 0.02), (0.16, feux[0] + 0.06), (0.14, feux[1] - 0.05), (0.03, feux[1] - 0.04))], "metal_peint", "#8f1a18", X * s)
    if lod:
        return
    for e in essieux:  # jante à cinq branches : jours sombres
        for s in (-1, 1):
            for i in range(5):
                t = 2 * math.pi * i / 5
                q = [(rr * math.cos(t + a), rr * math.sin(t + a)) for rr, a in ((0.30 * r, 0.0), (0.60 * r, -0.42), (0.60 * r, 0.42))]
                cadre(m, [(s * (w - 0.105 + 0.052), e + u, r + v) for u, v in q], "metal_peint", "#1c1d1f", X * s)
    if battants:
        rod(m, (0, y0 - 0.008, sill + 0.44), (0, y0 - 0.008, haut(y0 + 0.05) - 0.03), 0.006, "metal_peint", "#1a1a1b", 3)
    for y in portes:
        for s in (-1, 1):
            pipe(m, [(s * (cote(y, z) + 0.0005), y, z) for z in np.linspace(max(bas(y), sill) + 0.04, haut(y) - 0.02, 7)], 0.0045, "metal_peint", "#1a1a1b", 3)
    for y in portes[:-1]:
        for s in (-1, 1):
            z = haut(y) - 0.13
            boite(m, (s * (cote(y, z) - 0.01), s * (cote(y, z) + 0.03)), (y + 0.06, y + 0.24), (z - 0.014, z + 0.014), "metal_peint", tint)
    for s in (-1, 1):
        yr = g1 - 0.42
        z = haut(yr) + 0.10
        boite(m, (s * (bord(yr, z) - 0.01), s * (w + 0.04)), (yr - 0.01, yr + 0.05), (z - 0.04, z), "metal_peint", NOIR)
        boite(m, (s * (w + 0.02), s * (w + 0.19)), (yr - 0.02, yr + 0.08), (z - 0.05, z + 0.10), "metal_peint", tint)
        rod(m, (s * 0.12, g1 - 0.02, haut(g1) + 0.05), (s * 0.12 + 0.42, g1 - 0.02 + (h1 - g1) * 0.12, haut(g1) + (H - haut(g1)) * 0.12 + 0.05), 0.007, "metal_peint", "#1a1a1b", 3)


FORMES_26 = {  # volumes courants des années 2010-2020, mesurés sur les photos de rue de 2026
    "mini": dict(L=3.60, w=0.815, dessus=((-1.80, 0.45), (-1.79, 0.86), (-1.72, 0.96), (-1.1, 0.985), (0, 0.97), (0.70, 0.95), (0.90, 0.92), (1.55, 0.80), (1.74, 0.70), (1.80, 0.45)), vitrage=(-1.68, -1.20, 0.05, 0.86, 1.49), essieux=(-1.18, 1.14), baies=((-1.30, -0.42), (-0.32, 0.80)), portes=(-0.46, 0.74), feux=(0.72, 0.94), r=0.30),
    "citadine": dict(L=4.05, w=0.87, dessus=((-2.02, 0.45), (-2.01, 0.88), (-1.93, 0.99), (-1.2, 1.00), (0, 0.98), (0.84, 0.955), (1.04, 0.93), (1.74, 0.80), (1.96, 0.70), (2.02, 0.45)), vitrage=(-1.86, -1.28, 0.06, 1.00, 1.46), essieux=(-1.28, 1.28), baies=((-1.52, -1.02), (-0.94, -0.10), (0.0, 0.94)), portes=(-0.98, -0.14, 0.86), feux=(0.74, 0.96), r=0.32),
    "berline": dict(L=4.75, w=0.93, dessus=((-2.37, 0.45), (-2.36, 0.90), (-2.26, 1.00), (-1.4, 1.00), (0, 0.96), (1.00, 0.935), (1.22, 0.91), (2.10, 0.78), (2.31, 0.68), (2.37, 0.45)), vitrage=(-2.02, -0.86, 0.12, 1.20, 1.44), essieux=(-1.45, 1.45), baies=((-1.55, -1.06), (-0.98, -0.10), (0.0, 1.10)), portes=(-1.02, -0.14, 0.92), feux=(0.76, 0.94), r=0.345, wt=0.72),
    "suv": dict(L=4.45, w=0.91, dessus=((-2.22, 0.50), (-2.21, 1.00), (-2.13, 1.12), (-1.3, 1.12), (0, 1.09), (0.94, 1.06), (1.14, 1.03), (1.94, 0.93), (2.16, 0.82), (2.22, 0.50)), vitrage=(-2.06, -1.62, 0.12, 1.06, 1.64), essieux=(-1.33, 1.36), baies=((-1.80, -1.14), (-1.06, -0.12), (-0.02, 1.0)), portes=(-1.10, -0.16, 0.92), feux=(0.84, 1.08), r=0.35, sill=0.27, wt=0.80),
    "ludo": dict(L=4.38, w=0.905, dessus=((-2.19, 0.45), (-2.185, 1.05), (-2.14, 1.10), (-1.0, 1.10), (0.3, 1.08), (1.04, 1.05), (1.22, 1.02), (1.92, 0.90), (2.13, 0.78), (2.19, 0.45)), vitrage=(-2.13, -2.04, 0.44, 1.14, 1.82), essieux=(-1.34, 1.36), baies=((-1.98, -1.12), (-1.02, -0.02), (0.10, 1.08)), portes=(-1.06, 0.02, 0.96), feux=(0.80, 1.16), r=0.325, wt=0.86, epaule=0.95),
    "fourgon": dict(L=5.0, w=0.96, dessus=((-2.50, 0.45), (-2.495, 1.12), (-2.46, 1.16), (0.4, 1.16), (0.9, 1.14), (1.50, 1.11), (1.68, 1.08), (2.24, 0.97), (2.44, 0.82), (2.50, 0.45)), vitrage=(-2.45, -2.38, 0.92, 1.62, 1.93), essieux=(-1.55, 1.66), baies=((0.52, 1.50),), portes=(-0.72, 0.42, 1.40), feux=(0.86, 1.30), r=0.335, wt=0.88, epaule=0.965, battants=True),
    "utilitaire": dict(L=5.4, w=1.02, dessus=((-2.70, 0.50), (-2.695, 1.26), (-2.66, 1.30), (0.6, 1.30), (1.1, 1.28), (1.78, 1.24), (1.94, 1.20), (2.44, 1.04), (2.64, 0.86), (2.70, 0.50)), vitrage=(-2.65, -2.58, 1.12, 1.88, 2.42), essieux=(-1.72, 1.74), baies=((0.72, 1.70),), portes=(-0.62, 0.60, 1.58), feux=(0.90, 1.44), r=0.345, wt=0.90, epaule=0.97, battants=True, sill=0.28),
}


def auto_26(m, lod, forme, tint, **k):
    if lod < 2:
        from .autos import auto

        return auto(m, lod, tint, **{**FORMES_26[forme], **k})
    voiture(m, lod, tint, **{"jante": "#a9acae", "wt": 0.76, "epaule": 0.94, "sill": 0.22, **FORMES_26[forme], "actuelle": True, **k})


def autocar_78(m, lod, tint="#e4e1d6", bas="#c9c5b6"):
    """Grand véhicule de transport, car ou autobus : caisse droite, baies hautes, sans inscription."""
    d = ((-5.15, 0.60), (-5.14, 1.30), (-5.10, 1.36), (0, 1.36), (5.06, 1.36), (5.13, 1.28), (5.15, 0.55))
    b = [(-4.85 + 1.36 * i, -4.85 + 1.36 * i + 1.26) for i in range(7)]
    voiture(m, lod, tint, 10.3, 1.24, d, (-5.10, -4.98, 4.84, 5.08, 2.95), (-2.75, 2.55), r=0.48, sill=0.34, baies=b if lod < 2 else b[:1], wt=0.94, epaule=0.985, feux=(0.80, 1.10), pare=0.50, portes=(3.35, 4.45), phares="ronds")
    if lod == 0:
        for s in (-1, 1):
            pipe(m, [(s * 1.243, y, 1.10) for y in (-5.0, 0, 5.0)], 0.014, "metal", "#9a9c9b", 3)
        for i in range(3):
            boite(m, (-0.45, 0.45), (-3.6 + 2.9 * i, -2.8 + 2.9 * i), (2.95, 3.02), "metal_peint", bas, skip="z")


def cyclomoteur(m, lod, tint="#3b4a63"):
    """Cyclomoteur à cadre ouvert, moteur sous le pédalier, garde-boue enveloppants, porte-bagages ; appuyé sur sa béquille."""
    r = 0.285
    A, V = np.array([0, -0.55, r]), np.array([0, 0.60, r])
    for c in (A, V):
        if lod == 2:
            for s in (-1, 1):
                disque(m, c + X * s * 0.025, r, "metal_peint", PNEU, 6, X * s)
            continue
        tour(m, c, [(r - 0.05, -0.022), (r - 0.012, -0.03), (r, 0), (r - 0.012, 0.03), (r - 0.05, 0.022)], "metal_peint", PNEU, (20, 8)[lod], X)
        tour(m, c, [(r - 0.05, 0.022), (r - 0.066, 0), (r - 0.05, -0.022)], "metal", "#a9aaa7", (20, 8)[lod], X, envers=lod == 0)
        if lod == 0:
            for i in range(14):
                t = 2 * math.pi * i / 14
                rod(m, c + X * (0.02 if i % 2 else -0.02), c + (Y * math.cos(t) + Z * math.sin(t)) * (r - 0.055), 0.002, "metal", ACIER, 3)
        tour(m, c, [(0, -0.04), (0.045, -0.035), (0.045, 0.035), (0, 0.04)], "metal", "#8d8e8b", (10, 5)[lod], X)
        a = np.linspace(-0.15, math.pi * 0.95, (9, 5)[lod])
        n = np.stack([0 * a, np.cos(a) * (1 if c is V else 1), np.sin(a)], 1)
        nappe(m, [[c + q * (r + 0.02) + X * x + q * (0.0 if abs(x) > 0.03 else 0.012) for x in (-0.045, 0, 0.045)] for q in n], "metal_peint", tint, N=np.repeat(n[:, None], 3, 1), envers=True)
    if lod == 2:
        cadre(m, [(0.05, -0.35, 0.33), (0.05, 0.25, 0.33), (0.05, 0.42, 0.78), (0.05, -0.30, 0.66)], "metal_peint", tint, X)
        cadre(m, [(-0.05, -0.35, 0.33), (-0.05, 0.25, 0.33), (-0.05, 0.42, 0.78), (-0.05, -0.30, 0.66)], "metal_peint", tint, -X)
        boite(m, (-0.09, 0.09), (-0.34, -0.06), (0.72, 0.80), "tissu", "#201d1b")
        boite(m, (-0.30, 0.30), (0.36, 0.40), (0.98, 1.01), "metal", "#a9aaa7")
        return
    k = (8, 4)[lod]
    pipe(m, courbe([(0, -0.24, 0.72), (0, -0.18, 0.44), (0, 0.05, 0.36), (0, 0.28, 0.50), (0, 0.43, 0.90)], (12, 6)[lod]), 0.032, "metal_peint", tint, k)  # poutre ouverte
    boite(m, (-0.055, 0.055), (-0.20, 0.06), (0.42, 0.62), "metal_peint", tint)  # réservoir
    for s in (-1, 1):
        rod(m, A + X * s * 0.06, (s * 0.05, -0.18, 0.44), 0.014, "metal_peint", tint, 4)
        rod(m, A + X * s * 0.06, (s * 0.05, -0.24, 0.68), 0.011, "metal_peint", tint, 4)
        rod(m, V + X * s * 0.055, (s * 0.05, 0.45, 0.74), 0.014, "metal", "#a9aaa7", 5)
        rod(m, (s * 0.05, -0.22, 0.42), (s * 0.13, -0.30, 0.02), 0.011, "metal_peint", NOIR, 4)
        rod(m, (s * 0.07, -0.02, 0.27), (s * 0.17, -0.02, 0.27), 0.010, "metal_peint", NOIR, 4)
        pipe(m, courbe([(0, 0.42, 0.93), (s * 0.12, 0.44, 1.0), (s * 0.27, 0.36, 1.02), (s * 0.33, 0.25, 1.0)], (7, 4)[lod]), 0.011, "metal", "#b0b1ae", 5)
        rod(m, (s * 0.33, 0.25, 1.0), (s * 0.35, 0.17, 0.985), 0.016, "metal_peint", NOIR, 5)
        rod(m, (s * 0.07, -0.30, 0.66), (s * 0.07, -0.80, 0.68), 0.007, "metal", "#a9aaa7", 4)
    boite(m, (-0.09, 0.09), (-0.03, 0.17), (0.20, 0.36), "metal", "#77797a")  # moteur
    for z in (0.23, 0.26, 0.29, 0.32) if lod == 0 else ():
        boite(m, (-0.105, 0.105), (0.0, 0.14), (z, z + 0.008), "metal", "#8d8f8f")
    rod(m, (0.09, 0.05, 0.22), (0.10, -0.62, 0.20), 0.028, "metal", "#a4a5a2", (8, 4)[lod], 0.034)  # échappement
    boite(m, (-0.085, 0.085), (-0.72, -0.42), (0.675, 0.69), "metal", "#a9aaa7")
    nappe(m, [[(x * u, y, 0.80 - 0.02 * abs(x) ** 2 + dz) for x in (-1, -0.6, 0, 0.6, 1)] for y, u, dz in ((-0.38, 0.09, -0.01), (-0.32, 0.12, 0.01), (-0.16, 0.10, 0), (-0.04, 0.045, -0.005))], "tissu", "#201d1b", N=Z, envers=True)
    rod(m, (0, -0.24, 0.70), (0, -0.24, 0.79), 0.014, "metal", "#a9aaa7", 5)
    tour(m, (0, 0.50, 0.86), [(0, -0.12), (0.05, -0.10), (0.072, 0), (0.05, 0.015), (0, 0.02)], "metal_peint", tint, (12, 6)[lod], Y)
    cadre(m, [(x * 0.055, 0.522, 0.86 + z * 0.055) for x, z in ((math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1])], "verre", "#dcd9cb", Y)
    boite(m, (-0.03, 0.03), (-0.86, -0.845), (0.50, 0.56), "verre", "#8b201c")


def benne(m, lod, tint="#b98a2b", charge=True, seed=1):
    """Benne de chantier amovible, tôle nervurée, chargée de gravats."""
    fond, haut_, l0, l1, h = 1.25, 1.75, 0.80, 0.90, 1.18
    a, b = [(-l0, -fond, 0.10), (l0, -fond, 0.10), (l0, fond, 0.10), (-l0, fond, 0.10)], [(-l1, -haut_, h), (l1, -haut_, h), (l1, haut_, h), (-l1, haut_, h)]
    for i, d in enumerate((-Y, X, Y, -X)):
        j = (i + 1) % 4
        cadre(m, [a[i], a[j], b[j], b[i]], "metal_peint", tint, d)
        c = vec([a[i], a[j], b[j], b[i]]) - vec(d) * 0.03
        cadre(m, c, "metal_peint", "#5d4a24", -vec(d))
        pipe(m, [b[i], b[j]], 0.045, "metal_peint", tint, (6, 3)[min(lod, 1)])
        if lod == 0:
            for t in (0.2, 0.4, 0.6, 0.8):
                p, q = vec(a[i]) + (vec(a[j]) - vec(a[i])) * t, vec(b[i]) + (vec(b[j]) - vec(b[i])) * t
                rod(m, p + vec(d) * 0.01, q + vec(d) * 0.01, 0.034, "metal_peint", tint, 4)
    for x in (-0.55, 0.55):
        boite(m, (x - 0.06, x + 0.06), (-1.2, 1.2), (0, 0.10), "metal_peint", "#3b3a38")
    if lod < 2:
        for s in (-1, 1):
            for y in (-0.7, 0.7):
                rod(m, (s * 0.86, y, 0.72), (s * 1.00, y, 0.72), 0.045, "metal", "#6d6e6c", (8, 4)[lod])
    if charge:
        rng = np.random.default_rng(seed)
        n = (9, 5, 3)[lod]
        u, v = np.linspace(-0.92, 0.92, n), np.linspace(-1.0, 1.0, n + 2)
        K = [[(x * l1 * 0.98, y * haut_ * 0.98, h - 0.22 + 0.30 * (1 - x * x) * (1 - y ** 4) + (rng.uniform(-0.05, 0.06) if abs(x) < 0.9 and abs(y) < 0.95 else 0)) for x in u] for y in v]
        nappe(m, K, "enduit_ancien", "#a69a88", N=Z)
        for _ in range((26, 7, 0)[lod]):
            x, y, s = rng.uniform(-0.62, 0.62), rng.uniform(-1.3, 1.3), rng.uniform(0.07, 0.17)
            k = Mesh()
            boite(k, (-s, s), (-s * 0.6, s * 0.6), (-s * 0.35, s * 0.35), "brique" if rng.random() < 0.45 else "enduit_ancien", "#a3543f" if rng.random() < 0.45 else "#b4aa98")
            pose(m, k, (x, y, h - 0.12 + 0.30 * (1 - (x / l1) ** 2) * (1 - (y / haut_) ** 4)), rng.uniform(0, 180), rng.uniform(-30, 30), rng.uniform(-25, 25))


def bateau_promenade(m, lod, L=18.0, w=1.95, coque="#e6e5de", filet="#39556b"):
    """Vedette de promenade à toit clair et flancs vitrés, longue et basse, sans nom."""
    n = (31, 11, 4)[lod]
    y = np.linspace(-L / 2, L / 2, n)
    t = np.abs(np.linspace(-1, 1, n))
    b = w * np.where(np.linspace(-1, 1, n) > 0, np.sqrt(np.clip(1 - np.clip((t - 0.62) / 0.40, 0, 1) ** 2, 0.02, 1)), np.sqrt(np.clip(1 - np.clip((t - 0.78) / 0.30, 0, 1) ** 2, 0.1, 1)))
    for s in (-1, 1):
        nappe(m, [[(s * bb * 0.90, yy, -0.10), (s * bb, yy, 0.36), (s * bb, yy, 0.72)] for bb, yy in zip(b, y)], "metal_peint", coque, N=X * s)
        if lod < 2:
            pipe(m, [(s * (bb + 0.01), yy, 0.62) for bb, yy in zip(b, y)], 0.05, "metal_peint", filet, 4)
    nappe(m, [[(-bb, yy, 0.72), (0, yy, 0.75), (bb, yy, 0.72)] for bb, yy in zip(b, y)], "metal_peint", "#b9b5a6", N=Z)
    cadre(m, [(-b[0] * 0.9, -L / 2, -0.10), (b[0] * 0.9, -L / 2, -0.10), (b[0], -L / 2, 0.72), (-b[0], -L / 2, 0.72)], "metal_peint", coque, -Y)
    u0, u1, h = -L * 0.42, L * 0.30, 1.95
    f = lambda yy: float(np.interp(yy, y, b)) - 0.18
    k = (12, 6, 2)[lod]
    g = np.linspace(u0, u1, k + 1)
    nappe(m, [[(q * (f(v) + 0.06), v, h + 0.10 * (1 - q * q)) for q in ((-1, -0.7, 0, 0.7, 1) if lod < 2 else (-1, 0, 1))] for v in g], "metal_peint", "#e9e8e1", N=Z, envers=lod == 0)
    for s in (-1, 1):
        for p, q in zip(g, g[1:]):
            e = 0.05 if lod == 0 else 0
            cadre(m, [(s * f(p), p + e, 0.98), (s * f(q), q - e, 0.98), (s * f(q), q - e, h), (s * f(p), p + e, h)], "verre", VITRE, X * s)
            cadre(m, [(s * f(p), p, 0.72), (s * f(q), q, 0.72), (s * f(q), q, 0.98), (s * f(p), p, 0.98)], "metal_peint", coque, X * s)
            if lod == 0:
                boite(m, (s * f(p) - 0.03, s * f(p) + 0.03), (p - 0.05, p + 0.05), (0.72, h), "metal_peint", coque, skip="zZ")
    for v, d in ((u0, -1), (u1, 1)):
        cadre(m, [(-f(v), v, 0.72), (f(v), v, 0.72), (f(v), v, 0.98), (-f(v), v, 0.98)], "metal_peint", coque, Y * d)
        cadre(m, [(-f(v), v, 0.98), (f(v), v, 0.98), (f(v), v, h), (-f(v), v, h)], "verre", VITRE, Y * d)
    if lod == 0:  # garde-corps de la plage avant, taquets
        q = [(s * (float(np.interp(v, y, b)) - 0.08), v, 1.35) for s, v in ((-1, u1 + 0.1), (-1, L * 0.42), (-1, L * 0.47))] + [(s * (float(np.interp(v, y, b)) - 0.08), v, 1.35) for s, v in ((1, L * 0.47), (1, L * 0.42), (1, u1 + 0.1))]
        pipe(m, q, 0.016, "metal", "#a9aaa7", 4)
        for p in q:
            rod(m, (p[0], p[1], 0.72), p, 0.014, "metal", "#a9aaa7", 4)


def canot(m, lod, L=7.5, w=1.1, coque="#dfddd2", bache="#5c6f78"):
    """Embarcation légère amarrée, coque claire, bâche tendue sur la moitié arrière."""
    n = (13, 7, 4)[lod]
    y, t = np.linspace(-L / 2, L / 2, n), np.linspace(-1, 1, n)
    b = w * np.where(t > 0.1, np.sqrt(np.clip(1 - ((t - 0.1) / 0.92) ** 2, 0.004, 1)), 0.88 + 0.12 * (t + 1) / 1.1)
    z = 0.62 + 0.18 * np.clip(t, 0, 1) ** 2
    for s in (-1, 1):
        nappe(m, [[(s * bb * 0.72, yy, -0.10), (s * bb * 0.96, yy, 0.22), (s * bb, yy, zz)] for bb, yy, zz in zip(b, y, z)], "metal_peint", coque, N=X * s, envers=lod == 0)
    cadre(m, [(-b[0] * 0.72, y[0], -0.10), (b[0] * 0.72, y[0], -0.10), (b[0], y[0], z[0]), (-b[0], y[0], z[0])], "metal_peint", coque, -Y)
    pont = [(bb, yy, zz) for bb, yy, zz in zip(b, y, z)]
    nappe(m, [[(q * bb * 0.99, yy, zz + (0.34 * (1 - q * q) * float(np.interp(yy, [-L / 2, -L / 2 + 0.5, L * 0.12, L * 0.2], [0, 1, 1, 0.05]))) + 0.01) for q in ((-1, -0.6, 0, 0.6, 1) if lod < 2 else (-1, 0, 1))] for bb, yy, zz in pont], "tissu", bache, N=Z)
    if lod < 2:
        for s in (-1, 1):
            pipe(m, [(s * bb, yy, zz) for bb, yy, zz in pont], 0.03, "bois_peint", "#6b4a30", 4)


TEINTES_78 = {"blanche": "#dddbd2", "creme": "#cfc3a4", "beige": "#b3a07c", "jaune": "#c7a43c", "orange": "#b2582a", "rouge": "#8c2621", "bleue": "#3f5f82", "ciel": "#8aa5b2", "verte": "#4a5f41", "marine": "#252d3d", "brune": "#4a3528", "grise": "#8e9191"}
AUTOS_78 = {f"{f}78_{t}": (f, t) for f, T in {"berline": ("blanche", "creme", "beige", "ciel", "marine", "brune", "grise", "verte"), "compacte": ("blanche", "creme", "jaune", "orange", "rouge", "bleue", "ciel"), "break": ("blanche", "beige", "marine"), "livraison": ("blanche", "grise"), "fourgon": ("blanche", "bleue")}.items() for t in T}


# ---------------------------------------------------------------- 1944-1946 : décombres, réemplois, gazogènes

def decombres(m, lod, L=7.6, w=6.4, h=1.45, seed=0, poutres=30, blocs=170):
    """Tas de décombres d'une maison abattue : moellons, briques, tuiles, poutres enchevêtrées (place du Corbeau, août 1944)."""
    rng = np.random.default_rng(seed)
    n = (17, 8, 4)[lod]
    g = np.linspace(-1, 1, n)
    ph = rng.uniform(0, 6.3, 4)
    f = lambda u, v: h * max(0.0, 1 - (u * u + v * v)) ** 0.75 * (0.80 + 0.22 * math.sin(3.1 * u + ph[0]) * math.cos(2.7 * v + ph[1]) + 0.16 * math.sin(5.3 * v + ph[2]))
    P = []
    for v in g:  # carré ramené au disque : bord irrégulier posé au sol
        l = []
        for u in g:
            x, y = u * math.sqrt(1 - v * v / 2), v * math.sqrt(1 - u * u / 2)
            k = 1 + 0.10 * math.sin(4 * math.atan2(y, x) + ph[3])
            l.append((x * k * L / 2, y * k * w / 2, f(x, y) + (rng.uniform(-0.16, 0.16) * min(h, 1) if lod < 2 and x * x + y * y < 0.85 else 0)))
        P.append(l)
    P = np.array(P)
    q = np.concatenate([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[:-1, :-1], P[1:, 1:], P[1:, :-1]], -1).reshape(-1, 3, 3)  # facettes vives
    e = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    q[e[:, 2] < 0] = q[e[:, 2] < 0][:, ::-1]
    m.tris(q, q[..., :2], "gravier", "#8f8271")
    teintes = (("brique", "#a07a69"), ("brique", "#8f6656"), ("gres_taille", "#b09a8a"), ("enduit_ancien", "#c2bba9"), ("enduit_ancien", "#aea58f"))  # tout est couvert de poussière de plâtre
    for _ in range((blocs, blocs // 4, 0)[lod]):
        a, q = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 1.0))
        x, y, s = q * math.cos(a), q * math.sin(a), rng.uniform(0.07, 0.17) * rng.choice((1, 1, 1.7)) * (1, 1.7)[lod] * min(1, L / 6.6) ** 0.5
        k, (mat, t) = Mesh(), teintes[int(rng.integers(5))]
        boite(k, (-s, s), (-s * 0.62, s * 0.62), (-s * 0.4, s * 0.4), mat, t)
        r, t = rng.uniform(-28, 28), rng.uniform(-24, 24)
        bas = s * (0.4 * math.cos(math.radians(r)) + math.sin(math.radians(abs(r))) + 0.62 * math.sin(math.radians(abs(t))))  # demi-hauteur du bloc penché
        pose(m, k, (x * L / 2, y * w / 2, max(f(x, y) + s * 0.30, bas - 0.02)), rng.uniform(0, 180), r, t)
    for i in range((poutres, poutres // 2, 5)[lod]):
        a, q = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 0.6))
        x, y, l, s = q * math.cos(a), q * math.sin(a), rng.uniform(1.2, 3.4), rng.uniform(0.05, 0.10)
        k = Mesh()
        boite(k, (-s, s), (-l / 2, l / 2), (-s, s), "bois_brut", ("#6d5a45", "#57483a", "#8a7860")[i % 3])
        t = rng.uniform(-14, 14)
        pose(m, k, (x * L / 2, y * w / 2, max(f(x, y) + 0.16 + rng.uniform(0, 0.30), s + l / 2 * math.sin(math.radians(abs(t))))), rng.uniform(0, 180), 0, t)


def planche(m, p, q, w, e2, t):
    """Planche de demi-largeur `w` et de demi-épaisseur `e2`, du pied `p` à la tête `q`."""
    u = (q - p) / np.linalg.norm(q - p)
    v = np.cross(u, X)
    v /= np.linalg.norm(v)
    e, s = np.cross(v, u) * w, v * e2
    c = [[p + a * e + b * s, q + a * e + b * s] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    o = (p + q) / 2
    for a in range(4):
        b = (a + 1) % 4
        f = [c[a][0], c[b][0], c[b][1], c[a][1]]
        cadre(m, f, "bois_brut", t, sum(f) / 4 - o)
    cadre(m, [k[1] for k in c], "bois_brut", t, u)


def planches_mur(m, lod, n=4, seed=0, H=3.1, d=0.42):
    """Planches et madriers appuyés contre un mur situé à `d` mètres derrière."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        x, l, w = (i - (n - 1) / 2) * 0.42 + rng.uniform(-0.09, 0.09), H * rng.uniform(0.80, 1.05), rng.uniform(0.07, 0.12)
        p, q = vec((x, rng.uniform(-0.02, 0.10), 0.012)), vec((x + rng.uniform(-0.22, 0.12), -d + 0.05, 0))
        q[2] = math.sqrt(max(l * l - (p[1] - q[1]) ** 2, 1))
        planche(m, p, q, w, 0.017, ("#8c7b63", "#746450", "#9a8a72")[i % 3])


def perches_mur(m, lod, d=0.42):
    """Deux tasseaux droits contre le mur, chacun calé par une perche oblique (entrée de l'hôpital, photo de février 1946)."""
    for x, t in ((0.40, "#6f6152"), (-0.40, "#7a6b5a")):
        planche(m, vec((x, -d + 0.05, 0.03)), vec((x, -d + 0.05, 2.85)), 0.047, 0.03, t)
        planche(m, vec((x - 0.23, -0.04, 0.02)), vec((x - 0.02, -d + 0.12, 1.92)), 0.04, 0.03, "#5f5347")


def pile_bois(m, lod, seed=0):
    """Poutres et planches de récupération empilées sur deux cales."""
    rng = np.random.default_rng(seed)
    for y in (-0.9, 0.9):
        boite(m, (-0.55, 0.55), (y - 0.06, y + 0.06), (0, 0.10), "bois_brut", "#5d4d3d")
    z = 0.10
    for k in range((4, 3, 2)[lod]):
        ep = (0.13, 0.16, 0.24)[lod]
        for i in range(max(4 - k, 2) if lod < 2 else 1):
            x, w = -0.45 + k * 0.10 + i * 0.25, 0.10 if lod < 2 else 0.8 - 0.2 * k
            q = Mesh()
            boite(q, (0, 2 * w if lod < 2 else w), (-1.5, 1.5 + rng.uniform(-0.3, 0.3)), (0, ep - 0.01), "bois_brut", ("#77654f", "#665543", "#8b7a62")[int(rng.integers(3))])
            pose(m, q, (x, 0, z), rng.uniform(-3, 3) if lod == 0 else 0)
        z += ep


def pile_briques(m, lod, seed=0):
    """Briques et tuiles triées dans les décombres, rangées en tas bas."""
    rng = np.random.default_rng(seed)
    if lod == 2:
        boite(m, (-0.8, 0.8), (-0.35, 0.35), (0, 0.62), "brique", "#96543f")
        return
    for k in range((9, 5)[lod]):
        e = (0.068, 0.12)[lod]
        n = (7, 3)[lod]
        for i in range(n):
            if k > n + 1 - abs(i - n // 2) * 2 and rng.random() < 0.8:
                continue
            x = -0.8 + 1.6 * i / n
            t = ("#9a5641", "#8a4b39", "#a9654c")[int(rng.integers(3))]
            boite(m, (x + 0.005, x + 1.6 / n - 0.005), (-0.33 + rng.uniform(-0.02, 0.02), 0.33 + rng.uniform(-0.02, 0.02)), (k * e, (k + 1) * e - 0.006), "brique", t, skip="z")
    for _ in range((10, 2)[lod]):
        k = Mesh()
        boite(k, (-0.11, 0.11), (-0.055, 0.055), (0, 0.065), "brique", "#93503c")
        pose(m, k, (rng.uniform(-1.05, 1.05), rng.uniform(0.38, 0.62), 0.0), rng.uniform(0, 180))


def etais(m, lod, H=4.4, d=0.35):
    """Étaiement d'une façade ébranlée : trois contrefiches de madriers sur semelle, montant plaqué contre le mur à `d` mètres derrière."""
    b = "#7d6b54"
    boite(m, (-1.75, 1.75), (1.50, 1.80), (0, 0.09), "bois_brut", "#695844")  # semelle
    for i, x in enumerate((-1.4, 0, 1.4)):
        boite(m, (x - 0.13, x + 0.13), (-d + 0.01, -d + 0.09), (0.02, H + 0.35), "bois_brut", b)
        for z in (H, H * 0.58) if lod < 2 else (H,):
            p, q = vec((x, 1.64 if z == H else 1.56, 0.09)), vec((x, -d + 0.10, z))
            u = (q - p) / np.linalg.norm(q - p)
            v, r = np.cross(u, X), 0.085
            c = [[p + X * r * s + v * r * t, q + X * r * s + v * r * t] for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for a in range(4):
                f = [c[a][0], c[(a + 1) % 4][0], c[(a + 1) % 4][1], c[a][1]]
                cadre(m, f, "bois_brut", b, sum(f) / 4 - (p + q) / 2)
        if lod == 0:
            boite(m, (x - 0.10, x + 0.10), (-d + 0.09, -d + 0.20), (H - 0.02, H + 0.14), "bois_brut", "#695844")
    if lod < 2:
        boite(m, (-1.75, 1.75), (-d + 0.09, -d + 0.13), (H * 0.36, H * 0.36 + 0.16), "bois_brut", b)
        boite(m, (-1.72, 1.72), (0.80, 0.84), (H * 0.30, H * 0.30 + 0.14), "bois_brut", b)


def gazogene(m, lod, y, x=0.0, h=1.25, r=0.235, y1=1.30, toit=1.62):
    """Générateur de gaz de bois monté à l'arrière d'une voiture : cuve, foyer, épurateur, tuyau passant sur le toit jusqu'au capot."""
    n = (16, 6, 5)[lod]
    tour(m, (x, y, 0.42), [(0, 0), (r * 0.86, 0), (r, 0.05), (r, h), (r * 0.9, h + 0.05), (r * 0.45, h + 0.10), (0, h + 0.10)] if lod == 0 else [(r, 0), (r, h), (0, h + 0.08)], "metal_peint", "#4a4844", n)
    if lod == 2:
        return
    tour(m, (x + 0.40, y + 0.02, 0.46), [(0, 0), (0.12, 0), (0.12, h * 0.72), (0, h * 0.76)], "metal_peint", "#54514c", (12, 5)[lod])
    if lod == 0:
        boite(m, (x - 0.32, x + 0.54), (y - 0.20, y + 0.24), (0.38, 0.42), "metal_peint", NOIR)
    k = (6, 3)[lod]
    pipe(m, [(x, y, 0.42 + h + 0.08), (x, y, 0.42 + h + 0.22), (x + 0.20, y + 0.01, 0.42 + h + 0.24), (x + 0.40, y + 0.02, 0.42 + h * 0.76)], 0.032, "metal_peint", "#5a5751", k)
    pipe(m, [(x + 0.40, y + 0.02, 0.60), (x + 0.62, y + 0.10, 0.66), (x + 0.66, y + 0.9, 1.10), (x + 0.60, y + 1.2, toit), (x + 0.52, y1 - 1.35, toit), (x + 0.50, y1 - 0.75, 1.20), (x + 0.44, y1 - 0.2, 1.00)], 0.030, "metal_peint", "#5a5751", k)
    if lod == 0:
        for z in (0.62, 0.95, 1.28):
            tour(m, (x, y, z), [(r + 0.012, -0.018), (r + 0.012, 0.018)], "metal_peint", "#6a665f", n, net=True)
        tour(m, (x, y - r - 0.005, 0.60), [(0.085, 0.02), (0.07, 0.03), (0, 0.03)], "metal_peint", "#6a665f", 10, -Y)


def auto_gazogene(m, lod, tint="#26282a"):
    coach(m, lod, tint, ailes="#1b1c1e", jante="#6b675f")
    gazogene(m, lod, -2.36, h=1.05)


def camionnette_gazogene(m, lod):
    camionnette(m, lod, "#474a42", jante="#5d594f", bachee=True)
    gazogene(m, lod, -2.52, h=1.30, toit=2.02, y1=1.30)


def chariot_bois(m, lod, seed=3):
    """Chariot à quatre roues chargé de fagots et de bois de chauffage (rue des Orphelins, 1942), dételé."""
    chariot(m, lod, "#4c3a2c", "#6b5a45", vide=True)
    rng = np.random.default_rng(seed)
    for i in range((46, 16, 5)[lod]):
        x, z = rng.uniform(-0.72, 0.72), rng.uniform(0, 1)
        z = 1.02 + z * 0.55 * (1 - (x / 0.95) ** 2)
        y, l = rng.uniform(-0.75, 0.25), rng.uniform(1.0, 1.7)
        a = rng.uniform(-0.13, 0.13)
        rod(m, (x - a * l, y - l, z - rng.uniform(0, 0.12)), (x + a * l, y + l * 0.8, z + rng.uniform(-0.05, 0.10)), rng.uniform(0.035, 0.075) * (1, 1.6, 3.4)[lod], "bois_brut", ("#5b4a3a", "#6c5946", "#4b3d31")[i % 3], (5, 4, 3)[lod])


# ---------------------------------------------------------------- catalogue

# ---------------------------------------------------------------- 2026 : vélos-cargos, terrasses, assises du quai

def velo_cargo(m, lod, tint="#2c3336", sac="#24282b"):
    """Vélo-cargo électrique à long porte-bagages : siège d'enfant et sacoches (quai des Bateliers, 2026)."""
    r, A, V = 0.29, vec((0, -0.80, 0.29)), vec((0, 0.74, 0.33))
    if lod == 2:
        disque(m, A + X * 0.03, r, "metal_peint", PNEU, 6, X)
        disque(m, V + X * 0.03, 0.33, "metal_peint", PNEU, 6, X)
        cadre(m, [(0, -1.0, 0.62), (0, -0.2, 0.62), (0, 0.55, 0.85), (0, 0.55, 0.65), (0, -0.2, 0.34)], "metal_peint", tint, X)
        boite(m, (-0.2, 0.2), (-1.05, -0.35), (0.40, 0.72), "tissu", sac)
        return
    for c, q in ((A, r), (V, 0.33)):
        k = (18, 8)[lod]
        tour(m, c, [(q - 0.055, -0.022), (q - 0.02, -0.028), (q, 0), (q - 0.02, 0.028), (q - 0.055, 0.022)] if lod == 0 else [(q - 0.05, -0.025), (q, 0), (q - 0.05, 0.025)], "metal_peint", PNEU, k, X)
        tour(m, c, [(0.05, -0.05), (0.05, 0.05)], "metal_peint", NOIR, 7, X)
        for i in range((14, 6)[lod]):
            a = 2 * math.pi * i / (14, 6)[lod]
            rod(m, c + X * (0.03 if i % 2 else -0.03), c + (Y * math.cos(a) + Z * math.sin(a)) * (q - 0.05), 0.0025 if lod == 0 else 0.005, "metal", ACIER, 3)
        if lod == 0:
            pipe(m, [c + (Y * math.cos(a) + Z * math.sin(a)) * (q + 0.03) for a in np.radians((20, 55, 90, 125, 160))], 0.018, "metal_peint", NOIR, 4)
    P, S, D = vec((0, -0.02, 0.30)), vec((0, -0.20, 0.78)), vec((0, 0.50, 0.90))
    n = (7, 4)[lod]
    for a, b, q in ((P, S, 0.021), (P, D - Z * 0.16, 0.032), (S - Z * 0.14, D - Z * 0.06, 0.022), (D - Z * 0.2, D + Z * 0.20 - Y * 0.05, 0.02), (S, S + Z * 0.14 - Y * 0.04, 0.014)):
        rod(m, a, b, q, "metal_peint", tint, n)
    for x in (-0.06, 0.06):
        rod(m, D - Z * 0.18 + X * x, V + X * x, 0.016, "metal_peint", tint, 4)
        rod(m, P + X * x, A + X * x, 0.013, "metal_peint", tint, 4)
        pipe(m, [S + X * x - Z * 0.20, (x * 1.6, -0.42, 0.62), (x * 1.6, -1.10, 0.62)], 0.012, "metal_peint", tint, 4)
        rod(m, (x * 1.6, -0.95, 0.62), A + X * x, 0.010, "metal_peint", tint, 4)
    g = D + Z * 0.22 - Y * 0.05
    pipe(m, [g + X * x + Y * y for x, y in ((-0.33, -0.14), (-0.24, -0.02), (0, 0.03), (0.24, -0.02), (0.33, -0.14))], 0.013, "metal_peint", NOIR, n)
    boite(m, (-0.075, 0.075), (-0.36, -0.10), (0.92, 0.97), "tissu", "#1d1c1b")
    boite(m, (-0.045, 0.045), (0.08, 0.40), (0.42, 0.52), "metal_peint", NOIR)  # batterie
    for x in (-1, 1):  # sacoches
        boite(m, (x * 0.11, x * 0.25), (-1.05, -0.48), (0.30, 0.62), "tissu", sac)
    boite(m, (-0.17, 0.17), (-0.78, -0.50), (0.64, 0.70), "metal_peint", "#1f2123")  # siège d'enfant
    cadre(m, [(x, y, z) for x, y, z in ((-0.17, -0.80, 0.66), (0.17, -0.80, 0.66), (0.13, -0.90, 1.22), (-0.13, -0.90, 1.22))], "metal_peint", "#2a2d30", Y)
    cadre(m, [(x, y, z) for x, y, z in ((-0.17, -0.82, 0.66), (0.17, -0.82, 0.66), (0.13, -0.92, 1.22), (-0.13, -0.92, 1.22))], "metal_peint", "#1f2123", -Y)
    if lod == 0:
        for x in (-1, 1):
            cadre(m, [(x * 0.17, -0.80, 0.68), (x * 0.17, -0.56, 0.68), (x * 0.17, -0.60, 0.84), (x * 0.15, -0.86, 0.98)], "metal_peint", "#2a2d30", X * x)
            cadre(m, [(x * 0.165, -0.80, 0.68), (x * 0.165, -0.56, 0.68), (x * 0.165, -0.60, 0.84), (x * 0.145, -0.86, 0.98)], "metal_peint", "#2a2d30", -X * x)
            rod(m, (x * 0.06, -0.06, 0.30), (x * 0.18, -0.16, 0.0), 0.012, "metal_peint", NOIR, 4)
            e = P + X * 0.09 * x + (Y * 0.55 + Z * 0.80) * 0.16 * x
            rod(m, P + X * 0.07 * x, e, 0.009, "metal", ACIER, 4)
            boite(m, (e[0], e[0] + x * 0.09), (e[1] - 0.04, e[1] + 0.04), (e[2] - 0.01, e[2] + 0.01), "metal_peint", NOIR)
            boite(m, (g[0] + x * 0.24, g[0] + x * 0.35), (g[1] - 0.16, g[1] - 0.10), (g[2] - 0.016, g[2] + 0.016), "tissu", NOIR)
        tour(m, P, [(0.09, 0.05), (0, 0.055)], "metal_peint", NOIR, 12, X)
        tour(m, D + Y * 0.06 + Z * 0.02, [(0.035, 0), (0, 0.03)], "verre", "#e2e2da", 8, Y)


def galet(m, lod, L=2.0, l=1.1, h=0.46, tint="#a9a69c", seed=0):
    """Assise en béton poli en forme de galet, posée sur une base plus étroite (quai des Bateliers)."""
    n, k = ((28, 9), (14, 5), (8, 3))[lod]
    rng = np.random.default_rng(seed)
    f, e = rng.uniform(0, 2 * math.pi), rng.uniform(0.04, 0.08)
    prof = [(0.62, 0.0), (0.80, 0.24), (0.95, 0.55), (1.0, 0.76), (0.97, 0.90), (0.88, 0.97), (0.70, 1.0), (0.35, 0.985), (0.01, 0.97)] if lod == 0 else [(0.64, 0), (1.0, 0.72), (0.90, 0.96), (0.5, 1.0), (0.01, 0.98)] if lod == 1 else [(0.68, 0), (1.0, 0.8), (0.01, 1.0)]
    P = []
    for q, z in prof:
        c = []
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            b = 1 + e * math.cos(2 * a + f) + e * 0.7 * math.cos(3 * a - f)
            c.append((q * b * l / 2 * math.cos(a), q * b * L / 2 * math.sin(a), h * z))
        P.append(c + c[:1])
    nappe(m, P, "beton", tint, coeur=(0, 0, h * 0.45))


def transats(m, lod, n=2, toiles=("#9a4b57", "#8d4470"), seed=0):
    """Deux chaises longues de toile et leur guéridon bas."""
    rng = np.random.default_rng(seed)
    bois = "#b98d5c"
    for i in range(n):
        o, a = vec(((i - (n - 1) / 2) * 1.02, 0, 0)), rng.normal(0, 0.10)
        T = lambda x, y, z: o + vec((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z))
        t = toiles[i % len(toiles)]
        if lod < 2:
            c = (5, 3)[lod]
            for x in (-0.29, 0.29):
                rod(m, T(x, 0.62, 0.03), T(x, -0.52, 0.86), 0.017, "bois_brut", bois, c)
                rod(m, T(x * 0.9, 0.50, 0.40), T(x * 0.9, -0.62, 0.03), 0.017, "bois_brut", bois, c)
                if lod == 0:
                    rod(m, T(x * 0.95, -0.36, 0.72), T(x * 0.95, -0.72, 0.05), 0.013, "bois_brut", bois, 4)
            for y, z in ((0.62, 0.03), (-0.52, 0.86), (0.50, 0.40), (-0.62, 0.03)):
                rod(m, T(-0.30, y, z), T(0.30, y, z), 0.015, "bois_brut", bois, c)
        else:
            for x in (-0.29, 0.29):
                rod(m, T(x, 0.62, 0.02), T(x, -0.52, 0.86), 0.02, "bois_brut", bois, 3)
        L = [(0.50, 0.40), (0.26, 0.27), (0.0, 0.29), (-0.27, 0.52), (-0.52, 0.86)] if lod == 0 else [(0.50, 0.40), (0.05, 0.27), (-0.52, 0.86)]
        P = [[T(x, y, z) for x in (-0.25, 0.25)] for y, z in L]
        nappe(m, P, "tissu", t, N=(Z + Y * 0.6) / 1.16619038, envers=True)
    if lod < 2:
        tour(m, (0, 0.55, 0), [(0.17, 0), (0.17, 0.02), (0.02, 0.03), (0.02, 0.42), (0.21, 0.43), (0.21, 0.45), (0, 0.45)], "metal_peint", "#7d2b2a", (14, 7)[lod])


def tabouret_haut(m, lod, c, tint="#26282a"):
    """Tabouret de tôle à quatre pieds écartés."""
    c = vec(c)
    if lod == 2:
        return boite(m, (c[0] - 0.14, c[0] + 0.14), (c[1] - 0.14, c[1] + 0.14), (0.66, 0.74), "metal_peint", tint)
    boite(m, (c[0] - 0.15, c[0] + 0.15), (c[1] - 0.15, c[1] + 0.15), (0.71, 0.75), "metal_peint", tint)
    for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        rod(m, c + (x * 0.13, y * 0.13, 0.72), c + (x * 0.20, y * 0.20, 0), 0.016, "metal_peint", tint, (4, 3)[lod])
    if lod == 0:
        q = [c + (x * 0.17, y * 0.17, 0.30) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        for a, b in zip(q, q[1:]):
            rod(m, a, b, 0.009, "metal_peint", tint, 4)


def table_haute(m, lod, L=1.5, n=2):
    """Table haute de planches sur deux joues de bois, tabourets de tôle."""
    bois = "#9c8a72"
    for i in range(4 if lod == 0 else 1):
        k = 4 if lod == 0 else 1
        boite(m, (-L / 2, L / 2), (-0.26 + 0.52 * i / k + 0.004, -0.26 + 0.52 * (i + 1) / k - 0.004), (1.03, 1.08), "bois_brut", bois)
    for s in (-1, 1):
        boite(m, (s * (L / 2 - 0.02), s * (L / 2 - 0.09)), (-0.20, 0.20), (0, 1.03), "bois_brut", bois, skip="Z")
    if lod < 2:
        boite(m, (-L / 2 + 0.09, L / 2 - 0.09), (-0.02, 0.02), (0.86, 1.02), "bois_brut", bois)
    for i in range(n):
        x = (i - (n - 1) / 2) * (L - 0.5) / max(n - 1, 1)
        tabouret_haut(m, lod, (x, 0.40, 0))
        tabouret_haut(m, lod, (x + 0.05, -0.42, 0))


def tonneau(m, lod, c=(0, 0, 0), h=0.88, r=0.29, bois="#6b4a32"):
    c = vec(c)
    tour(m, c, [(r * 0.84, 0), (r * 0.95, h * 0.25), (r, h * 0.5), (r * 0.95, h * 0.75), (r * 0.84, h), (0, h - 0.02)] if lod < 2 else [(r * 0.9, 0), (r * 0.9, h), (0, h)], "bois_brut", bois, (18, 9, 6)[lod])
    if lod == 0:
        for z in (0.08, 0.26, 0.74, 0.92):
            q = r * float(np.interp(z, [0, 0.25, 0.5, 0.75, 1], [0.84, 0.95, 1, 0.95, 0.84])) + 0.004
            tour(m, c + Z * (h * z - 0.02), [(q, 0), (q, 0.04)], "fer_forge", "#4a4845", 18)


def table_tonneau(m, lod):
    """Tonneau dressé servant de table, plateau rond, trois tabourets."""
    tonneau(m, lod)
    tour(m, (0, 0, 0.90), [(0.44, 0), (0.44, 0.04), (0, 0.04)], "bois_brut", "#8a5a3a", (20, 10, 7)[lod])
    disque(m, (0, 0, 0.90), 0.44, "bois_brut", "#5f3f2a", (14, 8, 5)[lod], -Z)
    for a in (0.5, 2.5, 4.4):
        tabouret_haut(m, lod, (0.70 * math.cos(a), 0.70 * math.sin(a), 0))


def tonneaux_empiles(m, lod):
    """Trois tonneaux empilés au coin de la terrasse."""
    for i, d in enumerate(((0, 0), (0.03, -0.02), (-0.02, 0.03))):
        tonneau(m, lod, (*d, 0.62 * i), 0.62, 0.27 - 0.01 * i)


def parasol_ferme(m, lod, tint="#4a3532", h=3.3):
    """Grand parasol replié, toile serrée autour du mât, socle carré."""
    boite(m, (-0.40, 0.40), (-0.40, 0.40), (0, 0.10), "beton", "#7d7b76", skip="z")
    tour(m, (0, 0, 0.10), [(0.035, 0), (0.035, 1.05)], "metal_peint", "#3a3a3a", (8, 5, 3)[lod])
    n = (20, 9, 5)[lod]
    prof = [(0.05, 1.06), (0.17, 1.16), (0.20, 1.45), (0.17, 1.62), (0.145, 1.72), (0.15, 2.3), (0.10, 2.9), (0.04, h - 0.08), (0.008, h)] if lod < 2 else [(0.19, 1.1), (0.14, 2.2), (0.01, h)]
    P = [[((q * (1 + (0.16 if lod == 0 else 0) * math.cos(5 * a) * (z < 3))) * math.cos(a), (q * (1 + (0.16 if lod == 0 else 0) * math.cos(5 * a) * (z < 3))) * math.sin(a), z) for a in [*np.linspace(0, 2 * math.pi, n, endpoint=False), 0]] for q, z in prof]
    nappe(m, P, "tissu", tint, coeur=(0, 0, 1.8))


def bac_plante(m, lod, w=1.2, d=0.55, seed=0, feuille="#5d7442", haut=0.62):
    """Bac de planches et arbuste, en bordure de terrasse."""
    from .furniture import leaves_ball
    h, bois = 0.46, "#9c8a72"
    boite(m, (-w / 2, w / 2), (-d / 2, d / 2), (0.02, h), "bois_brut", bois, skip="zZ")
    if lod == 0:
        for z in (0.17, 0.32):
            for s in (-1, 1):
                boite(m, (-w / 2, w / 2), (s * d / 2, s * (d / 2 + 0.004)), (z, z + 0.008), "bois_brut", "#4a3d30")
    cadre(m, [(x * w / 2, y * d / 2, h - 0.05) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], "terre", "#4c3d2f", Z)
    leaves_ball(m, (0, 0, h + haut * 0.36), (w * 0.46, d * 0.70, haut), (460, 80, 12)[lod], (0.13, 0.30, 0.66)[lod], seed, feuille)


def chevalet(m, lod):
    """Ardoise de trottoir à deux pans, laissée vierge."""
    for s in (-1, 1):
        q = [(-0.30, s * 0.27, 0.02), (0.30, s * 0.27, 0.02), (0.30, s * 0.03, 1.12), (-0.30, s * 0.03, 1.12)]
        cadre(m, q, "bois_peint", "#2a2624", (0, s, 0.2))
        if lod < 2:
            cadre(m, [(x * 0.86, y + s * 0.006 - s * 0.24 * t, z) for x, y, z, t in ((-0.30, s * 0.27, 0.14, 0.10), (0.30, s * 0.27, 0.14, 0.10), (0.30, s * 0.27, 1.05, 0.93), (-0.30, s * 0.27, 1.05, 0.93))], "metal_peint", "#2b2f30", (0, s, 0.2))
            cadre(m, [(x, y - s * 0.012, z) for x, y, z in q], "bois_peint", "#2a2624", (0, -s, -0.2))


def bac_roulant(m, lod, tint="#474b4d", couvercle="#d0ac2b"):
    """Bac à déchets à deux roues, sans inscription."""
    b = [(-0.22, -0.24, 0.10), (0.22, -0.24, 0.10), (0.22, 0.22, 0.10), (-0.22, 0.22, 0.10)]
    t = [(-0.28, -0.33, 0.98), (0.28, -0.33, 0.98), (0.28, 0.33, 0.98), (-0.28, 0.33, 0.98)]
    for i, d in enumerate((-Y, X, Y, -X)):
        j = (i + 1) % 4
        cadre(m, [b[i], b[j], t[j], t[i]], "metal_peint", tint, d)
    boite(m, (-0.30, 0.30), (-0.37, 0.35), (0.98, 1.04), "metal_peint", couvercle)
    if lod == 2:
        return boite(m, (-0.2, 0.2), (-0.2, 0.2), (0, 0.10), "metal_peint", PNEU, skip="zZ")
    rod(m, (-0.27, -0.40, 0.97), (0.27, -0.40, 0.97), 0.017, "metal_peint", tint, (6, 3)[lod])
    boite(m, (-0.27, 0.27), (0.14, 0.22), (0, 0.11), "metal_peint", tint)
    for s in (-1, 1):
        tour(m, (s * 0.24, -0.24, 0.10), [(0.10, -0.025), (0.10, 0.025), (0, 0.03)], "metal_peint", PNEU, (12, 6)[lod], X * s)


TEINTES_26 = {"blanche": "#dcddda", "argent": "#a7abad", "grise": "#5f6466", "anthracite": "#33373a", "noire": "#1d1f22", "marine": "#22304c", "bleue": "#2f73a3", "orange": "#c24a20", "rouge": "#a3202a", "bordeaux": "#6a1f2c", "verdatre": "#b9c6c0", "taupe": "#857c74"}
AUTOS_26 = {f"{f}26_{t}": (f, t) for f, T in {"mini": ("bleue", "blanche", "anthracite", "noire"), "citadine": ("orange", "blanche", "bordeaux", "rouge", "noire", "verdatre", "argent"), "berline": ("marine", "anthracite"), "suv": ("noire", "anthracite", "taupe"), "ludo": ("argent", "anthracite", "grise"), "fourgon": ("blanche",), "utilitaire": ("blanche",)}.items() for t in T}


CATALOGUE = {
    "berline_noire": lambda m, d: berline(m, d), "berline_bordeaux": lambda m, d: berline(m, d, "#4d1c21", jante="#4d1c21"), "berline_verte": lambda m, d: berline(m, d, "#24392f", jante="#b9ad92", filet="#24392f"),
    "berline_grise": lambda m, d: berline(m, d, "#6d7071", jante="#55585a", rayons="bois", filet="#2a2c2e"), "berline_creme": lambda m, d: berline(m, d, "#b7a988", jante="#6e2a28", toit=("tissu", "#3a332a"), filet="#4a2a24"),
    "coach_bordeaux": lambda m, d: coach(m, d), "coach_noir": lambda m, d: coach(m, d, "#1c1d20", jante="#6b2b28"), "coach_gris": lambda m, d: coach(m, d, "#5d6668", ailes="#3d4446", jante="#a9a294"),
    "torpedo_vert": lambda m, d: torpedo(m, d, "#2c3f33"), "torpedo_noir": lambda m, d: torpedo(m, d, "#202225", jante="#8b6b3d"), "torpedo_ouvert": lambda m, d: torpedo(m, d, "#4f2024", capote=False),
    "camionnette": lambda m, d: camionnette(m, d), "camionnette_grise": lambda m, d: camionnette(m, d, "#5a5f5d", jante="#3f4341"), "camionnette_bachee": lambda m, d: camionnette(m, d, "#4a2f26", bachee=True),
    "camion_bache": lambda m, d: camion_bache(m, d), "chariot": lambda m, d: chariot(m, d), "chariot_bache": lambda m, d: chariot(m, d, "#4f5b49", bachee=True), "fourgon_livraison": lambda m, d: fourgon_livraison(m, d),
    "etal_ecru": lambda m, d: etal(m, d), "etal_vert": lambda m, d: etal(m, d, "#55634c", seed=2, L=2.2), "etal_raye": lambda m, d: etal(m, d, "#cfc6ae", "#7d3a30", seed=4),
    "charrette_primeurs": lambda m, d: charrette_primeurs(m, d), "charrette_choux": lambda m, d: charrette_primeurs(m, d, 5, "#7a4a30"),
    "poubelles": lambda m, d: poubelles(m, d), "poubelle": lambda m, d: poubelles(m, d, 1, 3), "bidons": lambda m, d: bidons(m, d), "caisses": lambda m, d: caisses_trottoir(m, d), "caisses2": lambda m, d: caisses_trottoir(m, d, 3),
    "pigeons": lambda m, d: pigeons(m, d), "pigeons2": lambda m, d: pigeons(m, d, 7, 2, 1.7), "pigeons3": lambda m, d: pigeons(m, d, 5, 5, 1.2),
    "affiches": lambda m, d: affiches(m, d), "affiches2": lambda m, d: affiches(m, d, seed=4),
    **{f"affiches_de{k}": (lambda m, d, k=k: affiches(m, d, seed=10 + k, annonces=ANNONCES_DE, styles=("serif", "sans"), rangs=((4, 4), (4, 4), (1, 3))[k])) for k in range(3)},
    "velo_homme": lambda m, d: velo_ancien(m, d), "velo_dame": lambda m, d: velo_ancien(m, d, "#26352e", dame=True), "velo_mur": lambda m, d: velo_appuye(m, d), "velo_mur_dame": lambda m, d: velo_appuye(m, d, tint="#2d2324", dame=True),
    "motrice": lambda m, d: motrice(m, d), "kiosque_presse": lambda m, d: kiosque_presse(m, d),
    "barque": lambda m, d: barque(m, d), "barque_verte": lambda m, d: barque(m, d, "#3f4f40", 6.0, 0.62, avirons=False),
    **{f"lavoir{round(L)}": (lambda m, d, L=L, k=k: bateau_lavoir(m, d, L, k == 0, k == 4, k)) for k, L in enumerate((16.7, 24.3, 21.2, 18.3, 21.8))}, "ponton_lavoir": lambda m, d: ponton_lavoir(m, d),
    "fiacre": lambda m, d: fiacre(m, d), "fiacre_vert": lambda m, d: fiacre(m, d, "#1f2c25", "#4a3a22", "#b09a5c"),
    "charrette_bras": lambda m, d: charrette_bras(m, d), "charrette_petite": lambda m, d: charrette_bras(m, d, 1.6, 0.40, 0.42, "#5e4a35", "#85755b"), "charrette_sacs": lambda m, d: charrette_bras(m, d, 1.7, 0.42, 0.42, "#5b5f4c", "#85755b", charge="sacs"),
    "charrette_planches": lambda m, d: charrette_bras(m, d, 2.0, 0.48, 0.55, "#6d5a42", "#8d7c60", "planches"), "charrette_tonneaux": lambda m, d: charrette_bras(m, d, 2.6, 0.50, 0.62, "#8b7a60", bord=None, charge="tonneaux"),
    "auto_1910": lambda m, d: auto_1910(m, d), "auto_1910_verte": lambda m, d: auto_1910(m, d, "#23382c", "#a08a4e", "#8a6b3c"), "remorque": lambda m, d: motrice(m, d, perche=False),
    **{n: (lambda m, d, f=f, t=t: auto_78(m, d, f, TEINTES_78[t])) for n, (f, t) in AUTOS_78.items()}, "autocar78": lambda m, d: autocar_78(m, d),
    **{n: (lambda m, d, f=f, t=t: auto_26(m, d, f, TEINTES_26[t])) for n, (f, t) in AUTOS_26.items()},
    "velo_cargo": lambda m, d: velo_cargo(m, d), "galet_gris": lambda m, d: galet(m, d, 1.1, 0.85, seed=1), "galet_rouge": lambda m, d: galet(m, d, 1.6, 0.95, tint="#94605a", seed=2), "galet_grand": lambda m, d: galet(m, d, 2.7, 1.3, tint="#a9a89e", seed=3),
    "transats": lambda m, d: transats(m, d), "transats_1": lambda m, d: transats(m, d, seed=4, toiles=("#8d4470", "#a5555c")), "table_haute": lambda m, d: table_haute(m, d), "table_tonneau": lambda m, d: table_tonneau(m, d), "tonneaux_empiles": lambda m, d: tonneaux_empiles(m, d),
    "parasol_ferme": lambda m, d: parasol_ferme(m, d), "bac_plante": lambda m, d: bac_plante(m, d), "bac_plante_1": lambda m, d: bac_plante(m, d, 1.0, 0.6, 5, "#4f6a3c", 0.75), "chevalet": lambda m, d: chevalet(m, d), "bac_roulant": lambda m, d: bac_roulant(m, d),
    "cyclomoteur": lambda m, d: cyclomoteur(m, d), "cyclomoteur_orange": lambda m, d: cyclomoteur(m, d, "#a5502a"), "benne": lambda m, d: benne(m, d), "benne_bleue": lambda m, d: benne(m, d, "#3f5a6b", seed=3),
    "bateau_promenade": lambda m, d: bateau_promenade(m, d), "canot": lambda m, d: canot(m, d), "canot_long": lambda m, d: canot(m, d, 10.4, 1.15, bache="#8c8a7e"),
    **{f"decombres{k}": (lambda m, d, k=k: decombres(m, d, *((8.2, 6.6, 1.5), (7.2, 7.0, 1.25), (6.6, 5.8, 1.0))[k], seed=k)) for k in range(3)}, **{f"gravats{k}": (lambda m, d, k=k: decombres(m, d, *((2.6, 1.5, 0.5), (1.9, 1.3, 0.38))[k], seed=7 + k, poutres=(3, 1)[k], blocs=(90, 60)[k])) for k in range(2)},
    "planches_mur": lambda m, d: planches_mur(m, d), "perches_mur": lambda m, d: perches_mur(m, d), "planches_mur2": lambda m, d: planches_mur(m, d, 3, 5, 2.7), "pile_bois": lambda m, d: pile_bois(m, d), "pile_briques": lambda m, d: pile_briques(m, d), "etais": lambda m, d: etais(m, d),
    "auto_gazogene": lambda m, d: auto_gazogene(m, d), "camionnette_gazogene": lambda m, d: camionnette_gazogene(m, d), "chariot_bois": lambda m, d: chariot_bois(m, d),
    **{f"table_cafe{k}": (lambda m, d, k=k: table_cafe(m, d, k, (3, 2, 4)[k], ("#5a3522", "#3b2a20", "#5a3522")[k])) for k in range(3)},
    **{k: (lambda m, lod, d=d: portee(m, lod, d)) for k, d in FILS.items()},
}
BATEAUX, SUSPENDUS = {"bateau_promenade", "canot", "canot_long", "barque", "barque_verte", "lavoir17", "lavoir24", "lavoir21", "lavoir18", "lavoir22"}, {*FILS, "affiches", "affiches2", "affiches_de0", "affiches_de1", "affiches_de2"}  # objets qui flottent, objets accrochés en l'air (contrôles de tests/test_decor.py)
PILOTIS = {"ponton_lavoir"}  # sur pieux : un pied dans l'eau, l'autre dans le talus
BUDGETS = {**dict.fromkeys((*AUTOS_78, *AUTOS_26, "autocar78", "auto_gazogene", "camionnette_gazogene", "motrice", "remorque", "fiacre", "fiacre_vert", "auto_1910", "auto_1910_verte"), (6000, 1200, 150)), "charrette_tonneaux": (4200, 1150, 240), "charrette_sacs": (4200, 1150, 240), **{k: (1100, 300, 60) for k in FILS}}  # triangles aux niveaux 0, 1 et 2, pour les modèles hors gabarit
