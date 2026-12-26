"""Lot F2 : façade du 3 rue du Jeu-de-Paume (2B813072), en géométrie réelle, texturée par les panoramas de 2024 à 2026.

    PYTHONPATH=pipeline python pipeline/rue/f2.py [--vite]     -> build/rue/f2.glb   (--vite : reprend les textures déjà cuites)
    PYTHONPATH=pipeline python pipeline/rue/f2.py --epoque 1932 -> build/rue-1932/f2.glb   (textures déjà cuites, retouchées en mémoire)

Repère de la façade : u le long du mur (0 au raccord avec F1), r en avant du nu de la brique, z hauteur locale.
Le nu vient du LiDAR 2025 (4 à 23 cm derrière l'emprise). Chaque face vue de front prend sa couleur à (u, z) dans l'orthophoto,
corrigée de la vraie profondeur ; tableaux, sous-faces et moulures ont leur propre morceau d'atlas, échantillonné en 3D.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import mapbox_earcut as earcut
import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calage import pano, rectify, sample  # noqa: E402
from config import ROOT, WORK  # noqa: E402
from projection import linear, poses, register, srgb  # noqa: E402

cv2.setNumThreads(2)
E32 = "1932" in sys.argv  # --epoque 1932
TMP, OUT, TEX = WORK / "f2", ROOT / "build" / ("rue-1932" if E32 else "rue") / "f2.glb", ROOT / "assets" / "textures"
A0, B0 = np.array([59.296, 139.515]), np.array([62.693, 129.441])
T = (B0 - A0) / np.linalg.norm(B0 - A0)
N = np.array([T[1], -T[0]])
A = A0 - N * 0.031  # nu relevé : -0,031 m à gauche, -0,2295 m à droite
B = B0 - N * 0.2295
T = (B - A) / np.linalg.norm(B - A)
N = np.array([T[1], -T[0]])
U1 = 10.93  # raccord avec F3
FU, FZ, FPX = (-0.02, 10.96), (2.7, 18.42), 180  # orthophoto du mur
DU, DZ, DPX = (7.12, 10.40), (2.8, 6.98), 300  # orthophoto de la porte
CPX, CW = 130, 2048  # atlas des reliefs


def loc(P):
    """(u, r, z) -> repère local de la rue."""
    P = np.asarray(P, "f8")
    return np.concatenate([A + P[..., :1] * T + P[..., 1:2] * N, P[..., 2:3]], -1)


# ---------------------------------------------------------------- géométrie
class Model:
    """Morceaux de maillage : sommets (u, r, z), normales, uv, triangles, par matière. Les uv d'atlas sont posées à la fin."""

    def __init__(self):
        self.parts, self.charts, self.origine, self.jumeaux = [], [], [], []

    def add(self, mat, P, F, uv, grp, chart=None, nrm=None):
        P, F, uv = np.asarray(P, "f8").reshape(-1, 3), np.asarray(F, "i4").reshape(-1, 3), np.asarray(uv, "f8").reshape(-1, 2)
        if len(F):
            self.parts.append(dict(mat=mat, P=P, F=F, uv=uv, grp=grp, chart=chart, nrm=nrm))

    src = "photo"  # origine de la couleur des morceaux : photo, ou pierre (échantillon propre) quand la face est trop étroite

    def chart(self, w, h, px=None):
        self.charts.append([w, h, px or CPX])
        self.origine.append(self.src)
        return len(self.charts) - 1


M = Model()


def moderne(n):
    """1932 : retire les morceaux posés depuis le rang n ; leurs cases d'atlas restent, pour garder la même planche."""
    if E32:
        del M.parts[n:]


FRONT, DOOR, CHART = "f2_facade", "f2_porte", "f2_reliefs"


def front_uv(P, mat):
    return P[..., [0, 2]]


def grid(P, mat=CHART, grp="mur", out=None, smooth=False, px=None, scale=1.0, keep=0.0):
    """Nappe m x n de points. mat CHART : morceau d'atlas déroulé ; façade ou porte : vue de front ; autre : uv en mètres."""
    P = np.asarray(P, "f8")
    m, n = P.shape[:2]
    d = np.linalg.norm(np.diff(P, axis=0), axis=-1).max(1) if m > 1 else np.zeros(0)
    e = np.linalg.norm(np.diff(P, axis=1), axis=-1).max(0)
    s, t = np.r_[0, np.cumsum(e)], np.r_[0, np.cumsum(d)]
    c = np.einsum("ijk->k", np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1]) + np.cross(P[:-1, 1:] - P[1:, 1:], P[1:, :-1] - P[1:, 1:]))
    if out is not None and c @ np.asarray(out, "f8") < 0:  # (u, r, z) est un repère indirect
        P, t = P[::-1], t[-1] - t[::-1]
    S, V = np.meshgrid(s, t)
    ch = None
    if mat == CHART:
        ch = M.chart(max(s[-1], 1e-3), max(t[-1], 1e-3), px)
        uv = np.dstack([S / max(s[-1], 1e-6), V / max(t[-1], 1e-6)])
        M.charts[ch].append((P, s / max(s[-1], 1e-6), t / max(t[-1], 1e-6)))
    elif mat in (FRONT, DOOR):
        uv = P[..., [0, 2]]
    else:
        uv = np.dstack([S, V]) / scale
    I = np.arange(m * n).reshape(m, n)
    a, b, c_, d_ = I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]
    if smooth:
        F = np.concatenate([np.stack([a, b, c_], -1).reshape(-1, 3), np.stack([a, c_, d_], -1).reshape(-1, 3)])
        M.add(mat, P, F, uv, grp, ch, "smooth")
    else:
        Q = np.stack([a, b, c_, d_], -1).reshape(-1, 4)
        F = np.arange(len(Q) * 4).reshape(-1, 4)
        M.add(mat, P.reshape(-1, 3)[Q].reshape(-1, 3), np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]], uv.reshape(-1, 2)[Q].reshape(-1, 2), grp, ch)


def det2(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def pierre(f):
    """Les morceaux créés par f prennent l'échantillon de pierre propre."""
    def g(*a, **k):
        o, M.src = M.src, "pierre"
        f(*a, **k)
        M.src = o
    return g


def polys(p):
    return [q for q in (p.geoms if isinstance(p, MultiPolygon) else [p]) if q.area > 1e-7]


def face(poly, r, mat=FRONT, grp="mur", scale=1.0, back=False):
    """Polygone (u, z) à trous, à la profondeur r, tourné vers la rue."""
    for p in polys(poly):
        rings = [np.array(x.coords)[:-1] for x in (p.exterior, *p.interiors)]
        V = np.vstack(rings)
        F = earcut.triangulate_float64(V, np.cumsum([len(x) for x in rings]).astype("u4")).reshape(-1, 3).astype("i4")
        a = V[F]
        k = det2(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) < 0
        F[k] = F[k][:, ::-1]  # sens direct dans (u, z) : normale vers la rue
        if back:
            F = F[:, ::-1]
        P = np.c_[V[:, 0], np.full(len(V), r), V[:, 1]]
        ch, uv = None, V / scale
        if mat == CHART:
            lo, hi = V.min(0), V.max(0)
            ch = M.chart(*(hi - lo))
            uv = (V - lo) / (hi - lo)
            q = np.array([[[lo[0], r, lo[1]], [hi[0], r, lo[1]]], [[lo[0], r, hi[1]], [hi[0], r, hi[1]]]])
            M.charts[ch].append((q, np.array([0, 1.0]), np.array([0, 1.0])))
        elif mat in (FRONT, DOOR):
            uv = V
        M.add(mat, P, F, uv, grp, ch)


@pierre
def slab(poly, r0, r1, mat=FRONT, grp="mur", side=None, scale=1.0, skip=None):
    """Polygone extrudé de r0 à r1 : face avant et chants. Chants de plus de 3 cm : morceau d'atlas propre."""
    face(poly, r1, mat, grp, scale)
    side = side or (CHART if mat == FRONT and abs(r1 - r0) >= 0.03 else mat)
    for p in polys(poly):
        for k, x in enumerate((p.exterior, *p.interiors)):
            V = np.array(x.coords)
            ccw = np.sum(V[:-1, 0] * V[1:, 1] - V[1:, 0] * V[:-1, 1]) > 0
            sg = (1 if ccw else -1) * (1 if k == 0 else -1)
            for a, b in zip(V[:-1], V[1:]):
                if np.hypot(*(b - a)) < 1e-4 or (skip and skip((a + b) / 2)):
                    continue
                o = sg * np.array([b[1] - a[1], 0, -(b[0] - a[0])])
                e = 0.006 if side in (FRONT, DOOR) else 0  # chant fin : couleur prise juste dans la face
                Q = np.array([[[a[0], r0, a[1]], [b[0], r0, b[1]]], [[a[0], r1, a[1]], [b[0], r1, b[1]]]])
                grid(Q, side, grp, o, scale=scale)
                if e:
                    M.parts[-1]["uv"] -= e * np.array([o[0], o[2]]) / max(np.hypot(o[0], o[2]), 1e-9)


def bx(u0, u1, z0, z1, r0, r1, mat=CHART, grp="mur", scale=1.0, **k):
    slab(box(u0, z0, u1, z1), r0, r1, mat, grp, scale=scale, **k)


def sweep(path, prof, mat=CHART, grp="mur", closed=False, smooth=False, scale=1.0, px=None, caps=False):
    """Profil [(écart, r)] promené le long d'un tracé (u, z), onglets aux angles. L'écart va à gauche du sens de marche."""
    V = np.asarray(path, "f8")
    n = len(V)
    d = np.diff(np.vstack([V, V[:1]]) if closed else V, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nn = np.c_[-d[:, 1], d[:, 0]]
    off = []
    for i in range(n):
        p = nn[i - 1] if (closed or i > 0) else nn[0]
        q = nn[i] if (closed or i < n - 1) else nn[-1]
        s = p + q
        off.append(s / max(s @ s / 2, 0.3))
    off = np.array(off)
    if closed:
        V, off = np.vstack([V, V[:1]]), np.vstack([off, off[:1]])
    prof = np.asarray(prof, "f8")
    P = np.stack([np.concatenate([V + off * w, np.full((len(V), 1), r)], 1)[:, [0, 2, 1]] for w, r in prof])
    # Sens : la nappe regarde vers la rue ou vers l'extérieur du profil.
    dw, dr = np.diff(prof[:, 0]), np.diff(prof[:, 1])
    grid(P if dw.sum() >= 0 else P[::-1], mat, grp, None, smooth, px, scale)
    p = M.parts[-1]
    a = p["P"][p["F"]]
    k = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * [-1, -1, -1]
    if k[:, 1].sum() < 0:
        p["F"] = p["F"][:, ::-1]
    if caps:
        for i, s in ((0, -1), (-1, 1)):
            c = P[:, i]
            q = np.vstack([c, [[c[-1][0], prof[:, 1].min(), c[-1][2]], [c[0][0], prof[:, 1].min(), c[0][2]]]])
            fan(q, mat, grp, s * np.array([d[i][0], 0, d[i][1]]))


def fan(P, mat, grp, out):
    """Petit polygone plan, en éventail, uv d'un point (couleur unie) ou de front."""
    P = np.asarray(P, "f8")
    F = np.array([[0, i, i + 1] for i in range(1, len(P) - 1)])
    a = P[F]
    k = -np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]).sum(0) @ out
    if k < 0:
        F = F[:, ::-1]
    if mat == CHART:
        o = np.abs(np.asarray(out))
        ax = [0, 2] if o[1] > 0.5 else ([1, 2] if o[0] > o[2] else [0, 1])
        lo, hi = P.min(0), P.max(0)
        i, j = ax
        w, h = max(hi[i] - lo[i], 1e-3), max(hi[j] - lo[j], 1e-3)
        ch = M.chart(w, h)
        q = np.zeros((2, 2, 3)) + P.mean(0)
        q[:, 0, i], q[:, 1, i], q[0, :, j], q[1, :, j] = lo[i], hi[i], lo[j], hi[j]
        n = np.cross(q[1, 0] - q[0, 0], q[0, 1] - q[0, 0])
        M.charts[ch].append((q, np.array([0, 1.0]), np.array([0, 1.0]), np.asarray(out, "f8")))
        M.add(mat, P, F, (P[:, ax] - lo[ax]) / [w, h], grp, ch)
    else:
        M.add(mat, P, F, P[:, [0, 2]], grp)


def mould(u0, u1, prof, mat=CHART, grp="mur", ends=(True, True), smooth=False, scale=1.0, px=None):
    """Moulure droite le long du mur : profil [(r, z)] de bas en haut."""
    prof = np.asarray(prof, "f8")
    P = np.stack([np.array([[u0, r, z], [u1, r, z]]) for r, z in prof])
    grid(P, mat, grp, None, smooth, px, scale)
    p = M.parts[-1]
    # De bas en haut, l'avant est à droite du profil : on oriente par la normale moyenne attendue.
    dr, dz = np.diff(prof[:, 0]), np.diff(prof[:, 1])
    o = np.array([0, dz.sum(), -dr.sum()]) if abs(dz.sum()) + abs(dr.sum()) > 1e-6 else np.array([0, 1, 0])
    a = p["P"][p["F"]]
    k = -np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    if (k @ o).sum() < 0:
        p["F"] = p["F"][:, ::-1]
    r0 = min(0.0, prof[:, 0].min())
    for u, s, e in ((u0, -1, ends[0]), (u1, 1, ends[1])):
        if e:
            q = [[u, r, z] for r, z in prof] + [[u, r0, prof[-1][1]], [u, r0, prof[0][1]]]
            V = np.array(q)[:, 1:]
            capface(V, u, s, mat, grp)


def capface(V, u, s, mat, grp):
    """Polygone (r, z) dans un plan u constant."""
    p = Polygon(V).buffer(0)
    for q in polys(p):
        W = np.array(q.exterior.coords)[:-1]
        F = earcut.triangulate_float64(W, np.array([len(W)], "u4")).reshape(-1, 3).astype("i4")
        P = np.c_[np.full(len(W), u), W]
        a = P[F]
        k = -np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])[:, 0] * s < 0
        F[k] = F[k][:, ::-1]
        lo, hi = W.min(0), W.max(0)
        if mat == CHART:
            ch = M.chart(*(hi - lo))
            c = np.array([[[u, lo[0], lo[1]], [u, hi[0], lo[1]]], [[u, lo[0], hi[1]], [u, hi[0], hi[1]]]])
            M.charts[ch].append((c, np.array([0, 1.0]), np.array([0, 1.0]), np.array([s, 0, 0.0])))
            M.add(mat, P, F, (W - lo) / (hi - lo), grp, ch)
        elif mat in (FRONT, DOOR):
            M.add(mat, P, F, P[:, [0, 2]], grp)
        else:
            M.add(mat, P, F, W, grp)


def lathe(uc, rc, prof, mat, grp="mur", n=16, a0=-100, a1=100, scale=1.0, sr=1.0):
    """Pièce tournée d'axe vertical : profil [(rayon, z)] de bas en haut, sur l'arc visible."""
    th = np.radians(np.linspace(a0, a1, n + 1))
    P = np.stack([np.stack([uc + q * np.sin(th), rc + q * np.cos(th) * sr, np.full(n + 1, z)], -1) for q, z in prof])
    grid(P, mat, grp, None, False, None, scale)
    p = M.parts[-1]
    a = p["P"][p["F"]]
    k = -np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    c = a.mean(1) - [uc, rc, 0]
    if (k[:, 0] * c[:, 0] + k[:, 1] * c[:, 1]).sum() < 0:
        p["F"] = p["F"][:, ::-1]
    p["nrm"] = "rond"


def arc(uc, zc, w, h, a0, a1, n):
    t = np.radians(np.linspace(a0, a1, n + 1))
    return np.c_[uc + w * np.cos(t), zc + h * np.sin(t)]


def tube(path, rad, mat, grp, sides=4, scale=0.8, flat=None):
    """Barre le long d'un tracé 3D (u, r, z). flat : (demi-largeur, demi-épaisseur) pour un fer plat, large selon r."""
    P = np.asarray(path, "f8")
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ref = np.array([0, 1.0, 0]) if abs(d[:, 1]).max() < 0.97 else np.array([1.0, 0.0, 0.02])
    x = ref - (d @ ref)[:, None] * d
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(d, x)
    a = np.radians(np.arange(sides + 1) * 360 / sides + 180 / sides)
    ra, rb = flat or (rad * math.sqrt(2) if sides == 4 else rad,) * 2
    if flat:
        ra, rb = flat[0] * math.sqrt(2), flat[1] * math.sqrt(2)
    Q = np.stack([P + x * ra * math.cos(t) + y * rb * math.sin(t) for t in a])
    grid(Q, mat, grp, None, False, None, scale)
    p = M.parts[-1]
    f = p["P"][p["F"]]
    k = -np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    c = f.mean(1)
    j = np.argmin(((c[:, None] - P[None]) ** 2).sum(-1), 1) if len(P) < 400 else None
    if (k * (c - P[j])).sum() < 0:
        p["F"] = p["F"][:, ::-1]


# ---------------------------------------------------------------- le bâtiment
# Travées, relevées sur l'orthophoto : A seule, B et C par paires.
OA, OB, OC = [(1.225, 2.275)], [(3.75, 4.74), (5.07, 6.06)], [(7.64, 8.62), (8.95, 9.93)]
SA, SB, SC = (1.01, 2.49), (3.55, 6.26), (7.43, 10.14)
PIL = [(6.83, 7.17), (10.325, 10.69)]  # pilastres de la porte
DOORBOX = (7.17, 10.34, 2.8, 6.92)
UC = 8.74  # axe de la porte
GLASS = []


def verre(poly4, nom, seed, r, **ex):
    """Vitre : un quadrilatère par vantail, uv 0..1."""
    u0, u1, z0, z1 = poly4
    GLASS.append((nom, [[u0, r, z0], [u1, r, z0], [u1, r, z1], [u0, r, z1]], dict(piece=seed, **ex)))


@pierre
def jamb(u0, u1, z0, z1, sill=True, rl=0.035, rb=-0.22):
    """Tableau : la pierre fuit de son nu vers la menuiserie, avec la gorge moulurée de l'arête."""
    prof = [(-0.055, rl), (-0.05, rl - 0.006), (-0.035, rl - 0.012), (-0.030, rl - 0.03), (-0.012, rl - 0.05), (0, rl - 0.058), (0, rb)]
    # La moulure s'arrête 25 cm au-dessus de l'appui sur la vraie façade : ici elle descend jusqu'à lui.
    sweep([(u0, z0), (u0, z1), (u1, z1), (u1, z0)], [(-w, r) for w, r in prof], px=150)


def ouverture(u0, u1, z0, z1):
    return box(u0 - 0.055, z0, u1 + 0.055, z1 + 0.055)


def fenetre(u0, u1, z0, z1, imp, seed, porte=False, store=0.0, coffre=True, entr=0.0):
    """Fenêtre en PVC blanc : dormant, traverse d'imposte, deux vantaux à battement, vitres ; coffre et tablier du volet roulant."""
    r = -0.205
    g = "menuiserie"
    PVC = "f2_bois_chassis" if E32 else "f2_pvc"
    coffre = coffre and not E32
    top = z1 - (0.12 if coffre else 0)
    # Dormant
    sweep([(u0, z0), (u1, z0), (u1, top), (u0, top)], [(0, r + 0.012), (0.035, r + 0.012), (0.043, r + 0.004), (0.048, r - 0.02)], PVC, g, True)
    zt0, zt1 = imp - 0.045, imp + 0.045
    bx(u0 + 0.04, u1 - 0.04, zt0, zt1, r - 0.03, r + 0.014, PVC, g)
    mould(u0 + 0.04, u1 - 0.04, [(r + 0.014, zt0 + 0.052), (r + 0.03, zt0 + 0.05), (r + 0.032, zt0 + 0.062), (r + 0.014, zt0 + 0.072)], PVC, g)
    # Imposte
    a, b, c, d = u0 + 0.045, u1 - 0.045, zt1, top - 0.045
    sweep([(a, c), (b, c), (b, d), (a, d)], [(0, r + 0.006), (0.03, r + 0.006), (0.038, r - 0.004), (0.042, r - 0.022)], PVC, g, True)
    verre((a + 0.04, b - 0.04, c + 0.04, d - 0.04), "verre_f2", seed, r - 0.02, rideau=0.6 if E32 else 0.2)
    # Vantaux
    m = (u0 + u1) / 2
    zb = z0 + 0.045
    pan = 0.52 if porte else 0.0
    for k, (a, b) in enumerate(((u0 + 0.045, m + 0.0), (m - 0.0, u1 - 0.045))):
        sweep([(a, zb), (b, zb), (b, zt0), (a, zt0)], [(0, r - 0.02), (0.003, r + 0.018), (0.043, r + 0.018), (0.052, r + 0.008), (0.056, r - 0.022)], PVC, g, True)
        if porte:
            bx(a + 0.05, b - 0.05, zb + 0.05, zb + pan, r - 0.022, r + 0.002, PVC, g)
            sweep([(a + 0.09, zb + 0.1), (b - 0.09, zb + 0.1), (b - 0.09, zb + pan - 0.08), (a + 0.09, zb + pan - 0.08)], [(0, r + 0.002), (0.012, r + 0.014), (0.03, r + 0.014), (0.045, r + 0.004)], PVC, g, True)
            bx(a + 0.05, b - 0.05, zb + pan, zb + pan + 0.045, r - 0.022, r + 0.016, PVC, g)
        verre((a + 0.053, b - 0.053, zb + 0.053 + (pan + 0.0 if porte else 0), zt0 - 0.053), "verre_f2", seed + 0.37 * (k + 1) % 1, r - 0.02, rideau=round(0.5 + 0.45 * seed, 2) if E32 else 0.35)
        if E32:  # petits-bois : trois carreaux par vantail (deux aux portes-fenêtres)
            h0, h1 = zb + 0.053 + pan, zt0 - 0.053
            for q in ((0.5,) if porte else (1 / 3, 2 / 3)):
                z = h0 + (h1 - h0) * q
                bx(a + 0.05, b - 0.05, z - 0.013, z + 0.013, r - 0.026, r + 0.006, PVC, g)
    # Battement central et jet d'eau
    bx(m - 0.028, m + 0.028, zb, zt0, r + 0.01, r + 0.03, PVC, g)
    mould(u0 + 0.05, u1 - 0.05, [(r + 0.016, zb + 0.004), (r + 0.036, zb + 0.004), (r + 0.036, zb + 0.014), (r + 0.016, zb + 0.034)], PVC, g)
    bx(m + 0.02, m + 0.034, z0 + (z1 - z0) * 0.36, z0 + (z1 - z0) * 0.36 + 0.1, r + 0.018, r + 0.05, PVC, g)
    # Pièce d'appui au pied
    mould(u0, u1, [(r - 0.02, z0 - 0.002), (r + 0.05, z0 - 0.002), (r + 0.05, z0 + 0.012), (r + 0.01, z0 + 0.03)], PVC, g)
    if coffre:
        bx(u0, u1, top - 0.004, top + 0.01, r - 0.02, -0.138, PVC, g)  # ferme le vide entre dormant et tablier
        roulant(u0, u1, z1 - max(store, 0.115), z1, -0.125)


def roulant(u0, u1, z0, z1, r):
    """Tablier de volet roulant : vraies lames bombées de 4,3 cm, lame finale et coulisses."""
    g, V = "menuiserie", "f2_volet_roulant" if z1 > 10.5 else "f2_volet_beige"
    z, pts, pas = z0 + 0.055, [], 0.043
    mould(u0 + 0.012, u1 - 0.012, [(r - 0.012, z0), (r + 0.008, z0), (r + 0.009, z0 + 0.05), (r - 0.002, z0 + 0.055)], V, g)
    while z < z1:
        e = min(z + pas, z1)
        pts += [(r - 0.004, z), (r + 0.004, z + 0.006), (r + 0.007, z + 0.018), (r + 0.005, z + 0.032), (r - 0.003, z + 0.040)]
        z = e
    if pts:
        mould(u0 + 0.012, u1 - 0.012, pts, V, g, (False, False))
    for a, b in ((u0, u0 + 0.03), (u1 - 0.03, u1)):
        bx(a, b, z0 - 0.0, z1, r - 0.02, r + 0.014, "f2_pvc", g)
    for a in (u0 + 0.17, u1 - 0.17):  # butées noires
        bx(a - 0.006, a + 0.006, z0 + 0.01, z0 + 0.085, r + 0.005, r + 0.035, "f2_fer", g)


def persiennes(u0, u1, z0, z1):
    """Volets métalliques repliés dans l'épaisseur du tableau, gris bleu, fentes d'aération ajourées."""
    g, V = "menuiserie", "f2_volet_bois" if E32 else "f2_volet_metal"
    for s, u in ((1, u0), (-1, u1)):
        for k in range(3):
            a = u + s * (0.008 + 0.024 * k)
            P = np.array([[[a, -0.175 + 0.004 * k, z0 + 0.02], [a, 0.005 - 0.006 * k, z0 + 0.02]], [[a, -0.175 + 0.004 * k, z1 - 0.02], [a, 0.005 - 0.006 * k, z1 - 0.02]]])
            grid(P, V, g, (s, 0, 0))
            grid(P - [s * 0.016, 0, 0], V, g, (-s, 0, 0))
            x = sorted((a, a - s * 0.016))
            grid([[[x[0], 0.005 - 0.006 * k, z0 + 0.02], [x[1], 0.005 - 0.006 * k, z0 + 0.02]], [[x[0], 0.005 - 0.006 * k, z1 - 0.02], [x[1], 0.005 - 0.006 * k, z1 - 0.02]]], V, g, (0, 1, 0))
            if k == 2:
                n = 17
                for i in range(n):
                    z = z0 + (z1 - z0) * (0.26 + 0.48 * i / (n - 1))
                    e = a + s * 0.0015
                    grid([[[e, -0.135, z], [e, -0.045, z]], [[e, -0.135, z + 0.014], [e, -0.045, z + 0.014]]], "f2_noir", g, (s, 0, 0))
                for rr in (-0.155, -0.02):
                    grid([[[a + s * 0.003, rr - 0.004, z0 + 0.03], [a + s * 0.003, rr + 0.004, z0 + 0.03]], [[a + s * 0.003, rr - 0.004, z1 - 0.03], [a + s * 0.003, rr + 0.004, z1 - 0.03]]], V, g, (s, 0, 0))


@pierre
def fronton(c, zb, w, h, r=0.035):
    """Fronton triangulaire : larmier mouluré en saillie au-dessus d'un tympan lisse."""
    p = [(-0.075, r - 0.004), (-0.072, r + 0.02), (-0.045, r + 0.032), (-0.03, r + 0.05), (-0.004, r + 0.062), (0.0, r + 0.075), (0.028, r + 0.078), (0.034, r + 0.002)]
    sweep([(c - w / 2, zb), (c, zb + h), (c + w / 2, zb)], p, caps=True, px=170)


def appui(u0, u1, zt, blocs):
    """Appui en larmier et ses modillons cannelés."""
    M.jumeaux.append(("appui", len(M.charts), len(M.charts) + 1))
    mould(u0, u1, [(0.0, zt - 0.17), (0.035, zt - 0.165), (0.05, zt - 0.125), (0.10, zt - 0.118), (0.135, zt - 0.105), (0.138, zt - 0.02), (0.128, zt - 0.006), (-0.20, zt + 0.004)], px=170)
    for a, b in blocs:
        cannelures(a, b, zt - 0.365, zt - 0.165, 0.045, 5 if b - a > 0.25 else 3)


@pierre
def cannelures(u0, u1, z0, z1, r, n, prof=0.016, bord=0.028, mat=FRONT, zs=None, pas=5, grp="mur"):
    """Bloc à cannelures verticales creusées."""
    c = np.linspace(u0 + bord, u1 - bord, n + 1)
    w = (c[1] - c[0])
    P = [(u0, r)]
    for a in c[:-1]:
        x0, x1 = a + 0.14 * w, a + 0.86 * w
        P += [(x0, r)] + [(x0 + (x1 - x0) * k / pas, r - prof * math.sin(math.pi * k / pas) ** 0.6) for k in range(1, pas)] + [(x1, r)]
    P += [(u1, r)]
    f = min(0.03, (z1 - z0) * 0.15)
    grid([[[u, q, z0 + f] for u, q in P], [[u, q, z1 - f] for u, q in P]], mat, grp, (0, 1, 0))
    for a, b in ((z0, z0 + f), (z1 - f, z1)):
        face(box(u0, a, u1, b), r, mat, grp)
        z = b if a == z0 else a  # fond de cannelure fermé
        V = np.array([(u, q) for u, q in P])
        grid([[[u, q, z] for u, q in V], [[u, r, z] for u, q in V]], mat, grp, (0, 0, 1 if a == z0 else -1))
    for u, s in ((u0, -1), (u1, 1)):
        grid([[[u, 0, z0], [u, r, z0]], [[u, 0, z1], [u, r, z1]]], CHART, grp, (s, 0, 0))
    for z, s in ((z0, -1), (z1, 1)):
        grid([[[u0, 0, z], [u1, 0, z]], [[u0, r, z], [u1, r, z]]], CHART, grp, (0, 0, s))


def murs():
    trous = [box(a, 4.70, b, 6.80) for a, b in OA + OB]
    trous += [box(a, 8.11, b, 10.10) for a, b in OA + OC] + [box(a, 7.40, b, 10.10) for a, b in OB]
    trous += [box(a, 11.47, b, 13.30) for a, b in OA + OB] + [box(a, 10.76, b, 13.30) for a, b in OC]
    trous += [box(a, 14.95, b, 16.68) for a, b in OA + OC] + [box(a, 14.20, b, 16.68) for a, b in OB]
    vide = unary_union([affinity.scale(t, 1 + 0.11 / 1.0, 1 + 0.11 / 2, origin=(t.centroid.x, t.bounds[1])) for t in trous])
    face(box(0, 3.98, U1, 17.93).difference(vide).difference(box(*[DOORBOX[i] for i in (0, 2, 1, 3)])), 0.0)
    ouv = lambda L, a, b: unary_union([ouverture(u, v, a, b) for u, v in L])
    e = 0.036
    # Encadrements de pierre
    st = []
    st.append(unary_union([box(*SA[:1], 4.0, SA[1], 7.15), box(0.88, 6.47, 2.62, 6.74)]).difference(ouv(OA, 4.70, 6.80)))
    st.append(unary_union([box(SB[0], 4.0, SB[1], 7.15), box(3.42, 6.47, 6.39, 6.74)]).difference(ouv(OB, 4.70, 6.80)))
    for S, O, z0 in ((SA, OA, 8.11), (SB, OB, 7.36), (SC, OC, 8.11)):
        st.append(unary_union([box(S[0], z0, S[1], 10.39), box(S[0] - 0.13, 9.76, S[1] + 0.13, 10.09)]).difference(ouv(O, z0, 10.10)))
    for S, O, z0 in ((SA, OA, 11.47), (SB, OB, 11.47), (SC, OC, 10.74)):
        st.append(unary_union([box(S[0], z0, S[1], 13.80), box(S[0] - 0.13, 13.10, S[1] + 0.13, 13.41)]).difference(ouv(O, z0, 13.30)))
    for S, O, z0 in ((SA, OA, 14.95), (SB, OB, 14.18), (SC, OC, 14.95)):
        st.append(box(S[0], z0, S[1], 17.12).difference(ouv(O, z0, 16.68)))
    for s in st:
        slab(s, 0, e, skip=lambda m: False)
    # Bandeau de pierre du 3e étage, entre les encadrements
    for a, b in ((0.2, SA[0]), (SA[1], SB[0]), (SB[1], SC[0]), (SC[1], 10.8)):
        slab(box(a, 16.45, b, 16.74), 0, 0.034)
    # Chaînes d'angle
    for i in range(-6, 11):
        z = 9.24 + 0.769 * i if i > -3 else 4.40 + 0.77 * (i + 6)
        zz = [(z, z + 0.385, True), (z + 0.385, z + 0.77, False)]
        for a, b, large in zz:
            b = min(b, 17.92)
            if a < 7.34 and b > 7.08 or b <= a or (i > -3 and a < 7.34):
                if i > -3 and a < 7.34 or a > 7.08:
                    continue
                b = min(b, 7.08)
            slab(box(0, a, 0.58 if large else 0.445, b), 0, 0.034)
            if a > 7.3:
                slab(box(10.56 if large else 10.69, a, U1, b), 0, 0.034)
    slab(box(0, 7.34, 0.445, 8.471 - 0.385 * 0), 0, 0.034) if False else None
    slab(box(0, 7.34, 0.445, 7.70), 0, 0.034)
    slab(box(10.69, 7.34, U1, 7.70), 0, 0.034)
    slab(box(0, 3.98, 0.445, 4.40), 0, 0.034)
    # Tableaux, frontons, appuis
    for O, zz in ((OA, [(4.70, 6.80), (8.11, 10.10), (11.47, 13.30), (14.95, 16.68)]), (OB, [(4.70, 6.80), (7.40, 10.10), (11.47, 13.30), (14.20, 16.68)]), (OC, [(8.11, 10.10), (10.76, 13.30), (14.95, 16.68)])):
        for a, b in O:
            for z0, z1 in zz:
                jamb(a, b, z0, z1)
                if z1 in (13.30, 16.68):
                    fronton((a + b) / 2, z1 + 0.125, b - a + 0.10, 0.185)
    # Fronton en segment du rez-de-chaussée (travée A)
    c = 1.75
    R = 1.02
    al = math.degrees(math.asin(0.60 / R))
    sweep(arc(c, 6.985 - R, R, R, 90 + al, 90 - al, 14), [(-0.07, 0.03), (-0.066, 0.055), (-0.04, 0.066), (-0.02, 0.085), (0, 0.095), (0.022, 0.098), (0.028, 0.034)], caps=True, px=170)
    appui(0.86, 2.62, 8.105, [(1.03, 1.215), (2.285, 2.47)])
    appui(7.29, 10.27, 8.105, [(7.43, 7.62), (8.62, 8.93), (9.93, 10.12)])
    appui(0.86, 2.62, 11.465, [(1.03, 1.215), (2.285, 2.47)])
    appui(3.40, 6.40, 11.465, [(3.55, 3.74), (4.74, 5.05), (6.06, 6.25)])
    appui(0.86, 2.62, 14.945, [(1.03, 1.215), (2.285, 2.47)])
    appui(7.29, 10.27, 14.945, [(7.43, 7.62), (8.62, 8.93), (9.93, 10.12)])
    # Corniches droites du 3e étage
    k = [(0.03, 17.08), (0.05, 17.085), (0.06, 17.12), (0.085, 17.135), (0.10, 17.17), (0.135, 17.21), (0.15, 17.26), (0.165, 17.27), (0.168, 17.325), (0.0, 17.35)]
    for a, b in ((0.90, 2.60), (3.44, 6.37), (7.32, 10.25)):
        mould(a, b, k, px=170)
    # Rez-de-chaussée : allèges, appuis, bande de pierre
    for S, O, P in ((SA, OA, [(1.02, 1.215), (2.285, 2.48)]), (SB, OB, [(3.56, 3.745), (4.75, 5.06), (6.065, 6.25)])):
        mould(S[0] - 0.14, S[1] + 0.13, [(0.035, 4.54), (0.05, 4.545), (0.06, 4.565), (0.10, 4.575), (0.125, 4.59), (0.128, 4.675), (0.118, 4.69), (-0.20, 4.70)], px=170)
        for a, b in P:
            if b - a < 0.25:
                cannelures(a, b, 4.05, 4.54, 0.055, 3, 0.012, 0.03)
            else:
                slab(box(a, 4.05, b, 4.54), 0.03, 0.055)
        for a, b in O:
            sweep([(a - 0.0, 4.07), (b + 0.0, 4.07), (b + 0.0, 4.53), (a - 0.0, 4.53)], [(0, 0.055), (0.03, 0.052), (0.045, 0.045), (0.06, 0.037)], closed=True, px=150)
            for z, h, w in ((4.475, 0.018, 0.72), (4.45, 0.010, 0.66)):
                mould((a + b) / 2 - w / 2, (a + b) / 2 + w / 2, [(0.036, z), (0.05, z + 0.002), (0.05, z + h - 0.002), (0.036, z + h)], px=150)
            arabesque((a + b) / 2, 4.29)
    slab(box(0, 3.80, 6.83, 4.0), 0, 0.045)
    slab(box(10.70, 3.80, U1, 7.15), 0, 0.02)
    # Soubassement de grès rouge : assise, dé, tore
    soup = [(1.42, 2.09), (3.93, 4.60), (5.23, 5.90)]
    sv = unary_union([box(a, 3.18, b, 3.54) for a, b in soup])
    slab(box(0, 3.1, 7.10, 3.62).difference(sv), -0.25, 0.075)
    face(box(0, 2.72, 7.10, 3.12), 0.075)
    for a, b in soup:
        face(box(a, 3.18, b, 3.54), -0.24, "f2_noir")
        for i in range(5):
            tube([[a + (i + 0.5) * (b - a) / 5, -0.03, 3.18], [a + (i + 0.5) * (b - a) / 5, -0.03, 3.54]], 0.007, "f2_fer", "mur")
        for x, q in ((0.5, 0.15), (0.17, 0.08), (0.83, 0.08)):
            t = np.radians(np.linspace(0, 360, 25))
            tube(np.c_[a + x * (b - a) + q * np.sin(t), np.full(25, -0.022), 3.36 + q * np.cos(t)], 0, "f2_fer", "mur", flat=(0.009, 0.005))
    tore = [(0.075, 3.575), (0.095, 3.58), (0.13, 3.60), (0.155, 3.64), (0.163, 3.69), (0.155, 3.74), (0.13, 3.78), (0.10, 3.80), (0.045, 3.815)]
    mould(0, 6.80, tore, smooth=True)
    mould(6.80, 7.21, [(r + (0.03 if 3.58 < z < 3.8 else 0.02), z) for r, z in tore], smooth=True)
    mould(10.285, 10.725, [(r + (0.03 if 3.58 < z < 3.8 else 0.02), z) for r, z in tore], smooth=True)
    slab(box(10.33, 2.72, 10.72, 3.60), -0.25, 0.095)
    slab(box(10.72, 2.72, U1, 3.82), -0.02, 0.03)
    # Assise de moellons, inégale
    rng = np.random.default_rng(3)
    u = np.linspace(0, 7.10, 60)
    j = np.convolve(rng.normal(0, 1, 64), np.ones(5) / 5, "valid") * 0.012
    q = [(0.115, 2.72), (0.12, 2.95), (0.118, 3.14), (0.105, 3.185), (0.07, 3.20)]
    grid([[[a, r + (jj if 0 < i < 4 else 0), z + (jj * 0.8 if i == 3 else 0)] for a, jj in zip(u, j)] for i, (r, z) in enumerate(q)], CHART, "mur", (0, 1, 0.3))
    # Chasse-roues de part et d'autre de la porte
    # Blocs de grès gris arrondis du côté du passage, dans l'axe des pilastres
    t = np.radians(np.linspace(0, 90, 9))
    for x0, x1, s in ((6.84, 7.27, 1), (10.19, 10.70, -1)):
        e = x1 if s > 0 else x0  # côté du passage
        o = x0 if s > 0 else x1
        L = [[e - s * 0.19 * (1 - math.cos(a)) if True else e, 2.92 + 0.22 * math.sin(a)] for a in t]
        L = np.array([[e, 2.72], *L, [o, 3.14], [o, 2.72]])
        uc = (x0 + x1) / 2
        P = [[[uc + (u - uc) * k, r, 2.72 + (z - 2.72) * k] for u, z in L] for k, r in ((1, -0.25), (1, 0.14), (0.985, 0.18), (0.95, 0.21), (0.86, 0.235), (0.45, 0.245), (0.0, 0.248))]
        grid(P, CHART, "mur", (0, 1, 0.2), True)
    # Bandeau entre rez-de-chaussée et 1er étage, ressauts sur les pilastres
    bd = [(0.0, 7.14), (0.032, 7.145), (0.045, 7.165), (0.055, 7.17), (0.13, 7.18), (0.15, 7.195), (0.155, 7.25), (0.172, 7.258), (0.185, 7.275), (0.195, 7.315), (0.0, 7.345)]
    mould(0, U1, bd)
    for a, b in ((6.765, 7.235), (10.255, 10.755)):
        mould(a, b, [(r + (0.055 if 0 < i < 10 else 0), z + 0.002) for i, (r, z) in enumerate(bd)])
    # Linteau de la porte et ses rosaces
    slab(box(7.17, 6.92, 10.33, 7.15), -0.25, 0.03)
    for x in (7.27, 8.01, 8.755, 9.49, 10.23):
        for q, rr, z in ((0.045, 0.045, 0), (0.022, 0.058, 0)):
            slab(Polygon(arc(x, 7.015, q, q * 1.15, 0, 315, 7)), 0.03, rr)
    # Pilastres cannelés
    for a, b in PIL:
        slab(box(a, 3.80, b, 3.93), -0.25, 0.075)
        cannelures(a, b, 3.93, 6.80, 0.07, 4, 0.02, 0.03, pas=7)
        slab(box(a - 0.02, 6.80, b + 0.02, 6.86), -0.05, 0.085)
        cannelures(a, b, 6.86, 7.02, 0.075, 3, 0.018, 0.05)
        slab(box(a - 0.015, 7.02, b + 0.015, 7.15), -0.05, 0.10)
        s = 1 if a < 8 else -1  # tableau de la porte
        x = b if s > 0 else a
        grid([[[x, -0.42, 3.6], [x, 0.0, 3.6]], [[x, -0.42, 6.92], [x, 0.0, 6.92]]], CHART, "mur", (s, 0, 0))
        bx(x - 0.08, x + 0.08, 2.72, 6.95, -0.46, -0.41, "f2_noir")  # fond derrière le joint bois et pierre
    grid([[[7.10, -0.26, 2.72], [7.10, 0.075, 2.72]], [[7.10, -0.26, 3.6], [7.10, 0.075, 3.6]]], CHART, "mur", (1, 0, 0))
    face(box(7.10, 3.55, 7.18, 3.62), -0.10)
    bx(7.02, 7.22, 2.72, 3.64, -0.40, -0.17, "f2_fonte")
    bx(10.29, 10.40, 2.72, 3.64, -0.40, -0.17, "f2_fonte")
    # Boules de pierre sur les ressauts
    for c in (7.02, 10.55):
        t = np.radians(np.linspace(-80, 90, 13))
        lathe(c, 0.10, [(0.07, 7.34), (0.07, 7.375)] + [(0.128 * math.cos(x), 7.49 + 0.128 * math.sin(x)) for x in t], CHART, "mur", 18, -130, 130)
    # Corniche, avec ses ressauts d'angle
    co = [(0.0, 17.90), (0.045, 17.905), (0.055, 17.945), (0.08, 17.955), (0.095, 17.99), (0.125, 18.0), (0.14, 18.02), (0.30, 18.035), (0.33, 18.055), (0.345, 18.04), (0.405, 18.04), (0.41, 18.19), (0.425, 18.20), (0.43, 18.225), (0.44, 18.26), (0.465, 18.30), (0.475, 18.31), (0.478, 18.36)]
    mould(0.0, U1 + 0.02, co)
    for a, b in ((-0.03, 0.45), (10.63, U1 + 0.07)):
        mould(a, b, [(r + (0.028 if i else 0), z + (0.001 if i else 0)) for i, (r, z) in enumerate(co)])
    # Descente d'eau, à la couture avec le 1
    lathe(0.12, 0.10, [(0.055, 4.30), (0.055, 17.9)], "f2_zinc", "avant", 14, -180, 180)
    lathe(0.12, 0.10, [(0.065, 2.8), (0.065, 4.22), (0.078, 4.23), (0.078, 4.34), (0.066, 4.36)], "f2_fonte", "avant", 14, -180, 180)
    for z in (5.9, 7.9, 9.9, 11.9, 14.25, 16.2):
        lathe(0.12, 0.10, [(0.062, z), (0.064, z + 0.004), (0.064, z + 0.03), (0.055, z + 0.034)], "f2_zinc", "avant", 14, -180, 180)
        bx(0.10, 0.14, z, z + 0.03, 0, 0.05, "f2_zinc", "avant")
    # Goulotte blanche et boîtier de câble, à droite
    n32 = len(M.parts)
    bx(10.81, 10.86, 3.0, 6.75, 0.0, 0.045, "f2_pvc", "avant")
    bx(10.72, 10.88, 7.42, 7.57, 0.03, 0.12, "f2_metal", "avant")
    # Câble qui pend devant l'imposte
    q = np.polyfit([6.83, 7.34, 7.72, 8.41], [6.95, 6.79, 6.87, 7.32], 3)
    x = np.linspace(6.83, 8.41, 24)
    tube(np.c_[x, 0.11 + 0.09 * (x - 6.83) / 1.58, np.polyval(q, x)], 0.0045, "f2_volet_roulant", "avant", 5)
    moderne(n32)
    # Coffret à fleur du soubassement
    slab(box(3.18, 3.22, 3.51, 3.57), 0.07, 0.082)


def arabesque(c, z):
    """Rinceau en faible relief des allèges."""
    for s in (1, -1):
        t = np.linspace(0, 1, 18)
        tube(np.c_[c + s * (0.05 + 0.24 * t), np.full(18, 0.036), z + 0.012 + 0.018 * np.sin(t * 9)], 0, FRONT, "mur", flat=(0.012, 0.009))
        a = np.radians(np.linspace(0, 300, 10))
        for x, q in ((0.30, 0.022), (0.17, 0.02), (0.07, 0.03)):
            tube(np.c_[c + s * x + q * np.sin(a), np.full(10, 0.036), z - 0.012 + q * np.cos(a)], 0, FRONT, "mur", flat=(0.012, 0.007))
    for d, w, h in ((0.0, 0.035, 0.05), (0.09, 0.022, 0.028), (-0.075, 0.028, 0.03)):
        slab(Polygon(arc(c, z + d, w, h, 0, 315, 7)), 0.035, 0.049)


def porte():
    """Porte cochère en bois sculpté : u en écart à l'axe pour la moitié gauche, l'autre moitié en miroir."""
    g, D = "porte", DOOR
    n0 = len(M.parts)
    R0 = -0.235  # panneaux du fond

    def deux(f):
        f(1)
        f(-1)
    U = lambda s, x: UC + s * x
    b2 = lambda s, x0, x1, z0, z1, r0, r1, **k: bx(*sorted((U(s, x0), U(s, x1))), z0, z1, r0, r1, D, g, **k)

    def m2(s, x0, x1, prof, **k):
        mould(*sorted((U(s, x0), U(s, x1))), prof, D, g, **k)

    # Jours : deux arcs par moitié dans l'imposte, un vitrage cintré par vantail
    def jour_g(s):
        a = arc(0, 0, 0.255, 0.225, 180, 0, 20)
        c = U(s, -0.80)
        p = Polygon(np.r_[a * [1, 1] + [c, 6.575], [[c + 0.255, 5.955], [c - 0.255, 5.955]]])
        x0, x1 = U(s, -0.45), U(s, -0.09)
        q = np.array([[x0, 6.50]] + [[x0 + (x1 - x0) * math.sin(t), 6.50 + 0.29 * (1 - math.cos(t)) ** 0.0 * math.sin(t) ** 0.62] for t in np.linspace(0.02, math.pi / 2, 16)] + [[x1, 5.955], [x0, 5.955]])
        return p.buffer(0), Polygon(q).buffer(0)

    def vitre(s):
        c = U(s, -0.512)
        return Polygon(np.r_[arc(c, 4.665, 0.238, 0.235, 180, 0, 24), [[c + 0.238, 3.965], [c - 0.238, 3.965]]])

    jours = [j for s in (1, -1) for j in jour_g(s)]
    vit = [vitre(s) for s in (1, -1)]
    # Fonds : imposte, frise, côtés, vantaux
    slab(box(7.18, 5.90, 10.35, 6.92).difference(unary_union([j.buffer(0.012) for j in jours])), -0.30, -0.19, D, g)
    for j in jours:
        q = np.array(j.exterior.coords)[:-1]
        if Polygon(q).exterior.is_ccw is False:
            q = q[::-1]
        sweep(q, [(0.0, -0.225), (0.0, -0.20), (-0.014, -0.19), (-0.018, -0.178), (-0.032, -0.178), (-0.036, -0.19)], D, g, True)
    slab(box(7.18, 5.50, 10.35, 5.92), -0.30, -0.17, D, g)
    slab(box(7.18, 2.83, 10.35, 5.52).difference(unary_union([v.buffer(0.004) for v in vit])), -0.30, R0, D, g)
    # Traverse haute sous le linteau
    mould(7.18, 10.35, [(-0.19, 6.835), (-0.165, 6.845), (-0.155, 6.87), (-0.135, 6.885), (-0.13, 6.92)], D, g)
    # Entablement
    mould(7.18, 10.35, [(-0.17, 5.775), (-0.15, 5.78), (-0.145, 5.80), (-0.115, 5.815), (-0.105, 5.84), (-0.07, 5.852), (-0.065, 5.88), (-0.045, 5.886), (-0.045, 5.902), (-0.19, 5.915)], D, g)
    mould(7.18, 10.35, [(-0.17, 5.515), (-0.12, 5.52), (-0.12, 5.535), (-0.105, 5.545), (-0.105, 5.562), (-0.125, 5.57), (-0.125, 5.582), (-0.14, 5.592), (-0.17, 5.60)], D, g)

    def moitie(s):
        # Vitres et petits-bois de l'imposte
        c = U(s, -0.80)
        for z in (6.155, 6.37, 6.58):
            b2(s, -1.045, -0.555, z - 0.011, z + 0.011, -0.24, -0.205)
        for x in (-0.89, -0.71):
            b2(s, x - 0.012, x + 0.012, 5.95, 6.60 + 0.17, -0.24, -0.208)
        for z in (6.155, 6.37, 6.58):
            b2(s, -0.45, -0.09, z - 0.011, z + 0.011, -0.24, -0.205)
        b2(s, -0.282, -0.258, 5.95, 6.69, -0.24, -0.208)
        k = 0 if s > 0 else 1
        verre((c - 0.285, c + 0.285, 5.915, 6.83), "verre_f2_porte", 0.21 + 0.31 * k, -0.232, rideau=0.0, store=0.9)
        a, b = sorted((U(s, -0.455), U(s, -0.085)))
        verre((a - 0.015, b + 0.015, 5.915, 6.82), "verre_f2_porte", 0.43 + 0.31 * k, -0.232, rideau=0.0, store=0.9)
        # Petit pilier entre les deux arcs, écoinçon sculpté
        b2(s, -0.525, -0.458, 5.955, 6.40, -0.20, -0.165)
        m2(s, -0.545, -0.438, [(-0.17, 6.395), (-0.155, 6.40), (-0.15, 6.42), (-0.135, 6.43), (-0.135, 6.455), (-0.19, 6.46)])
        for x, z, w in ((-0.44, 6.74, 0.045), (-0.38, 6.775, 0.04), (-0.50, 6.77, 0.04)):
            slab(Polygon(arc(U(s, x), z, w, 0.022, 0, 324, 9)), -0.19, -0.177, D, g)
        # Côté : panneau haut cintré et panneaux bas
        x0, x1 = sorted((U(s, -1.535), U(s, -1.40)))
        sweep(np.r_[[[x0, 5.98], [x1, 5.98]], arc((x0 + x1) / 2, 6.71, (x1 - x0) / 2, 0.07, 0, 180, 8)], [(0, -0.19), (0.004, -0.178), (0.014, -0.178), (0.02, -0.186)], D, g, True)
        for z0, z1 in ((5.21, 5.475), (3.0, 5.095)):
            q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
            sweep(q, [(0, R0), (0.004, R0 + 0.014), (0.014, R0 + 0.014), (0.022, R0 + 0.003)], D, g, True)
        # Colonne : dé, base, tambour sculpté, fût, chapiteau
        c, r = U(s, -1.256), -0.115
        b2(s, -1.395, -1.10, 2.85, 2.985, -0.28, 0.005)
        m2(s, -1.39, -1.105, [(0.0, 2.985), (-0.004, 3.01), (-0.018, 3.02), (-0.022, 3.045), (-0.032, 3.06), (-0.035, 3.075)])
        b2(s, -1.375, -1.12, 3.0, 3.605, -0.28, -0.035)
        q = [(U(s, -1.33) if s > 0 else U(s, -1.165), 3.10), (U(s, -1.165) if s > 0 else U(s, -1.33), 3.10)]
        q = [q[0], q[1], (q[1][0], 3.585), (q[0][0], 3.585)]
        sweep(q, [(0, -0.035), (0.006, -0.022), (0.028, -0.022), (0.036, -0.034)], D, g, True)
        m2(s, -1.385, -1.11, [(-0.035, 3.60), (-0.02, 3.61), (-0.015, 3.635), (0.0, 3.645), (0.005, 3.67), (0.018, 3.68), (0.018, 3.70), (-0.1, 3.715)])
        lathe(c, r, [(0.115, 3.70), (0.118, 3.72), (0.115, 3.737), (0.102, 3.742), (0.098, 3.755), (0.104, 3.765), (0.106, 3.78), (0.100, 3.795), (0.093, 3.80), (0.093, 3.812), (0.098, 3.815)], D, g, 20)
        P = []  # tambour à feuillage : relief léger
        for i, z in enumerate(np.linspace(3.815, 4.14, 27)):
            P.append((0.090 + 0.006 * math.sin(i * 1.7) * (0 < i < 26), z))
        th = np.radians(np.linspace(-100, 100, 33))
        grid(np.stack([np.stack([c + (q + 0.004 * np.sin(th * 12 + (k % 4) * 1.6)) * np.sin(th), r + (q + 0.004 * np.sin(th * 12 + (k % 4) * 1.6)) * np.cos(th), np.full(33, z)], -1) for k, (q, z) in enumerate(P)]), D, g, (0, 1, 0))
        M.parts[-1]["nrm"] = "rond"
        lathe(c, r, [(0.092, 4.14), (0.100, 4.145), (0.104, 4.155), (0.100, 4.165), (0.094, 4.17), (0.102, 4.177), (0.107, 4.19), (0.102, 4.203), (0.090, 4.21), (0.083, 4.215), (0.084, 4.6), (0.078, 5.345), (0.092, 5.35), (0.094, 5.362), (0.088, 5.373), (0.076, 5.378), (0.075, 5.42), (0.082, 5.45), (0.096, 5.47)], D, g, 24)
        m2(s, -1.36, -1.135, [(-0.03, 5.47), (-0.012, 5.475), (-0.008, 5.495), (0.004, 5.50), (0.004, 5.525), (-0.1, 5.53)])
        # Au-dessus de la colonne : dé mouluré, masque, console, obélisque
        b2(s, -1.325, -1.17, 5.53, 5.60, -0.28, -0.045)
        m2(s, -1.34, -1.155, [(-0.05, 5.535), (-0.03, 5.54), (-0.03, 5.56), (-0.05, 5.565)])
        b2(s, -1.315, -1.18, 5.60, 5.78, -0.28, -0.06)
        m2(s, -1.33, -1.165, [(-0.06, 5.60), (-0.04, 5.605), (-0.04, 5.622), (-0.06, 5.627)])
        masque(U(s, -1.256), 5.755, g, D)
        cs = [(-0.02, 5.905), (0.03, 5.92), (0.055, 5.96), (0.055, 6.0), (0.035, 6.03), (0.03, 6.045), (0.04, 6.05), (0.04, 6.062)]
        m2(s, -1.35, -1.145, cs)
        for i in range(3):
            lathe(U(s, -1.31 + 0.062 * i), 0.012, [(0.004, 6.055), (0.024, 6.07), (0.026, 6.085), (0.016, 6.10), (0.014, 6.105), (0.024, 6.115), (0.022, 6.128), (0.004, 6.14)], D, g, 8, -110, 110)
        m2(s, -1.325, -1.17, [(0.0, 6.06), (0.0, 6.14), (-0.005, 6.23), (-0.03, 6.255), (-0.04, 6.26)])
        for q in (-1, 1):  # volutes latérales
            lathe(U(s, -1.256 + 0.085 * q), -0.04, [(0.004, 6.16), (0.020, 6.17), (0.026, 6.19), (0.018, 6.21), (0.004, 6.218)], D, g, 8, -110, 110)
        m2(s, -1.32, -1.175, [(-0.05, 6.255), (-0.035, 6.26), (-0.035, 6.275), (-0.06, 6.285), (-0.06, 6.30), (-0.04, 6.305), (-0.035, 6.325), (-0.015, 6.33), (0.0, 6.35), (0.012, 6.36), (0.012, 6.385), (-0.03, 6.40), (-0.06, 6.41)])
        m2(s, -1.32, -1.175, [(-0.055, 6.405), (-0.04, 6.41), (-0.04, 6.43), (-0.06, 6.435), (-0.06, 6.44)])
        for z0, z1, w0, w1, rr in ((6.435, 6.79, 0.066, 0.028, -0.075), (6.47, 6.76, 0.046, 0.016, -0.066)):
            slab(Polygon([(c - w0, z0), (c + w0, z0), (c + w1, z1), (c - w1, z1)]), -0.19, rr, D, g)
        sweep(arc(c, 6.585, 0.022, 0.04, 0, 330, 11), [(0, -0.066), (0.003, -0.056), (0.009, -0.056), (0.012, -0.066)], D, g, True)
        # Jambage et arc du vantail
        b2(s, -1.105, -0.98, 2.88, 5.10, -0.29, -0.19)
        for x in (-1.085, -1.02):
            b2(s, x, x + 0.022, 3.0, 5.08, -0.19, -0.178)
        b2(s, -1.10, -0.985, 5.10, 5.20, -0.29, -0.175)
        for z in (5.095, 5.185):
            m2(s, -1.115, -0.97, [(-0.18, z - 0.008), (-0.158, z - 0.004), (-0.158, z + 0.012), (-0.175, z + 0.02)])
        a = arc(-0.79, 5.20, 0.255, 0.255, 180, 90, 10)
        path = [(U(s, x), z) for x, z in np.r_[a, [[0.0, 5.455]]]]
        ec = Polygon([(U(s, x), z) for x, z in np.r_[[[-1.105, 5.20], [-1.105, 5.52], [0.0, 5.52]], [[0, 5.44]], arc(-0.79, 5.20, 0.24, 0.24, 90, 180, 10)]]).buffer(0)
        slab(ec, -0.30, -0.18, D, g)
        pr = [(-0.012, -0.18), (-0.012, -0.165), (0.004, -0.155), (0.012, -0.142), (0.026, -0.142), (0.030, -0.158), (0.038, -0.158), (0.044, -0.146), (0.056, -0.146), (0.062, -0.18)]
        sweep(path if s > 0 else path[::-1], [(w, r) for w, r in pr], D, g)
        sweep([(U(s, x), z) for x, z in np.r_[arc(-0.79, 5.20, 0.20, 0.195, 180, 90, 10), [[0.0, 5.395]]]][::s], [(0, R0), (0.004, -0.205), (0.018, -0.205), (0.024, -0.19), (0.04, -0.18)], D, g)
        # Vantail : moulure cintrée de la vitre, accolade et ailerons
        c = U(s, -0.512)
        q = np.r_[arc(c, 4.665, 0.238, 0.235, 0, 180, 24), [[c - 0.238, 3.965], [c + 0.238, 3.965]]]
        sweep(q, [(0.004, -0.275), (0.0, -0.245), (-0.012, -0.226), (-0.018, -0.215), (-0.03, -0.215), (-0.034, -0.226), (-0.042, -0.228), (-0.046, R0)], D, g, True)
        for z in (4.20, 4.44, 4.685):
            bx(c - 0.24, c + 0.24, z - 0.010, z + 0.010, -0.275, -0.238, D, g)
        for x in (-0.088, 0.088):
            bx(c + x - 0.010, c + x + 0.010, 3.96, 4.87, -0.275, -0.242, D, g)
        verre((c - 0.26, c + 0.26, 3.93, 4.92), "verre_f2_porte", 0.61 + 0.2 * k, -0.262, rideau=1.0, store=0.0)
        sweep(arc(c, 4.60, 0.385, 0.365, 148, 32, 18), [(-0.045, R0), (-0.043, -0.205), (-0.03, -0.20), (-0.022, -0.185), (-0.006, -0.18), (0.002, -0.17), (0.014, -0.17), (0.018, R0)], D, g, caps=True)
        ac = lambda k_, dz: [(c + x * k_, z + dz) for x, z in ((-0.235, 5.125), (-0.17, 5.128), (-0.10, 5.155), (-0.045, 5.19), (0, 5.235), (0.045, 5.19), (0.10, 5.155), (0.17, 5.128), (0.235, 5.125))]
        sweep(ac(1, 0), [(-0.055, R0), (-0.052, -0.21), (-0.03, -0.195), (-0.02, -0.165), (-0.004, -0.14), (0.0, -0.13), (0.012, -0.13), (0.016, R0)], D, g, caps=True)
        slab(Polygon(np.r_[ac(0.85, -0.03), [[c + 0.17, 5.005], [c - 0.17, 5.005]]]), R0, -0.215, D, g)
        for x, z, w, h in ((-0.09, 5.05, 0.055, 0.014), (0.09, 5.05, 0.055, 0.014), (0, 5.09, 0.05, 0.03), (0, 5.035, 0.04, 0.016), (-0.045, 5.075, 0.035, 0.012), (0.045, 5.075, 0.035, 0.012)):
            slab(Polygon(arc(c + x, z, w, h, 0, 330, 11)), -0.216, -0.204, D, g)
        for e in (1, -1):
            a, b = sorted((c + e * 0.40, c + e * 0.205))
            mould(a, b, [(R0, 5.005), (-0.21, 5.01), (-0.20, 5.03), (-0.165, 5.045), (-0.155, 5.065), (-0.15, 5.075), (R0, 5.08)], D, g)
            slab(Polygon([(c + e * 0.315, 4.965), (c + e * 0.20, 4.97), (c + e * 0.31, 4.915)]), R0, -0.205, D, g)
            for i in range(3):
                slab(Polygon([(c + e * (0.265 + 0.028 * i), 4.655 - 0.028 * i), (c + e * (0.305 + 0.028 * i), 4.640 - 0.028 * i), (c + e * (0.285 + 0.028 * i), 4.625 - 0.028 * i)]), R0, -0.21, D, g)
        # Tablettes, losange, panneau en plate-bande, plinthe à pointes
        mould(c - 0.255, c + 0.255, [(R0, 3.905), (-0.20, 3.91), (-0.185, 3.92), (-0.175, 3.94), (-0.175, 3.955), (-0.235, 3.968)], D, g)
        mould(c - 0.315, c + 0.315, [(R0, 3.85), (-0.205, 3.855), (-0.19, 3.862), (-0.19, 3.87), (-0.225, 3.905)], D, g)
        slab(Polygon([(c - 0.205, 3.74), (c - 0.07, 3.795), (c + 0.07, 3.795), (c + 0.205, 3.74), (c + 0.07, 3.685), (c - 0.07, 3.685)]), R0, -0.185, D, g)
        for i in range(4):
            a = math.pi * (i / 4 + 0.125)
            slab(affinity.rotate(box(c - 0.075, 3.732, c + 0.075, 3.748), math.degrees(a) * 1, origin=(c, 3.74)).intersection(box(c - 0.09, 3.695, c + 0.09, 3.785)), -0.186, -0.176, D, g)
        mould(c - 0.315, c + 0.315, [(R0, 3.60), (-0.19, 3.605), (-0.185, 3.618), (-0.20, 3.625), (-0.20, 3.675), (-0.185, 3.68), (-0.19, 3.695), (R0, 3.71)], D, g)
        sweep([(c - 0.28, 3.24), (c + 0.28, 3.24), (c + 0.28, 3.59), (c - 0.28, 3.59)], [(0, R0), (0.004, -0.21), (0.02, -0.21), (0.028, -0.226), (0.04, R0 - 0.004)], D, g, True)
        ch = Polygon([(c - 0.215, 3.30), (c + 0.215, 3.30), (c + 0.215, 3.355), (c + 0.20, 3.37), (c + 0.20, 3.47), (c + 0.215, 3.485), (c + 0.215, 3.535), (c - 0.215, 3.535), (c - 0.215, 3.485), (c - 0.20, 3.47), (c - 0.20, 3.37), (c - 0.215, 3.355)])
        slab(ch, R0, -0.212, D, g)
        slab(ch.buffer(-0.014, join_style=2), -0.213, -0.20, D, g)
        mould(c - 0.31, c + 0.31, [(R0, 3.185), (-0.19, 3.19), (-0.18, 3.198), (-0.18, 3.205), (-0.225, 3.25)], D, g)
        bx(c - 0.345, c + 0.345, 2.915, 3.045, R0, -0.20, D, g)
        mould(c - 0.345, c + 0.345, [(-0.20, 3.04), (-0.188, 3.045), (-0.188, 3.058), (R0, 3.07)], D, g)
        nx, nz, dx, dz = 28, 5, 0.69 / 28, 0.026
        T_, U_ = [], []
        for i in range(nx):
            for j in range(nz):
                x, z = c - 0.345 + (i + 0.5) * dx, 2.916 + (j + 0.5) * dz
                q = np.array([[x - dx / 2, -0.1995, z], [x, -0.1995, z - dz / 2], [x + dx / 2, -0.1995, z], [x, -0.1995, z + dz / 2], [x, -0.188, z]])
                n = len(T_)
                T_ += q[[0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]].tolist()
        T_ = np.array(T_)
        M.add(D, T_, np.arange(len(T_)).reshape(-1, 3), T_[:, [0, 2]], g)

    deux(moitie)
    # Montant central à chapelet, battement et petite console
    slab(box(UC - 0.05, 5.92, UC + 0.05, 6.885), -0.20, -0.15, D, g)
    for i in range(19):
        lathe(UC, -0.158, [(0.003, 5.985 + 0.045 * i), (0.021, 5.995 + 0.045 * i), (0.024, 6.005 + 0.045 * i), (0.018, 6.018 + 0.045 * i), (0.003, 6.026 + 0.045 * i)], D, g, 8)
    m = lambda w, prof: mould(UC - w, UC + w, prof, D, g)
    m(0.065, [(-0.15, 5.915), (-0.12, 5.92), (-0.12, 5.945), (-0.135, 5.955), (-0.15, 5.965)])
    m(0.10, [(-0.10, 5.80), (-0.07, 5.815), (-0.06, 5.84), (-0.03, 5.85), (-0.02, 5.88), (0.0, 5.886), (0.0, 5.905), (-0.15, 5.92)])
    bx(UC - 0.05, UC + 0.05, 5.58, 5.80, -0.2, -0.115, D, g)
    m(0.058, [(-0.115, 5.70), (-0.095, 5.71), (-0.095, 5.725), (-0.115, 5.735)])
    m(0.07, [(-0.11, 5.50), (-0.085, 5.51), (-0.075, 5.53), (-0.075, 5.545), (-0.06, 5.555), (-0.06, 5.585), (-0.11, 5.60)])
    t = np.linspace(-0.5, 1.0, 8) * math.pi / 2
    m(0.057, [(-0.15 + 0.07 * math.cos(x) ** 0.8 if math.cos(x) > 0 else -0.15, 5.43 + 0.055 * math.sin(x)) for x in t] + [(-0.15, 5.50)])
    m(0.075, [(-0.16, 5.28), (-0.13, 5.285), (-0.13, 5.30), (-0.115, 5.31), (-0.115, 5.325), (-0.10, 5.335), (-0.10, 5.365), (-0.15, 5.38)])
    slab(box(UC - 0.05, 2.95, UC + 0.05, 5.40), -0.25, -0.165, D, g)
    slab(box(UC - 0.032, 3.08, UC + 0.032, 5.25), -0.166, -0.152, D, g)
    m(0.07, [(-0.165, 3.77), (-0.14, 3.775), (-0.13, 3.785), (-0.13, 3.805), (-0.145, 3.82), (-0.165, 3.835)])
    slab(box(UC - 0.057, 3.0, UC + 0.057, 3.775), -0.20, -0.145, D, g)
    m(0.06, [(-0.145, 3.62), (-0.13, 3.625), (-0.13, 3.64), (-0.145, 3.645)])
    m(0.07, [(-0.10, 2.86), (-0.10, 3.0), (-0.12, 3.015), (-0.12, 3.035), (-0.14, 3.05), (-0.145, 3.065)])
    # Serrure et poignée
    tube([[8.865, R0, 4.17], [8.865, R0 + 0.05, 4.155], [8.865, R0 + 0.055, 4.08], [8.865, R0 + 0.05, 4.03], [8.865, R0, 4.02]], 0.008, "f2_fonte", g, 6)
    slab(Polygon(arc(8.855, 3.955, 0.022, 0.03, 0, 330, 11)), R0, R0 + 0.008, "f2_fonte", g)
    # Interphone et serrure à gauche
    n32 = len(M.parts)
    slab(box(7.185, 3.965, 7.295, 4.42), R0, R0 + 0.022, D, g)
    slab(box(7.195, 3.83, 7.27, 3.95), R0, R0 + 0.012, D, g)
    moderne(n32)
    # Légère pente relevée sur la photo : l'ouvrage de bois descend de 1,2 cm par mètre vers la droite
    for p in M.parts[n0:]:
        k = p["P"][:, 2] < 6.9
        p["P"][k, 2] -= 0.012 * (p["P"][k, 0] - 8.2)
        if p["mat"] == D:
            p["uv"] = p["uv"] - np.c_[np.zeros(len(p["uv"])), np.where(k, 0.012 * (p["uv"][:, 0] - 8.2), 0)]
    # Panneau rond, sur la colonne de droite
    n32 = len(M.parts)
    t = arc(9.985, 5.145, 0.155, 0.155, 0, 360, 36)[:-1]
    slab(Polygon(t), 0.0, 0.006, "f2_panneau", "avant")
    p = M.parts[-1]
    for p in M.parts[-37:]:
        if p["mat"] == "f2_panneau":
            p["uv"] = np.c_[(p["P"][:, 0] - 9.985) / 0.31 + 0.5, (p["P"][:, 2] - 5.145) / 0.31 + 0.5]
    face(Polygon(t), 0.0, "f2_metal", "avant", back=True)
    # Plaque du numéro
    slab(box(6.55, 5.80, 6.715, 5.925), 0.0, 0.012)
    moderne(n32)


def masque(c, z, g, D):
    """Tête sculptée sous la console : crâne, nez, arcades, mâchoire."""
    n, m = 13, 15
    P = np.zeros((m, n, 3))
    for i, v in enumerate(np.linspace(0, 1, m)):
        for j, h in enumerate(np.linspace(-1, 1, n)):
            w = 0.082 * (0.86 + 0.14 * math.sin(math.pi * v)) * (1 if v > 0.25 else 0.75 + v)
            r = 0.052 * math.sqrt(max(0, 1 - h * h)) * math.sin(math.pi * (0.12 + 0.80 * v)) ** 0.6
            r += 0.020 * math.exp(-((h / 0.16) ** 2 + ((v - 0.48) / 0.14) ** 2))
            r -= 0.018 * math.exp(-(((abs(h) - 0.38) / 0.17) ** 2 + ((v - 0.60) / 0.08) ** 2))
            r += 0.012 * math.exp(-(((abs(h) - 0.40) / 0.25) ** 2 + ((v - 0.76) / 0.06) ** 2))
            r -= 0.016 * math.exp(-((h / 0.32) ** 2 + ((v - 0.24) / 0.05) ** 2))
            P[i, j] = c + w * h, -0.055 + r, z + 0.155 * v
    grid(P, D, g, (0, 1, 0), True)


# ---------------------------------------------------------------- balcons
BAL = {1: dict(c=4.885, z=7.355, pied=6.27, k=(3.29, 6.22)), 2: dict(c=8.785, z=10.735, pied=9.60, k=(7.17, 10.14)), 3: dict(c=4.885, z=14.165, pied=12.93, k=(3.29, 6.22))}
RD, DEMI, PER = 0.93, 1.75, 0.4075


def ventre(z):
    """Galbe du garde-corps : avancée de la ferronnerie selon la hauteur au-dessus de la dalle."""
    return np.interp(z, [0, 0.08, 0.12, 0.20, 0.30, 0.38, 0.46, 0.56, 0.66, 0.73, 1.0], [0, 0.005, 0.02, 0.065, 0.11, 0.128, 0.122, 0.08, 0.03, 0.0, 0.0])


def balcons():
    for k, b in BAL.items():
        c, z = b["c"], b["z"]
        u0, u1 = c - DEMI, c + DEMI
        zs = z - 0.245
        n0 = len(M.charts)
        # Dalle moulurée sur trois côtés, en légère pente vers la rue
        prof = [(-0.115, zs + 0.0), (-0.11, zs + 0.03), (-0.085, zs + 0.05), (-0.075, zs + 0.085), (-0.045, zs + 0.115), (-0.03, zs + 0.12), (-0.028, zs + 0.15), (-0.005, zs + 0.158), (0.0, zs + 0.17), (0.0, zs + 0.222), (-0.012, zs + 0.23)]
        P = np.stack([np.array([[u0 - d, 0.0, q], [u0 - d, RD + d, q], [u1 + d, RD + d, q], [u1 + d, 0.0, q]]) for d, q in prof])
        grid(P, CHART, "balcon", (0, 1, 0), px=150)
        i = 0.012
        grid([[[u0 + i, 0, z - 0.0], [u1 - i, 0, z]], [[u0 + i, RD - i, zs + 0.23], [u1 - i, RD - i, zs + 0.23]]], CHART, "balcon", (0, 0, 1), px=70)
        # Sous-face à caisson
        a, e, R = u0 + 0.115, u1 - 0.115, RD - 0.115
        f = 0.13
        for q in ([[a, 0], [e, 0], [e - f, f], [a + f, f]], [[e, 0], [e, R], [e - f, R - f], [e - f, f]], [[e, R], [a, R], [a + f, R - f], [e - f, R - f]], [[a, R], [a, 0], [a + f, f], [a + f, R - f]]):
            q = [[u, r, zs] for u, r in q]
            grid([[q[0], q[1]], [q[3], q[2]]], CHART, "balcon", (0, 0, -1), px=130)
        a, e, w = a + f, e - f, 0.03
        for q in ([[a, f], [e, f]], [[e, f], [e, R - f]], [[e, R - f], [a, R - f]], [[a, R - f], [a, f]]):
            q = np.array(q)
            m = np.array([(a + e) / 2, R / 2])
            grid([[[*q[0], zs], [*q[1], zs]], [[*(q[0] + np.sign(m - q[0]) * w), zs + 0.03], [*(q[1] + np.sign(m - q[1]) * w), zs + 0.03]]], CHART, "balcon", (0, 0, -1))
        grid([[[a + w, f + w, zs + 0.03], [e - w, f + w, zs + 0.03]], [[a + w, R - f - w, zs + 0.03], [e - w, R - f - w, zs + 0.03]]], CHART, "balcon", (0, 0, -1), px=130)
        # Consoles en volute
        for x in b["k"]:
            console(x, x + 0.26, zs, b["pied"])
        M.jumeaux.append(("balcon", n0, len(M.charts)))
        garde_corps_noeud(k, c, z)
    if E32:
        return
    # Jardinières accrochées, relevées sur les vues d'octobre 2025
    for k, L, mat in ((3, ((3.42, 0.52), (4.40, 0.46), (5.38, 0.46)), "f2_terre_cuite"), (2, ((8.47, 0.46), (9.14, 0.46)), "f2_terre_cuite"), (1, ((3.10, 0.52), (4.62, 0.52), (5.50, 0.52)), "f2_plastique")):
        z = BAL[k]["z"] + 0.73
        for i, (u, w) in enumerate(L):
            bac(u, w, RD - 0.02, z, mat)
            touffe(u, w, RD - 0.02 + 0.085, z + 0.155, 0.15 if k == 2 else (0.32 if k == 3 else 0.17), 7 * k + i)
    for u, w, z, r in ((1.27, 0.48, 14.95, 0.02), (1.76, 0.48, 14.95, 0.02), (7.78, 0.42, 14.95, 0.02), (9.02, 0.45, 14.95, 0.02)):
        bac(u, w, r - 0.09, z + 0.005, "f2_terre_cuite", 0.14)
        touffe(u, w, r - 0.03, z + 0.13, 0.2, int(u * 10))


def bac(u, w, r, z, mat, h=0.155):
    """Jardinière à bord évasé."""
    pr = [(-0.012, z), (0.012, z + h * 0.72), (0.022, z + h * 0.72), (0.026, z + h), (0.012, z + h), (0.006, z + h * 0.85)]
    P = np.stack([np.array([[u - d, r - d, q], [u - d, r + 0.17 + d, q], [u + w + d, r + 0.17 + d, q], [u + w + d, r - d, q], [u - d, r - d, q]]) for d, q in pr])
    grid(P, mat, "avant", (0, 1, 0), scale=0.6)
    grid([[[u, r, z], [u + w, r, z]], [[u, r + 0.17, z], [u + w, r + 0.17, z]]], mat, "avant", (0, 0, -1), scale=0.6)
    grid([[[u, r, z + h * 0.85], [u + w, r, z + h * 0.85]], [[u, r + 0.17, z + h * 0.85], [u + w, r + 0.17, z + h * 0.85]]], "f2_terreau", "avant", (0, 0, 1), scale=0.6)


def touffe(u, w, r, z, h, seed):
    """Plantes de jardinière : lames croisées à feuilles découpées (alpha)."""
    g = np.random.default_rng(seed)
    n = max(9, int(w / 0.035))
    for i in range(n):
        x, a, s, q = u + w * (i + 0.5) / n + g.normal(0, 0.02), g.uniform(-1.1, 1.1), g.uniform(0.45, 1.6) * h, g.uniform(-0.05, 0.05)
        d = np.array([math.cos(a), math.sin(a)]) * s * 0.6
        k = g.integers(0, 4) / 4
        P = np.array([[x - d[0], r + q - d[1], z - 0.05], [x + d[0], r + q + d[1], z - 0.05], [x + d[0] * 1.1, r + q + d[1] + g.uniform(0, 0.06), z + s], [x - d[0] * 1.1, r + q - d[1] + g.uniform(0, 0.06), z + s]])
        M.add("feuillage_f2", P, [[0, 1, 2], [0, 2, 3]], [[k, 0], [k + 0.25, 0], [k + 0.25, 1], [k, 1]], "avant")


def console(u0, u1, zt, zb):
    """Console de grès : tailloir, volute en façade, balayage concave jusqu'au cul-de-lampe."""
    H = zt - zb
    v = lambda t: zt - t * H
    pts = [(0.70, 0.0), (0.70, 0.045), (0.685, 0.055), (0.685, 0.10), (0.665, 0.115), (0.655, 0.15)]
    c, q = (0.60, 0.27), 0.095  # enroulement
    pts += [(c[0] + q * math.cos(a) * 1.02, c[1] - q * 1.25 * math.sin(a)) for a in np.radians(np.linspace(75, -88, 11))]
    for a in np.linspace(0, 1, 13)[1:]:  # balayage
        pts.append((0.58 - 0.42 * math.sin(a * math.pi / 2) ** 0.85, 0.40 + 0.39 * (1 - math.cos(a * math.pi / 2)) ** 0.85))
    pts += [(0.155, 0.80), (0.195, 0.815), (0.20, 0.855), (0.175, 0.875), (0.165, 0.92), (0.12, 0.945), (0.10, 0.99), (0.0, 1.0)]
    R = np.array([(r, v(t)) for r, t in pts])
    W = u1 - u0
    X = np.array([0, 0.03, 0.055, 0.10, 0.13, 0.16, 0.205, 0.23, 0.26]) / 0.26 * W + u0
    G = np.array([0, 0, -1, -1.0, 0, -1.0, -1, 0, 0]) * 0.014  # deux gorges sur le devant du balayage
    P = np.zeros((len(R), len(X), 3))
    for i, (r, z) in enumerate(R):
        t = (zt - z) / H
        w = 1.0 if 0.17 < t < 0.78 else 0.0
        P[i] = np.c_[X, r + G * w, np.full(len(X), z)]
    grid(P[::-1], CHART, "balcon", (0, 1, -0.5), px=150)
    for x in np.linspace(u0 + 0.035, u1 - 0.035, 8):  # rang de perles sous la volute
        slab(Polygon(arc(x, v(0.405), 0.010, 0.013, 0, 300, 6)), 0.55, 0.605, "f2_gres", "balcon")
    V = np.vstack([R, [[0, zb]], [[0, zt]]])
    for u, s in ((u0, -1), (u1, 1)):
        capface(V, u, s, CHART, "balcon")
        # Spirale en relief sur le flanc de la volute
        a = np.linspace(0, 2.2 * 2 * math.pi, 40)
        q = 0.012 + 0.088 * a / a[-1]
        tube(np.c_[np.full(40, u + s * 0.004), c[0] + q * np.cos(a + 1.2), v(c[1]) + q * np.sin(a + 1.2) * 1.15], 0, "f2_gres", "balcon", 4, flat=(0.008, 0.009))


def spirale(c, q0, q1, a0, a1, n):
    a = np.linspace(a0, a1, n)
    q = np.linspace(q0, q1, n)
    return np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a)]


def lisse(P, n):
    """Courbe de Catmull-Rom échantillonnée régulièrement."""
    from scipy.interpolate import splev, splprep

    P = np.asarray(P, "f8")
    t, _ = splprep(P.T, s=0, k=3)
    return np.array(splev(np.linspace(0, 1, n), t)).T


def motif():
    """Une travée de ferronnerie (x autour du milieu, h au-dessus de la dalle), relevée à 1 cm près sur la photo redressée."""
    L = []
    for s in (1, -1):
        # Grande volute basse : crosse, ventre rond, remontée au col
        sp = spirale((0.068, 0.262), 0.012, 0.050, 5.2, -1.9, 15)
        bas = np.array([[0.028, 0.205], [0.075, 0.140], [0.135, 0.150], [0.180, 0.205], [0.198, 0.285], [0.188, 0.360], [0.150, 0.415], [0.095, 0.445], [0.030, 0.455]])
        L.append((lisse(np.r_[sp, bas], 46) * [s, 1], 0.0062))
        # Volute haute : crosse contre le barreau, épaule, étranglement en S
        sh = spirale((0.128, 0.640), 0.010, 0.040, -1.2, 5.3, 13)
        ht = np.array([[0.158, 0.690], [0.105, 0.708], [0.045, 0.690], [0.010, 0.640], [0.012, 0.580], [0.045, 0.535], [0.075, 0.515], [0.072, 0.480], [0.040, 0.468], [0.012, 0.462]])
        L.append((lisse(np.r_[sh, ht], 42) * [s, 1], 0.0058))
        # Agrafes en X sur le barreau
        for z, d in ((0.572, 1), (0.515, -1)):
            a = np.array([[0.2037, z], [0.180, z + 0.008 * d], [0.160, z + 0.022 * d], [0.146, z + 0.016 * d], [0.152, z + 0.004 * d]])
            L.append((lisse(a, 9) * [s, 1], 0.0055))
        # Frise haute : crosses sous la main courante
        a = np.r_[spirale((0.150, 0.845), 0.008, 0.028, 4.4, -1.3, 10), [[0.186, 0.815], [0.2037, 0.775]]]
        L.append((lisse(a, 16) * [s, 1], 0.005))
        a = np.r_[spirale((0.052, 0.845), 0.008, 0.028, -1.2, 4.5, 10), [[0.016, 0.815], [0.0, 0.775]]]
        L.append((lisse(a, 16) * [s, 1], 0.005))
        # Petites arches du pied
        L.append((np.array([[s * (0.1019 + 0.052 * math.cos(t)), 0.012 + 0.078 * math.sin(t)] for t in np.linspace(0, math.pi, 9)]), 0.005))
    return L


def garde_corps():
    """Garde-corps complet autour de (0, 0, 0) = milieu de la dalle au nu du mur : partagé par les trois balcons."""
    F, g = "f2_fer", "fer"
    n0 = len(M.parts)
    D = RD - 0.045
    H = 4 * PER
    # Repère d'un pan : origine, direction, sortie ; le ventre pousse vers l'extérieur
    pans = [(np.array([-H, D]), np.array([1.0, 0]), np.array([0, 1.0]), 8, PER), (np.array([-H, D]), np.array([0, -1.0]), np.array([-1.0, 0]), 2, (D - 0.03) / 2), (np.array([H, D]), np.array([0, -1.0]), np.array([1.0, 0]), 2, (D - 0.03) / 2)]
    mo = motif()

    def pose(o, d, w, x, z):
        x, z = np.asarray(x, "f8"), np.asarray(z, "f8")
        q = o + np.multiply.outer(x, d) + np.multiply.outer(ventre(z), w)
        return np.c_[q, z]
    for o, d, w, n, per in pans:
        for i in range(n):
            for L, e in mo:
                tube(pose(o, d, w, (i + 0.5) * per + L[:, 0] * per / PER, L[:, 1]), 0, F, g, 4, flat=(0.0085, e * 0.8))
        zz = np.array([0.0, 0.10, 0.15, 0.22, 0.30, 0.38, 0.46, 0.56, 0.66, 0.735, 0.90])
        for i in range(n + 1):
            if i == 0 and d[0] == 0:
                continue
            tube(pose(o, d, w, np.full(len(zz), i * per), zz), 0.0062, F, g)
        for i in range(n):  # montants de la frise et du pied
            for a, b in ((0.755, 0.90), (0.0, 0.10)):
                tube(pose(o, d, w, np.full(2, (i + 0.5) * per), np.array([a, b])), 0.005, F, g)
    # Lisses et main courante
    for z, rr, wd in ((0.108, 0.012, 0.018), (0.742, 0.011, 0.02), (0.905, 0.011, 0.030)):
        v = ventre(np.array([z]))[0]
        q = np.array([[-H - v, 0.0], [-H - v, D + v], [H + v, D + v], [H + v, 0.0]])
        pr = [(-wd / 2 * 1.0, -rr), (wd / 2, -rr), (wd / 2 + 0.002, 0), (wd / 2, rr), (-wd / 2, rr), (-wd / 2, -rr)]
        P = np.stack([np.array([[x + (-e if j < 2 else e), y + (e if 0 < j < 3 else 0), z + h] for j, (x, y) in enumerate(q)]) for e, h in pr])
        grid(P, F, g, None, scale=0.8)
        p = M.parts[-1]
        f = p["P"][p["F"]]
        k = -np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        top = f[:, :, 2].min(1) > z + rr - 1e-4
        if k[top][:, 2].sum() < 0:
            p["F"] = p["F"][:, ::-1]
    # Boules d'angle
    for x in (-H, H):
        lathe(x, D, [(0.004, 0.915), (0.02, 0.922), (0.026, 0.94), (0.02, 0.958), (0.004, 0.966)], F, g, 8, -180, 180, 0.8)
    parts = M.parts[n0:]
    del M.parts[n0:]
    return parts


INST = []


def garde_corps_noeud(k, c, z):
    INST.append((f"f2_garde_corps_{k}", (c, 0.0, z - 0.012)))


# ---------------------------------------------------------------- store, toit
def store():
    g = "avant"
    a, b = 3.33, 6.58
    mould(a, b, [(0.04, 17.0), (0.10, 16.99), (0.15, 17.01), (0.17, 17.05), (0.16, 17.09), (0.10, 17.11), (0.04, 17.10)], "f2_pvc", g)
    grid([[[a + 0.03, 0.12, 17.07], [b - 0.03, 0.12, 17.07]], [[a + 0.03, 0.30, 16.99], [b - 0.03, 0.30, 16.99]]], "f2_toile", g, (0, 0.5, 1), scale=0.5)
    grid([[[a + 0.03, 0.12, 17.055], [b - 0.03, 0.12, 17.055]], [[a + 0.03, 0.30, 16.975], [b - 0.03, 0.30, 16.975]]], "f2_toile", g, (0, 0, -1), scale=0.5)
    mould(a + 0.02, b - 0.02, [(0.285, 16.965), (0.315, 16.965), (0.32, 16.985), (0.315, 17.01), (0.285, 17.01)], "f2_pvc", g)
    n = 96
    u = np.linspace(a + 0.03, b - 0.03, n + 1)
    fe = 0.17 + 0.035 * np.abs(np.sin((u - a) / 0.40 * math.pi)) ** 0.7
    w = 0.012 * np.sin((u - a) * 16)
    for s in (1, -1):
        grid([[[x, 0.312 + 0.4 * o + s * 0.001, 16.97 - f] for x, o, f in zip(u, w, fe)], [[x, 0.312 + s * 0.001, 16.97] for x in u]], "f2_toile", g, (0, s, 0), scale=0.5)
        M.parts[-1]["uv"][:, 1] = 0
    # Lanterne de bois peint au mur
    bx(6.12, 6.35, 16.02, 16.50, 0.05, 0.22, "f2_terre_cuite", g)
    grid([[[6.16, 0.223, 16.10], [6.31, 0.223, 16.10]], [[6.16, 0.223, 16.42], [6.31, 0.223, 16.42]]], "f2_lanterne", g, (0, 1, 0))
    slab(Polygon(arc(6.235, 16.50, 0.12, 0.10, 0, 180, 10)), 0.05, 0.22, "f2_terre_cuite", g)


def toit():
    g, S, Z = "toit", "f2_ardoise", "f2_zinc"
    p0, p1, p2 = (0.0, 18.335), (-3.75, 23.15), (-9.2, 19.75)
    c = 0.45
    # Chéneau de zinc derrière la corniche
    grid([[[0.0, 0.478, 18.36], [U1 + 0.02, 0.478, 18.36]], [[0.0, 0.42, 18.37], [U1 + 0.02, 0.42, 18.37]], [[0.0, 0.10, 18.30], [U1 + 0.02, 0.10, 18.30]], [[0.0, -0.03, 18.40], [U1 + 0.02, -0.03, 18.40]]], Z, g, (0, 0, 1), scale=2.4)
    a, b = 0.18, 10.72
    lu = [(cx - 0.62, cx + 0.62) for cx in LUC]
    pt = lambda t: (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
    Lg = math.dist(p0, p1)
    for n in range(1):
        hz = (20.2 - p0[1]) / (p1[1] - p0[1])
        xs = [a] + [x for q in lu for x in q] + [b]
        for i in range(0, len(xs), 2):
            grid([[[xs[i], *pt(0)], [xs[i + 1], *pt(0)]], [[xs[i], *pt(hz)], [xs[i + 1], *pt(hz)]]], S, g, (0, 1, 1), scale=2.64)
            M.parts[-1]["uv"][:, 0] += xs[i] / 2.64
        grid([[[a, *pt(hz)], [b, *pt(hz)]], [[a, *pt(1)], [b, *pt(1)]]], S, g, (0, 1, 1), scale=2.64)
        M.parts[-1]["uv"] += [a / 2.64, hz * Lg / 2.64]
    grid([[[a, *p1], [b + 0.2, *p1]], [[a, *p2], [b + 0.2, *p2]]], S, g, (0, -1, 1), scale=2.64)
    mould(a, b, [(p1[0] - 0.16, p1[1] - 0.08), (p1[0] - 0.03, p1[1] + 0.05), (p1[0] + 0.03, p1[1] + 0.05), (p1[0] + 0.13, p1[1] - 0.12)], Z, g, scale=2.4)
    # Rampant de droite : mur coupe-feu couvert de zinc, petit gâble en pied ; pignon d'enduit au-dessus du 3c
    nr = np.array([p1[1] - p0[1], -(p1[0] - p0[0])]) / Lg
    e = nr * 0.16
    for u0, u1 in ((10.70, 11.0),):
        A_, B_ = np.array(pt(0.05)), np.array(pt(1.0))
        q = [A_ - e, A_ + e, B_ + e, B_ - e]
        for u, s in ((u0, -1), (u1, 1)):
            capface(np.array(q), u, s, "f2_crepi", g)
        grid([[[u0 - 0.04, *(A_ + e)], [u1 + 0.04, *(A_ + e)]], [[u0 - 0.04, *(B_ + e)], [u1 + 0.04, *(B_ + e)]]], Z, g, (0, 1, 1), scale=2.4)
        for u, s in ((u0 - 0.04, -1), (u1 + 0.04, 1)):
            grid([[[u, *(A_ + e * 0.6)], [u, *(B_ + e * 0.6)]], [[u, *(A_ + e)], [u, *(B_ + e)]]], Z, g, (s, 0, 0), scale=2.4)
        w = np.array([(0.0, 16.0), (0.0, 18.35), p1, p2, (-9.2, 16.0)])
        capface(w, U1 + 0.0, 1, "f2_crepi", g)
        # Gâble : petit pignon de grès à deux versants
        c_, z0 = 10.86, 18.36
        pg = Polygon([(c_ - 0.20, z0), (c_ + 0.20, z0), (c_ + 0.20, z0 + 0.22), (c_, z0 + 0.42), (c_ - 0.20, z0 + 0.22)])
        slab(pg, -0.42, 0.13, "f2_gres", g, scale=3.0)
        for s in (1, -1):
            grid([[[c_, 0.17, z0 + 0.45], [c_ + s * 0.27, 0.17, z0 + 0.18]], [[c_, -0.45, z0 + 0.45], [c_ + s * 0.27, -0.45, z0 + 0.18]]], Z, g, (s, 0, 1), scale=2.4)
            slab(Polygon([(c_, z0 + 0.45), (c_ + s * 0.27, z0 + 0.18), (c_ + s * 0.25, z0 + 0.155), (c_, z0 + 0.405)]), -0.45, 0.17, Z, g, scale=2.4)
    # Souche de brique au faîte, contre le n° 1, d'après le LiDAR
    bx(0.12, 0.58, 20.5, 25.4, -5.45, -3.95, "f2_crepi", g, 1.28)
    bx(0.07, 0.63, 25.4, 25.52, -5.5, -3.9, "f2_crepi", g, 1.28)
    for i in range(3):
        lathe(0.35, -5.15 + 0.45 * i, [(0.10, 25.5), (0.085, 25.85)], "f2_terre_cuite", g, 10, -180, 180)
    for cx in LUC:
        lucarne(cx)
    # Corps arrière simple
    capface(np.array([(0.0, 10.0), (0.0, 18.3), p1, p2, (-9.2, 10.0)]), 0.02, -1, "f2_crepi", g)
    grid([[[0.02, -9.2, 3.0], [U1, -9.2, 3.0]], [[0.02, -9.2, 19.75], [U1, -9.2, 19.75]]], "f2_crepi", g, (0, -1, 0), scale=1.28)


LUC = (1.735, 4.90, 8.80)


def lucarne(c):
    """Lucarne à fronton cintré : piédroits à chapiteau, entablement, tympan, joues et toit de zinc."""
    g, Z = "toit", "f2_zinc"
    rf, zb, zl = -0.20, 18.40, 19.86
    w0, w1 = 0.435, 0.615
    dos = lambda z: -(z - 18.335) / 1.284
    for s in (1, -1):
        a, b = sorted((c + s * w0, c + s * w1))
        bx(a, b, zb, zl, rf - 0.25, rf, CHART, "lucarne")
        bx(a + 0.02, b - 0.02, zb + 0.15, zl - 0.28, rf - 0.01, rf + 0.025, CHART, "lucarne")
        # chapiteau à feuille
        P = np.array([[[x, rf + 0.02 + 0.055 * math.sin(math.pi * k) * (0.35 + 0.65 * v) , zl - 0.24 + 0.22 * v] for x, k in zip(np.linspace(a, b, 7), np.linspace(0.05, 0.95, 7))] for v in np.linspace(0, 1, 6)])
        grid(P, CHART, "lucarne", (0, 1, 0), True)
        x = c + s * w1
        z1 = 20.02
        grid([[[x, rf - 0.2, zb], [x, dos(zb) - 0.02, zb]], [[x, rf - 0.2, z1], [x, dos(z1), z1]]], "f2_ardoise", g, (s, 0, 0), scale=2.64)
    fr = [(rf + 0.0, zl - 0.02), (rf + 0.05, zl - 0.01), (rf + 0.055, zl + 0.05), (rf + 0.075, zl + 0.06), (rf + 0.08, zl + 0.10), (rf + 0.12, zl + 0.13), (rf + 0.17, zl + 0.15), (rf + 0.18, zl + 0.19), (rf + 0.0, zl + 0.20)]
    mould(c - 0.70, c + 0.70, fr, CHART, "lucarne")
    R = (0.70 ** 2 + 0.27 ** 2) / (2 * 0.27)
    zc = zl + 0.18 + 0.27 - R
    al = math.degrees(math.asin(0.70 / R))
    p = arc(c, zc, R, R, 90 + al, 90 - al, 14)
    slab(Polygon(np.r_[p, [[c + 0.70, zl + 0.18], [c - 0.70, zl + 0.18]]]), rf - 0.1, rf + 0.05, CHART, "lucarne")
    sweep(p, [(-0.10, rf + 0.05), (-0.09, rf + 0.08), (-0.06, rf + 0.10), (-0.05, rf + 0.14), (-0.015, rf + 0.18), (0, rf + 0.19), (0.012, rf + 0.19)], CHART, "lucarne", caps=True)
    for x, z, w, h in ((0, 0.10, 0.07, 0.05), (-0.11, 0.075, 0.08, 0.028), (0.11, 0.075, 0.08, 0.028)):
        slab(Polygon(arc(c + x, zl + 0.19 + z, w, h, 0, 330, 11)), rf + 0.04, rf + 0.075, CHART, "lucarne")
    grid(np.stack([[[u, q, z + 0.014] for u, z in p] for q in (rf + 0.20, -1.72)]), Z, g, (0, 0, 1), True, scale=2.4)
    # Côtés de l'entablement jusqu'au toit
    for s in (1, -1):
        x = c + s * 0.695
        grid([[[x, rf, zl + 0.0], [x, dos(zl), zl]], [[x, rf, zl + 0.19], [x, dos(zl + 0.19), zl + 0.19]]], Z, g, (s, 0, 0), scale=2.4)
        grid([[[c + s * w1, rf, zl], [x, rf, zl]], [[c + s * w1, dos(zl), zl], [x, dos(zl), zl]]], Z, g, (0, 0, -1), scale=2.4)
    for a, b in ((c - w0, c + w0),):
        fenetre(a, b, zb + 0.10, zl, 19.42, (c * 0.37) % 1, coffre=False)
        for q in range(-12, 0):  # la menuiserie de lucarne recule avec elle
            pass
    grid([[[c - w0, rf + 0.05, zb + 0.10], [c + w0, rf + 0.05, zb + 0.10]], [[c - w0, rf - 0.25, zb + 0.13], [c + w0, rf - 0.25, zb + 0.13]]], Z, g, (0, 0, 1), scale=2.4)
    grid([[[c - w1, rf + 0.05, zb - 0.1], [c + w1, rf + 0.05, zb - 0.1]], [[c - w1, rf + 0.05, zb + 0.10], [c + w1, rf + 0.05, zb + 0.10]]], Z, g, (0, 1, 0), scale=2.4)


def menuiseries():
    """État relevé le 3 octobre 2025."""
    s = iter(np.random.default_rng(72).permutation(40) / 40)
    for a, b in OA + OB:
        fenetre(a, b, 4.70, 6.80, 6.13, next(s), coffre=False)
        persiennes(a, b, 4.70, 6.80)
    fenetre(*OA[0], 8.11, 10.10, 9.30, next(s), store=1.95)
    for a, b in OB:
        fenetre(a, b, 7.40, 10.10, 9.28, next(s), True, 0.14)
    for (a, b), q in zip(OC, (0.62, 0.50)):
        fenetre(a, b, 8.11, 10.10, 9.31, next(s), store=q)
    for a, b in OA + OB:
        fenetre(a, b, 11.47, 13.30, 12.58, next(s), store=0.09)
    for (a, b), q in zip(OC, (0.09, 0.55)):
        fenetre(a, b, 10.76, 13.30, 12.55, next(s), True, q)
    fenetre(*OA[0], 14.95, 16.68, 15.95, next(s), store=0.15)
    for a, b in OB:
        fenetre(a, b, 14.20, 16.68, 15.95, next(s), True, 0.12)
    for (a, b), q in zip(OC, (0.20, 0.30)):
        fenetre(a, b, 14.95, 16.68, 15.95, next(s), store=q)


def glisse(u, z):
    """Le LiDAR place toutes les baies 5 cm plus à gauche que la vue de référence ; chaînes, pilastres et porte ne bougent pas."""
    haut = np.interp(u, [0, 0.60, 0.80, 10.32, 10.55, 11], [0, 0.60, 0.75, 10.27, 10.55, 11])
    bas = np.interp(u, [0, 0.60, 0.80, 6.48, 6.80, 11], [0, 0.60, 0.75, 6.43, 6.80, 11])
    return np.where((z > 7.36) & np.logical_not((u > 6.78) & (z < 7.66)), haut, bas)


def construire():
    murs()
    porte()
    balcons()
    n32 = len(M.parts)
    store()
    moderne(n32)
    menuiseries()
    if E32:  # persiennes repliées à tous les étages, avant les volets roulants
        for z0, z1, L in ((8.11, 10.10, OA[:1] + OC), (7.40, 10.10, OB), (11.47, 13.30, OA + OB), (10.76, 13.30, OC), (14.95, 16.68, OA[:1] + OC), (14.20, 16.68, OB)):
            for a, b in L:
                persiennes(a, b, z0, z1)
    for p in M.parts:
        P = p["P"]
        d = glisse(P[:, 0], P[:, 2]) - P[:, 0]
        if p["mat"] in (FRONT, DOOR):
            p["uv"][:, 0] += d
        P[:, 0] += d
    for c in M.charts:
        G = c[3][0]
        G[..., 0] = glisse(G[..., 0], G[..., 2])
    for g in GLASS:
        for q in g[1]:
            q[0] = float(glisse(q[0], q[2]))
    for i, (a, (c, r, z)) in enumerate(INST):
        INST[i] = (a, (float(glisse(c, z + 0.5)), r, z))
    n = len(M.parts)
    v = len(GLASS)
    toit()
    # Les lucarnes portent leur menuiserie en avant du mur : on la décale à leur nu
    for p in M.parts[n:]:
        if p["grp"] == "menuiserie":
            p["P"][:, 1] += -0.12
            p["grp"] = "toit"
    for i in range(v, len(GLASS)):
        for q in GLASS[i][1]:
            q[1] += -0.12


# ---------------------------------------------------------------- texture : cuisson depuis les panoramas
# Vues retenues, la première sert de référence (lumière et place). Domaine utile de chacune : (u0, u1, z0, z1), le reste est caché par l'arbuste.
VUES = {
    "07899253": [(6.4, 11, 2.6, 19), (-1, 11, 9.6, 19)],
    "752907c4": [(6.4, 11, 2.6, 19), (-1, 11, 9.9, 19)],
    "291e9446": [(5.0, 11, 2.6, 19), (2.4, 11, 7.5, 19), (0.8, 11, 11.8, 19)],
    "080a9db0": [(5.2, 11, 2.6, 19), (2.4, 11, 7.6, 19), (0.8, 11, 11.8, 19)],
    "10dd5118": [(6.6, 11, 2.6, 19), (6.2, 11, 7, 19), (4.5, 11, 13.6, 19)],
    "24d08469": [(2.6, 11, 3.75, 19), (4.0, 11, 2.6, 19), (1.0, 11, 7.9, 19), (0.3, 11, 10.5, 19), (0.2, 11, 3.7, 5.0)],
    "1685d710": [(4.2, 11, 2.6, 19), (0.7, 11, 9.4, 19), (0.25, 11, 3.85, 4.95), (2.3, 11, 3.85, 5.1)],
    "a52797b4": [(4.4, 11, 2.6, 19), (0.7, 11, 9.4, 19), (0.45, 11, 3.85, 4.95), (2.3, 11, 3.85, 5.1)],
    "c7122661": [(2.45, 11, 3.7, 6.0), (4.4, 11, 2.6, 19), (1.0, 11, 7.4, 19), (0.55, 11, 3.7, 4.7), (1.0, 3.0, 6.45, 7.3)],
    "850ba745": [(6.6, 11, 7.5, 19), (-1, 11, 13.2, 19)],
}
# Vues qui servent seulement à trouver la place moyenne, les poses variant de quelques centimètres d'une vue à l'autre
TEMOINS = {"76235c9b": [(6.6, 11, 7.5, 19), (3.0, 11, 10.8, 19)], "8bc81e45": [(6.8, 11, 7.5, 19), (-1, 11, 11.8, 19)], "db42972c": [(6.4, 11, 2.6, 19), (-1, 11, 10.8, 19)], "34371cfa": [(6.4, 11, 2.6, 19), (-1, 11, 10.8, 19)], "5bce6c51": [(4.8, 11, 2.6, 19), (1.0, 11, 8.6, 19)]}


def pid(s):
    return next(i for i in poses() if i.startswith(s))


def world(P):
    return loc(P)


def tri_soup(grps, sauf=()):
    V, F, n = [], [], 0
    for p in M.parts:
        if p["grp"] in grps and p["mat"] not in sauf:
            V.append(p["P"])
            F.append(p["F"] + n)
            n += len(p["P"])
    return np.vstack(V), np.vstack(F)


def arbre(V, F):
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(V.tolist(), F.tolist())


def profondeur(box_, px, grps):
    """Carte des reculs (r) de la première surface vue de front, à px points par mètre."""
    import bpy  # noqa: F401 (donne mathutils)
    from mathutils import Vector

    (u0, u1), (z0, z1) = box_
    w, h = round((u1 - u0) * px), round((z1 - z0) * px)
    t = arbre(*tri_soup(grps, ("f2_noir", "f2_fer", "f2_zinc")))
    D = np.full((h, w), np.nan, "f4")
    d = Vector((0, -1, 0))
    for i in range(h):
        z = z1 - (i + 0.5) / px
        for j in range(w):
            q = t.ray_cast(Vector((u0 + (j + 0.5) / px, 3, z)), d, 4)[0]
            if q is not None:
                D[i, j] = q[1]
    return D


def comble(D):
    from scipy.ndimage import distance_transform_edt

    k = np.isnan(D)
    i = distance_transform_edt(k, return_distances=False, return_indices=True)
    return D[tuple(i)]


def nappe(box_, px, D):
    (u0, u1), (z0, z1) = box_
    w, h = round((u1 - u0) * px), round((z1 - z0) * px)
    u, z = np.meshgrid(u0 + (np.arange(w) + 0.5) / px, z1 - (np.arange(h) + 0.5) / px)
    return np.dstack([u, cv2.resize(D, (w, h), interpolation=cv2.INTER_NEAREST), z]).astype("f4")


def range_atlas():
    """Place chaque morceau dans l'atlas des reliefs (rangées) ; rend la hauteur et les boîtes en points."""
    S = [(min(CW - 8, max(3, round(c[0] * c[2]))), max(3, round(c[1] * c[2]))) for c in M.charts]
    o = sorted(range(len(S)), key=lambda i: -S[i][1])
    x = y = hh = 0
    B_ = [None] * len(S)
    for i in o:
        w, h = S[i]
        if x + w + 6 > CW:
            x, y, hh = 0, y + hh, 0
        B_[i] = (x + 3, y + 3, w, h)
        x += w + 6
        hh = max(hh, h + 6)
    return y + hh, B_


def points_atlas(H, B_):
    """Position 3D et normale de chaque point de l'atlas des reliefs."""
    P, Nn, ID = np.zeros((H, CW, 3), "f4"), np.zeros((H, CW, 3), "f4"), np.full((H, CW), -1, "i4")
    sg = {}
    for p in M.parts:  # sens réel des faces
        if p["chart"] is not None:
            a = p["P"][p["F"]]
            sg.setdefault(p["chart"], np.zeros(3))
            sg[p["chart"]] = -np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    for i, ((x, y, w, h), c) in enumerate(zip(B_, M.charts)):
        G, s, t = c[3][:3]
        X = np.clip((np.arange(-3, w + 3) + 0.5) / w, 0, 1)
        Y = np.clip(1 - (np.arange(-3, h + 3) + 0.5) / h, 0, 1)
        js, jt = np.clip(np.searchsorted(s, X, "right") - 1, 0, len(s) - 2), np.clip(np.searchsorted(t, Y, "right") - 1, 0, len(t) - 2)
        fs, ft = (X - s[js]) / np.maximum(s[js + 1] - s[js], 1e-9), (Y - t[jt]) / np.maximum(t[jt + 1] - t[jt], 1e-9)
        a, b, c_, d = (G[np.ix_(jt + k, js + l)] for k, l in ((0, 0), (0, 1), (1, 0), (1, 1)))
        fs, ft = fs[None, :, None], ft[:, None, None]
        q = (a * (1 - fs) + b * fs) * (1 - ft) + (c_ * (1 - fs) + d * fs) * ft
        n = -np.cross(b - a + d - c_, c_ - a + d - b)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        if (sg[i].sum(0) @ n.reshape(-1, 3).sum(0)) < 0 if len(c[3]) == 3 else (np.asarray(c[3][3]) @ n.reshape(-1, 3).sum(0)) < 0:
            n = -n
        r = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]
        P[r], Nn[r], ID[r] = q, n, i
    return P, Nn, ID


def mandataires():
    """Garde-corps, plantes et store : pleins, pour ne pas laisser leur image sur le mur."""
    V, F = [], []
    for k, b in BAL.items():
        u0, u1, z0, z1 = b["c"] - 0.05 - DEMI - 0.08, b["c"] - 0.05 + DEMI + 0.08, b["z"] - 0.02, b["z"] + (1.75 if k == 3 else 1.12)
        q = [(u0, 0, z0), (u0, 1.1, z0), (u1, 1.1, z0), (u1, 0, z0)]
        n = len(V)
        V += q + [(x, y, z1) for x, y, _ in q]
        F += [(n + i, n + i + 1, n + i + 5) for i in range(3)] + [(n + i, n + i + 5, n + i + 4) for i in range(3)]
    return np.array(V, "f8"), np.array(F, "i4")


def visible(P, Nn, c, t, pas):
    """Part visible depuis c (repère u, r, z), calculée tous les `pas` points."""
    import bpy  # noqa: F401 (donne mathutils)
    from mathutils import Vector

    h, w = P.shape[:2]
    p, n = P[pas // 2::pas, pas // 2::pas], Nn if Nn.ndim == 1 else Nn[pas // 2::pas, pas // 2::pas]
    n = np.broadcast_to(n, p.shape)
    d = np.asarray(c) - p
    L = np.linalg.norm(d, axis=-1)
    d = d / L[..., None]
    cs = (d * n).sum(-1)
    out = np.zeros(p.shape[:2], "f4")
    o = p + n * 0.012 + d * 0.012
    for i, j in zip(*np.nonzero(cs > 0.08)):
        if t.ray_cast(Vector(o[i, j].tolist()), Vector(d[i, j].tolist()), float(L[i, j]))[0] is None:
            out[i, j] = cs[i, j] ** 1.5 / L[i, j] * 6
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR if Nn.ndim == 1 else cv2.INTER_NEAREST)


def domaine(s, P):
    k = np.zeros(P.shape[:2], "f4")
    for a, b, c, d in {**VUES, **TEMOINS}[s]:
        k = np.maximum(k, ((P[..., 0] > a) & (P[..., 0] < b) & (P[..., 2] > c) & (P[..., 2] < d)).astype("f4"))
    return k


def cherche(im, w, ref, px):
    """Homographie (repère u, z de l'orthophoto) qui cale une vue sur la référence, aux endroits vus des deux."""
    f = 24 / px
    size = (round(ref.shape[1] * f), round(ref.shape[0] * f))
    k = cv2.erode(cv2.resize((w > 0).astype("f4"), size, interpolation=cv2.INTER_AREA), np.ones((3, 3)))

    def prep(x):
        y = np.log(cv2.resize(x, size, interpolation=cv2.INTER_AREA).mean(-1) + 0.01).astype("f4")
        return cv2.GaussianBlur(np.hypot(cv2.Sobel(y, 5, 1, 0), cv2.Sobel(y, 5, 0, 1)), (0, 0), 1.0)
    try:
        cc, H = cv2.findTransformECC(prep(ref), prep(im), np.eye(3, dtype="f4"), cv2.MOTION_HOMOGRAPHY, (3, 100, 1e-6), (k > 0.95).astype("u1"), 5)
    except cv2.error:
        return np.eye(3), None
    q = np.float32([[[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]])
    mv = np.abs(cv2.perspectiveTransform(q, H) - q).max() / 24
    S = np.diag([f, f, 1.0])
    return (np.linalg.inv(S) @ H @ S, mv) if mv < 0.9 else (np.eye(3), mv)


def decale(P, H):
    """Applique au point (u, r, z) le recalage trouvé dans le plan du mur."""
    x, y = (P[..., 0] - FU[0]) * FPX, (FZ[1] - P[..., 2]) * FPX
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    # Écart restant entre la photo et le LiDAR, lu baie par baie sur l'orthophoto
    from scipy.interpolate import RegularGridInterpolator as RG

    cor = RG(((1.7, 4.9, 8.75), (5.7, 9.1, 12.4, 15.8)), np.array([[0.0, 0.02, 0.045, 0.05], [-0.02, -0.012, 0.035, 0.05], [0.0, 0.045, 0.05, 0.05]]), bounds_error=False, fill_value=None)
    x = x + cor(np.stack([np.clip(P[..., 0], 1.7, 8.75), np.clip(P[..., 2], 5.7, 15.8)], -1)) * FPX * (np.abs(H - np.eye(3)).sum() > 1e-9) * np.interp(P[..., 0], [0.3, 0.9, 10.2, 10.6], [0, 1, 1, 0])
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    X, Y = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d
    return np.dstack([FU[0] + X / FPX, P[..., 1], FZ[1] - Y / FPX])


def prise(im, pose, P):
    """Couleurs 8 bits du panorama aux points P, par bandes pour la mémoire."""
    out = np.empty(P.shape, "u1")
    for i in range(0, len(P), 512):
        out[i:i + 512] = sample(im, (world(P[i:i + 512]) - np.asarray(pose["c"])) @ np.asarray(pose["R"]).T)
    return out


def fond(ims, ws, gains, px, plage=8):
    """Assemble les vues : une seule par plage, choisie nette et d'accord avec la médiane, fondu multi-bandes."""
    from projection import _pyr

    s = min(1.0, 20 / px)
    lo = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    low = np.array([np.log(lo(linear(i)) * g + 0.02) for i, g in zip(ims, gains)])
    lw = np.array([lo(w.astype("f4")) for w in ws]) + 1e-9
    med = np.empty(low.shape[1:], "f4")
    for ch in range(3):
        o = np.argsort(low[..., ch], 0)
        cw = np.cumsum(np.take_along_axis(np.sqrt(lw), o, 0), 0)
        m = (cw >= cw[-1] / 2).argmax(0)
        med[..., ch] = np.take_along_axis(np.take_along_axis(low[..., ch], o, 0), m[None], 0)[0]
    e = np.array([cv2.GaussianBlur(np.abs(q - med).max(-1), (0, 0), 2.5) for q in low])
    sc = lw * np.exp(-((e / 0.25) ** 2))
    sm = np.array([cv2.GaussianBlur(q, (0, 0), plage) for q in sc]) * (lw > lw.max() * 0.02) + 1e-12 * lw
    k = sm.argmax(0)
    h, w = ims[0].shape[:2]
    h, w = ims[0].shape[:2]
    n = max(1, min(5, int(math.log2(min(w, h))) - 2))
    # Hors du domaine de sa vue, une image prend la médiane : rien de caché ne bave au raccord.
    M_ = cv2.resize(np.exp(med) - 0.02, (w, h), interpolation=cv2.INTER_LINEAR)
    acc, tot = [0] * (n + 1), [1e-6] * (n + 1)
    for j in range(len(ims)):  # fondu multi-bandes, une vue à la fois pour la mémoire
        if not (k == j).any():
            continue
        g = np.where((ws[j] > 1e-6)[..., None], linear(ims[j]) * gains[j].astype("f4"), M_)
        q = _pyr(cv2.resize((k == j).astype("f4"), (w, h), interpolation=cv2.INTER_LINEAR), n)
        g = _pyr(g, n)
        for i in range(n + 1):
            b = g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1]) if i < n else g[n]
            acc[i] = acc[i] + b * q[i][..., None]
            tot[i] = tot[i] + q[i]
    out = acc[n] / tot[n][..., None]
    for i in range(n - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=acc[i].shape[1::-1]) + acc[i] / tot[i][..., None]
    out = np.clip(out, 0, None)
    return out, lw.max(0), k


def cuisson():
    """Orthophotos de la façade et de la porte, atlas des reliefs, en lumière linéaire. Résultat gardé dans data/work/f2."""
    TMP.mkdir(parents=True, exist_ok=True)
    Df = comble(profondeur((FU, FZ), 60, ("mur",)))
    Dd = comble(profondeur((DU, DZ), 100, ("porte", "mur")))
    Pf, Pd = nappe((FU, FZ), FPX, Df), nappe((DU, DZ), DPX, Dd)
    H, B_ = range_atlas()
    Pc, Nc, ID = points_atlas(H, B_)
    V, F = tri_soup(("mur", "balcon", "porte"), ("f2_noir",))
    V2, F2 = tri_soup(("avant",), ("feuillage_f2", "f2_fonte"))
    V3, F3 = mandataires()
    t = arbre(np.vstack([V, V2, V3]), np.vstack([F, F2 + len(V), F3 + len(V) + len(V2)]))
    # Les faces du balcon lui-même ne sont pas cachées par le garde-corps
    tb = arbre(np.vstack([V, V2]), np.vstack([F, F2 + len(V)]))
    balc = np.array([False] * len(M.charts))
    for p in M.parts:
        if p["chart"] is not None and p["grp"] in ("balcon", "lucarne"):
            balc[p["chart"]] = True
    kb = np.where(ID >= 0, balc[np.maximum(ID, 0)], False)
    f0 = np.array([0, 1.0, 0], "f4")
    ims, ws, gains, ref = {"f": [], "d": [], "c": []}, {"f": [], "d": [], "c": []}, [], None
    small = cv2.resize(Pf, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_NEAREST)
    S = np.diag([3, 3, 1.0])
    Hs, moy, VF = {}, [], {}
    for s in (*VUES, *TEMOINS):
        i = pid(s)
        pose, im = poses()[i], pano(dict(id=i, hd=poses()[i]["hd"]))
        d = np.asarray(pose["c"])[:2] - A
        c = np.array([d @ T, d @ N, pose["c"][2]])
        wf = visible(Pf, f0, c, t, 6) * domaine(s, Pf)
        w3 = cv2.resize(wf, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        low = linear(prise(im, pose, small))
        if ref is None:
            ref, wr, H_, mv = low, w3, np.eye(3), 0
        else:
            H_, mv = cherche(low, w3 * (wr > 0), ref, FPX / 3)
            H_ = S @ H_ @ np.linalg.inv(S)
        low = linear(prise(im, pose, decale(small, H_)))
        k = (w3 > 0) & (wr > 0) & (low.min(-1) > 0.004) & (low.max(-1) < 0.9)
        g = np.median(ref[k] / low[k], axis=0)
        Hs[s], VF[s] = H_, (c, wf.astype("f2"), g)
        if mv is not None and mv < 0.35 and s not in ("1685d710", "a52797b4", "c7122661"):
            moy.append(H_)
        print(s, "décalage", None if mv is None else round(float(mv), 3), "gain", g.round(2), flush=True)
        del im
    # Place vraie = moyenne des vues : on y ramène la référence, donc toutes les autres
    q = np.float32([[[x, y]] for x in np.linspace(0, Pf.shape[1], 7) for y in np.linspace(0, Pf.shape[0], 9)])
    m = np.mean([cv2.perspectiveTransform(q, H.astype("f8")) for H in moy], 0)
    Gm = np.linalg.inv(cv2.findHomography(q, m.astype("f4"))[0])
    print("place moyenne sur", len(moy), "vues ; référence déplacée de", np.round(np.array([m[0, 0] - q[0, 0], m[-1, 0] - q[-1, 0]]) / FPX, 3))
    for s in VUES:
        i = pid(s)
        pose, im = poses()[i], pano(dict(id=i, hd=poses()[i]["hd"]))
        c, wf, g = VF[s]
        H_ = Hs[s] @ Gm
        gains.append(g)
        ims["f"].append(prise(im, pose, decale(Pf, H_)))
        ws["f"].append(wf)
        ims["d"].append(prise(im, pose, decale(Pd, H_)))
        ws["d"].append((visible(Pd, f0, c, tb, 8) ** 2).astype("f2") * (domaine(s, Pd) > 0))
        ims["c"].append(prise(im, pose, decale(Pc, H_)))
        w1, w2 = visible(Pc, Nc, c, t, 4), visible(Pc, Nc, c, tb, 4)
        ws["c"].append(np.where(kb, w2, w1) * domaine(s, np.dstack([Pc[..., 0], Pc[..., 1], np.where(kb, Pc[..., 2] + 0.4, Pc[..., 2])])))
        del im
    del VF
    f, cf, kf = fond(ims.pop("f"), ws.pop("f"), gains, FPX)
    d, cd, _ = fond(ims["d"], ws["d"], gains, DPX, 14)
    np.savez(TMP / "face.npz", f=f.astype("f2"), cf=cf, kf=kf, d=d.astype("f2"), cd=cd, Df=Df)
    # Reliefs : chaque morceau à part
    C, W_ = np.zeros((H, CW, 3), "f4"), np.zeros((H, CW), "f4")
    for i, (x, y, w, h) in enumerate(B_):
        r = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]
        a, b = [q[r] for q in ims["c"]], [q[r] for q in ws["c"]]
        o = [j for j in range(len(a)) if b[j].max() > 1e-4]
        if not o:
            continue
        if min(w, h) < 40:
            j = max(o, key=lambda j: b[j].mean())
            if w > 250:  # longue moulure : la meilleure vue par tronçon
                q = np.array([cv2.blur(b[j], (61, 61)) for j in o]).argmax(0)
                q = np.array([cv2.GaussianBlur((q == k_).astype("f4"), (0, 0), 6) for k_ in range(len(o))])
                C[r] = sum(linear(a[j]) * gains[j] * v[..., None] for j, v in zip(o, q)) / q.sum(0)[..., None]
                W_[r] = np.max([b[j] for j in o], 0)
            else:
                C[r], W_[r] = linear(a[j]) * gains[j], b[j]
        else:
            C[r], W_[r], _ = (lambda z: (z[0], np.max([b[j] for j in o], 0), 0))(fond([a[j] for j in o], [b[j] for j in o], [gains[j] for j in o], 60, 4))
    np.savez(TMP / "reliefs.npz", C=C.astype("f2"), W=W_, ID=ID, P=Pc.astype("f4"), N=Nc.astype("f2"))
    cv2.imwrite(str(TMP / "facade_brute.png"), srgb(f * 2.2))
    cv2.imwrite(str(TMP / "porte_brute.png"), srgb(d * 2.5))
    cv2.imwrite(str(TMP / "reliefs_bruts.png"), srgb(C * 2.2))
    cv2.imwrite(str(TMP / "vu.png"), (np.clip(cf / 0.3, 0, 1) * 255).astype("u1"))


# ---------------------------------------------------------------- finitions : manques, lumière, relief
# Parties où la photo montre un arbuste, une poubelle ou des pots : (u0, u1, z0, z1)
CACHE = [(-0.1, 0.52, 2.6, 4.0), (-0.1, 0.62, 3.9, 14.9), (0.5, 1.05, 4.75, 14.6), (1.0, 2.52, 4.85, 7.35), (0.5, 1.05, 3.98, 5.0), (2.3, 3.5, 3.98, 7.35), (0.5, 2.6, 7.0, 10.95), (0.9, 2.2, 10.9, 13.9), (2.35, 4.35, 4.75, 7.35),
         (-0.1, 4.05, 2.6, 3.84), (0.9, 2.8, 3.80, 3.93), (3.9, 6.35, 2.6, 3.56), (2.4, 7.0, 7.33, 9.0), (6.6, 10.75, 10.4, 12.2), (2.9, 7.1, 13.6, 16.95), (9.0, 10.3, 14.85, 15.2),
         (7.5, 8.8, 14.85, 15.25), (1.1, 2.4, 14.85, 15.3), (3.2, 6.8, 16.75, 17.12), (0.95, 1.6, 10.9, 14.95), (-0.1, 0.5, 14.0, 18.0), (10.75, 11, 2.6, 7.4), (0.8, 2.65, 17.33, 17.5), (3.3, 6.4, 17.33, 17.5), (7.2, 10.3, 17.33, 17.5), (6.4, 10.75, 7.33, 7.46), (6.8, 7.2, 7.3, 7.75), (10.3, 10.75, 7.3, 7.75), (0.5, 0.95, 14.6, 15.5), (0.9, 2.1, 13.88, 14.9), (3.3, 6.5, 10.35, 10.46), (3.38, 6.42, 6.4, 7.1), (4.6, 5.2, 4.69, 7.1), (-0.1, 6.45, 3.8, 4.06), (7.3, 10.3, 10.1, 10.42), (3.3, 6.45, 13.3, 13.85)]
PIERRES = [(8.66, 8.88, 8.3, 9.85), (7.5, 9.9, 13.62, 13.76)]
PIERRE = (3.62, 6.02, 10.17, 10.34)  # échantillons propres : grès, grès rouge, assise
ROUGE = (6.35, 7.02, 3.26, 3.54)
ASSISE = (6.35, 6.95, 2.92, 3.14)


def flou(x, s, k=None):
    """Moyenne locale, limitée au masque k."""
    f = max(1, int(s / 6))
    k = np.ones(x.shape[:2], "f4") if k is None else k.astype("f4")
    h, w = k.shape
    a = cv2.resize(x * (k[..., None] if x.ndim == 3 else k), (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    b = cv2.resize(k, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    a, b = cv2.GaussianBlur(a, (0, 0), s / f), cv2.GaussianBlur(b, (0, 0), s / f)
    a2, b2 = cv2.GaussianBlur(a, (0, 0), 6 * s / f), cv2.GaussianBlur(b, (0, 0), 6 * s / f)  # plus loin quand rien n'est vu à côté
    e = 0.02
    q = (a + e * a2) / ((b + e * b2)[..., None] if x.ndim == 3 else (b + e * b2)).clip(1e-6)
    return cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)


def lum(x):
    return x @ np.array([0.0722, 0.7152, 0.2126], "f4")


def coupe(f, b):
    u0, u1, z0, z1 = b
    return f[round((FZ[1] - z1) * FPX):round((FZ[1] - z0) * FPX), round((u0 - FU[0]) * FPX):round((u1 - FU[0]) * FPX)]


def pavage(echs, h, w, graine=0):
    """Pierre tirée au sort : petits carreaux d'échantillons propres fondus les uns dans les autres, sans motif qui revient."""
    g = np.random.default_rng(graine)
    n, k = 28, 14
    fen = np.sin(np.pi * (np.arange(n) + 0.5) / n)
    fen = (fen[:, None] * fen[None])[..., None].astype("f4")  # le carré des poids fait 1 : le contraste reste celui de la photo
    res = [np.clip(e / flou(e, 25), 0.6, 1.5) - 1 for e in echs if min(e.shape[:2]) >= n]
    out = np.zeros((h + 2 * n, w + 2 * n, 3), "f4")
    for y in range(0, h + n, k):
        for x in range(0, w + n, k):
            e = res[g.integers(len(res))]
            a, b = g.integers(e.shape[0] - n + 1), g.integers(e.shape[1] - n + 1)
            c = e[a:a + n, b:b + n]
            out[y:y + n, x:x + n] += (c if g.random() < 0.5 else c[:, ::-1]) * fen
    out = out[k:k + h, k:k + w]
    for t, f in ((40, 0.05), (160, 0.05)):  # nuages et salissures larges
        b = cv2.resize(g.normal(0, 1, (h // t + 3, w // t + 3)).astype("f4"), (w, h), interpolation=cv2.INTER_CUBIC)
        out += f * b[..., None]
    return np.clip(1 + out, 0.55, 1.5)


def masque_mur(h, w):
    """Vrai mur visible (brique au nu) et toute surface de façade, dessinés d'après le modèle : les baies n'en font pas partie."""
    nu, tout = np.zeros((h, w), "u1"), np.zeros((h, w), "u1")
    for p in M.parts:
        if p["mat"] != FRONT:
            continue
        q = np.c_[(p["uv"][:, 0] - FU[0]) * FPX, (FZ[1] - p["uv"][:, 1]) * FPX]
        for t in p["F"]:
            r = p["P"][t, 1]
            tri = [np.round(q[t] * 16).astype("i4")]
            cv2.fillPoly(tout, tri, 1, cv2.LINE_8, 4)
            if np.abs(r).max() < 0.012:
                cv2.fillPoly(nu, tri, 1, cv2.LINE_8, 4)
    return nu > 0, tout > 0


def pas_brique(f):
    """Pas des assises et des joints verticaux, en points, par autocorrélation d'un pan propre."""
    x = lum(coupe(f, (6.45, 7.25, 8.2, 10.2)))
    x = x - cv2.GaussianBlur(x, (0, 0), 12)
    a = np.fft.irfft2(np.abs(np.fft.rfft2(x, (1024, 512))) ** 2, (1024, 512))
    v = a[:, 0]
    dz = 20 + int(np.argmax(v[20:200]))
    return dz


def comble_brique(f, bad, brique):
    """Recopie de vraies briques voisines, à nombre entier d'assises, sans reprendre deux fois la même distance."""
    best, L = None, lum(f)
    hp = L - cv2.GaussianBlur(L, (0, 0), 14)
    good = brique & ~bad
    uu, zz = np.meshgrid(FU[0] + np.arange(f.shape[1]) / FPX, FZ[1] - np.arange(f.shape[0]) / FPX)
    good &= (zz > 8.0) | (uu > 6.05)  # plus bas à gauche, la photo est trop rasante pour servir de source
    out, reste = f.copy(), bad & brique
    base = flou(f, 45, good)
    det = f / np.maximum(flou(f, 14, brique), 1e-4)
    gr = cv2.GaussianBlur(hp, (0, 0), 1.0)
    prev = None
    # Décalages candidats : on garde ceux où les joints retombent juste (corrélation sur les briques visibles)
    cand = []
    for du in np.arange(-3.6, 3.7, 0.0611):
        for dz in np.arange(-4.2, 4.3, 0.0775 * 2):
            if 0.5 < math.hypot(du, dz) < 5:
                cand.append((round(du * FPX), round(dz * FPX)))
    rng = np.random.default_rng(5)
    rng.shuffle(cand)
    H, W = L.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((cv2.dilate(reste.astype("u1"), np.ones((5, 5)))))
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        for y0 in range(y, y + h, 150):
            for x0 in range(x, x + w, 190):
                y1, x1 = min(y0 + 150, y + h), min(x0 + 190, x + w)
                zone = np.zeros_like(reste)
                zone[y0:y1, x0:x1] = reste[y0:y1, x0:x1]
                if zone.sum() < 20:
                    reste &= ~zone
                    continue
                a, b, c, d = max(0, y0 - 30), min(H, y1 + 30), max(0, x0 - 30), min(W, x1 + 30)
                bord = (good | (brique & ~reste))[a:b, c:d]  # ce qui entoure et ce qui est déjà comblé
                R_ = hp[a:b, c:d]
                sc = []
                for q in cand:
                    qx, qy = q
                    a2, c2 = a + qy, c + qx
                    if a2 < 0 or c2 < 0 or b + qy > H or d + qx > W:
                        continue
                    z = zone[a:b, c:d]
                    couv = good[a2:b + qy, c2:d + qx][z].mean()
                    if couv < 0.6:
                        continue
                    S = hp[a2:b + qy, c2:d + qx]
                    k = bord & good[a2:b + qy, c2:d + qx]
                    r = (R_[k] * S[k]).mean() / (R_[k].std() * S[k].std() + 1e-9) if k.sum() > 300 else 0
                    sc.append((r + 1.2 * couv, q))
                if not sc:
                    continue
                for _, q0 in sorted(sc, reverse=True)[:3]:
                    q = max(((qx, qy) for qx in range(q0[0] - 4, q0[0] + 5, 2) for qy in range(q0[1] - 4, q0[1] + 5, 1) if 0 <= a + qy and b + qy <= H and 0 <= c + qx and d + qx <= W),
                            key=lambda q: (R_ * hp[a + q[1]:b + q[1], c + q[0]:d + q[0]])[bord & good[a + q[1]:b + q[1], c + q[0]:d + q[0]]].sum(), default=None)
                    if q is None:
                        continue
                    yy, xx = np.nonzero(zone & reste)
                    ok = good[np.clip(yy + q[1], 0, H - 1), np.clip(xx + q[0], 0, W - 1)]
                    yy, xx = yy[ok], xx[ok]
                    out[yy, xx] = det[yy + q[1], xx + q[0]] * base[yy, xx]
                    hp[yy, xx] = hp[yy + q[1], xx + q[0]]
                    reste[yy, xx] = False
    if reste.any():  # derniers points : pan propre répété au pas des assises
        e = coupe(f, (6.45, 7.25, 8.2, 10.2))
        yy, xx = np.nonzero(reste)
        p = pas_brique(f)
        nn = (e.shape[0] // (2 * p)) * 2 * p
        out[yy, xx] = (e / flou(e, 14))[yy % nn, xx % e.shape[1]] * base[yy, xx]
    return out


def detail(nom, h, w, px, metres=None, force=1.0):
    """Normale d'une matière scannée du dépôt (CC0), répétée à sa taille réelle : pentes (x, y)."""
    m = json.loads((ROOT / "data" / "materials.json").read_text())["materials"][nom]
    a = cv2.imread(str(TEX / m["files"]["normal"]))[..., ::-1].astype("f4") / 127.5 - 1
    s = (metres or m["size"]) * px / a.shape[0]
    a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    g = a[..., :2] / np.maximum(a[..., 2:], 0.3)
    g = g - cv2.GaussianBlur(g, (0, 0), 0.10 * px)  # le grain seul, pas les blocs
    return g[np.arange(h) % len(g)][:, np.arange(w) % a.shape[1]] * force


def normale(hm, px, plus=0):
    """Carte de normales (OpenGL) d'un relief en mètres."""
    gx, gy = cv2.Sobel(hm, 5, 1, 0, scale=px / 8), cv2.Sobel(hm, 5, 0, 1, scale=px / 8)
    n = np.dstack([-gx, gy, np.ones_like(gx)])
    n[..., :2] += plus
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255 + 0.5).astype("u1")[..., ::-1]


def lisse_pas(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def image_orm(o, r):
    return cv2.resize((np.dstack([np.zeros_like(r), r, np.broadcast_to(o, r.shape)]) * 255).clip(0, 255).astype("u1"), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def finitions():
    z = np.load(TMP / "face.npz")
    f, cf, d, Df = z["f"].astype("f4"), z["cf"], z["d"].astype("f4"), z["Df"]
    q = np.load(TMP / "reliefs.npz")
    C, Wc, ID, Pc = q["C"].astype("f4"), q["W"], q["ID"], q["P"]
    h, w = f.shape[:2]
    u, zz = np.meshgrid(FU[0] + (np.arange(w) + 0.5) / FPX, FZ[1] - (np.arange(h) + 0.5) / FPX)
    D = cv2.resize(Df, (w, h), interpolation=cv2.INTER_NEAREST)
    cf = cv2.resize(cf, (w, h), interpolation=cv2.INTER_NEAREST)
    # Blanc : la lumière du ciel couvert est légèrement chaude dans les vues ; les tabliers de volet blancs servent de mire.
    mire = np.median(coupe(f, (8.98, 9.55, 15.75, 16.3)).reshape(-1, 3), 0)
    wb = (lum(mire) / mire) ** 0.5
    brique = (D < 0.012) & (D > -0.012) & (zz > 3.98) & (zz < 17.92)
    brique &= ~((u > 7.0) & (u < 10.5) & (zz < 7.36))
    nu, tout = masque_mur(h, w)
    brique &= nu
    rouge, assise = (zz < 3.83) & (zz >= 3.2), zz < 3.2
    creux = cv2.dilate((~tout).astype("u1"), np.ones((7, 7))) > 0  # bord des baies : la photo y montre déjà la menuiserie
    bad = (cf < 0.004) | (creux & ~((u > 6.9) & (u < 10.4) & (zz < 7.1)))
    fz = D.astype("f4")
    marche = cv2.dilate(fz, np.ones((7, 7))) - cv2.erode(fz, np.ones((7, 7))) > 0.022  # arêtes de moulures : couleur mélangée
    bad |= marche & ~nu & (zz > 7.4)
    for a, b, c, e in CACHE:
        bad |= (u > a) & (u < b) & (zz > c) & (zz < e)
    bois = (u > 7.17) & (u < 10.34) & (zz < 6.92)
    bad = cv2.dilate(bad.astype("u1"), np.ones((5, 5))) > 0
    gain = 0.27 / np.median(lum(f * wb)[brique & ~bad])
    f, d, C = f * wb * gain, d * wb * gain, C * wb * gain
    print("mire", mire.round(2), "gain", round(float(gain), 2), "briques à combler", round(float((bad & brique).mean() / brique.mean()), 2))
    g = comble_brique(f, bad, brique)
    # Pierre
    ec = {"gres": [coupe(f, b) for b in (PIERRE, *PIERRES)], "rouge": [coupe(f, ROUGE)], "assise": [coupe(f, ASSISE)]}
    pierre_ = ~brique & ~rouge & ~assise & ~bois
    cib = {k: np.median(e[0].reshape(-1, 3), 0) for k, e in ec.items()}
    # Clartés relevées sur la photo au même éclairement que la brique : grès 1,1 fois la brique, grès rouge 0,6, assise 0,55
    cib["rouge"] = np.array([0.062, 0.074, 0.105], "f4") * wb
    for k, v in (("gres", 0.285), ("rouge", 0.115), ("assise", 0.14)):
        cib[k] = (cib[k] * v / lum(cib[k])).astype("f4")
    for nom, k in (("gres", pierre_), ("rouge", rouge), ("assise", assise)):
        bon = k & ~bad
        # D'abord ramener la photo à la clarté voulue (elle garde un peu de sa patine), puis combler au même niveau
        l = flou(f, 25, bon)
        g[bon] = (f * np.clip(cib[nom] / np.maximum(l, 1e-3), 0.3, 6) ** 0.88)[bon]
        g[k & bad] = (pavage(ec[nom], h, w, 3) * cib[nom])[k & bad]
    # Chaîne d'angle de gauche, cachée par l'arbuste et la descente : celle de droite, en miroir
    k = pierre_ & bad & (u < 0.62) & (zz > 7.5)
    yy, xx = np.nonzero(k)
    x2 = ((11.14 - np.maximum(u[yy, xx], 0.30 - 0.0)) - FU[0]) * FPX
    x2 = np.where(u[yy, xx] < 0.30, ((10.84 - (0.30 - u[yy, xx])) - FU[0]) * FPX, x2).astype(int)
    ok = ~bad[yy, x2] & pierre_[yy, x2]
    g[yy[ok], xx[ok]] = g[yy[ok], x2[ok]]
    # Raccord doux entre photo et parties recopiées
    a = cv2.GaussianBlur((bad & ~bois).astype("f4"), (0, 0), 2.0)[..., None]
    f = np.where(bad[..., None], g, g * 1.0) if True else a
    # Ombres portées par les balcons, corniches et bas de mur : retirées aux deux tiers, par matière
    out = f.copy()
    for k, nom, ex, sg in ((brique, None, 0.62, 32),):
        l = flou(f, sg, k)
        m = np.median(l[k], 0) if nom is None else cib[nom]
        out = np.where(k[..., None], f * np.clip((m / np.maximum(l, 1e-3)) ** ex, 0.5, 4.5), out)
    f = out
    # Relief tiré de la photo : joints en creux de 4 mm, grain fin scanné
    L = cv2.GaussianBlur(lum(f), (0, 0), 0.8)
    r = L / np.maximum(flou(lum(f), 13), 1e-3)
    joint = lisse_pas(0.93 - r, 0.0, 0.22) * brique
    hm = np.where(brique, -0.004 * joint + 0.0012 * np.clip(r - 1, -0.2, 0.2), 0.004 * np.clip(r - 1, -0.35, 0.25))
    nf = normale(cv2.GaussianBlur(hm.astype("f4"), (0, 0), 0.7), FPX, np.where(brique[..., None], detail("beton", h, w, FPX, 1.0, 0.8), detail("enduit_lisse", h, w, FPX, 1.2, 0.9)))
    rf = np.where(brique, 0.84 + 0.10 * joint, 0.83) - 0.12 * np.clip(r - 1, -0.3, 0.3)
    of = 1 - 0.35 * joint
    # Porte : peinture satinée, relief sculpté lu dans la photo
    hd, wd = d.shape[:2]
    ud, zd = np.meshgrid(DU[0] + (np.arange(wd) + 0.5) / DPX, DZ[1] - (np.arange(hd) + 0.5) / DPX)
    rond = ((ud - 9.985) ** 2 + (zd - 5.145) ** 2 < 0.205 ** 2)
    ref = d[:, ::-1]  # le panneau rond cache la colonne : on recopie celle de gauche, en miroir autour de l'axe
    M2 = np.float32([[-1, 0, 2 * (UC - DU[0]) * DPX], [0, 1, 0.012 * 2.5 * DPX]])
    ref = cv2.warpAffine(d, M2, (wd, hd), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(rond.astype("f4"), (0, 0), 3)[..., None]
    d = d * (1 - a) + ref * a
    fil = cv2.warpAffine(d, M2, (wd, hd), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = np.zeros((hd, wd), "u1")  # le câble, refait en vraie géométrie
    ld = lum(d)
    m[(zd > 6.70) & (ud < 8.3) & (ld > 1.5 * flou(ld, 14)) & (d[..., 2] > d[..., 0] * 1.02)] = 1
    m = cv2.dilate(m, np.ones((5, 5)))
    d = np.where(m[..., None] > 0, flou(d, 10, m == 0), d)
    for z0, z1 in ((5.74, 5.94), (5.45, 5.64)):  # moulures filantes : couleur moyennée le long du profil
        k = (zd > z0) & (zd < z1) & ~((ud > 7.38) & (ud < 7.63)) & ~((ud > 8.64) & (ud < 8.87)) & ~((ud > 9.86) & (ud < 10.12)) & (ud > 7.18) & (ud < 10.32)
        w1 = cv2.blur(k.astype("f4"), (241, 1))
        d = np.where(k[..., None], cv2.blur(d * k[..., None], (241, 1)) / np.maximum(w1, 1e-3)[..., None], d)
    ld = lum(d)
    med = np.median(ld)
    d = d * np.clip((med / np.maximum(flou(ld, 45), 1e-3)) ** 0.5, 0.7, 1.9)[..., None] * 0.085 / med
    chaud = (d[..., 2] > d[..., 0] * 1.12) & (ud > 7.4) & (ud < 10.2)  # papier brun vu à travers les vitres : c'est la vitre qui le montrera
    chaud = cv2.dilate(cv2.morphologyEx(chaud.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5))), np.ones((9, 9))) > 0
    d = np.where(chaud[..., None], flou(d, 12, ~chaud), d)
    r = cv2.GaussianBlur(lum(d), (0, 0), 0.7) / np.maximum(flou(lum(d), 12), 1e-3)
    nd = normale(cv2.GaussianBlur((0.0035 * np.clip(r - 1, -0.45, 0.45)).astype("f4"), (0, 0), 0.8), DPX, detail("bois_peint", hd, wd, DPX, 1.2, 0.6))
    rd = 0.50 - 0.25 * np.clip(r - 1, -0.4, 0.4)
    d[(ud < 7.30) & (zd < 4.43) & (zd > 3.82)] *= 1.7
    laiton = (ud < 7.30) & (zd < 4.43) & (zd > 3.82)
    # Reliefs
    H, B_ = range_atlas()
    pq = {c: pavage(e, H, CW, 7) for c, e in ec.items()}
    tw = {}
    for nom in ("balcon", "appui"):
        for (n0, a, b) in M.jumeaux:
            if n0 == nom:
                for i in range(a, b):
                    tw.setdefault((nom, i - a), []).append(i)
    fam = {i: v for v in tw.values() for i in v}

    def note(i):
        x, y, ww, hh = B_[i]
        r_ = np.s_[y:y + hh, x:x + ww]
        P = Pc[r_]
        k = Wc[r_] > 0.004
        for a, b, c, e in CACHE:
            if i not in fam or fam[i] is None or c < 7.2 or c > 14.5 or a < 1:
                k &= ~((P[..., 0] > a) & (P[..., 0] < b) & (P[..., 2] > c) & (P[..., 2] < e) & (P[..., 1] < 0.4))
        return k
    C2, Nc = C.copy(), q["N"]
    for i, (x, y, ww, hh) in enumerate(B_):
        r_ = np.s_[y - 3:y + hh + 3, x - 3:x + ww + 3]
        k, src = note(i), C[r_]
        P = Pc[r_]
        zm = float(np.median(P[..., 2]))
        cl = "gres" if zm > 3.81 else ("rouge" if zm > 3.19 else "assise")
        if M.origine[i] == "photo" and i in fam and k.mean() < 0.85:
            j = max(fam[i], key=lambda j: note(j).mean() * (1 if j != i else 1.0))
            if j != i and note(j).mean() > k.mean() + 0.1:
                a, b, c, e = B_[j]
                src = cv2.resize(C[b - 3:b + e + 3, a - 3:a + c + 3], src.shape[1::-1], interpolation=cv2.INTER_AREA)
                k = cv2.resize(note(j).astype("u1"), (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
        k = cv2.copyMakeBorder(k.astype("u1"), 3, 3, 3, 3, cv2.BORDER_REPLICATE) > 0
        col = cib[cl]
        balcon = any(n0 == "balcon" and a <= i < b for n0, a, b in M.jumeaux)
        appuis = any(n0 == "appui" and a <= i < b for n0, a, b in M.jumeaux)
        nz = float(np.median(Nc[r_][..., 2]))
        dessous, corniche = balcon and nz < -0.8, (zm > 17.85 or 7.06 < zm < 7.36) and cl == "gres" and M.origine[i] == "photo"
        if balcon:  # dalles et consoles noircies, un peu verdies en haut
            col = col * np.array([0.74, 0.76, 0.77] if not dessous else [0.62, 0.68, 0.74], "f4")
        elif appuis:
            col = col * np.array([0.78, 0.82, 0.82], "f4")
        elif M.origine[i] == "pierre" and (17.0 < zm < 17.4 or 13.38 < zm < 13.70 or 16.76 < zm < 17.0):
            col = col * np.array([0.72, 0.75, 0.76], "f4")
        if 17.05 < zm < 17.4:  # couronnes du 3e étage, noircies par la pluie
            col = col * np.array([0.52, 0.56, 0.60], "f4")
        t = pq[cl][r_] * col
        if balcon and not dessous:  # chant de dalle : mousse et suie sur le listel du haut
            zd_ = min((b["z"] for b in BAL.values()), key=lambda v: abs(v - 0.13 - zm))
            haut = lisse_pas(P[..., 2] + 0.05 * (pq[cl][r_][..., 1] - 1), zd_ - 0.12, zd_ - 0.06)[..., None]
            t = t * (1 - haut * (1 - np.array([0.42, 0.62, 0.55], "f4")))
        if M.origine[i] == "photo" and k.mean() > 0.12:
            m = np.median(lum(src)[k])
            s = src * np.clip((lum(col) / max(m, 1e-3)) ** 0.75, 0.6, 5)
            bas = flou(lum(s), 18)
            s = s * (np.clip(bas, 0.5 * lum(col), 1.35 * lum(col)) / np.maximum(bas, 1e-3))[..., None]
            # Ciel, fenêtre, brique ou feuille : la teinte n'est pas celle de la pierre
            fl = cv2.GaussianBlur(src, (0, 0), 1.5) + 1e-4
            e = [np.log(fl[..., a] / fl[..., 1]) - np.log(col[a] / col[1]) for a in (0, 2)]
            if dessous or corniche:  # bien vus : le dessin de la photo sur la teinte de la pierre
                sat = (lum(src) > 1.2) | (e[1] > 0.42)
                s = src / np.maximum(flou(src, 30, k & ~sat), 1e-3)
                s = np.clip(s, 0.45, 1.5) * col
            else:
                sat = (lum(src) > 1.3) | (e[1] > 0.17) | (e[1] < -0.22) | (np.abs(e[0]) > 0.38)
            k &= ~(cv2.dilate(sat.astype("u1"), np.ones((5, 5))) > 0)
            if k.mean() < (0.2 if dessous or corniche else 0.6):
                k[:] = False
            a = np.clip(cv2.GaussianBlur(cv2.erode(k.astype("f4"), np.ones((3, 3))), (0, 0), 2) * 1.4, 0, 1)[..., None]
            C2[r_] = s * a + t * (1 - a)
        else:
            C2[r_] = t
    C = np.where((ID >= 0)[..., None], C2, cib["gres"])
    lc = lum(C)
    r = cv2.GaussianBlur(lc, (0, 0), 0.8) / np.maximum(cv2.GaussianBlur(lc, (0, 0), 9), 1e-3)
    nc = normale((0.003 * np.clip(r - 1, -0.3, 0.3)).astype("f4"), CPX, detail("enduit_lisse", H, CW, CPX, 1.2, 0.9))
    jpg = lambda n, x: cv2.imwrite(str(TMP / n), x, [cv2.IMWRITE_JPEG_QUALITY, 93])
    jpg("f2_facade_c.jpg", srgb(f)), jpg("f2_facade_n.jpg", nf), jpg("f2_facade_r.jpg", image_orm(of, rf))
    jpg("f2_porte_c.jpg", srgb(d)), jpg("f2_porte_n.jpg", nd), jpg("f2_porte_r.jpg", image_orm(1.0, np.where(laiton, 0.35, rd)))
    jpg("f2_reliefs_c.jpg", srgb(C)), jpg("f2_reliefs_n.jpg", nc), jpg("f2_reliefs_r.jpg", image_orm(1.0, 0.84 - 0.12 * np.clip(r - 1, -0.3, 0.3)))


# ---------------------------------------------------------------- petites matières
UNIES = {  # couleur sRGB, rugosité, métal, matière du dépôt pour le grain (taille en mètres)
    "f2_bois_chassis": ((168, 162, 147), 0.68, 0, "bois_peint"), "f2_volet_bois": ((124, 116, 102), 0.72, 0, "bois_peint"),
    "f2_pvc": ((214, 214, 211), 0.38, 0, None), "f2_volet_roulant": ((183, 178, 167), 0.55, 0, "metal_peint"), "f2_volet_beige": ((157, 148, 134), 0.55, 0, "metal_peint"), "f2_volet_metal": ((150, 163, 173), 0.5, 0, "metal_peint"),
    "f2_fer": ((44, 46, 45), 0.55, 0.3, "fer_forge"), "f2_fonte": ((52, 55, 57), 0.6, 0.2, "fer_forge"), "f2_zinc": ((140, 147, 149), 0.5, 0.35, "zinc"), "f2_ardoise": ((78, 81, 87), 0.6, 0, "ardoise"),
    "f2_crepi": ((190, 164, 148), 0.92, 0, "enduit_gratte"), "f2_terre_cuite": ((128, 80, 66), 0.8, 0, "enduit_lisse"), "f2_plastique": ((58, 62, 66), 0.5, 0, None), "f2_terreau": ((52, 42, 34), 0.95, 0, None),
    "f2_noir": ((12, 12, 12), 0.95, 0, None), "f2_laiton": ((158, 128, 78), 0.4, 0.6, None), "f2_metal": ((150, 154, 154), 0.5, 0.3, None), "f2_gres": ((163, 151, 132), 0.85, 0, "enduit_lisse"),
}


if E32:  # zinc terni
    UNIES["f2_zinc"] = ((128, 129, 127), 0.62, 0.4, "zinc")


def image(m, k):
    """Texture cuite. En 1932, copie en mémoire : plaque et interphone recouverts par la matière voisine, patine de suie."""
    f = TMP / f"{m}_{k}.jpg"
    if not E32:
        return f.read_bytes()
    q = cv2.imread(str(f)).astype("f4")

    def colle(x0, x1, y0, y1, dx, dy):
        a = np.zeros((y1 - y0 + 12, x1 - x0 + 12), "f4")
        a[6:-6, 6:-6] = 1
        a = np.clip(cv2.GaussianBlur(a, (0, 0), 2)[6:-6, 6:-6, None] * 2 - 1, 0, 1)
        q[y0:y1, x0:x1] = q[y0:y1, x0:x1] * (1 - a) + q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].copy() * a
    if m == FRONT:
        s = q.shape[0] / 2830
        colle(*(int(v * s) for v in (1178, 1220, 2238, 2284)), -int(52 * s), 0)
    if m == DOOR:
        s = q.shape[0] / 1254
        colle(*(int(v * s) for v in (14, 60, 758, 954)), 0, -int(196 * s))
    if k == "c":
        g, (h, w) = np.random.default_rng(1932), q.shape[:2]
        bruit = lambda sx, sy: (lambda e: e / e.std())(cv2.GaussianBlur(g.normal(0, 1, (h // 4, w // 4)).astype("f4"), (0, 0), sigmaX=sx, sigmaY=sy))
        v = 0.82 - 0.05 * bruit(30, 40) - (0.05 * bruit(2, 60) if m == FRONT else 0)
        v = cv2.resize(np.clip(v, 0.58, 0.97), (w, h))[..., None]
        if m == DOOR:
            v = 0.5 + 0.5 * v  # porte moins usée
        L = linear(q)
        L = L + (L.mean(-1, keepdims=True) - L) * 0.14
        q = srgb(L * v)
    return cv2.imencode(".jpg", np.clip(q, 0, 255).astype("u1"), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()


def matiere_depot(nom, rgb):
    """Matière CC0 du dépôt réduite et teintée : couleur, normale, ORM en JPEG."""
    m = json.loads((ROOT / "data" / "materials.json").read_text())["materials"][nom]
    n = 1024 if nom == "ardoise" else 512
    lit = lambda k: cv2.resize(cv2.imread(str(TEX / m["files"][k])), (n, n), interpolation=cv2.INTER_AREA)
    a = linear(lit("albedo"))
    t = linear(np.array(rgb[::-1], "f4"))
    a = a / a.reshape(-1, 3).mean(0) * t
    return [cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for x in (srgb(a), lit("normal"), lit("orm"))]


def dessins():
    """Toile rayée, panneau de stationnement, lanterne, feuilles : images dessinées pour le projet."""
    g = np.random.default_rng(1)
    n = 256
    x = np.arange(n) / n
    c1, c2 = np.array([200, 219, 226.0]), np.array([168, 178, 214.0])  # BGR : crème et rose passé
    t = np.where(((x * 6) % 1 < 0.5)[None, :, None], c1, c2) * np.ones((n, 1, 1)) + cv2.GaussianBlur(g.normal(0, 14, (n, n, 1)), (0, 0), 1)[..., None]
    toile = cv2.imencode(".jpg", t.clip(0, 255).astype("u1"), [1, 92])[1].tobytes()
    p = np.full((512, 512, 3), (74, 96, 206), "u1")
    cv2.circle(p, (256, 256), 180, (178, 152, 108), -1, cv2.LINE_AA)
    cv2.line(p, (256, 60), (256, 452), (84, 104, 208), 44, cv2.LINE_AA)
    cv2.circle(p, (256, 256), 246, (120, 138, 214), 4, cv2.LINE_AA)
    s = cv2.GaussianBlur(g.normal(0, 1, (512, 512)).astype("f4"), (0, 0), 6)
    s2 = cv2.resize(g.normal(0, 1, (512, 16)).astype("f4"), (512, 512))
    p = (p * (1 + 1.2 * s + 0.03 * s2)[..., None]).clip(0, 255).astype("u1")
    pan = cv2.imencode(".jpg", p, [1, 92])[1].tobytes()
    l = np.full((256, 128, 3), (206, 196, 168), "u1")
    cv2.rectangle(l, (0, 0), (127, 255), (90, 140, 190), 14)
    for k in range(9):
        cv2.ellipse(l, (64 + int(18 * math.cos(k)), 128 + int(34 * math.sin(k * 1.7))), (12, 20), k * 40, 0, 360, (70, 105, 178), -1, cv2.LINE_AA)
    lan = cv2.imencode(".jpg", l, [1, 92])[1].tobytes()
    F = np.zeros((512, 1024, 4), "u1")
    for k in range(4):
        cx = 128 + 256 * k
        for i in range(70):
            a = g.normal(0, 0.55)
            L_ = g.uniform(200, 440)
            b = np.array([cx + g.normal(0, 40), 511])
            v = int(g.uniform(60, 125))
            col = (int(v * 0.66), v, int(v * (0.85 + 0.2 * g.random())), 255)
            pts = np.array([b + [math.sin(a) * L_ * s * (0.5 + 0.5 * s), -math.cos(a) * L_ * s] for s in np.linspace(0, 1, 8)])
            pts[:, 0] = pts[:, 0].clip(cx - 122, cx + 122)
            cv2.polylines(F, [pts.astype("i4")], False, col, 2, cv2.LINE_AA)
            for s in range(1, 8):
                for sg in (-1, 1):
                    an = math.degrees(a) - 90 + sg * g.uniform(30, 70)
                    q = pts[s] + 10 * np.array([math.cos(math.radians(an)), math.sin(math.radians(an))])
                    vv = int(v * g.uniform(0.8, 1.35))
                    fl = (int(150 * g.random() + 60), 70, 180, 255) if k in (1, 3) and s == 7 and g.random() < 0.35 else (int(vv * 0.68), min(vv, 255), int(vv * 0.88), 255)
                    if abs(q[0] - cx) < 112:
                        cv2.ellipse(F, (int(q[0]), int(q[1])), (13, 5), an, 0, 360, fl, -1, cv2.LINE_AA)
    k = F[..., 3] > 0
    F[~k, :3] = np.median(F[k][:, :3], 0)
    F[..., 3] = np.where(F[..., 3] > 120, 255, 0)
    return dict(f2_toile=toile, f2_panneau=pan, f2_lanterne=lan, feuillage_f2=cv2.imencode(".png", F)[1].tobytes())


# ---------------------------------------------------------------- écriture du GLB
def normales(p):
    P, F = loc(p["P"]), p["F"]
    a = P[F]
    fn = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    ar = np.linalg.norm(fn, axis=1)
    ok = ar > 1e-10
    F, fn, a = F[ok], fn[ok] / ar[ok, None], a[ok]
    n = np.repeat(fn[:, None], 3, 1)
    if p["nrm"]:
        key = np.unique(np.round(a.reshape(-1, 3), 5), axis=0, return_inverse=True)[1].ravel()
        w = np.repeat(fn * ar[ok, None], 3, 0)
        s = np.zeros((key.max() + 1, 3))
        np.add.at(s, key, w)
        v = s[key]
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        v = v.reshape(-1, 3, 3)
        doux = (v * n).sum(-1) > (0.45 if p["nrm"] == "smooth" else 0.75)
        n = np.where(doux[..., None], v, n)
    return a, n, p["uv"][F]


class Glb:
    def __init__(self):
        self.b, self.j = bytearray(), dict(asset=dict(version="2.0", generator="pipeline/rue/f2.py"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], accessors=[], bufferViews=[], buffers=[])
        self.mats, self.tri = {}, 0

    def vue(self, d, cible=None):
        while len(self.b) % 4:
            self.b.append(0)
        v = dict(buffer=0, byteOffset=len(self.b), byteLength=len(d))
        if cible:
            v["target"] = cible
        self.b += d
        self.j["bufferViews"].append(v)
        return len(self.j["bufferViews"]) - 1

    def acc(self, a, typ, cible, mm=False):
        a = np.ascontiguousarray(a)
        d = dict(bufferView=self.vue(a.tobytes(), cible), componentType=5126 if a.dtype == np.float32 else 5125, count=len(a), type=typ)
        if mm:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.j["accessors"].append(d)
        return len(self.j["accessors"]) - 1

    def tex(self, data):
        self.j["images"].append(dict(bufferView=self.vue(data), mimeType="image/png" if data[:4] == b"\x89PNG" else "image/jpeg"))
        self.j["textures"].append(dict(source=len(self.j["images"]) - 1, sampler=0))
        return dict(index=len(self.j["textures"]) - 1)

    def matiere(self, nom, c=None, n=None, orm=None, rgb=(255, 255, 255), rug=1.0, met=0.0, **k):
        p = dict(roughnessFactor=rug, metallicFactor=met, baseColorFactor=[*map(float, linear(np.array(rgb, "f4"))), 1.0])
        m = dict(name=nom, pbrMetallicRoughness=p, **k)
        if c:
            p["baseColorTexture"] = self.tex(c)
        if n:
            m["normalTexture"] = self.tex(n)
        if orm:
            t = self.tex(orm)
            p["metallicRoughnessTexture"] = t
            m["occlusionTexture"] = dict(t)
        self.j["materials"].append(m)
        self.mats[nom] = len(self.j["materials"]) - 1

    def maille(self, nom, parts, mat):
        A_ = [normales(p) for p in parts]
        P, n, uv = (np.concatenate([a[i] for a in A_]).reshape(-1, k) for i, k in ((0, 3), (1, 3), (2, 2)))
        t, tn = P.reshape(-1, 3, 3), n.reshape(-1, 3, 3)
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        e = (tn * fn[:, None]).sum(-1) < 0  # normale lissée partie du mauvais côté : celle de la face
        tn[e] = np.repeat((fn / np.linalg.norm(fn, axis=1, keepdims=True))[:, None], 3, 1)[e]
        som = np.unique(np.round(t, 4).reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        d = np.argmax(np.abs(fn), 1)
        c = np.c_[np.sort(som, 1), np.sign(fn[np.arange(len(fn)), d])]
        k = np.sort(np.unique(c, axis=0, return_index=True)[1])  # triangles en double (mêmes trois sommets, même sens) retirés
        P, n, uv = t[k].reshape(-1, 3), tn[k].reshape(-1, 3), uv.reshape(-1, 3, 2)[k].reshape(-1, 2)
        web = lambda v: np.c_[v[:, 0], v[:, 2], -v[:, 1]].astype("f4")
        V = np.c_[web(P).round(4) + 0.0, web(n).round(3) + 0.0, uv.astype("f4").round(5) + 0.0].astype("f4")
        q, inv = np.unique(V, axis=0, return_inverse=True)
        self.tri += len(V) // 3
        nn = q[:, 3:6] / np.linalg.norm(q[:, 3:6], axis=1, keepdims=True)
        at = dict(POSITION=self.acc(q[:, :3].copy(), "VEC3", 34962, True), NORMAL=self.acc(nn.astype("f4"), "VEC3", 34962), TEXCOORD_0=self.acc(q[:, 6:8].copy(), "VEC2", 34962))
        self.j["meshes"].append(dict(name=nom, primitives=[dict(attributes=at, indices=self.acc(inv.ravel().astype("u4"), "SCALAR", 34963), material=self.mats[mat])]))
        return len(self.j["meshes"]) - 1

    def noeud(self, nom, m, t=None, extras=None):
        d = dict(name=nom, mesh=m)
        if t is not None:
            d["translation"] = [float(x) for x in t]
        if extras:
            d["extras"] = extras
        self.j["nodes"].append(d)
        self.j["scenes"][0]["nodes"].append(len(self.j["nodes"]) - 1)

    def ecrire(self, f):
        while len(self.b) % 4:
            self.b.append(0)
        self.j["buffers"] = [dict(byteLength=len(self.b))]
        t = json.dumps(self.j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        f.parent.mkdir(parents=True, exist_ok=True)
        import struct

        f.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(self.b)) + struct.pack("<I4s", len(t), b"JSON") + t + struct.pack("<I4s", len(self.b), b"BIN\0") + bytes(self.b))


def ecrire():
    H, B_ = range_atlas()
    for p in M.parts:  # uv finales, v vers le bas
        q = p["uv"]
        if p["mat"] == FRONT:
            p["uv"] = np.c_[(q[:, 0] - FU[0]) / (FU[1] - FU[0]), (FZ[1] - q[:, 1]) / (FZ[1] - FZ[0])]
        elif p["mat"] == DOOR:
            p["uv"] = np.c_[(q[:, 0] - DU[0]) / (DU[1] - DU[0]), (DZ[1] - q[:, 1]) / (DZ[1] - DZ[0])]
        elif p["mat"] == CHART:
            x, y, w, h = B_[p["chart"]]
            p["uv"] = np.c_[(x + q[:, 0] * w) / CW, (y + (1 - q[:, 1]) * h) / H]
        else:
            p["uv"] = np.c_[q[:, 0], 1 - q[:, 1]] if p["mat"] in ("f2_panneau", "f2_lanterne", "feuillage_f2") else np.c_[q[:, 0], -q[:, 1]]
    for p in M.parts:
        if p["mat"] == "f2_lanterne":
            p["uv"] = np.array([[0, 1], [1, 1], [1, 0], [0, 0.0]])
    G = Glb()
    for m in (FRONT, DOOR, CHART):
        G.matiere(m, *(image(m, k) for k in "cnr"))
    des = dessins()
    utiles = {p["mat"] for p in M.parts} | {"f2_fer"}
    for m, (rgb, rug, met, dep) in UNIES.items():
        if m not in utiles:
            continue
        if dep:
            c, n, r = matiere_depot(dep, rgb)
            G.matiere(m, c, n, None, rug=rug, met=met)
        else:
            G.matiere(m, rgb=rgb, rug=rug, met=met)
    if "f2_toile" in utiles:
        G.matiere("f2_toile", des["f2_toile"], rug=0.9)
    if "f2_panneau" in utiles:
        G.matiere("f2_panneau", des["f2_panneau"], rug=0.45)
    if "f2_lanterne" in utiles:
        G.matiere("f2_lanterne", des["f2_lanterne"], rug=0.5)
    if "feuillage_f2" in utiles:
        G.matiere("feuillage_f2", des["feuillage_f2"], rug=0.7, alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
    G.matiere("verre_f2", rgb=(46, 52, 56), rug=0.04)
    G.matiere("verre_f2_porte", rgb=(96, 86, 74), rug=0.25)
    for m in sorted({p["mat"] for p in M.parts}):
        G.noeud(m, G.maille(m, [p for p in M.parts if p["mat"] == m], m))
    # Garde-corps : un maillage, trois nœuds
    gc = garde_corps()
    for p in gc:
        p["uv"] = p["uv"] * [1, -1]
    o = loc(np.zeros((1, 3)))[0]
    k = G.maille("f2_garde_corps", gc, "f2_fer")
    n1 = G.tri
    for nom, c in INST:
        d = loc(np.array([c], "f8"))[0] - o
        G.noeud(nom, k, (d[0], d[2], -d[1]))
    for i, (nom, q, ex) in enumerate(GLASS):
        p = dict(P=np.array(q, "f8"), F=np.array([[0, 1, 2], [0, 2, 3]]), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0.0]]), nrm=None)
        G.noeud(f"{nom}_{i:02d}", G.maille(f"{nom}_{i:02d}", [p], nom), None, {a: round(float(b), 3) for a, b in ex.items()})
    G.ecrire(OUT)
    fer = sum(len(p["F"]) for p in gc)
    print(OUT, "triangles uniques", G.tri, "affichés", G.tri + 2 * fer, "garde-corps", fer, round(OUT.stat().st_size / 1e6, 1), "Mo")


def sources():
    """Fiche des sources, réécrite à chaque passage."""
    m = json.loads((ROOT / "data" / "materials.json").read_text())["materials"]
    emploi = {"beton": "grain fin des briques", "enduit_lisse": "grain fin du grès, terre cuite", "bois_peint": "grain de la peinture de la porte", "enduit_gratte": "crépi des pignons et de l'arrière", "ardoise": "couverture",
              "metal_peint": "volets roulants et persiennes", "fer_forge": "garde-corps, grilles, fonte", "zinc": "descente, gouttière, solins"}
    out = [dict(nom=f"Panoramas Panoramax {', '.join(pid(s)[:8] for s in (*VUES, *TEMOINS))}", auteur="Eurométropole de Strasbourg", url="https://api.panoramax.xyz", licence="etalab-2.0",
                usage="couleur de la façade, de la porte et des reliefs ; cotes", modifications="redressés à la vraie profondeur, fondus, arbuste, poubelles, balcons, vitrages et panneau retirés, lumière égalisée, manques comblés"),
           dict(nom="Points LiDAR du projet (data/work/calage/lidar.npy)", auteur="voir les fiches de calage du projet", url="", licence="voir les fiches de calage du projet", usage="nu du mur, hauteurs, contrôle des baies", modifications="aucune, rien n'est repris dans le modèle"),
           dict(nom="Toile du store, panneau de stationnement, lanterne, feuilles des jardinières", auteur="projet", url="", licence="projet", usage="petites images", modifications="dessinées par pipeline/rue/f2.py")]
    for k, u in emploi.items():
        for q in m[k]["sources"] or [dict(id=k, site="projet", url="", license="projet")]:
            out.append(dict(nom=q["id"], auteur=q["site"], url=q["url"], licence=q["license"], usage=u, modifications=f"texture du dépôt assets/textures/{k}_*, remise à l'échelle et teintée"))
    (ROOT / "data" / "rue" / "sources-f2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


def main():
    construire()
    if "--vite" not in sys.argv and not E32:
        cuisson()
    if not E32 and ("--vite" not in sys.argv or "--finir" in sys.argv):
        finitions()
    ecrire()
    if not E32:
        sources()


if __name__ == "__main__":
    main()
