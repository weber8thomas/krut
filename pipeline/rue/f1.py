"""Lot F1 : 1 rue du Jeu-de-Paume (2B813064), brique et grès, 1905. Écrit build/rue/f1.glb.

    PYTHONPATH=pipeline python pipeline/rue/f1.py [--forme]     (--forme : garde les textures déjà cuites)

1. formes en repère de mur (u vers la droite vu de la rue, z hauteur, d saillie vers la rue) ; 2. textures cuites depuis les
panoramas : chaque texel est lu à sa position réelle, dans la meilleure vue non masquée ; 3. écriture du GLB.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calage import pano, sample  # noqa: E402
from config import ROOT, WORK  # noqa: E402
from projection import blend, linear, srgb  # noqa: E402

cv2.setNumThreads(2)
CACHE = WORK / "ortho" / "f1"
TIERS = WORK / "tiers" / "f1"
PX, DP, PXD = 180, 90, 150  # px/m : façade, carte de relief, planche de détail
Z0, Z1, PAD = 2.7, 22.0, 0.36
rng = np.random.default_rng(1905)
EPOQUE = 1932 if "--epoque" in sys.argv and sys.argv[sys.argv.index("--epoque") + 1] == "1932" else 2026


# ---------------------------------------------------------------- murs
class Mur:
    """Plan du nu de brique : segment du contrat, décalé de `off` (nu mesuré au LiDAR 2025)."""

    def __init__(s, nom, a, b, off):
        s.nom, s.a, s.b, s.off = nom, np.array(a, "f8"), np.array(b, "f8"), off
        s.L = float(np.linalg.norm(s.b - s.a))
        s.t = (s.b - s.a) / s.L
        s.n = np.array([s.t[1], -s.t[0]])
        s.w, s.h = round((s.L + 2 * PAD) * DP), round((Z1 - Z0) * DP)
        s.D = np.zeros((s.h, s.w), "f4")

    def P(s, u, z, d):
        u, z, d = np.broadcast_arrays(*(np.asarray(v, "f8") for v in (u, z, d)))
        q = s.a + s.t * u[..., None] + s.n * (d + s.off)[..., None]
        return np.dstack([q, z[..., None]]) if q.ndim == 3 else np.concatenate([q, z[..., None]], -1)

    def u(s, xy):
        return (np.asarray(xy) - s.a) @ s.t

    def relief(s, poly, d, force=False):
        """Porte la profondeur d'une face avant sur la carte du mur : l'orthophoto lira ce texel à sa vraie place."""
        m = np.zeros(s.D.shape, "u1")
        p = np.array([[(u + PAD) * DP * 16, (Z1 - z) * DP * 16] for u, z in poly])
        cv2.fillPoly(m, [np.round(p - 8).astype("i4")], 1, shift=4)
        m = m > 0
        s.D[m] = d if force else np.maximum(np.where(s.D[m] < 0, d, s.D[m]), d)


A = Mur("A", (71.242, 152.651), (56.855, 151.423), 0.070)
B = Mur("B", (56.855, 151.423), (55.65, 149.724), 0.070)
C = Mur("C", (55.65, 149.724), (59.296, 139.515), -0.046)
MURS = [A, B, C]


def croise(m1, d1, m2, d2):
    """Intersection de deux murs décalés de d1 et d2 : onglets des moulures filantes."""
    M = np.array([m1.n, m2.n])
    return np.linalg.solve(M, [m1.n @ m1.a + m1.off + d1, m2.n @ m2.a + m2.off + d2])


def bout(i, d, d2=None):
    """Angle i (0 : début de A, 1 : A-B, 2 : B-C, 3 : fin de C) à la saillie d."""
    if i == 0:
        return A.P(0, 0, d)[:2]
    if i == 3:
        return C.P(C.L, 0, d)[:2]
    return croise(MURS[i - 1], d, MURS[i], d if d2 is None else d2)


UA, UB0, UB1, UC = A.u(bout(1, 0)), B.u(bout(1, 0)), B.u(bout(2, 0)), C.u(bout(2, 0))  # arêtes réelles
BORD = {"A": (0.0, UA), "B": (UB0, UB1), "C": (UC, C.L)}


# ---------------------------------------------------------------- maillage
class Forme:
    """Faces par matière. Chaque sommet garde (page de texture, s, t), résolu en UV à la fin."""

    def __init__(s, nom):
        s.nom, s.f = nom, {}

    def grille(s, P, mat, page, S, T, dehors=None, lisse=0.72):
        P = np.asarray(P, "f8")
        S, T = np.broadcast_to(S, P.shape[:2]), np.broadcast_to(T, P.shape[:2])
        a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
        N = np.cross(c - a, d - b)
        nn = np.linalg.norm(N, axis=-1)
        ok = nn > 1e-9
        F = N / np.maximum(nn, 1e-12)[..., None]
        flip = dehors is not None and (N * np.asarray(dehors)).sum(-1).sum() < 0
        if flip:
            F = -F
        W = np.pad(F * nn[..., None], ((1, 1), (1, 1), (0, 0)))
        G = np.pad(F, ((1, 1), (1, 1), (0, 0)))
        h, w = F.shape[:2]
        V, n, uv = [], [], []
        for ci, cj in ((0, 0), (0, 1), (1, 1), (1, 0)):
            acc = np.zeros_like(F)
            for di in (ci - 1, ci):
                for dj in (cj - 1, cj):
                    q = (slice(1 + di, 1 + di + h), slice(1 + dj, 1 + dj + w))
                    acc += W[q] * ((G[q] * F).sum(-1) > lisse)[..., None]
            n.append(acc / np.maximum(np.linalg.norm(acc, axis=-1), 1e-12)[..., None])
            k = (slice(ci, ci + h), slice(cj, cj + w))
            V.append(P[k]), uv.append(np.stack([S[k], T[k]], -1))
        o = [0, 3, 2, 1] if flip else [0, 1, 2, 3]
        s.f.setdefault((mat, page), []).append(tuple(np.stack([q[i] for i in o], 2)[ok].reshape(-1, 4, q[0].shape[-1]) for q in (V, n, uv)))

    def quad(s, p, mat, page, st, dehors=None):
        p, st = np.asarray(p, "f8"), np.asarray(st, "f8")
        s.grille(p[[0, 1, 3, 2]].reshape(2, 2, 3), mat, page, st[[0, 1, 3, 2], 0].reshape(2, 2), st[[0, 1, 3, 2], 1].reshape(2, 2), dehors)

    def poly(s, p, mat, page, st, dehors):
        """Polygone plan quelconque (découpe d'oreilles)."""
        p, st = np.asarray(p, "f8"), np.asarray(st, "f8")
        for i, j, k in oreilles(p, np.asarray(dehors, "f8")):
            s._tri(p[[i, j, k]], st[[i, j, k]], mat, page, dehors)

    def _tri(s, p, st, mat, page, dehors):
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if n @ dehors < 0:
            p, st, n = p[::-1], st[::-1], -n
        l = np.linalg.norm(n)
        if l > 1e-10:
            q = [0, 1, 2, 2]
            s.f.setdefault((mat, page), []).append((p[q][None], np.repeat((n / l)[None, None], 4, 1), st[q][None]))


def oreilles(p, n):
    ax = np.argmax(np.abs(n))
    q = np.delete(p, ax, 1)
    area = sum(q[i - 1][0] * q[i][1] - q[i][0] * q[i - 1][1] for i in range(len(q)))
    idx = list(range(len(q)))
    if area < 0:
        idx.reverse()
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    out = []
    while len(idx) > 3:
        for m in range(len(idx)):
            i, j, k = idx[m - 1], idx[m], idx[(m + 1) % len(idx)]
            if cr(q[i], q[j], q[k]) <= 1e-12:
                continue
            if any(cr(q[i], q[j], q[o]) > 1e-12 and cr(q[j], q[k], q[o]) > 1e-12 and cr(q[k], q[i], q[o]) > 1e-12 for o in idx if o not in (i, j, k)):
                continue
            out.append((i, j, k))
            idx.pop(m)
            break
        else:
            idx.pop(0)
    out.append(tuple(idx))
    return out


FORMES, POSES = {}, []  # formes par nom ; (nom, translation z, extras)


def forme(nom, inst=(0.0,), extras=None):
    if nom not in FORMES:
        FORMES[nom] = Forme(nom)
        POSES.extend((nom, dz, extras) for dz in inst)
    return FORMES[nom]


PATCHS = {}  # planche de détail : nom -> dict(X, N, vues...)


def patch(nom, X, N, **k):
    """Réserve un morceau de texture dont chaque texel a une position X (h, w, 3) et une normale N."""
    if nom not in PATCHS:
        PATCHS[nom] = dict(X=X.astype("f4"), N=np.broadcast_to(np.asarray(N, "f4"), X.shape), **k)
    return "D:" + nom


# --- pièces en repère de mur
def face(f, m, u0, u1, z0, z1, d, mat=None, releve=True):
    """Rectangle face à la rue, texture d'orthophoto."""
    if u1 - u0 < 1e-4 or z1 - z0 < 1e-4:
        return
    if releve:
        m.relief([(u0, z0), (u1, z0), (u1, z1), (u0, z1)], d)
    f.quad(m.P([u0, u1, u1, u0], [z0, z0, z1, z1], d), mat or "facade", m.nom, [(u0, z0), (u1, z0), (u1, z1), (u0, z1)], [*m.n, 0])


def chant(f, m, axe, e, r0, r1, d0, d1, sens, depuis, mat="facade", larg=0.17):
    """Face perpendiculaire au mur (tableau, dessous, côté). Sa pierre prolonge en miroir celle de la face voisine,
    à la même échelle : joints et taches passent l'arête sans étirement. depuis : +1/-1, côté où lire la pierre."""
    n = max(1, math.ceil((d1 - d0) / larg - 1e-6))
    ds = np.linspace(d1, d0, n + 1)
    lu = [e + depuis * (0.004 + (min(larg, (d1 - d0) / n) if i % 2 else 0)) for i in range(n + 1)]
    for i in range(n):
        a, b = ds[i], ds[i + 1]
        if axe == "u":
            p = m.P(e, [r0, r1, r1, r0], [a, a, b, b])
            st = [(lu[i], r0), (lu[i], r1), (lu[i + 1], r1), (lu[i + 1], r0)]
            o = [*(m.t * sens), 0]
        else:
            p = m.P([r0, r1, r1, r0], e, [a, a, b, b])
            st = [(r0, lu[i]), (r1, lu[i]), (r1, lu[i + 1]), (r0, lu[i + 1])]
            o = [0, 0, sens]
        f.quad(p, mat, m.nom, st, o)


def bloc(f, m, u0, u1, z0, z1, d, base=0.0, cotes="GDHB", chanfrein=None):
    """Pierre en saillie : face avant et chants demandés (gauche, droite, haut, bas)."""
    face(f, m, u0, u1, z0, z1, d)
    l = min(0.17, (u1 - u0) * 0.9)
    v = min(0.17, (z1 - z0) * 0.9)
    if "G" in cotes:
        chant(f, m, "u", u0, z0, z1, base, d, -1, 1, larg=l)
    if "D" in cotes:
        chant(f, m, "u", u1, z0, z1, base, d, 1, -1, larg=l)
    if "H" in cotes:
        chant(f, m, "z", z1, u0, u1, base, d, 1, -1, larg=v)
    if "B" in cotes:
        chant(f, m, "z", z0, u0, u1, base, d, -1, 1, larg=v)


def mur_perce(f, m, u0, u1, z0, z1, d, trous, base=None):
    """Mur plan percé de rectangles (u0, u1, z0, z1)."""
    U = sorted({u0, u1, *(min(max(v, u0), u1) for t in trous for v in t[:2])})
    Z = sorted({z0, z1, *(min(max(v, z0), z1) for t in trous for v in t[2:])})
    for i in range(len(U) - 1):
        j = 0
        while j < len(Z) - 1:
            plein = lambda j: not any(t[0] < (U[i] + U[i + 1]) / 2 < t[1] and t[2] < (Z[j] + Z[j + 1]) / 2 < t[3] for t in trous)
            if not plein(j):
                j += 1
                continue
            k = j
            while k < len(Z) - 1 and plein(k):
                k += 1
            face(f, m, U[i], U[i + 1], Z[j], Z[k], d)
            j = k


def moulure(f, m, chemin, prof, ferme=False, bouts=True):
    """Moulure en relief suivant un tracé (u, z) sur le mur. prof : (écart à droite du tracé, saillie)."""
    c = np.asarray(chemin, "f8")
    d = np.diff(c, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nn = np.c_[d[:, 1], -d[:, 0]]
    e = np.vstack([nn[:1], (nn[:-1] + nn[1:]) / (1 + (nn[:-1] * nn[1:]).sum(1))[:, None], nn[-1:]])
    U = np.stack([c[:, 0] + e[:, 0] * o for o, _ in prof])
    Z = np.stack([c[:, 1] + e[:, 1] * o for o, _ in prof])
    D = np.repeat(np.array([q for _, q in prof])[:, None], len(c), 1)
    f.grille(m.P(U, Z, D), "facade", m.nom, U, Z, [*m.n, 0])
    k = int(np.argmax([q for _, q in prof]))
    for j in range(len(c) - 1):
        m.relief([(U[0, j], Z[0, j]), (U[0, j + 1], Z[0, j + 1]), (U[-1, j + 1], Z[-1, j + 1]), (U[-1, j], Z[-1, j])], prof[k][1] * 0.8)
    if bouts:
        for j, sg in ((0, -1), (len(c) - 1, 1)):
            t = d[0 if j == 0 else -1] * sg
            f.poly(m.P(U[:, j], Z[:, j], D[:, j]), "facade", m.nom, np.c_[U[:, j], Z[:, j]], [*(m.t * t[0]), t[1]])


def filante(f, nom, prof, segs, z_uv=True, vues=None):
    """Moulure horizontale continue de mur en mur, à onglets. segs : [(mur, u0 ou None, u1 ou None)]. Texture lue sur le profil développé."""
    p = np.asarray(prof, "f8")
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    for m, u0, u1 in segs:
        i = MURS.index(m)
        g = np.array([m.u(bout(i, d)) if u0 is None else u0 for d in p[:, 0]])
        r = np.array([m.u(bout(i + 1, d)) if u1 is None else u1 for d in p[:, 0]])
        n = max(1, round((r.max() - g.min()) / 3.0))
        k = np.linspace(0, 1, n + 1)
        U = g[:, None] * (1 - k) + r[:, None] * k
        a, b = g.min(), r.max()
        w, h = round((b - a) * PXD), max(4, round(s[-1] * PXD))
        q = (np.arange(h) + 0.5) / h * s[-1]
        uu = a + (np.arange(w) + 0.5) / w * (b - a)
        dd, zz = np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])
        tg = np.c_[np.interp(q, (s[1:] + s[:-1]) / 2, np.diff(p[:, 0]) / np.maximum(np.diff(s), 1e-9)), np.interp(q, (s[1:] + s[:-1]) / 2, np.diff(p[:, 1]) / np.maximum(np.diff(s), 1e-9))]
        nd, nz = tg[:, 1], -tg[:, 0]
        X = m.P(uu[None], zz[:, None], dd[:, None])
        N = np.dstack([np.repeat((m.n[0] * nd)[:, None], w, 1), np.repeat((m.n[1] * nd)[:, None], w, 1), np.repeat(nz[:, None], w, 1)])
        pg = patch(f"{nom}_{m.nom}", X, N, vues=vues)
        Pg = m.P(U, p[:, 1][:, None], p[:, 0][:, None])
        f.grille(Pg, "detail", pg, (U - a) / (b - a), np.repeat((s / s[-1])[:, None], n + 1, 1), [*m.n, 0.0], lisse=0.8)
        for lib, col, sg in ((u0, 0, -1), (u1, -1, 1)):
            if lib is not None or (m is A and sg < 0) or (m is C and sg > 0):
                f.poly(Pg[:, col], "detail", pg, np.c_[np.full(len(p), 0.02 if sg < 0 else 0.98), s / s[-1]], [*(m.t * sg), 0])


# --- menuiseries
BLANC, ROUGE = "menuiserie", "volet_bois"


def cadre(f, m, u0, u1, z0, z1, prof, mat, page="0", bas=None):
    """Cadre à onglets : prof = (retrait vers l'intérieur du cadre, d)."""
    b = bas or [q for q, _ in prof]
    U = np.array([[u0 + q, u1 - q, u1 - q, u0 + q, u0 + q] for q, _ in prof])
    Z = np.array([[z0 + c, z0 + c, z1 - q, z1 - q, z0 + c] for (q, _), c in zip(prof, b)])
    D = np.repeat(np.array([d for _, d in prof])[:, None], 5, 1)
    f.grille(m.P(U, Z, D), mat, page, 0.5, 0.5, [*m.n, 0], lisse=0.9)


def boite(f, m, u0, u1, z0, z1, d0, d1, mat, page="0", st=None, cotes="GDHB", biseau=0.0):
    """Pièce droite. st : (s0, s1, t0, t1) sur la face avant."""
    s0, s1, t0, t1 = st or (0.5, 0.5, 0.5, 0.5)
    e = biseau
    f.quad(m.P([u0 + e, u1 - e, u1 - e, u0 + e], [z0 + e, z0 + e, z1 - e, z1 - e], d1), mat, page, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)], [*m.n, 0])
    K = dict(G=([u0, u0, u0 + e, u0 + e], [z0, z1, z1 - e, z0 + e], [*-m.t, 0], (s0, s0)), D=([u1, u1, u1 - e, u1 - e], [z0, z1, z1 - e, z0 + e], [*m.t, 0], (s1, s1)),
             H=([u0, u1, u1 - e, u0 + e], [z1, z1, z1 - e, z1 - e], [0, 0, 1], None), B=([u0, u1, u1 - e, u0 + e], [z0, z0, z0 + e, z0 + e], [0, 0, -1], None))
    for c in cotes:
        U, Z, o, sv = K[c]
        q = [(sv[0], t0), (sv[0], t1), (sv[1], t1), (sv[1], t0)] if sv else [(s0, t1 if c == "H" else t0), (s1, t1 if c == "H" else t0)] * 2
        if not sv:
            q = [q[0], q[1], q[1], q[0]]
        if e:
            f.quad(m.P(U, Z, [d1 - e, d1 - e, d1, d1]), mat, page, q, [*(np.array(o[:2]) + m.n), o[2]])
            if d1 - e - d0 > 1e-4:
                f.quad(m.P([U[0], U[1], U[1], U[0]], [Z[0], Z[1], Z[1], Z[0]], [d0, d0, d1 - e, d1 - e]), mat, page, q, o)
        else:
            f.quad(m.P(U, Z, [d0, d0, d1, d1]), mat, page, q, o)


NV = [0]


def vitre(m, u0, u1, z0, z1, d, **ex):
    """Un quadrilatère par vantail, sous un nom réservé au moteur."""
    NV[0] += 1
    ex.setdefault("piece", round(float(rng.random()), 3))
    f = forme(f"vitre_{m.nom}_{NV[0]:03d}", extras=ex)
    f.quad(m.P([u0, u1, u1, u0], [z0, z0, z1, z1], d), "verre_f1", "0", [(0, 0), (1, 0), (1, 1), (0, 1)], [*m.n, 0])


def fenetre(f, m, u, w, z0, z1, d, porte=0.0, barre=0.66, piece=None, mat=BLANC, rideau=None):
    """Croisée à deux vantaux : dormant, ouvrants moulurés, battement, petit-bois, jet d'eau. porte : hauteur du panneau plein."""
    a, b = u - w / 2, u + w / 2
    piece = round(float(rng.random()), 3) if piece is None else piece
    rideau = round(float(rng.random()), 2) if rideau is None else rideau
    if EPOQUE == 1932:  # voilages partout
        rideau = round(0.45 + 0.5 * rideau, 2)
    cadre(f, m, a, b, z0, z1, [(0, d - 0.07), (0, d), (0.038, d), (0.042, d - 0.012)], mat)
    boite(f, m, a + 0.03, b - 0.03, z0 + 0.002, z0 + 0.05, d - 0.01, d + 0.028, mat, biseau=0.012)
    for s in (-1, 1):
        x0, x1 = (a + 0.036, u - 0.003) if s < 0 else (u + 0.003, b - 0.036)
        y0, y1 = z0 + 0.045, z1 - 0.036
        g = d - 0.034
        pr = [(0, d - 0.02), (0, d + 0.012), (0.004, d + 0.016), (0.052, d + 0.016), (0.062, d + 0.004), (0.068, g)]
        if porte:
            cadre(f, m, x0, x1, y0, y0 + porte, pr, mat)
            f.quad(m.P([x0 + 0.06, x1 - 0.06, x1 - 0.06, x0 + 0.06], [y0 + 0.06, y0 + 0.06, y0 + porte - 0.06, y0 + porte - 0.06], g), mat, "0", [(0.5, 0.5)] * 4, [*m.n, 0])
            boite(f, m, x0 + 0.105, x1 - 0.105, y0 + 0.11, y0 + porte - 0.11, g, g + 0.02, mat, biseau=0.014)
            y0 += porte
        cadre(f, m, x0, x1, y0, y1, pr, mat)
        vitre(m, x0 + 0.066, x1 - 0.066, y0 + 0.066, y1 - 0.066, g + 0.001, piece=piece, rideau=rideau)
        for k in ((0.355, 0.68) if EPOQUE == 1932 and z1 - z0 > 1.4 else (barre,) if barre else ()):  # 1932 : trois carreaux par vantail
            zb = z0 + (z1 - z0) * k
            boite(f, m, x0 + 0.066, x1 - 0.066, zb - 0.013, zb + 0.013, g + 0.001, g + 0.014, mat, cotes="HB", biseau=0.004)
    boite(f, m, u - 0.024, u + 0.024, z0 + 0.05, z1 - 0.04, d + 0.012, d + 0.032, mat, biseau=0.01)


def volet_roulant(f, m, a, b, z0, z1, d, ouvert, projete=False):
    """Coffre sous linteau, coulisses, tablier de lames (texture lue sur un volet fermé de la façade), lame finale, arrêts."""
    zb = z1 - 0.13
    boite(f, m, a, b, zb, z1, d - 0.10, d, "volet_coffre", cotes="B")
    for x in (a, b - 0.026):
        boite(f, m, x, x + 0.026, z0, zb, d - 0.10, d - 0.004, "coulisse", cotes="GD")
    z = z0 + (zb - z0) * ouvert
    h = max(zb - z, 0.05)
    z = zb - h
    dt = d - 0.022
    bas = float(rng.random()) * 0.25
    if projete and h > 0.6:
        zp = zb - h * 0.42
        s = 0.42
        q = [(zb, dt), (zp, dt), (z + 0.10, dt + s), (z + 0.055, dt + s + 0.01)]
    else:
        q = [(zb, dt), (z, dt)]
    acc = 0
    L = [0]
    for (y0, e0), (y1, e1) in zip(q[:-1], q[1:]):
        acc += math.hypot(y0 - y1, e0 - e1)
        L.append(acc)
    U = np.repeat([[a + 0.02, b - 0.02]], len(q), 0)
    Y, E = np.repeat([[y] for y, _ in q], 2, 1), np.repeat([[e] for _, e in q], 2, 1)
    T = np.repeat([[(bas + l) / VOLET_H] for l in L], 2, 1)
    S = np.repeat([[bas, bas + (b - a) / VOLET_W]], len(q), 0)
    f.grille(m.P(U, Y, E), "volet_roulant", "0", S, T, [*m.n, 0.0], lisse=0.99)
    if len(q) > 2:
        f.grille(m.P(U, Y, E - 0.008), "volet_roulant", "0", S, T, [*-m.n, 0.0], lisse=0.99)
        for x in (a + 0.03, b - 0.03):  # bras de projection
            tube(f, [m.P(x, z0 + 0.45, dt)[:], m.P(x, z + 0.08, dt + 0.42)], 0.006, "fer")
        z, dt = q[-1]
    boite(f, m, a + 0.018, b - 0.018, z - 0.045, z, dt - 0.008, dt + 0.008, "coulisse", cotes="B")
    if len(q) == 2:
        for x in (a + 0.17, b - 0.17):
            boite(f, m, x - 0.006, x + 0.006, z - 0.03, z + 0.05, dt, dt + 0.035, "fer")


VOLET_W, VOLET_H = 1.1, 1.1


def tube(f, pts, r, mat, n=6, page="0"):
    """Tube rond le long d'une ligne."""
    p = np.asarray(pts, "f8")
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    ref = np.array([0, 0, 1.0]) if abs(d[0][2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, ref)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1), 1e-9)[:, None]
    e2 = np.cross(d, e1)
    a = np.linspace(0, 2 * np.pi, n + 1)
    G = p[:, None] + r * (np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None])
    f.grille(G, mat, page, 0.5, 0.5, None, lisse=0.3)
    # Sens des faces : vérifié sur la première.
    V, N, _ = f.f[(mat, page)][-1]
    if ((V[0].mean(0) - (p[0] + p[1]) / 2) * N[0].mean(0)).sum() < 0:
        f.f[(mat, page)][-1] = tuple(q[:, ::-1] * (-1 if i == 1 else 1) for i, q in enumerate(f.f[(mat, page)][-1]))


# ---------------------------------------------------------------- fer forgé
LISSE_Z = (0.19, 0.80, 0.985)
GALBE = np.array([(0, 0.08), (0.10, 0.06), (0.19, 0.045), (0.32, 0.02), (0.45, 0.03), (0.60, 0.08), (0.80, 0.145), (0.985, 0.16)])


def spirale(cx, cy, r0, r1, a0, a1, n):
    a = np.radians(np.linspace(a0, a1, n))
    r = np.linspace(r0, r1, n)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def courbe(p, n):
    """Courbe de Catmull-Rom échantillonnée selon la courbure."""
    p = np.asarray(p, "f8")
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, 12, endpoint=False)[:, None]
    out = [0.5 * (2 * q[i] + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t**2 + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t**3) for i in range(1, len(q) - 2)]
    c = np.vstack([*out, p[-1:]])
    e = np.diff(c, axis=0)
    l = np.linalg.norm(e, axis=1)
    a = np.unwrap(np.arctan2(e[:, 1], e[:, 0]))
    s = np.r_[0, np.cumsum(l + 0.045 * np.abs(np.r_[0, np.diff(a)]))]  # points serrés dans les courbes
    k = np.linspace(0, s[-1], n)
    return np.c_[np.interp(k, s, c[:, 0]), np.interp(k, s, c[:, 1])]


def motif():
    """Un module de 0,40 m du garde-corps, relevé sur les vues redressées du balcon du 2e : [(tracé (x, h), ferme)]."""
    b = LISSE_Z[0]
    out = []
    # Bas : volute rentrante, panse, col, pointe. e : écart à l'axe du module.
    bas = np.vstack([spirale(-0.056, 0.088, 0.012, 0.050, 540, -10, 14), [(-0.012, 0.045), (-0.045, 0.018), (-0.10, 0.016), (-0.155, 0.045), (-0.185, 0.10), (-0.174, 0.17), (-0.13, 0.236), (-0.075, 0.260), (-0.027, 0.263), (-0.023, 0.292), (-0.045, 0.312), (-0.074, 0.342)]])
    haut = np.vstack([[(-0.074, 0.342), (-0.045, 0.372), (-0.014, 0.43), (-0.003, 0.49), (-0.010, 0.55), (-0.045, 0.597), (-0.085, 0.606)], spirale(-0.130, 0.535, 0.062, 0.014, 62, 62 + 500, 13)])
    tige = np.vstack([[(-0.004, 0.0), (-0.010, 0.05), (-0.028, 0.10), (-0.050, 0.140)], spirale(-0.088, 0.118, 0.036, 0.011, 55, 55 + 450, 11)])
    crochet = np.array([(-0.010, 0.440), (-0.030, 0.436), (-0.028, 0.408), (-0.010, 0.385), (-0.022, 0.352), (-0.052, 0.340), (-0.064, 0.362), (-0.048, 0.374)])
    for s in (-1, 1):
        k = np.array([s, 1.0])
        out.append(courbe(bas * k + [0.2, b], 21))
        out.append(courbe(haut * k + [0.2, b], 19))
        out.append(courbe(tige * k + [0.2, LISSE_Z[1]], 10))
        out.append(courbe(crochet * k + [0.0 if s < 0 else 0.0, b], 8))
    a = np.linspace(0, 2 * np.pi, 11)
    out.append(np.c_[0.2 + 0.068 * np.sin(a), 0.095 + 0.068 * np.cos(a)])
    out.append(np.array([(0.2, 0.163), (0.2, 0.19)]))
    out.append(np.array([(0.2, 0.027), (0.2, 0.004)]))
    return out


def plat(f, P, N, l, e, mat="fer"):
    """Fer plat le long de P : l selon la normale N du garde-corps, e dans le plan."""
    P, N = np.asarray(P, "f8"), np.asarray(N, "f8")
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    N = np.broadcast_to(np.append(N, 0) if N.shape == (2,) else N, P.shape)
    B_ = np.cross(d, N)
    B_ /= np.maximum(np.linalg.norm(B_, axis=1), 1e-9)[:, None]
    q = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]) / 2
    G = P[:, None] + q[None, :, :1] * l * N[:, None] + q[None, :, 1:] * e * B_[:, None]
    # Sens : le premier flanc regarde +N.
    f.grille(G, mat, "0", 0.5, 0.5, None, lisse=0.6)
    V, NN, uv = f.f[(mat, "0")][-1]
    c = P[:-1]
    if ((V[0].mean(0) - (P[0] + P[1]) / 2) * NN[0].mean(0)).sum() < 0:
        f.f[(mat, "0")][-1] = (V[:, ::-1], -NN[:, ::-1], uv[:, ::-1])


def garde_corps(f, coins, z, normales, modules):
    """coins(retrait) -> sommets du plan de la rambarde ; normales : sortie de chaque pan ; modules : nombre par pan."""
    s = lambda h: np.interp(h, GALBE[:, 0], GALBE[:, 1])
    M = motif()
    hs = np.r_[0, 0.09, 0.19, 0.30, 0.42, 0.55, 0.68, 0.80, 0.985]
    tab = np.linspace(0, 1.0, 41)
    K = np.array([coins(s(h)) for h in tab])  # hauteur, coin, xy

    def pt(k, v, h):
        v, h = np.broadcast_arrays(np.asarray(v, "f8"), np.asarray(h, "f8"))
        c = np.stack([np.interp(h, tab, K[:, k, i]) for i in (0, 1)], -1)
        e = np.stack([np.interp(h, tab, K[:, k + 1, i]) for i in (0, 1)], -1)
        return np.concatenate([c + (e - c) * v[..., None], (z + h)[..., None]], -1)
    n_pans = len(normales)
    for k in range(n_pans):
        N = np.array([*normales[k], 0.0])
        nm = modules[k]
        for i in range(nm + 1):
            if i == nm and k < n_pans - 1:
                continue  # le montant d'angle est porté par le pan suivant
            c = i in (0, nm)
            v = np.clip(i / nm, 0.004, 0.996)
            plat(f, pt(k, np.full(len(hs), v), hs), np.repeat(N[None], len(hs), 0), 0.022 if c else 0.016, 0.022 if c else 0.015)
        for i in range(nm):
            for c in M:
                v = (i + c[:, 0] / 0.4) / nm
                if v.min() < 0 or v.max() > 1:
                    if (c[:, 0].min() < 0 and i == 0) or (c[:, 0].max() > 0.4 and i == nm - 1):
                        continue
                plat(f, pt(k, v, c[:, 1]), np.repeat(N[None], len(c), 0), 0.016, 0.009)
        for h, l, e in ((LISSE_Z[0], 0.026, 0.010), (LISSE_Z[1], 0.026, 0.010), (LISSE_Z[2], 0.042, 0.014)):
            v = np.array([0.0, 0.5, 1.0])
            plat(f, pt(k, v, np.full(3, h)), np.repeat(N[None], 3, 0), l, e)


# ---------------------------------------------------------------- balcons
DALLE = [(0.16, 0.0), (0.012, 0.0), (0.0, -0.012), (0.0, -0.048), (0.014, -0.058), (0.026, -0.090), (0.052, -0.118), (0.085, -0.128), (0.085, -0.165)]


def patch_plan(nom, O, S, T, n, **k):
    """Texture d'un parallélogramme : O + s S + t T, t vers le bas de l'image."""
    O, S, T = (np.asarray(v, "f8") for v in (O, S, T))
    w, h = max(4, round(np.linalg.norm(S) * PXD)), max(4, round(np.linalg.norm(T) * PXD))
    a, b = (np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h
    return patch(nom, O + a[None, :, None] * S + b[:, None, None] * T, n, **k)


def dalle(f, nom, coins, z, normales, panneaux, sup=True):
    """Dalle de grès moulurée. coins(retrait) -> [depuis le mur, angles, au mur] ; panneaux : caissons du dessous (polygones xy)."""
    p = np.array(DALLE)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    G = np.array([np.c_[coins(r), np.full(len(coins(r)), z + dz)] for r, dz in p])
    for k, n in enumerate(normales):
        q = (np.arange(max(6, round(s[-1] * PXD))) + 0.5) / max(6, round(s[-1] * PXD))
        L = np.linalg.norm(G[2, k + 1] - G[2, k])
        a = (np.arange(round(L * PXD)) + 0.5) / round(L * PXD)
        gi = lambda c: np.stack([np.interp(q * s[-1], s, G[:, c, i]) for i in range(3)], -1)
        X = gi(k)[:, None] * (1 - a)[None, :, None] + gi(k + 1)[:, None] * a[None, :, None]
        pg = patch(f"{nom}_nez{k}", X, [*n, -0.2])
        f.grille(G[:, k:k + 2], "detail", pg, np.array([[0.0, 1.0]]), (s / s[-1])[:, None], [*n, 0], lisse=0.8)
    bas = G[-1]
    c, x, y = bas[:, :2].mean(0), None, None
    t = bas[-1, :2] - bas[0, :2]
    t /= np.linalg.norm(t)
    n = normales[len(normales) // 2]
    lo, hi = ((bas[:, :2] - bas[0, :2]) @ t).min(), ((bas[:, :2] - bas[0, :2]) @ t).max()
    dl, dh = ((bas[:, :2] - bas[0, :2]) @ n).min() - 0.02, ((bas[:, :2] - bas[0, :2]) @ n).max()
    O = np.array([*(bas[0, :2] + t * lo + n * dl), z + DALLE[-1][1]])
    pg = patch_plan(f"{nom}_dessous", O, [*(t * (hi - lo)), 0], [*(n * (dh - dl)), 0], [0, 0, -1])
    st = lambda q: np.c_[((q - O[:2]) @ t) / (hi - lo), ((q - O[:2]) @ n) / (dh - dl)]
    if not panneaux:
        f.poly(bas, "detail", pg, st(bas[:, :2]), [0, 0, -1])
    else:
        # Caissons : cadre plein entre x0..x1 (selon t) et y0..y1 (selon n), panneau en creux de 2,5 cm.
        xs, ys = sorted({lo, hi, *(v for q in panneaux for v in q[:2])}), sorted({dl, dh, *(v for q in panneaux for v in q[2:])})
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
                r = 0.025 if any(q[0] < cx < q[1] and q[2] < cy < q[3] for q in panneaux) else 0.0
                xy = np.array([bas[0, :2] + t * a + n * b for a, b in ((xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1]))])
                f.quad(np.c_[xy, np.full(4, z + DALLE[-1][1] + r)], "detail", pg, st(xy), [0, 0, -1])
                if r:
                    for e in range(4):
                        g = (e + 1) % 4
                        v = np.array([[*xy[e], O[2]], [*xy[g], O[2]], [*xy[g], O[2] + r], [*xy[e], O[2] + r]])
                        m = xy.mean(0) - (xy[e] + xy[g]) / 2
                        f.quad(v, "detail", pg, st(v[:, :2]), [*m, 0])
    if sup:
        h = np.array([[*q, z] for q in coins(0.16)])
        f.poly(h, "detail", pg, np.clip(st(h[:, :2]), 0, 1) * 0.5 + 0.25, [0, 0, 1])


CONSOLE = [(0.70, 0.0), (0.735, -0.03), (0.745, -0.09), (0.73, -0.16), (0.69, -0.22), (0.62, -0.27), (0.53, -0.31), (0.44, -0.355), (0.36, -0.42), (0.305, -0.49), (0.275, -0.56), (0.262, -0.63),
           (0.285, -0.645), (0.295, -0.675), (0.285, -0.70), (0.24, -0.71), (0.235, -0.76), (0.20, -0.79), (0.12, -0.80), (0.115, -0.85), (0.0, -0.87)]


def console(f, nom, m, u, z, l=0.25, ech=1.0, prof=None, vol=True):
    """Console à volute : profil en S, front à deux cannelures, joues ornées d'un enroulement."""
    p = np.array(prof or CONSOLE) * ech
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    x = np.array([-0.5, -0.36, -0.33, -0.20, -0.17, -0.13, 0.13, 0.17, 0.20, 0.33, 0.36, 0.5]) * l
    c = np.array([0, 0, -0.018, -0.018, 0, 0, 0, 0, -0.018, -0.018, 0, 0])
    k = np.interp(np.arange(len(p)), [0, 1, 11, 12, len(p)], [0, 1, 1, 0, 0])
    Uu = u + np.repeat(x[None], len(p), 0)
    D = p[:, :1] + k[:, None] * c[None]
    D = np.maximum(D, 0)
    q = (np.arange(round(s[-1] * PXD)) + 0.5) / round(s[-1] * PXD) * s[-1]
    a = (np.arange(round(l * PXD)) + 0.5) / round(l * PXD) - 0.5
    X = m.P(u + a[None] * l, z + np.interp(q, s, p[:, 1])[:, None], np.interp(q, s, p[:, 0])[:, None])
    pg = patch(f"{nom}_front", X, [*m.n, -0.35])
    f.grille(m.P(Uu, z + p[:, 1:], D), "detail", pg, x / l + 0.5, (s / s[-1])[:, None], [*m.n, -0.2], lisse=0.75)
    dm, zm = p[:, 0].max(), p[:, 1].min()
    for sg in (-1, 1):
        e = u + sg * l / 2
        q = np.vstack([p, [[0, 0]]])
        pj = patch_plan(f"{nom}_joue{'G' if sg < 0 else 'D'}", m.P(e, z, 0), [*(m.n * dm), 0], [0, 0, zm], [*(m.t * sg), 0])
        st = np.c_[q[:, 0] / dm, q[:, 1] / zm]
        f.poly(m.P(e, z + q[:, 1], q[:, 0]), "detail", pj, st, [*(m.t * sg), 0])
        if vol:
            for r in (0.105, 0.06):  # enroulement en relief sur la joue
                cx, cz = 0.60 * ech, -0.135 * ech
                t = np.linspace(0.3, 2 * np.pi + 0.3, 17)
                g = [m.P(e + sg * w, z + cz + (r + o) * ech * np.sin(t), cx + (r + o) * ech * np.cos(t)) for o, w in ((-0.016, 0.0), (-0.008, 0.012), (0.004, 0.012), (0.014, 0.0))]
                f.grille(np.array(g), "detail", pj, np.array([(cx + (r + o) * ech * np.cos(t)) / dm for o in (-0.016, -0.008, 0.004, 0.014)]), np.array([(cz + (r + o) * ech * np.sin(t)) / zm for o in (-0.016, -0.008, 0.004, 0.014)]), [*(m.t * sg), 0], lisse=0.3)


def balcon_droit(m, nom, uc, larg, prof, zs, consoles, modules, panneaux):
    """Balcon droit, répété aux hauteurs zs (même maillage)."""
    z = zs[0]
    inst = [v - z for v in zs]
    a, b = uc - larg / 2, uc + larg / 2
    coins = lambda r: np.array([m.P(a + r, 0, 0)[:2], m.P(a + r, 0, prof - r)[:2], m.P(b - r, 0, prof - r)[:2], m.P(b - r, 0, 0)[:2]])
    N = [-m.t, m.n, m.t]
    f = forme(nom + "_pierre", inst)
    dalle(f, nom, coins, z, N, panneaux)
    for u in consoles:
        console(f, nom + "_console", m, u, z + DALLE[-1][1])
    garde_corps(forme(nom + "_fer", inst), coins, z, N, modules)
    return f


# ---------------------------------------------------------------- baies
#          tete (bas du linteau, vu de face), appui
NIVEAUX = {0: (6.77, 4.68), 1: (10.00, 8.09), 2: (13.33, 11.50), 3: (16.69, 14.99), 4: (20.00, 18.38)}
JAMBE, OREILLE, SAIL = 0.19, 0.115, 0.03
HOTTE = [(0.0, SAIL), (0.0, 0.075), (0.012, 0.085), (0.026, 0.080), (0.036, 0.058), (0.052, 0.050), (0.062, SAIL)]


LEVRE = {0: 0.012, 1: 0.012, 2: 0.045, 3: 0.085, 4: 0.10}  # chute du dessus des appuis, du châssis à la lèvre


def appui(f, m, u0, u1, zi, corbeaux, h=0.11, d=0.10, chute=0.03):
    """Appui de grès : dessus en pente, larmier, corbeaux cannelés dessous."""
    z = zi - chute
    p = [(-0.24, zi + 0.012), (d - 0.02, z + 0.004), (d, z - 0.012), (d, z - h + 0.035), (d - 0.03, z - h + 0.02), (d - 0.045, z - h), (0.0, z - h)]
    P = np.array(p)
    zu = np.array([z - 0.02, z - 0.012, z - 0.024, z - h + 0.035, z - h + 0.028, z - h + 0.022, z - h + 0.045])
    # Le dessus et le dessous reprennent la bande avant, repliée.
    f.grille(m.P(np.array([[u0, u1]]).repeat(len(P), 0), P[:, 1:], P[:, :1]), "facade", m.nom, np.array([[u0, u1]]), zu[:, None], [*m.n, 0], lisse=0.8)
    for e, sg in ((u0, -1), (u1, 1)):
        q = np.vstack([[(0, zi)], P[1:]])
        f.poly(m.P(e, q[:, 1], q[:, 0]), "facade", m.nom, np.c_[e - sg * (0.004 + (d - q[:, 0])), np.clip(q[:, 1], z - h + 0.02, z - 0.012)], [*(m.t * sg), 0])
    m.relief([(u0, z - h), (u1, z - h), (u1, z), (u0, z)], d)
    m.relief([(u0, z), (u1, z), (u1, zi), (u0, zi)], 0.05)
    for c in corbeaux:
        a, b, y0, y1 = c - 0.095, c + 0.095, z - h - 0.215, z - h
        bloc(f, m, a, b, y0, y1, 0.035, cotes="GDB")
        for i in range(4):
            x = a + 0.022 + i * 0.049 - 0.012
            bloc(f, m, x + 0.002, x + 0.026, y0 + 0.02, y1 - 0.02, 0.062, base=0.035, cotes="GDB")


def tableau(f, m, a, b, z0, z1, fond, d=SAIL, seuil=False):
    """Ébrasement : arête chanfreinée, jambages et linteau vus par la tranche."""
    c = 0.028
    for e, sg in ((a, 1), (b, -1)):
        f.quad(m.P([e - sg * c, e - sg * c, e, e], [z0, z1 + c, z1, z0], [d, d, d - c, d - c]), "facade", m.nom, [(e - sg * c, z0), (e - sg * c, z1), (e, z1), (e, z0)], [*(m.t * sg + m.n), 0])
        chant(f, m, "u", e, z0, z1, fond, d - c, sg, -sg, larg=0.15)
    f.quad(m.P([a - c, b + c, b, a], [z1 + c, z1 + c, z1, z1], [d, d, d - c, d - c]), "facade", m.nom, [(a - c, z1 + c), (b + c, z1 + c), (b, z1), (a, z1)], [*m.n, -1])
    chant(f, m, "z", z1, a, b, fond, d - c, -1, 1, larg=0.12)
    if seuil:
        chant(f, m, "z", z0, a, b, fond, d, 1, -1, larg=0.05)


def persiennes(f, m, a, b, z0, z1, d0, d1):
    """Volets de bois repliés dans l'ébrasement, trois feuilles de chaque côté."""
    for e, sg in ((a, 1), (b, -1)):
        for i in range(3):
            x0, x1 = e + sg * (0.006 + i * 0.030), e + sg * (0.006 + i * 0.030 + 0.026)
            q = (d0 + 0.004 * i, d1 - 0.012 * i)
            f.quad(m.P([x1, x1 + sg * 0.085, x1 + sg * 0.085, x1], [z0, z0, z1, z1], [q[1], q[0], q[0], q[1]]), "detail", "D:persienne", [(0, 1), (1, 1), (1, 0), (0, 0)], [*(m.t * sg), 0])
            f.quad(m.P([x0, x1, x1, x0], [z0, z0, z1, z1], q[1]), "detail", "D:persienne", [(0.02, 1), (0.12, 1), (0.12, 0), (0.02, 0)], [*m.n, 0])


def baie(f, m, u, w, niv, ouvert=1.0, porte=None, projete=False, jumelle=0, pierre=True):
    """Travée complète. jumelle : -1/+1 si le jambage de gauche/droite est commun avec la voisine (trumeau de grès)."""
    zt, zs = NIVEAUX[niv]
    z0 = porte if porte else zs
    a, b = u - w / 2, u + w / 2
    jg, jd = JAMBE, JAMBE
    if jumelle < 0:
        jg = 0.15
    if jumelle > 0:
        jd = 0.15
    A0, B1 = a - jg, b + jd
    c = 0.028
    prof = -0.40 if niv == 0 else -0.24
    haut = {0: 7.095, 1: 10.33, 2: 13.80, 3: 17.17, 4: 20.44}[niv]
    if pierre:
        # Jambages, crossettes, linteau d'un bloc.
        for (x0, x1), sg, lib in (((A0, a - c), -1, jumelle < 0), ((b + c, B1), 1, jumelle > 0)):
            bloc(f, m, x0, x1, z0, zt + c, SAIL, cotes="" if lib else ("G" if sg < 0 else "D"))
            if niv != 4 and not lib:
                o0, o1 = (x0 - OREILLE, x0) if sg < 0 else (x1, x1 + OREILLE)
                k1 = {0: zt + 0.01, 1: zt + 0.02, 2: zt + 0.05, 3: zt + 0.07}[niv]
                bloc(f, m, o0, o1, k1 - 0.30, k1, SAIL + 0.002, cotes=("GHB" if sg < 0 else "DHB"))
        bloc(f, m, A0, B1, zt + c, haut, SAIL, cotes=("" if niv == 4 else "H") + ("" if jumelle < 0 else "G") + ("" if jumelle > 0 else "D"))
        # Mouluration du linteau.
        e = 0.08
        if niv == 0:
            x = np.linspace(a - 0.055, b + 0.055, 13)
            moulure(f, m, np.c_[x, zt + 0.075 + 0.145 * (1 - ((x - u) / (w / 2 + 0.055)) ** 2)], HOTTE)
        elif niv == 1:
            moulure(f, m, [(a - 0.07, zt + 0.09), (b + 0.07, zt + 0.09)], HOTTE)
        elif niv in (2, 3):
            k = {2: 0.03, 3: 0.045}[niv]
            moulure(f, m, [(a - e, zt + 0.135 - k), (u, zt + 0.345 - k), (b + e, zt + 0.135 - k)], HOTTE)
            moulure(f, m, [(a - 0.02, zt + 0.044), (b + 0.02, zt + 0.044)], [(0, SAIL), (0, 0.05), (0.02, 0.05), (0.02, SAIL)])
        else:
            k = np.array([(-1, 0.15), (-0.45, 0.15), (-0.30, 0.165), (-0.16, 0.205), (-0.06, 0.265), (0, 0.33), (0.06, 0.265), (0.16, 0.205), (0.30, 0.165), (0.45, 0.15), (1, 0.15)])
            moulure(f, m, np.c_[u + k[:, 0] * (w / 2 + e), zt + k[:, 1] - 0.055], HOTTE)
            corniche_baie(f, m, A0 - (0 if jumelle < 0 else 0.13), B1 + (0 if jumelle > 0 else 0.13), 20.44, jumelle)
    tableau(f, m, a, b, z0, zt, prof, seuil=bool(porte), d=SAIL if pierre else 0.0)
    if niv == 0:
        persiennes(f, m, a, b, z0 + 0.015, zt - 0.01, -0.33, -0.14)
        fenetre(f, m, u, w, z0 + 0.01, zt - 0.03, -0.355)
        boite(f, m, a, b, zt - 0.03, zt, -0.40, -0.35, BLANC, cotes="")
    elif EPOQUE == 1932:  # avant les volets roulants : persiennes repliées comme au rez-de-chaussée
        persiennes(f, m, a, b, z0 + 0.015, zt - 0.01, -0.175, -0.025)
        fenetre(f, m, u, w, z0 + 0.012, zt - 0.005, -0.195, porte=0.62 if porte else 0.0, barre=0.70 if porte else 0.66)
    else:
        volet_roulant(f, m, a, b, z0 + 0.012, zt, -0.055, ouvert, projete)
        # Remplissage derrière le coffre, puis croisée.
        fenetre(f, m, u, w, z0 + 0.012, zt - 0.10, -0.195, porte=0.62 if porte else 0.0, barre=0.70 if porte else 0.66)


def corniche_baie(f, m, u0, u1, z, jumelle):
    """Bandeau mouluré au-dessus des baies du 4e."""
    p = np.array([(SAIL, 0.0), (0.05, 0.005), (0.06, 0.02), (0.10, 0.03), (0.135, 0.035), (0.15, 0.05), (0.15, 0.135), (0.13, 0.15), (0.0, 0.17)])
    z = z - 0.055
    n = [[u0, u1]] * len(p)
    f.grille(m.P(np.array(n), z + p[:, 1:], p[:, :1]), "facade", m.nom, np.array(n), z + p[:, 1:] - np.array([0, 0, 0, 0, 0, 0, 0, 0.0, 0.03])[:, None], [*m.n, 0], lisse=0.8)
    for i in range(len(p) - 1):
        m.relief([(u0, z + p[i, 1]), (u1, z + p[i, 1]), (u1, z + p[i + 1, 1]), (u0, z + p[i + 1, 1])], (p[i, 0] + p[i + 1, 0]) / 2)
    for e, sg, lib in ((u0, -1, jumelle < 0), (u1, 1, jumelle > 0)):
        if not lib:
            q = np.vstack([p, [[0, 0]]])
            f.poly(m.P(e, z + q[:, 1], q[:, 0]), "facade", m.nom, np.c_[e - sg * (0.004 + 0.15 - q[:, 0]), z + np.clip(q[:, 1], 0.01, 0.15)], [*(m.t * sg), 0])


# ---------------------------------------------------------------- assemblage
BAIES_A = [(1.54, 1.02), (4.625, 1.24), (7.75, 1.00), (9.05, 1.00), (12.145, 1.24)]
BAIES_C = [(2.17, 1.20), (4.505, 1.05), (6.30, 1.05), (8.655, 1.10)]
OUV_A = {1: [0.25, 1, 0.05, 0.0, 0.2], 2: [0.9, 0.85, 0.7, 0.6, 0.75], 3: [1, 0.8, 0.75, 0.0, 1], 4: [1, 1, 1, 1, 1]}
OUV_C = {1: [1, 1, 1, 1], 2: [0.97, 0.95, 0.92, 0.97], 3: [0.95, 0.9, 0.9, 0.3], 4: [0.35, 1, 0.95, 0.45]}
PORTES_A = {(2, 2): 10.80, (2, 3): 10.80, (4, 2): 17.55, (4, 3): 17.55}
PORTES_C = {(2, 1): 10.67, (2, 2): 10.67, (4, 1): 17.55, (4, 2): 17.55}
SOUP_A = [(1.14, 0.5), (2.11, 0.56), (4.66, 0.66), (7.75, 0.68), (9.05, 0.68), (12.1, 0.7)]
SOUP_C = [(2.13, 0.66), (4.50, 0.66), (6.30, 0.66), (8.66, 0.66)]
# Chaînes d'angle : blocs longs (z bas, z haut), lus sur l'orthophoto ; le reste est court.
CH_A0 = [(4.37, 4.75), (5.15, 5.53), (5.93, 6.32), (6.71, 7.09), (7.75, 8.13), (8.51, 8.92), (9.31, 9.70), (10.09, 10.47), (10.86, 11.25), (11.64, 12.03), (12.36, 12.72), (13.07, 13.46), (13.84, 14.23),
         (14.61, 15.00), (15.38, 15.77), (16.16, 16.56), (16.92, 17.32), (17.70, 18.10), (18.48, 18.88), (19.25, 19.66), (20.12, 20.42), (20.80, 21.12)]
CH_A1 = [(4.37, 4.75), (5.15, 5.53), (8.51, 8.92), (9.31, 9.70), (10.09, 10.47), (10.86, 11.25), (11.62, 12.02), (12.36, 12.72), (13.13, 13.52), (13.90, 14.30), (14.68, 15.08), (15.45, 15.85), (16.22, 16.62), (17.00, 17.40), (17.78, 18.18), (18.55, 18.95), (19.32, 19.70), (20.12, 20.50)]
CH_C0 = [(4.37, 4.75), (5.15, 5.53), (8.10, 8.47), (8.87, 9.23), (9.65, 10.00), (10.42, 10.80), (11.60, 11.95), (12.40, 12.76), (13.15, 13.52), (13.88, 14.28), (14.64, 15.04), (15.42, 15.80), (16.22, 16.60), (17.0, 17.36), (17.73, 18.12), (18.50, 18.88), (19.28, 19.66), (20.1, 20.4)]
CH_C1 = [(7.75, 8.13), (8.51, 8.92), (9.31, 9.70), (10.09, 10.47), (10.86, 11.25), (11.64, 12.03), (12.40, 12.76), (13.15, 13.52), (13.88, 14.28), (14.64, 15.04), (15.42, 15.80), (16.20, 16.58), (16.97, 17.36),
         (17.74, 18.12), (18.50, 18.90), (19.27, 19.75), (20.12, 20.42), (20.80, 21.12)]
Z_CORN, Z_SOCLE, Z_BAS = 21.12, 4.02, 2.72
CORNICHE = [(0.0, 21.10), (0.045, 21.115), (0.055, 21.17), (0.085, 21.19), (0.10, 21.235), (0.15, 21.275), (0.205, 21.295), (0.205, 21.315), (0.385, 21.32), (0.385, 21.215), (0.425, 21.215), (0.425, 21.50),
            (0.44, 21.525), (0.47, 21.60), (0.475, 21.70), (0.44, 21.715), (0.0, 21.66)]
BANDEAU = [(0.0, 7.09), (0.05, 7.10), (0.055, 7.155), (0.12, 7.175), (0.145, 7.215), (0.15, 7.245), (0.235, 7.255), (0.245, 7.27), (0.245, 7.315), (0.215, 7.335), (0.0, 7.365)]
TORE = [(0.09, 3.62), (0.15, 3.635), (0.18, 3.67), (0.188, 3.72), (0.17, 3.775), (0.13, 3.81), (0.055, 3.835), (0.05, 3.85), (0.05, 3.985), (0.035, 4.00), (0.0, 4.02)]
PLINTHE = [(0.15, Z_BAS), (0.15, 3.17), (0.135, 3.19), (0.09, 3.20)]
CORNICHE_T = [(0.0, 23.55), (0.05, 23.57), (0.06, 23.66), (0.12, 23.70), (0.16, 23.80), (0.24, 23.85), (0.25, 23.98), (0.30, 24.02), (0.30, 24.12), (0.0, 24.16)]


def complement(L, z0, z1):
    out, z = [], z0
    for a, b in sorted(L):
        if a > z + 1e-3:
            out.append((z, a, False))
        out.append((max(a, z), b, True))
        z = b
    if z < z1 - 1e-3:
        out.append((z, z1, False))
    return out


def chaine(f, m, bord, sg, longs, z0, z1, court=0.35, long_=0.475, d=0.022):
    """Chaîne d'angle en grès : harpes longues et courtes, à peine en saillie."""
    for a, b, l in complement(longs, z0, z1):
        w = long_ if l else court
        u0, u1 = (bord, bord + w) if sg > 0 else (bord - w, bord)
        bloc(f, m, u0, u1, a, b, d, cotes=("D" if sg > 0 else "G") + ("HB" if l else ""))


def allege(f, m, u, w):
    """Allège du rez-de-chaussée : cadre, panneau en creux, montants cannelés."""
    a, b, z0, z1 = u - w / 2 - JAMBE, u + w / 2 + JAMBE, Z_SOCLE, 4.535
    d = 0.035
    p0, p1, y0, y1 = a + 0.245, b - 0.245, z0 + 0.075, z1 - 0.055
    for q in ((a, b, z0, y0), (a, b, y1, z1), (a, p0, y0, y1), (p1, b, y0, y1)):
        face(f, m, *q, d)
    chant(f, m, "u", a, z0, z1, 0, d, -1, 1)
    chant(f, m, "u", b, z0, z1, 0, d, 1, -1)
    face(f, m, p0, p1, y0, y1, d - 0.022)
    for e, sg in ((p0, 1), (p1, -1)):
        chant(f, m, "u", e, y0, y1, d - 0.022, d, sg, -sg)
    for e, sg in ((y0, 1), (y1, -1)):
        chant(f, m, "z", e, p0, p1, d - 0.022, d, sg, -sg, larg=0.05)
    for x in (a, b):
        s = 1 if x == a else -1
        for i in range(4):
            c = x + s * (0.045 + i * 0.043)
            bloc(f, m, c - 0.013, c + 0.013, z0 + 0.03, z1 - 0.03, 0.056, base=d, cotes="GDH")


GRILLES = {("A", 7.75), ("A", 9.05), ("A", 12.1), ("C", 4.50), ("C", 6.30), ("C", 8.66)}


def soupiraux(f, m, L):
    """Soupiraux : creux et grille de fonte (relief de lames et cadre)."""
    for u, w in L:
        a, b, z0, z1 = u - w / 2, u + w / 2, 3.21, 3.55
        face(f, m, a, b, z0, z1, 0.0)
        for e, sg in ((a, 1), (b, -1)):
            chant(f, m, "u", e, z0, z1, 0.0, 0.09, sg, -sg)
        for e, sg in ((z0, 1), (z1, -1)):
            chant(f, m, "z", e, a, b, 0.0, 0.09, sg, -sg)
        cadre(f, m, a, b, z0, z1, [(0, 0.03), (0.02, 0.03), (0.02, 0.004)], "fer_ancien")
        for i in range(7):
            z = z0 + 0.045 + i * 0.042
            f.quad(m.P([a + 0.02, b - 0.02, b - 0.02, a + 0.02], [z, z, z + 0.026, z + 0.026], [0.022, 0.022, 0.004, 0.004]), "lames_bois", "0", [(0.5, 0.5)] * 4, [*m.n, 0.5])
        if (m.nom, u) in GRILLES:  # ferronnerie vue sur la photo : barre, deux boucles en cloche, quatre volutes
            zc, g = (z0 + z1) / 2 - 0.015, lambda q: m.P(u + q[:, 0], zc + q[:, 1], 0.055)
            plat(f, g(np.array([(-w / 2, 0.0), (w / 2, 0.0)])), m.n, 0.014, 0.012, "fer_vert")
            for s in (-1, 1):
                k = np.array([(-0.17, 0.008), (-0.115, 0.03), (-0.075, 0.09), (-0.035, 0.128), (0, 0.135), (0.035, 0.128), (0.075, 0.09), (0.115, 0.03), (0.17, 0.008)])
                plat(f, g(k * [1, s]), m.n, 0.010, 0.008, "fer_vert")
                for e in (-1, 1):
                    v = np.vstack([[(0.20, 0.004)], spirale(0.245, 0.055, 0.046, 0.016, -120, 200, 8)])
                    plat(f, g(v * [e * w / 0.68, s]), m.n, 0.010, 0.009, "fer_vert")


def retour(p, q, d=0.09):
    """Longueur à ajouter à un nu en saillie de d pour fermer l'angle entre deux murs."""
    c = float(np.dot(p.n[:2], q.n[:2]))
    return d * math.sqrt((1 - c) / (1 + c))


def grand_mur(m, baies, ouv, portes, soup, chg, chd, proj=(), jum=()):
    """Mur de brique complet."""
    f = forme("mur_" + m.nom)
    a, b = BORD[m.nom]
    trous = []
    for n in range(5):
        zt, zs = NIVEAUX[n]
        for i, (u, w) in enumerate(baies):
            trous.append((u - w / 2, u + w / 2, portes.get((n, i), zs), zt))
    if m is C:
        trous.append((9.42, C.L, Z_BAS, 7.12))  # portail
    for q in trous:
        m.relief([(q[0], q[2]), (q[1], q[2]), (q[1], q[3]), (q[0], q[3])], -0.05, force=True)
    mur_perce(f, m, a, b, Z_SOCLE - 0.02, Z_CORN, 0.0, trous)
    fin = 9.42 if m is C else b
    mur_perce(f, m, a - (retour(B, C) if m is C else 0), fin + (retour(A, B) if m is A else 0), 3.19, 3.63, 0.09, [(u - w / 2, u + w / 2, 3.21, 3.55) for u, w in soup])
    for bord, sg, L in ((a, 1, chg), (b, -1, chd)):
        if sg < 0 and m is C:
            chaine(f, m, b, -1, L, 7.37, Z_CORN, 0.52, 0.645)
            continue
        if sg < 0:
            chaine(f, m, b, -1, [q for q in L if q[1] < 7.09], Z_SOCLE, 7.09)
        chaine(f, m, bord, sg, [q for q in L if q[0] > 7.37], 7.37, Z_CORN)
    for n in range(5):
        for i, (u, w) in enumerate(baies):
            j = 1 if i in jum else (-1 if i - 1 in jum else 0)
            baie(f, m, u, w, n, ouv[n][i] if n else 1.0, portes.get((n, i)), (n, i) in proj, j)
        # Appuis
        i = 0
        while i < len(baies):
            k = i + 1 if i in jum else i
            u0, u1 = baies[i][0] - baies[i][1] / 2 - JAMBE, baies[k][0] + baies[k][1] / 2 + JAMBE
            if (n, i) not in portes:
                c = [] if n == 0 else [u0 + 0.095, u1 - 0.095] + ([(u0 + u1) / 2] if k > i else [])
                appui(f, m, u0 - OREILLE, u1 + OREILLE, NIVEAUX[n][1], c, h=0.11 if n else 0.105, chute=LEVRE[n])
            i = k + 1
    # Trumeau de grès des baies jumelées
    for i in jum:
        x0, x1 = baies[i][0] + baies[i][1] / 2 + 0.15, baies[i + 1][0] - baies[i + 1][1] / 2 - 0.15
        for n in range(5):
            z0 = portes.get((n, i), NIVEAUX[n][1])
            if x1 - x0 > 0.002:
                face(f, m, x0, x1, z0, {0: 7.095, 1: 10.33, 2: 13.80, 3: 17.17, 4: 20.44}[n], SAIL)
    for i, (u, w) in enumerate(baies):
        allege(f, m, u, w) if not (i in jum or i - 1 in jum) else None
    for i in jum:
        u, w = (baies[i][0] + baies[i + 1][0]) / 2, baies[i + 1][0] - baies[i][0] + baies[i][1]
        allege_double(f, m, baies[i], baies[i + 1])
    soupiraux(f, m, soup)
    # Bandeau plat du 4e, entre les baies
    x = a + 0.35
    for i, (u, w) in enumerate(baies):
        l, r = u - w / 2 - JAMBE, u + w / 2 + JAMBE
        if i - 1 not in jum:
            bloc(f, m, x, l, 19.765, 20.02, SAIL - 0.002, cotes="HB")
        x = r
    bloc(f, m, x, b - (0.52 if m is C else 0.35), 19.765, 20.02, SAIL - 0.002, cotes="HB")
    return f


def allege_double(f, m, g, d):
    a, b = g[0] - g[1] / 2 - JAMBE, d[0] + d[1] / 2 + JAMBE
    c = (g[0] + d[0]) / 2
    for u0, u1 in ((a, c), (c, b)):
        w = (u1 - u0) - 2 * JAMBE
        # moitié de l'allège commune : un panneau par baie
        u = (u0 + u1) / 2
        allege(f, m, u, w)


def pan_coupe():
    """Pan coupé B : grès appareillé, une baie par niveau, deux balcons d'angle."""
    f = forme("mur_B")
    a, b = BORD["B"]
    u, w = 1.00, 1.02
    portes = {(1, 0): 7.32, (3, 0): 14.10}
    niv = {0: (6.76, 4.68), 1: (9.96, 7.32), 2: (13.33, 11.50), 3: (16.69, 14.10), 4: (20.00, 18.38)}
    trous = [(u - w / 2, u + w / 2, zs, zt) for zt, zs in niv.values()]
    for q in trous:
        B.relief([(q[0], q[2]), (q[1], q[2]), (q[1], q[3]), (q[0], q[3])], -0.05, force=True)
    mur_perce(f, B, a, b, Z_SOCLE - 0.02, 21.6, 0.0, trous)
    mur_perce(f, B, a - retour(A, B), b + retour(B, C), 3.19, 3.63, 0.09, [(u - 0.34, u + 0.34, 3.21, 3.55)])
    for n, (zt, zs) in niv.items():
        baie(f, B, u, w, n, 1.0 if n != 2 else 0.9, portes.get((n, 0)), pierre=False)
        if n in (0, 2, 4):
            appui(f, B, u - 0.62, u + 0.62, zs, [], h=0.11, chute=LEVRE[n])
        if n in (2, 3):
            moulure(f, B, [(u - w / 2 - 0.08, zt + 0.135), (u, zt + 0.345), (u + w / 2 + 0.08, zt + 0.135)], [(o, d - SAIL) for o, d in HOTTE])
        if n == 4:
            moulure(f, B, [(u - w / 2 - 0.10, zt + 0.15), (u + w / 2 + 0.10, zt + 0.15)], [(o, d - SAIL) for o, d in HOTTE])
    p0, p1, y0, y1 = u - 0.43, u + 0.43, 4.10, 4.48
    bloc(f, B, u - 0.52, u + 0.52, Z_SOCLE, y0, 0.03, cotes="GD"), bloc(f, B, u - 0.52, u + 0.52, y1, 4.56, 0.03, cotes="GD")
    bloc(f, B, u - 0.52, p0, y0, y1, 0.03, cotes="GD"), bloc(f, B, p1, u + 0.52, y0, y1, 0.03, cotes="GD")
    soupiraux(f, B, [(u, 0.68)])


def balcons():
    # C : 2e et 4e, trois consoles. Hauteurs, saillies et largeurs relevées au LiDAR 2025.
    n = lambda a, b: [(a + 0.42, b - 0.0)]
    balcon_droit(C, "balcon_C", 5.40, 4.28, 0.95, (10.65, 17.53), (3.60, 5.40, 7.20), (2, 10, 2), [(0.40, 1.78, 0.16, 0.74), (2.32, 3.70, 0.16, 0.74)])
    balcon_droit(A, "balcon_A", 8.40, 3.47, 0.95, (10.78, 17.53), (6.90, 9.90), (2, 8, 2), [(0.42, 1.55, 0.16, 0.74), (1.75, 2.88, 0.16, 0.74)])
    # B : balcon d'angle sur les trois murs, au 1er et au 3e.
    ua, uc = 13.72, 0.70
    inst = [0.0, 14.05 - 7.25]
    pr = 0.93

    def coins(r):
        return np.array([A.P(ua + r, 0, 0)[:2], A.P(ua + r, 0, pr - r)[:2], bout(1, pr - r), bout(2, pr - r), C.P(uc - r, 0, pr - r)[:2], C.P(uc - r, 0, 0)[:2]])
    N = [-A.t, A.n, B.n, C.n, C.t]
    f = forme("balcon_B_pierre", inst)
    dalle_angle(f, coins, 7.25, N)
    console(f, "balcon_B_consoleA", A, 14.02, 7.085, l=0.24)
    console(f, "balcon_B_consoleC", C, 0.36, 7.085, l=0.24)
    console(f, "balcon_B_clef", B, 1.00, 7.085, l=0.30, prof=[(0.30, 0.0), (0.30, -0.05), (0.26, -0.07), (0.255, -0.13), (0.20, -0.21), (0.15, -0.29), (0.13, -0.33), (0.125, -0.36), (0.0, -0.37)], vol=False)
    garde_corps(forme("balcon_B_fer", inst), coins, 7.25, N, (2, 3, 7, 2, 2))
    # Jardinières du 2e, côté rue du Jeu-de-Paume (vues en 2025 et 2026).
    if EPOQUE == 1932:
        return
    j = forme("jardinieres")
    for u, mat, n_, coul in ((6.47, "plastique_vert", 34, "plante_verte"), (7.06, "terre_cuite", 46, "plante_claire")):
        jardiniere(j, u, 11.40, 0.93, mat, n_, coul)


def jardiniere(j, u, z, d, mat, nb, coul):
    """Bac accroché au garde-corps : coque, rebord, fond, terre et plantes basses."""
    p = np.array([(-0.075, 0), (0.075, 0), (0.095, 0.15), (0.108, 0.155), (0.108, 0.185), (0.09, 0.185), (0.085, 0.15)])
    la = lambda h: 0.235 + (h - 0.09) * 0.25
    for sg in (-1, 1):  # devant, derrière
        q = p[1:] * [sg, 1]
        w = la(q[:, 1:]) * np.array([[-1, 1]])
        j.grille(C.P(u + w, z + q[:, 1:], d + q[:, :1]), mat, "0", 0.5, 0.5, [*(C.n * sg), 0], lisse=0.9)
        e = p[1:5]
        r = np.vstack([e * [-1, 1], e[::-1]])
        j.poly(C.P(u + sg * la(r[:, 1]), z + r[:, 1], d + r[:, 0]), mat, "0", np.full((len(r), 2), 0.5), [*(C.t * sg), 0])
    x = la(0.0)
    j.quad(C.P([u - x, u + x, u + x, u - x], z, [d - 0.075, d - 0.075, d + 0.075, d + 0.075]), mat, "0", [(0.5, 0.5)] * 4, [0, 0, -1])
    x = la(0.16)
    j.quad(C.P([u - x, u + x, u + x, u - x], z + 0.163, [d + 0.088, d + 0.088, d - 0.088, d - 0.088]), "terreau", "0", [(0.5, 0.5)] * 4, [0, 0, 1])
    # Touffes : tiges arquées portant des feuilles pliées, quelques-unes retombent devant.
    for i in range(nb):
        x0, y0 = rng.uniform(-0.2, 0.2), rng.uniform(-0.06, 0.07)
        a, l = rng.uniform(0, 2 * np.pi), rng.uniform(0.07, 0.17)
        pen = rng.uniform(0.25, 0.9)
        for k in range(3):
            t = (k + 1.2) / 3.6 * l
            c = np.array([x0 + t * pen * np.cos(a), y0 + t * pen * np.sin(a), 0.165 + t * (1.1 - 0.55 * pen * t / l * 2)])
            b, f = a + (k - 1) * 1.9 + rng.uniform(-0.5, 0.5), rng.uniform(0.022, 0.038)
            ax = np.array([np.cos(b), np.sin(b), rng.uniform(-0.2, 0.6)])
            ax /= np.linalg.norm(ax)
            co = np.cross(ax, [0, 0, 1.0])
            co /= np.linalg.norm(co)
            up = np.cross(co, ax)
            q = np.array([c, c + ax * f + co * f * 0.55 + up * 0.006, c + ax * 2 * f, c + ax * f - co * f * 0.55 + up * 0.006])
            P = C.P(u + q[:, 0], z + q[:, 2], d + q[:, 1])
            n = np.cross(P[1] - P[0], P[3] - P[0])
            m_ = coul if rng.random() < 0.8 else "plante_seche"
            j.quad(P, m_, "0", [(0.5, 0.5)] * 4, n)
            j.quad(P - 0.0008 * n / np.linalg.norm(n), m_, "0", [(0.5, 0.5)] * 4, -n)


def dalle_angle(f, coins, z, N):
    dalle(f, "balcon_B", coins, z, N, None)


TEINTES = ("chene_porte", "gres_porte")  # matières scannées, teintées par sommet (COLOR_0)
TEX = ROOT / "assets" / "textures"
AXE_P, DP0 = 10.11, 0.034  # axe de la porte ; écart entre le nu de la fiche et celui mesuré au LiDAR


def entree_1905(f, m):
    """Entrée sculptée relevée sur une photo dégagée de 2012 : tracés de blender/krut/entree.py, matières du lot."""
    sys.path.insert(0, str(ROOT / "blender"))
    from krut import facade as K, ornament as O, windows as W
    from krut.mesh import Frame, Mesh
    fi = json.loads((ROOT / "data" / "buildings" / "2B813064.json").read_text())["states"][0]["facades"][2]
    o = next(o for o in fi["openings"] if o["t"] == "porte")
    F, M = Frame(fi["a"], fi["b"]), Mesh()
    S, G = K.style(fi, F.L), O.Local.of(M, F, 0, seed=5)
    G.z0 = S["z0"]
    b = W.Bay(o, S)
    b.gap = (9.0, 9.0)
    W.build(G, b)
    q = M.arrays()
    P, N = (q["P"] - G.o) @ G.R.T, q["N"] @ G.R.T
    P[..., 2] += DP0
    c = linear((q["C"] * 255).astype("f4").reshape(-1, 1, 3)).reshape(-1, 3, 3)
    garde = P[..., 2].max(1) > -0.32
    u, z, d = P[..., 0], P[..., 1], P[..., 2]
    alea = 0.5 + 0.25 * (np.sin(u * 37 + 1.3 * np.sin(z * 2.1)) + np.sin(u * 83 + 2))  # coulures étroites
    use = 0.35 if EPOQUE == 1932 else 1.0
    for src, dst in (("bois_peint", "chene_porte"), ("gres_taille", "gres_porte"), ("dalle_granit", "gres_porte"), ("verre", "vitrage_porte"), ("fer_forge", "fer"), ("metal_peint", "tole_noire"), ("metal", "laiton")):
        k = (q["M"] == src) & garde
        if src == "bois_peint":  # poussière et pluie en bas, crasse dans les creux du haut
            s = 1 - use * 0.30 * np.clip((3.62 - z) / 0.5, 0, 1) * (0.5 + 0.5 * alea) - 0.16 * np.clip((z - 5.5) / 0.4, 0, 1)
            s = s * (1 - 0.10 * use * alea)
        elif src == "dalle_granit":  # marche : gris moyen, usée et salie
            s = np.where(N[..., 1] > 0.7, 0.62, 0.42) * (1 - 0.2 * alea)
        else:  # grès : suie sous le linteau, coulures, pied mouillé
            s = 1 - 0.22 * np.clip(-N[..., 1], 0, 1) - 0.16 * alea * np.clip((z - 5.2) / 0.7, 0, 1) - 0.22 * np.clip((3.45 - z) / 0.4, 0, 1)
        s = np.clip(s, 0.3, 1)[..., None]
        V, n, uv, C_ = m.P(u[k], z[k], d[k]), N[k] @ np.array([[*m.t, 0], [0, 0, 1], [*m.n, 0]]), q["UV"][k], np.clip(2 * c * s, 0, 1)[k]
        if not len(V):
            continue
        i = [0, 1, 2, 2]
        if dst in TEINTES:
            uv = np.concatenate([uv / (1.2 if src == "bois_peint" else 4.0 if src == "dalle_granit" else 3.25), C_], -1)
        f.f.setdefault((dst, "0"), []).append((V[:, i], n[:, i], uv[:, i]))


def portail():
    """Entrée au 1 : encadrement de grès, linteau échancré à fronton daté, imposte vitrée, porte de chêne sculpté."""
    f = forme("portail")
    m = C
    a, b, L = AXE_P - 0.5275, AXE_P + 0.5275, C.L
    d = 0.04
    zp0, zi0, zi1 = 3.15, 6.105, 6.77
    u = (a + b) / 2
    x = np.linspace(a, b, 13)
    zz = np.full(13, zi1)
    za = 6.93 - 0.11 * ((x - u) / ((b - a) / 2)) ** 2
    m.relief([(a, zp0), (b, zp0), (b, 5.9), (a, 5.9)], -0.23, force=True)
    m.relief([(a, zi0), (b, zi0), *zip(x[::-1], zz[::-1])], -0.24, force=True)
    entree_1905(f, m)
    for u0, u1 in ((9.4225, a), (b, L)):
        face(f, m, u0, u1, zi0, 7.12, d)
        face(f, m, u0, u1, Z_BAS, zp0 + 0.02, d - 0.002)
        for e, sg in ((u0, -1), (u1, 1)):  # flancs du pied, jusqu'au sol
            chant(f, m, "u", e, Z_BAS, zp0 + 0.02, -0.32, d - 0.002, sg, -sg, larg=0.14)
    face(f, m, b + 0.158, L, zp0, zi0, d - 0.001)  # reste de pierre contre l'immeuble voisin
    chant(f, m, "u", 9.4225, zp0, 7.12, -0.05, d, -1, 1, larg=0.12)
    chant(f, m, "u", L, zp0, 7.12, -0.05, d, 1, -1, larg=0.12)
    f.quad(m.P([9.25, 9.50, 9.50, 9.25], [Z_BAS, Z_BAS, 4.15, 4.15], -0.012), "facade", "C", [(9.45, 2.8), (9.55, 2.8), (9.55, 3.8), (9.45, 3.8)], [*m.n, 0])  # fond du joint
    for i in range(12):  # linteau de l'imposte
        f.quad(m.P([x[i], x[i + 1], x[i + 1], x[i]], [zz[i], zz[i + 1], 7.12, 7.12], d), "facade", "C", [(x[i], zz[i]), (x[i + 1], zz[i + 1]), (x[i + 1], 7.12), (x[i], 7.12)], [*m.n, 0])
        f.quad(m.P([x[i], x[i + 1], x[i + 1], x[i]], [zz[i], zz[i + 1], zz[i + 1], zz[i]], [d, d, -0.24, -0.24]), "facade", "C", [(x[i], zz[i] + 0.01), (x[i + 1], zz[i + 1] + 0.01), (x[i + 1], zz[i + 1] + 0.12), (x[i], zz[i] + 0.12)], [0, 0, -1])
    m.relief([(a, zz[0]), *zip(x, zz), (b, 7.12), (a, 7.12)], d)
    moulure(f, m, np.c_[np.linspace(a - 0.02, b + 0.02, 13), za], [(o, q + d - SAIL) for o, q in HOTTE])
    f.f[("gres_porte", "0")].append((m.P([a, b, b, a], zi0, [d, d, -0.27, -0.27])[None], np.tile([0, 0, 1.0], (1, 4, 1)), np.array([[(0.1, 0.1, 0.6, 0.52, 0.41), (0.4, 0.1, 0.6, 0.52, 0.41), (0.4, 0.2, 0.5, 0.43, 0.34), (0.1, 0.2, 0.5, 0.43, 0.34)]])))  # dessus du linteau
    f.quad(m.P([a - 0.03, b + 0.03, b + 0.03, a - 0.03], zp0 - 0.004, [d, d, -0.45, -0.45]), "granit", "0", [(0.5, 0.5)] * 4, [0, 0, 1])  # seuil sous le vantail
    f.quad(m.P([a - 0.03, b + 0.03, b + 0.03, a - 0.03], [zp0 - 0.01, zp0 - 0.01, zi0, zi0], -0.34), "tole_noire", "0", [(0.5, 0.5)] * 4, [*m.n, 0])  # noir derrière les jours
    for e, sg in ((a, 1), (b, -1)):
        chant(f, m, "u", e, zi0, zz[0], -0.24, d, sg, -sg, larg=0.15)
    # Plaque du numéro, sur le piédroit de gauche
    if EPOQUE != 1932:  # plaque du numéro
        boite(f, m, 9.455, 9.545, 5.62, 5.76, d, d + 0.006, "email_bleu", biseau=0.002)
        boite(f, m, 9.494, 9.507, 5.65, 5.73, d + 0.006, d + 0.0075, "menuiserie", biseau=0.0005)
    # Imposte : châssis de chêne à deux carreaux moulurés
    pr = [(0, -0.20), (0.045, -0.20), (0.055, -0.212), (0.055, -0.226)]
    cadre(f, m, a, b, zi0, zi1, [(0, -0.185), (0.02, -0.185), (0.026, -0.2)], "chene")
    for s0, s1 in ((a + 0.02, u), (u, b - 0.02)):
        cadre(f, m, s0, s1, zi0 + 0.02, zi1 - 0.02, pr, "chene")
        vitre(m, s0 + 0.055, s1 - 0.055, zi0 + 0.075, zi1 - 0.075, -0.224, rideau=0.0)
    boite(f, m, u - 0.022, u + 0.022, zi0 + 0.03, zi1 - 0.03, -0.21, -0.188, "chene", biseau=0.006)


def bourrelet(f, m, tr, l, d0, e, pg, st, mat="detail"):
    """Baguette en relief le long d'un tracé, sur la porte."""
    c = np.asarray(tr, "f8")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.c_[t[:, 1], -t[:, 0]]
    q = [(-0.5, 0.0), (-0.35, 0.8), (0.0, 1.0), (0.35, 0.8), (0.5, 0.0)]
    U = np.array([c[:, 0] + n[:, 0] * o * l for o, _ in q])
    Z = np.array([c[:, 1] + n[:, 1] * o * l for o, _ in q])
    D = np.repeat(np.array([[d0 + h * e] for _, h in q]), len(c), 1)
    f.grille(m.P(U, Z, D), mat, pg, *st(U, Z), [*m.n, 0], lisse=0.6)


def descentes():
    f = forme("descentes")
    q = lambda u, z, d: C.P(u, z, d)
    r = 0.05
    tube(f, [q(10.16, 21.20, 0.30), q(10.20, 21.12, 0.28), q(10.32, 21.05, 0.22), q(10.52, 21.00, 0.12), q(10.68, 20.90, 0.085), q(10.74, 20.75, 0.085)], r, "zinc", 10)
    tube(f, [q(10.74, 20.75, 0.085), q(10.74, 12.0, 0.085), q(10.74, 4.6, 0.10), q(10.74, 2.95, 0.12)], r, "zinc", 10)
    for z in (20.5, 18.4, 16.3, 14.2, 12.1, 10.0, 7.9, 5.8, 3.9):
        tube(f, [q(10.74, z - 0.018, 0.085 if z > 5 else 0.108), q(10.74, z + 0.018, 0.085 if z > 5 else 0.108)], r + 0.007, "zinc", 10)
        boite(f, C, 10.73, 10.75, z - 0.01, z + 0.01, 0.0, 0.06, "zinc", cotes="GDHB")


# ---------------------------------------------------------------- toiture
def pente(m, d):
    """Hauteur du versant (LiDAR 2025) à la distance d en arrière du nu."""
    return 21.66 + (1.225 if m is A else 1.005) * d


FAITE = {"A": 3.02, "C": 3.62}


def toiture():
    f = forme("toiture")
    # Arête d'angle : A et C se coupent derrière la tourelle.
    def angle(d1, d2):
        M = np.array([A.n, C.n])
        return np.linalg.solve(M, [A.n @ A.a + A.off - d1, C.n @ C.a + C.off - d2])
    zf = pente(A, FAITE["A"])
    for m in (A, C):
        F_ = FAITE[m.nom]
        zf = pente(m, F_)
        fin = A.L if False else None
        pts = []
        for d in (0.02, F_, 6.5):
            z = pente(m, d) if d <= F_ else zf - (d - F_) * 0.95
            da = (z - 21.66) / 1.225 if d <= F_ else FAITE["A"] + (d - F_)
            dc = (z - 21.66) / 1.005 if d <= F_ else FAITE["C"] + (d - F_)
            x = angle(da, dc)
            e = m.P(0.0 if m is A else m.L, 0, -d)[:2]
            pts.append((e, x, z, d))
        s = 0
        for (e0, x0, z0, d0), (e1, x1, z1, d1) in zip(pts[:-1], pts[1:]):
            l = math.hypot(d1 - d0, z1 - z0)
            us = [m.u(q) / 2.4 for q in (e0, x0, x1, e1)]
            q = np.array([[*e0, z0, us[0], -s / 2.4], [*x0, z0, us[1], -s / 2.4], [*x1, z1, us[2], -(s + l) / 2.4], [*e1, z1, us[3], -(s + l) / 2.4]])
            # Le versant s'arrête au nu du pan coupé.
            h = (q[:, :2] - B.a) @ B.n - B.off + 0.05
            r = []
            for i in range(4):
                j = (i + 1) % 4
                if h[i] <= 0:
                    r.append(q[i])
                if h[i] * h[j] < 0:
                    r.append(q[i] + (q[j] - q[i]) * h[i] / (h[i] - h[j]))
            r = np.array(r)
            f.poly(r[:, :3], "ardoise", "0", r[:, 3:], [0, 0, 1])
            s += l
        # Faîtage de zinc
        tube(f, [[*pts[1][0], pts[1][2] + 0.01], [*pts[1][1], pts[1][2] + 0.01]], 0.06, "zinc", 8)
    # Pignon mitoyen au-dessus du 3 : enduit, chaîne de brique à l'arête, couvertine
    L = C.L
    prof = [(0.0, 18.5), (0.0, 21.95), (0.22, 22.16), (FAITE["C"], pente(C, FAITE["C"]) + 0.28), (6.5, pente(C, FAITE["C"]) + 0.28 - 2.7), (6.5, 18.5)]
    P = C.P(L, [z for _, z in prof], [-d + 0.0 for d, _ in prof])
    f.poly(P, "enduit_pignon", "0", [(d / 1.5, -z / 1.5) for d, z in prof], [*C.t, 0])
    Q = C.P(L - 0.32, [z for _, z in prof], [-d for d, _ in prof])
    f.poly(Q, "enduit_pignon", "0", [(d / 1.5, -z / 1.5) for d, z in prof], [*-C.t, 0])
    f.quad(C.P([L - 0.32, L, L, L - 0.32], [21.6, 21.6, 21.95, 21.95], 0.0), "enduit_pignon", "0", [(0, 0), (0.2, 0), (0.2, 0.25), (0, 0.25)], [*C.n, 0])
    for (d0, z0), (d1, z1) in zip(prof[1:4], prof[2:5]):
        v = np.array([[(L - 0.37, z0, -d0), (L + 0.05, z0, -d0)], [(L - 0.37, z1, -d1), (L + 0.05, z1, -d1)]])
        haut, bas_ = C.P(v[..., 0], v[..., 1] + 0.05, v[..., 2]), C.P(v[..., 0], v[..., 1] - 0.005, v[..., 2])
        f.grille(haut, "couvertine", "0", 0.5, 0.5, [0, 0, 1])
        for i, sg in ((0, -1), (1, 1)):
            f.quad([haut[0, i], haut[1, i], bas_[1, i], bas_[0, i]], "couvertine", "0", [(0.5, 0.5)] * 4, [*(C.t * sg), 0])
    f.quad(np.array([*C.P([L - 0.37, L + 0.05], 22.0, 0.0), *C.P([L + 0.05, L - 0.37], 21.945, 0.0)]), "couvertine", "0", [(0.5, 0.5)] * 4, [*C.n, 0])
    # Mur d'about côté place, au début de A
    prof = [(0.0, 18.5), (0.0, 21.7), (FAITE["A"], pente(A, FAITE["A"]) + 0.12), (6.5, 22.2), (6.5, 18.5)]
    f.poly(A.P(0.0, [z for _, z in prof], [-d for d, _ in prof]), "enduit_pignon", "0", [(d / 1.5, -z / 1.5) for d, z in prof], [*-A.t, 0])
    # Arrière simple (non vu de la rue)
    a0, c1 = A.P(0, 0, -6.5)[:2], C.P(L, 0, -6.5)[:2]
    x = angle(6.5, 6.5)
    for p, q, m in ((a0, x, A), (x, c1, C)):
        f.quad([[*p, 2.8], [*q, 2.8], [*q, 22.5], [*p, 22.5]], "enduit_pignon", "0", [(0, 0), (6, 0), (6, -13), (0, -13)], [*-m.n, 0])
    for m, u, sg in ((A, 0.0, -1), (C, L, 1)):
        q = m.P(u, [2.8, 2.8, 18.5, 18.5], [0.0, -6.5, -6.5, 0.0])
        f.quad(q, "enduit_pignon", "0", [(0, 0), (4.3, 0), (4.3, -10.5), (0, -10.5)], [*(m.t * sg), 0])
    # Souches de cheminée
    for x, y, w, l, top, m in ((65.7, 148.5, 0.5, 0.9, 25.28, A), (60.9, 147.4, 0.5, 0.9, 25.37, A), (71.5, 148.6, 0.5, 1.4, 24.88, A), (*(C.P(C.L - 0.3, 0, -4.45)[:2]), 0.95, 0.45, 26.2, C)):
        souche(f, x, y, w, l, top, m)
    for m, us, r in ((A, (1.57, 4.70, 8.42, 12.15), -0.05), (C, (2.20, 4.55, 6.33, 8.68), -0.10)):
        for u in us:
            lucarne(f, m, u, r)


def souche(f, x, y, w, l, top, m):
    c, z0 = np.array([x, y]), 22.0
    q = np.array([c + m.t * a * l / 2 + m.n * b * w / 2 for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        g = np.linalg.norm(r - p)
        u0 = 2.45 + 0.2 * i
        f.quad([[*p, z0], [*r, z0], [*r, top], [*p, top]], "facade", "A", [(u0, 14.0), (u0 + g * 0.8, 14.0), (u0 + g * 0.8, 14.0 + top - z0), (u0, 14.0 + top - z0)], [*((p + r) / 2 - c), 0])
        k = c + (q - c) * 1.12
        p, r = k[i], k[(i + 1) % 4]
        f.quad([[*p, top - 0.02], [*r, top - 0.02], [*r, top + 0.09], [*p, top + 0.09]], "couvertine", "0", [(0.5, 0.5)] * 4, [*((p + r) / 2 - c), 0])
    f.quad(np.c_[k, np.full(4, top + 0.09)], "couvertine", "0", [(0.5, 0.5)] * 4, [0, 0, 1])
    f.quad(np.c_[k, np.full(4, top - 0.02)], "couvertine", "0", [(0.5, 0.5)] * 4, [0, 0, -1])
    for s in (-0.25, 0.25):
        b = c + m.t * s * l
        tube(f, [[*b, top + 0.05], [*b, top + 0.34]], 0.09, "terre_cuite", 10)


def lucarne(f, m, u, r):
    """Lucarne à toit cintré de zinc, façade peinte, croisée et store."""
    w, z0, ze, zh = 1.12, 21.68, 23.30, 23.62
    a, b = u - w / 2, u + w / 2
    x = np.linspace(-1, 1, 15)
    arc = lambda e, dz=0.0: np.c_[u + x * (w / 2 + e), ze + dz + (zh - ze) * (1 - x**2)]
    oa, ob, oz0, oz1 = u - 0.41, u + 0.41, 22.02, 23.10
    q = np.array([(0.5, 0.5)] * 4)
    for r0 in ((a, oa, z0, ze), (ob, b, z0, ze), (oa, ob, z0, oz0), (oa, ob, oz1, ze)):
        f.quad(m.P([r0[0], r0[1], r0[1], r0[0]], [r0[2], r0[2], r0[3], r0[3]], r), "peinture_lucarne", "0", q, [*m.n, 0])
    p = np.vstack([[(a, ze)], arc(0), [(b, ze)]])
    f.poly(m.P(p[1:-1, 0], p[1:-1, 1], r), "peinture_lucarne", "0", np.full((15, 2), 0.5), [*m.n, 0])
    for e, sg in ((oa, 1), (ob, -1)):
        f.quad(m.P(e, [oz0, oz1, oz1, oz0], [r, r, r - 0.12, r - 0.12]), "peinture_lucarne", "0", q, [*(m.t * sg), 0])
        boite(f, m, e - 0.05, e + 0.05, oz0 - 0.02, oz1 + 0.06, r, r + 0.025, "peinture_lucarne", biseau=0.008)
    f.quad(m.P([oa, ob, ob, oa], oz1, [r, r, r - 0.12, r - 0.12]), "peinture_lucarne", "0", q, [0, 0, -1])
    boite(f, m, oa - 0.09, ob + 0.09, oz0 - 0.07, oz0, r - 0.12, r + 0.06, "peinture_lucarne", biseau=0.008)
    boite(f, m, oa - 0.05, ob + 0.05, oz1, oz1 + 0.09, r, r + 0.03, "peinture_lucarne", biseau=0.008)
    if EPOQUE != 1932 and rng.random() < 0.6:
        h = 0.35 + 0.65 * float(rng.random())
        U = np.array([[oa, ob]] * 2)
        Y = np.array([[oz1] * 2, [oz1 - (oz1 - oz0) * h] * 2])
        f.grille(m.P(U, Y, r - 0.05), "store_toile", "0", np.array([[0, 0.8 / VOLET_W]]), np.array([[0.0], [h * 1.08 / VOLET_H]]), [*m.n, 0])
    fenetre(f, m, u, 0.82, oz0, oz1, r - 0.10)
    # Jouées d'ardoise et toit cintré
    for e, sg in ((a, -1), (b, 1)):
        d1 = (ze - 21.66) / (1.225 if m is A else 1.005)
        f._tri(m.P(e, [z0, ze, ze], [r, r, -d1]), np.array([(0, 0), (0, -0.6), (0.5, -0.6)]), "zinc_plat", "0", np.array([*(m.t * sg), 0]))
    fond = (zh + 0.1 - 21.66) / (1.225 if m is A else 1.005)
    o = 0.09
    G = np.array([m.P(arc(o)[:, 0], arc(o)[:, 1] + 0.03, r + 0.10), m.P(arc(o)[:, 0], arc(o)[:, 1] + 0.06, r + 0.08), m.P(arc(o)[:, 0], arc(o)[:, 1] + 0.06, -fond)])
    f.grille(G, "zinc_plat", "0", 0.5, 0.5, [0, 0, 1], lisse=0.8)
    f.grille(np.array([m.P(arc(o)[:, 0], arc(o)[:, 1] + 0.03, r + 0.10), m.P(arc(o)[:, 0], arc(o)[:, 1] - 0.07, r + 0.10)]), "peinture_lucarne", "0", 0.5, 0.5, [*m.n, 0], lisse=0.8)
    f.grille(np.array([m.P(arc(o)[:, 0], arc(o)[:, 1] - 0.07, r + 0.10), m.P(arc(o)[:, 0], arc(o)[:, 1] - 0.07, r - 0.9)]), "peinture_lucarne", "0", 0.5, 0.5, [0, 0, -1], lisse=0.8)


def tourelle():
    """Tourelle d'angle : corps carré en encorbellement, baies jumelées cintrées, corniche peinte, flèche d'ardoise."""
    f = forme("tourelle")
    u, demi, front, z0, z1 = 1.00, 1.25, 0.31, 21.30, 24.12
    c = B.P(u, 0, front - demi)[:2]
    axes = [B.n, B.t, -B.n, -B.t]

    class Pan:
        def __init__(s, n):
            s.n = n
            s.t = np.array([-n[1], n[0]])

        def P(s, u, z, d):
            u, z, d = np.broadcast_arrays(*(np.asarray(v, "f8") for v in (u, z, d)))
            q = c + s.t * u[..., None] + s.n * (d + demi)[..., None]
            return np.concatenate([q, z[..., None]], -1)

    def zone(f, p, a, b, y0, y1, d, src, o=None):
        """Rectangle habillé d'une zone propre de l'orthophoto : src = (mur, u, z)."""
        f.quad(p.P([a, b, b, a], [y0, y0, y1, y1], d), "facade", src[0], [(src[1], src[2]), (src[1] + b - a, src[2]), (src[1] + b - a, src[2] + y1 - y0), (src[1], src[2] + y1 - y0)], [*p.n, 0])
    for k, n in enumerate(axes):
        p = Pan(n)
        ow, z_a, z_i, ec = 0.46, 21.95, 22.84, 0.41
        rr = ow / 2
        xs = [-demi, -ec - rr, -ec + rr, ec - rr, ec + rr, demi]
        pt = 23.35
        for i in range(5):  # trumeaux et allèges
            br = ("A", 2.42 + 0.0 * i, 14.4 + 0.777 * k)
            if i in (1, 3):
                zone(f, p, xs[i], xs[i + 1], z0, z_a, 0.0, br)
                t = np.linspace(np.pi, 0, 11)
                m_ = (xs[i] + xs[i + 1]) / 2
                X, Z = m_ + rr * np.cos(t), z_i + rr * np.sin(t)
                for j in range(10):
                    U, Y = [X[j], X[j + 1], X[j + 1], X[j]], [Z[j], Z[j + 1], z1, z1]
                    f.quad(p.P(U, Y, 0.0), "facade", "A", [(2.42 + a - xs[i], 14.4 + y - z0) for a, y in zip(U, Y)], [*p.n, 0])
                tr = np.vstack([[(xs[i], z_a)], np.c_[X, Z], [(xs[i + 1], z_a)]])
                f.grille(p.P(np.array([tr[:, 0]] * 2), np.array([tr[:, 1]] * 2), np.array([[0.0], [-0.18]])), "gres_uni", "0", 0.5, 0.5, None)
                V, N, uv = f.f[("gres_uni", "0")][-1]
                if (N.mean((0, 1))[:2] @ n) != 0 and ((V[0].mean(0)[:2] - c) @ p.t - m_) * (N[0, 0, :2] @ p.t) > 0:
                    f.f[("gres_uni", "0")][-1] = (V[:, ::-1], -N[:, ::-1], uv[:, ::-1])
                # Archivolte de grès
                for (o0, d0), (o1, d1) in zip([(0.0, 0.03), (0.12, 0.03)], [(0.12, 0.03), (0.12, 0.0)]):
                    pts = lambda o: np.vstack([[(xs[i] - o, z_a)], np.c_[m_ + (rr + o) * np.cos(t), z_i + (rr + o) * np.sin(t)], [(xs[i + 1] + o, z_a)]])
                    q0, q1 = pts(o0), pts(o1)
                    f.grille(np.array([p.P(q0[:, 0], q0[:, 1], d0), p.P(q1[:, 0], q1[:, 1], d1)]), "gres_uni", "0", 0.5, 0.5, [*n, 0])
                if k != 2:
                    d = -0.16
                    zz = z_i + rr
                    cadre(f, p, xs[i], xs[i + 1], z_a, zz, [(0, d), (0.045, d), (0.055, d - 0.02)], BLANC)
                    boite(f, p, xs[i] + 0.05, xs[i + 1] - 0.05, 22.60, 22.635, d - 0.02, d - 0.002, BLANC)
                    NV[0] += 1
                    g = forme(f"vitre_T_{NV[0]:03d}", extras=dict(piece=round(0.2 + 0.1 * k, 2), rideau=0.0))
                    g.quad(p.P([xs[i] + 0.05, xs[i + 1] - 0.05, xs[i + 1] - 0.05, xs[i] + 0.05], [z_a + 0.05] * 2 + [zz - 0.05] * 2, d - 0.015), "verre_f1", "0", [(0, 0), (1, 0), (1, 1), (0, 1)], [*n, 0])
                    boite(f, p, xs[i] - 0.13, xs[i + 1] + 0.13, z_a - 0.12, z_a, 0.0, 0.09, "gres_uni", biseau=0.01)
            else:
                zone(f, p, xs[i], xs[i + 1], z0, z1, 0.0, ("A", 2.42 + (0.3 if i else 0), 14.4 + 0.777 * k))
        # Chaînes d'angle
        for j in range(7):
            w = 0.30 if j % 2 else 0.20
            y0, y1 = z0 + j * 0.39, min(z0 + (j + 1) * 0.39, z1)
            for sg in (-1, 1):
                a, b = (-demi - 0.02, -demi + w) if sg < 0 else (demi - w, demi + 0.02)
                src = (A.u(bout(1, 0)) - 0.30 if False else 0.02, 12.72 + j * 0.39)
                f.quad(p.P([a, b, b, a], [y0, y0, y1, y1], 0.02), "facade", "A", [(src[0], src[1]), (src[0] + w, src[1]), (src[0] + w, src[1] + 0.34), (src[0], src[1] + 0.34)], [*n, 0])
                e = b if sg < 0 else a
                f.quad(p.P(e, [y0, y1, y1, y0], [0, 0, 0.02, 0.02]), "gres_uni", "0", [(0.5, 0.5)] * 4, [*(p.t * -sg), 0])
        # Corniche peinte, dalle basse et consoles
        P_ = np.array(CORNICHE_T)
        f.grille(p.P(np.stack([-demi - P_[:, 0], demi + P_[:, 0]], 1), P_[:, 1:], P_[:, :1]), "peinture_corniche", "0", 0.5, 0.5, [*n, 0.0], lisse=0.8)
        Q = np.array([(0.0, 21.42), (0.05, 21.40), (0.05, 21.32), (0.02, 21.28), (0.02, 21.20), (-0.30, 21.18)])
        f.grille(p.P(np.stack([-demi - Q[:, 0], demi + Q[:, 0]], 1), Q[:, 1:], Q[:, :1]), "gres_uni", "0", 0.5, 0.5, [*n, -0.1], lisse=0.8)
        # Flèche à pans légèrement concaves
        zz = np.array([24.14, 24.5, 25.1, 26.0, 27.2, 28.5, 29.85])
        rr_ = np.array([1.22, 1.06, 0.92, 0.72, 0.48, 0.235, 0.02])
        s = np.r_[0, np.cumsum(np.hypot(np.diff(zz), np.diff(rr_)))]
        f.grille(p.P(np.stack([-rr_, rr_], 1), zz[:, None], (rr_ - demi)[:, None]), "ardoise", "0", np.stack([-rr_, rr_], 1) / 2.4 + 0.3 * k, -s[:, None] / 2.4, [*n, 0.2], lisse=0.8)
        t = p.t
        ar = np.array([[*(c + n * r + t * r), z] for r, z in zip(rr_, zz)])
        tube(f, ar, 0.035, "zinc", 6)
        f.quad(p.P([-1.52, 1.52, 1.2, -1.2], [24.12, 24.12, 24.16, 24.16], [0.29, 0.29, -0.05, -0.05]), "zinc_plat", "0", [(0.5, 0.5)] * 4, [0, 0, 1])
    bas = np.array([[*(c + a * B.n * (demi) + b * B.t * demi), 21.19] for a, b in ((1, -1), (1, 1), (-1, 1), (-1, -1))])
    f.poly(bas, "gres_uni", "0", np.full((4, 2), 0.5), [0, 0, -1])
    tube(f, [[*c, 29.7], [*c, 30.15], [*c, 30.62]], 0.022, "zinc", 6)
    a = np.linspace(-np.pi / 2, np.pi / 2, 7)
    s = np.linspace(0, 2 * np.pi, 11)
    G = np.array([[*(c + 0.10 * math.cos(q) * np.array([math.cos(v), math.sin(v)])), 30.12 + 0.10 * math.sin(q)] for q in a for v in s]).reshape(7, 11, 3)
    f.grille(G, "zinc", "0", 0.5, 0.5, None, lisse=0.3)
    V, N, uv = f.f[("zinc", "0")][-1]
    if ((V.mean(1) - np.array([*c, 30.12])) * N.mean(1)).sum() < 0:
        f.f[("zinc", "0")][-1] = (V[:, ::-1], -N[:, ::-1], uv[:, ::-1])
    pr = [(0.33, 0.0), (0.33, -0.08), (0.29, -0.16), (0.22, -0.26), (0.13, -0.36), (0.09, -0.46), (0.09, -0.50), (0.0, -0.55)]
    for x in (-0.80, -0.30, 0.30, 0.80):
        console(f, "tourelle_console", B, u + x, 21.20, l=0.17, prof=pr, vol=False)


def construire():
    grand_mur(A, BAIES_A, OUV_A, PORTES_A, SOUP_A, CH_A0, CH_A1, jum=(2,))
    grand_mur(C, BAIES_C, OUV_C, PORTES_C, SOUP_C, CH_C0, CH_C1, proj={(4, 3)})
    pan_coupe()
    g = forme("moulures")
    filante(g, "corniche", CORNICHE, [(A, None, None), (B, None, None), (C, None, None)])
    filante(g, "bandeau", BANDEAU, [(A, None, 13.76), (C, 0.66, C.L)])
    filante(g, "tore", TORE, [(A, None, None), (B, None, None), (C, None, 9.42)])
    filante(g, "plinthe", PLINTHE, [(A, None, None), (B, None, None), (C, None, 9.42)])
    balcons()
    portail()
    descentes()
    toiture()
    tourelle()


# ---------------------------------------------------------------- cuisson des textures
def toutes_poses():
    P = json.loads((WORK / "calage" / "poses.json").read_text())
    f = WORK / "calage_f1" / "poses.json"
    src = ROOT / "data" / "rue" / "poses-f1.json"
    Q = json.loads(f.read_text()) if f.exists() else json.loads(src.read_text()) if src.exists() else {}
    return P | {k: v for k, v in Q.items() if k not in P}


def ecrans():
    """Ce qui cache la façade : la maçonnerie en saillie (plein) et les garde-corps (ajourés)."""
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree

    def arbre(L):
        V = np.concatenate([q.reshape(-1, 3) for q in L])
        return BVHTree.FromPolygons(V.tolist(), np.arange(len(V)).reshape(-1, 4).tolist())
    plein, ajoure = [], []
    for nom, dz, _ in POSES:
        if nom.startswith("vitre"):
            continue
        L = [q[0] + [0, 0, dz] for (mat, _), l in FORMES[nom].f.items() for q in l]
        if nom.endswith("_fer"):
            P = np.concatenate([q.reshape(-1, 3) for q in L])
            ajoure.append(P)
        else:
            plein += L
    voile = []
    for m, u0, u1, zs in ((C, 3.26, 7.54, (10.65, 17.53)), (A, 6.66, 10.14, (10.78, 17.53))):
        for z in zs:
            for p in ([u0, u1, u1, u0], [.87] * 4), ([u0] * 4, [0, .9, .9, 0]), ([u1] * 4, [0, .9, .9, 0]):
                voile.append(m.P(np.array(p[0], "f8"), [z, z, z + 1, z + 1], p[1])[None])
    for z in (7.25, 14.05):
        c = [A.P(13.8, 0, 0)[:2], A.P(13.8, 0, .85)[:2], bout(1, .85), bout(2, .85), C.P(.62, 0, .85)[:2], C.P(.62, 0, 0)[:2]]
        for a, b in zip(c[:-1], c[1:]):
            voile.append(np.array([[*a, z], [*b, z], [*b, z + 1], [*a, z + 1]])[None])
    return arbre(plein), arbre(voile)


_BVH = []


def visible(X, N, c):
    """0 caché, 0,2 derrière un garde-corps, 1 vu. Au pas de la grille reçue."""
    import bpy  # noqa: F401 (donne mathutils)
    from mathutils import Vector

    if not _BVH:
        _BVH.extend(ecrans())
    out = np.zeros(X.shape[:2], "f4")
    c = Vector(c)
    o = X + N * 0.03
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            p = Vector(o[i, j])
            d = c - p
            l = d.length
            d /= l
            if d.x * N[i, j, 0] + d.y * N[i, j, 1] + d.z * N[i, j, 2] < 0.06:
                continue
            if _BVH[0].ray_cast(p, d, l)[0] is None:
                out[i, j] = 0.2 if _BVH[1].ray_cast(p, d, l)[0] is not None else 1.0
    return out


def vues_de(X, N, P, k, loin=34.0, sans=(), exige=()):
    """Vues candidates par qualité (définition et angle), avant le calcul des écrans."""
    s = max(1, min(X.shape[:2]) // 6), max(1, X.shape[1] // 24)
    x, n = X[::s[0], ::s[1]].reshape(-1, 3), N[::s[0], ::s[1]].reshape(-1, 3)
    out = []
    for i, p in P.items():
        if i[:8] in sans or (exige and i[:8] not in exige):
            continue
        d = np.array(p["c"]) - x
        r = np.linalg.norm(d, axis=1)
        co = (d * n).sum(1) / r / np.maximum(np.linalg.norm(n, axis=1), 1e-6)
        q = np.where((co > 0.12) & (r < loin), np.clip(co, 0, 1) ** 1.3 / r, 0)
        if q.max() > 0.006:
            out.append((float(q.mean() + 0.3 * q.max()), i))
    return [i for _, i in sorted(out, reverse=True)[:k]]


def lire(X, N, P, vues, pas=9):
    """Échantillons (uint8) et poids (basse définition) de chaque vue, une image en mémoire à la fois."""
    h, w = X.shape[:2]
    lh, lw = max(2, math.ceil(h / pas)), max(2, math.ceil(w / pas))
    red = lambda q: cv2.resize(q.astype("f4"), (lw, lh), interpolation=cv2.INTER_AREA if min(h, w) > 2 * pas else cv2.INTER_LINEAR)
    lX, lN = red(X), red(N)
    lN /= np.maximum(np.linalg.norm(lN, axis=-1, keepdims=True), 1e-6)
    out = []
    for i in vues:
        c = np.array(P[i]["c"])
        d = c - lX
        r = np.linalg.norm(d, axis=-1)
        co = np.clip((d * lN).sum(-1) / r, 0, 1)
        v = visible(lX, lN, c)
        W = ((co**1.5 / r) ** 1.5 * v).astype("f4")
        if (v > 0.5).mean() < 0.03:
            continue
        im = pano(dict(id=i, hd=P[i]["hd"]))
        W *= min(1.0, im.shape[1] / 11000)
        s = np.empty((h, w, 3), "u1")
        for y in range(0, h, 512):
            s[y:y + 512] = sample(im, ((X[y:y + 512] - c) @ np.asarray(P[i]["R"]).T).astype("f4"))
        del im
        out.append((i, s, W))
    return out


def feuilles(L, sombre=0.003):
    """Baisse le poids des feuillages, du ciel et des branches (couleur et contraste fin)."""
    out = []
    for i, s, W in L:
        lh, lw = W.shape
        low = linear(cv2.resize(s, (lw, lh), interpolation=cv2.INTER_AREA))
        lab = np.log(low + 0.01)
        W = W * np.clip(1 - (lab[..., 1] - (lab[..., 2] + lab[..., 0]) / 2 - 0.10) / 0.10, 0.02, 1)
        W = W * np.where((low.min(-1) > 0.75) | (low.mean(-1) < sombre), 0.05, 1)
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype("f4")
        e = cv2.resize(np.abs(g - cv2.GaussianBlur(g, (0, 0), 4)) / (cv2.GaussianBlur(g, (0, 0), 8) + 8), (lw, lh), interpolation=cv2.INTER_AREA)
        e = cv2.GaussianBlur(e, (0, 0), 2)
        W = W * np.clip(1.25 - np.maximum(0, e - np.median(e)) / (np.median(e) + 0.03), 0.05, 1)
        out.append((i, s, W.astype("f4")))
    return out


def glisse(ref, rw, im, w, px, pas, cote, most):
    """Le carreau de im centré en P se retrouve en P + S dans ref (corrélation)."""
    c, r = int(cote * px / 2), int(math.ceil(most * px))
    h, l = ref.shape
    P, S, Q = [], [], []
    for y in range(c + r, h - c - r, int(pas * px)):
        for x in range(c + r, l - c - r, int(pas * px)):
            a = (slice(y - c, y + c), slice(x - c, x + c))
            if min((rw[a] > 0).mean(), (w[a] > 0).mean()) < 0.6 or im[a].std() < 1e-3 or ref[a].std() < 1e-3:
                continue
            R = cv2.matchTemplate(ref[y - c - r:y + c + r, x - c - r:x + c + r], im[a], cv2.TM_CCOEFF_NORMED)
            _, v, _, (mx, my) = cv2.minMaxLoc(R)
            if v < 0.4 or not (0 < mx < 2 * r and 0 < my < 2 * r):
                continue
            sub = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
            P.append((x, y)), S.append((mx - r + sub(R[my, mx - 1], v, R[my, mx + 1]), my - r + sub(R[my - 1, mx], v, R[my + 1, mx]))), Q.append(v)
    return np.array(P, "f4").reshape(-1, 2), np.array(S, "f4").reshape(-1, 2), np.array(Q, "f4")


class Pose:
    """Petite correction de pose (rotation, translation) d'une vue, et son effet dans le plan du mur."""

    def __init__(s, p, m):
        s.R, s.c, s.m, s.th = np.array(p["R"]), np.array(p["c"], "f8"), m, np.zeros(6)
        s.dep = None  # petit champ de décalage local (m), 4 points par mètre

    def f(s, uz, th=None):
        """Où le point (u, z) du mur apparaît dans l'orthophoto tirée de la pose d'origine."""
        th = s.th if th is None else th
        X = s.m.P(uz[:, 0], uz[:, 1], 0.0)
        r = cv2.Rodrigues(th[:3])[0]
        v = (X - s.c - th[3:]) @ r.T  # rotation côté monde
        n = np.array([*s.m.n, 0])
        k = ((np.array([*s.m.a, 0]) + n * s.m.off - s.c) @ n) / (v @ n)
        Y = s.c + v * k[:, None]
        return np.c_[(Y[:, :2] - s.m.a) @ s.m.t, Y[:, 2]]

    def ajuste(s, uz, cible, q, sr=0.004, st=0.06, sm=0.012):
        """Moindres carrés robustes, avec a priori : 0,25 degré et 6 cm."""
        th = s.th.copy()
        pr = np.r_[np.full(3, 1 / sr), np.full(3, 1 / st)]
        for _ in range(12):
            r = s.f(uz, th) - cible
            J = np.stack([(s.f(uz, th + e) - s.f(uz, th - e)) / 2e-5 for e in np.eye(6) * 1e-5], -1)
            w = q / (1 + (np.linalg.norm(r, axis=1) / (2 * sm)) ** 2) / sm
            A_ = np.concatenate([(J * w[:, None, None]).reshape(-1, 6), np.diag(pr)])
            b = np.concatenate([(r * w[:, None]).ravel(), pr * th])
            d = -np.linalg.lstsq(A_, b, rcond=None)[0]
            th += d
            if np.abs(d).max() < 1e-7:
                break
        s.th = th
        return r

    def carte(s, size, q, h):
        """Champ de lecture (remap) de l'image corrigée, à q px/m."""
        w_, h_ = size
        gx, gy = np.linspace(0, w_, 25), np.linspace(0, h_, 25)
        U, Z = np.meshgrid(gx / q - PAD, Z1 - gy / q)
        f = s.f(np.c_[U.ravel(), Z.ravel()])
        x, y = ((f[:, 0] + PAD) * q).reshape(25, 25), ((Z1 - f[:, 1]) * q).reshape(25, 25)
        S0 = np.array([[24 / w_, 0, 0.5 * 24 / w_], [0, 24 / h_, 0.5 * 24 / h_]])
        c = [cv2.warpAffine(k.astype("f4"), S0, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) - 0.5 for k in (x, y)]
        if s.dep is not None:
            for k in (0, 1):
                c[k] -= cv2.resize(s.dep[..., k], size, interpolation=cv2.INTER_LINEAR) * q
        return c

    def lisse(s, a, d, n, q, size):
        """Ajoute au champ local les décalages mesurés, lissés sur 60 cm et bornés à 2 cm."""
        g = (round(size[1] / q * 4), round(size[0] / q * 4))
        Y, X = np.mgrid[:g[0], :g[1]] + 0.5
        num, den = np.zeros((*g, 2)), np.full(g, 0.15)
        for (x, y), v, w in zip(a, d, n):
            if np.hypot(*v) > 0.03 * q:
                continue
            k = w * np.exp(-((X / 4 - x / q) ** 2 + (Y / 4 - y / q) ** 2) / (2 * 0.6**2))
            num += k[..., None] * v / q
            den += k
        s.dep = np.clip((0 if s.dep is None else s.dep) + num / den[..., None], -0.02, 0.02).astype("f4")

    def pose(s):
        r = cv2.Rodrigues(s.th[:3])[0]
        return dict(R=(s.R @ r).tolist(), c=(s.c + s.th[3:]).tolist())


CORRIGE = {}  # poses affinées, par mur


def recale(L, m, px, P):
    """Corrige la pose de chaque vue : contraste brique/grès contre le plan du modèle, puis joints contre la moyenne des vues."""
    h, w = L[0][1].shape[:2]
    T = [Pose(P[l[0]], m) for l in L]
    bilan, fin = [[] for _ in L], [[] for _ in L]
    for etape, (q, pas, cote, most, tours) in enumerate(((30, 0.7, 1.5, 0.14, 5), (90, 0.8, 1.0, 0.035, 6))):
        size = (round(w * q / px), round(h * q / px))
        trou = cv2.dilate(cv2.resize((m.D < 0).astype("f4"), size, interpolation=cv2.INTER_AREA), np.ones((3, 3))) > 0
        plan = cv2.GaussianBlur(cv2.resize((np.abs(m.D) < 0.012).astype("f4"), size, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        plan = np.where(trou, 0.4, plan).astype("f4")
        I, W = [], []
        for i, s, p in L:
            x = linear(cv2.resize(s, size, interpolation=cv2.INTER_AREA))
            if etape == 0:
                x = cv2.GaussianBlur(np.log((x[..., 2] + 0.02) / (x[..., 0] + 0.02)), (0, 0), 1.2)
            else:
                x = np.log(x.mean(-1) + 0.01)
                x = x - cv2.GaussianBlur(x, (0, 0), 6)
            I.append(np.clip(x, -1.2, 1.2).astype("f4"))
            p = cv2.resize(p, size, interpolation=cv2.INTER_LINEAR)
            W.append(np.where(p > 0.02 * np.quantile(p, 0.95), p, 0).astype("f4"))
        for tour in range(tours):
            J, V = [], []
            for x, p, t in zip(I, W, T):
                c = t.carte(size, q, h)
                J.append(cv2.remap(x, *c, cv2.INTER_LINEAR)), V.append(np.where(trou, 0, cv2.remap(p, *c, cv2.INTER_LINEAR)))
            sw = sum(V)
            moy = sum(a * b for a, b in zip(J, V)) / np.maximum(sw, 1e-9)
            for j, t in enumerate(T):
                if etape == 0 and m.nom != "B":
                    a, d, n = glisse(plan, np.ones(plan.shape, "f4"), np.where(trou, np.median(J[j]), J[j]).astype("f4"), V[j] + trou * 1e-6, q, pas, cote, most)
                else:
                    rw = sw - V[j]
                    ref = np.where(rw > 0, (moy * sw - J[j] * V[j]) / np.maximum(rw, 1e-9), 0).astype("f4")
                    a, d, n = glisse(ref, rw, np.where(trou, 0, J[j]).astype("f4"), V[j], q, pas, cote, most)
                if len(a) < 6:
                    continue
                if etape == 1 and tour >= 3:
                    t.lisse(a, d, n, q, size)
                    fin[j].append(round(float(np.median(np.linalg.norm(d, axis=1)) / q * 100), 2))
                    continue
                en = lambda k: np.c_[k[:, 0] / q - PAD, Z1 - k[:, 1] / q].astype("f8")
                r = t.ajuste(en(a + d), t.f(en(a)), np.clip(n - 0.3, 0.05, 1), sm=0.015 if etape == 0 else 0.006)
                bilan[j].append(round(float(np.median(np.linalg.norm(r, axis=1)) * 100), 1))
    out = []
    for j, t in enumerate(T):
        i, s, p = L[j]
        L[j] = None
        CORRIGE.setdefault(m.nom, {})[i] = t.pose() if bilan[j] and bilan[j][-1] < 4 else {}
        print("   ", i[:8], "rotation", np.round(np.degrees(t.th[:3]), 2), "déplacement cm", np.round(t.th[3:] * 100, 1), "résidu cm", bilan[j][:1], bilan[j][-1:], "local", fin[j], flush=True)
        c = t.carte((w, h), px, h)
        lw = t.carte(p.shape[::-1], px * p.shape[1] / w, h)
        if bilan[j] and bilan[j][-1] > 4:
            p *= 0.1  # vue mal calée
        out.append((i, cv2.remap(s, *c, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.remap(p, *lw, cv2.INTER_LINEAR)))
    return out


def fusionne(L, interdit=None, ref=None):
    """Fondu des vues : consensus par médiane pondérée, rejet des feuillages et du ciel, lumière de chaque vue ramenée au consensus."""
    n = len(L)
    h, w = L[0][1].shape[:2]
    lh, lw = L[0][2].shape
    low = np.array([linear(cv2.resize(s, (lw, lh), interpolation=cv2.INTER_AREA)) for _, s, _ in L])
    W = np.array([q for _, _, q in L])
    if interdit is not None:
        for j, (i, _, _) in enumerate(L):
            W[j] *= interdit(i, (lh, lw))
    lab = np.log(low + 0.01)
    # Exposition : rapport à un gris commun, par grandes plages.
    gain = np.zeros((n, 3))
    k = int(np.argmax([q.sum() for q in W])) if ref is None else ref
    for _ in range(3):
        L_ = lab - gain[:, None, None]
        med = mediane(L_, W)
        for j in range(n):
            t = W[j] > np.quantile(W[j], 0.5) * 0.99
            e = (lab[j] - med)[t]
            gain[j] = np.median(e, axis=0) if len(e) else 0
        gain -= gain[k]
    L_ = lab - gain[:, None, None]
    med = mediane(L_, W)
    sg = 25  # environ 1,2 m : lumière propre à chaque vue (soleil, ombre portée)
    dist = np.empty(W.shape, "f4")
    for j in range(n):
        q = W[j] * np.exp(-(np.abs(L_[j] - med).max(-1) / 0.35) ** 2) + 1e-5
        off = cv2.GaussianBlur((L_[j] - med) * q[..., None], (0, 0), sg / 3) / cv2.GaussianBlur(q, (0, 0), sg / 3)[..., None]
        L_[j] -= off
        dist[j] = cv2.GaussianBlur(np.abs(L_[j] - med).max(-1), (0, 0), 1.2)
        gain_j = np.exp(-(gain[j] + off)).astype("f4")
        L[j] = (*L[j][:3], gain_j)
    med = mediane(L_, W * np.exp(-((dist / 0.3) ** 2)) + 1e-6)
    dist = np.array([cv2.GaussianBlur(np.abs(q - med).max(-1), (0, 0), 1.5) for q in L_])
    sc = W / max(W.max(), 1e-9) * np.exp(-((dist / 0.16) ** 2)) + 1e-7
    sm = np.array([cv2.GaussianBlur(q, (0, 0), 4) for q in sc])
    choix = sm.argmax(0)
    doute = np.take_along_axis(dist, choix[None], 0)[0]
    conf = np.take_along_axis(sm, choix[None], 0)[0]
    acc = None
    nb = max(2, min(6, int(math.log2(min(w, h))) - 2))
    for j in range(n):
        m = (choix == j).astype("f4")
        if m.sum() == 0:
            continue
        im = linear(L[j][1])
        im *= cv2.resize(L[j][3], (w, h), interpolation=cv2.INTER_LINEAR)
        L[j] = L[j][0], None, None, None  # une vue à la fois, pour la mémoire
        acc = cumule(acc, [im], [cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)], nb)
        del im
    out = replie(acc, nb)
    return np.clip(out, 0, None), doute, conf, choix


def cumule(acc, ims, ws, n):
    from projection import _pyr
    if acc is None:
        acc = [None] * (n + 1), [None] * (n + 1)
    for im, w in zip(ims, ws):
        G, W = _pyr(im, n), _pyr(w, n)
        for i in range(n + 1):
            l = G[i] - cv2.pyrUp(G[i + 1], dstsize=G[i].shape[1::-1]) if i < n else G[n]
            acc[0][i] = l * W[i][..., None] + (0 if acc[0][i] is None else acc[0][i])
            acc[1][i] = W[i] + (1e-6 if acc[1][i] is None else acc[1][i])
    return acc


def replie(acc, n):
    out = acc[0][n] / acc[1][n][..., None]
    for i in range(n - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=acc[0][i].shape[1::-1]) + acc[0][i] / acc[1][i][..., None]
    return out


def mediane(lab, W):
    med = np.empty(lab.shape[1:], "f4")
    for ch in range(3):
        o = np.argsort(lab[..., ch], 0)
        cw = np.cumsum(np.take_along_axis(W, o, 0), 0)
        m = (cw >= cw[-1] / 2).argmax(0)
        med[..., ch] = np.take_along_axis(np.take_along_axis(lab[..., ch], o, 0), m[None], 0)[0]
    return med


def grille_mur(m):
    """Positions et normale de chaque texel de l'orthophoto d'un mur."""
    w, h = round((m.L + 2 * PAD) * PX), round((Z1 - Z0) * PX)
    D = cv2.resize(m.D, (w, h), interpolation=cv2.INTER_NEAREST)
    u, z = (np.arange(w) + 0.5) / PX - PAD, Z1 - (np.arange(h) + 0.5) / PX
    q = (m.a + m.n * m.off)[None, None] + m.t * u[None, :, None] + m.n * D[..., None]
    X = np.dstack([q, np.repeat(z[:, None], w, 1)]).astype("f4")
    return X, np.broadcast_to(np.array([*m.n, 0], "f4"), X.shape)


SANS = {"A": ("9388dd4a", "ea17bfaa", "89cb14cd", "89d24656", "3b1b5b6b"), "B": (), "C": ("891f55d2", "6a64c85d")}
PLUS = {"A": (), "B": (), "C": ("b8524b8f", "a641dbfb", "07899253", "3645e665", "c9f12d89", "e50bda5b", "849263b7", "0fdbeebc")}  # bas de C, derrière l'arbre


def cuit_mur(m, P, k=14):
    X, N = grille_mur(m)
    V = vues_de(X, N, P, k, sans=SANS[m.nom])
    V += [i for i in P if i[:8] in PLUS[m.nom] and i not in V]
    L = lire(X, N, P, V)
    del X, N
    L = recale(feuilles(L), m, PX, P)
    out = fusionne(L)
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CACHE / f"{m.nom}_brut.png"), srgb(out[0]))
    ch = cv2.resize(out[3].astype("u1"), out[0].shape[1::-1], interpolation=cv2.INTER_NEAREST)
    np.savez_compressed(CACHE / f"{m.nom}_info.npz", doute=out[1], conf=out[2], choix=out[3], ids=np.array([l[0] for l in L]))
    (CACHE / f"{m.nom}_poses.json").write_text(json.dumps(CORRIGE[m.nom]))
    pal = cv2.applyColorMap((ch * (255 // max(1, len(L)))).astype("u1"), cv2.COLORMAP_TURBO)
    cv2.imwrite(str(CACHE / f"{m.nom}_choix.jpg"), cv2.resize(pal, None, fx=0.25, fy=0.25))
    print(m.nom, out[0].shape, "doute moyen", round(float(out[1].mean()), 3), [(l[0][:8], P[l[0]]["date"][:7], round(float((out[3] == j).mean()), 2)) for j, l in enumerate(L)], flush=True)


# ---------------------------------------------------------------- nettoyage des orthophotos
# Morceaux jamais vus (derrière balcons et arbres) recopiés d'une travée identique :
# (mur, (u0, u1, z0, z1) à remplir, du, dz vers la source, axe de miroir ou None, mur source)
COPIES = [
    ("A", (6.25, 10.55, 16.35, 17.45), 0, -3.36, None, "A"),
    ("A", (6.25, 10.55, 11.85, 13.36), 0, 3.36, None, "A"),
    ("A", (6.25, 10.55, 10.70, 11.95), 0, 4.34, None, "A"),
    ("A", (6.25, 10.55, 18.4, 20.02), 0, -3.31, None, "A"),
    ("A", (6.25, 10.55, 17.35, 18.5), 0, -2.325, None, "A"),
    ("A", (6.98, 8.40, 19.95, 20.46), -6.21, 0, None, "A"),
    ("A", (8.40, 9.82, 19.95, 20.46), -7.51, 0, None, "A"),
    ("A", (13.60, 14.75, 14.0, 16.72), 0, 3.10, None, "A"),
    ("A", (13.60, 14.75, 12.6, 14.1), 0, 5.425, None, "A"),
    ("A", (13.60, 14.75, 7.38, 9.3), 0, 2.325, None, "A"),
    ("C", (10.66, 11.2, 7.38, 21.2), 0, 0, 10.66, "C"),
    ("C", (-0.12, 0.64, 12.9, 21.1), 0, 0, 5.42, "C"),
    ("C", (-0.12, 0.64, 7.38, 9.0), 0, 2.77, 5.42, "C"),
    ("C", (3.0, 7.95, 16.35, 17.45), 0, -3.36, None, "C"),
    ("C", (3.72, 7.06, 11.80, 12.80), 0, -3.41, None, "C"),  # 2e, derrière le garde-corps : assises nettes du 1er et du mur A
    ("C", (3.72, 7.06, 10.68, 11.88), 0, -2.325, None, "C"),
    ("C", (3.02, 3.74, 10.68, 12.85), 2.6, 0, None, "A"),
    ("C", (7.03, 7.74, 10.68, 12.60), 3.3, 0, None, "A"),
    ("C", (7.05, 7.74, 9.55, 10.75), -4.55, 0, None, "A"),
    ("C", (5.75, 7.06, 9.72, 10.40), -1.795, 0, None, "C"),
    ("C", (3.0, 7.95, 18.4, 20.02), 0, -3.31, None, "C"),
    ("C", (3.0, 7.95, 17.35, 18.5), 0, -2.325, None, "C"),
    ("C", (9.48, 10.95, 7.38, 10.7), 0, 3.10, None, "C"),
    ("C", (9.20, 9.56, 7.85, 10.5), 0, 0, 8.655, "C"),
    ("C", (7.93, 8.15, 8.15, 9.62), 0, 3.33, None, "C"),
    ("C", (9.16, 9.42, 8.15, 9.62), 0, 3.33, None, "C"),
    ("C", (7.5, 9.6, 7.38, 7.92), -6.485, 0, None, "C"),
    ("C", (0.45, 1.05, 13.2, 15.3), 0, -2.325, None, "C"),
    ("C", (0.5, 1.15, 17.2, 19.62), 0, -4.65, None, "C"),
    ("C", (0.45, 1.05, 7.9, 9.4), 0, 2.325, None, "C"),
    ("C", (-0.36, 0.13, 7.3, 21.2), 0, 0, 0.13, "C"),
    ("A", (14.41, 14.8, 3.0, 21.2), 0, 0, 14.41, "A"),
    ("C", (7.65, 8.655, 4.62, 7.1), -4.125, 0, None, "C"),
    ("C", (8.655, 9.42, 4.62, 7.1), -2.38, 0, None, "C"),
    ("C", (1.21, 3.13, 4.0, 4.73), 2.455, 0, None, "A"),  # allèges : le mur A est vu de près, même dessin
    ("C", (3.62, 5.39, 4.0, 4.73), -2.965, 0, None, "A"),
    ("C", (5.41, 7.18, 4.0, 4.73), 0, 0, 3.92, "A"),
    ("C", (7.74, 9.41, 4.0, 4.73), -7.115, 0, None, "A"),
    ("C", (7.18, 7.80, 4.05, 7.06), -4.8, 0, None, "A"),
    ("C", (9.41, 10.95, 6.60, 7.14), -5.605, 0, None, "C"),
    ("C", (9.41, 9.66, 4.65, 6.25), -5.605, 0, None, "C"),
    ("C", (9.41, 9.66, 3.80, 4.75), -5.605, 1.1, None, "C"),
    ("C", (9.41, 9.66, 6.10, 6.70), -5.605, -0.7, None, "C"),
    ("C", (10.56, 10.95, 4.65, 6.25), -5.605, 0, None, "C"),
    ("C", (10.56, 10.95, 3.80, 4.75), -5.605, 1.1, None, "C"),
    ("C", (10.56, 10.95, 6.10, 6.70), -5.605, -0.7, None, "C"),
    ("C", (9.55, 10.68, 5.85, 6.2), -5.4, 14.35, None, "C"),
    ("C", (-0.1, 3.3, 3.05, 3.66), 2.53, 0, None, "A"),
    ("C", (3.3, 5.4, 3.05, 3.66), 3.25, 0, None, "A"),
    ("C", (5.4, 7.4, 3.05, 3.66), 2.75, 0, None, "A"),
    ("C", (7.4, 9.42, 3.05, 3.66), 3.44, 0, None, "A"),
    ("C", (9.40, 10.95, 2.70, 3.84), -6.0, 0, None, "A"),
    ("B", (0.03, 2.05, 7.30, 8.75), 0, 1.45, None, "B"),
    ("B", (1.02, 2.05, 7.30, 13.95), 0, 0, 1.02, "B"),
    ("B", (0.62, 1.42, 10.5, 11.32), 2.0, 0, None, "A"),
    ("B", (-0.36, 0.03, 3.0, 13.95), 0, 0, 0.03, "B"),
    ("B", (2.05, 2.44, 3.0, 13.95), 0, 0, 2.05, "B"),
    ("B", (-0.36, 2.44, 14.0, 21.6), 0, -6.69, None, "B"),
]


def poussetire(x, w, n=9):
    """Bouche les zones de poids nul par la moyenne lissée des bords (pyramide)."""
    G = [(x * w[..., None], w)]
    for _ in range(n):
        if min(G[-1][1].shape) < 3:
            break
        G.append((cv2.pyrDown(G[-1][0]), cv2.pyrDown(G[-1][1])))
    o = G[-1][0] / np.maximum(G[-1][1], 1e-6)[..., None]
    for a, b in G[-2::-1]:
        o = cv2.pyrUp(o, dstsize=b.shape[1::-1])
        k = np.clip(b * 1.0, 0, 1)[..., None]
        o = o * (1 - k) + a / np.maximum(b, 1e-6)[..., None] * k
    return o


GRES = np.float32([0.222, 0.28, 0.320])  # grès propre, BVR linéaire
ALBEDO = 0.268  # luminance visée de la brique, joints compris
LUM = np.float32([0.0722, 0.7152, 0.2126])


def delumine(im, m):
    """Retire la lumière générale (mesurée sur la seule brique) sans gommer les taches de moins d'un mètre. Rend de l'albédo."""
    q = 30
    size = (round(im.shape[1] * q / PX), round(im.shape[0] * q / PX))
    x = np.log(cv2.resize(im, size, interpolation=cv2.INTER_AREA) + 0.002)
    D = cv2.resize(np.abs(m.D), size, interpolation=cv2.INTER_AREA)
    plein = m.nom != "B"
    w = ((D < 0.006 if plein else (m.D[0, 0] == 0) & (D < 0.08)) & (x[..., 2] - x[..., 0] > (0.35 if plein else 0.0))).astype("f4")
    r = cv2.GaussianBlur((x[..., 2] - x[..., 1]) * w, (0, 0), 20) / (cv2.GaussianBlur(w, (0, 0), 20) + 1e-4)
    w *= np.exp(-(((x[..., 2] - x[..., 1]) - r) / 0.25) ** 2)  # ni feuilles, ni ombres vertes
    o = x.copy()
    for sg in (70, 27):  # vers 2,3 m puis 0,9 m
        k = cv2.GaussianBlur(w, (0, 0), sg)
        f = cv2.GaussianBlur(x * w[..., None], (0, 0), sg) / np.maximum(k, 1e-5)[..., None]
        a = np.clip(k / 0.12, 0, 1)[..., None] if sg == 27 else 1.0
        o = f if sg == 70 else o * (1 - a) + f * a
    lum = o @ LUM
    ch = cv2.GaussianBlur(o - lum[..., None], (0, 0), 40)
    c0 = np.median(ch[w > 0.5], 0)
    # la luminance est corrigée à 85 %, la teinte aux deux tiers
    g = -(0.85 * (lum - np.median(lum[w > 0.5])))[..., None] - 0.67 * (ch - c0)
    y = im * np.exp(cv2.resize(g.astype("f4"), im.shape[1::-1], interpolation=cv2.INTER_LINEAR))
    lo = np.log(cv2.resize(y, size, interpolation=cv2.INTER_AREA) + 0.002)
    b = np.exp(np.median(lo[w > 0.5], 0))
    return y, b, size


def teinte(y, b, m, ref=None):
    """Balance : la brique prend la même teinte moyenne sur les trois murs."""
    ref = np.float32([0.130, 0.208, 0.345]) if ref is None else ref
    ref = ref * ALBEDO / float(ref @ LUM)
    y = y * (ref / b).astype("f4")
    # Brique seule : rapport F1/F2, médiane sur 53 panoramas (R 1,06 ; V 0,96 ; B 0,79) ; obtenu ici 1,06 ; 0,97 ; 0,82.
    r = cv2.GaussianBlur(np.log(y[..., 2] + 0.004) - np.log(y[..., 0] + 0.004), (0, 0), 2)
    k = np.clip((r - 0.55) / 0.35, 0, 1)[..., None]
    return y * (1 + k * np.float32([0.10, 0.0, 0.0]))


def rect(m, r):
    u0, u1, z0, z1 = r
    h, w = round((Z1 - Z0) * PX), round((m.L + 2 * PAD) * PX)
    a = [round((u0 + PAD) * PX), round((u1 + PAD) * PX), round((Z1 - z1) * PX), round((Z1 - z0) * PX)]
    return max(a[0], 0), min(a[1], w), max(a[2], 0), min(a[3], h)


def recopie(I, op):
    """Colle un morceau de travée identique, calé sur les joints du bord, fondu multi-bandes."""
    nom, r, du, dz, axe, ns = op
    m, ms = (next(k for k in MURS if k.nom == n) for n in (nom, ns))
    dst, src = I[nom], I[ns]
    x0, x1, y0, y1 = rect(m, r)
    bd = 48
    X0, X1, Y0, Y1 = max(x0 - bd, 0), min(x1 + bd, dst.shape[1]), max(y0 - bd, 0), min(y1 + bd, dst.shape[0])
    U, Z = (np.arange(X0, X1) + 0.5) / PX - PAD, Z1 - (np.arange(Y0, Y1) + 0.5) / PX
    lit = lambda a, b: cv2.remap(src, *np.meshgrid((((2 * axe - U) if axe is not None else U + du) + a + PAD).astype("f4") * PX - 0.5, ((Z1 - Z - dz - b) * PX - 0.5).astype("f4")), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    old = dst[Y0:Y1, X0:X1]
    g = lambda q: (lambda l: l - cv2.GaussianBlur(l, (0, 0), 10))(np.log(q.mean(-1) + 0.01))
    an = np.ones(old.shape[:2], "f4")
    an[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 0
    best = (0.12, 0.0, 0.0)
    if an.sum() > 2000 and nom != "B":
        go = g(old) * an
        go /= np.linalg.norm(go) + 1e-6
        for b in np.arange(-0.036, 0.037, 0.006):
            for a in np.arange(-0.03, 0.031, 0.006):
                gs = g(lit(a, b)) * an
                c = float((go * gs).sum() / (np.linalg.norm(gs) + 1e-6))
                best = max(best, (c, a, b))
    new = lit(*best[1:])
    # raccord : même luminance moyenne au bord
    k = np.zeros(old.shape[:2], "f4")
    k[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1
    if an.sum() > 2000:
        e = np.median(np.log(old[an > 0] + 0.01) - np.log(new[an > 0] + 0.01), 0)
        new = new * np.exp(np.clip(e, -0.25, 0.25))
    dst[Y0:Y1, X0:X1] = np.clip(blend([old, new.astype("f4")], [1 - k, k], 4), 0.003, 1)
    print("   recopie", nom, r, "corrélation %.2f" % best[0], "décalage cm", np.round(np.array(best[1:]) * 100, 1))


def nettoie():
    I = {}
    for m in (A, C, B):
        y, b, _ = delumine(linear(cv2.imread(str(CACHE / f"{m.nom}_brut.png"))), m)
        if m.nom == "B":
            b = I["bC"]  # peu de brique sur le pan coupé : balance du mur voisin
        I["b" + m.nom] = b
        if m.nom == "B":
            q = [rect(m, r) for r in ((0.12, 0.42, 4.7, 6.8), (1.55, 1.9, 4.7, 6.8))]
            c = np.median(np.concatenate([y[k[2]:k[3], k[0]:k[1]].reshape(-1, 3) for k in q]), 0)
            I["B"] = np.clip(y * (GRES * 0.8 / c), 0.003, 1).astype("f4")
        else:
            I[m.nom] = np.clip(teinte(y, b, m), 0.003, 1)
        print("  ", m.nom, "gain", np.round(1 / b, 2))
    for op in COPIES:
        recopie(I, op)
    for m in MURS:  # baies : fond uni, il n'est lu par aucune face
        t = cv2.resize((m.D < -0.03).astype("u1"), I[m.nom].shape[1::-1], interpolation=cv2.INTER_NEAREST)
        t = cv2.dilate(t, np.ones((23, 23) if m.nom == "B" else (7, 7), "u1"))  # et un peu de bord : dormants blancs
        f = poussetire(I[m.nom], (1 - t).astype("f4"))
        I[m.nom] = np.where(t[..., None] > 0, f, I[m.nom]).astype("f4")
        cv2.imwrite(str(CACHE / f"{m.nom}_net.png"), srgb(I[m.nom]))
    return I


# ---------------------------------------------------------------- planche de détail
CIBLES = dict(corniche=(0.30, 0.385, 0.435), bandeau=(0.092, 0.120, 0.140), tore=(0.130, 0.168, 0.198), nez=(0.056, 0.088, 0.090), plinthe=(0.115, 0.13, 0.155), porte=(0.075, 0.105, 0.145), persienne=(0.115, 0.175, 0.37))
FILANTS = ("corniche", "bandeau", "tore", "plinthe", "nez")


def poses_mur(P, nom):
    """Poses affinées sur le mur voisin de la pièce ; les vues mal calées sont retirées."""
    f = CACHE / f"{nom}_poses.json"
    Q = json.loads(f.read_text())
    return {i: {**P[i], **q} for i, q in Q.items() if q and i in P}


def mur_de(X):
    c = X.reshape(-1, 3).mean(0)[:2]
    return min(MURS, key=lambda m: abs((c - m.a) @ m.n - m.off) + 3 * max(0, -m.u(c), m.u(c) - m.L))


def cuit_details(P):
    """Lit chaque morceau de la planche dans les panoramas, retire la lumière, bouche les parties jamais vues."""
    PQ = {m.nom: poses_mur(P, m.nom) for m in MURS}
    B.D[:] = 0
    PATCHS.pop("persienne", None)
    ext = lambda m: next((v for v in MURS if v is m))
    U, Z = np.meshgrid(0.505 + (np.arange(26) + 0.5) / 26 * 0.165, 6.77 - (np.arange(310) + 0.5) / 310 * 2.07)
    patch("persienne", B.P(U, Z, -0.05), [*B.n, 0], vues=["79bfe639", "98aa85aa", "10964fa7"])
    out = {}
    for nom, k in PATCHS.items():
        fam = "nez" if "_nez" in nom else next((f for f in CIBLES if nom.startswith(f)), "gres")
        cible = np.float32(CIBLES.get(fam, GRES * np.float32([0.84, 0.95, 1.0]) * (0.6 if "dessous" in nom else 0.64)))
        X, N = k["X"], k["N"] / np.linalg.norm(k["N"], axis=-1, keepdims=True)
        pq = PQ[ext(mur_de(X)).nom]
        V = [i for i in pq if i[:8] in k["vues"]] if k.get("vues") else vues_de(X, N, pq, 9, loin=26.0)
        L = lire(X, N, pq, V, pas=max(2, min(9, min(X.shape[:2]) // 12))) if V else []
        if not L:
            out[nom] = np.broadcast_to(cible, X.shape).astype("f4").copy()
            print("   ", nom, "jamais vu : pierre unie")
            continue
        im, doute, conf, _ = fusionne(feuilles(L))
        out[nom] = apprete(im, fam, cible, X if fam in ("bandeau", "tore", "nez") else None)
    # Pièces cachées par les feuilles : reprise de la même pièce, bien vue sur un autre balcon.
    met = lambda n, a: out.__setitem__(n, cv2.resize(a, out[n].shape[1::-1], interpolation=cv2.INTER_AREA))
    joue = {c: out[f"balcon_A_console_joue{c}"].copy() for c in "GD"}
    front = out["balcon_B_consoleA_front"].copy()
    for n in list(out):
        if n[-5:-1] == "joue":
            met(n, joue[n[-1]] if "clef" not in n else joue[n[-1]][:56, 40:85])
        elif n.endswith("_front") and "clef" not in n:
            met(n, front)
    sal = out["balcon_A_dessous"][8:112, 130:310]
    sal = np.hstack([sal, sal[:, ::-1]] * 3)
    sal = np.vstack([sal, sal[::-1], sal])
    n = out["balcon_C_dessous"]
    n[:] = sal[:n.shape[0], :n.shape[1]]
    n = out["balcon_B_dessous"]
    k = np.clip((np.arange(n.shape[0]) - 128) / 14, 0, 1)[:, None, None].astype("f4")
    n[:] = n * k + sal[:n.shape[0], :n.shape[1]] * (1 - k)
    np.savez_compressed(CACHE / "details.npz", **{k: srgb(np.clip(v, 0, 1)) for k, v in out.items()})
    return out


def patine(X, fam):
    """Mousse sur les dessus, coulures sous les larmiers, dessous noircis, joints de pierre : tirés au hasard, par plaques. Écart en log (B, V, R)."""
    h, w = X.shape[:2]
    c = X[:, w // 2]
    m = mur_de(X)
    t = np.gradient(np.c_[(c[:, :2] - m.a) @ m.n, c[:, 2]], axis=0)
    if fam == "nez":
        t[:, 0] = np.gradient(np.linalg.norm(c[:, :2] - X[:, :, :2].reshape(-1, 2).mean(0), axis=1))
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    haut = cv2.GaussianBlur(np.clip(t[:, :1] * -np.sign(t[:, 1:] + 1e-9), -1, 1).astype("f4"), (0, 0), sigmaX=0.01, sigmaY=1.5)  # > 0 : dessus
    haut = haut if haut[: h // 3].mean() > 0 else -haut
    y = (np.arange(h, dtype="f4") / h)[:, None]
    pl = np.clip(0.5 + 0.55 * bruit(h, w, 45, 8) + 0.3 * bruit(h, w, 9, 4), 0, 1)
    fin = bruit(h, w, 0.9, 0.9)
    # mousse : dessus et arêtes, par plaques
    mo = np.clip(1.5 * np.clip(haut, 0, 1) + 0.25 * (1 - y), 0, 1) * np.clip(1.7 * pl - 0.35, 0, 1) * np.clip(0.8 + 0.35 * fin, 0, 1)
    out = -mo[..., None] * np.float32([1.05, 0.52, 0.70])
    # coulures : départs au hasard, plus fortes sous les arêtes, effacées vers le bas
    dep = np.clip(bruit(1, w, 2.2, 0.01) - 0.55, 0, 2) * np.clip(0.6 + 0.8 * bruit(1, w, 60, 0.01), 0, 1.6)
    lg = np.clip(0.55 + 0.25 * bruit(1, w, 5, 0.01), 0.15, 1.2)
    out = out - (0.42 * dep * np.clip(1.15 - y / lg, 0, 1) * np.clip(1 + 0.25 * bruit(h, w, 1.5, 9), 0, 2))[..., None] * np.float32([1.05, 1.0, 0.92])
    # dessous noirci, plaques claires d'usure, grain de la pierre
    out = out - 0.55 * np.clip(-haut, 0, 1)[..., None] * (0.7 + 0.5 * pl[..., None])
    out = out + (0.20 * np.clip(bruit(h, w, 22, 5) - 0.7, 0, 1.5) + 0.075 * fin + 0.06 * bruit(h, w, 3, 2.5))[..., None]
    # joints verticaux entre pierres, tous les 1 à 1,6 m
    if fam != "nez":
        x = float(rng.uniform(40, 150))
        while x < w - 20:
            k = np.exp(-((np.arange(w) - x) / 1.1) ** 2)[None, :, None]
            out = out - 0.55 * k
            out = out + np.where(np.arange(w) > x, float(rng.uniform(-0.09, 0.09)), 0)[None, :, None]
            x += float(rng.uniform(1.0, 1.6)) * PXD
        out = out - out.mean((0, 2))[None, :, None] * 0.0
    if fam == "nez":
        ta = np.clip(0.75 * bruit(h, w, 28, 10) + 0.45 * bruit(h, w, 6, 4), -1.2, 1.6)
        out = out - 0.45 * ta[..., None] * np.float32([1.15, 0.9, 1.0])
        out = out - (np.clip(0.9 - 1.4 * y, 0, 1) * np.clip(0.5 + 0.8 * bruit(h, w, 35, 5), 0, 1.3))[..., None] * np.float32([1.25, 0.45, 0.80])
    return out.astype("f4")


def apprete(im, fam, cible, X=None):
    im = np.clip(im, 0.001, 1).astype("f4")
    l = np.log(im)
    if fam in FILANTS:  # moulure continue : la ligne médiane chasse feuilles et câbles
        med = np.median(l, 1, keepdims=True)
        loc = l - cv2.GaussianBlur(l - med, (0, 0), 60)
        e = cv2.GaussianBlur(np.abs(loc - med).max(-1), (0, 0), 3)
        k = np.clip((e - 0.22) / 0.2, 0, 1)
        k = cv2.GaussianBlur(cv2.dilate(k, np.ones((15, 25))), (0, 0), 5)[..., None]
        if fam == "nez":
            med = med.mean(-1, keepdims=True)
            k[:] = 1  # nez de dalle pollué par les objets des balcons : profil médian et grain
        l = loc * (1 - k) + (med + (0.0 if fam == "nez" else 0.25) * (loc - cv2.GaussianBlur(loc, (0, 0), 4))) * k
        l += 0.03 * cv2.GaussianBlur(rng.normal(0, 1, l.shape[:2]).astype("f4"), (0, 0), 2)[..., None] * 3
    else:
        sg = 45 if fam != "porte" else 80
        b = cv2.GaussianBlur(l, (0, 0), sg)
        l = l - 0.6 * (b - np.median(l.reshape(-1, 3), 0))
    if fam in ("bandeau", "tore", "nez"):
        l = l + patine(X, fam)
    m = np.median(l.reshape(-1, 3), 0)
    d = l - m
    lum = d.mean(-1, keepdims=True)
    if fam in FILANTS:
        lum = 0.30 * np.tanh(lum / 0.30) if fam == "corniche" else 0.95 * np.tanh(lum / 0.95)
        d = lum + (d - d.mean(-1, keepdims=True)) * (0.9 if X is not None else 0.2)
    d = d.mean(-1, keepdims=True) + (d - d.mean(-1, keepdims=True)) * (1.0 if fam in FILANTS else 0.6)
    d = np.where(d > 0, 0.9 * np.tanh(d / 0.9), 1.3 * np.tanh(d / 1.3))
    return np.exp(np.log(cible) + d).astype("f4")


def range_planche(T, larg=2304, g=6):
    """Rangement par étagères ; bords dupliqués sur g pixels. Rend l'image et la place (x, y, w, h) de chaque morceau."""
    place, x, y, hl = {}, 0, 0, 0
    for n in sorted(T, key=lambda n: (-T[n].shape[0], n)):
        h, w = T[n].shape[:2]
        if x + w + 2 * g > larg:
            x, y, hl = 0, y + hl, 0
        place[n] = (x + g, y + g, w, h)
        x, hl = x + w + 2 * g, max(hl, h + 2 * g)
    H = 4 * math.ceil((y + hl) / 4)
    im = np.full((H, larg, 3), GRES, "f4")
    for n, (x, y, w, h) in place.items():
        im[y - g:y + h + g, x - g:x + w + g] = cv2.copyMakeBorder(T[n], g, g, g, g, cv2.BORDER_REPLICATE)
    return im, place


# ---------------------------------------------------------------- relief fin
def tuile(nom, m_par_tuile, h, w, px):
    """Carte scannée CC0 répétée à l'échelle réelle."""
    t = cv2.imread(str(TIERS / nom))
    n = round(m_par_tuile * px)
    t = cv2.resize(t, (n, n), interpolation=cv2.INTER_AREA)
    return np.tile(t, (h // n + 1, w // n + 1, 1))[:h, :w].astype("f4") / 255


def relief_photo(im, px, fort, scan=0.5):
    """Normales : creux des joints et grain tirés de la photo, micro-relief d'un enduit scanné. fort : hauteur en m (carte ou valeur)."""
    h, w = im.shape[:2]
    l = np.log(im @ LUM + 0.01)
    b = cv2.GaussianBlur(l, (0, 0), 0.8) - cv2.GaussianBlur(l, (0, 0), 7)
    H = np.clip(b / 0.35, -1.2, 0.7) * fort
    gx, gy = cv2.Sobel(H, cv2.CV_32F, 1, 0, scale=px / 8), cv2.Sobel(H, cv2.CV_32F, 0, 1, scale=px / 8)
    t = tuile("grey_plaster_03_nor_gl_2k.jpg", 1.6, h, w, px) * 2 - 1
    n = np.dstack([np.ones_like(H), gy + scan * t[..., 1], -gx + scan * t[..., 2]])  # B V R
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    r = tuile("grey_plaster_03_rough_2k.jpg", 1.6, h, w, px)[..., 1]
    ao = np.clip(1 + 0.5 * np.clip(b, -0.8, 0), 0.5, 1)
    return n, r - r.mean(), ao


def jpg(im, q=92, plein=False):
    a = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    if plein:
        a += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, b = cv2.imencode(".jpg", im, a)
    return b.tobytes()


def jeu(im, px, fort, rug, k=0.75):
    """Trio albédo, normales, ORM. Normales à k, ORM à la moitié de la définition."""
    n, r, ao = relief_photo(im, px, fort)
    h, w = im.shape[:2]
    n = cv2.resize(n, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    orm = np.dstack([np.zeros_like(ao), np.clip(rug + 0.35 * r, 0.3, 1), ao])
    orm = cv2.resize(orm, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    u8 = lambda v: np.clip(v * 255 + 0.5, 0, 255).astype("u1")
    return jpg(srgb(im)), jpg(u8(n * 0.5 + 0.5), 92, True), jpg(u8(orm), 88)


# Matières unies : (couleur linéaire RVB, métal, rugosité)
UNIES = dict(email_bleu=((0.02, 0.07, 0.28), 0, 0.3), menuiserie=((0.68, 0.66, 0.61), 0, 0.38), coulisse=((0.50, 0.48, 0.46), 0, 0.45), volet_coffre=((0.38, 0.27, 0.21), 0, 0.6), store_toile=((0.42, 0.25, 0.12), 0, 0.9),
             fer=((0.022, 0.024, 0.026), 0, 0.52), fer_ancien=((0.05, 0.035, 0.028), 0, 0.75), chene=((0.145, 0.105, 0.075), 0, 0.6), laiton=((0.40, 0.29, 0.13), 1, 0.42),
             granit=((0.30, 0.29, 0.28), 0, 0.8), zinc=((0.30, 0.33, 0.35), 0.6, 0.5), zinc_plat=((0.27, 0.30, 0.32), 0.5, 0.6), couvertine=((0.22, 0.22, 0.22), 0, 0.8),
             lames_bois=((0.15, 0.10, 0.068), 0, 0.85), fer_vert=((0.07, 0.092, 0.08), 0.2, 0.7), terre_cuite=((0.38, 0.16, 0.09), 0, 0.85), plastique_vert=((0.022, 0.055, 0.040), 0, 0.5), plante_verte=((0.055, 0.115, 0.03), 0, 0.7), plante_claire=((0.10, 0.18, 0.045), 0, 0.7), plante_seche=((0.17, 0.13, 0.06), 0, 0.8), terreau=((0.03, 0.022, 0.015), 0, 1.0),
             peinture_lucarne=((0.52, 0.47, 0.38), 0, 0.6), peinture_corniche=((0.435, 0.385, 0.30), 0, 0.6), gres_uni=((0.27, 0.235, 0.20), 0, 0.9), vitrage_porte=((0.045, 0.058, 0.048), 0, 0.16), tole_noire=((0.02, 0.02, 0.02), 0, 0.45), verre_f1=((0.015, 0.018, 0.02), 0, 0.04))


# 1932 : bois peints à l'huile, mats et passés (teintes supposées)
BOIS_1932 = dict(menuiserie=(0.40, 0.355, 0.27), peinture_lucarne=(0.33, 0.285, 0.21), peinture_corniche=(0.30, 0.26, 0.195))
if EPOQUE == 1932:
    UNIES.update(zinc=((0.21, 0.215, 0.215), 0.5, 0.62), zinc_plat=((0.20, 0.205, 0.21), 0.45, 0.68), laiton=((0.36, 0.25, 0.10), 1, 0.38))


def bruit(h, w, sx, sy):
    """Bruit doux, écart-type 1."""
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    b = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (h, w))) * np.exp(-2 * np.pi**2 * ((sx * fx) ** 2 + (sy * fy) ** 2)), (h, w)).astype("f4")
    return b / b.std()


def volet():
    """Tablier de volet : lames de 5 cm (pas mesuré : 4,9 cm), profil et teinte relevés sur le volet fermé du 3e étage."""
    n, k = 512, 22
    y = (np.arange(n) + 0.5) / n * k % 1
    pr = np.interp(y, [0, 0.08, 0.16, 0.5, 0.86, 0.95, 1], [-0.62, -0.30, 0.04, 0.08, 0.0, -0.22, -0.62])
    l = pr[:, None] + 0.05 * bruit(n, n, 30, 30) + 0.03 * bruit(n, n, 1.5, 12) + 0.04 * np.repeat(bruit(k, n, 60, 0.01), n // k + 1, 0)[:n]
    cv2.imwrite(str(CACHE / "volet.png"), srgb(np.float32([0.205, 0.265, 0.385]) * np.exp(l)[..., None]))


def scan(nom, couleur):
    """Trio scanné CC0 du dépôt, ramené à une moyenne de 0,5 : la teinte vient des sommets. couleur : part de teinte propre gardée."""
    a = linear(cv2.resize(cv2.imread(str(TEX / f"{nom}_albedo.jpg")), (1024, 1024), interpolation=cv2.INTER_AREA))
    g = a.mean(-1, keepdims=True)
    a = g * (1 + couleur * (a / g - 1))
    a = np.clip(0.5 * a / a.reshape(-1, 3).mean(0), 0.02, 0.95).astype("f4")
    red = lambda n, k: jpg(cv2.resize(cv2.imread(str(TEX / n)), (k, k), interpolation=cv2.INTER_AREA), 92, True)
    return jpg(srgb(a)), red(f"{nom}_normal.jpg", 1024), red(f"{nom}_orm.jpg", 512)


def retouche(I):
    """Orthophotos : perche blanche et repères de réseau du pan coupé (artefacts) recouverts par le côté gauche, en miroir.
    En 1932 : coffrets de réseau du soubassement effacés, patine de suie."""
    def colle(M, y0, y1, x0, src):
        h, w = src.shape[:2]
        a = np.zeros((h + 16, w + 16), "f4")
        a[8:-8, 8:-8] = 1
        a = cv2.GaussianBlur(a, (0, 0), 3)[8:-8, 8:-8, None]
        a = np.clip((a - 0.5) * 2, 0, 1)
        M[y0:y1, x0:x0 + w] = M[y0:y1, x0:x0 + w] * (1 - a) + src * a
    b = I["B"]
    colle(b, 2680, 3408, 352, b[2680:3408, 0:145][:, ::-1].copy())
    if EPOQUE != 1932:
        return I
    for nom, x in (("A", 612), ("C", 157)):
        q = I[nom]
        colle(q, 3312, 3440, x, q[3312:3440, x + 62:x + 122].copy())
    g = np.random.default_rng(1932)
    for nom, q in I.items():
        h, w = q.shape[:2]
        n = lambda sx, sy: (lambda e: e / e.std())(cv2.GaussianBlur(g.normal(0, 1, (h // 4, w // 4)).astype("f4"), (0, 0), sigmaX=sx, sigmaY=sy))
        k = 0.82 - 0.05 * n(30, 40) - 0.05 * n(2.0, 60)  # voile, puis coulures verticales
        k = cv2.resize(np.clip(k, 0.58, 0.97), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        gris = q.mean(-1, keepdims=True)
        I[nom] = ((q + (gris - q) * 0.14) * k).astype("f4")
    return I


def grain(V, N):
    """UV du bois peint : fil le long du plus grand côté de chaque face, 1,2 m par image."""
    e1, e2 = V[:, 1] - V[:, 0], V[:, 3] - V[:, 0]
    l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
    s = np.stack([np.zeros_like(l1), l1, l1, np.zeros_like(l1)], 1)
    t = np.stack([np.zeros_like(l1), np.zeros_like(l1), l2, l2], 1)
    k = (l1 < l2)[:, None]
    d = (V[:, 0] @ np.array([0.73, 0.41, 0.0]))[:, None]
    return np.stack([np.where(k, t, s) + V[:, :1, 2], np.where(k, s, t) + d], -1) / 1.2


def glb(chemin, I, T, P):
    T.pop("porte", None)
    planche, place = range_planche(T)
    px0 = PX
    h, wA, wC, wB = I["A"].shape[0], I["A"].shape[1], I["C"].shape[1], I["B"].shape[1]
    BC = np.hstack([I["C"], I["B"]])
    fort = lambda m, w: np.where(cv2.resize(np.abs(m.D), (w, h), interpolation=cv2.INTER_NEAREST) < 0.006, 0.0035, 0.0014).astype("f4")
    nu = {m.nom: fort(m, w) for m, w in ((A, wA), (C, wC), (B, wB))}
    nu["B"][:] = 0.0014
    for m, L in ((A, BAIES_A), (C, BAIES_C)):  # rinceaux des allèges
        for u, w in L:
            x0, x1, y0, y1 = rect(m, (u - w / 2, u + w / 2, 4.08, 4.49))
            nu[m.nom][y0:y1, x0:x1] = 0.0045
    lame = CACHE / "volet.png"
    vol = linear(cv2.imread(str(lame)))
    ard = linear(cv2.imread(str(TIERS / "roof_slates_02_diff_2k.jpg")))
    ard = cv2.resize(ard, (1024, 1024), interpolation=cv2.INTER_AREA)
    ens = cv2.resize(linear(cv2.imread(str(TIERS / "grey_plaster_03_diff_2k.jpg"))), (512, 512), interpolation=cv2.INTER_AREA)
    ens = (0.75 + 0.25 * ens / ens.reshape(-1, 3).mean(0)) * np.float32([0.29, 0.31, 0.38])
    red = lambda n, k: jpg(cv2.resize(cv2.imread(str(TIERS / n)), (k, k), interpolation=cv2.INTER_AREA), 92, True)
    images, textures, mats, idx = [], [], [], {}

    def tex(b):
        images.append(b)
        textures.append(dict(source=len(images) - 1, sampler=0))
        return dict(index=len(textures) - 1)

    def mat(nom, trio=None, unie=None):
        q = dict(metallicFactor=0.0 if unie is None else unie[1], roughnessFactor=1.0 if unie is None else unie[2])
        M = dict(name=nom, pbrMetallicRoughness=q)
        if unie:
            q["baseColorFactor"] = [*unie[0], 1.0]
        if trio:
            q["baseColorTexture"] = tex(trio[0])
            M["normalTexture"] = tex(trio[1])
            if trio[2]:
                q["metallicRoughnessTexture"] = tex(trio[2])
                M["occlusionTexture"] = dict(q["metallicRoughnessTexture"])
            else:
                q["roughnessFactor"] = 0.85
        idx[nom] = len(mats)
        mats.append(M)
    mat("facade_A", jeu(I["A"], PX, nu["A"], 0.86))
    mat("facade_BC", jeu(BC, PX, np.hstack([nu["C"], nu["B"]]), 0.86))
    mat("detail", jeu(planche, PXD, 0.0014, 0.86))
    v = jeu(vol, 512 / VOLET_H, 0.002, 0.55, 1.0)
    mat("volet_roulant", (v[0], v[1], None))
    mats[-1]["pbrMetallicRoughness"]["roughnessFactor"] = 0.5
    mat("ardoise", (jpg(srgb(ard)), red("roof_slates_02_nor_gl_2k.jpg", 1024), red("roof_slates_02_arm_2k.jpg", 512)))
    mat("enduit_pignon", (jpg(srgb(np.clip(ens, 0, 1))), red("grey_plaster_03_nor_gl_2k.jpg", 512), None))
    mat("chene_porte", scan("bois_brut", 0.25))
    mat("gres_porte", scan("gres_taille", 0.0))
    x0, x1, y0, y1 = rect(C, (9.65, 10.55, 6.97, 7.08))  # teinte du linteau voisin lue sur la photo
    k = np.median(I["C"][y0:y1, x0:x1].reshape(-1, 3), 0)[::-1] / np.array([0.381, 0.328, 0.258])
    mats[-1]["pbrMetallicRoughness"]["baseColorFactor"] = [*np.clip(k * (0.86, 0.83, 0.90), 0.4, 1.0).tolist(), 1.0]
    print("grès de porte, facteur", k.round(2))
    bois = scan("bois_peint", 0.15) if EPOQUE == 1932 else None
    for n, u in UNIES.items():
        mat(n, unie=u)
        if EPOQUE == 1932 and n in BOIS_1932:
            mats.pop()
            mat(n, bois)
            mats[-1]["pbrMetallicRoughness"]["baseColorFactor"] = [*np.minimum(np.array(BOIS_1932[n]) * 2, 1).tolist(), 1.0]

    def uv(mt, page, q):
        if page == "A":
            return "facade_A", np.stack([(q[..., 0] + PAD) * PX / wA, (Z1 - q[..., 1]) * PX / h], -1)
        if page in "BC" and mt == "facade":
            return "facade_BC", np.stack([((q[..., 0] + PAD) * PX + (wC if page == "B" else 0)) / (wC + wB), (Z1 - q[..., 1]) * PX / h], -1)
        if page.startswith("D:"):
            x, y, w, h_ = place[page[2:]]
            q = np.clip(q, 0, 1)
            return "detail", np.stack([(x + q[..., 0] * w) / planche.shape[1], (y + q[..., 1] * h_) / planche.shape[0]], -1)
        if EPOQUE == 1932 and mt in BOIS_1932:
            return mt, None
        return mt, q
    buf, vues, accs, meshes, nodes = bytearray(), [], [], [], []

    def vue(b, cible=None):
        while len(buf) % 4:
            buf.append(0)
        vues.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(b), **({"target": cible} if cible else {})))
        buf.extend(b)
        return len(vues) - 1

    def acc(a, typ, ct, cible, bornes=False):
        d = dict(bufferView=vue(a.tobytes(), cible), componentType=ct, count=len(a) if typ != "SCALAR" else a.size, type=typ)
        if bornes:
            d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accs.append(d)
        return len(accs) - 1
    imesh, tri = {}, {}
    for nom, f in FORMES.items():
        par = {}
        for (mt, page), L in f.f.items():
            for V, N, q in L:
                n, t = uv(mt, page, q)
                if t is None:
                    t = grain(V, N)
                par.setdefault(n, []).append((V.reshape(-1, 3), N.reshape(-1, 3), t.reshape(-1, t.shape[-1])))
        prims, tri[nom] = [], 0
        for n, L in par.items():
            V, N, t = (np.concatenate([l[i] for l in L]) for i in range(3))
            sw = lambda q: np.stack([q[:, 0], q[:, 2], -q[:, 1]], -1)
            M = np.c_[sw(V), sw(N), t].astype("f4")
            M[:, :3], M[:, 3:6] = np.round(M[:, :3], 5), np.round(M[:, 3:6], 4)
            k, inv = np.unique(M, axis=0, return_inverse=True)
            Q = inv.reshape(-1, 4)
            F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
            F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
            e = np.linalg.norm(np.cross(k[F[:, 1], :3] - k[F[:, 0], :3], k[F[:, 2], :3] - k[F[:, 0], :3]), axis=1)
            F = F[e > 1e-9]
            tri[nom] += len(F)
            nn = k[:, 3:6] / np.maximum(np.linalg.norm(k[:, 3:6], axis=1, keepdims=True), 1e-9)
            ct = 5123 if len(k) < 65536 else 5125
            coul = {}
            if k.shape[1] > 8:
                coul["COLOR_0"] = acc((np.c_[k[:, 8:11], np.ones(len(k))] * 65535 + 0.5).astype("<u2"), "VEC4", 5123, 34962)
                accs[-1]["normalized"] = True
            prims.append(dict(attributes=dict(POSITION=acc(k[:, :3].astype("f4"), "VEC3", 5126, 34962, True), NORMAL=acc(nn.astype("f4"), "VEC3", 5126, 34962), TEXCOORD_0=acc(k[:, 6:8].astype("f4"), "VEC2", 5126, 34962), **coul),
                              indices=acc(F.astype("u2" if ct == 5123 else "u4").ravel(), "SCALAR", ct, 34963), material=idx[n]))
        meshes.append(dict(name=nom, primitives=prims))
        imesh[nom] = len(meshes) - 1
    n_tri, nb = 0, {}
    for nom, dz, ex in POSES:
        nb[nom] = nb.get(nom, 0) + 1
        nd = dict(name=("verre_" + nom) if nom.startswith("vitre") else nom + ("" if nb[nom] == 1 else f"_{nb[nom]}"), mesh=imesh[nom])
        if dz:
            nd["translation"] = [0, float(dz), 0]
        if ex:
            nd["extras"] = ex
        nodes.append(nd)
        n_tri += tri[nom]
    nodes.append(dict(name="F1_1_rue_du_Jeu_de_Paume", children=list(range(len(nodes)))))
    im = [dict(bufferView=vue(b), mimeType="image/jpeg") for b in images]
    while len(buf) % 4:
        buf.append(0)
    G = dict(asset=dict(version="2.0", generator="krut f1.py"), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, materials=mats, textures=textures, images=im,
             samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], accessors=accs, bufferViews=vues, buffers=[dict(byteLength=len(buf))])
    j = json.dumps(G, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(buf)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(buf), 0x004E4942) + buf)
    print(chemin, f"{n_tri} triangles affichés, {sum(tri.values())} stockés, {chemin.stat().st_size / 1e6:.1f} Mo dont images {sum(map(len, images)) / 1e6:.1f}", [round(len(b) / 1e6, 1) for b in images])


def main():
    construire()
    P = toutes_poses()
    if "--forme" not in sys.argv:
        for m in (A, C, B):
            cuit_mur(m, P)
        nettoie()
        cuit_details(P)
        volet()
    I = {m.nom: linear(cv2.imread(str(CACHE / f"{m.nom}_net.png"))) for m in MURS}
    T = {k: linear(v) for k, v in np.load(CACHE / "details.npz").items()}
    glb(ROOT / "build" / ("rue-1932" if EPOQUE == 1932 else "rue") / "f1.glb", retouche(I), T, P)


if __name__ == "__main__":
    main()
