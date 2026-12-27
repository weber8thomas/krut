"""Côté gauche de la vue vers la place en 1932 : pignon aveugle, clocher de Sainte-Madeleine, terrain vague clos.

Appelé par decor32.py. Lu sur l'orthophoto de 1932 : mur sud-est clair et sans fenêtre du 2 place de Zurich, bande sombre
continue (palissade et son ombre) au bord du terrain vague, gravats, herbes et sentiers derrière. Lu sur la carte de 1912 :
clocher de brique sombre, cordons de pierre, baies jumelées à abat-sons, balustrade. Tout le reste (hauteur des planches,
couleurs, cabane, reprises d'enduit, cheminées) est supposé.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PIGNON = "PIGNON"
HP, DP = np.array([.8160, -.5780]), -72.35  # plan du pignon : normale vers la rue, distance à l'origine
BORD = []  # contour du pignon (u, z), rempli par pignon()
O = np.array([-117.77, 216.10])  # axe du clocher
COINS = np.array([(-123.71, 216.62), (-118.29, 210.16), (-111.82, 215.58), (-117.25, 222.05)])  # angles du beffroi


def lin(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def hexa(s):
    return lin([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def pignon(S):
    """Remplace le mur à fausses fenêtres par un mur plein de même contour."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    P = S["P"].astype("f8")
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(n, axis=1)
    n /= np.maximum(a, 1e-12)[:, None]
    ici = (S["B"] == "2B812809") & (P[..., 0].min(1) > 16.5)
    d = P[..., :2] @ HP
    face = ici & (n[:, :2] @ HP > .96) & (a > .02)
    q = np.average(d[face].mean(1), weights=a[face] * (np.abs(d[face].mean(1) - DP) < .6))
    dans = ici & (np.abs(d - q) < .45).all(1) & (P[..., 2].max(1) < 27.4)
    t = np.array([-HP[1], HP[0]])
    u, z = P[..., :2] @ t, P[..., 2]
    F = [Polygon(np.stack([u[i], z[i]], 1)).buffer(.03, join_style=2) for i in np.where(face & dans)[0]]
    G = unary_union(F).buffer(.25, join_style=2).buffer(-.28, join_style=2)
    G = max(G.geoms, key=lambda g: g.area) if G.geom_type == "MultiPolygon" else G
    G = Polygon(G.exterior).simplify(.03)
    T = np.array([np.array(g.exterior.coords)[:3] for g in shapely.constrained_delaunay_triangles(G).geoms])
    Q = np.concatenate([(HP * (q + .01)) + T[..., :1] * t, T[..., 1:]], -1)
    BORD.append((float(np.array(G.exterior.coords)[:, 0].min()), np.array(G.exterior.coords)))
    s = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])[:, :2] @ HP < 0
    Q[s] = Q[s][:, ::-1]
    m = len(Q)
    neuf = dict(P=Q, N=np.tile(np.r_[HP, 0], (m, 3, 1)), UV=np.stack([Q[..., :2] @ t, Q[..., 2]], -1), C=np.tile([.70, .65, .56], (m, 3, 1)), M=np.full(m, "enduit_ancien"), B=np.full(m, PIGNON))
    for x, v in neuf.items():
        S[x] = np.concatenate([S[x][~dans], v.astype(S[x].dtype) if x not in ("M", "B") else v])
    print("pignon :", int(dans.sum()), "faces ôtées, mur plein de", round(G.area), "m², contour", len(G.exterior.coords), "points, d", round(float(q), 2))
    return S


def vide_clocher(S):
    """Ôte les murs beiges du clocher (13,5 à 44,3 m) ; le dôme reste."""
    P = S["P"].astype("f8")
    x = (COINS[1] - COINS[0]) / np.linalg.norm(COINS[1] - COINS[0])
    q = np.abs((P[..., :2] - O) @ np.stack([x, [-x[1], x[0]]], 1)).max(-1).max(1)
    i = (S["B"] == "2B812763") & (q < 5.6) & (P[..., 2].min(1) > 13) & (P[..., 2].max(1) < 44.4)
    for k in ("P", "N", "UV", "C", "M", "B"):
        S[k] = S[k][~i]
    b = np.char.startswith(S["M"].astype(str), "brique") & ~np.char.startswith(S["B"].astype(str), "H") & (S["C"].reshape(len(S["C"]), -1).mean(1) > .42)
    S["C"][b] = (np.array([.47, .33, .27]) * (.85 + .3 * np.random.default_rng(4).random((int(b.sum()), 1, 1)))).astype(S["C"].dtype)  # souches blanches : brique
    print("clocher :", int(i.sum()), "faces ôtées ;", int(b.sum()), "faces de souches passées en brique")
    return S


def _toit(c):
    """Ligne du toit (u, z) lue sur le contour."""
    u = np.linspace(c[:, 0].min() + .02, c[:, 0].max() - .02, 80)
    z = [max((a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1]) for a, b in zip(c[:-1], c[1:]) if (a[0] - x) * (b[0] - x) < 0), default=20) for x in u]
    return u, z


def peindre(im, M, r, px, g, carreau, bruit):
    """Vieillit le pignon dans l'atlas : planchers, conduits, reprises, coulures de rive, brique au pied. Supposé."""
    h, w = im.shape[:2]
    Z = ((r["z"].max() - r["z"].min()) - (np.arange(h) - 3) / px)[:, None]
    U = ((np.arange(w) - 3) / px)[None]
    W = (w - 7) / px
    n1, n2 = bruit(g, h, w, .5 * px), bruit(g, h, w, .12 * px)
    im[..., 2] = np.minimum(im[..., 2], im[..., 1] * .84)  # le relevé d'enduit a des écailles bleues : on les ramène au gris brun
    im[..., 0] = np.maximum(im[..., 0], im[..., 1] * 1.06)
    im *= np.array([1.09, 1, .88], "f4")
    for z in np.arange(3.9, 23, 3.15):  # abouts de planchers, un peu plus gris
        b = np.clip((.17 + .015 * n1 - np.abs(Z - z)) / .03, 0, 1)
        im *= (1 - .15 * b)[..., None]
        im *= (1 - .16 * np.clip((.02 - np.abs(Z - z + .18)) / .015, 0, 1) * np.clip(.5 + n1, 0, 1))[..., None]
    for x, l in ((W * .36, .95), (W * .66, .75)):  # conduits de fumée noyés dans le mur
        b = np.clip((l / 2 + .02 * n2 - np.abs(U - x)) / .05, 0, 1)
        im *= (1 - b * (.08 + .36 * np.clip((Z - 11) / 13, 0, 1) ** 1.5 * np.clip(.8 + .35 * n1, .2, 1.3)))[..., None] * np.array([1, 1, 1], "f4")
    for _ in range(9):  # reprises d'enduit à bords droits
        x, z, a, b = g.uniform(.2, W - 2), g.uniform(1.5, 19), g.uniform(.7, 2.6), g.uniform(.5, 2.2)
        k = np.clip(np.minimum((a / 2 - np.abs(U - x - a / 2)), (b / 2 - np.abs(Z - z))) / .04 + .5 * n2, 0, 1)
        im *= (1 + g.choice([-.20, -.14, .12, .18]) * k)[..., None] * (1 + k[..., None] * np.array([.02, 0, -.03], "f4"))
    # coulures sous la rive et le long des arêtes
    p = (np.arange(h)[:, None] - ((r["z"].max() - np.array([np.interp(x, *_toit(BORD[0][1])) for x in r["u"].min() + U[0]])) * px + 3)[None]).clip(0) / px
    L = np.exp(cv2.GaussianBlur(g.normal(0, 1, (1, w)).astype("f4"), (0, 0), .07 * px) * .26 * math.sqrt(px))
    im *= (1 - .42 * np.exp(-p / np.clip(.55 * L, .1, 5)) - .10 * np.exp(-p / .35))[..., None]
    # pied : enduit tombé sur la brique, terre éclaboussée
    q = np.clip((1.5 + .75 * n1 + .30 * n2 + .5 * bruit(g, h, w, 1.5 * px) - Z) / .10, 0, 1)[..., None]
    bq = carreau("brique_ancienne")
    bq = bq / bq.mean() * np.array([.215, .115, .078], "f4")
    im = im * (1 - .25 * np.clip((2.6 + .9 * n1 - Z) / .9, 0, 1))[..., None]
    im = im * (1 - q) + bq * q
    im *= (1 - .45 * np.exp(-Z / .35))[..., None]
    for _ in range(7):  # fissures
        x, y, a = g.uniform(1, W - 1) * px, g.uniform(.25, .8) * h, g.uniform(-.4, .4)
        pts = [(x, y)]
        for _ in range(int(g.integers(12, 40))):
            a = np.clip(a + g.normal(0, .45), -1.1, 1.1)
            x, y = x + math.sin(a) * .12 * px, y + math.cos(a) * .12 * px
            pts.append((x, y))
        k = np.zeros((h, w), "f4")
        cv2.polylines(k, [np.round(np.array(pts) * 16).astype("i4")], False, 1.0, 1, cv2.LINE_AA, 4)
        im *= (1 - .42 * k)[..., None]
    return im


def descente(boite, r, z1, zinc):
    """Tuyau de descente et boîte à eau à l'angle du mur ; dauphin de fonte au pied (supposé)."""
    u, z0 = float(r["u"].max()) - .45, max(float(r["z"].min()), 2.6)
    boite("d32_zinc", u, u + .11, z0 + 1.6, z1, .05, .16, zinc, "gd", 1.0)
    boite("d32_zinc", u - .02, u + .13, z0, z0 + 1.6, .03, .18, zinc * .35, "gdh", 1.0)
    boite("d32_zinc", u - .1, u + .21, z1 - .1, z1 + .28, .04, .28, zinc, "gdb", 1.0)
    for z in np.arange(z0 + 2.2, z1 - .5, 2.0):
        boite("d32_zinc", u - .02, u + .13, z, z + .05, .02, .18, zinc * .7, "gd", 1.0)


def _pan(lot, mat, p0, p1, z0, z1, n, c, T, bas=None):
    """Rectangle vertical entre deux points du plan, tourné vers n."""
    q = np.array([[*p0, z0], [*p1, z0], [*p1, z1], [*p0, z1]], float)
    if np.cross(q[1] - q[0], q[2] - q[0])[:2] @ n < 0:
        q = q[[1, 0, 3, 2]]
    lot.quad(mat, q, T, c)


def _bande(lot, mat, C, e, z0, z1, c, T):
    """Ceinture saillante de e autour du carré C, avec dessus et dessous."""
    n = [(C[(i + 1) % 4] - C[i]) for i in range(4)]
    m = C.mean(0)
    l = np.linalg.norm(n[0]) / 2
    E_ = m + (C - m) * (l + e) / l
    for i in range(4):
        j = (i + 1) % 4
        _pan(lot, mat, E_[i], E_[j], z0, z1, (E_[i] + E_[j]) / 2 - m, c, T)
        for z, s in ((z1, 1), (z0, -1)):
            q = np.array([[*C[i], z], [*C[j], z], [*E_[j], z], [*E_[i], z]])
            if np.cross(q[1] - q[0], q[2] - q[0])[2] * s < 0:
                q = q[::-1]
            lot.quad(mat, q, T, np.asarray(c) * (1 if s > 0 else .6))


def clocher(lot, k0):
    """Tour carrée de brique de Sainte-Madeleine (carte de 1912)."""
    bq, gr, no = hexa("#74503f") / k0["d32_brique"], hexa("#a08f78") / k0["d32_gres"], np.array([.012, .012, .013])
    fut = O + (COINS - O) * 9.3 / 8.4
    att = O + (COINS - O) * 8.0 / 8.4

    def baie(p0, t, n, u, z, l, h, abat):
        a, b = p0 + t * (u - l / 2), p0 + t * (u + l / 2)
        _pan(lot, "d32_fer", a + n * .06, b + n * .06, z, z + h, n, no, 1)
        for x in (u - l / 2 - .12, u + l / 2 + .12):
            _pan(lot, "d32_gres", p0 + t * (x - .14) + n * .2, p0 + t * (x + .14) + n * .2, z - .1, z + h + .1, n, gr, 2)
        _pan(lot, "d32_gres", a - t * .4 + n * .24, b + t * .4 + n * .24, z + h, z + h + .42, n, gr * 1.08, 2)
        _pan(lot, "d32_gres", a - t * .4 + n * .26, b + t * .4 + n * .26, z - .32, z, n, gr * 1.08, 2)
        for v in np.arange(z + .12, z + h - .15, .34) if abat else ():
            q = np.array([[*(a + n * .20), v], [*(b + n * .20), v], [*(b + n * .08), v + .24], [*(a + n * .08), v + .24]])
            if np.cross(q[1] - q[0], q[2] - q[0])[:2] @ n < 0:
                q = q[[1, 0, 3, 2]]
            lot.quad("d32_bois_brut", q, 2, hexa("#6b6258") / k0["d32_bois_brut"])

    for i in range(4):
        j = (i + 1) % 4
        for C, z0, z1 in ((fut, 13.5, 32.5), (COINS, 32.5, 41.4), (att, 41.4, 44.3)):
            t = (C[j] - C[i]) / np.linalg.norm(C[j] - C[i])
            L = np.linalg.norm(C[j] - C[i])
            n = np.array([t[1], -t[0]])
            n = n if n @ (C[i] - O) > 0 else -n
            _pan(lot, "d32_brique", C[i], C[j], z0, z1, n, bq, 3.65)
            if C is not att:  # chaînes d'angle en brique, à peine saillantes
                for a, b in ((0, 1.25), (L - 1.25, L)):
                    _pan(lot, "d32_brique", C[i] + t * a + n * .14, C[i] + t * b + n * .14, z0, z1 - .2, n, bq * 1.10, 3.65)
                for a, s in ((1.25, 1), (L - 1.25, -1)):
                    p = C[i] + t * a
                    _pan(lot, "d32_brique", p, p + n * .14, z0, z1 - .2, t * s, bq * .7, 3.65)
            if C is fut:
                baie(C[i], t, n, L / 2, 27.6, .6, .95, False)
                for u in (L / 2 - 1.05, L / 2 + 1.05):
                    baie(C[i], t, n, u, 22.1, 1.05, 1.35, False)
            elif C is COINS:
                for u in (2.45, L - 2.45):
                    baie(C[i], t, n, u, 36.0, 1.15, 3.75, True)
                baie(C[i], t, n, L / 2, 33.4, .8, 1.5, False)
            else:
                for u in (L / 2 - 1, L / 2 + 1):
                    baie(C[i], t, n, u, 42.6, .6, .65, False)
        # balustrade au pied du beffroi
        t = (fut[j] - fut[i]) / np.linalg.norm(fut[j] - fut[i])
        n = np.array([t[1], -t[0]])
        n = n if n @ (fut[i] - O) > 0 else -n
        L = np.linalg.norm(fut[j] - fut[i])
        for u in np.arange(0, L, .55):
            _pan(lot, "d32_gres", fut[i] + t * u + n * .12, fut[i] + t * (u + .22) + n * .12, 32.9, 33.75, n, gr * .95, 2)
    c = gr * 1.05
    for C, e, z0, z1 in ((fut, .16, 20.6, 20.9), (fut, .30, 32.4, 32.9), (fut, .22, 33.75, 33.95), (COINS, .16, 35.35, 35.6), (COINS, .28, 41.0, 41.3), (COINS, .48, 41.3, 41.65), (att, .30, 44.0, 44.3), (att, .55, 44.3, 44.6)):
        _bande(lot, "d32_gres", C, e, z0, z1, c, 2)


# Tracé de la palissade : 25 cm derrière le trottoir du terrain vague, puis retour vers le pignon (ortho 1932). Portail entrouvert entre G0 et G1.
CLOS = [(-10, 90), (20.3, 75.2), (22.0, 74.6), (23.3, 87), (25.0, 97), (26.7, 107), (28.7, 117), (30.4, 127), (31.5, 134.5), (30.6, 139.6), (27.0, 142.6), (15.6, 147.6)]
PORTAIL = (115.6, 3.4)  # ordonnée du milieu, largeur


def _planche(lot, p, t, n, l, h, z, e, inc, c, r, T=2.0):
    """Une planche debout : face, dos, chant, dessus. inc : dévers dans le plan de la clôture."""
    b = [np.r_[p + t * x, z] for x in (-l / 2, l / 2)]
    k = np.r_[t * inc, 0] * h
    s = r.uniform(-.03, .03)
    q = np.array([b[0], b[1], b[1] + k + [0, 0, h + s], b[0] + k + [0, 0, h - s]])
    m = np.r_[n, 0]
    u0, v0 = int(r.integers(8)) * T / 8.4 + .07, r.uniform(0, T)  # une planche de la photo par planche posée
    uv = np.array([[u0, v0 + h], [u0 + l * .85, v0 + h], [u0 + l * .85, v0], [u0, v0]]) / T
    i = np.array([0, 1, 2, 0, 2, 3])
    for w, f in ((q + m * e, c), (q[[1, 0, 3, 2]] - m * e, c * .8)):
        N = np.cross(w[1] - w[0], w[2] - w[0])
        o = i if N @ (m if w is not None and f is c else -m) > 0 else i[::-1]
        lot.add("d32_palis", w[o], np.tile(m if f is c else -m, (6, 1)), uv[o], np.tile(np.clip(f, .004, 1), (6, 1)))
    lot.quad("d32_palis", [q[3] + m * e, q[2] + m * e, q[2] - m * e, q[3] - m * e], T, np.clip(c * 1.1, 0, 1))
    lot.quad("d32_palis", [q[1] + m * e, q[1] - m * e, q[2] - m * e, q[2] + m * e], T, np.clip(c * .7, 0, 1))


def palissade(lot, k0, z):
    """Clôture de planches de réemploi, poteaux et lisses au dos."""
    r = np.random.default_rng(1932)
    tons = [hexa(c) / k0["d32_palis"] for c in ("#7d756a", "#8a8175", "#6d655b", "#7a6d5d", "#938a7c", "#63594e", "#84766a")]
    nb, vert = 0, hexa("#545548") / k0["d32_palis"]
    for (a, b) in zip(CLOS[:-1], CLOS[1:]):
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        n = np.array([t[1], -t[0]])  # vers la rue
        fond = a[0] < 20
        u, ph, lot_, reste = 0.0, r.uniform(-.05, .05), tons[0], 0
        while u < L:
            l = r.uniform(.12, .19)
            p = a + t * (u + l / 2)
            if reste <= 0:  # les planches viennent par paquets de même provenance
                reste, lot_ = int(r.integers(5, 26)), tons[int(r.integers(len(tons)))]
                lot_ = vert if r.random() < .13 else lot_
                ph = r.uniform(-.09, .09)
            reste -= 1
            u += l + (r.uniform(.004, .022) if r.random() < .93 else r.uniform(.05, .12))
            if abs(p[1] - PORTAIL[0]) < PORTAIL[1] / 2 and p[0] > 24 or r.random() < .012:
                continue
            h = 2.05 + ph + r.normal(0, .025) - (r.uniform(.2, .8) if r.random() < .018 else 0)
            _planche(lot, p + n * r.normal(0, .008), t, n, l, h, z(*p) - .06, .012, r.normal(0, .012), lot_ * r.uniform(.78, 1.2), r)
            nb += 1
            if fond:
                u += .02
        for s in np.arange(.2, L, 2.35):  # poteaux
            p = a + t * s - n * .10
            if abs(p[1] - PORTAIL[0]) < PORTAIL[1] / 2 - .1 and p[0] > 24:
                continue
            _planche(lot, p, t, n, .12, 2.2, z(*p) - .05, .055, 0, tons[2] * .8, r)
        if not (a[1] < PORTAIL[0] < b[1] and a[0] > 24):
            for v in (.45, 1.65):
                p, q = a - n * .035, b - n * .035
                _pan(lot, "d32_bois_brut", p, q, z(*a) + v, z(*b) + v + .10, -n, hexa("#5d554b") / k0["d32_bois_brut"], 2)
    # portail à deux vantaux, l'un ouvert vers le terrain
    i = next(k for k in range(len(CLOS) - 1) if CLOS[k][0] > 24 and CLOS[k][1] < PORTAIL[0] < CLOS[k + 1][1])
    a, b = np.array(CLOS[i], float), np.array(CLOS[i + 1], float)
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([t[1], -t[0]])
    m = a + t * (PORTAIL[0] - a[1]) / t[1]
    c = hexa("#6a5a48") / k0["d32_palis"]
    for s, ang in ((-1, 78), (1, 7)):
        g = m + t * s * (PORTAIL[1] / 2 + .05)
        _planche(lot, g, t, n, .16, 2.45, z(*g) - .05, .08, 0, tons[5], r)
        k = math.radians(ang) * s
        d = -t * s
        d = np.array([d[0] * math.cos(k) - d[1] * math.sin(k), d[0] * math.sin(k) + d[1] * math.cos(k)])
        d = d if (d @ n) < .05 else d - 2 * (d @ n) * n
        e = np.array([d[1], -d[0]])
        e = e if e @ n > 0 or abs(e @ n) < .3 else -e
        for u in np.arange(.14, 1.65, .165):
            p = g + d * u
            _planche(lot, p, d, e, .155, 1.95 + r.normal(0, .015), z(*p) + .06, .014, 0, c * r.uniform(.85, 1.15), r)
        for v in (.35, 1.55):
            _pan(lot, "d32_bois_brut", g + e * .03, g + d * 1.7 + e * .03, z(*g) + v, z(*g) + v + .11, e, c * .8, 2)
            _pan(lot, "d32_bois_brut", g - e * .03, g + d * 1.7 - e * .03, z(*g) + v, z(*g) + v + .11, -e, c * .8, 2)
    print("palissade :", nb, "planches")


def _tas(lot, mat, x, y, R, h, z, c, T, r, n=12):
    """Tas irrégulier : grille polaire bosselée."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    A = np.array([[*(np.array([x, y]) + R * k / 4 * (1 + .22 * math.sin(2 * q + x) + .1 * r.normal()) * np.array([math.cos(q), math.sin(q)])), 0] for k in range(1, 5) for q in a]).reshape(4, n, 3)
    for k in range(4):
        for j in range(n):
            A[k, j, 2] = z(*A[k, j, :2]) - .05 + h * (1 - (k + 1) / 4) ** .8 * r.uniform(.75, 1.2)
    s = np.array([x, y, z(x, y) + h])
    F = [(s, A[0, j], A[0, (j + 1) % n]) for j in range(n)]
    F += [f for k in range(3) for j in range(n) for f in ((A[k, j], A[k + 1, j], A[k + 1, (j + 1) % n]), (A[k, j], A[k + 1, (j + 1) % n], A[k, (j + 1) % n]))]
    F = np.array(F)
    N = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])
    N /= np.linalg.norm(N, axis=1)[:, None]
    col = np.repeat(np.clip(np.asarray(c)[None] * r.uniform(.75, 1.2, (len(F), 1)), .004, 1), 3, 0)
    lot.add(mat, F, np.repeat(N, 3, 0), F[..., :2] / T, col)


def _brique(lot, p, l, d, h, a, k, c, T=3.65):
    """Bloc posé de travers."""
    ca, sa = math.cos(a), math.sin(a)
    X, Y = np.array([ca, sa, k]), np.array([-sa, ca, k * .4])
    Z = np.cross(X, Y)
    Z /= np.linalg.norm(Z)
    v = lambda i, j, m: np.asarray(p, float) + X * l * i + Y * d * j + Z * h * m
    for q in ((v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1)), (v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1)), (v(1, 0, 0), v(1, 1, 0), v(1, 1, 1), v(1, 0, 1)), (v(1, 1, 0), v(0, 1, 0), v(0, 1, 1), v(1, 1, 1)), (v(0, 1, 0), v(0, 0, 0), v(0, 0, 1), v(0, 1, 1))):
        lot.quad("d32_brique", q, T, np.clip(c, .004, 1))


def terrain(lot, k0, z, cube):
    """Gravats, briques, bois et cabane derrière la palissade ; broussailles au pied."""
    r = np.random.default_rng(77)
    bq, ter = hexa("#8a5a47") / k0["d32_brique"], hexa("#93866f") / k0["d32_enduit"]
    for x, y, R, h in ((24.5, 111.5, 2.3, 1.1), (21.5, 121.5, 3.0, 1.9), (13, 107, 3.4, 1.5), (12, 118, 3.0, 1.7), (24.0, 137.5, 2.4, 1.6), (18, 97, 2.6, 1.3)):
        _tas(lot, "d32_enduit", x, y, R, h, z, ter * r.uniform(.8, 1.1), 3, r)
        for _ in range(34):
            q, d = r.uniform(0, 6.3), R * r.uniform(.15, 1.15)
            p = np.array([x + d * math.cos(q), y + d * math.sin(q)])
            _brique(lot, [*p, z(*p) + h * max(0, 1 - d / R) ** .8], .23, .11, .07, r.uniform(0, 6.3), r.normal(0, .35), bq * r.uniform(.7, 1.35))
    # briques récupérées, empilées près du portail
    for i in range(4):
        p = np.array([26.2 - .1 * i, 120.4 + 1.25 * i])
        _brique(lot, [*p, z(*p) - .05], 1.0, 1.1, 1.0 + .35 * r.random(), .15, 0, bq * r.uniform(.9, 1.2))
    # cabane de chantier et bois long
    p = np.array([25.6, 129.5])
    a = math.radians(80)
    cube(lot, "d32_palis", [*p, z(*p) - .1], (math.cos(a), math.sin(a)), 3.4, 2.4, 2.45, hexa("#4d4b41") / k0["d32_palis"], 2, .55)
    for i in range(9):
        q = np.array([22.5 + .22 * i, 124.6])
        _brique(lot, [*q, z(*q) + .12 * (i % 2)], .2, 4.5, .1, r.normal(0, .02), 0, hexa("#8d7c62") / k0["d32_brique"], 9)
    # herbes hautes et ronces : au pied des planches des deux côtés, par touffes, et sur les gravats
    n = 0

    def carte(p, h, l):
        nonlocal n
        a = r.uniform(0, math.pi)
        x, o = np.array([math.cos(a), math.sin(a), 0]), np.array([*p, z(*p) - .08])
        m = np.array([-x[1], x[0], 1.2]) / math.hypot(1, 1.2)
        u0 = .5 * int(r.integers(2))
        Q = np.array([o - x * l / 2, o + x * l / 2, o + x * l / 2 + [0, 0, h], o - x * l / 2 + [0, 0, h]])
        U = np.array([[u0 + .02, .98], [u0 + .48, .98], [u0 + .48, .55], [u0 + .02, .55]])
        i = [0, 1, 2, 0, 2, 3]
        lot.add("feuillage_buisson", Q[i], np.tile(m, (6, 1)), U[i])
        n += 1

    for a, b in zip(CLOS[2:-1], CLOS[3:]):
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        m = np.array([t[1], -t[0]])
        for c in np.arange(0, L, 1.1):
            if r.random() < .45:
                for _ in range(int(r.integers(2, 6))):
                    p = a + t * (c + r.normal(0, .4)) + m * r.uniform(.03, .22)
                    if abs(p[1] - PORTAIL[0]) > 1.9:
                        carte(p, r.uniform(.18, .5), r.uniform(.4, .8))
            for _ in range(2):  # derrière : dépassent ou se voient entre les planches
                p = a + t * (c + r.normal(0, .5)) - m * r.uniform(.4, 2.5)
                if abs(p[1] - PORTAIL[0]) > 2.2:
                    carte(p, r.uniform(.8, 2.3), r.uniform(1.0, 1.9))
    for _ in range(150):
        carte((r.uniform(4, 24), r.uniform(92, 138)), r.uniform(.5, 1.3), r.uniform(.9, 1.8))
    print("terrain vague :", n, "touffes")


def habille_pignon(lot, k0, S):
    """Harpes d'attente en brique sur l'arête de la rue, descente d'eau. Supposé : le voisin n'est pas encore bâti."""
    P = S["P"][S["B"] == PIGNON].astype("f8")
    t = np.array([-HP[1], HP[0]])
    u, z, d = P[..., :2] @ t, P[..., 2], float((P[..., :2] @ HP).mean())
    u1, zb = float(u[(z > 2) & (z < 16)].max()) if ((z > 2) & (z < 16)).any() else float(np.quantile(u, .97)), float(z.min())
    r = np.random.default_rng(5)
    bq = hexa("#7f5444") / k0["d32_brique"]
    o = lambda x, e: HP * (d + e) + t * x
    for i, v in enumerate(np.arange(zb + .3, zb + 17.5, .30)):
        if i % 2:
            continue
        l = r.uniform(.2, .32)
        p = o(u1 - l - .02, 0)
        q = np.array([[*o(u1 - l - .02, .06), v], [*o(u1 - .02, .06), v], [*o(u1 - .02, .06), v + .3], [*o(u1 - l - .02, .06), v + .3]])
        lot.quad("d32_brique", q, 3.65, np.clip(bq * r.uniform(.8, 1.25), 0, 1))
        lot.quad("d32_brique", [[*o(u1 - l - .02, 0), v + .3], [*o(u1 - l - .02, .06), v + .3], [*o(u1 - .02, .06), v + .3], [*o(u1 - .02, 0), v + .3]][::-1], 3.65, np.clip(bq, 0, 1))
        _pan(lot, "d32_brique", o(u1 - l - .02, 0), o(u1 - l - .02, .06), v, v + .3, -t, bq * .7, 3.65)
        del p
