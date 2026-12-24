"""Entrée sculptée de 1905 : linteau de grès échancré au fronton millésimé, porte de chêne à corniche en accolade.

Tracés relevés sur une photo de rue redressée (1 rue du Jeu-de-Paume), en mètres, dans des repères centrés :
la pierre a son origine à l'axe de la porte et sous le linteau, le bois à l'axe et au seuil. Les échelles suivent
la baie. Contours fermés en sens direct vus de la rue ; une peau va toujours du dehors vers le dedans.
"""
from __future__ import annotations

import math

import numpy as np

from . import ornament as O
from .ornament import h01, offset, shade

WIDTH, HEIGHT = 1.055, 2.75  # baie relevée


def up(p, d):
    p = np.asarray(p, "f8")
    return np.c_[p, np.broadcast_to(np.asarray(d, "f8"), len(p))]


def mirror(P):
    """Moitié droite, de l'axe ou du pied vers le haut, complétée par son reflet : contour direct."""
    P = np.asarray(P, "f8")
    Q = P[::-1] * (-1, 1)
    return np.concatenate([P, Q[1:] if abs(P[-1, 0]) < 1e-6 else Q])


def smooth(P, n=4):
    """Courbe douce par tous les points donnés, n pas par intervalle (Catmull-Rom). Colonnes libres : u, z, largeur."""
    P = np.asarray(P, "f8")
    A = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    t = np.arange(n)[:, None] / n
    seg = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3) for a, b, c, d in zip(A, A[1:], A[2:], A[3:])]
    return np.concatenate([*seg, P[-1:]])


def curved(P, corner):
    """Deux courbes douces séparées par le ressaut qui suit le point `corner`."""
    return np.concatenate([smooth(P[: corner + 1], 2), smooth(P[corner + 1:], 3)])


def ridge(G, P, h, d, m, c, flat=0.45, wall=0.62, crease=50.0):
    """Trait en relief : P (u, z, demi-largeur). Flancs raides, dessus bombé, bouts fondus."""
    P = np.asarray(P, "f8")
    t = np.gradient(P[:, :2], axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.c_[-t[:, 1], t[:, 0]]
    s = np.array([(1, -0.05), (0.92, wall), (flat, 1.0), (-flat, 1.0), (-0.92, wall), (-1, -0.05)])
    k = np.minimum(1, P[:, 2] / max(P[:, 2].max() * 0.55, 1e-6))
    g = np.stack([up(P[:, :2] + n * (P[:, 2:3] * a), d + h * b * (k if b > 0 else 1)) for a, b in s], 1)
    G.skin(g, m, c, crease)
    for q in (g[0][::-1], g[-1]):
        G.poly(q[::-1], m, c)


def dome(G, u, z, a, b, h, d, m, c, turn=0.0, n=12, prof=((1, -0.05), (0.94, 0.45), (0.7, 0.85), (0.35, 1.0))):
    """Bossage ovale de demi-axes a et b, tourné de `turn`."""
    q = np.linspace(0, 2 * math.pi, n, endpoint=False)
    E = np.c_[a * np.cos(q), b * np.sin(q)] @ np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
    R = [up(E * r + (u, z), d + h * y) for r, y in prof]
    G.skin(R, m, c, 60, closed=True)
    G.poly(R[-1], m, c)


def leaf(G, P, w, h, d, m, c, n=5):
    """Feuille galbée le long d'une ligne : pointue aux deux bouts, arête au milieu."""
    P = smooth(P, 3)
    t = np.linspace(0, 1, len(P))
    e = w * np.sin(math.pi * np.clip(0.12 + 0.85 * t, 0, 1)) ** 0.8
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = np.c_[-T[:, 1], T[:, 0]]
    lift = h * (0.55 + 0.45 * np.sin(math.pi * t))
    s = np.array([(1, -0.05), (0.75, 0.6), (0.12, 1.0), (-0.12, 1.0), (-0.75, 0.45), (-1, -0.05)])
    G.skin(np.stack([up(P + N * e[:, None] * a, d + (lift if b > 0 else h) * b) for a, b in s], 1), m, c, 35)


def ring_wall(G, P, d0, d1, m, c, crease=30.0):
    """Paroi le long d'un contour direct : de d0 vers d1 en allant vers le dedans."""
    G.skin([up(P, d0), up(P, d1)], m, c, crease, closed=True)


def pitted(G, P, d, m, c, step=0.006, amp=0.0014):
    """Champ piqué à la boucharde : petites facettes irrégulières dans un contour."""
    import shapely

    P = np.asarray(P, "f8")
    poly = shapely.Polygon(P)
    lo, hi = P.min(0), P.max(0)
    X, Z = np.meshgrid(np.arange(lo[0] - step, hi[0] + 2 * step, step), np.arange(lo[1] - step, hi[1] + 2 * step, step))
    r = np.random.default_rng(1905)
    X, Z = X + r.uniform(-0.3, 0.3, X.shape) * step, Z + r.uniform(-0.3, 0.3, X.shape) * step
    V = np.stack([X, Z, d + r.uniform(-amp, amp, X.shape)], -1)
    A, B, C, D = (V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1])
    T = np.concatenate([np.stack([A, B, C], 2).reshape(-1, 3, 3), np.stack([A, C, D], 2).reshape(-1, 3, 3)])
    T = T[shapely.contains_xy(poly.buffer(0.7 * step), *T.mean(1)[:, :2].T)]  # le bord passe sous la moulure
    G.tris(T, T[..., :2], m, c)


# --------------------------------------------------------------------------- pierre

# Fronton, moitié droite, du pied vers la pointe : silhouette puis bord du champ creusé (z au-dessus du linteau).
SHAPE = [(0.395, 0.205), (0.39, 0.236), (0.378, 0.252), (0.362, 0.25), (0.342, 0.236), (0.31, 0.23), (0.28, 0.238), (0.256, 0.26), (0.242, 0.288), (0.237, 0.313),
         (0.176, 0.313), (0.166, 0.336), (0.142, 0.38), (0.103, 0.425), (0.062, 0.455), (0.026, 0.468), (0.0, 0.474)]
FIELD = [(0.272, 0.166), (0.268, 0.188), (0.26, 0.208), (0.243, 0.234), (0.226, 0.258), (0.214, 0.28), (0.208, 0.298),
         (0.145, 0.298), (0.141, 0.32), (0.128, 0.352), (0.106, 0.385), (0.076, 0.415), (0.044, 0.437), (0.0, 0.46)]
# Millésime en rubans, disposé en éventail au-dessus de l'anneau : (u, z, demi-largeur).
DIGITS = [
    [(-0.082, 0.312, 0.003), (-0.078, 0.33, 0.005), (-0.07, 0.362, 0.006), (-0.066, 0.371, 0.004)],  # drapeau du 1
    [(-0.066, 0.372, 0.004), (-0.066, 0.34, 0.006), (-0.056, 0.314, 0.0065), (-0.044, 0.293, 0.007), (-0.034, 0.276, 0.004)],  # fût du 1
    [(-0.033, 0.353, 0.004), (-0.025, 0.356, 0.005), (-0.024, 0.345, 0.0055), (-0.036, 0.341, 0.0055), (-0.047, 0.351, 0.0055), (-0.05, 0.366, 0.006), (-0.043, 0.379, 0.0062),
     (-0.03, 0.383, 0.0065), (-0.014, 0.373, 0.0068), (-0.005, 0.35, 0.0068), (-0.004, 0.328, 0.006), (-0.01, 0.315, 0.0055), (-0.02, 0.32, 0.005)],  # 9 : crosse et boucle
    [(-0.022, 0.324, 0.006), (-0.03, 0.312, 0.0065), (-0.034, 0.294, 0.006), (-0.036, 0.277, 0.003)],  # queue du 9
    [(0.068, 0.34, 0.0035), (0.078, 0.345, 0.0055), (0.09, 0.343, 0.006), (0.1, 0.334, 0.006), (0.106, 0.322, 0.0035)],  # drapeau du 5
    [(0.07, 0.341, 0.004), (0.061, 0.33, 0.0055), (0.056, 0.313, 0.005), (0.059, 0.302, 0.003)],  # jambage du 5
    [(0.066, 0.334, 0.004), (0.077, 0.327, 0.006), (0.084, 0.31, 0.0062), (0.079, 0.292, 0.0062), (0.066, 0.283, 0.0062), (0.054, 0.286, 0.0062), (0.051, 0.294, 0.004)],  # panse du 5
]
ZERO = [(0.045, 0.38), (0.056, 0.372), (0.056, 0.35), (0.048, 0.33), (0.035, 0.314), (0.022, 0.313), (0.014, 0.326), (0.015, 0.345), (0.024, 0.365), (0.035, 0.378)]
RING = [(0.0, 0.31), (-0.017, 0.294), (-0.031, 0.266), (-0.035, 0.241), (-0.029, 0.222), (-0.016, 0.21), (0.0, 0.205)]  # moitié gauche, de la pointe au pied
HOLE = [(0.0, 0.276), (-0.013, 0.264), (-0.024, 0.246), (-0.027, 0.233), (-0.023, 0.223), (-0.013, 0.217), (0.0, 0.215)]
VINE = [(-0.194, 0.206, 0.004), (-0.189, 0.22, 0.006), (-0.17, 0.231, 0.0068), (-0.14, 0.232, 0.0068), (-0.112, 0.224, 0.0062), (-0.09, 0.222, 0.006), (-0.055, 0.219, 0.006), (-0.026, 0.221, 0.005)]


def digits(G, text, d, m, c):
    """« 1905 » en rubans Art nouveau. Une autre date est écrite en capitales simples."""
    from . import signs

    if text != "1905":
        signs.text(G, text, "serif", -0.09, 0.3, 0.18, 0.09, d, 0.016, m, c)
        return
    for s in DIGITS:
        ridge(G, smooth(np.array(s) * (1, 1, 1.18), 3), 0.018, d, m, c)
    q = smooth(np.array([*ZERO, ZERO[0]]), 2)[:-1]
    ridge(G, np.c_[np.concatenate([q, q[:1]]), np.full(len(q) + 1, 0.007)], 0.017, d, m, c)
    dome(G, 0.028, 0.334, 0.011, 0.0125, 0.013, d, m, c, turn=-0.5)
    ridge(G, np.c_[O.spiral((0.028, 0.334), 0.0015, 0.007, 0, 3.2 * math.pi, 16), np.full(16, 0.0016)], 0.003, d + 0.0115, m, c)


def pediment(G, d, back, m, c, text):
    """Fronton pris dans le linteau : dessus en glacis, champ piqué, millésime, anneau en ogive et rinceau."""
    P, F = mirror(curved(SHAPE, 9)), mirror(curved(FIELD, 6))
    k = 0.007
    first = len(G.m.P)
    y = P[0, 1]  # le champ descend plus bas que le fronton, dans le linteau
    i = np.flatnonzero(F[:, 1] > y)
    x = float(np.interp(y, F[[i[0] - 1, i[0]], 1], F[[i[0] - 1, i[0]], 0]))
    E = offset(P, k, False)
    E[[0, -1], 1] = y
    G.poly([*E, (-x, y), *F[i][::-1], (x, y)], m, c, d=d)
    M = offset(P, 0.4 * k, False)
    M[[0, -1], 1] = y
    G.skin([up(P, d - k), up(M, d - 0.25 * k), up(E, d)], m, c, 30)
    rear = P * (1.12, 1) + (0, 0.052)  # l'arrière, plus haut, laisse filer l'eau vers la rue
    rear[[0, -1], 1] = P[0, 1]
    G.skin([up(rear, back), up(P, d - k)], m, shade(c, 0.98), 30)
    G.poly(rear[::-1], m, c, d=back)
    lip = [(0, 0), (0.003, -0.004), (0.0045, -0.011), (0.0075, -0.0125), (0.0095, -0.02), (0.0105, -0.036)]  # double arête, puis fond
    G.skin([up(offset(F, a), d + b) for a, b in lip], m, shade(c, 0.97), 25, closed=True)
    O.whole(G, first, each=True)
    f = d - 0.032
    first = len(G.m.P)
    pitted(G, F, f, m, shade(c, 0.93))
    O.whole(G, first)
    first = len(G.m.P)
    t = shade(c, 1.03)
    digits(G, text, f, m, t)
    R, H = smooth(RING, 3), smooth(HOLE, 3)  # anneau en ogive : bourrelet entre deux contours directs
    R, H = (np.concatenate([q, q[-2:0:-1] * (-1, 1)]) for q in (R, H))
    G.skin([up(R, f - 0.002), up(R * 0.93 + H * 0.07, f + 0.013), up(R * 0.62 + H * 0.38, f + 0.021), up(R * 0.3 + H * 0.7, f + 0.019), up(R * 0.06 + H * 0.94, f + 0.012), up(H, f - 0.002)], m, t, 50, closed=True)
    for s in (1, -1):
        V = smooth(np.array(VINE) * (s, 1, 1), 3)
        ridge(G, V if s > 0 else V[::-1], 0.018, f, m, t)
        dome(G, -0.196 * s, 0.206, 0.0095, 0.0095, 0.023, f, m, t)
        ridge(G, smooth(np.array([(-0.108, 0.226, 0.005), (-0.105, 0.214, 0.0058), (-0.106, 0.205, 0.004)]) * (s, 1, 1), 3), 0.02, f, m, t)
        for x in ((-0.112, 0.232), (-0.125, 0.249)), ((-0.104, 0.232), (-0.098, 0.25)):  # petites feuilles
            leaf(G, np.array([x[0], np.mean(x, 0) + (0.002 * s, 0), x[1]]) * (s, 1), 0.0045, 0.012, f, m, t)
    O.whole(G, first, each=True)


def stone(G, b, back):
    """Encadrement : montants chanfreinés entre deux arrêts, linteau d'un bloc échancré, coussinets, fronton."""
    s, m, c, d = b.s, b.smat, b.stint, b.d0 + b.sd
    sx, zb, zt = b.w / WIDTH, b.zb, b.zt
    top, x0, x1 = b.top, b.ul - b.wl, b.ur + b.wr
    A, B = 0.31 * sx, 0.262 * sx  # échancrure du linteau
    N = [(b.ul, zt), (b.u - A, zt), (b.u - B, zt + 0.06), (b.u + B, zt + 0.06), (b.u + A, zt), (b.ur, zt)]
    if G.lod:
        G.poly([(x0, zb), (b.ul, zb), *N, (b.ur, zb), (x1, zb), (x1, top), (x0, top)], m, c, d=d)
        I = np.array([(b.ul, zb), *N, (b.ur, zb)])
        G.skin([up(I, back), up(I, d)], m, c)
        X = np.array([(x0, zb), (x0, top), (x1, top), (x1, zb)])
        G.skin([up(X, d), up(X, b.db)], m, c, 0)
        if s.get("millesime") and G.lod == 1:
            P = mirror(SHAPE) * (sx, 1) + (b.u, zt)
            G.poly(P, m, c, d=d + 0.001)
            G.skin([up(P, d - 0.2), up(P, d)], m, c, 0)
            G.poly((mirror(FIELD) * (sx, 1) + (b.u, zt)), m, shade(c, 0.78), d=d + 0.003)
        return
    foot = s.get("pied") or {}
    cf, zr = foot.get("color") or c, zb + foot.get("h", 0.0)  # pied des montants dans une autre pierre
    a, e = zb + foot.get("arret", 0.24), zt - 0.27  # arrêts du chanfrein
    k = min(0.06, 0.4 * min(b.wl, b.wr))
    tone = lambda i: shade(c, 0.965 + 0.07 * h01(G.seed, "entree", i))  # noqa: E731
    t = np.linspace(0, math.pi / 2, 4)
    foot_z, head_z = [(a + 1.1 * k * (1 - math.cos(q)), math.sin(q)) for q in t], [(e - 1.05 * k, 1.0), (e, 0.0)]  # arrêt en congé au pied, en biseau droit sous le linteau
    prof = np.array([(1, 0), (0.86, 0.2), (0.8, 0.2), (0.45, 0.52), (0.14, 0.62), (0.12, 0.92), (0, 1.0)])  # part de k : écart au tableau, creux
    g = 0.0022
    first = len(G.m.P)
    cuts = [zb, *([zr] if zr > a + 2 * k else []), zb + 0.52 * b.h, zt]
    for x, i, r in ((x0, b.ul, -1), (x1, b.ur, 1)):
        edge = [(zb, 0.0), *foot_z, *head_z, (zt, 0.0)]
        ze, qe = np.array(edge).T
        for j, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            y = np.array([lo + g, *ze[(ze > lo + g) & (ze < hi - g)], hi - g])
            E = np.c_[i + r * k * np.interp(y, ze, qe), y]
            Q = np.concatenate([[(x, lo + g)], E, [(x, hi - g)]])
            G.poly(Q if r < 0 else Q[::-1], m, cf if j == 0 and len(cuts) == 4 else tone(j + 5 * r), d=d)
        for y in cuts[1:]:
            u0, u1 = sorted((x, i + r * k if y < zt else i))
            G.quads([[(u0, y - 3 * g, d - 0.005), (u1, y - 3 * g, d - 0.005), (u1, y + 3 * g, d - 0.005), (u0, y + 3 * g, d - 0.005)]], m, shade(c, 0.55))
    slab = (b.o.get("door") or {}).get("marches") or {}  # seuil : la dalle de la marche file jusqu'à la porte
    if slab:
        G.quads([[(b.ul, zb + 0.001, d), (b.ur, zb + 0.001, d), (b.ur, zb + 0.001, back), (b.ul, zb + 0.001, back)]], O.matter(slab.get("material") or m), slab.get("color") or c)
    J = [np.array([(b.u - 0.36 * sx, zt), (b.u - 0.42 * sx, top)]), np.array([(b.u + 0.365 * sx, zt), (b.u + 0.41 * sx, top)])]  # joints obliques de la clef
    h = np.array([(0.0035, 0)])
    F = mirror(curved(FIELD, 6)) * (sx, 1) + (b.u, zt)  # le champ sculpté descend dans le linteau
    i0 = np.flatnonzero(F[:, 1] > top)
    xr, xl = (float(np.interp(top, F[[j - 1, j], 1], F[[j - 1, j], 0])) for j in (i0[0], i0[-1] + 1)) if len(i0) else (0, 0)
    lowr, lowl = F[: i0[0]], F[i0[-1] + 1:]
    G.poly([(x0, zt + g), (b.ul, zt + g), *(J[0][:1] - h), *(J[0][1:] - h), (x0, top)], m, tone(20), d=d)
    G.poly([*(J[1][:1] + h), (b.ur, zt + g), (x1, zt + g), (x1, top), *(J[1][1:] + h)], m, tone(21), d=d)
    G.poly([*(J[0][:1] + h), *N[1:5], *(J[1][:1] - h), *(J[1][1:] - h), (xr, top), *lowr[::-1], *lowl[::-1], (xl, top), *(J[0][1:] + h)], m, tone(22), d=d)
    if s.get("millesime"):  # dessus du linteau, de part et d'autre du fronton
        q = np.array([(x0, top, d), (b.u - 0.39 * sx, top, d), (b.u - 0.39 * sx, top, d - 0.08), (x0, top, d - 0.08)])
        G.quads([q, (q * (-1, 1, 1) + (2 * b.u, 0, 0))[[1, 0, 3, 2]]], m, tone(22))
    for q in J:
        G.quads([[(*(q[0] - 2 * h[0]), d - 0.005), (*(q[0] + 2 * h[0]), d - 0.005), (*(q[1] + 2 * h[0]), d - 0.005), (*(q[1] - 2 * h[0]), d - 0.005)]], m, shade(c, 0.5))
    for X in [(x0, zb), (x0, top)], [(x1, top), (x1, zb)]:
        G.skin([up(X, d), up(X, b.db)], m, c, 0)
    ze, qe = np.array([(zb, 0.0), *foot_z, *head_z, (zt, 0.0)]).T
    for i, r in ((b.ul, -1), (b.ur, 1)):  # moulure en creux qui meurt aux deux arrêts, puis tableau ; une pierre par assise
        for j, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            y = np.array([lo, *ze[(ze > lo + 1e-6) & (ze < hi - 1e-6)], hi])
            q, col = np.interp(y, ze, qe), cf if j == 0 and len(cuts) == 4 else tone(j + 5 * r)
            S = [np.c_[i + r * k * o * q, y, d - 0.9 * k * n * q] for o, n in prof]
            S.append(np.c_[np.full(len(y), i), y, np.full(len(y), back)])
            G.skin(S if r > 0 else S[::-1], m, col, 28)
    O.whole(G, first)
    first = len(G.m.P)
    I = np.array(N)  # sous-face : glacis derrière l'échancrure, puis plafond droit jusqu'au bois
    K = I + np.array([(0, 0), (0, 0), (0.03 * sx, -0.035), (-0.03 * sx, -0.035), (0, 0), (0, 0)])
    G.skin([up(K, back), up(K, d - 0.105), up(I, d - 0.012), up(I + (0, 0), d)], m, shade(c, 0.97), 20)
    t = np.linspace(math.pi, math.pi / 2, 9)
    for i, r in ((b.ul, 1), (b.ur, -1)):  # coussinets : l'angle rentrant s'arrondit en quart d'ovale
        P = np.array([(0, -0.17), (0.026, -0.17), (0.026, -0.148), *np.c_[0.18 + 0.154 * np.cos(t), -0.148 + 0.142 * np.sin(t)], (0.2, -0.004), (0.2, 0)]) * (r * sx, 1) + (i, zt)
        f = d - 0.052
        L = np.array([(i, zt), *P])
        G.poly(L if r > 0 else L[::-1], m, shade(c, 0.98), d=f)
        G.skin([up(P, back), up(P, f)][:: 1 if r > 0 else -1], m, c, 35)
    O.whole(G, first, each=True)
    if s.get("millesime"):
        H = G.at(b.u, zt, 0)
        pediment(H, d, back + 0.045, m, tone(22), str(s["millesime"]))


# --------------------------------------------------------------------------- chêne

GLASS_W, SPRING, CROWN, SILL = 0.29, 1.84, 2.085, 1.09
CORNICE = [(-0.459, 2.246), (-0.274, 2.246), (-0.274, 2.324), (-0.22, 2.3265), (-0.17, 2.334), (-0.125, 2.35), (-0.085, 2.373), (-0.05, 2.4), (-0.02, 2.431), (0.0, 2.454)]
R4 = lambda *p: [((x - 855) / 3600, 2.37 - y / 3600) for x, y in p]  # noqa: E731  tracés lus sur l'agrandissement du bouquet


BOUQUET = R4((1534, 605), (1534, 430), (1290, 375), (1150, 310), (1030, 240), (950, 185), (855, 115))


def bouquet(G, d, m, c):
    """Bouquet sous l'accolade : bouton entre deux paires de volutes, feuilles d'acanthe jusqu'aux angles, trèfle à la pointe."""
    P = mirror(BOUQUET)
    f = d - 0.013
    G.poly(offset(P, 0.002), m, shade(c, 0.84), d=f)
    G.skin([up(P, d), up(offset(P, 0.002), d - 0.003), up(offset(P, 0.002), f)], m, shade(c, 0.9), 20, closed=True)
    t = shade(c, 1.1)
    dome(G, 0.0, R4((855, 415))[0][1], 0.0155, 0.024, 0.019, f, m, t)
    q = np.linspace(0, math.pi, 9)
    z0 = P[0, 1] - 0.002
    for r0, r1, y0, y1 in ((0.027, 0.022, 0.008, 0.017), (0.022, 0.0, 0.017, 0.021)):  # demi-soleil du bas
        A, B = (np.c_[r * np.cos(q), z0 + r * np.sin(q), np.full(9, f + y)] for r, y in ((r0, y0), (max(r1, 1e-4), y1)))
        G.skin([A, B], m, t, 30)
    G.skin([np.c_[0.027 * np.cos(q), z0 + 0.027 * np.sin(q), np.full(9, f)], np.c_[0.027 * np.cos(q), z0 + 0.027 * np.sin(q), np.full(9, f + 0.008)]], m, t, 30)
    dome(G, 0, R4((855, 165))[0][1], 0.013, 0.012, 0.015, f, m, t, n=10)
    curls = [[(840, 505, 14), (775, 440, 22), (728, 360, 23), (742, 298, 22), (785, 280, 20), (815, 300, 17), (808, 325, 11)],
             [(775, 555, 14), (690, 498, 19), (640, 410, 21), (628, 325, 21), (650, 280, 20), (668, 300, 12)]]
    leaves = [([(735, 575), (640, 535), (560, 512), (500, 520)], 22), ([(730, 597), (650, 590), (590, 575)], 13), ([(600, 590), (520, 570), (430, 545), (395, 575)], 25),
              ([(560, 450), (480, 408), (400, 412), (350, 450)], 27), ([(345, 470), (290, 452), (200, 462)], 20), ([(395, 590), (350, 560), (330, 520), (365, 495)], 25),
              ([(310, 595), (255, 560), (215, 520), (185, 520)], 30), ([(610, 420), (565, 385), (530, 335)], 24), ([(620, 330), (605, 300), (600, 285)], 16),
              ([(560, 420), (520, 385), (515, 350)], 14), ([(720, 250), (700, 225), (745, 215)], 12), ([(790, 245), (775, 205), (800, 190)], 20),
              ([(250, 500), (225, 470), (190, 445)], 18), ([(440, 505), (400, 480), (360, 478)], 18), ([(505, 470), (470, 455), (440, 470)], 14), ([(690, 300), (675, 262), (705, 250)], 14)]
    for s in (1, -1):
        for q in curls:
            A = np.array(q, "f8")
            A = np.c_[np.array(R4(*A[:, :2])) * (s, 1), A[:, 2] / 3600]
            V = smooth(A, 3)
            ridge(G, V, 0.017, f, m, t, flat=0.3, wall=0.6)
        for q, w in leaves:
            V = np.array(R4(*q)) * (s, 1)
            leaf(G, V, 1.7 * w / 3600, 0.0135, f, m, t)
            leaf(G, V[[0, -1]] * 0.4 + V[[1, -2]] * 0.6, 0.25 * w / 3600, 0.004, f + 0.0115, m, shade(c, 1.2))


def returns(G, P, d, m, c):
    """Bouts d'une moulure : le profil revient vers le mur. P : bords de gauche et de droite, de bas en haut."""
    for q, s in zip(P, (-1, 1)):
        W = np.c_[q[:, :2], np.full(len(q), d)]
        G.skin([q, W] if s < 0 else [W, q], m, c, 26)


def moulding(G, line, sect, d, m, c, turn=0.75):
    """Corniche suivant une ligne de gauche à droite. sect : (hauteur, saillie) de bas en haut ; bouts coupés d'onglet."""
    ln, out, g = np.asarray(line, "f8"), max(b for _, b in sect), []
    for a, b in sect:
        q = offset(ln, a, False)
        q[[0, -1]] = ln[[0, -1]] + np.array([(1, 0), (-1, 0)]) * turn * (out - b) + (0, a)
        g.append(up(q, d + b))
    g = np.array(g)
    G.skin(g, m, c, 26)
    returns(G, (g[:, 0], g[:, -1]), d, m, c)


def rail(G, x, z, sect, d, m, c):
    """Moulure horizontale de demi-longueur x."""
    out = max(b for _, b in sect)
    moulding(G, [(-x - 0.7 * out, z), (x + 0.7 * out, z)], sect, d, m, c, 1.0)


def flower(G, z, d, m, c):
    """Losange en creux à fleur de huit pétales, au milieu d'un losange étiré en relief."""
    O_, I = np.array([(0.226, 0), (0.06, 0.066), (-0.06, 0.066), (-0.226, 0), (-0.06, -0.066), (0.06, -0.066)]), np.array([(0.121, 0), (0, 0.055), (-0.121, 0), (0, -0.055)])
    h = 0.015
    E = O_ * (0.97, 0.94)
    G.poly(E + (0, z), m, shade(c, 1.05), holes=[(I + (0, z))[::-1]], d=d + h)
    G.skin([up(O_ + (0, z), d), up(E + (0, z), d + h)], m, c, 0, closed=True)
    G.skin([up(I + (0, z), d + h), up(I * 0.94 + (0, z), d + 0.002)], m, shade(c, 0.9), 0, closed=True)
    G.poly(I * 0.94 + (0, z), m, shade(c, 0.6), d=d + 0.002)
    for i in range(16):
        a = math.pi * i / 8
        r = 1 / (abs(math.cos(a)) / 0.106 + abs(math.sin(a)) / 0.047)
        if i % 2 == 0:
            r *= 0.92
        u = np.array([math.cos(a), math.sin(a)])
        leaf(G, np.array([u * 0.011, u * (0.55 * r), u * r]) + (0, z), 0.0075 if i % 2 == 0 else 0.0058, 0.0105, d + 0.002, m, shade(c, 1.06))
    dome(G, 0, z, 0.0115, 0.0115, 0.0145, d + 0.002, m, shade(c, 1.1))


def hammered(G, P, d, tint):
    """Verre martelé : la vitre reste plane, ses normales ondulent."""
    import shapely

    P = np.asarray(P, "f8")
    lo, hi, s = P.min(0), P.max(0), 0.021
    X, Z = np.meshgrid(np.linspace(lo[0], hi[0], int((hi[0] - lo[0]) / s) + 2), np.linspace(lo[1], hi[1], int((hi[1] - lo[1]) / s) + 2))
    r = np.random.default_rng(12)
    n = np.stack([r.normal(0, 0.05, X.shape), r.normal(0, 0.05, X.shape), np.ones(X.shape)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    V = np.stack([X, Z, np.full(X.shape, d)], -1)
    f = lambda A: np.concatenate([np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([A[:-1, :-1], A[1:, 1:], A[1:, :-1]], 2).reshape(-1, 3, 3)])  # noqa: E731
    T, N = f(V), f(n)
    k = shapely.contains_xy(shapely.Polygon(P).buffer(1.5 * s), *T.mean(1)[:, :2].T)  # le bord passe derrière le bois
    G.tris(T[k], T[k][..., :2], "verre", tint, N[k])


def oak(G, b, df, D):
    """Porte de chêne : imposte lambrissée, corniche en accolade, bouquet sculpté, vitre cintrée à petits bois sous une
    moulure à crossettes, losange fleuri, panneau à ressauts, jet d'eau, fers plats et plaques de propreté."""
    m, base = D.get("material") or "bois_peint", D.get("color") or "#6f5647"
    low = D.get("color_bas") or shade(base, 1.06)  # le bas, plus frotté, est plus blond
    G = G.at(b.u, b.zb, 0)
    sx, sz = b.w / WIDTH, b.h / HEIGHT
    J = O.Local(type(G.m)(), (0, 0, 0), (1, 0, 0), (0, 0, 1), 0, G.q, seed=G.seed)  # dessinée à ses cotes, puis posée
    J.R = np.eye(3)
    leaf_parts(J, m, base, D)
    P = np.concatenate(J.m.P) * (sx, sz, 1) + (0, 0, df)
    N, UV, T, M = np.concatenate(J.m.N), np.concatenate([q[..., :2] for q in J.m.UV]), np.concatenate(J.m.T), np.array(J.m.M)
    # Fil du bois : debout dans les montants, couché dans les traverses.
    q = P.mean(1) / (sx, sz, 1)
    debout = (np.abs(q[:, 0]) > 0.355) & (q[:, 1] < 2.3) | (np.abs(q[:, 0]) > 0.285) & (q[:, 1] > 1.06) & (q[:, 1] < 1.99)
    UV[debout] = UV[debout][..., ::-1]
    T = np.repeat(T[:, None], 3, 1)
    w = np.clip((1.9 - P[..., 1] / sz) / 1.1, 0, 1)[..., None]
    w = w * w * (3 - 2 * w)
    k = M == m
    T[k] = np.clip(T[k] * (1 - w[k] + w[k] * np.array(O.rgb(low)) / np.array(O.rgb(base))), 0, 1)
    for x in dict.fromkeys(M.tolist()):
        k = M == x
        G.tris(P[k], UV[k], x, T[k], N[k])


def leaf_parts(G, m, c, D):
    """La porte à ses cotes : u depuis l'axe, z depuis le seuil, d depuis le nu du vantail."""
    low = c
    H, e = 0.5 * WIDTH, 0.024  # demi-largeur ; saillie du corps mouluré
    body = [(0.36, 0.0), (0.36, 1.755), (0.387, 1.77), (0.387, 2.215), (0.262, 2.215), (0.262, 2.3), *[(x, z - 0.03) for x, z in (np.array(CORNICE[3:-1])[:, :2] * (-1, 1)).tolist()], (0.0, 2.41)]
    B = mirror(body)
    S = mirror([(0.355, 0.0), (0.355, 1.762), (0.382, 1.777), (0.382, 2.2)])[::-1]
    G.poly([(-H, 0), *S, (H, 0), (H, 2.62), (-H, 2.62)], m, c, d=0)  # montants et haut, autour du corps
    # Imposte : panneau encadré entre deux rosaces, sur une moulure.
    zi, zh = 2.62, HEIGHT + 0.03
    I = np.array([(-0.35, zi + 0.035), (0.35, zi + 0.035), (0.35, zh - 0.025), (-0.35, zh - 0.025)])
    G.poly([(-H, zi), (H, zi), (H, zh), (-H, zh)], m, shade(c, 0.94), holes=[I[::-1]], d=0.012)
    G.skin([up(I, 0.012), up(offset(I, 0.004), 0.019), up(offset(I, 0.013), 0.017), up(offset(I, 0.02), 0.004), up(offset(I, 0.028), 0.001)], m, shade(c, 0.92), 24, closed=True)
    G.poly(offset(I, 0.028), m, shade(c, 0.9), d=0.001)
    G.skin([[(-H, zi + a, y), (H, zi + a, y)] for a, y in ((-0.012, 0), (-0.01, 0.014), (0.0, 0.021), (0.01, 0.021), (0.016, 0.012))], m, shade(c, 1.04), 24)
    for s in (-1, 1):
        o = np.array([s * 0.385, zi + 0.045])
        for i in range(5):  # éventail sculpté dans l'angle
            a = math.pi / 2 * (i + 0.35) / 4.7
            v = np.array([s * math.cos(a), math.sin(a)])
            leaf(G, np.array([o + 0.012 * v, o + 0.045 * v, o + 0.082 * v]), 0.0105, 0.012, 0.012, m, c)
        dome(G, *o, 0.012, 0.012, 0.012, 0.012, m, c, n=8)
        G.quads([[(s * 0.378 - 0.0015, 2.3, 0.0004), (s * 0.378 + 0.0015, 2.3, 0.0004), (s * 0.378 + 0.0015, 2.61, 0.0004), (s * 0.378 - 0.0015, 2.61, 0.0004)]], m, shade(c, 0.45))  # joint des montants
    # Corps : tout ce qui est en saillie sur les montants.
    a = np.linspace(0, math.pi, 25)
    glass = np.concatenate([[(-GLASS_W, SILL), (GLASS_W, SILL)], np.c_[GLASS_W * np.cos(a), SPRING + (CROWN - SPRING) * np.sin(a)]])
    top = B[np.r_[1: len(B) - 1]]
    lo_z, panel, frieze = 0.98, np.array([(-0.316, 0.3), (0.316, 0.3), (0.316, 0.716), (-0.316, 0.716)]), np.array([(-0.348, 0.8), (0.348, 0.8), (0.348, 0.91), (-0.348, 0.91)])
    G.poly([(-0.36, lo_z), (0.36, lo_z), *top], m, c, holes=[glass[::-1], mirror(BOUQUET)[::-1]], d=e)
    G.poly([(-0.36, 0.0), (0.36, 0.0), (0.36, lo_z), (-0.36, lo_z)], m, low, holes=[panel[::-1], frieze[::-1]], d=e)
    G.skin([up(B, 0), up(offset(B, 0.0025), e - 0.002), up(offset(B, 0.005), e)], m, shade(c, 0.95), 20)
    # Moulure à crossettes autour de la vitre, d'un seul trait : montants, ressauts, arc surbaissé.
    R = (0.385**2 + 0.163**2) / (2 * 0.163)
    q = np.linspace(math.asin(0.385 / R), 0, 9)
    L = mirror([(0.345, 1.045), (0.345, 1.745), (0.378, 1.757), (0.385, 1.77), (0.385, 1.995), *np.c_[R * np.sin(q), 2.158 - R + R * np.cos(q)][1:]])
    sect = [(0, 0), (0.0005, 0.017), (0.006, 0.0215), (0.0115, 0.018), (0.013, 0.012), (0.0165, 0.012), (0.018, 0.018), (0.024, 0.0195), (0.03, 0.016), (0.034, 0.006), (0.044, 0.0005), (0.05, 0.003), (0.055, 0.003), (0.057, -0.004)]
    G.skin([up(offset(L, s, False), e + y) for s, y in sect], m, c, 26)
    G.skin([up(glass, e), up(offset(glass, 0.006), e - 0.006), up(offset(glass, 0.007), e - 0.014), up(offset(glass, 0.012), e - 0.016), up(offset(glass, 0.012), e - 0.05)], m, shade(c, 0.92), 26, closed=True)
    hammered(G, glass, e - 0.034, "#dfe6da")
    rows, cols = D.get("rows", 4), D.get("cols", 3)
    bar = lambda t: [(-t, -0.03), (-t, -0.008), (-0.6 * t, -0.0025), (0, 0), (0.6 * t, -0.0025), (t, -0.008), (t, -0.03)]  # noqa: E731
    zs = np.linspace(SILL, 2.09, rows + 1)[1:-1]
    import shapely
    pane = shapely.Polygon(glass).buffer(0.004)
    xs, ys = np.linspace(-GLASS_W - 0.01, GLASS_W + 0.01, cols + 1), [SILL - 0.01, *zs, CROWN + 0.01]
    for i in range(cols):  # verre cathédrale : on ne voit qu'une clarté, inégale d'un carreau à l'autre
        for j in range(rows):
            q = pane.intersection(shapely.box(xs[i], ys[j], xs[i + 1], ys[j + 1]))
            G.poly(np.array(q.exterior.coords)[:-1][::1 if q.exterior.is_ccw else -1], "enduit_lisse", shade(D.get("vitre") or "#82907a", 0.62 + 0.5 * h01("vitre", i, j)), d=e - 0.045)
    for v in zs:  # petits bois arrondis
        x = GLASS_W if v < SPRING else GLASS_W * math.sqrt(1 - ((v - SPRING) / (CROWN - SPRING)) ** 2)
        G.skin([[(-x, v + s, e - 0.0085 + y), (x, v + s, e - 0.0085 + y)] for s, y in bar(0.0088)], m, shade(c, 1.06), 40)
    for i in range(1, cols):
        x = -GLASS_W + 2 * GLASS_W * i / cols
        y1 = SPRING + (CROWN - SPRING) * math.sqrt(1 - (x / GLASS_W) ** 2)
        G.skin([[(x - s, SILL, e - 0.007 + y), (x - s, y1, e - 0.007 + y)] for s, y in bar(0.0088)][::-1], m, shade(c, 1.04), 40, flip=True)
    for s in (-1, 1):  # pointes de diamant dans les écoinçons
        T = np.array([(0.372, 2.163), (0.226, 2.163), (0.372, 2.075)]) * (s, 1)
        k = np.array([(*(T * [[0.62], [0.16], [0.22]]).sum(0), e + 0.032)])
        W = up(T, e)
        for i in range(3):
            t = [W[i], W[(i + 1) % 3], k[0]]
            G.poly(t if s > 0 else t[::-1], m, shade(c, 1.12))
    # Corniche en accolade : larmier mince, grande gorge, retours d'onglet.
    C = np.array(CORNICE)
    ln = np.concatenate([C, C[-2::-1] * (-1, 1)])
    sect = [(-0.074, 0.0), (-0.0735, 0.012), (-0.068, 0.0145), (-0.064, 0.0135), (-0.0635, 0.019), (-0.055, 0.0225), (-0.044, 0.032), (-0.034, 0.046), (-0.0255, 0.064), (-0.0205, 0.081), (-0.019, 0.09),
            (-0.0135, 0.0905), (-0.013, 0.1005), (-0.0015, 0.104), (0.0, 0.103), (0.0, -0.002)]
    moulding(G, ln, sect, e * 0.6, m, shade(c, 1.02))
    bouquet(G, e, m, c)
    # Bas de la vitre : appui, puis jet d'eau.
    G.skin([[(-0.31, z, e + y), (0.31, z, e + y)] for z, y in ((1.05, 0.0), (1.052, 0.02), (1.062, 0.024), (1.09, 0.012), (1.094, -0.03))], m, shade(low, 1.1), 24)
    rail(G, 0.352, 0.98, [(0, 0), (0.002, 0.012), (0.012, 0.0155), (0.02, 0.03), (0.032, 0.036), (0.04, 0.034), (0.072, 0.01), (0.074, 0)], e, m, shade(low, 1.05))
    # Frise au losange.
    G.skin([up(frieze, e), up(offset(frieze, 0.004), e - 0.004), up(offset(frieze, 0.006), e - 0.012)], m, low, 24, closed=True)
    G.poly(offset(frieze, 0.006), m, low, d=e - 0.012)
    G.skin([[(-0.342, z, e + y), (0.342, z, e + y)] for z, y in ((0.79, 0.001), (0.8, 0.002), (0.826, -0.012))], m, shade(low, 1.08), 0)
    flower(G, 0.858, e - 0.012, m, low)
    rail(G, 0.355, 0.717, [(0, 0), (0.001, 0.014), (0.008, 0.017), (0.014, 0.029), (0.026, 0.0325), (0.033, 0.03), (0.058, 0.004), (0.06, 0)], e, m, shade(low, 1.06))
    # Panneau du bas, à crossettes.
    G.skin([up(panel, e), up(offset(panel, 0.003), e + 0.01), up(offset(panel, 0.012), e + 0.0125), up(offset(panel, 0.018), e + 0.005), up(offset(panel, 0.028), e - 0.009), up(offset(panel, 0.034), e - 0.0095), up(offset(panel, 0.036), e - 0.02)], m, low, 26, closed=True)
    G.poly(offset(panel, 0.036), m, shade(low, 0.97), d=e - 0.02)
    a0, a1, b0, b1, n = -0.245, 0.245, 0.385, 0.64, 0.024
    T = np.array([(a0 + n, b0), (a1 - n, b0), (a1 - n, b0 + n), (a1, b0 + n), (a1, b1 - n), (a1 - n, b1 - n), (a1 - n, b1), (a0 + n, b1), (a0 + n, b1 - n), (a0, b1 - n), (a0, b0 + n), (a0 + n, b0 + n)])
    G.skin([up(T, e - 0.02), up(offset(T, 0.002), e - 0.006), up(offset(T, 0.009), e - 0.001)], m, low, 24, closed=True)
    G.poly(offset(T, 0.009), m, shade(low, 1.05), d=e - 0.001)
    grey = tuple(np.clip(np.array(shade(low, 0.6, "#857c70")) * O.rgb(c) / O.rgb(D.get("color_bas") or c), 0, 1))  # appuis du bas délavés, hors dégradé
    rail(G, 0.352, 0.292, [(-0.012, 0), (-0.01, 0.012), (0.0, 0.0165), (0.012, 0.0165), (0.034, 0.003), (0.035, 0)], e, m, grey)
    rail(G, 0.352, 0.176, [(0, 0), (0.001, 0.01), (0.008, 0.017), (0.018, 0.0175), (0.036, 0.004), (0.037, 0)], e, m, grey)
    G.box(-0.37, 0.37, 0.004, 0.108, 0.0, e + 0.024, m, shade(low, 0.62), skip="d", bevel=0.004)
    rail(G, 0.36, 0.108, [(0, 0.024), (0.004, 0.026), (0.016, 0.004), (0.017, 0)], e, m, grey)
    # Fers plats et plaques de propreté en tôle noire au bord festonné.
    if D.get("barres"):
        k = shade(O.IRON, 1.0)
        for z in np.linspace(0.19, 0.527, D["barres"]):
            G.skin([[(x, z - 0.011, y), (x, z + 0.011, y)] for x, y in ((0.362, e + 0.004), (0.362, e + 0.03), (0.352, e + 0.041), (0.33, e + 0.045), (-0.33, e + 0.045), (-0.352, e + 0.041), (-0.362, e + 0.03), (-0.362, e + 0.004))], "fer_forge", k, 40)
            G.skin([[(x, z - 0.011, y), (x, z + 0.011, y)] for x, y in ((-0.33, e + 0.041), (0.33, e + 0.041))], "fer_forge", k, 0)
            for s in (-1, 1):
                G.quads([[(-0.34, z + 0.011 * s, e + 0.041), (0.34, z + 0.011 * s, e + 0.041), (0.34, z + 0.011 * s, e + 0.045), (-0.34, z + 0.011 * s, e + 0.045)][::s]], "fer_forge", k)
        for s in (-1, 1):
            G.box(s * 0.366 - 0.0085, s * 0.366 + 0.0085, 0.155, 0.575, 0.0, e + 0.03, "fer_forge", k, bevel=0.002)
            for z in (0.17, 0.3, 0.44, 0.56):
                dome(G, s * 0.366, z, 0.0042, 0.0042, 0.003, e + 0.03, "fer_forge", k, n=6)
    z = np.linspace(0.03, 0.8, 34)
    for s in (-1, 1):
        x = 0.401 + 0.0075 * np.cos(2 * math.pi * z / 0.128)
        P = np.array([(H, 0.03), (H, 0.94), (0.462, 0.915), (0.427, 0.865), *np.c_[x, z][::-1]])
        P = P * (s, 1)
        P = P if _area(P) > 0 else P[::-1]
        G.poly(P, "metal_peint", "#1c1c1b", d=0.0025)
        G.skin([up(P, 0), up(P, 0.0025)], "metal_peint", "#1c1c1b", 40, closed=True)
    # Serrure : longue plaque de laiton et poignée.
    k = -0.452
    G.box(k - 0.036, k + 0.036, 0.93, 1.32, 0.0025, 0.0055, "metal", "#998b66", bevel=0.001)
    G.tube(smooth([(k, 1.13, 0.004), (k, 1.137, 0.03), (k, 1.16, 0.044), (k, 1.2, 0.046), (k, 1.245, 0.044), (k, 1.262, 0.03), (k, 1.268, 0.004)], 2), 0.008, "metal", "#b39c66", sides=8)
    dome(G, k, 1.06, 0.013, 0.013, 0.008, 0.0055, "metal", "#8d8064", n=10)


def _area(P):
    x, y = np.asarray(P).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
