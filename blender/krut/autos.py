"""Voitures d'aujourd'hui : carrosserie galbée d'une seule venue, sans marque ni numéro.

La caisse est faite de surfaces paramétrées qui se rejoignent : deux flancs à passages de roue découpés, un avant et un arrière qui
tournent aux angles, capot, pavillon. Optiques, calandre, glaces et plaques sont des morceaux de ces mêmes surfaces, avancés de quelques
millimètres : ils en suivent le galbe. Repère : y vers l'avant, z depuis le sol. Mesures par forme dans transports.FORMES_26.
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import transports as T

NOIR, GLACE, PNEU = "#141517", "#2b3237", "#232425"
PEINT = "metal_peint"


def lin(a, b, n):
    return np.linspace(a, b, n)


class Caisse:
    """Surfaces d'une carrosserie, d'après les mesures de sa forme."""

    def __init__(s, w, dessus, vitrage, essieux, r, sill, wt, epaule, van=False):
        D = np.array(dessus, "f8")
        s.w, s.sill, s.wt, s.ep, s.van = w, sill, wt, epaule, van
        s.y0, s.y1 = D[0, 0], D[-1, 0]
        s.haut = PchipInterpolator(D[1:-1, 0], D[1:-1, 1], extrapolate=True)
        s.R = r + 0.055
        s.ya, s.yb = min(essieux) - s.R - 0.012, max(essieux) + s.R + 0.012  # fin des flancs, début des angles
        s.g0, s.h0, s.h1, s.g1, s.H = vitrage
        # Ligne haute aux deux bouts : le capot et la malle finissent avant le nez.
        s.nez, s.queue = float(s.haut(D[-2, 0])), float(s.haut(D[1, 0]))

    def ceinture(s, y):
        return float(s.haut(np.clip(y, s.y0 + 0.02, s.y1 - 0.06)))

    def flanc(s, y, z):
        """Demi-largeur de la caisse : bas rentrant, arête d'épaule sous la ceinture."""
        t = (z - s.sill) / max(s.ceinture(y) - s.sill, 0.05)
        return s.w * float(np.interp(t, [0, 0.12, 0.40, 0.70, 0.80, 0.93, 1], [0.955, 0.985, 0.998, 0.985, 0.990, 0.965, 0.925]))

    def bout(s, av, a, t):
        """Point du bouclier : a de -1 à 1 d'un flanc à l'autre, t de 0 (bas) à 1 (bord du capot ou de la ceinture)."""
        yc, y = (s.yb, s.y1) if av else (s.ya, s.y0)
        d, L = (1, y - yc) if av else (-1, yc - y)
        n = 2.75 if av else (5.5 if s.van else 3.6)
        c, k = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
        z = s.sill + (s.ceinture(yc + d * (L * max(c, 0) ** (2 / n))) - s.sill) * t  # la ligne haute des flancs se prolonge jusqu'au nez
        x = math.copysign(abs(k) ** (2 / n), k)
        recul = np.interp(t, [0, 0.10, 0.30, 0.55, 0.80, 0.93, 1], [0.050, 0.012, 0.0, 0.012, 0.045, 0.085, 0.150] if av else ([0.03, 0.0, 0.0, 0.03, 0.035, 0.04, 0.05] if s.van else [0.05, 0.005, 0.0, 0.035, 0.055, 0.075, 0.10]))
        return np.array([x * s.flanc(yc, z), yc + d * (L * max(c, 0) ** (2 / n) - recul * max(c, 0) ** 0.4), z])

    def pavillon(s, y):
        """Hauteur de l'axe du toit, vitres avant et arrière comprises."""
        m = (s.h0 + s.h1) / 2
        q = [(s.g0, s.ceinture(s.g0)), (s.h0, s.H - 0.035), (m, s.H), (s.h1, s.H - 0.035), (s.g1, s.ceinture(s.g1))]
        if y < s.h0 or y > s.h1:
            a, b = (q[0], q[1]) if y < s.h0 else (q[4], q[3])
            k = float(np.clip((y - a[0]) / (b[0] - a[0]), 0, 1))
            return a[1] + (b[1] - a[1]) * (k + 0.16 * k * (1 - k))  # glace à peine bombée
        return s.H - 0.035 * abs((y - m) / (s.h1 - m)) ** 2.2

    def cote(s, y, z):
        """Demi-largeur du vitrage, flancs à peine courbes."""
        zc = s.ceinture(y)
        k = float(np.clip((z - zc) / max(s.H - zc, 0.05), 0, 1))
        return s.w * (0.925 + (s.wt - 0.925) * k ** 1.18)

    def bombe(s, x, y):
        """Avancée des glaces dans l'axe : le pare-brise est cintré en plan."""
        k = np.clip((y - s.h1 + 0.25) / max(s.g1 - s.h1 + 0.25, 0.05), 0, 1) * 0.11 - np.clip((s.h0 + 0.1 - y) / max(s.h0 - s.g0 + 0.1, 0.05), 0, 1) * (0.015 if s.van else 0.05)
        return y + k * (1 - min(abs(x) / s.w, 1) ** 2)

    def glace(s, av, u, k):
        """Point de la vitre avant ou arrière : u de -1 à 1 en travers, k de 0 (bas) à 1 (toit)."""
        g, h = (s.g1, s.h1) if av else (s.g0, s.h0)
        y = g + (h - g) * k
        z = s.pavillon(y)
        x = u * s.cote(y, z) * 0.965
        return np.array([x, s.bombe(x, y), z + 0.004])


def morceau(m, f, U, V, mat, tint, sens, e=0.004):
    """Morceau d'une surface f(u, v), avancé de e vers `sens`."""
    P = np.array([[f(u, v) for v in V] for u in U])
    N = T.lisse(P)
    N = -N if (N @ np.array(sens, "f8")).sum() < 0 else N
    T.nappe(m, P + N * e, mat, tint, N=N)


def bandes(m, f, U, V, mat, tint, sens, e):
    """Comme `morceau`, avec des bords (v0(u), v1(u)) qui dépendent de u."""
    P = np.array([[f(u, a + (b - a) * k) for k in V] for u, a, b in U])
    N = T.lisse(P)
    N = -N if (N @ np.array(sens, "f8")).sum() < 0 else N
    T.nappe(m, P + N * e, mat, tint, N=N)


def roue(m, c, r, lod, jante, s):
    """Pneu à flanc bas et jante à cinq doubles branches devant un fond sombre."""
    c = np.array(c, "f8")
    n, w = (18, 8)[lod], 0.098
    q = r * 0.70
    T.tour(m, c, [(q, w * 0.72), (q + 0.02, w * 0.98), (r - 0.03, w), (r, w * 0.72), (r, -w * 0.9)] if lod == 0 else [(q, w * 0.8), (r, w * 0.8), (r, -w)], PEINT, PNEU, n, T.X * s)
    if lod:
        T.disque(m, c + T.X * s * w * 0.72, q, PEINT, jante, n, T.X * s)
        return
    T.tour(m, c, [(q + 0.003, w * 0.80), (q - 0.014, w * 0.78), (q - 0.022, w * 0.25)], PEINT, jante, n, T.X * s, envers=True)
    T.disque(m, c + T.X * s * w * 0.18, q - 0.01, PEINT, "#1a1b1d", 12, T.X * s)
    T.tour(m, c, [(0.055, w * 0.30), (0.05, w * 0.62), (0, w * 0.68)], PEINT, jante, 8, T.X * s)
    for i in range(5):
        for b in (-1, 1):
            t = 2 * math.pi * i / 5 + 0.3
            p = [(0.035, b * 0.10, 0.60), (q - 0.012, b * 0.30, 0.74), (q - 0.012, b * 0.13, 0.74), (0.035, -b * 0.05, 0.60)]
            T.cadre(m, [c + (s * w * h, rr * math.cos(t + a * (1 if rr > 0.1 else 4)), rr * math.sin(t + a * (1 if rr > 0.1 else 4))) for rr, a, h in p], PEINT, jante, T.X * s)


def galet(m, c, d, mat, tint, n):
    """Coque ovoïde de demi-axes d : rétroviseur."""
    a, b = lin(-math.pi, math.pi, n[0] + 1), lin(-math.pi / 2, math.pi / 2, n[1] + 1)
    q = lambda v, e: np.sign(v) * np.abs(v) ** e
    P = np.array([[np.array(c) + np.array(d) * (q(np.cos(v), 0.6) * q(np.cos(u), 0.6), q(np.cos(v), 0.6) * q(np.sin(u), 0.6), q(np.sin(v), 0.7)) for v in b] for u in a])
    T.nappe(m, P, mat, tint, coeur=c)


def auto(m, lod, tint, L, w, dessus, vitrage, essieux, baies, portes, feux, r, sill=0.22, jante="#a9acae", wt=0.76, epaule=0.94, battants=False):
    C = Caisse(w, dessus, vitrage, essieux, r, sill, wt, epaule, van=battants or vitrage[1] - vitrage[0] < 0.12)
    fin = lod == 0
    bas = lambda y: next((max(sill, r + math.sqrt(max(C.R ** 2 - (y - e) ** 2, 0))) for e in essieux if abs(y - e) <= C.R + 1e-9), sill)
    # flancs
    ys = {C.ya, C.yb, *lin(C.ya, C.yb, 12 if fin else 4)}
    ys = {y for y in ys if all(abs(y - e) > C.R + 0.03 for e in essieux) or y in (C.ya, C.yb)}
    for e in essieux:
        ys |= {e - C.R - 0.003, e + C.R + 0.003, *(e + C.R * math.cos(a) for a in lin(0, math.pi, 11 if fin else 5))}
    ys = sorted(ys)
    K = (0, 0.12, 0.26, 0.40, 0.55, 0.70, 0.80, 0.93, 1) if fin else (0, 0.40, 0.80, 1)
    for s in (-1, 1):
        G = [[(s * C.flanc(y, z), y, z) for z in (max(sill + (C.ceinture(y) - sill) * k, bas(y)) for k in K)] for y in ys]
        T.nappe(m, G, PEINT, tint, coeur=(0, 0, 0.5))
        i, j = [np.array(q) for q in ([y for y in ys if max(essieux) - C.R > y > min(essieux) + C.R], (sill - 0.045, sill + 0.075))]
        T.nappe(m, [[(s * (C.flanc(y, z) + 0.004), y, z) for z in j] for y in i], PEINT, NOIR, N=T.X * s)  # bas de caisse
    # avant et arrière, bas noir
    A = lin(-1, 1, 21 if fin else 9)
    B = np.array([0, 0.10, 0.20, 0.30, 0.42, 0.55, 0.68, 0.80, 0.88, 0.94, 1] if fin else [0, 0.3, 0.7, 1])
    for av in (True, False):
        S = T.Y if av else -T.Y
        f = lambda a, t, av=av: C.bout(av, a, t)
        P = np.array([[f(a, t) for t in B] for a in A])
        T.nappe(m, P, PEINT, tint, coeur=(0, 0, 0.5))
        morceau(m, f, A, (-0.10, 0.0, 0.10, 0.19) if fin else (-0.10, 0.19), PEINT, NOIR, S, 0.005)
    # capot et bavolet arrière : du bord du bouclier au pied de la vitre
    for av in (True, False):
        g = C.g1 if av else C.g0
        rows = lin(0, 1, 6 if fin else 3)
        P = []
        for a in A:
            p = C.bout(av, a, 1)
            x1 = float(np.clip(p[0], -0.925 * w, 0.925 * w))
            q = np.array([x1, C.bombe(x1, g), 0])
            row = []
            for k in rows:
                v = p + (q - p) * k
                y = float(np.clip(v[1], C.y0 + 0.02, C.y1 - 0.06))
                z = p[2] + (C.ceinture(g) - p[2]) * k if not av else (C.ceinture(y) if k else p[2])
                row.append((v[0], v[1], z + 0.035 * (1 - (abs(v[0]) / w) ** 2.5) * min(1, 2.5 * k)))
            P.append(row)
        if av or C.g0 - C.y0 > 0.12:
            T.nappe(m, P, PEINT, tint, N=(0, 0, 1))
        else:
            T.nappe(m, np.array(P)[:, [0, -1]], PEINT, tint, N=(0, 0, 1))
    # joues : du haut des flancs au bord du capot (l'épaule), puis vitrage et toit
    n = 5 if fin else 1
    Y = sorted({C.g0, C.h0, C.h1, C.g1, *lin(C.g0, C.h0, n), *lin(C.h0, C.h1, n + 3), *lin(C.h1, C.g1, n + 1)})
    V = []
    for y in Y:
        zc, z = C.ceinture(y) - 0.004, C.pavillon(y)
        rr = min(0.085, (z - zc) * 0.42)
        c = [(C.cote(y, zc), zc), (C.cote(y, zc + (z - rr - zc) / 2), zc + (z - rr - zc) / 2), (C.cote(y, z - rr), z - rr)] if fin else [(C.cote(y, zc), zc), (C.cote(y, z - rr), z - rr)]
        b = C.cote(y, z)
        c += ([(b - rr * 0.10, z - rr * 0.50), (b - rr * 0.42, z - rr * 0.16), (b - rr * 1.05, z - 0.004)] if fin else [(b - rr * 0.6, z - 0.01)]) + [(b * 0.5, z + 0.006 * (z > C.H - 0.2)), (0, z + 0.008 * (z > C.H - 0.2))]
        c = c if fin else [*c[:-2], c[-1]]
        V.append([(x, C.bombe(x, y), q) for x, q in c] + [(-x, C.bombe(x, y), q) for x, q in c[-2::-1]])
    T.nappe(m, V, PEINT, tint, coeur=(0, (C.g0 + C.g1) / 2, 0.9))
    T.boite(m, (-w + 0.22, w - 0.22), (C.y0 + 0.12, C.y1 - 0.14), (0.19, max(0.5, sill + 0.2)), PEINT, NOIR)
    for e in essieux:
        for s in (-1, 1):
            a = lin(0.0, math.pi, 11 if fin else 5)
            Q = [[(s * v, e + C.R * math.cos(t), max(r + C.R * math.sin(t), sill)) for v in (C.flanc(e, r + C.R * math.sin(t)) - 0.004, w - 0.27)] for t in a]
            T.nappe(m, Q, PEINT, NOIR, N=np.array([[(0, -math.cos(t), -math.sin(t))] * 2 for t in a]))
            roue(m, (s * (w - 0.115), e, r), r, lod, jante, s)
    # glaces : un fond noir d'un seul tenant (montants, joints), puis les vitres
    nu, nk = (13, 6) if fin else (4, 2)
    for av in (True, False):
        S = (0, 1 if av else -1, 0.8)
        f = lambda u, k, av=av: C.glace(av, u, k)
        a0 = 0.02 if av else (0.10 if not C.van else 0.20)
        if fin:
            morceau(m, f, lin(-0.985, 0.985, nu), lin(a0, 0.985, nk), PEINT, NOIR, S, 0.005)
        for u0, u1 in (((-0.86, -0.07), (0.07, 0.86)) if battants and not av else ((-0.94, 0.94),)):
            morceau(m, f, lin(u0, u1, nu if u1 - u0 > 1 else 5), lin(a0 + 0.05, 0.95, nk), "verre", GLACE, S, 0.010)
    ha = lambda y, k: (lambda z0, z1: z0 + (z1 - z0) * k)(C.ceinture(y) + 0.035, C.H - 0.105)
    inc = lambda z, y: float(np.clip(y, C.g0 + (C.h0 - C.g0) * (z - C.ceinture(C.g0)) / (C.H - C.ceinture(C.g0)) + 0.055, C.g1 + (C.h1 - C.g1) * (z - C.ceinture(C.g1)) / (C.H - C.ceinture(C.g1)) - 0.055))
    for s in (-1, 1):
        def vitre(y, k, s=s):
            z = ha(y, k)
            y = inc(z, y)
            return np.array([s * C.cote(y, z), C.bombe(C.cote(y, z), y), z])
        u, v = min(b[0] for b in baies), max(b[1] for b in baies)
        if fin:
            morceau(m, vitre, lin(u - 0.035, v + 0.035, 12), (-0.05, 0.3, 0.65, 1.05), PEINT, NOIR, T.X * s, 0.005)
        for y0, y1 in baies:
            morceau(m, vitre, lin(y0, y1, 4 if fin else 2), (0.02, 0.35, 0.68, 0.98) if fin else (0.02, 0.98), "verre", GLACE, T.X * s, 0.010)
    # optiques, calandre, prises d'air
    f, S = lambda a, t: C.bout(True, a, t), T.Y
    q = 8 if fin else 3
    for s in (-1, 1):
        arc = lambda p, e0, e1: [(s * a, x, y) for a, x, y in zip(lin(e0, e1, q), np.interp(lin(0, 1, q), [0, 0.5, 1], p[0]), np.interp(lin(0, 1, q), [0, 0.5, 1], p[1]))]
        bandes(m, f, arc(((0.72, 0.70, 0.76), (0.80, 0.90, 0.93)), 0.36, 0.80), (0, 0.5, 1), PEINT, "#1b1d20", S, 0.006)
        bandes(m, f, arc(((0.745, 0.735, 0.80), (0.785, 0.865, 0.90)), 0.40, 0.76), (0, 1), "verre", "#e8edf0", S, 0.011)
        if fin:
            for a in (0.47, 0.60):  # blocs optiques
                p = f(s * a, 0.80)
                T.tour(m, p + (0, 0.012, 0), [(0.031, 0.0), (0.027, 0.003), (0, 0.005)], PEINT, "#9aa3a8", 8, S)
            bandes(m, f, arc(((0.715, 0.695, 0.75), (0.735, 0.72, 0.775)), 0.37, 0.80), (0, 1), PEINT, "#f4f6f6", S, 0.012)  # feux de jour
            bandes(m, f, arc(((0.22, 0.22, 0.24), (0.40, 0.42, 0.38)), 0.50, 0.70), (0, 1), PEINT, NOIR, S, 0.006)
    morceau(m, f, lin(-0.34, 0.34, q + 1), (0.66, 0.74, 0.82) if fin else (0.66, 0.82), PEINT, "#121315", S, 0.007)
    morceau(m, f, lin(-0.42, 0.42, q + 1), (0.14, 0.24, 0.34) if fin else (0.14, 0.34), PEINT, "#121315", S, 0.007)
    if fin:
        for t in (0.69, 0.74, 0.79):
            morceau(m, f, lin(-0.32, 0.32, 9), (t - 0.006, t + 0.006), PEINT, "#6e7274", S, 0.012)
        for t in (0.20, 0.28):
            morceau(m, f, lin(-0.40, 0.40, 9), (t - 0.006, t + 0.006), PEINT, "#2c2e30", S, 0.011)
    # feux arrière
    f, S = lambda a, t: C.bout(False, a, t), -T.Y
    k = lambda z: (z - sill) / (C.queue - sill)
    f0, f1 = k(feux[0]), min(k(feux[1]), 0.93)
    for s in (-1, 1):
        U = lin(0.60, 0.88, 5 if fin else 2) if C.van else lin(0.40, 0.84, 8 if fin else 3)
        t = lin(0, 1, len(U))
        bandes(m, f, [(s * a, f0 + (0.14 * (1 - x) if not C.van else 0) * (f1 - f0), f1) for a, x in zip(U, t)], (0, 0.5, 1) if fin else (0, 1), PEINT, "#7d1214", S, 0.008)
        if fin:
            bandes(m, f, [(s * a, f0 + (f1 - f0) * 0.52, f0 + (f1 - f0) * 0.72) for a in U[1:-1]], (0, 1), PEINT, "#d8574c", S, 0.013)
            bandes(m, f, [(s * a, 0.20, 0.235) for a in lin(0.50, 0.66, 4)], (0, 1), PEINT, "#7d1214", S, 0.010)
    # plaques blanches à bouts bleus, sans numéro
    for av, z in ((True, 0.50), (False, k(feux[0]) - 0.02 if not C.van else 0.36)):
        p, S = C.bout(av, 0, z), T.Y if av else -T.Y
        y = p[1] + S[1] * 0.022
        T.boite(m, (-0.272, 0.272), (y - S[1] * 0.030, y - S[1] * 0.002), (p[2] - 0.067, p[2] + 0.067), PEINT, NOIR)
        for x0, x1, c in ((-0.26, 0.26, "#e6e6e1"), (-0.26, -0.215, "#24489a"), (0.215, 0.26, "#24489a")):
            T.cadre(m, [(x, y + S[1] * (0.0 if x1 - x0 > 0.3 else 0.002), p[2] + q) for x, q in ((x0, -0.055), (x1, -0.055), (x1, 0.055), (x0, 0.055))], PEINT, c, S)
    for s in (-1, 1):  # rétroviseurs
        yr = C.g1 - 0.36
        z = C.ceinture(yr) + 0.085
        x = C.cote(yr, z)
        galet(m, (s * (x + 0.125), yr + 0.02, z + 0.02), (0.095, 0.052, 0.062), PEINT, tint, (10, 6) if fin else (4, 2))
        if fin:
            T.boite(m, (s * (x - 0.01), s * (x + 0.06)), (yr, yr + 0.05), (z - 0.045, z - 0.015), PEINT, NOIR)
            T.cadre(m, [(s * (x + 0.125 + a), yr - 0.034, z + 0.02 + b) for a, b in ((-0.075, -0.045), (0.075, -0.045), (0.075, 0.045), (-0.075, 0.045))], "verre", "#59626a", -T.Y)
    if not fin:
        return
    # joints de portes, poignées, essuie-glaces, antenne
    for y in portes:
        for s in (-1, 1):
            T.pipe(m, [(s * (C.flanc(y, z) + 0.001), y, z) for z in lin(max(bas(y), sill + 0.08), C.ceinture(y) - 0.01, 7)], 0.0035, PEINT, NOIR, 3)
    for y in portes[:-1]:
        for s in (-1, 1):
            z = C.ceinture(y) - 0.12
            T.boite(m, (s * (C.flanc(y, z) - 0.01), s * (C.flanc(y, z) + 0.026)), (y + 0.06, y + 0.23), (z - 0.013, z + 0.013), PEINT, tint)
    if battants:
        T.rod(m, (0, C.bout(False, 0, 0.3)[1] - 0.004, sill + 0.20), C.glace(False, 0, 0.9) - (0, 0.012, 0), 0.005, PEINT, NOIR, 3)
    for u in (-0.55, 0.12):
        a, b = C.glace(True, u, 0.03), C.glace(True, u + 0.52, 0.09)
        T.pipe(m, [a + (0, 0.02, 0.012), b + (0, 0.02, 0.014)], 0.007, PEINT, NOIR, 3)
    T.rod(m, (0, C.h0 + 0.16, C.H), (0, C.h0 + 0.02, C.H + 0.10), 0.006, PEINT, NOIR, 4)
