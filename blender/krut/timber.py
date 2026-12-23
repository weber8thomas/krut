"""Colombages : pièces de bois un peu irrégulières, chanfreinées, en saillie sur le remplissage enduit.

UV0 des bois : u dans le fil, v en travers.
"""
from __future__ import annotations

import math

import numpy as np

from .ornament import Local, h01, shade, skyline, top_at

WIDTH, RELIEF, STEP = 0.18, 0.016, 0.0055


def clip(poly, tag, a, b, c):
    """Garde la partie a*u + b*z <= c. tag : drapeau de chaque côté (vrai si coupe, sans chanfrein)."""
    P, T = [], []
    n = len(poly)
    s = [a * p[0] + b * p[1] - c for p in poly]
    for i in range(n):
        j = (i + 1) % n
        if s[i] <= 1e-9:
            P.append(poly[i])
            T.append(tag[i])
        if (s[i] < -1e-9 < 1e-9 < s[j]) or (s[j] < -1e-9 < 1e-9 < s[i]):
            t = s[i] / (s[i] - s[j])
            P.append((poly[i][0] + (poly[j][0] - poly[i][0]) * t, poly[i][1] + (poly[j][1] - poly[i][1]) * t))
            T.append(True if s[i] < 0 else tag[i])
    return P, T


def area(p):
    return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))


def subtract(pieces, r):
    """Retire le rectangle r = (u0, u1, z0, z1) de morceaux convexes [(points, drapeaux), ...]."""
    out = []
    for p, t in pieces:
        x, y = [q[0] for q in p], [q[1] for q in p]
        if max(x) <= r[0] or min(x) >= r[1] or max(y) <= r[2] or min(y) >= r[3]:
            out.append((p, t))
            continue
        for keep, drop in (((1, 0, r[0]), (-1, 0, -r[0])), ((-1, 0, -r[1]), (1, 0, r[1])), ((0, 1, r[2]), (0, -1, -r[2])), ((0, -1, -r[3]), (0, 1, r[3]))):
            k = clip(p, t, *keep)
            if len(k[0]) > 2 and area(k[0]) > 4e-4:
                out.append(k)
            p, t = clip(p, t, *drop)
            if len(p) < 3:
                break
    return out


def below(pieces, top):
    """Garde ce qui est sous la ligne de haut du mur [(u, z), ...]."""
    out = []
    for (a, p), (b, q) in zip(top, top[1:]):
        if b - a < 1e-6:
            continue
        s = (q - p) / (b - a)
        for x, t in pieces:
            for c in ((-1, 0, -a), (1, 0, b), (-s, 1, p - s * a)):
                x, t = clip(x, t, *c) if len(x) > 2 else (x, t)
            if len(x) > 2 and area(x) > 4e-4:
                out.append((x, t))
    return out


def outline(mb, w, seed, i, lod):
    """Contour d'une pièce, sens direct, bords à peine ondulés. -> points, direction"""
    a, b = np.array(mb[:2], "f8"), np.array(mb[2:4], "f8")
    L = float(np.linalg.norm(b - a))
    if L < 0.02:
        return None
    t = (b - a) / L
    if t[0] < -0.01 or (abs(t[0]) <= 0.01 and t[1] < 0):
        a, b, t = b, a, -t
    n = np.array([-t[1], t[0]])
    k = 1 if lod else max(1, min(3, round(L / 1.6)))
    s = np.linspace(0, L, k + 1)

    def side(sg):
        return [a + t * x + n * sg * (w / 2 + 0.022 * w * (2 * h01(seed, "bois", i, sg, j) - 1)) for j, x in enumerate(s)]
    return [tuple(p) for p in side(-1)] + [tuple(p) for p in side(1)[::-1]], (a, t, n, L)


def box_of(p):
    q = np.array(p)
    return (*q.min(0), *q.max(0))


def rank(ax, w):
    """0 décharges et croix, 1 potelets et traverses, 2 poteaux et sablières : les bouts se glissent sous les grandes pièces."""
    _, t, _, L = ax
    if min(abs(t[0]), abs(t[1])) > 0.12:
        return 0
    return 2 if L > 1.7 or w > 0.24 else 1


def levels(W):
    """Rang de saillie : deux pièces qui se croisent ne sont jamais au même nu."""
    polys = [x[2] for x in W]
    lev, B = {}, [box_of(p) for p in polys]
    for i in sorted(range(len(W)), key=lambda i: rank(W[i][3], W[i][1])):
        used = {lev[j] for j in lev if B[i][0] < B[j][2] and B[j][0] < B[i][2] and B[i][1] < B[j][3] and B[j][1] < B[i][3] and touch(polys[i], polys[j])}
        k = rank(W[i][3], W[i][1])
        while k in used:
            k += 1
        lev[i] = k
    return [lev[i] for i in range(len(W))]


def tuck(mb, w, others):
    """Prolonge une pièce, d'une largeur au plus, pour que ses bouts entrent dans la pièce voisine."""
    a, b = np.array(mb[:2], "f8"), np.array(mb[2:4], "f8")
    L = np.linalg.norm(b - a)
    if L < 0.05:
        return mb
    t = (b - a) / L
    n = np.array([-t[1], t[0]]) * w * 0.47
    out = []
    for p, s in ((a, -1), (b, 1)):
        best = p
        for e in np.arange(0, 1.25 * w + 0.041, 0.02):
            q = p + t * s * e
            if all(any(within(c, o) for o in others) for c in (q - n, q + n)):
                best = q
                break
        out.append(best)
    return [*out[0], *out[1], *mb[4:]]


def within(q, r):
    """q dans la pièce r = (a, t, n, L, demi-largeur) ?"""
    a, t, n, L, h = r
    x, y = (q[0] - a[0]) * t[0] + (q[1] - a[1]) * t[1], (q[0] - a[0]) * n[0] + (q[1] - a[1]) * n[1]
    return -0.005 < x < L + 0.005 and abs(y) < h - 0.004


def touch(p, q):
    """Deux polygones convexes se recouvrent-ils ? (axes séparateurs)"""
    p, q = np.array(p), np.array(q)
    for r in (p, q):
        e = np.roll(r, -1, 0) - r
        n = np.stack([-e[:, 1], e[:, 0]], 1)
        a, b = p @ n.T, q @ n.T
        if ((a.max(0) <= b.min(0) + 1e-6) | (b.max(0) <= a.min(0) + 1e-6)).any():
            return False
    return True


def beam(G, poly, tag, ax, d, bev, c, off):
    """Une pièce : dessus, chanfreins et chants ; pas de chant sur les coupes contre une baie."""
    a, t, n, _ = ax
    p = np.array(poly)
    e = np.roll(p, -1, 0) - p
    ln = np.linalg.norm(e, axis=1)
    ok = ln > 1e-5
    p, e, ln, tag = p[ok], e[ok], ln[ok], np.array(tag)[ok]
    m = len(p)
    if m < 3:
        return
    nn = np.stack([-e[:, 1], e[:, 0]], 1) / ln[:, None]  # vers l'intérieur
    w = np.where(tag, 0.0, bev)
    q = np.empty_like(p)
    for i in range(m):  # rencontre des deux bords décalés
        M = np.array([nn[i - 1], nn[i]])
        r = np.array([w[i - 1] + nn[i - 1] @ p[i], w[i] + nn[i] @ p[i]])
        det = np.linalg.det(M)
        q[i] = np.linalg.solve(M, r) if abs(det) > 0.08 else p[i] + nn[i] * w[i]
    uv = lambda x: np.stack([(x - a) @ t + off, (x - a) @ n + off * 0.37], -1)  # noqa: E731
    f = [(0, i, i + 1) for i in range(1, m - 1)]
    G.tris(np.c_[q, np.full(m, d)][f], uv(q)[f], "bois_colombage", c)
    if G.lod == 0:
        Q, W = [], []
        for i in range(m):
            if tag[i]:
                continue
            j = (i + 1) % m
            Q.append([(*p[i], d - bev), (*p[j], d - bev), (*q[j], d), (*q[i], d)])
            W.append([uv(p[i]), uv(p[j]), uv(q[j]), uv(q[i])])
            Q.append([(*p[i], 0.0), (*p[j], 0.0), (*p[j], d - bev), (*p[i], d - bev)])
            W.append([uv(p[i]) - (0, d), uv(p[j]) - (0, d), uv(p[j]), uv(p[i])])
        G.quads(Q, "bois_colombage", c, W)


def peg(G, u, z, d, c, k):
    """Cheville : tête carrée un peu arrachée, tournée au hasard."""
    r, a = 0.0135, k * 1.5
    p = [(u + r * math.cos(a + i * math.pi / 2), z + r * math.sin(a + i * math.pi / 2)) for i in range(4)]
    h = d + 0.006 + 0.006 * k
    G.quads([[(*x, h) for x in p]] + [[(*p[i], d - 0.002), (*p[(i + 1) % 4], d - 0.002), (*p[(i + 1) % 4], h), (*p[i], h)] for i in range(4)], "bois_colombage", shade(c, 1.12))


def relief(tb):
    """Saillie maximale des bois, pour poser dessus enseignes et volets."""
    return (tb.get("relief") or RELIEF) + 3 * STEP + 0.0012 if tb else 0.0


def build(m, frame, facade, lod=0, holes=(), G=None):
    """Colombage d'une façade. holes : rectangles (u0, u1, z0, z1) des baies avec leur encadrement."""
    tb = facade.get("timber")
    if not tb or lod >= 2:
        return
    G = G or Local.of(m, frame, lod, seed=int(h01(*map(float, (*facade["a"], *facade["b"]))) * 2**32))
    if not holes:
        holes = [(o["u"] - o["w"] / 2 - s, o["u"] + o["w"] / 2 + s, o["z"] - 0.0, o["z"] + o["h"] + s)
                 for o in facade.get("openings", []) for s in [(o.get("surround") or {}).get("w", 0.0)]]
    c0, L = tb["color"], frame.L
    top = skyline(facade, L)
    raw, R = [(mb, mb[4] if len(mb) > 4 else tb.get("width", WIDTH)) for mb in tb["members"]], []
    for mb, w in raw:
        a, b = np.array(mb[:2], "f8"), np.array(mb[2:4], "f8")
        ln = max(float(np.linalg.norm(b - a)), 1e-6)
        t = (b - a) / ln
        R.append((a, t, np.array([-t[1], t[0]]), ln, w / 2))
    W = []
    for i, (mb, w) in enumerate(raw):
        r = outline(tuck(mb, w, R[:i] + R[i + 1:]), w, G.seed, i, lod)
        if r:
            W.append((i, w, *r))
    lev = levels(W)
    for (i, w, poly, ax), k in zip(W, lev):
        d = (tb.get("relief") or RELIEF) + STEP * min(k, 3) + 0.0012 * h01(G.seed, "nu", i)
        pieces = [(poly, [False] * len(poly))]
        # Bouts de façade puis baies.
        for h in ((-9, 0.0, -999, 999), (L, L + 9, -999, 999), *holes):
            pieces = subtract(pieces, h)
        if top:
            pieces = below(pieces, top)
        c = shade(c0, 0.9 + 0.2 * h01(G.seed, "teinte", i))
        for p, t in pieces:
            beam(G, p, t, ax, d, 0.0 if lod else min(0.007, d * 0.5), c, 1.7 * i)
        if lod:
            continue
        # Chevilles aux deux bouts, là où la pièce en croise une autre.
        a, t, n, ln = ax
        if ln < 0.35 or w < 0.09:
            continue
        for e, s in ((0, 1), (1, -1)):
            for j in range(1 if w < 0.16 else 2):
                q = a + t * (ln * e + s * (0.06 + 0.035 * j)) + n * w * (0.0 if w < 0.16 else 0.2 * (2 * j - 1))
                if 0.03 < q[0] < L - 0.03 and (not top or q[1] < top_at(facade, q[0]) - 0.05) and not any(h[0] - 0.02 < q[0] < h[1] + 0.02 and h[2] - 0.02 < q[1] < h[3] + 0.02 for h in holes):
                    head = max((tb.get("relief") or RELIEF) + STEP * min(lev[y], 3) + 0.0012 * h01(G.seed, "nu", W[y][0]) for y in range(len(W)) if y == [x[0] for x in W].index(i) or inside(q, W[y][2]))
                    peg(G, q[0], q[1], head, c, h01(G.seed, "cheville", i, e, j))


def inside(q, poly):
    p = np.array(poly)
    e = np.roll(p, -1, 0) - p
    return bool((e[:, 0] * (q[1] - p[:, 1]) - e[:, 1] * (q[0] - p[:, 0]) > 0).all())
