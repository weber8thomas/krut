"""Objets d'une façade relevés sur photo : posés au pied du mur, accrochés, tendus devant. Appelé par `extras.build`.

Chaque fonction reçoit (G, x, a, b) : G, repère de la surface du mur ; x, l'objet de la fiche ; a, son bord gauche ; b, le contexte
(r : relief du mur, f : fiche de la façade, S : matières, bays : baies)."""
from __future__ import annotations

import math

import numpy as np

from . import ornament as O
from .ornament import h01, pick, shade

HEART = [(0, -1), (0.52, -0.42), (0.95, 0.12), (0.98, 0.52), (0.74, 0.84), (0.38, 0.86), (0.1, 0.62), (0, 0.42), (-0.1, 0.62), (-0.38, 0.86), (-0.74, 0.84), (-0.98, 0.52), (-0.95, 0.12), (-0.52, -0.42)]


def size(x, w=0.3, h=0.3):
    return x["u"], x["z"], x.get("w", w), x.get("h", h)


def plate(G, p, d0, d1, mat, tint, side=1.0, crease=30):
    """Plaque découpée de contour p (u, z), de la saillie d0 à d1 : face et tranche."""
    x, y = np.asarray(p, "f8").T
    p = np.c_[x, y] if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else np.c_[x, y][::-1]
    G.poly(p, mat, tint, d=d1)
    G.skin([np.c_[p, np.full(len(p), d0)], np.c_[p, np.full(len(p), d1)]], mat, shade(tint, side), crease, closed=True)


def grille_sol(G, x, a, b):
    """Grille de courette ou d'aération, à plat sur le trottoir."""
    _, z, w, _ = size(x, 1.0)
    D, c = x.get("d", 0.35), x.get("color") or "#4b4844"
    G.quads([[(a, z + 0.004, D), (a + w, z + 0.004, D), (a + w, z + 0.004, 0), (a, z + 0.004, 0)]], "fer_forge", shade(c, 0.3))
    if G.lod == 0:
        n = max(3, round(w / 0.045))
        q = a + 0.03 + (w - 0.06) * (np.arange(n) + 0.5) / n
        G.quads([[(p - 0.008, z + 0.013, D - 0.03), (p + 0.008, z + 0.013, D - 0.03), (p + 0.008, z + 0.013, 0.03), (p - 0.008, z + 0.013, 0.03)] for p in q], "fer_forge", c)
    for p in ((a, a + w, D - 0.03, D), (a, a + w, 0, 0.03), (a, a + 0.03, 0.03, D - 0.03), (a + w - 0.03, a + w, 0.03, D - 0.03)):
        G.box(p[0], p[1], z, z + 0.018, p[2], p[3], "fer_forge", c, skip="z")


def haie(G, x, a, b):
    """Haie taillée : cœur sombre, rameaux sur les faces vues."""
    _, z, w, h = size(x, 2.0, 1.0)
    D, c = x.get("d", 0.6), x.get("color") or "#4f6b34"
    near, e = G.lod == 0, 0.07
    G.box(a + e, a + w - e, z - 0.05, z + h - e, 0.02, D - e, "vegetal", shade(c, 0.45), skip="dz")
    s = 0.2 if near else 0.45
    A = np.array([w * h, w * D, D * h, D * h])
    n = np.maximum(3, (A * (1.5 if near else 1.1) / s**2).astype(int))
    n = np.maximum(3, (n * min(1.0, (1400 if near else 120) / n.sum())).astype(int))
    P, V, F = [], [], []
    for i, k in enumerate(n):
        K = np.random.default_rng(int(h01(G.seed, "haie", a, i) * 2**31)).random((k, 5))
        p, q, y = K[:, 0], K[:, 1], 0.05 * (K[:, 2] - 0.5)
        P.append((np.c_[a + w * p, z + 0.03 + (h - 0.08) * q, D - 0.05 + y], np.c_[a + w * p, z + h - 0.06 + y, D * q],
                  np.c_[a + 0.05 + y, z + 0.03 + (h - 0.08) * p, D * q], np.c_[a + w - 0.05 + y, z + 0.03 + (h - 0.08) * p, D * q])[i])
        nrm = np.array([(0, 0.15, 1), (0, 1, 0.2), (-1, 0.15, 0.1), (1, 0.15, 0.1)][i], "f8")
        F.append(nrm + 0.7 * (K[:, 2:5] - 0.5))
        V.append(np.c_[1.4 * (K[:, 3] - 0.5), 0.9 + 0 * p, 1.4 * (K[:, 4] - 0.5)] if i != 1 else np.c_[1.6 * (K[:, 3] - 0.5), 0.5 + 0 * p, 1.6 * (K[:, 4] - 0.5)])
    P, V, F = (np.concatenate(q) for q in (P, V, F))
    O.foliage(G, P, V, F, s, "haie", [shade(c, k) for k in (0.75, 0.9, 1.05, 1.2)], ("haie", a, z), F)


def plante(G, x, a, b):
    """Plante en pot posée sur un balcon, une terrasse ou un seuil."""
    u, z, _, h = size(x, h=0.8)
    O.pot(G, u, z, x.get("d", 0.35), max(0.08, 0.17 * h))


def treillage(G, x, a, b):
    """Panneaux à losanges entre poteaux."""
    _, z, w, h = size(x, 2.0, 1.0)
    D, c = x.get("d", b["r"] + 0.03), x.get("color") or "#8a5a40"
    n = max(1, round(w / 1.4))
    for i in range(n + 1):
        p = a + w * i / n
        G.box(p - 0.022, p + 0.022, z, z + h, D - 0.02, D + 0.02, "bois_peint", c, skip="z")
    for y in (z + 0.04, z + h - 0.04):
        G.box(a, a + w, y - 0.018, y + 0.018, D - 0.012, D + 0.012, "bois_peint", c, skip="")
    O.lattice(G, a, a + w, z + 0.05, z + h - 0.05, D, 0.13 if G.lod == 0 else 0.3, 0.007 if G.lod == 0 else 0.01, c, k=1.0, mat="bois_peint")


def garde_corps_terrasse(G, x, a, b):
    _, z, w, h = size(x, 2.0, 0.9)
    O.rail_panel(G.at(a, z, x.get("d", 0.05)), w, h, x.get("rail", "barreaux"), x.get("color") or O.IRON)


def toile_garde_corps(G, x, a, b):
    """Toile tendue derrière un garde-corps, nouée en haut et en bas."""
    _, z, w, h = size(x, 1.5, 0.8)
    D, c = x.get("d", 0.7) - 0.05, x.get("color") or "#4d5861"
    n = max(2, round(w / 0.25)) if G.lod == 0 else 1
    p = np.linspace(a, a + w, n + 1)
    for y, d in ((D, 1), (D - 0.006, -1)):  # la toile fait de petites vagues entre deux liens
        q = y + (0.012 * np.sin(np.arange(n + 1) * math.pi) if n > 1 else 0) + 0.01 * np.array([h01(G.seed, "toile", a, i) for i in range(n + 1)]) * (n > 1)
        e = np.array([0.02 * (i % 2) for i in range(n + 1)]) * (n > 1)
        rows = [np.c_[p, z + e, q], np.c_[p, np.full(n + 1, z + h / 2), q + 0.012 * (n > 1)], np.c_[p, z + h - e, q]]
        G.skin(rows if d > 0 else rows[::-1], "tissu", c, 60)


def alarme(G, x, a, b):
    _, z, w, h = size(x, 0.2, 0.25)
    c, r = x.get("color") or "#a02c2c", b["r"]
    G.box(a, a + w, z, z + h, r, r + 0.075, "metal_peint", "#e6e3da" if G.lod == 0 else c, bevel=0.015 if G.lod == 0 else 0)
    if G.lod == 0:
        G.box(a + 0.12 * w, a + 0.88 * w, z + 0.12 * h, z + 0.62 * h, r + 0.075, r + 0.082, "metal_peint", c, bevel=0.003)
        G.lathe(a + w / 2, z + 0.72 * h, r + 0.075, [(0.02, 0), (0.022, 0.02), (0.012, 0.04)], "verre", "#4f8fc4", sides=8, half=True)


def conduit_ventilation(G, x, a, b):
    """Gaine en tôle le long du mur, brides et bouche grillagée."""
    _, z, w, h = size(x, 1.2, 0.4)
    c, r, D = x.get("color") or "#9ea3a4", b["r"] + 0.02, x.get("d", 0.35)
    G.box(a, a + w, z, z + h, r, r + D, "metal", c, skip="")
    if G.lod:
        return
    for p in np.linspace(a, a + w, max(2, round(w / 0.6)) + 1):
        q0, q1 = max(p - 0.012, a), min(p + 0.012, a + w)
        G.box(q0, q1, z - 0.02, z + h + 0.02, r - 0.015, r + D + 0.02, "metal", shade(c, 0.88), skip="")
    n = max(2, round(h / 0.05))
    for i in range(n):  # ailettes de la bouche, en bout
        y = z + h * (i + 0.5) / n
        G.box(a + w + 0.012, a + w + 0.03, y - 0.012, y + 0.006, r + 0.02, r + D - 0.02, "metal", shade(c, 0.6), skip="u")


def bardage_nervure(G, x, a, b):
    """Bandeau de tôle à nervures verticales."""
    _, z, w, h = size(x, 2.0, 0.6)
    c, r = x.get("color") or "#7c8a8c", b["r"]
    G.box(a, a + w, z, z + h, r, r + 0.02, "metal_peint", shade(c, 0.9))
    n = max(2, round(w / (0.14 if G.lod == 0 else 0.5)))
    q = a + w * (np.arange(n) + 0.5) / n
    e = 0.3 * w / n
    if G.lod == 0:  # nervures trapézoïdales
        for s0, s1, d0, d1 in ((-e, -0.6 * e, 0.02, 0.045), (-0.6 * e, 0.6 * e, 0.045, 0.045), (0.6 * e, e, 0.045, 0.02)):
            G.quads(np.stack([np.c_[q + s, np.full(n, y), np.full(n, r + d)] for s, y, d in ((s0, z, d0), (s1, z, d1), (s1, z + h, d1), (s0, z + h, d0))], 1), "metal_peint", c)
    else:
        O.blocks(G, q - e, q + e, z, z + h, r + 0.02, r + 0.045, "metal_peint", c)
    G.box(a - 0.01, a + w + 0.01, z + h, z + h + 0.03, r, r + 0.06, "metal_peint", shade(c, 0.8))


def disque_metal(G, x, a, b):
    """Plateau ou couvercle de métal plaqué au mur, bord roulé."""
    _, z, w, h = size(x, 0.6, 0.6)
    c, r = x.get("color") or "#6b6f70", b["r"]
    q = np.linspace(0, 2 * math.pi, 28 if G.lod == 0 else 10, endpoint=False)
    E = lambda s, d: np.c_[a + w / 2 + s * w / 2 * np.cos(q), z + h / 2 + s * h / 2 * np.sin(q), np.full(len(q), r + d)]  # noqa: E731
    P = [(0.12, 0.03), (0.16, 0.022), (0.6, 0.022), (0.66, 0.03), (0.9, 0.03), (0.94, 0.045), (0.985, 0.045), (1, 0.03), (1, 0)] if G.lod == 0 else [(0.9, 0.03), (1, 0.03), (1, 0)]
    G.skin([E(*p) for p in P[::-1]], "metal", c, 30, closed=True)
    G.poly(E(*P[0]), "metal", c)


def arc_enduit(G, x, a, b):
    """Tympan en plein cintre ou surbaissé, à peine en avant du mur."""
    _, z, w, h = size(x, 1.2, 0.4)
    mat, c = b["S"]["wall"]
    q = np.linspace(0, math.pi, 17 if G.lod == 0 else 9)
    p = np.c_[a + w / 2 + w / 2 * np.cos(q), z + h * np.sin(q)]
    plate(G, p, 0.0, b["r"] + 0.012, x.get("material") or mat, x.get("color") or c)


def bandeaux_courts(G, x, a, b):
    """Deux moulures qui ne règnent qu'au droit des baies, à z et à z + h."""
    _, z, w, h = size(x, 2.0, 0.9)
    st, c, D = O.stone_of(b["f"]), x.get("color") or b["S"]["wall"][1], x.get("d", 0.07)
    P = [(0, 0), (0.45 * D, 0.01), (0.55 * D, 0.03), (D, 0.055), (D, 0.085), (0, 0.1)] if G.lod == 0 else [(0, 0), (D, 0.05), (D, 0.085), (0, 0.1)]
    for y in (z, z + h - 0.1):
        O.wrap(G, [(a, 0), (a, 0.001), (a + w, 0.001), (a + w, 0)], y, P, st, c, caps=(False, False))


def hearts(G, x, b, d):
    """Cœurs découpés notés dans la fiche, à l'intérieur du volet x."""
    u0, u1 = x["u"] - 0.6 * x.get("w", 1), x["u"] + 1.05 * x.get("w", 1)
    for q in b["f"].get("extras", []):
        if q["kind"] == "coeur_ajoure" and u0 < q["u"] < u1 and x["z"] < q["z"] < x["z"] + x.get("h", 1):
            coeur(G, q, d)


def coeur(G, x, d):
    u, z, w, h = size(x, 0.12, 0.12)
    G.poly([(u + p * w / 2, z + h / 2 + q * h / 2) for p, q in HEART], "bois_peint", x.get("color") or "#1f1d1b", d=d)


def coeur_ajoure(G, x, a, b):
    if any(q["kind"] == "volets_boutique" and q["u"] - 0.6 * q.get("w", 1) < x["u"] < q["u"] + 1.05 * q.get("w", 1) and q["z"] < x["z"] < q["z"] + q.get("h", 1) for q in b["f"].get("extras", [])):
        return  # dessiné avec son volet
    coeur(G, x, b["r"] + 0.005)


def volets_boutique(G, x, a, b):
    """Volets de bois fermés devant une vitrine : planches, traverses et barre de fer."""
    _, z, w, h = size(x, 1.2, 1.6)
    c, r = x.get("color") or "#c9c3b2", b["r"] + 0.012
    n = max(1, round(w / 0.65))
    for i in range(n):
        p, q = a + w * i / n + 0.004, a + w * (i + 1) / n - 0.004
        G.box(p, q, z, z + h, r, r + 0.03, "bois_peint", c, skip="", bevel=0.004 if G.lod == 0 else 0)
        if G.lod == 0:
            k = max(2, round((q - p) / 0.13))
            O.blocks(G, p + (q - p) * np.arange(1, k) / k - 0.003, p + (q - p) * np.arange(1, k) / k + 0.003, z + 0.01, z + h - 0.01, r + 0.0301, r + 0.036, "bois_peint", shade(c, 0.72))
            for y in (0.16, 0.8):
                G.box(p + 0.03, q - 0.03, z + y * h, z + y * h + 0.09, r + 0.036, r + 0.058, "bois_peint", shade(c, 0.95), bevel=0.005)
    if G.lod == 0:
        G.box(a - 0.03, a + w + 0.03, z + 0.5 * h, z + 0.5 * h + 0.035, r + 0.036, r + 0.046, "fer_forge", O.IRON, skip="")
    hearts(G, x, b, r + 0.041)


def porte_boutique(G, x, a, b):
    """Porte dans une devanture : cadre de bois et vitrages verticaux ; la vitre de la devanture sert de fond."""
    from .extras import pane
    _, z, w, h = size(x, 0.8, 2.0)
    o, y = pane(b["bays"], a + w / 2, z + 0.6 * h)
    d = (y + 0.004) if o else b["r"] + 0.004
    G = G.at(0, 0, -b["d"]) if o else G
    c, e, n = x.get("color") or "#8a5a34", 0.05, x.get("n", 3)
    t = 0.004 if G.lod == 0 else 0
    base = z + 0.28 * h
    G.box(a, a + w, z, base, d, d + 0.04, "bois_peint", c, bevel=t)
    G.box(a, a + w, z + h - 0.1, z + h, d, d + 0.04, "bois_peint", c, bevel=t)
    for i in range(n + 1):
        p = a + (w - e) * i / n
        G.box(p, p + e, base, z + h - 0.1, d, d + 0.04, "bois_peint", c, skip="dzZ", bevel=t)
    if G.lod == 0:
        G.box(a + 0.09, a + w - 0.09, z + 0.09, base - 0.07, d + 0.04, d + 0.05, "bois_peint", shade(c, 1.06), bevel=0.006)
        G.tube([(a + w - 0.025, z + 0.48 * h, d + 0.04), (a + w - 0.025, z + 0.48 * h, d + 0.08), (a + w - 0.025, z + 0.62 * h, d + 0.08), (a + w - 0.025, z + 0.62 * h, d + 0.04)], 0.008, "metal", "#b7b2a5", sides=5)


def rinceaux(G, x, a, b):
    """Rinceaux en faible relief sur la base d'un oriel : deux volutes affrontées et leurs feuilles, `cotes` : aussi sur les joues."""
    _, z, w, h = size(x, 1.5, 0.5)
    D, st, c = x.get("d", 0.0), O.stone_of(b["f"]), x.get("color") or b["S"]["wall"][1]
    if G.lod:
        return

    def side(L, w):
        for s in (-1, 1):
            for i, (p, R, up) in enumerate(((0.2, 0.36, 1), (0.36, 0.27, -1), (0.46, 0.17, 1))):
                v = O.spiral((s * p * w, z + h * (0.5 + 0.08 * up)), R * h, 0.25 * R * h, math.pi * (0.5 if s > 0 else 0.5) * up, math.pi * (0.5 + 1.7 * s * -1) * up, 14)
                L.tube(np.c_[v, np.full(len(v), 0.008)], 0.028 * h + 0.004 * (2 - i), st, c, sides=4, caps=False)
            t = np.linspace(0, 1, 9)
            L.tube(np.c_[s * w * 0.48 * t, z + h * (0.16 + 0.2 * np.sin(2.6 * math.pi * t)), np.full(9, 0.006)], 0.02 * h, st, c, sides=4, caps=False)
        L.lathe(0, z + 0.3 * h, 0.0, [(0.02, 0), (0.09 * h, 0.12 * h), (0.07 * h, 0.3 * h), (0.02, 0.44 * h)], st, c, sides=8, half=True)
    side(G.at(a + w / 2, 0, D), w)
    if x.get("cotes") and D > 0.3:
        side(G.at(a, 0, D / 2, -math.pi / 2), 0.8 * D)
        side(G.at(a + w, 0, D / 2, math.pi / 2), 0.8 * D)


def etal_fruits(G, x, a, b):
    """Étal en gradins : cageots inclinés sur des tréteaux, fruits en vrac."""
    _, z, w, h = size(x, 2.0, 1.2)
    D = x.get("d", 0.9)
    n, m = max(1, round(w / 0.5)), 3 if G.lod == 0 else 1
    wood = x.get("color") or "#b08a5a"
    for p in (a + 0.03, a + w - 0.08, a + w / 2 - 0.025):
        G.box(p, p + 0.05, z, z + 0.4, 0.1, D - 0.08, "bois_brut", shade(wood, 0.8), skip="dzZ")
    hues = ("#c8542c", "#d9a02e", "#8fa33a", "#a83232", "#d9c14a", "#6f8f3c", "#7a3b57", "#e0893a")
    top = min(h, 1.15) - 0.42
    for j in range(m):
        y0, d1, d0 = z + 0.4 + top * j / m, D * (1 - j / m), D * (1 - (j + 1) / m)
        y1 = y0 + 0.75 * top / m
        for i in range(n):
            p, q = a + w * i / n + 0.012, a + w * (i + 1) / n - 0.012
            # cageot : devant, joues et fruits en nappe bosselée, penchés vers la rue
            G.box(p, q, y0 - 0.02, y0 + 0.09, d1 - 0.02, d1, "bois_brut", pick(("#c9a876", "#b8955f", "#d3b88a"), G.seed, "cageot", i, j), skip="d")
            G.quads([[(q, y0 - 0.02, d1 - 0.02), (q, y0 - 0.02, d0), (q, y1 + 0.06, d0), (q, y0 + 0.09, d1 - 0.02)], [(p, y0 - 0.02, d0), (p, y0 - 0.02, d1 - 0.02), (p, y0 + 0.09, d1 - 0.02), (p, y1 + 0.06, d0)]], "bois_brut", wood)
            U, V = (9, 7) if G.lod == 0 else (2, 2)
            g = np.zeros((V, U, 3))
            for r in range(V):
                for s in range(U):
                    bump = 0.03 * h01(G.seed, "fruit", i, j, r, s) if (r + s) % 2 else 0.0
                    f = r / (V - 1)
                    g[r, s] = p + 0.01 + (q - p - 0.02) * s / (U - 1), y0 + 0.055 + (y1 - y0) * f + bump, d1 - 0.02 + (d0 - d1 + 0.02) * f
            G.skin(g, "tissu", pick(hues, G.seed, "etal", i, j), 0 if G.lod == 0 else 30)


def guirlande_lumineuse(G, x, a, b):
    """Guirlande d'ampoules tendue le long du mur, en festons."""
    _, z, w, h = size(x, 4.0, 0.2)
    d, c = b["r"] + 0.05, x.get("color") or "#f4e3b4"
    n = max(1, round(w / 1.9))
    k = 7 if G.lod == 0 else 3
    t = np.linspace(0, n, n * (k - 1) + 1)
    q = t % 1
    y = z + h - 4 * h * q * (1 - q)
    G.tube(np.c_[a + w * t / n, y, np.full(len(t), d)], 0.005, "metal_peint", "#2a2c2b", sides=3, caps=False)
    if G.lod:
        return
    m = max(2, round(w / 0.33))
    for s in (np.arange(m) + 0.5) * n / m:
        v = z + h - 4 * h * (s % 1) * (1 - s % 1)
        G.lathe(a + w * s / n, v - 0.075, d, [(0.004, 0), (0.026, 0.02), (0.022, 0.045), (0.01, 0.066)], "verre", c, sides=6)


def tonneau_enseigne(G, x, a, b):
    """Petit tonneau suspendu en enseigne, l'axe perpendiculaire au mur."""
    from .signs import bracket
    u, z, w, h = size(x, 0.5, 0.45)
    L, c, near = x.get("d", 0.6), x.get("color") or "#6b4a30", G.lod == 0
    A, R, y = G.at(u, 0, b["r"], math.pi / 2), h / 2, z + h / 2
    q = np.linspace(0, 2 * math.pi, 18 if near else 8, endpoint=False)
    ring = lambda s, r: np.c_[np.full(len(q), 0.1 + (L - 0.1) * s), y + r * np.sin(q), r * np.cos(q)]  # noqa: E731
    f = lambda s: R * (0.8 + 0.8 * s * (1 - s))  # noqa: E731  ventre
    S = np.linspace(0, 1, 7 if near else 3)
    lip = lambda *q: [ring(s, f(s) - 0.012) for s in q]  # noqa: E731  les douves dépassent un peu les fonds
    A.skin([*lip(0.98, 1), *(ring(s, f(s)) for s in S[::-1]), *lip(0, 0.02)], "bois_brut", c, 40, closed=True)
    for s, turn in ((0.02, 1), (0.98, -1)):
        A.poly(ring(s, f(s) - 0.012)[::turn], "bois_brut", shade(c, 0.8))
    if near:
        for s in (0.05, 0.27, 0.73, 0.95):
            r0, r1 = f(s - 0.03) + 0.005, f(s + 0.03) + 0.005
            A.skin([ring(s + 0.03, r1 - 0.005), ring(s + 0.03, r1), ring(s - 0.03, r0), ring(s - 0.03, r0 - 0.005)], "fer_forge", "#3a3833", 30, closed=True)
    bracket(A, 0, z + h + 0.1, L + 0.05)
    for s in (0.27, 0.73):
        p = 0.1 + (L - 0.1) * s
        A.box(p - 0.005, p + 0.005, y + f(s) - 0.01, z + h + 0.1, -0.005, 0.005, "fer_forge", O.IRON, skip="zZ")


def arrets_volets(G, x, a, b):
    """Petits arrêts de fer au pied des volets ouverts de l'étage."""
    if G.lod:
        return
    c, z = x.get("color") or "#4a4038", x["z"]
    for o in b["bays"]:
        if o.s and z - 0.5 < o.zb < z + 2.5 and o.t in ("fenetre", "porte_fenetre"):
            for p in (o.ul - o.w / 2 - 0.1, o.ur + o.w / 2 + 0.1):
                if 0.05 < p < b["S"]["u1"] - 0.05:
                    G.tube([(p, o.zb - 0.05, 0), (p, o.zb - 0.05, 0.075), (p, o.zb + 0.02, 0.085)], 0.007, "fer_forge", c, sides=4)


def horloge(G, x, a, b):
    """Horloge publique : `u`, `z` au centre, `w` diamètre. Cadran clair, repères ou chiffres, deux aiguilles à l'`heure` dite."""
    from . import signs
    u, z, w, _ = size(x, 0.9)
    R, r, near = w / 2, b["r"], G.lod == 0
    c, ink, rim = x.get("color") or "#ece7da", x.get("aiguilles") or "#24231f", x.get("cercle") or "#3b3a36"
    q = np.linspace(0, 2 * math.pi, 40 if near else 14, endpoint=False)
    E = lambda s, d: np.c_[u + s * R * np.cos(q), z + s * R * np.sin(q), np.full(len(q), r + d)]  # noqa: E731
    P = [(0.93, 0.05), (0.93, 0.085), (0.985, 0.085), (1.0, 0.07), (1.0, 0.0)] if near else [(0.93, 0.06), (1.0, 0.06), (1.0, 0.0)]
    G.skin([E(*p) for p in P[::-1]], "metal_peint", rim, 30, closed=True)
    f = r + P[0][1]
    G.poly(E(0.93, P[0][1]), "enseigne", c)

    def bar(t, r0, r1, w0, w1, d):  # t : angle dans le sens de la montre depuis le haut
        v, n = np.array([math.sin(t), math.cos(t)]), np.array([math.cos(t), -math.sin(t)])
        p = [v * r0 - n * w0, v * r0 + n * w0, v * r1 + n * w1, v * r1 - n * w1]
        G.quads([[(u + y[0] * R, z + y[1] * R, d) for y in p]], "enseigne", ink)
    figures = {"romains": "XII I II III IIII V VI VII VIII IX X XI", "arabes": "12 1 2 3 4 5 6 7 8 9 10 11"}.get(x.get("chiffres"))
    if near and figures:
        for i, t in enumerate(figures.split()):
            if x["chiffres"] == "romains":
                signs.crown(G, t, "serif", (u, z), 0.64 * R, 0.2 * R, f + 0.005, "enseigne", ink, at=i * math.pi / 6)
            else:
                g = i * math.pi / 6
                signs.text(G, t, "serif", u + 0.74 * R * math.sin(g) - 0.12 * R, z + 0.74 * R * math.cos(g) - 0.1 * R, 0.24 * R, 0.2 * R, f + 0.005, 0, "enseigne", ink)
    for i in range(60 if near else 12):
        if near or i % 3 == 0:
            big = i % 5 == 0 if near else True
            if not (figures and big and near):
                bar(i * math.pi / (30 if near else 6), (0.76 if big else 0.86) if not figures else 0.875, 0.9, 0.022 if big else 0.006, 0.022 if big else 0.006, f + 0.005)
    m = [int(v) for v in str(x.get("heure", "10:10")).split(":")]
    bar((m[0] % 12 + m[1] / 60) * math.pi / 6, -0.12, 0.5, 0.035, 0.016, f + 0.012)
    bar(m[1] * math.pi / 30, -0.15, 0.8, 0.026, 0.01, f + 0.019)
    if near:
        G.poly(np.c_[u + 0.05 * R * np.cos(q[::5]), z + 0.05 * R * np.sin(q[::5]), np.full(8, f + 0.026)], "enseigne", ink)


def galerie(G, x, a, b):
    """Galerie de bois : plancher sur solives, poteaux à aisseliers, sablière, garde-corps (`rail`, balustres tournés par défaut) devant
    et aux bouts (`cotes`, « gauche », « droite » ou false). z : dessus du plancher ; h : hauteur libre jusqu'à la sablière."""
    _, z, w, h = size(x, 4.0, 2.4)
    D, c, near = x.get("d", 1.2), x.get("color") or "#6d4a32", G.lod == 0
    t, e, H = 0.004 if near else 0, 0.14, x.get("garde_corps", 0.95)
    n = max(1, round(w / x.get("travee", 2.2)))
    P = np.linspace(a + e / 2, a + w - e / 2, n + 1)
    G.box(a, a + w, z - 0.05, z, 0, D, "bois_brut", shade(c, 1.1), skip="d")
    G.box(a, a + w, z - 0.24, z - 0.05, D - e, D - 0.01, "bois_colombage", c, skip="", bevel=t)
    k = max(2, round(w / 0.65))
    if near:
        q = a + w * (np.arange(k) + 0.5) / k
        for p in q:
            G.box(p - 0.05, p + 0.05, z - 0.19, z - 0.05, 0, D - e, "bois_colombage", shade(c, 0.85), skip="dDZ")
    for p in P:
        G.box(p - e / 2, p + e / 2, z, z + h, D - e, D, "bois_colombage", c, skip="zZ", bevel=t)
    G.box(a - 0.06, a + w + 0.06, z + h, z + h + 0.18, D - e - 0.01, D + 0.01, "bois_colombage", c, skip="", bevel=t)
    if near:
        for i, p in enumerate(P):  # aisseliers cintrés
            for s in (-1, 1):
                if 0 <= i + s <= n:
                    v = np.linspace(0, 1, 5)[:, None]
                    A, B, C = (np.array(y) for y in ((p + s * e / 2, z + h - 0.6), (p + s * 0.16, z + h - 0.16), (p + s * 0.6, z + h)))
                    y = (1 - v) ** 2 * A + 2 * v * (1 - v) * B + v * v * C
                    G.tube(np.c_[y, np.full(5, D - e / 2)], 0.055, "bois_colombage", c, sides=4, caps=False, phase=math.pi / 4)
    rail, rc = x.get("rail", "tourne"), x.get("rail_color") or c
    for p, q in zip(P, P[1:]):
        O.rail_panel(G.at(p + e / 2, z + 0.06, D - e / 2), q - p - e, H - 0.06, rail, rc, near=near and w < 4.5, size=x.get("balustre"))
    ends = x.get("cotes", True)
    for side, p, r in (("gauche", a + e / 2, -math.pi / 2), ("droite", a + w - e / 2, math.pi / 2)):
        if ends is True or ends == side:
            L = G.at(p, z + 0.06, 0.0 if side == "droite" else D - e, r)
            O.rail_panel(L, D - e, H - 0.06, rail, rc, near=near and w < 4.5, size=x.get("balustre"))


def veranda(G, x, a, b):
    """Véranda de bois vitrée adossée au mur : allège à panneaux, vitrages à petits bois, toit de zinc en appentis."""
    from .windows import panel
    _, z, w, h = size(x, 4.0, 2.4)
    D, c, near = x.get("d", 1.5), x.get("color") or "#e4dfd0", G.lod == 0
    zc, e, lo, up = x.get("couverture_color") or "#8f999c", 0.07, 0.32 * h, 0.78 * h
    t = 0.004 if near else 0

    def side(L, w):
        n = max(1, round(w / x.get("pas", 0.85)))
        L.box(0, w, -0.1, lo, -0.05, 0, "bois_peint", c, skip="uU")
        L.quads([[(0, lo, -0.03), (w, lo, -0.03), (w, h, -0.03), (0, h, -0.03)], [(w, lo, -0.036), (0, lo, -0.036), (0, h, -0.036), (w, h, -0.036)]], "verre", "#b9c6c4")
        for y0, y1, d in ((lo - 0.03, lo + 0.03, 0.03), (up - 0.02, up + 0.02, 0.008), (h - 0.1, h, 0.012)):
            L.box(0, w, y0, y1, -0.07, d, "bois_peint", c, skip="uU", bevel=t)
        for p in np.linspace(0, w - e, n + 1):
            L.box(p, p + e, -0.1, h, -0.07, 0.015, "bois_peint", c, skip="zZ", bevel=t)
        for i in range(n) if near else ():
            p, q = e + (w - e) * i / n, (w - e) * (i + 1) / n
            panel(L, p + 0.03, q - 0.03, 0.1, lo - 0.1, 0.0, "bois_peint", c, 0.5)
            L.box((p + q) / 2 - 0.012, (p + q) / 2 + 0.012, lo + 0.03, h - 0.1, -0.06, 0.0, "bois_peint", c, skip="zZ")
    side(G.at(a, z, D), w)
    side(G.at(a, z, 0, -math.pi / 2).at(-D, 0, 0), D - 0.07)
    side(G.at(a + w, z, 0, math.pi / 2).at(0.0, 0, 0), D - 0.07)
    r, o = x.get("pente", 0.3), 0.12
    y1, y0 = z + h + 0.03 + r, z + h + 0.03
    A = [(a - o, y0, D + o), (a + w + o, y0, D + o), (a + w + o, y1, 0), (a - o, y1, 0)]
    G.quads([A, [(p, y - 0.03, d) for p, y, d in A][::-1]], "zinc", zc)
    G.quads([[(p0, y - 0.03, d0), (p1, v - 0.03, d1), (p1, v, d1), (p0, y, d0)] for (p0, y, d0), (p1, v, d1) in ((A[0], A[1]), (A[1], A[2]), (A[3], A[0]))], "zinc", shade(zc, 0.9))
    G.tris([[(a, z + h, D), (a, y1 - 0.04, 0), (a, z + h, 0)], [(a + w, z + h, D), (a + w, z + h, 0), (a + w, y1 - 0.04, 0)]], np.zeros((2, 3, 2)), "bois_peint", c)
    if near:
        m = max(2, round(w / 0.6))
        for p in np.linspace(a - o, a + w + o, m + 1):  # joints debout
            G.quads([[(p - 0.008, y0 + 0.02, D + o), (p + 0.008, y0 + 0.02, D + o), (p + 0.008, y1 + 0.02, 0), (p - 0.008, y1 + 0.02, 0)],
                     [(p + 0.008, y0, D + o), (p + 0.008, y1, 0), (p + 0.008, y1 + 0.02, 0), (p + 0.008, y0 + 0.02, D + o)],
                     [(p - 0.008, y1, 0), (p - 0.008, y0, D + o), (p - 0.008, y0 + 0.02, D + o), (p - 0.008, y1 + 0.02, 0)]], "zinc", zc)


def claveaux_harpes(G, x, a, b):
    """Grand arc à claveaux en gradins : z et h, naissance et hauteur des gradins ; w, largeur au bas. Suit l'arc de la baie qu'il coiffe.
    `festons` : petits creux le long de l'intrados (9 par défaut, 0 : arc lisse)."""
    from shapely import LineString, Polygon, affinity, unary_union

    from .ancien import poly, polys
    _, z, w, h = size(x, 4.0, 1.0)
    m, st, c = a + w / 2, O.stone_of(b["f"]), x.get("color") or b["S"]["wall"][1]
    o = next((o for o in b["bays"] if abs(o.u - m) < 0.4 and o.zb < z + 0.6 * h and o.w > 0.4 * w), None)
    n, d = 4, b["r"] + x.get("d", 0.05)
    y, half = z + h * np.arange(n + 1) / n, w * np.linspace(0.5, 0.21, n)
    right = [q for k in range(n) for q in ((m + half[k], y[k]), (m + half[k], y[k + 1]))]
    g = Polygon(right + [(2 * m - u, v) for u, v in right[::-1]])
    if o:
        lo = poly(o.path)
        g = g.difference(lo.buffer(0.002))
        head = np.array([p for p in o.path if p[1] > z - 0.3 * h])
        k = x.get("festons", 9)
        if k and len(head) > 2 and G.lod == 0:  # creux en arc entre deux pointes, pris dans la pierre
            t = LineString(head)
            R = t.length / k / 2
            g = g.difference(unary_union([affinity.scale(t.interpolate((i + 0.5) / k, normalized=True).buffer(R, 6), 1, 0.62) for i in range(k)]))
        c0 = np.array([m, o.zt - max(o.rise, 0.2) - 0.55 * o.w])
    else:
        c0 = np.array([m, z - 0.3 * w])
    if G.lod == 0:  # joints rayonnants
        for t in np.linspace(-0.9, 0.9, 10):
            v = np.array([math.sin(t), math.cos(t)])
            g = g.difference(LineString([c0, c0 + 2 * w * v]).buffer(0.004))
    for i, q in enumerate(polys(g)):
        plate(G, np.asarray(q.exterior.coords)[:-1], 0.0, d, st, shade(c, 0.94 + 0.1 * h01(G.seed, "claveau", i)))


ELEPHANT = """-.98 -.2 -.93 .12 -.78 .36 -.5 .5 -.15 .52 .1 .66 .36 .74 .58 .66 .7 .46 .76 .24 .84 .16 .9 .3 .88 .52 .8 .7 .84 .84 .95 .88 1 .72 1 .4 .96 .08 .84 -.08 .7 -.06 .6 -.16 .5 -.3
.5 -.9 .26 -.9 .22 -.42 -.3 -.42 -.34 -.9 -.6 -.9 -.66 -.36 -.8 -.2 -.88 -.5 -.94 -.52"""


def elephant_decor(G, x, a, b):
    """Silhouette d'éléphant découpée, trompe levée ; le second de la paire regarde l'autre. `sens` : 1 à droite, -1 à gauche."""
    _, z, w, h = size(x, 0.4, 0.35)
    pair = [q["u"] for q in b["f"].get("extras", []) if q["kind"] == "elephant_decor" and abs(q["z"] - x["z"]) < 0.3]
    s = x.get("sens") or (-1 if x["u"] > min(pair) + 0.5 else 1)
    p = np.array([float(v) for v in ELEPHANT.split()]).reshape(-1, 2) * (s * w / 2, h / 2) + (a + w / 2, z + h / 2)
    plate(G, p, b["r"] + 0.008, b["r"] + 0.03, "enseigne", x.get("color") or "#7c2f35", 0.8)


OBJETS = {k: v for k, v in list(globals().items()) if k in """grille_sol haie plante treillage garde_corps_terrasse toile_garde_corps alarme conduit_ventilation bardage_nervure
disque_metal arc_enduit bandeaux_courts coeur_ajoure volets_boutique porte_boutique rinceaux etal_fruits guirlande_lumineuse tonneau_enseigne arrets_volets horloge galerie veranda claveaux_harpes elephant_decor""".split()}
