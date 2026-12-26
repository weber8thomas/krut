"""Sol du tronçon témoin : relief LiDAR, vue de dessus tirée des panoramas, matières scannées, bordures, caniveaux, marquages, mobilier.

    PYTHONPATH=pipeline nice -n 5 python pipeline/rue/sol.py [--refaire etape ...]

Étapes gardées dans data/work/sol/ : relief, vues, ortho, textures. Sortie : build/rue/sol.glb.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calage import pano, sample  # noqa: E402
from config import ORIGIN, RAW, ROOT, WORK  # noqa: E402

S = WORK / "sol"
TIERS = WORK / "tiers" / "sol"
SORTIE = ROOT / "build" / "rue" / "sol.glb"
PX = 128                                   # définition de travail de la vue de dessus, px/m
X0, Y0, X1, Y1 = 24.0, 64.0, 96.0, 172.0   # cadre de la vue de dessus
LARGE = (-34.0, 36.0, 136.0, 206.0)        # cadre du sol prolongé
RAYON = 9                                  # portée utile d'un panorama au sol, m

# ---------------------------------------------------------------- lignes relevées
# Face de bordure côté chaussée. Points du référentiel topographique, courbes reprises sur la vue de dessus.
ILOT = [(24.32, -2.82), (46.39, 125.79), (46.75, 126.55), (47.5, 127.35), (48.8, 128.25), (50.18, 128.66), (51.8, 128.42), (52.9, 128.0),
        (54.12, 127.07), (55.0, 125.97), (55.3, 124.9), (55.1, 124.15), (52.04, 120.53), (51.92, 119.75), (57.8, 102.76), (58.38, 102.24),
        (59.09, 102.31), (60.9, 104.35), (61.6, 104.68), (62.2, 104.5), (62.56, 104.11), (82.79, 59.32), (84.79, 55.7), (88.84, 50.99),
        (123.11, 23.32)]
EST = [(134.79, 23.19), (127.36, 28.19), (93.87, 55.14), (90.89, 58.35), (88.59, 62.08), (81.77, 77.28), (79.16, 79.35), (67.31, 105.58),
       (66.95, 107.0), (67.02, 108.0), (67.42, 109.4), (67.55, 110.3), (67.4, 111.25), (60.95, 129.6), (60.4, 130.8), (59.65, 131.75),
       (58.9, 132.45), (57.7, 133.1), (56.0, 133.62), (53.8, 134.1), (52.1, 134.6), (50.5, 135.25), (49.45, 136.2), (48.85, 137.2),
       (48.64, 138.02), (49.72, 145.92), (48.35, 146.2), (47.94, 146.61), (48.05, 147.6), (48.5, 149.55), (49.27, 151.42), (50.4, 152.95),
       (52.03, 154.52), (53.4, 155.22), (54.98, 155.69), (56.4, 155.86), (57.75, 155.78), (58.1, 153.87), (81.75, 154.55), (82.14, 156.43),
       (85.88, 156.48), (88.87, 155.84), (95.57, 152.75), (107.5, 144.5), (118.5, 131.5), (123.0, 121.0), (138.0, 92.0)]
OUEST = [(-60.0, 116.1), (-37.15, 102.46), (-33.95, 100.3), (-23.88, 95.89), (-5.86, 84.57), (18.6, 71.18), (21.14, 70.73), (24.51, 72.02), (26.34, 74.62),
         (38.97, 147.83), (43.55, 147.12), (43.95, 147.5), (44.33, 149.58), (44.36, 151.2), (44.24, 152.37), (43.32, 154.62), (41.51, 156.74),
         (31.78, 163.86), (16.0, 175.4), (11.0, 172.0), (-60.0, 65.0)]
NORD = [(10.0, 183.0), (17.5, 178.2), (38.3, 163.95), (44.1, 159.65), (44.65, 159.62), (44.95, 160.0), (45.05, 161.75), (76.2, 162.45), (76.4, 160.75),
        (84.0, 160.75), (92.0, 158.6), (100.0, 154.6), (110.0, 146.0), (121.5, 132.5), (126.5, 121.5), (138.0, 97.0)]
# Axe des caniveaux en pavés (deux rangs), hors des portions qui longent une bordure.
CANIVEAU_E = [(52.97, 134.07), (54.35, 133.7), (55.71, 133.2), (56.85, 132.6), (57.67, 131.75), (58.15, 130.8), (58.57, 129.67), (59.05, 128.3), (59.75, 126.5),
              (60.45, 124.4), (61.2, 122.3), (62.2, 119.65), (62.97, 117.5), (63.8, 115.1), (64.57, 112.85), (65.35, 110.45), (66.0, 108.6), (66.62, 106.8),
              (67.12, 105.48), (69.49, 100.08), (78.79, 79.4)]
CANIVEAU_O = [(47.28, 127.63), (48.65, 128.63), (50.17, 129.07), (51.91, 128.81), (53.13, 128.35), (54.36, 127.27), (55.24, 126.06), (55.64, 124.8), (56.0, 123.42),
              (56.55, 121.97), (57.38, 119.61), (57.97, 117.85), (58.8, 115.6), (59.57, 113.35), (60.2, 111.65), (61.05, 109.4), (61.65, 107.65), (62.3, 105.75),
              (62.8, 104.25), (64.75, 99.75), (75.0, 77.0)]
GRILLES = [(64.72, 99.95), (73.4, 91.45)]  # avaloirs : la photo est gardée
HAUT_MAX = 0.16
LARGEUR_BORDURE, LARGEUR_CANIVEAU = 0.19, 0.28


def caniveaux(plus=0.0):
    r = unary_union([LineString(lisse(l)).buffer(LARGEUR_CANIVEAU / 2 + plus, cap_style="flat") for l in (CANIVEAU_E, CANIVEAU_O)])
    return r.difference(unary_union([Point(g).buffer(0.36) for g in GRILLES]))


def lisse(p, tours=2, vif=55):
    """Arrondit une ligne brisée ; les angles plus fermes que `vif` degrés restent vifs, les longs côtés droits aussi."""
    p = np.asarray(p, "f8")
    for _ in range(tours):
        q = [p[0]]
        for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
            u, v = b - a, c - b
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            ang = math.degrees(math.acos(np.clip(u @ v / lu / lv, -1, 1)))
            if ang > vif or ang < 1:
                q.append(b)
            else:
                q += [b - u * min(0.25, 0.35 / lu), b + v * min(0.25, 0.35 / lv)]
        p = np.array(q + [p[-1]])
    return p


@lru_cache(1)
def zones():
    """Polygones : niveau trottoir et niveau chaussée, avec l'emprise bâtie."""
    import geopandas as gpd

    cadre = box(*LARGE)
    f = S / "topo.gpkg"
    if not f.exists():
        src = WORK / "referentiel_topo_simplifie.gpkg"
        b = (ORIGIN[0] - 60, ORIGIN[1], ORIGIN[0] + 160, ORIGIN[1] + 240)
        for n in ("element_voirie", "bati_fusionne"):
            d = gpd.read_file(src, layer=f"doref.dr_rts_{n}", bbox=b)
            d.geometry = d.geometry.translate(-ORIGIN[0], -ORIGIN[1])
            d.set_crs(3948, allow_override=True).to_file(f, layer=n)
    bati = unary_union(gpd.read_file(f, layer="bati_fusionne").geometry.buffer(0)).intersection(cadre.buffer(20))
    P = lambda l, extra=(): Polygon([*map(tuple, lisse(l)), *extra]).buffer(0)
    s1 = P(ILOT)
    s2 = P(EST)
    s3 = P(OUEST)
    s4 = P(NORD, [(138, 215), (30, 215), (10.0, 183.0)])
    return dict(ilot=s1, est=s2, ouest=s3, nord=s4, bati=bati, cadre=cadre, trottoir=unary_union([s1, s2, s3, s4]).intersection(cadre))


@lru_cache(1)
def plein():
    """Bâti sans sol : le sol passe de 0,5 m sous toutes les façades, de 1,6 m sous F1, F2 et F3 (portes et avant-corps en retrait)."""
    b = zones()["bati"]
    return b.buffer(-0.5).difference(b.difference(b.buffer(-1.6)).intersection(box(53, 108, 80, 155)))


def masque(g, x0, y1, w, h, px):
    """Polygone(s) -> image booléenne, ligne 0 au nord."""
    m = np.zeros((h, w), "u1")
    if g.is_empty:
        return m > 0
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon":
            continue
        t = lambda r: np.round(((np.asarray(r.coords)[:, :2] - (x0, y1)) * (px, -px) - 0.5) * 256).astype("i4")
        cv2.fillPoly(m, [t(p.exterior), *map(t, p.interiors)], 1, cv2.LINE_8, 8)
    return m > 0


# ---------------------------------------------------------------- relief
RPX = 12.5  # relief : une maille tous les 8 cm


def sol_lidar():
    f = S / "sol_large.npy"
    if not f.exists():
        import laspy

        out = []
        for n in ("2050500_7275000", "2050500_7274500"):
            with laspy.open(RAW / "lidar2025" / f"{n}.copc.laz") as h:
                for c in h.chunk_iterator(3_000_000):
                    m = np.asarray(c.classification) == 2
                    q = np.c_[np.asarray(c.x)[m], np.asarray(c.y)[m], np.asarray(c.z)[m]] - ORIGIN
                    k = (q[:, 0] > LARGE[0]) & (q[:, 0] < LARGE[2]) & (q[:, 1] > LARGE[1]) & (q[:, 1] < LARGE[3])
                    out.append(q[k].astype("f4"))
        np.save(f, np.vstack(out))
    return np.load(f)


def _comble(q, m, w, h):
    """Hauteur lissée à partir des seuls points du niveau m, prolongée partout."""
    i, j = ((q[:, 0] - LARGE[0]) * RPX).astype(int), ((LARGE[3] - q[:, 1]) * RPX).astype(int)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    i, j, z = i[ok], j[ok], q[ok, 2]
    k = m[j, i]
    A, B = np.zeros((h, w)), np.zeros((h, w))
    np.add.at(A, (j[k], i[k]), z[k])
    np.add.at(B, (j[k], i[k]), 1)
    num, den = 0, 0
    for s, p in ((3.2, 1), (10, 1e-3), (35, 1e-6), (120, 1e-10)):
        num, den = num + p * gaussian_filter(A, s, truncate=5), den + p * gaussian_filter(B, s, truncate=5)
    return (num / np.maximum(den, 1e-40)).astype("f4")


@lru_cache(1)
def relief():
    """-> (chaussée, trottoir) : deux surfaces continues sur tout le cadre."""
    f = S / "relief.npz"
    if not f.exists():
        q, Z = sol_lidar(), zones()
        w, h = round((LARGE[2] - LARGE[0]) * RPX), round((LARGE[3] - LARGE[1]) * RPX)
        t = masque(Z["trottoir"].buffer(-0.35), LARGE[0], LARGE[3], w, h, RPX)
        r = masque(Z["cadre"].difference(Z["trottoir"].buffer(0.12)), LARGE[0], LARGE[3], w, h, RPX)
        np.savez(f, r=_comble(q, r, w, h), t=_comble(q, t, w, h))
    z = np.load(f)
    return z["r"], z["t"]


def lire(im, x, y):
    from scipy.ndimage import map_coordinates

    x, y = np.asarray(x, "f4"), np.asarray(y, "f4")
    return map_coordinates(im, [(LARGE[3] - y) * RPX - 0.5, (x - LARGE[0]) * RPX - 0.5], order=1, mode="nearest")


def z_route(x, y):
    return lire(relief()[0], x, y)


def z_trottoir(x, y):
    """Le trottoir ne descend jamais sous la chaussée : 2 cm de vue au moins (abaissements)."""
    r, t = lire(relief()[0], x, y), lire(relief()[1], x, y)
    # Près de la bordure, pas plus de 16 cm de marche (le LiDAR y lit souvent des buissons) ; au-delà, pente libre.
    d = np.clip((shapely.distance(zones()["trottoir"].boundary, shapely.points(x, y)) - 0.3) * 0.12, 0, 9)
    return np.clip(t, r + 0.02, r + HAUT_MAX + d)


# ---------------------------------------------------------------- vue de dessus
LUT = np.where((_x := np.arange(256) / 255) <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype("f4")


def srgb(x):
    x = np.clip(x, 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype("u1")


@lru_cache(1)
def poses():
    P = json.loads((WORK / "calage" / "poses.json").read_text())
    return {k: p for k, p in P.items() if X0 - 4 < p["c"][0] < X1 + 4 and Y0 - 4 < p["c"][1] < Y1 + 4}


def vues():
    """Chaque panorama projeté sur le relief (fenêtre de 18 m, 8 bits)."""
    d = S / "win"
    d.mkdir(parents=True, exist_ok=True)
    n = 2 * RAYON * PX
    m = None
    for k, p in poses().items():
        f = d / f"{k}.npz"
        if f.exists():
            continue
        if m is None:
            m = masque(zones()["trottoir"], X0, Y1, round((X1 - X0) * PX), round((Y1 - Y0) * PX), PX)
        c = np.array(p["c"])
        # Fenêtres posées sur une grille de 8 px, pour les moyennes à basse définition.
        i0, j0 = (int((v) * PX) // 16 * 16 for v in (c[0] - RAYON - X0, Y1 - c[1] - RAYON))
        x, y = np.meshgrid(X0 + (i0 + np.arange(n) + 0.5) / PX, Y1 - (j0 + np.arange(n) + 0.5) / PX)
        haut = np.zeros((n, n), bool)
        a, b, e, g = max(i0, 0), min(i0 + n, m.shape[1]), max(j0, 0), min(j0 + n, m.shape[0])
        haut[e - j0:g - j0, a - i0:b - i0] = m[e:g, a:b]
        z = np.where(haut, z_trottoir(x, y), z_route(x, y))
        im = sample(pano(dict(id=k, hd=p["hd"])), (np.dstack([x, y, z]).astype("f4") - c.astype("f4")) @ np.array(p["R"], "f4").T)
        np.savez(f, im=im, i0=i0, j0=j0)


def poids(k, n, px):
    """Confiance au sol : près de la caméra, hors de la voiture de prise de vue (qui cache 4,3 m sur 8,3 m)."""
    c = (np.arange(n) + 0.5) / px - RAYON
    p = poses()[k]
    f = np.array(p["R"])[2][:2]
    f = f / np.linalg.norm(f)
    x, y = np.meshgrid(c, -c)
    # Décalage dû à la grille de 16 px.
    x = x + (int((p["c"][0] - RAYON - X0) * PX) // 16 * 16 / PX - (p["c"][0] - RAYON - X0))
    y = y - (int((Y1 - p["c"][1] - RAYON) * PX) // 16 * 16 / PX - (Y1 - p["c"][1] - RAYON))
    u, v = x * f[1] - y * f[0], x * f[0] + y * f[1]
    hors = np.maximum(np.abs(u) - 2.2, np.abs(v - 0.1) - 4.2)
    return (1 / (1 + (np.hypot(x, y) / 4) ** 4) * np.clip(hors / 0.25, 0, 1) * np.clip((RAYON - 0.3 - np.maximum(abs(c)[None], abs(c)[:, None])) / 0.5, 0, 1)).astype("f4")


def expositions(ks):
    """Un gain par vue et par couleur, pour que toutes disent la même chose là où elles voient la même chose."""
    lp = 8
    f, nl = PX // lp, 2 * RAYON * lp
    LO, LW, OF = [], [], []
    for k in ks:
        z = np.load(S / "win" / f"{k}.npz")
        LO.append(cv2.resize(LUT[z["im"]], (nl, nl), interpolation=cv2.INTER_AREA))
        LW.append(poids(k, nl, lp))
        OF.append((int(z["i0"]) // f, int(z["j0"]) // f))
    A, b = [], []
    for i in range(len(ks)):
        for j in range(i):
            di, dj = OF[j][0] - OF[i][0], OF[j][1] - OF[i][1]
            if max(abs(di), abs(dj)) > nl - 20:
                continue
            si, sj = slice(max(0, di), min(nl, nl + di)), slice(max(0, dj), min(nl, nl + dj))
            ti, tj = slice(max(0, -di), min(nl, nl - di)), slice(max(0, -dj), min(nl, nl - dj))
            m = np.minimum(LW[i][sj, si], LW[j][tj, ti]) > 0.15
            if m.sum() < 150:
                continue
            q = np.log(LO[i][sj, si][m] + 0.004) - np.log(LO[j][tj, ti][m] + 0.004)
            d = np.median(q, 0)
            A.append((i, j, min(m.sum(), 2000) ** 0.5 / (np.median(np.abs(q - d)) + 0.1)))
            b.append(d)
    n, r = len(ks), len(A)
    M, B, q = np.zeros((r + n, n)), np.zeros((r + n, 3)), np.ones(r)
    for t, ((i, j, w), d) in enumerate(zip(A, b)):
        M[t, i], M[t, j], B[t] = w, -w, d * w
    M[r:] = np.eye(n) * 2
    for _ in range(9):
        W = np.r_[q, np.ones(n)][:, None]
        G = np.linalg.lstsq(M * W, B * W, rcond=None)[0]
        q = 1 / (1 + (np.array([np.abs(G[i] - G[j] - d).max() for (i, j, _), d in zip(A, b)]) / 0.15) ** 2)
    return np.exp(-G).astype("f4")


def ortho():
    """Vue de dessus : médiane robuste des dates, puis la meilleure vue par plage, en fondu multi-bandes. Lumière linéaire."""
    from projection import blend

    vues()
    ks = list(poses())
    gain = expositions(ks)
    n = 2 * RAYON * PX
    W, H = round((X1 - X0) * PX), round((Y1 - Y0) * PX)

    @lru_cache(14)
    def fen(k):
        z = np.load(S / "win" / f"{k}.npz")
        return z["im"], int(z["i0"]), int(z["j0"]), poids(k, n, PX)

    T, m, fe = 8 * PX, PX, PX // 2
    acc = np.lib.format.open_memmap(S / "acc.npy", "w+", "f4", (H + 2 * m, W + 2 * m, 4))
    dt = np.full((H // 16, W // 16), 9, "f4")
    C = np.array([poses()[k]["c"] for k in ks])
    s = T + 2 * m
    r = np.clip((np.minimum(np.arange(s) + 0.5, s - np.arange(s) - 0.5) - (m - fe)) / (2 * fe), 0, 1).astype("f4")
    fond = r[:, None] * r[None]  # recouvrement de 1 m entre pavés de calcul
    for tj in range(0, H, T):
        for ti in range(0, W, T):
            a, b = ti - m, tj - m
            cx, cy = X0 + (ti + T / 2) / PX, Y1 - (tj + T / 2) / PX
            ims, ws = [], []
            for q in np.argsort(np.hypot(C[:, 0] - cx, C[:, 1] - cy))[:28]:
                if max(abs(C[q, 0] - cx), abs(C[q, 1] - cy)) > RAYON + 5:
                    continue
                im, i0, j0, w = fen(ks[q])
                x0, x1, y0, y1 = max(a, i0), min(a + s, i0 + n), max(b, j0), min(b + s, j0 + n)
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                w = w[y0 - j0:y1 - j0, x0 - i0:x1 - i0]
                if w.max() < 0.02:
                    continue
                X, Y = np.zeros((s, s, 3), "f4"), np.zeros((s, s), "f4")
                X[y0 - b:y1 - b, x0 - a:x1 - a] = LUT[im[y0 - j0:y1 - j0, x0 - i0:x1 - i0]] * gain[q]
                Y[y0 - b:y1 - b, x0 - a:x1 - a] = w * (0.7 if poses()[ks[q]]["date"] > "2026" else 1)  # 2026 : plein soleil
                ims.append(X)
                ws.append(Y)
            if not ims:
                continue
            if len(ims) > 13:
                o = np.argsort([-w.mean() for w in ws])[:13]
                ims, ws = [ims[i] for i in o], [ws[i] for i in o]
            lo = lambda x: cv2.resize(x, (s // 8, s // 8), interpolation=cv2.INTER_AREA)
            low, lw = np.array([lo(i) for i in ims]), np.array([lo(w) for w in ws])
            lab = np.log(low + 0.01)
            o = np.argsort(lab.mean(-1), 0)
            cw = np.cumsum(np.take_along_axis(lw, o, 0), 0)
            mm = (cw >= cw[-1] * 0.5).argmax(0)
            sel = np.take_along_axis(o, mm[None], 0)[0]
            med = cv2.medianBlur(np.take_along_axis(lab, sel[None, ..., None], 0)[0], 5)
            dist = np.array([cv2.GaussianBlur(np.abs(x - med).max(-1), (0, 0), 2) for x in lab])
            sm = np.array([cv2.GaussianBlur(x, (0, 0), 5) for x in lw * np.exp(-(dist / 0.2) ** 2) + 1e-5 * lw])
            L = np.where(sm.max(0) > 1e-9, sm.argmax(0), -1)
            ww = [cv2.resize((L == j).astype("f4"), (s, s), interpolation=cv2.INTER_LINEAR) * np.clip(ws[j] * 50, 0, 1) for j in range(len(ims))]
            im = blend(ims, [w + 1e-6 * (ws[j] > 0) for j, w in enumerate(ww)], 5)
            vu = np.clip(cv2.GaussianBlur(np.sum(ww, 0), (0, 0), 6) * 1.2, 0, 1)
            bad = np.take_along_axis(dist, np.maximum(L, 0)[None], 0)[0]
            bad = np.where(lw.max(0) < 0.012, 9, bad).astype("f4")
            acc[tj:tj + s, ti:ti + s] += (np.dstack([np.clip(im, 0, None), np.ones((s, s), "f4")]) * (fond * vu + 1e-7)[..., None])[:H + 2 * m - tj, :W + 2 * m - ti]
            q = cv2.resize(bad[m // 8:-m // 8, m // 8:-m // 8], (T // 16, T // 16), interpolation=cv2.INTER_AREA)
            dt[tj // 16:(tj + T) // 16, ti // 16:(ti + T) // 16] = q[:dt.shape[0] - tj // 16, :dt.shape[1] - ti // 16]
        print("ortho", tj // T + 1, "/", math.ceil(H / T), flush=True)
    out = np.lib.format.open_memmap(S / "ortho.npy", "w+", "f2", (H, W, 3))
    for j in range(0, H, 512):
        q = acc[m + j:m + min(j + 512, H), m:m + W]
        out[j:j + 512] = q[..., :3] / np.maximum(q[..., 3:], 1e-9)
    np.save(S / "doute.npy", dt)
    del acc
    (S / "acc.npy").unlink()


# ---------------------------------------------------------------- classes de sol
TX = 100                                    # définition des textures proches, px/m
C0 = (26.0, 76.0, 90.0, 168.0)              # toile de travail des textures
ENROBE, PARKING, PLACE, TROT_E, NEZ, TROT_S, TROT_SA, ALLEE, TROT_SE, TROT_N, TROT_O, TROT_NN, TERRE, BATI = range(1, 15)
PAVES = (PARKING, PLACE, TROT_E, NEZ, TROT_S, ALLEE, TROT_SE, TROT_N, TROT_O, TROT_NN)
TERRES = [
    [(51.98, 134.7), (53.2, 140.39), (54.46, 141.01), (56.8, 140.46), (59.43, 133.59), (59.35, 132.3), (57.75, 133.2), (56.05, 133.7), (53.85, 134.2)],  # massif planté
    [(49.62, 144.4), (50.6, 144.3), (50.95, 141.0), (50.9, 139.0), (50.3, 138.0), (49.3, 137.7), (48.85, 138.1)],  # bande des vélos
    [(50.25, 150.85), (52.2, 150.6), (51.85, 147.6), (49.9, 148.0)],  # fosse d'arbre
    [(46.65, 126.2), (48.1, 126.4), (48.2, 124.7), (46.5, 124.4)],  # arbre du nez de l'îlot
    [(50.6, 118.6), (51.75, 119.0), (57.3, 102.9), (57.0, 102.0), (50.5, 101.3), (47.2, 108.0), (47.6, 118.0)],  # massif entre les deux rues (relief LiDAR)
    [(49.0, 164.2), (51.6, 164.0), (51.6, 162.7), (49.0, 162.8)], [(60.1, 164.2), (63.0, 164.2), (63.0, 162.7), (60.1, 162.7)],
]
# Ce qui n'est pas du sol sur la vue de dessus : à recouvrir.
OBSTACLES = [
    [(51.1, 134.85), (51.0, 136.2), (51.7, 138.6), (52.4, 138.6), (52.3, 134.6)],
    [(45.7, 143.0), (47.0, 143.0), (47.5, 141.0), (46.3, 141.0)], [(47.0, 138.6), (48.3, 138.3), (48.6, 136.9), (47.3, 137.0)],
    [(46.2, 138.3), (47.5, 138.4), (47.6, 136.8), (46.4, 136.6)], [(55.0, 125.9), (55.95, 125.7), (55.95, 123.9), (55.0, 123.9)],
    # vélos, coffret et bornes du nez
    [(45.4, 126.3), (48.3, 126.5), (48.4, 124.2), (49.2, 123.6), (50.8, 124.2), (52.6, 125.4), (53.7, 125.2), (54.4, 124.2), (53.9, 123.2), (52.2, 121.6), (52.3, 118), (44, 118)],
    [(49.6, 128.15), (50.5, 128.2), (51.5, 128.25), (51.4, 127.6), (50.8, 126.85), (50.2, 126.9), (49.6, 127.4)], [(52.3, 127.8), (53.0, 127.7), (52.9, 126.9), (52.3, 126.9)],
    [(53.2, 126.0), (53.9, 126.7), (54.4, 126.2), (54.2, 125.6), (53.4, 125.6)], [(53.9, 124.9), (54.9, 125.0), (55.0, 124.3), (54.1, 124.1)],
    # voitures côté ouest
    [(51.9, 121.2), (53.4, 122.0), (54.4, 122.3), (55.4, 121.6), (55.5, 121.0), (55.9, 119.9), (56.45, 119.3), (56.3, 118.0), (55.2, 117.6), (54.0, 116.3), (54.6, 115.7), (56.6, 115.4),
     (57.2, 114.7), (58.2, 113.8), (57.9, 112.6), (56.9, 111.4), (58.0, 111.5), (58.9, 110.4), (58.4, 109.4), (59.7, 109.0), (60.1, 107.8), (59.0, 106.3), (60.5, 106.5), (61.3, 105.6), (60.2, 103.8), (59.6, 102.3), (57, 101), (50, 101)],
    [(54.3, 121.2), (54.4, 122.4), (55.7, 122.4), (56.0, 121.0)], [(57.8, 110.2), (58.1, 111.9), (59.0, 111.5), (59.0, 110.2)], [(59.1, 106.0), (59.5, 107.6), (61.0, 107.5), (61.0, 106.0)], [(50.6, 141.2), (50.6, 144.7), (53.2, 144.4), (55, 141.5), (54.4, 141.1), (52.9, 140.4), (52, 140)], [(56.9, 141.3), (61, 141), (62, 133.4), (59.8, 133), (59.45, 133.7)],
    [(53.9, 116.0), (53.9, 117.7), (55.9, 118.0), (55.9, 116.9), (55.0, 116.0)], [(57.6, 109.0), (57.6, 110.4), (59.6, 110.3), (59.7, 109.0)], [(59.0, 103.2), (59.6, 105.0), (60.8, 106.2), (61.3, 105.9), (60.6, 104.5)],
    [(53.8, 144.6), (53.8, 146.4), (56.0, 146.4), (56.0, 144.6)], [(69, 110.2), (68.9, 111.6), (72.5, 113), (72.5, 111)], [(74.3, 86), (76.4, 86), (79.5, 79.5), (76.5, 79.5)], [(36, 156.5), (36, 162.5), (38, 162.5), (38, 156.5)],
    # voitures côté est, et trottoir derrière elles
    [(59.85, 127.5), (60.2, 128.3), (61.75, 128.35), (62.1, 127.3), (62.4, 126.2), (63.0, 124.9), (62.9, 124.2), (61.2, 124.6), (60.5, 125.0), (60.2, 126.5)],
    [(61.35, 122.9), (61.4, 123.85), (63.4, 123.9), (64.6, 123.9), (66.5, 121), (66.8, 119), (69.5, 116.5), (69.6, 111.75), (67.45, 111.6), (67.55, 109.9), (66.4, 109.95), (65.75, 111.0), (65.2, 112.4), (64.4, 113.7), (64.35, 114.6), (64.9, 115.0),
     (64.0, 115.6), (63.4, 117.0), (62.75, 118.4), (62.6, 119.7), (62.1, 120.5)],
    [(62.75, 124.7), (63.0, 125.5), (64.0, 125.4), (64.0, 124.9)], [(58.6, 132.2), (60.0, 132.15), (61.4, 133.7), (62.5, 134.6), (63.6, 137), (62, 137), (59.2, 133.6)],
    [(63.0, 130.2), (63.4, 131.6), (65, 131), (66, 126), (64.6, 126), (63.9, 128.2)],
    # rue vers le sud
    [(66.9, 101.5), (67.1, 102.35), (68.0, 102.6), (68.5, 102.0), (69.3, 99.8), (69.2, 98.85), (68.3, 98.75), (68.1, 100.9)], [(72.1, 90.3), (73.0, 90.4), (74.4, 88.5), (74.4, 87.6), (73.3, 87.7), (72.5, 89.2)],
    [(74.2, 87.4), (75.2, 87.35), (76.2, 87.9), (77.7, 88.2), (82, 88.6), (82, 76), (80.1, 76)],
    [(64.3, 96.2), (64.5, 96.8), (65.3, 97.2), (65.5, 96.7), (64.8, 96.1)], [(64.8, 95.0), (64.8, 95.4), (66.1, 95.7), (66.1, 95.2)], [(65.6, 93.1), (65.7, 93.7), (66.4, 94.4), (66.8, 94.0), (66.1, 93.1)],
    [(66.7, 91.9), (66.7, 92.5), (67.1, 92.9), (67.4, 92.6), (67.3, 92.0)], [(66.4, 90.4), (66.5, 91.8), (67.0, 91.3), (68.0, 91.3), (68.1, 90.6)], [(67.5, 88.9), (67.5, 89.5), (68.4, 90.0), (68.8, 89.5), (68.0, 88.9)],
    [(68.0, 86.6), (68.7, 88.4), (69.5, 88.3), (69.3, 86.6)], [(50, 95), (50, 101.6), (57.5, 101.6), (61.7, 101.8), (62.8, 101.4), (63.6, 98.9), (64.3, 97.2), (62, 95)],
    # placette pavée
    [(68.95, 102.65), (68.95, 103.25), (70.7, 103.25), (70.7, 102.75)], [(69.7, 100.85), (69.7, 101.4), (70.6, 102.3), (71.4, 102.2), (71.4, 101.1)], [(70.45, 99.1), (70.6, 99.9), (71.6, 100.4), (72.6, 100.1), (72.6, 99.1), (71.3, 98.3), (71.1, 98.9)],
    [(72.75, 99.0), (73.8, 100.1), (74.1, 99.9), (73.3, 98.9)], [(72.3, 95.4), (72.3, 96.2), (74.8, 96.4), (74.8, 95.7), (73.5, 95.4)], [(71.6, 97.0), (71.6, 97.6), (72.1, 97.6), (72.1, 97.0)],
    [(75.2, 101.0), (75.4, 101.7), (77.2, 103.1), (77.6, 102.8)], [(67.85, 109.55), (67.9, 110.2), (69.4, 110.9), (69.5, 110.2)], [(69.8, 105.3), (69.9, 105.7), (72.2, 106.9), (72.4, 106.4)], [(68.1, 104.4), (68.1, 105.1), (68.8, 105.1), (68.8, 104.6)],
    [(72.7, 95.0), (73.5, 95.5), (76.3, 96.4), (78, 100), (79.5, 104), (90, 106), (90, 86), (78, 86), (76.8, 88.1), (75.2, 89.5), (74.6, 91.9), (73.7, 94.0)],
    # stationnement des vélos, place
    [(46.5, 138.35), (47.7, 138.5), (48.6, 138.2), (49.6, 144.7), (48.9, 144.9), (47.3, 144.85), (46.85, 142.7), (47.1, 141), (46.55, 139.5)], [(43.1, 139.6), (43.2, 140.55), (45.2, 140.4), (45.2, 139.7)],
    [(48.55, 148.8), (48.8, 149.1), (51.0, 147.2), (50.7, 146.95), (50.3, 147.0)], [(48.85, 149.8), (48.95, 150.2), (51.7, 149.5), (51.7, 149.0)], [(49.9, 152.7), (50.5, 152.8), (51.7, 150.6), (51.3, 150.4)], [(51.5, 144.3), (51.5, 144.95), (52.9, 144.8), (52.9, 144.2)],
    [(41.2, 150.4), (41.2, 150.8), (44.1, 150.75), (44.1, 150.4)], [(43.55, 148.9), (43.6, 150.0), (44.1, 150.0), (44.1, 148.9)], [(41.0, 151.7), (41.0, 152.0), (43.2, 153.2), (43.4, 153.0)], [(43.3, 151.5), (43.3, 152.1), (44.1, 152.1), (44.1, 151.6)],
    [(42.2, 154.1), (42.2, 154.5), (43.2, 154.5), (43.2, 154.1)], [(39.0, 156.2), (39.0, 156.9), (41.5, 156.6), (41.5, 156.1)], [(42.0, 155.1), (42.0, 155.7), (42.6, 155.7), (42.5, 155.1)], [(43.3, 152.9), (43.3, 153.5), (43.8, 153.5), (43.8, 152.9)],
    [(37.6, 157.8), (37.6, 159.0), (39.4, 158.2), (39.4, 157.9)], [(38, 156.8), (38, 157.6), (40.5, 157.2), (40.5, 157.0)], [(26, 150.5), (26, 168), (36.8, 168), (36.8, 150.5)], [(36.0, 158.5), (36.0, 161), (38.2, 159.5), (38, 158.9)],
    [(55.0, 149.8), (56.3, 155.6), (56.8, 155.4), (56.7, 151.8), (58.2, 153.0), (58.5, 152.4), (57, 148), (55, 148)], [(56.9, 155.3), (57.4, 155.3), (58.2, 153.2), (57.8, 153.0)],
    [(44.7, 159.4), (44.4, 168), (53, 168), (52.4, 162.5), (50.8, 160.0), (49.4, 159.4)], [(52.6, 159.8), (52.6, 165), (59.7, 165), (59.7, 161), (58.9, 159.8)], [(62.9, 160), (62.9, 166), (66.4, 166), (66, 160)], [(70.6, 160), (70.6, 167), (76.2, 167), (74.8, 160)],
    [(63.0, 153.4), (63.0, 156.3), (65.4, 156.3), (65.4, 153.4)], [(69.3, 153.9), (69.3, 156.6), (73.5, 156.6), (73.5, 153.9)], [(76.3, 152), (76.3, 157), (90, 156.5), (90, 150), (76, 150)], [(76, 163), (76, 168), (90, 168), (90, 160.8), (80, 160.9), (78, 161.4)],
    [(72.3, 104.3), (72.3, 107.4), (73.4, 108.6), (75.4, 108.6), (90, 109), (90, 98), (76.6, 99)], [(46, 164.4), (46, 168), (90, 168), (90, 164.4)], [(40, 165.2), (40, 168), (48, 168), (48, 165.2)],
    # rue large : voitures en file, îlot central non vu
    [(28, 88), (29.2, 88), (31.8, 94), (33.0, 104), (34.6, 110), (34.0, 112.9), (34.2, 118), (37.1, 122), (38.6, 132), (39.9, 139), (40.4, 142.8), (38.0, 143), (26, 143)], [(38.2, 143.2), (40.6, 144), (40.8, 147.2), (38.8, 147.6), (34, 150), (34, 143)],
    [(39.6, 88), (39.2, 94), (41.5, 104), (42.3, 112), (43.2, 118), (43.6, 121.5), (44.6, 124.0), (46, 126), (52, 121), (52, 88)],
]


@lru_cache(1)
def polys():
    """Polygones des revêtements, dans l'ordre de pose (le dernier gagne)."""
    Z = zones()
    e, i, ce, co = (lisse(q) for q in (EST, ILOT, CANIVEAU_E, CANIVEAU_O))

    def entre(a, b, y0, y1):
        f = lambda q: [tuple(p) for p in q if y0 <= p[1] <= y1 and p[0] < 70]
        return Polygon(f(a) + f(b)[::-1]).buffer(0)

    demi = lambda x0, y0, x1, y1: box(x0, y0, x1, y1)
    park_e = entre(ce[::-1], e, 105.4, 133.2).difference(Z["trottoir"])
    park_o = Polygon([tuple(p) for p in co if 104.0 <= p[1] <= 126.6 and p[0] > 54.7] + [(64.12, 101.2), (63.6, 101.7), (62.56, 104.11), (61.6, 104.68), (59.1, 102.3), (57.8, 102.7), (51.9, 119.7), (52.0, 120.5), (55.2, 124.4), (54.7, 126.0)]).buffer(0).difference(Z["ilot"])
    P = [(ENROBE, Z["cadre"]), (PLACE, Polygon([(38.5, 148.1), (43.4, 146.9), (44.3, 146.75), (45.5, 146.38), (48.2, 146.4), (60, 146), (150, 110), (150, 215), (-10, 215), (17, 178)])),
         (PARKING, park_e), (PARKING, park_o),
         (NEZ, Z["ilot"]), (TROT_S, Z["ilot"].intersection(demi(61.2, 97.75, 70, 105))), (TROT_SA, Z["ilot"].intersection(demi(63, 0, 125, 97.75))),
         (TROT_E, Z["est"]), (TROT_N, Z["est"].intersection(demi(40, 134.7, 150, 170))), (ALLEE, Z["est"].intersection(Polygon([(60, 94.55), (72.6, 94.55), (73.3, 95.1), (150, 135), (150, 150), (69.3, 111.3), (67, 111.2), (60, 111)]))),
         (TROT_SE, Z["est"].intersection(Polygon([(60, 94.55), (72.6, 94.55), (73.3, 95.1), (150, 120), (150, 0), (60, 0)]))),
         (TROT_O, Z["ouest"]), (TROT_NN, Z["nord"]), (TERRE, unary_union([Polygon(t).buffer(0) for t in TERRES])),
         (BATI, plein())]
    return [(k, g.intersection(Z["cadre"])) for k, g in P]


def toile():
    return round((C0[2] - C0[0]) * TX), round((C0[3] - C0[1]) * TX)


def carte():
    w, h = toile()
    m = np.zeros((h, w), "u1")
    for k, g in polys():
        m[masque(g, C0[0], C0[3], w, h, TX)] = k
    return m


# ---------------------------------------------------------------- textures
# Clarté visée par revêtement (albédo linéaire) : les vues n'ont pas toutes la même exposition d'un bout à l'autre.
CLARTE = {ENROBE: 0.115, PARKING: 0.115, PLACE: 0.125, TROT_E: 0.15, NEZ: 0.12, TROT_S: 0.145, TROT_SA: 0.105, ALLEE: 0.165, TROT_SE: 0.15, TROT_N: 0.135, TROT_O: 0.15, TROT_NN: 0.135}


def _flou(x, m, s):
    """Flou gaussien qui ignore ce qui est hors du masque ; rend une image au 1/8."""
    f = 8
    h, w = m.shape
    a, b = np.zeros((h // f, w // f, 3), "f4"), np.zeros((h // f, w // f), "f4")
    for j in range(0, h // f * f, 512):
        q = slice(j, min(j + 512, h // f * f))
        t = (w // f, (q.stop - q.start) // f)
        mm = m[q, :w // f * f].astype("f4")
        a[q.start // f:q.stop // f] = cv2.resize(x[q, :w // f * f].astype("f4") * mm[..., None], t, interpolation=cv2.INTER_AREA)
        b[q.start // f:q.stop // f] = cv2.resize(mm, t, interpolation=cv2.INTER_AREA)
    num = den = 0
    for k, p in ((1, 1), (4, 1e-3), (16, 1e-7)):
        num, den = num + p * cv2.GaussianBlur(a, (0, 0), s * k / f), den + p * cv2.GaussianBlur(b, (0, 0), s * k / f)
    return num / np.maximum(den, 1e-12)[..., None]


def _recouvre(im, trou, dispo, rng, B=64, o=16, essais=70):
    """Remplit `trou` avec des morceaux propres du même revêtement (`dispo`), choisis pour se raccorder au bord. En place."""
    n = B + 2 * o
    h, w = trou.shape
    if h <= n or w <= n:
        return False
    f = 4  # comptage au quart de la définition
    I = cv2.integral(cv2.resize(dispo.astype("u1") * 100, (w // f, h // f), interpolation=cv2.INTER_AREA))
    k = -(-n // f)
    S_ = I[k:, k:] - I[:-k, k:] - I[k:, :-k] + I[:-k, :-k]
    src = np.argwhere(S_[::2, ::2] >= k * k * 98) * 2 * f
    del S_, I
    src = src[(src[:, 0] < h - n) & (src[:, 1] < w - n)]
    if len(src) < 8:
        return B > 24 and _recouvre(im, trou, dispo, rng, B // 2, o // 2 + 2, essais)
    plein = ~trou
    d = cv2.distanceTransform(trou[::4, ::4].astype("u1"), cv2.DIST_L2, 3)
    cases = [(d[j // 4:(j + B) // 4 + 1, i // 4:(i + B) // 4 + 1].max(), j, i) for j in range(0, h, B) for i in range(0, w, B) if trou[j:j + B, i:i + B].any()]
    del d
    r = np.clip((np.minimum(np.arange(n) + 1, n - np.arange(n))) / o, 0, 1).astype("f4")
    plume = r[:, None] * r[None]
    q = 4
    pt = (n // q, n // q)
    for _, j, i in sorted(cases):
        a, b = int(np.clip(j - o, 0, h - n)), int(np.clip(i - o, 0, w - n))
        cible, su = im[a:a + n, b:b + n].astype("f4"), plein[a:a + n, b:b + n].copy()
        t = cv2.resize(cible, pt, interpolation=cv2.INTER_AREA)
        m = cv2.resize(su.astype("f4"), pt, interpolation=cv2.INTER_AREA) > 0.95
        pris = src[rng.integers(0, len(src), essais)]
        if m.sum() > 6:
            e = [float((np.abs(cv2.resize(im[y:y + n, x:x + n].astype("f4"), pt, interpolation=cv2.INTER_AREA) - t)[m]).mean()) for y, x in pris]
            y, x = pris[np.argsort(e)[rng.integers(0, 2)]]
        else:
            y, x = pris[0]
        neuf = im[y:y + n, x:x + n].astype("f4")
        if su.sum() > 200:  # même clarté au raccord
            neuf *= np.clip((cible[su].mean(0) + 1e-3) / (neuf[su].mean(0) + 1e-3), 0.85, 1.18) ** 0.6
        bord = cv2.GaussianBlur((~su).astype("f4"), (0, 0), 4) * 2
        p = np.where(su, np.clip(bord, 0, 1) * plume, 1)[..., None]
        ici = np.zeros((n, n), bool)
        ici[j - a:j - a + B, i - b:i - b + B] = True
        im[a:a + n, b:b + n] = np.where((ici | su)[..., None], cible * (1 - p) + neuf * p, cible)
        plein[a:a + n, b:b + n] |= ici
    return True


@lru_cache(1)
def granit():
    """Grain fin de granit autour de 1 (512 px), sans les grandes taches du scan."""
    g = LUT[scan("Granite002A/*_Color.jpg", 512)].mean(-1)
    g = g / cv2.GaussianBlur(np.tile(g, (3, 3)), (0, 0), 4)[512:1024, 512:1024]
    g = (g - 1) / g.std() + np.random.default_rng(9).normal(0, 0.8, g.shape)
    return np.clip(1 + 0.11 * g, 0.55, 1.5).astype("f4")


def par_bandes(h, pas=512):
    return [slice(j, min(j + pas, h)) for j in range(0, h, pas)]


def scan(nom, taille=1024):
    f = next(TIERS.glob(nom))
    return cv2.resize(cv2.imread(str(f)), (taille, taille), interpolation=cv2.INTER_AREA)


def terre_scan(w, h, i0=0, j0=0):
    """Terre et feuilles (Ground023, 2 m), deux échelles mêlées pour casser la répétition."""
    t = LUT[scan("Ground023/*_Color.jpg", 256)]
    y, x = np.mgrid[j0:j0 + h, i0:i0 + w].astype("f4")
    a = cv2.remap(t, (x * 1.0) % 256, (y * 1.0) % 256, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    c, s = math.cos(0.7) * 1.27, math.sin(0.7) * 1.27
    b = cv2.remap(t, (x * c - y * s) % 256, (x * s + y * c) % 256, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    n = cv2.resize(np.random.default_rng(1).random((60, 60), "f4"), None, fx=160, fy=160, interpolation=cv2.INTER_CUBIC)[j0:j0 + h, i0:i0 + w, None]
    return a + (b - a) * np.clip((n - 0.4) * 5, 0, 1)


def feuilles_masque(im):
    """Feuilles mortes : plus claires et plus colorées que le sol autour."""
    lum = im.mean(-1)
    sat = (im[..., 2] - im[..., 0]) / (lum + 1e-3)  # BGR : rouge moins bleu
    fond = cv2.resize(cv2.blur(cv2.resize(sat, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (75, 75)), sat.shape[::-1])
    return (sat - fond > 0.28) & (lum > 0.05)


def base():
    """Toile couleur (linéaire, BGR, demi-flottants) à 100 px/m : photo nettoyée, lumière égalisée."""
    w, h = toile()
    o = np.load(S / "ortho.npy", mmap_mode="r")
    im = np.empty((h, w, 3), "f2")
    r = PX / TX
    for q in par_bandes(h, 400):  # 400 px = 512 px de la vue de dessus
        j0, i0 = round((Y1 - C0[3]) * PX + q.start * r), round((C0[0] - X0) * PX)
        im[q] = cv2.resize(np.asarray(o[j0:j0 + round((q.stop - q.start) * r), i0:i0 + round(w * r)], "f4"), (w, q.stop - q.start), interpolation=cv2.INTER_AREA)
    del o
    d = np.load(S / "doute.npy")
    a, b = round((Y1 - C0[3]) * 8), round((C0[0] - X0) * 8)
    d = cv2.resize(d[a:a + round(h * 8 / TX), b:b + round(w * 8 / TX)], (w, h), interpolation=cv2.INTER_LINEAR)
    m = carte()
    trou = d > 0.42
    del d
    ote = [zones()["bati"].buffer(0.05)] + [Polygon(q).buffer(0.04) for q in OBSTACLES] + marques_polys() + [caniveaux(0.03)]
    trou |= masque(unary_union(ote), C0[0], C0[3], w, h, TX)
    bord = masque(unary_union([LineString(lisse(l)).buffer(0.2) for l in (ILOT, EST, OUEST, NORD)]), C0[0], C0[3], w, h, TX)
    # Peinture et feuilles : jamais dans un morceau recopié (peinture), ni dans le calcul de la lumière (les deux).
    clair = np.zeros((h, w), bool)
    feu = np.zeros((h, w), bool)
    for q in par_bandes(h):
        x = im[q].astype("f4")
        trou[q] |= x.max(-1) < 0.004
        feu[q] = feuilles_masque(x)
        lum = x.mean(-1)
        f = cv2.resize(cv2.blur(cv2.resize(lum, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), (31, 31)), lum.shape[::-1])
        clair[q] = cv2.dilate(((cv2.GaussianBlur(lum, (0, 0), 2) > 1.55 * f) & ~feu[q]).astype("u1"), np.ones((15, 15), "u1")) > 0
    rng = np.random.default_rng(3)
    for k in range(1, 13):
        z = m == k
        y, x = np.where(z[::8, ::8])
        if not len(y):
            continue
        s = slice(max(0, y.min() * 8 - 8), y.max() * 8 + 16), slice(max(0, x.min() * 8 - 8), x.max() * 8 + 16)
        zz, sub = z[s], im[s]
        tt = trou[s] & zz
        propre = zz & ~tt & ~bord[s]
        e = np.where(propre[::3, ::3])
        med = np.median(sub[::3, ::3][e].astype("f4"), 0)
        cible = med / med.mean()
        cible = (0.7 * cible + 0.3 * np.array([0.82, 1.0, 1.10])) * CLARTE[k]
        flou = _flou(sub, propre & ~feu[s] & ~clair[s], 130)
        hh, ww = zz.shape
        for q in par_bandes(hh):
            f = cv2.remap(flou, *np.meshgrid(np.arange(ww, dtype="f4") / 8 - 0.44, np.arange(q.start, q.stop, dtype="f4") / 8 - 0.44), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # Lumière : il reste les écarts plus fins que 1,5 m (taches, reprises) et un sixième des plus larges.
            v = sub[q].astype("f4") * (cible / med) * np.clip(med / np.maximum(f, 1e-3), 0.25, 5) ** 0.84
            sub[q] = np.where(zz[q][..., None], v, sub[q])
        fait = _recouvre(sub, tt, propre & ~clair[s] & ~feu[s], rng)
        print("revêtement", k, "couleur", np.round(med[::-1], 3), "propre m²", round(propre.sum() / TX**2), "recouvert m²", round(tt.sum() / TX**2), bool(fait), flush=True)
    q = m == TERRE
    for a in range(0, h, 512):
        b = slice(a, min(a + 512, h))
        if q[b].any():
            im[b] = np.where(q[b][..., None], terre_scan(w, b.stop - b.start, 0, a) * 0.8, im[b])
    im[m == BATI] = 0.12
    # Morceaux recopiés : second lissage de la clarté (0,5 m), pour qu'aucun motif ne revienne.
    f = _flou(im, (m != TERRE) & (m != BATI) & ~feu & ~clair, 45)
    f2 = cv2.GaussianBlur(f, (0, 0), 28)
    for q in par_bandes(h):
        t = cv2.GaussianBlur((trou[q] & (m[q] != TERRE) & (m[q] != BATI)).astype("f4"), (0, 0), 12)[..., None]
        xy = np.meshgrid(np.arange(w, dtype="f4") / 8 - 0.44, np.arange(q.start, q.stop, dtype="f4") / 8 - 0.44)
        g = cv2.remap(np.clip(f2 / np.maximum(f, 1e-3), 0.6, 1.6), *xy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        im[q] = im[q].astype("f4") * (1 + (g - 1) * 0.8 * t)
    # Bordures cachées par une voiture ou une plante : pierre dessinée, teinte des bordures vues, un joint par mètre.
    gr = granit()
    for l in (ILOT, EST, OUEST, NORD):
        L = LineString(lisse(l))
        z = zones()["trottoir"].intersection(L.buffer(LARGEUR_BORDURE, cap_style="flat"))
        b = masque(z, C0[0], C0[3], w, h, TX)
        for q in par_bandes(h):
            v = cv2.GaussianBlur(im[q].astype("f4"), (0, 0), 6)
            b[q] &= trou[q] | (m[q] == TERRE) | (v.mean(-1) < 0.12) | (v[..., 1] > v[..., 2] * 1.0)
        y, x = np.where(b)
        if not len(y):
            continue
        s = shapely.line_locate_point(L, shapely.points(C0[0] + (x + 0.5) / TX, C0[3] - (y + 0.5) / TX))
        n = np.floor(s / 1.02).astype(int)
        # Une pierre à demi cachée est refaite en entier.
        toute = masque(z, C0[0], C0[3], w, h, TX)
        y2, x2 = np.where(toute)
        s2 = shapely.line_locate_point(L, shapely.points(C0[0] + (x2 + 0.5) / TX, C0[3] - (y2 + 0.5) / TX))
        n2 = np.floor(s2 / 1.02).astype(int)
        part = np.bincount(n, minlength=n2.max() + 1) / np.maximum(np.bincount(n2, minlength=n.max() + 1), 1)
        k2 = part[n2] > 0.2
        y, x, s, n = y2[k2], x2[k2], s2[k2], n2[k2]
        joint = np.abs(s / 1.02 - np.round(s / 1.02)) * 1.02 < 0.006
        ton = 0.215 * (0.88 + 0.24 * np.random.default_rng(4).random(4000)[n % 4000]) * gr[y % 512, (x + n * 97) % 512] * (0.85 + 0.3 * bruit(h // 4 + 1, w // 4 + 1, 7, 6)[y // 4, x // 4])
        im[y, x] = np.where(joint, 0.03, ton)[:, None] * np.array([0.84, 1.0, 1.10])
    return im, m


# ---------------------------------------------------------------- marquages
# Coins (haut gauche, haut droit, bas droit, bas gauche) relevés sur la vue de dessus, puis ajustés sur la peinture.
_A = lambda *p: [(46 + x / 72, 138 - y / 72) for x, y in p]
_B = lambda *p: [(52 + x / 72, 120 - y / 72) for x, y in p]
_D = lambda *p: [(38 + x / 72, 152 - y / 72) for x, y in p]
BANDES = [_A((205, 149), (236, 155), (279, 200), (197, 186)), _A((189, 225), (395, 265), (388, 301), (183, 260)), _A((178, 297), (380, 333), (375, 369), (172, 330)), _A((164, 368), (379, 403), (372, 438), (158, 402)),
          _A((158, 434), (369, 474), (364, 510), (152, 470)), _A((147, 504), (341, 542), (336, 573), (141, 540)), _A((118, 575), (333, 610), (328, 645), (113, 611)), _A((110, 643), (203, 655), (150, 684), (105, 676)),
          [(63.15, 104.24), (63.6, 104.42), (64.98, 101.15), (64.52, 101.0)], [(64.18, 104.65), (64.67, 104.86), (66.0, 101.64), (65.55, 101.46)], [(65.24, 105.1), (65.7, 105.3), (67.1, 102.1), (66.65, 101.9)],
          [(66.26, 105.7), (66.75, 105.92), (68.2, 102.64), (67.78, 102.47)],
          _D((300, 520), (316, 521), (275, 758), (258, 757)), _D((242, 843), (257, 844), (219, 1084), (202, 1083)), _D((188, 1164), (203, 1165), (184, 1290), (163, 1290)),
          _D((695, 422), (702, 422), (694, 479), (687, 478)), _D((592, 970), (601, 972), (594, 1040), (584, 1038)), _D((588, 1036), (686, 1066), (684, 1074), (586, 1045)), _D((617, 848), (626, 849), (616, 916), (608, 915))]
BLEU = [(58.43, 127.55), (59.03, 127.8), (60.54, 123.55), (59.93, 123.35)]
PAYANT = [_A((721, 989), (731, 987), (759, 1087), (749, 1090)), _B((515, 346), (525, 343), (556, 439), (546, 443)), _B((743, 119), (753, 116), (783, 210), (774, 214)), _B((912, 606), (922, 603), (949, 698), (940, 701)), _B((724, 937), (733, 934), (761, 1024), (752, 1028))]
SIGLES = [[(51.6, 133.7), (53.1, 133.75), (53.05, 132.85), (51.6, 132.95)], [(41.3, 146.5), (42.25, 146.5), (42.25, 144.85), (41.3, 144.85)], [(40.95, 144.6), (41.55, 144.6), (41.55, 142.6), (40.95, 142.6)], [(41.4, 149.85), (42.65, 149.85), (42.65, 148.1), (41.4, 148.1)]]
TIRETS = [[(59.27, 128.02), (60.95, 128.52), (60.92, 128.4), (59.3, 127.9)], [(59.27, 128.05), (59.38, 128.05), (59.85, 126.95), (59.75, 126.9)], [(60.6, 124.55), (60.72, 124.55), (61.05, 123.7), (60.93, 123.66)], [(60.95, 123.8), (62.65, 124.2), (62.65, 124.08), (60.98, 123.66)]]


PODO = [[(47.77, 127.237), (48.803, 127.816), (49.028, 127.288), (48.046, 126.744)], [(48.803, 127.816), (49.9, 128.05), (49.95, 127.46), (49.028, 127.288)],
        [(61.993, 103.51), (62.328, 103.639), (63.29, 101.57), (62.899, 101.406)], [(49.908, 136.372), (50.28, 136.873), (51.941, 135.631), (51.65, 135.2)], [(67.778, 105.692), (68.15, 105.828), (69.077, 103.652), (68.711, 103.498)]]  # dalles à plots devant les passages
TAMPONS = [((62.554, 128.924), 0.145), ((71.914, 97.3), 0.115)]  # plaques rondes dans les pavés


def marques_polys():
    passage = [unary_union([Polygon(q), translate(Polygon(q), -0.2, 0.035)]).convex_hull.buffer(0.06) for q in BANDES[1:8]]  # ancien tracé fantôme à l'ouest
    return passage + [Polygon(q).buffer(0.05, join_style="mitre") for q in [*BANDES, BLEU, *PAYANT, *TIRETS]] + [Polygon(q) for q in SIGLES]


def grille(q, pas=0.4):
    """Quadrilatère (hg, hd, bd, bg) -> points, uv, triangles."""
    q = np.asarray(q, "f8")
    nu = max(1, math.ceil(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])) / pas))
    nv = max(1, math.ceil(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])) / pas))
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    p = (q[0] * (1 - u) + q[1] * u) * (1 - v) + (q[3] * (1 - u) + q[2] * u) * v
    i = np.arange(nv * (nu + 1)).reshape(nv, nu + 1)[:, :-1].ravel()
    n = nu + 1
    return p, np.hstack([u, v]), np.r_[np.c_[i, i + n, i + 1], np.c_[i + 1, i + n, i + n + 1]]


DPX = 200  # marquages, px/m


def bruit(h, w, pas, graine):
    r = np.random.default_rng(graine).random((math.ceil(h / pas) + 3, math.ceil(w / pas) + 3), "f4")
    return cv2.resize(r, None, fx=pas, fy=pas, interpolation=cv2.INTER_CUBIC)[:h, :w]


def photo_quad(q, w, h):
    """Vue de dessus (linéaire) lue dans un quadrilatère."""
    o = np.load(S / "ortho.npy", mmap_mode="r")
    q = np.asarray(q, "f8")
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    p = (q[0] * (1 - u[..., None]) + q[1] * u[..., None]) * (1 - v[..., None]) + (q[3] * (1 - u[..., None]) + q[2] * u[..., None]) * v[..., None]
    x, y = (p[..., 0] - X0) * PX - 0.5, (Y1 - p[..., 1]) * PX - 0.5
    i0, j0 = int(x.min()) - 3, int(y.min()) - 3
    a = np.asarray(o[j0:int(y.max()) + 5, i0:int(x.max()) + 5], "f4")
    return cv2.remap(a, (x - i0).astype("f4"), (y - j0).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def ajuste(q):
    """Décale chaque grand côté d'une bande sur le bord réel de la peinture (au plus 8 cm)."""
    q = np.asarray(q, "f8")
    long_h = np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0])
    r = q if long_h else q[[1, 2, 3, 0]]
    n = (r[3] - r[0] + r[2] - r[1]) / 2
    e = np.linalg.norm(n)
    n = n / e
    m = 0.12
    g = np.array([r[0] - n * m, r[1] - n * m, r[2] + n * m, r[3] + n * m])
    h = round((e + 2 * m) * 200)
    p = np.median(photo_quad(g, 300, h)[:, 40:260].mean(-1), 1)
    p = cv2.GaussianBlur(p[:, None], (1, 0) if False else (1, 9), 2)[:, 0]
    s = (np.percentile(p, 90) + np.percentile(p, 8)) / 2
    i = np.where(p > s)[0]
    if len(i) < 5:
        return q
    a, b = (i[0] + 0.0) / 200 - m, (i[-1] + 1.0) / 200 - m - e
    if abs(a) > 0.09 or abs(b) > 0.09:
        return q
    r = np.array([r[0] + n * a, r[1] + n * a, r[2] + n * b, r[3] + n * b])
    return r if long_h else r[[3, 0, 1, 2]]


def marquages():
    """-> [(quadrilatère, image BGRA linéaire 0..1)] : tracé vectoriel, usure et teinte de la photo."""
    from PIL import Image, ImageDraw, ImageFont

    out = []

    def pose(q, forme, couleur=None, graine=0, seuil=0.42):
        """forme : couverture 0..1 dessinée ; None = tirée du contraste de la photo."""
        q = np.asarray(q, "f8")
        w, h = round(np.linalg.norm(q[1] - q[0] + q[2] - q[3]) / 2 * DPX), round(np.linalg.norm(q[3] - q[0] + q[2] - q[1]) / 2 * DPX)
        ph = photo_quad(q, w, h)
        lum = cv2.GaussianBlur(ph[..., 1] * 0.5 + ph[..., 0] * 0.5, (0, 0), 1.2)  # vert et bleu : les feuilles orangées pèsent peu
        sol = np.percentile(lum, 12)
        f = forme(w, h) if forme else None
        if forme and forme.__name__ == "payant":  # la photo n'est pas calée à la lettre près : usure lue sans les lettres
            lum = cv2.dilate(lum, np.ones((31, 31), "u1"))
        ref = np.percentile(lum[f > 0.9] if f is not None else lum, 72 if f is not None else 97)
        t = np.clip((lum - sol) / max(ref - sol, 1e-3), 0, 1.4)
        if forme is plein and couleur is None:  # l'usure est fine : on retire les voiles larges venus du raccord des vues
            voile = cv2.resize(cv2.GaussianBlur(cv2.resize(t, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 14), (w, h))
            t = np.clip(t / np.clip(voile, 0.25, 1), 0, 1.4)
        if f is None:
            f = np.clip((cv2.GaussianBlur(t, (0, 0), 3.2) - 0.5) * 7 + 0.5, 0, 1)
        feu = cv2.dilate(feuilles_masque(ph).astype("u1"), np.ones((9, 9), "u1")) > 0
        t = np.where(feu, 1, t)
        grain = 0.65 * bruit(h, w, 1, graine) + 0.35 * bruit(h, w, 4, graine + 1)
        sale = 0.55 * bruit(h, w, 38, graine + 3) + 0.45 * bruit(h, w, 11, graine + 4)
        use = np.clip((t + 0.4 * (grain - 0.5) + 0.25 * (sale - 0.5) - seuil) / 0.3, 0, 1) * np.clip(0.62 + 1.1 * grain - 0.2 * sale, 0.72, 1)
        if couleur is not None:
            use = np.clip(0.75 + 0.8 * grain - 0.25 * sale, 0.8, 1)
        bord = cv2.GaussianBlur(f, (0, 0), 2.2) + 0.30 * (bruit(h, w, 4, graine + 2) - 0.5) + 0.12 * (sale - 0.5)  # bord rongé
        a = np.clip((bord - 0.42) / 0.2, 0, 1) * use
        if couleur is None:
            ton = np.clip(cv2.GaussianBlur(np.where(feu, 1, t), (0, 0), 4), 0.55, 1.15)
            c = np.array([0.300, 0.355, 0.385], "f4") * (0.35 + 0.65 * ton)[..., None] * (1.12 - 0.42 * np.clip(sale * 1.5 - 0.25, 0, 1))[..., None] * (0.80 + 0.36 * grain[..., None])
        else:
            c = couleur(ph, f, t) * (0.93 + 0.14 * grain[..., None])
        out.append((q, np.dstack([c, a]).astype("f4")))

    plein = lambda w, h: cv2.copyMakeBorder(np.ones((h - 6, w - 6), "f4"), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    for i, b in enumerate(BANDES):
        q = b if i in (0, 7) else ajuste(b)  # les deux bouts sont coupés en biais par la bordure
        pose(q, plein, graine=10 * i, seuil=-0.12 if i < 12 else 0.05)
    for i, b in enumerate(TIRETS):
        pose(b, plein, graine=500 + i, seuil=0.3)

    def bleu(ph, f, t):
        # Pictogramme : blanc là où le rouge remonte (bande bleue : rouge très bas).
        r = cv2.GaussianBlur(ph[..., 2] / np.maximum(ph[..., 0], 1e-3), (0, 0), 2.6)
        blanc = np.clip((r - 0.62) * 9 + 0.5, 0, 1) * np.clip((cv2.GaussianBlur(ph[..., 1], (0, 0), 3) / np.percentile(ph[..., 1], 60) - 1.12) * 8, 0, 1)
        blanc[cv2.GaussianBlur(ph[..., 2] / np.maximum(ph[..., 0], 1e-3), (0, 0), 1) > 1.7] = 0
        g = ph.mean(-1, keepdims=True)
        teinte = np.array([0.300, 0.255, 0.170], "f4") * np.clip(cv2.GaussianBlur(g[..., 0], (0, 0), 3) / np.median(g), 0.7, 1.25)[..., None]
        return teinte * (1 - blanc[..., None]) + np.array([0.40, 0.43, 0.44], "f4") * blanc[..., None]

    pose(BLEU, plein, bleu, 700, seuil=-0.25)
    police = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

    def payant(w, h):
        k = 4
        im = Image.new("L", (h * k, w * k), 0)  # texte couché, lu du sud vers le nord
        d = ImageDraw.Draw(im)
        e = round(0.021 * DPX * k)
        d.rectangle([4 * k, 3 * k, im.width - 4 * k, im.height - 3 * k], fill=255)  # plaque blanche, lettres en creux
        ft = ImageFont.truetype(police, 200)
        x0, y0, x1, y1 = ft.getbbox("PAYANT")
        t = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(t).text((-x0, -y0), "PAYANT", font=ft, fill=255)
        z = (im.width - 7 * e, im.height - round(4.6 * e))
        im.paste(0, ((im.width - z[0]) // 2, (im.height - z[1]) // 2), t.resize(z))
        return cv2.resize(cv2.rotate(np.asarray(im), cv2.ROTATE_90_COUNTERCLOCKWISE), (w, h), interpolation=cv2.INTER_AREA).astype("f4") / 255

    for i, b in enumerate(PAYANT):
        pose(b, payant, graine=800 + i, seuil=0.2)
    for i, b in enumerate(SIGLES):
        pose(b, None, graine=900 + i, seuil=0.3)
    # Dalles à plots : 20 cm, plots tous les 5 cm, teinte large de la photo.
    for i, q in enumerate(PODO):
        q = np.asarray(q, "f8")
        w, h = round(np.linalg.norm(q[1] - q[0] + q[2] - q[3]) / 2 * DPX), round(np.linalg.norm(q[3] - q[0] + q[2] - q[1]) / 2 * DPX)
        ph = photo_quad(q, w, h)
        nx, ny = max(1, round(w / DPX / 0.21)), max(1, round(h / DPX / 0.21))
        x, y = np.meshgrid((np.arange(w) + 0.5) / w * nx, (np.arange(h) + 0.5) / h * ny)
        fx, fy = x % 1, y % 1
        bord = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)) * 0.21 * DPX
        gx, gy = (fx * 4) % 1 - 0.5, (fy * 4) % 1 - 0.5
        r = np.hypot(gx, gy) * 0.0525
        plot = np.clip((0.0145 - r) * DPX + 0.5, 0, 1) * 0.16 - np.clip(1 - np.abs(r - 0.0165) * DPX, 0, 1) * 0.14 * (1 + (gy - gx))
        ton = np.random.default_rng(60 + i).uniform(0.92, 1.08, (ny, nx))[y.astype(int).clip(0, ny - 1), x.astype(int).clip(0, nx - 1)]
        sale = bruit(h, w, 30, 950 + i) * 0.5 + bruit(h, w, 6, 960 + i) * 0.5
        c = np.median(ph.reshape(-1, 3), 0)
        c = (0.35 * c + 0.65 * c.mean() * np.array([0.90, 1.0, 1.07])) * (ton * (1 + plot) * (0.86 + 0.2 * sale) * (0.92 + 0.16 * bruit(h, w, 1, 970 + i)))[..., None]
        j = np.clip(1.6 - bord, 0, 1)[..., None]
        out.append((q, np.dstack([c * (1 - j) + np.array([0.028, 0.052, 0.052]) * j, np.ones((h, w))]).astype("f4")))
    for (x, y), r in TAMPONS:
        r += 0.01
        w = round(2 * r * DPX)
        q = np.array([(x - r, y + r), (x + r, y + r), (x + r, y - r), (x - r, y - r)])
        d = np.hypot(*np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(w) + 0.5 - w / 2))
        out.append((q, np.dstack([photo_quad(q, w, w), np.clip(w / 2 - 1.5 - d, 0, 1)]).astype("f4")))
    return out


def paves_caniveau():
    """Deux rangs de pavés de grès et granit le long de chaque caniveau : (4 coins, teinte)."""
    rng = np.random.default_rng(5)
    o = np.load(S / "ortho.npy", mmap_mode="r")
    out = []
    for l in (CANIVEAU_E, CANIVEAU_O):
        L = LineString(lisse(l))
        for rang in (-1, 1):
            s = rng.random() * 0.1
            while s < L.length - 0.2:
                n = rng.uniform(0.115, 0.175)
                a, b = (np.array(L.interpolate(v).coords[0]) for v in (s + 0.008, s + n - 0.008))
                s += n
                if a[1] < 86 or a[1] > 135 or min(math.dist(a, g) for g in GRILLES) < 0.42:
                    continue
                t = (b - a) / np.linalg.norm(b - a)
                m = np.array([-t[1], t[0]]) * rang
                i, e = 0.008, LARGEUR_CANIVEAU / 2 - rng.uniform(0.0, 0.024)
                j = lambda: rng.uniform(-0.007, 0.007, 2)
                c = np.array([a + m * i + j(), b + m * i + j(), b + m * e + j(), a + m * e + j()])
                x, y = c.mean(0)
                p = np.asarray(o[int((Y1 - y) * PX) - 4:int((Y1 - y) * PX) + 5, int((x - X0) * PX) - 4:int((x - X0) * PX) + 5], "f4").reshape(-1, 3)
                out.append((c, np.median(p, 0)))
    T = np.array([t for _, t in out])
    med = np.median(T, 0)
    # Teinte propre à chaque pavé, sans les feuilles ni les pneus.
    T = np.clip(T / med, 0.65, 1.4)
    T = T.mean(1, keepdims=True) * 0.75 + T * 0.25
    return [(c, t * np.array([0.138, 0.156, 0.166])) for (c, _), t in zip(out, T)]


PLAQUES = [[(64.43, 100.12), (64.80, 100.35), (65.16, 99.58), (64.74, 99.40)], [(73.02, 91.59), (73.42, 91.78), (73.66, 91.27), (73.26, 91.09)],
           [(65.58, 100.78), (66.0, 100.91), (66.25, 100.24), (65.85, 100.04)]]  # deux avaloirs et une plaque
CELLULE = 64  # px, 64 cm


def releve_enrobe(im, m):
    """Ce que l'enrobé garde de la photo : sa teinte à plus de 15 cm (teinte.npy, 1/8), et en décalques ses fissures, joints, plaques et marquages lointains (releve.npy, BGRA)."""
    import ctypes

    ctypes.CDLL(None).malloc_trim(0)  # rend la mémoire de l'étape d'avant
    h, w = m.shape
    e = np.isin(m, (ENROBE, TROT_SA))
    marques = masque(unary_union(marques_polys() + [caniveaux(0.08)] + [LineString(lisse(l)).buffer(0.10) for l in (ILOT, EST, OUEST, NORD)]), C0[0], C0[3], w, h, TX)
    plaques = masque(unary_union([Polygon(q).buffer(0.015) for q in PLAQUES]), C0[0], C0[3], w, h, TX)
    ouest = masque(box(30, 100, 44.6, 137), C0[0], C0[3], w, h, TX)
    propre = e & ~marques & ~plaques
    del e, marques
    out = np.lib.format.open_memmap(S / "releve.npy", "w+", "u1", (h, w, 4))
    for q in par_bandes(h, 512):
        a, b = max(0, q.start - 80), min(h, q.stop + 80)
        v = im[a:b].astype("f4")
        feu = cv2.dilate(feuilles_masque(v).astype("u1"), np.ones((9, 9), "u1")) > 0
        lum = np.log(v.mean(-1) + 0.01)
        fin = cv2.GaussianBlur(lum, (0, 0), 1.1)
        d = fin - cv2.GaussianBlur(lum, (0, 0), 6)
        n, lab, st, _ = cv2.connectedComponentsWithStats(((d < -0.10) & propre[a:b] & ~feu).astype("u1"), connectivity=8)
        L = np.hypot(st[:, 2], st[:, 3])
        k = (L > 38) & (st[:, 4] / np.maximum(L, 1) < 9)
        k[0] = False
        fis = np.where(k[lab], np.clip(-d * 3.2, 0, 0.75), 0)
        g = cv2.resize(cv2.blur(cv2.resize(fin, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA), (31, 31)), fin.shape[::-1])
        n, lab, st, _ = cv2.connectedComponentsWithStats(((fin - g > 0.42) & propre[a:b] & ouest[a:b] & ~feu).astype("u1"), connectivity=8)
        k = st[:, 4] > 250
        k[0] = False
        blanc = np.clip(cv2.GaussianBlur(k[lab].astype("f4"), (0, 0), 0.8), 0, 1)
        clair = cv2.dilate((fin - g > 0.25).astype("u1"), np.ones((7, 7), "u1")) > 0
        c = np.where(blanc[..., None] > 0.2, np.array([0.31, 0.35, 0.37]) * np.clip(v.mean(-1) / 0.36, 0.6, 1.15)[..., None], 0.03)
        al = np.maximum(fis, blanc)
        c, al = np.where(plaques[a:b, :, None], v, c), np.where(plaques[a:b], 1, al)
        t = slice(q.start - a, q.stop - a)
        out[q] = np.dstack([srgb(c), (al * 255).astype("u1")])[t]
        propre[q] &= ~(feu | clair | (al > 0.1))[t]
    del out, plaques, ouest
    np.save(S / "teinte.npy", _flou(im, propre, 15))
    # La toile ne sert plus sous l'enrobé, sauf au bord des caniveaux et des bordures.


def releve_paves(im, m):
    """Teinte des pavés à plus de 25 cm, joints compris, sans feuilles ni marquages -> teinte_paves.npy (1/8)."""
    h, w = m.shape
    propre = np.isin(m, PAVES) & ~masque(unary_union(marques_polys() + [caniveaux(0.06)] + [Polygon(q).buffer(0.05) for q in PODO] + [LineString(lisse(l)).buffer(0.24) for l in (ILOT, EST, OUEST, NORD)]), C0[0], C0[3], w, h, TX)
    for q in par_bandes(h, 512):
        a, b = max(0, q.start - 80), min(h, q.stop + 80)
        propre[q] &= ~(cv2.dilate(feuilles_masque(im[a:b].astype("f4")).astype("u1"), np.ones((7, 7), "u1")) > 0)[q.start - a:q.stop - a]
    np.save(S / "teinte_paves.npy", _flou(im, propre, 26))
    # Bordures : teinte tous les 10 cm environ, prise au milieu de la pierre.
    t = zones()["trottoir"]
    propre = masque(t.buffer(-0.05).difference(t.buffer(-0.15)), C0[0], C0[3], w, h, TX)
    np.save(S / "teinte_pierre.npy", _flou(im, propre, 11))


# Correction de clarté et de teinte (BVR) mesurée dans le site contre les photos, façades à la même exposition.
VIRE = {"teinte.npy": (0.60, 0.695, 0.69), "teinte_paves.npy": (0.74, 0.85, 0.84), "teinte_pierre.npy": (0.62, 0.72, 0.71)}


def teinte(x, y, clair=CLARTE[ENROBE], source="teinte.npy"):
    """Couleur moyenne du sol (linéaire, BGR), de la photo près de la rue, unie avec de grandes taches au loin."""
    from scipy.ndimage import map_coordinates

    t = np.load(S / source)
    i, j = (x - C0[0]) * TX / 8 - 0.5, (C0[3] - y) * TX / 8 - 0.5
    a = np.stack([map_coordinates(t[..., k], [j, i], order=1, mode="nearest") for k in range(3)], -1)
    g = bruit(256, 256, 9, 4)
    n = map_coordinates(g, [np.mod(y * 1.3, 255), np.mod(x * 1.3, 255)], order=1)
    b = np.reshape(clair, (-1, 1)) * (0.86 + 0.28 * n)[:, None] * np.array([0.84, 1.0, 1.11])
    d = np.clip(np.minimum.reduce([x - C0[0], C0[2] - x, y - C0[1], C0[3] - y]) / 5, 0, 1)[:, None]
    # Usure et taches de quelques décimètres à deux mètres, moyenne nulle : leur place est inventée.
    t = map_coordinates(bruit(256, 256, 5, 3, ), [np.mod(y * 1.9 + 0.6 * x, 255), np.mod(x * 1.9, 255)], order=1) - 0.5
    return (a * d + b * (1 - d)) * np.exp((0.34 if source == "teinte.npy" else 0.16) * t)[:, None] * np.array(VIRE[source])


def _erable(c, ton, rng):
    """Feuille d'érable argenté dessinée : cinq lobes étroits et dentés, nervures claires. -> BGRA linéaire, c x c."""
    k = 4
    n = c * k
    a = np.zeros((n, n), "u1")
    v = np.zeros((n, n), "u1")
    o = np.array([0.5, 0.60]) * n
    R_ = 0.52 * n
    prof = [(0, 0.09), (0.22, 0.075), (0.42, 0.155), (0.47, 0.10), (0.62, 0.135), (0.67, 0.07), (0.82, 0.075), (0.86, 0.035), (1, 0)]
    for ang, lo in ((0, 1.0), (47, 0.92), (-47, 0.92), (103, 0.56), (-103, 0.56)):
        t = math.radians(ang + rng.uniform(-6, 6))
        lo *= rng.uniform(0.9, 1.05)
        u, w = np.array([math.sin(t), -math.cos(t)]), np.array([math.cos(t), math.sin(t)])
        g = [o + u * R_ * lo * s_ + w * R_ * l_ * rng.uniform(0.85, 1.15) for s_, l_ in prof]
        d = [o + u * R_ * lo * s_ - w * R_ * l_ * rng.uniform(0.85, 1.15) for s_, l_ in prof[::-1]]
        cv2.fillPoly(a, [np.int32(g + d)], 255)
        cv2.line(v, tuple(np.int32(o)), tuple(np.int32(o + u * R_ * lo * 0.9)), 255, max(1, k * c // 128))
    cv2.line(a, tuple(np.int32(o)), tuple(np.int32(o + [rng.uniform(-0.12, 0.12) * n, 0.36 * n])), 255, max(2, round(c * k / 46)))
    M = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-20, 20), 1)
    M[0, :2] *= rng.uniform(0.7, 1.0)  # feuille un peu repliée
    M[0, 2] += n / 2 * (1 - np.linalg.norm(M[0, :2]))
    a, v = (cv2.resize(cv2.warpAffine(q, M, (n, n)), (c, c), interpolation=cv2.INTER_AREA).astype("f4") / 255 for q in (a, v))
    b = cv2.resize(rng.random((9, 9)).astype("f4"), (c, c), interpolation=cv2.INTER_CUBIC)
    coeur = np.clip(cv2.GaussianBlur(a, (0, 0), c / 30) * 1.6 - 0.6, 0, 1)
    f = (0.62 + 0.55 * b) * (0.62 + 0.38 * coeur) * (1 + 0.45 * v)
    return np.dstack([np.asarray(ton, "f4") * f[..., None], a]).astype("f4")


TONS = [(0.15, 0.29, 0.41), (0.13, 0.24, 0.37), (0.17, 0.27, 0.40), (0.10, 0.19, 0.30), (0.21, 0.30, 0.34), (0.18, 0.27, 0.32), (0.05, 0.10, 0.17), (0.07, 0.12, 0.19),
        (0.05, 0.33, 0.47), (0.06, 0.28, 0.44), (0.07, 0.30, 0.33), (0.04, 0.21, 0.42), (0.06, 0.05, 0.25), (0.08, 0.07, 0.31), (0.12, 0.13, 0.36), (0.05, 0.05, 0.16)]


@lru_cache(1)
def cases_feuilles():
    r = np.random.default_rng(21)
    return [_erable(128, t, r) for t in TONS]


def _pose(fond, f, x, y, cote, angle, ombre=0.35):
    """Pose une feuille sur une image BGRA (alpha cumulé)."""
    c = f.shape[0]
    n = int(cote * 0.75) + 3
    a, b = int(x) - n, int(y) - n
    if a < 0 or b < 0 or a + 2 * n > fond.shape[1] or b + 2 * n > fond.shape[0]:
        return
    M = cv2.getRotationMatrix2D((c / 2, c / 2), angle, cote / c)
    M[:, 2] += (n + x % 1 - c / 2, n + y % 1 - c / 2)
    f = cv2.warpAffine(f, M, (2 * n, 2 * n), flags=cv2.INTER_AREA)
    s = slice(b, b + 2 * n), slice(a, a + 2 * n)
    al = f[..., 3:]
    fond[s][..., :3] = fond[s][..., :3] * (1 - ombre * cv2.GaussianBlur(al, (0, 0), 3)[..., None]) * (1 - al) + f[..., :3] * al
    fond[s][..., 3:] = np.maximum(fond[s][..., 3:], al)


@lru_cache(1)
def planche_nature():
    """Planche 1024 x 1024 : 16 feuilles (128 px), 8 tas de feuilles (256 px, 32 cm), 4 herbes et mousse (256 px). BGRA linéaire."""
    r = np.random.default_rng(22)
    P = np.zeros((1024, 1024, 4), "f4")
    P[..., :3] = (0.10, 0.18, 0.24)
    C = cases_feuilles()
    for k, f in enumerate(C):
        j, i = k // 8 * 128, k % 8 * 128
        a = f[..., 3:]
        P[j:j + 128, i:i + 128] = np.dstack([f[..., :3] + (1 - np.clip(a * 4, 0, 1)) * np.asarray(TONS[k]) * 0.7, a])
    for k in range(8):
        t = np.zeros((256, 256, 4), "f4")
        t[..., :3] = (0.09, 0.16, 0.22)
        ch = CASES_F["rouge"] * 2 + CASES_F["sec"][:4] if k > 5 else CASES_F["sec"] * 2 + CASES_F["jaune"] + [12, 14]
        if k in (4, 5):  # feuilles éparses : 60 cm de côté
            for i in range(9):
                f = C[r.choice(CASES_F["sec"][:4] + CASES_F["jaune"] * 2 + [14])] * [*[r.uniform(0.95, 1.5)] * 3, 1]
                _pose(t, f, *r.uniform(28, 228, 2), r.uniform(26, 42), r.uniform(0, 360), 0.10)
        for _ in range(0 if k in (4, 5) else 38):
            x, y = np.clip(r.normal(128, 58, 2), 60, 196)
            _pose(t, C[r.choice(ch)] * [*[r.uniform(0.6, 1.1)] * 3, 1], x, y, r.uniform(52, 82), r.uniform(0, 360), 0.10)
        P[256 + k // 4 * 256:512 + k // 4 * 256, k % 4 * 256:k % 4 * 256 + 256] = t
    vert = lambda: np.array([0.035, 0.15, 0.095]) * r.uniform(0.55, 1.5) * np.array([1, 1, r.uniform(0.8, 1.5)])
    for k in range(4):
        n = 1024
        t, a = np.zeros((n, n, 3), "f4") + np.array([0.03, 0.12, 0.08], "f4"), np.zeros((n, n), "u1")
        if k < 2:  # touffes vues de côté
            for _ in range(46 if k == 0 else 26):
                x0, h, p = r.normal(512, 120), r.uniform(0.35, 0.95) * n, r.normal(0, 230)
                s = np.linspace(0, 1, 12)
                x, y = x0 + p * s**1.8, n - 4 - h * (s - 0.25 * s**3 * abs(p) / 230)
                l = (20 if k == 0 else 34) * (1 - s) ** 0.7 + 3
                q = np.int32(np.r_[np.c_[x - l / 2, y], np.c_[x + l / 2, y][::-1]])
                cv2.fillPoly(t, [q], tuple(map(float, vert()))), cv2.fillPoly(a, [q], 255)
        elif k == 2:  # rosette vue de dessus
            for i in range(17):
                t0, L_ = r.uniform(0, 2 * math.pi), r.uniform(0.25, 0.46) * n
                u, w = np.array([math.cos(t0), math.sin(t0)]), np.array([-math.sin(t0), math.cos(t0)])
                pr = [(0, 8), (0.3, 26), (0.45, 58), (0.52, 34), (0.68, 66), (0.76, 40), (0.9, 40), (1, 4)]
                q = np.int32([512 + u * L_ * s_ + w * l_ for s_, l_ in pr] + [512 + u * L_ * s_ - w * l_ for s_, l_ in pr[::-1]])
                c = vert()
                cv2.fillPoly(t, [q], tuple(map(float, c))), cv2.fillPoly(a, [q], 255)
                cv2.line(t, (512, 512), tuple(np.int32(512 + u * L_ * 0.9)), tuple(map(float, c * 1.7)), 6)
        else:  # mousse
            b = bruit(n, n, 26, 5) * 0.6 + bruit(n, n, 90, 6) * 0.7
            y, x = np.mgrid[0:n, 0:n] / n - 0.5
            a = ((b - 1.5 * (x**2 * 1.0 + y**2 * 6.0)) > 0.56).astype("u1") * 255
            t = np.array([0.028, 0.075, 0.066], "f4") * (0.4 + 1.1 * bruit(n, n, 12, 7))[..., None]
        j = 768, k * 256
        P[j[0]:, j[1]:j[1] + 256] = np.dstack([cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA), cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA).astype("f4") / 255])
    return P


TAPIS = 1.28  # côté d'une case de tapis de feuilles, m


def planche_tapis():
    """Planche 1024 x 1024 : quatre cases de 512 px qui se raccordent entre elles : rouge dense, rouge clairsemé, brun dense, brun clairsemé."""
    P = np.zeros((1024, 1024, 4), "f4")
    C, n, m = cases_feuilles(), 512, 64
    for k in range(4):
        r = np.random.default_rng(40 + k // 2)
        ch = CASES_F["rouge"] * 4 + CASES_F["sec"][:4] + [6, 7, 11] if k < 2 else CASES_F["sec"][:4] * 2 + [6, 7, 11, 11, 11, 9, 4]
        tire = lambda q: np.c_[r.uniform(0, n, (q, 2)), r.choice(ch, q), r.uniform(31, 52, q), r.uniform(0, 360, q), r.uniform(0.55, 1.15, q)]
        S = tire((900, 1100)[k // 2])
        bord = np.minimum(S[:, :2], n - S[:, :2]).min(1) < 34
        r = np.random.default_rng(50 + k)
        S = np.vstack([(lambda q: q[np.minimum(q[:, :2], n - q[:, :2]).min(1) >= 34])(tire((1250, 420, 2000, 700)[k])), S[bord]])  # les feuilles du bord sont communes
        t = np.zeros((n + 2 * m, n + 2 * m, 4), "f4")
        for x, y, c, cote, a, e in S:
            v = (x * 7.3 + y * 3.1) % 1  # rouge plus ou moins passé : chaque feuille vire à sa façon vers le brun
            f = C[int(c)] * ([(0.42 + 0.35 * v) * e, (0.70 + 0.55 * v) * e, (0.66 - 0.16 * v) * e, 1] if k < 2 and c >= 12 else [0.8 * e, 0.8 * e, 0.8 * e, 1] if k < 2 else [e, e, e, 1])
            for dx in (-n, 0, n):
                for dy in (-n, 0, n):
                    if 30 < x + dx + m < n + 2 * m - 30 and 30 < y + dy + m < n + 2 * m - 30:
                        _pose(t, f, x + dx + m, y + dy + m, cote, a, 0.30)
        # Le vide prend la couleur moyenne des feuilles, tirée vers le brun : de loin, les images réduites ne virent pas au rose.
        v = t[..., 3:]
        q = (t[..., :3] * v).sum((0, 1)) / v.sum()
        t[..., :3] = t[..., :3] * v + (0.7 * q + 0.3 * q.mean() * np.array([0.6, 0.95, 1.45], "f4")) * (1 - v)
        print(f"  tapis {k} : couvert {v.mean():.2f}, moyenne BVR {q.round(3)}", flush=True)
        P[k // 2 * n:k // 2 * n + n, k % 2 * n:k % 2 * n + n] = t[m:m + n, m:m + n]
    return P


def tapis_feuilles(M):
    """Tapis de feuilles à plat : rouge sous l'érable et contre le collecteur, brun au pied des bordures et au stationnement des vélos."""
    Z = zones()
    terre, haut, rue = unary_union([Polygon(t).buffer(0.02) for t in TERRES]), Z["trottoir"], box(36, 85, 80, 158)
    fil = haut.boundary.intersection(rue)
    pied = fil.buffer(0.24).difference(haut)
    tas = Polygon([(46.0, 128.8), (46.95, 128.6), (47.3, 127.4), (46.9, 126.2), (46.2, 124.6), (44.4, 123.2), (43.7, 122.0), (43.5, 124.5), (43.9, 126.3), (45.4, 127.9)]).buffer(0.1)
    erable = Point(46.8, 125.6)
    r = np.random.default_rng(5)

    def flou_(g, a):  # contour irrégulier, sans ligne droite
        p = np.asarray(g.segmentize(0.35).exterior.coords)[:-1, :2]
        return Polygon(p + r.normal(0, a / 2, p.shape)).buffer(0)

    velo = Polygon([(46.9, 138.2), (48.6, 137.4), (49.7, 145.9), (48.2, 146.0), (47.2, 144.8)])
    b = bruit(64, 64, 3, 9)
    L = [("bas", 0, flou_(tas.buffer(-0.35), 0.25)), ("haut", 0, flou_(erable.buffer(4.6), 0.35).intersection(Z["ilot"])), ("haut", 1, Z["ilot"].intersection(erable.buffer(7.0))), ("bas", 1, tas.buffer(0.7).union(pied.intersection(erable.buffer(8.5)))),
         ("bas", 2, flou_(velo.buffer(-0.25), 0.3).union(pied.intersection(box(43, 146, 53, 157)))), ("bas", 3, flou_(velo.buffer(0.3), 0.35).union(pied))]
    pris = dict(bas=haut, haut=terre)
    V, N, T, F, k = [], [], [], [], 0
    for niv, sorte, g in L:
        g = g.difference(pris[niv]).intersection(rue).difference(Z["bati"])
        pris[niv] = pris[niv].union(g)
        z = z_trottoir if niv == "haut" else z_route
        x0, y0, x1, y1 = g.bounds
        c = TAPIS / 2
        for i in range(math.floor(x0 / c), math.ceil(x1 / c)):
            for j in range(math.floor(y0 / c), math.ceil(y1 / c)):
                q = g.intersection(box(i * c, j * c, i * c + c, j * c + c))
                if q.area < 0.003:
                    continue
                s_ = sorte
                if sorte == 0 and b[j // 2 % 64, i // 2 % 64] < 0.5 or sorte == 3 and b[j // 2 % 64, i // 2 % 64] > 0.62:
                    s_ ^= 1  # densité changeante d'une case à l'autre
                for m in getattr(q.simplify(0.02), "geoms", [q.simplify(0.02)]):
                    if m.geom_type != "Polygon" or m.area < 0.002:
                        continue
                    for w in shapely.constrained_delaunay_triangles(m).geoms:
                        p = np.asarray(w.exterior.coords)[:3, :2]
                        a = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])
                        if abs(a) < 1e-5:
                            continue
                        p = p if a > 0 else p[::-1]
                        u = np.clip((p - [i // 2 * TAPIS, j // 2 * TAPIS]) / TAPIS, 0.002, 0.998)
                        V.append(np.c_[p, z(*p.T) + 0.009]), N.append(pente(z, *p.T)), F.append([k, k + 1, k + 2])
                        T.append(np.c_[(s_ % 2 + u[:, 0]) / 2, (s_ // 2 + 1 - u[:, 1]) / 2])
                        k += 3
    M("decalque_tapis").ajoute(np.vstack(V), np.vstack(N), np.vstack(T), np.array(F))
    print("tapis de feuilles :", len(F), "triangles", flush=True)


CASES_F = dict(sec=[0, 1, 2, 3, 4, 5, 6, 7], jaune=[8, 9, 10, 11, 4], rouge=[12, 13, 14, 15])


@lru_cache(1)
def semis():
    """Feuilles posées à la main là où la photo montre un tapis : [x, y, taille, case]. Densités par m²."""
    rng = np.random.default_rng(12)
    out = []

    def seme(g, d, tons, a=0.06, b=0.11):
        for g in getattr(g, "geoms", [g]):
            if g.is_empty or g.geom_type != "Polygon":
                continue
            x0, y0, x1, y1 = g.bounds
            p = rng.uniform((x0, y0), (x1, y1), (rng.poisson(d * (x1 - x0) * (y1 - y0)), 2))
            p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])]
            c = np.concatenate([CASES_F[t] for t in tons])
            out.append(np.c_[p, rng.uniform(a, b, len(p)), rng.choice(c, len(p))])

    Z = zones()
    vue_ = box(38, 84, 80, 158)
    ligne = lambda l, r: LineString(lisse(l)).buffer(r)
    park = polys()[3][1]
    est, ilot = ligne(EST, 0.30).difference(Z["est"]).intersection(vue_), ligne(ILOT, 0.30).difference(Z["ilot"]).intersection(vue_)
    seme(caniveaux(0.05), 60, ["sec"], 0.015, 0.05)
    seme(est, 60, ["sec", "sec", "jaune"], 0.02, 0.07)
    seme(ilot, 60, ["sec", "sec", "jaune"], 0.02, 0.07)
    seme(ligne(EST, 0.7).difference(Z["est"]).intersection(vue_), 9, ["sec", "jaune"])
    seme(park.intersection(ligne(ILOT, 2.2)), 22, ["sec", "sec", "jaune"])
    seme(park, 5, ["sec", "jaune"])
    velo = Polygon([(46.9, 138.2), (48.6, 137.4), (49.7, 145.9), (48.2, 146.0), (47.2, 144.8)])
    seme(velo, 230, ["sec", "sec", "sec", "jaune", "rouge"])
    seme(velo.buffer(0.7), 25, ["sec", "jaune"])
    rouge = Polygon([(44.6, 123.8), (46.3, 126.0), (47.6, 127.6), (46.3, 128.8), (44.9, 127.0)])
    seme(rouge, 120, ["rouge", "rouge", "sec"], 0.05, 0.09)
    seme(rouge.buffer(1.2), 25, ["rouge", "sec"], 0.05, 0.09)
    seme(Z["ilot"].intersection(box(44, 120.5, 55.3, 129)), 22, ["rouge", "rouge", "sec"], 0.05, 0.09)
    for t in TERRES[:5]:
        seme(Polygon(t).buffer(-0.1), 10, ["sec", "jaune"])
    return np.vstack(out)


def tapis(im, m):
    """Feuilles à plat fondues dans les pavés et les caniveaux, avec une petite ombre. L'enrobé a ses propres cartes."""
    C = cases_feuilles()
    rng = np.random.default_rng(13)
    P = semis()
    P = P[~shapely.contains_xy(zones()["bati"], P[:, 0], P[:, 1])]
    for x, y, t, k in P[rng.permutation(len(P))]:
        i, j = (x - C0[0]) * TX, (C0[3] - y) * TX
        n = max(4, int(t * TX * 0.75) + 2)
        a, b = int(i) - n, int(j) - n
        if a < 0 or b < 0 or a + 2 * n > im.shape[1] or b + 2 * n > im.shape[0]:
            continue
        f = cv2.resize(C[int(k)], (24, 24), interpolation=cv2.INTER_AREA)
        M = cv2.getRotationMatrix2D((12, 12), rng.uniform(0, 360), t * TX / 24)
        M[:, 2] += (n + i % 1 - 12, n + j % 1 - 12)
        f = cv2.warpAffine(f, M, (2 * n, 2 * n), flags=cv2.INTER_LINEAR)
        o = 1 - 0.35 * cv2.GaussianBlur(f[..., 3:], (0, 0), 1.2)[..., None]
        s = slice(b, b + 2 * n), slice(a, a + 2 * n)
        im[s] = im[s].astype("f4") * o * (1 - f[..., 3:]) + f[..., :3] * f[..., 3:] * rng.uniform(0.6, 1.1)


def textures():
    """Teintes relevées, puis toile nettoyée où l'on place les feuilles mortes. -> base.npy (demi-flottants), carte.npy."""
    im, m = base()
    w, h = toile()
    releve_enrobe(im, m)
    releve_paves(im, m)
    vers = lambda p: (np.asarray(p) - (C0[0], C0[3])) * (TX, -TX)
    # Joint des caniveaux : sable sombre et mousse.
    j = masque(caniveaux(0.01), C0[0], C0[3], w, h, TX)
    j &= cv2.resize(bruit(h // 2, w // 2, 5, 9), (w, h)) + masque(caniveaux(-0.02), C0[0], C0[3], w, h, TX) * 1.0 > 0.5  # bord rongé
    y, x = np.where(j)
    b = bruit(h // 4 + 1, w // 4 + 1, 9, 2)[y // 4, x // 4][:, None]
    im[y, x] = (np.array([0.040, 0.066, 0.082]) * (1 - b) + np.array([0.028, 0.080, 0.068]) * b) * np.random.default_rng(0).uniform(0.7, 1.3, (len(y), 1))
    gran = granit()
    K = 4
    for n, (c, t) in enumerate(paves_caniveau()):
        q = vers(c)
        a, z = np.floor(q.min(0)).astype(int) - 1, np.ceil(q.max(0)).astype(int) + 2
        g = np.zeros((*((z - a)[::-1] * K),), "u1")
        cv2.fillPoly(g, [np.round((q - a) * K * 16).astype("i4")], 255, cv2.LINE_AA, 4)
        g = cv2.GaussianBlur(g, (0, 0), 7)
        g = cv2.resize(np.clip((g.astype("f4") / 255 - 0.42) / 0.2, 0, 1), tuple(int(v) for v in z - a), interpolation=cv2.INTER_AREA)[..., None]
        r = (n * 37) % 300, (n * 91) % 300
        tex = gran[r[0]:r[0] + g.shape[0], r[1]:r[1] + g.shape[1]][..., None]
        s = slice(a[1], z[1]), slice(a[0], z[0])
        im[s] = im[s].astype("f4") * (1 - g) + t * (0.4 + 0.6 * tex) * g
    # Grain : la photo est molle loin des caméras ; on y ajoute le grain de l'enrobé scanné, à l'échelle vraie.
    g = LUT[scan("Asphalt031/*_Color.jpg", 256)].mean(-1)  # 2,5 m
    g = np.log(g + 0.02) - cv2.GaussianBlur(np.log(np.tile(g, (3, 3)) + 0.02), (0, 0), 1.6)[256:512, 256:512]
    g = g / g.std()
    mou = 0.6 * bruit(h // 4 + 1, w // 4 + 1, 55, 14) + 0.4 * bruit(h // 4 + 1, w // 4 + 1, 14, 15)
    pierre = masque(unary_union([caniveaux(0.05)] + [LineString(lisse(l)).buffer(0.21) for l in (ILOT, EST, OUEST, NORD)]), C0[0], C0[3], w, h, TX)
    for q in par_bandes(h, 512):
        v = im[q].astype("f4")
        lum = np.log(v.mean(-1) + 0.004)
        hp = lum - cv2.GaussianBlur(lum, (0, 0), 1.6)
        loc = np.sqrt(cv2.resize(cv2.blur(cv2.resize(hp**2, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (25, 25)), hp.shape[::-1], interpolation=cv2.INTER_LINEAR))
        yy, xx = np.mgrid[q, 0:w]
        n = g[yy % 256, xx % 256] * 0.6 + g[(yy * 7 // 9 + xx * 5 // 9) % 256, (xx * 7 // 9 - yy * 5 // 9) % 256] * 0.6
        n = n * np.sqrt(np.clip(np.where(np.isin(m[q], (ENROBE, TROT_SA)), 0.30, 0.12) ** 2 - loc**2, 0, 1))
        im[q] = v * np.exp(n[..., None] * np.array([0.75, 1.0, 1.15], "f4"))  # gravillons clairs plus chauds
        pv = np.isin(m[q], PAVES) & ~pierre[q]  # joints des pavés : la projection les a adoucis
        v = im[q].astype("f4")
        d = np.log(v.mean(-1) + 0.004)
        d = cv2.GaussianBlur(d, (0, 0), 0.7) - cv2.GaussianBlur(d, (0, 0), 7)
        v *= np.exp(np.where(pv, np.clip(d, -0.5, 0.12) * 0.6, 0))[..., None]
        flou = cv2.resize(cv2.blur(cv2.resize(v, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (21, 21)), v.shape[1::-1])
        n_, lab, st, _ = cv2.connectedComponentsWithStats(((cv2.GaussianBlur(v, (0, 0), 1.2).mean(-1) > 1.22 * flou.mean(-1)) & pv).astype("u1"))
        pale = ((st[:, 4] > 8) & (st[:, 4] < 420) & (np.arange(n_) > 0))[lab]
        feu = cv2.GaussianBlur((cv2.dilate((feuilles_masque(v) | pale).astype("u1"), np.ones((5, 5), "u1")) * pv).astype("f4"), (0, 0), 1)[..., None]
        v = v * (1 - feu) + flou * 0.92 * np.exp(np.clip(d, -0.3, 0.05))[..., None] * feu
        mousse = np.where(pv, np.clip(-d * 5 - 0.25, 0, 1) * np.clip((mou[q.start // 4:-(-q.stop // 4)].repeat(4, 0)[:q.stop - q.start].repeat(4, 1)[:, :w] - 0.42) * 5, 0, 1), 0)[..., None] * 0.7
        im[q] = v * (1 - mousse) + v.mean(-1, keepdims=True) * np.array([0.45, 1.25, 0.95]) * mousse
    tapis(im, m)
    np.save(S / "base.npy", im)
    np.save(S / "carte.npy", m)


# ---------------------------------------------------------------- maillages
TUILES = [(58.0, 84.0, 83.0, 104.0), (47.0, 104.0, 80.0, 122.0), (36.0, 122.0, 66.0, 140.0), (35.0, 140.0, 61.0, 159.0), (61.0, 150.0, 81.0, 159.0)]


GRAIN, CLAIR = 2.1, 0.24  # enrobé scanné : côté de la dalle (m), albédo moyen de l'image ; la teinte vient des sommets


# Appareils relevés sur la vue de dessus. Dalle carrée répétée : (côté m, pixels, largeur du pavé, longueur).
APPAREILS = dict(vannerie=(4.5, 2048, 0.125, 0.25), chevron=(4.5, 2048, 0.125, 0.25), droit=(2.4, 1024, 0.24, 0.24), long=(2.46, 1024, 0.205, 0.41))
ONDE = 0.0055  # flèche des bords ondulés, m
# Calage sur les joints vus : appareil, angle (degrés depuis l'est), échelle, origine, miroir.
POSE = {"parking_est": ("vannerie", 108.95, 0.2524 / 0.25, (59.097, 129.498), 1), "parking_ouest": ("vannerie", 49.0, 1.0, (55.758, 120.436), -1),
        "trottoir_est": ("chevron", 62.65, 0.2532 / 0.25, (61.362, 129.733), -1), "nez": ("chevron", 36.0, 0.252 / 0.25, (51.261, 125.441), -1), "trottoir_sud": ("chevron", 36.0, 0.255 / 0.25, (63.964, 99.327), -1),
        "place": ("droit", 2.0, 1.0, (46.095, 156.519), 1), "allee": ("droit", 24.4, 0.163 / 0.24, (71.506, 100.531), 1), "allee_brune": ("droit", 24.4, 0.10 / 0.24, (71.506, 100.531), 1),
        "trottoir_nord": ("long", 1.0, 1.0, (57.298, 152.530), 1), "trottoir_place": ("long", 54.0, 0.2 / 0.205, (40.377, 150.547), 1), "piste": ("long", 54.0, 0.2 / 0.205, (40.377, 150.547), 1)}
# Bandes brunes de l'allée : milieu au repère (72.5, 101.5) tourné de 22 degrés, pente, largeur.
BANDES_ALLEE = [(-3.12, -0.028, 0.18), (-2.07, -0.044, 0.23), (-0.83, -0.042, 0.30), (0.14, -0.035, 0.36), (1.93, 0.0, 0.46)]


def dalle(nom):
    """Dalle de pavés dessinée au vrai format : couleur (linéaire, moyenne CLAIR), normale, occlusion et rugosité."""
    from scipy.ndimage import gaussian_filter

    cote, N, lar, lon = APPAREILS[nom]
    px = N / cote
    rng = np.random.default_rng(dict(vannerie=21, chevron=22, droit=23, long=24)[nom])
    doux = lambda s: (lambda v: v / v.std())(gaussian_filter(rng.normal(0, 1, (N, N)).astype("f4"), s, mode="wrap"))
    x, y = np.meshgrid((np.arange(N, dtype="f4") + 0.5) / px, cote - (np.arange(N, dtype="f4") + 0.5) / px)
    if nom in ("vannerie", "chevron"):
        g = 1 if nom == "chevron" else -1
        x, y = x - ONDE * np.sin(2 * np.pi * y / lon), y - g * ONDE * np.sin(2 * np.pi * x / lon)
        i, j = np.floor(x / lar).astype(int), np.floor(y / lar).astype(int)
        if nom == "vannerie":  # carrés de deux pavés, tournés un sur deux
            debout = (i // 2 + j // 2) % 2 == 1
            a, b = np.where(debout, i, i // 2 * 2), np.where(debout, j // 2 * 2, j)
        else:  # chevron à angle droit
            k = (i - j) % 4
            debout = k > 1
            a, b = i - (k == 1), j - (k == 2)
        hx, hy = np.where(debout, lar, lon) / 2, np.where(debout, lon, lar) / 2
        cx, cy, n = a * lar + hx, b * lar + hy, round(cote / lar)
    else:
        a = np.floor(x / lar).astype(int)
        d = (a % 2) * lon / 2
        b = np.floor((y - d) / lon).astype(int)
        hx, hy = np.full_like(x, lar / 2), np.full_like(x, lon / 2)
        cx, cy, n = (a + 0.5) * lar, (b + 0.5) * lon + d, round(cote / lar)
    q = (a % n) + n * (b % round(cote / (lar if nom in ("vannerie", "chevron") else lon)))
    K = int(q.max()) + 1
    tire = lambda s: rng.normal(0, s, K).astype("f4")
    # Chaque pavé : petit décalage, rotation, enfoncement, pente et teinte propres.
    u, v, r = x - cx + tire(0.0011)[q], y - cy + tire(0.0011)[q], tire(0.007)[q]
    u, v = u - r * v, v + r * u
    haut = tire(0.0009)
    bas = rng.random(K) < 0.05
    haut[bas] -= rng.uniform(0.003, 0.006, bas.sum())
    ton = np.exp(np.clip(tire(0.065), -0.15, 0.15))
    neuf = rng.random(K) < 0.018
    ton[neuf] *= 1.13
    chaud = tire(0.013)
    ray, joint = 0.006, 0.0018
    qx, qy = np.abs(u) - hx + joint + ray, np.abs(v) - hy + joint + ray
    d = ray - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0)
    # Bord usé, puis éclats : seulement sur certains pavés.
    d += 0.0006 * doux(2.2) - 0.0008
    # Joints plus ou moins pleins de sable, serrés par endroits : l'appareil se devine sans dessiner une grille.
    serre = np.clip(0.5 + 0.55 * doux(px * 0.045) + 0.35 * doux(px * 0.2), 0, 1)
    d += 0.0011 * serre
    eclat = np.clip(doux(5.5) - 1.5, 0, 1.5) * np.clip(1.4 - d / 0.014, 0, 1) * (rng.random(K) < 0.30)[q]
    d -= eclat * 0.013
    plein = np.clip(d / 0.0024 + 0.5, 0, 1)
    arete = np.clip(1 - d / 0.007, 0, 1) ** 2
    # Grain : béton à gravillons fins, décalé d'un pavé à l'autre.
    g = np.log(LUT[scan("Asphalt031/*_Color.jpg", 1024)].mean(-1) + 0.03)
    g = g - gaussian_filter(g, 9, mode="wrap")
    g = np.clip(g / g.std(), -2.2, 2.4)
    yy, xx = np.mgrid[0:N, 0:N]
    o1, o2 = rng.integers(0, 1024, K)[q], rng.integers(0, 1024, K)[q]
    g = g[(yy + o1) % 1024, (xx + o2) % 1024].astype("f4")
    tache = doux(px * 0.10)
    sable = doux(1.3)
    mousse = np.clip(doux(px * 0.16) * 0.6 + 0.35 * doux(px * 0.03) + 0.25, 0, 1)
    h = plein * (haut[q] + tire(0.008)[q] * u + tire(0.008)[q] * v - 0.0030 * arete + 0.00003 * g) + (1 - plein) * (-0.0065 + 0.0005 * sable + 0.002 * mousse)
    A, B, _ = gravillons(N, px, 2600, 0.0040, rng)
    A, B, g = (gaussian_filter(v, 0.9, mode="wrap") for v in (A, B, g))  # rien sous 2 mm : invisible, et l'image pèse un tiers de moins
    c = (ton[q] * np.exp(0.36 * g + 0.72 * A + 0.06 * tache) * (1 - 0.17 * (1 - 0.6 * serre) * np.exp(-np.maximum(d, 0) / 0.0055)))[..., None] * np.dstack([1 - chaud[q] - 0.012 * g - 0.6 * B, np.ones_like(g), 1 + chaud[q] + 0.012 * g + 0.5 * B])
    fond = (np.array([0.42, 0.50, 0.53]) * (1 - mousse[..., None]) + np.array([0.20, 0.42, 0.33]) * mousse[..., None]) * np.exp(0.22 * sable)[..., None]
    fond = fond * (1 + 0.45 * serre)[..., None]
    c = c * plein[..., None] + fond * (1 - plein[..., None])
    c = np.clip(c / c.mean((0, 1)) * CLAIR, 0, 1)
    creux = np.clip((gaussian_filter(h, 5, mode="wrap") - h) / 0.004, 0, 1)
    rug = np.clip(0.86 + 0.02 * tache + 0.08 * (1 - plein), 0.6, 0.98)
    m = 4
    nor = normale_de(np.pad(h, m, mode="wrap").astype("f4"), px / TX)[m:-m, m:-m]
    orm = cv2.resize(orm_de(255 * (1 - 0.65 * creux), 255 * rug), (512, 512), interpolation=cv2.INTER_AREA)
    return srgb(c.astype("f4")), nor, orm


PIERRE, CLAIR_P, JOINTS = 2.4, 0.42, (0.0, 1.13)  # dalle de granit : côté (m), albédo moyen, joints des bordures le long de u


def gravillons(n, px, densite, r0, rng):
    """Gravillons anguleux posés au hasard, dalle répétable de n pixels -> clarté (log), teinte, présence."""
    k = int(densite * (n / px) ** 2)
    P, r = rng.uniform(0, n, (k, 2)), np.clip(rng.lognormal(math.log(r0), 0.35, k), r0 * 0.6, r0 * 2) * px
    clair = rng.random(k) < 0.22
    t, te = np.where(clair, rng.uniform(0.5, 1.25, k), rng.normal(-0.1, 0.42, k)), rng.normal(0, 0.13, k) + np.where(clair, 0.07, 0)
    I = [np.zeros((n, n), "f4") for _ in range(3)]
    for i in np.argsort(r):
        a, R = np.sort(rng.uniform(0, 2 * math.pi, 7)), r[i] * rng.uniform(0.75, 1.1, 7)
        q = np.c_[np.cos(a) * R, np.sin(a) * R * rng.uniform(0.6, 1)] + P[i]
        for dx in (-n, 0, n):
            for dy in (-n, 0, n):
                if -20 < P[i, 0] + dx < n + 20 and -20 < P[i, 1] + dy < n + 20:
                    z = np.round((q + [dx, dy]) * 16).astype("i4")
                    for im, v in zip(I, (t[i], te[i], 1.0)):
                        cv2.fillPoly(im, [z], float(v), cv2.LINE_8, 4)
    return [cv2.GaussianBlur(np.pad(v, 4, mode="wrap"), (0, 0), 0.6)[4:-4, 4:-4] for v in I]


def dalle_enrobe():
    """Enrobé usé : liant et sable du relevé scanné, gravillons de 5 à 14 mm dont un sur cinq clair. Contraste réglé sur le grain des photos."""
    from scipy.ndimage import gaussian_filter

    N = 1024
    px, rng = N / GRAIN, np.random.default_rng(17)
    doux = lambda s: (lambda v: v / v.std())(gaussian_filter(rng.normal(0, 1, (N, N)).astype("f4"), s, mode="wrap"))
    g = np.log(LUT[scan("Asphalt031/*_Color.jpg", N)].mean(-1) + 0.02)
    g = g - gaussian_filter(g, 26, mode="wrap")
    g = np.clip(g / g.std(), -2.6, 2.4)
    A, B, M = gravillons(N, px, 5000, 0.0042, rng)
    c = np.exp(0.55 * g * (1 - 0.35 * M) + 1.45 * A * np.exp(0.15 * doux(px * 0.02)) - 0.10 * (1 - M) + 0.05 * doux(px * 0.012) + 0.06 * doux(px * 0.03))
    c = c[..., None] * np.exp(np.dstack([-B - 0.02 * g, 0 * B, 0.8 * B + 0.02 * g]))
    n = scan("Asphalt031/*_NormalGL.jpg", N).astype("f4") - 128
    n[..., 1:] += (normale_de(np.pad(0.0007 * gaussian_filter(M * (1 + 0.3 * A), 0.8, mode="wrap"), 4, mode="wrap").astype("f4"), px / TX)[4:-4, 4:-4].astype("f4") - 128)[..., 1:] * 0.6
    return srgb(np.clip(c / c.mean((0, 1)) * CLAIR, 0, 1).astype("f4")), np.clip(n + 128, 0, 255).astype("u1")


def dalle_pierre():
    """Granit : la bande du haut (24 cm) sert aux bordures, avec leurs joints ; le reste aux pavés de caniveau."""
    from scipy.ndimage import gaussian_filter

    N = 1024
    px = N / PIERRE
    rng = np.random.default_rng(31)
    doux = lambda s: (lambda v: v / v.std())(gaussian_filter(rng.normal(0, 1, (N, N)).astype("f4"), s, mode="wrap"))
    g = np.log(np.tile(LUT[scan("Granite002A/*_Color.jpg", 512)].mean(-1), (2, 2)) + 0.03)
    g = g - gaussian_filter(g, 7, mode="wrap")
    g = np.clip(g / g.std(), -2.5, 2.5) * 0.7 + 0.5 * doux(0.8)
    y, x = np.mgrid[0:N, 0:N].astype("f4") / px
    d = np.full((N, N), 1.0, "f4")
    for j in JOINTS:
        e = np.abs((x - j + PIERRE / 2) % PIERRE - PIERRE / 2 + 0.0012 * doux(9))
        d = np.where(y < 0.24, np.minimum(d, e), d)
    d = d - 0.0035 + 0.0007 * doux(2)
    plein = np.clip(d / 0.0024 + 0.5, 0, 1)
    ton = np.where((y < 0.24) & (x < JOINTS[1]), 0.95, 1.04)
    c = (ton * np.exp(0.17 * g + 0.07 * doux(px * 0.05)) * (1 - 0.25 * np.exp(-np.maximum(d, 0) / 0.006)))[..., None] * np.dstack([1 - 0.02 * g, np.ones_like(g), 1 + 0.02 * g])
    c = c * plein[..., None] + np.array([0.13, 0.25, 0.24]) * (1 - plein[..., None])
    h = 0.00022 * g + 0.0005 * doux(px * 0.012) - 0.005 * (1 - plein) - 0.002 * np.clip(1 - d / 0.008, 0, 1) ** 2
    nor = normale_de(np.pad(h, 4, mode="wrap").astype("f4"), px / TX)[4:-4, 4:-4]
    return srgb(np.clip(c / c.mean((0, 1)) * CLAIR_P, 0, 1).astype("f4")), nor, cv2.resize(orm_de(255 - 150 * (1 - plein), np.clip(204 + 8 * g, 120, 250)), (N // 2, N // 2), interpolation=cv2.INTER_AREA)


@lru_cache(1)
def zones_paves():
    """{niveau: [(pose, clarté, facteur de teinte RVB, polygone)]}, disjointes. « joint » : fond de sable des caniveaux."""
    P = dict(polys())
    est, ouest = [g for k, g in polys() if k == PARKING]
    a = math.radians(22)
    M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    allee = P[ALLEE].union(P[TROT_SE].intersection(box(60, 84, 74, 95)))
    brun = unary_union([Polygon([M @ (c + p * v + e * l / 2, v) + (72.5, 101.5) for v, e in ((-15, -1), (-15, 1), (11, 1), (11, -1))]) for c, p, l in BANDES_ALLEE]).intersection(allee)
    gris, parc = (1.0, 1.0, 1.0), (0.80, 0.80, 0.79)  # le stationnement est aussi sombre que la chaussée
    piste = Polygon([(35.5, 157.3), (37.2, 155.95), (38, 155.6), (39, 154.8), (40.2, 154.0), (41.3, 153.2), (42.2, 152.5), (42.73, 151.56), (42.87, 150.46), (42.79, 149.1), (42.57, 147.0), (41.15, 147.0), (41.5, 149.8), (41.45, 150.5), (41.25, 151.15), (40.64, 152.0), (39.5, 152.9), (38, 153.98), (36.9, 154.7), (35.5, 155.6)]).buffer(0)
    clair = unary_union([Polygon([(a, 147.4), (a + 0.43, 147.35), (b + 0.43, 150.45), (b, 150.5)]) for a, b in ((44.5, 44.9), (45.4, 45.88), (46.33, 46.76), (47.23, 47.62))])  # bandes du passage
    sombre = box(51.6, 144.6, 52.02, 153.9).union(box(57.4, 151.9, 57.85, 155.0))
    Z = dict(bas=[("joint", 0.0, gris, caniveaux(0.02).simplify(0.018)), ("parking_est", CLARTE[PARKING], parc, est), ("parking_ouest", CLARTE[PARKING], parc, ouest), ("place", CLARTE[PLACE], (1.42, 1.32, 1.26), clair.intersection(P[PLACE])), ("place", CLARTE[PLACE], gris, P[PLACE])],
             haut=[("allee_brune", CLARTE[ALLEE], (0.76, 0.69, 0.66), brun), ("allee", CLARTE[ALLEE], (1.06, 1.06, 1.06), allee), ("trottoir_sud", CLARTE[TROT_S], gris, P[TROT_S]), ("trottoir_est", CLARTE[TROT_SE], gris, P[TROT_SE]),
                   ("trottoir_est", CLARTE[TROT_N], gris, P[TROT_N].intersection(box(0, 0, 200, 142))), ("trottoir_nord", CLARTE[TROT_N], gris, P[TROT_N]), ("trottoir_est", CLARTE[TROT_E], gris, P[TROT_E]), ("nez", CLARTE[NEZ], gris, P[NEZ]),
                   ("piste", CLARTE[TROT_O], (0.60, 0.61, 0.64), piste.intersection(P[TROT_O])), ("trottoir_place", CLARTE[TROT_O], gris, P[TROT_O]), ("trottoir_nord", CLARTE[TROT_NN], (0.68, 0.68, 0.70), sombre.intersection(P[TROT_NN])), ("trottoir_nord", CLARTE[TROT_NN], gris, P[TROT_NN])])
    out = {}
    for niv, L in Z.items():
        pris = Polygon()
        out[niv] = []
        for n, k, f, g in L:
            out[niv].append((n, k, f, g.difference(pris)))
            pris = pris.union(g)
    return out


def range_paves(M, cle, niv, p, z, n, f, coupe_):
    """Range chaque triangle de pavés dans sa zone. Un triangle à cheval est recoupé dans son plan : la surface ne bouge pas."""
    Z = zones_paves()[niv]
    T = shapely.polygons(p[f])
    A = np.stack([shapely.area(shapely.intersection(g, T)) for *_, g in Z], 1)
    aire = shapely.area(T)
    A[A < 0.004 * aire[:, None]] = 0
    qui = A.argmax(1)
    rien = A.max(1) == 0
    if rien.any():
        c = shapely.points(p[f[rien]].mean(1))
        qui[rien] = np.stack([shapely.distance(g, c) for *_, g in Z], 1).argmin(1)
    sorte = np.unique([f"{q[0]}{q[2]}" for q in Z], return_inverse=True)[1]  # même pose et même facteur : inutile de couper
    mixte = np.array([coupe_ and len(set(sorte[a > 0])) > 1 for a in A])
    V, N, F, k = [np.c_[p, z]], [n], [[f[(qui == i) & ~mixte]] for i in range(len(Z))], len(p)
    for t in np.flatnonzero(mixte):
        a = p[f[t]]
        B = np.linalg.inv(np.vstack([a.T, np.ones(3)]))
        reste = T[t]
        for i in np.argsort(-A[t])[::-1]:  # les plus petits morceaux d'abord, le plus grand prend le reste
            if A[t, i] == 0:
                continue
            g = reste if i == qui[t] else reste.intersection(Z[i][3])
            reste = reste.difference(Z[i][3]) if i != qui[t] else reste
            for m in getattr(g, "geoms", [g]):
                if m.geom_type != "Polygon" or m.area < 1e-6:
                    continue
                for w in shapely.constrained_delaunay_triangles(m).geoms:
                    c = np.asarray(w.exterior.coords)[:3, :2]
                    s = (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0])
                    if abs(s) < 1e-6:
                        continue
                    c = c if s > 0 else c[::-1]
                    b = np.c_[c, np.ones(3)] @ B.T
                    V.append(np.c_[c, b @ z[f[t]]]), N.append(b @ n[f[t]]), F[i].append(np.array([[k, k + 1, k + 2]]))
                    k += 3
    V, N = np.vstack(V), np.vstack(N)
    for (nom, clair, fac, _), g in zip(Z, F):
        g = np.vstack(g)
        if not len(g):
            continue
        u, g = np.unique(g, return_inverse=True)
        g = g.reshape(-1, 3)
        x, y = V[u, 0], V[u, 1]
        if nom == "joint":  # sable sombre et mousse entre les pavés de caniveau
            b = bruit(256, 256, 3, 2)[(y * 7).astype(int) % 256, (x * 7).astype(int) % 256][:, None]
            c = (np.array([0.082, 0.066, 0.040]) * (1 - b) + np.array([0.056, 0.062, 0.030]) * b) / CLAIR
            M(f"{cle}|sol_enrobe").ajoute(V[u], N[u], np.c_[x, -y] / GRAIN, g, c)
            continue
        app, ang, ech, (x0, y0), mir = POSE[nom]
        a = math.radians(ang)
        U, W = (x - x0) * math.cos(a) + (y - y0) * math.sin(a), -(x - x0) * math.sin(a) + (y - y0) * math.cos(a)
        c = teinte(x, y, clair, "teinte_paves.npy")[:, ::-1] * fac / CLAIR
        M(f"{cle}|sol_pave_{app}").ajoute(V[u], N[u], np.c_[U * mir, -W] / (ech * APPAREILS[app][0]), g, np.clip(c, 0, 1))


class Maille:
    """Triangles accumulés pour une matière."""

    def __init__(self):
        self.p, self.n, self.t, self.f, self.c, self.k = [], [], [], [], [], 0

    def ajoute(self, p, n, t, f, c=None):
        if c is not None:
            self.c.append(np.asarray(c, "f4"))
        self.p.append(np.asarray(p, "f4")), self.n.append(np.asarray(n, "f4")), self.t.append(np.asarray(t, "f4")), self.f.append(np.asarray(f, "i8") + self.k)
        self.k += len(p)

    def pris(self):
        return tuple(np.concatenate(v) for v in (self.p, self.n, self.t, self.f))


def normales(p, f):
    n = np.zeros_like(p, "f8")
    c = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], c)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def triangule(g, pas):
    """Polygone -> points et triangles serrés de `pas` mètres, bords respectés."""
    from scipy.spatial import Delaunay

    P, F, k = [], [], 0
    for q in getattr(g, "geoms", [g]):
        if q.geom_type != "Polygon" or q.area < 0.00005:
            continue
        q = q.simplify(0.004).segmentize(pas * 0.6)
        b = np.vstack([np.asarray(r.coords)[:-1, :2] for r in (q.exterior, *q.interiors)])
        x0, y0, x1, y1 = q.bounds
        x, y = np.meshgrid(np.arange(math.floor(x0 / pas) * pas, x1 + pas, pas), np.arange(math.floor(y0 / pas) * pas, y1 + pas, pas))
        x[1::2] += pas / 2
        i = np.c_[x.ravel(), y.ravel()]
        i = i[shapely.contains_xy(q.buffer(-pas * 0.35), i[:, 0], i[:, 1])] if q.area > pas**2 else i[:0]
        p = np.unique(np.round(np.vstack([b, i]), 5), axis=0)
        if len(p) < 3:
            continue
        t = Delaunay(p, qhull_options="QJ Qbb Qc").simplices if len(p) > 3 else np.array([[0, 1, 2]])
        c = p[t].mean(1)
        a = np.cross(np.c_[p[t[:, 1]] - p[t[:, 0]], np.zeros(len(t))], np.c_[p[t[:, 2]] - p[t[:, 0]], np.zeros(len(t))])[:, 2]
        ok = shapely.contains_xy(q, c[:, 0], c[:, 1]) & (np.abs(a) > 2e-5)
        t = np.where((a > 0)[:, None], t, t[:, ::-1])[ok]
        P.append(p), F.append(t + k)
        k += len(p)
        # Bandes étroites : ce que la triangulation libre a manqué est ajouté tel quel.
        manque = q.difference(unary_union(shapely.polygons(p[t]))) if len(t) else q
        for m in getattr(manque, "geoms", [manque]):
            if m.geom_type == "Polygon" and m.area > 2e-5:
                for u in shapely.constrained_delaunay_triangles(m).geoms:
                    c = np.asarray(u.exterior.coords)[:3, :2]
                    a = (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0])
                    if abs(a) > 2e-6:
                        P.append(c if a > 0 else c[::-1]), F.append(np.array([[k, k + 1, k + 2]]))
                        k += 3
    return (np.vstack(P), np.vstack(F)) if P else (np.zeros((0, 2)), np.zeros((0, 3), int))


def pente(z, x, y, e=0.25):
    a, b = (z(x + e, y) - z(x - e, y)) / (2 * e), (z(x, y + e) - z(x, y - e)) / (2 * e)
    n = np.c_[-a, -b, np.ones_like(a)]
    return n / np.linalg.norm(n, axis=1)[:, None]


def z_terre(x, y):
    """Terre : relief du trottoir, petites bosses qui s'annulent au bord."""
    g = unary_union([Polygon(t).buffer(0) for t in TERRES])
    d = shapely.distance(g.boundary, shapely.points(x, y))
    b = np.sin(x * 2.3 + 1.7 * np.sin(y * 1.1)) * np.sin(y * 1.9 + 1.3 * np.sin(x * 1.4)) + 0.5 * np.sin(x * 5.1 + y * 3.7)
    return z_trottoir(x, y) + np.clip(d / 0.5, 0, 1) * (0.025 + 0.022 * b)


@lru_cache(1)
def decoupe():
    """Revêtements disjoints, sans le bâti : {(niveau, matière): polygone}."""
    Z = zones()
    libre = Z["cadre"].difference(plein())
    # Les cours fermées ne se voient pas de la rue.
    rue = Point(60, 116)
    libre = next(g for g in getattr(libre, "geoms", [libre]) if g.contains(rue))
    haut = Z["trottoir"].buffer(-LARGEUR_BORDURE + 0.02)
    bas = libre.difference(Z["trottoir"].buffer(-0.03))
    reste, out = libre, {}
    for k, g in [*reversed(polys()[-2:]), (PARKING, caniveaux(0.02)), *reversed(polys()[:-2])]:  # le fond des caniveaux garde la toile
        v = g.intersection(reste)
        reste = reste.difference(g)
        if k == BATI or v.is_empty:
            continue
        mat = "terre" if k == TERRE else "enrobe" if k in (ENROBE, TROT_SA) else "pave"
        for niv, zone in (("bas", bas), ("haut", haut)):
            w = v.intersection(zone)
            if w.area > 0.0001:
                out.setdefault((niv, mat), []).append(w)
    return {k: unary_union(v) for k, v in out.items()}


def sols(M):
    proches = [box(*t) for t in TUILES]
    couronne = box(*C0).difference(unary_union(proches))
    loin = zones()["cadre"].difference(box(*C0))
    cadres = [(f"t{i}", b, TUILES[i], 0.55) for i, b in enumerate(proches)] + [("mi", couronne, C0, 1.3), ("loin", loin, LARGE, 3.0)]
    for (niv, mat), g in decoupe().items():
        # La terre est d'un seul tenant : une coupe y ouvrirait des fentes entre les bosses.
        for nom, c, r, pas in [("terre", zones()["cadre"], None, 0.55)] if mat == "terre" else cadres:
            p, f = triangule(g.intersection(c), 0.36 if mat == "enrobe" and nom[0] == "t" and nom != "terre" else pas)
            if not len(f):
                continue
            z = z_terre if mat == "terre" else z_trottoir if niv == "haut" else z_route
            x, y = p.T
            cle = "sol_terre" if mat == "terre" else f"sol_{mat}_{nom}"
            if mat == "pave":
                range_paves(M, cle, niv, p, z(x, y), pente(z, x, y), f, nom[0] == "t")
                continue
            uv = np.c_[x / 2.56, -y / 2.56] if mat == "terre" else np.c_[x, -y] / GRAIN
            M(cle).ajoute(np.c_[p, z(x, y)], pente(z, x, y), uv, f, np.clip(teinte(x, y) / CLAIR, 0, 1)[:, ::-1] if mat == "enrobe" else None)


def cadre_de(x, y):
    for i, t in enumerate(TUILES):
        if t[0] <= x <= t[2] and t[1] <= y <= t[3]:
            return f"t{i}", TUILES[i]
    if C0[0] <= x <= C0[2] and C0[1] <= y <= C0[3]:
        return "mi", C0
    return "loin", LARGE


def bordures(M):
    """Pierre de bordure : profil arrondi extrudé, face enterrée côté chaussée, posé sur le relief des deux côtés."""
    L_ = LARGEUR_BORDURE
    # Le troisième nombre place la texture : la face verticale relit la pierre à l'envers, sans étirement.
    prof = [(0.0, None, 0.165), (0.0, -0.024, 0.040), (0.004, -0.011, 0.028), (0.012, -0.004, 0.022), (0.026, 0.0, 0.030), (L_, 0.0, L_ - 0.01), (L_ + 0.004, -0.03, L_)]
    simple = [prof[i] for i in (0, 2, 4, 5)]
    Z = zones()
    for l in (ILOT, EST, OUEST, NORD):
        q = LineString(lisse(l)).intersection(Z["cadre"])
        for brin in getattr(q, "geoms", [q]):
            c = np.asarray(brin.coords)
            t = c[1] - c[0]
            n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            m = (c[0] + c[1]) / 2 + n * 0.1
            sens = 1 if Z["trottoir"].contains(Point(m)) else -1
            # Un point tous les 35 cm de près, 3 m au loin, plus les sommets.
            s = [0.0]
            for a, b in zip(c[:-1], c[1:]):
                d = math.dist(a, b)
                pas = 0.35 if LineString([a, b]).intersects(box(34, 83, 84, 160)) else 3.0
                k = max(1, math.ceil(d / pas))
                s += list(s[-1] + np.arange(1, k + 1) * d / k)
            s = np.array(s)
            p = np.array([brin.interpolate(v).coords[0] for v in s])
            d = np.diff(p, axis=0)
            d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            a, b = np.vstack([d[:1], d]), np.vstack([d, d[-1:]])
            na, nb = (np.c_[-v[:, 1], v[:, 0]] * sens for v in (a, b))
            nm = na + nb
            nm = nm / np.maximum((nm * na).sum(1), 0.5)[:, None]  # onglet
            for i in range(len(p) - 1):
                x, y = (p[i] + p[i + 1]) / 2
                nom = cadre_de(x, y)[0]
                pr = prof if nom[0] == "t" else simple
                e = p[i:i + 2]
                zt = z_trottoir(*(e + nm[i:i + 2] * 0.3).T) + 0.002
                zr = z_route(*e.T)
                zt = np.clip(zt, zr + 0.02, zr + HAUT_MAX + 0.002)
                V, T = [], []
                ton = np.clip(teinte(*(e + nm[i:i + 2] * 0.1).T, 0.2, "teinte_pierre.npy")[:, ::-1] / CLAIR_P, 0, 1)
                for dd, dz, du in pr:
                    q2 = e + nm[i:i + 2] * dd
                    V.append(np.c_[q2, zr - 0.03 if dz is None else zt + dz])
                    T.append(np.c_[s[i:i + 2] / PIERRE, [(du + 0.03) / PIERRE] * 2])
                V, T = np.vstack(V), np.vstack(T)
                j = np.arange(len(pr) - 1) * 2
                f = np.r_[np.c_[j, j + 1, j + 2], np.c_[j + 1, j + 3, j + 2]]
                if sens < 0:
                    f = f[:, ::-1]
                M(f"sol_pierre_{nom}|sol_pierre").ajoute(V, _nbordure(pr, nm[i:i + 2]), T, f, np.tile(ton, (len(pr), 1)))


def _nbordure(pr, n):
    out = []
    for k, (dd, dz, _) in enumerate(pr):
        a = {0: 90, 1: 80, 2: 50, 3: 25, 4: 4}.get(k, 0) if len(pr) == 7 else (90, 50, 5, 0)[k]
        a = math.radians(a)
        for m in n:
            m = m / np.linalg.norm(m)
            out.append([-m[0] * math.sin(a), -m[1] * math.sin(a), math.cos(a)])
    return np.array(out)


def paves(M):
    """Un petit volume bombé par pavé de caniveau, 10 triangles."""
    rng = np.random.default_rng(8)
    f = np.array([[4, 5, 6], [4, 6, 7]] + [t for i in range(4) for t in ((i, (i + 1) % 4, 4 + (i + 1) % 4), (i, 4 + (i + 1) % 4, 4 + i))])
    for c, ton in paves_caniveau():
        a = np.cross(np.r_[c[1] - c[0], 0], np.r_[c[2] - c[0], 0])[2]
        if a < 0:
            c = c[::-1]
        m = c.mean(0)
        z = z_route(*c.T)
        g = m + (c - m) * 0.80
        zg = z_route(*g.T) + 0.0075 + rng.uniform(-0.002, 0.003) + rng.uniform(-0.0015, 0.0015, 4)
        v = np.r_[np.c_[c, z - 0.004], np.c_[g, zg]]
        dehors = (c - m) / np.linalg.norm(c - m, axis=1)[:, None]
        n = np.r_[np.c_[dehors * 0.75, np.full(4, 0.66)], np.c_[dehors * 0.17, np.full(4, 0.985)]]
        # Chaque pavé lit un autre endroit du granit ; pied sombre, pris dans le joint.
        t = (v[:, :2] - m) / PIERRE + (rng.random(), rng.uniform(0.17, 0.92))
        k = ton[::-1] / CLAIR_P * (0.60, 0.60, 0.51)  # granit encrassé : clarté mesurée contre les photos
        M(f"sol_pierre_{cadre_de(*m)[0]}|sol_pierre").ajoute(v, n, t, f, np.clip(np.r_[np.tile(k * (0.42, 0.45, 0.38), (4, 1)), np.tile(k, (4, 1))], 0, 1))


def planche(rects, cote):
    """Rangement simple par étagères : (l, h) -> positions."""
    o = sorted(range(len(rects)), key=lambda i: -rects[i][1])
    x = y = e = 0
    out = [None] * len(rects)
    for i in o:
        l, h = rects[i]
        if x + l > cote:
            x, y, e = 0, y + e, 0
        out[i] = (x, y)
        x, e = x + l, max(e, h)
    return out, y + e


def decalques(M):
    """Marquages : images rangées dans une planche, posées 5 mm au-dessus du sol. -> image BGRA 8 bits."""
    D = [(q, d if d.shape[1] >= d.shape[0] else None, d) for q, d in marquages()]
    ims, qs = [], []
    for q, _, d in D:
        if d.shape[0] > d.shape[1]:  # couché pour mieux ranger
            d, q = np.rot90(d), q[[1, 2, 3, 0]]
        ims.append(d), qs.append(q)
    cote = 2048
    m = 4
    pos, h = planche([(d.shape[1] + 2 * m, d.shape[0] + 2 * m) for d in ims], cote)
    H = 2048 if h <= 2048 else 4096
    print("planche des marquages", cote, H, "occupée jusqu'à", h)
    A = np.zeros((H, cote, 4), "f4")
    A[..., :3] = (0.45, 0.5, 0.54)
    for d, q, (x, y) in zip(ims, qs, pos):
        e = cv2.copyMakeBorder(d.copy(), m, m, m, m, cv2.BORDER_REPLICATE)
        A[y:y + e.shape[0], x:x + e.shape[1]] = e
        p, uv, f = grille(q, 0.4)
        g = np.cross(np.r_[p[f[0, 1]] - p[f[0, 0]], 0], np.r_[p[f[0, 2]] - p[f[0, 0]], 0])[2]
        f = f if g > 0 else f[:, ::-1]
        t = np.c_[(x + m + uv[:, 0] * d.shape[1]) / cote, (y + m + uv[:, 1] * d.shape[0]) / H]
        haut = zones()["trottoir"].contains(Polygon(q).centroid)
        z = z_trottoir if haut else z_route
        M("decalque_marquage").ajoute(np.c_[p, z(*p.T) + 0.005], pente(z, *p.T), t, f)
    return np.dstack([srgb(A[..., :3]), (np.clip(A[..., 3], 0, 1) * 255).astype("u1")])


def releves(M):
    """Cases de 64 cm de l'enrobé qui portent une fissure, un joint, une plaque ou une marque. -> planche BGRA."""
    r = np.load(S / "releve.npy", mmap_mode="r")
    n = CELLULE
    h, w = r.shape[0] // n, r.shape[1] // n
    C = []
    for j in range(h):
        a = np.asarray(r[j * n:(j + 1) * n, :w * n, 3]).reshape(n, w, n)
        C += [(j, i) for i in np.where((a > 60).sum((0, 2)) > 25)[0]]
    cote = 32 * n
    H = 2 ** math.ceil(math.log2(max(1, -(-len(C) // 32)) * n))
    A = np.zeros((H, cote, 4), "u1")
    for k, (j, i) in enumerate(C):
        y, x = k // 32 * n, k % 32 * n
        A[y:y + n, x:x + n] = r[j * n:(j + 1) * n, i * n:(i + 1) * n]
        x0, y1 = C0[0] + i * n / TX, C0[3] - j * n / TX
        p, uv, f = grille([(x0, y1), (x0 + n / TX, y1), (x0 + n / TX, y1 - n / TX), (x0, y1 - n / TX)], 0.33)
        f = f if np.cross(np.r_[p[f[0, 1]] - p[f[0, 0]], 0], np.r_[p[f[0, 2]] - p[f[0, 0]], 0])[2] > 0 else f[:, ::-1]
        t = np.c_[(x + 0.5 + uv[:, 0] * (n - 1)) / cote, (y + 0.5 + uv[:, 1] * (n - 1)) / H]
        M("decalque_releve").ajoute(np.c_[p, z_route(*p.T) + 0.0035], pente(z_route, *p.T), t, f)
    print("relevés :", len(C), "cases,", H, "px", flush=True)
    for j in range(0, H, 512):  # même correction de clarté que l'enrobé
        A[j:j + 512, :, :3] = srgb(LUT[A[j:j + 512, :, :3]] * np.array(VIRE["teinte.npy"], "f4"))
    vide = A[..., 3] == 0
    A[vide, :3] = 45
    return A


def herbes(M):
    """Touffes, rosettes et mousses au pied des bordures, des bornes, des mâts et le long des caniveaux."""
    rng = np.random.default_rng(31)
    G = M("feuilles_mortes")
    case = lambda k: (k * 0.25 + 0.003, 0.753, k * 0.25 + 0.247, 0.997)
    Z = zones()

    def carte_(o, u, w, k, n=(0, 0, 1.0)):
        a, b, c, d = case(k)
        G.ajoute([o - u, o + u, o + u + w, o - u + w], [n] * 4, [(a, d), (c, d), (c, b), (a, b)], [[0, 1, 2], [0, 2, 3]])

    def touffe(x, y, h, z=None):
        z = pied(x, y) if z is None else z
        t = rng.uniform(0, math.pi)
        for a in (t, t + math.pi / 2):
            u = np.array([math.cos(a), math.sin(a), 0]) * h * rng.uniform(0.5, 0.8)
            carte_(np.array([x, y, z - 0.004]), u, np.array([rng.normal(0, 0.15) * h, rng.normal(0, 0.15) * h, h]), int(rng.integers(0, 2)))

    def plat(x, y, t, k, a=None, l=0.5):
        a = rng.uniform(0, 6.28) if a is None else a
        u = np.array([math.cos(a), math.sin(a), 0]) * t
        w = np.array([-math.sin(a), math.cos(a), 0]) * t * 2 * (l if k == 3 else 1)
        carte_(np.array([x, y, pied(x, y) + (0.0045 if k == 3 else 0.012)]) - w / 2, u, w, k)

    n = [0, 0]
    for l, dehors in ((ILOT, 1), (EST, 1)):
        L = LineString(lisse(l))
        v = bruit(1, 4000, 25, 41 + dehors)[0]
        for s in np.arange(0, L.length, 0.17):
            p, q = (np.array(L.interpolate(min(s + d, L.length)).coords[0]) for d in (0, 0.05))
            if not (38 < p[0] < 80 and 85 < p[1] < 156) or v[int(s * 8) % 4000] + rng.normal(0, 0.12) < 0.55:
                continue
            t = (q - p) / max(np.linalg.norm(q - p), 1e-6)
            m = np.array([-t[1], t[0]])
            m = -m if Z["trottoir"].contains(Point(p + m * 0.1)) else m
            a = math.atan2(t[1], t[0])
            if rng.random() < 0.55:
                plat(*(p + m * 0.03), rng.uniform(0.08, 0.16), 3, a, 0.35)
            if rng.random() < 0.6:
                touffe(*(p + m * 0.02), rng.uniform(0.04, 0.11))
            if rng.random() < 0.25:
                plat(*(p + m * 0.06), rng.uniform(0.04, 0.09), 2)
            if rng.random() < 0.3:  # derrière la pierre
                touffe(*(p - m * (LARGEUR_BORDURE + 0.02)), rng.uniform(0.04, 0.09))
            n[0] += 1
    for nom, x, y, _ in poses_mobilier():
        r = dict(borne=0.205, mat_rue=0.05, mat_nez=0.05, mat_placette=0.06, corbeille=0.1, potelet=0.06, lampadaire=0.1).get(nom)
        if r is None:
            continue
        for _ in range(9 if nom == "borne" else 3):
            a = rng.uniform(0, 6.28)
            if nom == "borne" and rng.random() < 0.4:
                plat(x + math.cos(a) * (r + 0.05), y + math.sin(a) * (r + 0.05), rng.uniform(0.05, 0.1), 2)
            else:
                touffe(x + math.cos(a) * (r + 0.012), y + math.sin(a) * (r + 0.012), rng.uniform(0.04, 0.12 if nom == "borne" else 0.07))
        n[1] += 1
    for l in (CANIVEAU_E, CANIVEAU_O):  # joints des pavés
        L = LineString(lisse(l))
        v = bruit(1, 4000, 18, 47)[0]
        for s in np.arange(0, L.length - 0.1, 0.22):
            p, q = (np.array(L.interpolate(s + d).coords[0]) for d in (0, 0.05))
            if not 86 < p[1] < 135 or v[int(s * 7) % 4000] + rng.normal(0, 0.12) < 0.52:
                continue
            t = (q - p) / np.linalg.norm(q - p)
            m = np.array([-t[1], t[0]]) * rng.choice([-0.148, 0.148, 0])
            touffe(*(p + m), rng.uniform(0.018, 0.045))
    print("herbes : bordures", n[0], "mobilier", n[1], flush=True)


def _espace(p, d, voisins=0):
    """Garde les points qui ont au plus `voisins` points déjà gardés à moins de d mètres."""
    from scipy.spatial import cKDTree

    pris = np.zeros(len(p), bool)
    for i, v in enumerate(cKDTree(p).query_ball_point(p, d)) if len(p) else ():
        pris[i] = pris[v].sum() <= voisins
    return pris


def feuilles(M, im, m):
    """Feuilles mortes : une par tache vue sur la photo, plus des semis là où le tapis a été recouvert avec les voitures."""
    rng = np.random.default_rng(12)
    pts = []  # x, y, rouge ?
    proche = masque(unary_union([box(*t) for t in TUILES]).difference(zones()["bati"].buffer(0.1)), C0[0], C0[3], *im.shape[1::-1], TX)
    for q in par_bandes(im.shape[0], 1024):
        v = im[q].astype("f4")
        f = feuilles_masque(v) & proche[q] & (m[q] != TERRE) & (v[..., 0] < v[..., 2] * 0.62)
        n, _, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(f.astype("u1"), cv2.MORPH_OPEN, np.ones((2, 2), "u1")))
        for a, c in zip(st[1:, 4], ce[1:]):
            if a < 14:
                continue
            for _ in range(min(12, 1 + a // 70)):
                x, y = c + (rng.normal(0, a**0.5 / 3, 2) if a > 90 else 0)
                j, i = int(np.clip(y, 0, v.shape[0] - 1)), int(np.clip(x, 0, v.shape[1] - 1))
                b, g, r = v[j, i]
                pts.append((C0[0] + x / TX, C0[3] - (q.start + y) / TX, g / max(r, 1e-4)))
    vus = np.array(pts)
    vus = vus[rng.permutation(len(vus))[:2200]]
    k = [rng.choice(CASES_F["jaune" if g > 0.6 else "sec" if g > 0.42 else "rouge"]) for g in vus[:, 2]]
    q = semis()
    q = q[q[:, 2] > 0.05]
    P = np.vstack([np.c_[vus[:, :2], rng.uniform(0.055, 0.10, len(vus)), k], q[rng.permutation(len(q))[:850]]])
    P = P[~shapely.contains_xy(zones()["bati"].buffer(0.1), P[:, 0], P[:, 1])]
    P = P[_espace(P[:, :2], 0.05, 1)]  # empilées, les cartes faisaient des taches noires (vu en (61,5 ; -105,9))
    Z = zones()
    terre = unary_union([Polygon(t).buffer(0) for t in TERRES])
    x, y = P[:, 0], P[:, 1]
    sur_t = shapely.contains_xy(Z["trottoir"], x, y)
    dans = shapely.contains_xy(terre, x, y)
    z = np.where(dans, z_terre(x, y), np.where(sur_t, z_trottoir(x, y), z_route(x, y)))
    V, N, T = [], [], []
    for (a, b, t, c), h in zip(P, z):
        c, t = int(c), t / 2
        an = rng.uniform(0, 2 * math.pi)
        e1, e2 = rng.normal(0, 0.09, 2)
        u = np.array([math.cos(an), math.sin(an), e1]) * t
        w = np.array([-math.sin(an), math.cos(an), e2]) * t
        o = np.array([a, b, h + 0.004 + t * (abs(e1) + abs(e2)) * 0.8])
        V += [o - u - w, o + u - w, o + u + w, o - u + w]
        n = np.cross(u, w)
        N += [n / np.linalg.norm(n)] * 4
        i, j = c % 8, c // 8
        T += [((i + 0.01) / 8, (j + 0.99) / 8), ((i + 0.99) / 8, (j + 0.99) / 8), ((i + 0.99) / 8, (j + 0.01) / 8), ((i + 0.01) / 8, (j + 0.01) / 8)]
    # Tas de feuilles sur l'enrobé : stationnement des vélos, érable rouge, pied des bordures.
    velo, rouge = Polygon([(46.9, 138.2), (48.6, 137.4), (49.7, 145.9), (48.2, 146.0), (47.2, 144.8)]), Polygon([(44.6, 123.8), (46.3, 126.0), (47.6, 127.6), (46.3, 128.8), (44.9, 127.0)])
    ligne = lambda l: LineString(lisse(l)).buffer(0.28).difference(Z["trottoir"]).intersection(box(38, 85, 80, 156))
    nt = 0
    # Le tapis dessine déjà ces feuilles : peu de cartes, et au-dessus de lui. Doublées, elles bouchaient le jour (taches noires).
    for g, d, r in ((velo.buffer(0.45), 0.5, 0), (rouge.buffer(0.8), 0.6, 1), (ligne(EST), 0.4, 0), (ligne(ILOT), 0.4, 0)):
        g = g.difference(Z["trottoir"])
        x0, y0, x1, y1 = g.bounds
        q = rng.uniform((x0, y0), (x1, y1), (rng.poisson(d * (x1 - x0) * (y1 - y0)), 2))
        q = q[shapely.contains_xy(g, q[:, 0], q[:, 1])]
        for a, b in q[_espace(q, 0.3)]:
            an, t, c = rng.uniform(0, 6.28), rng.uniform(0.13, 0.19), int(rng.integers(6, 8) if r else rng.integers(0, 4))
            u, w = np.array([math.cos(an), math.sin(an)]) * t, np.array([-math.sin(an), math.cos(an)]) * t
            q4 = np.array([[a, b] - u - w, [a, b] + u - w, [a, b] + u + w, [a, b] - u + w])
            zz = np.maximum(z_route(*q4.T), 0) + 0.013 + rng.uniform(0, 0.006)
            V += list(np.c_[q4, zz])
            N += [np.array([0, 0, 1.0])] * 4
            i, j = c % 4, 1 + c // 4
            T += [((i + 0.01) / 4, (j + 0.99) / 4), ((i + 0.99) / 4, (j + 0.99) / 4), ((i + 0.99) / 4, (j + 0.01) / 4), ((i + 0.01) / 4, (j + 0.01) / 4)]
            nt += 1
    # Feuilles éparses sur la chaussée et le stationnement : un carré à plat en porte neuf. Densité vue, places tirées au sort.
    voie, park = box(43, 88, 78, 147).difference(unary_union([Z["trottoir"].buffer(0.3), Z["bati"]])), unary_union([g for k, g in polys() if k == PARKING]).buffer(-0.3)
    canal = caniveaux(0.18).difference(Z["trottoir"].buffer(0.1)).intersection(box(43, 88, 78, 147))
    for g, d in ((canal, 2.6), (park.difference(Z["trottoir"].buffer(0.3)), 1.5), (voie.difference(park), 0.30), (Polygon([(43.5, 128), (56, 128), (52, 146), (46, 146)]).difference(Z["trottoir"].buffer(0.3)), 0.5)):
        x0, y0, x1, y1 = g.bounds
        q = rng.uniform((x0, y0), (x1, y1), (rng.poisson(d * (x1 - x0) * (y1 - y0)), 2))
        q = q[shapely.contains_xy(g, q[:, 0], q[:, 1])]
        for o in q[_espace(q, 0.5)]:
            an, t, c = rng.uniform(0, 6.28), rng.uniform(0.27, 0.32), int(rng.integers(4, 6))
            u, w = np.array([math.cos(an), math.sin(an)]) * t, np.array([-math.sin(an), math.cos(an)]) * t
            q4 = np.array([o - u - w, o + u - w, o + u + w, o - u + w])
            V += list(np.c_[q4, z_route(*q4.T) + (0.015 if g is canal else 0.008)])
            N += [np.array([0, 0, 1.0])] * 4
            i, j = c % 4, 1 + c // 4
            T += [((i + 0.01) / 4, (j + 0.99) / 4), ((i + 0.99) / 4, (j + 0.99) / 4), ((i + 0.99) / 4, (j + 0.01) / 4), ((i + 0.01) / 4, (j + 0.01) / 4)]
            nt += 1
    k = np.arange(len(P) + nt)[:, None] * 4
    M("feuilles_mortes").ajoute(V, N, T, np.vstack([k + [0, 1, 2], k + [0, 2, 3]]))
    print("feuilles :", len(vus), "vues sur la photo,", len(P), "posées,", nt, "tas", flush=True)


# ---------------------------------------------------------------- mobilier (repère X, Y, Z local ; origine au pied)
def tour(prof, n=16, uvr=1.0):
    """Révolution d'un profil [(r, z)] autour de Z."""
    prof = np.asarray(prof, "f8")
    a = np.linspace(0, 2 * math.pi, n + 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    P = np.array([[r * math.cos(t), r * math.sin(t), z] for r, z in prof for t in a])
    T = np.array([[t / (2 * math.pi) * uvr, -v / (2 * math.pi * max(prof[:, 0].max(), 1e-3)) * uvr] for v in s for t in a])
    k = np.arange(len(prof) - 1)[:, None] * (n + 1) + np.arange(n)[None]
    k = k.ravel()
    F = np.r_[np.c_[k, k + 1, k + n + 2], np.c_[k, k + n + 2, k + n + 1]]
    # Normale par facette du profil, adoucie entre voisines quand l'angle est faible.
    d = np.diff(prof, axis=0)
    m = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    v = np.vstack([m[:1], (m[:-1] + m[1:]), m[-1:]])
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    N = np.array([[v[i, 0] * math.cos(t), v[i, 0] * math.sin(t), v[i, 1]] for i in range(len(prof)) for t in a])
    ok = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) > 1e-10
    return P, N, T, F[ok]


def tube(ch, r, n=8):
    """Tube le long d'un chemin 3D."""
    ch = np.asarray(ch, "f8")
    t = np.gradient(ch, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    ref = np.array([0.0, 0, 1]) if abs(t[:, 2]).max() < 0.9 else np.array([0.0, 1, 0])
    P, N, T = [], [], []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ch, axis=0), axis=1))]
    for c, d, v in zip(ch, t, s):
        a = np.cross(d, ref)
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        for k in range(n + 1):
            u = 2 * math.pi * k / n
            m = a * math.cos(u) + b * math.sin(u)
            P.append(c + m * r), N.append(m), T.append((k / n * 0.3, -v))
    k = (np.arange(len(ch) - 1)[:, None] * (n + 1) + np.arange(n)[None]).ravel()
    F = np.r_[np.c_[k, k + n + 2, k + 1], np.c_[k, k + n + 1, k + n + 2]]
    P, N = np.array(P), np.array(N)
    g = np.cross(P[F[0, 1]] - P[F[0, 0]], P[F[0, 2]] - P[F[0, 0]]) @ N[F[0, 0]]
    return P, N, np.array(T), F if g > 0 else F[:, ::-1]


def pave_droit(l, p, h, c=0.012, z0=0.0, ech=1.0):
    """Boîte à arêtes abattues, centrée en X, Y."""
    from scipy.spatial import ConvexHull

    q = np.array([[sx * (l / 2 - (c if a else 0)), sy * (p / 2 - (c if b else 0)), z0 + h / 2 + sz * (h / 2 - (c if d else 0))]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1) for a, b, d in ((0, 1, 1), (1, 0, 1), (1, 1, 0))])
    H = ConvexHull(q)
    P, N, T, F = [], [], [], []
    for t, e in zip(H.simplices, H.equations):
        v = q[t]
        if np.cross(v[1] - v[0], v[2] - v[0]) @ e[:3] < 0:
            v = v[::-1]
        i = int(np.argmax(np.abs(e[:3])))
        uv = {0: v[:, [1, 2]], 1: v[:, [0, 2]], 2: v[:, [0, 1]]}[i] * ech
        F.append(np.arange(3) + len(P)), P.extend(v), N.extend([e[:3]] * 3), T.extend(uv * [1, -1])
    return np.array(P), np.array(N), np.array(T), np.array(F)


def plaque(l, h, case, z0=0.0, y=0.0, rond=False, e=0.003):
    """Panneau vertical face à -Y : face imprimée (case u0, v0, u1, v1 de la planche) ; dos à part. -> (face, dos)."""
    if rond:
        a = np.linspace(0, 2 * math.pi, 29)[:-1]
        c = np.c_[np.cos(a) * l / 2, np.sin(a) * h / 2]
    else:
        r, c = 0.03, []
        for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for d in (0, 30, 60, 90):
                a = math.radians(a0 + d)
                c.append((sx * (l / 2 - r) + r * math.cos(a), sy * (h / 2 - r) + r * math.sin(a)))
        c = np.array(c)
    n = len(c)
    F = np.array([[0, i, i + 1] for i in range(1, n - 1)])
    uv = np.c_[case[0] + (c[:, 0] / l + 0.5) * (case[2] - case[0]), case[3] - (c[:, 1] / h + 0.5) * (case[3] - case[1])]
    P = np.c_[c[:, 0], np.full(n, y - e), c[:, 1] + z0]
    D = np.c_[c[:, 0], np.full(n, y + e), c[:, 1] + z0]
    return (P, np.tile([0, -1.0, 0], (n, 1)), uv, F), (D, np.tile([0, 1.0, 0], (n, 1)), c * 0.5, F[:, ::-1])


def planche_panneaux():
    """Plaque de rue et panneaux, dessinés. 1024 x 1024, sRGB (RVB). Cases : (u0, v0, u1, v1)."""
    from PIL import Image, ImageDraw, ImageFont

    k = 2
    im = Image.new("RGB", (1024 * k, 1024 * k), (150, 152, 152))
    d = ImageDraw.Draw(im)
    bleu, blanc, rouge = (24, 74, 128), (232, 234, 232), (176, 22, 32)
    d.rectangle([0, 0, 1024 * k, 520 * k], fill=bleu)
    d.rounded_rectangle([18 * k, 18 * k, 1006 * k, 502 * k], 40 * k, outline=blanc, width=9 * k)
    F = lambda t: ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", t * k)
    for t, y, c in (("RUE DU", 105, 118), ("JEU DE PAUME", 245, 118), ("Balhüsgass", 395, 104)):
        d.text((512 * k, y * k), t, font=F(c), fill=blanc, anchor="mm")

    def disque(x, y):
        d.rectangle([x * k, y * k, (x + 256) * k, (y + 256) * k], fill=rouge)
        return lambda r: [(x + 128 - r) * k, (y + 128 - r) * k, (x + 128 + r) * k, (y + 128 + r) * k]
    q = disque(0, 520)  # sens interdit
    d.ellipse(q(126), outline=blanc, width=4 * k)
    d.rectangle([28 * k, (520 + 104) * k, 228 * k, (520 + 152) * k], fill=blanc)
    q = disque(256, 520)  # stationnement interdit
    d.ellipse(q(100), fill=(20, 70, 150))
    d.line([(256 + 60) * k, (520 + 60) * k, (256 + 196) * k, (520 + 196) * k], fill=rouge, width=26 * k)
    q = disque(512, 520)  # arrêt interdit
    d.ellipse(q(100), fill=(20, 70, 150))
    d.line([(512 + 60) * k, (520 + 60) * k, (512 + 196) * k, (520 + 196) * k], fill=rouge, width=24 * k)
    d.line([(512 + 196) * k, (520 + 60) * k, (512 + 60) * k, (520 + 196) * k], fill=rouge, width=24 * k)

    def fauteuil(x, y, s, c):
        p = lambda a, b: ((x + a * s) * k, (y + b * s) * k)
        d.ellipse([*p(0.40, 0.10), *p(0.54, 0.24)], fill=c)
        w = round(0.075 * s * k)
        d.line([p(0.46, 0.27), p(0.48, 0.52), p(0.68, 0.52), p(0.77, 0.77), p(0.85, 0.73)], fill=c, width=w, joint="curve")
        d.line([p(0.47, 0.37), p(0.64, 0.37)], fill=c, width=round(0.055 * s * k))
        d.arc([*p(0.24, 0.40), *p(0.72, 0.90)], 25, 262, fill=c, width=round(0.06 * s * k))
    d.rectangle([768 * k, 520 * k, 1024 * k, 776 * k], fill=(24, 90, 160))
    fauteuil(768, 520, 256, blanc)
    d.rectangle([0, 780 * k, 256 * k, 1024 * k], fill=(20, 80, 150))  # double sens cyclable
    d.line([(80 * k, 990 * k), (80 * k, 860 * k)], fill=blanc, width=20 * k)
    d.polygon([(80 * k, 815 * k), (48 * k, 868 * k), (112 * k, 868 * k)], fill=blanc)
    d.line([(178 * k, 815 * k), (178 * k, 950 * k)], fill=blanc, width=14 * k)
    d.polygon([(178 * k, 990 * k), (152 * k, 945 * k), (204 * k, 945 * k)], fill=blanc)
    d.rectangle([256 * k, 780 * k, 512 * k, 1024 * k], fill=blanc)  # affichette « dépôts sauvages »
    d.rectangle([256 * k, 780 * k, 512 * k, 812 * k], fill=(40, 60, 50))
    d.rectangle([256 * k, 862 * k, 512 * k, 930 * k], fill=(190, 40, 45))
    G = lambda t: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", t * k)
    d.text((384 * k, 837 * k), "DÉPÔTS SAUVAGES", font=G(21), fill=(180, 40, 45), anchor="mm")
    d.text((384 * k, 896 * k), "INTERDITS", font=G(36), fill=blanc, anchor="mm")
    d.rectangle([512 * k, 780 * k, 768 * k, 1024 * k], fill=(168, 178, 142))  # collecteur alimentaire
    for i, t in enumerate(("COLLECTE", "DES DÉCHETS", "ALIMENTAIRES")):
        d.text((640 * k, (840 + 27 * i) * k), t, font=G(21), fill=(70, 85, 50), anchor="mm")
    r = np.random.default_rng(2)
    for _ in range(60):
        x, y, a = r.uniform(520, 760), r.uniform(940, 1015), r.uniform(5, 14)
        d.ellipse([(x - a) * k, (y - a * 0.7) * k, (x + a) * k, (y + a * 0.7) * k], fill=tuple(int(v) for v in r.choice([(205, 120, 60), (200, 170, 70), (120, 140, 70), (180, 90, 70)])))
    return np.asarray(im.resize((1024, 1024), Image.LANCZOS))[..., ::-1]


CASES = dict(rue=(0, 0, 1, 520 / 1024), interdit=(0, 520 / 1024, 0.25, 776 / 1024), statio=(0.25, 520 / 1024, 0.5, 776 / 1024), arret=(0.5, 520 / 1024, 0.75, 776 / 1024),
             pmr=(0.75, 520 / 1024, 1, 776 / 1024), velo=(0, 780 / 1024, 0.25, 1), depot=(0.25, 780 / 1024, 0.5, 1), collecte=(0.5, 780 / 1024, 0.75, 1))


def modeles():
    """Maillages partagés : {nom: [(matière, points, normales, uv, triangles)]}."""
    tourne = lambda m: tuple([np.c_[-m[0][:, 0], -m[0][:, 1], m[0][:, 2]], np.c_[-m[1][:, 0], -m[1][:, 1], m[1][:, 2]], m[2], m[3]])
    borne = tour([(0.197, -0.06), (0.197, 0.44), (0.192, 0.458), (0.176, 0.468), (0.0, 0.470)], 24, 2.0)
    pot = tour([(0.062, -0.05), (0.062, 0.05), (0.05, 0.075), (0.043, 0.09), (0.040, 0.42), (0.049, 0.425), (0.049, 0.45), (0.040, 0.455), (0.038, 0.80), (0.047, 0.805), (0.047, 0.83),
                (0.038, 0.835), (0.036, 0.98), (0.049, 0.985), (0.049, 1.005), (0.034, 1.02), (0.045, 1.05), (0.030, 1.085), (0.0, 1.10)], 12)
    a = np.linspace(0, math.pi, 11)
    arceau = tube(np.r_[[(-0.27, 0, -0.08), (-0.27, 0, 0.3)], np.c_[-0.27 * np.cos(a), 0 * a, 0.58 + 0.25 * np.sin(a)], [(0.27, 0, 0.3), (0.27, 0, -0.08)]], 0.030, 8)
    poteau = lambda h, r=0.03: tour([(r, -0.05), (r, h - 0.01), (r * 0.8, h), (0, h)], 12)
    piquet = tour([(0.034, -0.05), (0.032, 0.50), (0.027, 0.56), (0.012, 0.585), (0, 0.587)], 8)
    out = dict(borne=[("beton_lave", *borne)], potelet=[("fonte_grise", *pot)], arceau=[("peinture_blanche", *arceau), *[("fonte_grise", p + [x, 0, 0], *r) for x in (-0.27, 0.27) for p, *r in [tour([(0.031, -0.05), (0.031, 0.52)], 8)]]], piquet=[("bois_gris", *piquet)])
    # Lampadaire : mât conique de 6,86 m, tête ronde à diodes de 54 cm déportée de 30 cm vers la rue (relevés sur deux vues), rotule sur le côté.
    d, w = np.array([math.cos(math.radians(-52)), math.sin(math.radians(-52)), 0]), np.array([-math.sin(math.radians(-52)), math.cos(math.radians(-52)), 0])
    tete = tour([(0, 6.948), (0.245, 6.948), (0.262, 6.940), (0.272, 6.950), (0.274, 6.968), (0.264, 6.976), (0.264, 6.982), (0.272, 6.988), (0.266, 7.004), (0.225, 7.026), (0.12, 7.044), (0, 7.05)], 28)
    rotule = tour([(0.0, 6.80), (0.046, 6.80), (0.046, 6.90), (0.036, 6.915), (0.0, 6.92)], 12)
    axe = tube([-w * 0.055 + d * 0.012 + [0, 0, 6.90], w * 0.055 + d * 0.012 + [0, 0, 6.90]], 0.026, 10)
    bras = tube([d * 0.0 + [0, 0, 6.88], d * 0.05 + [0, 0, 6.925], d * 0.13 + [0, 0, 6.95]], 0.024, 8)

    def dessous(L, z):  # rectangles tournés vers le bas : centre et demi-côtés le long du bras et en travers
        P = [d * (0.30 + a) + w * b + d * i * u + w * j * v + [0, 0, z] for a, b, u, v in L for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        k = np.arange(len(L))[:, None] * 4
        return np.array(P), np.tile([0, 0, -1.0], (len(P), 1)), np.tile([[0, 0], [0, 1], [1, 1], [1, 0.0]], (len(L), 1)), np.vstack([k + [0, 1, 2], k + [0, 2, 3]])

    out["lampadaire"] = [("acier_peint", *tour([(0.095, -0.05), (0.095, 1.25), (0.088, 1.29), (0.072, 1.32), (0.038, 6.82)], 16)), ("fonte_grise", tete[0] + d * 0.30, *tete[1:]), ("fonte_grise", *rotule), ("fonte_grise", *axe), ("fonte_grise", *bras),
                         ("emissif_lampadaire", *dessous([(0, 0, 0.18, 0.12)], 6.944)), ("fonte_grise", *dessous([(i * 0.058, j * 0.058, 0.019, 0.019) for i in (-1, 0, 1) for j in (-1, 0, 1)], 6.941)),
                         *[(m, *g) for m, g in zip(("panneaux", "acier_galva"), plaque(0.42, 0.42, CASES["arret"], 2.42, -0.10, True))], *[(m, *g) for m, g in zip(("panneaux", "acier_galva"), plaque(0.30, 0.30, CASES["pmr"], 2.83, -0.10))]]
    # Mât de l'angle : plaque de rue, stationnement interdit vers la place, sens interdit vers la rue.
    f1, d1 = plaque(0.66, 0.335, CASES["rue"], 2.98, -0.036)
    f2, d2 = plaque(0.66, 0.335, CASES["rue"], 2.98, -0.036)
    si, di = plaque(0.60, 0.60, CASES["interdit"], 2.40, -0.036, True)
    st, ds = plaque(0.45, 0.45, CASES["statio"], 2.40, -0.036, True)
    out["mat_rue"] = [("acier_galva", *poteau(3.17)), ("panneaux", *f1), ("panneaux", *tourne(f2)), ("panneaux", *si), ("panneaux", *tourne(st))]
    a1, b1 = plaque(0.45, 0.45, CASES["statio"], 2.35, -0.036, True)
    a2, b2 = plaque(0.35, 0.35, CASES["velo"], 2.80, -0.036)
    out["mat_nez"] = [("acier_galva", *poteau(3.0)), ("panneaux", *a1), ("acier_galva", *b1), ("panneaux", *a2), ("acier_galva", *b2)]
    a3, b3 = plaque(0.45, 0.45, CASES["statio"], 2.62, -0.05, True)
    a4, b4 = plaque(0.42, 0.40, CASES["depot"], 1.80, -0.05)
    out["mat_placette"] = [("fonte_grise", *poteau(2.9, 0.045)), ("panneaux", *a3), ("acier_galva", *b3), ("panneaux", *a4), ("acier_galva", *b4)]
    # Corbeille : lames d'acier autour d'un seau, couvercle à bord vert.
    lames = [np.array(v) for v in ([], [], [], [])]
    P, N, T, F, k = [], [], [], [], 0
    for i in range(18):
        t = 2 * math.pi * i / 18
        p, n, u, f = pave_droit(0.028, 0.006, 0.50, 0.002, 0.33)
        R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        P.append((p + [0, 0.19, 0]) @ R.T), N.append(n @ R.T), T.append(u), F.append(f + k)
        k += len(p)
    del lames
    out["corbeille"] = [("acier_galva", *(np.concatenate(v) for v in (P, N, T, F))), ("fonte_grise", *tour([(0.0, 0.33), (0.165, 0.33), (0.175, 0.80)], 18)), ("plastique_vert", *tour([(0.18, 0.80), (0.212, 0.81), (0.215, 0.85), (0.20, 0.875), (0.135, 0.885)], 20)),
                        ("fonte_grise", *tour([(0.135, 0.885), (0.13, 0.80), (0.0, 0.79)], 18)), ("acier_galva", *poteau(0.9, 0.028))]
    # Collecteur alimentaire : 0,85 x 0,8 x 1,42 m (LiDAR), toit incliné.
    face, _ = plaque(0.60, 0.74, CASES["collecte"], 0.74, -0.402)
    out["collecteur"] = [("tole_grise", *pave_droit(0.86, 0.80, 1.28, 0.02)), ("tole_grise", *pave_droit(0.92, 0.86, 0.10, 0.03, 1.28)), ("fonte_grise", *pave_droit(0.34, 0.30, 0.05, 0.015, 1.37)), ("panneaux", *face)]
    # Jardinière : bac évidé et terre.
    bac = [pave_droit(1.30, 0.07, 0.48, 0.012, 0, 1.6), pave_droit(1.30, 0.07, 0.48, 0.012, 0, 1.6), pave_droit(0.07, 0.42, 0.48, 0.012, 0, 1.6), pave_droit(0.07, 0.42, 0.48, 0.012, 0, 1.6)]
    out["jardiniere"] = [("beton_lave", b[0] + d, *b[1:]) for b, d in zip(bac, ([0, -0.24, 0], [0, 0.24, 0], [-0.615, 0, 0], [0.615, 0, 0]))]
    out["jardiniere"].append(("sol_terre", *grille_plate(1.18, 0.42, 0.41)))
    # Planteur rond en brique, 1,5 m de rayon, 40 cm (LiDAR).
    out["planteur"] = [("brique_brune", *tour([(1.50, -0.45), (1.50, 0.385), (1.485, 0.40), (1.20, 0.40), (1.185, 0.385), (1.185, 0.08)], 48, 18.0)), ("sol_terre", *tour([(1.19, 0.16), (0.7, 0.23), (0.0, 0.25)], 24, 2.0))]
    return out


def grille_plate(l, p, z):
    q, uv, f = grille([(-l / 2, p / 2), (l / 2, p / 2), (l / 2, -p / 2), (-l / 2, -p / 2)], 5)
    return np.c_[q, np.full(len(q), z)], np.tile([0, 0, 1.0], (len(q), 1)), uv * [l / 2.56, p / 2.56], f


def poses_mobilier():
    """(modèle, x, y, rotation en degrés : 0 = face au sud, sens direct)."""
    L = [("borne", x, y, 40 * i) for i, (x, y) in enumerate([(51.06, 127.82), (52.66, 127.27), (54.0, 126.17), (54.77, 124.61), (67.75, 106.34), (67.77, 108.11), (68.32, 109.87), (69.32, 102.94), (70.11, 101.23), (70.88, 99.48),
         (65.2, 97.0), (66.0, 95.5), (66.5, 94.25), (67.15, 92.75), (67.85, 91.0), (68.6, 89.8), (69.2, 88.2)])]
    L += [("potelet", x, y, 0) for x, y in [(69.95, 105.45), (71.25, 98.45), (72.5, 95.95), (43.85, 149.4), (43.95, 150.6), (43.9, 151.8), (43.55, 153.2), (43.0, 154.4), (42.2, 155.5), (41.35, 156.4), (40.4, 157.2), (39.3, 158.0),
          (48.75, 148.85), (49.05, 150.0), (50.3, 152.4), (51.2, 153.4), (55.8, 155.35), (57.1, 155.4)]]
    L += [("arceau", x, y, -35) for x, y in [(48.45, 143.25), (48.4, 142.1), (48.35, 141.0), (47.95, 140.15), (47.78, 139.2), (47.95, 137.5)]]
    a, b = np.array([51.75, 121.45]), np.array([53.67, 124.45])  # deux hauteurs LiDAR de 1,1 m aux deux bouts
    L += [("arceau", *(a + (b - a) * t), -33) for t in (0, 0.25, 0.5, 0.75, 1)]
    L += [("lampadaire", 63.01, 124.95, 250), ("mat_rue", 51.75, 135.55, 12), ("mat_nez", 50.35, 128.08, 188), ("mat_placette", 72.95, 99.2, 285), ("corbeille", 59.83, 132.69, 200), ("collecteur", 44.75, 125.05, 170),
          ("planteur", 74.2, 106.35, 0), ("jardiniere", 62.75, 98.75, 114), ("jardiniere", 62.15, 100.15, 114), ("jardiniere", 61.35, 101.35, 135)]
    L += [("piquet", x, y, 0) for x, y in CORDE] + [("piquet", x, y, 0) for x, y in ENCLOS]
    return L


CORDE = [(52.35, 134.95), (53.0, 134.72), (54.2, 134.42), (56.2, 133.98), (57.9, 133.35)]
ENCLOS = [(46.7, 126.15), (47.4, 126.35), (48.05, 126.3), (48.15, 125.5), (48.15, 124.75), (47.3, 124.55), (46.55, 124.5)]


def pied(x, y):
    Z = zones()
    if any(Polygon(t).buffer(0).contains(Point(x, y)) for t in TERRES):
        return float(z_terre(np.array([x]), np.array([y]))[0])
    return float((z_trottoir if Z["trottoir"].contains(Point(x, y)) else z_route)(np.array([x]), np.array([y]))[0])


def cordes(M):
    for pts, h, fl, r, mat in ((CORDE, 0.53, 0.10, 0.009, "corde"), (ENCLOS, 0.48, 0.03, 0.008, "bois_gris"), (ENCLOS, 0.25, 0.02, 0.008, "bois_gris")):
        for a, b in zip(pts[:-1], pts[1:]):
            t = np.linspace(0, 1, 9)
            za, zb = pied(*a) + h, pied(*b) + h
            c = np.c_[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, za + (zb - za) * t - fl * 4 * t * (1 - t)]
            M(mat).ajoute(*tube(c, r, 6))


# ---------------------------------------------------------------- écriture du GLB
def jpeg(im, q=92):
    return bytes(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1])


def normale_de(h, force):
    """Hauteur (m) à TX px/m -> image normale OpenGL (BGR)."""
    dx, dy = cv2.Sobel(h, 5, 1, 0, ksize=3) / 8 * TX * force, cv2.Sobel(h, 5, 0, 1, ksize=3) / 8 * TX * force
    n = np.dstack([-dx, dy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return ((n[..., ::-1] * 0.5 + 0.5) * 255 + 0.5).astype("u1")


def orm_de(occ, rug):
    return np.dstack([np.zeros_like(rug), rug, occ]).astype("u1")  # BGR : bleu = métal


def images():
    """Matières scannées et petits objets."""
    I = {}
    # Matières scannées, en répétition.
    dep = lambda n, t=1024: scan(f"{n}/*_Displacement.jpg", t)[..., 0].astype("f4")

    def fin(nom, src, t=1024, rug=None, occ=True):
        I[f"n_{nom}"] = jpeg(scan(f"{src}/*_NormalGL.jpg", t))
        r = scan(f"{src}/*_Roughness.jpg", t)[..., 0].astype("f4")
        r = np.clip((r - r.mean()) * 0.6 + rug * 255, 60, 255) if rug else r
        try:
            o = scan(f"{src}/*_AmbientOcclusion.jpg", t)[..., 0]
        except StopIteration:
            d = dep(src, t)
            o = np.clip(255 + (d - cv2.GaussianBlur(d, (0, 0), 6)) * 2.0, 90, 255)
        I[f"o_{nom}"] = jpeg(orm_de(o, r))
    fin("enrobe", "Asphalt031", rug=0.90)
    I["c_enrobe"], I["n_enrobe"] = map(jpeg, dalle_enrobe())
    fin("beton", "Gravel022", 512, rug=0.86)
    fin("terre", "Ground023", 512, rug=0.96)
    I["c_terre"] = jpeg(srgb(LUT[scan("Ground023/*_Color.jpg", 1024)] * 0.8))
    b = LUT[scan("Gravel022/*_Color.jpg", 512)]
    I["c_beton"] = jpeg(srgb((b * 0.5 + b.mean(-1, keepdims=True) * 0.5) * np.array([0.72, 1.0, 1.14]) * 0.5))
    # Bois et brique : dessinés (petits objets).
    r = np.random.default_rng(6)
    v = cv2.GaussianBlur(r.random((128, 128)).astype("f4"), (0, 0), sigmaX=0.8, sigmaY=14)
    I["c_bois"] = jpeg(srgb(np.array([0.13, 0.19, 0.25]) * (0.6 + 0.8 * ((v - v.min()) / (v.max() - v.min())))[..., None]))
    B = np.full((256, 256, 3), 0.16, "f4")
    for j in range(4):
        for i in range(-1, 3):
            t = np.array([0.075, 0.095, 0.155]) * r.uniform(0.7, 1.35)
            cv2.rectangle(B, (i * 128 + (j % 2) * 64 + 3, j * 64 + 3), (i * 128 + (j % 2) * 64 + 124, j * 64 + 60), tuple(map(float, t)), -1)
    I["c_brique"] = jpeg(srgb(cv2.GaussianBlur(B, (0, 0), 1) * r.uniform(0.85, 1.15, (256, 256, 1))))
    # Feuilles : couleur et découpe.
    a = planche_nature()
    I["c_feuilles"] = bytes(cv2.imencode(".png", np.dstack([srgb(a[..., :3]) & 0xF8, (a[..., 3] * 255).astype("u1")]), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
    a = planche_tapis()
    I["c_tapis"] = bytes(cv2.imencode(".png", np.dstack([srgb(a[..., :3]) & 0xF0, np.uint8(np.round(a[..., 3] * 3) * 85)]), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
    I["c_panneaux"] = jpeg(planche_panneaux(), 95)
    return I


def materiaux():
    """nom -> (couleur, image couleur, image normale, image ORM, répétition des images fines en m, réglages)."""
    D = {}
    for n in ("loin", "mi", *(f"t{i}" for i in range(len(TUILES)))):
        D[f"sol_enrobe_{n}"] = dict(nom="sol_enrobe", c="c_enrobe", n="n_enrobe", o="o_enrobe", force=1.6)
    D["sol_pierre"] = dict(c="c_pierre", n="n_pierre", o="o_pierre")
    D["sol_enrobe"] = D["sol_enrobe_t0"]
    for k in APPAREILS:
        D[f"sol_pave_{k}"] = dict(c=f"c_{k}", n=f"n_{k}", o=f"o_{k}")
    D["sol_terre"] = dict(c="c_terre", n="n_terre", o="o_terre", force=1.0)
    D["decalque_marquage"] = dict(c="c_marques", n=None, o=None, alpha="BLEND", rug=0.72)
    D["decalque_releve"] = dict(c="c_releve", alpha="BLEND", rug=0.8)
    D["decalque_tapis"] = dict(c="c_tapis", alpha="BLEND", rug=0.8)
    D["feuilles_mortes"] = dict(c="c_feuilles", alpha="MASK", rug=0.62, double=True)
    D["beton_lave"] = dict(c="c_beton", n="n_beton", o="o_beton", force=1.0)
    D["panneaux"] = dict(c="c_panneaux", rug=0.38)
    D["bois_gris"] = dict(c="c_bois", rug=0.88)
    D["brique_brune"] = dict(c="c_brique", rug=0.85)
    for n, c, me, ru in (("fonte_grise", (0.075, 0.082, 0.085), 0.0, 0.48), ("acier_galva", (0.42, 0.43, 0.43), 0.75, 0.5), ("acier_peint", (0.33, 0.37, 0.375), 0.0, 0.45), ("tole_grise", (0.33, 0.33, 0.30), 0.0, 0.5),
                         ("plastique_vert", (0.06, 0.24, 0.07), 0.0, 0.45), ("peinture_blanche", (0.55, 0.54, 0.50), 0.0, 0.55), ("corde", (0.52, 0.48, 0.40), 0.0, 0.9), ("emissif_lampadaire", (0.55, 0.57, 0.54), 0.0, 0.25)):
        D[n] = dict(couleur=c, metal=me, rug=ru)
    return D


def ecrit(M, modeles_, poses_, I, sortie):
    J = dict(asset=dict(version="2.0", generator="krut sol.py"), scene=0, scenes=[dict(nodes=[], name="sol")], nodes=[], meshes=[], materials=[], textures=[], images=[], accessors=[], bufferViews=[],
             samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497), dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], buffers=[], extensionsUsed=["KHR_texture_transform"])
    B = bytearray()

    def vue(b, cible=None):
        while len(B) % 4:
            B.append(0)
        v = dict(buffer=0, byteOffset=len(B), byteLength=len(b))
        if cible:
            v["target"] = cible
        B.extend(b)
        J["bufferViews"].append(v)
        return len(J["bufferViews"]) - 1

    tex, mats, D = {}, {}, materiaux()

    def texture(n, borne):
        if (n, borne) not in tex:
            src = next((t["source"] for (q, _), i in tex.items() if q == n for t in [J["textures"][i]]), None)
            if src is None:
                J["images"].append(dict(name=n, mimeType="image/png" if I[n][:4] == b"\x89PNG" else "image/jpeg", bufferView=vue(I[n])))
                src = len(J["images"]) - 1
            J["textures"].append(dict(sampler=int(borne), source=src))
            tex[n, borne] = len(J["textures"]) - 1
        return dict(index=tex[n, borne])

    def matiere(n):
        d = D[n]
        n = d.get("nom", n)
        if n not in mats:
            q = dict(name=n, pbrMetallicRoughness=dict(metallicFactor=d.get("metal", 0.0), roughnessFactor=d.get("rug", 1.0)))
            pb = q["pbrMetallicRoughness"]
            if "couleur" in d:
                pb["baseColorFactor"] = [*d["couleur"], 1]
            if d.get("c"):
                pb["baseColorTexture"] = texture(d["c"], n.startswith("decal"))
            tr = lambda r: dict(extensions=dict(KHR_texture_transform=dict(scale=[round(v, 5) for v in r]))) if r and r != (1, 1) else {}
            if d.get("n"):
                rn = d.get("rep_n") or d.get("rep")
                q["normalTexture"] = {**texture(d["n"], rn == (1, 1)), "scale": d.get("force", 1.0), **tr(rn)}
            if d.get("o"):
                t = {**texture(d["o"], False), **tr(d.get("rep"))}
                pb["metallicRoughnessTexture"], pb["metallicFactor"] = t, 0.0
                q["occlusionTexture"] = dict(t)
            if d.get("alpha"):
                q["alphaMode"] = d["alpha"]
            if d.get("double"):
                q["doubleSided"] = True
            J["materials"].append(q)
            mats[n] = len(J["materials"]) - 1
        return mats[n]

    def acces(a, typ, comp, cible, borne=False):
        c = dict(bufferView=vue(a.tobytes(), cible), componentType=comp, count=len(a), type=typ)
        if borne:
            c.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        J["accessors"].append(c)
        return len(J["accessors"]) - 1

    tri = 0

    def primitive(mat, p, n, t, f, c=None):
        nonlocal tri
        p, n = (np.c_[v[:, 0], v[:, 2], -v[:, 1]].astype("<f4") for v in (np.asarray(p, "f8"), np.asarray(n, "f8")))
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        f = np.asarray(f)
        tri += len(f)
        grand = len(p) > 65535
        coul = {}
        if c is not None:
            coul["COLOR_0"] = acces((np.c_[np.clip(c, 0, 1), np.ones(len(c))] * 65535 + 0.5).astype("<u2"), "VEC4", 5123, 34962)
            J["accessors"][-1]["normalized"] = True
        return dict(attributes=dict(**coul, POSITION=acces(p, "VEC3", 5126, 34962, True), NORMAL=acces(n.astype("<f4"), "VEC3", 5126, 34962), TEXCOORD_0=acces(np.asarray(t, "<f4"), "VEC2", 5126, 34962)),
                    indices=acces(f.reshape(-1).astype("<u4" if grand else "<u2"), "SCALAR", 5125 if grand else 5123, 34963), material=matiere(mat))

    def noeud(n):
        J["nodes"].append(n)
        J["scenes"][0]["nodes"].append(len(J["nodes"]) - 1)

    detail = {}
    # « maillage|matière » : un même maillage peut porter plusieurs matières.
    for n in sorted({k.split("|")[0] for k in M}):
        L = [(k.split("|")[-1], m) for k, m in sorted(M.items()) if k.split("|")[0] == n]
        J["meshes"].append(dict(name=n, primitives=[primitive(k, *m.pris(), np.concatenate(m.c) if m.c else None) for k, m in L]))
        detail[n] = sum(len(m.pris()[3]) for _, m in L)
        noeud(dict(name=n, mesh=len(J["meshes"]) - 1))
    unique, idx = tri, {}
    for n, x, y, a in poses_:
        if n not in idx:
            par = {}
            for mat, p, no, t, f in modeles_[n]:
                par.setdefault(mat, Maille()).ajoute(p, no, t, f)
            J["meshes"].append(dict(name=n, primitives=[primitive(k, *v.pris()) for k, v in par.items()]))
            idx[n] = len(J["meshes"]) - 1, sum(len(v.pris()[3]) for v in par.values())
        r = math.radians(a) / 2
        noeud(dict(name=f"{n}_{sum(q['name'].startswith(n + '_') for q in J['nodes']) + 1}", mesh=idx[n][0], translation=[round(x, 3), round(pied(x, y), 3), round(-y, 3)], rotation=[0, math.sin(r), 0, math.cos(r)]))
    vus = unique + sum(idx[n][1] for n, *_ in poses_)
    if "KHR_texture_transform" not in json.dumps(J["materials"]):
        del J["extensionsUsed"]
    J["buffers"] = [dict(byteLength=len(B))]
    j = json.dumps(J, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    B.extend(b"\0" * (-len(B) % 4))
    J = None
    sortie.parent.mkdir(parents=True, exist_ok=True)
    import struct

    sortie.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(B)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(B), b"BIN\0") + bytes(B))
    print(json.dumps(detail, indent=0))
    print("mobilier par modèle :", {k: v[1] for k, v in idx.items()})
    print(f"triangles : {tri} en maillages uniques, {vus} affichés ; poids {sortie.stat().st_size / 1e6:.1f} Mo", flush=True)


def sources():
    ac = "https://ambientcg.com/view?id="
    cc = "CC0 1.0"
    J = [dict(nom=n, auteur="ambientCG (Lennart Demes)", url=ac + n, licence=cc, usage=u, modifications=q) for n, u, q in [
        ("Asphalt031", "gravillons, normale, rugosité et occlusion de l'enrobé ; grain du béton des pavés", "réduit à 1024 px, grandes taches retirées, recoloré, teinte finale prise sur la photo"),
        ("Granite002A", "grain des bordures et des pavés de caniveau", "réduit à 512 px, grandes taches retirées, joints dessinés, teinte prise sur la photo"),
        ("Gravel022", "béton lavé des bornes et des jardinières", "réduit à 512 px, moitié désaturé, teinte jaune"), ("Ground023", "terre et feuilles des massifs", "réduit à 1024 px, assombri de 20 %")]]
    J += [dict(nom="Panoramas de rue Panoramax, Strasbourg, 2024-10-30 au 2026-09-28", auteur="Eurométropole de Strasbourg", url="https://panoramax.xyz", licence="Licence Ouverte 2.0 (etalab-2.0, indiquée pour chaque photo)", usage="vue de dessus du sol, teintes, usure des marquages",
               modifications="projetés sur le relief, fusionnés entre dates ; véhicules, passants et ombres retirés", identifiants=sorted(poses())),
          dict(nom="LiDAR HD Strasbourg 2025", auteur="Eurométropole de Strasbourg", url="https://data.strasbourg.eu", licence="Licence Ouverte 2.0", usage="relief, hauteur des bordures, position des bornes, potelets et mâts", modifications="filtré et lissé par niveau"),
          dict(nom="Référentiel topographique simplifié", auteur="Eurométropole de Strasbourg", url="https://data.strasbourg.eu", licence="Licence Ouverte 2.0", usage="lignes de bordure, emprise bâtie", modifications="recalé sur les photos, courbes arrondies"),
          dict(nom="Liberation Serif Bold, DejaVu Sans Bold", auteur="Red Hat ; projet DejaVu", url="https://github.com/liberationfonts/liberation-fonts ; https://dejavu-fonts.github.io", licence="OFL 1.1 ; licence DejaVu", usage="lettres de la plaque de rue, des panneaux et du marquage PAYANT, tracées en image", modifications="aucune")]
    f = ROOT / "data" / "rue" / "sources-sol.json"
    f.write_text(json.dumps(J, ensure_ascii=False, indent=1) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--refaire", nargs="*", default=[], choices=["relief", "vues", "ortho", "textures"], help="étapes à recalculer même si leur résultat est gardé")
    q = a.parse_args()
    cv2.setNumThreads(2)
    S.mkdir(parents=True, exist_ok=True)
    jeter = dict(relief=["relief.npz"], vues=[str(f.relative_to(S)) for f in (S / "win").glob("*.npz")], ortho=["ortho.npy"], textures=["base.npy"])
    for e in q.refaire:
        for f in jeter[e]:
            (S / f).unlink(missing_ok=True)
    if not (S / "ortho.npy").exists():
        ortho()
    if not (S / "base.npy").exists():
        textures()
    import ctypes

    ctypes.CDLL(None).malloc_trim(0)
    D = {}
    for k in APPAREILS:  # avant le reste : c'est l'étape la plus gourmande en mémoire
        D.update(zip((f"c_{k}", f"n_{k}", f"o_{k}"), map(jpeg, dalle(k))))
    D.update(zip(("c_pierre", "n_pierre", "o_pierre"), map(jpeg, dalle_pierre())))
    im, m = np.load(S / "base.npy", mmap_mode="r"), np.load(S / "carte.npy")
    A = {}
    M = lambda n: A.setdefault(n, Maille())
    sols(M)
    bordures(M)
    paves(M)
    marques = decalques(M)
    releve = releves(M)
    tapis_feuilles(M)
    feuilles(M, im, m)
    herbes(M)
    cordes(M)
    I = {**images(), **D}
    for n, a in (("c_marques", marques), ("c_releve", releve)):  # 5 ou 6 bits par couleur : l'œil n'y voit rien, le PNG fond de moitié
        a[..., :3] &= 0xF8 if n == "c_marques" else 0xFC
        if n == "c_marques":  # transparence en 16 paliers
            a[..., 3] = np.where(a[..., 3] >= 240, 255, a[..., 3] & 0xF0)
        a[a[..., 3] == 0, :3] = 120 if n == "c_marques" else 45
        I[n] = bytes(cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
    ecrit(A, modeles(), poses_mobilier(), I, SORTIE)
    print("images (ko) :", {k: len(v) // 1000 for k, v in I.items()})
    sources()


if __name__ == "__main__":
    main()
