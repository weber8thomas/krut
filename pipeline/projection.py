"""Orthophoto d'une façade, tirée de plusieurs panoramas calés : passants, voitures et feuillages s'effacent d'une vue à l'autre.

    PYTHONPATH=pipeline python pipeline/projection.py nom ax ay bx by z0 z1 [--px 180] [--vues 8] [--recul relief.npy]

Sorties dans data/work/ortho/ : <nom>.png (orthophoto), <nom>_doute.png (clair : les vues ne sont pas d'accord, à reprendre à la main),
<nom>_vues.jpg (chaque vue seule, pour choisir), <nom>.json (sources). a est à gauche vu de la rue ; ligne 0 = z1.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache

import cv2
import numpy as np

from calage import OUT as CAL, pano, rectify
from config import WORK

OUT = WORK / "ortho"


@lru_cache(1)
def poses():
    return json.loads((CAL / "poses.json").read_text())


@lru_cache(2)
def image(i):
    """Panorama en 8 bits (225 Mo) ; la lumière linéaire se calcule après redressement, pour ménager la mémoire."""
    return pano(dict(id=i, hd=poses()[i]["hd"]))


def linear(im):
    x = im / np.float32(255)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype("f4")


def srgb(x):
    x = np.clip(x, 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype("u1")


@lru_cache(1)
def walls():
    import geopandas as gpd

    return gpd.read_file(WORK / "buildings.gpkg", layer="lod2")


def candidates(a, b, far=28.0, near=2.5):
    """Vues utiles, de la meilleure à la moins bonne : définition au mur, angle, rien entre les deux."""
    from shapely.geometry import LineString

    a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
    L = np.linalg.norm(b - a)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    g = walls()
    g = g[g.intersects(LineString([a, b]).buffer(far))].geometry
    out = []
    for i, p in poses().items():
        c = np.asarray(p["c"][:2])
        d, u = (c - a) @ n, (c - a) @ t
        if not near < d < far:
            continue
        s = []
        for q in np.linspace(0.05, 0.95, 7) * L:
            m = a + t * q + n * 0.6
            r = math.hypot(d, u - q)
            s.append(0.0 if any(k.intersection(LineString([c, m])).length > 0.8 for k in g) else (d / r) ** 1.5 / max(r, 5))
        if max(s) > 0.012:
            out.append((float(np.mean(s)), i))
    return sorted(out, reverse=True)


def pick(a, b, k):
    """k vues : les meilleures, en variant les campagnes et les places, car ce sont les voitures d'un jour qui gênent."""
    C, out = candidates(a, b), []
    while C and len(out) < k:
        def val(c):
            p = poses()[c[1]]
            same = sum(poses()[o]["date"][:7] == p["date"][:7] for o in out)
            close = min((math.dist(poses()[o]["c"], p["c"]) for o in out), default=9)
            return c[0] * 0.8**same * min(1, 0.4 + close / 4)
        best = max(C, key=val)
        C.remove(best)
        out.append(best[1])
    return out


def _pyr(x, n):
    G = [x]
    for _ in range(n):
        G.append(cv2.pyrDown(G[-1]))
    return G


def blend(ims, ws, n=6):
    """Fondu multi-bandes : net au raccord, sans marche de teinte."""
    acc = None
    for im, w in zip(ims, ws):
        G, W = _pyr(im, n), _pyr(w, n)
        Lp = [G[i] - cv2.pyrUp(G[i + 1], dstsize=G[i].shape[1::-1]) for i in range(n)] + [G[n]]
        if acc is None:
            acc, tot = [0] * (n + 1), [1e-6] * (n + 1)
        for i in range(n + 1):
            acc[i] = acc[i] + Lp[i] * W[i][..., None]
            tot[i] = tot[i] + W[i]
    out = acc[n] / tot[n][..., None]
    for i in range(n - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=acc[i].shape[1::-1]) + acc[i] / tot[i][..., None]
    return out


def register(im, ref, px, most=0.25):
    """Dernier recalage dans le plan : homographie qui aligne les contours. Rend l'image et le déplacement maximal en mètres."""
    f = 24 / px
    size = (max(48, round(ref.shape[1] * f)), max(48, round(ref.shape[0] * f)))

    def prep(x):
        y = np.log(cv2.resize(x, size, interpolation=cv2.INTER_AREA).mean(-1) + 0.01).astype("f4")
        return cv2.GaussianBlur(np.hypot(cv2.Sobel(y, 5, 1, 0), cv2.Sobel(y, 5, 0, 1)), (0, 0), 1.0)
    try:
        _, M = cv2.findTransformECC(prep(ref), prep(im), np.eye(3, dtype="f4"), cv2.MOTION_HOMOGRAPHY, (3, 80, 1e-5), None, 5)
    except cv2.error:
        return im, None
    w, h = size
    q = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    move = float(np.abs(cv2.perspectiveTransform(q, M) - q).max() / 24)
    if move > most:
        return im, None
    S = np.diag([f, f, 1.0])
    return cv2.warpPerspective(im, np.linalg.inv(S) @ M @ S, im.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), move


def ortho(a, b, z0, z1, px=180, k=8, depth=0.0, views=None, skip=(), align=True):
    """-> (image linéaire BGR, doute 0..1, [(id, image, poids)]). Lumière de la vue de référence (la première)."""
    ids = [i for i in (views or pick(a, b, k + len(skip))) if i not in skip][:k]
    a_, b_ = np.asarray(a, "f8"), np.asarray(b, "f8")
    L = np.linalg.norm(b_ - a_)
    t = (b_ - a_) / L
    n = np.array([t[1], -t[0]])
    w, h = round(L * px), round((z1 - z0) * px)
    u, z = np.meshgrid((np.arange(w) + 0.5) / px, z1 - (np.arange(h) + 0.5) / px)
    ims, ws = [], []
    for i in ids:
        im = linear(rectify(image(i), poses()[i], a, b, z0, z1, px, depth))
        c = np.asarray(poses()[i]["c"])
        d, uc = (c[:2] - a_) @ n, (c[:2] - a_) @ t
        r = np.sqrt(d**2 + (u - uc) ** 2 + (z - c[2]) ** 2)
        ws.append(((d / r) ** 2 / r).astype("f4"))
        if ims and align:
            im, _ = register(im, ims[0], px)
        ims.append(im)
    s = 20 / px
    lo = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    low, lw = np.array([lo(i) for i in ims]), np.array([lo(q) for q in ws])
    # Exposition et dominante de chaque vue ramenées à la première, sur ce que les deux voient pareil.
    for j in range(1, len(ims)):
        g = np.median((low[j] + 1e-3) / (low[0] + 1e-3), axis=(0, 1))
        for _ in range(4):
            e = np.abs(np.log((low[j] / g + 1e-3) / (low[0] + 1e-3))).max(-1)
            g = np.median(((low[j] + 1e-3) / (low[0] + 1e-3))[e <= np.quantile(e, 0.5)], axis=0)
        ims[j] = ims[j] / g.astype("f4")
        low[j] /= g
    lab = np.log(low + 0.02)
    med = np.empty(lab.shape[1:], "f4")
    for ch in range(3):
        o = np.argsort(lab[..., ch], 0)
        cw = np.cumsum(np.take_along_axis(lw, o, 0), 0)
        m = (cw >= cw[-1] / 2).argmax(0)
        med[..., ch] = np.take_along_axis(np.take_along_axis(lab[..., ch], o, 0), m[None], 0)[0]
    dist = np.array([cv2.GaussianBlur(np.abs(q - med).max(-1), (0, 0), 3) for q in lab])
    score = lw / lw.max() * np.exp(-((dist / 0.22) ** 2)) + 1e-6
    # Une seule vue par endroit, par plages d'environ 40 cm : une moyenne serait floue.
    sm = np.array([cv2.GaussianBlur(q, (0, 0), 8) for q in score])
    lab_ = sm.argmax(0)
    W = [cv2.resize((lab_ == j).astype("f4"), (w, h), interpolation=cv2.INTER_LINEAR) for j in range(len(ims))]
    out = blend(ims, W, min(6, int(math.log2(min(w, h))) - 2))
    bad = np.take_along_axis(dist, lab_[None], 0)[0]
    return np.clip(out, 0, None), cv2.resize(np.clip(bad / 0.4, 0, 1).astype("f4"), (w, h)), list(zip(ids, ims, W))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nom")
    p.add_argument("v", type=float, nargs=6)
    p.add_argument("--px", type=int, default=180)
    p.add_argument("--vues", type=int, default=8)
    p.add_argument("--recul", help="tableau .npy des retraits en mètres, positif vers l'intérieur")
    p.add_argument("--sans", nargs="*", default=[], help="début d'identifiant des vues à écarter")
    q = p.parse_args()
    a, b, (z0, z1) = q.v[:2], q.v[2:4], q.v[4:]
    depth = 0.0
    if q.recul:
        w, h = round(math.dist(a, b) * q.px), round((z1 - z0) * q.px)
        depth = cv2.resize(np.load(q.recul).astype("f4"), (w, h), interpolation=cv2.INTER_NEAREST)
    skip = [i for i in poses() if i.startswith(tuple(q.sans))] if q.sans else []
    im, bad, V = ortho(a, b, z0, z1, q.px, q.vues, depth, skip=skip)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{q.nom}.png"), srgb(im))
    cv2.imwrite(str(OUT / f"{q.nom}_doute.png"), (bad * 255).astype("u1"))
    f = min(1, 700 / im.shape[0])
    tiles = []
    for i, x, _ in V:
        x = srgb(cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)).copy()
        cv2.putText(x, f"{i[:8]} {poses()[i]['date']}", (4, 20), 0, 0.5, (0, 0, 255), 1)
        tiles.append(x)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT / f"{q.nom}_vues.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    (OUT / f"{q.nom}.json").write_text(json.dumps(dict(a=a, b=b, z0=z0, z1=z1, px=q.px, vues=[dict(id=i, date=poses()[i]["date"], part=round(float(w.mean()), 3)) for i, _, w in V]), indent=1))
    print(q.nom, im.shape, "doute moyen", round(float(bad.mean()), 3), [(i[:8], round(float(w.mean()), 2)) for i, _, w in V])


if __name__ == "__main__":
    main()
