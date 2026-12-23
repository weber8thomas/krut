"""Orthophotos de façades à partir des panoramas de rue.

    python pipeline/facades.py 2B813064 [...]   -> data/work/facades/<id>_<n>.jpg + .json

Pour chaque mur donnant sur l'espace public, choisit les meilleures prises de
vue (proches, de face, non masquées) et les projette sur le plan du mur.
"""
from __future__ import annotations

import json
import math
import os
import sys
import zipfile
from functools import lru_cache

import cv2
import geopandas as gpd
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point

from config import ORIGIN, RAW, WORK
from fetch import download
from index_buildings import read_obj
from panoramax import GEOID

OUT = WORK / "facades"
CACHE = WORK / "panos"
PX = 60  # pixels par mètre


@lru_cache
def buildings():
    g = gpd.read_file(WORK / "buildings.gpkg")
    return g, STRtree(g.geometry.values)


@lru_cache
def panos():
    d = [p for p in json.loads((WORK / "panos.json").read_text())
         if p["pano"] and p["alt"] and p["heading"] is not None and p["w"] >= 11000]
    return d, STRtree([Point(p["x"], p["y"]) for p in d])


def walls(geom, min_len=2.0, tol=0.35):
    """Murs extérieurs : segments quasi alignés fusionnés, orientés normale vers l'extérieur."""
    out = []
    for poly in getattr(geom, "geoms", [geom]):
        ring = poly.simplify(tol).exterior
        pts = list(ring.coords)[:-1]
        if not ring.is_ccw:
            pts = pts[::-1]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            L = math.dist(a, b)
            if L >= min_len:
                out.append((np.array(a), np.array(b), L))
    return out


def visible(cam, wall_mid, normal, own):
    g, tree = buildings()
    target = wall_mid + normal * 0.4
    line = LineString([cam, target])
    return not any(g.geometry[i].buffer(-0.3).intersects(line) for i in tree.query(line))


def candidates(a, b, own, kmax=6):
    d, tree = panos()
    mid, L = (a + b) / 2, math.dist(a, b)
    n = np.array([(b - a)[1], -(b - a)[0]]) / L
    reach = max(14.0, 1.2 * L)
    out = []
    for i in tree.query(Point(mid).buffer(reach + 12)):
        c = np.array([d[i]["x"], d[i]["y"]])
        dist = float((c - mid) @ n)
        if dist < 3 or dist > 35:
            continue
        off = abs(float((c - mid) @ (b - a) / L))
        if off > L / 2 + 3 and off / dist > 0.6:
            continue
        score = abs(dist - 9) / 9 + 1.5 * off / dist + (0.25 if d[i]["w"] < 12000 else 0) + (0.15 if d[i]["date"] < "2025" else 0)
        out.append((score, i))
    res, seen = [], []
    for s, i in sorted(out):
        c = np.array([d[i]["x"], d[i]["y"]])
        if any(np.linalg.norm(c - q) < 1.0 for q in seen):
            continue
        if visible(c, mid, n, own):
            res.append((s, d[i]))
            seen.append(c)
        if len(res) >= kmax:
            break
    return res, n


def load(p):
    f = CACHE / f"{p['id']}.jpg"
    if not f.exists():  # nom propre au processus : plusieurs îlots se calculent en parallèle
        tmp = CACHE / f"{p['id']}.{os.getpid()}.jpg"
        download(p["hd"], tmp)
        tmp.replace(f)
    return cv2.imread(str(f))


def cam(p):
    return np.array([p["x"], p["y"], p["alt"] - GEOID - ORIGIN[2]])


def rectify(p, a, b, z0, z1, px=PX, margin=0.0, shift=(0.0, 0.0, 0.0)):
    """Projette le panorama sur le plan vertical a-b. shift : correction (x, y, z) de la caméra."""
    im = load(p)
    H, W = im.shape[:2]
    L = math.dist(a, b)
    w, h = int(round((L + 2 * margin) * px)), int(round((z1 - z0) * px))
    U, Z = np.meshgrid(((np.arange(w) + 0.5) / px - margin) / L, z1 - (np.arange(h) + 0.5) / px)
    # Vu de l'extérieur, un anneau direct se lit de gauche à droite.
    c = cam(p) + np.asarray(shift)
    X, Y, dZ = a[0] + (b[0] - a[0]) * U - c[0], a[1] + (b[1] - a[1]) * U - c[1], Z - c[2]
    az = np.degrees(np.arctan2(X, Y)) - p["heading"]
    el = np.degrees(np.arctan2(dZ, np.hypot(X, Y)))
    return cv2.remap(im, (((az / 360 + 0.5) % 1.0) * W).astype("f4"), ((0.5 - el / 180) * H).astype("f4"),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@lru_cache(maxsize=8)
def lod2(tile, bid):
    with zipfile.ZipFile(RAW / "maquette2022" / f"{tile}.zip") as z:
        base = f"{tile}/BATI3D_LOD2/{bid}"
        v, vt, faces = read_obj(z.read(base + ".obj").decode("latin1"))
        tex = cv2.imdecode(np.frombuffer(z.read(base + ".jpg"), "u1"), 1)
    return v, vt, faces, tex


def model_ortho(tile, bid, a, b, z0, z1, px=PX, margin=0.0, depth=1.6):
    """Orthophoto métrique du mur, tirée de la texture (2022, environ 5 cm) de la maquette."""
    v, vt, faces, tex = lod2(tile, bid)
    L = math.dist(a, b)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    w, h = int(round((L + 2 * margin) * px)), int(round((z1 - z0) * px))
    out, zbuf = np.full((h, w, 3), 200, "u1"), np.full((h, w), -99.0, "f4")
    TH, TW = tex.shape[:2]
    for f, ft in faces:
        P = v[f]
        N = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(N) < 1e-6 or abs((N / np.linalg.norm(N))[:2] @ n) < 0.8:
            continue
        d = (P[:, :2] - a) @ n
        if abs(d).max() > depth:
            continue
        q = np.stack([((P[:, :2] - a) @ t + margin) * px, (z1 - P[:, 2]) * px], 1).astype("f4")
        s = np.stack([vt[ft][:, 0] * TW, (1 - vt[ft][:, 1]) * TH], 1).astype("f4")
        for k in range(1, len(f) - 1):
            tri = [0, k, k + 1]
            if abs(np.linalg.det(np.c_[q[tri], np.ones(3)])) < 1:
                continue
            m = np.zeros((h, w), "u1")
            cv2.fillConvexPoly(m, np.round(q[tri]).astype(int), 1)
            m = (m == 1) & (zbuf < d.mean())
            warp = cv2.warpAffine(tex, cv2.getAffineTransform(s[tri], q[tri]), (w, h), flags=cv2.INTER_LINEAR)
            out[m], zbuf[m] = warp[m], d.mean()
    return out, zbuf > -99


def edges(im):
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.6).astype("f4")
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = np.hypot(gx, gy)
    k = np.minimum(m / (cv2.blur(m, (41, 41)) + 6), 3)
    return np.stack([np.abs(gx) / (m + 1e-3) * k, np.abs(gy) / (m + 1e-3) * k], -1)


def align(p, a, b, z0, z1, ref, mask, lowpx=12):
    """Cherche la position de caméra dont la vue redressée colle au gabarit. -> (shift, score)"""
    L = math.dist(a, b)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    w, h = int(round(L * lowpx)), int(round((z1 - z0) * lowpx))
    E = edges(cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA))
    M = cv2.erode(cv2.resize(mask.astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST), np.ones((5, 5)))
    E = (E - E[M > 0].mean(0)) * M[..., None]
    pad = 3.0
    best = (-1, None)
    # L'éloignement change l'échelle ; les décalages dans le plan se lisent par corrélation.
    for dn in np.arange(-2.4, 2.41, 0.4):
        im = rectify(p, a, b, z0 - pad, z1 + pad, lowpx, pad, (*(n * dn), 0))
        G = edges(im)
        G -= G.mean((0, 1))
        c = sum(cv2.matchTemplate(G[..., k].astype("f4"), E[..., k].astype("f4"), cv2.TM_CCORR) for k in (0, 1))
        e = sum(cv2.matchTemplate((G[..., k] ** 2).astype("f4"), M.astype("f4"), cv2.TM_CCORR) for k in (0, 1))
        c = c / np.sqrt(np.maximum(e, 1e-3) * (E**2).sum())
        # Le GPS différentiel se trompe rarement de plus de 1,5 m : évite un décalage d'un étage.
        dv = np.arange(c.shape[0])[:, None] / lowpx - pad
        du = np.arange(c.shape[1])[None] / lowpx - pad
        c = c * np.exp(-0.5 * ((dv / 1.1) ** 2 + (du / 1.6) ** 2 + (dn / 1.8) ** 2))
        _, s, _, (i, j) = cv2.minMaxLoc(c)
        if s > best[0]:
            dist = (cam(p)[:2] + n * dn - a) @ n
            best = (s, (dn, i / lowpx - pad, j / lowpx - pad, dist))
    s, (dn, du, dv, dist) = best
    # Contenu trouvé du m trop à droite : la caméra réelle est du m plus à gauche.
    return (*(n * dn - t * du), dv), float(s)


def fine(im, ref, mask, px=PX, low=16):
    """Homographie finale photo -> gabarit (ECC sur les contours). Renvoie l'image ajustée et le gain."""
    f = low / px
    size = (max(int(ref.shape[1] * f), 32), max(int(ref.shape[0] * f), 32))

    def prep(x):
        e = edges(cv2.resize(x, size, interpolation=cv2.INTER_AREA))
        return cv2.GaussianBlur(e.sum(-1).astype("f4"), (0, 0), 2.0)
    A, B = prep(ref), prep(im)
    m = cv2.erode(cv2.resize(mask.astype("u1"), size, interpolation=cv2.INTER_NEAREST), np.ones((7, 7)))
    if m.mean() < 0.15:
        return im, 0.0
    c0 = np.corrcoef(A[m > 0], B[m > 0])[0, 1]
    M = np.eye(3, dtype="f4")
    try:
        for blur in (9, 5):
            _, M = cv2.findTransformECC(A, B, M, cv2.MOTION_HOMOGRAPHY, (3, 120, 1e-5), m, blur)
    except cv2.error:
        return im, 0.0
    w, h = size
    q = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), M)[0]
    move = np.abs(q - np.float32([[0, 0], [w, 0], [w, h], [0, h]])).max() / low
    W2 = cv2.warpPerspective(B, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    gain = np.corrcoef(A[m > 0], W2[m > 0])[0, 1] - c0
    if gain < 0.02 or move > 3.0:
        return im, 0.0
    S = np.diag([f, f, 1.0])
    H = np.linalg.inv(S) @ M @ S
    return cv2.warpPerspective(im, H, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)), float(gain)


def sheet(bid, k, a, b, L, r, kmax=3):
    z0, z1 = r.zmin - 0.4, r.zmax + 0.2
    ref, mask = model_ortho(r.tile, bid, a, b, z0, z1)
    c, _ = candidates(a, b, bid, kmax)
    views = []
    for s, p in c:
        sh, q = align(p, a, b, z0, z1, ref, mask) if mask.mean() > 0.15 else ((0, 0, 0), 0.0)
        views.append((q, p, sh))
    views.sort(key=lambda v: -v[0])
    return ref, mask, views, z0, z1


def eaves(tile, bid, a, b, z1):
    """Haut du mur : sommet des faces verticales de la maquette confondues avec la façade."""
    v, _, faces, _ = lod2(tile, bid)
    L = math.dist(a, b)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    tops = []
    for f, _ in faces:
        P = v[f]
        d, u = (P[:, :2] - a) @ n, (P[:, :2] - a) @ t
        if abs(d).max() < 0.5 and np.ptp(u) > 0.5 and np.ptp(P[:, 2]) > 2:
            tops.append((np.ptp(u), np.sort(P[:, 2])[-2]))
    if not tops:
        return z1
    w, z = np.array(tops).T
    return float(np.average(z, weights=w))


def ground(a, b):
    """Altitude du sol (LiDAR) à 1 m devant la façade."""
    d = np.load(WORK / "rasters.npz")
    x0, _, _, y1 = d["extent"]
    n = np.array([(b - a)[1], -(b - a)[0]]) / math.dist(a, b)
    P = np.array([a + (b - a) * k + n * 1.0 for k in np.linspace(0.05, 0.95, 15)])
    z = d["sol"][((y1 - P[:, 1]) * 4).astype(int), ((P[:, 0] - x0) * 4).astype(int)]
    return float(np.nanmedian(z)) if np.isfinite(z).any() else None


def grid(im, z0, z1, L, px):
    """Grille métrique : u en bas et en haut, z (altitude locale) à gauche."""
    im = im.copy()
    H, W = im.shape[:2]
    lay = im.copy()
    for u in range(int(L) + 1):
        cv2.line(lay, (int(u * px), 0), (int(u * px), H), (255, 255, 0), 1)
    for z in range(math.ceil(z0), int(z1) + 1):
        cv2.line(lay, (0, int((z1 - z) * px)), (W, int((z1 - z) * px)), (255, 255, 0), 1)
    im = cv2.addWeighted(lay, 0.45, im, 0.55, 0)

    def txt(s, x, y):
        cv2.putText(im, s, (x, y), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, s, (x, y), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    for u in range(int(L) + 1):
        txt(str(u), int(u * px) + 2, H - 4), txt(str(u), int(u * px) + 2, 12)
    for z in range(math.ceil(z0), int(z1) + 1):
        txt(f"z{z}", 2, int((z1 - z) * px) - 2)
    return im


def run(bid, kmax=3):
    """Écrit <clé>.jpg (planche cotée), <clé>_ref.jpg, <clé>a.jpg... et <id>.json (mesures)."""
    g, _ = buildings()
    r = g[g.id == bid].iloc[0]
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    for k, (a, b, L) in enumerate(walls(r.geometry)):
        ref, mask, views, z0, z1 = sheet(bid, k, a, b, L, r, kmax)
        if not views:
            continue
        key = f"{bid}_{k:02d}"
        imgs, gains = [ref], []
        cv2.imwrite(str(OUT / f"{key}_ref.jpg"), ref)
        for j, (q, p, sh) in enumerate(views):
            im, gain = fine(rectify(p, a, b, z0, z1, shift=sh), ref, mask)
            gains.append(gain)
            cv2.imwrite(str(OUT / f"{key}{'abcdef'[j]}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            imgs.append(im)
        s = min(45, 1500 / (z1 - z0), 2400 / (min(len(imgs), 3) * L))
        tiles = [grid(cv2.resize(i, (int(L * s), int((z1 - z0) * s)), interpolation=cv2.INTER_AREA), z0, z1, L, s) for i in imgs[:3]]
        sep = np.full((tiles[0].shape[0], 10, 3), 255, "u1")
        cv2.imwrite(str(OUT / f"{key}.jpg"), np.hstack([x for t in tiles for x in (t, sep)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        made.append(dict(key=key, a=np.round(a, 3).tolist(), b=np.round(b, 3).tolist(), length=round(L, 2), ground=ground(a, b),
                         eaves=round(eaves(r.tile, bid, a, b, z1), 2), image_z0=round(z0, 3), image_z1=round(z1, 3), px=PX,
                         views=[dict(file=f"{key}{'abcdef'[j]}.jpg", pano=p["id"], date=p["date"], shift=np.round(sh, 2).tolist(),
                                     score=round(q, 3), fit=round(gains[j], 3)) for j, (q, p, sh) in enumerate(views)]))
    (OUT / f"{bid}.json").write_text(json.dumps(made, indent=1))
    return made


if __name__ == "__main__":
    ids = sys.argv[1:]
    if ids and ids[0].startswith("B"):  # îlots entiers
        g, _ = buildings()
        ids = g[g.block.isin(ids)].id.tolist()
    for bid in ids:
        if not (OUT / f"{bid}.json").exists():
            print(bid, [(m["key"], m["length"], [v["score"] for v in m["views"]]) for m in run(bid)], flush=True)
