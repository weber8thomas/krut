"""Aperçu en quelques secondes d'une reconstitution sur sa photo, sans calcul de lumière ni file d'attente.

    pipeline/apercu.py <image> <sortie.jpg> [--zone x0 y0 x1 y1] [--k 1] [--ids 2B813064,H0003]

Trois volets : photo, modèle en teintes plates, contours du modèle en rouge sur la photo.
--zone : fenêtre en pixels de la photo. --ids : bâtiments à montrer, sinon ceux de data/images.json."""
import argparse
import json

import cv2
import numpy as np

import assemble
import pose
from archive import epoch, year
from config import ROOT

SUN = np.array([0.35, 0.45, 0.82])


def triangles(ids, y):
    """Géométrie des bâtiments demandés à l'année y, îlot par îlot."""
    from krut.mesh import Mesh

    blocks, m = {}, Mesh()
    for i in ids:
        f = ROOT / "data" / "buildings" / f"{i}.json"
        if f.exists():
            blocks.setdefault(json.loads(f.read_text())["block"], set()).add(i)
    for b, s in blocks.items():
        m.extend(assemble.compose(b, epoch(y), 0, ground=False, year=y, keep=lambda q, s=s: q in s)[0])
    a = m.arrays()
    return a["P"], np.asarray(a["T"]).reshape(len(a["P"]), -1)[:, :3]


def draw(P, T, c, size, zone, k):
    """Image plate avec tampon de profondeur, dans la fenêtre de la photo agrandie k fois."""
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    L = np.linalg.norm(N, axis=1)
    eye = np.array([c["x"], c["y"], c["z"]])
    F = pose.axes(c)[2]
    near = ((P - eye) @ F > 0.3).all(1) & (L > 1e-9) & (((eye - P[:, 0]) * N).sum(1) > 0)
    P, T, N = P[near], T[near], N[near] / L[near][:, None]
    q = (pose.project(c, P.reshape(-1, 3), size).reshape(-1, 3, 2) - zone[:2]) * k
    W, H = int((zone[2] - zone[0]) * k), int((zone[3] - zone[1]) * k)
    inside = (q.max(1) > 0).all(1) & (q.min(1) < (W, H)).all(1)
    q, T, N, iz = q[inside], T[inside], N[inside], 1 / ((P[inside] - eye) @ F)
    color = (np.clip(T, 0, 1) * (0.55 + 0.45 * np.clip(N @ SUN, 0, 1))[:, None] * 255)[:, ::-1].astype("u1")
    depth, img = np.zeros((H, W), "f4"), np.full((H, W, 3), (214, 208, 196), "u1")
    for p, w, col in zip(q, iz, color):
        a0, b0 = np.floor(np.maximum(p.min(0), 0)).astype(int)
        a1, b1 = min(int(p[:, 0].max()) + 1, W - 1), min(int(p[:, 1].max()) + 1, H - 1)
        (ux, uy), (vx, vy) = p[1] - p[0], p[2] - p[0]
        d = ux * vy - vx * uy
        if abs(d) < 1e-9 or a1 < a0 or b1 < b0:
            continue
        x, y = np.arange(a0, a1 + 1)[None] + 0.5 - p[0, 0], np.arange(b0, b1 + 1)[:, None] + 0.5 - p[0, 1]
        s, t = (x * vy - vx * y) / d, (ux * y - x * uy) / d
        z = w[0] * (1 - s - t) + w[1] * s + w[2] * t  # inverse de la distance : linéaire à l'écran
        old = depth[b0:b1 + 1, a0:a1 + 1]
        hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6) & (z > old)
        old[hit] = z[hit]
        img[b0:b1 + 1, a0:a1 + 1][hit] = col
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("out")
    p.add_argument("--zone", type=int, nargs=4)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--ids")
    o = p.parse_args()
    rec, photo = pose.images()[o.image], pose.load(o.image)
    h, w = photo.shape[:2]
    x0, y0, x1, y1 = o.zone or (0, 0, w, h)
    zone = np.array([max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)])
    ids = o.ids.split(",") if o.ids else rec["buildings"]
    c = {**dict.fromkeys(pose.KEYS, 0.0), **pose.camera(o.image)}
    img = draw(*triangles(ids, year(rec["date"])), c, (w, h), zone, o.k)
    ph = cv2.resize(photo[zone[1]:zone[3], zone[0]:zone[2]], img.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    mix = ph.copy()
    mix[cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), 50, 120) > 0] = (40, 40, 255)
    side = np.hstack if img.shape[1] * 3 < 2600 else np.vstack
    cv2.imwrite(o.out, side([ph, img, mix]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(o.out)


if __name__ == "__main__":
    main()
