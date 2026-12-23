"""Vue en perspective tirée d'une photo de rue, vers un point donné : pour étudier un détail.

    cd pipeline && python look.py x y z sortie.jpg [--fov 40] [--n 6] [--dist 6 45]
"""
import argparse

import cv2
import numpy as np

import facades as F


def view(p, target, fov, size=(900, 1200)):
    """Image (h, w) d'une caméra placée au point de prise de vue et tournée vers la cible."""
    c = np.asarray(F.cam(p), "f8")[:3]
    d = np.asarray(target, "f8") - c
    d /= np.linalg.norm(d)
    r = np.cross(d, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, d)
    w, h = size
    f = h / 2 / np.tan(np.radians(fov) / 2)
    X, Y = np.meshgrid(np.arange(w) - w / 2, h / 2 - np.arange(h))
    v = d + (X[..., None] * r + Y[..., None] * u) / f
    im = F.load(p)
    H, W = im.shape[:2]
    az = np.degrees(np.arctan2(v[..., 0], v[..., 1])) - p["heading"]
    el = np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1]))
    mx = ((az / 360 + 0.5) % 1) * W
    my = (0.5 - el / np.pi) * H
    return cv2.remap(im, mx.astype("f4"), my.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("xyz", nargs=3, type=float)
    a.add_argument("out")
    a.add_argument("--fov", type=float, default=40)
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--dist", nargs=2, type=float, default=(6, 45))
    a.add_argument("--hiver", action="store_true", help="photos de décembre à mars seulement, arbres nus")
    o = a.parse_args()
    t = np.array(o.xyz)
    P = [(np.hypot(p["x"] - t[0], p["y"] - t[1]), p) for p in F.panos()[0]]
    P = [q for q in P if o.dist[0] < q[0] < o.dist[1]]
    if o.hiver:
        P = [q for q in P if str(q[1].get("date", ""))[5:7] in ("12", "01", "02", "03", "04")]
    # Prises de vue réparties autour de la cible, les plus proches d'abord.
    P.sort(key=lambda q: q[0])
    keep = []
    for s, p in P:
        b = np.degrees(np.arctan2(p["x"] - t[0], p["y"] - t[1]))
        if all(abs((b - k + 180) % 360 - 180) > 12 or abs(s - ks) > 9 for k, ks, _ in keep):
            keep.append((b, s, p))
        if len(keep) == o.n:
            break
    out = []
    for b, s, p in keep:
        i = view(p, t, o.fov, (600, 800))
        cv2.putText(i, f"{s:.0f} m, {str(p.get('date', ''))[:7]}", (10, 785), 0, 0.7, (0, 255, 255), 2)
        out.append(i)
    n = max(1, (len(out) + 1) // 2)
    while len(out) < 2 * n:
        out.append(np.zeros((800, 600, 3), "u1"))
    cv2.imwrite(o.out, np.vstack([np.hstack(out[:n]), np.hstack(out[n:])]))
    print(len(keep), "vues sur", len(P))
