"""Écart horizontal entre les murs de la maquette 2022 et le LiDAR 2025.

    python pipeline/check_walls.py B099 [B114 ...]

Pour chaque mur extérieur de plus de 3 m, prend les points situés à moins de 1 m du plan, à mi-hauteur
(hors rez-de-chaussée et corniche), et mesure la distance signée du pic de densité au plan.
"""
import sys

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

import shell
from config import WORK
from lidar import read_window


def walls(sh):
    """(a, b, n, z0, z1) des faces verticales d'au moins 3 m de large et 4 m de haut."""
    for f in sh["faces"]:
        p = np.asarray(sh["v"][f])
        n = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
        L = np.linalg.norm(n)
        if L < 1e-6 or abs(n[2] / L) > 0.05:
            continue
        n = n[:2] / np.linalg.norm(n[:2])
        t = np.array([-n[1], n[0]])
        u = p[:, :2] @ t
        z0, z1 = p[:, 2].min(), p[:, 2].max()
        if np.ptp(u) >= 3 and z1 - z0 >= 4:
            o = n * (p[0, :2] @ n)
            yield o + t * u.min(), o + t * u.max(), n, z0, z1


def offset(xyz, w):
    a, b, n, z0, z1 = w
    L = np.linalg.norm(b - a)
    t = (b - a) / L
    d = xyz[:, :2] - a
    u, h = d @ t, d @ n
    s = (u > 0.4) & (u < L - 0.4) & (abs(h) < 1) & (xyz[:, 2] > z0 + 3) & (xyz[:, 2] < z1 - 0.8)
    if s.sum() < 60:
        return None
    c, e = np.histogram(h[s], np.arange(-1, 1.01, 0.05))
    c = np.convolve(c, [1, 1, 1], "same")
    k = int(c.argmax())
    m = (e[k] + e[k + 1]) / 2
    near = h[s][abs(h[s] - m) < 0.12]
    # Un vrai mur concentre ses points ; sinon c'est un arbre, une cour ou un mur mitoyen.
    return float(np.median(near)) if len(near) > 0.35 * s.sum() else None


if __name__ == "__main__":
    b = gpd.read_file(WORK / "blocks.gpkg").set_index("block").geometry
    t = shell.table()
    al = []
    for k in sys.argv[1:]:
        x0, y0, x1, y1 = b[k].bounds
        pts = read_window(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
        xyz = np.stack([pts["x"], pts["y"], pts["z"]], 1).astype("f4")
        del pts
        edge = b[k].exterior
        for bid in t[t.block == k].index:
            for w in walls(shell.load(bid)):
                o = offset(xyz, w)
                if o is not None:
                    mid = (w[0] + w[1]) / 2
                    al.append((o, edge.distance(Point(mid)) < 0.6, bid, np.linalg.norm(w[1] - w[0]), *mid))
        r = [x for x in al if t.block[x[2]] == k]
        for name, q in (("rue", True), ("cour ou mitoyen", False)):
            v = np.array([x[0] for x in r if x[1] == q])
            if len(v):
                print(f"{k} {name} : {len(v)} murs, écart médian {np.median(abs(v)) * 100:.0f} cm, {np.mean(abs(v) < 0.2) * 100:.0f} % sous 20 cm, biais {np.median(v) * 100:+.0f} cm", flush=True)
        for x in sorted((x for x in r if x[1] and abs(x[0]) >= 0.2), key=lambda x: -abs(x[0]))[:8]:
            print(f"    {x[2]} : {x[0] * 100:+.0f} cm, mur de {x[3]:.1f} m vers ({x[4]:.0f}, {x[5]:.0f})")
    v = np.array([x[0] for x in al if x[1]])
    if len(v):
        print(f"Total rue : {len(v)} murs, médiane {np.median(abs(v)) * 100:.0f} cm, {np.mean(abs(v) < 0.2) * 100:.0f} % sous 20 cm")
