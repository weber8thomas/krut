"""Sol au pied des murs : d'où partent les étages.

Beaucoup de volumes de la maquette descendent sous la rue. Le bas d'un mur est donc le plus haut entre le pied
du volume et le sol réel devant CE mur, pris sur le plan de sol de l'époque, sinon sur le LiDAR.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[2] / "data" / "work"


@lru_cache(maxsize=1)
def lidar():
    with np.load(WORK / "rasters.npz") as d:
        return d["sol"], d["extent"]


def soil(epoch, xy):
    """Altitude du sol de l'époque aux points xy : plan de sol, sinon LiDAR, sinon nan."""
    xy = np.asarray(xy, "f8").reshape(-1, 2)
    out = np.full(len(xy), np.nan)
    if epoch and (WORK / "ground" / f"{epoch}.npz").exists():
        import shapely

        from .ground import plan

        P = plan(epoch)
        _, tree, att = P.lod(2)
        i, k = tree.query(shapely.points(xy), predicate="intersects")
        for c in set(att["champ"][k]) if len(k) else ():
            if c >= 0:  # pas l'eau
                j = i[att["champ"][k] == c]
                out[j] = np.fmax(out[j], P.z(c, xy[j]))  # sous un pont, le dessus
    bad = ~np.isfinite(out)
    if bad.any() and (WORK / "rasters.npz").exists():
        z, e = lidar()
        r, c = ((e[3] - xy[bad, 1]) * 4).astype(int), ((xy[bad, 0] - e[0]) * 4).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < z.shape[0]) & (c < z.shape[1])
        v = np.full(bad.sum(), np.nan)
        v[ok] = z[r[ok], c[ok]]
        out[bad] = v
    return out


def foot(epoch, a, b, base=-np.inf, out=0.8):
    """Bas du mur a-b, fonction de u : le plus haut du pied du volume et du sol devant CE mur ; rue et cour diffèrent."""
    a, b = np.asarray(a[:2], "f8"), np.asarray(b[:2], "f8")
    L = max(math.dist(a, b), 1e-6)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    u = np.linspace(0.05, 0.95, max(3, min(int(L / 1.5) + 1, 40))) * L
    z = soil(epoch, a + t * u[:, None] + n * out)
    ok = np.isfinite(z)
    if not ok.any():
        return lambda x: np.full(np.shape(x), base) if np.shape(x) else base
    z = np.interp(u, u[ok], z[ok])
    if len(z) >= 5:  # un muret ou une marche ne compte pas
        z = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(z, 2, "edge"), 5), axis=1)
    return lambda x: np.maximum(np.interp(x, u, z), base)


def wall_base(epoch, a, b, low):
    """Altitude d'où partent les étages supposés du mur a-b : une seule valeur, au point le plus haut du trottoir, jamais sous `low`."""
    return float(np.max(foot(epoch, a, b, low)(np.linspace(0, math.dist(a[:2], b[:2]), 9))))


def raised(ops, low, least=0.6):
    """Baies au-dessus du sol : coupées au ras de `low(u)`, ôtées s'il n'en reste presque rien."""
    out = []
    for u, z, w, h, *rest in ops:
        lo = max(z, float(low(u)))
        if z + h - lo >= min(least, h) - 1e-9:
            out.append((u, lo, w, z + h - lo, *rest))
    return out
