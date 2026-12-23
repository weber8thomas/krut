"""Rasters 25 cm tirés du LiDAR 2025 -> data/work/rasters.npz

sol (classe 2), bati (classe 6, point le plus haut), veg (classes 3 à 5, point le plus haut).
Ligne 0 au nord, repère local ; NaN sans mesure.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import ORIGIN, RAW, WORK, bbox_cc48

RES = 0.25
MARGIN = 60


def extent():
    x0, y0, x1, y1 = bbox_cc48(MARGIN)
    return (np.floor(x0 - ORIGIN[0]), np.floor(y0 - ORIGIN[1]), np.ceil(x1 - ORIGIN[0]), np.ceil(y1 - ORIGIN[1]))


def one(path):
    import laspy

    x0, y0, x1, y1 = extent()
    W, H = int((x1 - x0) / RES), int((y1 - y0) / RES)
    out = {k: np.full((H, W), v, "f4") for k, v in (("sol", np.inf), ("bati", -np.inf), ("veg", -np.inf))}
    with laspy.open(path) as f:
        for c in f.chunk_iterator(8_000_000):
            x, y, z = np.asarray(c.x) - ORIGIN[0], np.asarray(c.y) - ORIGIN[1], np.asarray(c.z) - ORIGIN[2]
            j, i = ((x - x0) / RES).astype(int), ((y1 - y) / RES).astype(int)
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            cls = np.asarray(c.classification)
            for k, m, fn in (("sol", cls == 2, np.minimum), ("bati", cls == 6, np.maximum),
                             ("veg", (cls >= 3) & (cls <= 5), np.maximum)):
                s = ok & m
                fn.at(out[k], (i[s], j[s]), z[s].astype("f4"))
    return out


if __name__ == "__main__":
    res = None
    with ProcessPoolExecutor(4) as ex:
        for o in ex.map(one, map(str, sorted((RAW / "lidar2025").glob("*.laz")))):
            res = o if res is None else dict(sol=np.minimum(res["sol"], o["sol"]), bati=np.maximum(res["bati"], o["bati"]),
                                             veg=np.maximum(res["veg"], o["veg"]))
    for k in res:
        res[k][~np.isfinite(res[k])] = np.nan
    np.savez(WORK / "rasters.npz", extent=np.array(extent()), res=RES, **res)
    print({k: (v.shape, round(float(np.nanmin(v)), 1), round(float(np.nanmax(v)), 1), f"{np.isfinite(v).mean():.0%}") for k, v in res.items()})
