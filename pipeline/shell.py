"""Accès à la géométrie texturée d'un bâtiment de la maquette 2022."""
from functools import lru_cache

import cv2
import geopandas as gpd
import numpy as np

from config import WORK


@lru_cache
def table():
    return gpd.read_file(WORK / "buildings.gpkg").set_index("id")


def load(bid):
    """dict(v (N,3) repère local, faces [[i...]], uv [[(s,t)...]], tex image BGR, row ligne de buildings.gpkg)."""
    from facades import lod2

    r = table().loc[bid]
    v, vt, faces, tex = lod2(r.tile, bid)
    return dict(id=bid, v=v, faces=[f for f, _ in faces], uv=[vt[t] for _, t in faces], tex=tex, row=r)


def face_color(sh, i, q=50):
    """Couleur médiane (sRGB 0..1) de la texture sous la face i."""
    H, W = sh["tex"].shape[:2]
    p = np.stack([sh["uv"][i][:, 0] * W, (1 - sh["uv"][i][:, 1]) * H], 1).astype("i4")
    x, y, w, h = cv2.boundingRect(p)
    x, y = max(x, 0), max(y, 0)
    c = sh["tex"][y:y + h, x:x + w]
    if not c.size:
        return (0.6, 0.6, 0.6)
    m = np.zeros(c.shape[:2], "u1")
    cv2.fillPoly(m, [p - (x, y)], 1)
    px = c[m > 0]
    return tuple(np.percentile(px, q, axis=0)[::-1] / 255) if len(px) else (0.6, 0.6, 0.6)
