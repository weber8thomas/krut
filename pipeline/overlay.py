"""Planches de contrôle : emprises de la maquette sur une couche ancienne ou sur le LiDAR.

    python pipeline/overlay.py COUCHE x0 y0 x1 y1 sortie.png   (repère local, mètres)
    COUCHE : nom dans data/raw/historique, ou « lidar »
"""
import sys

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.windows import from_bounds

from config import ORIGIN, RAW, WORK


def base(layer, x0, y0, x1, y1, px):
    W, H = int((x1 - x0) * px), int((y1 - y0) * px)
    if layer != "lidar":
        with rasterio.open(RAW / "historique" / f"{layer}.tif") as d:
            w = from_bounds(x0 + ORIGIN[0], y0 + ORIGIN[1], x1 + ORIGIN[0], y1 + ORIGIN[1], d.transform)
            return Image.fromarray(d.read((1, 2, 3), window=w, out_shape=(3, H, W), boundless=True).transpose(1, 2, 0))
    from lidar import read_window
    p = read_window(x0, y0, x1, y1)
    z = np.full((H, W), np.nan)
    i = np.clip(((y1 - p["y"]) * px).astype(int), 0, H - 1)
    j = np.clip(((p["x"] - x0) * px).astype(int), 0, W - 1)
    o = np.argsort(p["z"])
    z[i[o], j[o]] = p["z"][o]
    z = np.nan_to_num(z, nan=np.nanmin(z))
    gy, gx = np.gradient(z, 1 / px)
    s = np.clip((1 - gx + gy) / np.sqrt(1 + gx**2 + gy**2) / 1.8, 0, 1)
    return Image.fromarray((s * 255).astype("uint8")).convert("RGB")


def main():
    layer, x0, y0, x1, y1, out = sys.argv[1], *map(float, sys.argv[2:6]), sys.argv[6]
    px = 1400 / max(x1 - x0, y1 - y0)
    im = base(layer, x0, y0, x1, y1, px)
    d = ImageDraw.Draw(im)
    g = gpd.read_file(WORK / "buildings.gpkg")
    for _, r in g.cx[x0:x1, y0:y1].iterrows():
        for q in getattr(r.geometry, "geoms", [r.geometry]):
            if q.geom_type == "Polygon":
                d.line([((x - x0) * px, (y1 - y) * px) for x, y in q.exterior.coords], fill=(230, 0, 120), width=2)
        c = r.geometry.representative_point()
        if "--ids" in sys.argv:
            d.text(((c.x - x0) * px - 20, (y1 - c.y) * px), r.id, fill=(0, 60, 255))
    im.save(out)


if __name__ == "__main__":
    main()
