"""Construit data/work/buildings.gpkg : une ligne par bâtiment de la maquette 2022.

Lit les OBJ LoD2 dans les archives, les ramène dans le repère local, en tire
l'emprise au sol et les hauteurs, puis rattache les attributs BD TOPO et OSM.
"""
from __future__ import annotations

import io
import json
import re
import zipfile

import geopandas as gpd
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from config import CRS, ORIGIN, RAW, WORK, bbox_cc48

OBJ_OFFSET = (2035000.0, 7255000.0, 0.0)  # décalage des OBJ 2018 et 2022, vérifié sur le LiDAR


def read_obj(text: str):
    """Renvoie sommets (repère local), UV, et faces [(iv, ivt), ...]."""
    v, vt, faces = [], [], []
    for line in text.splitlines():
        if line.startswith("v "):
            v.append([float(c) for c in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(c) for c in line.split()[1:3]])
        elif line.startswith("f "):
            f = [p.split("/") for p in line.split()[1:]]
            faces.append(([int(p[0]) - 1 for p in f], [int(p[1]) - 1 if len(p) > 1 and p[1] else 0 for p in f]))
    v = np.array(v).reshape(-1, 3) + np.array(OBJ_OFFSET) - np.array(ORIGIN)
    return v, np.array(vt).reshape(-1, 2), faces


def footprint(v, faces):
    """Emprise : union des faces non verticales projetées au sol."""
    polys = []
    for f, _ in faces:
        p = v[f]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(p) >= 3 else np.zeros(3)
        if abs(n[2]) > 1e-3 * (np.linalg.norm(n) + 1e-9):
            q = Polygon(p[:, :2])
            q = q if q.is_valid else make_valid(q)
            if q.area > 1e-3:
                polys.append(q.buffer(0.02, join_style="mitre"))
    if not polys:
        return None
    u = unary_union(polys).buffer(-0.02, join_style="mitre")
    parts = [g for g in getattr(u, "geoms", [u]) if g.geom_type == "Polygon" and g.area > 1]
    return make_valid(unary_union(parts).simplify(0.05)).buffer(0) if parts else None


def iter_lod2():
    for z in sorted((RAW / "maquette2022").glob("*.zip")):
        with zipfile.ZipFile(z) as a:
            for n in a.namelist():
                if re.search(r"LOD2/2B[^/]*\.obj$", n):
                    yield z.stem, n, a.read(n).decode("latin1")


def main():
    x0, y0, x1, y1 = bbox_cc48()
    zone = box(x0 - ORIGIN[0], y0 - ORIGIN[1], x1 - ORIGIN[0], y1 - ORIGIN[1])
    rows = []
    for tile, name, text in iter_lod2():
        v, _, faces = read_obj(text)
        if not len(v) or not box(*v[:, :2].min(0), *v[:, :2].max(0)).intersects(zone):
            continue
        fp = footprint(v, faces)
        if fp is None or fp.is_empty:
            continue
        rows.append(dict(id=name.rsplit("/", 1)[1][:-4], tile=tile, zmin=v[:, 2].min(), zmax=v[:, 2].max(),
                         nfaces=len(faces), geometry=fp))
    g = gpd.GeoDataFrame(rows, crs=None).drop_duplicates("id").reset_index(drop=True)

    def local(path, **kw):
        d = gpd.read_file(path, **kw).to_crs(CRS)
        d["geometry"] = d.translate(-ORIGIN[0], -ORIGIN[1]).force_2d().make_valid().buffer(0)
        return d.set_crs(None, allow_override=True)

    # Rattachement par plus grand recouvrement.
    def attach(src, cols, prefix):
        src = src[src.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
        sidx = src.sindex
        for c in cols:
            g[prefix + c] = None
        g[prefix + "cover"] = 0.0
        for i, geom in enumerate(g.geometry):
            best, cov = None, 0
            for j in sidx.query(geom, predicate="intersects"):
                a = geom.intersection(src.geometry[j]).area / geom.area
                if a > cov:
                    best, cov = j, a
            if best is not None and cov > 0.3:
                for c in cols:
                    g.at[i, prefix + c] = src.at[best, c] if c in src else None
                g.at[i, prefix + "cover"] = round(cov, 2)

    bt = local(RAW / "vecteurs" / "bdtopo_batiment.geojson")
    attach(bt, ["cleabs", "date_d_apparition", "nombre_d_etages", "hauteur", "materiaux_des_murs",
                "materiaux_de_la_toiture", "usage_1", "identifiants_rnb"], "bt_")
    for c in g.columns:
        if g[c].dtype == object and c != "geometry":
            g[c] = g[c].map(lambda x: None if x is None or x != x else str(x))
    WORK.mkdir(parents=True, exist_ok=True)
    g.to_file(WORK / "buildings.gpkg", driver="GPKG", layer="lod2")
    print(len(g), "bâtiments ;", int((g.bt_cover > 0).sum()), "rattachés BD TOPO ;",
          int(g.bt_date_d_apparition.notna().sum()), "datés")


if __name__ == "__main__":
    main()
