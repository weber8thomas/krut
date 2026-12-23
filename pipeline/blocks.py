"""Îlots du quartier -> data/work/blocks.gpkg, et bloc de rattachement de chaque bâtiment."""
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import unary_union

from config import CRS, ORIGIN, WORK, bbox_cc48, detail_polygon

TOPO = WORK / "referentiel_topo_simplifie.gpkg"


def topo(layer, margin=40):
    x0, y0, x1, y1 = bbox_cc48(margin)
    crs = gpd.read_file(TOPO, layer=layer, rows=1).crs
    from pyproj import Transformer
    bb = Transformer.from_crs(CRS, crs, always_xy=True).transform_bounds(x0, y0, x1, y1)
    g = gpd.read_file(TOPO, layer=layer, bbox=bb).to_crs(CRS)
    g["geometry"] = g.translate(-ORIGIN[0], -ORIGIN[1]).force_2d()
    return g.set_crs(None, allow_override=True)


def main():
    par = topo("doref.dr_rts_parcelle")
    u = unary_union(par.geometry.make_valid().buffer(0.4)).buffer(-0.9)
    polys = [Polygon(p.exterior) for p in getattr(u, "geoms", [u]) if p.area > 150]
    b = gpd.GeoDataFrame(geometry=polys)
    b["cx"], b["cy"] = b.centroid.x, b.centroid.y
    # Numérotation stable du nord au sud puis d'ouest en est.
    b["k"] = (-(b.cy // 60)).astype(int)
    b = b.sort_values(["k", "cx"]).reset_index(drop=True)
    b["block"] = [f"B{i + 1:03d}" for i in b.index]
    b = b.drop(columns=["k"])
    b["detail"] = b.representative_point().within(detail_polygon())
    b.to_file(WORK / "blocks.gpkg", driver="GPKG")
    g = gpd.read_file(WORK / "buildings.gpkg", layer="lod2")
    pts = gpd.GeoDataFrame(g[["id"]], geometry=g.representative_point())
    j = gpd.sjoin(pts, b[["block", "geometry"]], how="left").drop_duplicates("id").set_index("id")
    g["block"] = g.id.map(j.block)
    miss = g.block.isna()
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss], b[["block", "geometry"]]).drop_duplicates("id").set_index("id")
        g.loc[miss, "block"] = g.id[miss].map(near.block)
    g["detail"] = g.representative_point().within(detail_polygon())
    g.to_file(WORK / "buildings.gpkg", driver="GPKG", layer="lod2")
    print(len(b), "îlots ;", g.groupby("block").size().describe().round(1).to_dict(),
          "; détaillés :", int(g.detail.sum()), "bâtiments dans", int(b.detail.sum()), "îlots")


if __name__ == "__main__":
    main()
