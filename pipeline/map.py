"""Carte des îlots, avec rues et repère local -> docs/carte-ilots.png ; option : îlot à agrandir."""
import sys

import geopandas as gpd
from PIL import Image, ImageDraw, ImageFont

from blocks import topo
from config import DETAIL, ROOT, WORK


def main(block=None, out=None):
    b, g = gpd.read_file(WORK / "blocks.gpkg"), gpd.read_file(WORK / "buildings.gpkg")
    x0, y0, x1, y1 = (-470, -240, 560, 680)
    if block:
        x0, y0, x1, y1 = b[b.block == block].buffer(12).total_bounds
    s = 1900 / max(x1 - x0, y1 - y0)
    im = Image.new("RGB", (int((x1 - x0) * s), int((y1 - y0) * s)), "white")
    d, f, F = ImageDraw.Draw(im), ImageFont.load_default(13), ImageFont.load_default(20)

    def fill(gs, col, out=None):
        for q in gs:
            for p in getattr(q, "geoms", [q]):
                if p.geom_type == "Polygon" and len(p.exterior.coords) > 2:
                    d.polygon([((x - x0) * s, (y1 - y) * s) for x, y in p.exterior.coords], fill=col, outline=out)
    fill(topo("doref.dr_rts_hydrographie").geometry, (170, 205, 235))
    fill(b.geometry, (243, 236, 220), (150, 130, 100))
    fill(g[~g.detail].geometry, (222, 214, 205))
    fill(g[g.detail].geometry, (205, 165, 125), (120, 80, 40))
    done = []
    for _, r in topo("doref.dr_rts_denom_voirie").iterrows():
        m, t = r.geometry.representative_point(), str(r.texte)
        if any(t == q and abs(m.x - x) + abs(m.y - y) < 150 for q, x, y in done):
            continue
        done.append((t, m.x, m.y))
        d.text(((m.x - x0) * s, (y1 - m.y) * s), t, fill=(0, 70, 160), font=f, anchor="mm")
    if block:
        for _, r in g[g.block == block].iterrows():
            c = r.geometry.representative_point()
            d.text(((c.x - x0) * s, (y1 - c.y) * s), r.id[2:], fill=(160, 0, 60), font=F, anchor="mm")
    else:
        for _, r in b[b.detail].iterrows():
            d.text(((r.cx - x0) * s, (y1 - r.cy) * s), r.block, fill=(200, 0, 60), font=F, anchor="mm")
        d.line([((x - x0) * s, (y1 - y) * s) for x, y in DETAIL + DETAIL[:1]], fill=(200, 0, 60), width=3)
    im.save(out or ROOT / "docs" / "carte-ilots.png", optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
