"""Index des photos de rue Panoramax du quartier -> data/work/panos.json"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

from pyproj import Transformer

from config import BBOX_WGS84, CRS, ORIGIN, WORK
from fetch import get

API = "https://api.panoramax.xyz/api/search"
GEOID = 48.45  # hauteur ellipsoïdale moins altitude NGF à Strasbourg, ajustée sur le sol LiDAR


def cell(b):
    d = get(API, params=dict(bbox=",".join(f"{v:.7f}" for v in b), limit=1000)).json()["features"]
    if len(d) < 1000:
        return d
    x0, y0, x1, y1 = b
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    return sum((cell(c) for c in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1))), [])


def num(s):
    a, _, b = str(s).partition("/")
    return float(a) / float(b or 1)


def main():
    x0, y0, x1, y1 = BBOX_WGS84
    n = 10
    cells = [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * j / n, x0 + (x1 - x0) * (i + 1) / n, y0 + (y1 - y0) * (j + 1) / n)
             for i in range(n) for j in range(n)]
    with ThreadPoolExecutor(6) as ex:
        feats = {f["id"]: f for fs in ex.map(cell, cells) for f in fs}
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    out = []
    for f in feats.values():
        p, e = f["properties"], f["properties"].get("exif", {})
        w = (p.get("pers:interior_orientation", {}).get("sensor_array_dimensions") or [0, 0])
        x, y = t.transform(*f["geometry"]["coordinates"])
        # Coordonnées EXIF plus précises que la géométrie arrondie, quand elles existent.
        alt = num(e["Exif.GPSInfo.GPSAltitude"]) if "Exif.GPSInfo.GPSAltitude" in e else None
        out.append(dict(id=f["id"], seq=f["collection"], date=p["datetime"][:10], x=round(x - ORIGIN[0], 3), y=round(y - ORIGIN[1], 3),
                        alt=alt, heading=num(e["Exif.GPSInfo.GPSImgDirection"]) if "Exif.GPSInfo.GPSImgDirection" in e else p.get("view:azimuth"), pitch=p.get("pers:pitch"), roll=p.get("pers:roll"),
                        w=w[0], h=w[1], pano=e.get("Xmp.GPano.ProjectionType") == "equirectangular" or w[0] == 2 * w[1] != 0,
                        licence=p.get("license"), author=(f.get("providers") or [{}])[0].get("name"),
                        camera=e.get("Exif.Image.Model"), hd=f["assets"]["hd"]["href"], sd=f["assets"]["sd"]["href"]))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "panos.json").write_text(json.dumps(out))
    print(len(out), "photos,", sum(o["pano"] for o in out), "panoramas")


if __name__ == "__main__":
    main()
