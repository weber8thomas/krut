"""Télécharge les données brutes et tient data/manifest.json à jour.

    python pipeline/fetch.py [groupe ...]     (sans argument : tout)

Chaque fichier est repris s'il est interrompu, puis inscrit au manifeste avec
son adresse, sa taille, son empreinte SHA-256, sa licence et son crédit.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import requests

from config import BBOX_WGS84, RAW, ROOT, bbox_cc48

MANIFEST = ROOT / "data" / "manifest.json"
LOCK = threading.Lock()
LO2 = "Licence Ouverte 2.0"
EMS = "Ville et Eurométropole de Strasbourg"
ODS = "https://data.strasbourg.eu/api/explore/v2.1/catalog/datasets"
WMS = "https://www.datagrandest.fr/geoserver/ems/ows"
UA = {"User-Agent": "krutenau-3d/0.1"}


def get(url, stream=False, tries=7, **kw):
    for i in range(tries):
        try:
            r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=90, stream=stream, **kw)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
        except requests.HTTPError:
            raise
        except requests.RequestException:
            pass
        time.sleep(min(2**i, 30))
    raise RuntimeError(f"échec après {tries} essais : {url}")


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for i in range(12):
        have = part.stat().st_size if part.exists() else 0
        try:
            h = {**UA, **({"Range": f"bytes={have}-"} if have else {})}
            with requests.get(url, headers=h, stream=True, timeout=90) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for c in r.iter_content(1 << 20):
                        f.write(c)
                total = r.headers.get("Content-Range", "").rpartition("/")[2] or r.headers.get("Content-Length")
                if total and total.isdigit() and part.stat().st_size < int(total):
                    continue
            break
        except requests.RequestException:
            time.sleep(min(2**i, 30))
    else:
        raise RuntimeError(f"échec : {url}")
    part.rename(dest)


def record(dest, url, licence, credit, note=""):
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        while c := f.read(1 << 22):
            h.update(c)
    with LOCK, open(RAW / ".manifest.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        key = str(dest.relative_to(RAW))
        old = m.get(key, {})
        same = old.get("sha256") == h.hexdigest()
        m[key] = dict(url=url, bytes=dest.stat().st_size, sha256=h.hexdigest(), licence=licence,
                      credit=credit, fetched=old["fetched"] if same else str(date.today()), note=note)
        MANIFEST.write_text(json.dumps(dict(sorted(m.items())), ensure_ascii=False, indent=1) + "\n")


def ods_records(ds, where=None):
    x0, y0, x1, y1 = BBOX_WGS84
    where = where or f"in_bbox(geo_shape,{y0},{x0},{y1},{x1})"
    out, off = [], 0
    while True:
        d = get(f"{ODS}/{ds}/records", params=dict(where=where, limit=100, offset=off)).json()
        out += d["results"]
        off += 100
        if off >= d["total_count"]:
            return out


def file_job(url, rel, licence, credit, note=""):
    def run():
        dest = RAW / rel
        download(url, dest)
        record(dest, url, licence, credit, note)
        return rel
    return run


def maquette():
    return [file_job(r["url"], f"maquette2022/{r['dalle']}.zip", LO2, EMS, "Maquette 3D 2022, LoD2 texturé, OBJ")
            for r in ods_records("odata3d_maquette_2022")]


def lidar():
    return [file_job(r["url_copc"], f"lidar2025/{r['nomdalle']}.copc.laz", LO2, EMS, "LiDAR mars 2025, COPC")
            for r in ods_records("nuage_de_points_3d_2025")]


def psmv_mesh():
    return [file_job(r["obj"], f"photomaillage2017/{r['id_dalle']}.zip", LO2, EMS, "Photomaillage PSMV octobre 2017")
            for r in ods_records("odata3d_pm_psmv")]


def vectors():
    def ods(ds):
        def run():
            x0, y0, x1, y1 = BBOX_WGS84
            url = f"{ODS}/{ds}/exports/geojson"
            r = get(url, params=dict(where=f"in_bbox(geo_shape,{y0},{x0},{y1},{x1})"))
            dest = RAW / "vecteurs" / f"{ds}.geojson"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            record(dest, url, LO2, EMS)
            return ds
        return run

    def bdtopo(layer, name):
        def run():
            url, feats, i = "https://data.geopf.fr/wfs/ows", [], 0
            x0, y0, x1, y1 = BBOX_WGS84
            while True:
                d = get(url, params=dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=layer,
                        OUTPUTFORMAT="application/json", COUNT=1000, STARTINDEX=i,
                        BBOX=f"{x0},{y0},{x1},{y1},CRS:84", SRSNAME="CRS:84")).json()
                feats += d["features"]
                i += 1000
                if len(d["features"]) < 1000:
                    break
            dest = RAW / "vecteurs" / f"{name}.geojson"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(dict(type="FeatureCollection", features=feats)))
            record(dest, f"{url} ({layer})", LO2, "IGN, BD TOPO")
            return f"{name} {len(feats)}"
        return run

    jobs = [ods(d) for d in ("patrimoine_arbore", "psmv_infobulle", "mh_bati", "contours_psmv_unesco")]
    jobs.append(file_job("https://sig.strasbourg.eu/datastrasbourg/doref/referentiel_topo_simplifie_gpkg.zip",
                         "vecteurs/referentiel_topo_gpkg.zip", LO2, EMS, "Référentiel topographique simplifié"))
    jobs += [bdtopo("BDTOPO_V3:batiment", "bdtopo_batiment"), bdtopo("BDTOPO_V3:troncon_de_route", "bdtopo_route")]

    def osm():
        x0, y0, x1, y1 = BBOX_WGS84
        q = f"[out:json][timeout:80];nwr({y0},{x0},{y1},{x1});out body geom;"
        for u in ("https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                  "https://overpass-api.de/api/interpreter"):
            try:
                r = requests.post(u, data={"data": q}, headers=UA, timeout=100)
                r.raise_for_status()
                break
            except requests.RequestException:
                continue
        else:
            raise RuntimeError("Overpass indisponible")
        dest = RAW / "vecteurs" / "osm.json"
        dest.write_bytes(r.content)
        record(dest, u, "ODbL 1.0", "Contributeurs OpenStreetMap")
        return f"osm {len(r.json()['elements'])}"

    return jobs + [osm]


HISTO = {  # couche : (année, licence)
    "EMS_cadastre_allemand": ("1895", "non précisée, à demander à la Ville"),
    "EMS_Cadastre_napoleonien_1840": ("1840", "non précisée, à demander à la Ville"),
    "EMS_Carte_Strasbourg_1942": ("1942", "non précisée, à demander à la Ville"),
    "EMS_Carte_Strasbourg_1944": ("1944", "non précisée, à demander à la Ville"),
    "EMS_Ortho_1932": ("1932", LO2), "EMS_Ortho_1964": ("1964", LO2),
    "EMS_Ortho_1978": ("1978", LO2), "EMS_Ortho_1986": ("1986", LO2),
}


def historic(cell=100.0, gsd=0.05, layers=HISTO):
    """Mosaïque GeoTIFF (EPSG:3948) de chaque couche ancienne."""
    import io

    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin

    x0, y0, x1, y1 = (round(v / 10) * 10 for v in bbox_cc48())

    def one(layer):
        def run():
            year, lic = layers[layer]
            g = gsd if "Ortho" not in layer else 0.1
            dest = RAW / "historique" / f"{layer}.tif"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                W, H, n = int((x1 - x0) / g), int((y1 - y0) / g), int(cell / g)
                a = np.zeros((3, H, W), "uint8")

                def tile(ij):
                    i, j = ij
                    w, h = min(n, W - i), min(n, H - j)
                    bb = (x0 + i * g, y1 - (j + h) * g, x0 + (i + w) * g, y1 - j * g)
                    r = get(WMS, params=dict(service="WMS", version="1.1.1", request="GetMap", layers=layer, styles="",
                            srs="EPSG:3948", bbox=",".join(map(str, bb)), width=w, height=h, format="image/jpeg"))
                    a[:, j:j + h, i:i + w] = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).transpose(2, 0, 1)

                with ThreadPoolExecutor(4) as ex:
                    list(ex.map(tile, [(i, j) for i in range(0, W, n) for j in range(0, H, n)]))
                with rasterio.open(dest, "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8", crs="EPSG:3948",
                                   transform=from_origin(x0, y1, g, g), compress="jpeg", photometric="YCBCR", tiled=True) as d:
                    d.write(a)
            record(dest, f"{WMS} ({layer})", lic, EMS, f"État {year}, mosaïque WMS")
            return layer
        return run
    return [one(k) for k in layers]


GROUPS = dict(vecteurs=vectors, maquette=maquette, historique=historic, lidar=lidar, photomaillage=psmv_mesh)

if __name__ == "__main__":
    names = sys.argv[1:] or list(GROUPS)
    fails = 0
    for n in names:
        jobs = GROUPS[n]()
        t = time.time()
        with ThreadPoolExecutor(6 if n != "historique" else 2) as ex:
            for f in [ex.submit(j) for j in jobs]:
                try:
                    print("ok ", n, f.result(), flush=True)
                except Exception as e:  # un fichier en échec n'arrête pas les autres
                    fails += 1
                    print("ERR", n, repr(e)[:300], flush=True)
        print(f"-- {n} : {len(jobs)} éléments en {time.time() - t:.0f} s", flush=True)
    sys.exit(bool(fails))
