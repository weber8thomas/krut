"""Photo d'archive et reconstitution côte à côte, prises du même endroit : l'outil de reprise des époques passées.

    PYTHONPATH=pipeline:blender python pipeline/archive.py jdp10-1920-facades [--cam x=139 y=33 heading=204 fov=54] [--width 1000] [--mix] [--out f.jpg]

La prise de vue vient de data/poses/ (pipeline/pose.py), sinon du relevé dans data/images.json ; --cam essaie une autre position sans rien écrire.
Le modèle montre l'année exacte de la photo, pas celle de l'époque.
--mix ajoute une troisième image : les contours du modèle en rouge sur la photo. Un seul rendu à la fois (verrou).
"""
import argparse
import fcntl
import json
import math
import re

import cv2
import geopandas as gpd
import numpy as np
from shapely.geometry import Point, Polygon

import assemble
import pose
from config import ROOT, WORK
from krut import render
from krut.mesh import Mesh


def year(date):
    """« vers 1920 » -> 1920 ; « années 1920 » -> 1925."""
    y = int(re.search(r"1[89]\d\d", str(date)).group())
    return y + 5 if "années" in str(date) else y


def epoch(y):
    """Époque du site la plus proche : elle donne le sol, les arbres et le mobilier."""
    return min(assemble.EPOCHS, key=lambda e: abs(assemble.EPOCHS[e]["year"] - y))


def cone(c, w, reach=260):
    """Champ au sol d'une photo large de w pixels. Sur une photo recadrée, l'axe `cx` n'est pas au milieu : chaque bord a son angle."""
    k = w / 2 / math.tan(math.radians(c["fov"]) / 2)
    a, m = math.radians(c["heading"]), math.radians(6)
    edges = [math.atan((u - w / 2 - c["cx"]) / k) for u in (0, w)]
    return Polygon([(c["x"], c["y"])] + [(c["x"] + reach * math.sin(a + t), c["y"] + reach * math.cos(a + t)) for t in np.linspace(edges[0] - m, edges[1] + m, 9)])


def scene(c, y, w, detail=55, bare=False):
    """Tous les bâtiments debout l'année y dans le champ, fins jusqu'à `detail` mètres, simplifiés au-delà de 110 m."""
    b = gpd.read_file(WORK / "blocks.gpkg")
    see, eye, m = cone(c, w), Point(c["x"], c["y"]), Mesh()
    t = assemble.shell.table()

    def seen(bid):
        r = assemble.record(bid)
        q = t.geometry.get(bid) if bid in t.index else None
        if q is None and r:
            q = Polygon(r["states"][0]["mass"]["footprint"])
        return q is None or q.buffer(0).intersects(see)

    cells = assemble.cells().geometry
    for k in b.block:
        cell = cells[k]
        if not cell.intersects(see):
            continue
        d = cell.distance(eye)
        lod = 0 if d < detail else 1 if d < 110 else 2
        m.extend(assemble.compose(k, epoch(y), lod, ground=not bare, year=y, keep=seen)[0])
    return m


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("id")
    a.add_argument("--cam", nargs="*", default=[])
    a.add_argument("--width", type=int, default=900)
    a.add_argument("--samples", type=int, default=12)
    a.add_argument("--year", type=int)
    a.add_argument("--bare", action="store_true", help="sans sol ni arbres : plus rapide")
    a.add_argument("--mix", action="store_true")
    a.add_argument("--out")
    o = a.parse_args()
    im = json.loads((ROOT / "data" / "images.json").read_text())
    im = im.get("images", im)[o.id]
    c = {**dict.fromkeys(pose.KEYS, 0.0), **(pose.camera(o.id) or {}), **{k: float(v) for k, v in (q.split("=") for q in o.cam)}}
    photo = cv2.imread(str(ROOT / im["file"]))
    h, w = photo.shape[:2]
    W, H = o.width, round(o.width * h / w)
    photo = cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA)
    y = o.year or year(im["date"])
    eye, ax = (c["x"], c["y"], c["z"]), pose.axes(c)
    at = tuple(np.array(eye) + 20 * ax[2])
    s = 1 / max(w, h)
    out = o.out or str(WORK / "check" / f"arch_{o.id}.jpg")
    big = 2 * math.degrees(math.atan(math.tan(math.radians(c["fov"]) / 2) * max(W, H) / W))
    with open("/tmp/krut-compare.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m = scene(c, y, w, bare=o.bare)
        render.preview(m, out + ".png", eye, at, fov=big, res=(W, H), samples=o.samples, axes=ax, shift=(-c["cx"] * s, c["cy"] * s), sun_az=c["heading"] + 150, sun_el=42, ground_z=c["z"] - 1.7 if o.bare else None)
    im3 = cv2.imread(out + ".png")
    row = [photo, im3]
    if o.mix:
        e = cv2.dilate(cv2.Canny(cv2.GaussianBlur(im3, (3, 3), 0), 60, 140), np.ones((2, 2), "u1"))
        q = photo.copy()
        q[e > 0] = (40, 40, 255)
        row.append(q)
    gap = np.full((H, 8, 3), 255, "u1")
    cv2.imwrite(out, np.hstack([x for r in row for x in (r, gap)][:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, "année", y, "époque du sol", epoch(y))
