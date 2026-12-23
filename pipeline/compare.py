"""Photo de rue et modèle côte à côte, depuis la même position : l'outil de reprise d'une façade.

    PYTHONPATH=pipeline:blender python pipeline/compare.py 2B813064_04 [--u 7 --z 12] [--fov 60] [--view 0] [--size 640 800] [--out f.jpg]

u, z : point visé (abscisse depuis la gauche, altitude) ; par défaut le milieu de la façade. --view : photo du relevé (0 = la meilleure).
Un seul rendu à la fois (verrou), environ 20 à 40 s.
"""
import argparse
import fcntl
import json
import math
import os

import cv2
import numpy as np

import facades as FC
import look
import shell
from config import ROOT, WORK
from krut import facade, render, roof, turret
from krut.mesh import Frame, Mesh


def model(bid, state):
    m = Mesh()
    if state["mass"]["type"] == "lod2":
        roof.build(m, shell.load(state["mass"].get("of", bid)), state, 0)
        turret.cut_out(m, state)
    facade.build_all(m, state.get("facades", []), 0)
    turret.build(m, state, 0)
    return m


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("key")
    a.add_argument("--u", type=float)
    a.add_argument("--z", type=float)
    a.add_argument("--fov", type=float, default=60, help="angle vertical, degrés")
    a.add_argument("--view", type=int, default=0)
    a.add_argument("--size", type=int, nargs=2, default=(640, 800))
    a.add_argument("--samples", type=int, default=12)
    a.add_argument("--out")
    o = a.parse_args()
    bid = o.key.split("_")[0]
    st = json.loads((ROOT / "data" / "buildings" / f"{bid}.json").read_text())["states"][-1]
    f = next(f for f in st["facades"] if f["key"] == o.key)
    F = Frame(f["a"], f["b"])
    tgt = F(F.L / 2 if o.u is None else o.u, (f["z0"] + f["z1"]) / 2 if o.z is None else o.z)
    views = next(x for x in json.loads((WORK / "facades" / f"{bid}.json").read_text()) if x["key"] == o.key)["views"]
    v = views[min(o.view, len(views) - 1)]
    p = next(x for x in FC.panos()[0] if x["id"] == v["pano"])
    s = v["shift"]
    p = {**p, "x": p["x"] + s[0], "y": p["y"] + s[1], "alt": p["alt"] + s[2]}
    w, h = o.size
    photo = look.view(p, tgt, o.fov, (w, h))
    out = o.out or str(WORK / "check" / f"cmp_{o.key}.jpg")
    with open("/tmp/krut-compare.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hfov = 2 * math.degrees(math.atan(math.tan(math.radians(o.fov) / 2) * max(w, h) / h))
        az = math.degrees(math.atan2(F.n[0], F.n[1]))
        render.preview(model(bid, st), out + ".png", tuple(FC.cam(p)), tuple(tgt), fov=hfov, res=(w, h), samples=o.samples, sun_az=az + 40, sun_el=45, ground_z=f["z0"] - 0.02)
    im = cv2.imread(out + ".png")
    os.remove(out + ".png")
    cv2.imwrite(out, np.hstack([photo, np.full((h, 8, 3), 255, "u1"), im]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, v["date"], f"{len(views)} vues")
