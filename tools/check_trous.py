"""Trous dans les maisons, vus de la rue : depuis les points de vue des photos de 2026, un rayon ne doit jamais toucher d'abord l'envers d'un mur.

    PYTHONPATH=pipeline:blender python tools/check_trous.py volumes [k n]   # niveau 2 de chaque îlot, part k sur n -> build/trous/
    PYTHONPATH=pipeline:blender python tools/check_trous.py                 # la mesure, maison par maison
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "trous"


def volumes(k=0, n=1):
    import assemble as AS

    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(b for b in AS.cells().index if AS.present(b, 2026))
    for b in names[k::n]:
        m, t = AS.compose(b, "2026", 2, ground=False)
        a = m.arrays()
        np.savez(OUT / f"{b}.npz", P=a["P"].astype("f4"), B=a["B"], ids=np.array([x["id"] if x else "" for x in t]))


def mesure():
    import bpy  # noqa: F401  (rend mathutils disponible)
    from mathutils.bvhtree import BVHTree

    P, own = [], []
    for f in sorted(OUT.glob("*.npz")):
        d = np.load(f)
        P.append(d["P"])
        own.append(np.char.add(d["ids"][d["B"]], " " + f.stem))
    P, own = np.concatenate(P), np.concatenate(own)
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    T = BVHTree.FromPolygons(P.reshape(-1, 3).tolist(), np.arange(len(P) * 3).reshape(-1, 3).tolist(), all_triangles=True)
    seen, eyes = set(), []
    for p in json.loads((ROOT / "data/work/panos.json").read_text()):
        c = (round(p["x"] / 12), round(p["y"] / 12))
        if p["date"] >= "2025" and c not in seen:
            seen.add(c)
            eyes.append((p["x"], p["y"]))
    from krut.terrain import soil

    z = soil("2026", np.array(eyes))
    bad, total, inside = defaultdict(list), 0, 0
    for (x, y), g in zip(eyes, z):
        if not np.isfinite(g):
            continue
        near, here = 0, []
        for az in np.arange(0, 360, 6):
            for el in (6, 16, 28, 40):
                a, e = np.radians(az), np.radians(el)
                d = (np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e))
                _, _, i, dist = T.ray_cast((x, y, g + 1.7), d, 70)
                if i is None:
                    continue
                total += 1
                if N[i] @ d > 0 and dist > 0.6:
                    here.append((own[i], (round(dist), round(x, 1), round(y, 1), int(az), el)))
                    near += dist < 8
        if near < 12:  # sinon la photo a été prise sous un porche ou dans une cour couverte
            for k, v in here:
                bad[k].append(v)
        else:
            inside += 1
    print(f"{len(eyes)} points de vue dont {inside} sous un porche, {total} rayons, {sum(map(len, bad.values()))} touchent un envers, {len(bad)} maisons")
    for k, v in sorted(bad.items(), key=lambda q: -len(q[1]))[:25]:
        print(k, len(v), *sorted(v)[:2])


if __name__ == "__main__":
    volumes(*map(int, sys.argv[2:])) if sys.argv[1:2] == ["volumes"] else mesure()
