"""Ferme les jeux de quelques décimètres entre maisons disparues et voisines : l'angle rejoint le mur d'à côté.

    PYTHONPATH=pipeline:blender python pipeline/joindre.py [--ecrire]

Ces jeux viennent du tracé sur le cadastre. Les maisons calées sur photo (certitude 4 ou 5) ne bougent jamais.
"""
import json
import sys

import numpy as np
from assemble import present
from config import ROOT
from merge_history import dumps
from shapely.geometry import Point, Polygon

import shell

NEAR = 0.5
BLOCKS = ("B098", "B099", "B100", "B105", "B106", "B114", "B115")


def ring(bid, s, t):
    m = s["mass"]
    return Polygon(np.array(m["footprint"], float)[:, :2]).buffer(0) if m.get("footprint") else t.geometry[m.get("of", bid)]


def main(write):
    t = shell.table()
    done = 0
    for f in sorted((ROOT / "data" / "buildings").glob("H*.json")):
        r = json.loads(f.read_text())
        touched = False
        for s in r["states"]:
            fp = s["mass"].get("footprint")
            if s["certainty"] >= 4 or max([w["certainty"] for w in s.get("facades", [])], default=0) >= 4 or s["mass"]["type"] != "param" or not fp:
                continue
            year = max(s["from"] or 1895, 1895)
            others = {b: ring(b, q, t) for k in BLOCKS for b, _, q in present(k, year) if b != r["id"]}
            old = Polygon(fp).buffer(0)
            others = {b: g for b, g in others.items() if g.distance(old) < NEAR}
            new, moves = [], {}
            for v in fp:
                p, best = Point(v), None
                for b, g in others.items():
                    if g.contains(p) or g.boundary.distance(p) < 0.012:
                        best = None
                        break
                    if g.distance(p) < NEAR:
                        c = min((Point(q) for h in getattr(g, "geoms", [g]) for q in h.exterior.coords), key=p.distance)
                        c = c if c.distance(p) < NEAR else g.boundary.interpolate(g.boundary.project(p))
                        if best is None or c.distance(p) < best[0]:
                            best = (c.distance(p), [round(c.x, 3), round(c.y, 3)], b)
                new.append(best[1] if best else v)
                if best:
                    moves[tuple(v)] = best
            g = Polygon(new)
            bad = not g.is_valid or abs(g.area / old.area - 1) > 0.08 or any(g.intersection(o).area > old.intersection(o).area + 0.15 for o in others.values())
            if not moves:
                continue
            print(r["id"], s["from"], s["to"], "écarté" if bad else "joint", [(k, round(v[0], 2), v[2]) for k, v in moves.items()])
            if bad:
                continue
            s["mass"]["footprint"] = new
            for w in s.get("facades", []):
                for e in "ab":
                    w[e] = moves[tuple(w[e])][1] if tuple(w[e]) in moves else w[e]
            touched, done = True, done + 1
        if touched and write:
            f.write_text(dumps(r))
    print(done, "états joints" if write else "états à joindre")


if __name__ == "__main__":
    main("--ecrire" in sys.argv)
