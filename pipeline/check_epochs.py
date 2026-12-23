"""À chaque époque, signale les bâtiments qui se chevauchent au sol et les bâtiments sans date sûre.

    PYTHONPATH=pipeline:blender python pipeline/check_epochs.py B099 [B114 ...]
"""
import sys

from shapely.geometry import Polygon

import shell
from assemble import EPOCHS, present


def ground_print(bid, st):
    if st["mass"]["type"] == "lod2":
        return shell.table().loc[st["mass"].get("of", bid)].geometry.buffer(0)
    return Polygon(st["mass"]["footprint"]).buffer(0)


if __name__ == "__main__":
    bad = 0
    for e, v in EPOCHS.items():
        P = [(b, k, ground_print(b, s)) for k in sys.argv[1:] for b, _, s in present(k, v["year"])]
        for i, (a, ka, p) in enumerate(P):
            for b, kb, q in P[i + 1:]:
                o = p.intersection(q).area
                if o > 4 and o > 0.08 * min(p.area, q.area):
                    bad += 1
                    print(f"{e} : {a} et {b} se chevauchent sur {o:.0f} m² ({o / min(p.area, q.area) * 100:.0f} % du plus petit)")
        print(f"{e} : {len(P)} bâtiments, dont {sum(a[0] == 'H' for a, _, _ in P)} disparus")
    print(bad, "chevauchements")
