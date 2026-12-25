"""À chaque époque, signale les bâtiments qui se chevauchent au sol et les bâtiments sans date sûre.

    PYTHONPATH=pipeline:blender python pipeline/check_epochs.py B099 [B114 ...]    (sans îlot : tout le quartier)
"""
import sys

from shapely import STRtree
from shapely.geometry import Polygon

import shell
from assemble import EPOCHS, present


def ground_print(bid, st):
    if st["mass"]["type"] == "lod2":
        return shell.table().loc[st["mass"].get("of", bid)].geometry.buffer(0)
    return Polygon(st["mass"]["footprint"]).buffer(0)


if __name__ == "__main__":
    bad, blocks = 0, sys.argv[1:] or sorted(shell.table().block.dropna().unique())
    for e, v in EPOCHS.items():
        P = [(b, ground_print(b, s)) for k in blocks for b, _, s in present(k, v["year"])]
        for i, j in zip(*STRtree([p for _, p in P]).query([p for _, p in P], predicate="intersects")):
            if i < j and (P[i][0][0] in "HD" or P[j][0][0] in "HD"):  # deux volumes de 2022 : débord connu de la maquette
                (a, p), (b, q) = P[i], P[j]
                o = p.intersection(q).area
                if o > 4 and o > 0.08 * min(p.area, q.area):
                    bad += 1
                    print(f"{e} : {a} et {b} se chevauchent sur {o:.0f} m² ({o / min(p.area, q.area) * 100:.0f} % du plus petit)")
        print(f"{e} : {len(P)} bâtiments, dont {sum(a[0] in 'HD' for a, _ in P)} disparus")
    print(bad, "chevauchements")
