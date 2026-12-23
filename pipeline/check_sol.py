"""Seuil des maisons disparues comparé au sol de la rue : une maison ne doit être ni enterrée ni en l'air.

    PYTHONPATH=pipeline:blender python pipeline/check_sol.py [--corriger]

Le sol est pris 0,6 m devant chaque façade sur rue (sinon autour de l'emprise). --corriger décale d'un bloc le volume, les façades et les
ouvertures : les hauteurs relevées sur les photos restent identiques.
"""
import json
import sys

import numpy as np

from config import ROOT
from krut import ground
from merge_history import dumps

Z = {"z", "z0", "z1", "ground", "eaves", "ridge", "top", "z_break", "faite", "epi", "break_z"}
EPOCH = [(1904, "1895"), (1922, "1913"), (1940, "1932"), (1962, "1945"), (2000, "1978"), (9999, "2026")]


def street(st, ep):
    F = [f for f in st.get("facades", []) if f.get("certainty", 0) >= 0]
    if F:
        P = []
        for f in F:
            a, b = np.array(f["a"], float), np.array(f["b"], float)
            t = (b - a) / max(np.hypot(*(b - a)), 1e-6)
            P += [a + (b - a) * k + 0.6 * np.array([t[1], -t[0]]) for k in (0.15, 0.5, 0.85)]
    else:
        P = st["mass"]["footprint"]
    P = np.array(P, float)
    return float(np.median(ground.ground_z(P[:, 0], P[:, 1], ep)))


def shift(o, d):
    if isinstance(o, dict):
        o = dict(o)
        for k, i in (("top", 1), ("poly", 1), ("pts", 2)):  # listes de points : seule l'altitude bouge
            if isinstance(o.get(k), list):
                o[k] = [[round(v + d, 2) if j == i else v for j, v in enumerate(p)] for p in o[k]]
        return {k: (round(v + d, 2) if k in Z and isinstance(v, (int, float)) and not isinstance(v, bool) else shift(v, d)) for k, v in o.items()}
    return [shift(v, d) for v in o] if isinstance(o, list) else o


if __name__ == "__main__":
    fix, bad = "--corriger" in sys.argv, 0
    for f in sorted((ROOT / "data" / "buildings").glob("H*.json")):
        r, change = json.loads(f.read_text()), False
        for i, s in enumerate(r["states"]):
            y = (s["from"] or 1895) if (s["from"] or 0) > 1895 else 1895
            g = street(s, next(e for m, e in EPOCH if y < m))
            z0 = s["mass"].get("ground", g)
            d = round(g - z0, 2)
            if abs(d) > 0.12:
                bad += 1
                print(f"{r['id']} {r['block']} {r['address'][0][:40]:40s} sol de la rue {g:.2f}, fiche {z0:.2f}, écart {d:+.2f}")
                if fix:
                    r["states"][i], change = shift(s, d), True
        if change:
            f.write_text(dumps(r))
    print(bad, "états mal posés")
