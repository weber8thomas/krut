"""Plan du quartier à chaque époque, pour la page « Plan » du site : emprises, eau, photos de rue d'aujourd'hui.

    PYTHONPATH=pipeline:blender python pipeline/plan.py        -> web/scripts/plan.json

À relancer quand une emprise, une date ou un îlot change. Tout est en repère local, au décimètre.
Emprises : maquette 2022 et parcellaire de l'Eurométropole (Licence Ouverte), fiches du projet pour les bâtiments disparus.
Photos : panoramas Panoramax les plus récents, un tous les dix mètres environ ; le site n'en garde que l'adresse.
"""
import json

from shapely.geometry import Point, box
from shapely.ops import unary_union

import shell
from assemble import EPOCHS, present
from check_epochs import ground_print
from config import ROOT, WORK, detail_polygon

CODES = list(EPOCHS)
STEP = 10.0  # écart entre deux photos proposées, en mètres
SAME = 0.6  # part commune au-delà de laquelle deux états sont le même bâtiment


def parts(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 0.5]


def ring(c):
    return [round(v, 1) for p in list(c.coords)[:-1] for v in p[:2]]


def rings(g):
    """Contours d'une emprise : une liste par polygone, l'extérieur d'abord, puis les cours."""
    return [[ring(r) for r in (q.exterior, *(i for i in q.interiors if i.length > 6))] for q in parts(g.simplify(0.15))]


def buildings():
    """[{id, e (une époque par bit), s (rang du bâtiment sous ce numéro), p (contours)}]"""
    out = {}
    for bit, (code, v) in enumerate(EPOCHS.items()):
        for k in sorted(shell.table().block.dropna().unique()):
            for bid, _, st in present(k, v["year"]):
                g = ground_print(bid, st)
                if not parts(g):  # emprise de principe : bâtiment décrit avec son voisin
                    continue
                known = out.setdefault(bid, [])
                same = next((o for o in known if o["g"].symmetric_difference(g).area < 0.5), None)
                if same:
                    same["e"] |= 1 << bit
                    continue
                kin = next((o for o in known if o["g"].intersection(g).area > SAME * o["g"].union(g).area), None)
                known.append(dict(g=g, e=1 << bit, s=kin["s"] if kin else 1 + max((o["s"] for o in known), default=-1)))
    return [dict(id=k, e=o["e"], **({"s": o["s"]} if o["s"] else {}), p=rings(o["g"])) for k in sorted(out) for o in out[k]]


def water(zone):
    from ground_data import topo

    h = topo("doref.dr_rts_hydrographie")
    return unary_union(h.geometry[(h.type_passage == "Apparent") & h.intersects(zone)].make_valid()).intersection(zone)


def photos(zone):
    """[id, x, y, mois] : photos à 360 degrés, la plus récente de chaque lieu."""
    P = [p for p in json.loads((WORK / "panos.json").read_text()) if p["pano"] and p["date"] >= "2023" and zone.contains(Point(p["x"], p["y"]))]
    P.sort(key=lambda p: (p["date"], p["id"]), reverse=True)
    grid, out = {}, []
    for p in P:
        i, j = int(p["x"] // STEP), int(p["y"] // STEP)
        near = (q for a in (-1, 0, 1) for b in (-1, 0, 1) for q in grid.get((i + a, j + b), ()))
        if all((q["x"] - p["x"]) ** 2 + (q["y"] - p["y"]) ** 2 > STEP**2 for q in near):
            grid.setdefault((i, j), []).append(p)
            out.append([p["id"], round(p["x"], 1), round(p["y"], 1), p["date"][:7]])
    return sorted(out, key=lambda q: (q[1], q[2]))


if __name__ == "__main__":
    b = buildings()
    x0, y0, x1, y1 = detail_polygon().bounds
    zone = box(x0 - 350, y0 - 350, x1 + 350, y1 + 350)
    d = dict(epochs=CODES, buildings=b, water=rings(water(zone)), photos=photos(detail_polygon().buffer(60)))
    f = ROOT / "web" / "scripts" / "plan.json"
    f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")
    now = 1 << CODES.index("2026")
    alive = {(q["id"], q.get("s", 0)) for q in b if q["e"] & now}
    for i, c in enumerate(CODES):
        here = {(q["id"], q.get("s", 0)) for q in b if q["e"] >> i & 1}
        print(f"{c} : {len(here)} bâtiments, {len(here - alive)} disparus depuis, {len(alive - here)} construits depuis")
    print(len(d["photos"]), "photos de rue,", f"{f.stat().st_size / 1e3:.0f} ko")
