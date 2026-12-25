"""Voitures garées de 2026 : celles que le LiDAR de 2025 a vues, ajoutées à data/decor/2026.json.

    PYTHONPATH=pipeline:blender python pipeline/stationnement.py

Place, sens et gabarit sont mesurés ; le modèle est le plus proche du gabarit, la teinte la plus proche de la couleur relevée. Une voiture au
milieu de la chaussée roulait sans doute : elle n'est pas reprise. Les voitures déjà posées d'après photo ont priorité."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely

import ground_data as G
from config import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from krut import furniture, transports as T  # noqa: E402

NOTE = "voiture garée vue par le LiDAR de 2025 ; modèle et teinte approchés"
BORD = 1.1  # du flanc au trottoir ou à la bordure, en mètres


def contour(name, haut=1.7):
    p = np.asarray(furniture.model(name, 1).arrays()["P"], "f8").reshape(-1, 3)
    return shapely.convex_hull(shapely.multipoints(p[p[:, 2] < haut][:, :2]))


def pose(g, x, y, cap):
    a = -math.radians(cap)
    return shapely.affinity.affine_transform(g, [math.cos(a), -math.sin(a), math.sin(a), math.cos(a), x, y])


def forme(L, h):
    if h > 2.05:
        return "utilitaire"
    if h > 1.82:
        return "fourgon" if L > 4.5 else "ludo"
    if h > 1.68:
        return "ludo"
    if h > 1.56 and L > 4.05:
        return "suv"
    return "mini" if L < 3.75 else "citadine" if L < 4.35 else "berline"


def teinte(f, rgb):
    """Le LiDAR voile les couleurs : on compare la clarté, puis l'écart entre rouge, vert et bleu, amplifié."""
    def key(c):
        c = np.asarray(c, float)
        return np.r_[c.mean(), 1.6 * (c - c.mean())]
    at = key(np.asarray(rgb, float))
    at[1:] *= 1.5
    names = [t for g, t in T.AUTOS_26.values() if g == f]
    return min(names, key=lambda t: np.linalg.norm(key([int(T.TEINTES_26[t][i:i + 2], 16) for i in (1, 3, 5)]) - at))


def main():
    p = ROOT / "data" / "decor" / "2026.json"
    text = p.read_text()
    d = json.loads(text)
    main_ = [o for o in d["objets"] if o["note"] != NOTE]
    V = np.load(G.OUT / "poteaux.npz")["voitures"].astype("f8")
    zone, M = G.detail_polygon().buffer(20), G.murs("2026")
    code = lambda xy: [G.CODES[int(k)] for k in G.class_at("2026", np.atleast_2d(xy))]
    shapes, taken = {}, []

    def emprise(t, *q):
        if t not in shapes:
            shapes[t] = contour(t)
        return pose(shapes[t], *q)

    for o in main_:
        if o["type"] not in T.SUSPENDUS and o["type"] not in T.FILS:
            taken += [emprise(o["type"], *(*q, 0.0)[:3]) for q in o["pts"]]
    with np.load(G.OUT / "mobilier.npz") as a:
        ici = {(o["type"], round(q[0], 1), round(q[1], 1)) for o in d["objets"] for q in o["pts"]}
        for t, x, y, c in zip(*(a[f"{k}_2026"] for k in ("type", "x", "y", "cap"))):
            if t != "applique" and (str(t), round(float(x), 1), round(float(y), 1)) not in ici:
                taken.append(emprise(str(t), float(x), float(y), float(c)))
    with np.load(G.OUT / "arbres.npz") as a:
        taken += [shapely.Point(x, y).buffer(0.45) for x, y in zip(a["x_2026"].astype("f8"), a["y_2026"].astype("f8"))]
    out, why = {}, {}
    no = lambda k: why.__setitem__(k, why.get(k, 0) + 1)
    for x, y, cap, L, l, h, *rgb in V:
        if not zone.contains(shapely.Point(x, y)):
            no("hors du quartier")
            continue
        if not (3.0 < L < 6.2 and 1.35 < l < 2.5 and 1.25 < h < 2.9):
            no("gabarit")
            continue
        f = forme(L, h)
        name = f"{f}26_{teinte(f, rgb)}"
        a = math.radians(cap)
        t, n = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
        c, w = np.array([x, y]), T.FORMES_26[f]["w"]
        under = code(c)[0]
        if under in ("cour", "eau", ""):
            no(f"sur {under or 'rien'}")
            continue
        if under == "chaussee":
            side = [code([c + s * n * (w + BORD) + t * k for k in (-1.2, 0, 1.2)]) for s in (-1, 1)]
            ends = [code([c + s * t * (L / 2 + 0.8) + n * k for k in (-0.5, 0.5)]) for s in (-1, 1)]  # rangée en épi ou de face
            if all(set(q) <= {"chaussee", "marquage"} for q in side + ends):
                no("au milieu de la chaussée")
                continue
        body = code(np.array([c + t * i + n * j for i in np.linspace(-L / 2, L / 2, 7) for j in (-w, 0, w)]))
        if body.count("marquage") > 3:
            no("sur un marquage")
            continue
        if under in ("pieton", "ilot", "quai") and "chaussee" not in code([c + (t * i + n * j) * 4 for i in (-1, 0, 1) for j in (-1, 0, 1)]):
            no("loin de toute chaussée")
            continue
        for k in (0, .15, -.15, .3, -.3, .45, -.45):  # quelques centimètres de côté, pour laisser passer une borne
            q = c + n * k
            g = emprise(name, *q, cap)
            if M.intersection(g).area < 0.02 and not any(g.intersects(b) for b in taken) and not {"eau", "", "cour"} & set(code(np.array(g.exterior.coords))):
                break
        else:
            no("place prise")
            continue
        taken.append(g)
        out.setdefault(name, []).append([round(float(q[0]), 1), round(float(q[1]), 1), int(round(cap))])
    new = [{"type": k, "pts": v, "note": NOTE, "certainty": 3, "sources": ["lidar-2025"]} for k, v in sorted(out.items())]
    row = lambda o: "  " + json.dumps(o, ensure_ascii=False)
    head = {k: v for k, v in d.items() if k != "objets"}
    p.write_text("{\n" + "".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},\n" for k, v in head.items()) + ' "objets": [\n' + ",\n".join(map(row, main_ + new)) + "\n ]\n}\n")
    print(f"{sum(map(len, out.values()))} voitures posées sur {len(V)} ; écartées : {why} ; modèles : {({k: len(v) for k, v in out.items()})}")


if __name__ == "__main__":
    main()
