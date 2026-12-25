"""Vie de la rue (data/decor/<époque>.json) : modèles connus, places libres, sources ouvertes, budgets de triangles."""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "blender")]

import ground_data  # noqa: E402
from config import detail_polygon  # noqa: E402
from krut import furniture, transports  # noqa: E402

FICHIERS = sorted((ROOT / "data" / "decor").glob("*.json"))
VEHICULES = [n for n in transports.CATALOGUE if n.startswith(("berline", "coach", "torpedo", "camion"))]
MATIERES = json.loads((ROOT / "data" / "materials.json").read_text())
fichiers = pytest.mark.parametrize("f", FICHIERS, ids=lambda f: f.stem)


def besoin(epoch):
    if not (ground_data.OUT / f"{epoch}.npz").exists():
        pytest.skip(f"plan de {epoch} absent : lancer pipeline/ground_data.py")


def lire(f):
    return json.loads(f.read_text())


def poses(objets):
    """[(objet, x, y, cap), ...] : un élément par place."""
    return [(o, *q, 0.0)[:4] for o in objets for q in o["pts"]]


@lru_cache(maxsize=256)
def contour(type_, haut=1.7):
    """Emprise au sol du modèle, sous la hauteur d'un passant."""
    p = np.asarray(furniture.model(type_, 1).arrays()["P"], "f8").reshape(-1, 3)
    return shapely.convex_hull(shapely.multipoints(p[p[:, 2] < haut][:, :2]))


def emprise(type_, x, y, cap):
    a = -math.radians(cap)
    return shapely.affinity.affine_transform(contour(type_), [math.cos(a), -math.sin(a), math.sin(a), math.cos(a), x, y])


@lru_cache(maxsize=8)
@pytest.mark.parametrize("name", list(transports.CATALOGUE))
def test_modeles(name):
    """Triangles bornés à chaque niveau, posés au sol, normales unitaires, matières de la bibliothèque."""
    most = transports.BUDGETS.get(name) or ((6000, 1200, 150) if name in VEHICULES else (4200, 1150, 180))
    n = [furniture.model(name, lod).ntris for lod in (0, 1, 2)]
    assert 0 < n[2] <= n[1] <= n[0] and all(a <= b for a, b in zip(n, most)), n
    for lod in (0, 1, 2):
        a = furniture.model(name, lod).arrays()
        assert set(a["M"]) <= set(MATIERES.get("materials", MATIERES))
        assert np.isfinite(a["P"]).all() and np.abs(np.linalg.norm(a["N"], axis=2) - 1).max() < 1e-3
        z = a["P"][..., 2]
        assert -0.03 <= z.min() < 0.08 or name in transports.BATEAUX | transports.SUSPENDUS | transports.PILOTIS
    # L'éclairage lu sur la normale doit suivre la face : pas de triangle retourné.
    a = furniture.model(name, 0).arrays()
    f = np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0])
    assert ((f * a["N"].mean(1)).sum(1) < -1e-9).mean() < 0.01


@fichiers
def test_forme(f):
    d, connus = lire(f), {*json.loads((ROOT / "data" / "sources.json").read_text()), *json.loads((ROOT / "data" / "images.json").read_text())}
    assert d["epoque"] == f.stem
    for o in d["objets"]:
        assert o["type"] in furniture.CATALOGUE and len(o["type"]) <= 20 and o["note"] and 1 <= o["certainty"] <= 5, o
        assert set(o["sources"]) <= connus, o
        assert o["sources"] or o["certainty"] == 1, f"certitude sans source : {o}"
        assert o["pts"] and all(len(q) == 3 for q in o["pts"]), o


@fichiers
def test_places_libres(f):
    """Dans le quartier, hors des murs et de l'eau (les bateaux : dans l'eau), sans chevauchement."""
    besoin(f.stem)
    zone, M = detail_polygon().buffer(20), ground_data.murs(f.stem)
    shapely.prepare(M)
    R = ground_data.past_rules(f.stem) if f.stem != "2026" else {}
    fixes = [(o, *q, 0.0)[:4] for o in R.get("mobilier", []) + R.get("mobilier_ajoute", []) for q in o["pts"]]
    if f.stem == "2026":  # mobilier d'aujourd'hui, calculé (OpenStreetMap, LiDAR) ; hors appliques murales et hors ces mêmes objets
        ici = {(o["type"], round(x, 1), round(y, 1)) for o, x, y, _ in poses(lire(f)["objets"])}
        with np.load(ground_data.OUT / "mobilier.npz") as a:
            fixes = [({"type": str(t)}, float(x), float(y), float(c)) for t, x, y, c in zip(*(a[f"{k}_2026"] for k in ("type", "x", "y", "cap"))) if t != "applique" and (t, round(float(x), 1), round(float(y), 1)) not in ici]
    with np.load(ground_data.OUT / "arbres.npz") as a:  # les troncs plantés, rangs compris
        troncs = np.stack([a[f"x_{f.stem}"], a[f"y_{f.stem}"]], 1).astype("f8")
    quais = R.get("encorbellements", [])
    sous_quai = shapely.union_all([ground_data.shape_of(o) for o in quais]).intersection(ground_data.eau_avant(f.stem)) if quais else shapely.Polygon()
    P, faux = [], []
    for o, x, y, cap in poses(lire(f)["objets"]):
        t = o["type"]
        if t in transports.FILS:
            continue
        if t.startswith("affiches"):  # collées sur une colonne déjà posée
            if not any(u["type"] == "colonne_ancienne" and math.hypot(a - x, b - y) < 0.01 for u, a, b, _ in fixes):
                faux.append(("sans colonne", t, x, y))
            continue
        g = emprise(t, x, y, cap)
        if not zone.contains(shapely.Point(x, y)):
            faux.append(("hors du quartier", t, x, y))
        if t not in transports.SUSPENDUS and M.intersection(g).area > 0.03:
            faux.append(("dans un mur", t, x, y, round(M.intersection(g).area, 2)))
        c = np.array([(x, y), *g.exterior.coords])
        eau = np.isin(ground_data.class_at(f.stem, c), [ground_data.CODES.index("eau"), 0])
        if t in transports.BATEAUX:
            eau |= shapely.contains_xy(sous_quai, c)  # l'eau continue sous un quai porté par des colonnes
        if t in transports.PILOTIS:
            if not eau[0]:
                faux.append(("pas sur l'eau", t, x, y))
        elif eau.any() != (t in transports.BATEAUX) or (t in transports.BATEAUX and not eau.all()):
            faux.append(("eau", t, x, y))
        elif t not in transports.BATEAUX and ground_data.CODES[int(ground_data.class_at(f.stem, c[:1])[0])] == "cour" and not any(q.startswith("ortho-") for q in o["sources"]):  # sauf vu du ciel : parking d'alors, cour aujourd'hui
            faux.append(("dans une cour", t, x, y))
        if len(troncs) and shapely.distance(shapely.points(troncs), g).min() < 0.3:
            faux.append(("sur un arbre", t, x, y))
        if t not in transports.SUSPENDUS:
            P.append((t, x, y, g))
    F = [(o["type"], x, y, emprise(o["type"], x, y, cap)) for o, x, y, cap in fixes]
    tas = lambda *n: all(k.startswith(("decombres", "gravats")) for k in n)  # une masse de décombres continue : ses tas se fondent entre eux
    for i, (t, x, y, g) in enumerate(P):
        faux += [("chevauche", t, x, y, u, a, b) for u, a, b, h in P[i + 1:] + F if math.hypot(a - x, b - y) < 60 and g.intersection(h).area > 0.03 and not tas(t, u)]
    assert not faux, faux


@fichiers
def test_fils_du_tramway(f):
    """Poteaux sur la terre ferme, hors des murs et des autres objets ; rosaces sur une façade ; fils à hauteur constante, d'une portée à l'autre sans rupture."""
    besoin(f.stem)
    from krut import ground
    M, faux, bouts, debuts = ground_data.murs(f.stem), [], [], []
    libres = [(o["type"], emprise(o["type"], x, y, cap)) for o, x, y, cap in poses(lire(f)["objets"]) if o["type"] not in transports.FILS and o["type"] not in transports.BATEAUX]
    for o, x, y, cap in poses(lire(f)["objets"]):
        d = transports.FILS.get(o["type"])
        if not d:
            continue
        assert cap == 0
        z = float(ground.ground_z(np.array([x]), np.array([y]), f.stem)[0])
        for px, py, z0, z1 in d["poteaux"]:
            p = shapely.Point(x + px, y + py)
            sol = float(ground.ground_z(np.array([p.x]), np.array([p.y]), f.stem)[0])
            if M.distance(p) < 0.2 or ground_data.CODES[int(ground_data.class_at(f.stem, np.array([[p.x, p.y]]))[0])] in ("eau", "cour", "") or abs(z + z0 - sol) > 0.15 or not 6 < z1 - z0 < 9:
                faux.append(("poteau", o["type"], round(p.x, 1), round(p.y, 1), round(z + z0 - sol, 2)))
            faux += [("poteau contre", o["type"], t) for t, g in libres if g.distance(p) < 0.2]
        faux += [("rosace", o["type"], a) for a in d["ancres"] if M.boundary.distance(shapely.Point(x + a[0], y + a[1])) > 0.1]
        for a, b in d["fils"]:
            debuts.append(np.array(a) + (x, y, z))
            bouts.append(np.array(b) + (x, y, z))
            if not 4 < math.dist(a, b) < 46:
                faux.append(("portée", o["type"], math.dist(a, b)))
    if debuts:
        D = np.array(debuts)
        assert sum(np.abs(D - b).max(1).min() > 0.05 for b in bouts) <= 4, "fils interrompus"
    assert not faux, faux


@fichiers
def test_rien_d_invente_devant_une_photo(f):
    """Un objet supposé (certitude 1 ou 2) ne se place pas dans le champ libre d'une photo calée de la même époque."""
    import archive
    import pose
    besoin(f.stem)
    M, faux = ground_data.murs(f.stem), []
    for p in sorted((ROOT / "data" / "poses").glob("*.json")):
        im = pose.images().get(p.stem)
        if not im or archive.epoch(archive.year(im["date"])) != f.stem:
            continue
        c, w = pose.camera(p.stem), im["size"][0]
        k = w / 2 / math.tan(math.radians(c["fov"]) / 2)
        for o, x, y, _ in poses(lire(f)["objets"]):
            u, v = x - c["x"], y - c["y"]
            a = (math.degrees(math.atan2(u, v)) - c["heading"] + 180) % 360 - 180
            if o["certainty"] <= 2 and p.stem not in o["sources"] and math.hypot(u, v) < 80 and math.degrees(math.atan((-w / 2 - c["cx"]) / k)) < a < math.degrees(math.atan((w / 2 - c["cx"]) / k)):
                if shapely.LineString([(c["x"], c["y"]), (x, y)]).intersection(M).length < 0.6:
                    faux.append((p.stem, o["type"], x, y))
    assert not faux, faux
