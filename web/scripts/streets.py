"""Axes des rues nommées, tirés de la BD TOPO (IGN, Licence Ouverte 2.0), en repère local.

À relancer seulement si data/raw change : le résultat, scripts/rues.json, est versé au dépôt.
    python web/scripts/streets.py
Noms allemands : uniquement ceux relevés dans docs/recherche/pilote.md. Les autres rues gardent leur nom français.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from pipeline.config import CRS, RAW, bbox_cc48, to_local  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

GERMAN = {"rue du jeu-de-paume": "Ballhausgasse", "rue de la massue": "Kolbengasse",
          "impasse du canard": "Entengässchen", "rue des zouaves": "Schwabengasse"}

# Voies que la BD TOPO ne nomme qu'en abrégé.
SHORT = {"R DE LA MASSUE": "Rue de la Massue", "IMP DU CANARD": "Impasse du Canard"}
# La cour du Brochet suit l'axe de l'ancienne rue : les fiches des 1 à 8 rue du Brochet la bordent (H0029 à H0037).
OLD = {"Cour du Brochet": {"to": 1980, "fr": "Rue du Brochet", "de": "Hechtengasse"}}


def key(n):
    return re.sub(r"[\s-]+", " ", n.lower().replace("’", "'"))


german = {key(k): v for k, v in GERMAN.items()}
t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
x0, y0, x1, y1 = bbox_cc48()
out, found = {}, set()
for f in json.loads((RAW / "vecteurs" / "bdtopo_route.geojson").read_text())["features"]:
    p = f["properties"]
    name = p.get("nom_voie_ban_gauche") or p.get("nom_voie_ban_droite") or SHORT.get(p.get("nom_collaboratif_gauche") or p.get("alias_gauche"))
    if not name or f["geometry"]["type"] != "LineString":
        continue
    pts = [t.transform(c[0], c[1]) for c in f["geometry"]["coordinates"]]
    if not any(x0 < x < x1 and y0 < y < y1 for x, y in pts):
        continue
    line = LineString([to_local(*q) for q in pts]).simplify(0.6)
    name = name[0].upper() + name[1:]
    s = out.setdefault(name, {"fr": name, "lines": []})
    if name in OLD:
        s["old"] = OLD[name]
    if key(name) in german:
        s["de"] = german[key(name)]
        found.add(key(name))
    s["lines"].append([round(v, 1) for c in line.coords for v in c])
(HERE / "rues.json").write_text(json.dumps([out[k] for k in sorted(out)], ensure_ascii=False, separators=(",", ":")) + "\n")
print(len(out), "rues ;", "noms allemands sans rue :", sorted(set(german) - found) or "aucun")
