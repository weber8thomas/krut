"""Rez-de-chaussée, et étages cachés par les arbres, des murs sur rue de 2026 que la maquette laisse aveugles : data/rez.json.

    PYTHONPATH=pipeline:blender python pipeline/rez.py

La texture aérienne ne montre presque rien du bas des murs : 435 murs sur rue sur 1 295 n'y avaient ni porte ni vitrine. Ici, les commerces et
les entrées viennent d'OpenStreetMap (position et activité) ; le reste est supposé, aligné sur les fenêtres de l'étage, avec une certitude de 1.
Aucun nom de commerce n'est repris : l'enseigne ne porte que le métier. Une façade relevée d'après photo l'emporte toujours.
"""
from __future__ import annotations

import json
import math
import zlib

import numpy as np
import shapely

from config import ROOT, to_local

OUT = ROOT / "data" / "rez.json"
NEAR, FAR = 5.0, 9.0  # d'un commerce à son mur : le point est posé dans la boutique, parfois au milieu de la maison
METIER = {"bakery": "BOULANGERIE", "pastry": "PÂTISSERIE", "restaurant": "RESTAURANT", "bar": "BAR", "pub": "BAR", "cafe": "CAFÉ", "fast_food": "SNACK", "hairdresser": "COIFFEUR",
          "books": "LIBRAIRIE", "convenience": "ALIMENTATION", "supermarket": "ALIMENTATION", "grocery": "ÉPICERIE", "deli": "TRAITEUR", "bicycle": "CYCLES", "jewelry": "BIJOUTERIE",
          "clothes": "VÊTEMENTS", "shoes": "CHAUSSURES", "antiques": "ANTIQUITÉS", "gift": "CADEAUX", "optician": "OPTICIEN", "pharmacy": "PHARMACIE", "tobacco": "TABAC", "bank": "BANQUE",
          "wine": "VINS", "alcohol": "VINS", "tea": "THÉ", "coffee": "CAFÉ", "beauty": "BEAUTÉ", "tattoo": "TATOUAGE", "butcher": "BOUCHERIE", "florist": "FLEURS", "laundry": "LAVERIE",
          "chocolate": "CHOCOLATS", "confectionery": "CONFISERIE", "stationery": "PAPETERIE", "estate_agent": "IMMOBILIER", "insurance": "ASSURANCES", "interior_decoration": "DÉCORATION",
          "shoemaker": "CORDONNERIE", "caterer": "TRAITEUR", "sports": "SPORT", "car_repair": "GARAGE", "vacant": ""}
SANS = {"association", "company", "educational_institution", "religion", "doctor", "doctors"}  # vitrine possible, sans enseigne


def chance(*k):
    return zlib.crc32("|".join(map(str, k)).encode()) % 1000 / 1000


def points():
    """Commerces [(x, y, métier)] et entrées [(x, y)] d'OpenStreetMap, en repère local."""
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", "EPSG:3948", always_xy=True)
    shops, doors = [], []
    for e in json.loads((ROOT / "data/raw/vecteurs/osm.json").read_text())["elements"]:
        g = e.get("tags", {})
        if e["type"] != "node" or not g:
            continue
        kind = next((g[k] for k in ("shop", "amenity", "craft", "office", "healthcare") if g.get(k) in METIER or g.get(k) in SANS), g.get("shop") and "boutique")
        if kind or g.get("entrance") in ("yes", "main", "restaurant", "shop", "staircase"):
            x, y = to_local(*t.transform(e["lon"], e["lat"]))
            (shops.append((x, y, kind)) if kind else doors.append((x, y)))
    return shops, doors


def street_walls():
    """Murs automatiques qui donnent sur une rue : photographiés de face, à moins de quatorze mètres, avec au moins une baie à l'étage : sans aucune, c'est sans doute un vrai mur aveugle."""
    seen = [p for p in json.loads((ROOT / "data/work/panos.json").read_text()) if p["date"] >= "2025"]
    T = shapely.STRtree([shapely.Point(p["x"], p["y"]) for p in seen])
    out = []
    for f in sorted((ROOT / "data" / "auto").glob("*.json")):
        for bid, walls in json.loads(f.read_text())["walls"].items():
            for w in walls:
                a, b = np.array(w["a"]), np.array(w["b"])
                L, g = math.dist(a, b), w["z"][0]
                if L < 3.5 or w["z"][1] - g < 5 or sum((len(r) - 2) // 3 for r in w["rows"] if r[0] > g + 2.2) < 1:
                    continue
                t = (b - a) / L
                n = np.array([t[1], -t[0]])
                if len(T.query(shapely.Point(*((a + b) / 2 + n * 6)).buffer(8), "intersects")) >= 2:
                    out.append(dict(bid=bid, a=a, b=b, t=t, n=n, L=L, w=w))
    return out


def nearest(p, walls, tree, reach):
    """Mur sur rue le plus proche d'un point, posé dans la maison ou devant elle."""
    best = None
    for i in tree.query(shapely.Point(p).buffer(reach)):
        q = walls[i]
        u, d = float((p - q["a"]) @ q["t"]), float((p - q["a"]) @ q["n"])
        if -0.5 <= u <= q["L"] + 0.5 and -reach < d < 3 and (best is None or abs(d) < best[0]):
            best = abs(d), i, u
    return best


def floors(q, family):
    """Fenêtres d'étage d'un long mur où la texture n'en montre presque pas. Hauteurs et pas lus sur la façade la mieux vue de la même maison."""
    L, (g, eave, _), rows = q["L"], q["w"]["z"], q["w"]["rows"]
    seen = [(r[k], r[k + 1], r[0], r[1]) for r in rows for k in range(2, len(r) - 2, 3) if r[0] > g + 2.2]
    n = max(1, round((eave - g - 3.5) / 3.1))
    if L < 12 or eave - g < 6.5 or len(seen) >= 0.35 * n * L / 2.6:
        return []
    good = lambda w: [r for r in w["rows"] if r[0] > g + 2.2 and r[0] + r[1] < eave - 0.1 and 0.9 < r[1] < 2.6 and (len(r) - 2) // 3 >= 3]
    best = max((good(w) for w in family), key=lambda R: sum(len(r) for r in R), default=[])
    levels, pitch, width = [], 2.7, 1.1
    if best:
        r = max(best, key=len)
        u = np.sort(np.array(r[2:-2:3] if (len(r) - 2) % 3 else r[2::3], float))
        pitch = float(np.clip(np.median(np.diff(u)), 1.9, 3.4))
        width = float(np.clip(np.median(r[3::3]), 0.85, 1.5))
        for r in sorted(best, key=lambda r: r[0]):
            if not levels or r[0] > levels[-1][0] + 2.3:
                levels.append((r[0], r[1]))
    if len(levels) < n:  # étages que la maison ne montre nulle part
        step = (eave - g - 3.6) / n
        levels = [(g + 3.6 + k * step + 0.85, min(1.65, step - 1.3)) for k in range(n)]
    k = max(1, int((L - 1.2) / pitch))
    axes = L / 2 + (np.arange(k) - (k - 1) / 2) * min(pitch, (L - 1.2) / k)
    return [[round(float(v), 2) for v in (u, z, width, h)] + ["f"] for z, h in levels for u in axes
            if z > g + 2.7 and not any(abs(u - a) < (width + w) / 2 + 0.3 and z < b + t + 0.2 and b < z + h + 0.2 for a, w, b, t in seen)]


def layout(q, shops, doors, need):
    """Baies du rez-de-chaussée [u, z, w, h, type, métier] : v vitrine, b porte de boutique, p porte, f fenêtre."""
    L, g, rows = q["L"], q["w"]["z"][0], q["w"]["rows"]
    up = sorted((r for r in rows if r[0] > g + 2.2), key=lambda r: r[0])
    low = [(r[k], r[k + 1], r[0], r[1]) for r in rows if r[0] <= g + 2.2 for k in range(2, len(r) - 2, 3)]
    top = min(up[0][0] - g - 0.55, 3.6)  # haut des baies : sous l'appui de l'étage
    if top < 2.2:
        return []
    busy, out = [(u - w / 2, u + w / 2) for u, w, *_ in low], []
    axes = sorted((r[k], r[k + 1]) for r in up if r[0] < up[0][0] + 0.3 for k in range(2, len(r) - 2, 3))
    door = any(z < g + 0.45 and h > 1.75 for *_, z, h in low)

    def put(u, w, z, h, kind, metier=None):
        if u - w / 2 < 0.25 or u + w / 2 > L - 0.25 or any(u - w / 2 < y + 0.18 and u + w / 2 > x - 0.18 for x, y in busy):
            return False
        busy.append((u - w / 2, u + w / 2))
        out.append([round(float(v), 2) for v in (u, g + z, w, h)] + [kind] + ([metier] if metier is not None else []))
        return True

    hd = min(top, 2.45)  # portes
    for u in doors:
        if not door or all(abs(u - v) > 1.2 for v, *_ in low):
            door |= put(min(max(u, 0.8), L - 0.8), 1.05, 0.02, hd, "p")
    for k, (u, metier) in enumerate(sorted(shops)):
        room = L / len(shops)
        x0, x1 = (0, L) if len(shops) == 1 else (k * room, (k + 1) * room)
        half = min((x1 - x0) / 2 - 0.3, 3.4)
        c = min(max(u, x0 + 0.3 + half), x1 - 0.3 - half)
        if half < 1.1:
            put(c, 2 * half, 0.55, min(top - 0.55, 2.0), "v", metier)
            continue
        side = 1 if chance(q["bid"], k) < 0.5 else -1
        if half > 2.3:  # porte au milieu, une vitrine de chaque côté
            put(c, 1.0, 0.02, hd, "b")
            vw = min(half - 0.72, 2.4)
            for s in (-1, 1):
                put(c + s * (0.72 + vw / 2), vw, 0.55, min(top - 0.55, hd - 0.53), "v", metier if s < 0 else "")
        else:
            put(c + side * (half - 0.5), 1.0, 0.02, hd, "b")
            put(c - side * 0.6, 2 * half - 1.25, 0.55, min(top - 0.55, hd - 0.53), "v", metier)
    if need and not door:  # la maison n'a de porte sur aucune rue
        order = sorted(axes, key=lambda x: (min(x[0], L - x[0]) if chance(q["bid"], "porte") < 0.6 else abs(x[0] - L / 2)))
        door = any(put(u, 1.05, 0.02, hd, "p") for u, _ in order)
    h = min(top - 1.05, up[0][1], 1.75)
    if h > 0.8 and (not low or sum(w for _, w, *_ in low) < 0.12 * L):
        for u, w in axes:
            put(u, min(w, 1.5), 1.05, h, "f")
    return out


def main():
    walls = street_walls()
    tree = shapely.STRtree([shapely.LineString([q["a"], q["b"]]) for q in walls])
    shops, doors = points()
    S, D, lost = {}, {}, 0
    for x, y, kind in shops:
        k = nearest(np.array([x, y]), walls, tree, NEAR) or nearest(np.array([x, y]), walls, tree, FAR)
        if k:
            S.setdefault(k[1], []).append((k[2], METIER.get(kind, "")))
        lost += not k
    for p in doors:
        if k := nearest(np.array(p), walls, tree, 3.0):
            D.setdefault(k[1], []).append(k[2])
    has = {}  # une porte par maison, sur son plus long mur de rue
    for i, q in enumerate(walls):
        g = q["w"]["z"][0]
        if D.get(i) or any(r[0] < g + 0.45 and r[1] > 1.75 for r in q["w"]["rows"]):
            has[q["bid"]] = None
        elif has.get(q["bid"], (0,)) is not None and q["L"] > has.get(q["bid"], (0,))[0]:
            has[q["bid"]] = (q["L"], i)
    out, n, etage = {}, {k: 0 for k in "vbpf"}, 0
    family = {}
    for f in (ROOT / "data" / "auto").glob("*.json"):
        family |= json.loads(f.read_text())["walls"]
    for i, q in enumerate(walls):
        up = floors(q, family[q["bid"]])
        etage += len(up)
        if up:  # le rez-de-chaussée s'arrête sous les fenêtres ajoutées
            q = {**q, "w": {**q["w"], "rows": [*q["w"]["rows"], *([z, h, u, w, 1] for u, z, w, h, _ in up)]}}
        rows = up + layout(q, S.get(i, []), D.get(i, []), (has.get(q["bid"]) or (0, -1))[1] == i)
        if rows:
            out.setdefault(q["bid"], []).append({"a": q["w"]["a"], "b": q["w"]["b"], "ops": rows})
            for r in rows[len(up):]:
                n[r[4]] += 1
    lines = [f' "{b}": {json.dumps(w, ensure_ascii=False, separators=(",", ":"))}' for b, w in sorted(out.items())]
    OUT.write_text('{\n "source": "osm, maquette-2022",\n "certainty": 1,\n "walls": {\n' + ",\n".join(lines) + "\n }\n}\n")
    print(f"{len(walls)} murs sur rue, {sum(map(len, out.values()))} complétés dans {len(out)} bâtiments ; vitrines {n['v']}, portes de boutique {n['b']}, portes {n['p']}, fenêtres {n['f']}, fenêtres d'étage {etage} ; "
          f"commerces posés {len(shops) - lost} sur {len(shops)} ; {OUT.stat().st_size / 1e3:.0f} ko")


if __name__ == "__main__":
    main()
