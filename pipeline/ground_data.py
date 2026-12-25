"""Prépare les données de sol -> data/work/ground/

    python pipeline/ground_data.py lidar      sol.npz : sol LiDAR 25 cm (altitude), 10 cm (intensité, couleur)
    python pipeline/ground_data.py e2026      2026.npz : faces, matières et altitudes d'aujourd'hui (aussi e1895 ... e1978)
    python pipeline/ground_data.py arbres     arbres.npz : arbres et haies des six époques
    python pipeline/ground_data.py poteaux    poteaux.npz : poteaux et voitures en stationnement vus par le LiDAR 2025
    python pipeline/ground_data.py mobilier   mobilier.npz : mobilier de rue des six époques

Les choix par rue et par époque (revêtements, largeurs, terre-pleins, arbres, objets) sont dans data/ground/<époque>.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon, box
from shapely.ops import linemerge, nearest_points, polygonize, substring, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from blocks import topo
from config import CRS, ORIGIN, RAW, ROOT, WORK, detail_polygon

OUT = WORK / "ground"
MARGIN = 30
UNDER = 0.4  # le sol passe sous les murs, pour ne laisser aucun jour au pied des façades


def extent():
    x0, y0, x1, y1 = detail_polygon().bounds
    return tuple(int(v) for v in (np.floor(x0 - MARGIN), np.floor(y0 - MARGIN), np.ceil(x1 + MARGIN), np.ceil(y1 + MARGIN)))


def enregistrer(nom, d):
    """Écrit à côté puis remplace d'un coup : personne ne lit un fichier à moitié écrit."""
    np.savez_compressed(OUT / f"_{nom}", **d)
    (OUT / f"_{nom}").replace(OUT / nom)


def lidar():
    """Dalle par dalle : la mémoire reste sous 3 Go."""
    import laspy

    x0, y0, x1, y1 = extent()
    H, W = (y1 - y0) * 4, (x1 - x0) * 4
    h, w = (y1 - y0) * 10, (x1 - x0) * 10
    out = dict(z=np.full((H, W), np.nan, "f4"), sd=np.zeros((H, W), "f4"), n=np.zeros((H, W), "u2"),
               n10=np.zeros((h, w), "u1"), i10=np.zeros((h, w), "u2"), rgb10=np.zeros((h, w, 3), "u1"))
    for f in sorted((RAW / "lidar2025").glob("*.laz")):
        X, Y = (float(v) - o for v, o in zip(f.name.split(".")[0].split("_"), ORIGIN))
        # Fenêtre de la dalle, alignée sur les deux grilles (multiples de 0,5 m).
        a0, b0, a1, b1 = int(max(X, x0)), int(max(Y, y0)), int(min(X + 500, x1)), int(min(Y + 500, y1))
        if a0 >= a1 or b0 >= b1:
            continue
        S = {r: [np.zeros((b1 - b0) * r * (a1 - a0) * r, "f4") for _ in range(k)] for r, k in ((4, 3), (10, 5))}
        with laspy.open(f) as las:
            for c in las.chunk_iterator(4_000_000):
                m = np.asarray(c.classification) == 2
                x, y, z = (np.asarray(v)[m] - o for v, o in zip((c.x, c.y, c.z), ORIGIN))
                s = (x > a0) & (x < a1) & (y > b0) & (y < b1)
                x, y, z = x[s], y[s], z[s]
                col = [np.asarray(v)[m][s] for v in (c.intensity, c.red, c.green, c.blue)]
                for r, A in S.items():
                    k = ((b1 - y) * r).astype(int) * (a1 - a0) * r + ((x - a0) * r).astype(int)
                    for t, v in zip(A, (None, z, z * z) if r == 4 else (None, *col)):
                        t += np.bincount(k, v, minlength=len(t)).astype("f4")
        for r, A in S.items():
            sl = (slice((y1 - b1) * r, (y1 - b0) * r), slice((a0 - x0) * r, (a1 - x0) * r))
            A = [t.reshape((b1 - b0) * r, -1) for t in A]
            n = np.maximum(A[0], 1)
            if r == 4:
                out["n"][sl] = A[0]
                out["z"][sl] = np.where(A[0] > 0, A[1] / n, np.nan)
                out["sd"][sl] = np.sqrt(np.maximum(A[2] / n - (A[1] / n) ** 2, 0))
            else:
                out["n10"][sl], out["i10"][sl] = np.minimum(A[0], 255), A[1] / n
                out["rgb10"][sl] = np.stack([v / n / 256 for v in A[2:]], -1)
        print(f.name, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "sol.npz", extent=np.array([x0, y0, x1, y1]), **out)
    print("sol", out["z"].shape, f"{np.isfinite(out['z']).mean():.0%}")


# ---------------------------------------------------------------- vecteurs

def parts(g, kind="Polygon"):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == kind and not q.is_empty]


@lru_cache
def osm():
    """OpenStreetMap dans le repère local : liste de (tags, géométrie)."""
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)

    def loc(pts):
        x, y = t.transform([p["lon"] for p in pts], [p["lat"] for p in pts])
        return np.c_[np.array(x) - ORIGIN[0], np.array(y) - ORIGIN[1]]
    out = []
    for e in json.loads((RAW / "vecteurs" / "osm.json").read_text())["elements"]:
        tags = e.get("tags")
        if not tags:
            continue
        if e["type"] == "node":
            g = Point(loc([e])[0])
        elif e["type"] == "way":
            c = loc(e["geometry"])
            if len(c) < 2:
                continue
            linear = ("highway" in tags and tags.get("area") != "yes") or "barrier" in tags or "railway" in tags
            g = Polygon(c).buffer(0) if len(c) > 3 and np.allclose(c[0], c[-1]) and not linear else LineString(c)
        else:
            m = [q for q in e.get("members", []) if q.get("geometry") and len(q["geometry"]) > 1]
            rings = {r: unary_union(list(polygonize(unary_union([LineString(loc(q["geometry"])) for q in m if (q.get("role") == "inner") == r]))))
                     for r in (False, True) if any((q.get("role") == "inner") == r for q in m)}
            if tags.get("type") != "multipolygon" or False not in rings:
                continue
            g = rings[False].difference(rings.get(True, Polygon()))
        if not g.is_empty:
            out.append((tags, g))
    return out


@lru_cache
def fiches():
    """Fiches des bâtiments, lues une seule fois : un plan garde les mêmes façades du début à la fin."""
    out = []
    for f in sorted((ROOT / "data" / "buildings").glob("*.json")):
        for essai in range(20):
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
                break
            except json.JSONDecodeError:  # fiche en cours d'écriture
                if essai == 19:
                    raise
                time.sleep(0.25)
    return out


def abords(D, lod2):
    """Maisons des fiches à cheval sur le bord du domaine, ou juste dehors, avec leur cour et 3 m de marge.

    La cour est la parcelle d'aujourd'hui si elle est petite, sinon l'enveloppe du bâtiment. Au-delà de 60 m, c'est une silhouette lointaine.
    """
    par, out = topo("doref.dr_rts_parcelle").geometry, []
    for r in fiches():
        sols = [Polygon(e["mass"]["footprint"]).buffer(0) for e in r.get("states", []) if (e.get("mass") or {}).get("footprint")]
        for q in sols or list(lod2.geometry[lod2["id"] == r["id"]]):
            if q.distance(D) < 60 and not D.contains(q.buffer(3)):
                cour = [p for p in par[par.intersects(q)].make_valid() if p.area < 2000 and p.intersection(q).area > 1]
                out.append(unary_union([q.convex_hull, *cour]).buffer(3, join_style="mitre"))
    return unary_union(out)


# Allée plantée et lisière du parc, au sud de l'hôpital militaire : on les voit de la rue par le portail (photo de février 1946).
PARC_HOPITAL = [(229, -26), (241, -30), (290, -47), (306, -53), (331, -64), (322, -92), (285, -90), (234, -62), (231, -45)]


@lru_cache
def site():
    """Domaine et emprises communes : dict(D domaine, B bâti, P parcelles, H eau apparente)."""
    D = detail_polygon().buffer(20)
    b = gpd.read_file(WORK / "buildings.gpkg", layer="lod2")
    A = abords(D, b)
    D = D.union(closed(D.union(A), 5.0).intersection(A.buffer(10))).union(Polygon(PARC_HOPITAL))
    B = unary_union(b.geometry[b.geometry.intersects(D)].buffer(0.02))
    par = topo("doref.dr_rts_parcelle").geometry
    P = unary_union(par[par.intersects(D)].make_valid()).buffer(0.02).buffer(-0.02)
    h = topo("doref.dr_rts_hydrographie")
    H = unary_union(h.geometry[(h.type_passage == "Apparent") & h.intersects(D)].make_valid())
    return dict(D=D, B=B, P=P, H=H.intersection(D), W=[q for g in h.geometry[(h.type_passage == "Sous_ouvrage") & h.intersects(D)].make_valid() for q in parts(g)])


def bridges(absent=()):
    """Ponts : [(polygone du tablier au-dessus de l'eau, lignes de culée)] ; le reste des ouvrages est au ras de l'eau."""
    s = site()
    names = [(t.get("name", ""), g) for t, g in osm() if t.get("man_made") == "bridge"]
    out = []
    for q in s["W"]:
        if q.area < 60 or q.length > 200:
            continue
        near = min(names, key=lambda a: a[1].distance(q.centroid))[0] if names else ""
        if near in absent:
            continue
        all_ = topo("doref.dr_rts_hydrographie")
        water = unary_union(all_.geometry[(all_.type_passage == "Apparent") & all_.intersects(q.buffer(30))].make_valid()).buffer(0.05)
        banks = q.boundary.difference(water)
        out.append((q, [l for l in parts(linemerge(banks) if banks.geom_type == "MultiLineString" else banks, "LineString") if l.length > 1]))
    return out


def eau_avant(epoch):
    """Rivière d'une époque passée : celle d'aujourd'hui, sous les ponts absents aussi."""
    s, vus = site(), [q for q, _ in bridges(past_rules(epoch).get("ponts_absents", []))]
    return unary_union([s["H"], *[q.buffer(0.02) for q in s["W"] if not any(q.equals(v) for v in vus)]]).intersection(s["D"])


def ouvrages(epoch):
    """Ponts d'une époque passée, puis quais en encorbellement : un tablier mince, qui n'a qu'une rive."""
    R = past_rules(epoch)
    out = bridges(R.get("ponts_absents", []))
    if R.get("encorbellements"):
        H = eau_avant(epoch)
        for o in R["encorbellements"]:
            for q in parts(shape_of(o).intersection(H)):
                if q.area > 1:
                    mur = q.boundary.intersection(H.boundary.buffer(0.02))
                    out.append((q, [l for l in parts(linemerge(mur) if mur.geom_type == "MultiLineString" else mur, "LineString") if l.length > 0.3]))
    return out


def ponts_anciens(epoch, ponts):
    """Ponts d'avant, à la place de ceux d'aujourd'hui : [(numéro à partir de 1, règle)], d'après `ponts` dans data/ground/<époque>.json."""
    return [(k + 1, o) for o in (past_rules(epoch).get("ponts", []) if epoch != "2026" else []) for k, (q, _) in enumerate(ponts) if q.contains(Point(o["pt"]))]


def on_bridges(faces, ponts=None):
    """Repère les faces portées par un pont (numéro à partir de 1), en les coupant à la limite de l'eau."""
    ponts = bridges() if ponts is None else ponts
    out = []
    for f in faces:
        rest = f["poly"]
        for k, (q, _) in enumerate(ponts):
            if f["cls"] != "eau" and rest.intersects(q):
                out += [dict(f, poly=p, pont=k + 1) for p in parts(rest.intersection(q)) if p.area > 1e-3]
                rest = rest.difference(q)
        out += [dict(f, poly=p, pont=0) for p in parts(rest)] if rest is not f["poly"] else [dict(f, pont=0)]
    return out


def pontoon():
    """Ponton flottant du quai des Bateliers."""
    q = [q for q in site()["W"] if q.length > 200]
    return q[0].buffer(0) if q else Polygon()

DRIVE = {"residential", "tertiary", "living_street", "unclassified", "primary"}
WALK = {"pedestrian", "footway", "path", "cycleway", "service", "steps"}


def ways(kinds, named=False):
    D = site()["D"]
    return [(t, g) for t, g in osm() if t.get("highway") in kinds and g.geom_type == "LineString" and g.intersects(D)
            and (not named or "name" in t)]


@lru_cache
def streets(epoch="2026"):
    """Axes de rue par nom, d'un seul tenant quand c'est possible : {nom: [LineString lissée]}."""
    by = {}
    for t, g in ways(DRIVE | {"pedestrian"}, True):
        by.setdefault(t["name"].replace("Zürich", "Zurich"), []).append(g)
    out = {}
    for k, v in by.items():
        u = unary_union(v)
        u = linemerge(u) if u.geom_type != "LineString" else u
        out[k] = [LineString(chaikin(np.array(q.coords))) for q in parts(u, "LineString") if q.length > 4]
    out = {k: v for k, v in out.items() if v}
    for k, o in (past_rules(epoch).get("axes", {}) if epoch != "2026" else {}).items():  # rues disparues
        out[k] = [LineString(chaikin(np.array(o["pts"], float)))]
    return out


def chaikin(c, n=2):
    for _ in range(n):
        if len(c) < 3:
            return c
        a, b = c[:-1] * 0.75 + c[1:] * 0.25, c[:-1] * 0.25 + c[1:] * 0.75
        c = np.vstack([c[:1], np.stack([a, b], 1).reshape(-1, 2)[1:-1], c[-1:]])
    return c


# ---------------------------------------------------------------- découpage d'aujourd'hui

def close_gaps(lines, lim, reach=4.0):
    """Prolonge les bouts libres des bordures jusqu'à la ligne la plus proche."""
    tree, ext = STRtree(lines), []
    bouts = [c for q in lines for c in (q.coords[0], q.coords[-1])]
    near = STRtree([Point(c) for c in bouts])
    for i, q in enumerate(lines):
        if q.is_ring:
            continue
        for k in (0, -1):
            e = Point(q.coords[k])
            if lim.distance(e) < 5e-4 or any(j != i and lines[j].distance(e) < 5e-4 for j in tree.query(e.buffer(0.02))):
                continue
            c = np.array(q.coords)
            d = c[0] - c[1] if k == 0 else c[-1] - c[-2]
            d = d / (np.linalg.norm(d) + 1e-9)
            best = None
            for g in [lines[j] for j in tree.query(e.buffer(reach)) if j != i] + [lim]:
                n = nearest_points(e, g)[1]
                v = np.array([n.x - e.x, n.y - e.y])
                L = float(np.hypot(*v))
                if L <= reach and (best is None or L * (1.6 - 0.6 * float(v @ d) / (L + 1e-9)) < best[0]):
                    best = (L * (1.6 - 0.6 * float(v @ d) / (L + 1e-9)), n, v / (L + 1e-9))
            if best:
                _, n, v = best
                # Sur un bout de ligne : le sommet exact. Ailleurs : 1 cm au-delà, pour être sûr de couper la ligne.
                over = 0.0 if any(Point(c).distance(n) < 1e-6 for c in (bouts[j] for j in near.query(n.buffer(0.01)))) else 0.01
                ext.append(LineString([e, (n.x + v[0] * over, n.y + v[1] * over)]))
    return ext


def close_mouths(lines, walls, dom, reach=9.0, step=0.5):
    """Ferme le trottoir au débouché des rues latérales : sinon il rejoint la chaussée par là et la bordure ne sépare rien."""
    _, cuts, _, _ = shapely.polygonize_full([shapely.unary_union(lines, grid_size=0.001)])
    new = []
    for c in parts(linemerge(MultiLineString(parts(cuts, "LineString"))) if len(parts(cuts, "LineString")) > 1 else cuts, "LineString"):
        if c.length < 8:
            continue
        p = shapely.line_interpolate_point(c, np.arange(step / 2, c.length, step))
        near = shapely.shortest_line(p, walls)
        end = shapely.get_coordinates(shapely.get_point(near, -1))
        jump = np.nonzero(np.hypot(*np.diff(end, axis=0).T) > 2.0)[0]
        for k in {*jump.tolist(), *(jump + 1).tolist()}:
            a, b = shapely.get_coordinates(near[k])
            L = np.hypot(*(b - a))
            if 0.3 < L < reach:
                e = (b - a) / L * 0.01
                l = LineString([a - e, b + e])
                if dom.buffer(0.02).contains(l):
                    new.append(l)
    return new


def polygon_faces(lines, dom):
    f = [q for q in polygonize(shapely.unary_union(lines, grid_size=0.001)) if q.area > 1e-4]
    return [q for q in f if dom.contains(q.representative_point())]


def absorb(faces, keep, area=0.6, width=0.12):
    """Fond les miettes dans la voisine qui partage la plus longue limite."""
    faces, keep = list(faces), list(keep)
    order = sorted(range(len(faces)), key=lambda i: faces[i].area)
    tree, alive = STRtree(faces), [True] * len(faces)
    into = list(range(len(faces)))

    def root(i):
        while into[i] != i:
            i = into[i]
        return i
    for i in order:
        q = faces[i]
        if q.area > area and 2 * q.area / q.length > width:
            continue
        best = (0.0, None)
        for j in tree.query(q.buffer(0.01)):
            r = root(int(j))
            if r != i and alive[r] and keep[r] == keep[i]:
                L = q.boundary.intersection(faces[r].boundary).length
                if L > best[0]:
                    best = (L, r)
        if best[1] is not None:
            r = best[1]
            u = unary_union([faces[r], q])
            if u.geom_type == "Polygon":
                faces[r], alive[i], into[i] = u, False, r
    return [f for f, a in zip(faces, alive) if a]


def nearest_street(pts, epoch="2026"):
    """Nom de la rue dont l'axe est le plus proche de chaque point."""
    names = [(k, q) for k, v in streets(epoch).items() for q in v]
    tree = STRtree([q for _, q in names])
    return [names[i][0] for i in tree.nearest([Point(p) for p in pts])]


def partition_2026(extra=()):
    s = site()
    D, B, P, H = s["D"], s["B"], s["P"], s["H"]
    dom = D.difference(B.buffer(-UNDER, join_style="mitre"))
    pub = D.difference(P).difference(B)
    y = P.difference(B).intersection(D).buffer(-0.5).buffer(0.5, join_style="mitre")
    y = unary_union([q for q in parts(y) if q.area > 1.5])
    yards = y.buffer(0.1 + UNDER, join_style="mitre").intersection(dom).difference(pub)
    k = topo("doref.dr_rts_element_voirie")
    k = unary_union([*k.geometry[(k.type_entite == "affleurement") & k.intersects(dom)], *extra]).intersection(dom)
    kerbs = parts(linemerge(k) if k.geom_type != "LineString" else k, "LineString")
    eaux = unary_union([H.boundary, pontoon().boundary]).intersection(dom)
    lim = unary_union([yards.boundary, dom.boundary, eaux])
    base = [k, *close_gaps(kerbs, lim), yards.boundary, dom.boundary, eaux]
    F = polygon_faces([*base, *close_mouths(base, unary_union([yards.boundary, dom.boundary]), dom)], dom)
    kind = ["eau" if H.contains(q.representative_point()) else "cour" if yards.contains(q.representative_point()) else "voie" for q in F]
    F = absorb(F, kind)
    return F, k, yards, H


def classify_2026(F, yards, H):
    s = site()
    drive, walk = STRtree([g for _, g in ways(DRIVE)]), STRtree([g for _, g in ways({"pedestrian"})])
    green = STRtree([g for t, g in osm() if g.geom_type.endswith("Polygon") and (t.get("landuse") in ("grass", "flowerbed", "village_green"))])
    wall = unary_union([s["B"], yards]).buffer(0.05)
    out = []
    for q in F:
        r = q.representative_point()

        def cover(tree):
            return sum(q.intersection(tree.geometries[i]).length for i in tree.query(q))
        if H.contains(r):
            c = "eau"
        elif yards.contains(r) or s["P"].contains(r):
            c = "cour"
        elif cover(drive) * 4 > 0.25 * q.area and cover(drive) > 5:
            c = "chaussee"
        elif cover(walk) * 4 > 0.18 * q.area and cover(walk) > 4:
            c = "pieton"
        elif q.boundary.intersection(wall).length > 1.0:
            c = "trottoir"
        else:
            c = "ilot"
        g = sum(q.intersection(green.geometries[i]).area for i in green.query(q)) / q.area
        out.append((c, g > 0.5))
    return out


# ---------------------------------------------------------------- altitudes

RES = 0.5
SCALES = (0.6, 1.6, 4.5, 13.0)


def raster_labels(polys, res=0.25):
    x0, y0, x1, y1 = extent()
    return rasterize([(q, i + 1) for i, q in enumerate(polys)], out_shape=(round((y1 - y0) / res), round((x1 - x0) / res)),
                     transform=from_origin(x0, y1, res, res), fill=0, dtype="int32")


def _regress(w, z, scales=SCALES, rappel=0.06):
    """Régression linéaire locale à plusieurs échelles, bornée à la face (w : poids 0..1, grille RES)."""
    h, W = w.shape
    X, Y = np.meshgrid((np.arange(W) - W / 2) * RES, (np.arange(h) - h / 2) * RES)
    zm = float((w * z).sum() / w.sum())
    z = np.where(w > 0, z - zm, 0)
    out = None
    for s in reversed(scales):
        def G(a):
            return cv2.GaussianBlur(a, (0, 0), s / RES, borderType=cv2.BORDER_CONSTANT)
        c = G(w) + 1e-12
        mx, my, mz = G(w * X) / c, G(w * Y) / c, G(w * z) / c
        xx, yy, xy = G(w * X * X) / c - mx * mx, G(w * Y * Y) / c - my * my, G(w * X * Y) / c - mx * my
        xz, yz = G(w * X * z) / c - mx * mz, G(w * Y * z) / c - my * mz
        lam = rappel * s * s  # pente rappelée vers zéro quand les mesures ne la fixent pas
        det = (xx + lam) * (yy + lam) - xy * xy
        a, b = ((yy + lam) * xz - xy * yz) / det, ((xx + lam) * yz - xy * xz) / det
        f = mz + a * (X - mx) + b * (Y - my)
        if out is None:
            out = np.where(c > 1e-6, f, 0)
        else:
            t = np.clip((c - 0.12) / 0.25, 0, 1)
            out = out + (f - out) * t * t * (3 - 2 * t)
    return out + zm


def fields(polys, z, weight, tile=240, pad=40, scales=SCALES, clip=(0.05, 0.25), rappel=0.06):
    """Altitude lissée de chaque face, prolongée de 1,5 m : {i: (j0, i0, tableau)} sur la grille RES."""
    x0, y0, x1, y1 = extent()
    lab = raster_labels(polys)
    H2, W2 = lab.shape[0] // 2, lab.shape[1] // 2
    out = {}
    ok = np.isfinite(z) & (weight > 0)
    z = np.where(ok, z, 0)
    for i, q in enumerate(polys):
        a, b, c, d = q.bounds
        J0, J1 = max(int((a - x0) / RES) - 4, 0), min(int((c - x0) / RES) + 5, W2)
        I0, I1 = max(int((y1 - d) / RES) - 4, 0), min(int((y1 - b) / RES) + 5, H2)
        F = np.full((I1 - I0, J1 - J0), np.nan, "f4")
        for ti in range(I0, I1, tile):
            for tj in range(J0, J1, tile):
                a0, a1, b0, b1 = max(ti - pad, I0), min(ti + tile + pad, I1), max(tj - pad, J0), min(tj + tile + pad, J1)
                m = lab[a0 * 2:a1 * 2, b0 * 2:b1 * 2] == i + 1
                near = cv2.dilate(m.astype("u1"), np.ones((13, 13), "u1"))[::2, ::2] > 0
                if not near.any():
                    continue
                # Loin des bords : une cellule à cheval sur une bordure mélange deux niveaux.
                e = cv2.erode(m.astype("u1"), np.ones((3, 3), "u1")) > 0
                sl = (slice(a0 * 2, a1 * 2), slice(b0 * 2, b1 * 2))
                w = (e & ok[sl]) * weight[sl]
                if w.sum() < 12:
                    w = (m & ok[sl]) * weight[sl]
                if w.sum() < 2:
                    continue
                zz = z[sl]

                def pool(v):
                    return v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2).sum((1, 3)).astype("f8")
                for _ in range(3):
                    n = pool(w)
                    f = _regress(n / 4, np.where(n > 0, pool(w * zz) / np.maximum(n, 1e-9), 0), scales, rappel)
                    r = np.abs(zz - np.repeat(np.repeat(f, 2, 0), 2, 1))
                    lim = np.clip(3 * np.median(r[w > 0]), *clip)
                    w2 = w * (r < lim)
                    if w2.sum() < 0.5 * w.sum():
                        break
                    w = w2
                f = np.where(near, f, np.nan)
                ii, jj = slice(max(ti, a0) - a0, min(ti + tile, I1) - a0), slice(max(tj, b0) - b0, min(tj + tile, J1) - b0)
                F[ti - I0:min(ti + tile, I1) - I0, tj - J0:min(tj + tile, J1) - J0] = f[ii, jj]
        if np.isfinite(F).any():
            out[i] = (I0, J0, F)
    return out, lab


# ---------------------------------------------------------------- plans par époque

PAVES = ("pave_gres", "pave_gres_roule")  # moussus, ou roulés sur les chaussées d'avant 1978
TINT = {"asphalte": "#77767a", "pave_beton": "#a39c93", "pave_gres": "#94857a", "dalle_granit": "#a8a59f", "bordure_granit": "#a6a39d",
        "terre": "#83705a", "herbe": "#686a47", "gravier": "#b3a68f", "beton": "#aaa69e", "eau": "#3f4a44"}
SURFACE = {"asphalt": "asphalte", "paving_stones": "pave_beton", "sett": "pave_gres", "unhewn_cobblestone": "pave_gres", "concrete": "beton",
           "concrete:plates": "beton", "compacted": "gravier", "fine_gravel": "gravier", "grass": "herbe", "paved": "pave_beton", "wood": "bois_brut"}


def rules(epoch):
    f = ROOT / "data" / "ground" / f"{epoch}.json"
    return json.loads(f.read_text()) if f.exists() else {}


@lru_cache
def surface_tree():
    """Axes et leur revêtement connu : (arbre, liste de (nom, classe, chaussée, trottoir))."""
    w = [(t, g) for t, g in ways(DRIVE | WALK - {"service"}) if t.get("footway") != "crossing"]
    att = []
    for t, g in w:
        side = t.get("sidewalk:both:surface") or t.get("sidewalk:right:surface") or t.get("sidewalk:left:surface")
        att.append((t.get("name", "").replace("Zürich", "Zurich"), t["highway"], SURFACE.get(t.get("surface")), SURFACE.get(side), t.get("footway") == "sidewalk"))
    return STRtree([g for _, g in w]), att


def dominant(q, want):
    """Attribut majoritaire, en longueur d'axe, dans la face (sinon l'axe le plus proche)."""
    tree, att = surface_tree()
    best = {}
    for i in tree.query(q):
        v = want(att[i])
        if v:
            best[v] = best.get(v, 0) + q.intersection(tree.geometries[i]).length
    best = {k: v for k, v in best.items() if v > 0.5}
    if best:
        return max(best, key=best.get)
    near = sorted((tree.geometries[i].distance(q), int(i)) for i in tree.query(q.buffer(12)) if want(att[i]))
    return want(att[near[0][1]]) if near else None


def split_by_surface(q, want):
    """Coupe une grande chaussée là où le revêtement des axes change (cellules de Voronoï)."""
    tree, att = surface_tree()
    seg, val = [], []
    for i in tree.query(q):
        v, g = want(att[i]), q.intersection(tree.geometries[i])
        for l in parts(g, "LineString"):
            if v and l.length > 1:
                seg.append(l)
                val.append(v)
    if len(set(val)) < 2:
        return [(q, val[0] if val else None)]
    own = {}
    for l, v in zip(seg, val):
        for d in np.arange(0.5, l.length, 1.5):
            c = l.interpolate(d)
            own.setdefault((round(c.x * 2) / 2 + 0.013, round(c.y * 2) / 2 + 0.017), v)
    pts, own = [Point(c) for c in own], list(own.values())
    cells = shapely.make_valid(shapely.get_parts(shapely.voronoi_polygons(MultiPoint(pts), extend_to=q)))
    idx = STRtree(pts).query_nearest(shapely.centroid(cells), all_matches=False)[1]
    idx = [next((int(i) for i in STRtree(pts).query(c, predicate="contains")), int(j)) for c, j in zip(cells, idx)]
    out = []
    for v in dict.fromkeys(own):
        z = shapely.union_all([c for c, i in zip(cells, idx) if own[i] == v], grid_size=0.001)
        out += [(p, v) for p in parts(q.intersection(z.simplify(0.6))) if p.area > 0.5]
    rest = q.difference(unary_union([p for p, _ in out]).buffer(1e-4))
    return out + [(p, out[0][1]) for p in parts(rest) if p.area > 0.05]


def yard_materials(polys):
    """Revêtement probable des cours, d'après la couleur aérienne 2025 (points de sol) : herbe, gravier, pavés ou enrobé."""
    d = np.load(OUT / "sol.npz")
    x0, _, _, y1 = d["extent"]
    rgb, n = d["rgb10"], d["n10"]
    out = []
    for q in polys:
        a, b, c, e = q.bounds
        i0, i1, j0, j1 = int((y1 - e) * 10), int((y1 - b) * 10) + 1, int((a - x0) * 10), int((c - x0) * 10) + 1
        m = rasterize([(q, 1)], out_shape=(i1 - i0, j1 - j0), transform=from_origin(x0 + j0 / 10, y1 - i0 / 10, 0.1, 0.1), dtype="uint8") > 0
        w = rgb[i0:i1, j0:j1][: m.shape[0], : m.shape[1]].astype("f4")
        m = m[: w.shape[0], : w.shape[1]] & (n[i0:i1, j0:j1] > 0)
        if m.sum() < 30:
            out.append("asphalte")
            continue
        p = w[m]
        s = p.sum(1) + 1
        green = np.median((2 * p[:, 1] - p[:, 0] - p[:, 2]) / s)
        warm = np.median((p[:, 0] - p[:, 2]) / s)
        out.append("herbe" if green > 0.045 else "gravier" if warm > 0.10 else "pave_beton" if warm > 0.03 else "asphalte")
    return out


def by_street(faces, rues):
    """Nomme les faces et applique les règles de chaque rue : {classe: {mat, tint}} et {"teintes": {matière: teinte}}."""
    out = []
    for f in faces:
        def want(n, f=f):
            r = rues.get(n, {})
            return n if f["mat"] != "herbe" and (f["cls"] in r or f["mat"] in r.get("teintes", {})) else None
        for q, n in split_by_name(f["poly"], want) if f["cls"] in ("chaussee", "pieton", "trottoir", "ilot") and rues else [(f["poly"], None)]:
            g = dict(f, poly=q, nom=n or "")
            if n:
                g.update({a: b for a, b in rues[n].get(f["cls"], {}).items() if a in ("mat", "tint")})
                g["tint"] = rues[n].get("teintes", {}).get(g["mat"], g["tint"])
            out.append(g)
    todo = [f for f in out if not f["nom"]]
    for f, n in zip(todo, nearest_street([f["poly"].representative_point() for f in todo])):
        f["nom"] = n
    return out


def markings(faces, core=1000, pad=120):
    """Marquages au sol lus dans l'intensité du LiDAR (la peinture renvoie plus que l'enrobé) : [(polygone, remplacement, classes)]."""
    road = unary_union([f["poly"] for f in faces if f["cls"] == "chaussee" and f["mat"] == "asphalte"]).buffer(-0.42)
    with np.load(OUT / "sol.npz") as d:
        x0, _, _, y1 = d["extent"]
        I10, N10 = d["i10"], d["n10"]
    out = []

    def G(v, s):
        return cv2.GaussianBlur(v, (0, 0), s)
    for i0 in range(0, N10.shape[0], core):
        for j0 in range(0, N10.shape[1], core):
            a0, b0 = max(i0 - pad, 0), max(j0 - pad, 0)
            sl = (slice(a0, i0 + core + pad), slice(b0, j0 + core + pad))
            n = N10[sl]
            X, Y = x0 + b0 / 10, y1 - a0 / 10
            zone = road.intersection(shapely.box(X, Y - n.shape[0] / 10, X + n.shape[1] / 10, Y))
            if zone.is_empty or zone.area < 5:
                continue
            M = rasterize([(zone, 1)], out_shape=n.shape, transform=from_origin(X, Y, 0.1, 0.1), dtype="uint8") > 0
            a, k = I10[sl].astype("f4"), ((n > 0) & M).astype("f4")
            c = G(k, 0.7)
            f = np.where(c > 0.08, G(a * k, 0.7) / np.maximum(c, 1e-3), 0)
            k = k * (a < 1.12 * G(a * k, 15) / np.maximum(G(k, 15), 1e-3))
            r = np.where(M, f / np.maximum(G(a * k, 15) / np.maximum(G(k, 15), 1e-3), 1), 0)
            m, lab, st, cen = cv2.connectedComponentsWithStats((r > 1.115).astype("u1"), connectivity=4)
            for i in range(1, m):
                x, y, w, h, area = st[i]
                if area < 12 or area > 6000 or not (i0 <= cen[i][1] + a0 < i0 + core and j0 <= cen[i][0] + b0 < j0 + core):
                    continue
                on = lab[y:y + h, x:x + w] == i
                if r[y:y + h, x:x + w][on].max() < 1.2:
                    continue
                q = marking(on, area)
                if q is not None:
                    out.append((Polygon(q * (0.1, -0.1) + (X + x / 10, Y - y / 10)), dict(cls="marquage", mat="asphalte", tint="#dcdad2"), {"chaussee"}))
    return out


def marking(on, area):
    """Rectangle d'une bande peinte (pixels de 10 cm), ou None pour un pictogramme ou une tache."""
    m = cv2.resize(np.pad(on.astype("u1"), 1), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = cv2.boxPoints(cv2.minAreaRect(max(cs, key=cv2.contourArea))) / 2 - 1 + 0.25
    e, f = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e) < np.hypot(*f):
        e, f = f, e
    L, W = float(np.hypot(*e)) + 0.5, float(np.hypot(*f)) + 0.5
    if area < 0.55 * L * W or W > 12 or L < max(1.6 * W, 6):
        return None
    u, v = e / np.hypot(*e) * L / 2, np.array([-e[1], e[0]]) / np.hypot(*e) * np.clip(area / L, 1.0, 6.0) / 2
    o = c.mean(0)
    return np.array([o - u - v, o - u + v, o + u + v, o + u - v])


def tram_rails():
    """Rails des lignes d'aujourd'hui (référentiel topographique), noyés dans la chaussée."""
    g = topo("doref.dr_rts_voie_tramway")
    dom = site()["D"]
    return [(l.buffer(0.03, cap_style="flat"), dict(cls="rail", mat="metal", tint="#77736d"), {"chaussee", "ilot", "trottoir", "pieton"}) for q in g.geometry[g.intersects(dom)] for l in parts(q, "LineString") if l.length > 1]


def bands(R):
    """Bandes de dallage contrastées des places : [{"lignes", "largeur", "mat", "tint"}]."""
    out = []
    for b in R.get("bandes", []):
        for pts in b["lignes"]:
            out.append((LineString(pts).buffer(b["largeur"] / 2, cap_style="flat"), dict(mat=b["mat"], tint=b["tint"]), {"pieton", "trottoir", "ilot"}))
    return out


def plan_2026(talus=True):
    """Faces d'aujourd'hui : [dict(poly, cls, mat, tint, nom)], lignes de bordure. talus=False : sans les talus plantés du quai, pour les époques passées."""
    R = rules("2026")
    L = [l for l in R.get("lignes", []) if talus or not l.get("garde_classe")]
    F, k, yards, H = partition_2026([LineString(l["pts"]) for l in L])
    C, D = classify_2026(F, yards, H), list(F)
    if any(l.get("garde_classe") for l in L):  # ces lignes coupent une face sans changer la classe ni le revêtement de ce qui reste
        F0, _, yards0, H0 = partition_2026([LineString(l["pts"]) for l in L if not l.get("garde_classe")])
        C0, tree = classify_2026(F0, yards0, H0), STRtree(F0)
        avant = [tree.query(q.representative_point(), predicate="within") for q in F]
        C, D = [C0[i[0]] if len(i) else c for i, c in zip(avant, C)], [F0[i[0]] if len(i) else q for i, q in zip(avant, F)]
    face = []
    yard = iter(yard_materials([q for q, (c, _) in zip(F, C) if c == "cour"]))
    for q, (c, green), de in zip(F, C, D):
        f = dict(poly=q, cls=c, nom="", mat=None, tint=None, de=de)
        if c == "eau":
            f["mat"] = "eau"
        elif c == "cour":
            f["mat"] = next(yard)
            if green:
                f["mat"] = "herbe"
        elif green:
            f["mat"] = "herbe"
        face.append(f)
    out = []
    for f in face:
        de = f.pop("de")
        if f["cls"] in ("chaussee", "pieton"):
            n = len(out)
            for p, v in split_by_surface(f["poly"], lambda a: a[2] if a[1] in DRIVE or f["cls"] == "pieton" and a[1] == "pedestrian" else None):
                out.append(dict(f, poly=p, mat=f["mat"] or v or "asphalte", champ=n))
        else:
            if f["mat"] is None:
                f["mat"] = dominant(de, lambda a: a[3] or (a[2] if a[4] else None)) or "asphalte"
                if f["cls"] == "ilot":
                    f["mat"] = "pave_beton"
            out.append(dict(f, champ=len(out)))
    out = by_street(out, R.get("rues", {}))
    for r in R.get("faces", []):
        if r.get("cls") == "quai" and not talus:
            continue
        p = Point(r["at"])
        for f in out:
            if f["poly"].contains(p):
                f.update({a: b for a, b in r.items() if a in ("cls", "mat", "tint", "nom", "ang", "lon")})
                if "niveau" in r:  # même pente que la face qui contient ce point : aucune marche entre les deux
                    f["champ"] = next(g["champ"] for g in out if g["poly"].contains(Point(r["niveau"])))
    # Zones : même pavage, même teinte et même nom pour toutes les faces d'une place (ang : direction des lignes, lon : longueur des pavés).
    for r in R.get("zones", []):
        z = Polygon(r["poly"])
        for f in out:
            if f["cls"] in r["cls"] and f["mat"] == r["mat"] and z.contains(f["poly"].representative_point()):
                f.update({a: b for a, b in r.items() if a in ("tint", "nom", "ang", "lon")})
    for f in out:
        f["tint"] = f["tint"] or TINT[f["mat"]]
    pt = pontoon()
    keep = []
    for f in out:
        if f["poly"].intersection(pt).area > 0.5 * f["poly"].area:
            f.update(cls="ponton", mat="bois_brut", tint="#8f8674", champ=-2)
        keep.append(f)
    fill_gaps(keep)
    au_mur(keep)
    return on_bridges(keep), k


def au_mur(faces):
    """Aujourd'hui aussi, le trottoir touche la façade : les bandes étroites passent de la cour au trottoir voisin."""
    T = [f for f in faces if f["cls"] in ("trottoir", "pieton")]
    cours = [f for f in faces if f["cls"] == "cour"]
    neuf = bande_au_mur(unary_union([f["poly"] for f in T]), unary_union([f["poly"] for f in cours]), murs("2026"))
    tree, prises = shapely.STRtree([f["poly"] for f in T]), {}
    for q in parts(neuf):
        near = tree.query(q, predicate="dwithin", distance=0.01)
        if len(near):
            i = max(near, key=lambda i: q.buffer(0.02).intersection(T[i]["poly"]).area)
            prises.setdefault(int(i), []).append(q)
    pris = []
    for i, qs in prises.items():
        g = max(parts(unary_union([T[i]["poly"], *qs]).buffer(0.001).buffer(-0.001)), key=lambda q: q.area)
        for j in tree.query(g):  # ne déborde pas sur le trottoir d'à côté
            if j != i:
                g = g.difference(T[j]["poly"])
        T[i]["poly"] = max(parts(g), key=lambda q: q.area)
        pris.append(T[i]["poly"])
    pris = unary_union(pris)
    for f in cours:
        q = parts(f["poly"].difference(pris))
        f["poly"] = max(q, key=lambda q: q.area) if q else Polygon()
        faces += [dict(f, poly=g) for g in sorted(q, key=lambda q: -q.area)[1:] if g.area > 0.01]
    faces[:] = [f for f in faces if not f["poly"].is_empty]


def fill_gaps(faces):
    """Rattache à la face voisine les éclats de terrain non bâti que la partition a laissés de côté."""
    s = site()
    left = s["D"].difference(s["B"].intersection(murs("2026").buffer(0.02)).buffer(-UNDER, join_style="mitre")).difference(shapely.union_all(shapely.buffer([f["poly"] for f in faces], 5e-4)))
    tree = STRtree([f["poly"] for f in faces])
    for q in parts(left):
        if q.area < 2e-3:
            continue
        g = q.buffer(1.5e-3, join_style="mitre")
        near = [k for k in tree.query(g, predicate="intersects") if faces[k]["cls"] not in ("eau", "ponton")]
        if near:
            k = max(near, key=lambda k: faces[k]["poly"].intersection(g).area)
            u = faces[k]["poly"].union(g.difference(unary_union([faces[j]["poly"] for j in near if j != k])))
            faces[k]["poly"] = max(parts(u), key=lambda v: v.area)
        elif q.area > 1:  # courette fermée par les murs : une cour à elle
            mat = yard_materials([q])[0]
            faces.append(dict(poly=q, cls="cour", nom="", mat=mat, tint=TINT[mat], champ=max(f["champ"] for f in faces) + 1))


# ---------------------------------------------------------------- détail fin et écriture

STEP = 2.0  # pas des limites de faces, commun à tous les îlots
KEYS = ("cls", "mat", "tint", "nom")


def kerb_strips(faces, kerbs, stone=0.2, gutter=0.3, sauf=()):
    """Pierre de bordure côté haut, caniveau pavé côté chaussée ; les deux gardent le champ d'altitude de leur face.

    sauf : classes qui ne reçoivent jamais de bordure (les maisons des époques passées)."""
    road = unary_union([f["poly"] for f in faces if f["cls"] == "chaussee"])
    other = unary_union([f["poly"] for f in faces if f["cls"] not in ("chaussee", "eau")])
    line = kerbs.intersection(road.boundary.buffer(0.004)).intersection(other.boundary.buffer(0.004))
    line = unary_union([q for q in parts(linemerge(unary_union(parts(line, "LineString"))), "LineString") if q.length > 0.3])
    hi, lo = (line.buffer(w, cap_style="flat", join_style="mitre", mitre_limit=2) for w in (stone, gutter))
    out = []
    for f in faces:
        if f["cls"] == "eau" or f["cls"] in sauf:
            out.append(f)
            continue
        is_road = f["cls"] == "chaussee"
        band = lo if is_road else hi
        s = f["poly"].intersection(band)
        for p in parts(f["poly"].difference(band)):
            out.append(dict(f, poly=p))
        for p in parts(s):
            out.append(dict(f, poly=p, cls="caniveau" if is_road else "bordure", mat=f.get("caniveau") or "pave_gres" if is_road else "bordure_granit",
                            tint=f.get("tint_caniveau") or "#8d8a85" if is_road else TINT["bordure_granit"]))
    return out, line


def carve(faces, marks):
    """Incruste des motifs plans (marquages, dalles) dans les faces : [(poly, dict de remplacement, classes)]."""
    tree = STRtree([m[0] for m in marks])
    out = []
    for f in faces:
        hit = [marks[i] for i in tree.query(f["poly"], predicate="intersects") if f["cls"] in marks[i][2]]
        if not hit:
            out.append(f)
            continue
        rest = f["poly"]
        for q, new, _ in hit:
            for p in parts(rest.intersection(q)):
                if p.area > 0.004:
                    out.append(dict(f, poly=p, **new))
        rest = rest.difference(unary_union([h[0] for h in hit]))
        out += [dict(f, poly=p) for p in parts(rest)]
    return out


def carve_wide(faces, marks, cell=40.0):
    """Comme carve, en découpant d'abord les très grandes faces en carreaux : les trous restent peu nombreux."""
    out = []
    tree = STRtree([m[0] for m in marks]) if marks else None
    for f in faces:
        if tree is None or f["poly"].area < 3000 or not len(tree.query(f["poly"])):
            out.append(f)
            continue
        x0, y0, x1, y1 = f["poly"].bounds
        for i in range(int(np.floor(x0 / cell)), int(np.ceil(x1 / cell))):
            for j in range(int(np.floor(y0 / cell)), int(np.ceil(y1 / cell))):
                out += [dict(f, poly=p) for p in parts(f["poly"].intersection(shapely.box(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell))) if p.area > 1e-4]
    return carve(out, marks)


def arrange(faces, step=STEP):
    """Réseau commun de sommets : toutes les limites nouées au millimètre, puis découpées au pas donné."""
    src = STRtree([f["poly"] for f in faces])
    net = shapely.unary_union([f["poly"].boundary for f in faces], grid_size=0.001)
    cells = [q for q in polygonize(net) if q.area > 1e-5]
    pt = [q.representative_point() for q in cells]
    a, b = src.query(pt, predicate="within")
    own = dict(zip(a.tolist(), b.tolist()))
    groups = {}
    for i, q in enumerate(cells):
        if i in own:
            groups.setdefault(own[i], []).append(q)
    out = []
    for j, qs in sorted(groups.items()):
        out += [dict(faces[j], poly=densify(q, step)) for q in qs]
    return out


def densify(q, step):
    def ring(r):
        c = np.round(np.array(r.coords)[:, :2], 3)
        out = []
        for a, b in zip(c[:-1], c[1:]):
            rev = tuple(b) < tuple(a)  # même découpe quel que soit le sens de parcours
            p, r_ = (b, a) if rev else (a, b)
            n = max(int(np.ceil(np.hypot(*(r_ - p)) / step - 1e-9)), 1)
            t = np.linspace(0, 1, n + 1)[:, None]
            s = np.round(p + (r_ - p) * t, 7)  # au dixième de millimètre, deux arêtes presque parallèles se croiseraient
            out.append((s[::-1] if rev else s)[:-1])
        return np.vstack(out)
    return Polygon(ring(q.exterior), [ring(r) for r in q.interiors])


def save(epoch, levels, champs, ponts=()):
    """Écrit data/work/ground/<époque>.npz ; levels : listes de faces pour les niveaux de détail 0, 1 et 2."""
    d = dict(extent=np.array(extent()), res=RES)
    ids = sorted(champs)
    d["champ_ids"] = np.array(ids)
    d["champ_pos"] = np.array([champs[i][:2] for i in ids])
    d["champ_shape"] = np.array([champs[i][2].shape for i in ids])
    d["champ_z"] = np.concatenate([np.asarray(champs[i][2], "f4").ravel() for i in ids])
    for k, faces in enumerate(levels):
        t, c, off = shapely.to_ragged_array([f["poly"] for f in faces])
        d.update({f"coords{k}": c, f"rings{k}": off[0], f"polys{k}": off[1], f"champ{k}": np.array([f["champ"] for f in faces]), f"pont{k}": np.array([f.get("pont", 0) for f in faces])})
        d.update({f"{a}{k}": np.array([f[a] for f in faces]) for a in KEYS})
        d.update({f"ang{k}": np.array([f.get("ang", np.nan) for f in faces], "f4"), f"lon{k}": np.array([f.get("lon", 0) for f in faces], "f4"),
                  f"rang{k}": np.array([f.get("rang", 0) for f in faces], "f4"), f"axe{k}": np.array([f.get("axe", -1) for f in faces], "i4"),
                  f"herbe{k}": np.array([f.get("herbe", 1) for f in faces], "f4")})
    ax = [(k, np.array(q.coords)) for k, q in (axes(epoch) if epoch != "2026" else [(k, q) for k, v in streets().items() for q in v])]
    d.update(axes=np.vstack([c for _, c in ax]), axes_off=np.r_[0, np.cumsum([len(c) for _, c in ax])], axes_nom=np.array([k for k, _ in ax]))
    cul = [(k + 1, np.array(l.coords)[:, :2]) for k, (_, ls) in enumerate(ponts) for l in ls]
    d.update(culees=np.vstack([c for _, c in cul]) if cul else np.zeros((0, 2)), culees_off=np.r_[0, np.cumsum([len(c) for _, c in cul])].astype(int), culees_pont=np.array([k for k, _ in cul], int))
    minces = [(k + 1, o) for k, (q, _) in enumerate(ponts) for o in (past_rules(epoch).get("encorbellements", []) if epoch != "2026" else []) if shape_of(o).buffer(0.05).contains(q)]
    anciens = ponts_anciens(epoch, ponts)
    d.update(minces=np.array([k for k, _ in minces], int), colonnes=np.array([(*c, k) for k, o in minces for c in o["colonnes"] if ponts[k - 1][0].contains(Point(c[:2]))], float).reshape(-1, 4),
             droits=np.array([(k, o["epaisseur"]) for k, o in anciens], float).reshape(-1, 2), piles=np.array([(*c, k) for k, o in anciens for c in o["piles"]], float).reshape(-1, 6),
             escaliers=np.array([(*e["palier"][0], *e["palier"][1], *e["pied"], e["largeur"], k) for k, o in minces for e in o.get("escaliers", [])], float).reshape(-1, 8))
    OUT.mkdir(parents=True, exist_ok=True)
    enregistrer(f"{epoch}.npz", d)


def champ_polys(faces):
    by = {}
    for f in faces:
        by.setdefault(f["champ"], []).append(f["poly"])
    ids = sorted(by)
    return ids, [unary_union([p.buffer(0.001) for p in by[i]]) for i in ids]


def tabliers():
    """Dessus des ponts mesuré par le LiDAR (classe 17, absente de sol.npz) : lignes, colonnes, altitude, nombre, écart-type par cellule de 25 cm."""
    import laspy

    f = OUT / "tabliers.npz"
    if not f.exists():
        x0, y0, x1, y1 = extent()
        W, zone, P = (x1 - x0) * 4, unary_union([q for q, _ in bridges()]), []
        for g in sorted((RAW / "lidar2025").glob("*.laz")):
            X, Y = (float(v) - o for v, o in zip(g.name.split(".")[0].split("_"), ORIGIN))
            if zone.intersects(shapely.box(X, Y, X + 500, Y + 500)):
                with laspy.open(g) as las:
                    for c in las.chunk_iterator(4_000_000):
                        m = np.asarray(c.classification) == 17
                        x, y, z = (np.asarray(v)[m] - o for v, o in zip((c.x, c.y, c.z), ORIGIN))
                        k = shapely.contains_xy(zone, x, y)
                        P.append(np.stack([((y1 - y[k]) * 4).astype(int) * W + ((x[k] - x0) * 4).astype(int), z[k]], 1))
        P = np.vstack(P)
        u, r, n = np.unique(P[:, 0].astype("i8"), return_inverse=True, return_counts=True)
        z = np.bincount(r, P[:, 1]) / n
        sd = np.sqrt(np.maximum(np.bincount(r, P[:, 1] ** 2) / n - z ** 2, 0))
        np.savez_compressed(f, i=u // W, j=u % W, z=z.astype("f4"), n=n, sd=sd.astype("f4"))
    return np.load(f)


def au_ras(faces, petit=8.0):
    """Petit îlot du plan topographique pris dans un trottoir (pied d'arceaux, dalle, grille) : trop peu de points pour un niveau à lui, il prend celui du trottoir."""
    grands = [f for f in faces if f["cls"] in ("trottoir", "pieton", "ilot", "cour") and f["poly"].area >= petit]
    arbre = STRtree([f["poly"] for f in grands])
    for f in faces:
        if f["cls"] == "ilot" and f["poly"].area < petit and not f["pont"]:
            bord = f["poly"].boundary
            part = {int(j): bord.intersection(grands[j]["poly"].buffer(0.03)).length for j in arbre.query(f["poly"].buffer(0.03), predicate="intersects")}
            if part and sum(part.values()) > 0.6 * bord.length:
                f["champ"] = grands[max(part, key=part.get)]["champ"]


def measured_fields(faces):
    d = np.load(OUT / "sol.npz")
    z, n, sd = d["z"], d["n"], d["sd"]
    # Sur un pont, le sol relevé est celui de la berge, dessous : le tablier a ses propres points.
    n[raster_labels([q for q, _ in bridges()]) > 0] = 0
    t = tabliers()
    z[t["i"], t["j"]], n[t["i"], t["j"]], sd[t["i"], t["j"]] = t["z"], np.minimum(t["n"], 99), t["sd"]
    w = np.where((n > 0) & (sd < 0.06), np.minimum(n, 3) / 3, 0).astype("f4")
    # Un trottoir de pont pris dans la même face qu'une berge en contrebas reçoit son propre champ.
    for f in [f for f in faces if f["pont"] and f["cls"] not in ("eau", "ponton")]:
        dedans, autour = ((raster_labels([q]) > 0) & (w > 0) for q in (f["poly"], f["poly"].buffer(4).intersection(unary_union([g["poly"] for g in faces if g["champ"] == f["champ"] and not g["pont"]]))))
        if dedans.any() and autour.any() and z[autour].min() < np.median(z[dedans]) - 1:
            f["champ"] = 100000 * f["pont"] + f["champ"]
    au_ras(faces)
    ids, polys = champ_polys([f for f in faces if f["cls"] not in ("eau", "ponton")])
    out, lab = fields(polys, z, w)
    out = {i: (a, b, np.maximum(z, WATER + 0.25)) for i, (a, b, z) in out.items()}  # sous un pont sans mesure, une berge ne plonge pas sous l'eau
    # Faces sans mesure (sous un porche, un auvent) : altitude de la voisine la plus proche.
    good = sorted(out)
    tree, to = STRtree([polys[i] for i in good]), {}
    for i in range(len(polys)):
        if i not in out:
            to[ids[i]] = ids[good[int(tree.nearest(polys[i]))]]
    for f in faces:
        f["champ"] = -1 if f["cls"] == "eau" else -2 if f["cls"] == "ponton" else to.get(f["champ"], f["champ"])
    return {ids[i]: v for i, v in out.items()}, lab, ids


WATER = 0.03  # plan d'eau de l'Ill, mesuré (LiDAR, classe 9)


def e2026():
    faces, k = plan_2026()
    champs, _, _ = measured_fields(faces)
    marks = markings(faces) + tram_rails() + bands(rules("2026"))
    print("marquages", len(marks), flush=True)
    faces = carve_wide(faces, marks)
    fine, line = kerb_strips(faces, k)
    lite, _ = kerb_strips(faces, k, gutter=0.0)
    save("2026", [arrange(fine), arrange(lite, 4.0), arrange(faces, 8.0)], champs, bridges())
    print("2026", [len(v) for v in (faces, fine)], "faces ; bordures", round(line.length), "m")


# ---------------------------------------------------------------- époques passées

def past_rules(epoch):
    """Règles d'une époque, complétées par celles de l'époque dont elle hérite.

    Un élément qui porte `epoques` ne vaut que pour elles : un jardin ouvert plus tard, une haie arrachée depuis."""
    def complet(e):
        R = rules(e)
        if "herite" not in R:
            return R
        base = complet(R["herite"])
        return {**base, **R, **{k: {**base.get(k, {}), **R.get(k, {})} for k in ("defaut", "rues")}}
    return {k: [o for o in v if not isinstance(o, dict) or epoch in o.get("epoques", EPOCHS)] if isinstance(v, list) else v for k, v in complet(epoch).items()}


def shape_of(o):
    if "ligne" in o:
        return LineString(o["ligne"]).buffer(o["largeur"] / 2, cap_style="flat", join_style="mitre")
    return Polygon(o["poly"]).buffer(0)


def split_by_name(q, want, epoch="2026"):
    """Coupe une surface publique selon la rue la plus proche ; want(nom) -> valeur, None : règle commune."""
    pts, own = [], []
    for n, ls in streets(epoch).items():
        for l in ls:
            g = l.intersection(q.buffer(25))
            for g in parts(g, "LineString"):
                for d in np.arange(0.5, g.length, 3.0):
                    c = g.interpolate(d)
                    pts.append((round(c.x, 2), round(c.y, 2)))
                    own.append(n)
    if len(set(map(want, own))) < 2:
        return [(q, want(own[0]) if own else None)]
    seen = {}
    for c, n in zip(pts, own):
        seen.setdefault(c, n)
    pts, own = [Point(c) for c in seen], list(seen.values())
    cells = shapely.get_parts(shapely.voronoi_polygons(MultiPoint(pts), extend_to=q.envelope.buffer(50)))
    tree = STRtree(cells)
    by = {}
    for p, n in zip(pts, own):
        by.setdefault(want(n), []).append(cells[int(tree.nearest(p))])
    out, rest = [], q
    for v, cs in by.items():
        if v is None:
            continue
        z = shapely.union_all(cs, grid_size=0.001).simplify(1.0)
        g = rest.intersection(z)
        out += [(p, v) for p in parts(g) if p.area > 1e-4]
        rest = rest.difference(z)
    return out + [(p, None) for p in parts(rest) if p.area > 0.01]


def opened(g, r):
    return g.buffer(-r, quad_segs=6).buffer(r, quad_segs=6)


def closed(g, r):
    return g.buffer(r, quad_segs=6).buffer(-r, quad_segs=6)


def arrondi(poly, vif=60.0, pas=0.35):
    """Contour relevé point par point, rendu courbe : spline de Catmull-Rom entre les points, sauf aux angles plus vifs que `vif` degrés."""
    c = np.asarray(poly.exterior.coords)[:-1, :2]
    u = np.roll(c, -1, 0) - c
    a = np.arctan2(u[:, 1], u[:, 0])
    dur = np.abs((a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi) > math.radians(vif)
    t = (np.roll(c, -1, 0) - np.roll(c, 1, 0)) / 2
    out = []
    for i in range(len(c)):
        j = (i + 1) % len(c)
        L = np.hypot(*u[i])
        ti, tj = (u[i] if dur[k] else t[k] * L / max(np.hypot(*t[k]), 1e-9) for k in (i, j))
        for x in np.linspace(0, 1, max(int(L / pas), 1), endpoint=False):
            out.append((2 * x**3 - 3 * x**2 + 1) * c[i] + (x**3 - 2 * x**2 + x) * ti + (3 * x**2 - 2 * x**3) * c[j] + (x**3 - x**2) * tj)
    return Polygon(out).buffer(0)


def quay_faces(F, H):
    """Bandes de quai d'aujourd'hui au bord de l'eau : gardées avec leur propre niveau à toutes les époques."""
    near = H.buffer(16)
    return [f for f in F if f["cls"] in ("trottoir", "ilot", "pieton") and not f["pont"] and f["poly"].distance(H) < 6 and near.contains(f["poly"])
            and f["poly"].intersection(H).area < 0.5 * f["poly"].area]


def houses(epoch):
    """Emprise des bâtiments debout l'année de l'époque, d'après leurs fiches : les rues d'avant suivent leurs façades."""
    y, out = int(epoch), []
    for r in fiches():
        for e in r.get("states", []):
            sol = (e.get("mass") or {}).get("footprint")
            if sol and (e.get("from") or 0) <= y < (e.get("to") or 9999):
                out.append(Polygon(sol).buffer(0))
    return unary_union(out)


def disparues(epoch):
    """Maisons debout à l'époque et disparues ou rebâties depuis : celles dont l'emprise n'est plus la même aujourd'hui."""
    out = []
    for r in fiches():
        avant, apres = (unary_union([Polygon(e["mass"]["footprint"]).buffer(0) for e in r.get("states", []) if (e.get("mass") or {}).get("footprint") and (e.get("from") or 0) <= y < (e.get("to") or 9999)])
                        for y in (int(epoch), 2026))
        if avant.symmetric_difference(apres).area > 0.2 * avant.area:
            out.append(avant)
    return unary_union(out)


@lru_cache(None)
def murs(epoch):
    """Bâtiments debout, au ras du sol : exactement ceux que l'assemblage montre, disparus compris, avec leurs ailes."""
    from assemble import EPOCHS as DATES, present
    from check_epochs import ground_print
    from shell import table

    out = []
    for block in sorted(table().block.dropna().unique()):
        for bid, _, st in present(block, DATES[epoch]["year"]):
            out.append(ground_print(bid, st))
            out += [Polygon(m["footprint"]).buffer(0) for m in st.get("extra_masses", []) if "footprint" in m and (m.get("ground") or 0) < 4.6]  # ni balcon ni encorbellement
    return unary_union([g.buffer(0.02) for g in out])


def surfaces(g):
    """Les seuls polygones d'une géométrie."""
    return unary_union(parts(g))


def bande_au_mur(pub, prive, M, large=0.8, sous=0.05):
    """Ce que le sol public prend aux cours : toute bande de moins de `large` devant une façade debout, et `sous` mètres sous le mur."""
    M, bande = M.intersection(prive.buffer(1)), Polygon()
    for _ in range(2):  # deux fois : un recoin ajouté crée une nouvelle encoignure
        sol = pub.union(bande)
        neuf = closed(sol.union(M), large / 2 + 0.02).difference(M).intersection(prive)
        bande = unary_union([bande, *(q for q in parts(neuf) if q.distance(sol) < 0.01 and q.distance(M) < 0.01)])
        # Un recoin de cour de moins de 2 m², ouvert sur le trottoir et isolé par cette bande, suit le trottoir.
        reste = opened(prive.difference(M).difference(bande), large / 2 - 0.02)
        recoins = [q.buffer(0.03) for q in parts(reste) if q.area < 2 and q.distance(pub.union(bande)) < 0.03]
        # Puis les fentes entre deux maisons qui s'ouvrent sur ces recoins.
        fentes = [q for q in parts(neuf) if recoins and q.distance(unary_union(recoins)) < 0.01]
        bande = unary_union([bande, *recoins, *fentes]).difference(M).intersection(prive)
    # Un trait sans largeur, reste de calcul, traverserait une maison sur toute sa longueur une fois élargi.
    sol = opened(pub.union(bande), 0.003)
    return bande.union(M.intersection(sol.buffer(sous, join_style="mitre"))).buffer(0.002).intersection(prive)


def soude(g, e=0.001):
    """Ferme les fentes de deux millimètres. Des arêtes de moins d'un dixième de millimètre font parfois perdre au calcul une ruelle entière : on le vérifie, et on reprend sur une grille."""
    for h in (g, shapely.set_precision(g, 1e-4)):
        r = h.buffer(e).buffer(-e)
        if r.is_valid and r.area > g.area - 0.5:
            return r
    raise ValueError(f"surface perdue : {g.area - r.area:.1f} m²")


def jusqu_au_mur(prive, side, lane, road, M):
    """Trottoirs, ruelles et chaussées prolongés jusqu'aux façades debout. Les bordures ne bougent pas : elles sont déjà tracées."""
    old = out = [side, lane, road]
    reste = bande_au_mur(unary_union(old), prive, M)
    for loin in (0.87, 60.0):  # à la surface publique la plus proche, le trottoir d'abord ; puis le fond des passages étroits
        for i, g in enumerate(old):
            q = reste.intersection(g.buffer(loin))
            out = [*out[:i], unary_union([out[i], q]), *out[i + 1:]]
            reste = reste.difference(q)
    side, lane, road, prive = (surfaces(shapely.set_precision(surfaces(g), 1e-4)) for g in (*(soude(g) for g in out), prive))
    for g in (side, lane, road):  # grille d'un dixième de millimètre : sans elle, deux limites presque confondues font échouer le calcul
        prive = surfaces(prive.difference(g, grid_size=1e-4))
    lane = surfaces(lane.difference(side, grid_size=1e-4))
    road = surfaces(surfaces(road.difference(side, grid_size=1e-4)).difference(lane, grid_size=1e-4))
    return prive, side, lane, road


def plan_past(epoch):
    """Rues d'avant, sur les alignements du cadastre : trottoirs étroits, terre-pleins, places ; [faces], bordures, îlots."""
    R, s = past_rules(epoch), site()
    ponts = ouvrages(epoch)
    df, D = R["defaut"], s["D"]
    H = eau_avant(epoch)
    if R.get("encorbellements"):
        H = H.difference(unary_union([q for q, _ in ponts]))
    today, _ = plan_2026(talus=False)
    leves = [(o, arrondi(shape_of(o))) for o in R.get("trottoirs", [])]  # trottoirs relevés sur photo
    releves = unary_union([g for _, g in leves])
    # Talus de la rivière : le haut est relevé, la pente est celle que mesure le LiDAR d'aujourd'hui, le bas suit l'eau.
    talus = [(o, shape_of(o).intersection(D).difference(unary_union([H, *(q for q, _ in ponts)]))) for o in R.get("talus", [])]
    pentes = unary_union([g for _, g in talus] + [shape_of(o) for o in R.get("encorbellements", [])])  # la terrasse d'aujourd'hui y était une rue
    quai = [dict(f, poly=q, sol=df["quai"]) for f in quay_faces(today, H) for q in parts(f["poly"].difference(releves).difference(pentes)) if q.area > (0.5 if pentes.is_empty else 2)]
    quai += [dict(poly=q, sol=o) for o, g in talus for q in parts(g) if q.area > 0.5]
    Q = unary_union([f["poly"] for f in quai])
    prive = unary_union([s["P"], s["B"], *[shape_of(o) for o in R.get("ilots", [])]])
    prive = prive.difference(unary_union([shape_of(o) for o in R.get("voies", [])])).union(houses(epoch))
    prive = prive.buffer(0.4, join_style="mitre").buffer(-0.4, join_style="mitre")
    perdus = [q.buffer(0.01) for q in parts(houses(epoch).difference(prive)) if q.area > 0.03]  # au coin aigu de deux maisons, ce lissage mord sur elles
    prive = unary_union([prive, *perdus]) if perdus else prive
    friche = [o for o in R.get("zones", []) if o.get("voirie") is False]
    vide = unary_union([shape_of(o) for o in friche])
    debout = houses(epoch)  # un abri ou une cabine d'aujourd'hui, seul au milieu d'une place, n'y fait pas un trottoir d'avant
    prive = unary_union([q for q in parts(prive.intersection(D).difference(H).difference(Q).difference(vide)) if q.area > (4 if q.intersects(debout) else 25)])
    pub = D.difference(prive).difference(H).difference(Q).difference(vide)
    walls = unary_union([prive, vide.buffer(0)])
    side = Polygon()
    refuges = unary_union([shape_of(o) for o in R.get("iles", [])])
    rives_baties = unary_union([q for q in parts(prive) if not refuges.contains(q)])  # un kiosque posé sur un refuge n'a pas de trottoir à lui
    seuils = R["largeurs"]["seuils"]
    for (a, _), (_, w) in zip(seuils, seuils[1:]):
        r = a / 2
        side = side.union(opened(pub, r).buffer(0.42 * r + 0.05).intersection(pub).intersection(rives_baties.buffer(w, quad_segs=6)))
    # Côté rue d'une bordure relevée (entre les deux points `bord` du contour), la chaussée commence aussitôt.
    devant = Polygon()
    for o, g in leves:
        i, j = o["bord"]
        bord = g.exterior.intersection(LineString(o["poly"][i:j + 1]).buffer(0.4, cap_style="flat"))
        devant = devant.union(bord.buffer(1.5, cap_style="flat").difference(releves))
    sans = unary_union([shape_of(o).buffer(0.3) for o in R.get("sans_trottoir", [])])  # jusqu'au mur, sans liseré de trottoir
    side = side.union(releves.intersection(pub))
    lane = pub.difference(opened(pub, seuils[0][0] / 2).buffer(0.42 * seuils[0][0] / 2 + 0.05))
    lane = unary_union([q for q in parts(lane.difference(sans).difference(releves)) if q.area > 6 and q.distance(walls) < 0.5])
    road = opened(closed(pub.difference(side).difference(lane), 3.0), 1.1).intersection(pub).difference(lane)
    # Au débouché d'une place, les deux trottoirs ne doivent pas fermer la rue : 3,4 m de chaussée dans l'axe, 90 cm de trottoir au moins.
    axe = unary_union([l.buffer(1.7) for ls in streets(epoch).values() for l in ls]).intersection(pub.difference(prive.buffer(0.9))).difference(lane)
    road = closed(road.union(unary_union([q for q in parts(axe) if q.area > 3 and q.intersects(road.buffer(0.1))])), 1.5).intersection(pub).difference(lane)
    road = opened(road.union(devant.union(sans).intersection(pub).difference(lane)), 0.8).difference(releves).simplify(0.015)
    iles = [(o, shape_of(o).intersection(pub)) for o in R.get("iles", [])]
    for o in R.get("zones", []):
        if o not in friche and o["cls"] != "cour":
            iles.append((o, shape_of(o).intersection(pub).difference(prive.buffer(o.get("bord", 0)))))
    I = unary_union([g for _, g in iles])
    road = unary_union([q for q in parts(road.difference(I)) if q.area > 8])
    side = pub.difference(road).difference(I).difference(lane)
    # Les friches aussi laissent le trottoir venir au mur.
    clos, side, lane, road = jusqu_au_mur(unary_union([prive, vide.intersection(D).difference(H).difference(Q)]), side, lane, road, murs(epoch))
    prive = surfaces(prive.intersection(clos))
    out = []
    rang = R.get("rangs", {})

    def face(q, cls, champ, mat, tint, axe=-1):
        out.append(dict(poly=q, cls=cls, champ=champ, mat=mat, tint=tint, nom=A[axe][0] if axe >= 0 else "", axe=axe, rang=rang.get(cls, 0) if mat in PAVES else 0))
    A = axes(epoch)
    Z = bandes(road.union(lane), epoch)
    names = R.get("rues", {})

    def sol(cls, i):
        r = names.get(A[i][0] if i >= 0 else "", {}).get(cls, df[cls])
        return r["mat"], r["tint"]
    for q in parts(road):
        for p, i in par_rue(q, Z, A):
            face(p, "chaussee", 1, *sol("chaussee", i), i)
    for q in parts(side):
        if q.area > 0.02:
            for p, n in split_by_name(q, lambda n: n, epoch):  # au coin, le pavage tourne sur la bissectrice
                k = [i for i, (m, l) in enumerate(A) if m == n]
                i = min(k, key=lambda i: A[i][1].distance(p.representative_point())) if k else -1
                face(p, "trottoir", 0, *sol("trottoir", i), i)
    for q in parts(lane):
        for p, i in par_rue(q, Z, A):
            face(p, "ruelle", 2, df["ruelle"]["mat"], df["ruelle"]["tint"], i)
    for o, g in iles:
        for q in parts(g):
            face(q, "ilot", 0, o["mat"], o["tint"])
    blocks = [(q, df["cour"]["mat"], df["cour"]["tint"]) for q in parts(prive)]
    for o in friche:
        blocks += [(q, o["mat"], o["tint"]) for q in parts(shape_of(o).intersection(clos)) if q.area > 1]
    for k, (q, mat, tint) in enumerate(blocks):
        face(q, "cour", 10 + k, mat, tint)
    for k, f in enumerate(quai):
        face(f["poly"], "quai", 5000 + k, f["sol"]["mat"], f["sol"]["tint"])
    for q in parts(H.intersection(D)):
        face(q, "eau", -1, "eau", TINT["eau"])
    for o in R.get("revetements", []):  # secteur dont une photo montre le revêtement
        g, new, rest = shape_of(o), dict(mat=o["mat"], tint=o["tint"], rang=rang.get(o["cls"], 0) if o["mat"] in PAVES else 0), []
        new.update({"herbe": o["herbe"]} if "herbe" in o else {})  # densité des herbes folles, 0 à 2, si une photo la montre
        for f in out:
            if f["cls"] != o["cls"] or not f["poly"].intersects(g):
                rest.append(f)
                continue
            rest += [dict(f, poly=q, **new) for q in parts(f["poly"].intersection(g)) if q.area > 0.01]
            rest += [dict(f, poly=q) for q in parts(f["poly"].difference(g)) if q.area > 0.01]
        out = rest
    for champ, g, _ in trottoirs_bas(epoch):
        out = [dict(f, poly=q) for f in out for q in parts(f["poly"].difference(g) if f["cls"] == "trottoir" and f["poly"].intersects(g) else f["poly"])] + [
            dict(f, poly=q, champ=champ) for f in out if f["cls"] == "trottoir" for q in parts(f["poly"].intersection(g))]
    for f, name in zip(out, nearest_street([f["poly"].representative_point() for f in out], epoch)):
        f["nom"] = f["nom"] or name
    kerbs = road.boundary.intersection(unary_union([side, I]).buffer(0.002))
    marks = []
    for o in R.get("rails", []):
        l = LineString(chaikin(np.array(o["pts"], float), 3))
        for d in (-o["ecart"] / 2, o["ecart"] / 2):
            marks.append((l.offset_curve(d).buffer(0.035, cap_style="flat"), dict(cls="rail", mat="metal", tint="#6d6862"), {"chaussee", "ilot", "trottoir"}))
    for o in R.get("rigoles", []):  # rigoles pavées en travers d'une place, relevées sur photo
        l = LineString(o["pts"])
        (a, b), (c, d) = l.coords[0], l.coords[-1]
        marks.append((l.buffer(o["largeur"] / 2, cap_style="flat"), dict(cls="caniveau", ang=math.degrees(math.atan2(d - b, c - a)) % 180), {"chaussee"}))
    for o in R.get("marquages", []):  # bandes de peinture en travers d'un axe : passage pour piétons, rang de stationnement
        l, (w, long) = LineString(o["pts"]), o["bande"]
        u = np.subtract(l.coords[-1], l.coords[0]) / l.length
        v = np.array([-u[1], u[0]]) * long / 2
        for s in np.arange(w / 2, l.length, o["pas"]):
            c = np.array(l.coords[0]) + u * s
            marks.append((LineString([c - v, c + v]).buffer(w / 2, cap_style="flat"), dict(cls="marquage", mat="asphalte", tint="#dcdad2"), {"chaussee"}))
    vus = Polygon()  # une seule bande de dalles, même là où deux axes se suivent
    for l in sorted((q for ls in streets(epoch).values() for a in ls for q in parts(a.intersection(lane.buffer(-0.6)), "LineString")), key=lambda q: -q.length):
        for l in parts(l.difference(vus), "LineString"):
            if l.length <= 3:
                continue
            vus = vus.union(l.buffer(2.5))
            marks.append((l.buffer(0.16, cap_style="flat"), dict(cls="ruelle", mat="dalle_granit", tint=df["bordure"]["tint"]), {"ruelle"}))
    return on_bridges(out, ponts), kerbs, marks, today, df, ponts


def trottoirs_bas(epoch):
    """[(champ, surface, niveau)] : trottoir resté plus bas que la rue le long d'une façade (`trottoirs_bas`), et les marches qui y descendent, au départ de la ligne."""
    out = []
    for o in past_rules(epoch).get("trottoirs_bas", []):
        a, b = np.array(o["ligne"], float)
        u = (b - a) / np.hypot(*(b - a))
        v, n, g = np.array([u[1], -u[0]]) * o["largeur"], o["marches"], o["giron"]
        s = [g * i for i in range(n + 1)] + [float(np.hypot(*(b - a)))]
        out += [(6000 + len(out) + i, Polygon([a + u * p - v * 0.1, a + u * q - v * 0.1, a + u * q + v, a + u * p + v]), -o["profondeur"] * (i + 1) / (n + 1)) for i, (p, q) in enumerate(zip(s[:-1], s[1:]))]
    return out


def creux(F):
    """Cellules à plus de 50 cm sous leur entourage à 5 m, dans un tableau d'altitudes au pas RES."""
    n = round(5 / RES)
    P = np.pad(F, n, constant_values=np.nan)
    autour = np.nanmedian(np.stack([np.roll(P, (round(n * math.sin(a)), round(n * math.cos(a))), (0, 1)) for a in np.arange(16) * math.pi / 8]), 0)
    return cv2.dilate((autour - P > 0.5).astype("u1"), np.ones((3, 3), "u1"))[n:-n, n:-n] > 0


@lru_cache(None)
def seuils(epoch):
    """Portes des fiches debout à cette époque, hors garages : (x, y à 60 cm devant, altitude du seuil)."""
    from assemble import EPOCHS as DATES, present
    from shell import table

    out = []
    for block in sorted(table().block.dropna().unique()):
        for _, _, st in present(block, DATES[epoch]["year"]):
            for f in st.get("facades", []):
                a, b = np.array(f["a"][:2], float), np.array(f["b"][:2], float)
                u = (b - a) / max(np.hypot(*(b - a)), 1e-6)
                out += [(*(a + u * o["u"] + 0.6 * np.array([u[1], -u[0]])), o["z"]) for o in f.get("openings", []) if "porte" in o["t"] and "garage" not in o["t"]]
    return np.array(out, float).reshape(-1, 3)


def cours_basses(bas, i, j, x0, y1, z, n, portes, ecart=0.35):
    """Creux où s'ouvre une porte d'alors, son seuil au niveau mesuré : une vraie cour basse, à garder. Masque de même forme que `bas`."""
    lab = cv2.connectedComponents(bas.astype("u1"))[1]
    garde = set()
    for x, y, s in portes:
        a, b = int((y1 - y) / RES), int((x - x0) / RES)
        if 0 <= a - i < bas.shape[0] and 0 <= b - j < bas.shape[1] and lab[a - i, b - j]:
            w = np.s_[max(2 * a - 2, 0):2 * a + 4, max(2 * b - 2, 0):2 * b + 4]
            if (np.abs(z[w] - s)[n[w] > 0] < ecart).any():
                garde.add(lab[a - i, b - j])
    return np.isin(lab, list(garde))


def past_fields(faces, today, step, disparus, abaisses=(), hausses=(), ecartes=(), bas_cotes=(), portes=(), muettes=()):
    """Altitudes d'avant : niveau des trottoirs d'aujourd'hui prolongé sur toute la rue, chaussée en contrebas et bombée."""
    d = np.load(OUT / "sol.npz")
    x0, _, _, y1 = d["extent"]
    lab = raster_labels([f["poly"] for f in today])
    cls = np.array(["", *[f["cls"] for f in today]])[lab]
    z, n = d["z"], np.where((d["n"] > 0) & (d["sd"] < 0.06), np.minimum(d["n"], 3) / 3, 0).astype("f4")
    s = site()
    quai = unary_union([f["poly"] for f in faces if f["cls"] == "quai"]) if any(f["cls"] == "quai" for f in faces) else Polygon()
    all_ = s["D"].difference(unary_union([f["poly"] for f in faces if f["cls"] == "eau"])).difference(quai)
    street = np.isin(cls, ["chaussee", "pieton", "trottoir", "ilot"])
    qmask = raster_labels([quai]) > 0 if not quai.is_empty else np.zeros_like(street)
    w = np.where(street & ~qmask, n, 0).astype("f4")
    f0, _ = fields(parts(all_), np.where(cls == "chaussee", z + 0.11, z), w, pad=80, scales=(2.5, 6.0, 16.0))
    h, W = lab.shape[0] // 2, lab.shape[1] // 2
    S = np.full((h, W), np.nan, "f4")
    for i, j, F in f0.values():
        v = S[i:i + F.shape[0], j:j + F.shape[1]]
        v[:] = np.where(np.isfinite(F), F, v)
    bas = S.copy()  # trottoir descendu presque au niveau de la chaussée devant une porte cochère, relevé sur photo
    xs, ys = x0 + RES * (np.arange(W) + 0.5), y1 - RES * (np.arange(h) + 0.5)
    for o in abaisses:
        l = LineString(o["ligne"])
        a, b, c, e = l.buffer(3).bounds
        i, j = np.nonzero((ys > b) & (ys < e))[0], np.nonzero((xs > a) & (xs < c))[0]
        k = np.clip(1.6 - shapely.distance(shapely.points(*np.meshgrid(xs[j], ys[i])), l), 0, 1)
        bas[np.ix_(i, j)] -= (0.85 * step * k * k * (3 - 2 * k)).astype("f4")
    for g, dz in hausses:  # terre-plein plus haut que le trottoir voisin
        bas[raster_labels([g.buffer(0.5)], RES) > 0] += dz
    ch = {0: (0, 0, bas)}
    for k, g, dz in bas_cotes:
        a, b, c, e = g.buffer(2).bounds
        i, j, i1, j1 = int((y1 - e) / RES), int((a - x0) / RES), int((y1 - b) / RES) + 1, int((c - x0) / RES) + 1
        ch[k] = (i, j, S[i:i1, j:j1] + np.float32(dz))
    road = raster_labels([f["poly"] for f in faces if f["cls"] in ("chaussee",)], RES) > 0
    dist = cv2.distanceTransform(road.astype("u1"), cv2.DIST_L2, 5) * RES
    ch[1] = (0, 0, (S - step + np.minimum(0.022 * dist, 0.085)).astype("f4"))
    lane = raster_labels([f["poly"] for f in faces if f["cls"] == "ruelle"], RES) > 0 if any(f["cls"] == "ruelle" for f in faces) else np.zeros_like(road)
    to_road = cv2.distanceTransform((~road).astype("u1"), cv2.DIST_L2, 5) * RES
    hollow = np.minimum(cv2.distanceTransform(lane.astype("u1"), cv2.DIST_L2, 5) * RES * 0.05, 0.07)
    ch[2] = (0, 0, (S - hollow - step * np.clip(1 - to_road / 4, 0, 1)).astype("f4"))
    # Intérieurs d'îlots : cours mesurées aujourd'hui, raccordées au niveau de la rue sur leur pourtour.
    # Rappel de pente fort : sans mesure, le niveau reste entre ceux des voisins au lieu de prolonger une pente.
    yard = [f for f in faces if f["cls"] == "cour"]
    Sf = cv2.resize(np.nan_to_num(S), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)
    inner = raster_labels([f["poly"] for f in yard]) > 0
    okS = cv2.resize(np.isfinite(S).astype("u1"), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    zz = np.where(inner, z, Sf)
    ww = np.where(inner, np.where(np.isin(cls, ["cour", "trottoir", "pieton", "chaussee", "ilot"]), n, 0), okS & ~qmask).astype("f4")
    # Là où les maisons ont été remplacées depuis, la cour d'aujourd'hui (dalle, rampe) ne dit rien de l'ancienne : on part des rues.
    # Sans source, 1895 et 1913 gardent les altitudes de 1932 : la caserne, démolie entre-temps, ne change pas le niveau de ses cours.
    if not disparus.is_empty:
        ww[(raster_labels([disparus.buffer(10)]) > 0) & inner & (np.abs(zz - Sf) > 0.3)] = 0
    if len(muettes):  # cours dont le terrain a été refait depuis (`cours_sans_mesure`) : leur niveau vient des rues voisines
        ww[(raster_labels(list(muettes)) > 0) & inner] = 0
    for c in dict.fromkeys(f["champ"] for f in yard):  # une cour de deux matières garde un seul champ
        emprise = [unary_union([f["poly"] for f in yard if f["champ"] == c]).buffer(1.5)]
        for _ in range(6):  # rampes de garage et descentes de cave d'aujourd'hui : un creux étroit n'est pas l'ancien sol, on l'écarte et on recommence
            g, _ = fields(emprise, zz, ww, pad=80, scales=(1.0, 2.5, 7.0, 20.0), clip=(9.0, 9.0), rappel=4.0)
            if 0 not in g:
                break
            i, j, F = g[0]
            bas = creux(F)
            bas &= ~cours_basses(bas, i, j, x0, y1, z, n, portes)
            vu, bas = ww[2 * i:2 * (i + F.shape[0]), 2 * j:2 * (j + F.shape[1])], bas.repeat(2, 0).repeat(2, 1)
            if not vu[bas].any():
                break
            vu[bas] = 0
        ch[c] = g.get(0, (0, 0, S))
    qf = [f for f in faces if f["cls"] == "quai"]
    if qf:
        # Une butte propre à notre époque ne dit rien de la berge d'avant : là, le niveau suit les mesures voisines.
        # Un talus coupé en deux par un passage d'une autre matière garde une seule pente : un calcul par champ, pas par morceau.
        champs = list(dict.fromkeys(f["champ"] for f in qf))
        g, _ = fields([unary_union([f["poly"] for f in qf if f["champ"] == c]) for c in champs], z, np.where(raster_labels(list(ecartes)) > 0, 0, n).astype("f4") if len(ecartes) else n)
        ch.update({c: g[k] for k, c in enumerate(champs) if k in g})
        for f in qf:
            if f["champ"] not in ch:
                f["champ"] = 0
    return ch


@lru_cache(maxsize=8)
def axes(epoch):
    """[(rue, axe)], dans l'ordre où les époques passées les enregistrent ; les traverses de terre-plein sont écartées."""
    return [(k, q) for k, v in streets(epoch).items() for l in v if l.length >= 15 for q in droits(l)]


def droits(l, angle=35.0, r=6.0):
    """Axe coupé à ses coudes marqués : le pavage y change de direction."""
    t = np.arange(r, l.length - r, 1.0)
    if len(t):
        a, b, c = (shapely.get_coordinates(shapely.line_interpolate_point(l, t + d)) for d in (-r, 0, r))
        u, v = b - a, c - b
        tour = np.abs(np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
        if tour.max() > angle:
            d = float(t[tour.argmax()])
            return droits(substring(l, 0, d), angle, r) + droits(substring(l, d, l.length), angle, r)
    return [l]


def bandes(road, epoch):
    """[(numéro d'axe, surface)] sans recouvrement : la chaussée de chaque rue. Au carrefour, la rue qui traverse
    l'emporte sur celle qui débouche, puis la plus large sur la plus étroite."""
    A, edge, L = axes(epoch), road.boundary, {}
    shapely.prepare(road)
    for i, (_, l) in enumerate(A):
        cotes = [[], []]
        for d in np.arange(1.0, l.length - 0.5, 3.0):
            c, (ax, ay), (bx, by) = l.interpolate(d), l.interpolate(d - 0.5).coords[0], l.interpolate(d + 0.5).coords[0]
            if not road.contains(c):
                continue
            for k, s in enumerate((1, -1)):  # largeur de chaque côté de l'axe, qui n'est pas toujours au milieu
                g = LineString([c, (c.x - s * (by - ay) * 25, c.y + s * (bx - ax) * 25)]).intersection(edge)
                if not g.is_empty:
                    cotes[k].append(g.distance(c))
        if cotes[0] and cotes[1]:
            a, b = (float(np.median(v)) for v in cotes)
            L[i] = (round(a + b), l.length, (a - b) / 2, (a + b) / 2 + 0.1)
    reste, ordre = sorted(L, key=lambda i: (-L[i][0], -L[i][1], i)), []
    bouts = {i: [Point(A[i][1].coords[k]) for k in (0, -1)] for i in L}

    def debouche(i, j):
        """L'axe i finit-il au milieu de l'axe j ?"""
        return any(A[j][1].distance(p) < 2 and min(p.distance(q) for q in bouts[j]) > 6 for p in bouts[i])
    while reste:
        i = next((i for i in reste if not any(j != i and debouche(i, j) for j in reste)), reste[0])
        reste.remove(i)
        ordre.append(i)
    out, pris = [], Polygon()
    for i in ordre:
        _, _, dec, w = L[i]
        l = A[i][1]
        z = (l.offset_curve(dec) if abs(dec) > 0.05 else l).buffer(w, cap_style="flat", join_style="mitre")
        out.append((i, z.difference(pris)))
        pris = pris.union(z)
    return out


def par_rue(q, bandes_, A):
    """[(morceau, numéro d'axe)] : une surface par rue, pour que les rangs de pavés courent en travers de chacune."""
    gros = [[i, p] for i, z in bandes_ if z.intersects(q) for p in parts(q.intersection(z, grid_size=0.001)) if p.area > 6]
    if not gros:
        return [(q, int(np.argmin([l.distance(q) for _, l in A])))]
    out = []
    for p in parts(q.difference(unary_union([p for _, p in gros]), grid_size=0.001)):  # bords et recoins : à la rue qu'ils touchent le plus
        if p.area > 1e-4:
            c = [v[1].buffer(0.01).intersection(p.boundary).length for v in gros]
            k = int(np.argmax(c))
            if c[k] > 0:
                gros[k].append(p)
            else:
                out.append((p, gros[k][0]))
    return out + [(p, i) for i, *g in gros for p in parts(shapely.union_all(g, grid_size=0.001))]


def coeurs(faces, epoch):
    """Sol des cœurs d'îlots. Sans relevé : cour étroite pavée, grand espace libre en terre (règle `cour_large`, supposée).

    Puis les `zones` de classe « cour », relevées à la main sur les photos aériennes, dans l'ordre du fichier : la dernière l'emporte.
    `zones_ajoutees` : ce qu'une époque change aux zones dont elle hérite."""
    R = past_rules(epoch)
    df = R["defaut"]
    out = [f for f in faces if f["cls"] != "cour"]
    cour = [f for f in faces if f["cls"] == "cour"]
    large = df.get("cour_large")
    if large:
        libre = unary_union([f["poly"] for f in cour]).difference(murs(epoch))
        g = unary_union([q for q in parts(opened(libre, large["demi_largeur"])) if q.area > large["aire_min"]]).simplify(0.1)
        regle = dict(poly=g, mat=large["mat"], tint=large["tint"], seul=df["cour"]["mat"])
    zones = [dict(o, poly=shape_of(o)) for o in R.get("zones", []) + R.get("zones_ajoutees", []) if o["cls"] == "cour" and o.get("voirie") is not False]
    for o in ([regle] if large else []) + zones:
        new = dict(mat=o["mat"], tint=o["tint"], rang=R.get("rangs", {}).get("cour", 0) if o["mat"] in PAVES else 0, potager=o if o.get("dessin") == "potager" else None)
        rest = []
        for f in cour:
            if not f["poly"].intersects(o["poly"]) or f["mat"] != o.get("seul", f["mat"]):
                rest.append(f)
                continue
            rest += [dict(f, poly=q, **new) for q in parts(f["poly"].intersection(o["poly"])) if q.area > 1e-6]  # les éclats restent : pas de trou
            rest += [dict(f, poly=q) for q in parts(f["poly"].difference(o["poly"])) if q.area > 1e-6]
        cour = rest
    return out + cour


LEGUMES = ("potager", "#5b583f")  # rangs de légumes, dans la teinte de la matière
CULTURES = (("terre", "#75634f"), LEGUMES, LEGUMES, ("herbe", "#716f4b"), LEGUMES, LEGUMES)


@lru_cache
def parcelles(bornes, taille, graine):
    """Coupe un rectangle en parcelles inégales, par coupes successives en travers du plus grand côté. Rend (rectangle, tirage) ; le tirage est fixe."""
    rng, out, pile = np.random.default_rng(graine), [], [bornes]
    while pile:
        x0, y0, x1, y1 = pile.pop()
        w, h = x1 - x0, y1 - y0
        k = rng.uniform(1.15, 2.1)
        if w > k * taille[0] and w / taille[0] >= h / taille[1]:
            c = x0 + w * rng.uniform(0.36, 0.64)
            pile += [(x0, y0, c, y1), (c, y0, x1, y1)]
        elif h > k * taille[1]:
            c = y0 + h * rng.uniform(0.36, 0.64)
            pile += [(x0, y0, x1, c), (x0, c, x1, y1)]
        else:
            out.append(((x0, y0, x1, y1), rng.random(12)))
    return out


def planches(faces, detail=True):
    """Potagers : parcelles inégales séparées par des sentiers de terre, planches de culture d'environ 1,3 m. De loin, une teinte par parcelle.

    La photo aérienne donne les limites, la direction et la taille moyenne des parcelles ; le découpage exact et les cultures sont supposés."""
    out = []
    for f in faces:
        o = f.get("potager")
        if not o:
            out.append(f)
            continue
        c = o["poly"].centroid
        tourne = lambda g, s: shapely.affinity.rotate(g, s * o["ang"], origin=c)
        q, sol = tourne(f["poly"], -1), []
        for (x0, y0, x1, y1), r in parcelles(tourne(o["poly"], -1).bounds, tuple(o["parcelle"]), (int(abs(c.x) * 10), int(abs(c.y) * 10))):
            if not box(x0, y0, x1, y1).intersects(q):
                continue
            x0, y0, x1, y1 = x0 + 0.35, y0 + 0.35, x1 - 0.35, y1 - 0.35
            m = CULTURES[int(r[0] * 6)]
            if not detail or r[1] < 0.22:  # carré d'une seule tenue : herbe, pommes de terre ou terre labourée
                lots = [(box(x0, y0, x1, y1), m, 90 if y1 - y0 > x1 - x0 else 0)]
            else:
                long = (y1 - y0 > x1 - x0) != (r[2] < 0.3)  # planches le plus souvent dans la longueur
                a, b = (x0, x1) if long else (y0, y1)
                n = max(round((b - a) / 1.6), 1)
                cote = np.linspace(a, b, n + 1)
                bord = np.searchsorted(np.sort(r[3:6]), (np.arange(n) + 0.5) / n)  # deux à quatre cultures par parcelle
                lots = [(box(u + 0.14, y0, v - 0.14, y1) if long else box(x0, u + 0.14, x1, v - 0.14), m if k % 2 == 0 else CULTURES[int(r[6 + k] * 6)], 90 if long else 0) for u, v, k in zip(cote, cote[1:], bord)]
            sol += [(p, (*m, (o["ang"] + a) % 180 if m == LEGUMES else np.nan)) for g, m, a in lots for p in parts(g.intersection(q)) if p.area > 0.4]  # les rangs suivent la planche
        sol += [(p, (f["mat"], f["tint"], np.nan)) for p in parts(q.difference(unary_union([p for p, _ in sol])))]
        out += [dict(f, poly=tourne(p, 1), mat=m, tint=t, ang=a) for p, (m, t, a) in sol if p.area > 1e-6]
    return out


def contrebas(faces, ch, saut=0.3):
    """Quais bas ou hauts au pied d'une rue : le mur les sépare de la chaussée, sans pierre de bordure."""
    x0, _, _, y1 = np.load(OUT / "sol.npz")["extent"]
    road = unary_union([f["poly"] for f in faces if f["cls"] == "chaussee"])

    def niveau(k, p):
        i, j, F = ch[k]
        a, b = ((y1 - p[:, 1]) / RES).astype(int) - i, ((p[:, 0] - x0) / RES).astype(int) - j
        return F[np.clip(a, 0, F.shape[0] - 1), np.clip(b, 0, F.shape[1] - 1)]
    out = []
    for f in faces:
        l = f["poly"].boundary.intersection(road.buffer(0.3)) if f["cls"] == "quai" else LineString()
        if l.length > 0.3:
            p = shapely.get_coordinates(shapely.segmentize(l, 0.5))
            if np.nanmedian(np.abs(niveau(f["champ"], p) - niveau(1, p))) > saut:
                out.append(f["poly"].buffer(0.3))
    return unary_union(out)


def past(epoch):
    faces, kerbs, marks, today, df, ponts = plan_past(epoch)
    ch = past_fields(faces, today, df["ressaut"], disparues(max(epoch, "1932")), past_rules(epoch).get("abaisses", []), [(shape_of(o), o["hausse"]) for o in past_rules(epoch).get("iles", []) if "hausse" in o],
                     [Polygon(q) for o in past_rules(epoch).get("talus", []) for q in o.get("sans_mesure", [])], trottoirs_bas(epoch), seuils(epoch), [shape_of(o) for o in past_rules(epoch).get("cours_sans_mesure", [])])
    faces = coeurs(faces, epoch)
    kerbs = kerbs.difference(murs(epoch).buffer(-0.6))  # pas de pierre de bordure sous une maison
    kerbs = kerbs.difference(contrebas(faces, ch))
    rangs = past_rules(epoch).get("rangs", {})
    if "caniveau_lisse" in past_rules(epoch):
        for f in faces:
            if f["cls"] == "chaussee" and f["mat"] == "asphalte":
                f.update(caniveau="asphalte", tint_caniveau=f["tint"])
    fine, line = kerb_strips(carve(faces, marks), kerbs, stone=df["pierre"], gutter=0.31, sauf=("cour",))  # deux files de pavés le long de la bordure
    lite, _ = kerb_strips(faces, kerbs, stone=df["pierre"], gutter=0.0, sauf=("cour",))
    for f in fine + lite:
        if f["cls"] == "caniveau" and f["mat"] == "asphalte":
            continue  # l'asphalte va jusqu'à la bordure
        if f["cls"] in ("bordure", "caniveau"):
            f.update(mat=df[f["cls"]]["mat"], tint=df[f["cls"]]["tint"], rang=rangs.get(f["cls"], 0))
    save(epoch, [arrange(planches(fine)), arrange(planches(lite), 4.0), arrange(planches(faces, False), 8.0)], ch, ponts)
    print(epoch, [len(v) for v in (faces, fine)], "faces ; bordures", round(line.length), "m", flush=True)


def e1895():
    past("1895")


def e1913():
    past("1913")


def e1932():
    past("1932")


def e1945():
    past("1945")


def e1978():
    past("1978")


# ---------------------------------------------------------------- arbres et haies

EPOCHS = ("1895", "1913", "1932", "1945", "1978", "2026")


def city_trees():

    g = gpd.read_file(RAW / "vecteurs" / "patrimoine_arbore.geojson").to_crs(CRS)
    num = lambda v: float(str(v).replace(",", ".")) if v not in (None, "") and str(v) not in ("nan", "None") else 0.0  # noqa: E731
    return [dict(x=p.x - ORIGIN[0], y=p.y - ORIGIN[1], genre=str(r.genre or ""), essence=str(r.si_essence or ""), h=num(r.si_hauteur), w=num(r.si_largeur_couronne),
                 d=num(r.si_diametre_fut)) for p, r in zip(g.geometry, g.itertuples())]


def canopy():
    """Hauteur de végétation (LiDAR 2025) au-dessus du sol, grille 25 cm : (tableau, x0, y1)."""
    with np.load(WORK / "rasters.npz") as d:
        x0, _, _, y1 = d["extent"]
        veg, sol = d["veg"], d["sol"]
    g = np.nan_to_num(sol, nan=0).astype("f4")
    m = np.isfinite(sol).astype("f4")
    g = cv2.blur(g, (121, 121)) / np.maximum(cv2.blur(m, (121, 121)), 1e-3)
    return np.nan_to_num(veg - g, nan=0).astype("f4"), float(x0), float(y1)


def habit(genus, name, h):
    from krut.trees import habit as f

    return f(genus, name, h)


def crowns(T, C, x0, y1):
    """Hauteur et largeur de houppier mesurées dans le LiDAR : chaque cellule de feuillage revient à l'arbre le plus proche, à la taille de sa fiche près."""
    ij = np.argwhere(C > 2.0)
    p = np.stack([x0 + (ij[:, 1] + 0.5) / 4, y1 - (ij[:, 0] + 0.5) / 4], 1)
    z = C[ij[:, 0], ij[:, 1]]
    xy = np.array([(t["x"], t["y"]) for t in T])
    r = np.array([max(t["w"], 0.45 * t["h"], 3.0) / 2 for t in T])
    dist, k = cKDTree(xy).query(p, k=6, distance_upper_bound=9.0)
    k = np.where(np.isfinite(dist), k, 0)
    score = np.where(np.isfinite(dist), dist / r[k], np.inf)
    best = score.argmin(1)
    own, d, ok = k[np.arange(len(p)), best], dist[np.arange(len(p)), best], np.isfinite(score.min(1))
    out = []
    for i in range(len(T)):
        m = ok & (own == i)
        near = m & (d < 1.6)
        if near.sum() < 12:
            out.append((0.0, 0.0))
            continue
        h = float(np.percentile(z[m & (d < max(1.6, 0.6 * r[i]))], 96))
        out.append((h, float(2 * np.sqrt((m & (z > 0.25 * h)).sum() / 16 / np.pi))))
    return out


def trees_today():
    """Arbres de la ville, complétés par OpenStreetMap et par les cimes du LiDAR absentes des deux listes.

    Le LiDAR de 2025 l'emporte sur la fiche (écart gardé dans "ecart") ; un arbre sans végétation au LiDAR n'est gardé
    que s'il se voit sur une photo de 2026 (règle "arbres_vus") : sinon "absent", candidat pour 1978 seulement."""
    dom = site()["D"]
    C, x0, y1 = canopy()
    shapely.prepare(dom)
    T = [dict(t, lidar=False) for t in city_trees() if dom.contains(Point(t["x"], t["y"]))]
    xy = [(t["x"], t["y"]) for t in T]
    for t, g in osm():
        if t.get("natural") == "tree" and g.geom_type == "Point" and dom.contains(g) and min(np.hypot(g.x - a, g.y - b) for a, b in xy) > 3.0:
            T.append(dict(x=g.x, y=g.y, genre=t.get("genus") or t.get("species", "").split(" ")[0], essence="", h=0.0, w=0.0, d=0.0, lidar=False))
            xy.append((g.x, g.y))
    # Cimes sans arbre connu : maxima locaux espacés de 4 m, hors bâtiments.
    B = raster_mask(site()["B"].buffer(0.5), C.shape, x0, y1)
    V = np.where(B, 0, C)
    M = cv2.GaussianBlur(V, (0, 0), 2.5)
    pk = (M == cv2.dilate(M, np.ones((25, 25), "u1"))) & (M > 3.0)
    for i, j in np.argwhere(pk):
        x, y = x0 + (j + 0.5) / 4, y1 - (i + 0.5) / 4
        a = C[max(i - 4, 0):i + 5, max(j - 4, 0):j + 5]
        h, cover = float(np.percentile(a, 97)), float((C[max(i - 6, 0):i + 7, max(j - 6, 0):j + 7] > 2).mean())
        if cover < 0.45 or not 3.5 < h < 30 or not dom.contains(Point(x, y)):
            continue
        if min(np.hypot(x - a, y - b) for a, b in xy) > max(3.5, 0.33 * h):
            T.append(dict(x=x, y=y, genre="", essence="", h=h, w=0.0, d=0.0, lidar=True))
            xy.append((x, y))
    vus = rules("2026").get("arbres_vus", [])
    for t, (h, w) in zip(T, crowns(T, V, x0, y1)):
        fiche = t["h"]
        seen = next((v for v in vus if np.hypot(v["x"] - t["x"], v["y"] - t["y"]) < 1.0), None)
        i, j = int((y1 - t["y"]) * 4), int((t["x"] - x0) * 4)
        # Sous le houppier d'un voisin plus grand, le LiDAR ne tranche pas : la fiche est gardée.
        t["absent"] = h < 2.2 and seen is None and float(np.percentile(V[max(i - 6, 0):i + 7, max(j - 6, 0):j + 7], 97)) < 2.2
        if seen:
            t.update(h=seen["h"], w=seen["w"])
        elif h >= 2.2:
            t.update(h=min(h, 32.0), w=float(np.clip(w, 0.25 * h, 1.4 * h)))
        else:
            t.update(h=t["h"] or 7.0, w=t["w"] or 4.0)
        t["ecart"] = t["h"] - fiche if fiche > 0 else 0.0
        t["port"] = (seen or {}).get("port") or habit(t["genre"], t["essence"], t["h"])
    return T


def raster_mask(g, shape, x0, y1, res=0.25):
    return rasterize([(g, 1)], out_shape=shape, transform=from_origin(x0, y1, res, res), dtype="uint8") > 0


def trees_past(epoch, today):
    """Arbres d'une époque passée. `sans_arbre` (disques) et `arbres_retires` (débuts de note) retirent des sujets hérités ou repris
    d'aujourd'hui ; `arbres_ajoutes` : sujets relevés à l'époque même, à leur taille."""
    R = past_rules(epoch)
    k = R.get("facteur_arbres", 1.0)

    def sujets(L, k):
        out = []
        for a in L:
            if "rang" in a:
                l = LineString(a["rang"])
                n = max(round(l.length / a["pas"]), 1)
                pts = [l.interpolate(i / n, normalized=True).coords[0] for i in range(n + 1)]
            else:
                pts = a["pts"]
            out += [dict(x=float(x), y=float(y), h=a["h"] * k, w=a["w"] * k, port=a["port"]) for x, y in pts]
        return out
    out = sujets([a for a in R.get("arbres", []) if not a["note"].startswith(tuple(R.get("arbres_retires", [])))], k)
    b = R.get("arbres_actuels")
    if b:
        nom, M = nearest_street([Point(t["x"], t["y"]) for t in today]), murs(epoch)
        for t, n in zip(today, nom):
            if M.contains(Point(t["x"], t["y"])):
                continue  # planté depuis, à la place d'une maison
            if t["lidar"] or b["rues"] and n not in b["rues"] or t["d"] < b["diametre_min"] or min((np.hypot(t["x"] - o["x"], t["y"] - o["y"]) for o in out), default=9) < 3.5:
                continue
            e = b.get("echelle", 1.0)
            out.append(dict(x=t["x"], y=t["y"], h=b["h"] * k if "h" in b else t["h"] * e, w=b["w"] * k if "w" in b else t["w"] * e, port=b.get("port") or t["port"]))
    out = [t for t in out if all(np.hypot(t["x"] - o["pt"][0], t["y"] - o["pt"][1]) > o["rayon"] for o in R.get("sans_arbre", []))]
    return out + sujets(R.get("arbres_ajoutes", []), 1.0)


def arbres():
    """data/work/ground/arbres.npz : arbres et haies de chaque époque."""
    T = trees_today()
    dom, d = site()["D"], {}
    e = np.array([t["ecart"] for t in T if t["ecart"] and not t["absent"]])
    print("retirés de 2026 :", sum(t["absent"] for t in T), "; écart de hauteur à la fiche de la ville : médiane %.1f m, |écart| > 3 m : %d sur %d" % (np.median(e), (np.abs(e) > 3).sum(), len(e)), flush=True)
    for e in EPOCHS:
        L = [t for t in T if not t["absent"]] if e == "2026" else trees_past(e, T if e == "1978" else [t for t in T if not t["absent"]])
        d.update({f"x_{e}": np.array([t["x"] for t in L]), f"y_{e}": np.array([t["y"] for t in L]), f"h_{e}": np.array([t["h"] for t in L]), f"w_{e}": np.array([t["w"] for t in L]),
                  f"port_{e}": np.array([t["port"] for t in L], str)})
        H = []
        if e == "2026":
            for t, g in osm():
                if t.get("barrier") == "hedge" and g.intersects(dom):
                    l = g if g.geom_type == "LineString" else g.exterior if g.geom_type == "Polygon" else None
                    if l is not None:
                        H.append((np.array(l.coords)[:, :2], (0.7, float(str(t.get("height", "1.2")).split(" ")[0]))))
            f = OUT / "poteaux.npz"
            if f.exists():
                notees = [LineString(h["ligne"]).buffer(h["largeur"] / 2 + 0.4) for h in rules(e).get("haies", [])]  # une haie notée remplace ses morceaux détectés
                notees += [shape_of(o) for o in rules(e).get("sans_haie", [])]  # bacs, tables ou parasols pris pour des haies
                H += [(np.array([[a, b], [c, g]], float), (min(w, 3.0), h)) for a, b, c, g, w, h in np.load(f)["haies"] if not any(q.contains(Point((a + c) / 2, (b + g) / 2)) for q in notees)]
        H += [(np.array(h["ligne"], float), (h["largeur"], h["hauteur"])) for h in (rules(e) if e == "2026" else past_rules(e)).get("haies", [])]
        d[f"haie_{e}"] = np.vstack([c for c, _ in H]) if H else np.zeros((0, 2))
        d[f"haie_off_{e}"] = np.r_[0, np.cumsum([len(c) for c, _ in H])].astype(int)
        d[f"haie_dim_{e}"] = np.array([v for _, v in H]).reshape(-1, 2)
        print(e, len(L), "arbres,", len(H), "haies", {p: int((d[f"port_{e}"] == p).sum()) for p in np.unique(d[f"port_{e}"])}, flush=True)
    enregistrer("arbres.npz", d)


# ---------------------------------------------------------------- mobilier

CODES = ("", "chaussee", "caniveau", "ruelle", "trottoir", "bordure", "ilot", "pieton", "quai", "cour", "eau", "marquage", "rail", "ponton")


@lru_cache(maxsize=2)
def class_map(epoch):
    """Classe de sol par case de 25 cm (indice dans CODES), d'après le plan enregistré."""
    x0, y0, x1, y1 = extent()
    with np.load(OUT / f"{epoch}.npz") as d:
        p = shapely.from_ragged_array(shapely.GeometryType.POLYGON, d["coords2"], (d["rings2"], d["polys2"]))
        c = d["cls2"]
    return rasterize([(q, CODES.index(str(k))) for q, k in zip(p, c)], out_shape=(round((y1 - y0) * 4), round((x1 - x0) * 4)), transform=from_origin(x0, y1, 0.25, 0.25), dtype="uint8")


def class_at(epoch, xy):
    x0, _, _, y1 = extent()
    M = class_map(epoch)
    xy = np.asarray(xy, float).reshape(-1, 2)
    return M[((y1 - xy[:, 1]) * 4).astype(int).clip(0, M.shape[0] - 1), ((xy[:, 0] - x0) * 4).astype(int).clip(0, M.shape[1] - 1)]


def heading(v):
    """Azimut d'un vecteur : 0 au nord, sens horaire."""
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360)


def low_hedges(X, Y, S, G, x0, y1, bat):
    """Haies et massifs bas d'un carreau (végétation basse du LiDAR) : [(xa, ya, xb, yb, largeur, hauteur)]."""
    from lidar import read_window

    q = read_window(X, Y, X + S, Y + S, classes=(3, 4))
    x, y = q["x"], q["y"]
    if not len(x):
        return []
    h = q["z"] - G[((y1 - y) * 4).astype(int).clip(0, G.shape[0] - 1), ((x - x0) * 4).astype(int).clip(0, G.shape[1] - 1)]
    k = (h > 0.35) & (h < 2.2)
    x, y, h, n = x[k], y[k], h[k], int(S * 4)
    u, v = ((x - X) * 4).astype(int).clip(0, n - 1), ((y - Y) * 4).astype(int).clip(0, n - 1)
    I = (np.bincount(v * n + u, minlength=n * n).reshape(n, n) >= 6).astype("u1")
    T = np.zeros((n, n), "f4")
    np.maximum.at(T, (v, u), h)
    I = cv2.morphologyEx(I, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(I, connectivity=4)
    out = []

    def fit(p):
        """Rectangle orienté ; recoupé en deux tant qu'il remplit mal son cadre."""
        (cx, cy), (w, l), ang = cv2.minAreaRect(p.astype("f4"))
        w, l = w + 1, l + 1
        if w > l:
            w, l, ang = l, w, ang + 90
        e = np.array([-np.sin(np.radians(ang)), np.cos(np.radians(ang))])
        if len(p) < 0.62 * w * l and l > 6:
            t = (p - (cx, cy)) @ e
            for side in (t < 0, t >= 0):
                if side.sum() >= 8:
                    fit(p[side])
            return
        if w * l < 12:
            return
        c = np.array([X + (cx + 0.5) / 4, Y + (cy + 0.5) / 4])
        if shapely.contains_xy(bat, *c):
            return
        a, b = c - e * l / 8, c + e * l / 8
        out.append((*a, *b, w / 4, float(np.percentile(T[p[:, 1], p[:, 0]], 60))))
    for r in range(1, cnt):
        if st[r][4] >= 14:
            fit(np.argwhere(lab == r)[:, ::-1])
    return out


def poteaux():
    """Poteaux et véhicules visibles dans le LiDAR 2025 -> poteaux.npz (x, y, hauteur) et voitures (x, y, cap, L, l, h, couleur)."""
    from lidar import read_window

    dom, T = site()["D"], np.array([(t["x"], t["y"]) for t in trees_today()])
    bat = site()["B"].buffer(0.5)
    shapely.prepare(bat)
    with np.load(OUT / "sol.npz") as d:
        x0, _, _, y1 = d["extent"]
        z = d["z"]
    m = np.isfinite(z).astype("f4")
    G = cv2.blur(np.nan_to_num(z).astype("f4"), (41, 41)) / np.maximum(cv2.blur(m, (41, 41)), 1e-3)
    del z, m
    P, V, K = [], [], []
    a, b, c, d_ = dom.bounds
    S = 100
    for X in np.arange(np.floor(a / S) * S, c, S):
        for Y in np.arange(np.floor(b / S) * S, d_, S):
            if not dom.intersects(shapely.box(X, Y, X + S, Y + S)):
                continue
            q = read_window(X - 4, Y - 4, X + S + 4, Y + S + 4, classes=(1,))
            x, y = q["x"], q["y"]
            i, j = ((y1 - y) * 4).astype(int).clip(0, G.shape[0] - 1), ((x - x0) * 4).astype(int).clip(0, G.shape[1] - 1)
            h = q["z"] - G[i, j]
            n = int((S + 8) * 4)
            u, v = ((x - X + 4) * 4).astype(int).clip(0, n - 1), ((y - Y + 4) * 4).astype(int).clip(0, n - 1)
            pub = np.isin(class_at("2026", np.stack([x, y], 1)), [1, 2, 4, 5, 6, 7, 8, 11, 12])
            K += low_hedges(X, Y, S, G, x0, y1, bat)
            B = np.zeros((14, n, n), "u1")
            k = (h > 0.5) & (h < 14)
            B[h[k].astype(int), v[k], u[k]] = 1
            near = np.stack([cv2.dilate(B[t], np.ones((3, 3), "u1")) for t in (1, 2, 3)]).sum(0)
            wide = cv2.boxFilter(B[1:4].max(0).astype("f4"), -1, (9, 9), normalize=False)
            cnt, lab, st, cen = cv2.connectedComponentsWithStats(((near >= 2) & (wide <= 9) & (wide > 0)).astype("u1"), connectivity=8)
            for r in range(1, cnt):
                px, py = X - 4 + (cen[r][0] + 0.5) / 4, Y - 4 + (cen[r][1] + 0.5) / 4
                if st[r][4] > 36 or not (X <= px < X + S and Y <= py < Y + S) or class_at("2026", (px, py))[0] not in (1, 2, 4, 5, 6, 7, 8):
                    continue
                t = (np.abs(x - px) < 0.5) & (np.abs(y - py) < 0.5) & (h > 0.8)
                if t.sum() < 5 or np.hypot(*(T - (px, py)).T).min() < 1.3 or shapely.contains_xy(bat, px, py):
                    continue
                P.append((np.median(x[t]), np.median(y[t]), h[t].max(), t.sum()))
            k = pub & (h > 0.35) & (h < 2.3)
            I = np.zeros((n, n), "u1")
            I[v[k], u[k]] = 1
            up = np.zeros((n, n), "u1")
            t = (h > 2.6) & (h < 9)
            up[v[t], u[t]] = 1
            I = cv2.morphologyEx(cv2.morphologyEx(I, cv2.MORPH_CLOSE, np.ones((3, 3), "u1")), cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
            cnt, lab, st, cen = cv2.connectedComponentsWithStats(I, connectivity=4)
            for r in range(1, cnt):
                if not 70 < st[r][4] < 260:
                    continue
                (cx, cy), (w, l), ang = cv2.minAreaRect(np.argwhere(lab == r)[:, ::-1].astype("f4"))
                w, l = w / 4 + 0.25, l / 4 + 0.25
                if w > l:
                    w, l, ang = l, w, ang + 90
                px, py = X - 4 + (cx + 0.5) / 4, Y - 4 + (cy + 0.5) / 4
                if not (3.3 < l < 5.9 and 1.45 < w < 2.45) or st[r][4] / 16 < 0.7 * w * l or not (X <= px < X + S and Y <= py < Y + S):
                    continue
                t = k & (np.hypot(x - px, y - py) < 1.6)
                e = np.radians(ang)
                V.append((px, py, heading((-np.sin(e), np.cos(e))), l, w, np.percentile(h[t], 97), *np.median(q["rgb"][t], 0)))
            print(int(X), int(Y), len(P), "poteaux", len(V), "voitures", len(K), "haies", flush=True)
    np.savez_compressed(OUT / "poteaux.npz", poteaux=np.array(P, "f4"), voitures=np.array(V, "f4"), haies=np.array(K, "f4").reshape(-1, 6))


def on_street(epoch, step, out, start=0.5, side0=0, etroit=0.0):
    """Points réguliers le long des rues, un côté après l'autre : (x, y, cap vers la rue, au mur ?).

    Sur le trottoir à 45 cm de la bordure, ou contre le mur quand il n'y a pas de trottoir ou qu'il est plus étroit que `etroit`."""
    dom = detail_polygon().buffer(12)
    walk = [CODES.index(c) for c in ("trottoir", "bordure", "ilot", "quai")]
    seen = []
    for name, ls in sorted(streets(epoch).items()):
        for l in ls:
            for g in parts(l.intersection(dom), "LineString"):
                for k, s in enumerate(np.arange(start * step, g.length, step)):
                    c = np.array(g.interpolate(s).coords[0])
                    e = np.array(g.interpolate(min(s + 0.5, g.length)).coords[0]) - np.array(g.interpolate(max(s - 0.5, 0)).coords[0])
                    e = e / max(np.hypot(*e), 1e-9)
                    v = np.array([e[1], -e[0]]) * (1 if (k + side0) % 2 else -1)
                    for v in (v, -v):
                        t = np.arange(0, 16, 0.2)
                        cl = class_at(epoch, c + v * t[:, None])
                        road = np.isin(cl, [1, 2, 3, 11, 12, 7])
                        if not road[:4].any():
                            continue
                        i = int(np.argmax(~road & (np.arange(len(t)) > int(np.argmax(road)))))
                        if i == 0:
                            continue
                        wall = CODES[cl[i]] in ("cour", "")
                        if not wall and cl[i] not in walk:
                            continue
                        mur = np.nonzero(np.isin(cl[i:], [CODES.index("cour"), 0]))[0]
                        if not wall and len(mur) and mur[0] * 0.2 < etroit:
                            wall, i = True, i + int(mur[0])
                        q = c + v * (t[i] + (-0.05 if wall else 0.45))
                        if min((np.hypot(*(q - o)) for o in seen), default=99) < 0.6 * step:
                            break
                        seen.append(q)
                        out.append((float(q[0]), float(q[1]), heading(-v), wall))
                        break
    return out


def facade_point(p, epoch, reach=18.0):
    """Point de façade sur rue le plus proche de p : (point à 5 cm du mur, normale vers la rue)."""
    best = None
    B = site()["B"]
    zone = Point(p).buffer(reach)
    for g in parts(B.boundary.intersection(zone), "LineString"):
        c = np.asarray(g.coords)[:, :2]
        for a, b in zip(c[:-1], c[1:]):
            L = np.hypot(*(b - a))
            if L < 1.2:
                continue
            e = (b - a) / L
            t = float(np.clip((np.asarray(p) - a) @ e, 0.6, L - 0.6))
            q = a + e * t
            for n in (np.array([e[1], -e[0]]), np.array([-e[1], e[0]])):
                if class_at(epoch, q + n * 1.0)[0] in (4, 5, 6, 7) and not B.contains(Point(q + n * 0.3)):
                    d = np.hypot(*(q - p))
                    if best is None or d < best[0]:
                        best = (d, q + n * 0.05, n, e, a, b)
    return best


def furniture_today():
    """Mobilier d'aujourd'hui : OpenStreetMap, poteaux du LiDAR, compléments probables."""
    dom = detail_polygon().buffer(12)
    shapely.prepare(dom)
    ax = [(np.asarray(l.coords), l) for ls in streets().values() for l in ls]
    tree = STRtree([l for _, l in ax])
    rng = np.random.default_rng(2026)
    out, lines = [], []

    def axis(p):
        """Direction de la rue et vecteur vers son axe."""
        l = ax[int(tree.nearest(Point(p)))][1]
        s = l.project(Point(p))
        c, a, b = (np.array(l.interpolate(np.clip(s + d, 0, l.length)).coords[0]) for d in (0, -0.5, 0.5))
        e = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        v = c - p
        return e, v / max(np.hypot(*v), 1e-9)

    def put(kind, p, cap):
        out.append((kind, float(p[0]), float(p[1]), float(cap) % 360, np.nan))
    single = {"waste_basket": "corbeille", "post_box": "boite_lettres", "toilets": "sanisette", "charging_station": "recharge", "drinking_water": "borne_fontaine", "recycling": "borne_verre", "fire_hydrant": "hydrant",
              "life_ring": "bouee", "street_cabinet": "armoire", "column": "colonne", "poster_box": "sucette", "stop": "stop", "give_way": "cedez", "traffic_signals": "feu", "slide": "toboggan", "springy": "ressort"}
    for t, g in osm():
        if not dom.intersects(g):
            continue
        c = g if g.geom_type == "Point" else g.representative_point()
        p = np.array([c.x, c.y])
        k = next((single[t[q]] for q in ("amenity", "emergency", "man_made", "advertising", "highway", "playground") if t.get(q) in single), None)
        cl = CODES[class_at("2026", p)[0]]
        if k and t.get("indoor") != "yes" and t.get("location") != "indoor":
            e, v = axis(p)
            if k in ("stop", "cedez", "feu") or cl in ("chaussee", "caniveau", "marquage"):
                # Noté sur l'axe de la chaussée : reporté sur le trottoir de droite.
                w = np.array([e[1], -e[0]])
                for d in np.arange(0.5, 12, 0.25):
                    if CODES[class_at("2026", p + w * d)[0]] in ("trottoir", "bordure", "ilot", "pieton"):
                        p = p + w * (d + 0.4)
                        break
                else:
                    continue
                v = -w
                if k in ("stop", "cedez", "feu"):
                    put(k, p, heading(-e if t.get("direction", t.get("traffic_signals:direction")) != "backward" else e))
                    continue
            if cl in ("cour", "", "eau"):
                continue
            put(k, p, t["direction"] if t.get("direction", "x").replace(".", "").isdigit() else heading(v))
        elif t.get("amenity") == "bench":
            if g.geom_type == "Point":
                e, v = axis(p)
                if cl not in ("", "eau", "chaussee"):
                    put("banc", p, heading(v))
            else:
                q = np.asarray((g.exterior if g.geom_type == "Polygon" else g).coords)[:, :2]
                for a, b in zip(q[:-1], q[1:]):
                    L = np.hypot(*(b - a))
                    for s in np.arange(1.0, L - 0.5, 2.1) if L > 2 else []:
                        w = (b - a) / L
                        put("banc", a + w * s, heading((w[1], -w[0])))
        elif t.get("amenity") == "bicycle_parking" and cl not in ("", "cour", "eau"):
            e, v = axis(p)
            n = int(np.clip(int(t.get("capacity") or 8) / 2, 2, 22))
            for i in range(n):
                q = p + e * (i - (n - 1) / 2) * 0.95
                if CODES[class_at("2026", q)[0]] in ("", "cour", "eau"):
                    continue
                put("arceau", q, heading(v))
                for sd in (-1, 1):
                    if rng.random() < 0.42:
                        put(f"velo{int(rng.integers(6))}", q + e * sd * 0.22 + v * rng.normal(0, 0.12), heading(v) + (180 if rng.random() < 0.5 else 0) + rng.normal(0, 5))
        elif t.get("barrier") in ("bollard", "block") and g.geom_type == "Point":
            put("potelet" if t["barrier"] == "bollard" else "borne_beton", p, 0)
        elif t.get("leisure") == "pitch" and t.get("sport") == "table_tennis":
            put("pingpong", p, heading(axis(p)[0]))
        elif t.get("amenity") == "fountain" and t.get("name"):
            put("fischart", p, heading(axis(p)[1]))
        elif t.get("amenity") == "shelter" and g.area < 12:
            r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
            e = max((r[1] - r[0], r[2] - r[1]), key=lambda q: np.hypot(*q))
            n = np.array([e[1], -e[0]]) / np.hypot(*e)
            put("abribus", p, heading(n if n @ axis(p)[1] > 0 else -n))
        elif t.get("leisure") == "outdoor_seating" and g.geom_type == "Polygon":
            r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
            u, w = r[1] - r[0], r[2] - r[1]
            kind, sun = int(rng.integers(5)), int(rng.integers(4))
            for i in range(int(np.hypot(*u) // 2.1)):
                for j in range(int(np.hypot(*w) // 2.1)):
                    q = r[0] + u / np.hypot(*u) * (1.05 + 2.1 * i) + w / np.hypot(*w) * (1.05 + 2.1 * j)
                    if g.contains(Point(q)):
                        put(f"tablee{kind}", q, rng.uniform(0, 360))
                        if i % 2 == 0 and j % 2 == 0:
                            put(f"parasol{sun}", q + u / np.hypot(*u) * 1.0, heading(w))
        if t.get("outdoor_seating") == "yes" and t.get("amenity") in ("restaurant", "bar", "cafe", "pub", "fast_food", "ice_cream"):
            f = facade_point(p, "2026")
            if f is None:
                continue
            _, q, n, e, a, b = f
            free = 0.0
            for d in np.arange(0.5, 9, 0.25):
                if CODES[class_at("2026", q + n * d)[0]] not in ("trottoir", "pieton", "ilot"):
                    break
                free = d
            if free < 1.7:
                continue
            kind, sun = int(rng.integers(5)), int(rng.integers(4))
            rows = 1 if free < 3.6 else 2
            for j in range(rows):
                for i in range(-2, 3):
                    r = q + e * i * 1.95 + n * (0.95 + 1.95 * j)
                    if CODES[class_at("2026", r + n * 0.9)[0]] in ("trottoir", "pieton", "ilot"):
                        put(f"tablee{kind}" if free > 2.4 else "tablee1", r, rng.uniform(-20, 20) + heading(n))
                        if j == 1 and i % 2 == 0:
                            put(f"parasol{sun}", r + e * 0.95 - n * 0.9, heading(n))
            for i in (-1, 1):
                put("jardiniere", q + e * i * 5.2 + n * 0.8, heading(e))
    # Poteaux du LiDAR : mâts d'éclairage et panneaux.
    f = OUT / "poteaux.npz"
    masts = []
    if f.exists():
        for x, y, h, _ in np.load(f)["poteaux"]:
            p = np.array([x, y], float)
            if not dom.contains(Point(p)) or min((np.hypot(p[0] - o[1], p[1] - o[2]) for o in out if not o[0].startswith(("velo", "arceau", "tablee"))), default=9) < 1.0:
                continue
            v = axis(p)[1]
            if 5.6 < h < 13:
                put("mat", p, heading(v))
                masts.append(p)
            elif 2.0 < h < 4.4:
                put(("stationnement", "passage", "interdit")[int(rng.integers(3))], p, heading(axis(p)[0]) + (180 if rng.random() < 0.5 else 0))
    # Rues sans mât : appliques de façade, un côté après l'autre.
    M = np.array(masts) if masts else np.zeros((0, 2))
    for x, y, cap, wall in on_street("2026", 26.0, []):
        if len(M) and np.hypot(*(M - (x, y)).T).min() < 24:
            continue
        v = np.array([np.sin(np.radians(cap)), np.cos(np.radians(cap))])
        f = facade_point((x - v[0] * 1.0, y - v[1] * 1.0), "2026", reach=9.0)
        if f is not None:
            put("applique", f[1], heading(f[2]))
    R = rules("2026")
    # Objets d'OpenStreetMap ou du LiDAR que les photos démentent : retirés à la fin, les autres tirages au hasard ne bougent pas.
    faux = [(tuple(o["types"]), *o["pt"], o["rayon"]) for o in R.get("sans_mobilier", [])]
    out = [o for o in out if not any(o[0].startswith(t) and np.hypot(o[1] - x, o[2] - y) < r for t, x, y, r in faux)]
    for o in R.get("mobilier", []):
        for q in o["pts"]:
            put(o["type"], q, q[2] if len(q) > 2 else 0.0)
    lines += [(o["type"], np.array(o["pts"], float)) for o in R.get("garde_corps", [])]
    fixed = unary_union([LineString(o["pts"]) for o in R.get("garde_corps", [])])
    out += [("potelet", x, y, 0.0, np.nan) for x, y in kerb_posts(2.3) if fixed.is_empty or fixed.distance(Point(x, y)) > 1.6]
    # Garde-corps des quais et des ponts.
    lines += rail_lines("2026")
    return out, lines


def kerb_posts(step):
    """Potelets le long des zones piétonnes, à 45 cm de la chaussée, sauf devant les passages et les entrées."""
    with np.load(OUT / "2026.npz") as d:
        p = shapely.from_ragged_array(shapely.GeometryType.POLYGON, d["coords2"], (d["rings2"], d["polys2"]))
        c, area = d["cls2"], shapely.area(p)
    road = unary_union([q.buffer(0.01) for q, k in zip(p, c) if k in ("chaussee", "marquage")])
    walk = unary_union([q.buffer(0.01) for q, k in zip(p, c) if k == "pieton"])
    zebra = unary_union([q.buffer(1.2) for q, k, a in zip(p, c, area) if k == "marquage" and a > 0.9])
    edge = road.buffer(0.45).boundary.intersection(walk.buffer(-0.05)).difference(zebra).intersection(detail_polygon())
    out = []
    for l in parts(linemerge(edge) if edge.geom_type == "MultiLineString" else edge, "LineString"):
        if l.length > 5:
            n = int((l.length - 1.0) // step)
            out += [l.interpolate(0.5 + (l.length - 1.0) * k / n).coords[0][:2] for k in range(n + 1)] if n else []
    keep = []
    for q in out:
        if all(np.hypot(q[0] - a, q[1] - b) > 1.2 for a, b in keep[-400:]):
            keep.append(q)
    return keep


def rail_lines(epoch, ponts=None):
    """Garde-corps : bord supérieur des quais et rives des ponts."""
    s = site()
    out = []
    ponts = bridges() if ponts is None else ponts
    paliers = [e["palier"] for o in (past_rules(epoch).get("encorbellements", []) if epoch != "2026" else []) for e in o.get("escaliers", [])]
    anciens = {k: o["garde_corps"] for k, o in ponts_anciens(epoch, ponts)}
    fer = len(bridges(past_rules(epoch).get("ponts_absents", []))) if epoch != "2026" else len(ponts)
    for k, (q, banks) in enumerate(ponts):
        side = q.boundary.difference(unary_union(banks).buffer(0.1)).intersection(detail_polygon().buffer(18))
        side = side.simplify(0.2).difference(unary_union([LineString(p).buffer(0.3, cap_style="flat") for p in paliers]))  # ouverture au haut d'un escalier
        for l in parts(linemerge(side) if side.geom_type == "MultiLineString" else side, "LineString"):
            if l.length > 3:
                i = max((l.parallel_offset(0.18, d) for d in ("left", "right")), key=lambda g: g.intersection(q).length)
                out += [(anciens.get(k + 1, "pont" if k < fer else "trois_lisses"), np.asarray(g.coords)[:, :2]) for g in parts(i, "LineString") if g.length > 2]
    from krut import ground as KG

    vus = past_rules(epoch).get("garde_corps", []) if epoch != "2026" else []
    modele = vus[-1]["modele"] if vus else "quai"  # garde-corps des quais, relevé sur photo
    H = unary_union([s["H"], pontoon()])
    edge = H.buffer(0.45).boundary.intersection(detail_polygon().buffer(10)).difference(unary_union([q.buffer(1.5) for q, _ in ponts] or [Polygon()]))
    for l in parts(linemerge(edge) if edge.geom_type == "MultiLineString" else edge, "LineString"):
        c = np.asarray(l.simplify(0.15).segmentize(1.5).coords)[:, :2]
        z = KG.ground_z(c[:, 0], c[:, 1], epoch)
        ok = (z > 2.0) & (z < 5) & ~np.isin(class_at(epoch, c), [CODES.index("cour"), CODES.index("eau"), CODES.index("ponton"), 0])
        if epoch == "2026":
            ok &= class_at(epoch, c) != CODES.index("quai")  # talus planté : le garde-corps est sur sa crête (règle `garde_corps`)
        run = []
        for k in range(len(c) + 1):
            if k < len(c) and ok[k] and (not run or abs(z[k] - z[run[-1]]) < 0.4):
                run.append(k)
                continue
            if len(run) > 2:
                out.append((modele, c[run]))
            run = [k] if k < len(c) and ok[k] else []
    return out


def decor(epoch):
    """Objets de vie posés d'après les photos (véhicules, étals, chaises...) : data/decor/<époque>.json, même forme que `mobilier`.

    Une barque est à la hauteur de l'eau, même sous un quai en encorbellement."""
    p = ROOT / "data" / "decor" / f"{epoch}.json"
    return [(o["type"], float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 0.0, 0.03 if o["type"].startswith("barque") else np.nan) for o in json.loads(p.read_text())["objets"] for q in o["pts"]] if p.exists() else []


def furniture_past(epoch):
    """Mobilier d'une époque passée : éclairage régulier le long des rues, objets notés dans data/ground/<époque>.json."""
    R = past_rules(epoch)
    out = []
    e = R.get("eclairage")
    if e:
        # Dans les rues étroites, lanternes sur console contre les façades (photos de 1930 et 1937) ; candélabres ailleurs.
        # Rien d'inventé dans le champ d'une photo qui ne montre pas d'éclairage (`sans_eclairage`), ni à côté d'une lanterne attestée.
        vues = [(*o["pt"], o["rayon"]) for o in R.get("sans_eclairage", [])] + [(*q[:2], 12) for o in R.get("mobilier", []) if o["type"] in (e["mur"], e["mat"], "anneau") for q in o["pts"]]
        M = murs(epoch)
        for x, y, cap, wall in on_street(epoch, e["pas"], [], etroit=2.4):
            if wall and M.distance(Point(x, y)) > 0.6:
                continue  # une console sans façade derrière elle flotterait
            if all(np.hypot(x - a, y - b) > r for a, b, r in vues):
                out.append((e["mur"] if wall else e["mat"], x, y, cap, np.nan))
    for o in R.get("mobilier", []) + R.get("mobilier_ajoute", []):
        for q in o["pts"]:
            out.append((o["type"], float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 0.0, np.nan))
    out += [("candelabre_pont", float(x), float(y), 0.0, np.nan) for _, o in ponts_anciens(epoch, ouvrages(epoch)) for x, y in o.get("candelabres", [])]
    murets = [(f"{o['type']}_{o['hauteur']:.1f}", np.array(o["ligne"], float)) for o in R.get("clotures", [])]  # palissades et murs relevés sur photo
    return out, rail_lines(epoch, ouvrages(epoch)) + murets


def mobilier():
    """data/work/ground/mobilier.npz : objets et garde-corps de chaque époque dont le plan existe."""
    d = {}
    for e in EPOCHS:
        O, L = ([], [])
        if (OUT / f"{e}.npz").exists():
            O, L = furniture_today() if e == "2026" else furniture_past(e)
        O = [o for o in O if CODES[class_at(e, o[1:3])[0]] not in ("eau", "")] if O else O
        O = O + (decor(e) if (OUT / f"{e}.npz").exists() else [])  # après le tri : les bateaux sont sur l'eau
        d.update({f"type_{e}": np.array([o[0] for o in O], str), **{f"{k}_{e}": np.array([o[i] for o in O], float) for i, k in ((1, "x"), (2, "y"), (3, "cap"), (4, "z"))}})
        d.update({f"ligne_{e}": np.vstack([c for _, c in L]) if L else np.zeros((0, 2)), f"ligne_off_{e}": np.r_[0, np.cumsum([len(c) for _, c in L])].astype(int), f"ligne_type_{e}": np.array([k for k, _ in L], "U12")})
        n = {}
        for o in O:
            k = o[0].rstrip("0123456789")
            n[k] = n.get(k, 0) + 1
        print(e, len(O), "objets", n, "garde-corps", len(L), flush=True)
    enregistrer("mobilier.npz", d)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["lidar", *(f"e{e}" for e in EPOCHS), "arbres", "poteaux", "mobilier"]:
        globals()[step]()
