"""Sols, arbres et mobilier : raccords, altitudes, budgets de triangles, résultat reproductible."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "blender")]

import ground_data  # noqa: E402
from krut import furniture, ground, trees  # noqa: E402
from krut.mesh import Mesh  # noqa: E402

DATA = ROOT / "data" / "work" / "ground"
EPOCHS = ("1895", "1913", "1932", "1945", "1978", "2026")
PILOTE = box(20, 120, 80, 180)


def need(name):
    if not (DATA / name).exists():
        pytest.skip(f"{name} absent : lancer pipeline/ground_data.py")


def built(module, zone, epoch, lod=0):
    m = Mesh()
    module.build(m, zone, epoch, lod)
    return m


def areas(p):
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) / 2


def test_triangulation_exacte():
    q = box(0, 0, 10, 8).difference(box(3, 3, 5, 5))
    v, t = ground.triangulate(q, np.array([[1.0, 1], [7, 6], [8, 2]]))
    a = areas(np.c_[v, np.zeros(len(v))][t])[:, 2]
    assert (a > 0).all() and abs(a.sum() - q.area) < 1e-6


@lru_cache
def bati():
    """Emprise des bâtiments d'aujourd'hui : le plan de 2026 s'arrête 40 cm sous les murs, il n'y a pas de sol dans les maisons."""
    import ground_data

    if not (DATA.parent / "buildings.gpkg").exists():
        pytest.skip("buildings.gpkg absent : lancer pipeline/buildings.py")
    return ground_data.site()["B"]


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("lod", (0, 1, 2))
def test_sol_couvre_le_polygone(epoch, lod):
    """Les surfaces tournées vers le haut couvrent, une seule fois, tout le polygone moins les bâtiments."""
    need(f"{epoch}.npz")
    p = np.asarray(built(ground, PILOTE, epoch, lod).arrays()["P"], "f8").reshape(-1, 3, 3)
    assert np.isfinite(p).all()
    a = areas(p)
    up = a[:, 2] > 0.2 * np.linalg.norm(a, axis=1)
    dehors = PILOTE.difference(bati())
    shapely.prepare(dehors)
    # Somme des triangles un à un, et non de leur union : un recouvrement se verrait aussi.
    assert shapely.area(shapely.intersection(shapely.polygons(p[up][:, :, :2]), dehors)).sum() == pytest.approx(dehors.area, rel=0.004)
    if epoch != "2026":  # avant, le bâti différait : le sol existe aussi sous les maisons d'aujourd'hui
        assert a[up, 2].sum() == pytest.approx(PILOTE.area, rel=0.004)


@pytest.mark.parametrize("epoch", ("1895", "2026"))
def test_voisins_sans_jour(epoch):
    """Deux polygones voisins, construits à part, ont les mêmes sommets sur leur bord commun."""
    need(f"{epoch}.npz")
    rows = []
    for zone in (box(20, 120, 50, 180), box(50, 120, 80, 180)):
        p = np.asarray(built(ground, zone, epoch).arrays()["P"], "f8").reshape(-1, 3, 3)
        up = areas(p)[:, 2] > 1e-6
        q = p[up].reshape(-1, 3)
        q = q[np.abs(q[:, 0] - 50) < 1e-3]
        rows.append(set(map(tuple, np.round(q[:, 1:], 3))))
    assert len(rows[0]) > 10
    a, b = (np.array(sorted(r)) for r in rows)
    gap = max(np.abs(x[:, None] - y[None]).max(2).min(1).max() for x, y in ((a, b), (b, a)))
    assert gap < 0.03


def test_altitude_proche_du_lidar():
    need("2026.npz")
    need("sol.npz")
    with np.load(DATA / "sol.npz") as d:
        x0, _, _, y1 = d["extent"]
        z = d["z"][round((y1 - 180) * 4):round((y1 - 120) * 4), round((20 - x0) * 4):round((80 - x0) * 4)]
    i, j = np.nonzero(np.isfinite(z))
    k = np.random.default_rng(0).choice(len(i), 3000, replace=False)
    r = ground.ground_z(20 + (j[k] + 0.5) / 4, 180 - (i[k] + 0.5) / 4, "2026") - z[i[k], j[k]]
    assert abs(np.median(r)) < 0.01 and np.mean(np.abs(r) < 0.10) > 0.93


@pytest.mark.parametrize("name", list(trees.SPECIES))
def test_budget_des_arbres(name):
    for lod, most in enumerate((6000, 620, 64)):
        assert 0 < trees.variant(name, 0, lod).ntris <= most


@pytest.mark.parametrize("name", list(furniture.CATALOGUE))
def test_modeles_de_mobilier(name):
    n = [furniture.model(name, lod).ntris for lod in (0, 1, 2)]
    assert 0 < n[2] <= n[1] <= n[0] <= 1500
    p = np.asarray(furniture.model(name, 0).arrays()["P"], "f8").reshape(-1, 3)
    assert p[:, 2].min() > -0.05 and np.abs(p[:, :2]).max() < 3


@pytest.mark.parametrize("epoch", EPOCHS)
def test_instances(epoch):
    need("arbres.npz")
    need("mobilier.npz")
    need(f"{epoch}.npz")
    for module in (trees, furniture):
        models, places = module.instances(PILOTE, epoch)
        assert all(0 <= k < len(models) and M.shape == (4, 4) and np.isfinite(M).all() for k, M in places)


def disparues(epoch):
    """États des maisons disparues debout l'année de l'époque."""
    for f in sorted((ROOT / "data" / "buildings").glob("H*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for s in d["states"]:
            if s["mass"].get("footprint") and (s.get("from") or 0) <= int(epoch) < (s.get("to") or 9999):
                yield d["id"], s


@pytest.mark.parametrize("epoch", ("1895", "1932", "1945"))
def test_rues_degagees(epoch):
    """Aucune maison disparue ne mord de plus d'un mètre carré sur la rue de son époque."""
    need(f"{epoch}.npz")
    p, _, att = ground.plan(epoch).lod(0)
    rue = shapely.union_all(p[np.isin(att["cls"], ["chaussee", "caniveau", "bordure", "trottoir"])])
    pris = {i: round(shapely.Polygon(s["mass"]["footprint"]).buffer(0).intersection(rue).area, 1) for i, s in disparues(epoch)}
    assert not {i: a for i, a in pris.items() if a > 1}


@pytest.mark.parametrize("epoch", ("1932", "1945"))
def test_seuils_des_maisons_disparues(epoch):
    """Les portes relevées sur photo ne sont ni enterrées ni suspendues."""
    need(f"{epoch}.npz")
    faux = []
    for i, s in disparues(epoch):
        for w in s.get("facades") or []:
            if "a" not in w:
                continue
            a, b = np.array(w["a"][:2], float), np.array(w["b"][:2], float)
            t = (b - a) / max(np.hypot(*(b - a)), 1e-9)
            for o in w.get("openings", []):
                if o["t"] in ("porte", "porte_cochere"):
                    q = a + t * (o["u"] + o["w"] / 2) + np.array([t[1], -t[0]]) * 0.35
                    h = o["z"] - float(ground.ground_z(q[0], q[1], epoch)[0])
                    if not -0.3 < h < 0.6:
                        faux.append((i, round(h, 2)))
    assert not faux


def test_bordure_relevee_sur_photo():
    """Devant le 4 rue du Jeu-de-Paume : trottoir 5 à 16 cm au-dessus de la chaussée, de part et d'autre de la bordure photographiée."""
    need("1932.npz")
    q = shapely.Polygon(json.loads((ROOT / "data/ground/1932.json").read_text(encoding="utf-8"))["trottoirs"][0]["poly"])
    c = q.exterior
    d = np.array([c.project(shapely.Point(p)) for p in ((45.5, 107.5), (51, 113.6), (58, 111.5))])
    for s in d:
        p = np.array(c.interpolate(s).coords[0])
        u = p - np.array(q.centroid.coords[0])
        u /= np.hypot(*u)
        haut, bas = (float(ground.ground_z(*(p + u * k), "1932")[0]) for k in (-0.6, 0.6))
        assert 0.05 < haut - bas < 0.16


@pytest.mark.parametrize("epoch", ("1932", "1945"))
def test_petits_paves(epoch):
    """Pavés de 10 à 12 cm sur la place, mesurés sur trois photos redressées : la matière montre un rang tous les 20,5 cm à l'échelle 1."""
    need(f"{epoch}.npz")
    a = built(ground, box(45, 116, 60, 135), epoch).arrays()
    k = np.asarray(a["M"]) == "pave_gres"
    p, uv = a["P"][k], a["UV"][k]
    # UV en mètres : étirer la matière de s resserre ses rangs d'autant.
    s = np.sqrt(np.abs(areas(np.concatenate([uv, np.zeros((*uv.shape[:2], 1))], -1))[:, 2]).sum() / np.linalg.norm(areas(p), axis=1).sum())
    assert 0.10 < ground.ROW["pave_gres"] / s < 0.12


def test_reproductible():
    need("2026.npz")
    a, b = (built(ground, PILOTE, "2026").arrays() for _ in range(2))
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["UV"], b["UV"])


# Rues droites et pavées de chaque époque : dans un carré autour du point, les rangs de pavés sont en travers de l'axe.
RANGS = [("1895", (190, 132), "Rue de Zurich"), ("1895", (100, 25), "Rue du Jeu de Paume"), ("1913", (190, 132), "Rue de Zurich"), ("1932", (190, 132), "Rue de Zurich"),
         ("1932", (155, -6), "Rue des Zouaves"), ("1945", (190, 132), "Rue de Zurich"), ("1978", (-134, 127), "Rue Sainte-Madeleine")]


@pytest.mark.parametrize("c", [(-377.8, 171.1), (-226.8, 148.9), (-284.7, 82.7)])
def test_ilot_au_bord_de_l_eau(c):
    """Un sommet entouré d'eau seule n'a pas d'altitude à accorder : le sol se construit quand même."""
    need("2026.npz")
    m = Mesh()
    ground.build(m, box(c[0] - 70, c[1] - 70, c[0] + 70, c[1] + 70), "2026", 2)
    assert m.ntris and np.isfinite(m.arrays()["P"]).all()


@pytest.mark.parametrize("epoch,c,nom", RANGS)
def test_rangs_en_travers(epoch, c, nom):
    """Mesuré sur le maillage : dans la texture, un rang est une ligne où v est constant. Les caniveaux, pavés en long, sont hors mesure."""
    from shapely.geometry import Point, box
    need(f"{epoch}.npz")
    m = Mesh()
    ground.build(m, box(c[0] - 15, c[1] - 15, c[0] + 15, c[1] + 15), epoch, 0)
    a = m.arrays()
    k = a["M"] == "pave_gres"
    p, uv = a["P"][k][..., :2].astype("f8"), a["UV"][k].astype("f8")
    axes = [l for n, l in ground_data.axes(epoch) if n == nom]
    mid = shapely.points(p.mean(1))
    d = np.array([shapely.distance(l, mid) for l in axes])
    autres = np.min([shapely.distance(l, mid) for n, l in ground_data.axes(epoch) if n != nom], axis=0)
    e1, e2, f1, f2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    aire = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    polys, _, att = ground.plan(epoch).lod(0)
    caniveau = shapely.union_all(polys[(att["cls"] == "caniveau") & shapely.intersects(polys, box(c[0] - 15, c[1] - 15, c[0] + 15, c[1] + 15))])
    ok = (d.min(0) < 3) & (autres > 10) & (np.abs(aire) > 1e-3) & ~shapely.intersects(caniveau, mid)
    assert ok.sum() > 5, "pas de chaussée pavée à cet endroit"
    gv = (np.stack([e2[:, 1] * f1[:, 1] - e1[:, 1] * f2[:, 1], e1[:, 0] * f2[:, 1] - e2[:, 0] * f1[:, 1]], 1) / aire[:, None])[ok]
    s = np.array([shapely.line_locate_point(l, q) for l, q in zip(np.array(axes)[d.argmin(0)[ok]], mid[ok])])
    t = np.array([np.subtract(l.interpolate(x + 1).coords[0], l.interpolate(x - 1).coords[0]) for l, x in zip(np.array(axes)[d.argmin(0)[ok]], s)])
    ecart = np.abs((np.degrees(np.arctan2(gv[:, 1], gv[:, 0]) - np.arctan2(t[:, 1], t[:, 0])) + 90) % 180 - 90)
    assert np.average(ecart < 15, weights=np.abs(aire[ok])) > 0.95, f"écart médian {np.median(ecart):.0f}°"


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_appliques_au_mur(epoch):
    """Une lanterne murale tient à une façade debout à cette époque, sauf celles qu'une photo atteste."""
    need("mobilier.npz")
    R, M = ground_data.past_rules(epoch), ground_data.murs(epoch)
    vues = [q[:2] for o in R.get("mobilier", []) + R.get("mobilier_ajoute", []) for q in o["pts"]]
    with np.load(DATA / "mobilier.npz") as f:
        T, X = f[f"type_{epoch}"], np.stack([f[f"x_{epoch}"], f[f"y_{epoch}"]], 1)
    seules = [x.tolist() for t, x in zip(T, X) if t.startswith("applique") and M.distance(shapely.Point(x)) > 0.61 and all(np.hypot(*(x - q)) > 0.1 for q in np.array(vues))]
    assert not seules


# Ce que chaque photo calée montre vraiment ; tout autre arbre ou meuble dans son cadre serait inventé.
VUS = {"zurich-1900": ("arbre", "gaz", "applique_gaz", "banc_ancien", "colonne_ancienne"), "orphelins-1900": ("arbre", "applique_gaz"), "hopital-1946-angle": ("arbre", "electrique"),
       "rp-1950": ("charrette",), "jdp10-1937-chantier": ("applique_gaz",), "jdp10-1920-zouaves": ("charrette",), "jdp10-1920-facades": ("velo_1920", "auto_1920"),
       "jdp4-1930": ("applique_gaz",),
       # Objets mobiles attestés par une autre photo calée de la même époque (vers 1920, et entre 1930 et 1937).
       "jdp-1910-cathedrale": ("charrette",)}
VUS["jdp10-1937-chantier"] += ("velo_1920", "auto_1920")
POSES = sorted(p.stem for p in (ROOT / "data" / "poses").glob("*.json"))


@pytest.mark.parametrize("photo", POSES)
def test_champ_des_photos(photo):
    """Rien d'inventé devant une façade photographiée : ni tronc, ni feuillage, ni meuble que la photo ne montre pas."""
    import archive
    import pose
    need("arbres.npz")
    need("mobilier.npz")
    if photo not in pose.images():
        pytest.skip("photo hors du catalogue")
    c, im = pose.camera(photo), pose.load(photo)
    W, H, e = im.shape[1], im.shape[0], archive.epoch(archive.year(pose.images()[photo]["date"]))
    o, avant = np.array([c["x"], c["y"], c["z"]]), pose.axes(c)[2]
    murs = shapely.union_all([ground_data.houses(e), ground_data.site()["B"].difference(ground_data.houses(e).buffer(0.3))])
    shapely.prepare(murs)

    def cache(X):
        """Points derrière une façade : la ligne de vue traverse plus de 60 cm de bâti."""
        return np.array([shapely.LineString([o[:2], x[:2]]).intersection(murs).length > 0.6 for x in X], bool)

    def couverture(module, zone):
        p = built(module, zone, e, 1).arrays()
        if p is None:
            return 0.0
        p = np.asarray(p["P"], "f8")
        d = ((p - o) @ avant).min(1)
        q = pose.project(c, p.reshape(-1, 3), (W, H)).reshape(-1, 3, 2)
        g = q.mean(1)
        k = np.flatnonzero((d > 0.3) & (g[:, 0] > 0) & (g[:, 0] < W) & (g[:, 1] > 0) & (g[:, 1] < H))
        a, b = q[k, 1] - q[k, 0], q[k, 2] - q[k, 0]
        s = np.minimum(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2, W * H)
        gros = s > W * H * 1e-6
        return float((s[gros] * ~cache(p[k[gros]].mean(1))).sum() / (W * H)) if gros.any() else 0.0
    vus, cone = VUS.get(photo, ()), archive.cone(c, 90)
    if "arbre" not in vus:
        assert couverture(trees, cone.buffer(8)) < 0.003, "feuillage ou tronc dans le cadre"
    with np.load(DATA / "mobilier.npz") as f:
        T, X = f[f"type_{e}"], np.stack([f[f"x_{e}"], f[f"y_{e}"]], 1)
    for t, x in zip(T, X):
        if t not in vus and cone.contains(shapely.Point(x)) and np.hypot(*(x - o[:2])) < 90:
            assert couverture(furniture, shapely.Point(x).buffer(0.05)) < 0.0002, f"{t} en {np.round(x, 1)} : la photo ne le montre pas"
    # Le site montre un champ plus large que la photo : à moins de 25 m, pas de tronc ni de meuble supposé juste à côté du cadre.
    loin = np.radians(c["fov"] / 2 + 15)

    def gene(x):
        d = x - o[:2]
        return np.hypot(*d) < 25 and abs((np.arctan2(d[0], d[1]) - np.radians(c["heading"]) + np.pi) % (2 * np.pi) - np.pi) < loin and not cache(x[None])[0]
    if "arbre" not in vus:
        with np.load(DATA / "arbres.npz") as f:
            assert not [x for x in np.stack([f[f"x_{e}"], f[f"y_{e}"]], 1) if gene(x)], "tronc devant le photographe"
    R = ground_data.past_rules(e)
    assert not [(r["type"], q) for r in R.get("mobilier", []) + R.get("mobilier_ajoute", []) if r.get("certainty", 1) <= 2 and r["type"] not in vus for q in r["pts"] if gene(np.array(q[:2], float))]
