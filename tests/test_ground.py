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
from krut import furniture, ground, transports, trees  # noqa: E402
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


@pytest.mark.parametrize("name", [n for n in furniture.CATALOGUE if n not in transports.CATALOGUE])  # véhicules et étals : tests/test_decor.py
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
    for d in ground_data.fiches():
        for s in d["states"] if d["id"][0] == "H" else []:
            if s["mass"].get("footprint") and (s.get("from") or 0) <= int(epoch) < (s.get("to") or 9999):
                yield d["id"], s


@pytest.mark.parametrize("epoch", ("1895", "1932", "1945"))
def test_rues_degagees(epoch):
    """Aucune maison disparue ne mord sur la rue de son époque, hors les 5 cm de trottoir qui passent exprès sous chaque mur.

    Ces 5 cm évitent tout jour au pied des façades. Ils font à eux seuls 1 à 2 m² par maison : ils ne comptent pas,
    et le seuil descend de 1 m² à 0,2 m²."""
    need(f"{epoch}.npz")
    p, _, att = ground.plan(epoch).lod(0)
    rue = shapely.union_all(p[np.isin(att["cls"], ["chaussee", "caniveau", "bordure", "trottoir"])])
    pris = {}
    for i, s in disparues(epoch):
        q = shapely.Polygon(s["mass"]["footprint"]).buffer(0).intersection(rue)
        lisiere = q.difference(shapely.Polygon(s["mass"]["footprint"]).buffer(-0.055, join_style="mitre")).area
        pris[i] = round(q.area - lisiere, 2)
    assert not {i: a for i, a in pris.items() if a > 0.2}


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
                if o["t"] in ("porte", "porte_cochere") and o["z"] < 6:  # plus haut, une porte de lucarne ou de grenier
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
    k = np.isin(a["M"], ground_data.PAVES)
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


@pytest.mark.parametrize("epoch,c", [("1945", (164.6, 104.4)), ("1945", (150.2, 94.0)), ("1932", (21.2, 53.0)), ("1932", (150.3, 181.5)), ("1895", (150.3, 181.5)), ("1978", (149.9, 181.3))])
def test_bordures_sans_trou(epoch, c):
    """Vue de la rue au ras du sol, aucune bordure ne laisse voir le ciel : du haut de la bordure au caniveau, la face existe."""
    need(f"{epoch}.npz")
    m = Mesh()
    ground.build(m, box(c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6), epoch, 0)
    p = np.asarray(m.arrays()["P"], "f8")
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    debout = shapely.union_all([shapely.LineString(t[:, :2]).buffer(0.03) for t in p[np.abs(n[:, 2]) < 0.5]])
    polys, tree, att = ground.plan(epoch).lod(0)
    zone = box(c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5)
    k = tree.query(zone, predicate="intersects")
    haut, bas = (shapely.union_all(polys[k[np.isin(att["cls"][k], g)]]).buffer(1e-4) for g in (("bordure",), ("caniveau", "chaussee")))
    bord = haut.boundary.intersection(bas.buffer(1e-3)).intersection(zone)
    marche = [bord.interpolate(t) for t in np.arange(0, bord.length, 0.1)]
    assert len(marche) > 10
    trous = [q for q in marche if debout.distance(q) > 0.05]
    assert len(trous) <= 0.02 * len(marche), f"{len(trous)} points sur {len(marche)} sans face verticale"


# ---------------------------------------------------------------- étanchéité, sur tout le quartier

def fuites(p, pas=0.25, seuil=0.01):
    """Points du sol où deux surfaces voisines diffèrent de plus de `seuil` sans face dressée pour fermer : [x, y, bas, haut].

    Le dessus du sol se compare au dessus, la sous-face des ponts à la sous-face ; sous un pont, le mur s'arrête au tablier."""
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    L = np.linalg.norm(n, axis=1)
    p, n = p[L > 1e-9], n[L > 1e-9] / L[L > 1e-9, None]
    V = p[np.abs(n[:, 2]) < 0.9]
    sous = n[:, 2] < -0.3
    dessous = p[sous], n[sous]
    res = [marches(p[k], n[k], V, dessous, pas, seuil) for k in (n[:, 2] > 0.1, sous) if k.any()]
    return np.vstack([r[0] for r in res]), sum(r[1] for r in res)


def altitude(tree, S, N, x):
    """Triangles sous les points x (vue de dessus) : rang du point, altitude."""
    h, j = tree.query(shapely.points(x), predicate="intersects")
    return h, S[j, 0, 2] - ((x[h] - S[j, 0, :2]) * N[j, :2]).sum(1) / N[j, 2]


def marches(S, N, V, dessous, pas, seuil):
    """Arêtes libres des surfaces S : leur voisine en face, puis les faces dressées V qui montent de l'une à l'autre."""
    a, b, c = (np.concatenate([S[:, i] for i in k]) for k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    ka, kb = (np.unique(np.round(np.vstack([a, b]) * 1000).astype("i8"), axis=0, return_inverse=True)[1].reshape(2, -1))
    _, inv, nb = np.unique(np.minimum(ka, kb) * (len(a) * 2) + np.maximum(ka, kb), return_inverse=True, return_counts=True)
    d = b[:, :2] - a[:, :2]
    l = np.hypot(*d.T)
    k = (nb[inv] == 1) & (l > 0.03)
    a, b, c, d, l = a[k], b[k], c[k], d[k], l[k]
    out = np.stack([d[:, 1], -d[:, 0]], 1) / l[:, None]
    out *= np.where(((c[:, :2] - a[:, :2]) * out).sum(1) > 0, -1, 1)[:, None]
    m = np.maximum(np.ceil(l / pas).astype(int), 1)
    i = np.repeat(np.arange(len(l)), m)
    q = a[i] + (b - a)[i] * ((np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(m)[:-1]], m) + 0.5) / m[i])[:, None]
    # Voisine juste de l'autre côté de l'arête : la plus proche en altitude.
    h, z = altitude(shapely.STRtree(shapely.polygons(S[..., :2])), S, N, q[:, :2] + out[i] * 0.005)
    r = np.lexsort((np.abs(z - q[h, 2]), h))
    h, z = h[r], z[r]
    k = np.r_[True, h[1:] != h[:-1]] & (np.abs(z - q[h, 2]) > seuil + 0.002) if len(h) else np.zeros(0, bool)
    h, z = h[k], z[k]
    x, zq, dedans = q[h, :2], q[h, 2], q[h, :2] - out[i[h]] * 0.005
    bas, haut = np.minimum(z, zq), np.maximum(z, zq)
    if len(dessous[0]) and len(x):
        g, t = altitude(shapely.STRtree(shapely.polygons(dessous[0][..., :2])), *dessous, dedans)
        f = (t > zq[g] + 0.1) & (t < haut[g])
        np.minimum.at(haut, g[f], t[f])  # eau sous le tablier : le mur monte jusqu'à lui
        f = (t < zq[g] - 0.1) & (t > bas[g])
        np.maximum.at(bas, g[f], t[f])  # rive du tablier : elle descend jusqu'à sa sous-face
    # Faces dressées à moins de 3 cm : de quel niveau à quel niveau montent-elles à cet endroit ?
    A = ligne(V)
    g, w = shapely.STRtree(shapely.linestrings(A)).query(shapely.points(x), predicate="dwithin", distance=0.03)
    D = A[:, 1] - A[:, 0]
    D /= np.maximum(np.hypot(*D.T), 1e-9)[:, None]
    s = ((V[w][..., :2] - A[w, None, 0]) * D[w, None]).sum(-1)
    s0 = np.clip(((x[g] - A[w, 0]) * D[w]).sum(1), s.min(1) + 1e-6, s.max(1) - 1e-6)
    lo, hi = np.full(len(x), np.inf), np.full(len(x), -np.inf)
    for u, v in ((0, 1), (1, 2), (2, 0)):
        e = s[:, v] - s[:, u]
        ok = np.abs(e) > 1e-9
        f = np.where(ok, (s0 - s[:, u]) / np.where(ok, e, 1), -1)
        ok &= (f >= -1e-6) & (f <= 1 + 1e-6)
        y = V[w, u, 2] + f * (V[w, v, 2] - V[w, u, 2])
        np.minimum.at(lo, g[ok], y[ok])
        np.maximum.at(hi, g[ok], y[ok])
    f = (haut - bas > seuil) & ((lo > bas + 0.012) | (hi < haut - 0.012))
    return np.c_[x, bas, haut][f], len(q)


def ligne(V):
    """Trace au sol d'une face dressée : sa plus longue arête vue de dessus."""
    e = np.stack([V[:, [0, 1], :2], V[:, [1, 2], :2], V[:, [2, 0], :2]], 1)
    return e[np.arange(len(V)), np.hypot(*(e[:, :, 1] - e[:, :, 0]).transpose(2, 0, 1)).argmax(1)]


@pytest.mark.parametrize("epoch", EPOCHS)
def test_sol_etanche(epoch, monkeypatch):
    """Sur tout le quartier, toute marche de plus de 1 cm entre deux faces de sol voisines est fermée par une face verticale (90 s par époque)."""
    need(f"{epoch}.npz")
    for objet in ("colonne", "escalier", "pile"):  # ouvrages posés sous un quai ou un pont : ce ne sont pas des faces de sol
        monkeypatch.setattr(ground, objet, lambda *a: None)
    import assemble
    from config import detail_polygon

    cells, zone, p = assemble.cells().geometry, detail_polygon(), []
    for k in cells.index:
        if cells[k].intersects(zone):
            a = built(ground, cells[k], epoch).arrays()
            if a is not None and a["P"] is not None:
                p.append(np.asarray(a["P"], "f8"))
    f, n = fuites(np.concatenate(p))
    assert n > 50000
    assert not len(f), f"{len(f)} points ouverts sur {n} [x, y, bas, haut] : {np.round(f[:8], 2).tolist()}"


def facades_sans_trottoir(epoch, pas=0.1, large=0.8):
    """Points des façades debout où le trottoir s'arrête entre 1 cm et `large` du mur, sans bâtiment entre les deux.

    Seule exception : moins de 30 cm de façade, au bout d'un mur. C'est un angle de cour, où la mesure prise en biais
    touche la fin du trottoir du mur voisin ; il n'y a pas de bande à combler le long de la façade.
    """
    H, X, mur = ground_data.murs(epoch), [], []
    for q in getattr(H, "geoms", [H]):
        c = shapely.get_coordinates(shapely.geometry.polygon.orient(q).exterior)
        for a, b in zip(c[:-1], c[1:]):
            L = np.hypot(*(b - a))
            if L > 0.3:
                t = np.arange(0.1, L - 0.1, pas)[:, None]
                X.append(np.c_[a + (b - a) * t / L, np.repeat([[(b - a)[1] / L, -(b - a)[0] / L]], len(t), 0)])
                mur.append(np.c_[np.full(len(t), len(mur)), np.arange(len(t)), np.arange(len(t))[::-1]])  # mur, rang depuis chaque bout
    X, mur = np.vstack(X), np.vstack(mur)
    dedans = shapely.contains_properly(ground_data.site()["D"].buffer(-1), shapely.points(X[:, :2]))
    X, mur = X[dedans], mur[dedans]
    _, tree, att = ground.plan(epoch).lod(0)
    public, trottoir = ~np.isin(att["cls"], ["cour", "eau"]), att["cls"] == "trottoir"
    pied = X[:, :2] + X[:, 2:] * 0.01
    a, b = tree.query(shapely.points(pied), predicate="within")
    touche = np.isin(np.arange(len(X)), a[public[b]])
    vue = shapely.linestrings(np.stack([pied, X[:, :2] + X[:, 2:] * large], 1))
    a, b = tree.query(vue, predicate="intersects")
    proche = np.isin(np.arange(len(X)), a[trottoir[b]])
    faute = np.flatnonzero(proche & ~touche & ~shapely.intersects(vue, H))
    suites = np.split(faute, np.flatnonzero((np.diff(faute) > 1) | (np.diff(mur[faute, 0]) != 0)) + 1)
    garde = [s for s in suites if len(s) and not (len(s) * pas < 0.299 and mur[s, 1:].min() == 0)]
    return X[np.concatenate(garde)] if garde else X[:0], len(X) * pas


@pytest.mark.parametrize("epoch", EPOCHS)
def test_plan_sans_manque(epoch):
    """Le plan couvre tout le quartier : aucune surface oubliée, pas même une ruelle."""
    need(f"{epoch}.npz")
    vide = ground_data.site()["D"].difference(shapely.union_all(ground.plan(epoch).lod(0)[0]).buffer(0.002))
    if epoch == "2026":  # ni la rivière ni le sol sous les maisons ne sont dans ce plan-là
        vide = vide.difference(shapely.union_all([ground_data.site()[k] for k in "HB"]).buffer(0.05))
    assert not [(round(q.area, 1), np.round(q.representative_point().coords[0], 1).tolist()) for q in ground_data.parts(vide) if q.area > 0.2]


@pytest.mark.parametrize("epoch", EPOCHS)
def test_trottoir_jusqu_au_mur(epoch):
    """Aucune bande de cour de moins de 80 cm entre un trottoir et une maison debout."""
    need(f"{epoch}.npz")
    x, longueur = facades_sans_trottoir(epoch)
    assert longueur > 10000
    assert not len(x), f"{len(x) * 0.1:.1f} m de façade sans trottoir : {np.round(x[:: max(len(x) // 6, 1), :2], 1).tolist()}"


@pytest.mark.parametrize("epoch", EPOCHS)
def test_sol_autour_des_fiches(epoch):
    """Chaque maison debout a du sol sur 95 % de son pourtour au moins, hors murs mitoyens. La cathédrale, silhouette lointaine, n'est pas comptée."""
    import geopandas as gpd
    need(f"{epoch}.npz")
    lod2, H = gpd.read_file(ROOT / "data" / "work" / "buildings.gpkg", layer="lod2").set_index("id").geometry, ground_data.murs(epoch)
    p, tree, _ = ground.plan(epoch).lod(0)
    nus = {}
    for r in ground_data.fiches():
        for s in r.get("states", []):
            if r["id"] == "2B820276" or not s.get("mass") or not (s.get("from") or 0) <= int(epoch) < (s.get("to") or 9999):
                continue
            q = shapely.Polygon(s["mass"]["footprint"]).buffer(0) if s["mass"].get("footprint") else lod2.get(r["id"])
            if q is not None:
                tour = q.buffer(0.3).boundary.difference(H.buffer(0.02))
                part = tour.intersection(shapely.union_all([p[i].buffer(0.005) for i in tree.query(tour)])).length / max(tour.length, 1e-6)
                if tour.length > 1 and part < 0.95:
                    nus[r["id"]] = round(part, 2)
    assert not nus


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
    k = np.isin(a["M"], ground_data.PAVES)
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


@pytest.mark.parametrize("epoch,c", [*dict.fromkeys((e, c) for e, c, _ in RANGS), ("2026", (50, 180))])
def test_motif_continu_entre_ilots(epoch, c):
    """Deux îlots voisins ont les mêmes coordonnées de texture à leur limite : sinon les pavés y sautent, et la nuance à grande échelle aussi.

    Bordures et caniveaux, qui suivent leur propre ligne, sont hors mesure."""
    need(f"{epoch}.npz")
    x, (y0, y1) = float(round(c[0])), (round(c[1]) - 15, round(c[1]) + 15)
    polys, _, att = ground.plan(epoch).lod(0)
    lisere = shapely.union_all(polys[np.isin(att["cls"], ("caniveau", "bordure", "marquage", "rail")) & shapely.intersects(polys, box(x - 1, y0, x + 1, y1))]).buffer(0.1)
    pts = np.array([(x, y) for y in np.arange(y0 + 0.13, y1, 0.25) if not lisere.intersects(shapely.Point(x, y))])

    def lire(zone):
        """Matière et UV du sol, vu de dessus, en chaque point de la limite."""
        a = built(ground, zone, epoch).arrays()
        k = areas(a["P"].astype("f8"))[:, 2] > 1e-4
        p, uv, mat = a["P"][k][..., :2].astype("f8"), a["UV"][k].astype("f8"), np.asarray(a["M"])[k]
        q, t = shapely.STRtree(shapely.polygons(p)).query(shapely.buffer(shapely.points(pts), 1e-3), predicate="intersects")
        w = np.linalg.solve(np.concatenate([p[t], np.ones((len(t), 3, 1))], -1).transpose(0, 2, 1), np.c_[pts[q], np.ones(len(q))][..., None])[..., 0]
        return {int(i): (str(mat[j]), v) for i, j, v in zip(q, t, np.einsum("ni,nij->nj", w, uv[t]))}
    a, b = lire(box(x - 6, y0, x, y1)), lire(box(x, y0, x + 6, y1))
    vus = [i for i in a if i in b and a[i][0] == b[i][0]]
    assert len(vus) > 20
    sauts = [(pts[i].tolist(), a[i][0], np.round(a[i][1] - b[i][1], 2).tolist()) for i in vus if np.abs(a[i][1] - b[i][1]).max() > 0.05]
    assert not sauts, sauts[:5]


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


RELEVES = ("1895", "1913", "1932", "1945", "1978", "2026")  # époques dont le relevé des cours, des arbres et du mobilier est livré ; à compléter à chaque livraison


def releve(epoch):
    if epoch not in RELEVES:
        pytest.skip(f"relevé de {epoch} pas encore livré")


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_cours_relevees(epoch):
    """Le sol relevé sur les photos aériennes est bien celui du plan : chaque zone de cour garde sa matière sur 97 % de sa surface visible."""
    releve(epoch)
    need(f"{epoch}.npz")
    R = ground_data.past_rules(epoch)
    Z = [o for o in R.get("zones", []) + R.get("zones_ajoutees", []) if o["cls"] == "cour" and o.get("voirie") is not False]
    assert len(Z) > 10
    for o in Z:
        assert o["sources"] and 1 <= o["certainty"] <= 4, o["nom"]
    q, tree, att = ground.plan(epoch).lod(1)
    G, faux = [ground_data.shape_of(o) for o in Z], []
    for k, (o, g) in enumerate(zip(Z, G)):
        if o.get("dessin") == "potager":
            continue
        vu = g.difference(shapely.union_all(G[k + 1:])) if k + 1 < len(G) else g
        i = tree.query(vu, predicate="intersects")
        i = i[att["cls"][i] == "cour"]
        a = shapely.area(shapely.intersection(q[i], vu))
        if a.sum() > 5 and a[att["mat"][i] == o["mat"]].sum() < 0.97 * a.sum():
            faux.append((o["nom"], round(float(a[att["mat"][i] == o["mat"]].sum() / a.sum()), 2)))
    assert not faux


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_talus(epoch):
    """Le talus de l'Ill a la forme mesurée au LiDAR, et descend de la rue vers l'eau : muret de moins de 1,1 m en haut, jamais de remontée."""
    need(f"{epoch}.npz")
    for o in ground_data.past_rules(epoch).get("talus", []):
        with np.load(ground.WORK / "sol.npz") as f:
            x0, _, x1, y1 = f["extent"]
            z, n, sd = f["z"], f["n"], f["sd"]
        pas = (x1 - x0) / z.shape[1]
        q = shapely.Polygon(o["poly"]).buffer(-0.8)  # sans le muret du haut, à cheval sur deux niveaux
        q = q.difference(shapely.union_all([shapely.Polygon(p).buffer(1) for p in o.get("sans_mesure", [])]))
        a, b, c, d = q.bounds
        p = np.stack(np.meshgrid(np.arange(a, c, 0.5), np.arange(b, d, 0.5)), -1).reshape(-1, 2)
        i, j = ((y1 - p[:, 1]) / pas).astype(int), ((p[:, 0] - x0) / pas).astype(int)
        k = shapely.contains_xy(q, p) & (n[i, j] > 0) & (sd[i, j] < 0.06) & (ground_data.class_at(epoch, p) == ground_data.CODES.index("quai"))
        e = np.abs(ground.ground_z(p[k, 0], p[k, 1], epoch) - z[i, j][k])
        assert k.sum() > 300 and np.median(e) < 0.06 and np.percentile(e, 90) < 0.25, (o["nom"], int(k.sum()), np.percentile(e, (50, 90)).round(3))
        _, _, att = ground.plan(epoch).lod(0)
        assert not np.any((att["cls"] == "quai") & (att["pont"] > 0)), "le talus s'arrête au pied du pont"
        eau = ground_data.site()["H"]
        c = np.array(o["poly"][:-2], float)  # les deux derniers points sont dans la rivière
        for a, b in zip(c[1:-2], c[2:-1]):
            m, t = (a + b) / 2, (b - a) / np.hypot(*(b - a))
            n = np.array([-t[1], t[0]])
            bas = next(w for w in np.arange(0.5, 14, 0.25) if eau.distance(shapely.Point(m + n * w)) < 0.6)
            rue, bord, pied = (float(ground.ground_z(*(m + n * w), epoch)[0]) for w in (-0.6, 0.4, bas))
            assert -0.1 < rue - bord < 1.1 and pied < rue - 0.3 and pied < bord + 0.1, (o["nom"], np.round(m, 1).tolist(), rue, bord, pied)


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_quai_en_encorbellement(epoch):
    """Le tablier porte la rue au-dessus de l'eau, sans marche avec elle, et ses colonnes vont de l'eau à sa sous-face."""
    need(f"{epoch}.npz")
    if not ground_data.past_rules(epoch).get("encorbellements"):
        return
    P = ground.plan(epoch)
    assert P.minces and len(P.colonnes)
    for x, y, ang, n in P.colonnes:
        u = np.array([-np.sin(np.radians(ang)), np.cos(np.radians(ang))])
        assert ground_data.CODES[int(ground_data.class_at(epoch, np.array([[x, y]]))[0])] in ("chaussee", "trottoir", "ilot", "bordure", "caniveau")
        bord, rue = (float(ground.ground_z(*(np.array([x, y]) - u * w), epoch)[0]) for w in (0.0, 5.0))
        assert abs(bord - rue) < 0.35 and 1.5 < P.soffit(int(n), np.array([x, y]))[0] < bord - 0.2
    codes = ("trottoir", "ilot", "bordure")
    for e in P.escaliers:
        a, b, c, n = e[:2], e[2:4], e[4:6], int(e[7])
        t = (b - a) / np.hypot(*(b - a))
        v = max((np.array([-t[1], t[0]]) * s for s in (1, -1)), key=lambda v: P.banks[n].distance(shapely.Point(a + v)))
        rive, large = (a + b) / 2 - v * 0.3, c + v * e[6] / 2
        assert ground_data.CODES[int(ground_data.class_at(epoch, rive[None])[0])] in codes, "le palier part du trottoir"
        assert ground_data.CODES[int(ground_data.class_at(epoch, large[None])[0])] == "eau" and 28 < np.degrees(np.arctan2(ground.ground_z(*rive, epoch)[0] - ground.WATER - 0.22, np.hypot(*(c - b)))) < 42
        with np.load(ground.WORK / "mobilier.npz") as f:
            lignes = zip(f[f"ligne_type_{epoch}"], np.split(f[f"ligne_{epoch}"], f[f"ligne_off_{epoch}"][1:-1]))
            garde = [shapely.LineString(q) for k, q in lignes if k == "trois_lisses"]
        assert garde and min(g.distance(shapely.Point((a + b) / 2)) for g in garde) > 0.6, "le garde-corps s'ouvre devant l'escalier"


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_bordure_des_iles_relevees(epoch):
    """Un trottoir côté eau relevé domine la chaussée de 10 à 16 cm, hauteur normale d'une bordure."""
    need(f"{epoch}.npz")
    P = ground.plan(epoch)
    polys, tree, a = P.lod(0)

    def z(p):
        k = [i for i in tree.query(shapely.Point(p), predicate="within")]
        return (str(a["cls"][k[0]]), float(P.z(int(a["champ"][k[0]]), p[None])[0])) if k else ("", np.nan)
    for o in ground_data.past_rules(epoch).get("iles", []):
        if "hausse" not in o:
            continue
        q, sauts = shapely.Polygon(o["poly"]), []
        for s in np.arange(0.5, q.exterior.length, 1.0):
            p, r = (np.array(q.exterior.interpolate(k).coords[0]) for k in (s, s + 0.05))
            n = np.array([p[1] - r[1], r[0] - p[0]]) / np.hypot(*(r - p))
            (ci, hi), (ce, he) = z(p + n * 0.12), z(p - n * 0.12)
            if q.contains(shapely.Point(p - n * 0.12)):
                (ci, hi), (ce, he) = (ce, he), (ci, hi)
            if ce in ("chaussee", "caniveau"):
                sauts.append(hi - he)
        assert len(sauts) > 20 and 0.10 < min(sauts) and max(sauts) < 0.16, (o["nom"], min(sauts), max(sauts))


def test_potagers():
    """Même dessin à chaque calcul, sans trou, et le même des deux côtés d'une limite d'îlot."""
    o = dict(poly=box(3, 5, 41, 33), ang=20.0, parcelle=[8, 10.5], dessin="potager")
    f = dict(poly=o["poly"], cls="cour", mat="terre", tint="#8f7d66", potager=o)
    tout = ground_data.planches([f])
    assert [g["poly"].wkb for g in tout] == [g["poly"].wkb for g in ground_data.planches([f])]
    deux = ground_data.planches([dict(f, poly=box(3, 5, 20, 33)), dict(f, poly=box(20, 5, 41, 33))])
    for lot in (tout, deux, ground_data.planches([f], False)):
        assert abs(sum(g["poly"].area for g in lot) - o["poly"].area) < 0.05
    couleur = {m: shapely.union_all([g["poly"] for g in tout if (g["mat"], g["tint"]) == m]) for m in {(g["mat"], g["tint"]) for g in tout}}
    assert len(couleur) >= 3
    # Les rangs de légumes suivent la longueur de la planche, à l'axe du jardin ou en travers.
    rangs = [g for g in tout if g["mat"] == "potager" and g["poly"].area > 4]
    assert len(rangs) > 5 and all(min(abs(g["ang"] - a) for a in (20, 110)) < 1e-6 for g in rangs)
    for g in rangs:
        x0, y0, x1, y1 = shapely.affinity.rotate(g["poly"], -g["ang"], origin=(0, 0)).bounds
        assert x1 - x0 > 0.99 * (y1 - y0)
    # Une planche coupée en deux peut perdre un bout de moins de 40 dm² ; le reste ne bouge pas.
    ecart = sum(g["poly"].difference(couleur[g["mat"], g["tint"]].buffer(1e-6)).area for g in deux)
    assert ecart < 0.02 * o["poly"].area


def test_epoques_d_un_element():
    """Un élément qui porte `epoques` ne passe pas aux époques qui en héritent."""
    releve("1895")
    noms = {e: {o["nom"] for o in ground_data.past_rules(e)["ilots"]} for e in ("1895", "1932")}
    assert "jardin de Sainte-Madeleine, au nord de l'église" in noms["1895"] - noms["1932"]


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_mobilier_hors_des_maisons(epoch):
    """Aucun objet noté à la main ne tombe dans une maison montrée à cette époque ; les lanternes murales touchent leur façade."""
    releve(epoch)
    R, M = ground_data.past_rules(epoch), ground_data.murs(epoch).buffer(-0.1)
    shapely.prepare(M)
    assert not [(o["type"], q[:2]) for o in R.get("mobilier", []) + R.get("mobilier_ajoute", []) if not o["type"].startswith("applique") for q in o["pts"] if shapely.contains_xy(M, *q[:2])]


def test_talus_du_quai():
    """Le talus planté du quai d'aujourd'hui ne porte ni vélo ni banc, et le couper du trottoir ne change pas la classe des trottoirs du quartier."""
    need("2026.npz")
    need("mobilier.npz")
    polys, tree, att = ground.plan("2026").lod(0)
    talus = shapely.unary_union([q for q, c in zip(polys, att["cls"]) if c == "quai"])
    assert 500 < talus.area < 650, talus.area
    with np.load(ground.WORK / "mobilier.npz") as d:
        dedans = shapely.contains(talus, shapely.points(d["x_2026"], d["y_2026"]))
        assert not dedans.any(), sorted(set(d["type_2026"][dedans]))
    for p in ((-9.0, 375.0), (-120.0, 322.0), (-95.0, 300.0)):
        k = [i for i in tree.query(shapely.Point(p).buffer(8), predicate="intersects") if att["cls"][i] == "pieton"]
        assert not k, (p, "trottoir devenu zone piétonne")


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_cours_basses(epoch):
    """Une porte d'alors qui s'ouvre au niveau du sol mesuré aujourd'hui n'est pas enterrée : sa cour basse n'est pas une rampe récente à combler."""
    need("2026.npz")
    need(f"{epoch}.npz")
    P = ground_data.seuils(epoch)
    ici, alors = (ground.ground_z(P[:, 0], P[:, 1], e) for e in ("2026", epoch))
    k = (np.abs(ici - P[:, 2]) < 0.2) & (alors - P[:, 2] > 0.4)
    assert not k.any(), np.round(np.c_[P, alors][k], 2).tolist()


@pytest.mark.parametrize("epoch", EPOCHS[:-1])
def test_arbres_hors_des_maisons(epoch):
    """Aucun tronc à plus de 30 cm à l'intérieur d'une maison montrée à cette époque."""
    releve(epoch)
    need("arbres.npz")
    with np.load(DATA / "arbres.npz") as f:
        X = np.stack([f[f"x_{epoch}"], f[f"y_{epoch}"]], 1)
    dedans = ground_data.murs(epoch).buffer(-0.3)
    shapely.prepare(dedans)
    assert not X[shapely.contains_xy(dedans, X[:, 0], X[:, 1])].round(1).tolist()


# Ce que chaque photo calée montre vraiment ; tout autre arbre ou meuble dans son cadre serait inventé.
VUS = {"zurich-1900": ("arbre", "gaz", "applique_gaz", "banc_ancien", "colonne_ancienne"), "orphelins-1900": ("arbre", "applique_gaz"), "hopital-1946-angle": ("arbre", "electrique"),
       "rp-1950": ("charrette",), "jdp10-1937-chantier": ("applique_gaz",), "jdp10-1920-zouaves": ("charrette",), "jdp10-1920-facades": ("velo_1920", "auto_1920"),
       "jdp4-1930": ("applique_gaz",),
       # Objets mobiles attestés par une autre photo calée de la même époque (vers 1920, et entre 1930 et 1937).
       "jdp-1910-cathedrale": ("charrette",)}
VUS["jdp10-1937-chantier"] += ("velo_1920", "auto_1920")
# Places et quais : arbres vus sur la photo même, candélabres et colonnes relevés sur elle.
VUS.update({"bateliers-1968": ("arbre",), "caserne-austerlitz-1900": ("arbre",), "bouchers-1930": ("anneau",), "bouchers-1941": ("anneau",), "bouchers-1942": ("anneau",), "place-austerlitz-1941": ("colonne_ancienne",)})
VUS["bouchers-1942"] += ("auto_1935",)
VUS["bouchers-1941"] += ("auto_1935",)  # objet mobile attesté par la photo de 1942, prise du même côté de la place
VUS.update({i: ("gaz",) for i in ("corbeau-1903", "corbeau-1897", "corbeau-pont-1909")})  # candélabres de la place relevés sur ces photos
VUS.update({"bateliers-1907": ("arbre",), "madeleine-chantier-1913": ("arbre", "gaz")})  # jeunes arbres du quai ; trois arbres nus derrière la palissade, candélabre devant elle
VUS.update({"madeleine-place-1900": ("arbre",), "bateliers-22-27-1900": ("arbre", "gaz", "colonne_ancienne")})
VUS["corbeau-1903"] += ("arbre",)  # arbres du bord de l'Ill, vus sur les deux photos
VUS["corbeau-ill-1900"] = ("arbre",)
VUS["zurich-1879"] = ("arbre", "gaz", "fontaine", "banc_ancien", "vespasienne")  # vue antérieure de seize ans : arbres jeunes, mobilier posé depuis ; la vue de 1900 fait foi
VUS["bateliers-ill-1900"] = ("arbre",)  # rang de jeunes arbres et arbustes du talus, vus sur la photo même
VUS["bouchers-1930"] += ("chariot", "camion_bache", "berline_noire", "camionnette_bachee")
VUS.update({"bateliers-1930": (*VUS.get("bateliers-1930", ()), "table_cafe0", "table_cafe2", "barque"), "rp3-1930": (*VUS.get("rp3-1930", ()), "pigeons")})
# Fils et poteaux du tramway, tendus d'après ces photos
VUS["bateliers-1930"] += tuple(n for n in transports.CATALOGUE if n.startswith("fils_quai"))
VUS["bouchers-1930"] += tuple(n for n in transports.CATALOGUE if n.startswith("fils_bouchers"))
# Décor de 1895 et de 1913 : ce que chaque photo montre elle-même, puis ce qu'une autre photo de la même époque atteste.
for i, n in {"bateliers-22-27-1900": "charrette_petite lavoir22 ponton_lavoir", "bateliers-ill-1900": "barque lavoir17 lavoir21 lavoir24", "bouchers19-1900": "velo_homme",
             "caserne-place-1900": "kiosque_presse", "corbeau-1897": "chariot charrette_bras charrette_petite", "corbeau-1903": "chariot_bache charrette_petite charrette_tonneaux",
             "orphelins-1900": "chariot", "bateliers-1915": "lavoir18", "zurich-1900": "chariot_bache fourgon_livraison", "bateliers-1907": "lavoir22", "bouchers-1905": "fiacre"}.items():
    VUS[i] = (*VUS.get(i, ()), *n.split())
for i, n in {"bateliers-ill-1900": "barque_verte chariot_bache fiacre", "corbeau-1897": "charrette_tonneaux", "corbeau-1903": "chariot charrette_bras", "corbeau-ill-1900": "lavoir18",
             "corbeau-pont-1909": "motrice remorque"}.items():
    VUS[i] = (*VUS.get(i, ()), *n.split())
VUS["zurich-1900"] += ("affiches_de2",)  # la colonne d'affichage, vue de près
for i in ("bateliers-1907", "bateliers-1968"):
    VUS[i] = (*VUS.get(i, ()), "candelabre_pont")
VUS["madeleine-1912"] = (*VUS.get("madeleine-1912", ()), "gaz")
# Années 1941 à 1946 : véhicules et objets mesurés sur la photo même
for i, n in {"orphelins-1942": "camion_bache coach_gris chariot_bois", "bouchers-1941": "velo_dame velo_homme charrette_petite", "brochet-1942": "poubelles", "bateliers-vogelsang-1942": "velo_mur",
             "hopital-1946-entree": "arbre perches_mur", "bouchers-1942": "velo_dame velo_homme charrette_petite"}.items():  # ces trois-là mobiles, attestés par la photo de 1941
    VUS[i] = (*VUS.get(i, ()), *n.split())
# Photo d'une autre année que le décor de l'époque : ce qui se déplace (véhicules, étals) n'est pas comparé, le reste l'est.
AUTRE_ANNEE = {"bouchers19-1925"}  # 1925, décor de 1932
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
    murs = ground_data.murs(e)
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
        if photo in AUTRE_ANNEE and t in transports.CATALOGUE:
            continue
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
