"""Cathédrale : silhouette comparée aux cotes du LiDAR 2025, jours ouverts, budgets, faces saines."""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "pipeline")]

from krut import cathedral  # noqa: E402
from krut.mesh import Mesh  # noqa: E402

BUDGET = {0: 120_000, 1: 35_000, 2: 5_000}
EPOQUES = (1895, 1913, 1932, 1945, 1978, 2026)
TETE = {0: 0.30, 1: 0.30, 2: 0.35}  # écart admis sur un sommet
LARGE = {0: 0.50, 1: 0.50, 2: 0.50}  # écart admis sur un bord de silhouette


@functools.cache
def modele(lod, year=2026):
    m = Mesh()
    m.bati = 1
    cathedral.build(m, {}, lod, year)
    return m.arrays()


@functools.cache
def repere(lod, year=2026):
    """Triangles dans le repère du monument : u vers le chevet, v vers le nord, z altitude."""
    P = modele(lod, year)["P"].astype("f8").copy()
    a = np.radians(cathedral.ANGLE)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    P[..., :2] = (P[..., :2] - cathedral.ORIGIN) @ R.T
    return P


def coupe(P, z):
    """Points où les arêtes traversent l'altitude z."""
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = P[:, i], P[:, j]
        m = (a[:, 2] - z) * (b[:, 2] - z) < 0
        t = ((z - a[m, 2]) / (b[m, 2] - a[m, 2]))[:, None]
        out.append(a[m] + t * (b[m] - a[m]))
    return np.concatenate(out)


def segments(P, z, n=40):
    """Points répartis le long de la coupe à l'altitude z, triangle par triangle."""
    haut = P[..., 2] > z
    P = P[haut.any(1) & ~haut.all(1)]
    seul = np.argmax((P[..., 2] > z) == ((P[..., 2] > z).sum(1) == 1)[:, None], axis=1)  # sommet isolé d'un côté du plan
    i = np.arange(len(P))
    a, bouts = P[i, seul], []
    for j in (1, 2):
        b = P[i, (seul + j) % 3]
        bouts.append(a + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a))
    t = np.linspace(0, 1, n)[:, None, None]
    return (bouts[0] * (1 - t) + bouts[1] * t).reshape(-1, 3)


def rayons(P, o, d):
    """Pour chaque rayon : (touche une face avant ?, première face touchée vue de dos ?). Les faces arrière ne se dessinent pas dans le site."""
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-9
    P, e1, e2, h, det = P[ok], e1[ok], e2[ok], h[ok], det[ok]
    avant, dos = np.zeros(len(o), bool), np.zeros(len(o), bool)
    for k, p in enumerate(o):
        s = p - P[:, 0]
        u = (s * h).sum(1) / det
        q = np.cross(s, e1)
        v = q @ d / det
        t = (e2 * q).sum(1) / det
        m = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if m.any():
            avant[k] = (det[m] > 0).any()
            dos[k] = det[m][np.argmin(t[m])] < 0
    return avant, dos


def grille(P, az, centre, large, z0, z1, n, h):
    """Rayons parallèles horizontaux dans la direction az (repère du monument), sur un rectangle debout."""
    a = np.radians(az)
    d, r = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
    lat = P @ r - np.dot([*centre, 0], r)
    P = P[(lat.max(1) > -large) & (lat.min(1) < large)]  # seuls les triangles qui croisent la fenêtre comptent
    base = np.array([*centre, 0.0]) - 200 * d + np.linspace(-large, large, n)[:, None] * r
    out = []
    for z in np.linspace(z0, z1, h):
        rang = P[(P[..., 2].max(1) > z) & (P[..., 2].min(1) < z)]
        out.append(rayons(rang, base + [0, 0, z], d))
    return tuple(np.concatenate(x) for x in zip(*out))


@pytest.mark.parametrize("year", EPOQUES)
@pytest.mark.parametrize("lod", BUDGET)
def test_budget(lod, year):
    n = len(modele(lod, year)["P"])
    assert 0.6 * BUDGET[lod] < n < BUDGET[lod]


@pytest.mark.parametrize("year", (1932, 1945, 2026))
@pytest.mark.parametrize("lod", BUDGET)
def test_faces_saines(lod, year):
    a = modele(lod, year)
    P = a["P"].astype("f8")
    assert np.isfinite(P).all() and np.isfinite(a["UV"]).all() and np.isfinite(a["N"]).all()
    n = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    arete = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1)
    assert (n / arete).min() > 5e-4  # hauteur du triangle, en mètres
    k = np.sort(np.round(P.reshape(-1, 3) * 1000).astype("i8").view("i8,i8,i8").reshape(-1, 3), axis=1)
    assert len(np.unique(k, axis=0)) == len(k), "faces en double"
    assert set(a["M"]) <= set(json.loads((ROOT / "data" / "materials.json").read_text())["materials"])


# Altitudes relevées sur le LiDAR de mars 2025 : boîte (u0, v0, u1, v1), tranche d'altitude, cote.
SOMMETS = {
    "tige de la flèche": ((-1.5, -1.5, 1.5, 1.5), (100, 200), 151.47),
    "tour de croisée": ((75.8, -14.2, 77.9, -12.2), (50, 100), 69.39),
    "maisonnette": ((-2, -29, 1, -27), (60, 78.9), 78.64),
    "faîte de la nef": ((25, -14.7, 60, -13.5), (45, 51), 49.57),
    "faîte du transept": ((74, 3, 79, 13), (30, 45), 39.07),
    "faîte du chœur": ((88, -14, 92, -12), (30, 45), 39.18),
    "tourelle sud du chœur": ((94.0, -21.5, 97.5, -18), (30, 60), 50.17),
    "tourelle nord du chœur": ((94.0, -8.5, 97.5, -4), (30, 60), 50.12),
}


@pytest.mark.parametrize("nom", SOMMETS)
@pytest.mark.parametrize("lod", BUDGET)
def test_hauteurs(lod, nom):
    (u0, v0, u1, v1), (z0, z1), cote = SOMMETS[nom]
    p = repere(lod).reshape(-1, 3)
    # les grands pans n'ont pas de sommet dans la boîte : on lit aussi les arêtes à mi-longueur
    q = np.concatenate([p, *[(repere(lod)[:, i] * (1 - t) + repere(lod)[:, (i + 1) % 3] * t) for i in range(3) for t in np.linspace(0.04, 0.96, 24)]])
    m = (q[:, 0] > u0) & (q[:, 0] < u1) & (q[:, 1] > v0) & (q[:, 1] < v1) & (q[:, 2] > z0) & (q[:, 2] < z1)
    assert abs(q[m, 2].max() - cote) < TETE[lod]


# Demi-largeur de la flèche à chaque altitude, d'après le même nuage.
FLECHE = {114: 5.47, 117: 4.91, 120: 4.36, 123: 3.70, 126: 3.20, 129: 2.66, 133: 2.01, 141: 1.49}
# Bords des autres volumes : altitude, axe (0 le long de la nef, 1 en travers), bande de l'autre axe, limites, bords.
BORDS = {
    "massif, 60 m": (60, 1, (-6, 6), (-45, 15), (-38.59, 10.12)),
    "massif, 45 m": (45, 1, (-6, 6), (-45, 15), (-38.71, 10.19)),
    "massif de profil": (60, 0, (-28, -14), (-16, 14), (-11.0, 8.52)),
    "tour de croisée": (47, 0, (-16, -10), (66, 89), (66.01, 85.14)),
    "haut vaisseau": (38, 1, (30, 33), (-23.5, -4), (-23.0, -5.05)),
}


@pytest.mark.parametrize("lod", BUDGET)
def test_largeur_de_la_fleche(lod):
    for z, r in FLECHE.items():
        q = np.concatenate([coupe(repere(lod), z + d) for d in (-0.4, 0.0, 0.4)])
        q = q[np.hypot(q[:, 0], q[:, 1]) < 8]
        for axe in (0, 1):
            assert abs(q[:, axe].max() - r) < 0.30 and abs(q[:, axe].min() + r) < 0.30, z


@pytest.mark.parametrize("nom", BORDS)
@pytest.mark.parametrize("lod", BUDGET)
def test_bords(lod, nom):
    z, axe, (b0, b1), (l0, l1), (r0, r1) = BORDS[nom]
    # les murs lisses n'ont pas d'arête dans la bande : on lit les segments de coupe entiers
    q = np.concatenate([segments(repere(lod), z + d) for d in (-0.4, 0.0, 0.4)])
    q = q[(q[:, 1 - axe] > b0) & (q[:, 1 - axe] < b1) & (q[:, axe] > l0) & (q[:, axe] < l1)][:, axe]
    assert abs(q.min() - r0) < LARGE[lod] and abs(q.max() - r1) < LARGE[lod]


@pytest.mark.parametrize("lod", BUDGET)
def test_ciel_a_travers(lod):
    """On voit le ciel à travers l'octogone et la flèche, de face, et un peu de biais ; jamais à travers le massif ni la nef."""
    P = repere(lod)
    vu = lambda *a: 1 - grille(P, *a)[0].mean()
    for az in (0, 90, 180, 270):
        assert vu(az, (0, 0), 1.2, 80.0, 98.0, 17, 25) > 0.35, f"baie de l'octogone, {az}"
        assert vu(az, (0, 0), 1.2, 104.5, 107.5, 17, 9) > 0.5, f"étage haut, {az}"
        assert vu(az, (0, 0), 1.0, 114.0, 132.0, 15, 37) > 0.2, f"flèche, {az}"
    # de biais, dans la silhouette : 69 degrés est la direction de la place du Corbeau, 105 à 150 celles de la Krutenau
    for az in (69, 112):
        assert vu(az, (0, 0), 6.0, 80.0, 108.0, 41, 45) > 0.03, f"octogone, {az}"
    for az in (69, 105, 120, 135, 150):
        assert vu(az, (0, 0), 1.4, 114.0, 131.0, 21, 49) > 0.05, f"flèche, {az}"
    assert vu(0, (0, -14), 20.0, 12.0, 70.0, 21, 21) == 0
    assert vu(90, (38, -14), 22.0, 12.0, 46.0, 21, 21) == 0


@pytest.mark.parametrize("lod", BUDGET)
def test_faces_vers_dehors(lod):
    """Vu de loin, la première face rencontrée est presque toujours tournée vers l'œil."""
    P = repere(lod)
    for az in range(20, 360, 45):
        _, dos = grille(P, az, (38, -13), 62.0, 9.0, 74.0, 31, 21)
        assert dos.mean() < 0.02, az


def test_tour_de_croisee_selon_l_epoque():
    """Comble de Klotz avant 1944, toit provisoire plus bas ensuite, comble rétabli."""
    def haut(year):
        p = repere(2, year).reshape(-1, 3)
        return p[np.hypot(p[:, 0] - 76.9, p[:, 1] + 13.1) < 6, 2].max()

    assert haut(1932) == haut(2026) > 69
    assert 61 < haut(1945) == haut(1978) < 62


def test_fiche():
    f = json.loads((ROOT / "data" / "buildings" / "2B820276.json").read_text())
    assert f["block"] == "B061"
    bornes = [(s["from"], s["to"]) for s in f["states"]]
    assert bornes[0][0] <= 1895 and bornes[-1][1] is None
    assert all(a[1] == b[0] for a, b in zip(bornes, bornes[1:]))
    assert all(s["mass"] == {"type": "lod2", "module": "cathedral"} for s in f["states"])
