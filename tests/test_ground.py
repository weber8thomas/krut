"""Sols, arbres et mobilier : raccords, altitudes, budgets de triangles, résultat reproductible."""
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "blender")]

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


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("lod", (0, 1, 2))
def test_sol_couvre_le_polygone(epoch, lod):
    """Les surfaces tournées vers le haut couvrent tout le polygone, une seule fois."""
    need(f"{epoch}.npz")
    p = np.asarray(built(ground, PILOTE, epoch, lod).arrays()["P"], "f8").reshape(-1, 3, 3)
    assert np.isfinite(p).all()
    a = areas(p)
    up = a[:, 2] > 0.2 * np.linalg.norm(a, axis=1)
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


def test_reproductible():
    need("2026.npz")
    a, b = (built(ground, PILOTE, "2026").arrays() for _ in range(2))
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["UV"], b["UV"])
