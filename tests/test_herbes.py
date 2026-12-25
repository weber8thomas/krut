"""Herbes folles : budget, placement, raccord entre îlots."""
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
from krut import ground, herbes, trees  # noqa: E402
from krut.mesh import Mesh  # noqa: E402

ZONE = box(-15, 95, 45, 155)  # terrain derrière le 2 place de Zurich, et la rue
if not (herbes.WORK / "1932.npz").exists() or not (herbes.WORK / "arbres.npz").exists():
    pytest.skip("sols non calculés", allow_module_level=True)


@pytest.fixture(scope="module")
def pres():
    return herbes.plantes(ZONE, "1932")


def pose(T, monkeypatch):
    m = Mesh()
    with monkeypatch.context() as c:
        c.setattr(herbes, "plantes", lambda *_: T)
        herbes.build(m, ZONE, "1932")
    return m


def test_triangles_annonces(pres, monkeypatch):
    """Le budget compte les triangles d'avance : chaque sorte de plante en a exactement le nombre annoncé."""
    for i, n in enumerate(herbes.TRIS):
        T = pres[pres[:, 2] == i][:5]
        assert len(T) and pose(T, monkeypatch).ntris == n * len(T)


@pytest.mark.parametrize("epoch", ("1932", "2026"))
def test_budget(epoch):
    """300 triangles au plus pour 10 m², où que l'on regarde."""
    T = herbes.plantes(ZONE, epoch)
    c = np.floor(T[:, :2] / herbes.MAILLE).astype(int)
    _, k = np.unique(c, axis=0, return_inverse=True)
    assert np.bincount(k.ravel(), herbes.TRIS[T[:, 2].astype(int)]).max() <= 300


def test_premier_niveau_seulement():
    for lod in (1, 2):
        m = Mesh()
        assert herbes.build(m, ZONE, "1932", lod).ntris == 0


def test_raccord_entre_ilots(pres):
    """Deux îlots voisins posent chacun leur part des mêmes plantes, une seule fois."""
    x0, y0, x1, y1 = ZONE.bounds
    deux = np.vstack([herbes.plantes(box(x0, y0, 7.3, y1), "1932"), herbes.plantes(box(7.3, y0, x1, y1), "1932")])
    tri = lambda T: T[np.lexsort(T[:, :2].T)]  # noqa: E731
    assert np.array_equal(tri(deux), tri(pres))


def test_ni_mur_ni_chaussee_ni_eau(pres):
    att = ground.plan("1932").lod(0)[2]
    cls = att["cls"][pres[:, 7].astype(int)]
    assert set(cls) <= set(herbes.CLASSE)
    assert not len(herbes.murs("1932")[1].query(shapely.points(pres[:, :2]), predicate="within")[0])


def test_au_pied_des_murs(pres):
    """Le mètre de sol le long du 2 place de Zurich en porte, pas seulement le milieu du terrain."""
    mur = shapely.LineString([(14, 144), (-0.5, 154.2)])
    assert 5 < (shapely.distance(shapely.points(pres[:, :2]), mur) < 0.15).sum() < 60


def test_le_sol_decide(pres, monkeypatch):
    """L'attribut `herbe` d'une face corrige la densité : 0 l'éteint, 2 la double à peu près."""
    att = ground.plan("1932").lod(0)[2]
    vert = np.isin(att["mat"], ("herbe", "terre_herbe"))  # la zone est en terre et herbe depuis les relevés de 1932
    pre = lambda T: vert[T[:, 7].astype(int)].sum()  # noqa: E731
    assert pre(pres) > 100
    for k, bas, haut in ((0.0, 0, 0), (2.0, 1.4, 2.1)):
        with monkeypatch.context() as c:
            c.setitem(att, "herbe", np.where(vert, k, 1.0))
            assert bas <= pre(herbes.plantes(ZONE, "1932")) / pre(pres) <= haut


def test_brins(pres, monkeypatch):
    """Matière `feuillage`, normales vers le ciel et du côté visible, pied au sol, moins de cinquante centimètres de haut."""
    a = pose(pres[:400], monkeypatch).arrays()
    assert set(a["M"]) == {"feuillage"} and not a["LM"].any()
    assert (a["N"][..., 2] > 0.5).all() and np.allclose(np.linalg.norm(a["N"], axis=-1), 1, atol=0.01)
    n = np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0])
    assert (np.einsum("ij,ij->i", n, a["N"].mean(1)) > 0).mean() > 0.9
    z = a["P"][..., 2] - ground.ground_z(a["P"][..., 0].ravel(), a["P"][..., 1].ravel(), "1932").reshape(a["P"].shape[:2])
    assert z.min() > -0.12 and np.quantile(z, 0.99) < 0.5
    assert 0 <= a["C"].min() and a["C"].max() <= 1


def test_foliole_pleine():
    """Les brins prennent leur couleur sur une foliole : un trou de l'atlas à cet endroit les ferait disparaître."""
    im = np.asarray(Image.open(ROOT / "assets" / "textures" / "feuillage_albedo.webp"))
    n, (u0, v0, u1, v1) = len(im), np.array(herbes.FOLIOLE) / trees.TILE
    a = im[round((1 - v1) * n):round((1 - v0) * n), round(u0 * n):round(u1 * n), 3]
    assert (a > 230).mean() > 0.97
