"""Arbres : couleur du houppier."""
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from krut import trees  # noqa: E402
from krut.mesh import Mesh  # noqa: E402


def houppier(name, lod, k=0):
    a = trees.variant(name, k, lod).arrays()
    f = a["M"] == "feuillage"
    return a["P"][f], a["UV"][f], a["T"][f]


@pytest.mark.parametrize("lod", (0, 1))
@pytest.mark.parametrize("name", ("platane", "tilleul", "marronnier", "sophora"))
def test_dessous_du_houppier_plus_clair(name, lod):
    """Vu de la rue, le bas du houppier virait au noir : ses feuilles sont un peu plus claires que celles du haut, sans changer de couleur."""
    P, _, T = houppier(name, lod)
    z = P[..., 2].mean(1)
    bas, haut = (T[q].reshape(-1, T.shape[-1])[:, :3].mean(0) for q in (z < np.quantile(z, 0.15), z > np.quantile(z, 0.6)))
    assert (bas / haut > 1.04).all() and (bas / haut < 1.25).all()
    assert np.ptp(bas / haut) < 0.06
    assert T.max() <= 1


def test_buisson():
    """Un buisson reste dans son emprise, touche le sol, ne descend pas dessous et s'allège avec la distance."""
    n = []
    for lod in (0, 1, 2):
        m = Mesh()
        trees.bush(m, shapely.LineString([(0, 0), (1.5, 0)]), 1.1, 1.7, lambda c: np.full(len(c), 2.0), 5, lod)
        a = m.arrays()
        p = a["P"].reshape(-1, 3)
        n.append(len(a["P"]))
        if lod == 0:
            assert 1.6 < p[:, 2].min() < 2.1 and 3.2 < p[:, 2].max() < 4.1
            assert -0.9 < p[:, 0].min() and p[:, 0].max() < 2.4 and np.abs(p[:, 1]).max() < 1.2
        assert np.isfinite(p).all() and set(a["M"]) == {"feuillage", "herbe"}
    assert n[0] > 2 * n[1] > 4 * n[2]
