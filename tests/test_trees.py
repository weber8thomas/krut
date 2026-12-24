"""Arbres : couleur du houppier."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from krut import trees  # noqa: E402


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
