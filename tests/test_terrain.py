"""Sol au pied des murs : les étages partent de la rue, pas du pied enterré des volumes."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "pipeline")]

from krut import param, roof, terrain  # noqa: E402
from krut.mesh import Mesh  # noqa: E402

RECT = [[0, 0], [12, 0], [12, 8], [0, 8]]


@pytest.fixture
def street(monkeypatch):
    """Rue à 3 m devant le mur sud, cour à 1 m derrière ; le volume descend à 0."""
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: np.where(np.asarray(xy)[:, 1] < 4, 3.0, 1.0))


def test_bas_du_mur(street):
    assert terrain.wall_base("1932", (0, 0), (12, 0), 0.0) == 3.0
    assert terrain.wall_base("1932", (12, 8), (0, 8), 0.0) == 1.0
    assert terrain.wall_base("1932", (12, 8), (0, 8), 2.0) == 2.0  # jamais sous le pied du volume


def test_sans_sol_connu(monkeypatch):
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: np.full(len(xy), np.nan))
    assert terrain.wall_base("1932", (0, 0), (12, 0), 0.7) == 0.7


@pytest.mark.parametrize("ruine", [False, True])
def test_aucune_fenetre_enterree(street, monkeypatch, ruine):
    """Les fenêtres supposées d'un volume enterré partent du sol devant chaque mur."""
    seen, plan = [], roof.plan_openings
    monkeypatch.setattr(roof, "plan_openings", lambda V, L, z0, *a: seen.append((z0, plan(V, L, z0, *a))) or seen[-1][1])
    m = Mesh()
    m.bati, m.epoch = 1, "1932"
    mass = dict(type="param", footprint=RECT, ground=0.0, eaves=12.0, ridge=15.0, roof="deux_pans", **({"ruin": True} if ruine else {}))
    param.build(m, dict(mass=mass, facades=[], roof=dict(chimneys=[])), 1, ())
    assert {z for z, _ in seen} == {1.0, 3.0}
    assert sum(len(ops) for _, ops in seen) > 4
    assert all(o[1] >= z0 for z0, ops in seen for o in ops)
