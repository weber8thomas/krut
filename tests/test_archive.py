"""Champ des photos d'archives : ce qui se voit sur la photo doit entrer dans le rendu comparé."""
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "pipeline")]

import archive  # noqa: E402
import pose  # noqa: E402


@pytest.mark.parametrize("cx", [0.0, 1347.0, -600.0])
def test_champ_d_une_photo_recadree(cx):
    """Un point à 80 m, vu au bord gauche, au milieu ou au bord droit de l'image, est dans le champ ; un point loin hors de l'image n'y est pas."""
    w, h = 1500, 1000
    c = {**dict.fromkeys(pose.KEYS, 0.0), "x": 10.0, "y": -20.0, "z": 3.0, "heading": 99.0, "fov": 16.0, "cx": cx}
    see = archive.cone(c, w)
    at = lambda u: np.array([c["x"], c["y"]]) + 80 * pose.ray(c, (u, h / 2), (w, h))[:2]
    assert all(see.contains(Point(at(u))) for u in (1, w / 2, w - 1))
    assert not see.contains(Point(at(-2.0 * w))) and not see.contains(Point(at(3.0 * w)))
