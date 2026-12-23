import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
from krut.mesh import Frame, Mesh  # noqa: E402


def outward(m, center):
    a = m.arrays()
    c = a["P"].mean(1) - center
    return (np.einsum("ij,ij->i", c, a["N"][:, 0]) > 0).all()


def volume(m):
    p = m.arrays()["P"]
    return np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6


def test_box_faces_outward():
    m = Mesh()
    m.box((0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4), "enduit", "#ffffff")
    assert m.ntris == 12 and outward(m, np.array([1, 1.5, 2])) and np.isclose(volume(m), 24)


def test_frame_box_sticks_out_towards_street():
    f, m = Frame((0, 0), (10, 0)), Mesh()  # anneau direct : la rue est au sud
    assert np.allclose(f.n, (0, -1, 0))
    f.box(m, 2, 1, 3, 2, 0.0, 0.5, "gres", "#ccaa99")
    p = m.arrays()["P"].reshape(-1, 3)
    assert np.allclose(p.min(0), (2, -0.5, 1)) and np.allclose(p.max(0), (5, 0, 3)) and m.ntris == 10
    assert outward(m, np.array([3.5, -0.1, 2]))


def test_poly_with_hole_area():
    m = Mesh()
    m.poly([(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)], "enduit", "#fff000",
           holes=[[(1, 0, 1), (2, 0, 1), (2, 0, 2), (1, 0, 2)]])
    p = m.arrays()["P"]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert np.isclose(np.linalg.norm(c, axis=1).sum() / 2, 11) and (c[:, 1] < 0).all()


def test_sweep_closed_ring_faces_outward():
    m = Mesh()
    m.sweep([(0, 0, 5), (4, 0, 5), (4, 4, 5), (0, 4, 5)], [(0, 0), (0.3, 0.1), (0.3, 0.4), (0, 0.5)], "gres", "#ccaa99", closed=True)
    a = m.arrays()
    c = a["P"].mean(1)[:, :2] - 2
    assert (np.einsum("ij,ij->i", c, a["N"][:, 0, :2]) > 0).all()
