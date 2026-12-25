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


def test_teinte_par_sommet():
    """Une teinte unie ne change rien ; une teinte par sommet suit le lot, à côté de lots à teinte unie."""
    p = np.array([[[0, 0, 0], [4, 0, 0], [0, 0, 4]]], "f8")
    fade = np.array([[[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5]]], "f8")
    m = Mesh()
    m.tris(p, p[..., [0, 2]], "gres", "#336699")
    a = m.arrays()
    assert "C" not in a and np.allclose(a["T"], np.array([[0x33, 0x66, 0x99]]) / 255) and a["UV"].shape == (1, 3, 2)
    m.tris(p, p[..., [0, 2]], "gres", fade)
    m.UV.append(p[..., [0, 2]])  # certains modules ajoutent leurs lots à la main, UV à deux colonnes
    m.P.append(p)
    m.M.append("gres")
    for v in (m.N, m.T, m.LM, m.B):
        v.append(v[0])
    b = m.arrays()
    assert b["UV"].shape == (3, 3, 2) and all(np.array_equal(a[k][0], b[k][0]) for k in a)
    assert np.allclose(b["C"][0], a["T"][0]) and np.allclose(b["C"][1], fade[0]) and np.allclose(b["C"][2], a["T"][0]) and np.allclose(b["T"][1], 0.5)


def test_fondu_garde_apres_decoupe():
    """Une découpe interpole la teinte, et le nettoyage de l'assemblage filtre C comme le reste."""
    from krut import ancien
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from assemble import clean
    p = np.array([[[0, 0, 0], [4, 0, 0], [0, 0, 4]]], "f8")
    m = Mesh()
    m.tris(p, p[..., [0, 2]], "gres_taille", np.repeat(p[..., :1] / 4, 3, -1))  # teinte = x / 4
    m.tris(p + [0, 1, 0], p[..., [0, 2]], "gres_taille", "#808080")
    ancien.even(m, 0)
    A = np.concatenate([np.concatenate(m.P), np.concatenate(m.N), np.concatenate(m.UV)], -1)
    A, own = ancien.slice_at(A, np.arange(len(A)), 0, 1.3)[:2]
    m.P, m.N, m.UV = [A[..., :3]], [A[..., 3:6]], [A[..., 6:]]
    m.T, m.LM, m.B, m.M = [np.concatenate(m.T)[own]], [np.concatenate(m.LM)[own]], [np.concatenate(m.B)[own]], ["gres_taille"] * len(A)
    a = m.arrays()
    on = np.abs(a["P"][:, 0, 1]) < 1e-9
    assert len(A) > 2 and np.isclose(a["P"][on][..., 0], 1.3).any() and np.allclose(a["C"][on][..., 0], a["P"][on][..., 0] / 4)
    assert np.allclose(a["C"][~on], 0x80 / 255)
    a["P"][0, 0, 0] = np.nan
    c = clean(a, "essai")
    assert len(c["C"]) == len(c["P"]) == len(A) - 1 and np.array_equal(c["C"], a["C"][1:])
