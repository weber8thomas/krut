"""Export d'un îlot : coordonnées de texture ramenées près de zéro sans rien changer à l'image."""
import numpy as np

import assemble


def test_near_zero_deplace_d_un_bloc_et_d_un_nombre_entier_de_motifs():
    size = assemble.tile_sizes()["tuile_ancienne"]
    P = np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 1]], [[0, 0, 0], [1, 0, 1], [0, 0, 1]]], "f8")
    far = P[..., [0, 2]] + [0.3, 1117.0]
    uv = np.concatenate([far, far, P[..., [0, 2]]])
    a = dict(P=np.concatenate([P, P + 50, P + 90]), UV=uv, M=np.array(["tuile_ancienne"] * 6), B=np.array([1, 1, 0, 0, 1, 1]))
    out = assemble.near_zero(a)
    move = (uv - out) / size
    assert np.allclose(move, np.round(move), atol=1e-6)
    assert abs(out[:2]).max() < 70 and np.allclose(move[0], move[1][0])  # les deux triangles joints bougent ensemble
    assert np.array_equal(out[2:], uv[2:])  # sol et coordonnées déjà proches : intacts
