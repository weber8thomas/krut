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


def test_une_fiche_detaillee_remplace_le_volume_simple(monkeypatch):
    before = {b for b, _, _ in assemble.present("B104", 1932)}
    assert "D111" in before
    monkeypatch.setattr(assemble, "vanished", lambda: [dict(id="H9999", block="B104", replaces=["D111"], states=[dict([("from", None), ("to", 1944)])])])
    assemble.gone.cache_clear()
    after = {b for b, _, _ in assemble.present("B104", 1932)}
    assemble.gone.cache_clear()
    assert "D111" not in after and "H9999" in after
