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
    def seen(sheets):
        monkeypatch.setattr(assemble, "vanished", lambda: sheets)
        assemble.gone.cache_clear()
        return {b for b, _, _ in assemble.present("B104", 1932)}

    assert "D111" in seen([])
    after = seen([dict(id="H9999", block="B104", replaces=["D111"], states=[{"from": None, "to": 1944}])])
    monkeypatch.undo()
    assemble.gone.cache_clear()
    assert "D111" not in after and "H9999" in after


def test_autour_d_un_monument_les_voisins_restent_simples():
    """La cathédrale sort au niveau fin sans entraîner tout son îlot, qui n'a aucune façade relevée."""
    assert not assemble.fine("B061", 1932)
    n = {}
    for lod in (0, 2):
        m, table = assemble.compose("B061", "1932", lod, ground=False)
        a, k = m.arrays(), next(i for i, x in enumerate(table) if x and x["id"] == "2B820276")
        n[lod] = int((a["B"] == k).sum()), int((a["B"] != k).sum())
    assert n[0][0] > 10 * n[2][0] and n[0][1] == n[2][1]


def test_un_ilot_lourd_se_partage_sans_couper_une_maison():
    """Le quai des Bateliers sort en deux fichiers : mêmes parts à tous les niveaux, sol dans la première, moitiés comparables."""
    table = [None] + [dict(id=b) for b, _, _ in assemble.present("B097", 1932)]
    k = assemble.shares("B097", "1932", table)
    assert len(k) == len(table) and set(k) == {0, 1} and k[0] == 0
    n = {b: sum(len(f.get("openings") or ()) for f in st.get("facades") or ()) for b, _, st in assemble.present("B097", 1932)}
    w = [sum(n[t["id"]] + 4 for t, p in zip(table[1:], k[1:]) if p == i) for i in (0, 1)]
    assert 0.35 < w[0] / sum(w) < 0.65
    other = [None] + [dict(id=b) for b, _, _ in assemble.present("B100", 1932)]
    assert not assemble.shares("B100", "1932", other).any()
    assert [assemble.named("B097", i) for i in (0, 1)] == ["B097", "B097p1"]


def test_maison_neuve_sans_pvc():
    """54 rue de la Krutenau, bâtie en 1932 : son état d'époque ne garde pas les fenêtres de plastique ni les enseignes de 2026."""
    import assemble as AS

    st = next(s for b, _, s in AS.present("B092", 1932) if b == "2B813044")
    assert not AS.genuine(st, 1932) and AS.genuine(st, 1978)
    old = AS.age(st, "2B813044", 1932)
    assert AS.genuine(old, 1932)


def test_partage_des_rues():
    """Chaque îlot reçoit un sol d'un seul tenant, sans trou ni recouvrement ; les rues qui bordent le quartier vont à ses îlots."""
    import assemble as AS
    import shapely

    c = AS.cells()
    assert set(c.geom_type) == {"Polygon"}
    assert abs(c.area.sum() - shapely.unary_union(list(c.geometry)).area) < 1
    who = lambda x, y: next(k for k in c.index if c.geometry[k].contains(shapely.Point(x, y)))
    assert c.detail[who(440, 232)]  # arbres de la rue du Général-Zimmer
