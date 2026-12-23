"""Toits et masses de la maquette : coques synthétiques, façades couvertes, gouttières, lucarnes."""
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "pipeline")]

from krut import dormers, roof  # noqa: E402
from krut.mesh import Mesh  # noqa: E402


def shell(w=12.0, d=8.0, eave=7.0, ridge=11.0, ground=2.0, o=(0, 0)):
    """Maison à deux pans, faîtage est-ouest, au format de pipeline/shell.py."""
    x, y = o
    V, F = [], []

    def face(*p):
        F.append(np.arange(len(V), len(V) + len(p)))
        V.extend((q[0] + x, q[1] + y, q[2]) for q in p)
    g, e, r, m = ground, eave, ridge, d / 2
    face((0, 0, e), (w, 0, e), (w, m, r), (0, m, r))
    face((w, d, e), (0, d, e), (0, m, r), (w, m, r))
    face((0, 0, g), (w, 0, g), (w, 0, e), (0, 0, e))
    face((w, d, g), (0, d, g), (0, d, e), (w, d, e))
    face((w, 0, g), (w, d, g), (w, d, e), (w, m, r), (w, 0, e))
    face((0, d, g), (0, 0, g), (0, 0, e), (0, m, r), (0, d, e))
    return dict(id="essai", v=np.array(V, "f8"), faces=F, ground=ground)


def facade(a, b, z1=7.0, **k):
    return dict(a=a, b=b, z0=2.0, z1=z1, wall=dict(material="enduit_lisse", color="#d9c9a8"), **k)


def build(sh=None, st=None, lod=0, **k):
    m = Mesh()
    r = roof.build(m, sh or shell(), st or {}, lod, **k)
    return m.arrays(), r, m


def tri_area(P):
    return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2


def on_plane(a, axis, v):
    P = a["P"][a["LM"]]
    return P[(np.abs(P[..., axis] - v) < 0.02).all(1)]


@pytest.mark.parametrize("lod", [0, 1, 2])
def test_sans_nan(lod):
    a, r, m = build(lod=lod)
    assert all(np.isfinite(a[k]).all() for k in ("P", "N", "UV"))
    assert len(r.planes) == 2 and r.ground == 2.0
    if lod == 2:
        assert m.ntris <= 150


def test_couverture_complete_et_vers_le_haut():
    a, _, _ = build(st=dict(roof=dict(material="tuile_plate", color="#9a5a44")))
    s = (np.array(a["M"]) == "tuile_plate") & a["LM"]
    P = a["P"][s]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert (n[:, 2] > -1e-9).all()
    assert n[:, 2].sum() / 2 > 12 * 8  # emprise et débords


def test_debords_et_gouttieres():
    a, _, _ = build(st=dict(roof=dict(gutter=True)))
    P = a["P"].reshape(-1, 3)
    assert 0.25 < -P[:, 1].min() < 0.75
    sans, _, _ = build(st=dict(roof=dict(gutter=False)))
    zinc = lambda v: (np.array(v["M"]) == "zinc").sum()
    assert zinc(a) > zinc(sans)


def test_facade_couverte_sans_mur():
    full, _, _ = build()
    a, _, _ = build(st=dict(facades=[facade([0, 0], [12, 0])]))
    assert tri_area(on_plane(full, 1, 0.0)).sum() > 30
    assert tri_area(on_plane(a, 1, 0.0)).sum() < 0.6
    assert tri_area(on_plane(a, 0, 12.0)).sum() > 30  # le pignon reste


def test_facade_partielle():
    a, _, _ = build(st=dict(facades=[facade([0, 0], [6, 0], z1=5.0)]))
    P = on_plane(a, 1, 0.0)
    c = P.mean(1)
    assert tri_area(P[(c[:, 0] < 6) & (c[:, 2] < 4.9)]).sum() < 0.5
    assert tri_area(P).sum() > 6 * 2 + 25


def test_facade_en_retrait_fermee():
    """Mur reculé de 0,8 m : ni mur à l'alignement, ni jour sous le toit."""
    f = facade([0, 0], [12, 0], setback=0.8)
    a, _, _ = build(st=dict(facades=[f]))
    assert tri_area(on_plane(a, 1, 0.0)).sum() < 0.6
    P = a["P"]
    flat = (np.abs(P[..., 2] - 7.0) < 0.02).all(1) & (P[..., 1] < 0.81).all(1) & (P[..., 1] > -0.01).all(1)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert (n[flat][:, 2] < 0).all() and tri_area(P[flat]).sum() == pytest.approx(12 * 0.8, rel=0.1)


def test_pignon_en_ligne_brisee():
    top = [[0, 7], [4, 11], [8, 7]]
    a, _, _ = build(st=dict(facades=[facade([12, 0], [12, 8], z1=11.0, top=top)]))
    assert tri_area(on_plane(a, 0, 12.0)).sum() < 1.0
    b, _, _ = build(st=dict(facades=[facade([12, 0], [12, 8], z1=7.0)]))
    assert tri_area(on_plane(b, 0, 12.0)).sum() == pytest.approx(16, abs=1.5)


def test_lucarne_relevee_sans_doublon():
    x = dict(kind="lucarne", u=4, z=7.7, w=1.2, h=1.2, d=-0.4, toit="rampant", couverture="zinc", color="#6c7780")
    st = dict(facades=[facade([0, 0], [12, 0], extras=[x, dict(x)])])
    _, r, _ = build(st=st)
    assert len(r.dormers) == 1
    d = r.dormers[0]
    assert d["kind"] == "appentis" and d["mat"] == "zinc" and abs(d["o"][0] - 4) < 0.05
    assert d["base"] < d["eave"] <= 9.2


def test_lucarne_du_lidar_completee():
    """Une lucarne déjà mesurée reçoit la forme et les couleurs du relevé, sans en créer une seconde."""
    r = roof.fit(shell(), lidar=False, cache=False)
    f = [roof.Covered(facade([0, 0], [12, 0], extras=[dict(kind="lucarne", u=4, z=7.8, w=1.2, h=1.1, d=-0.4, toit="batiere", color="#112233")]))]
    first = dormers.recorded(r, f)
    first.dormers[0].update(o=first.dormers[0]["o"] + np.array([0.25, 0.1]), front=None)
    again = dormers.recorded(first, f)
    assert len(again.dormers) == 1 and again.dormers[0]["front"] == "#112233"


def test_brisis_rendu_au_toit():
    """Égout relevé deux mètres sous le toit mesuré, lucarnes entre les deux : un pan raide les relie."""
    x = [dict(kind="lucarne", u=u, z=5.4, w=1.2, h=1.3, d=0, toit="rampant") for u in (3, 9)]
    st = dict(roof=dict(material="tuile_plate", brisis=dict(material="ardoise", color="#5d5f63")), facades=[facade([0, 0], [12, 0], z1=5.0, extras=x)])
    a, r, _ = build(st=st)
    assert r.info["brisis"] == 1 and len(r.dormers) == 2
    assert float(r.height(1.0, 0.01)) == pytest.approx(5.05, abs=0.12)
    assert "ardoise" in set(a["M"])


def test_voisin_ferme_le_mitoyen():
    s = shell()
    n = roof.fit(shell(o=(12, 0)), lidar=False, cache=False)
    a, _, _ = build(s)
    b, _, _ = build(s, context=[n])
    assert tri_area(on_plane(b, 0, 12.0)).sum() < 0.2 * tri_area(on_plane(a, 0, 12.0)).sum()


def test_ruine():
    a, _, _ = build(st=dict(ruin=True))
    assert not [x for x in set(a["M"]) if x.startswith("tuile")]
    assert a["P"][..., 2].max() < 10


def test_deterministe():
    a, b = build()[0], build()[0]
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["UV"], b["UV"])


def test_partition_et_enveloppe():
    q = roof.partition([(Polygon([(0, 0), (4, 0), (4, 3), (0, 3)]), 0), (Polygon([(4, 0), (8, 0), (8, 3), (4, 3)]), 1)])
    assert sum(g.area for g, _ in q) == pytest.approx(24)
    r = roof.Roof([roof.Plane(np.array([0, 0.5, 5.0]), "zinc", (0, 0, 0)), roof.Plane(np.array([0, 0.5, 5.0]), "zinc", (0, 0, 0))], q, 0.0)
    assert {e.other for e in roof.half_edges(r)} == {-1, 0, 1}
