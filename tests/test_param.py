"""Volumes paramétriques : toits, façades couvertes, ruines."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "pipeline")]

from krut import param, roof  # noqa: E402
from krut.mesh import Mesh  # noqa: E402

RECT = [[0, 0], [12, 0], [12, 8], [0, 8]]
ELL = [[0, 0], [14, 0], [14, 6], [7, 6], [7, 13], [0, 13]]
SKEW = [[0, 0], [11, -1.2], [13, 6.5], [6.5, 9], [-1, 7]]
NOTCH = [[0, 0], [10, 0.3], [10.2, 4], [9.4, 4.1], [9.6, 8], [0.2, 8.4]]
KINDS = ["deux_pans", "croupe", "mansarde", "appentis", "plat", "pavillon"]


def state(ring=RECT, kind="deux_pans", ridge=11.0, **k):
    return dict(mass=dict(type="param", footprint=ring, ground=2.0, eaves=7.0, roof=kind, **({"ridge": ridge} if ridge else {})), **k)


def wall(a, b, z1=7.0, **k):
    return dict(a=a, b=b, z0=2.0, z1=z1, wall=dict(material="enduit_lisse", color="#d9c9a8"), **k)


def arrays(st, lod=0, **k):
    m = Mesh()
    r = param.build(m, st, lod, **k)
    return m.arrays(), r, m


def finite(a):
    return all(np.isfinite(a[k]).all() for k in ("P", "N", "UV"))


@pytest.mark.parametrize("ring", [RECT, ELL, SKEW, NOTCH])
@pytest.mark.parametrize("kind", KINDS)
def test_toit_couvre_l_emprise(ring, kind):
    st = state(ring, kind)
    r = param.fit(st)
    U = Polygon(ring)
    assert sum(g.area for g, _ in r.cells) == pytest.approx(U.area, rel=0.01)
    x0, y0, x1, y1 = U.buffer(-0.3).bounds
    X, Y = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(y0, y1, 25))
    import shapely

    ok = shapely.contains_xy(U.buffer(-0.3), X, Y)
    z = r.height(X[ok], Y[ok])
    assert np.isfinite(z).all()
    assert z.min() > 6.4 and z.max() < 12.0
    for lod in (0, 1, 2):
        a, _, _ = arrays(st, lod)
        assert finite(a)


def test_faitage_et_egout():
    r = param.fit(state())
    assert np.nanmax(r.height(np.linspace(0.2, 11.8, 50), np.full(50, 4.0))) == pytest.approx(11.0, abs=0.05)
    assert float(r.height(6.0, 0.001)) == pytest.approx(7.0, abs=0.01)


def test_azimut_du_faitage():
    st = state([[0, 0], [9, 0], [9, 9], [0, 9]])
    st["mass"]["ridge_dir"] = 0  # nord-sud
    r = param.fit(st)
    assert float(r.height(4.5, 1.0)) == pytest.approx(11.0, abs=0.05)
    assert float(r.height(0.01, 4.5)) == pytest.approx(7.0, abs=0.05)


def test_croupe_descend_des_quatre_cotes():
    r = param.fit(state(kind="croupe"))
    for p in ((6, 0.01), (6, 7.99), (0.01, 4), (11.99, 4)):
        assert float(r.height(*p)) == pytest.approx(7.0, abs=0.05)


def test_noue_continue_sur_un_plan_en_l():
    r = param.fit(state(ELL, "croupe"))
    x = np.linspace(6.0, 8.0, 80)
    z = r.height(x, np.full(80, 5.0))
    assert np.abs(np.diff(z)).max() < 0.2


def test_couverture_vers_le_haut_et_uv_en_metres():
    a, r, _ = arrays(state(roof=dict(material="tuile_plate", color="#8d5f4a", chimneys=[])))
    s = (np.array(a["M"]) == "tuile_plate") & a["LM"]
    P, UV = a["P"][s], a["UV"][s]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    big = (np.linalg.norm(n, axis=1) > 0.02) & (P[..., 2].min(1) > 6.99)  # le débord, redressé en coyau, est à part
    assert (n[big, 2] > 0).all()
    e, f = np.linalg.norm(P[big, 1] - P[big, 0], axis=1), np.linalg.norm(UV[big, 1] - UV[big, 0], axis=1)
    assert np.allclose(e, f, rtol=0.03, atol=0.02)


def covered(a, y, x0, x1, z0, z1):
    """Aire des grandes faces verticales dans le plan y, entre x0..x1 et z0..z1."""
    P = a["P"][a["LM"]]
    c = P.mean(1)
    s = (np.abs(P[..., 1] - y) < 0.02).all(1) & (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 2] > z0) & (c[:, 2] < z1)
    return float(np.linalg.norm(np.cross(P[s, 1] - P[s, 0], P[s, 2] - P[s, 0]), axis=1).sum() / 2)


def test_mur_couvert_absent():
    st = state(roof=dict(chimneys=[]))
    full, _, _ = arrays(st)
    a, _, _ = arrays({**st, "facades": [wall([0, 0], [12, 0])]})
    assert covered(full, 0.0, 0, 12, 2, 7) > 30
    assert covered(a, 0.0, 0, 12, 2, 6.9) < 0.5


def test_facade_d_un_autre_volume_sans_effet():
    st = state(roof=dict(chimneys=[]))
    lucarne = dict(kind="lucarne", u=3, z=7.5, w=1.1, h=1.2, toit="batiere")
    a, r, _ = arrays({**st, "facades": [wall([20, 0], [30, 0], extras=[lucarne])]})
    b, _, _ = arrays(st)
    assert len(a["P"]) == len(b["P"])


def test_lucarne_relevee_posee_une_fois():
    x = [dict(kind="lucarne", u=u, z=7.8, w=1.1, h=1.2, d=-0.4, toit="batiere", baie=dict(w=0.7, h=0.9, leaves=2, rows=2, color="#e4dfd3")) for u in (3, 9)]
    st = state(facades=[wall([0, 0], [12, 0], extras=x)], roof=dict(chimneys=[]))
    _, r, _ = arrays(st)
    front = [d for d in r.dormers if d["up"][1] > 0.9]
    assert len(front) == 2 and all(d["kind"] == "batiere" for d in front)
    assert sorted(round(float(d["o"][0])) for d in front) == [3, 9]


def test_pignon_suit_la_ligne_brisee():
    top = [[0, 7], [4, 11], [8, 7]]
    st = state(roof=dict(chimneys=[]), facades=[wall([12, 0], [12, 8], z1=11.0, top=top)])
    a, _, _ = arrays(st)
    P = a["P"][a["LM"]]
    s = (np.abs(P[..., 0] - 12) < 0.02).all(1)
    area = np.linalg.norm(np.cross(P[s, 1] - P[s, 0], P[s, 2] - P[s, 0]), axis=1).sum() / 2
    assert area < 1.0
    low, _, _ = arrays({**st, "facades": [wall([12, 0], [12, 8], z1=11.0, top=[[0, 5], [8, 5]])]})
    P = low["P"][low["LM"]]
    s = (np.abs(P[..., 0] - 12) < 0.02).all(1)
    area = np.linalg.norm(np.cross(P[s, 1] - P[s, 0], P[s, 2] - P[s, 0]), axis=1).sum() / 2
    assert 28 < area < 36  # 16 m² de pignon et 16 m² entre 5 et 7 m


def test_ruine():
    st = {**state(), "ruin": True}
    a, r, m = arrays(st)
    assert finite(a) and not r.cells
    assert not {"tuile_plate", "tuile_mecanique", "ardoise"} & set(a["M"])
    P = a["P"].reshape(-1, 3)
    assert P[:, 2].max() < 7 + 3 and P[:, :2].min() > -0.2 and P[:, 0].max() < 12.2
    assert arrays(st, 2)[2].ntris < arrays(st, 0)[2].ntris / 4


def test_deterministe():
    for st in (state(SKEW, "mansarde"), {**state(ELL), "ruin": True}):
        a, b = arrays(st)[0], arrays(st)[0]
        assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["T"], b["T"])


def test_budget_lointain():
    for ring in (RECT, ELL, SKEW, NOTCH):
        for kind in KINDS:
            assert arrays(state(ring, kind), 2)[2].ntris <= 150


def test_voisins_d_epoque():
    a, b = state(), state([[12, 0], [20, 0], [20, 8], [12, 8]])
    near = roof.epoch_context([("a", a), ("b", b), ("c", state([[50, 0], [60, 0], [60, 8], [50, 8]]))])
    assert len(near("a")) == 1 and len(near("c")) == 0
    free, _, _ = arrays(a)
    stuck, _, _ = arrays(a, context=near("a"))
    side = lambda v: (np.abs(v["P"][v["LM"]][..., 0] - 12) < 0.02).all(1).sum()
    assert side(stuck) < side(free)
    assert math.isfinite(stuck["P"].sum())
