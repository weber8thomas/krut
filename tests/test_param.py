"""Volumes paramétriques : toits, façades couvertes, ruines."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely import Polygon, unary_union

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


# ---------------------------------------------------------------- volumes libres et vieux combles

def rays(a, O, D):
    """Premier triangle touché par chaque rayon : (distance, indice), inf si aucun."""
    P = a["P"]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    out = np.full(len(D), np.inf), np.full(len(D), -1)
    for i, (o, d) in enumerate(zip(O, D)):
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        with np.errstate(all="ignore"):
            f, s = 1 / det, o - P[:, 0]
            u, q = f * np.einsum("ij,ij->i", s, h), np.cross(s, e1)
            v, t = f * (q @ d), f * np.einsum("ij,ij->i", e2, q)
            t = np.where((np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4), t, np.inf)
        out[0][i], out[1][i] = t.min(), int(np.argmin(t))
    return out


def closed(a, inside, n=500, seed=1):
    """Du dedans, tout rayon montant ou horizontal bute sur l'envers d'une face : volume fermé, normales dehors."""
    D = np.random.default_rng(seed).normal(size=(n, 3))
    D[:, 2] = np.abs(D[:, 2]) * 0.8
    D /= np.linalg.norm(D, axis=1)[:, None]
    for o in inside:
        t, i = rays(a, np.repeat([o], n, 0), D)
        assert np.isfinite(t).all(), f"{(~np.isfinite(t)).sum()} rayons sortent depuis {o}"
        P = a["P"][i]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        assert (np.einsum("ij,ij->i", fn, D) > 0).all()
        assert (np.einsum("ij,ij->i", fn, a["N"][i].mean(1)) > 0).all()


# Toit à croupe d'un côté, pignon de planches de l'autre, sommets un peu irréguliers.
FREE = dict(type="libre", ground=2.0, faces=[
    dict(kind="toit", pts=[[0, 0, 7.0], [11, 0, 7.1], [11, 4, 11.2], [3.5, 4.1, 11.0]]),
    dict(kind="toit", pts=[[11, 8, 7.0], [0, 8, 6.9], [3.5, 4.1, 11.0], [11, 4, 11.2]]),
    dict(kind="toit", pts=[[0, 8, 6.9], [0, 0, 7.0], [3.5, 4.1, 11.0]], color="#7a4a38"),
    dict(kind="pignon", pts=[[11, 0, 7.1], [11, 8, 7.0], [11, 4, 11.2]], material="bardage_bois", color="#6b5a48")])


@pytest.mark.parametrize("lod", [0, 1, 2])
def test_masse_libre_fermee(lod):
    a, r, _ = arrays(dict(mass=FREE, roof=dict(chimneys=[])), lod)  # une souche pend, ouverte, sous les tuiles
    assert finite(a)
    assert sum(g.area for g, _ in r.cells) == pytest.approx(88, rel=0.01)
    closed(a, [(5, 4, 4), (9, 2, 7.5), (2, 5, 6)])
    assert float(r.height(10.99, 4.0)) == pytest.approx(11.2, abs=0.1)


def test_masse_libre_habillee_comme_les_autres():
    a, r, _ = arrays(dict(mass=FREE, roof=dict(chimneys=[dict(x=6, y=3.5, w=0.5, l=0.8, top=12.5)], dormers=[dict(x=6, y=6.5, w=1.0, h=1.0, toit="batiere")])))
    M = np.array(a["M"])
    P = a["P"]
    assert (M == "zinc").any() and (M == "brique").any() and "bardage_bois" in M  # gouttière, souche, pignon
    s = M == "bardage_bois"
    assert (np.abs(P[s][..., 0] - 11) < 0.02).all()
    area = np.linalg.norm(np.cross(P[s, 1] - P[s, 0], P[s, 2] - P[s, 0]), axis=1).sum() / 2
    assert area == pytest.approx(16.6, rel=0.05)
    assert len(r.dormers) == 1 and r.dormers[0]["kind"] == "batiere"
    assert (P[..., 2].max(1)[M == "brique"] > 12.0).any()


def test_masse_libre_facade_omise_et_pan_gauche():
    st = dict(mass=FREE, facades=[wall([0, 0], [11, 0])], roof=dict(chimneys=[]))
    a, _, _ = arrays(st)
    assert covered(a, 0.0, 0, 11, 2, 6.9) < 0.5
    f = [dict(kind="toit", pts=[[0, 0, 6], [8, 0, 6.6], [8, 5, 8], [0, 5, 9]])]  # quatre sommets hors d'un même plan
    a, r, _ = arrays(dict(mass=dict(type="libre", ground=2.0, faces=f), roof=dict(chimneys=[])))
    assert len(r.cells) == 2
    closed(a, [(4, 2.5, 4)])


def test_auvent_sous_le_toit():
    f = FREE["faces"] + [dict(kind="toit", pts=[[2, -1.5, 4.4], [6, -1.5, 4.4], [6, 0.1, 5.2], [2, 0.1, 5.2]]),
                         dict(kind="mur", pts=[[2, -1.2, 2], [6, -1.2, 2], [6, -1.2, 4.4], [2, -1.2, 4.4]], material="bois_peint")]
    a, r, _ = arrays(dict(mass={**FREE, "faces": f}, roof=dict(chimneys=[])))
    closed(a, [(5, 4, 4)])
    s = np.array(a["M"]) == "bois_peint"
    y = a["P"][s][..., 1]
    assert (np.abs(y + 1.2) < 0.01).all(1).any()


SAG = dict(fleche=0.25, fleche_egout=0.25)


@pytest.mark.parametrize("mass", [state()["mass"], FREE, state(ELL, "croupe")["mass"]])
@pytest.mark.parametrize("old", [SAG, dict(ondulation=0.05), dict(coyau=dict(h=0.6, pente=25)), dict(creux=0.5), dict(fleche=0.2, ondulation=0.03, creux=0.4, coyau=dict(h=0.5, pente=20)), dict(fleche=0.3), dict(fleche_egout=0.2)])
def test_vieux_comble_ferme(mass, old):
    for lod in (0, 1, 2):
        a, r, _ = arrays(dict(mass={**mass, **old}, roof=dict(chimneys=[], dormers=[])), lod)
        assert finite(a)
        closed(a, [(5, 4, 4), (3, 3, 6.0)], 250)
    # Vu du ciel, lucarnes et souches comprises : jamais l'envers d'une face, jamais un trou.
    a, r, _ = arrays(dict(mass={**mass, **old}))
    U = np.random.default_rng(3).uniform((0.1, 0.1), (10.9, 5.9), (300, 2))
    t, i = rays(a, np.c_[U, np.full(300, 40.0)], np.tile([0.0, 0.0, -1.0], (300, 1)))
    P = a["P"][i]
    assert (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2] > 0).all()
    assert (40 - t > 5.5).all()


def tops(a, x, y, mat="tuile_plate"):
    """Altitude de la couverture à l'aplomb d'un point."""
    s = (np.array(a["M"]) == mat) & a["LM"]
    t, _ = rays(dict(P=a["P"][s]), np.array([[x, y, 50.0]]), np.array([[0, 0, -1.0]]))
    return 50 - t[0]


def test_fleche_au_milieu_du_faitage_et_de_l_egout():
    a, _, _ = arrays(dict(mass={**state()["mass"], **SAG}, roof=dict(chimneys=[])))
    b, _, _ = arrays(state(roof=dict(chimneys=[])))
    for y in (0.02, 3.97):
        assert tops(b, 6, y) - tops(a, 6, y) == pytest.approx(0.25, abs=0.01)
        assert tops(b, 0.05, y) - tops(a, 0.05, y) == pytest.approx(0, abs=0.02)
    s = a["LM"] & (np.abs(a["P"][..., 1]) < 1e-6).all(1)
    v = a["P"][s].reshape(-1, 3)
    assert v[np.abs(v[:, 0] - 6) < 0.2][:, 2].max() == pytest.approx(6.75, abs=0.02)  # le mur suit
    low = lambda a: a["P"][..., 2].min()
    assert low(a) == pytest.approx(low(b), abs=1e-6)  # pas le pied


def test_fleche_suivie_par_lucarnes_et_facade():
    x = [dict(kind="lucarne", u=6, z=7.8, w=1.1, h=1.2, d=-0.4, toit="batiere")]
    f = wall([0, 0], [12, 0], extras=x)
    st = dict(mass=state()["mass"], facades=[f], roof=dict(chimneys=[]))
    _, r0, _ = arrays(st)
    a, r1, m = arrays({**st, "mass": {**st["mass"], **SAG}})
    d0, d1 = (next(d for d in r.dormers if d["up"][1] > 0.9) for r in (r0, r1))
    assert d0["base"] - d1["base"] == pytest.approx(0.25, abs=0.02)
    i0 = len(m.P)
    m.poly([(0, 0, 2), (12, 0, 2), (12, 0, 7), (0, 0, 7)], "enduit_lisse", "#ffffff")
    roof.follow(m, i0, [r1], [f])
    P = np.concatenate(m.P[i0:])
    z = P.reshape(-1, 3)
    mid = z[np.abs(z[:, 0] - 6) < 0.05]
    assert mid[:, 2].max() == pytest.approx(6.75, abs=0.02)
    assert z[:, 2].min() == 2.0


def test_coyau_et_creux():
    m0 = state()["mass"]
    base, _, _ = arrays(dict(mass=m0, roof=dict(chimneys=[])))
    coy, _, _ = arrays(dict(mass={**m0, "coyau": dict(h=0.6, pente=25)}, roof=dict(chimneys=[])))
    cre, _, _ = arrays(dict(mass={**m0, "creux": 0.5}, roof=dict(chimneys=[])))
    slope = lambda a, y: math.degrees(math.atan((tops(a, 6, y + 0.1) - tops(a, 6, y - 0.1)) / 0.2))
    assert slope(base, 0.5) == pytest.approx(45, abs=0.5)
    assert slope(coy, 0.5) == pytest.approx(25, abs=2)
    assert slope(coy, 3.0) > 48
    assert tops(cre, 6, 2.0) == pytest.approx(tops(base, 6, 2.0) - 0.5, abs=0.02)
    for a in (coy, cre):  # égout et faîtage gardent leurs altitudes
        assert tops(a, 6, 0.01) == pytest.approx(7.0, abs=0.03) and tops(a, 6, 3.99) == pytest.approx(11.0, abs=0.03)
    s = (np.array(cre["M"]) == "tuile_plate") & cre["LM"]
    n = cre["N"][s & (cre["P"][..., 1].mean(1) < 3.5) & (cre["P"][..., 1].mean(1) > 0.3)].reshape(-1, 3)
    assert n[:, 2].max() - n[:, 2].min() > 0.15  # normales lissées le long du creux


def test_couverture_ancienne():
    base = dict(mass=state()["mass"])
    new, _, _ = arrays({**base, "roof": dict(chimneys=[])})
    old, r, _ = arrays({**base, "roof": dict(gutter=False, chimneys=[dict(x=6, y=4, w=0.6, l=0.9, top=12.3, material="enduit_ancien", pots=0)], age=0.9, dormers=[dict(x=6, y=1.5, w=1.0, h=1.0)])})
    kinds = lambda a: set(np.array(a["M"]).tolist())
    assert "zinc" in kinds(new) and "zinc" not in kinds(old) and "tuile_plate" not in kinds(old)
    assert "tuile_ancienne" in kinds(old) and "bois_brut" in kinds(old)  # chevrons apparents
    assert finite(old) and len(old["P"]) < 14000
    s = np.array(old["M"]) == "tuile_ancienne"
    c = old["P"][s].mean(1)
    moss = np.array(old["T"])[s]
    green = moss[:, 1] / moss[:, 0] > 1.05 * np.median(moss[:, 1] / moss[:, 0])
    area = np.linalg.norm(np.cross(old["P"][s][:, 1] - old["P"][s][:, 0], old["P"][s][:, 2] - old["P"][s][:, 0]), axis=1) / 2
    assert area[green & (c[:, 1] > 4)].sum() > max(1.0, 3 * area[green & (c[:, 1] < 4)].sum())  # la mousse pousse au nord
    out = old["P"][s][..., 0].max() - 12
    assert 0.03 < out < 0.12  # rive de pignon en faible saillie
    for lod in (1, 2):
        assert len(arrays({**base, "roof": dict(age=0.9, chimneys=[])}, lod)[0]["P"]) < 1200


def test_rive_raide_sur_son_pan():
    """Sur un pan raide, la rive suit le pan jusqu'au mur ; seul l'angle de l'égout se redresse."""
    a, _, _ = arrays(dict(mass={**state(ridge=14.0)["mass"]}, roof=dict(chimneys=[], dormers=[])))
    s = np.array(a["M"]) == "tuile_plate"
    t, _ = rays(dict(P=a["P"][s]), np.array([[-0.1, 1.0, 50.0], [0.5, 1.0, 50.0]]), np.array([[0, 0, -1.0]] * 2))
    assert t[0] == pytest.approx(t[1], abs=0.01)


def test_faces_libres_tournees_vers_le_dehors():
    """Un clocheton de planches au milieu du toit, écrit dans n'importe quel sens."""
    c = np.array([[5, 3.5], [6, 3.5], [6, 4.5], [5, 4.5]])
    side = [[[*c[i], 10.0], [*c[(i + 1) % 4], 10.0], [*c[(i + 1) % 4], 12.0], [*c[i], 12.0]] for i in range(4)]
    tip = [[[*c[i], 12.0], [*c[(i + 1) % 4], 12.0], [5.5, 4, 13.5]] for i in range(4)]
    F = [dict(kind="mur", pts=p if i % 2 else p[::-1], material="bois_peint", color="#445566") for i, p in enumerate(side + tip)]
    girouette = dict(kind="mur", pts=[[5.5, 4, 13.6], [6.0, 4, 13.6], [6.0, 4, 13.9]], material="metal_peint")
    a, r, _ = arrays(dict(mass={**FREE, "faces": FREE["faces"] + F + [girouette]}, roof=dict(chimneys=[], dormers=[])))
    T = np.array(a["T"])
    s = (np.array(a["M"]) == "bois_peint") & (np.abs(T - np.array([0x44, 0x55, 0x66]) / 255) < 1e-6).all(1)
    P = a["P"][s]
    assert len(P) == 12
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert (np.einsum("ij,ij->i", n, P.mean(1) - [5.5, 4, 11.5]) > 0).all()
    assert (np.array(a["M"]) == "metal_peint").sum() == 2  # face isolée : un endroit et un envers


def test_egout_droit_sous_un_faitage_flechi():
    mass = state()["mass"]
    flat, r0, _ = arrays(dict(mass=mass, roof=dict(chimneys=[], dormers=[])))
    a, r, _ = arrays(dict(mass=mass, roof=dict(chimneys=[], dormers=[], fleche=0.3)))
    d = lambda y: float(r.info["souple"].height([6.0], [y])[0] - r0.height(np.array([6.0]), np.array([y]))[0])
    assert d(4.0) == pytest.approx(-0.3, abs=0.02) and d(0.02) == pytest.approx(0, abs=0.01) and -0.2 < d(2.0) < -0.1


def test_patine_et_couleur_de_la_fiche():
    mass = state()["mass"]
    sheet = lambda o: arrays(dict(mass=mass, roof=dict(chimneys=[], dormers=[], **o)))
    a, r, _ = sheet(dict(age=0.7))
    t = np.array(r.planes[0].tint)
    assert t[0] < 0.52 and t[0] / t[2] < 1.75  # brun-gris, plus d'orange
    b, q, _ = sheet(dict(age=0.7, color="#b0604a"))
    assert np.abs(np.array(q.planes[0].tint) - np.array([0xB0, 0x60, 0x4A]) / 255).max() < 0.07  # seule la mousse la nuance
    T = np.array(a["T"])[np.array(a["LM"]) & (np.array(a["M"]) == "tuile_ancienne")]
    assert len(np.unique(T.round(3), axis=0)) > 2  # reprises plus claires


@pytest.mark.parametrize("module", ["roof", "param", "dormers"])
def test_noms_uniques(module):
    """Une fonction qui en écrase une autre ne se voit qu'aux relevés sans cache."""
    import ast
    import pathlib

    tree = ast.parse((pathlib.Path(roof.__file__).parent / f"{module}.py").read_text())
    names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert len(names) == len(set(names))


def test_mur_arrondi_sans_mur_plein_dessous():
    """Les premières facettes d'un angle arrondi prolongent presque le mur voisin : aucun mur plein ne doit y rester."""
    import json
    from pathlib import Path

    from krut import param
    from krut.mesh import Mesh

    rec = json.loads((Path(__file__).parents[1] / "data" / "buildings" / "H0059.json").read_text())
    s = next(x for x in rec["states"] if x["to"] == 1937)
    m = Mesh()
    m.bati = 1
    param.build(m, s, 0, ())
    P = m.arrays()["P"]
    f = next(f for f in s["facades"] if f.get("arrondi"))
    a, b = np.array(f["a"]), np.array(f["b"])
    L = np.hypot(*(b - a))
    t = (b - a) / L
    c = P[..., :2].mean(1) - a
    q = c @ np.array([t[1], -t[0]])
    low = P[..., 2].min(1) < f["z1"] - 0.6
    assert not (low & (c @ t > 0) & (c @ t < L) & (abs(q) < f["arrondi"] + 0.15)).any()


# ---------------------------------------------------------------- réglages d'un toit ancien

FOLD = dict(type="libre", footprint=RECT, ground=2.0, faces=[  # coyau dessiné en deux pans, au sud
    dict(kind="toit", pts=[[0, 0, 7.0], [12, 0, 7.0], [12, 1, 7.4], [0, 1, 7.4]]), dict(kind="toit", pts=[[0, 1, 7.4], [12, 1, 7.4], [12, 4, 11.0], [0, 4, 11.0]]),
    dict(kind="toit", pts=[[12, 8, 7.0], [0, 8, 7.0], [0, 4, 11.0], [12, 4, 11.0]])])
GABLE = dict(type="libre", footprint=RECT, ground=2.0, faces=[
    dict(kind="toit", pts=[[0, 0, 7.0], [12, 0, 7.0], [12, 4, 11.0], [0, 4, 11.0]]), dict(kind="toit", pts=[[12, 8, 7.0], [0, 8, 7.0], [0, 4, 11.0], [12, 4, 11.0]])])


def zinc(a, y0, y1, z0, z1):
    c = a["P"].mean(1)
    return int(((np.array(a["M"]) == "zinc") & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1)).sum())


@pytest.mark.parametrize("age", [0, 0.8])
def test_pli_creux_sans_noue(age):
    """Le coyau dessiné en deux pans ne reçoit pas de zinc ; une vraie noue garde le sien."""
    a, _, _ = arrays(dict(mass=FOLD, roof=dict(age=age, chimneys=[], dormers=[])))
    assert zinc(a, 0.5, 1.5, 7.2, 7.8) == 0
    a, r, _ = arrays(state(ELL, "croupe", roof=dict(age=age, chimneys=[], dormers=[], gutter=False)))
    E = roof.half_edges(r)
    roof.classify(E, r, (), [])
    e = next(e for e in E if e.kind == "noue")
    c = a["P"][np.array(a["M"]) == "zinc"].reshape(-1, 3)
    assert (np.hypot(c[:, 0] - e.p[0], c[:, 1] - e.p[1]) < 0.02).any()


def test_pans_lisses():
    """Facettes d'une surface courbe : ni faîtière ni zinc entre elles, éclairage continu."""
    ys = np.linspace(0, 4, 5)
    z = lambda y: 7 + 4 * (1 - (1 - y / 4) ** 2)
    pan = lambda a, b, **k: dict(kind="toit", pts=[[0, a, z(a)], [12, a, z(a)], [12, b, z(b)], [0, b, z(b)]], **k)
    kinds = {}
    for on in (False, True):
        r = param.fit(dict(mass=dict(FOLD, faces=[pan(a, b, lisse=on) for a, b in zip(ys, ys[1:])]), roof=dict(chimneys=[])))
        E = roof.half_edges(r)
        roof.classify(E, r, (), [])
        kinds[on] = {e.kind for e in E if e.other >= 0}
    assert kinds[False] == {"bris"} and kinds[True] == {"joint"}
    a, _, _ = arrays(dict(mass=dict(FOLD, faces=[pan(p, q, lisse=True) for p, q in zip(ys, ys[1:])]), roof=dict(chimneys=[], gutter=False)))
    big = np.linalg.norm(np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0]), axis=1) > 2
    k = big[:, None] & (np.abs(a["P"][..., 1] - 1) < 1e-3) & (np.abs(a["P"][..., 2] - z(1)) < 1e-3) & (a["N"][..., 2] > 0.3)
    assert k.sum() >= 4 and np.ptp(a["N"][k], axis=0).max() < 1e-3


def brisis(**k):
    return state(kind="mansarde", ridge=12.0, roof=dict(chimneys=[], dormers=[], brisis=k))


def steep(r):
    return sorted({round(float(z), 2) for e in roof.half_edges(r) if e.other >= 0 and r.planes[r.cells[e.cell][1]].slope > 1.35 >= r.planes[r.cells[e.other][1]].slope for z in e.z})


def test_brisis_regle():
    assert steep(param.fit(brisis())) == [10.0]
    assert steep(param.fit(brisis(h=1.8))) == [8.8]
    low = lambda **k: arrays({**brisis(**k), "roof": {**brisis(**k)["roof"], "gutter": False}})[0]["P"]
    out = low(avance=0.6)
    assert out[..., 1].min() == pytest.approx(-0.6, abs=0.02)
    assert out[np.abs(out[..., 1] + 0.6) < 0.02][:, 2].max() == pytest.approx(7.0, abs=0.03)  # le pied reste à l'égout
    a, b = low(), low(debord=0.4)
    near = lambda P: P[(P[..., 2].min(1) > 9.5) & (P[..., 2].max(1) < 10.1)][..., 1].min()
    assert near(b) < near(a) - 0.05 and near(b) == pytest.approx(3.0 / 2.6 - 0.4, abs=0.06)


def test_forget_droit():
    zmin = lambda **k: arrays(dict(mass=GABLE, roof=dict(chimneys=[], gutter=False, **k)))[1:] and min(z for e in _edges(k) for z in e.zout)
    assert zmin() == pytest.approx(7 - 0.42 * 0.62, abs=0.01)
    assert zmin(forget="droit") == pytest.approx(7 - 0.42 * 1.0, abs=0.01)


def _edges(k):
    st = dict(mass=GABLE, roof=dict(chimneys=[], **k))
    r = param.fit(st)
    E = roof.half_edges(r)
    roof.classify(E, r, (), [])
    roof.Style(roof.wear(st), st["roof"]).fit(E)
    roof.eaves(E)
    return [e for e in E if e.kind == "egout"]


def test_debord_au_dela_d_une_corniche():
    f = wall([0, 0], [12, 0], cornice=dict(h=0.2, d=0.12, profile="simple"))
    y = lambda **k: arrays(dict(mass=GABLE, facades=[f], roof=dict(chimneys=[], gutter=False, **k)))[0]["P"][..., 1].min()
    assert y() == pytest.approx(-0.34, abs=0.02)
    assert y(debord=0.7) == pytest.approx(-0.7, abs=0.02)
    assert y(debord=0.05) == pytest.approx(-0.17, abs=0.02)  # jamais moins que la corniche


def test_pignon_en_retrait():
    """Loggia sous un toit libre : le mur recule, le toit garde son bord, et rien ne s'ouvre sur le ciel."""
    g = dict(kind="pignon", pts=[[12, 1, 8.0], [12, 7, 8.0], [12, 4, 11.0]], color="#ff0000", retrait=1.2)
    a, r, _ = arrays(dict(mass=dict(GABLE, faces=[*GABLE["faces"], g]), roof=dict(chimneys=[], gutter=False)))
    red = (a["T"][..., 0] > 0.9) & (a["T"][..., 1] < 0.05)
    x = a["P"][red][..., 0]
    assert x.min() == pytest.approx(10.8, abs=0.01)
    edge = on_edge(a, 12.0)
    assert edge[..., 2].max() < 8.05  # plus de mur au bord au-dessus du sol de la loggia
    n = a["N"][red].mean(1)
    back = np.ptp(x, axis=1) < 1e-3
    assert (n[back][:, 0] > 0.9).all() and (n[~back][:, 2] > 0.9).any()  # fond tourné vers la rue, sol vers le ciel


def on_edge(a, x, area=0.1):
    P = a["P"][np.array([m.startswith("enduit") for m in a["M"]])]
    P = P[(np.abs(P[..., 0] - x) < 0.01).all(1)]
    return P[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 2 * area]


def test_creux_suivi_par_le_pignon():
    a, r, _ = arrays(dict(mass=GABLE, roof=dict(chimneys=[], gutter=False, creux=0.6)))
    P = on_edge(a, 12.0, 0).reshape(-1, 3)
    for y in (1.0, 2.0, 3.0):
        assert P[np.abs(P[:, 1] - y) < 0.12][:, 2].max() == pytest.approx(float(r.info["souple"].height(11.99, y)), abs=0.12)
    assert float(r.info["souple"].height(11.99, 2.0)) < 8.5


def test_lucarne_sur_un_volume_ajoute():
    low = dict(type="param", footprint=[[0, 0], [12, 0], [12, 3], [0, 3]], ground=2.0, eaves=7.0, roof="plat")
    high = dict(type="param", footprint=[[0, 3], [12, 3], [12, 10], [0, 10]], ground=2.0, eaves=7.0, ridge=12.0, roof="deux_pans", ridge_dir=90)
    st = dict(mass=low, extra_masses=[high], roof=dict(chimneys=[], dormers=[]), facades=[wall([0, 0], [12, 0], extras=[dict(kind="lucarne", toit="batiere", u=6, z=8.2, w=1.2, h=1.1)])])
    m = Mesh()
    rs = [param.build(m, st)] + [param.build(m, {**st, "mass": x}) for x in st["extra_masses"]]
    assert [len(r.dormers) for r in rs] == [0, 1] and 3.5 < rs[1].dormers[0]["o"][1] < 5
    st = {**st, "mass": high, "extra_masses": [dict(high)], "facades": [wall([0, 3], [12, 3], extras=st["facades"][0]["extras"])]}
    m = Mesh()
    rs = [param.build(m, st)] + [param.build(m, {**st, "mass": x}) for x in st["extra_masses"]]
    assert [len(r.dormers) for r in rs] == [1, 0]  # jamais deux fois la même


def test_coyau_ne_descend_pas_les_lucarnes():
    """Les altitudes de la fiche tiennent sous un toit creusé : sans retrait écrit la lucarne recule, avec `d` son allège descend."""
    for d in (None, -0.3):
        f = [wall([0, 0], [12, 0], extras=[dict(kind="lucarne", toit="batiere", u=6, z=7.6, w=1.2, h=1.3, **({} if d is None else dict(d=d)))])]
        p, q = (arrays(state(ridge=12.0, facades=f, roof=dict(chimneys=[], dormers=[], **k)))[1].dormers[0] for k in ({}, dict(coyau=dict(h=0.6, pente=25))))
        assert q["eave"] == pytest.approx(p["eave"], abs=0.01) and q["ridge"] == pytest.approx(p["ridge"], abs=0.01)
        if d is None:
            assert q["base"] == pytest.approx(p["base"], abs=0.1) and q["o"][1] > p["o"][1] + 0.3
        else:
            assert q["base"] < p["base"] - 0.1 and q["o"][1] == pytest.approx(p["o"][1], abs=0.01)


# ---------------------------------------------------------------- toits hauts, volumes composés


def test_fronton_aplati():
    """`fronton` : hauteur du pignon de la lucarne, au-dessus de son égout ; elle passe avant `faite`."""
    f = lambda **k: [wall([0, 0], [12, 0], extras=[dict(kind="lucarne", toit="batiere", u=6, z=8.0, w=1.6, h=1.2, faite=10.2, **k)])]
    d, q = (arrays(state(ridge=13.0, facades=f(**k), roof=dict(chimneys=[], dormers=[])))[1].dormers[0] for k in ({}, dict(fronton=0.3)))
    assert d["ridge"] == pytest.approx(10.2, abs=0.01) and q["ridge"] - q["eave"] == pytest.approx(0.3, abs=0.01) and q["eave"] == pytest.approx(d["eave"], abs=0.01)
    r = arrays(state(ridge=13.0, roof=dict(chimneys=[], dormers=[dict(x=6, y=1.5, w=1.4, h=1.0, toit="batiere", fronton=0.25)])))[1]
    assert r.dormers[0]["ridge"] - r.dormers[0]["eave"] == pytest.approx(0.25, abs=0.01)


def test_appentis_arrete_sous_le_rang_du_dessus():
    """Deux rangs de lucarnes : la couverture de celle du bas ne traverse pas celle du haut."""
    from krut import dormers

    low, high = dict(kind="lucarne", toit="rampant", u=6, z=8.0, w=1.4, h=1.4), dict(kind="lucarne", toit="rampant", u=6.4, z=9.9, w=1.0, h=0.8)
    ends = {}
    for name, extras in (("seule", [low]), ("deux", [low, high])):
        _, r, _ = arrays(state(ridge=13.0, facades=[wall([0, 0], [12, 0], extras=extras)], roof=dict(chimneys=[], dormers=[])))
        d = min(r.dormers, key=lambda d: d["base"])
        ends[name] = d["o"][1] + max(dormers.outline(d, r.height)["ends"])
    assert len(r.dormers) == 2
    front = max(d["o"][1] for d in r.dormers)
    assert ends["seule"] > front + 0.1 and ends["deux"] < front + 0.06


def test_reglages_par_volume():
    """`comble` dans une masse : âge, coyau, couleur propres à ce volume."""
    a = dict(type="param", footprint=RECT, ground=2.0, eaves=7.0, ridge=11.0, roof="deux_pans")
    b = dict(a, footprint=[[20, 0], [32, 0], [32, 8], [20, 8]], comble=dict(age=0.9, coyau=dict(h=0.6, pente=25), color="#00ff00"))
    st = dict(mass=a, extra_masses=[b], roof=dict(chimneys=[], dormers=[], color="#8a5a44"))
    new, r, _ = arrays(st)
    old, q, _ = arrays({**st, "mass": b})
    assert {p.mat for p in r.planes} == {"tuile_plate"} and {p.mat for p in q.planes} == {"tuile_ancienne"}
    assert float(q.info["souple"].height(26, 1.0)) < 7.9 and "souple" not in r.info
    assert q.planes[0].tint[1] > 0.8 > r.planes[0].tint[1]


def test_acrotere_et_bandeau():
    flat = lambda **k: arrays(state(kind="plat", ridge=None, roof=dict(chimneys=[], **k)))[0]
    top = lambda a: a["P"][..., 2].max()
    base = flat()
    assert (np.array(base["M"]) == "zinc").any()
    assert not (np.array(flat(bandeau=False)["M"]) == "zinc").any()
    a = flat(acrotere=dict(h=0.5, color="#ff0000"))
    assert top(a) == pytest.approx(7.5, abs=0.12) and not (np.array(a["M"]) == "zinc").any()
    red = (a["T"][..., 0] > 0.9) & (a["T"][..., 1] < 0.05)
    P = a["P"][red]
    assert np.ptp(P[..., 0]) == pytest.approx(12, abs=0.15) and np.ptp(P[..., 1]) == pytest.approx(8, abs=0.15)  # couvertine sur tout le tour
    inner = a["P"][(np.abs(a["P"][..., 1] - 0.3) < 0.01).all(1)]
    assert len(inner) and inner[..., 2].max() > 7.4  # dos du muret


def test_ressaut_aveugle():
    """Mur écrit au ressaut d'une masse libre, ou volume aveugle : aucune fenêtre inventée."""
    step = [dict(kind="toit", pts=[[0, 0, 6.0], [6, 0, 6.0], [6, 8, 6.0], [0, 8, 6.0]], material="zinc"), dict(kind="toit", pts=[[6, 0, 9.5], [12, 0, 9.5], [12, 8, 9.5], [6, 8, 9.5]], material="zinc")]
    glass = lambda **m: tri(arrays(dict(mass=dict(type="libre", footprint=RECT, ground=2.0, **{"faces": step, **m}), roof=dict(chimneys=[])))[0], 6.0)

    def tri(a, x):
        k = np.array(a["M"]) == "verre"
        c = a["P"][k].mean(1)
        return int(((np.abs(c[:, 0] - x) < 0.3) & (np.abs(c[:, 1] - 4) < 3.6)).sum())
    assert glass() > 0
    assert glass(faces=[*step, dict(kind="mur", aveugle=True, pts=[[6, 0, 6.0], [6, 8, 6.0], [6, 8, 9.5], [6, 0, 9.5]])]) == 0
    a = arrays(dict(mass=dict(type="libre", footprint=RECT, ground=2.0, faces=step, aveugle=True), roof=dict(chimneys=[])))[0]
    assert not (np.array(a["M"]) == "verre").any()


def test_faitiere_coupee_au_changement_de_pente():
    """Arêtes alignées en plan, l'une de niveau et l'autre montante : la faîtière suit le toit, elle ne file pas tout droit."""
    pan = lambda *p: dict(kind="toit", pts=[list(q) for q in p])
    m = dict(type="libre", footprint=RECT, ground=2.0, faces=[
        pan((0, 0, 7), (6, 0, 7), (6, 4, 9), (0, 4, 9)), pan((6, 0, 7), (12, 0, 7), (12, 4, 11), (6, 4, 9)),
        pan((6, 8, 7), (0, 8, 7), (0, 4, 9), (6, 4, 9)), pan((12, 8, 7), (6, 8, 7), (6, 4, 9), (12, 4, 11))])
    a, r, _ = arrays(dict(mass=m, roof=dict(chimneys=[], gutter=False)))
    P = a["P"][np.array(a["M"]) == "enduit_lisse"].reshape(-1, 3)
    P = P[(np.abs(P[:, 1] - 4) < 0.15) & (P[:, 0] > 1) & (P[:, 0] < 5.5)]
    assert len(P) and P[:, 2].max() < 9.15


def test_gouttiere_d_une_croupe_ronde():
    """Une seule gouttière tourne autour d'une croupe en facettes."""
    h = np.linspace(-np.pi / 2, np.pi / 2, 21)
    rim = [(8 + 4 * np.cos(x), 4 + 4 * np.sin(x), 7.0) for x in h]
    top = (8.0, 4.0, 11.0)
    faces = [dict(kind="toit", pts=[list(map(float, q)) for q in (a, b, top)], lisse=True) for a, b in zip(rim, rim[1:])]
    faces += [dict(kind="toit", pts=[[0, 0, 7], [8, 0, 7], [8, 4, 11], [0, 4, 11]]), dict(kind="toit", pts=[[8, 8, 7], [0, 8, 7], [0, 4, 11], [8, 4, 11]])]
    a, r, _ = arrays(dict(mass=dict(type="libre", footprint=RECT, ground=2.0, faces=faces), roof=dict(chimneys=[])))
    P = a["P"][np.array(a["M"]) == "zinc"].reshape(-1, 3)
    P = P[(P[:, 0] > 8.5) & (P[:, 2] > 6)]
    w = np.arctan2(P[:, 1] - 4, P[:, 0] - 8)
    assert len(P) and np.diff(np.sort(np.r_[-1.4, w[np.abs(w) < 1.4], 1.4])).max() < 0.45  # aucun trou


def test_lucarne_triangulaire():
    """Petit triangle de métal : les versants s'arrêtent au nu de la façade, l'ogive est au milieu, l'épi porte son chapeau."""
    x = dict(kind="lucarne_triangulaire", u=6, z=8.5, w=0.8, h=0.55, couverture="zinc", couverture_color="#00ff00", color="#ff0000",
             baie=dict(w=0.32, h=0.3, color="#0000ff"), epi=dict(h=0.5, color="#ffff00", chapeau=0.2))
    a, r, _ = arrays(state(ridge=13.0, facades=[wall([0, 0], [12, 0], extras=[x])], roof=dict(chimneys=[], dormers=[])))
    of = lambda c: a["P"][(np.abs(a["T"] - np.array(c)).max(-1) < 0.02).reshape(len(a["P"]), -1).all(1)].reshape(-1, 3)
    green, red, blue, gold = of((0, 1, 0)), of((1, 0, 0)), of((0, 0, 1)), of((1, 1, 0))
    d = r.dormers[0]
    for P in (green, red):
        assert np.abs(P[:, 0] - 6).max() < 0.42 and P[:, 2].min() > d["base"] - 0.12  # ni aile ni pointe sous la façade
    assert np.ptp(red[:, 0]) == pytest.approx(0.8, abs=0.02)
    assert d["o"][1] - green[:, 1].min() < 0.06
    assert np.ptp(blue[:, 0]) == pytest.approx(0.32, abs=0.03) and np.ptp(blue[:, 2]) == pytest.approx(0.3, abs=0.03)
    top = blue[blue[:, 2] > blue[:, 2].max() - 0.01]
    assert np.ptp(top[:, 0]) < 0.01 and abs(top[0, 0] - 6) < 0.01  # pointe d'ogive
    assert np.ptp(gold[:, 0]) == pytest.approx(0.2, abs=0.02)
    # Ouverture trop grande pour le triangle : ramenée dedans.
    b = arrays(state(ridge=13.0, facades=[wall([0, 0], [12, 0], extras=[{**x, "baie": dict(w=0.7, h=0.6, color="#0000ff")}])], roof=dict(chimneys=[], dormers=[])))[0]
    P = b["P"][(np.abs(b["T"] - np.array((0, 0, 1))).max(-1) < 0.02).reshape(len(b["P"]), -1).all(1)].reshape(-1, 3)
    assert len(P) and ((P[:, 2] - d["eave"]) / (d["ridge"] - d["eave"]) + np.abs(P[:, 0] - 6) / 0.4).max() < 1


def test_vieux_toit_sans_fente():
    """Les morceaux d'un versant qui fléchit partagent leurs sommets : aucun ciel entre eux."""
    f = [wall([0, 0], [12, 0], extras=[dict(kind="lucarne", toit="batiere", u=u, z=8.6, w=1.2, h=1.0) for u in (3, 8)])]
    a = arrays(state(ridge=13.0, facades=f, roof=dict(chimneys=[], dormers=[], age=0.8, coyau=dict(h=0.5, pente=28), fleche=0.12)))[0]
    P = a["P"][np.array([str(x).startswith("tuile") for x in a["M"]])].astype(float)
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    P = P[(N[:, 2] > 0.06) & (np.abs(N[:, 0]) < 0.3 * N[:, 2])]  # le toit sans les versants des lucarnes
    V, gaps = np.unique(P.reshape(-1, 3).round(4), axis=0), []
    for p, q in ((t[i], t[i - 1]) for t in P for i in range(3)):
        s = (V[:, :2] - p[:2]) @ (q - p)[:2] / max(((q - p)[:2] ** 2).sum(), 1e-9)
        on = (np.linalg.norm(V[:, :2] - p[:2] - s[:, None] * (q - p)[:2], axis=1) < 0.001) & (s > 0.02) & (s < 0.98)
        gaps += np.abs(V[on, 2] - p[2] - s[on] * (q - p)[2]).tolist()
    assert len(P) > 20 and max([g for g in gaps if g < 0.05], default=0) < 0.001


def test_objet_ouvert_garde_son_sens():
    """Une plaque et ses chants, sans dos : le devant dessiné vers la rue reste visible, même quand un mur proche trompe le compte."""
    a, b, c, d = [0, -1.0, 3], [2, -1.0, 3], [2, -1.0, 4], [0, -1.0, 4]
    back = [[x, -0.9, z] for x, _, z in (a, b, c, d)]
    front = [a, b, c, d]
    sides = [[front[i], back[i], back[(i + 1) % 4], front[(i + 1) % 4]] for i in range(4)]
    toit = [[0, 0, 6.0], [4, 0, 6.0], [4, 4, 6.5], [0, 4, 6.5]]
    libres = lambda P, extra=(): param.libre({"type": "libre", "ground": 0.0, "faces": [
        {"kind": "toit", "pts": toit}, *({"kind": "mur", "pts": p, "aveugle": True} for p in [P, *sides, *extra])]}, {}, ()).info["libres"]
    devant = lambda L: any(f["n"][1] < -0.9 and np.allclose(f["pts"][:, 1], -1.0) for f in L)
    potence = [[0, -1.0, 4], [2, -1.0, 4], [2, -1.5, 3.2], [0, -1.5, 3.2]]  # auvent incliné qui touche la plaque et passe devant
    assert devant(libres(front))
    assert devant(libres(front, [potence]))
    shut = libres(front, [back])  # boîte fermée : chaque face une seule fois, vers le dehors
    assert len(shut) == 6
    assert all((f["pts"].mean(0) - np.array([1, -0.95, 3.5])) @ f["n"] > 0 for f in shut)


# ---------------------------------------------------------------- niveaux de loin


def bar(o, ex, ey, ez):
    """Six faces d'une boîte, tournées vers le dehors, en faces de masse libre."""
    o, ex, ey, ez = (np.array(v, float) for v in (o, ex, ey, ez))
    q = lambda p, u, v: dict(kind="mur", pts=[list(map(float, x)) for x in (p, p + u, p + u + v, p + v)])
    return [q(o, ez, ey), q(o + ex, ey, ez), q(o, ex, ez), q(o + ey, ez, ex), q(o, ey, ex), q(o + ez, ex, ey)]


def drawn(faces):
    """Faces écrites telles que `lighten` les reçoit."""
    return param.fit(dict(mass=dict(type="libre", footprint=RECT, ground=0.0, faces=faces), roof={})).info["libres"]


def test_pieces_ecrites_allegees_de_loin():
    """Planche de 4 cm : ses chants se referment, sans fente. Poteau de 5 cm : il garde ses quatre côtés. Miette sous le pixel : ôtée."""
    size = lambda F: sum(len(f["pts"]) - 2 for f in F)
    plank = roof.lighten(drawn(bar((0, 0, 0), (2, 0, 0), (0, 0.04, 0), (0, 0, 0.5))), 0.06)
    assert len(plank) == 2 and size(plank) == 4
    assert np.ptp(np.concatenate([f["pts"] for f in plank])[:, 1]) < 1e-6 and float(plank[0]["n"] @ plank[1]["n"]) < -0.99
    post = roof.lighten(drawn(bar((0, 0, 0), (0.05, 0, 0), (0, 0.05, 0), (0, 0, 2.5))), 0.06)
    P = np.concatenate([f["pts"] for f in post])
    assert np.allclose(np.ptp(P, axis=0), (0.05, 0.05, 2.5), atol=1e-6) and sum(abs(f["n"][2]) < 0.1 for f in post) == 4
    assert roof.lighten(drawn(bar((0, 0, 0), (0.02, 0, 0), (0, 0.02, 0), (0, 0, 0.1))), 0.06) == []


def test_poteau_tourne_devient_carre_de_loin():
    a = np.arange(6) * np.pi / 3
    ring = lambda r, z: np.c_[5 + r * np.cos(a), 5 + r * np.sin(a), np.full(6, z)]
    R = [ring(r, z) for r, z in ((0.05, 3), (0.08, 3.1), (0.05, 3.25), (0.08, 3.6), (0.05, 3.7), (0.075, 4.1), (0.05, 4.2), (0.08, 4.6))]
    faces = [dict(kind="mur", pts=[p.tolist() for p in (A[i], A[(i + 1) % 6], B[(i + 1) % 6], B[i])]) for A, B in zip(R, R[1:]) for i in range(6)]
    F = drawn(faces)
    G = roof.lighten(F, 0.06)
    P = np.concatenate([f["pts"] for f in G])
    assert len(F) == 42 and len(G) <= 6
    assert np.ptp(P[:, 2]) == pytest.approx(1.6, abs=0.01) and all(0.09 < v < 0.17 for v in np.ptp(P[:, :2], axis=0))
    assert np.allclose(P[:, :2].mean(0), 5, atol=0.01)


def test_niveau_0_garde_les_pieces_ecrites():
    st = dict(mass=dict(type="libre", footprint=RECT, ground=0.0, faces=bar((0, 0, 0), (2, 0, 0), (0, 0.04, 0), (0, 0, 0.5))), roof={})
    assert [len(arrays(st, lod)[0]["P"]) for lod in (0, 1)] == [12, 4]


def test_fenetre_de_mur_garde_sa_menuiserie_au_niveau_1():
    """Montant et vitres se partagent la baie, dans le même plan et sans se recouvrir."""
    from krut import dormers
    from krut.mesh import Frame, Mesh

    m = Mesh()
    dormers.window(m, Frame(np.zeros(2), np.array([1.0, 0])), 2.0, 1.0, 1.0, 1.5, -0.1, "#ffffff", leaves=2, rows=3, lod=1)
    a = m.arrays()
    area = np.linalg.norm(np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0]), axis=1) / 2
    glass = np.array(a["M"]) == "verre"
    assert area.sum() == pytest.approx(1.5, abs=1e-6) and 0.8 < area[glass].sum() / 1.5 < 0.9
    assert np.ptp(a["P"][glass][..., 0]) > 0.85 and len(area) == 6


def test_debords_fermes_au_niveau_1():
    """Vu d'en bas, un débord montre son chant et son dessous, planche ou mortier comme au niveau 0."""
    for age, rive in ((0.0, None), (0.8, "maconnee")):
        st = state(ridge=11.0, facades=[wall([12, 0], [12, 8], 7.0)], roof=dict(chimneys=[], dormers=[], age=age, gutter=False, **(dict(rive=rive) if rive else {})))
        edge = []
        for lod in (0, 1):
            a = arrays(st, lod)[0]
            N = np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0])
            k = (a["P"][..., 0].min(1) > 12.02) & (N[:, 0] > 0.9 * np.linalg.norm(N, axis=1)) & (a["P"][..., 2].max(1) > 10)
            assert k.any(), (age, lod)
            w = np.linalg.norm(N[k], axis=1)
            edge.append(((a["T"][k].reshape(k.sum(), -1)[:, :3] * w[:, None]).sum(0) / w.sum(), a["P"][k][..., 0].max()))
        assert edge[0][1] == pytest.approx(edge[1][1], abs=0.08)
        if not age:
            assert np.abs(edge[0][0] - edge[1][0]).max() < 0.15
        else:  # calée au mortier : plus claire que les tuiles
            assert edge[1][0].mean() > np.mean(param.fit(st).planes[0].tint) + 0.1
    a = arrays(st, 1)[0]
    N = np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0])
    low = (N[:, 2] < 0) & (a["P"][..., 1].max(1) < 0.01) & (a["P"][..., 2].min(1) > 6)
    assert low.any()  # dessous de l'égout


def test_facade_refermee_une_seule_fois(monkeypatch):
    """Volumes empilés : chaque façade est refermée par l'étage qui la porte, et le bout d'une façade d'un autre volume compte comme voisin."""
    base = dict(type="param", footprint=RECT, ground=3.0, eaves=7.0, ridge=11.0, roof="deux_pans")
    low = dict(type="param", footprint=RECT, ground=0.0, eaves=3.0, roof="plat")
    side = dict(type="param", footprint=[[12.3, 0], [15, 0], [15, 8], [12.3, 8]], ground=0.0, eaves=3.0, roof="plat")
    f = lambda a, b, z0, z1: {**wall(a, b, z1), "z0": z0}
    F = [f([0, -0.1], [12, -0.1], 0.0, 3.0), f([0.5, -0.1], [12, -0.1], 3.0, 7.0), f([12, -0.1], [12.3, 0], 0.0, 3.0), f([12.3, 0], [15, 0], 0.0, 3.0)]
    st = dict(mass=base, extra_masses=[low, side], facades=F, roof=dict(chimneys=[], dormers=[]))
    m, seen = Mesh(), []
    real = roof.facing

    def spy(m, pts, *a, **k):
        if sys._getframe(1).f_code.co_name == "close_facades":
            seen.append(np.round(np.asarray(pts)[[0, 2]], 2).tolist())
        return real(m, pts, *a, **k)
    monkeypatch.setattr(roof, "facing", spy)
    for x in (base, low, side):
        param.build(m, {**st, "mass": x}, 1, ())
    assert len({str(s) for s in seen}) == len(seen)  # rien en double
    assert not any(abs(s[0][0] - 12) < 0.01 and s[0][2] == 0 for s in seen)  # la façade d'angle continue la première
    assert any(abs(s[0][0]) < 0.01 and s[0][2] == 0 for s in seen) and any(abs(s[0][0] - 0.5) < 0.01 and s[0][2] == 3 for s in seen)


def test_sol_du_batiment_pour_les_facades():
    """`etat["sol"]` : celui du volume principal, que les volumes ajoutés ne changent pas ; posé sur des étages, il descend au pied des façades."""
    low, high = dict(type="param", footprint=RECT, ground=2.0, eaves=5.0, roof="plat"), dict(type="param", footprint=RECT, ground=5.0, eaves=8.0, ridge=11.0, roof="deux_pans")
    free = dict(type="libre", footprint=RECT, ground=5.0, faces=[dict(kind="toit", pts=[[0, 0, 8.0], [12, 0, 8.0], [12, 8, 9.0], [0, 8, 9.0]])])
    piece = dict(free, ground=1.0, faces=[dict(kind="mur", pts=[[0, -2, 1.0], [2, -2, 1.0], [2, -2, 3.0], [0, -2, 3.0]])])
    foot = [wall([0, 0], [12, 0], 5.0)]

    def sol(main, added=(), facades=()):
        m, st = Mesh(), dict(extra_masses=list(added), facades=list(facades), roof=dict(chimneys=[]))
        m.bati = 1
        for x in (main, *added):
            param.build(m, {**st, "mass": x}, 0, ())
        return m.etat["sol"]
    assert sol(low) == 2.0 and sol(free) == 5.0 and sol(piece) == 1.0  # chaque genre de volume passe par là
    assert sol(low, [high, piece]) == 2.0  # un ajout plus bas ou plus haut ne change rien
    assert sol(high, [low], foot) == 2.0 and sol(free, [low], foot) == 2.0


def test_colonne_tournee_sous_une_poutre():
    """Fût à l'envers, ouvert à ses bouts et touché par une poutre : retourné, sans envers caché dedans. De loin, un faisceau de fûts devient autant de poteaux carrés."""
    a = np.arange(8) * np.pi / 4
    def shaft(x, y, r):
        ring = [np.c_[x + q * np.cos(a), y + q * np.sin(a), np.full(8, z)] for q, z in ((r, 0.5), (0.7 * r, 0.8), (r, 1.4), (0.7 * r, 2.0), (r, 2.4))]
        return [dict(kind="mur", pts=[p.tolist() for p in (A[i], B[i], B[(i + 1) % 8], A[(i + 1) % 8])]) for A, B in zip(ring, ring[1:]) for i in range(8)]
    beam = bar((4, 4.8, 2.4), (2, 0, 0), (0, 0.4, 0), (0, 0, 0.3))
    F = [f for f in drawn(shaft(5, 5, 0.2) + beam) if f["pts"][:, 2].max() < 2.41 and abs(f["n"][2]) < 0.9]
    assert len(F) == 32 and all((f["pts"].mean(0)[:2] - 5) @ f["n"][:2] > 0 for f in F)
    plinth = bar((4.7, 4.7, 0), (0.6, 0, 0), (0, 0.6, 0), (0, 0, 0.5))
    G = roof.lighten(drawn(plinth + [f for x in (4.85, 5.15) for y in (4.85, 5.15) for f in shaft(x, y, 0.07)]), 0.06)
    assert len(G) <= 24 and np.ptp(np.concatenate([f["pts"] for f in G])[:, 2]) == pytest.approx(2.4, abs=0.02)


def test_epi_garde_sa_boule_de_loin():
    a = np.arange(6) * np.pi / 3
    R = [np.c_[q * np.cos(a), q * np.sin(a), np.full(6, z)] for q, z in ((0.02, 0), (0.02, 0.6), (0.09, 0.7), (0.09, 0.78), (0.02, 0.88), (0.015, 1.5))]
    G = roof.lighten(drawn([dict(kind="mur", pts=[p.tolist() for p in (A[i], A[(i + 1) % 6], B[(i + 1) % 6], B[i])]) for A, B in zip(R, R[1:]) for i in range(6)]), 0.06)
    P = np.concatenate([f["pts"] for f in G])
    r = np.hypot(*P[:, :2].T)
    assert r.max() > 0.07 and r[P[:, 2] > 1.2].max() < 0.04


def test_mur_dessine_des_deux_cotes_reste_entier_de_loin():
    """Deux faces dos à dos se tiennent par tous leurs bords : aucun n'est libre à première vue, et le mur entier se refermait."""
    P = [[0, 0, 0], [5, 0, 0], [5, 0, 3], [4, 0, 6], [1, 0, 6], [0, 0, 3]]
    F = [dict(kind="mur", pts=np.array(p, float), n=np.array([0, y, 0.0]), mat="enduit_ancien", tint=(1, 1, 1)) for p, y in ((P, -1.0), (P[::-1], 1.0))]
    for eps in roof.FINE.values():
        G = roof.lighten(F, eps)
        assert len(G) == 2 and all(np.allclose(np.ptp(g["pts"], axis=0), (5, 0, 6)) for g in G)


def test_console_decoupee_garde_son_profil_de_loin():
    """Console plate dessus, découpée dessous : ce n'est pas un poteau couché."""
    P = [(0, 0), (1.3, 0), (1.1, -0.06), (0.9, -0.14), (0.7, -0.19), (0.4, -0.19), (0.2, -0.1)]
    A, B = ([(u, y, z + 3) for u, z in P] for y in (0.0, 0.14))
    G = roof.lighten(drawn([dict(kind="mur", pts=[list(p) for p in q]) for q in (A[::-1], B, *([A[i], A[(i + 1) % 7], B[(i + 1) % 7], B[i]] for i in range(7)))]), 0.06)
    Q = np.concatenate([g["pts"] for g in G])
    assert Q[:, 2].min() == pytest.approx(2.81, abs=0.04) and Q[Q[:, 0] > 1.2][:, 2].min() > 2.9


def test_haut_en_gradins():
    """Marche verticale du haut d'une façade, montante ou descendante, toit droit ou fléchi : aucun mur en biais à côté."""
    for old in ({}, dict(age=0.8, fleche=0.15)):
        for down in (True, False):
            step = [[0, 9.0], [7, 9.0], [7, 5.0], [12, 5.0]] if down else [[0, 5.0], [5, 5.0], [5, 9.0], [12, 9.0]]
            f = roof.Covered(dict(wall([0, 0], [12, 0], 9.0), top=step))
            assert [z for _, z in f.top] == [z for _, z in step]
            g = f.hides(np.zeros(2), np.array([1.0, 0]), 12.0)
            low = Polygon([(7.05, 5.05), (11.9, 5.05), (11.9, 8.9), (7.05, 8.9)]) if down else Polygon([(0.1, 5.05), (4.95, 5.05), (4.95, 8.9), (0.1, 8.9)])
            assert g.intersection(low).area < 1e-6 and g.area == pytest.approx(7 * 8 + 5 * 4, abs=0.3)
            st = dict(mass=dict(type="param", footprint=RECT, ground=2.0, eaves=9.0, roof="plat"), facades=[dict(wall([0, 0], [12, 0], 9.0), top=step)], roof=dict(chimneys=[], dormers=[], **old))
            P = arrays(st)[0]["P"]
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            front = (n[:, 1] < -0.99 * np.linalg.norm(n, axis=1)) & (np.abs(P[..., 1]).max(1) < 0.05) & (P[..., 2].max(1) < 9.2)
            assert unary_union([Polygon(t[:, [0, 2]]).buffer(1e-4) for t in P[front]]).intersection(low).area == pytest.approx(low.area, rel=0.03)  # le mur est là, entier, derrière la partie basse


def test_corniche_plus_haute_que_le_pan():
    """Façade pliée sous un seul pan, corniche 50 cm au-dessus de l'égout du pan : rien du pan ne pend dessous, et les deux coyaux se touchent au pli."""
    ring = [[0, 0], [6, -0.35], [12, 0], [12, 8], [0, 8]]
    k = dict(cornice=dict(h=0.3, d=0.3, profile="bois", material="bois_peint", color="#a89d92"))
    r = lambda **q: dict(mass=dict(type="libre", footprint=ring, ground=2.0, faces=[
        dict(kind="toit", pts=[[0, 0, 7.0], [6, -0.35, 6.65], [12, 0, 7.0], [12, 4, 11.0], [0, 4, 11.0]], material="tuile_plate"),
        dict(kind="toit", pts=[[12, 8, 7.0], [0, 8, 7.0], [0, 4, 11.0], [12, 4, 11.0]], material="tuile_plate")]), roof=dict(chimneys=[], dormers=[], gutter=False), **q)
    a = arrays(r(facades=[wall([0, 0], [6, -0.35], 7.5, **k), wall([6, -0.35], [12, 0], 7.5, **k)]))[0]
    P, tile = a["P"], np.array([str(x).startswith("tuile") for x in a["M"]])
    south = tile & (P[..., 1].max(1) < 3.9)
    assert P[south][..., 2].min() > 7.2
    plan = shapely.union_all([Polygon(t[:, :2]).buffer(1e-3) for t in P[south] if Polygon(t[:, :2]).area > 1e-6])
    mid = lambda x: plan.contains(shapely.box(x - 0.3, 0.1, x + 0.3, 0.9))
    assert mid(6.0) and mid(3.0)


def test_face_vue_de_pres_seulement():
    """Clé `pres` : la face existe au niveau 0 et pas aux niveaux 1 et 2. Une boîte fermée qu'elle ouvrirait garde toutes ses faces."""
    ring = [[0, 0], [8, 0], [8, 6], [0, 6]]
    roof = [dict(kind="toit", pts=[[0, 0, 6.0], [8, 0, 6.0], [8, 3, 9.0], [0, 3, 9.0]]), dict(kind="toit", pts=[[8, 6, 6.0], [0, 6, 6.0], [0, 3, 9.0], [8, 3, 9.0]])]

    def boite(x, y, z, a, b, c, pres):
        """Boîte fermée ; `pres` : rangs des faces vues de près."""
        v = [[x + i * a, y + j * b, z + k * c] for k in (0, 1) for j in (0, 1) for i in (0, 1)]
        return [dict(kind="mur", material="metal_peint", pts=[v[i] for i in q], **({"pres": True} if n in pres else {}))
                for n, q in enumerate(((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)))]

    def aire(faces, lod):
        a = arrays(dict(mass=dict(type="libre", footprint=ring, ground=2.0, faces=roof + faces), roof=dict(chimneys=[], dormers=[], gutter=False)), lod)[0]
        s = np.array([str(x) == "metal_peint" for x in a["M"]]) & (a["P"][..., 1].max(1) < -0.9)
        P = a["P"][s]
        return round(float(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2), 2)

    seule, solive = boite(1, -2, 3.0, 1.0, 1.0, 1.0, ()), boite(4, -2, 3.0, 1.0, 1.0, 1.0, range(6))
    assert [aire(seule + solive, k) for k in (0, 1, 2)] == [12.0, 6.0, 6.0]  # une pièce entière : présente, absente, absente, et rien en double
    assert [aire(boite(1, -2, 3.0, 1.0, 1.0, 1.0, (0,)), k) for k in (0, 1, 2)] == [6.0, 6.0, 6.0]  # un fond de boîte : gardé, sinon un trou


def test_petite_marche_entre_deux_pans():
    """Deux pans parallèles décalés de 20 cm : la marche est couverte par le toit. Un ressaut de 1,2 m reste un mur d'enduit."""
    pan = lambda x0, x1, dz: dict(kind="toit", pts=[[x0, 0, 7.0 + dz], [x1, 0, 7.0 + dz], [x1, 8, 12.0 + dz], [x0, 8, 12.0 + dz]], material="tuile_plate")
    for dz, crepi in ((0.2, False), (1.2, True)):
        a = arrays(dict(mass=dict(type="libre", footprint=RECT, ground=2.0, faces=[pan(0, 6, 0.0), pan(6, 12, dz)]), roof=dict(chimneys=[], dormers=[], gutter=False)))[0]
        P = a["P"]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        step = (np.abs(P[..., 0] - 6).max(1) < 0.03) & (np.abs(n[:, 0]) > 0.9 * np.linalg.norm(n, axis=1)) & (P[..., 2].min(1) > 6.5)
        mats = {str(x) for x in np.array(a["M"])[step]}
        assert any(x.startswith("enduit" if crepi else "tuile") for x in mats) and (crepi or not any(x.startswith("enduit") for x in mats)), (dz, mats)
