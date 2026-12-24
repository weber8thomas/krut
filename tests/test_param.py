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
    green = moss[:, 1] / moss[:, 0] > 1.2 * np.median(moss[:, 1] / moss[:, 0])
    assert (c[green, 1] > 4).sum() > 3 * (c[green, 1] < 4).sum()  # la mousse pousse au nord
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
