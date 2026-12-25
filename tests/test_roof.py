"""Toits et masses de la maquette : coques synthétiques, façades couvertes, gouttières, lucarnes."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely import Polygon, box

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


@pytest.mark.parametrize("avance", (0, 0.3, 0.58))
@pytest.mark.parametrize("d", ({}, {"d": -0.3}))
def test_lucarne_de_brisis_a_son_altitude(avance, d):
    """Sur un brisis, l'altitude relevée l'emporte sur le recul, même si son pied est en avant du mur."""
    x = [dict(kind="lucarne", u=u, z=5.6, w=1.2, h=1.3, toit="rampant", **d) for u in (3, 9)]
    st = dict(roof=dict(material="tuile_plate", brisis=dict(material="ardoise", color="#5d5f63", avance=avance)), facades=[facade([0, 0], [12, 0], z1=5.0, extras=x)])
    _, r, _ = build(st=st)
    assert [float(q["base"]) for q in r.dormers] == pytest.approx([5.6, 5.6], abs=0.05)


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


LUC = dict(kind="lucarne", u=6.0, z=7.1, w=1.25, h=1.35, d=-0.3, toit="cintre", color="#d3cfc6", couverture="zinc", baie=dict(w=0.85, h=1.0, leaves=2, rows=2, color="#e6e3dc"))


def test_lucarne_cintree_en_segment_plat():
    """Toit en segment surbaissé : la flèche ne dépasse pas un sixième de la largeur."""
    sh, f = shell(), facade([0, 0], [12, 0], extras=[LUC])
    r = dormers.recorded(roof.fit(sh, cache=False), roof.own_facades(roof.fit(sh, cache=False), dict(facades=[f])))
    d, = r.dormers
    assert d["kind"] == "cintre" and 0.1 * d["w"] < d["ridge"] - d["eave"] < 0.17 * d["w"]
    g = dormers.outline(d, r.height)
    assert len(g["faces"]) == 8 and Polygon(g["cut"]).is_valid


def test_couture_entre_pans_ne_coupe_pas_la_lucarne():
    """Un jour de 5 cm entre deux cellules ne raccourcit pas la couverture d'une lucarne."""
    h = lambda x, y: np.where((y > 0.5) & (y < 0.55), np.nan, y)
    assert dormers.meet(h, np.zeros(2), np.array([0, 1.0]), lambda s: 1.5 + 0 * s) == pytest.approx(1.5, abs=0.06)
    bord = lambda x, y: np.where(y > 0.8, np.nan, y)
    assert dormers.meet(bord, np.zeros(2), np.array([0, 1.0]), lambda s: 1.5 + 0 * s) == pytest.approx(0.82, abs=0.06)


def test_cheneau_sur_corniche_de_pierre():
    """Corniche profonde : le zinc reste au-dessus de la pierre, sans gouttière pendante devant."""
    c = dict(h=0.6, d=0.45, profile="classique", material="pierre_claire", color="#d8cdba")
    a, _, _ = build(st=dict(facades=[facade([0, 0], [12, 0], cornice=c)]))
    z = a["P"][(np.array(a["M"]) == "zinc") & (a["P"][..., 1] < -0.1).all(1)]
    assert len(z) and z[..., 1].min() > -0.47 and z[..., 2].min() > 6.95


def test_languette_au_dela_du_faitage_rendue_au_voisin():
    sh = shell()
    r = roof.fit(sh, cache=False)
    south = next(k for k, p in enumerate(r.planes) if p.down[1] < 0)
    lame = Polygon([(3, 3.9), (4, 3.9), (4, 4.5), (3, 4.5)])
    cells = {k: next(c for c, q in r.cells if q == k) for k in (0, 1)}
    r.cells = roof.partition([(cells[south].union(lame), south), (cells[1 - south].difference(lame), 1 - south)])

    class G:
        x = y = z = np.zeros((0, 0))
        mask = np.zeros((0, 0), bool)
    roof.recut(r, G)
    for c, k in r.cells:
        P = np.array(c.exterior.coords)
        assert r.planes[k].z(*P.T).max() < 11.02
    assert sum(c.area for c, _ in r.cells) == pytest.approx(12 * 8, rel=1e-3)


def test_garde_neige_au_bord_du_toit():
    x = dict(kind="garde_neige", u=0, z=7.0, w=12, h=0.33, d=0.5, color="#9aa2a2")
    a, _, _ = build(st=dict(facades=[facade([0, 0], [12, 0], extras=[x])]))
    p = a["P"][np.array(a["M"]) == "metal_peint"]
    assert len(p) > 200 and p[..., 1].max() < 0.4 and np.ptp(p[..., 0]) > 11


def test_deux_rampants_en_pierre():
    """Mur coupe-feu couronné de pierre : une crossette au pied de chaque long rampant, jamais au faîtage."""
    sh = shell()
    r = roof.fit(sh, cache=False)
    r.info["parapets"], r.info["coping"] = [([12, 0], [12, 8], 0.4)], [(0.75, 0.72, 0.66)]
    m = Mesh()
    roof.finish(m, r, {}, 0, ())
    a = m.arrays()
    s = a["P"][np.array(a["M"]) == "pierre_claire"]
    assert len(s) and s[..., 2].max() < 11.7
    for y in (0.0, 8.0):  # pied des rampants
        assert (np.abs(s[..., 1] - y) < 0.3).any()


# ---------------------------------------------------------------- réglages d'un toit ancien


def test_faitage_date():
    """`roof.releve` : le faîtage prend l'altitude écrite, l'égout et les débords ne bougent pas, une lucarne relevée suit son pan."""
    sh = shell(ridge=12.0)
    r = roof.fit(sh, cache=False)
    t, up = dormers.frame_of(r.planes[0])
    o = np.array([6.0, 1.5]) if up[1] > 0 else np.array([6.0, 6.5])
    z = float(r.planes[0].z(*o))
    r.dormers = [dict(kind="appentis", base=z, eave=z + 1.0, ridge=z + 1.0, slope=0.4, plane=0, o=o, t=t, up=up, uc=0.0, v0=0.0, w=1.2, err=0.01, area=2.0, mat="tuile_plate", tint=(0.6, 0.4, 0.3))]
    q = roof.tailor(r, dict(roof=dict(releve=10.0)))
    assert float(q.height(6.0, 4.0)) == pytest.approx(10.0, abs=0.02)
    assert float(q.height(6.0, 0.001)) == pytest.approx(7.0, abs=0.02)
    d = q.dormers[0]
    assert d["base"] == pytest.approx(float(q.height(*o)), abs=0.02) and d["eave"] - d["base"] == pytest.approx(1.0, abs=0.02)
    assert max(dormers.outline(d, q.height)["ends"]) < 3
    both = roof.tailor(r, dict(roof=dict(releve=[dict(x=6, y=1, faitage=10.0), dict(x=6, y=7, faitage=10.0)])))
    assert float(both.height(6.0, 4.0)) == pytest.approx(10.0, abs=0.02)
    assert float(r.height(6.0, 4.0)) == pytest.approx(12.0, abs=0.02)  # le relevé en mémoire reste intact


def test_cellule_retiree():
    r = roof.fit(shell(), cache=False)
    assert sum(g.area for g, _ in roof.tailor(r, dict(mass=dict(type="lod2", sans_cellules=[[6, 1]]))).cells) == pytest.approx(48, abs=0.5)
    cut = roof.tailor(r, dict(mass=dict(type="lod2", sans_cellules=[[[10, -1], [13, -1], [13, 9], [10, 9]]])))
    assert sum(g.area for g, _ in cut.cells) == pytest.approx(80, abs=0.5) and np.isnan(cut.height(11.0, 4.0))


def test_facade_arrondie_devant_un_volume_releve():
    """Angle courbe devant une maquette à pans coupés : aucun mur du volume ne passe devant l'arc."""
    x = np.linspace(-0.6, 0.6, 5)
    c = [(6 + 5.3 * np.sin(v), 5.3 * (np.cos(0.6) - np.cos(v))) for v in x]
    V, F = [], []

    def face(*p):
        F.append(np.arange(len(V), len(V) + len(p)))
        V.extend(p)
    ring = [*c, (9.0, 8.0), (3.0, 8.0)]
    face(*[(*p, 7.0) for p in ring])
    for p, q in zip(ring, ring[1:] + ring[:1]):
        face((*p, 2.0), (*q, 2.0), (*q, 7.0), (*p, 7.0))
    sh = dict(id="arc", v=np.array(V, "f8"), faces=F, ground=2.0)
    f = facade(list(c[0]), list(c[-1]), arrondi=5.3 * (1 - np.cos(0.6)))
    a, r, _ = build(sh, dict(facades=[f], roof=dict(chimneys=[])))
    P = a["P"]
    front = (P[..., 1].max(1) < 0.1) & (P[..., 2].max(1) < 6.5) & (np.abs(P[..., 0].mean(1) - 6) < 2.5)
    assert tri_area(P[front]).sum() < 0.05
    edges = roof.half_edges(r)
    assert sum(roof.Covered(f).covers(e) > 0.6 for e in edges if e.other < 0) == 4


def test_lucarne_forme_et_base_de_la_fiche():
    """Le LiDAR lit un appentis perché trop haut ; la fiche écrit une bâtière au ras de l'égout : la fiche l'emporte, le LiDAR garde la place."""
    r = roof.fit(shell(ridge=12.0), cache=False)
    k = next(i for i, p in enumerate(r.planes) if p.down[1] < 0)
    t, up = dormers.frame_of(r.planes[k])
    o = np.array([5.2, 1.0])
    z = float(r.planes[k].z(*o))
    r.dormers = [dict(kind="appentis", base=z, eave=9.0, ridge=9.0, slope=0.3, plane=k, o=o, t=t, up=up, uc=0.0, v0=0.0, w=1.2, err=0.01, area=2.0, mat="tuile_plate", tint=(0.6, 0.4, 0.3))]
    x = dict(kind="lucarne", toit="batiere", u=5.0, z=7.4, w=1.2, h=1.1, faite=9.1, baie=dict(w=0.8, h=0.9))
    q = dormers.recorded(r, [roof.Covered(facade([0, 0], [12, 0], extras=[x]))])
    assert len(q.dormers) == 1
    d = q.dormers[0]
    assert d["kind"] == "batiere" and d["base"] == pytest.approx(7.4, abs=0.1)
    assert d["o"][0] == pytest.approx(5.2, abs=0.01) and d["ridge"] == pytest.approx(9.1, abs=0.05) and d["eave"] == pytest.approx(8.5, abs=0.05)


def test_grande_lucarne_bien_mesuree_garde_ses_cotes():
    r = roof.fit(shell(ridge=12.0), cache=False)
    k = next(i for i, p in enumerate(r.planes) if p.down[1] < 0)
    t, up = dormers.frame_of(r.planes[k])
    o = np.array([6.0, 1.0])
    d0 = dict(kind="batiere", base=float(r.planes[k].z(*o)), eave=9.0, ridge=10.0, slope=0.0, plane=k, o=o, t=t, up=up, uc=0.0, v0=0.0, w=4.0, err=0.02, area=9.0, mat="tuile_plate", tint=(0.6, 0.4, 0.3))
    r.dormers = [d0]
    x = dict(kind="lucarne", toit="rampant", u=6.0, z=7.2, w=4.0, h=1.5)
    d = dormers.recorded(r, [roof.Covered(facade([0, 0], [12, 0], extras=[x]))]).dormers[0]
    assert (d["kind"], d["base"], d["ridge"]) == (d0["kind"], d0["base"], d0["ridge"])


def test_volets_niveaux_et_epi_d_une_lucarne():
    base = dict(kind="lucarne", toit="batiere", u=6, z=8.0, w=1.6, h=2.4, baie=dict(w=0.8, h=0.9))
    st = lambda **k: dict(facades=[facade([0, 0], [12, 0], extras=[{**base, **k}])], roof=dict(chimneys=[], dormers=[]))
    sh = shell(ridge=13.0)
    plain, _, _ = build(sh, st())
    glass = lambda a: tri_area(a["P"][np.array(a["M"]) == "verre"]).sum()
    a, _, _ = build(sh, st(baie=dict(w=0.8, h=0.9, shutters=dict(kind="battants_persiennes", color="#00ff00", angles=[170, 90]))))
    green = (a["T"][..., 1] > 0.3) & (a["T"][..., 0] < 0.05)
    assert green.any() and a["P"][green][..., 1].min() < plain["P"][plain["P"][..., 2].min(1) > 8.5][..., 1].min() + 2  # un vantail vers la rue
    assert np.ptp(a["P"][green][..., 0]) > 0.75
    none, _, _ = build(sh, dict(facades=[facade([0, 0], [12, 0])], roof=dict(chimneys=[], dormers=[])))
    a, _, _ = build(sh, st(niveaux=2))
    assert glass(plain) - glass(none) == pytest.approx(0.72, rel=0.1)
    assert glass(a) - glass(none) == pytest.approx(2 * 0.72, rel=0.1)
    a, r, _ = build(sh, st(epi=dict(h=0.8, color="#ff0000")))
    red = (a["T"][..., 0] > 0.9) & (a["T"][..., 1] < 0.05)
    assert red.any() and a["P"][red][..., 2].max() == pytest.approx(r.dormers[0]["ridge"] + 0.77, abs=0.05)


def stack(**k):
    c = dict(x=6, y=4, w=0.55, l=1.1, dir=90, top=12.5, material="enduit_ancien", color="#ff0000", **k)
    a, _, _ = build(st=dict(facades=[], roof=dict(chimneys=[c], dormers=[], gutter=False)))
    P = a["P"]
    k = (P[..., 2].min(1) > 12.3) & (np.abs(P[..., 0].mean(1) - 6) < 1) & (np.abs(P[..., 1].mean(1) - 4) < 1)
    return P[k], a["N"][k], np.array(a["M"])[k]


def through(P, z, axis):
    """Vrai si un rayon horizontal traverse la coiffe à la hauteur z sans rien rencontrer (jour)."""
    o = np.array([6.27, 4.07])  # au milieu d'une des deux mitres
    D = np.eye(3)[axis]
    A, U, V = P[:, 0], P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    H = np.cross(np.tile(D, (len(P), 1)), V)
    det = (U * H).sum(1)
    ok = np.abs(det) > 1e-9
    S = np.r_[o, z] - A[ok]
    u = (S * H[ok]).sum(1) / det[ok]
    v = np.cross(S, U[ok]) @ D / det[ok]
    return not ((u > 0) & (v > 0) & (u + v < 1)).any()


def test_coiffes_de_souche():
    """La coiffe s'ajoute au-dessus de `top` : mitres ouvertes de part en part, lanternon ouvert sur quatre côtés, dalle à la hauteur écrite."""
    P, _, _ = stack(coiffe="mitre")
    assert 12.9 < P[..., 2].max() < 13.4
    x = P[P[..., 2].min(1) > 12.48]
    assert through(x, 12.7, 0) != through(x, 12.7, 1)  # le jour ne traverse que dans un sens
    P, _, M = stack(coiffe="lanternon")
    assert 12.9 < P[..., 2].max() < 13.2 and (M == "tuile_plate").any()
    x = P[P[..., 2].min(1) > 12.49]
    assert through(x, 12.64, 0) and through(x, 12.64, 1)
    P, _, _ = stack(cap="dalle", jour=0.4)
    assert P[..., 2].max() == pytest.approx(12.96, abs=0.01)


def test_dalle_fine_sur_un_conduit_etroit():
    a, _, _ = build(st=dict(facades=[], roof=dict(dormers=[], gutter=False, chimneys=[dict(x=6, y=4, w=0.35, l=0.35, top=13.0, pots=0, material="enduit_ancien")])))
    P = a["P"][a["P"][..., 2].min(1) > 12.5]
    assert np.ptp(P[..., 0]) < 0.35 + 2 * 0.05


def test_mousse_par_plaques():
    """Plaques de plusieurs tuiles, sourdes, au nord bien plus qu'au sud ; aucune tuile verte isolée."""
    a, r, _ = build(shell(w=24, d=14, ridge=14.0), dict(facades=[], roof=dict(material="tuile_plate", age=0.8, color="#8a5a44", chimneys=[], dormers=[], gutter=False)))
    C = a["T"][np.array(a["M"]) == r.planes[0].mat]
    p = next(p for p in r.planes if p.down[1] > 0)
    base = np.array(p.tint)
    green = C[:, 1] / C[:, 0] > 1.05 * base[1] / base[0]
    assert green.any() and (C[green][:, 1] <= C[green][:, 0]).all() and C[green].max() < base[0]  # plus sourde que la tuile, jamais verte à elle seule
    area = {}
    for q in r.planes:
        g = next(c for c, k in r.cells if r.planes[k] is q)
        st = roof.Style(dict(age=0.8), {})
        area[q.down[1] > 0] = [z.area for z, _ in roof.moss(q, g, st, 0)]
        assert all(z.area > 0.35 for z in roof.polys(roof.unary_union([z.buffer(1e-4) for z, _ in roof.moss(q, g, st, 0)])))
    assert sum(area[True]) > 2 * sum(area[False]) and sum(area[True]) > 3
    g = next(c for c, k in r.cells if r.planes[k].down[1] < 0)
    q = next(q for q in r.planes if q.down[1] < 0)
    shade = roof.moss(q, g, roof.Style(dict(age=0.8), {}), 0, ((12.0, 0.0, 4.0),))
    assert sum(z.area for z, _ in shade) > sum(area[False]) + 1  # l'ombre d'un arbre l'épaissit


def test_egout_suit_un_mur_arrondi():
    """Le débord et sa gouttière tournent avec l'arc au lieu de couper au droit des facettes de la maquette."""
    h = math.asin(3 / 4.0)
    sag = 4.0 * (1 - math.cos(h))
    V, F = [], []

    def face(*p):
        F.append(np.arange(len(V), len(V) + len(p)))
        V.extend(p)
    ring = [(3.0, 0.0), (6.0, 0.25 - sag), (9.0, 0.0), (9.0, 8.0), (3.0, 8.0)]  # deux facettes, en deçà de l'arc
    top = (6.0, 5.0, 11.0)
    for p, q in zip(ring, ring[1:] + ring[:1]):
        face((*p, 7.0), (*q, 7.0), top)
        face((*p, 2.0), (*q, 2.0), (*q, 7.0), (*p, 7.0))
    f = facade([3, 0], [9, 0], z1=6.9, arrondi=sag)
    a, r, _ = build(dict(id="arc", v=np.array(V, "f8"), faces=F, ground=2.0), dict(facades=[f], roof=dict(chimneys=[], dormers=[])))
    z = a["P"][np.array(a["M"]) == "zinc"].reshape(-1, 3)
    z = z[(z[:, 1] < -0.2) & (z[:, 2] > 6)]
    c = np.array([6.0, 4.0 - sag])
    R = np.hypot(*(z[:, :2] - c).T)[(np.abs(z[:, 0] - 6) < 2)]
    assert len(R) > 40 and R.min() > 4.2 and np.ptp(R) < 0.3


def test_toit_seul_pose_au_dessus_d_un_arc():
    """Un volume qui commence au-dessus du mur arrondi n'est pas porté par lui : ni chéneau ni débord en double."""
    r = roof.fit(shell(ground=6.8), cache=False)
    r.ground = 6.8
    assert not roof.own_facades(r, dict(facades=[facade([0, 0], [12, 0], z1=6.9, arrondi=0.3)]))
    r.ground = 2.0
    assert roof.own_facades(r, dict(facades=[facade([0, 0], [12, 0], z1=6.9, arrondi=0.3)]))


def test_un_mur_haut_au_dessus_d_une_aile_basse_recoit_ses_etages():
    """Une tour qui dépasse de 9 m a trois rangées de fenêtres et aucune porte ; un petit ressaut garde une seule rangée."""
    from types import SimpleNamespace
    r = SimpleNamespace(height=lambda x, y: np.full(len(x), np.nan))
    for top, rows in ((16.0, 3), (9.4, 1)):
        ops = roof.plan_openings(box(0, 7, 8, top), 8.0, 7.0, top, np.zeros(2), np.array([1.0, 0.0]), (), r, attic=True)
        assert len({round(o[1], 2) for o in ops}) == rows and all(o[4] == "fenetre" for o in ops)


def test_pas_de_jour_au_bout_d_une_facade():
    """Au bout libre d'une façade, le mur nu reprend au ras. Il ne s'efface au-delà que si une autre façade prend la suite."""
    f = lambda a, b: roof.Covered(dict(a=a, b=b, z0=0.0, z1=9.0, wall={"color": "#ffffff"}))
    wall = np.zeros(2), np.array([1.0, 0.0]), 12.0
    seule = roof.relayed([f([3, 0], [7, 0])])[0].hides(*wall).bounds
    assert abs(seule[0] - 3) < 1e-6 and abs(seule[2] - 7) < 1e-6
    deux = roof.relayed([f([3, 0], [7, 0]), f([7.01, 0], [11, 0])])
    assert deux[0].hides(*wall).bounds[2] > deux[1].hides(*wall).bounds[0]
    assert abs(deux[1].hides(*wall).bounds[2] - 11) < 1e-6
