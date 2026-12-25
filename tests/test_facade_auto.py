"""Façades automatiques : réseau, grille, pose sur le mur construit, priorité des relevés."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "blender")]
import facade_auto as A  # noqa: E402
from krut import facade_auto as G  # noqa: E402
from krut import terrain  # noqa: E402
from krut.mesh import Mesh  # noqa: E402


@pytest.fixture(autouse=True)
def flat(monkeypatch):
    """Sol plat à l'altitude 0, pour ne pas dépendre des relevés téléchargés."""
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: np.zeros(len(xy)))


def test_dense_map_equals_the_direct_score():
    """La convolution par Fourier donne, en chaque nœud, le score de l'imagette prise seule."""
    r = np.random.default_rng(0)
    net, q = A.Net.new(hidden=6), (r.random((40, 30, 3)) * 40).astype("f4")
    S = net.dense(q)
    n = A.N
    i, j = 20, 14  # imagette entièrement dans l'image
    p = q[i - n // 2 - 1:i + n // 2 + 1, j - n // 2 - 1:j + n // 2 + 1]
    assert S[i, j] == pytest.approx(net(A.features(p[None]))[0], abs=1e-3)


def test_spaced_keeps_floors_apart():
    G_ = np.full((1, 120), -0.3)
    G_[0, [20, 49, 80, 33, 64]] = 4, 4, 4, 2, 2  # trois étages, et deux fausses rangées entre eux
    assert [i for i, _ in A.spaced(G_, [1.4], 0.45, 2.2, 1.6)] == [20, 49, 80]


class Fake(A.Wall):
    """Mur peint : le score vient du dessin, pas du réseau."""

    def score(self, w, h):
        k = round(w, 2), round(h, 2)
        if k not in self.maps:
            S = np.full((self.nz, self.nu), -3.0, "f4")
            for u, z in self.known:
                S[round((z - self.z0) / A.STEP), round(u / A.STEP)] = 3 - 3 * abs(math.log(w / 1.0)) - 3 * abs(math.log(h / 1.65))
            self.maps[k] = S
        return self.maps[k]

    def leaf(self, u, z, w, h):
        return -3.0


def painted(known, hide=None):
    im = np.full((240, 200, 3), 200, "u1")
    if hide:
        r = np.random.default_rng(1)
        x0, x1, z0, z1 = (int(v * A.PX) for v in hide)
        im[240 - z1:240 - z0, x0:x1] = r.integers(0, 120, (z1 - z0, x1 - x0, 3))
    W = Fake(None, im, np.ones(im.shape[:2], bool), 0.0)
    W.known = known
    return W


def test_grid_reads_and_completes_only_what_is_hidden():
    axes, floors = (1.5, 4.0, 6.5, 9.0), (4.5, 7.5, 10.2)
    known = [(u, z) for u in axes for z in floors if (u, z) not in ((6.5, 4.5), (1.5, 10.2))]
    W = painted(known, hide=(5.6, 7.4, 3.4, 5.6))  # un arbre devant une fenêtre ; l'enduit se voit à la place de l'autre
    cells = A.complete(W, A.grid(W, 0.0, 11.9), 0.0, 11.9)
    read = {(round(c[0], 1), round(c[1], 1)) for c in cells if c[5]}
    guess = {(round(c[0], 1), round(c[1], 1)) for c in cells if not c[5]}
    assert read == set(known)
    assert guess == {(6.5, 4.5)}
    assert all(abs(c[2] - 1.0) < 0.15 and abs(c[3] - 1.65) < 0.25 for c in cells)


def test_one_window_is_not_enough_to_complete_a_bay():
    known = [(1.5, 4.5), (1.5, 7.5), (1.5, 10.2), (4.0, 7.5), (4.0, 10.2), (6.5, 7.5), (9.0, 4.5), (9.0, 7.5), (9.0, 10.2)]
    W = painted(known, hide=(3.1, 7.4, 3.4, 5.6))  # deux fenêtres lues au-dessus de (4.0, 4.5), une seule au-dessus de (6.5, 4.5)
    cells = A.complete(W, A.grid(W, 0.0, 11.9), 0.0, 11.9)
    assert {(round(c[0], 1), round(c[1], 1)) for c in cells if not c[5]} == {(4.0, 4.5)}


def wall(m, L=10.0, h=9.0, y=0.0):
    m.quad((0, y, 0), (L, y, 0), (L, y, h), (0, y, h), "enduit_ancien", "#c0b0a0", lm=True)


AUTO = {"a": [0, 0], "b": [10, 0], "z": [0, 9, 9], "certainty": 3, "color": "#e0d8c8", "surround": "#a08c7c",
        "rows": [[1.0, 1.6, 2, 1.0, 3, 5, 1.0, 3, 8, 1.0, 2], [4.0, 1.6, 2, 1.0, 3, 5, 1.0, 3, 8, 1.0, 3], [8.5, 1.6, 5, 1.0, 3]]}


def test_windows_are_laid_on_the_built_wall_only(monkeypatch):
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [AUTO]})
    m = Mesh()
    wall(m, y=-0.2)  # le mur construit est à 20 cm du mur mesuré
    assert G.build(m, 0, "B1", "2B1", {}, 2026) == 6  # la rangée qui dépasse du mur est laissée
    a = m.arrays()
    glass = a["P"][a["M"] == "verre"]
    assert len(glass) == 12 and np.allclose(glass[..., 1], -0.2 - G.FRONT)
    assert np.allclose(a["T"][0], [0xe0 / 255, 0xd8 / 255, 0xc8 / 255])  # l'enduit prend la teinte lue
    assert (a["N"][a["M"] == "verre"][:, 0, 1] < -0.99).all()
    m = Mesh()
    wall(m, L=3.5)  # mur en partie disparu
    assert G.build(m, 0, "B1", "2B1", {}, 2026) == 2


def test_a_survey_takes_precedence_and_keeps_its_windows_far_away(monkeypatch):
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [AUTO]})
    f = {"key": "x", "a": [0, 0.3], "b": [10, 0.3], "z0": 0, "z1": 9, "certainty": 5, "wall": {"material": "enduit_lisse", "color": "#ffffff"},
         "openings": [{"t": "fenetre", "u": 5, "z": 2, "w": 1, "h": 1.5}, {"t": "soupirail", "u": 2, "z": 0.2, "w": 0.6, "h": 0.3}]}
    m = Mesh()
    wall(m)
    assert G.build(m, 0, "B1", "2B1", {"facades": [f]}, 2026) == 1
    st = G.dress({"facades": [f]}, "B1", "2B1", 2026)
    assert st["facades"] == [f]
    assert len(G.dress({}, "B1", "2B1", 2026)["facades"][0]["openings"]) == 6


def test_no_sill_below_the_ground(monkeypatch):
    """Rue en pente et volume qui descend sous la rue : aucune baie enterrée, ni de loin, ni de près, ni sur une fiche."""
    high = lambda x: 1.2 + 0.25 * np.asarray(x)  # noqa: E731
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: high(np.asarray(xy)[:, 0]))
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [AUTO]})
    st = G.dress({}, "B1", "2B1", 1932, "1932", 1900)
    near = [(o["u"], o["z"]) for f in st["facades"] for o in f["openings"] + f["extras"]]
    m = Mesh()
    wall(m)
    assert G.build(m, 0, "B1", "2B1", {}, 1932, "1932", 1900)
    a = m.arrays()
    far = a["P"][np.isin(a["M"], ("verre",))]
    assert len(near) >= 4 and all(z >= high(u) - 0.02 for u, z in near)
    assert (far[..., 2].min(1) >= high(far[..., 0].mean(1)) - 0.15).all()
    assert min(z for _, z in near) < 3  # le rez, coupé au ras du sol, reste là où il en reste assez


def test_nothing_painted_today_goes_back_in_time(monkeypatch):
    """Avant 2000 : ni la teinte ni le rez coloré de 2022 ; les baies restent, de certitude 2."""
    w = {**AUTO, "foot": [3.6, "#b07a60"]}
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [w]})
    now, old = (G.dress({}, "B1", "2B1", y)["facades"][0] for y in (2026, 1932))
    assert now["wall"]["color"] == "#e0d8c8" and now["zones"][0]["color"] == "#b07a60"
    assert old["wall"]["color"] != "#e0d8c8" and "zones" not in old and old["certainty"] == 2
    assert len(old["openings"]) == len(now["openings"])
    m = Mesh()
    wall(m)
    assert G.build(m, 0, "B1", "2B1", {}, 1932) == 6
    assert np.allclose(m.arrays()["T"][0], np.array([0xc0, 0xb0, 0xa0]) / 255)  # l'enduit du kit n'est pas repeint


def test_a_house_has_one_colour_per_side():
    side = lambda a, b, L, n: {"a": a, "b": b, "rows": [], "_base": np.array([L, 2.0, 8.0]), "_n": n}  # noqa: E731
    out = A.tints([side([0, 0], [5, 0], 80, 3000), side([5, 0], [9, 0], 90, 1000), side([9, 0], [9, 6], 60, 2000), {"a": [9, 6], "b": [0, 6], "rows": []}])
    assert out[0]["color"] == out[1]["color"] == A.hexa((82.5, 2, 8)) and out[2]["color"] == A.hexa((60, 2, 8))
    assert out[3]["color"] and not any(k.startswith("_") for w in out for k in w)  # un mur illisible prend la teinte de la maison


def test_a_house_of_another_time_does_not_borrow_todays_windows(monkeypatch):
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [AUTO]})
    assert G.measured({}, "B1", "2B1", 1932, 1900) and G.measured({"mass": {"type": "param"}}, "B1", "2B1", 2026, None)
    assert not G.measured({}, "B1", "2B1", 1895, 1900)  # pas encore bâtie
    assert not G.measured({"mass": {"type": "param"}}, "B1", "2B1", 1932, None)  # volume ancien, reconstitué à part


def test_pas_de_fenetre_au_dessus_du_toit():
    """Une aile plus basse que sur la maquette : ses fenêtres hautes flotteraient, elles partent ; les autres restent."""
    w = dict(a=[0, 0], b=[10, 0], z=[0, 15, 15], rows=[[1.0, 1.5, 2.0, 1.0, 3, 8.0, 1.0, 3], [9.0, 1.5, 2.0, 1.0, 3, 8.0, 1.0, 3]])
    basse = G.under(w, lambda p: 5.0 if p[0] > 5 else 12.0)  # aile basse à droite
    assert basse["rows"] == [[1.0, 1.5, 2.0, 1.0, 3, 8.0, 1.0, 3], [9.0, 1.5, 2.0, 1.0, 3]]
    assert G.under(w, lambda p: 12.0) is w and G.under(w, lambda p: None) is w


def test_deux_place_de_zurich_sans_fenetre_en_l_air():
    w = [x for x in G.measured({"mass": {"type": "lod2"}}, "B105", "2B812809", 2026, None) if math.dist(x["a"], [12.3, 145.1]) < 1]
    assert w and all(q[0] + q[1] < 8.5 for x in w for q in x["rows"])


def test_unread_walls_keep_the_usual_windows_far_away(monkeypatch):
    """Un mur que rien ne décrit porte au niveau 2 les fenêtres que le kit y perce au niveau 1 ; un mur aveugle reste nu."""
    from krut import param, roof

    seen, laid = [], []
    monkeypatch.setattr(roof, "emit_wall", lambda m, V, a, t, U, mat, tint, ops, lod, skin=(): seen.extend((round(float(a[0]), 1), round(float(a[1]), 1), *(round(float(x), 2) for x in o[:4])) for o in ops))
    monkeypatch.setattr(G, "dress_wall", lambda m, skin, w, epoch: laid.extend((round(float(w["a"][0]), 1), round(float(w["a"][1]), 1), *(round(float(x), 2) for x in o[:4])) for o in w["ops"]) or 0)
    st = {"mass": {"type": "param", "footprint": [[0, 0], [12, 0], [12, 9], [0, 9]], "ground": 0.0, "eaves": 8.5, "ridge": 13.0, "roof": "deux_pans"}}
    m = Mesh()
    m.epoch = None
    r = param.build(m, st, 1, ())
    low = [o for o in seen if o[3] + o[5] < 8.5]
    monkeypatch.setattr(G, "table", lambda b: {})
    G.build(Mesh(), 0, "B1", "H1", st, 1932, None, None, 2, [r], ())
    assert len(low) > 10 and set(low) <= set(laid)
    laid.clear()
    monkeypatch.setattr(G, "table", lambda b: {"H1": [{**AUTO, "a": [0, 0], "b": [12, 0], "rows": []}]})
    G.build(Mesh(), 0, "B1", "H1", st, 2026, None, None, 2, [r], ())
    assert laid and not any(o[1] == 0 and o[0] == 0 for o in laid)


def test_a_tower_above_a_low_wing_has_windows_far_away(monkeypatch):
    from krut import roof

    laid = []
    monkeypatch.setattr(G, "dress_wall", lambda m, skin, w, epoch: laid.extend((w["a"][0], *o[:4]) for o in w["ops"]) or 0)
    monkeypatch.setattr(G, "table", lambda b: {})
    flat_ = lambda z: roof.Plane((0.0, 0.0, z), "gravier", (0.5, 0.5, 0.5))  # noqa: E731
    from shapely.geometry import box

    r = roof.Roof(planes=[flat_(4.0), flat_(16.0)], cells=[(box(0, 0, 10, 10), 0), (box(10, 0, 20, 10), 1)], ground=0.0, source="param")
    G.build(Mesh(), 0, "B1", "H1", {"mass": {"type": "param"}}, 1932, None, None, 2, [r], ())
    up = [o for o in laid if abs(o[0] - 10) < 0.01 and o[2] > 4]
    assert len({round(o[2], 1) for o in up}) >= 3  # plusieurs étages au-dessus de l'aile


def test_level_one_is_capped_and_no_window_is_lost(monkeypatch):
    rows = [[1.0 + 3 * k, 1.6, *(x for u in range(1, 16) for x in (2 * u, 1.0, 3))] for k in range(4)]
    big = {**AUTO, "b": [32, 0], "z": [0, 13, 13], "rows": rows}
    small = {**big, "a": [32, 12], "b": [0, 12], "rows": rows[:2]}
    monkeypatch.setattr(G, "table", lambda b: {"2B1": [big, small]})
    st = G.dress({}, "B1", "2B1", 2026, lod=1)
    near, far = sum(len(f["openings"]) for f in st["facades"]), sum(len(f.get("_loin", ())) for f in st["facades"])
    assert G.EACH * near <= G.NEAR and near + far == 90
    assert not any("_loin" in f for f in G.dress({}, "B1", "2B1", 2026, lod=0)["facades"])


def test_far_glass_is_as_bright_as_a_near_window():
    """Le site n'affiche que 35 % du verre : vitre et menuiserie mêlées doivent garder la clarté des niveaux proches."""
    from krut.roof import linear

    assert 0.28 < 0.35 * linear(G.pane()).mean() < 0.4
    assert 0.35 * linear(G.pane("#3a2c22")).mean() < 0.2  # menuiserie sombre


def scanned(out, dz, clear=True):
    """Points laser d'un mur de 10 m sur 9, avancé de `out`, dont les baies d'AUTO sont en vrai `dz` plus haut."""
    r = np.random.default_rng(2)
    n = 1500
    face = np.c_[r.uniform(0, 10, n), np.full(n, -out) + r.normal(0, 0.01, n), r.uniform(0, 9, n)]
    low = [np.c_[r.uniform(u - 0.45, u + 0.45, 12), -out + r.uniform(0.1, 0.25, 12), z + dz + r.uniform(0, 0.08, 12)] for z in (1.0, 4.0) for u in (2, 5, 8)]
    return np.concatenate([face, *low] if clear else [face])


def test_heights_follow_the_laser_only_when_it_is_clear():
    a, b, cells = np.array([0.0, 0.0]), np.array([10.0, 0.0]), [(u, z, 1.0) for z in (1.0, 4.0) for u in (2, 5, 8)]
    dz, sure = A.lift(scanned(0.0, 0.0), a, b, [0, 9, 9], cells)
    assert sure and dz == pytest.approx(0.0, abs=0.08)
    dz, sure = A.lift(scanned(1.0, 0.9), a, b, [0, 9, 9], cells)  # avant-corps
    assert sure and dz == pytest.approx(0.9, abs=0.08)
    assert A.lift(scanned(0.0, 0.0, False), a, b, [0, 9, 9], cells) == (0.0, False)
    dz, sure = A.lift(scanned(1.0, 0.9, False), a, b, [0, 9, 9], cells)  # aucun appui touché : l'avancée seule, non vérifiée
    assert not sure and dz == pytest.approx(1.0, abs=0.05)


def test_a_shift_never_pushes_a_window_into_the_roof_or_the_pavement():
    rows = [[1.0, 1.6, 2, 1.0, 3], [6.5, 1.6, 2, 1.0, 3]]
    assert A.fits(rows, [0, 9, 9], 0.0, 0.8) and A.fits(rows, [0, 9, 9], 0.0, -0.9)
    assert not A.fits(rows, [0, 9, 9], 0.0, 1.1) and not A.fits(rows, [0, 9, 9], 0.0, -1.4)
    assert A.fits(rows, [0, 9, 14], 0.0, 1.1)  # pignon


def test_only_plain_plaster_makes_a_blind_wall():
    W = painted([])
    assert A.bare(W, 0.0, 11.9)
    assert not A.bare(painted([], hide=(1, 9, 1, 9)), 0.0, 11.9)  # un arbre devant
    W.im[:] = (70, 70, 72)  # cour sombre ou toit d'ardoise à l'ombre
    W.lab = A.lab(W.im)
    assert not A.bare(W, 0.0, 11.9)


def test_a_nearly_empty_wall_needs_aligned_windows():
    w = lambda *q: [(u, z, 1.0, 1.6, 3.0, True) for u, z in q]  # noqa: E731
    assert A.scant([], 2) and A.scant(w((2, 3), (7, 8)), 20) and A.scant(w((2, 3), (7, 8), (12, 5)), 20)
    assert not A.scant(w((2, 3), (2, 6), (2, 9)), 20)  # pignon à une travée
    assert not A.scant(w((2, 3)), 3)  # petit mur


def test_a_window_is_cut_at_the_ground():
    assert A.above([(2.0, 1.0, 1.0, 1.6, 3.0, True)], 1.5) == []  # presque entièrement enterrée
    u, z, w, h, *_ = A.above([(2.0, 1.0, 1.0, 1.6, 3.0, True)], 0.6)[0]
    assert z - h / 2 == pytest.approx(0.6) and z + h / 2 == pytest.approx(1.8)


def test_budget_far_away():
    ops = [(u, z, 0.9, 1.5, None, "#ffffff", "tour") for z in range(1, 25, 3) for u in np.arange(1, 14, 1.2)]
    assert 2 * len(G.merged(ops, G.BUDGET)) <= G.BUDGET
    few = ops[:20]
    assert G.merged(few, G.BUDGET) == few


@pytest.mark.parametrize("f", sorted((ROOT / "data" / "auto").glob("B*.json")), ids=lambda f: f.stem)
def test_data(f):
    """Mesures seules, certitude 3 au plus, baies dans leur mur."""
    import json

    d = json.loads(f.read_text())
    assert d["source"] == "maquette-2022"
    for walls in d["walls"].values():
        for w in walls:
            L = math.dist(w["a"], w["b"])
            assert w["certainty"] in (2, 3) and "shutters" not in w
            low = A.ground(np.array(w["a"]), np.array(w["b"])) if (A.WORK / "rasters.npz").exists() else None
            for u, z, ww, h, c in G.cells(w):
                assert low is None or z >= low - 0.02  # aucun appui sous le sol
                assert c in (1, 2, 3) and 0 <= u <= L and 0.3 < ww < 4 and 0.4 < h < 4


def test_rez_de_chaussee_suppose(monkeypatch):
    """2026 : la porte, la vitrine et l'enseigne du métier s'ajoutent à un mur aveugle, notés supposés ; les époques passées n'en reçoivent rien."""
    w = {"a": [0, 0], "b": [10, 0], "z": [0, 9, 9], "certainty": 3, "rows": [[3.5, 1.5, 2, 1, 3, 5, 1, 3, 8, 1, 3]]}
    ops = [[5.0, 0.02, 1.0, 2.4, "b"], [2.8, 0.55, 2.2, 1.9, "v", "BOULANGERIE"], [7.2, 0.55, 2.2, 1.9, "v", ""]]
    monkeypatch.setattr(G, "table", lambda block: {"2B1": [w]})
    monkeypatch.setattr(G, "rez", lambda: {("2B1", 0, 0, 10, 0): ops})
    monkeypatch.setattr(G, "foot", lambda e, a, b, z: lambda u: np.zeros(np.shape(u)))
    now, old = (G.dress({}, "B1", "2B1", y)["facades"][0] for y in (2026, 1932))
    assert sorted(o["t"] for o in now["openings"]) == ["fenetre"] * 3 + ["porte"] + ["vitrine"] * 2 and now["certainty"] == 1
    assert next(o for o in now["openings"] if o["t"] == "porte")["door"]["style"] == "vitree"
    assert [s["text"] for s in now["signs"]] == ["BOULANGERIE"] and 0 < now["signs"][0]["u"] and now["signs"][0]["u"] + now["signs"][0]["w"] < 10
    assert len(old["openings"]) == 3 and "signs" not in old


def test_rez_dans_les_murs():
    """data/rez.json : chaque baie tient dans son mur et ne chevauche aucune autre."""
    walls = json.loads((G.DATA.parent / "rez.json").read_text())["walls"]
    assert len(walls) > 300
    for W in walls.values():
        for w in W:
            L, ops = math.dist(w["a"], w["b"]), w["ops"]
            assert all(o[0] - o[2] / 2 > 0.1 and o[0] + o[2] / 2 < L - 0.1 and o[3] > 0.6 for o in ops)
            for i, p in enumerate(ops):
                assert not any(abs(p[0] - q[0]) < (p[2] + q[2]) / 2 and p[1] < q[1] + q[3] and q[1] < p[1] + p[3] for q in ops[i + 1:])


def test_facade_sous_le_toit():
    """Un mur que la maquette monte au-dessus de l'égout est ramené sous les tuiles ; un pignon et un mur à la bonne hauteur ne bougent pas."""
    w = {"a": [0, 0], "b": [10, 0], "z": [2, 18, 18], "rows": []}
    c = G.capped(w, lambda p: 14.0 + abs(p[1]))
    assert 13.7 < c["z"][1] < 14 and c["z"][2] == c["z"][1] and w["z"][1] == 18
    assert G.capped(w, lambda p: 18.0) is w
    pignon = {**w, "z": [2, 12, 18]}
    assert G.capped(pignon, lambda p: 18 - 1.2 * abs(p[0] - 5)) is pignon
    assert G.capped(w, lambda p: None) is w  # aucun toit connu à cet endroit
