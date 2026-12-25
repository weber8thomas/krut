"""Dépliage de la page de lumière : aucun triangle sans texel, aucun texel partagé par deux endroits."""
import numpy as np
import pytest

from krut import bake


def shredded_wall(width=12.0, height=14.0, n=500, seed=3):
    """Mur plan découpé en bandes très fines, sans arêtes communes, comme un mur vieilli."""
    rng = np.random.default_rng(seed)
    x = np.sort(np.r_[0, width, rng.uniform(0, width, n)])
    tris = []
    for a, b in zip(x, x[1:]):
        c = rng.uniform(0.2, 0.8) * height
        for lo, hi in ((0, c), (c, height)):
            p, q, r, s = (a, 0, lo), (b, 0, lo), (b, 0, hi), (a, 0, hi)
            tris += [(p, q, r), (p, r, s)]
    return np.array(tris, "f8")


def scene():
    wall = shredded_wall()
    side = wall[..., [1, 0, 2]] * [1, -1, 1] + [0, -3, 0]  # second mur, perpendiculaire
    th = np.linspace(0, np.pi / 2, 13)
    arc = np.c_[30 + 4 * np.cos(th), 4 * np.sin(th)]  # mur courbe
    tower = [t for p, q in zip(arc, arc[1:]) for t in (((*p, 0), (*q, 0), (*q, 9)), ((*p, 0), (*q, 9), (*p, 9)))]
    chips = np.array([[(50 + i, 0, 0), (50.05 + i, 0, 0), (50 + i, 0, 0.05)] for i in range(40)], "f8")  # éclats isolés
    P = np.concatenate([wall, side, np.array(tower, "f8"), chips])
    B = np.r_[np.zeros(len(wall) + len(side), int), np.ones(len(tower), int), np.full(len(chips), 2)]
    return P, B, len(chips)


@pytest.mark.parametrize("size", [256, 1024])
def test_every_wall_receives_light(size):
    P, B, chips = scene()
    uv, tpm, small = bake.unwrap(P, size, B)
    assert uv.min() >= 0 and uv.max() <= 1
    assert small[-chips:].all() and not small[:-chips].any()  # seuls les éclats quittent la page
    # un mur haché reste une seule pièce : même échelle partout
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    s = np.sqrt(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])[~small] / a[~small]) * size / tpm
    assert 0.6 < s.min() and s.max() < 1.7


def test_no_texel_is_shared():
    P, B, _ = scene()
    size = 512
    uv, tpm, small = bake.unwrap(P, size, B)
    rng = np.random.default_rng(0)
    k = rng.choice(np.flatnonzero(~small), 60000)
    w = rng.dirichlet([1, 1, 1], len(k))
    p, t = (P[k] * w[..., None]).sum(1), np.floor((uv[k] * w[..., None]).sum(1) * size).astype(int)
    key = t[:, 0] * size + t[:, 1]
    o = np.argsort(key)
    same = key[o][1:] == key[o][:-1]
    assert np.linalg.norm(p[o][1:] - p[o][:-1], axis=1)[same].max() < 3 / tpm


def test_thin_strips_are_lit_by_vertex():
    """Une bande plus fine qu'un texel, pliée à l'angle de deux murs, ne reste pas dans la page."""
    P, B, chips = scene()
    n, size = len(P), 256
    strip = np.array([[(12, 0, z), (12.03, 0.03, z), (12.03, 0.03, z + 2)] for z in range(0, 12, 2)]
                     + [[(12, 0, z), (12.03, 0.03, z + 2), (12, 0, z + 2)] for z in range(0, 12, 2)], "f8")
    frame = [((0, 20, 0), (3, 20, 0), (3, 20, 0.02)), ((0, 20, 0), (3, 20, 0.02), (0, 20, 0.02))]  # cadre dans le plan d'un petit mur
    wall = [((0, 20, 5), (3, 20, 5), (3, 20, 9)), ((0, 20, 5), (3, 20, 9), (0, 20, 9))]
    P = np.concatenate([P, strip, np.array(frame + wall, "f8")])
    B = np.r_[B, np.zeros(len(strip), int), np.full(4, 3)]
    uv, tpm, small = bake.unwrap(P, size, B)
    assert small[n:-2].all() and not small[-2:].any()
    on = ~small
    assert not bake._unlit(uv[on] * size, np.arange(on.sum()) * 0, reach=3).any()


def test_feuillage_laisse_passer_la_lumiere():
    """Le revers d'une feuille au soleil reçoit de la lumière, celui d'une planche presque rien."""
    q = np.array([[[-1, -1, 3], [1, -1, 3], [1, 1, 3]], [[-1, -1, 3], [1, 1, 3], [-1, 1, 3]]], "f8")[:, ::-1]  # face vers le bas
    lit = {}
    for mat in ("feuillage", "bois_peint"):
        arr = dict(P=q, N=np.tile([0.0, 0, -1], (2, 3, 1)), T=np.full((2, 3), 0.4), M=np.array([mat] * 2), B=np.zeros(2, int), LM=np.zeros(2, bool))
        r = bake.bake(arr, sun=dict(az=196, el=47, strength=3.6, angle=0.5, color=(1, 1, 1)), sky=dict(color=(0.6, 0.7, 0.9), strength=0.0), size=64, samples=16)
        lit[mat] = float(sum(r["vx"][k] for k in ("ciel", "rebond")).mean())
    assert lit["feuillage"] > 0.1 > 5 * lit["bois_peint"]


def test_mur_bombe_reste_d_une_piece_et_sa_plinthe_a_part():
    """Un vieux mur ondule de quelques centimètres : une seule pièce. Une plinthe posée devant lui en est une autre."""
    x, z = np.meshgrid(np.linspace(0, 12, 25), np.linspace(0, 9, 19))
    y = 0.03 * np.sin(x * 0.9) * np.sin(z * 0.7)
    G = np.stack([x, y, z], -1)
    a, b, c, d = G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]
    wall = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)])
    base = np.array([[(0, -0.05, 0), (12, -0.05, 0), (12, -0.05, 1)], [(0, -0.05, 0), (12, -0.05, 1), (0, -0.05, 1)]], "f8")
    lab, frames = bake._planes(np.concatenate([wall, base]), np.zeros(len(wall) + 2, int))
    main = np.bincount(lab[:-2][lab[:-2] >= 0]).argmax()
    assert (lab[:-2] == main).mean() > 0.8
    assert (lab[-2:] >= 0).all()
    P = np.concatenate([wall, base])
    size = 512
    uv, tpm, small = bake.unwrap(P, size)
    rng = np.random.default_rng(1)
    k = rng.choice(np.flatnonzero(~small), 40000)
    w = rng.dirichlet([1, 1, 1], len(k))
    p, t = (P[k] * w[..., None]).sum(1), np.floor((uv[k] * w[..., None]).sum(1) * size).astype(int)
    o = np.argsort(t[:, 0] * size + t[:, 1])
    same = (t[o][1:] == t[o][:-1]).all(1)
    assert np.linalg.norm(p[o][1:] - p[o][:-1], axis=1)[same].max() < 3 / tpm


def test_mur_cache_par_un_volet_reprend_la_lumiere_voisine():
    """Un volet plaqué à 4 cm rend noir le mur derrière lui ; ce noir ne doit pas rester dans la page."""
    def quad(a, b, c, d):
        return [(a, b, c), (a, c, d)]

    wall = quad((0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3))
    leaf = quad((1, -0.04, 0.8), (2, -0.04, 0.8), (2, -0.04, 2.2), (1, -0.04, 2.2)) + quad((1, -0.039, 0.8), (1, -0.039, 2.2), (2, -0.039, 2.2), (2, -0.039, 0.8))
    P = np.array(wall + leaf, "f8")
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    lm = np.array([True] * 2 + [False] * 4)
    arr = dict(P=P, N=np.repeat(n[:, None], 3, 1), T=np.full((6, 3), 0.6), M=np.array(["enduit_lisse"] * 2 + ["bois_peint"] * 4), B=np.ones(6, int), LM=lm)
    r = bake.bake(arr, size=128, samples=32)
    x = np.linspace(1.1, 1.9, 9)
    seen = []
    h = np.linspace(1.0, 2.0, 9)
    # derrière le volet ; au ras du volet, dans son ombre ; mur nu
    for q in (np.c_[x, 0 * x, h], np.c_[np.full(9, 2.012), 0 * x, h], np.c_[x + 1.6, 0 * x, h]):
        for p in q:  # texel du point, par les barycentriques du triangle qui le contient
            for k in range(2):
                a, b, c = P[k][:, [0, 2]]
                w = np.linalg.solve(np.array([b - a, c - a]).T, p[[0, 2]] - a)
                if min(w[0], w[1], 1 - w.sum()) > -1e-9:
                    t = r["uv"][k][0] * (1 - w.sum()) + r["uv"][k][1] * w[0] + r["uv"][k][2] * w[1]
                    seen.append(r["lm"]["ciel"][int((1 - t[1]) * 128), int(t[0] * 128)].mean())
                    break
    hid, edge, bare = np.mean(seen[:9]), np.mean(seen[9:18]), np.mean(seen[18:])
    assert bare > 0.2 and edge < bare
    assert 0.75 * edge < hid < bare  # sans la reprise : environ 0,07 fois le mur nu


def test_pied_de_mur_enterre_n_assombrit_pas_ce_qui_depasse():
    """Le mur et une plinthe descendent 40 cm sous le trottoir : leur partie enterrée ne doit pas rester noire."""
    def quad(a, b, c, d):
        return [(a, b, c), (a, c, d)]

    P = np.array(quad((0, 0, -0.4), (4, 0, -0.4), (4, 0, 3), (0, 0, 3)) + quad((0, -3, 0), (4, -3, 0), (4, 0, 0), (0, 0, 0))
                 + quad((-1, -3, -0.41), (5, -3, -0.41), (5, 1, -0.41), (-1, 1, -0.41)) + quad((-1, -3, -0.41), (5, -3, -0.41), (5, -3, 0), (-1, -3, 0))
                 + quad((0, 0, -0.41), (0, -3, -0.41), (0, -3, 0), (0, 0, 0)) + quad((4, -3, -0.41), (4, 0, -0.41), (4, 0, 0), (4, -3, 0))
                 + quad((1, -0.02, -0.4), (1.3, -0.02, -0.4), (1.3, -0.02, 0.2), (1, -0.02, 0.2)), "f8")
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    arr = dict(P=P, N=np.repeat(n[:, None], 3, 1), T=np.full((14, 3), 0.6), M=np.array(["enduit_lisse"] * 2 + ["dalle_granit"] * 10 + ["bois_peint"] * 2),
               B=np.array([1] * 2 + [0] * 10 + [1] * 2), LM=np.array([True] * 12 + [False] * 2))
    r = bake.bake(arr, size=256, samples=32)
    v = r["vx"]["ciel"][12:].max(-1)
    low = P[12:, :, 2] < 0
    assert v[low].min() > 0.5 * v[~low].mean()
    a, b, c = P[0]  # au milieu du mur : 10 cm sous le trottoir, 10 cm au-dessus
    val = []
    for z in (-0.1, 0.1):
        w = np.linalg.solve(np.array([(b - a)[[0, 2]], (c - a)[[0, 2]]]).T, np.array([3.0, z]) - a[[0, 2]])
        t = r["uv"][0][0] * (1 - w.sum()) + r["uv"][0][1] * w[0] + r["uv"][0][2] * w[1]
        val.append(r["lm"]["ciel"][int((1 - t[1]) * 256), int(t[0] * 256)].mean())
    assert val[0] > 0.7 * val[1] > 0.1


def test_many_tiny_pieces_do_not_push_the_scale_to_its_limit():
    """Des milliers de menues pièces : la finesse reste celle que la page permet, et les grands murs sont éclairés."""
    wall = shredded_wall(width=40.0)
    n = 6000
    x, y = np.arange(n) % 100 * 2.0, np.arange(n) // 100 * 2.0 + 50
    a = np.stack([x, y, np.zeros(n)], -1)
    tiles = np.stack([a, a + [0.9, 0, 0], a + [0.9, 0.9, 0]], 1)
    P = np.concatenate([wall, tiles])
    uv, tpm, small = bake.unwrap(P, 256, np.r_[np.zeros(len(wall), int), np.arange(1, n + 1)])
    assert tpm < 20
    assert not small[:len(wall)].any()


def test_sol_ondule_sans_facettes():
    """Un pavage à peine ondulé, aux normales lisses, reçoit une lumière lisse : pas un ton par triangle."""
    n = 6
    Z = np.random.default_rng(4).uniform(-0.05, 0.05, (n + 1, n + 1))  # 2 à 3 degrés sur des mailles de 2 m
    v = lambda i, j: (2 * i, 2 * j, Z[i, j])
    P = np.array([t for i in range(n) for j in range(n) for t in ((v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i + 1, j + 1), v(i, j + 1)))], "f8")
    ecart = []
    for lisse in (True, False):
        f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        N = np.tile([0.0, 0, 1], (len(P), 3, 1)) if lisse else np.repeat((f / np.linalg.norm(f, axis=1)[:, None])[:, None], 3, 1)
        k = len(P)
        r = bake.bake(dict(P=P, N=N, T=np.full((k, 3), 0.6), M=np.array(["dalle_granit"] * k), B=np.zeros(k, int), LM=np.ones(k, bool)), size=256, samples=32)
        c = r["uv"][r["uv"].any((1, 2))].mean(1)
        s = r["lm"]["soleil"][((1 - c[:, 1]) * 256).astype(int), (c[:, 0] * 256).astype(int)].mean(-1)
        assert s.mean() > 0.2
        ecart.append(s.std() / s.mean())
    assert ecart[0] < 0.4 * ecart[1], ecart
