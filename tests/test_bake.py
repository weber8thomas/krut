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
