"""Sols modélisés : asphalte, pavés et dalles de béton, dalles de granit et de grès, bordure.

Modèles : panoramas de 2026 redressés au sol (rues des Bouchers, Sainte-Madeleine, d'Austerlitz, du Renard Prêchant), pour
le format des pièces, le contraste des grains et la saleté des joints.
"""
from __future__ import annotations

from functools import wraps

import numba as nb
import numpy as np

from .divers import scan
from .murs import arris, blocs, inset, random_cuts, reduce
from .outils import add_slopes, blur, grid, mix, noise, normal, occlusion, photo, rand, smooth
from .paves import joints
from .scans import ph, resize


def double(f):
    """Calcule à deux fois la définition, puis réduit : les grains de quelques millimètres ne crénèlent pas."""
    @wraps(f)
    def g(px=2048, ss=2):
        size, m = f(px * ss)
        return size, reduce(m, ss)
    return g


@nb.njit(parallel=True, fastmath=True)
def _grains(n, m, jx, jy, ray):
    """Grains serrés, un par case d'une grille de m x m cases. -> numéro du grain, distance au bord en cases."""
    I, D = np.empty((n, n), np.int32), np.empty((n, n), np.float32)
    for i in nb.prange(n):
        y = (i + 0.5) / n * m
        cy = int(y)
        for j in range(n):
            x = (j + 0.5) / n * m
            cx = int(x)
            a, b, q = 1e9, 1e9, 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    k = ((cy + dy) % m) * m + (cx + dx) % m
                    d = np.hypot(x - cx - dx - jx[k], y - cy - dy - jy[k]) - ray[k]
                    if d < a:
                        a, b, q = d, a, k
                    elif d < b:
                        b = d
            I[i, j], D[i, j] = q, (b - a) / 2
    return I, D


def grains(px, size, d, seed):
    """Granulat de diamètre moyen d (m). -> numéro du grain, distance au bord en mètres."""
    m = int(round(size / d))
    rng = np.random.default_rng(seed)
    I, D = _grains(px, m, *rng.uniform(0.08, 0.92, (2, m * m)).astype("f4"), rng.uniform(-0.18, 0.18, m * m).astype("f4"))
    return I, D * d


def taches(px, size, n, r0, r1, seed):
    """n disques irréguliers (gommes, gouttes) de rayon r0 à r1, en mètres. -> masque."""
    rng = np.random.default_rng(seed)
    m = np.zeros((px, px), "f4")
    s = size / px
    for _ in range(n):
        r = rng.uniform(r0, r1) / s
        k = int(r * 1.6) + 2
        x, y = rng.integers(0, px, 2)
        v, u = np.mgrid[-k:k + 1, -k:k + 1].astype("f4")
        a, p, e = np.arctan2(v, u), rng.uniform(0, 6.28, 3), rng.uniform(0.85, 1.2)
        q = np.hypot(u * e, v / e) / r + 0.10 * np.sin(2 * a + p[0]) + 0.07 * np.sin(3 * a + p[1]) + 0.05 * np.sin(5 * a + p[2])
        ij = np.ix_((y + np.arange(-k, k + 1)) % px, (x + np.arange(-k, k + 1)) % px)
        m[ij] = np.maximum(m[ij], smooth(1.05, 0.85, q) * rng.uniform(0.4, 1))
    return m


def egalise(A, sigma, k=0.9):
    """Retire les taches plus larges que sigma (px) : elles se reverraient à chaque répétition."""
    l = blur(A.mean(-1), sigma)
    return A * (l.mean() / l)[..., None] ** k


@double
def asphalte(px, seed=511):
    """Enrobé usé : granulat clair de 6 à 9 mm à nu entre un liant sombre, creux ouverts, poussière."""
    size = 4.0
    step = size / px
    I, d = grains(px, size, 0.0070, seed)
    J, e = grains(px, size, 0.0032, seed + 1)
    f1, f2, f3 = noise(px, 300, 1900, seed + 2, 0.3), noise(px, 40, 400, seed + 3, 0.9), noise(px, 6, 60, seed + 4, 1.0)
    # Un grain sur cinq reste sous le liant ; les autres vont du gris au beige, quelques-uns presque blancs.
    nu = smooth(0.18, 0.24, rand(I, 1) - 0.03 * f3)
    t = rand(I, 2)
    ton = 0.15 + 0.17 * t + 0.20 * smooth(0.90, 1.0, t)
    chaud = rand(I, 3, -1, 1)[..., None] * np.array([0.09, 0.0, -0.10], "f4") + 1
    pierre = (ton * (1 + 0.10 * f1))[..., None] * chaud * np.array([1.06, 1.0, 0.88], "f4")
    liant = (0.115 + 0.09 * rand(J, 4) + 0.03 * f1)[..., None] * np.array([1.0, 0.97, 0.92], "f4")
    bord = smooth(0.0002, 0.0011, d) * nu
    creux = smooth(1.0, 2.0, 0.75 * f2 + 0.75 * f1) * (1 - 0.7 * bord)
    A = mix(liant, pierre, bord)
    A = mix(A, A * 0.35, creux)
    poussiere = np.array([0.24, 0.215, 0.17], "f4")
    A = mix(A, poussiere, np.clip(0.16 + 0.07 * f3, 0, 0.35) * (1 - 0.5 * creux))
    H = bord * (0.0004 + 0.0009 * rand(I, 5)) * arris(d, 0.0030) + 0.00025 * arris(e, 0.0014) - 0.0022 * creux + 0.00012 * f1 + 0.0005 * f3
    N = normal(H, step)
    O = occlusion(H, step, 0.012)
    A = egalise(A * (0.7 + 0.3 * O)[..., None], px / size * 0.25)
    R = np.clip(0.93 - 0.16 * bord * rand(I, 6) + 0.02 * f1, 0.55, 1)
    return size, dict(A=A, N=N, O=O, R=R, M=np.zeros((px, px), "f4"), H=H)


def _dalles(px, size, heights, cuts, seed, joint, arete, tons, val, grain, contraste, relief, mousse, creuse=0.0, ebreche=0.0, fendues=0.0,
            chaud=0.02, gommes=0, cristaux=False, dessin=None, sable=1.0, rug=0.86, bed=0.0, roche=0.35, sans_rang=False):
    """Pièces posées à joints ouverts.

    tons : palette linéaire, une couleur par pièce ; val : écart de clarté entre pièces. grain : diamètre du granulat (m),
    contraste : écart de clarté entre grains. creuse : creux d'usure au milieu (m). ebreche : force des éclats d'arête.
    fendues : part des pièces fendues. dessin : déformation des coordonnées, pour des pièces emboîtées. bed : litage du grès. roche : force du
    grain photographié."""
    U, V = grid(px, size)
    step = size / px
    k = max(int(round(size / 1.55)), 1)
    f1, f2, f3 = noise(px, 60 * k, 480 * k, seed + 1, 0.3), noise(px, 8 * k, 110 * k, seed + 2, 1.0), noise(px, 2 * k, 14 * k, seed + 3, 1.0)
    if dessin:
        U, V = dessin(U, V)
    I, X, Y, W, Z = blocs(U + 0.0006 * f2, V + 0.0006 * np.roll(f2, px // 3, 0), size, heights, cuts)
    # Pièces jamais tout à fait droites.
    a = 0.0 if sans_rang else rand(I, 1, -0.004, 0.004)
    X, Y = X + a * (Y - Z / 2), Y - a * (X - W / 2)
    d = inset(X, Y if not sans_rang else np.full_like(Y, 0.5), W, Z if not sans_rang else np.ones_like(Z), joint * (0.75 + 0.5 * rand(I, 2)), arete)
    if ebreche:
        fe = noise(px, 9 * k, 50 * k, seed + 7, 1.1)
        eclat = np.maximum(np.maximum(fe, np.roll(fe, px // 5, 1)) - 0.9, 0)
        d = d - ebreche * eclat * smooth(0.030, 0.0, d) - 0.0009 * fe * min(ebreche * 200, 1)
    face = smooth(0.0, 0.0016, d)
    # Fente en travers de la pièce, légèrement sinueuse.
    fente = np.zeros_like(d)
    if fendues:
        p = rand(I, 3, 0.25, 0.75) * W + rand(I, 4, -0.5, 0.5) * (Y - Z / 2) + 0.004 * f2 + 0.008 * f3
        fente = smooth(0.0022, 0.0006, np.abs(X - p)) * (rand(I, 5) < fendues)

    G, g = grains(px, size, grain, seed + 5)
    q = rand(G, 6)
    if cristaux:  # granit : quartz gris, feldspath clair, mica noir
        ton = np.where(q < 0.13, 0.30, np.where(q < 0.48, 0.80, np.where(q < 0.92, 1.12, 1.45))).astype("f4")
        ton = 1 + contraste * (ton - 1)
    else:
        # Béton sablé ou grès : grains clairs, et des trous d'aiguille sombres.
        ton = 1 + contraste * (np.exp(0.45 * (2 * q - 1)) - 1.03 - 0.34 * smooth(0.12, 0.04, q)) * smooth(0, 0.0007, g)
    ph_, sl = photo(resize(ph("rock_surface"), 2048), 1.7, X, Y, I, seed, 130)
    cols = np.array(tons, "f4")
    c = cols[(rand(I, 7) * len(cols)).astype(int) % len(cols)]
    lit = noise(px, 4 * k, 220 * k, seed + 6, 1.0, aspect=8) if bed else 0.0
    c = c * (ton * (1 + val * rand(I, 8, -1, 1) + 0.04 * f2 + 0.03 * f1 + bed * lit))[..., None] * ph_ ** roche
    c = c * (1 + chaud * rand(I, 9, -1, 1)[..., None] * np.array([1, 0, -1], "f4"))

    Aj, Nj, Hj, t = joints(px, size, seed + 20, k, mousse)
    Aj = Aj * sable
    # Crasse au bord des pièces, gommes et gouttes sur le dessus.
    sale = smooth(0.022, 0.0, d + 0.004 * f3) * np.clip(0.42 + 0.22 * f3, 0, 1)
    c = mix(c, c * 0.62 + 0.10 * Aj, sale)
    if creuse:  # taches de pas et d'eau, propres à chaque dalle, et trous du grès
        c = c * (1 + 0.10 * smooth(-1.5, 1.5, np.roll(f3, px // 7, 0)) - 0.05 - 0.45 * smooth(1.6, 2.6, 0.6 * f1 + 0.8 * f2))[..., None]
    if gommes:
        c = mix(c, c * np.array([0.52, 0.50, 0.48], "f4"), taches(px, size, gommes, 0.007, 0.016, seed + 8))
    m = face * (1 - fente)
    A = mix(Aj * mix(np.float32(0.72), np.float32(1.0), t)[..., None], c, m)

    x, y = X / W - 0.5, 0.0 if sans_rang else Y / Z - 0.5
    H = relief * arris(d, arete) + rand(I, 10, 0, 0.0014) + (x * rand(I, 11, -1, 1) + y * rand(I, 12, -1, 1)) * 0.0022
    H = H - creuse * (1 - 4 * x * x) * (1 - 4 * y * y) * rand(I, 13) + grain * 0.09 * ton * arris(g, grain * 0.4) + 0.00010 * f1 + (creuse > 0) * (0.0006 * f2 - 0.0016 * smooth(1.6, 2.6, 0.6 * f1 + 0.8 * f2))
    H = mix(Hj * 0.6 + 0.0005, H, m)
    H = blur(H, 0.7)
    N = normal(H, step)
    N = add_slopes(N, sl * m[..., None] * 0.5 * roche + (Nj[..., :2] / np.maximum(Nj[..., 2:], 0.3)) * (1 - m)[..., None] * 0.4, 1.0)
    O = occlusion(H, step, 0.02)
    A = egalise(A * (0.72 + 0.28 * O)[..., None], px / size * 0.35)
    R = np.clip(mix(np.float32(0.95), rug + 0.05 * f3 * (creuse > 0) + 0.03 * f1 - 0.05 * smooth(0.02, 0.06, d), m), 0.4, 1)
    return size, dict(A=A, N=N, O=O, R=R, M=np.zeros((px, px), "f4"), H=H)


def _rangs(size, pas, largeur, ecart, seed, demi=True):
    """Rangs réguliers, joints décalés au hasard d'un rang à l'autre, jamais alignés."""
    rng = np.random.default_rng(seed)
    n, k = int(round(size / pas)), int(round(size / largeur))
    out, o = [], 0.0
    for _ in range(n):
        o += largeur * (0.5 + rng.uniform(-0.18, 0.18)) if demi else 0.0
        w = rng.uniform(1 - ecart, 1 + ecart, k)
        out.append(np.r_[0, np.cumsum(w)[:-1]] * size / w.sum() + o)
    return [pas] * n, out


@double
def pave_beton(px, seed=531):
    """Pavés de béton de 20 x 21 cm en rangs, dessus sablé, mousse par endroits dans les joints (rue Sainte-Madeleine, 2026)."""
    size = 4.0
    h, c = _rangs(size, 0.20, 0.2105, 0.012, seed)
    return _dalles(px, size, h, c, seed, 0.0055, 0.0035, [(0.300, 0.285, 0.255), (0.310, 0.292, 0.258), (0.290, 0.278, 0.252)], 0.04, 0.0036, 1.0, 0.0060, -0.15,
                   ebreche=0.0015, gommes=26, sable=0.85)


def _vague(pas_u, pas_v, amp):
    """Bords en ligne brisée : toutes les pièces reçoivent la même ondulation et s'emboîtent."""
    onde = lambda t: np.clip(2.2 * (np.abs((t % 1) * 2 - 1) - 0.5), -0.75, 0.75)

    def f(U, V):
        return U + amp * onde(V / pas_v + 0.25), V + amp * onde(U / pas_u)
    return f


@double
def pave_autobloquant(px, seed=541):
    """Pavés de béton emboîtés, bords en vague, salis et usés, mousse et herbe dans les joints (rue du Renard Prêchant, 2026)."""
    size = 4.0
    n, k = 28, 20  # 14,3 x 20 cm
    p, w = size / n, size / k
    c = [np.arange(k) * w + (r % 2) * w / 2 for r in range(n)]
    return _dalles(px, size, [p] * n, c, seed, 0.0055, 0.0030, [(0.235, 0.226, 0.207), (0.250, 0.238, 0.216), (0.228, 0.222, 0.206), (0.245, 0.230, 0.208)], 0.09, 0.0034, 0.95, 0.0055, -0.05,
                   ebreche=0.004, chaud=0.012, gommes=20, sable=0.75, dessin=_vague(w / 2, p, 0.010), rug=0.88)


@double
def dalle_beton(px, seed=551):
    """Grandes dalles de béton sablé rosé, rangs de 40 cm, longueurs de 30 à 65 cm (rue d'Austerlitz, 2026)."""
    size = 4.0
    rng = np.random.default_rng(seed)
    cuts, prev = [], None
    for _ in range(10):
        prev = random_cuts(size, 0.30, 0.66, rng, prev, 0.08)
        cuts.append(prev)
    return _dalles(px, size, [0.40] * 10, cuts, seed, 0.0050, 0.0030, [(0.330, 0.262, 0.215), (0.315, 0.256, 0.214), (0.342, 0.270, 0.220)], 0.05, 0.0030, 0.70, 0.0050, 0.55,
                   ebreche=0.001, gommes=70, sable=0.60)


@double
def dalle_granit(px, seed=561):
    """Dalles de granit gris bouchardées, rangs de 40 à 50 cm, longueurs de 55 cm à 1,1 m, arêtes usées."""
    size = 4.0
    rng = np.random.default_rng(seed)
    cuts, prev = [], None
    for _ in range(9):
        prev = random_cuts(size, 0.55, 1.10, rng, prev)
        cuts.append(prev)
    return _dalles(px, size, [44, 48, 42, 45, 40, 47, 43, 46, 45], cuts, seed, 0.0070, 0.0050, [(0.300, 0.297, 0.285), (0.322, 0.315, 0.300), (0.282, 0.283, 0.277)], 0.06, 0.0045, 0.62, 0.0055, 0.60,
                   creuse=0.0015, ebreche=0.0018, chaud=0.02, gommes=8, cristaux=True, sable=0.65, rug=0.80)


@double
def dalle_usee(px, seed=571):
    """Dalles de trottoir en grès d'avant-guerre, environ 65 x 48 cm, creusées par les pas, arêtes ébréchées, quelques-unes fendues."""
    size = 4.0
    rng = np.random.default_rng(seed)
    cuts, prev = [], None
    for _ in range(8):
        prev = random_cuts(size, 0.48, 0.86, rng, prev)
        cuts.append(prev)
    return _dalles(px, size, [50, 47, 52, 48, 51, 46, 53, 49], cuts, seed, 0.0100, 0.0100, [(0.262, 0.236, 0.205), (0.285, 0.246, 0.212), (0.245, 0.228, 0.203), (0.275, 0.254, 0.220)], 0.085, 0.0024, 0.55, 0.0100, 0.35,
                   creuse=0.0070, ebreche=0.0075, fendues=0.10, chaud=0.015, sable=0.95, rug=0.80, bed=0.07, roche=1.1)


@double
def bordure_granit(px, seed=581):
    """Bordure de granit : quatre pierres d'un mètre le long de u, arêtes usées, joints ouverts."""
    size = 4.0
    # Les joints ne coupent que u : les rangs font toute la hauteur de l'image, sans joint selon v.
    return _dalles(px, size, [size], [np.arange(4) + 0.5 + np.array([0.0, 0.03, -0.02, 0.02])], seed, 0.0080, 0.0050, [(0.330, 0.325, 0.310), (0.350, 0.342, 0.325), (0.312, 0.312, 0.302), (0.340, 0.328, 0.308)], 0.05, 0.0045, 0.62, 0.0050, 0.45,
                   ebreche=0.002, chaud=0.02, cristaux=True, sable=0.65, rug=0.80, sans_rang=True)


@double
def terre(px, seed=591):
    """Terre battue : scan de sol de parc, gravillons enfoncés, creux de pas."""
    size = 3.0
    step = size / px
    s = scan(ph("park_dirt", "4k"), px, keep=0.15, flat=0.8, k=0.75, rough=(0.93, 0.03), relief=1.4)
    I, d = grains(px, size, 0.012, seed)
    f1, f2, f3 = noise(px, 200, 1200, seed + 1, 0.4), noise(px, 20, 200, seed + 2, 1.0), noise(px, 5, 26, seed + 3, 1.1)
    m = smooth(0.0008, 0.0022, d + 0.0004 * f2 - 0.004 * rand(I, 3)) * (rand(I, 1) + 0.05 * f3 < 0.16)
    A = s["A"] / s["A"].mean((0, 1)) * np.array([0.215, 0.170, 0.122], "f4") * (1 + 0.05 * f1 + 0.05 * f2)[..., None]
    gravier = (0.15 + 0.28 * rand(I, 2) ** 1.5)[..., None] * np.array([1.0, 0.95, 0.86], "f4") * (1 + 0.08 * f1)[..., None]
    A = mix(A, gravier, 0.85 * m)
    H = 0.0030 * f3 + 0.0008 * f2 + 0.0002 * f1 + 0.0022 * m * arris(d, 0.005)
    N = add_slopes(normal(H, step), s["N"][..., :2] / np.maximum(s["N"][..., 2:], 0.1) * (1 - 0.7 * m)[..., None], 1.0)
    O = occlusion(H, step, 0.03) * s["O"]
    A = egalise(A * (0.75 + 0.25 * O)[..., None], px / size * 0.35)
    return size, dict(A=A, N=N, O=O, R=np.clip(s["R"] - 0.12 * m, 0.5, 1), M=np.zeros((px, px), "f4"), H=H)
