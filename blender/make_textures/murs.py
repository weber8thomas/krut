"""Maçonneries modélisées : brique, grès taillé, pierre claire, carrelage.

Cotes relevées sur les façades redressées du quartier (60 px/m) : la brique de parement y est posée en boutisses,
module de 13 cm sur 7,4 à 8,1 cm joint compris selon la photo, soit le format allemand de 13 assises au mètre (7,7 cm).
Teinte presque unie, joints fins, sombres et en retrait.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .outils import (add_normals, blur, cavity, down, grid, hexlin, maps, mix, noise, normal, occlusion, photo, rand, sample, smooth, add_slopes, mono)
from .scans import ph, resize


@nb.njit(parallel=True, fastmath=True)
def _blocs(U, V, size, ev, start, ju):
    n = U.shape[0]
    I = np.empty((n, n), np.int32)
    X, Y = np.empty((n, n), np.float32), np.empty((n, n), np.float32)
    W, Z = np.empty((n, n), np.float32), np.empty((n, n), np.float32)
    for i in nb.prange(n):
        for j in range(n):
            v, u = V[i, j] % size, U[i, j] % size
            r = min(max(np.searchsorted(ev, v, side="right") - 1, 0), len(ev) - 2)
            a, b = start[r], start[r + 1]
            k = np.searchsorted(ju[a:b], u, side="right") - 1
            m = b - a
            u0 = ju[a + (k % m)] - (size if k < 0 else 0.0)
            u1 = ju[a + k + 1] if k + 1 < m else ju[a] + size
            I[i, j] = a + (k % m)
            X[i, j], W[i, j] = u - u0, u1 - u0
            Y[i, j], Z[i, j] = v - ev[r], ev[r + 1] - ev[r]
    return I, X, Y, W, Z


def blocs(U, V, size, heights, cuts):
    """Assises périodiques. heights : hauteurs d'assise ; cuts : joints verticaux de chaque assise, en m.

    -> identifiant du bloc, position dans le bloc (x, y) et taille du bloc (w, h)."""
    ev = np.r_[0.0, np.cumsum(heights)]
    ev *= size / ev[-1]
    cuts = [np.sort(np.asarray(c) % size) for c in cuts]
    return _blocs(U.astype("f4"), V.astype("f4"), size, ev, np.r_[0, np.cumsum([len(c) for c in cuts])], np.concatenate(cuts))


def inset(X, Y, W, Z, joint, r):
    """Distance au bord du bloc (> 0 à l'intérieur), angles arrondis de rayon r."""
    qx, qy = np.abs(X - W / 2) - (W - joint) / 2 + r, np.abs(Y - Z / 2) - (Z - joint) / 2 + r
    return r - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0)


def arris(d, r):
    """Profil arrondi de l'arête : 0 au bord, 1 à la distance r."""
    t = np.clip(d / r, 0, 1)
    return np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))


def random_cuts(size, lo, hi, rng, avoid=None, gap=0.12):
    """Joints verticaux au hasard, décalés d'au moins gap de ceux de l'assise du dessous."""
    best, score = None, -1
    for _ in range(400):
        w = rng.uniform(lo, hi, int(np.ceil(size / lo)) + 2)
        k = max(1, int(round(size / ((lo + hi) / 2))))
        c = np.r_[0, np.cumsum(w[:k])]
        c = c[:-1] * size / c[-1] + rng.uniform(0, size)
        d = 9 if avoid is None else np.min(np.abs((c[:, None] - avoid[None] + size / 2) % size - size / 2))
        if d > score:
            best, score = c % size, d
        if d > gap:
            break
    return np.sort(best)


def reduce(m, k):
    out = {q: down(v, k) for q, v in m.items()}
    out["N"] /= np.linalg.norm(out["N"], axis=-1, keepdims=True)
    return out


def brique(px=2048, ss=2, seed=11):
    size, rows, cols = 2.6, 34, 20
    n = px * ss
    U, V = grid(n, size)
    step = size / n
    wob = [noise(n, 1, 24, seed + i, 1.2) * 0.0008 for i in (1, 2)]
    rng = np.random.default_rng(seed)
    w = size / cols
    cuts = [(np.arange(cols) + 0.5 * (r % 2)) * w + rng.normal(0, 0.0012, cols) for r in range(rows)]
    I, X, Y, W, Z = blocs(U + wob[0], V + wob[1], size, np.ones(rows) + rng.normal(0, 0.008, rows), cuts)
    f1, f2, f3 = noise(n, 300, 1800, seed + 3, 0.3), noise(n, 40, 300, seed + 4, 1.0), noise(n, 4, 40, seed + 5, 1.2)
    ox, oy = rand(I, 1) * n, rand(I, 2) * n
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    spots = sample(noise(n, 60, 500, seed + 6, 0.8), j + ox, i + oy)

    d = inset(X, Y, W, Z, 0.0078, 0.002)
    chip = np.maximum(f2 - 2.1, 0) * 0.0022 * smooth(0.010, 0.0, d)
    d = d - chip - 0.00015 * f2
    face = smooth(0, 0.0009, d)
    tl = ((X / W - 0.5) * rand(I, 3, -1, 1) + (Y / Z - 0.5) * rand(I, 4, -1, 1)) * 0.0005
    H = arris(d, 0.0022) * 0.0062 + face * (tl + rand(I, 5, -1, 1) * 0.0003 + f1 * 0.00004 + f2 * 0.00005)
    H = np.where(d > 0, H, -0.0002 + 0.00025 * f1 + 0.0002 * f2)

    # Brique de parement triée : écarts de clarté d'environ 6 % d'une pièce à l'autre, très peu de teinte.
    ph_, sl = photo(resize(ph("rock_surface"), 2048), 1.1, X, Y, I, 21, 160)
    val = np.clip(sum(rand(I, 60 + q, -1, 1) for q in range(3)) / 1.0, -2, 2)  # loi en cloche, écart type 1
    warm = rand(I, 6, -1, 1)[..., None] * np.array([0.012, 0.0, -0.03], "f4")
    c = hexlin("#b0785a") * (1 + 0.055 * val)[..., None] * (1 + warm)
    c = c * (1 + 0.02 * f1 + 0.025 * f2 + 0.03 * spots)[..., None] * ph_.mean(-1, keepdims=True) ** 0.7
    c = mix(c, c * 0.72, (rand(I, 7) < 0.012).astype("f4") * 0.6)
    c = mix(c, c * 0.62, smooth(2.0, 2.9, spots) * 0.5)
    c = mix(c, c * 1.10, smooth(0.0030, 0.0, d) * 0.4)
    mortar = hexlin("#4a3f37") * (1 + 0.10 * f1 + 0.08 * f2)[..., None]
    A = mix(mortar, c, face)
    A = A * (1 - 0.035 * f3)[..., None]
    O = occlusion(H, step, 0.02)
    A = A * (0.72 + 0.28 * O)[..., None]
    R = mix(0.94, 0.80 + 0.05 * f2, face)
    N = add_slopes(normal(H, step), sl * face[..., None], 0.5)
    # La couleur vient de la teinte du bâtiment, du jaune au rouge : la texture reste presque grise.
    A = mono(np.clip(A, 0.01, 0.9), 0.3) * 0.3
    return size, reduce(maps(np.clip(A, 0.01, 0.9), H, size, np.clip(R, 0.5, 1), O, N=N), ss)


def pierre(size, px, ss, seed, heights, lo, hi, joint, colors, mortar, tool, grain, pores, bands, depth=0.004, val=0.07, dirt=0.09, grainy=1.0):
    """Pierre de taille appareillée. tool : profondeur de la taille (m) ; bands : contraste du litage."""
    n = px * ss
    U, V = grid(n, size)
    step = size / n
    rng = np.random.default_rng(seed)
    cuts, prev = [], None
    for _ in heights:
        prev = random_cuts(size, lo, hi, rng, prev)
        cuts.append(prev)
    wob = [noise(n, 1, 30, seed + i, 1.3) * 0.0007 for i in (1, 2)]
    I, X, Y, W, Z = blocs(U + wob[0], V + wob[1], size, heights, cuts)
    f1, f2, f3 = noise(n, 250, 1500, seed + 3, 0.2), noise(n, 30, 250, seed + 4, 1.0), noise(n, 3, 30, seed + 5, 1.2)
    lit = noise(n, 6, 260, seed + 6, 1.0, aspect=9)
    j, i = np.meshgrid(np.arange(n, dtype="f4"), np.arange(n, dtype="f4"))
    a = rand(I, 1, -0.16, 0.16)
    lx, ly = X / step, Y / step
    ca, sa = np.cos(a), np.sin(a)
    bed = sample(lit, lx * ca - ly * sa + rand(I, 2) * n, lx * sa + ly * ca + rand(I, 3) * n)
    ph_, sl = photo(resize(ph("rock_surface"), 2048), 1.7, X, Y, I, 21, 130)
    vein, _ = photo(resize(ph("red_sandstone_pavement"), 2048), 2.6, X, Y, I, 23, 24)

    d = inset(X, Y, W, Z, joint, 0.004)
    d = d - np.maximum(f2 - 1.9, 0) * 0.004 * smooth(0.02, 0.0, d) - 0.0004 * f2
    face = smooth(0, 0.0015, d)
    margin = smooth(0.016, 0.024, d + 0.0015 * f2)
    # Taille : sillons parallèles, presque verticaux, coupés par une ciselure périmétrique.
    t = rand(I, 8, -0.22, 0.22)
    s = X * np.cos(t) + Y * np.sin(t)
    pitch = 0.0085
    phase = s / pitch + 0.25 * f3 + 0.12 * f2
    groove = np.abs((phase % 1) - 0.5) * 2
    along = noise(n, 8, 120, seed + 9, 0.8)
    force = tool * (0.35 + 0.65 * rand(I, 9)) * margin * np.clip(0.75 + 0.35 * along, 0.1, 1.4)
    pit = np.maximum(f1 * 0.6 + f2 * 0.5 - 1.7, 0) * pores
    relief = -groove * force + grain * (f1 + 0.6 * f2) - pit + bed * grain * 0.8
    tilt = ((X / W - 0.5) * rand(I, 10, -1, 1) + (Y / Z - 0.5) * rand(I, 11, -1, 1)) * 0.0007
    H = arris(d, 0.004) * depth + face * (relief + tilt)
    H = np.where(d > 0, H, 0.0008 + 0.0003 * f1 + 0.0003 * f2)

    cols = np.stack([hexlin(c) for c in colors])
    k = rand(I, 12, 0, len(cols) - 1.001)
    k0 = k.astype(int)
    c = mix(cols[k0], cols[k0 + 1], k - k0)
    c = c * (1 + val * rand(I, 13, -1, 1) + bands * bed + 0.02 * f1)[..., None] * ph_ ** grainy * np.clip(vein.mean(-1, keepdims=True), 0.7, 1.4) ** (0.42 * grainy)
    c = c * (1 + np.array([0.02, -0.01, -0.03], "f4") * bed[..., None])
    c = c * (1 - 0.10 * groove * margin * min(tool / 0.0004, 1))[..., None]
    c = mix(c, c * 0.6, np.clip(pit / max(pores, 1e-9), 0, 1))
    A = mix(hexlin(mortar) * (1 + 0.07 * f1 + 0.07 * f2)[..., None], c, face)
    A = A * (1 - dirt * f3 * 0.6 - dirt * 0.5 * noise(n, 1, 5, seed + 10, 0.8))[..., None]
    O = occlusion(H, step, 0.02)
    A = A * (0.75 + 0.25 * O)[..., None]
    R = np.clip(mix(0.95, 0.84 + 0.04 * f2 + 0.03 * bed, face), 0.5, 1)
    N = add_slopes(normal(H, step), sl * face[..., None], 0.26 * grainy)
    # Le grès du quartier va du gris au rouge selon la teinte : trop de couleur ici verdirait les joints des pierres grises.
    A = mono(np.clip(A, 0.01, 0.92), 0.25) * 0.3
    return size, reduce(maps(np.clip(A, 0.01, 0.92), H, size, R, O, N=N), ss)


def gres_taille(px=2048, ss=2):
    """Grès des Vosges, assises de 30 à 35 cm, joints de 5 mm, taille fine au ciseau."""
    return pierre(3.25, px, ss, 21, [31, 34, 32, 35, 30, 33, 32, 34, 31, 33], 0.45, 0.95, 0.0045,
                  ["#a5786c", "#a87b6e", "#a2746a", "#aa7e71", "#a4776b"], "#a08a7d", 0.00060, 0.00010, 0.0012, 0.022, val=0.018, dirt=0.04)


def carrelage(px=1024, ss=2, seed=41):
    """Carreaux de grès émaillé 15 x 15 cm, joints de 3 mm."""
    size, k = 1.2, 8
    n = px * ss
    U, V = grid(n, size)
    rng = np.random.default_rng(seed)
    w = size / k
    I, X, Y, W, Z = blocs(U, V, size, np.ones(k), [np.arange(k) * w + rng.normal(0, 0.0003, k) for _ in range(k)])
    f1, f2, f3 = noise(n, 150, 900, seed + 1, 0.2), noise(n, 6, 40, seed + 2, 1.5), noise(n, 1, 8, seed + 3, 1.0)
    d = inset(X, Y, W, Z, 0.003, 0.002)
    face = smooth(0, 0.001, d)
    tilt = ((X / W - 0.5) * rand(I, 3, -1, 1) + (Y / Z - 0.5) * rand(I, 4, -1, 1)) * 0.0006
    H = arris(d, 0.0025) * 0.0022 + face * (tilt + 0.00006 * f2)
    H = np.where(d > 0, H, 0.0002 * f1)
    c = np.ones(3, "f4") * (0.55 * (1 + 0.05 * rand(I, 5, -1, 1) + 0.012 * f2))[..., None]
    c = c * (1 + np.array([0.015, 0, -0.02], "f4") * rand(I, 6, -1, 1)[..., None])
    A = mix(np.ones(3, "f4") * (0.26 * (1 + 0.12 * f1 + 0.1 * f3))[..., None], c, face)
    R = np.clip(mix(0.9, 0.16 + 0.03 * f3 + 0.02 * f2, face), 0.08, 1)
    return size, reduce(maps(A, H, size, R, occlusion(H, size / n, 0.01)), ss)
