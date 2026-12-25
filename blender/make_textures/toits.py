"""Couvertures modélisées : tuile plate à écaille (Biberschwanz), ardoise, tuile mécanique, bitume, zinc, bac acier.

u suit l'égout, v monte dans la pente : les pureaux et les bouts arrondis regardent vers le bas.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .murs import reduce
from .outils import add_slopes, blur, grid, hexlin, maps, mix, mono, noise, normal, occlusion, photo, rand, sample, smooth
from .scans import ph, resize


@nb.njit(parallel=True, fastmath=True)
def _tuiles(n, size, nu, nv, length, thick, gap, sag, P, round_, wedge):
    """Tuiles posées à recouvrement double. P[r, c] : du, dv, angle, bascule, flèche, largeur, soulèvement, sag."""
    w, cv = size / nu, size / nv
    slope = thick / cv
    H = np.empty((n, n), np.float32)
    I = np.empty((n, n), np.int32)
    X, Y, D = np.empty((n, n), np.float32), np.empty((n, n), np.float32), np.empty((n, n), np.float32)
    layers = int(np.ceil(length / cv)) + 1
    for i in nb.prange(n):
        v = (n - i - 0.5) * size / n
        r0 = int(np.floor(v / cv))
        for j in range(n):
            u = (j + 0.5) * size / n
            best, bi, bx, by, bd = -1.0, -1, 0.0, 0.0, 0.0
            for k in range(-1, layers):
                r = r0 - k
                off = 0.5 * w if r % 2 else 0.0
                c0 = int(np.floor((u - off) / w))
                for c in range(c0 - 1, c0 + 2):
                    q = P[r % nv, c % nu]
                    x = u - off - (c + 0.5) * w - q[0]
                    y = v - r * cv - q[1]
                    x, y = x + q[2] * y, y - q[2] * x
                    hw = (w - gap) / 2 * q[5]
                    if abs(x) >= hw or y >= length or y < 0:
                        continue
                    s = sag * q[7]
                    if s > 0:
                        R = (hw * hw + s * s) / (2 * s)
                        d = R - math_hypot(x, y - R) if y < s else 1.0
                        d = min(d, hw - abs(x))
                    else:
                        d = min(y, hw - abs(x))
                    if d <= 0:
                        continue
                    t = min(d / round_, 1.0)
                    e = np.sqrt(1 - (1 - t) ** 2)
                    z = thick * 2 - slope * y + q[3] * x + q[6] * max(1 - y / cv, 0.0)
                    z += q[4] * (1 - (x / hw) ** 2) - thick * wedge * (1 - e)
                    if z > best:
                        best, bi, bx, by, bd = z, (r % nv) * nu + (c % nu), x, y, d
            H[i, j], I[i, j], X[i, j], Y[i, j], D[i, j] = best, bi, bx, by, bd
    return H, I, X, Y, D


@nb.njit(fastmath=True)
def math_hypot(a, b):
    return np.sqrt(a * a + b * b)


def _params(nv, nu, rng, du, dv, ang, tilt, bow, wid, lift, sag):
    P = np.zeros((nv, nu, 8), "f4")
    g = lambda s: np.clip(rng.standard_normal((nv, nu)), -2.2, 2.2) * s
    P[..., 0], P[..., 1], P[..., 2], P[..., 3] = g(du), g(dv), g(ang), g(tilt)
    P[..., 4] = bow[0] + g(bow[1])
    P[..., 5] = 1 + g(wid) - 2 * wid
    P[..., 6] = np.maximum(g(lift), 0)
    P[..., 7] = 1 + g(sag)
    return P


def tuile_plate(px=2048, ss=2, seed=51, vieux=False):
    """Biberschwanz : 17 cm de large, bout arrondi, pureau de 14,6 cm, recouvrement double."""
    nu, nv, size = 24, 28, 4.08
    n = px * ss
    step = size / n
    rng = np.random.default_rng(seed)
    if vieux:
        # Tuiles moulées à la main : bombées, bout en segment plutôt qu'en demi-cercle, rangs qui ondulent, pièces de travers.
        P = _params(nv, nu, rng, 0.0030, 0.0065, 0.024, 0.040, (0.0042, 0.0022), 0.022, 0.0065, 0.22)
        c = np.arange(nu) / nu * 2 * np.pi
        for r in range(nv):
            P[r, :, 1] += 0.0060 * np.sin(c + rng.uniform(0, 6.3)) + 0.0035 * np.sin(3 * c + rng.uniform(0, 6.3))
        H, I, X, Y, D = _tuiles(n, size, nu, nv, 0.375, 0.0165, 0.003, 0.030, P, 0.0065, 0.60)
    else:
        P = _params(nv, nu, rng, 0.0018, 0.0056, 0.013, 0.016, (0.0014, 0.0016), 0.010, 0.0034, 0.12)
        H, I, X, Y, D = _tuiles(n, size, nu, nv, 0.375, 0.0135, 0.004, 0.046, P, 0.0045, 0.55)
    j, i = np.meshgrid(np.arange(n, dtype="f4"), np.arange(n, dtype="f4"))
    f1 = noise(n, 500, 2000, seed + 1, 0.2)
    f2 = noise(n, 80, 600, seed + 2, 0.9)
    f3 = noise(n, 10, 90, seed + 3, 1.1)
    f4 = noise(n, 3, 14, seed + 4, 0.6)  # pas de grande tache : elle se reverrait à chaque dalle
    ox, oy = rand(I, 1) * n, rand(I, 2) * n
    m2 = sample(f2, j + ox, i + oy)
    m3 = sample(f3, j + oy, i + ox)
    grain, sl = photo(resize(ph("rock_surface"), 2048), 1.3, X, Y, I, 21, 200)
    use, _ = photo(resize(ph("grey_plaster_02"), 2048), 0.9, X, Y, I, 23, 500)
    use = use.mean(-1)
    lines = np.sin(X / 0.021 * 2 * np.pi + rand(I, 3) * 6.28 + 0.6 * m3) * (rand(I, 4) < 0.45)
    H = H + lines * 0.00020 + f1 * 0.00004 + m2 * 0.00010 + m3 * 0.00030
    # Creux : pied de la rangée du dessus et joints verticaux, là où la crasse et la mousse se logent.
    creux = np.clip((blur(H, 9 * ss) - H) / 0.0045, -1, 1.6)

    # Terre cuite : cuisson inégale d'une tuile à l'autre, mais toit d'ensemble assez uni.
    pal = np.stack([hexlin(c) for c in ("#7c5443", "#8a5b47", "#94644c", "#9e6f56", "#a07a62")])
    k = np.clip(0.4 + 2.5 * rand(I, 5) + (rand(I, 6) < 0.05) * 1.1, 0, 3.98)
    k0 = k.astype(int)
    c = mix(pal[k0], pal[k0 + 1], k - k0)
    c = c * (1 + (0.17 if vieux else 0.06) * rand(I, 7, -1, 1) + 0.03 * f1 + 0.05 * m2)[..., None] * np.clip(grain, 0.5, 1.7) ** 1.15
    if vieux:
        c = c * (1 + 0.55 * (rand(I, 16) < 0.06))[..., None]  # tuiles de réemploi, plus claires
    cv = size / nv
    y = np.clip(Y / cv, 0, 1.4)
    # Voile sombre des algues et des suies : suit les taches du scan, plus fort au bout et sous les joints.
    streak = np.exp(-(X / 0.026) ** 2) * smooth(0.0, 1.0, y)
    veil = 0.36 + 1.05 * (1 - use) + 0.10 * f4 + 0.10 * m3 + 0.30 * smooth(0.34, 0.0, y) + 0.16 * streak + 0.13 * rand(I, 8, -1, 1) + 0.45 * np.clip(creux, 0, 1)
    veil = np.clip(veil + (0.16 * rand(I, 15, -1, 1) if vieux else 0), 0, 0.95)
    c = mix(c, hexlin("#463d34") * (1 + 0.08 * f1 + 0.06 * m2)[..., None] * grain, veil * 0.74)
    # Lichens clairs : quelques colonies floues par tuile, jamais un semis régulier.
    col = smooth(0.35, 1.5, sample(noise(n, 12, 90, seed + 7, 0.7), j + oy, i + ox) + 0.35 * f4)
    li = smooth(0.7, 1.5, noise(n, 90, 520, seed + 8, 0.6) * 0.75 + 0.55 * (use - 1) * 4) * col
    c = mix(c, hexlin("#9a9684") * (1 + 0.10 * f1)[..., None] * grain, li * 0.50)
    ja = smooth(1.1, 1.9, noise(n, 120, 500, seed + 11, 0.5)) * smooth(0.9, 1.9, sample(noise(n, 8, 60, seed + 12, 0.8), j + ox, i + oy))
    c = mix(c, hexlin("#98834a") * grain, ja * 0.55)
    # Mousse : coussins dans les joints et au ras des bouts.
    q = noise(n, 60, 900, seed + 9, 0.9)
    mo = smooth(*((0.62, 1.22) if vieux else (0.86, 1.42)), 0.58 * creux + 0.16 * f4 + 0.24 * m3 + 0.20 * q + 0.30 * rand(I, 13, -1, 1) + (0.05 if vieux else 0.30) * smooth(0.012, 0.0, D))
    fin = noise(n, 300, 2000, seed + 14, 0.2)
    c = mix(c, mix(hexlin("#45432e" if vieux else "#43472b"), hexlin("#66614a" if vieux else "#666440"), np.clip(0.5 + 0.35 * q + 0.15 * fin, 0, 1)) * (1 + 0.18 * fin)[..., None], mo * 0.88)
    H = H + mo * (0.0026 + 0.0009 * q + 0.0004 * fin)
    O = occlusion(H, step, 0.05)
    A = c * ((0.34 + 0.66 * O) * (1 - 0.42 * np.clip(creux, 0, 1)))[..., None]
    if vieux:
        A = mono(A * (1 - 0.25 * smooth(0.025, 0.0, Y))[..., None], 0.75) * 0.3  # ligne d'ombre et de crasse au bout de chaque rang
    R = np.clip(0.86 - 0.03 * m2 + 0.08 * mo + 0.04 * veil, 0.6, 1)
    N = add_slopes(normal(H, step), sl * (1 - mo)[..., None], 0.6)
    if vieux:  # sans la pente d'ensemble des tuiles, déjà dans le toit
        N[..., :2] -= N[..., :2].mean((0, 1))
        N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return size, reduce(maps(np.clip(A, 0.006, 0.85), H, size, R, O, N=N), ss)


def tuile_ancienne():
    """Vieilles tuiles en écaille d'avant-guerre, bombées, dépareillées et moussues : 17 cm de large, pureau de 14,6 cm."""
    return tuile_plate(seed=57, vieux=True)


def ardoise(px=1024, ss=3, seed=61):
    """Ardoise rectangulaire de 22 x 32 cm, pureau de 12 cm."""
    nu, nv, size = 12, 22, 2.64
    n = px * ss
    step = size / n
    rng = np.random.default_rng(seed)
    P = _params(nv, nu, rng, 0.0012, 0.0022, 0.005, 0.006, (0, 0.0007), 0.004, 0.0012, 0)
    H, I, X, Y, D = _tuiles(n, size, nu, nv, 0.32, 0.0055, 0.003, 0.0, P, 0.002, 0.8)
    j, i = np.meshgrid(np.arange(n, dtype="f4"), np.arange(n, dtype="f4"))
    f1, f2 = noise(n, 300, 1400, seed + 1, 0.3), noise(n, 40, 300, seed + 2, 1.0)
    f3, f4 = noise(n, 8, 60, seed + 3, 1.2), noise(n, 1, 7, seed + 4, 0.9)
    m2, m3 = sample(f2, j + rand(I, 1) * n, i + rand(I, 2) * n), sample(f3, j + rand(I, 2) * n, i + rand(I, 1) * n)
    # Feuilletage : petits éclats en terrasse.
    H = H + np.round(m3 * 1.5 + m2 * 0.5) * 0.00022 + f1 * 0.00003
    c = mix(hexlin("#4c5058"), hexlin("#666a70"), rand(I, 5)) * (1 + 0.10 * rand(I, 6, -1, 1) + 0.05 * f1 + 0.05 * m2 + 0.05 * m3)[..., None]
    grain, sl = photo(resize(ph("rock_surface"), 2048), 1.6, X, Y, I, 21, 160)
    c = c * np.clip(grain.mean(-1, keepdims=True), 0.6, 1.6) ** 0.9
    c = mix(c, hexlin("#625f5c"), (rand(I, 7) < 0.10) * 0.35)
    c = c * (1 - 0.10 * f4 - 0.12 * smooth(0.02, 0, D))[..., None]
    li = smooth(0.9, 1.9, noise(n, 60, 420, seed + 7, 0.6)) * smooth(0.8, 2.0, m3 + 0.5 * m2)
    c = mix(c, hexlin("#85867c"), li * 0.35)
    O = occlusion(H, step, 0.03)
    A = c * (0.55 + 0.45 * O)[..., None]
    R = np.clip(0.60 + 0.05 * m2 + 0.05 * m3 + 0.08 * rand(I, 8, -1, 1) + 0.2 * li, 0.35, 1)
    N = add_slopes(normal(H, step), sl, 0.35)
    return size, reduce(maps(np.clip(A, 0.01, 0.8), H, size, R, O, N=N), ss)


def tuile_mecanique(px=1024, ss=3, seed=71):
    """Tuile à emboîtement à deux canaux (Falzziegel), 20 cm utiles sur 34 cm, posée à joints croisés."""
    nu, nv, size = 14, 8, 2.8
    n = px * ss
    step = size / n
    U, V = grid(n, size)
    w, cv = size / nu, size / nv
    rng = np.random.default_rng(seed)
    dvv = np.clip(rng.standard_normal((nv, nu)), -2, 2) * 0.0025
    H, Hb = np.full((n, n), -1.0, "f4"), None
    I, X, Y = np.zeros((n, n), "i4"), np.zeros((n, n), "f4"), np.zeros((n, n), "f4")
    for k in (0, 1):  # la tuile du rang r recouvre le haut de celle du rang r - 1
        r = np.floor(V / cv).astype(int) + 1 - k
        off = 0.5 * (r % 2)
        c = np.floor(U / w - off).astype(int)
        x = (U / w - off - c)
        id_ = (r % nv) * nu + c % nu
        y = V - r * cv - dvv[r % nv, c % nu]
        # Profil en travers : deux canaux, un tore médian, un couvre-joint à droite.
        ch = lambda a, b: np.clip((x - a) / (b - a), 0, 1)
        prof = 0.010 * np.cos(2 * np.pi * np.clip((x - 0.06) / 0.80, 0, 1) * 2) * 0.5
        prof += 0.013 * np.exp(-((x - 0.46) / 0.045) ** 2) + 0.016 * smooth(0.84, 0.885, x) * smooth(1.0, 0.965, x)
        prof -= 0.004 * smooth(0.035, 0.0, x)
        nose = np.sqrt(np.clip(1 - (1 - np.clip(y / 0.007, 0, 1)) ** 2, 0, 1))
        # Lunule en bas des canaux, pour rejeter l'eau.
        z = 0.030 + prof - 0.028 * y / cv - 0.010 * (1 - nose) + rand(id_, 3, -1, 1) * 0.0012 + (x - 0.5) * rand(id_, 4, -1, 1) * 0.002
        ok = (y >= 0) & (y < cv + 0.05) & (z > H)
        H, I, X, Y = np.where(ok, z, H), np.where(ok, id_, I), np.where(ok, x, X), np.where(ok, y, Y)
    j, i = np.meshgrid(np.arange(n, dtype="f4"), np.arange(n, dtype="f4"))
    f1, f2 = noise(n, 300, 1400, seed + 1, 0.3), noise(n, 40, 300, seed + 2, 1.0)
    f3, f4 = noise(n, 8, 60, seed + 3, 1.2), noise(n, 1, 7, seed + 4, 0.9)
    m2, m3 = sample(f2, j + rand(I, 1) * n, i + rand(I, 2) * n), sample(f3, j + rand(I, 2) * n, i + rand(I, 1) * n)
    H = (H + f1 * 0.00006 + m2 * 0.00012).astype("f4")
    grain, sl = photo(resize(ph("rock_surface"), 2048), 1.5, X * w, Y, I, 21, 200)
    use = photo(resize(ph("grey_plaster_02"), 2048), 1.0, X * w, Y, I, 23, 500)[0].mean(-1)
    c = mix(hexlin("#8e5240"), hexlin("#a5694f"), rand(I, 5)) * (1 + 0.06 * rand(I, 6, -1, 1) + 0.03 * f1 + 0.04 * m2)[..., None] * np.clip(grain, 0.5, 1.7)
    base = blur(H, 12 * ss)
    creux = np.clip((base - H) / 0.006, -1, 1.5)
    veil = np.clip(0.24 + 0.85 * (1 - use) + 0.10 * m3 + 0.24 * creux + 0.24 * smooth(0.10, 0.0, Y) + 0.12 * rand(I, 8, -1, 1), 0, 0.9)
    c = mix(c, hexlin("#4b4038") * (1 + 0.1 * f1)[..., None] * grain, veil * 0.70)
    li = smooth(0.7, 1.7, noise(n, 60, 420, seed + 7, 0.6)) * smooth(0.6, 1.8, m3 + 0.5 * m2)
    c = mix(c, hexlin("#918b78"), li * 0.35)
    mo = smooth(1.0, 1.5, 0.75 * creux + 0.18 * m3 + 0.28 * noise(n, 60, 500, seed + 9, 0.7) + 0.25 * rand(I, 9, -1, 1))
    c = mix(c, hexlin("#4e4f31") * (1 + 0.15 * f1)[..., None], mo * 0.75)
    H = H + mo * 0.002
    O = occlusion(H, step, 0.06)
    A = c * (0.45 + 0.55 * O)[..., None]
    R = np.clip(0.82 + 0.08 * veil + 0.05 * mo - 0.03 * m2, 0.6, 1)
    N = add_slopes(normal(H, step), sl * (1 - mo)[..., None], 0.5)
    return size, reduce(maps(np.clip(A, 0.01, 0.8), H, size, R, O, N=N), ss)


def zinc(px=1024, ss=2, seed=81):
    """Zinc patiné à joints debout, travées de 60 cm le long de la pente."""
    size, k = 2.4, 4
    n = px * ss
    step = size / n
    U, V = grid(n, size)
    f1, f2 = noise(n, 200, 900, seed + 1, 0.3), noise(n, 20, 200, seed + 2, 1.0)
    f3, f4 = noise(n, 3, 30, seed + 3, 1.3), noise(n, 1, 6, seed + 4, 1.0)
    run = noise(n, 6, 160, seed + 5, 0.9, aspect=0.07)  # coulures dans la pente
    x = (U / (size / k) + 0.5) % 1.0 - 0.5
    b = np.floor(U / (size / k) + 0.5).astype(int) % k
    a = np.abs(x) * size / k
    H = 0.022 * smooth(0.011, 0.0055, a) + 0.00022 * f3 * smooth(0.0, 0.10, a) + 0.00002 * f1
    H = H - 0.0014 * smooth(0.03, 0.012, a)
    # Une agrafure transversale par travée, décalée.
    y0 = np.array([0.35, 1.45, 0.85, 2.0])[np.floor(U / (size / k)).astype(int) % k]
    dy = V - y0
    H = H + 0.0022 * smooth(0.0, 0.002, dy) * smooth(0.045, 0.03, dy) * smooth(0.012, 0.018, a)
    c = np.ones(3, "f4") * (0.36 * (1 + 0.03 * f2 + 0.035 * f3 + 0.01 * f4 + 0.07 * run + 0.025 * f1))[..., None]
    c = c * (1 + np.array([-0.01, 0, 0.015], "f4") * f3[..., None])
    c = mix(c, c * 0.72, smooth(0.035, 0.008, a) * 0.6)
    c = mix(c, c * 1.18, smooth(0.0065, 0.003, a) * 0.7)
    O = occlusion(H, step, 0.05)
    A = c * (0.7 + 0.3 * O)[..., None]
    R = np.clip(0.54 + 0.02 * f3 + 0.04 * run + 0.02 * f2, 0.35, 0.85)
    return size, reduce(maps(A, H, size, R, O, np.clip(0.52 - 0.04 * run, 0.3, 0.8)), ss)


def bac_acier(px=1024, ss=2, seed=85):
    """Bac acier laqué nervuré, ondes de 25 cm."""
    size, k = 2.0, 8
    n = px * ss
    U, V = grid(n, size)
    f1, f3, f4 = noise(n, 200, 900, seed + 1, 0.3), noise(n, 3, 30, seed + 3, 1.3), noise(n, 1, 6, seed + 4, 1.0)
    run = noise(n, 6, 160, seed + 5, 0.9, aspect=0.07)
    a = np.abs((U / (size / k)) % 1.0 - 0.5) * size / k
    H = 0.035 * smooth(0.042, 0.020, a) + 0.0018 * smooth(0.004, 0.0, np.abs(a - 0.085)) + 0.0004 * f3
    c = np.ones(3, "f4") * (0.45 * (1 + 0.04 * f3 + 0.05 * f4 + 0.07 * run + 0.02 * f1))[..., None]
    c = mix(c, c * 0.8, smooth(0.075, 0.045, a) * smooth(0.036, 0.045, a) * 0.6)
    O = occlusion(H, size / n, 0.08)
    A = c * (0.7 + 0.3 * O)[..., None]
    return size, reduce(maps(A, H, size, np.clip(0.42 + 0.05 * run + 0.04 * f3, 0.25, 0.8), O), ss)


def bitume(px=1024, ss=2, seed=91):
    """Étanchéité bitumée ardoisée, lés de 1 m."""
    size = 4.0
    n = px * ss
    U, V = grid(n, size)
    f1, f2 = noise(n, 500, 1024, seed + 1, 0.0), noise(n, 30, 300, seed + 2, 1.0)
    f3, f4 = noise(n, 4, 40, seed + 3, 1.2), noise(n, 1, 6, seed + 4, 1.0)
    vv = V + 0.004 * noise(n, 1, 20, seed + 5, 1.0)
    d = vv % 1.0
    le = np.floor(vv).astype(int) % 4
    H = 0.004 * smooth(0.0, 0.006, d) * smooth(1.0, 0.85, d) + 0.0012 * f3 + 0.0004 * f1
    c = np.ones(3, "f4") * (0.30 * (1 + 0.16 * f1 + 0.06 * f2 + 0.045 * f3 + 0.015 * f4 + 0.06 * rand(le, 3, -1, 1)))[..., None]
    c = mix(c, c * 0.45, smooth(0.030, 0.006, d) * np.clip(0.7 + 0.4 * f2, 0, 1))
    c = mix(c, c * 1.10, smooth(0.9, 1.8, f3) * 0.6)  # auréoles d'eau séchée
    O = occlusion(H, size / n, 0.03)
    return size, reduce(maps(np.clip(c, 0.02, 0.9), H, size, np.clip(0.9 + 0.04 * f1, 0.6, 1), O), ss)
