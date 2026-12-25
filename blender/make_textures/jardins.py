"""Sols de jardin : pré, potager en rangs, terre battue mêlée d'herbe rase. Les plantes sont faites de vraies feuilles scannées."""
from __future__ import annotations

import cv2
import numpy as np

from .divers import bombe, scan
from .feuillage import Case, feuilles
from .outils import add_slopes, blur, mix, noise, normal, occlusion, smooth
from .scans import acg, ph, resize, tile
from .sols import egalise, terre


def _pose(c, f, x, y, a, L, *reste, **k):
    """Une feuille, répétée de l'autre côté quand elle passe un bord : l'image se raccorde."""
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if -L < x + dx < 1 + L and -L < y + dy < 1 + L:
                c.feuille(f, x + dx, y + dy, a, L, *reste, **k)


def _petites(F, h):
    """Feuilles réduites d'avance à h pixels de long : des milliers de brins se posent alors en quelques secondes."""
    out = []
    for A, N, m, (ax, ay), L in F:
        k = min(1.0, h / L)
        t = lambda q: cv2.resize(q, (max(3, round(q.shape[1] * k)), max(3, round(q.shape[0] * k))), interpolation=cv2.INTER_AREA)
        a = t(m)
        out.append((t(A), t(N), a, (ax * a.shape[1] / m.shape[1], ay * a.shape[0] / m.shape[0]), L * a.shape[0] / m.shape[0]))
    return out


def _rosette(c, rng, F, x, y, rayon, couronnes, col, serre=0.0):
    """Plante vue de dessus : couronnes de feuilles du dehors, sombres et à plat, vers le cœur, clair et dressé."""
    t0 = rng.uniform(0, 6.283)
    for k, n in enumerate(couronnes):
        s = k / max(len(couronnes) - 1, 1)
        for i in range(n):
            a = t0 + k * 0.6 + (i + rng.uniform(-0.25, 0.25)) * 6.283 / n
            L = rayon * (1 - 0.62 * s) * rng.uniform(0.85, 1.1)
            teinte = np.asarray(col) * (1 + 0.45 * s * np.array([0.8, 0.5, 0.1])) * (1 + rng.normal(0, 0.05, 3) * [1, 0.4, 1])
            _pose(c, F[rng.integers(len(F))], x + serre * rayon * np.sin(a) * (1 - s), y + serre * rayon * np.cos(a) * (1 - s), a, L, (0.62 + 0.42 * s) * rng.uniform(0.9, 1.1),
                  (0.35 * np.sin(a) * (0.4 + s), 0.35 * np.cos(a) * (0.4 + s)), rng.uniform(0.85, 1.1), col=teinte)


def _nappe(c, rng, F, x0, x1, y, large, n, taille, col):
    """Rang continu de petites feuilles serrées : carottes, haricots, pommes de terre."""
    for i in range(n):
        s = i / n
        e = rng.normal(0, 0.5) * large * (1 - 0.45 * s)
        _pose(c, F[rng.integers(len(F))], rng.uniform(x0, x1), y + e, rng.uniform(0, 6.283), taille * rng.uniform(0.7, 1.2), (0.50 + 0.52 * s) * rng.uniform(0.85, 1.15),
              (rng.normal(0, 0.25), rng.normal(0, 0.25) + 0.5 * e / large), rng.uniform(0.7, 1.0), col=np.asarray(col) * (1 + rng.normal(0, 0.07, 3) * [1, 0.4, 1]))


RANGS = ("laitue", "laitue", "carotte", "semis", "poireau", "poireau", "chou", "haricot", "nue", "laitue", "carotte", "chou")


def potager(px=2048, seed=611):
    """Douze rangs de légumes le long de u, tous les 33 cm, sur une terre retournée en billons. Cultures supposées."""
    size, n = 4.0, len(RANGS)
    rng = np.random.default_rng(seed)
    step = size / px
    # Terre retournée : mottes de deux à huit centimètres, billons bas sous chaque rang.
    s = scan(resize(ph("park_dirt", "4k"), px), px, keep=0.15, flat=0.8, k=0.9, rough=(0.95, 0.02), relief=1.6)
    f0, f1, f2 = noise(px, 3, 20, seed + 1, 1.0), noise(px, 45, 220, seed + 2, 0.9), noise(px, 180, 900, seed + 3, 0.6)
    motte = np.maximum(f1, np.roll(f1, px // 3, 0)) - 0.6
    V = (np.arange(px, dtype="f4")[::-1, None] + 0.5) / px * n
    billon = 0.5 - 0.5 * np.cos(2 * np.pi * (V + 0.05 * f0))
    H = 0.030 * billon + 0.013 * motte + 0.003 * f2
    T = s["A"] / s["A"].mean((0, 1)) * np.array([0.150, 0.108, 0.072], "f4") * (1 + 0.10 * smooth(-1, 2, motte) + 0.06 * f2 + 0.10 * (billon - 0.5))[..., None]

    c = Case(px)
    m = lambda v: v / size  # mètres -> part de l'image
    chene, rond, coupe, lame = feuilles("LeafSet016", 0, range(6)), feuilles("LeafSet024", 0, range(9)), feuilles("LeafSet025", 0, range(9)), feuilles("Foliage008", 1, range(7))
    for r in rng.permutation(n):
        y, plante = (r + 0.5) / n, RANGS[r]
        pas = {"laitue": 0.27, "chou": 0.42, "poireau": 0.13, "semis": 0.055}.get(plante)
        k = int(round(size / pas)) if pas else 0
        for i in rng.permutation(k):
            x, yy = (i + 0.5 + rng.normal(0, 0.07)) / k, y + m(rng.normal(0, 0.012))
            t = rng.uniform(0.78, 1.1)
            if rng.random() < 0.05:
                continue  # un pied manque de temps en temps
            if plante == "laitue":
                _rosette(c, rng, chene, x, yy, m(0.135) * t, (8, 7, 6, 4), (0.74, 0.92, 0.85))
            elif plante == "chou":
                _rosette(c, rng, rond, x, yy, m(0.20) * t, (8, 7, 6, 5), (0.95, 1.05, 1.50), 0.12)
            elif plante == "poireau":
                for j in range(7):
                    a = rng.normal(0, 0.55) + (j % 2) * np.pi
                    L = m(rng.uniform(0.17, 0.29))  # les pieds blancs se croisent au milieu et font le fût
                    _pose(c, lame[rng.integers(len(lame))], x - 0.22 * L * np.sin(a), yy - 0.22 * L * np.cos(a), a, L, rng.uniform(1.1, 1.6), (0.2 * np.sin(a), 0.2 * np.cos(a)), 1.4, col=(0.95, 1.0, 1.5))
            else:
                _rosette(c, rng, rond, x, yy, m(0.028) * t, (4, 2), (1.0, 1.0, 0.7))
        if plante == "carotte":
            _nappe(c, rng, coupe, 0, 1, y, m(0.055), 1500, m(0.050), (0.95, 1.0, 0.8))
        if plante == "haricot":
            _nappe(c, rng, rond, 0, 1, y, m(0.080), 900, m(0.085), (0.95, 1.0, 0.8))

    a = c.a
    c.A = 0.80 * c.A + 0.20 * c.A.mean(-1, keepdims=True)  # feuilles poussiéreuses, moins vives que le scan
    O = occlusion(H + 0.05 * a, step, 0.10) * mix(np.float32(1), c.sh, a)
    ombre = 1 - 0.45 * np.clip(blur(a, 0.02 / step), 0, 1) * (1 - a)
    A = mix(T * ombre[..., None], c.A * 0.62 * (0.45 + 0.55 * c.sh)[..., None], a)
    N = add_slopes(normal(H, step), s["N"][..., :2] / np.maximum(s["N"][..., 2:], 0.1), 1.0)
    N = mix(N, c.N, a)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    A = A * (0.70 + 0.30 * O)[..., None]
    R = mix(s["R"], np.float32(0.62), a)
    return size, dict(A=A, N=N, O=O, R=R, M=np.zeros((px, px), "f4"), H=H)


def terre_herbe(px=2048, seed=631):
    """Terre battue mêlée d'herbe rase, sur un tiers environ : touffes usées et brins isolés."""
    size, s = terre(px)
    step = size / px
    rng = np.random.default_rng(seed)
    g = scan(tile(resize(acg("Grass004"), px // 2), 2), px, keep=0.9, flat=0.8, k=0.8, rough=(0.86, 0.04))
    l = g["A"].mean(-1)
    l = (l - blur(l, 24)) / l.std()
    f1, f2 = noise(px, 6, 60, seed + 1, 0.9), noise(px, 60, 500, seed + 2, 0.7)
    t = smooth(-0.10, 0.80, f1 + 0.30 * f2 + 0.35 * l)  # le bord des touffes suit les brins du scan
    G = g["A"] / g["A"].mean((0, 1)) * mix(np.array([0.112, 0.128, 0.046], "f4"), np.array([0.215, 0.185, 0.090], "f4"), smooth(-0.4, 1.8, np.roll(f1, px // 3, 1)) * 0.7)
    A = mix(s["A"], G, t)
    N = mix(s["N"], g["N"], t)

    c = Case(px)
    brin = feuilles("Foliage007", 0, range(8))
    y, x = np.nonzero((t > 0.05)[::8, ::8])
    for i in rng.integers(0, len(x), 1500):
        a = rng.uniform(0, 6.283)
        _pose(c, brin[rng.integers(len(brin))], (x[i] + 0.5) * 8 / px, 1 - (y[i] + 0.5) * 8 / px, a, rng.uniform(0.03, 0.07) / size, rng.uniform(0.7, 1.1), (0.2 * np.sin(a), 0.2 * np.cos(a)), 1.5)
    A = mix(A, c.A * 0.60 * (0.5 + 0.5 * c.sh)[..., None], c.a)
    N = mix(N, c.N, c.a)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    h = np.maximum(t, c.a)
    H = s["H"] + 0.010 * blur(h, 1.0)
    O = np.minimum(s["O"], occlusion(H, step, 0.03))
    A = egalise(A, px / size * 0.30, 0.95)
    return size, dict(A=A, N=N, O=O, R=mix(s["R"], g["R"], t), M=np.zeros((px, px), "f4"), H=H)


def herbe(px=2048, seed=651):
    """Pré ou terrain vague, pas un gazon : herbe dense, herbe sèche et passages usés mêlés, touffes hautes, rosettes, brins couchés.

    Les plages restent sous le mètre : les plus grandes viennent du site, qui nuance la clarté et la chaleur sans se répéter."""
    size, step = 4.0, 4.0 / px
    rng = np.random.default_rng(seed)
    lit = lambda s, k, keep: bombe(scan(resize(s, px // 2), px // 2, keep=keep, flat=0.9, k=k, rough=(0.86, 0.04)), 2, seed + int(100 * k))
    vert, sec, use = lit(acg("Grass004"), 1.05, 0.70), lit(ph("withered_grass"), 1.10, 0.75), lit(ph("sparse_grass"), 1.05, 0.12)

    def ton(s, col):
        return s["A"] / s["A"].mean((0, 1)) * np.array(col, "f4")

    def brins(s):
        l = s["A"].mean(-1)
        l = l - blur(l, 20)
        return l / l.std()

    f1, f2, f3 = noise(px, 5, 40, seed + 1, 0.8), noise(px, 4, 30, seed + 2, 0.8), noise(px, 8, 90, seed + 3, 0.8)
    # Le bord des plages suit les brins de la nappe qui recouvre l'autre.
    s_ = smooth(-0.35, 1.45, f1 + 0.60 * brins(sec) - 0.35 * brins(vert) + 0.25 * f3)
    u_ = smooth(0.85, 1.75, f2 + 0.35 * f3 - 0.40 * brins(use))
    V = ton(vert, (0.092, 0.106, 0.040)) * mix(np.array([1.0, 1.0, 1.0], "f4"), np.array([1.38, 1.14, 1.05], "f4"), smooth(-1, 1.5, f3))
    A = mix(mix(V, ton(sec, (0.205, 0.178, 0.094)), 0.85 * s_), ton(use, (0.176, 0.140, 0.082)), u_)
    N = mix(mix(vert["N"], sec["N"], s_), use["N"], u_)
    R = mix(mix(vert["R"], sec["R"], s_), use["R"], u_)
    # Mottes d'herbe de 8 à 25 cm : têtes claires, creux sombres. C'est ce qui se lit encore à dix mètres.
    motte = np.clip(noise(px, 14, 60, seed + 4, 0.5) + 0.25 * f3, -2.2, 2.2) * (1 - 0.7 * u_)
    A = A * (1 + 0.14 * motte)[..., None]
    H = 0.022 * (1 - u_) * (1 + 0.25 * f1) + 0.008 * motte + 0.004 * mix(brins(vert), brins(sec), s_)
    N = add_slopes(normal(0.008 * motte, step), N[..., :2] / np.maximum(N[..., 2:], 0.1), 1.0)

    c = Case(px)
    fin, lame = _petites(feuilles("Foliage007", 0, range(14)), 160), _petites(feuilles("Foliage001", 0, (0, 2, 3, 5, 7)) + feuilles("Foliage006", 0, range(1, 8)), 240)
    dent, lancette = _petites(feuilles("LeafSet026", 1, range(6)), 120), _petites(feuilles("LeafSet022", 0, (1, 2, 4, 5)), 120)
    paille, frais = np.array([2.7, 1.75, 2.3]), np.array([1.45, 1.05, 0.95])
    M = lambda v: v / size  # mètres -> part de l'image

    def brin(F, x, y, a, L, lum, col):
        """Brin fin, 2 à 4 mm de large quelle que soit sa longueur."""
        f = F[rng.integers(len(F))]
        fil = 1.2 if F is fin else rng.uniform(0.0022, 0.0042) * f[4] / (L * size * 0.55 * f[0].shape[1])
        _pose(c, f, x, y, a, L, lum, (0.35 * np.sin(a), 0.35 * np.cos(a)), min(fil, 1.2), col=col * (1 + rng.normal(0, 0.12, 3) * [1, 0.4, 1]))

    val = lambda f, x, y: f[int((1 - y) * px) % px, int(x * px) % px]
    for _ in range(3800):  # brins isolés, verts ou secs selon l'endroit
        x, y = rng.random(2)
        if val(u_, x, y) < rng.uniform(0.3, 1.2):
            brin(fin if rng.random() < 0.4 else lame, x, y, rng.uniform(0, 6.283), M(rng.uniform(0.05, 0.14)), rng.uniform(0.6, 1.05), paille if rng.random() < 0.30 + 0.5 * val(s_, x, y) else frais)
    for _ in range(50):  # rosettes de pissenlit et de plantain, au ras du sol
        x, y = rng.random(2)
        _rosette(c, rng, dent if rng.random() < 0.65 else lancette, x, y, M(rng.uniform(0.04, 0.085)), (6, 5, 3), (1.45, 1.0, 0.80))
    n = 0
    while n < 210:  # touffes : gerbe de brins penchée d'un côté, du bord couché vers le cœur dressé
        x, y = rng.random(2)
        if val(u_, x, y) > rng.uniform(0.2, 1.4):
            continue
        n += 1
        r, seche, penche, a0 = rng.uniform(0.05, 0.15), rng.random() < 0.15 + 0.5 * val(s_, x, y), rng.uniform(0.0, 0.8), rng.uniform(0, 6.283)
        k = int(30 + 420 * r)
        for i in range(k):
            t, a = i / k, rng.uniform(0, 6.283)
            e = 0.55 * r * np.sqrt(rng.random())
            a1 = a + rng.normal(0, 0.45)
            L = r * (1 - 0.45 * t) * rng.uniform(0.45, 1.15) * (1 + penche * np.cos(a1 - a0))
            brin(fin if rng.random() < 0.35 else lame, x + M(e) * np.sin(a), y + M(e) * np.cos(a), a1, M(max(L, 0.03)), 0.60 + 0.50 * t, paille if rng.random() < (0.75 if seche else 0.15) else frais)

    a = c.a
    c.A = 0.55 * c.A + 0.45 * c.A.mean(-1, keepdims=True)  # les feuilles scannées sont bien plus vives qu'un pré de fin d'été
    H = H + 0.030 * blur(a, 0.012 / step) + 0.006 * a
    O = occlusion(H, step, 0.10) * mix(np.float32(1), c.sh, a)
    ombre = 1 - 0.35 * np.clip(blur(a, 0.02 / step) * 1.4, 0, 1) * (1 - a)
    A = mix(A * ombre[..., None], c.A * 0.80 * (0.40 + 0.60 * c.sh)[..., None], a)
    N = mix(N, c.N, a)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    A = egalise(A * (0.72 + 0.28 * O)[..., None], px / size * 0.35, 0.75)
    return size, dict(A=A, N=N, O=O, R=mix(R, np.float32(0.70), a), M=np.zeros((px, px), "f4"), H=H)
