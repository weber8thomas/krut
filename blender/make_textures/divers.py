"""Bois, métaux, sols, eau, verre, tissu, enseigne : matières modélisées ou scans retravaillés."""
from __future__ import annotations

import cv2
import numpy as np

from .murs import blocs, inset, arris, random_cuts, reduce
from .outils import (add_normals, add_slopes, blur, down, grid, hexlin, maps, mix, mono, noise, normal, occlusion, rand, sample, smooth)
from .pieces import reteinte
from .scans import acg, bend, ph, resize, tile, turn



# --- réglages communs aux scans ----------------------------------------------------------------

def flatten(A, sigma, k=1.0):
    """Efface les grandes taches qui trahiraient la répétition."""
    b = blur(A, sigma)
    return A * (b.mean((0, 1)) / np.maximum(b, 1e-4)) ** k


def contrast(A, k):
    m = A.mean((0, 1))
    return m * np.exp(k * np.log(np.maximum(A, 1e-4) / m))


def scan(s, px, keep=1.0, flat=0.0, k=1.0, rough=None, relief=1.0, ao=1.0):
    """Scan prêt à l'emploi. flat : part des grandes taches effacée ; rough : (moyenne, amplitude)."""
    s = resize(s, px)
    A = mono(s["A"], keep) if keep < 1 else s["A"]
    if flat:
        A = flatten(A, px / 9, flat)
    A = contrast(A, k)
    R = s["R"]
    if rough:
        R = np.clip(rough[0] + (R - R.mean()) / max(R.std(), 0.01) * rough[1], 0.04, 1)
    s = bend(s, relief) if relief != 1 else s
    k = s["N"][..., :2] / np.maximum(s["N"][..., 2:], 0.1)
    s["N"] = add_slopes(s["N"], -k.mean((0, 1)), 1.0)  # un scan un peu penché fausserait l'éclairage de tout un mur
    return dict(A=A, N=s["N"], O=1 - (1 - s["O"]) * ao, R=R, M=s["M"], H=s["H"])


def bombe(s, k, seed, cells=5, sharp=6.0):
    """Agrandit une matière sans motif (mousse, herbe, terre) k fois, par morceaux fondus au hasard.

    Évite de revoir la même tache à chaque période. Mélange renforcé pour garder le contraste."""
    n = s["A"].shape[0]
    N = n * k
    rng = np.random.default_rng(seed)
    pts = (np.stack(np.meshgrid(np.arange(cells * k), np.arange(cells * k)), -1).reshape(-1, 2) + rng.uniform(0.1, 0.9, (cells * cells * k * k, 2))) / (cells * k)
    yy, xx = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing="ij")
    wob = [noise(N, 2 * k, 60 * k, seed + i, 1.1) * 0.012 / k for i in (1, 2)]
    from scipy.spatial import cKDTree
    q = np.stack([(xx + wob[0]) % 1, (yy + wob[1]) % 1], -1).reshape(-1, 2)
    d, i = cKDTree(pts, boxsize=1).query(q, k=3, workers=4)
    w = np.exp(-sharp * cells * k * (d - d[:, :1]) * 2)
    w = (w / w.sum(1, keepdims=True)).astype("f4").reshape(N, N, 3)
    off = rng.integers(0, n, (len(pts), 2))
    jj, ii = np.meshgrid(np.arange(N), np.arange(N))
    out = {q: 0 for q in s}
    for c in range(3):
        o = off[i[:, c]].reshape(N, N, 2)
        a, b = (ii + o[..., 1]) % n, (jj + o[..., 0]) % n
        for q, v in s.items():
            out[q] = out[q] + v[a, b] * (w[..., c] if v.ndim == 2 else w[..., c:c + 1])
    out["N"] /= np.linalg.norm(out["N"], axis=-1, keepdims=True)
    return out


def cicatrise(s, boxes, soft=0.02):
    """Recouvre des accidents trop reconnaissables par la même bande prise plus loin le long du fil.

    boxes : (u0, u1, haut, bas, décalage en u), en fraction du scan, ligne 0 en haut."""
    n = s["A"].shape[0]
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    for u0, u1, h, b, du in boxes:
        w = smooth(u0 - soft, u0 + soft, x) * smooth(u1 + soft, u1 - soft, x) * smooth(h - soft, h + soft, y) * smooth(b + soft, b - soft, y)
        s = {k: mix(v, np.roll(v, -int(du * n), 1), w).astype("f4") for k, v in s.items()}
    s["N"] /= np.linalg.norm(s["N"], axis=-1, keepdims=True)
    return s


def recoud(s, px=10):
    """Referme un léger décrochement au raccord haut et bas : l'écart est réparti sur quelques lignes."""
    out = {}
    t = np.linspace(1, 0, px, dtype="f4")
    for k, v in s.items():
        v = v.copy()
        d = (v[0] - v[-1]) / 2
        w = t.reshape((-1,) + (1,) * (v.ndim - 1))
        v[:px] -= d * w
        v[-px:] += d * w[::-1]
        out[k] = v
    out["N"] /= np.linalg.norm(out["N"], axis=-1, keepdims=True)
    return out


# --- murs ----------------------------------------------------------------------------------------

def enduit_lisse():
    return 3.2, scan(ph("plastered_wall_04"), 1024, keep=0.35, flat=0.7, k=0.9, rough=(0.88, 0.03), relief=1.6)


def enduit_ancien(px=2048, seed=101):
    """Enduit à la chaux taloché à la main : scan taché, ondulations et reprises ajoutées."""
    size = 4.0
    s = scan(ph("plastered_wall_03", "2k"), px, keep=0.55, flat=0.92, k=0.9, rough=(0.9, 0.03), relief=2.0)
    f1, f2 = noise(px, 200, 1000, seed + 1, 0.4), noise(px, 24, 200, seed + 2, 1.1)
    f3, f4 = noise(px, 4, 24, seed + 3, 1.2), noise(px, 1, 5, seed + 4, 1.0)
    # Talochage : larges facettes courbes, grain de sable, quelques fissures en réseau.
    tal = noise(px, 5, 60, seed + 5, 1.2, aspect=2.2)
    ridge = np.abs(noise(px, 2, 40, seed + 6, 1.35))
    cr = smooth(0.012, 0.0, ridge) * smooth(0.6, 1.5, f3 + 0.6 * f4)
    H = 0.0011 * f3 + 0.0009 * tal + 0.00028 * f2 + 0.00010 * f1 - 0.0008 * cr
    A = s["A"] / s["A"].mean((0, 1))
    A = A * (1 + 0.030 * f2 + 0.025 * f1 + 0.020 * tal)[..., None]
    A = A * (1 - 0.35 * blur(cr, 1.0))[..., None]
    N = add_normals(normal(H, size / px), s["N"], 1.0)
    return size, dict(A=A * 0.6, N=N, O=np.clip(occlusion(H, size / px, 0.05), 0, 1), R=s["R"], M=s["M"], H=H)


def _grains(px, size, d, seed, keep=1.0):
    """Grains serrés, périodiques : hauteur 0..1 du dôme le plus proche et numéro du grain. d : diamètre moyen en mètres."""
    from scipy.spatial import cKDTree

    r = np.random.default_rng(seed)
    n = max(4, int(round(size / d)))
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2)
    p = ((g + 0.5 + r.uniform(-0.42, 0.42, g.shape)) * size / n) % size
    p = p[r.random(len(p)) < keep]
    U, V = grid(px, size)
    dist, k = cKDTree(p, boxsize=size).query(np.stack([U, V], -1).reshape(-1, 2) % size, k=2, workers=1)
    edge = (dist[:, 1] - dist[:, 0]).reshape(px, px) / d
    rad = r.uniform(0.42, 0.75, len(p))[k[:, 0]].reshape(px, px)
    dome = np.sqrt(np.clip(1 - (dist[:, 0].reshape(px, px) / (rad * d)) ** 2, 0, 1)) * smooth(0.0, 0.25, edge)
    return dome.astype("f4"), k[:, 0].reshape(px, px), len(p)


def enduit_gratte(px=1024, seed=131):
    """Crépi à grain gratté des immeubles d'après 1950 : grains de 2 à 4 mm, petits creux où un grain est parti."""
    size = 1.28
    s = scan(ph("plastered_wall_04"), px, keep=0.3, flat=0.85, k=0.8, rough=(0.93, 0.02), relief=0.5)
    a, ka, na = _grains(px, size, 0.0042, seed)
    f1, f2 = noise(px, 60, 300, seed + 1, 0.4), noise(px, 3, 24, seed + 2, 1.1)
    trou = smooth(1.5, 2.3, f1)
    H = 0.0011 * a + 0.0004 * f1 - 0.0012 * trou + 0.0002 * f2
    v = np.random.default_rng(seed + 3).normal(1, 0.045, na)[ka]
    A = np.full((px, px, 3), 0.5, "f4") * (v * (0.90 + 0.13 * a) * (1 - 0.22 * trou) * (1 + 0.02 * f2))[..., None]
    O = np.clip(occlusion(H, size / px, 0.012), 0, 1)
    return size, dict(A=A, N=add_normals(normal(H, size / px), s["N"], 0.5), O=O, R=np.full((px, px), 0.94, "f4"), M=s["M"], H=H)


def gravillon_lave(px=1024, seed=141):
    """Panneau de béton à gravillons lavés : galets de 8 à 14 mm, beiges, gris et bruns, pris dans un ciment clair."""
    size = 1.28
    s = scan(ph("concrete_wall_006"), px, keep=0.3, flat=0.9, k=0.6, rough=(0.85, 0.04), relief=0.6)
    a, ka, na = _grains(px, size, 0.0115, seed, keep=0.93)
    b, _, _ = _grains(px, size, 0.0045, seed + 1)
    r = np.random.default_rng(seed + 2)
    tons = np.array([[0.60, 0.54, 0.45], [0.50, 0.48, 0.45], [0.68, 0.64, 0.57], [0.42, 0.33, 0.25], [0.36, 0.35, 0.34]])
    c = tons[r.choice(len(tons), na, p=[0.34, 0.24, 0.20, 0.12, 0.10])] * r.normal(1, 0.08, (na, 1))
    g = smooth(0.12, 0.38, a)
    f = noise(px, 3, 30, seed + 3, 1.0)
    H = 0.0042 * a + 0.0007 * b * (1 - g) + 0.0002 * f
    A = c[ka] * g[..., None] + 0.47 * (1 - g[..., None]) * (0.85 + 0.2 * b[..., None])
    A = A.astype("f4") * (1 + 0.02 * f)[..., None]
    O = np.clip(occlusion(H, size / px, 0.02), 0, 1)
    return size, dict(A=A, N=normal(H, size / px), O=O, R=(0.88 - 0.22 * g).astype("f4"), M=s["M"], H=H)


def gres_moellon():
    return 2.0, scan(ph("yellow_stone_wall"), 1024, keep=0.55, flat=0.5, k=0.95, rough=(0.9, 0.03), relief=1.2)


def pierre_claire():
    """Pierre de taille lisse, assises de 40 cm : vrai mur appareillé, ramené à l'échelle des façades du quartier."""
    return 2.0, recoud(scan(ph("sandstone_blocks_08"), 1024, keep=0.6, flat=0.6, k=1.0, rough=(0.84, 0.04), relief=1.3))


def beton():
    return 2.0, scan(ph("concrete_wall_006"), 1024, keep=0.35, flat=0.9, k=0.62, rough=(0.82, 0.05), relief=0.8)


def bardage_bois():
    return 2.0, scan(ph("wooden_planks"), 1024, keep=0.7, flat=0.4, k=1.0, rough=(0.72, 0.05))


# --- bois : le fil suit u ------------------------------------------------------------------------

def bois_colombage(px=2048):
    """Chêne équarri à la main, fendu par le séchage, peint puis usé : vrai bois, fil le long de u, agrandi par morceaux.

    Le scan fait 0,5 m ; il est posé à 0,6 m et recomposé sur 1,8 m pour qu'un nœud ne revienne pas à chaque poteau."""
    size, n = 1.8, 2304
    s = scan(turn(resize(ph("rough_wood"), n // 3)), n // 3, keep=0.18, flat=0.55, k=0.75, rough=(0.76, 0.06), relief=1.0)
    s = cicatrise(s, [(0.02, 0.09, 0.14, 0.36, 0.13), (0.33, 0.41, 0.53, 0.68, -0.13), (0.88, 0.97, 0.47, 0.63, -0.13),
                      (0.48, 0.63, 0.75, 0.95, -0.21), (0.49, 0.61, 0.47, 0.57, -0.15)])
    s = resize(bombe(s, 3, 111, cells=2, sharp=5.0), px)
    U, V = grid(px, size)
    # Coups de hache en travers du fil, à peine creux : on ne les lit qu'en lumière rasante.
    f = noise(px, 1, 12, 117, 1.0)
    t = (U / (size / 12) + 0.7 * f + 0.37 * (np.floor(V / (size / 9)) % 9)) % 1
    h = 0.0011 * (1 - (2 * np.abs(t - 0.5)) ** 2) * np.clip(0.6 + 0.6 * noise(px, 1, 9, 118, 1.0, aspect=2), 0, 1.5)
    fac = normal(blur(h, 3), size / px)
    s["N"] = add_slopes(s["N"], fac[..., :2] / fac[..., 2:], 1.0)
    return size, s


def bois_peint():
    return 1.2, scan(acg("PaintedWood009A"), 1024, keep=0.12, flat=0.8, k=0.55, rough=(0.52, 0.06), relief=0.8)


def bois_brut():
    return 1.2, scan(acg("PaintedWood007C"), 1024, keep=0.9, flat=0.5, k=1.0, rough=(0.7, 0.05))


# --- métaux --------------------------------------------------------------------------------------

def metal_peint(px=1024, seed=121):
    size = 1.0
    f1, f2 = noise(px, 60, 260, seed + 1, 0.3), noise(px, 8, 60, seed + 2, 1.0)
    f3, f4 = noise(px, 1, 8, seed + 3, 1.0), noise(px, 200, 512, seed + 4, 0.0)
    run = noise(px, 4, 120, seed + 5, 0.9, aspect=0.1)
    chip = smooth(2.75, 3.1, noise(px, 20, 220, seed + 6, 0.7) + 0.35 * f3)
    H = 0.000035 * f1 + 0.00012 * f2 - 0.0002 * chip
    A = np.ones(3, "f4") * (0.5 * (1 + 0.025 * f2 + 0.035 * f3 + 0.035 * run + 0.012 * f4))[..., None]
    A = mix(A, np.array([0.40, 0.27, 0.20], "f4"), chip * 0.8)
    return size, maps(A, H, size, np.clip(0.40 + 0.05 * f3 + 0.05 * run + 0.02 * f4 + 0.3 * chip, 0.2, 0.9))


def metal(px=1024, seed=125):
    """Acier ou aluminium brossé le long de u."""
    size = 1.0
    f1, f2 = noise(px, 30, 512, seed + 1, 0.2, aspect=30), noise(px, 4, 60, seed + 2, 1.1)
    f3 = noise(px, 1, 8, seed + 3, 1.0)
    H = 0.000012 * f1 + 0.000015 * f2
    A = np.ones(3, "f4") * (0.5 * (1 + 0.04 * f1 + 0.015 * f2 + 0.01 * f3))[..., None]
    return size, maps(A, H, size, np.clip(0.38 + 0.05 * f1 + 0.012 * f2, 0.2, 0.8), M=0.95)


def fer_forge(px=1024, seed=131):
    """Fer martelé, peint en noir, rouille aux creux."""
    size = 0.8
    f1, f2 = noise(px, 120, 512, seed + 1, 0.2), noise(px, 10, 80, seed + 2, 0.9)
    f3, f4 = noise(px, 1, 9, seed + 3, 1.0), noise(px, 24, 60, seed + 4, 0.2)
    H = 0.00045 * np.minimum(f4, 0.4) + 0.00018 * f2 + 0.00004 * f1
    rust = smooth(1.2, 2.2, f2 + 0.6 * f3 + 0.3 * f1)
    A = np.ones(3, "f4") * (0.5 * (1 + 0.07 * f2 + 0.05 * f1 + 0.06 * f3))[..., None]
    A = mix(A, np.array([1.0, 0.52, 0.32], "f4") * (0.8 * (1 + 0.2 * f1))[..., None], rust * 0.45)
    return size, maps(np.clip(A, 0.05, 1), H, size, np.clip(0.50 + 0.05 * f1 + 0.05 * f3 + 0.3 * rust, 0.3, 0.95), M=np.clip(0.25 - 0.25 * rust, 0, 1))


def cuivre():
    s = scan(acg("Metal058C"), 1024, keep=0.35, flat=0.6, k=0.8, rough=(0.62, 0.06))
    s["M"] = s["M"] * 0.35
    return 1.6, s


def verre(px=512, seed=141):
    """Verre étiré : planéité imparfaite, visible seulement dans les reflets."""
    size = 2.0
    f2, f3 = noise(px, 1, 7, seed + 1, 1.4, aspect=0.5), noise(px, 3, 30, seed + 2, 1.6)
    H = 0.0011 * f2 + 0.00006 * f3
    dust = noise(px, 2, 60, seed + 3, 0.9)
    return size, maps(np.ones(3, "f4") * (0.5 * (1 + 0.02 * dust))[..., None], H, size, np.clip(0.05 + 0.012 * dust, 0.02, 0.12))


# --- sols ----------------------------------------------------------------------------------------

def gravier():
    return 2.0, scan(ph("gravel_floor_02"), 1024, keep=0.8, flat=0.7, k=0.95, rough=(0.88, 0.03))


def vegetal():
    """Toiture végétalisée : sedum et mousses, scan de 45 cm agrandi trois fois sans répétition."""
    s = bombe(resize(acg("Moss001"), 512), 3, 151)
    m = scan(s, 1024, keep=1.0, flat=0.3, k=0.9, rough=(0.92, 0.03))
    f = noise(1024, 1, 9, 152, 1.0)
    m["A"] = m["A"] * (1 + f[..., None] * np.array([0.10, 0.03, 0.02], "f4"))
    return 1.35, m


def ecorce():
    return 1.6, scan(ph("bark_willow_02"), 1024, keep=0.6, flat=0.8, k=0.9, rough=(0.9, 0.03))


def tissu():
    """Toile de store : armure de lin serrée."""
    return 0.54, scan(tile(resize(ph("rough_linen", "1k"), 512), 2), 1024, keep=0.1, flat=0.9, k=0.6, rough=(0.86, 0.03))


def enseigne(px=512, seed=171):
    """Panneau peint ou émaillé, presque lisse, léger voile de poussière."""
    size = 1.0
    f2, f3 = noise(px, 6, 60, seed + 1, 1.0), noise(px, 1, 6, seed + 2, 1.0)
    run = noise(px, 4, 100, seed + 3, 0.9, aspect=0.1)
    H = 0.00005 * f2 + 0.0001 * f3
    return size, maps(np.ones(3, "f4") * (0.5 * (1 + 0.015 * f2 + 0.02 * f3 + 0.02 * run))[..., None], H, size, np.clip(0.34 + 0.05 * run + 0.03 * f3, 0.15, 0.7))


def eau(px=1024, seed=181):
    """Surface de l'Ill : rides courtes et houle molle, courant le long de u."""
    size = 6.0
    H = 0.010 * noise(px, 2, 9, seed + 1, 1.2, aspect=0.6) + 0.0045 * noise(px, 9, 40, seed + 2, 1.3, aspect=0.55)
    H += 0.0009 * noise(px, 40, 160, seed + 3, 1.2)
    f = noise(px, 1, 12, seed + 4, 1.1)
    return size, maps(np.ones(3, "f4") * (0.5 * (1 + 0.05 * f))[..., None], H, size, np.clip(0.05 + 0.01 * f, 0.02, 0.1), O=1.0)
