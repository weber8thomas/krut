"""Outils communs : bruits périodiques, normales, occlusion, mélange.

Cartes : tableaux carrés, ligne 0 en haut de l'image, donc v croît vers le haut. Tout est périodique.
    A  albédo linéaire (n,n,3)      N  normale tangente (n,n,3), convention OpenGL (vert vers +v)
    O  occlusion   R  rugosité   M  métal   H  relief en mètres (n,n)   alpha  (n,n), facultatif
"""
from __future__ import annotations

import numba as nb
import numpy as np


def lin(c):
    """sRGB 0..1 -> linéaire."""
    c = np.asarray(c, "f4")
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype("f4")


def srgb(c):
    c = np.clip(np.asarray(c, "f4"), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype("f4")


def hexlin(h):
    h = h.lstrip("#")
    return lin([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, "f4")
    if np.ndim(a) == 3 or np.ndim(b) == 3 or (np.ndim(a) == 1 and np.size(a) == 3):
        t = t[..., None]
    return a * (1 - t) + b * t


def grid(n, size):
    """Coordonnées u, v en mètres du centre de chaque pixel."""
    x = (np.arange(n, dtype="f4") + 0.5) * size / n
    return np.meshgrid(x, x[::-1])


def noise(n, lo, hi, seed, slope=1.0, aspect=1.0):
    """Bruit spectral périodique, moyenne 0, écart type 1. lo, hi : cycles par dalle.

    aspect > 1 : étiré le long de u (fil du bois). slope : pente du spectre."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.standard_normal((n, n)).astype("f4"))
    fy, fx = np.fft.fftfreq(n)[:, None] * n, np.fft.rfftfreq(n)[None] * n
    r = np.hypot(fx * aspect, fy)
    w = np.where((r >= lo) & (r <= hi), 1 / np.maximum(r, 1e-6) ** slope, 0)
    w *= np.clip((hi - r) / max(hi * 0.2, 1), 0, 1)
    z = np.fft.irfft2(f * w, s=(n, n)).astype("f4")
    return (z - z.mean()) / max(z.std(), 1e-9)


def blur(a, sigma):
    """Flou gaussien périodique, sigma en pixels."""
    a = np.asarray(a, "f4")
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma) for i in range(a.shape[2])], -1)
    n = a.shape[0]
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)), s=(n, n)).astype("f4")


def normal(h, px):
    """Normale d'un relief périodique. px : taille d'un pixel en mètres."""
    du = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px)
    dv = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) / (2 * px)
    n = np.stack([-du, -dv, np.ones_like(h)], -1).astype("f4")
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def add_normals(a, b, k=1.0):
    """Ajoute le relief de b à a (addition des pentes)."""
    s = a[..., :2] / np.maximum(a[..., 2:], 0.05) + k * b[..., :2] / np.maximum(b[..., 2:], 0.05)
    n = np.concatenate([s, np.ones_like(s[..., :1])], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype("f4")


@nb.njit(parallel=True, fastmath=True)
def _ao(h, px, dirs, radii):
    n = h.shape[0]
    out = np.empty((n, n), np.float32)
    nd, nr = dirs.shape[0], radii.shape[0]
    for y in nb.prange(n):
        for x in range(n):
            s, h0 = 0.0, h[y, x]
            for d in range(nd):
                m = 0.0
                for k in range(nr):
                    r = radii[k]
                    yy, xx = (y + int(round(dirs[d, 1] * r))) % n, (x + int(round(dirs[d, 0] * r))) % n
                    t = (h[yy, xx] - h0) / (r * px)
                    if t > m:
                        m = t
                s += 1.0 / (1.0 + m * m)  # cos² de l'angle d'horizon
            out[y, x] = s / nd
    return out


def occlusion(h, px, reach=0.06, dirs=16, steps=12):
    """Part de ciel visible depuis chaque point du relief. reach : portée en mètres."""
    a = (np.arange(dirs) + 0.5) * 2 * np.pi / dirs
    r = np.unique(np.maximum(1, np.geomspace(1, max(2, reach / px), steps)).round()).astype("f4")
    return _ao(h.astype("f4"), px, np.stack([np.cos(a), np.sin(a)], 1).astype("f4"), r)


def cavity(h, sigma):
    """Creux (> 0) et bosses (< 0) à l'échelle sigma, normalisés."""
    c = blur(h, sigma) - h
    return c / max(c.std(), 1e-9)


def down(a, k):
    """Réduction par moyenne d'un facteur entier k."""
    if k == 1:
        return a
    n = a.shape[0] // k
    return a.reshape(n, k, n, k, *a.shape[2:]).mean((1, 3)).astype("f4")


def rand(ids, seed, lo=0.0, hi=1.0):
    """Valeur aléatoire stable par identifiant entier."""
    x = (np.asarray(ids).astype("u8") * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed * 7919 + 1)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x ^= x >> np.uint64(31)
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x = x * np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (lo + (hi - lo) * (x >> np.uint64(11)).astype("f8") / 2**53).astype("f4")


def sample(img, x, y):
    """Lecture bilinéaire périodique d'une image, x et y en pixels."""
    n, m = img.shape[:2]
    x0, y0 = np.floor(x).astype("i8"), np.floor(y).astype("i8")
    fx, fy = (x - x0).astype("f4"), (y - y0).astype("f4")
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a, b = img[y0 % n, x0 % m], img[y0 % n, (x0 + 1) % m]
    c, d = img[(y0 + 1) % n, x0 % m], img[(y0 + 1) % n, (x0 + 1) % m]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def maps(A, H, size, R, O=None, M=0.0, N=None, reach=0.06, **kw):
    """Assemble les cartes à partir du relief."""
    n = H.shape[0]
    px = size / n
    full = lambda x: np.broadcast_to(np.asarray(x, "f4"), (n, n)).astype("f4")
    A = np.asarray(A, "f4")
    return dict(A=np.broadcast_to(A, (n, n, 3)).astype("f4") if A.ndim < 3 else A, N=normal(H, px) if N is None else N,
                O=occlusion(H, px, reach) if O is None else full(O), R=full(R), M=full(M), H=H.astype("f4"), **kw)


def photo(scan, scale, X, Y, ids, seed, high=None):
    """Grain photographique : lit un scan sans motif au droit de chaque bloc, avec un décalage propre à chacun.

    scan : dictionnaire de cartes ; scale : sa taille réelle en mètres ; X, Y : position dans le bloc, en mètres.
    high : écart type du flou (px) retiré pour ne garder que le détail. -> couleur relative (moyenne 1), pentes (n,n,2)"""
    A = scan["A"]
    n = A.shape[0]
    if high:
        A = A / np.maximum(blur(A, high), 1e-3)
    A = A / A.mean((0, 1))
    sl = scan["N"][..., :2] / np.maximum(scan["N"][..., 2:], 0.1)
    x, y = X / scale * n + rand(ids, seed) * n, -Y / scale * n + rand(ids, seed + 100) * n
    q = sample(np.concatenate([A, sl], -1), x, y)
    return q[..., :3], q[..., 3:]


def add_slopes(N, slopes, k):
    """Ajoute des pentes à une normale."""
    v = np.concatenate([N[..., :2] / np.maximum(N[..., 2:], 0.05) + k * slopes, np.ones_like(N[..., :1])], -1)
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype("f4")


LUM = np.array([0.2126, 0.7152, 0.0722], "f4")


def mono(A, keep=0.2):
    """Ramène l'albédo vers sa luminance : la couleur viendra de la teinte. keep : part de couleur gardée."""
    l = (A @ LUM)[..., None]
    a = A / np.maximum(A.mean((0, 1)), 1e-4)
    g = l / max(l.mean(), 1e-4)
    return g * (1 - keep) + a * keep
