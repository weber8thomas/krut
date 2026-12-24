"""Façades automatiques : fenêtres des murs sans relevé, lues sur la texture de la maquette 2022.

Le mur est redressé, un petit réseau appris sur les murs relevés à la main note chaque baie possible, puis on cherche
la grille : les baies d'un étage partagent leur appui et leur hauteur, celles d'une travée leur axe et leur largeur.
Une case cachée par un arbre ou un toit voisin est complétée, si sa travée a deux baies lues ; une case où l'enduit se voit reste pleine.

Mesure sur des maisons que le réseau n'a jamais vues (73 murs relevés à la main, 788 fenêtres) : 75 % des fenêtres sont retrouvées,
89 % des fenêtres lues sont justes. Écart médian, une fois chaque mur recalé d'un bloc : 5 cm sur l'axe, 16 sur la largeur, 18 sur la hauteur.
Altitude des appuis, sans ce recalage (88 murs) : 22 cm d'écart médian sur la texture seule, 12 après la passe laser, 8 sur les murs qu'elle vérifie.
D'où les certitudes : 3 pour une baie lue dont la hauteur est vérifiée, 2 si elle ne l'est pas, 1 pour une baie complétée ; jamais plus.

Rien de l'image n'est conservé : seules sortent des mesures, dans data/auto/<îlot>.json.

    python pipeline/facade_auto.py apprendre            -> data/auto/modele.npz
    python pipeline/facade_auto.py lire B079 [B080 ...]     -> data/auto/B079.json, hauteurs recalées au laser
    python pipeline/facade_auto.py recaler B079 [B080 ...]  hauteurs seules
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
import scipy.fft as sf
from shapely.geometry import Point
from shapely.strtree import STRtree

from config import ROOT, WORK

OUT = ROOT / "data" / "auto"
PX = 20  # pixels par mètre du mur redressé
N = 16  # côté de l'imagette lue par le réseau
MX, MY = 2.2, 1.6  # elle couvre 2,2 largeurs sur 1,6 hauteur : volets et linteau compris
WS, HS = np.array([0.62, 0.8, 1.0, 1.25, 1.6, 2.1]), np.array([0.75, 1.0, 1.3, 1.65, 2.0, 2.4])
SPANS = (48, 64, 80, 96, 128, 160, 192, 240, 288, 360, 432, 512)  # tailles de transformée, peu nombreuses pour garder les noyaux
LONE = 3.5  # score qu'une baie seule sur son mur doit atteindre
SHY = 0.5  # réserve ajoutée au réseau : mieux vaut une baie de moins qu'une fausse
STEP = 0.1  # maille des cartes de score, en mètres


# ---------------------------------------------------------------- mur redressé


@lru_cache
def soil():
    d = np.load(WORK / "rasters.npz")
    return d["sol"], d["extent"]


def ground(a, b):
    """Altitude du sol (LiDAR) à 1 m devant le mur, ou None."""
    z, e = soil()
    n = np.array([(b - a)[1], -(b - a)[0]]) / math.dist(a, b)
    p = np.array([a + (b - a) * k + n for k in np.linspace(0.05, 0.95, 15)])
    i, j = ((e[3] - p[:, 1]) * 4).astype(int), ((p[:, 0] - e[0]) * 4).astype(int)
    v = z[i.clip(0, z.shape[0] - 1), j.clip(0, z.shape[1] - 1)]
    return float(np.nanmedian(v)) if np.isfinite(v).any() else None


def ortho(shell, a, b, z0, z1, px=PX, depth=1.6, upright=0.8):
    """Mur a-b redressé d'après la texture : (image BGR, masque des pixels couverts). depth, upright : écart au plan et aplomb admis."""
    v, tex = shell["v"], shell["tex"]
    L = math.dist(a, b)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    w, h = max(int(round(L * px)), 1), max(int(round((z1 - z0) * px)), 1)
    out, front = np.full((h, w, 3), 128, "u1"), np.full((h, w), -99.0, "f4")
    TH, TW = tex.shape[:2]
    for f, st in zip(shell["faces"], shell["uv"]):
        P = v[f]
        c = np.cross(P[1] - P[0], P[2] - P[0])
        k = np.linalg.norm(c)
        if k < 1e-6 or (c / k)[:2] @ n < upright:
            continue
        d = (P[:, :2] - a) @ n
        if abs(d).max() > depth:
            continue
        q = np.stack([((P[:, :2] - a) @ t) * px, (z1 - P[:, 2]) * px], 1).astype("f4")
        s = np.stack([st[:, 0] * TW, (1 - st[:, 1]) * TH], 1).astype("f4")
        lo, hi = np.maximum(np.floor(q.min(0)).astype(int), 0), np.minimum(np.ceil(q.max(0)).astype(int) + 1, (w, h))
        s0, s1 = np.maximum(np.floor(s.min(0) - 3).astype(int), 0), np.ceil(s.max(0) + 3).astype(int)
        src = tex[s0[1]:s1[1], s0[0]:s1[0]]
        if (hi <= lo).any() or not src.size:
            continue
        q, s = q - lo, s - s0
        S = np.c_[s, np.ones(len(s))]
        A = np.linalg.lstsq(S, q, rcond=None)[0].T
        parts = [(list(range(len(f))), A)]
        if np.abs(S @ A.T - q).max() > 1:  # face pliée : triangle par triangle
            fans = [[0, i, i + 1] for i in range(1, len(f) - 1)]
            parts = [(r, cv2.getAffineTransform(s[r].astype("f4"), q[r].astype("f4"))) for r in fans if abs(np.linalg.det(np.c_[q[r], np.ones(3)])) >= 1]
        for r, A in parts:
            size = (int(hi[0] - lo[0]), int(hi[1] - lo[1]))
            m = np.zeros(size[::-1], "u1")
            cv2.fillPoly(m, [np.round(q[r]).astype(int)], 1)
            im = cv2.warpAffine(src, A, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            z = front[lo[1]:hi[1], lo[0]:hi[0]]
            m = (m == 1) & (z < d.mean())
            out[lo[1]:hi[1], lo[0]:hi[0]][m] = im[m]
            z[m] = d.mean()
    return out, front > -99


def lab(im):
    return cv2.cvtColor(im.astype("f4") / 255, cv2.COLOR_BGR2LAB)


# ---------------------------------------------------------------- réseau : une couche cachée, sans dépendance


def features(p):
    """Imagettes Lab (n, N+2, N+2, 3) -> vecteurs : clarté, contours, teinte, ramenés au contraste local."""
    L = p[..., 0]
    gx, gy = np.abs(L[:, 1:-1, 2:] - L[:, 1:-1, :-2]), np.abs(L[:, 2:, 1:-1] - L[:, :-2, 1:-1])
    c = (p[..., 1] * 0.7 - p[..., 2] * 0.7)[:, 1:-1, 1:-1]
    n = len(p)
    V = np.stack([L[:, 1:-1, 1:-1], gx, gy, c], 1).reshape(n, 4, -1).astype("f4")
    m, s, cm = V[:, 0].mean(1, keepdims=True), V[:, 0].std(1, keepdims=True) + 1.5, V[:, 3].mean(1, keepdims=True)
    V[:, 0] = (V[:, 0] - m) / s
    V[:, 1] /= s
    V[:, 2] /= s
    V[:, 3] = (V[:, 3] - cm) / 8
    return np.hstack([V.reshape(n, -1), np.log(s) - 2, (m - 50) / 25, cm / 15, V[:, 3].std(1, keepdims=True)]).astype("f4")


class Net:
    def __init__(self, params):
        self.p, self.k = [np.asarray(q, "f4") for q in params], {}

    @classmethod
    def new(cls, hidden=32, seed=0):
        d, r = 4 * N * N + 4, np.random.default_rng(seed)
        return cls([r.normal(0, 1 / math.sqrt(d), (d, hidden)), np.zeros(hidden), r.normal(0, 0.2, (hidden, 2)), np.zeros(2)])

    def __call__(self, X):
        """Scores [baie, volet ouvert] de chaque imagette ; positif : plutôt oui."""
        A, b, C, d = self.p
        return np.maximum(X @ A + b, 0) @ C + d

    def fit(self, X, y, epochs=16, lr=2e-3, l2=3e-3, batch=256, seed=0):
        """Descente de gradient (Adam), un tiers des neurones masqués à chaque pas. y (n, 2), nan : on ne sait pas."""
        r = np.random.default_rng(seed)
        m, v, k, T = [np.zeros_like(p) for p in self.p], [np.zeros_like(p) for p in self.p], 0, epochs * (len(X) // batch)
        for _ in range(epochs):
            o = r.permutation(len(X))
            for i in range(0, len(o) - batch + 1, batch):
                x, t = X[o[i:i + batch]], y[o[i:i + batch]]
                A, b, C, d = self.p
                keep = ((r.random((batch, len(b))) > 0.3) / 0.7).astype("f4")
                H = np.maximum(x @ A + b, 0) * keep
                G = (np.nan_to_num(1 / (1 + np.exp(-(H @ C + d))) - t) / batch).astype("f4")
                B = (G @ C.T) * (H > 0) * keep
                k += 1
                a = lr * (1 - k / T) + 1e-5
                for q, g in enumerate((x.T @ B + l2 * A, B.sum(0), H.T @ G + l2 * C, G.sum(0))):
                    m[q] = 0.9 * m[q] + 0.1 * g
                    v[q] = 0.999 * v[q] + 0.001 * g * g
                    self.p[q] = (self.p[q] - a * (m[q] / (1 - 0.9 ** k)) / (np.sqrt(v[q] / (1 - 0.999 ** k)) + 1e-7)).astype("f4")
        return self

    def dense(self, q):
        """Scores de l'imagette centrée en chaque nœud d'une image Lab réduite (h, w) -> (h+1, w+1, 2). Convolution par Fourier."""
        p = cv2.copyMakeBorder(q, N // 2, N // 2, N // 2, N // 2, cv2.BORDER_CONSTANT, value=(55, 0, 0))
        L, c = p[..., 0], p[..., 1] * 0.7 - p[..., 2] * 0.7
        T = np.stack([L, np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=1)), np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=1)), c]).astype("f4")
        h, w = q.shape[0] + 1, q.shape[1] + 1
        F = tuple(next((x for x in SPANS if x >= y), None) or sf.next_fast_len(y, True) for y in p.shape[:2])
        A, b, C, d = self.p
        if F not in self.k:
            if sum(x.nbytes for x in self.k.values()) > 5e8:
                self.k.clear()
            self.k[F] = np.conj(sf.rfft2(A[:4 * N * N].T.reshape(-1, 4, N, N), F, axes=(2, 3))).astype("c8")
        K, Q = self.k[F], sf.rfft2(T, F, axes=(1, 2))
        r = sf.irfft2(np.stack([(Q[None, :3] * K[:, :3]).sum(1), Q[None, 3] * K[:, 3]]), F, axes=(2, 3))[:, :, :h, :w].astype("f4")
        box = lambda x: cv2.boxFilter(x, cv2.CV_32F, (N, N), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:h, :w]
        m, cm = box(L), box(c)
        s, cs = np.sqrt(np.clip(box(L * L) - m * m, 0, None)) + 1.5, np.sqrt(np.clip(box(c * c) - cm * cm, 0, None)) / 8
        g = [np.log(s) - 2, (m - 50) / 25, cm / 15, cs]
        S0, S3, e = A[:N * N].sum(0), A[3 * N * N:4 * N * N].sum(0), A[4 * N * N:]
        up = lambda x: x[:, None, None]
        H = r[0] / s - m / s * up(S0) + r[1] / 8 - cm / 8 * up(S3) + sum(up(e[i]) * g[i] for i in range(4)) + up(b)
        return np.moveaxis(np.tensordot(C.T, np.maximum(H, 0), 1), 0, -1) + d


def iou(b, B):
    """Recouvrement de la boîte b (u et z du centre, w, h) avec chacune de B."""
    x = np.minimum(b[0] + b[2] / 2, B[:, 0] + B[:, 2] / 2) - np.maximum(b[0] - b[2] / 2, B[:, 0] - B[:, 2] / 2)
    y = np.minimum(b[1] + b[3] / 2, B[:, 1] + B[:, 3] / 2) - np.maximum(b[1] - b[3] / 2, B[:, 1] - B[:, 3] / 2)
    i = np.clip(x, 0, None) * np.clip(y, 0, None)
    return i / (b[2] * b[3] + B[:, 2] * B[:, 3] - i)


class Wall:
    """Mur redressé et ses cartes de score, calculées à la demande sur une maille commune."""

    def __init__(self, net, im, mask, z0):
        self.net, self.im, self.mask, self.lab, self.maps = net, im, mask, lab(im), {}
        self.H, self.W = im.shape[0] / PX, im.shape[1] / PX
        self.z0, self.z1 = z0, z0 + self.H
        self.nu, self.nz = int(round(self.W / STEP)) + 1, int(round(self.H / STEP)) + 1

    def score(self, w, h):
        """Carte [z croissant, u] des scores d'une baie w x h ; nœuds tous les STEP mètres depuis (0, z0). Un volet qui l'emporte la fait baisser."""
        k = round(float(w), 2), round(float(h), 2)
        if k not in self.maps:
            q = self.both(w, h)
            self.maps[k] = q[..., 0] - SHY - np.clip(q[..., 1], 0, 4) * 0.75
        return self.maps[k]

    def both(self, w, h):
        """Carte des deux scores."""
        k = round(float(w), 2), round(float(h), 2), "deux"
        if k not in self.maps:
            n, m = max(int(round(self.H * N / (MY * h))), 3), max(int(round(self.W * N / (MX * w))), 3)
            s = self.net.dense(cv2.resize(self.lab, (m, n), interpolation=cv2.INTER_AREA))
            x = (np.arange(self.nu) * STEP / self.W * m).astype("f4")
            y = ((self.H - np.arange(self.nz) * STEP) / self.H * n).astype("f4")
            self.maps[k] = cv2.remap(s.astype("f4"), np.tile(x, (self.nz, 1)), np.tile(y[:, None], (1, self.nu)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return self.maps[k]

    def at(self, u, z, w, h, du=0.1, dz=0.1):
        """Meilleur score autour de (u, z) du centre."""
        s = self.score(w, h)
        i, j, di, dj = round((z - self.z0) / STEP), round(u / STEP), round(dz / STEP), round(du / STEP)
        q = s[max(i - di, 0):max(i + di + 1, 0), max(j - dj, 0):max(j + dj + 1, 0)]
        return float(q.max()) if q.size else -9.0

    def crop(self, u0, u1, z0, z1):
        """Tranche de pixels du rectangle, en Lab et masque."""
        y = slice(max(int(round((self.z1 - z1) * PX)), 0), max(int(round((self.z1 - z0) * PX)), 0))
        x = slice(max(int(round(u0 * PX)), 0), max(int(round(u1 * PX)), 0))
        return self.lab[y, x][self.mask[y, x]]

    def volume(self, sparse=False):
        """Toutes les tailles d'un coup : S[largeur, hauteur, z, u]. Une baie démesurément plate ou étroite vaut -9. sparse : une taille sur quatre."""
        if "S" not in self.maps:
            S = np.full((len(WS), len(HS), self.nz, self.nu), -9.0, "f4")
            for i, w in enumerate(WS):
                for j, h in enumerate(HS):
                    if 0.55 <= h / w <= 3.1 and not (sparse and (i % 2 or j % 2 == 0)):
                        S[i, j] = self.score(w, h)
            self.maps["S"] = S
        return self.maps["S"]

    def peaks(self, floor=0.0, cover=0.25, sparse=False):
        """Baies les plus nettes, prises une à une, sans recouvrement : [score, u, z, w, h] (centres)."""
        S = self.volume(sparse)
        F = S.reshape(-1, self.nz, self.nu)
        m = F.max(0)
        i, j = np.nonzero((m >= cv2.dilate(m, np.ones((5, 5), "u1"))) & (m > floor))
        k = F[:, i, j].argmax(0)
        C, K = np.c_[m[i, j], j * STEP, self.z0 + i * STEP, WS[k // len(HS)], HS[k % len(HS)]], []
        C = C[np.argsort(-C[:, 0])]
        while len(C):
            K.append(C[0])
            C = C[1:][iou(C[0, 1:], C[1:, 1:]) < cover]
        return np.array(K).reshape(-1, 5)


# ---------------------------------------------------------------- grille


def groups(x, w, tol):
    """Valeurs regroupées autour des plus sûres : indices par groupe."""
    out = []
    for i in np.argsort(-w):
        d = [abs(x[i] - np.average(x[g], weights=w[g])) for g in out]
        if d and min(d) < tol:
            out[int(np.argmin(d))].append(i)
        else:
            out.append([i])
    return out


def spaced(G, size, gap, least, cost):
    """Suite de positions la mieux notée : G[taille, position], écart minimal `gap` entre deux bords et `least` entre deux axes.

    -> [(position, taille)] en indices, dans l'ordre."""
    n = G.shape[1]
    best, last = np.zeros(n + 1), [None] * (n + 1)  # best[i] : meilleure somme avec tout centre avant i
    T = [np.full(n, -np.inf) for _ in size]
    back = [np.full(n, -1) for _ in size]
    run = [np.zeros(n + 1) for _ in size]  # meilleure somme finissant par cette taille, avant i
    arg = [np.full(n + 1, -1) for _ in size]
    for i in range(n):
        for a, sa in enumerate(size):
            g = G[a, i] - cost
            if g <= 0:
                continue
            v, p = 0.0, None
            for b, sb in enumerate(size):
                k = i - int(math.ceil(max(least, (sa + sb) / 2 + gap) / STEP - 1e-6))
                if k >= 0 and run[b][k + 1] > v:
                    v, p = run[b][k + 1], (b, arg[b][k + 1])
            T[a][i], back[a][i] = g + v, -1 if p is None else p[0] * n + p[1]
        for a in range(len(size)):
            run[a][i + 1], arg[a][i + 1] = run[a][i], arg[a][i]
            if T[a][i] > run[a][i + 1]:
                run[a][i + 1], arg[a][i + 1] = T[a][i], i
    a = int(np.argmax([r[n] for r in run]))
    i, out = arg[a][n], []
    while i >= 0:
        out.append((int(i), a))
        p = back[a][i]
        a, i = (int(p // n), int(p % n)) if p >= 0 else (a, -1)
    return out[::-1]


class Plain:
    """Enduit nu ou non : teinte du mur entre les baies, et peu de contraste."""

    def __init__(self, W, cells, g, top):
        m = W.mask.copy()
        y = (W.z1 - (np.arange(m.shape[0]) + 0.5) / PX)
        m[(y > top - 0.3) | (y < g + 1.0)] = False
        zone = np.zeros_like(m)
        for u, z, w, h in cells:
            y0, y1, x0, x1 = (int(max(v * PX, 0)) for v in (W.z1 - z - h / 2, W.z1 - z + h / 2, u - 2.4 * w, u + 2.4 * w))
            zone[y0:y1, x0:x1] = True
        for u, z, w, h in cells:
            y0, y1, x0, x1 = (int(max(v * PX, 0)) for v in (W.z1 - z - h / 2 - 0.25, W.z1 - z + h / 2 + 0.25, u - w - 0.1, u + w + 0.1))
            zone[y0:y1, x0:x1] = False
        L = W.lab[..., 0]
        flat = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)) / 8
        self.flat, self.W = flat, W
        s = m & zone & (flat < 2.5)
        s = s if s.sum() > 200 else m & (flat < 1.5)
        self.n = int(s.sum())
        self.lab = np.median(W.lab[s], 0) if self.n > 50 else None

    def __call__(self, u, z, w, h):
        W = self.W
        y = slice(max(int((W.z1 - z - h / 2) * PX), 0), max(int((W.z1 - z + h / 2) * PX), 0))
        x = slice(max(int((u - w / 2) * PX), 0), max(int((u + w / 2) * PX), 0))
        m = W.mask[y, x]
        if self.lab is None or m.sum() < 60:
            return False
        c = np.median(W.lab[y, x][m], 0)
        return bool(abs(c[0] - self.lab[0]) < 22 and np.hypot(*(c[1:] - self.lab[1:])) < 7 and np.percentile(self.flat[y, x][m], 80) < 3.2)


def tune(v, k, size):
    """Taille affinée entre les valeurs essayées : sommet de la parabole des scores, en échelle logarithmique."""
    if 0 < k < len(size) - 1 and min(v[k - 1], v[k + 1]) > -5:
        x = np.log(size[k - 1:k + 2])
        c = np.polyfit(x, v[k - 1:k + 2], 2)
        if c[0] < -1e-6:
            return float(np.exp(np.clip(-c[1] / 2 / c[0], (x[0] + x[1]) / 2, (x[1] + x[2]) / 2)))
    return float(size[k])


APART = 0.4  # mur entre deux baies d'un étage, en mètres : ce qui touche une baie est son volet


def clip(x, lo=-0.35, hi=2.5):
    """Score borné en bas, amorti en haut : une seule baie très nette ne décide pas d'un étage, mais la meilleure taille reste la meilleure."""
    return np.maximum(np.where(x > hi, hi + (x - hi) * 0.25, x), lo)


def grid(W, g, top, share=0.8, cost=0.9, alone=2.4):
    """Baies du mur entre le sol g et l'égout top : [(u, z, w, h, score, lue)], centres.

    share : poids de ce que montrent les autres étages au même aplomb ; cost : score à dépasser pour ouvrir une baie."""
    S = W.volume()
    z, u = W.z0 + np.arange(W.nz) * STEP, np.arange(W.nu) * STEP
    ok = np.ones(S.shape, bool)
    for j, h in enumerate(HS):
        ok[:, j] &= ((z + h / 2 < top + 0.12) & (z - h / 2 > g - 0.35))[None, :, None]
    solid = cv2.resize(W.mask.astype("f4")[::-1], (W.nu, W.nz), interpolation=cv2.INTER_AREA)
    for i, w in enumerate(WS):
        ok[i] &= (u > 0.36 * w) & (u < W.W - 0.36 * w)
        for j, h in enumerate(HS):  # la baie tient dans le mur : pignon, ressaut, toit voisin
            ok[i, j] &= cv2.blur(solid, (max(int(w * 0.72 / STEP), 1), max(int(h * 0.8 / STEP), 1))) > 0.9
    S = np.where(ok, S, -9.0)
    near = np.stack([[cv2.dilate(q, np.ones((3, 3), "u1")) for q in p] for p in S])  # tolérance d'une maille
    K = W.peaks(0.4)
    if not len(K):
        return []
    q, cols = np.logaddexp(0, K[:, 0]), []  # travées de départ : (indice u, indice largeur)
    for c in groups(K[:, 1], q, 0.4):
        if q[c].sum() > 1:
            cols.append((min(int(round(np.average(K[c, 1], weights=q[c]) / STEP)), W.nu - 1), int(np.abs(np.log(WS / np.average(K[c, 3], weights=q[c]))).argmin())))
    rows = []
    for _ in range(3):
        rows = spaced(sum(clip(near[i, :, :, j]) for j, i in cols), HS, 0.45, 2.2, 1.6) if cols else []
        cols = spaced(sum(clip(near[:, j, i, :]) for i, j in rows), WS, APART, 1.0, 1.0) if rows else []
    out = []
    if rows and cols:
        flat = Plain(W, [(u[a], z[i], WS[b], HS[j]) for i, j in rows for a, b in cols], g, top)
        E = np.stack([clip(near[:, j, i, :]) for i, j in rows])  # [étage, largeur, u]
        for k, (i, j) in enumerate(rows):  # chaque étage a ses travées, attirées par celles des autres
            G = near[:, j, i, :] + (share * np.delete(E, k, 0).mean(0) if len(rows) > 1 else 0)
            here = spaced(clip(G, -9, 4), WS, APART, 1.0, cost)
            if not here:
                continue
            h = tune(sum(clip(near[b, :, i, a]) for a, b in here), j, HS)
            # La tolérance d'une maille est levée : l'étage, puis chaque axe, se posent sur leur maximum.
            i = max(range(max(i - 1, 0), min(i + 2, W.nz)), key=lambda y: sum(clip(S[b, j, y, max(a - 1, 0):a + 2].max(), -2, 6) for a, b in here))
            here = [(max(range(max(a - 1, 0), min(a + 2, W.nu)), key=lambda x: S[b, j, i, x]), b) for a, b in here]
            for a, b in here:
                s = float(near[b, j, i, a])
                if s < 1.2 and flat(u[a], z[i], WS[b], HS[j]):  # enduit nu entre deux baies
                    continue
                out.append((float(u[a]), float(z[i]), tune(clip(near[:, j, i, a]), b, WS), h, s, True))
    clash = lambda u, z, w, h, o: abs(u - o[0]) < (w + o[2]) / 2 + APART and abs(z - o[1]) < (h + o[3]) / 2 + 0.25
    for s, x, y, w, h in K:  # baies franches hors grille : escalier à mi-étage, œil isolé
        if s > alone and y + h / 2 < top + 0.12 and y - h / 2 > g - 0.35 and not any(clash(x, y, w, h, o) for o in out):
            out.append((float(x), float(y), float(w), float(h), float(s), True))
    return tall(W, align(even(W, out)), g)


def even(W, cells, loss=0.6):
    """Une baie bien plus large que les autres de son étage reprend leur largeur, sauf si la sienne se lit nettement mieux."""
    out = list(cells)
    a = np.array([c[:5] for c in cells], "f8").reshape(-1, 5)
    for r in groups(a[:, 1], np.ones(len(a)), 0.3) if len(a) else ():
        if len(r) < 3:
            continue
        w = float(np.median(a[r, 2]))
        for k in r:
            u, z, x, h, s = a[k]
            if x > 1.35 * w and abs(h - np.median(a[r, 3])) < 0.4:
                e, t = max(((e, W.at(u + e, z, *near_size(w, h), 0, 0.1)) for e in np.arange(-0.4, 0.41, 0.1)), key=lambda q: q[1])
                if t > s - loss:
                    out[k] = (u + float(e), z, w, h, t, True)
    return out


def tall(W, cells, g, gain=0.3):
    """Portes-fenêtres : même linteau que l'étage, mais plus hautes. Décidé pour toute la travée, si la hauteur s'y lit mieux en moyenne."""
    if not cells:
        return cells
    out = list(cells)
    a = np.array([c[:5] for c in cells], "f8")
    for c in groups(a[:, 0], np.logaddexp(0, a[:, 4]) + 0.05, 0.35):
        best = (gain, None)
        for H in HS[HS >= 2.0]:
            new = []
            for k in c:
                u, z, w, h, _ = a[k]
                y = z + h / 2 - H / 2
                under = max((o[1] + o[3] / 2 for o in cells if o[1] < z - 0.5 and abs(o[0] - u) < (o[2] + w) / 2), default=-99) + APART
                if H > 1.2 * h and y - H / 2 > max(g - 0.1, under):
                    ww = near_size(w, h)
                    new.append((k, y, H, W.at(u, y, ww[0], H, 0, 0.1) - W.at(u, z, *ww, 0, 0.1)))
            d = [q[3] for q in new]
            if len(new) >= max(2, 0.6 * len(c)) and np.mean(d) > best[0] and np.mean(np.array(d) > 0) >= 0.6:
                best = (np.mean(d), new)
        for k, y, H, _ in best[1] or ():
            out[k] = (out[k][0], y, out[k][2], float(H), *out[k][4:])
    return out


def align(cells, tol=0.3):
    """Même axe pour les baies d'une travée, sauf écart franc ; largeurs voisines ramenées à une seule."""
    if len(cells) < 2:
        return cells
    a = np.array([c[:5] for c in cells], "f8")
    q = np.logaddexp(0, a[:, 4]) + 0.05
    b = a.copy()
    for c in groups(a[:, 0], q, tol):
        b[c, 0] = np.average(a[c, 0], weights=q[c])
    for c in groups(np.log(a[:, 2]), q, 0.16):
        b[c, 2] = np.exp(np.average(np.log(a[c, 2]), weights=q[c]))
    return [(*map(float, x[:4]), c[4], c[5]) for x, c in zip(b, cells)]


def visible(W, flat, cells, g, top):
    """Part du mur où l'on voit l'enduit ou une baie lue, et non un arbre ou un toit."""
    if flat.lab is None:
        return 0.0
    y = W.z1 - (np.arange(W.mask.shape[0]) + 0.5) / PX
    m = W.mask & ((y > g + 0.3) & (y < top - 0.2))[:, None]
    c = cv2.GaussianBlur(W.lab, (0, 0), 3)
    ok = (np.abs(c[..., 0] - flat.lab[0]) < 24) & (np.hypot(c[..., 1] - flat.lab[1], c[..., 2] - flat.lab[2]) < 9)
    for u, z, w, h, *_ in cells:
        y0, y1, x0, x1 = (int(max(v * PX, 0)) for v in (W.z1 - z - h / 2 - 0.2, W.z1 - z + h / 2 + 0.2, u - w, u + w))
        ok[y0:y1, x0:x1] = True
    return float(ok[m].mean()) if m.any() else 0.0


def complete(W, cells, g, top, flat=None):
    """Baies cachées, travée par travée, en descendant des étages lus : jamais par le seul rang, ni d'après une seule baie. Un rez caché ne copie pas les étages."""
    if len(cells) < 2:
        return cells
    flat = flat or Plain(W, [c[:4] for c in cells], g, top)
    a = np.array([c[:5] for c in cells], "f8")
    q = np.logaddexp(0, a[:, 4]) + 0.05
    rows, wide = [], {}
    for r in groups(a[:, 1], q, 0.5):
        rows.append((np.average(a[r, 1], weights=q[r]), float(np.median(a[r, 3])), len(r)))
        wide[rows[-1][0]] = float(np.median(a[r, 2]))  # soupiraux d'une cave : ni la hauteur ni la largeur des étages
    most = max(r[2] for r in rows)
    main = sorted((r for r in rows if r[2] >= max(1, 0.4 * most)), key=lambda r: r[0])
    gaps = [y[0] - x[0] for x, y in zip(main, main[1:]) if 2.3 < y[0] - x[0] < 4.4]
    pitch = float(np.median(gaps)) if gaps else 3.0
    h = float(np.median([r[1] for r in main]))
    for x, y in zip(main[:], main[1:]):  # étage illisible entre deux étages lus
        k = int(round((y[0] - x[0]) / pitch))
        main += [(x[0] + (y[0] - x[0]) * i / k, h, 0) for i in range(1, k)]
    z = min(r[0] for r in rows)
    while z - pitch - h / 2 > g + 0.25:
        z -= pitch
        main.append((z, h, 0))
    main.sort(key=lambda r: -r[0])
    out = list(cells)
    clash = lambda u, z, w, h, o: abs(u - o[0]) < (w + o[2]) / 2 + APART - 0.01 and abs(z - o[1]) < (h + o[3]) / 2 + 0.1
    for c in groups(a[:, 0], q, 0.35):
        u, full = np.average(a[c, 0], weights=q[c]), np.average(a[c, 2], weights=q[c])
        if not full / 2 + 0.1 < u < W.W - full / 2 - 0.1:
            continue
        for z, h, n in main:
            w = min(full, 1.3 * wide[z]) if n and h < 1.1 else full
            up = int((a[c, 1] > z + 1.5).sum())  # étages lus au-dessus, dans la même travée
            if any(clash(u, z, w, h, o) for o in out) or up == 0 or (up == 1 and n == 0):
                continue
            s = W.at(u, z, *near_size(w, h), 0.2, 0.3)
            if s > 0.6:
                out.append((u, z, w, h, s, True))
            elif sum(cells[i][5] for i in c) < 2 or flat(u, z, w, h):
                continue
            elif z - g > 2.9 or n:
                out.append((u, z, w, h, None, False))
            elif not any(flat(u + e, g + 1.75, 0.4, 1.2) for e in (-w / 2 - 0.5, w / 2 + 0.5)):  # rez entièrement caché, assez large
                out.append((u, g + 0.95 + min(h, 1.6) / 2, min(w, 1.4), min(h, 1.6), None, False))
    return out


def above(cells, g, least=0.6):
    """Aucun appui sous le sol : une baie qui y descend est coupée au ras du sol, ou ôtée s'il n'en reste presque rien."""
    out = []
    for u, z, w, h, s, seen in cells:
        lo, hi = max(z - h / 2, g), z + h / 2
        if hi - lo >= min(least, h):
            out.append((u, (lo + hi) / 2, w, hi - lo, s, seen))
    return out


def near_size(w, h):
    return WS[np.abs(np.log(WS / w)).argmin()], HS[np.abs(np.log(HS / h)).argmin()]


# ---------------------------------------------------------------- lecture d'un bâtiment


@lru_cache
def city():
    """Emprises de tous les bâtiments, pour les murs mitoyens."""
    import shell

    T = shell.table()
    g = list(T.geometry)
    return T, g, STRtree(g)


def hidden(bid, a, b, reach=0.6, step=0.25):
    """Hauteur d'un bâtiment collé au mur, tous les `step` mètres : -inf là où le mur est libre. -> (abscisses, altitudes)"""
    T, g, tree = city()
    L = math.dist(a, b)
    t = (b - a) / L
    p = np.array([t[1], -t[0]]) * reach
    u = np.arange(step / 2, L, step)
    z = np.full(len(u), -np.inf)
    for i in tree.query(Point((a + b) / 2).buffer(L / 2 + 2)):
        if T.index[i] != bid:
            c = np.array([g[i].covers(Point(a + t * x + p)) for x in u])
            z[c] = np.maximum(z[c], T.zmax.iloc[i])
    return u, z


def free(sh, bid, a, b, least=1.6):
    """Parties du mur a-b qui dépassent d'au moins 2,4 m ce qui y est accolé : [(a, b, altitudes cachées)]."""
    L, hi = math.dist(a, b), float(sh["v"][:, 2].max())
    t = (b - a) / L
    u, z = hidden(bid, a, b)
    ok, out, i = z < hi - 2.4, [], 0
    while i < len(u):
        j = i
        while j < len(u) and ok[j] == ok[i]:
            j += 1
        x0, x1 = (0.0 if i == 0 else u[i] - 0.125), (L if j == len(u) else u[j - 1] + 0.125)
        if ok[i] and x1 - x0 >= least:
            out.append((a + t * x0, a + t * x1, z[i:j]))
        i = j
    return out


def measure(net, sh, a, b, low=None):
    """Baies d'un mur : (Wall, baies, sol, haut), ou None s'il est trop petit ou sans texture. low : altitudes cachées tous les 25 cm."""
    L = math.dist(a, b)
    g = ground(a, b)
    lo, hi = float(sh["v"][:, 2].min()), float(sh["v"][:, 2].max())
    g = lo if g is None else g
    if hi - g < 2.4 or L < 1.6:
        return None
    z0 = max(g - 0.5, float(low.min()) - 1.5) if low is not None else g - 0.5
    im, mask = ortho(sh, a, b, z0, hi + 0.2, depth=0.6, upright=0.97)
    if low is not None:  # un voisin accolé cache le bas du mur
        y = hi + 0.2 - (np.arange(mask.shape[0]) + 0.5) / PX
        mask &= y[:, None] > low[np.clip((np.arange(mask.shape[1]) / PX / 0.25).astype(int), 0, len(low) - 1)][None]
    if mask.sum() / PX ** 2 < 3:
        return None
    y = hi + 0.2 - np.nonzero(mask.any(1))[0][0] / PX
    W = Wall(net, im, mask, z0)
    cells = grid(W, g, y)
    if len(cells) == 1 and cells[0][4] < LONE:
        cells = []
    flat = Plain(W, [c[:4] for c in cells], g, y)
    W.seen = visible(W, flat, cells, g, y)
    return W, above(complete(W, cells, g, y, flat), g), g, y


# Teinte de l'enduit d'après celle de la texture : calage robuste sur les 211 murs relevés (Lab, face au soleil, part claire),
# qui défait l'ombre et la dominante. Écart médian sur des maisons jamais vues : 7,5 ; la règle du kit seul : 15,2.
PAINT = np.array([[60.192, 0.473, -1.437, -0.772, -2.919, -0.398], [4.011, -0.064, 1.373, 0.355, 2.142, 0.062], [25.053, -0.274, -0.205, 1.146, 2.555, 0.091]])
SOFT = np.array([0.8, 0.9, 0.9])  # part gardée d'un écart de teinte mesuré sur la texture


class Plaster:
    """Teinte de l'enduit en pleine lumière : la plus claire des teintes répandues entre les baies ; l'ombre portée et les encadrements s'écartent."""

    def __init__(self, W, cells, g, top):
        L = W.lab[..., 0]
        self.flat = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)) / 8
        y = W.z1 - (np.arange(L.shape[0]) + 0.5) / PX
        m = W.mask & ((y < top - 0.3) & (y > g + 1))[:, None] & (self.flat < 2.5)
        near, read = np.zeros_like(m), [c for c in cells if c[5]]
        for more, on in ((2.0, True), (0.35, False)):
            for u, z, w, h, *_ in read if on and len(read) > 2 else cells:  # autour d'une baie cachée, il n'y a pas d'enduit à voir
                e = 1.2 if on else 0.25
                y0, y1, x0, x1 = (int(max(v * PX, 0)) for v in (W.z1 - z - h / 2 - e, W.z1 - z + h / 2 + e, u - w / 2 - more, u + w / 2 + more))
                near[y0:y1, x0:x1] = on
        c = W.lab[m & near] if (m & near).sum() > 200 else W.lab[m]
        self.lab, self.n = None, 0
        if len(c) > 50:
            h = np.convolve(np.histogram(c[:, 0], np.arange(0, 104, 2))[0], [0.25, 0.5, 1, 0.5, 0.25], "same")
            top_ = [i for i in range(1, len(h) - 1) if h[i - 1] <= h[i] >= h[i + 1] and h[i] > 0.4 * h.max()]
            if top_:
                c = c[np.abs(c[:, 0] - 2 * max(top_) - 1) < 7]
                self.lab, self.n = np.median(c, 0), len(c)


def hexa(c):
    v = cv2.cvtColor(np.array([[c]], "f4"), cv2.COLOR_LAB2RGB)[0, 0]
    return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in np.clip(v, 0, 1))


def span(W, g, top):
    """[pied visible, plus bas de l'égout, faîte] du mur : un pignon a les deux derniers différents."""
    col = W.mask.any(0)
    high, low = W.mask.argmax(0)[col], W.mask.shape[0] - W.mask[::-1].argmax(0)[col]
    eave, foot = W.z1 - float(np.percentile(high, 92)) / PX, W.z1 - float(np.percentile(low, 92)) / PX
    return [round(g if foot < g + 0.6 else foot, 2), round(eave, 2), round(top, 2)]


def describe(W, cells, g, top, a, b):
    """Mur à écrire, une fois ses teintes fixées par `tints`. rows : un étage par ligne, [bas, hauteur, axe, largeur, certitude, axe, largeur...]."""
    from krut.roof import SUN

    t = (b - a) / math.dist(a, b)
    P = Plaster(W, cells, g, top)
    out = {"a": [round(float(x), 2) for x in a], "b": [round(float(x), 2) for x in b], "z": span(W, g, top), "certainty": 2}
    read = sum(c[5] for c in cells)
    if P.lab is not None and P.n > 400 and (read > 2 or read and not tiled(P.lab)):  # sans baie lue, rien ne dit que c'est bien ce mur
        sun = max(float(np.dot([t[1], -t[0]], SUN[:2])), 0)
        out["_base"], out["_n"] = PAINT @ np.r_[1, P.lab, sun, max(P.lab[0] - 60, 0)], P.n
        out |= footing(W, cells, g, top, P)
        seen = [c for c in cells if c[5] and c[3] > 0.7]
        rim, leaves = [], []
        for u, z, w, h, s, _ in seen:
            ring = [W.crop(u - w / 2 - 0.16, u - w / 2 - 0.06, z - h / 2, z + h / 2), W.crop(u + w / 2 + 0.06, u + w / 2 + 0.16, z - h / 2, z + h / 2), W.crop(u - w / 2, u + w / 2, z + h / 2 + 0.06, z + h / 2 + 0.16)]
            ring = np.concatenate(ring)
            if len(ring) > 20:
                rim.append(np.median(ring, 0) - P.lab)
        if len(rim) >= 2:
            d = np.median(rim, 0)
            if np.linalg.norm(d * (0.7, 1.3, 1.3)) > 5:
                out["surround"] = d * SOFT
    rows = {}
    for u, z, w, h, s, seen in cells:
        rows.setdefault((round(z - h / 2, 2), round(h, 2)), []).append((round(u, 2), round(w, 2), 3 if seen else 1))
    out["rows"] = [[*k, *(x for c in sorted(v) for x in c)] for k, v in sorted(rows.items())]
    out["certainty"] = 3 if read >= 2 and read >= 0.5 * len(cells) else 2
    return out


def tiled(lab):
    """Teinte de tuile : sur une cour, la texture d'un mur montre souvent le toit du voisin."""
    return lab is not None and lab[1] > 6 and lab[2] > 7


def footing(W, cells, g, top, P):
    """Rez-de-chaussée d'une autre teinte que les étages : {"foot": [haut, écart de teinte]}, ou rien. Plus chaude seulement (grès, brique) : plus sombre et plus bleue, c'est l'ombre."""
    up = [z - h / 2 for _, z, _, h, *_ in cells if z > g + 3]
    if top - g < 6 or not up:
        return {}
    zb = g + min(max(min(up) - g - 0.4, 2.6), 4.2)
    y = W.z1 - (np.arange(W.mask.shape[0]) + 0.5) / PX
    m = W.mask & ((y > g + 0.4) & (y < zb - 0.2))[:, None] & (P.flat < 2.5)
    for u, z, w, h, *_ in cells:
        y0, y1, x0, x1 = (int(max(v * PX, 0)) for v in (W.z1 - z - h / 2 - 0.25, W.z1 - z + h / 2 + 0.25, u - w / 2 - 0.25, u + w / 2 + 0.25))
        m[y0:y1, x0:x1] = False
    if m.sum() < max(1200, 0.3 * W.W * (zb - g) * PX ** 2):
        return {}
    c = W.lab[m]
    d = np.median(c, 0) - P.lab
    if d[1] + d[2] < 6 or np.median(np.abs(c - np.median(c, 0)), 0).max() > 5:
        return {}
    return {"foot": [round(float(zb), 2), d * SOFT]}


def tints(walls):
    """Fixe les teintes : une seule par maison et par côté, moyenne des murs mesurés, pondérée par leur surface visible."""
    n = [np.array([w["b"][1] - w["a"][1], w["a"][0] - w["b"][0]]) for w in walls]
    n = [q / max(np.linalg.norm(q), 1e-9) for q in n]
    seen = [(q, w["_base"], w["_n"]) for q, w in zip(n, walls) if "_base" in w]
    out = []
    for q, w in zip(n, walls):
        side = [(b, k) for p, b, k in seen if p @ q > 0.85] or [(b, k) for _, b, k in seen]
        w = {k: v for k, v in w.items() if k not in ("_base", "_n", "rows")} | {"rows": w["rows"]}
        if side:
            base = np.average([b for b, _ in side], 0, [k for _, k in side])
            w["color"] = hexa(base)
            shade = lambda d: hexa(np.clip(base + d, (15, -30, -30), (95, 40, 50)))
            if "surround" in w:
                w["surround"] = shade(w["surround"])
            if "foot" in w:
                w["foot"] = [w["foot"][0], shade(w["foot"][1])]
        out.append(w)
    return out


def outline(geom, least=1.6):
    """Murs du pourtour et des cours : [(a, b)], vus de l'extérieur, a à gauche."""
    import facades
    from shapely.geometry import Polygon

    out = [x[:2] for x in facades.walls(geom, least)]
    for p in getattr(geom, "geoms", [geom]):
        for ring in p.interiors:
            out += [(b, a) for a, b, _ in facades.walls(Polygon(ring), least)]  # d'une cour, on voit l'envers du trou
    return out


def bare(W, g, top):
    """Vrai mur aveugle : un enduit uni sur presque toute sa surface. Un toit d'ardoise, un arbre ou une cour sombre n'en sont pas."""
    P = Plaster(W, [], g, top)
    if P.lab is None or tiled(P.lab) or P.lab[0] < 38 or P.lab[1] < -4:
        return False
    y = W.z1 - (np.arange(W.mask.shape[0]) + 0.5) / PX
    m, d = W.mask & ((y > g + 0.3) & (y < top - 0.2))[:, None], np.abs(W.lab - P.lab)
    return bool(((d[..., 0] < 9) & (np.hypot(d[..., 1], d[..., 2]) < 5) & (P.flat < 2.5))[m].mean() > 0.65)


def scant(read, hope):
    """Mur presque vide, sans trois baies qui s'alignent : c'est souvent un toit, un arbre ou un échafaudage."""
    near = lambda c, o: c is not o and (abs(c[0] - o[0]) < 0.35 or abs(c[1] - o[1]) < 0.4)
    return not read or hope > 4 and len(read) < hope / 4 and sum(any(near(c, o) for o in read) for c in read) < 3


def survey(net, bid):
    """Murs lisibles d'un bâtiment. Sans baie, un mur est écrit nu : il est aveugle, et le kit n'y percera rien."""
    import shell

    sh, out = shell.load(bid), []
    for a, b, low in (p for x in outline(sh["row"].geometry) for p in free(sh, bid, *x)):
        r = measure(net, sh, a, b, low)
        if r:
            out.append([r, a, b, describe(*r, a, b)])
    best = max((x for x in out if x[3]["certainty"] == 3 and x[0][0].seen > 0.6), key=lambda x: sum(c[5] for c in x[0][1]), default=None)
    hue, kept = Plaster(*best[0]).lab if best else None, []
    for x in out:
        (W, cells, g, top), a, b, _ = x
        c = Plaster(W, cells, g, top).lab
        odd = x is not best and tiled(c) and (hue is None or np.hypot(*(c[1:] - hue[1:])) > 6)
        if odd and sum(q[5] for q in cells) < max(3, W.W / 3):  # le toit d'un voisin, et ses lucarnes
            W.seen, cells = 0.0, []
        read = [c for c in cells if c[5]]
        if W.seen < 0.4:  # mur presque caché : seules comptent les baies franches
            read = [c for c in read if c[4] > 1.5]
            cells = read = read if len(read) > 2 else []
            x[3] = describe(W, cells, g, top, a, b)
        hope = W.W / 2.6 * (top - g) / 3.05  # baies d'un mur ordinaire de cette taille
        if W.seen < 0.6 and len(read) < hope / 2 or scant(read, hope) and not bare(W, g, top):
            continue  # illisible : rien n'est écrit, et le kit y suppose ses fenêtres habituelles
        if odd:  # assez de baies pour garder le mur, pas pour croire sa couleur
            x[3] = {k: v for k, v in x[3].items() if k not in ("_base", "_n", "surround", "foot")}
        kept.append(x[3])
    return tints(kept)


# ---------------------------------------------------------------- apprentissage sur les murs relevés à la main

WINDOW = ("fenetre", "porte_fenetre")
OPEN = (*WINDOW, "porte", "vitrine", "porte_cochere", "garage", "passage")


def truth(least=4, px=PX):
    """Murs relevés, avec leur texture redressée : dict(bid, block, L, g, top, z0, im, mask, boxes=[(genre, u, z, w, h, volets)]) ; z au centre."""
    import shell

    out, T = [], shell.table()
    for f in sorted((ROOT / "data" / "buildings").glob("2B*.json")):
        r = json.loads(f.read_text())
        s = r["states"][-1]
        if s["to"] is not None or r["id"] not in T.index:
            continue
        sh = None
        for x in s.get("facades") or []:
            op = [o for o in x.get("openings") or []]
            a, b = np.array(x["a"][:2], "f8"), np.array(x["b"][:2], "f8")
            L = math.dist(a, b)
            if x["certainty"] < least or len(op) < 3 or L < 3 or x.get("arrondi"):
                continue
            sh = sh or shell.load(r["id"])
            g = ground(a, b)
            g = min(o["z"] for o in op) if g is None else g
            top = max(o["z"] + o["h"] for o in op) + 0.5
            im, mask = ortho(sh, a, b, g - 0.5, top + 1.5, px)
            if mask.mean() > 0.5:
                boxes = [(o["t"], o["u"], o["z"] + o["h"] / 2, o["w"], o["h"], leaves(o)) for o in op]
                out.append(dict(timber=bool(x.get("timber")), bid=r["id"], block=r["block"], key=x.get("key"), a=a, b=b, L=L, g=g, top=top, z0=g - 0.5, im=im, mask=mask, boxes=boxes, color=(x.get("wall") or {}).get("color")))
    return out


def leaves(o):
    """Volets battants ouverts d'une baie relevée, de gauche à droite : (vrai, faux)."""
    v = o.get("shutters") or {}
    if not str(v.get("kind", "")).startswith("battants"):
        return False, False
    a = v.get("angles") or [180 * (v.get("open") or 0)] * 2
    return tuple(x is not None and x > 110 for x in (a[0], a[-1]))


def panels(d, shift=(0, 0)):
    """Volets ouverts du mur : une demi-largeur de baie, de part et d'autre."""
    return np.array([(u + e * 0.77 * w + shift[0], z + shift[1], w / 2, h) for t, u, z, w, h, v in d["boxes"] for e, on in zip((-1, 1), v) if on]).reshape(-1, 4)


def boxes(d, kinds=None, shift=(0, 0)):
    return np.array([(u + shift[0], z + shift[1], w, h) for t, u, z, w, h, _ in d["boxes"] if kinds is None or t in kinds]).reshape(-1, 4)


def patches(d, r, shift=(0, 0), wrong=(), copies=4, blanks=60):
    """Imagettes d'un mur : baies légèrement déplacées, et morceaux qui n'en sont pas ; `wrong` : fausses alertes d'un tour précédent."""
    P, B, A, V = lab(d["im"]), boxes(d, OPEN, shift), boxes(d, None, shift), panels(d, shift)
    z1 = d["z0"] + d["im"].shape[0] / PX
    jig = lambda b: np.r_[b[:2] + r.normal(0, 0.05, 2) * b[2:], b[2:] * np.exp(r.normal(0, 0.06, 2))]
    here = lambda b: 0 < b[0] < d["L"] and d["z0"] < b[1] < z1
    todo = [(jig(b), (1, 0)) for b in B if here(b) and b[2] < 3.2 for _ in range(copies)]
    todo += [(jig(b), (0, 1)) for b in V if here(b) for _ in range(2)]
    todo += [(jig(b), (0, math.nan)) for b in wrong for _ in range(2)]
    for _ in range(blanks * (2 if d["timber"] else 1)):  # pans de bois : bien plus de panneaux vides à voir
        w = math.exp(r.uniform(math.log(0.45), math.log(2.2)))
        c = np.array([r.uniform(0, d["L"]), r.uniform(d["z0"], z1), w, np.clip(w * math.exp(r.uniform(math.log(0.8), math.log(2.8))), 0.7, 2.8)])
        if len(B) and r.random() < 0.5:  # à côté d'une baie : apprend à la centrer
            b = B[r.integers(len(B))]
            c = np.r_[b[:2] + r.normal(0, 0.65, 2) * b[2:], b[2:] * np.exp(r.normal(0, 0.3, 2))]
        if not len(A) or iou(c, A).max() < 0.45:
            todo.append((c, (0, math.nan if len(V) and iou(c, V).max() > 0.2 else 0)))
    out = [cut(P, u, z1 - z, w, h) for (u, z, w, h), _ in todo]
    return [p[:, ::-1] if r.random() < 0.5 else p for p in out], [y for _, y in todo]


def cut(P, u, v, w, h):
    """Imagette N+2 centrée en (u, v), mètres depuis le coin haut gauche, réduite par moyenne comme dans `dense`."""
    x0, y0, x1, y1 = (u - MX * w * (0.5 + 1 / N)) * PX, (v - MY * h * (0.5 + 1 / N)) * PX, (u + MX * w * (0.5 + 1 / N)) * PX, (v + MY * h * (0.5 + 1 / N)) * PX
    k = (N + 2) * 3
    m = cv2.getAffineTransform(np.array([[x0, y0], [x1, y0], [x0, y1]], "f4"), np.array([[0, 0], [k, 0], [0, k]], "f4"))
    return cv2.resize(cv2.warpAffine(P, m, (k, k), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(55, 0, 0)), (N + 2, N + 2), interpolation=cv2.INTER_AREA)


def green(P):
    """Feuillage, d'après la teinte."""
    return (P[..., 1] < -4) & (P[..., 2] > 4)


def strangers(r, skip=(), n=130, each=16):
    """Toits et feuillages de bâtiments quelconques : ce qui cache les murs, et que le réseau ne doit pas prendre pour des baies."""
    import facades
    import shell

    T, out = shell.table(), []
    ids = [b for b in T.index if b not in skip]
    for bid in r.choice(ids, n, replace=False):
        sh = shell.load(bid)
        H, W = sh["tex"].shape[:2]
        for i, f in enumerate(sh["faces"]):
            P = sh["v"][f]
            c = np.cross(P[1] - P[0], P[2] - P[0])
            if np.linalg.norm(c) < 30 or c[2] < 0.35 * np.linalg.norm(c) or r.random() < 0.2:
                continue
            q = np.stack([sh["uv"][i][:, 0] * W, (1 - sh["uv"][i][:, 1]) * H], 1)
            (x0, y0), (x1, y1) = np.maximum(q.min(0), 0).astype(int), q.max(0).astype(int)
            t = lab(sh["tex"][y0:y1, x0:x1]) if min(x1 - x0, y1 - y0) > 40 else None
            for _ in range(min(each, int(np.linalg.norm(c) / 20)) if t is not None else 0):
                p = r.uniform(q.min(0), q.max(0))
                if cv2.pointPolygonTest(q.astype("f4"), (float(p[0]), float(p[1])), True) > 18:
                    out.append(cut(t, (p[0] - x0) / PX, (p[1] - y0) / PX, math.exp(r.uniform(-0.5, 0.8)), math.exp(r.uniform(-0.3, 0.9))))
        for a, b, L in facades.walls(T.loc[bid].geometry, 4.0)[:6]:
            z0, z1 = float(sh["v"][:, 2].min()), float(sh["v"][:, 2].max())
            t = lab(ortho(sh, a, b, z0, z1)[0])
            v = cv2.blur(green(t).astype("f4"), (31, 31))
            y, x = np.nonzero(v > 0.65)
            for k in r.choice(len(y), min(each, len(y) // 400), replace=False) if len(y) else ():
                out.append(cut(t, x[k] / PX, y[k] / PX, math.exp(r.uniform(-0.5, 0.8)), math.exp(r.uniform(-0.3, 0.9))))
    return [p[:, ::-1] if r.random() < 0.5 else p for p in out]


def settle(net, d):
    """Décalage (du, dz) entre le relevé et la texture, dont l'altitude flotte parfois d'un mètre."""
    B = boxes(d, OPEN)
    if len(B) < 3:
        return 0.0, 0.0
    W = Wall(net, d["im"], d["mask"], d["z0"])
    opts = [(du, dz) for dz in np.arange(-1.4, 1.41, 0.1) for du in np.arange(-0.4, 0.41, 0.1)]
    du, dz = np.array(opts).T
    v = -0.25 * (abs(du) + abs(dz))
    for u, z, w, h in B:
        i, j = np.round((z + dz - W.z0) / STEP).astype(int), np.round((u + du) / STEP).astype(int)
        v += clip(W.score(*near_size(w, h))[i.clip(0, W.nz - 1), j.clip(0, W.nu - 1)], -3, 4) / len(B)
    k, o = int(v.argmax()), int(np.argmin([abs(x) + abs(y) for x, y in opts]))
    return opts[k] if v[k] - v[o] > 0.35 and v[k] > -0.8 else (0.0, 0.0)


def train(D, fold, rounds=2, hidden=32, log=print, other=None):
    """Un réseau par pli : chacun ignore les bâtiments du sien, ce qui rend la mesure honnête. fold : numéro de pli par mur."""
    r, k = np.random.default_rng(0), int(max(fold)) + 1
    shift, wrong, nets = [(0.0, 0.0)] * len(D), [()] * len(D), []
    other = features(np.stack(strangers(r, {d["bid"] for d in D}))) if other is None else other
    log(f"{len(D)} murs relevés, {len(other)} morceaux de toits et d'arbres")
    for tour in range(rounds):
        X, Y, G = [], [], []
        for i, d in enumerate(D):
            p, y = patches(d, r, shift[i], wrong[i])
            X.append(features(np.stack(p)))
            Y += y
            G += [fold[i]] * len(y)
        X, Y, G = np.concatenate([*X, other]), np.r_[Y, np.zeros((len(other), 2))].astype("f4"), np.r_[G, np.arange(len(other)) % k]
        out = np.zeros((len(Y), 2))
        for f in range(k):
            m = G != f if k > 1 else G == f
            net = Net.new(hidden, f).fit(X[m], Y[m], 10)
            m &= ~((net(X) < -1.5) & (Y > 0)).any(1)  # baie cachée par un arbre ou un toit : rien à y apprendre
            net = Net.new(hidden, f + 50).fit(X[m], Y[m], 24)
            nets = nets[:f] + [net] + nets[f + 1:]
            out[G == f] = net(X[G == f])
        log(f"tour {tour} : {len(Y)} imagettes, précision moyenne {rank(out[:, 0], Y[:, 0]):.3f} pour les baies, {rank(out[:, 1], Y[:, 1]):.3f} pour les volets")
        if tour < rounds - 1:
            for i, d in enumerate(D):
                net = nets[fold[i]]
                shift[i] = settle(net, d)
                K, B = Wall(net, d["im"], d["mask"], d["z0"]).peaks(0.3, sparse=True), boxes(d, None, shift[i])
                A = boxes(d, OPEN, shift[i])  # une alerte très franche, ou hors des étages relevés, peut être une vraie baie que la fiche ne décrit pas
                K = K[(K[:, 0] < 3.5) & (K[:, 2] < (A[:, 1] + A[:, 3] / 2).max() + 0.3) & (K[:, 2] > (A[:, 1] - A[:, 3] / 2).min() - 0.3)] if len(A) else K[:0]
                wrong[i] = [x[1:] for x in K if not len(B) or iou(x[1:], B).max() < 0.2][:15]
            log(f"  {sum(s != (0.0, 0.0) for s in shift)} murs recalés, {sum(map(len, wrong))} fausses alertes reprises")
    return nets, shift


def rank(s, y):
    """Précision moyenne d'un classement."""
    s, y = s[np.isfinite(y)], y[np.isfinite(y)]
    o = np.argsort(-s)
    pr, rc = np.cumsum(y[o]) / np.arange(1, len(o) + 1), np.cumsum(y[o]) / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, rc]) * pr))


def folds(D, k=5, seed=0):
    ids = sorted({d["bid"] for d in D})
    np.random.default_rng(seed).shuffle(ids)
    n = {b: i % k for i, b in enumerate(ids)}
    return [n[d["bid"]] for d in D]


# ---------------------------------------------------------------- commandes

MODEL = OUT / "modele.npz"


def save(net):
    """Réseau en demi-précision : quelques dizaines de kilo-octets, sans aucune image."""
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(MODEL, **{f"p{i}": p.astype("f2") for i, p in enumerate(net.p)})


def load():
    d = np.load(MODEL)
    return Net([d[f"p{i}"] for i in range(4)])


def tidy(w):
    """Retire les baies centrées hors du mur et remonte au sol les appuis descendus de quelques centimètres."""
    L, g, new = math.dist(w["a"], w["b"]), ground(np.array(w["a"]), np.array(w["b"])), []
    for z, h, *r in w["rows"]:
        r = [x for k in range(0, len(r), 3) if 0 <= r[k] <= L for x in r[k : k + 3]]
        if g is not None and z < g - 0.02:
            z, h = round(g, 2), round(h - g + z, 2)
        if r and h > 0.4:
            new.append([z, h, *r])
    return {**w, "rows": new}


def dump(block, W, log=print):
    """data/auto/<îlot>.json : un mur par ligne."""
    OUT.mkdir(exist_ok=True)
    W = {b: [tidy(w) for w in q] for b, q in W.items()}
    W, f = {b: w for b, w in W.items() if w}, OUT / f"{block}.json"
    head = json.dumps({"block": block, "source": "maquette-2022"})[1:-1]
    f.write_text("{" + head + ', "walls": {\n' + ",\n".join(f'"{b}": [\n ' + ",\n ".join(json.dumps(w, separators=(",", ":")) for w in q) + "]" for b, q in W.items()) + "\n}}\n")
    n = [q[k] for w in W.values() for x in w for q in x["rows"] for k in range(4, len(q), 3)]
    log(f"{block} : {len(W)} bâtiments, {sum(map(len, W.values()))} murs, {len(n)} baies dont {n.count(3)} lues, {f.stat().st_size / 1024:.0f} Ko")


# ---------------------------------------------------------------- hauteurs vérifiées au laser

SHIFTS = np.arange(-1.6, 1.601, 0.04)


def plane(h, z, g, top, reach=1.7):
    """Vrai plan du mur d'après les points laser : (écart au plan de la maquette, netteté), ou None. h : distance devant ce plan."""
    m = (np.abs(h) < reach) & (z > g + 2.5) & (z < top - 0.4)
    if m.sum() < 60:
        return None
    c, e = np.histogram(h[m], np.arange(-reach, reach + 0.01, 0.05))
    k = int(np.convolve(c, [1, 1, 1], "same").argmax())
    near = np.abs(h[m] - (e[k] + e[k + 1]) / 2) < 0.12
    return float(np.median(h[m][near])), float(near.mean())


def sills(u, z, cells):
    """Décalage vertical qui pose les bas des baies lues sur les rangs de points en creux, là où le laser touche l'appui :
    (décalage, score, meilleur score ailleurs, nombre de baies touchées). cells : [(u, bas, largeur)]"""
    S, n = np.zeros(len(SHIFTS)), 0
    for x, low, w in cells:
        v = np.sort(z[np.abs(u - x) < w / 2 + 0.05] - low)
        if len(v) < 4:
            continue
        n += 1
        count = lambda lo, hi: np.searchsorted(v, SHIFTS + hi) - np.searchsorted(v, SHIFTS + lo)
        S += np.minimum(count(-0.06, 0.14), 14) - np.minimum(count(-0.55, -0.10) * 0.2 / 0.45, 14)
    S /= max(n, 1)
    i = int(S.argmax())
    return float(SHIFTS[i]), float(S[i]), float(S[np.abs(SHIFTS - SHIFTS[i]) > 0.3].max()), n


def lift(P, a, b, z, cells):
    """Décalage à ajouter aux hauteurs lues sur la texture, et s'il est vérifié ; (0, False) s'il n'est pas net. P : points laser (x, y, z).

    La photo oblique est plaquée sur le mur de la maquette : si le vrai mur avance d'un mètre, ses fenêtres y tombent un mètre trop bas.
    Vérifié : les appuis concordent avec l'avancée du mur, ou sont très marqués. À défaut d'appuis lisibles, une forte avancée compte seule."""
    L = math.dist(a, b)
    t = (b - a) / L
    lo, hi = np.minimum(a, b) - 2, np.maximum(a, b) + 2
    q = P[(P[:, :2] > lo).all(1) & (P[:, :2] < hi).all(1)]
    u, h, y = (q[:, :2] - a) @ t, (q[:, :2] - a) @ [t[1], -t[0]], q[:, 2]
    m = (u > 0.2) & (u < L - 0.2) & (y > z[0]) & (y < z[2] + 1)
    u, h, y = u[m], h[m], y[m]
    p = plane(h, y, z[0], max(z[1], z[0] + 3.5))
    if p is None:
        return 0.0, False
    m = (h < p[0] - 0.05) & (h > p[0] - 0.5)
    dz, s, other, n = sills(u[m], y[m], cells)
    if n > 1 and s > 2 and other < 0.5 * s and abs(dz - p[0]) < 0.45 or n > 3 and s > 5 and other < 0.3 * s:
        return dz, True
    return (p[0], False) if abs(p[0]) > 0.6 and p[1] > 0.42 else (0.0, False)


def fits(rows, z, g, move):
    """Un décalage n'est pas crédible s'il pousse une fenêtre dans le toit ou une porte sous le trottoir."""
    low, high = min(r[0] for r in rows), max(r[0] + r[1] for r in rows)
    top = z[1] if z[2] - z[1] < 1.5 else z[2]
    return not (move > 0 and high + move > max(top, high) + 0.05 or move < 0 and g is not None and low + move < min(g, low) - 0.25)


def laser(block, log=print):
    """Recale les hauteurs de data/auto/<îlot>.json. Un mur dont le décalage n'est pas net garde sa texture, et ses baies lues passent à 2."""
    from lidar import read_window

    f = OUT / f"{block}.json"
    d = json.loads(f.read_text())
    ends = np.array([p for w in d["walls"].values() for x in w for p in (x["a"], x["b"])]).reshape(-1, 2)
    if not len(ends):
        return
    q = read_window(*(ends.min(0) - 3), *(ends.max(0) + 3))
    keep = ~np.isin(q["cls"], (3, 4, 5, 7))  # ni la végétation ni le bruit
    P = np.stack([q["x"], q["y"], q["z"]], 1)[keep].astype("f4")
    n = [0, 0, 0]
    for walls in d["walls"].values():
        for w in walls:
            old, a, b = w.pop("dz", 0), np.array(w["a"]), np.array(w["b"])  # repart toujours de la texture
            rows = [[r[0] - old, r[1], *r[2:]] for r in w["rows"]]
            cells = [(r[k], r[0], r[k + 1]) for r in rows for k in range(2, len(r), 3) if r[k + 2] > 1]
            if not cells:
                continue
            move, sure = lift(P, a, b, w["z"], cells)
            g, new = ground(a, b), []
            if not fits(rows, w["z"], g, move):
                move, sure = 0.0, False
            sure = 3 if sure else 2
            for r in rows:
                c = [(r[k], r[0] + move + r[1] / 2, r[k + 1], r[1], 0, r[k + 2] > 1) for k in range(2, len(r), 3)]
                c = above(c, g) if g is not None else c
                if c:
                    new.append([round(c[0][1] - c[0][3] / 2, 2), round(c[0][3], 2), *(x for o in c for x in (o[0], o[2], sure if o[5] else 1))])
            w["rows"], c = new, [x for r in new for x in r[4::3]]
            w["certainty"] = sure if len(c) - c.count(1) >= max(2, 0.5 * len(c)) else 2
            if "foot" in w:
                w["foot"][0] = round(w["foot"][0] - old + move, 2)
            if move:
                w["dz"] = round(move, 2)
            n[0] += 1
            n[1] += sure == 3
            n[2] += abs(move) > 0.25
    dump(block, d["walls"], lambda _: None)
    log(f"{block} : {n[0]} murs à baies, {n[1]} vérifiés au laser, dont {n[2]} déplacés de plus de 25 cm")


def main():
    what, *rest = sys.argv[1:] or ["aide"]
    if what == "apprendre":
        D = truth()
        F = folds(D)
        seen = [d for d, f in zip(D, F) if f]  # un cinquième des maisons reste témoin : la mesure annoncée vaut pour ce réseau-ci
        save(train(seen, [0] * len(seen))[0][0])
    elif what == "lire":
        net = load()
        import shell

        T = shell.table()
        for block in rest:
            dump(block, {b: survey(net, b) for b in T[T.block == block].index})
            laser(block)
    elif what == "recaler":
        for block in rest:
            laser(block)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
