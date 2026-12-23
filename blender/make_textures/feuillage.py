"""Atlas de feuillage : quatre rameaux composés de vraies feuilles scannées (ambientCG, CC0).

Dalle de 1,6 m, quatre cases de 0,8 m (u vers la droite, v vers le haut) :

    v 1 +-----------+-----------+
        | marronnier|   saule   |     tilleul, platane, marronnier : le rameau part du bas, au milieu
      ½ +-----------+-----------+     saule : le rameau pend du haut, au milieu
        |  tilleul  |  platane  |
    v 0 +-----------+-----------+
        u 0         ½           1
"""
from __future__ import annotations

import cv2
import numpy as np

from .outils import blur, hexlin, noise, srgb
from .scans import acg

SIZE, CASES = 1.6, {"tilleul": (0, 0), "platane": (1, 0), "marronnier": (0, 1), "saule": (1, 1)}
_CACHE = {}


def feuilles(i, rot=0, garder=None, res="2K"):
    """Découpe un scan en feuilles pointe en haut, pétiole en bas. -> [(albédo, normale, alpha, ancrage)]"""
    key = (i, rot)
    if key not in _CACHE:
        s = acg(i, res)
        A, N, a = s["A"], s["N"], s["alpha"]
        for _ in range(rot):
            A, a = np.rot90(A).copy(), np.rot90(a).copy()
            N = np.rot90(N).copy()
            N[..., 0], N[..., 1] = -N[..., 1].copy(), N[..., 0].copy()
        k, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype("u1"))
        out = []
        for c in range(1, k):
            x, y, w, h, area = st[c]
            if area < 4000:
                continue
            p = 6
            sl = (slice(max(y - p, 0), y + h + p), slice(max(x - p, 0), x + w + p))
            m = cv2.dilate((lab[sl] == c).astype("u1"), np.ones((5, 5))) * a[sl]
            col = A[sl].copy()
            col[m < 0.6] = np.median(col[m > 0.9], 0)  # pas de liseré du fond
            ys, xs = np.nonzero(m > 0.5)
            b = ys > ys.max() - 6
            out.append((col, N[sl], m.astype("f4"), (float(xs[b].mean()), float(ys[b].mean())), float(h)))
        _CACHE[key] = sorted(out, key=lambda t: -t[4])
    L = _CACHE[key]
    return L if garder is None else [L[g] for g in garder if g < len(L)]


class Case:
    """Toile d'une case : couches empilées du fond vers l'avant."""

    def __init__(self, n):
        self.n = n
        self.A, self.N = np.zeros((n, n, 3), "f4"), np.zeros((n, n, 3), "f4")
        self.N[..., 2] = 1
        self.a, self.sh = np.zeros((n, n), "f4"), np.ones((n, n), "f4")

    def feuille(self, f, x, y, ang, L, lum=1.0, tilt=(0.0, 0.0), squash=1.0, col=None):
        """Pose une feuille, pétiole en (x, y) case 0..1 v vers le haut, pointe vers ang (radians, 0 = haut)."""
        A, N, m, (ax, ay), h = f
        k = L * self.n / h
        ca, sa = np.cos(ang), np.sin(ang)
        X, Y = x * self.n, (1 - y) * self.n
        M = np.array([[k * squash * ca, -k * sa, 0], [k * squash * sa, k * ca, 0]], "f8")
        M[:, 2] = np.array([X, Y]) - M[:, :2] @ [ax, ay]
        c = np.array([[0, 0], [A.shape[1], 0], [0, A.shape[0]], [A.shape[1], A.shape[0]]]) @ M[:, :2].T + M[:, 2]
        x0, y0 = np.maximum(np.floor(c.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 1, self.n)
        if x1 <= x0 or y1 <= y0:
            return
        M[:, 2] -= [x0, y0]
        w = lambda q, b=0: cv2.warpAffine(q, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=b)
        pre = max(1.0, 0.5 / k)
        g = (lambda q: cv2.GaussianBlur(q, (0, 0), pre * 0.55)) if k < 0.8 else (lambda q: q)
        al, col_, nn = w(g(m)), w(g(A), (0, 0, 0)), w(g(N), (0, 0, 1))
        wt = np.maximum(w(np.ones_like(m)), 1e-3)[..., None]
        col_ = col_ / wt
        sl = (slice(y0, y1), slice(x0, x1))
        # Ombre portée sur les feuilles du dessous.
        s = cv2.GaussianBlur(al, (0, 0), self.n * 0.010)
        self.sh[sl] *= 1 - 0.42 * s * (1 - al * 0.0)
        nx, ny = nn[..., 0] * ca + nn[..., 1] * sa, -nn[..., 0] * sa + nn[..., 1] * ca
        nr = np.stack([nx + tilt[0], ny + tilt[1], np.maximum(nn[..., 2], 0.2)], -1)
        nr /= np.linalg.norm(nr, axis=-1, keepdims=True)
        t = al[..., None]
        c3 = col_ * lum if col is None else col_ * lum * np.asarray(col, "f4")
        self.A[sl] = self.A[sl] * (1 - t) + c3 * t
        self.N[sl] = self.N[sl] * (1 - t) + nr * t
        self.sh[sl] = self.sh[sl] * (1 - al) + al
        self.a[sl] = np.maximum(self.a[sl], al)

    def rameau(self, pts, w0, w1, col="#5a4a38"):
        """Bois du rameau : ligne brisée, épaisseur de w0 à w1 (fraction de case)."""
        P = np.array([(x * self.n, (1 - y) * self.n) for x, y in pts])
        m = np.zeros((self.n, self.n), "f4")
        for i in range(len(P) - 1):
            w = (w0 + (w1 - w0) * i / max(len(P) - 2, 1)) * self.n
            cv2.line(m, tuple(int(v * 16) for v in P[i]), tuple(int(v * 16) for v in P[i + 1]), 1.0, max(1, int(round(w))), cv2.LINE_AA, 4)
        t = m[..., None]
        self.A = self.A * (1 - t) + hexlin(col) * t
        self.N = self.N * (1 - t) + np.array([0, 0, 1], "f4") * t
        self.sh = self.sh * (1 - m) + m
        self.a = np.maximum(self.a, m)


def _courbe(p, ang, L, k, rng, bend=0.10, droop=0.0):
    pts, a = [p], ang
    for _ in range(k):
        a += rng.normal(0, bend) + droop
        x, y = pts[-1]
        pts.append((x + np.sin(a) * L / k, y + np.cos(a) * L / k))
    return pts


def _branche(case, rng, F, nb, taille, angles, etage, lum, col, sq=(0.75, 1.0), marge=0.035):
    """Rameau feuillu : tige centrale, rameaux latéraux, feuilles alternes du bord vers l'avant."""
    tiges = [_courbe((0.5, 0.0), 0.0, 0.62, 10, rng, 0.07)]
    for i, a in enumerate(angles):
        base = tiges[0][min(1 + int(i * 8 / len(angles)), 9)]
        tiges.append(_courbe(base, a, rng.uniform(0.26, 0.40), 7, rng, 0.10))
    for k, t in enumerate(tiges):
        case.rameau(t, 0.011 if k == 0 else 0.007, 0.004)
    pose = []
    for k, t in enumerate(tiges):
        m = max(3, int(nb * (0.30 if k == 0 else 0.70 / len(angles))))
        for q in range(m):
            s = (0.25 if k == 0 else 0.1) + (0.75 if k == 0 else 0.9) * (q + 0.5) / m
            i = min(int(s * (len(t) - 1)), len(t) - 2)
            x, y = np.array(t[i]) + (np.array(t[i + 1]) - t[i]) * (s * (len(t) - 1) - i)
            d = np.arctan2(t[i + 1][0] - t[i][0], t[i + 1][1] - t[i][1])
            side = 1 if q % 2 else -1
            pose.append((x, y, d + side * rng.uniform(0.35, 1.25) * (1 - 0.6 * (s > 0.93)), rng.uniform(*taille) * (1 - 0.18 * s)))
    rng.shuffle(pose)
    for z, (x, y, a, L) in enumerate(pose):
        f = F[rng.integers(len(F))]
        xt, yt = x + np.sin(a) * L, y + np.cos(a) * L
        if not (marge < xt < 1 - marge and marge < yt < 1 - marge):
            L *= 0.6
            xt, yt = x + np.sin(a) * L, y + np.cos(a) * L
            if not (marge < xt < 1 - marge and marge < yt < 1 - marge):
                continue
        prof = z / len(pose)
        case.feuille(f, x, y, a, L, lum * (0.72 + 0.38 * prof) * rng.uniform(0.88, 1.12), (rng.normal(0, 0.28), rng.normal(0.08, 0.24)),
                     rng.uniform(*sq), np.asarray(col) * np.array([1 + rng.normal(0, 0.07), 1, 1 + rng.normal(0, 0.06)]))


def tilleul(case, rng):
    F = [_norm(f, "#6d8a45") for f in feuilles("LeafSet023", rot=1)]
    _branche(case, rng, F, 104, (0.155, 0.21), (-1.0, 0.95, -0.75, 0.8, -0.5, 0.45), 1, 1.0, (1, 1, 1))


def platane(case, rng):
    F = [_norm(f, "#75904a") for f in feuilles("LeafSet010")]
    _branche(case, rng, F, 56, (0.24, 0.33), (-1.05, 1.0, -0.7, 0.7), 1, 1.0, (1, 1, 1), marge=0.03)


def marronnier(case, rng):
    """Feuille composée : sept folioles en éventail, les plus grandes au milieu."""
    F = [_norm(f, "#5a7a3a") for f in feuilles("LeafSet014")]
    tige = _courbe((0.5, 0.0), 0.0, 0.46, 8, rng, 0.05)
    case.rameau(tige, 0.014, 0.009)
    pal = []
    for i, a, L in ((2, -1.55, 0.27), (2, 1.5, 0.28), (3, -1.15, 0.34), (3, 1.2, 0.33), (5, -1.0, 0.36), (5, 1.05, 0.36), (6, -0.62, 0.36),
                    (6, 0.66, 0.35), (8, -0.25, 0.30), (8, 0.35, 0.27), (4, -0.9, 0.17), (4, 0.95, 0.18), (2, 0.75, 0.13), (7, 0.1, 0.12), (5, -0.35, 0.10)):
        pal.append((tige[i], a + rng.normal(0, 0.08), L * rng.uniform(0.9, 1.08)))
    for z, (b, a, L) in enumerate(pal):
        P = _courbe(b, a, L, 5, rng, 0.05, droop=0.03 * np.sign(a))
        case.rameau(P, 0.005, 0.004, "#7d8a4a")
        cx, cy = P[-1]
        lum, t = (0.72 + 0.4 * z / len(pal)) * rng.uniform(0.92, 1.08), (rng.normal(0, 0.2), rng.normal(0.05, 0.2))
        for j in (0, 6, 1, 5, 2, 4, 3):
            r = (0.52, 0.74, 0.93, 1.0, 0.93, 0.74, 0.52)[j] * 0.235
            ang = a + (j - 3) * 0.60 + rng.normal(0, 0.05)
            for _ in range(4):
                xt, yt = cx + np.sin(ang) * r, cy + np.cos(ang) * r
                if 0.025 < xt < 0.975 and 0.025 < yt < 0.975:
                    break
                r *= 0.82
            case.feuille(F[rng.integers(len(F))], cx, cy, ang, r, lum * rng.uniform(0.92, 1.08), (t[0] + rng.normal(0, 0.1), t[1] + rng.normal(0, 0.1)), rng.uniform(0.62, 0.78))


def saule(case, rng):
    F = [_norm(f, "#7f9550") for f in feuilles("LeafSet013")[1:5]]
    brins = [_courbe((0.5 + dx * 0.20, 0.995), np.pi - dx * 0.75, rng.uniform(0.80, 0.97), 14, rng, 0.05, droop=dx * 0.07) for dx in rng.permutation(np.linspace(-1, 1, 13))]
    pose = []
    for t in brins:
        case.rameau(t, 0.006, 0.0025, "#8a7f4a")
        for q in range(26):
            s = (q + 0.5) / 26
            i = min(int(s * (len(t) - 1)), len(t) - 2)
            x, y = np.array(t[i]) + (np.array(t[i + 1]) - t[i]) * (s * (len(t) - 1) - i)
            d = np.arctan2(t[i + 1][0] - t[i][0], t[i + 1][1] - t[i][1])
            pose.append((x, y, d + (1 if q % 2 else -1) * rng.uniform(0.2, 0.75), rng.uniform(0.11, 0.165) * (1 - 0.3 * s)))
    rng.shuffle(pose)
    for z, (x, y, a, L) in enumerate(pose):
        xt, yt = x + np.sin(a) * L, y + np.cos(a) * L
        if 0.02 < xt < 0.98 and 0.015 < yt < 0.985:
            case.feuille(F[rng.integers(len(F))], x, y, a, L, (0.74 + 0.4 * z / len(pose)) * rng.uniform(0.85, 1.15), (rng.normal(0, 0.25), rng.normal(0, 0.25)), rng.uniform(0.75, 1.1))


def _norm(f, teinte):
    """Ramène une feuille scannée à la couleur moyenne de l'espèce en gardant nervures et taches."""
    A, N, m, anc, h = f
    mo = A[m > 0.9].mean(0)
    l = A @ np.array([0.2126, 0.7152, 0.0722], "f4")
    lm = l[m > 0.9].mean()
    rel = 0.5 * A / mo + 0.5 * (l / lm)[..., None]
    return np.clip(rel, 0.25, 2.2).astype("f4") * hexlin(teinte), N, m, anc, h


def feuillage(px=1024, ss=2, seed=191):
    n = px * ss // 2
    out = {k: np.zeros((2 * n, 2 * n) + ((3,) if k in "AN" else ()), "f4") for k in ("A", "N", "O", "alpha")}
    for i, (nom, (cx, cy)) in enumerate(CASES.items()):
        c = Case(n)
        globals()[nom](c, np.random.default_rng(seed + i))
        sl = (slice((1 - cy) * n, (2 - cy) * n), slice(cx * n, (cx + 1) * n))
        g = 1 + 0.03 * noise(n, 4, 60, seed + 20 + i, 0.8)
        out["A"][sl], out["N"][sl], out["O"][sl], out["alpha"][sl] = c.A * (0.55 + 0.45 * c.sh)[..., None] * g[..., None], c.N, 0.35 + 0.65 * c.sh, c.a
    # Réduction pondérée par l'alpha, puis couleur prolongée sous le vide pour éviter les liserés.
    a = out["alpha"]
    d = lambda q: q.reshape(px, ss, px, ss, *q.shape[2:]).mean((1, 3))
    al = d(a)
    w = np.maximum(al, 1e-4)
    m = {k: d(out[k] * (a[..., None] if out[k].ndim == 3 else a)) / (w[..., None] if out[k].ndim == 3 else w) for k in ("A", "N", "O")}
    for k, v0 in (("A", None), ("N", (0, 0, 1)), ("O", 1.0)):
        v, wt = m[k], (al > 0.05).astype("f4")
        fill = v * (wt[..., None] if v.ndim == 3 else wt)
        acc, ww = fill.copy(), wt.copy()
        for s in (2, 5, 12, 30, 80):
            b, bw = blur(fill, s), blur(wt, s)
            hole = (ww < 0.5) & (bw > 1e-3)
            acc[hole] = (b / np.maximum(bw, 1e-3)[..., None] if v.ndim == 3 else b / np.maximum(bw, 1e-3))[hole]
            ww[hole] = 1
        m[k] = acc
    m["N"] /= np.maximum(np.linalg.norm(m["N"], axis=-1, keepdims=True), 1e-4)
    one = np.ones((px, px), "f4")
    return SIZE, dict(A=m["A"].astype("f4"), N=m["N"].astype("f4"), O=m["O"].astype("f4"), R=one * 0.62, M=one * 0, H=one * 0, alpha=al.astype("f4"))
