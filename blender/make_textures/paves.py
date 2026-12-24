"""Pavés : de vraies pierres découpées dans plusieurs scans, reposées une à une sur un appareillage calculé.

Un scan répété se reconnaît tout de suite. Ici chaque image contient plus d'un millier de pierres, toutes placées
différemment, avec leurs arêtes et leur usure photographiées, et des joints de terre, de sable et de mousse.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .outils import add_slopes, blur, mix, noise, normal, occlusion, smooth
from .scans import acg, ph, resize, tile

# scan : part de la surface prise par les joints, en centièmes
SOURCES = {"cobblestone_floor_05": 34, "cobblestone_05": 38, "cobblestone_01": 26, "cobblestone_floor_07": 26, "cobblestone_floor_08": 40, "cobblestone_floor_04": 40, "mossy_cobblestone": 40}


def recolte(ids=None, marge=10):
    """Pierres entières d'un scan : [dict(A, N, H, R, D), ...]. D : distance au bord en pixels, positive dedans.

    L'éclat moyen de chaque pierre est ramené à 1 : la couleur se choisit ensuite, le grain et l'usure restent."""
    out, vus = [], []
    for i in ids or SOURCES:
        s = resize(ph(i), 2048)
        k = 200
        s = {q: np.pad(v, ((k, k), (k, k)) + ((0, 0),) * (v.ndim - 2), mode="wrap") for q, v in s.items()}
        h = blur(s["H"], 3) - blur(s["H"], 70)
        m = h > np.percentile(h, SOURCES[i])
        m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=7))
        lab, n = ndimage.label(m)
        disque = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
        for l, box in enumerate(ndimage.find_objects(lab), 1):
            y, x = box
            hh, w = y.stop - y.start, x.stop - x.start
            if not (k <= y.start < k + 2048 and k <= x.start < k + 2048 and 90 < hh < 420 and 90 < w < 460):
                continue
            q = lab[box] == l
            c, _ = cv2.findContours(q.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(c, key=cv2.contourArea)
            plein = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
            if plein < 0.92 or cv2.contourArea(c) / (hh * w) < 0.78:
                continue
            y, x = slice(y.start - marge, y.stop + marge), slice(x.start - marge, x.stop + marge)
            # Un coin plus bas que le reste manque au masque : on le referme.
            q = cv2.morphologyEx(np.pad(lab[y, x] == l, 40).astype("u1"), cv2.MORPH_CLOSE, disque)[40:-40, 40:-40] > 0
            d = ndimage.distance_transform_edt(q) - ndimage.distance_transform_edt(~q)
            e = {c: s[c][y, x].copy() for c in "ANHR"}
            f = d > 14
            e["A"] = e["A"] / np.maximum(e["A"][f].mean(0), 1e-3)
            e["N"][..., :2] -= e["N"][f][:, :2].mean(0)  # posée d'aplomb
            e["R"] = e["R"] - e["R"][f].mean()
            # Écartées : les pierres à trou ou à tache, qu'on reconnaîtrait à chaque reprise, et les doubles que contiennent les scans.
            f = d > 22 * min(hh, w) / 230
            n = cv2.GaussianBlur(e["N"][..., :2], (0, 0), 3)
            g = e["A"].mean(-1, keepdims=True)
            e["A"] = g + 0.35 * (e["A"] - g)  # la couleur vient de la palette, pas de la rouille d'un scan
            v = cv2.resize(g[..., 0], (24, 24), interpolation=cv2.INTER_AREA)[4:20, 4:20]
            v = ((v - v.mean()) / max(v.std(), 1e-4)).ravel()
            t = cv2.GaussianBlur(e["A"].mean(-1), (0, 0), 0.025 * w)[f]
            if (np.quantile(np.hypot(n[..., 0], n[..., 1])[f], 0.985) > 0.30 or t.std() > 0.13 or t.min() < 0.62 or t.max() > 1.55 or any(v @ o > 0.86 * len(v) for o in vus)):
                continue
            vus.append(v)
            out.append(dict(e, D=d.astype("f4"), src=i, w=w, h=hh))
    return out


def _oriente(e, tw, th, rng, angle):
    """La pierre mise à la taille voulue, retournée au hasard : autant de pierres nouvelles, aucune déformée de plus d'un cinquième.

    angle : de 0, coins usés du scan, à 1, coins francs."""
    A, N, R, D = e["A"], e["N"].copy(), e["R"], e["D"]
    if (e["w"] > e["h"]) != (tw > th) and max(e["w"] / e["h"], e["h"] / e["w"]) > 1.15:
        A, N, R, D = (np.rot90(q).copy() for q in (A, N, R, D))
        N[..., 0], N[..., 1] = -N[..., 1].copy(), N[..., 0].copy()
    if rng.random() < 0.5:
        A, N, R, D = (q[:, ::-1].copy() for q in (A, N, R, D))
        N[..., 0] *= -1
    if rng.random() < 0.5:
        A, N, R, D = (q[::-1].copy() for q in (A, N, R, D))
        N[..., 1] *= -1
    h, w = D.shape
    fx, fy = tw / (w - 20), th / (h - 20)  # 20 : la marge de découpe
    a = np.radians(rng.normal(0, 1.6))
    W, H = int(w * fx) + 8, int(h * fy) + 8
    # Réduction d'abord, sans crénelage ; puis la rotation, de quelques degrés au plus.
    small = lambda q: cv2.resize(q, (max(int(round(w * fx)), 4), max(int(round(h * fy)), 4)), interpolation=cv2.INTER_AREA if fx < 1 else cv2.INTER_CUBIC)
    A, N, R, D = small(A), small(N), small(R), small(D) * min(fx, fy)
    # Place de chaque pixel dans la pierre, de -1 à 1, après rotation ; coins déplacés de quelques centièmes.
    y, x = np.mgrid[0:H, 0:W].astype("f4")
    x, y = x - (W - 1) / 2, y - (H - 1) / 2
    x, y = (np.cos(a) * x - np.sin(a) * y) / (tw / 2), (np.sin(a) * x + np.cos(a) * y) / (th / 2)
    q = rng.normal(0, 0.030, 4)
    x, y = x * (1 + q[0] * y) + q[1] * y, y * (1 + q[2] * x) + q[3] * x * 0.5
    # Coin arrondi étiré vers le coin du rectangle : application du disque sur le carré, dosée.
    cx, cy = np.clip(x, -1.1, 1.1), np.clip(y, -1.1, 1.1)
    x, y = x * (1 - angle + angle * np.sqrt(1 - cy * cy / 2)), y * (1 - angle + angle * np.sqrt(1 - cx * cx / 2))
    x, y = (x * tw / 2 + (A.shape[1] - 1) / 2).astype("f4"), (y * th / 2 + (A.shape[0] - 1) / 2).astype("f4")
    warp = lambda q, b: cv2.remap(q, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE if b is None else cv2.BORDER_CONSTANT, borderValue=b or 0)
    return warp(A, None), warp(N, None), warp(R, None), warp(D, -60)


def pose(px, rangs, pierres, palette, joint, francs, seed):
    """Pose les pierres en rangs.

    palette : [(part, couleur linéaire), ...]. joint : largeur moyenne en part du rang. francs : part des pierres à coins francs.
    -> A, N, R, D (distance au bord en pixels), Z (hauteur propre de chaque pierre, en mètres)."""
    rng = np.random.default_rng(seed)
    cv = px / rangs
    A, N = np.zeros((px, px, 3), "f4"), np.zeros((px, px, 3), "f4")
    N[..., 2] = 1
    R, Z = np.zeros((px, px), "f4"), np.zeros((px, px), "f4")
    D = np.full((px, px), -60, "f4")
    asp = np.array([e["w"] / e["h"] for e in pierres])
    part, coul = np.array([p for p, _ in palette], "f8"), np.array([c for _, c in palette], "f4")
    recent = []
    for r in range(rangs):
        n = int(round(px / (cv * 0.98)))
        w = np.clip(rng.lognormal(0, 0.19, n), 0.74, 1.65)
        w *= px / w.sum()
        u = np.r_[0, np.cumsum(w)[:-1]] + rng.uniform(0, cv)
        ph1, ph2 = rng.uniform(0, 6.28, 2)
        for x0, l in zip(u, w):
            g = joint * cv * np.clip(rng.normal(1, 0.22, 2), 0.45, 1.6)
            tw, th = max(l - g[0], 0.35 * cv), cv - g[1]
            a = tw / th
            # Parmi les plus proches de forme, une pierre qu'on ne vient pas de poser à côté.
            c = np.argsort(np.minimum(np.abs(np.log(asp / a)), np.abs(np.log(asp * a)) + 0.02))[:26]
            c = [k for k in c if k not in recent[-18:]] or list(c)
            k = c[rng.integers(len(c))]
            recent.append(k)
            a_, n_, r_, d_ = _oriente(pierres[k], tw, th, rng, rng.uniform(0.18, 0.40) if rng.random() < francs else rng.uniform(0, 0.10))
            t = 2 * np.pi * (x0 + l / 2) / px
            y = (r + 0.5) * cv + 0.035 * cv * (np.sin(2 * t + ph1) + 0.6 * np.sin(5 * t + ph2)) + rng.normal(0, 0.025 * cv)
            j = (int(round(x0 + l / 2 - d_.shape[1] / 2)) + np.arange(d_.shape[1])) % px
            i = (int(round(y - d_.shape[0] / 2)) + np.arange(d_.shape[0])) % px
            ij = np.ix_(i, j)
            m = d_ > D[ij]
            col = coul[rng.choice(len(coul), p=part / part.sum())] * np.clip(rng.lognormal(0, 0.17), 0.62, 1.55)
            col = col * (1 + rng.uniform(-0.035, 0.035) * np.array([1, 0, -1], "f4"))
            pente = rng.normal(0, 0.035, 2)  # pierres un peu de travers
            n_[..., 0] += pente[0]
            n_[..., 1] += pente[1]
            for Q, q in ((A, a_ * col), (N, n_), (R, r_ + rng.normal(0, 0.045)), (D, d_), (Z, np.full(d_.shape, rng.normal(0, 0.0022), "f4"))):
                b = Q[ij]
                b[m] = q[m]
                Q[ij] = b
    return A, N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6), R, D, Z


def _tourne(q, a):
    """Pierre (A, N, R, D) tournée de a radians, sens inverse des aiguilles d'une montre."""
    h, w = q[3].shape
    c = int(np.ceil(np.hypot(h, w))) + 2
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), np.degrees(a), 1.0)
    M[:, 2] += (c - w) / 2, (c - h) / 2
    A, N, R, D = (cv2.warpAffine(x, M, (c, c), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE if x is not q[3] else cv2.BORDER_CONSTANT, borderValue=-60) for x in q)
    N[..., 0], N[..., 1] = np.cos(a) * N[..., 0] - np.sin(a) * N[..., 1], np.sin(a) * N[..., 0] + np.cos(a) * N[..., 1]
    return A, N, R, D


def pose_eventail(px, rangs, pierres, palette, joint, francs, seed, travees=2, ouverture=45.0):
    """Pose les pierres en arcs superposés, `travees` par image. ouverture : angle de l'arc à ses bouts, en degrés.

    Comme sur un vrai parvis, les rangs s'amincissent vers les bouts de l'arc, et l'on y pose les plus petites pierres. Mêmes résultats que `pose`."""
    rng = np.random.default_rng(seed)
    cv, B, tm = px / rangs, px / travees, np.radians(ouverture)
    ray = B / 2 / np.sin(tm)
    A, N = np.zeros((px, px, 3), "f4"), np.zeros((px, px, 3), "f4")
    N[..., 2] = 1
    R, Z = np.zeros((px, px), "f4"), np.zeros((px, px), "f4")
    D = np.full((px, px), -60, "f4")
    asp = np.array([e["w"] / e["h"] for e in pierres])
    part, coul = np.array([p for p, _ in palette], "f8"), np.array([c for _, c in palette], "f4")
    recent = []
    for r in range(rangs):
        for b in range(travees):
            n = int(round(2 * tm * ray / (cv * 0.93)))
            t = np.linspace(-tm, tm, n)
            w = np.clip(rng.lognormal(0, 0.14, n), 0.76, 1.40) * np.cos(t) ** 0.5
            w *= 2 * tm / w.sum()
            t = -tm + np.cumsum(w) - w / 2 + rng.uniform(-0.3, 0.3) * w.mean()
            for a, l in zip(t, w * ray):
                g = joint * cv * np.clip(rng.normal(1, 0.25, 2), 0.4, 1.7)
                tw, th = max(l - g[0], 0.35 * cv), cv * np.cos(a) - g[1]
                q = tw / th
                c = np.argsort(np.minimum(np.abs(np.log(asp / q)), np.abs(np.log(asp * q)) + 0.02))[:40]
                c = [k for k in c if k not in recent[-30:]] or list(c)
                k = c[rng.integers(len(c))]
                recent.append(k)
                q = _oriente(pierres[k], tw, th, rng, rng.uniform(0.25, 0.55) if rng.random() < francs else rng.uniform(0, 0.12))
                a_, n_, r_, d_ = _tourne(q, -a + rng.normal(0, 0.03))
                x = (b + 0.5) * B + ray * np.sin(a) + rng.normal(0, 0.02 * cv)
                y = (r + 0.5 + b / travees) * cv + ray * (1 - np.cos(a)) + rng.normal(0, 0.03 * cv)
                j = (int(round(x - d_.shape[1] / 2)) + np.arange(d_.shape[1])) % px
                i = (int(round(y - d_.shape[0] / 2)) + np.arange(d_.shape[0])) % px
                ij = np.ix_(i, j)
                m = d_ > D[ij]
                col = coul[rng.choice(len(coul), p=part / part.sum())] * np.clip(rng.lognormal(0, 0.10), 0.72, 1.35)
                n_[..., :2] += rng.normal(0, 0.030, 2)
                for Q, v in ((A, a_ * col), (N, n_), (R, r_ + rng.normal(0, 0.045)), (D, d_), (Z, np.full(d_.shape, rng.normal(0, 0.0016), "f4"))):
                    u = Q[ij]
                    u[m] = v[m]
                    Q[ij] = u
    return A, N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6), R, D, Z


def joints(px, metres, seed, k=4, mousse=0.0, marbre=0.0, terre=((0.170, 0.158, 0.115), (0.131, 0.107, 0.073))):
    """Sol des joints, `metres` de côté, k fois le motif de dix rangs : sable terreux, mousse par plaques, brins d'herbe.

    marbre : force des taches de un à six centimètres, qui se lisent encore à dix mètres quand le grain s'efface.
    terre : couleur du sable, puis de la terre. -> A, N, H, part de mousse."""
    pav = lambda s, cote: resize(tile(resize(s, px // max(round(metres / cote), 1)), max(round(metres / cote), 1)), px)
    sab, mou = pav(ph("gravel_floor_02", "4k"), 0.78), pav(acg("Moss001", "4K"), 0.78)
    g = sab["A"].mean(-1)
    g = (g / blur(g, px / 30)) ** 0.6
    gros = smooth(0.8, 1.8, noise(px, 120 * k, 700 * k, seed + 6, 0.2))  # graviers épars
    sable = np.array(terre[0], "f4") * np.clip(g, 0.35, 2.2)[..., None] ** 0.7
    f = noise(px, 5 * k, 60 * k, seed, 1.0)
    fin = noise(px, 60 * k, 900 * k, seed + 1, 0.7)
    brun = np.array(terre[1], "f4") * np.clip(g, 0.35, 2.2)[..., None] ** 0.5
    sable = mix(sable, brun, 0.85 * smooth(-0.5, 0.9, noise(px, 10 * k, 260 * k, seed + 7, 0.8)))
    sable = sable * (1 + 0.12 * f + 0.20 * fin + 0.45 * gros)[..., None]
    v = mou["A"].mean(-1)
    v = v / blur(v, px / 40)
    vert = mix(np.array([0.082, 0.088, 0.036], "f4"), np.array([0.148, 0.132, 0.058], "f4"), smooth(-1, 1, noise(px, 12 * k, 200 * k, seed + 2, 0.9)))
    vert = vert * np.clip(v, 0.3, 2.4)[..., None] ** 0.8
    t = smooth(-0.35 + mousse, 0.75 + mousse, 0.75 * noise(px, 4 * k, 40 * k, seed + 3, 0.9) + 0.65 * noise(px, 40 * k, 400 * k, seed + 4, 0.8))
    if marbre:
        mot = noise(px, 20 * k, 140 * k, seed + 8, 0.6)
        t = smooth(0.25, 0.75, t)
        sable, vert = sable * (1 + marbre * mot)[..., None], vert * (1 + 0.8 * marbre * np.roll(mot, px // 5, 0))[..., None]
    A = mix(sable, vert, t)
    H = 0.0011 * (g - 1) * (1 - t) + t * (0.0035 + 0.0016 * (v - 1)) + 0.0012 * f + 0.0012 * gros * (1 - t)
    sab["N"][..., :2] *= 0.6
    N = mix(sab["N"], mou["N"], t)
    return A, N, H, t


def brins(px, seed, n, longueur, ou):
    """Brins d'herbe et de paille couchés dans les joints. ou : masque des endroits permis. -> opacité, clarté."""
    rng = np.random.default_rng(seed)
    a, c = np.zeros((px, px), "f4"), np.zeros((px, px), "f4")
    y, x = np.nonzero(ou[::4, ::4])
    for k in rng.integers(0, len(x), n):
        p = np.array([x[k], y[k]]) * 4.0
        t, L, courbe = rng.uniform(0, 6.28), longueur * rng.uniform(0.4, 1.2), rng.normal(0, 0.6)
        s = np.linspace(0, 1, 6)
        q = p + np.stack([np.cos(t + courbe * s) * s * L, np.sin(t + courbe * s) * s * L], 1)
        if q.min() < 4 or q.max() > px - 4:
            continue
        cv2.polylines(a, [np.round(q * 16).astype("i4")], False, 1.0, 2 if rng.random() < 0.6 else 1, cv2.LINE_AA, 4)
        cv2.polylines(c, [np.round(q * 16).astype("i4")], False, float(rng.uniform(0.2, 1)), 3, cv2.LINE_AA, 4)
    return a, c


GRIS_BLEU = [(0.50, (0.088, 0.095, 0.102)), (0.31, (0.110, 0.114, 0.112)), (0.12, (0.122, 0.112, 0.103)), (0.04, (0.140, 0.116, 0.102)), (0.03, (0.170, 0.156, 0.135))]


def _pave(px, seed, rangs, pierres, joint, francs, mousse, roule, poser=pose, pal=GRIS_BLEU, pas=(0.205, 0.155), clair=1.0):
    """roule : usure par les roues, de 0 à 1. mousse : décalage du seuil, plus il est haut, moins il y en a.

    pas : pas des rangs dans l'image, puis une fois resserré par le sol. clair : clarté des joints."""
    size = rangs * pas[0]
    vrai = rangs * pas[1]  # côté de l'image une fois resserrée, en mètres
    step = vrai / px
    k = rangs // 10  # fréquences des bruits données pour dix rangs
    pierres = pierres or recolte()
    A, N, R, D, Z = poser(px, rangs, pierres, pal, joint, francs, seed)
    Aj, Nj, Hj, t = joints(px, vrai, seed + 20, k, mousse, 0.32, ((0.166, 0.150, 0.117), (0.134, 0.108, 0.080)) if roule else ((0.188, 0.156, 0.112), (0.152, 0.106, 0.070)))
    f, fin = noise(px, 6 * k, 80 * k, seed + 30, 1.0), noise(px, 80 * k, 1200 * k, seed + 31, 0.6)

    # La terre et la mousse mangent un peu le bord des pierres.
    d = D + 2.0 + 1.6 * f + 1.4 * fin - 3.0 * t * smooth(-0.5, 1.0, f)
    m = smooth(0.0, 3.0, d)
    a, c = brins(px, seed + 40, int(1.3 * (1 - 0.9 * roule) * rangs**2), 0.030 / step, m < 0.3)
    herbe = mix(np.array([0.085, 0.115, 0.030], "f4"), np.array([0.34, 0.28, 0.13], "f4"), c)
    Aj = mix(Aj, herbe, 0.8 * a)

    # Pierre : bord poussiéreux, dessus poli par le passage.
    poli = smooth(4, 26 - 8 * roule, D)
    sale = smooth(16 - 7 * roule, 0, d) * (0.45 + 0.25 * f)
    A = mix(A, A * 0.55 + Aj * 0.35, np.clip(sale, 0, 0.7))
    # Poussière claire par plaques et patine : une pierre foulée n'a jamais une teinte égale.
    plaque = smooth(0.0, 1.8, noise(px, 14 * k, 320 * k, seed + 32, 1.3))
    A = mix(A, A * 0.75 + np.array([0.075, 0.070, 0.058], "f4"), 0.75 * plaque)
    A = A * (1 + 0.05 * fin + 0.09 * noise(px, 90 * k, 700 * k, seed + 33, 0.9))[..., None]
    # Les roues égalisent : dessus plus plats, arêtes plus courtes.
    bombe = (0.0085 - 0.0025 * roule) * np.sqrt(np.clip(1 - (1 - np.clip(D / ((0.022 - 0.008 * roule) / step), 0, 1)) ** 2, 0, 1))
    H = np.where(m > 0.5, 0.002 + (1 - 0.4 * roule) * Z + bombe, 0) + (1 - m) * (Hj + 0.0010 * a - 0.002 * roule)
    H = blur(H, 0.8)
    N[..., :2] *= 1.35 - 0.45 * roule
    N = mix(Nj * np.array([0.8, 0.8, 1], "f4"), N, m)
    g = normal(H, step)
    N = add_slopes(N / np.linalg.norm(N, axis=-1, keepdims=True), g[..., :2] / np.maximum(g[..., 2:], 0.15), 0.65)
    O = occlusion(H, step, 0.03)
    O = O * (0.72 + 0.28 * smooth(-9, 5, d))
    ombre = smooth(-9, -1, d) * smooth(7, 1, d)  # creux sale au pied de chaque pierre : c'est lui qui la détache à dix mètres
    A = mix(clair * (1.52 - 0.38 * roule) * Aj, (0.80 + 0.12 * roule) * A, m)  # rapport joint/pierre mesuré sur la photo de 2026 : 1,6
    # Aucune grande tache : elle se reverrait à chaque répétition. La variation lente vient du site.
    l = blur(A.mean(-1), 1.5 * px / rangs)
    A = A * (l.mean() / l)[..., None] ** 0.85
    A = A * (1 - (0.36 - 0.08 * roule) * ombre)[..., None]
    R = mix(np.float32(0.95), np.clip(0.70 - (0.13 + 0.14 * roule) * poli + 0.9 * R, 0.36, 0.95), m)
    return size, dict(A=A, N=N, O=O, R=R, M=np.zeros((px, px), "f4"), H=H)


def pave_gres(px=4096, seed=171, rangs=40, pierres=None):
    """Petits pavés en rangs, d'après la place Sainte-Madeleine : pierres gris-bleu usées, joints de terre et de mousse plus clairs.

    Quarante rangs de 20,5 cm à l'échelle 1. Les vrais rangs font 15,3 cm (place Sainte-Madeleine, 2026) : le sol resserre
    le motif par `rang` (blender/krut/ground.py, ROW). Changer le pas ici oblige à changer ROW."""
    return _pave(px, seed, rangs, pierres, 0.100, 0.6, -0.10, 0.0)


def pave_gres_roule(px=4096, seed=271, rangs=40, pierres=None):
    """Les mêmes pavés sur une chaussée roulée, d'après la place du Corbeau et la rue des Bouchers en 1941 et 1942 : serrés,
    joints de sable fins, mousse rare, dessus polis par les roues. Même pas que `pave_gres`."""
    return _pave(px, seed, rangs, pierres, 0.005, 0.8, 1.25, 1.0)


def pave_eventail(px=2048, seed=371, rangs=40, pierres=None):
    """Petits pavés de 8 à 10 cm en arcs, gris beige et rosés, d'après le parvis de Sainte-Madeleine en 2026 : arcs de 2 m de large."""
    pal = [(0.42, (0.255, 0.240, 0.190)), (0.26, (0.235, 0.232, 0.200)), (0.14, (0.268, 0.236, 0.182)), (0.11, (0.300, 0.280, 0.222)), (0.07, (0.195, 0.184, 0.150))]
    return _pave(px, seed, rangs, pierres, 0.060, 0.85, 0.35, 0.80, pose_eventail, pal, (0.10, 0.10))
