"""Trajets de ce qui bouge dans la rue : points tous les 25 cm, hauteur prise sur le sol construit, place libre de chaque côté.

Tout entre et sort derrière un angle de rue, hors de vue de la zone où l'on marche (`--vue` le mesure).
2026 : sens réel des voitures (sens unique vers le sud, vérifié sur OpenStreetMap et Panoramax). 1932 : sens supposé.
Les passants cherchent leur chemin sur le trottoir, loin des murs, des potelets et des voitures garées ; ils ne prennent la chaussée qu'aux traversées.

    PYTHONPATH=pipeline python pipeline/rue/trajets.py --image trajets.png --vue
    PYTHONPATH=pipeline python pipeline/rue/trajets.py --entree build/rue-1932 --image trajets.png --vue
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lumiere import Glb, tableau  # noqa: E402

ICI = Path(__file__).resolve().parents[2]
PX, X0, X1, Y0, Y1 = 14, -36, 138, 20, 206
W, H = (X1 - X0) * PX, (Y1 - Y0) * PX
PAS = 0.25
CORPS = 0.32                   # demi-largeur d'un passant (m)
ENTREE = ICI / "build" / "rue"

# Passages choisis sur la carte (repère local : x est, y nord). Bouts cachés : S rue à l'ouest, W et R place, P passage, J bas de la rue.
EPOQUES = {
    "2026": dict(
        vehicules={"voiture": [(-13, 80.8), (-6, 77.0), (2, 73.4), (10, 70.0), (18, 68.0), (25, 69.0), (30.4, 73.4), (33.4, 79), (34.9, 85), (36.6, 92), (38.4, 103), (40.2, 114), (41.9, 123), (43.6, 128.8), (46.6, 132.0),
                                (50.8, 132.9), (54.9, 131.3), (57.7, 127.0), (60.0, 120.5), (62.4, 113.0), (64.9, 106.0), (67.3, 100.0), (70.5, 93.0), (74.0, 85.5), (77.6, 77.8), (82.5, 67.5), (87.5, 57), (92.5, 50.2),
                                (100, 44.2), (108, 39.0), (116, 33.4), (125, 27.0)]},
        passants={
            "JP": [(114, 65), (105, 55.6), (97.5, 54.2), (92, 62.0), (86, 71.5), (77.5, 85.0), (73.5, 94.0), (74.2, 97.0), (80, 101.0), (88, 103.8), (104, 110.5), (126, 119.6), (131, 116.0)],
            "PS": [(131, 116.0), (126, 119.6), (104, 110.5), (88, 104.4), (79, 102.6), (70.5, 105.2), (61.2, 100.6), (54, 99.0), (47.6, 99.5), (48.2, 112), (49.2, 125.6), (54.0, 138.5), (53.0, 149), (36.6, 150), (33.8, 136), (28.2, 100), (24.2, 78), (12, 77.8), (0, 84.5), (-8, 89.4)],
            "WR": [(2, 157.2), (7.6, 164.8), (12, 169), (32, 159), (50, 154.6), (66, 157.9), (90, 153.6), (110, 144.4), (124, 131.5)],
            "SW": [(-8, 89.4), (0, 84.5), (12, 77.8), (24.2, 78), (28.2, 100), (33.8, 136), (36.6, 151), (20, 165), (12, 169.4), (7.6, 164.8), (2, 157.2)],
            "JR": [(114, 65), (105, 55.6), (97.5, 54.2), (92, 62.0), (86, 71.5), (77.5, 85.0), (73.6, 94.4), (72.6, 101), (70.5, 105.2), (61.2, 100.6), (54, 99.0), (47.6, 99.5), (48.2, 112), (49.2, 125.6), (54.0, 138.5), (55.5, 152.6), (66, 154.4), (90, 153.6), (110, 144.4), (124, 131.5)],
            "RP": [(124, 131.5), (110, 144.4), (90, 152.2), (66, 154.6), (56, 150.6), (62.6, 128), (68.6, 110.5), (74, 108.8), (88, 104.6), (104, 110.5), (126, 119.6), (131, 116.0)],
        },
        traversees=[[(62.0, 101.2), (68.6, 105.9), (69.6, 103.6), (63.0, 98.9)], [(47.2, 126.6), (51.4, 126.2), (57.0, 137.6), (52.4, 139.2)], [(-0.5, 157.8), (8.2, 169), (12, 167), (3, 154)]],
        chaussee=None),
    # Tout est supposé. Bouts cachés : E et F rue courbe à l'est, W derrière l'îlot ouest, B rue du sud-ouest. Les trottoirs de E et de F ne laissent pas deux passants se croiser : on entre par F, on sort par E.
    "1932": dict(
        vehicules={"voiture": [(133.5, 104), (130, 116), (126.4, 125.8), (120.9, 135), (112.6, 144), (102.7, 150.5), (93, 156.2), (82, 157.6), (70, 157.4), (59, 157.2), (50.5, 154.6), (46.4, 148.2), (46.6, 139.5), (50, 131),
                                (54.5, 123), (60, 115.5), (64.9, 109), (67.8, 102.5), (69.9, 95.5), (72, 90), (74.3, 85), (76.3, 80), (78.3, 75), (81.6, 68), (85.7, 61.5), (91.4, 54), (98.5, 46.6), (108.5, 37.8)]},
        passants={
            "FE": [(134, 108), (125, 131), (111, 148), (105, 144), (90, 151.4), (65, 152.5), (54.5, 149.5), (57, 138), (62, 125), (67.5, 109), (73, 104.5), (82, 103.6), (91, 104), (100, 109.2), (106, 111.9), (113, 115), (120, 118.6), (124.3, 118.8), (126.2, 115), (129, 106.5), (131.4, 99)],
            "WE": [(-33, 113), (-10, 145), (8, 171), (30, 160.5), (35, 151), (54, 150), (57, 138), (62, 125), (67.5, 109), (73, 104.5), (82, 103.6), (91, 104), (100, 109.2), (106, 111.9), (113, 115), (120, 118.6), (124.3, 118.8), (126.2, 115), (129, 106.5), (131.4, 99)],
            "BE": [(-33, 101), (0, 83), (19, 76), (24, 82), (29.6, 111), (48.5, 105.5), (61, 107), (73, 104.5), (82, 103.6), (91, 104), (100, 109.2), (106, 111.9), (113, 115), (120, 118.6), (124.3, 118.8), (126.2, 115), (129, 106.5), (131.4, 99)],
            "WB": [(-33, 113), (-10, 145), (8, 171), (30, 160.5), (33.4, 145), (29.6, 112), (24, 82), (19, 76), (0, 83), (-33, 101)],
            "FB": [(134, 108), (125, 131), (111, 148), (105, 144), (90, 151.4), (65, 152.5), (54.5, 149.5), (57, 138), (62, 125), (66.5, 113), (62, 106.5), (48.5, 105.5), (29.6, 111), (24, 82), (19, 76), (0, 83), (-33, 101)],
            "FW": [(134, 108), (125, 131), (111, 148), (105, 144), (90, 151.4), (65, 152.5), (54, 150), (35, 151), (30, 160.5), (8, 171), (-10, 145), (-33, 113)],
        },
        traversees=[[(33, 147.5), (33, 153.5), (55, 153.5), (55, 147.5)], [(27, 108), (27, 116), (48, 109), (46, 101)], [(63, 113), (70, 113), (69, 104), (62, 106)],
                    [(66, 113), (74, 113), (74, 96), (66.8, 104)], [(103, 142), (110, 151), (114, 148), (107, 140)]],
        chaussee=[(45, 130), (30, 60), (0, 78), (110, 147), (50, 193), (0, 178)],
        barrages=[((66.6, 112.4), (73.4, 94.2)), ((123, 122.5), (125, 117))]),        # le passage entre les nos 3 et 5 n'est pas une chaussée
}


def forme(trajet: str) -> tuple[float, float, float]:
    """Longueur, largeur et demi-empattement du plus encombrant de ceux qui prennent ce trajet (data/rue/vie-mobiles.json)."""
    L = [V for V in json.loads((ICI / "data" / "rue" / "vie-mobiles.json").read_text())[epoque()]["vehicules"].values() if V.get("trajet", "voiture") == trajet]
    e = lambda V: V["empattement"] / 2 if "empattement" in V else (V["essieux"][0] - V["essieux"][1]) / 2 if "essieux" in V else sum(V["decoupe"][0][:2]) / 4 - sum(V["decoupe"][1][:2]) / 4
    return max(V["gabarit"][0] for V in L), max(V["gabarit"][1] for V in L), max(map(e, L))


def epoque() -> str:
    return "1932" if "1932" in ENTREE.name else "2026"


def _triangles(lot: str):
    G = Glb(ENTREE / f"{lot}.glb")
    for n, M in G.noeuds():
        nom = n.get("name", "")
        if nom.endswith(("_lod1", "_lod2")) or nom.endswith(("ciel_sol", "d32_sol")):
            continue
        for p in G.g["meshes"][n["mesh"]]["primitives"]:
            P = tableau(G, p, M)["P"]
            yield G.matiere(p)["name"], np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


def vers_image(p):
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] - X0) * PX, (Y1 - p[..., 1]) * PX], -1)


def pixel(P):
    c = vers_image(P).astype(int)
    return c[..., 1].clip(0, H - 1), c[..., 0].clip(0, W - 1)


@functools.cache
def carte():
    """Hauteur du sol, chaussée et ce qui dépasse entre 25 cm et 1,8 m."""
    E = EPOQUES[epoque()]
    Z = np.full((H, W), np.nan, "f4")
    chaussee, bord, obst = (np.zeros((H, W), "u1") for _ in range(3))
    sols, reste = [], []
    for m, P in _triangles("sol"):
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        plat = n[:, 2] > 0.7 * (np.linalg.norm(n, axis=1) + 1e-12)
        if m.startswith(("sol_", "beton", "bordure")):
            sols += [(t[:, 2].mean(), "enrobe" in m, "bordure" in m, t) for t in P[plat]]
        elif not m.startswith(("decalque", "feuilles")):
            reste.append(P)
    for z, route, b, t in sorted(sols, key=lambda s: s[0]):
        q = np.round(vers_image(t)).astype("i4")
        cv2.fillConvexPoly(Z, q, float(z))
        cv2.fillConvexPoly(chaussee, q, int(route))
        cv2.fillConvexPoly(bord, q, int(b))
    if E["chaussee"]:           # pas d'enrobé en 1932 : la chaussée est ce que les bordures entourent
        masque = np.zeros((H + 2, W + 2), "u1")
        masque[1:-1, 1:-1] = cv2.dilate(bord, np.ones((3, 3), "u1")) | np.isnan(Z)
        for u, v in E["barrages"]:
            cv2.line(masque, *(tuple(int(c) + 1 for c in vers_image(p)) for p in (u, v)), 1, 3)
        chaussee[:] = 0
        for g in E["chaussee"]:
            cv2.floodFill(chaussee, masque, tuple(int(v) for v in vers_image(g)), 1)
    for lot in ("decor", "f1", "f2", "f3", "vehicules"):
        reste += [P for _, P in _triangles(lot)]
    for P in reste:
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        mur = np.abs(n[:, 2]) < 0.2 * (np.linalg.norm(n, axis=1) + 1e-12)
        P = P[mur | (np.linalg.norm(P.max(1) - P.min(1), axis=1) < 5)]      # le terrain lointain, grossier, ne compte pas
        c = vers_image(P.mean(1)).astype(int)
        ok = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < H)
        P, c = P[ok], c[ok]
        z = Z[c[:, 1], c[:, 0]]
        z = np.where(np.isnan(z), 4.0, z)
        for t in P[(P[..., 2].max(1) - z > 0.25) & (P[..., 2].min(1) - z < 1.8)]:
            cv2.fillConvexPoly(obst, np.round(vers_image(t)).astype("i4"), 1)
    return Z, chaussee.astype(bool), obst.astype(bool)


@functools.cache
def interdit():
    """Là où un passant ne met pas les pieds."""
    Z, route, obst = carte()
    libre = np.zeros((H, W), "u1")
    for t in EPOQUES[epoque()]["traversees"]:
        cv2.fillPoly(libre, [np.round(vers_image(t)).astype("i4")], 1)
    return obst | np.isnan(Z) | (route & (libre == 0))


def regulier(P, lisse: float) -> np.ndarray:
    """Ligne lissée (m), un point tous les PAS mètres."""
    P = np.asarray(P, float)
    for tour in range(2):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, s[-1], int(s[-1] / PAS) + 1)
        P = np.stack([np.interp(t, s, P[:, k]) for k in (0, 1)], -1)
        if tour == 0:
            P = gaussian_filter1d(P, lisse / PAS, axis=0, mode="nearest")
    return P


def lointain(P) -> np.ndarray:
    """Hauteur du terrain lointain, qui passe par-dessus la rue tout au bout."""
    z = np.full(len(P), -np.inf)
    for m, T in _triangles("decor"):
        if m != "decor_loin":
            continue
        a, u, v = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        ok = np.abs(d) > 1e-6
        a, u, v, d = a[ok], u[ok], v[ok], d[ok]
        for i, q in enumerate(P):
            w = q[:2] - a[:, :2]
            s, t = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / d, (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / d
            h = (a[:, 2] + s * u[:, 2] + t * v[:, 2])[(s >= 0) & (t >= 0) & (s + t <= 1)]
            z[i] = max(h, default=-np.inf)
    return z


def hauteur(P, lisse: float) -> np.ndarray:
    Z, *_ = carte()
    z, loin = Z[pixel(P)], lointain(P)
    z = np.where(np.isfinite(loin) & ~(loin < z) & ~(loin > z + 1), loin, z)
    i = np.arange(len(z))
    z = np.interp(i, i[~np.isnan(z)], z[~np.isnan(z)])
    return gaussian_filter1d(z, lisse / PAS, mode="nearest")


@functools.cache
def herbe():
    """L'herbe et la terre, qu'on ne foule que faute de mieux."""
    h = np.zeros((H, W), "u1")
    T = sorted(((t[:, 2].mean(), m.startswith("sol_terre"), t) for m, P in _triangles("sol") if m.startswith(("sol_", "beton", "bordure")) for t in P), key=lambda s: s[0])
    for _, v, t in T:
        cv2.fillConvexPoly(h, np.round(vers_image(t)).astype("i4"), int(v))
    return h.astype(bool)


def grille():
    """Coût de passage : on reste au large des obstacles, de la chaussée et de l'herbe (cases de 14 cm)."""
    d = distance_transform_edt(~interdit()) / PX
    d = d[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).min((1, 3))
    cout = np.where(d < 0.30, 400.0, 1 + 6 * np.exp(-(d - 0.30) / 0.35)) * np.where(herbe()[:H // 2 * 2:2, :W // 2 * 2:2], 3, 1)
    h, w = cout.shape
    n = np.arange(h * w).reshape(h, w)
    I, J, C = [], [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        pas = 1.0 if len(I) < 2 else 2 ** 0.5
        I.append(n[a].ravel())
        J.append(n[b].ravel())
        C.append(((cout[a] + cout[b]) / 2 * pas).ravel())
    return d, coo_matrix((np.concatenate(C), (np.concatenate(I), np.concatenate(J))), (h * w, h * w)).tocsr()


def chemin(etapes) -> np.ndarray:
    """Le plus court chemin d'étape en étape."""
    d, G = grille()
    w = d.shape[1]
    q = (vers_image(np.array(etapes)) / 2).astype(int)
    # Chaque étape glisse vers l'endroit le plus dégagé à moins de 90 cm.
    r = int(0.9 * PX / 2)
    for k, (x, y) in enumerate(q):
        v = np.minimum(d[y - r:y + r + 1, x - r:x + r + 1], 0.9) - 0.02 * np.hypot(*np.mgrid[-r:r + 1, -r:r + 1])
        j, i = np.unravel_index(v.argmax(), v.shape)
        q[k] = x + i - r, y + j - r
    suite = []
    for (ax, ay), (bx, by) in zip(q[:-1], q[1:]):
        _, avant = dijkstra(G, directed=False, indices=ay * w + ax, return_predecessors=True, limit=60 * PX * 6)
        k, bout = by * w + bx, []
        while k >= 0:
            bout.append(k)
            k = avant[k]
        suite += bout[::-1] if not suite else bout[::-1][1:]
    p = np.array(suite)
    return np.stack([(p % w * 2 + 1) / PX + X0, Y1 - (p // w * 2 + 1) / PX], -1)


def cotes(P, large=1.6) -> np.ndarray:
    """Place libre à gauche et à droite de l'axe pour le milieu du corps (m), qui varie d'au plus 30 cm par mètre."""
    X = interdit()
    u = np.gradient(gaussian_filter1d(P, 3, axis=0, mode="nearest"), axis=0)
    u /= np.linalg.norm(u, axis=1)[:, None]
    g = np.stack([-u[:, 1], u[:, 0]], -1)
    a = np.arange(0, large + CORPS, 0.05)
    R = []
    for s in (1, -1):
        b = X[pixel(P[:, None] + s * g[:, None] * a[None, :, None])]
        l = np.where(b.any(1), a[b.argmax(1)], large + CORPS) - CORPS - 0.05
        l = l.clip(0)
        for i in range(1, len(l)):
            l[i] = min(l[i], l[i - 1] + 0.3 * PAS)
        for i in range(len(l) - 2, -1, -1):
            l[i] = min(l[i], l[i + 1] + 0.3 * PAS)
        R.append(l)
    return np.stack(R, -1)


def traverse(P) -> np.ndarray:
    """Vrai là où le trajet est sur la chaussée."""
    return carte()[1][pixel(P)]


def marge(P, forme) -> tuple[float, np.ndarray]:
    """Plus petite distance entre la caisse et un obstacle, le long du trajet."""
    L, l, e = forme
    d = distance_transform_edt(~carte()[2]) / PX
    pire = (9.0, P[0])
    k = int(2 * e / PAS)
    for ar, av in zip(P[:-k], P[k:]):
        m = d[pixel(np.array(_caisse(ar, av, L, l)))].min()
        if m < pire[0]:
            pire = (float(m), (ar + av) / 2)
    return pire


def _caisse(ar, av, L, l):
    u = (av - ar) / np.linalg.norm(av - ar)
    v = np.array([-u[1], u[0]])
    c = (ar + av) / 2
    return [c + u * a + v * b for a in np.linspace(-L / 2, L / 2, 20) for b in (-l / 2, l / 2)]


@functools.cache
def trajets() -> tuple[dict, dict]:
    """Véhicules : points (x, y, z). Passants : points, place libre, traversée. Repère local."""
    E = EPOQUES[epoque()]
    V, T = {}, {}
    for nom, P in E["vehicules"].items():
        P = regulier(P, 1.6)
        V[nom] = np.c_[P, hauteur(P, 0.7)]
    for nom, e in E["passants"].items():
        P = regulier(chemin(e), 0.6)
        T[nom] = np.c_[P, hauteur(P, 0.15), cotes(P), traverse(P)]
    return V, T


def extras() -> dict:
    """Pour vie.glb, dans le repère du site : x = X, y = Z, z = -Y. Passants : x, y, z, gauche, droite, traversée."""
    r = lambda P: [round(float(v), 3) + 0.0 for q in P for v in (q[0], q[2], -q[1], *q[3:])]
    V, T = trajets()
    return dict(pas=PAS, vehicules={k: r(P) for k, P in V.items()}, passants={k: r(P) for k, P in T.items()})


# --- Ce que voit le visiteur ---

@functools.cache
def _vue():
    """Sommet de ce qui cache (cases de 25 cm, 130 m autour) et yeux possibles : à pied, et du ciel en vue plongeante."""
    a0, b1, r = -130, 330, 4
    n = 420 * r
    top = np.full((n, n), -50.0, "f4")
    for lot in ("decor", "f1", "f2", "f3"):
        G = Glb(ENTREE / f"{lot}.glb")
        for no, M in G.noeuds():
            if any(k in no.get("name", "") for k in ("_lod", "arbre", "feuillage", "tronc", "ciel_sol", "verre")):
                continue
            for p in G.g["meshes"][no["mesh"]]["primitives"]:
                P = tableau(G, p, M)["P"]
                q = np.round(np.stack([(P[..., 0] - a0) * r, (b1 + P[..., 2]) * r], -1)).astype("i4")
                z = P[..., 1].mean(1)
                ok = (q.max(1) >= 0).all(1) & (q.min(1) < n).all(1)
                for t, h in zip(q[ok], z[ok]):
                    o, f = np.maximum(t.min(0), 0), np.minimum(t.max(0) + 1, n)
                    k = np.zeros((f[1] - o[1], f[0] - o[0]), "u1")
                    cv2.fillConvexPoly(k, t - o, 1)
                    s = top[o[1]:f[1], o[0]:f[0]]
                    s[(k > 0) & (s < h)] = h
    C = np.array(json.loads((ICI / "web" / "public" / ENTREE.name / "scene.json").read_text())["marche"])
    yeux = [(x, y, 5.65) for x in np.arange(C[:, 0].min(), C[:, 0].max(), 1.5) for y in np.arange(-C[:, 1].max(), -C[:, 1].min(), 1.5)
            if cv2.pointPolygonTest(C.astype("f4"), (float(x), float(-y)), False) >= 0 and top[int((b1 - y) * r), int((x - a0) * r)] < 6]
    ciel = [(x + 28.3 * np.sin(a), y + 28.3 * np.cos(a), 40.2) for x in range(40, 81, 10) for y in range(88, 159, 10) for a in np.arange(0, 6.28, 0.52)]

    def voit(P, E):
        """Part des yeux de E qui voient chaque point de P."""
        E, t = np.array(E), np.linspace(0, 1, 700)[1:-1]
        R = []
        for p in P:
            L = E[:, None] * (1 - t[None, :, None]) + p * t[None, :, None]
            i, j = ((b1 - L[..., 1]) * r).astype(int), ((L[..., 0] - a0) * r).astype(int)
            loin = np.linalg.norm(L[..., :2] - p[:2], axis=-1) > 0.6
            R.append(1 - ((top[i.clip(0, n - 1), j.clip(0, n - 1)] > L[..., 2]) & loin).any(1).mean())
        return np.array(R)
    return voit, yeux, ciel


def vue():
    voit, yeux, ciel = _vue()
    V, T = trajets()
    for nom, P in {**V, **T}.items():
        L, l = forme(nom)[:2] if nom in V else (0.6, 0.6)
        h = 1.3
        for bout, a, b in (("entrée", 0, 1), ("sortie", -1, -2)):
            u = P[b, :2] - P[a, :2]
            u /= np.linalg.norm(u)
            v = np.array([-u[1], u[0]])
            q = [np.r_[P[a, :2] + u * i * L / 2 + v * j * l / 2, P[a, 2] + h] for i in (-1, 1) for j in (-1, 1)]
            print(f"  {nom} {bout} {np.round(P[a, :2], 1)} : vue depuis {voit(q, yeux).max():.1%} des points à pied, {voit(q, ciel).max():.1%} des points du ciel")


def main():
    global ENTREE
    a = argparse.ArgumentParser()
    a.add_argument("--entree", type=Path, default=ENTREE)
    a.add_argument("--image", type=Path)
    a.add_argument("--vue", action="store_true")
    a = a.parse_args()
    ENTREE = a.entree.resolve()
    V, T = trajets()
    Z, route, obst = carte()
    d = distance_transform_edt(~obst) / PX
    for nom, P in V.items():
        m, ou = marge(P[:, :2], forme(nom))
        print(f"{nom} : {len(P) * PAS:.0f} m, marge la plus faible {m:.2f} m en {np.round(ou, 1)}")
    for nom, P in T.items():
        v = d[pixel(P[:, :2])]
        x = interdit()[pixel(P[:, :2])].sum() * PAS
        print(f"{nom} : {len(P) * PAS:.0f} m, axe à {v.min():.2f} m d'un obstacle en {np.round(P[v.argmin(), :2], 1)}, hors du permis {x:.1f} m, traversées {P[:, 5].sum() * PAS:.0f} m, "
              f"largeur libre {(P[:, 3] + P[:, 4]).min():.2f} à {np.median(P[:, 3] + P[:, 4]):.2f} m, dénivelé {np.ptp(P[:, 2]):.2f} m")
    if a.vue:
        vue()
    if a.image:
        I = np.full((H, W, 3), 40, "u1")
        I[~np.isnan(Z)] = (120, 150, 175)
        I[route] = (90, 90, 90)
        I[route & ~interdit()] = (150, 150, 150)
        I[obst] = (40, 40, 210)
        for P, c in zip([*V.values(), *T.values()], ((255, 200, 0), (255, 0, 255), (0, 255, 255), (0, 200, 0), (255, 255, 255), (0, 120, 255), (200, 90, 200), (90, 220, 160), (30, 30, 30)) * 2):
            cv2.polylines(I, [np.round(vers_image(P[:, :2])).astype("i4")], False, c, 4)
        cv2.imwrite(str(a.image), cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
