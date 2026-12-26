"""Trajets de ce qui bouge dans la rue : points tous les 25 cm, hauteur prise sur le sol construit.

La voiture suit le sens réel (sens unique vers le sud, vérifié sur OpenStreetMap et Panoramax).
Les passants cherchent leur chemin sur le trottoir, loin des murs, des potelets et des voitures garées.

    PYTHONPATH=pipeline python pipeline/rue/trajets.py --image trajets.png
"""
from __future__ import annotations

import argparse
import functools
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
PX, X0, X1, Y0, Y1 = 14, 26, 98, 46, 162
W, H = (X1 - X0) * PX, (Y1 - Y0) * PX
PAS = 0.25
CAISSE = (4.70, 1.83)          # longueur, largeur de la voiture (m)

# passages choisis sur la carte (repère local : x est, y nord)
VOITURE = [(36.6, 92), (38.4, 103), (40.2, 114), (41.9, 123), (43.6, 128.8), (46.6, 132.0), (50.8, 132.9), (54.9, 131.3), (57.7, 127.0),
           (60.0, 120.5), (62.4, 113.0), (64.9, 106.0), (67.3, 100.0), (70.5, 93.0), (74.0, 85.5), (77.6, 77.8), (82.5, 67.5), (88.5, 55)]
PASSANTS = {
    "femme": [(65.9, 119.6), (68.8, 110.2), (69.6, 107.0), (71.0, 102.6), (72.6, 97.2), (73.5, 94.6), (75.9, 88.9)],
    "homme": [(79.2, 82.6), (75.4, 90.4), (74.0, 94.8), (74.6, 99.0), (74.0, 103.6), (72.2, 107.0), (69.9, 110.4), (65.9, 119.6)],
}


def _triangles(lot: str):
    G = Glb(ICI / f"build/rue/{lot}.glb")
    for n, M in G.noeuds():
        if n.get("name", "").endswith(("_lod1", "_lod2")):
            continue
        for p in G.g["meshes"][n["mesh"]]["primitives"]:
            P = tableau(G, p, M)["P"]
            yield G.matiere(p)["name"], np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


def vers_image(p):
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] - X0) * PX, (Y1 - p[..., 1]) * PX], -1)


@functools.cache
def carte():
    """Hauteur du sol, chaussée (enrobé) et ce qui dépasse entre 25 cm et 1,8 m."""
    Z = np.full((H, W), np.nan, "f4")
    chaussee, obst = np.zeros((H, W), "u1"), np.zeros((H, W), "u1")
    sols, reste = [], []
    for m, P in _triangles("sol"):
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        plat = n[:, 2] > 0.7 * (np.linalg.norm(n, axis=1) + 1e-12)
        if m.startswith(("sol_", "beton", "bordure")):
            sols += [(t[:, 2].mean(), "enrobe" in m, t) for t in P[plat]]
        elif not m.startswith(("decalque", "feuilles")):
            reste.append(P)
    for z, route, t in sorted(sols, key=lambda s: s[0]):
        q = np.round(vers_image(t)).astype("i4")
        cv2.fillConvexPoly(Z, q, float(z))
        cv2.fillConvexPoly(chaussee, q, int(route))
    for lot in ("decor", "f1", "f2", "f3", "vehicules"):
        reste += [P for _, P in _triangles(lot)]
    for P in reste:
        c = vers_image(P.mean(1)).astype(int)
        ok = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < H)
        P, c = P[ok], c[ok]
        P = P[np.linalg.norm(P.max(1) - P.min(1), axis=1) < 5]      # le terrain lointain, grossier, ne compte pas
        c = vers_image(P.mean(1)).astype(int)
        z = Z[c[:, 1], c[:, 0]]
        for t in P[(P[..., 2].max(1) - z > 0.25) & (P[..., 2].min(1) - z < 1.8)]:
            cv2.fillConvexPoly(obst, np.round(vers_image(t)).astype("i4"), 1)
    return Z, chaussee.astype(bool), obst.astype(bool)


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


def hauteur(P, lisse: float) -> np.ndarray:
    Z, *_ = carte()
    c = vers_image(P).astype(int)
    z = Z[c[:, 1].clip(0, H - 1), c[:, 0].clip(0, W - 1)]
    i = np.arange(len(z))
    z = np.interp(i, i[~np.isnan(z)], z[~np.isnan(z)])
    return gaussian_filter1d(z, lisse / PAS, mode="nearest")


def chemin(etapes) -> np.ndarray:
    """Le plus court chemin qui reste au large des obstacles et de la chaussée (grille de 14 cm)."""
    Z, route, obst = carte()
    d = distance_transform_edt(~(obst | route | np.isnan(Z))) / PX
    d = d[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).min((1, 3))
    cout = np.where(d < 0.30, 400.0, 1 + 6 * np.exp(-(d - 0.30) / 0.35))
    h, w = cout.shape
    n = np.arange(h * w).reshape(h, w)
    I, J, C = [], [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        pas = 1.0 if len(I) < 2 else 2 ** 0.5
        I.append(n[a].ravel())
        J.append(n[b].ravel())
        C.append(((cout[a] + cout[b]) / 2 * pas).ravel())
    G = coo_matrix((np.concatenate(C), (np.concatenate(I), np.concatenate(J))), (h * w, h * w)).tocsr()
    q = (vers_image(np.array(etapes)) / 2).astype(int)
    # Chaque étape glisse vers l'endroit le plus dégagé à moins de 90 cm.
    r = int(0.9 * PX / 2)
    for k, (x, y) in enumerate(q):
        v = np.minimum(d[y - r:y + r + 1, x - r:x + r + 1], 0.9) - 0.02 * np.hypot(*np.mgrid[-r:r + 1, -r:r + 1])
        j, i = np.unravel_index(v.argmax(), v.shape)
        q[k] = x + i - r, y + j - r
    suite = []
    for (ax, ay), (bx, by) in zip(q[:-1], q[1:]):
        _, avant = dijkstra(G, directed=False, indices=ay * w + ax, return_predecessors=True)
        k, bout = by * w + bx, []
        while k >= 0:
            bout.append(k)
            k = avant[k]
        suite += bout[::-1] if not suite else bout[::-1][1:]
    p = np.array(suite)
    return np.stack([(p % w * 2 + 1) / PX + X0, Y1 - (p // w * 2 + 1) / PX], -1)


def marge_voiture(P) -> tuple[float, np.ndarray]:
    """Plus petite distance entre la caisse et un obstacle, le long du trajet."""
    *_, obst = carte()
    d = distance_transform_edt(~obst) / PX
    e = 1.342
    pire = (9.0, P[0])
    k = int(2 * e / PAS)
    for ar, av in zip(P[:-k], P[k:]):
        u = (av - ar) / np.linalg.norm(av - ar)
        v = np.array([-u[1], u[0]])
        c = (ar + av) / 2
        bord = [c + u * a + v * b for a in np.linspace(-CAISSE[0] / 2, CAISSE[0] / 2, 20) for b in (-CAISSE[1] / 2, CAISSE[1] / 2)]
        q = vers_image(np.array(bord)).astype(int)
        m = d[q[:, 1].clip(0, H - 1), q[:, 0].clip(0, W - 1)].min()
        if m < pire[0]:
            pire = (float(m), c)
    return pire


def trajets() -> dict[str, np.ndarray]:
    """Points (x, y, z) dans le repère local."""
    T = {}
    P = regulier(VOITURE, 1.6)
    T["voiture"] = np.c_[P, hauteur(P, 0.7)]
    for nom, e in PASSANTS.items():
        P = regulier(chemin(e), 0.5)
        T[nom] = np.c_[P, hauteur(P, 0.15)]
    return T


def extras() -> dict:
    """Pour vie.glb, dans le repère du site : x = X, y = Z, z = -Y."""
    return dict(pas=PAS, **{k: [round(float(v), 3) for x, y, z in P for v in (x, z, -y)] for k, P in trajets().items()})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--image", type=Path)
    a = a.parse_args()
    T = trajets()
    Z, route, obst = carte()
    d = distance_transform_edt(~obst) / PX
    m, ou = marge_voiture(T["voiture"][:, :2])
    print(f"voiture : {len(T['voiture']) * PAS:.0f} m, marge la plus faible {m:.2f} m en {np.round(ou, 1)}")
    for nom in PASSANTS:
        q = vers_image(T[nom][:, :2]).astype(int)
        v = d[q[:, 1], q[:, 0]]
        print(f"{nom} : {len(T[nom]) * PAS:.0f} m, axe à {v.min():.2f} m d'un obstacle en {np.round(T[nom][v.argmin()], 1)}, sur la chaussée {route[q[:, 1], q[:, 0]].sum() * PAS:.1f} m, dénivelé {np.ptp(T[nom][:, 2]):.2f} m")
    if a.image:
        I = np.full((H, W, 3), 40, "u1")
        I[~np.isnan(Z)] = (120, 150, 175)
        I[route] = (90, 90, 90)
        I[obst] = (40, 40, 210)
        for (nom, P), c in zip(T.items(), ((255, 200, 0), (255, 0, 255), (0, 255, 255))):
            cv2.polylines(I, [np.round(vers_image(P[:, :2])).astype("i4")], False, c, 2)
        cv2.imwrite(str(a.image), I)


if __name__ == "__main__":
    main()
