"""Reprend deux rez-de-chaussée du décor de 2026, en place dans decor.glb.

PYTHONPATH=pipeline python pipeline/rue/reprise26.py [build/rue/decor.glb]

decor.py demande les photos de rue, absentes de la copie de travail. Ici la photo déjà dans l'atlas est gardée, seul le relief change :
- 2B813333_02 : portes, bandeau et fenêtres recalés sur la photo (fiche corrigée), côtés des poteaux en béton au lieu d'une matière étirée ;
- 2B813342_05 : cinq portes de garage en relief au lieu d'une image à plat.
Ne s'applique qu'une fois : le fichier garde une marque.
"""
import io
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decor import Mur, batir  # noqa: E402
from f3 import Bati, Sac, web  # noqa: E402
from soude import ecrit, tasse  # noqa: E402
from trottoir32 import acces, lire  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MARQUE, AT = "reprise26", 4096
FACADE, GARAGES = "2B813333_02", "2B813342_05"
BOITES = ((.11, 4.21), (8.71, 12.52))  # travées reprises (u) ; de z 2,84 à 6,96
PORTES = ("#37383a", "#82878a", "#838d8e", "#8c9399", "#82878a")
JOUE = .12


class Toile:
    """Atlas déjà peint : la photo du mur en haut à gauche, et ses pastilles unies les plus proches."""
    n = AT

    def __init__(self, im, taches):
        self.L = {FACADE: (0, 0, 886, 1904), "lames": (0, 0, 9, 9)}  # lames : étages seulement, jetés
        self.t = np.array(taches)
        self.c = np.array([im[y, x] for x, y in taches], "f8")

    def uv(self, nom, px=70):
        x, y, w, h = self.L[nom]
        return lambda u, v: ((x + min(max(u * px, 1.5), w - 1.5)) / AT, (y + min(max(v * px, 1.5), h - 1.5)) / AT)

    def uni(self, c):
        k = np.abs(self.c - [int(c[i:i + 2], 16) for i in (1, 3, 5)]).sum(1).argmin()
        p = tuple(self.t[k] / AT)
        return lambda *_: p


def beton(u, z):
    """Poutre de béton du 2B813333_02, seule matière nette du même gris : 3,6 m sur 40 cm, en miroir."""
    m = lambda x, L: L - abs((x % (2 * L)) - L)
    return (70 * (.2 + m(u, 3.6))) / AT, (1886.5 - 70 * (7.05 + m(z, .4))) / AT


def garages(B, T, m):
    """Mur découpé autour des portes, tableaux, cadres et panneaux à rainures."""
    L, z0, z1 = m.pl.L, m.z0, m.z1

    def pan(p, q, x=.0, y=.0):
        """Rectangle de béton (u0, z0)-(u1, z1), coupé là où la matière se retourne."""
        us = np.unique(np.r_[p[0], np.arange(math.ceil(p[0] / 3.6), q[0] / 3.6) * 3.6, q[0]])
        zs = np.unique(np.r_[p[1], np.arange(math.ceil(p[1] / .4), q[1] / .4) * .4, q[1]])
        e = 1e-6
        for a, b in zip(us[:-1], us[1:]):
            for c, d in zip(zs[:-1], zs[1:]):
                if b - a > 1e-3 and d - c > 1e-3:
                    B.q("mur", [(a, c, 0), (b, c, 0), (b, d, 0), (a, d, 0)], [beton(a + e, c + e), beton(b - e, c + e), beton(b - e, d - e), beton(a + e, d - e)])

    P = sorted((o["u"] - o["w"] / 2, o["u"] + o["w"] / 2, o["z"], o["z"] + o["h"]) for o in m.f["openings"])
    haut, u = max(p[3] for p in P), 0
    pan((0, haut), (L, z1))
    for a, b, c, e in P:
        pan((u, z0), (a, haut))
        pan((a, z0), (b, c))
        u = b
    pan((u, z0), (L, haut))
    fer = T.uni("#64676c")
    for (a, b, c, e), coul in zip(P, PORTES):
        C, d = T.uni(coul), -.16
        # tableaux et seuil, matière du béton
        for g, t in (([(a, c, 0), (a, c, d), (a, e, d), (a, e, 0)][::-1], [(c, 0), (c, .16), (e, .16), (e, 0)][::-1]), ([(b, c, 0), (b, c, d), (b, e, d), (b, e, 0)], [(c, 0), (c, .16), (e, .16), (e, 0)]),
                     ([(a, e, 0), (b, e, 0), (b, e, d), (a, e, d)][::-1], [(0, 0), (b - a, 0), (b - a, .16), (0, .16)][::-1]), ([(a, c, 0), (b, c, 0), (b, c, d), (a, c, d)], [(0, 0), (b - a, 0), (b - a, .16), (0, .16)])):
            B.q("mur", g, [beton(*q) for q in t])
        for g in ((a, a + .05, c, e, d, d + .05), (b - .05, b, c, e, d, d + .05), (a + .05, b - .05, e - .05, e, d, d + .05)):
            B.boite("peint", *g, fer, faces="fgdb")
        p, q, s, h = a + .05, b - .05, c + .03, e - .05
        B.boite("peint", p, q, c, s, d, d + .02, T.uni("#353736"), faces="fh")
        n = round((h - s) / .11)
        y = np.linspace(s, h, n + 1)
        for i in range(n):  # panneau, puis rainure en V : 9 mm de haut, 8 mm de creux
            z, k = y[i], y[i + 1]
            for (za, da), (zb, db) in (((z + .0045, d + .02), (k - .0045, d + .02)), ((k - .0045, d + .02), (k, d + .012)), ((z, d + .012), (z + .0045, d + .02))):
                B.q("peint", [(p, za, da), (q, za, da), (q, zb, db), (p, zb, db)], [C()] * 4)
        x = (p + q) / 2
        B.boite("peint", x - .06, x + .06, c + .78, c + .82, d + .02, d + .055, T.uni("#353736"), faces="fgdhb")


def main():
    f = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "build/rue/decor.glb")
    g, B = lire(f)
    if MARQUE in g["asset"].get("extras", {}):
        print("déjà fait")
        return
    nm = [m["name"] for m in g["materials"]]
    Q = {nm[q["material"]]: (x, q) for x in g["meshes"] for q in x["primitives"] if nm[q["material"]] in ("decor_mur", "decor_peint")}
    i = g["images"][g["textures"][g["materials"][nm.index("decor_mur")]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    v = g["bufferViews"][i["bufferView"]]
    im = np.asarray(Image.open(io.BytesIO(B[v.get("byteOffset", 0):][:v["byteLength"]])).convert("RGB"))
    uv = acces(g, B, Q["decor_peint"][1]["attributes"]["TEXCOORD_0"]) * AT
    n, k = np.unique(uv.round(), axis=0, return_counts=True)
    T = Toile(im, [(int(a), int(b)) for (a, b), c in zip(n, k) if b > 3900 and c > 20])

    # façade : tout le mur est rebâti, seules les deux travées servent
    m = Mur(FACADE)
    sac = Sac()
    batir(m, T, sac)
    A = m.pl
    uzd = lambda X: ((X[..., :2] - A.a) @ A.t, X[..., 2], (X[..., :2] - A.a) @ A.n)

    def dans(X):
        u, z, d = uzd(X)
        return np.any([(u > a) & (u < b) for a, b in BOITES], 0) & (z > 2.84) & (z < 6.96) & (np.abs(d) < .75)
    neuf = {}
    for c in Q:
        p, t, n = (np.concatenate(x) for x in zip(*sac.g[c]))
        ok = dans(p.mean(1))
        p, t, n = p[ok], t[ok], n[ok]
        if c == "decor_mur":  # côtés profonds : béton de la poutre, sinon 12 cm de photo s'étirent sur 60
            u, z, d = uzd(p)
            haut = d.max(1) - d.min(1)
            for j in np.flatnonzero((haut > JOUE + .02) & (np.abs(n[:, 0, :2] @ A.n) < .1)):
                cote = np.ptp(u[j]) < 1e-3
                t[j] = [beton((z[j, k] - 2.85) if cote else u[j, k] - .2, -d[j, k] * .66) for k in range(3)]
        neuf[c] = [(p, t, n)]

    # garages
    mg = Mur(GARAGES)
    mg.z0 += .25
    sg = Sac()
    garages(Bati(sg, mg.pl, {}, "decor_"), T, mg)
    G = mg.pl

    def plat(X):  # le grand panneau d'origine, et lui seul
        u, z, d = (X[..., :2] - G.a) @ G.t, X[..., 2], (X[..., :2] - G.a) @ G.n
        return ((np.abs(d) < .02) & (u > -.05) & (u < G.L + .05) & (z > 2.6) & (z < 5.98)).all(-1)
    for c in Q:
        neuf[c] += sg.g.get(c, [])

    B = bytearray(B)

    def vue(a, cible):
        B.extend(b"\0" * (-len(B) % 4))
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=cible))
        B.extend(np.ascontiguousarray(a).tobytes())
        return len(g["bufferViews"]) - 1

    def ajoute(a, cible=34962, **k):
        g["accessors"].append(dict(bufferView=vue(a, cible), componentType=5126 if cible == 34962 else 5125, count=len(a), type="SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}", **k))
        return len(g["accessors"]) - 1
    for c, (x, q) in Q.items():
        a = q["attributes"]
        P, N, U, F = (acces(g, B, j) for j in (a["POSITION"], a["NORMAL"], a["TEXCOORD_0"], q["indices"]))
        F = F.reshape(-1, 3).astype("i8")
        X = P[F][..., [0, 2, 1]] * [1, -1, 1]
        ote = dans(X.mean(1)) | (plat(X) if c == "decor_mur" else False)
        p, t, n = (np.concatenate(y) for y in zip(*neuf[c]))
        V = np.r_[np.c_[P, N, U][F[~ote].ravel()], np.c_[web(p).reshape(-1, 3), web(n).reshape(-1, 3), t.reshape(-1, 2)]].astype("f4")
        V, inv = np.unique(V.round(6), axis=0, return_inverse=True)
        print(c, len(F), "triangles,", ote.sum(), "ôtés,", len(p), "posés")
        q["attributes"] = dict(POSITION=ajoute(V[:, :3], min=V[:, :3].min(0).tolist(), max=V[:, :3].max(0).tolist()), NORMAL=ajoute(V[:, 3:6]), TEXCOORD_0=ajoute(V[:, 6:]))
        q["indices"] = ajoute(inv.ravel().astype("<u4"), 34963)

    # vitres : un nœud par vantail
    W = lambda v: np.array([v[0], -v[2], v[1]])
    milieu = lambda x: W(np.array(x["matrix"]).reshape(4, 4)[:, :3].T @ [.5, .5, 0, 1])
    vieux = [i for i, x in enumerate(g["nodes"]) if x["name"].startswith("verre_decor") and dans(milieu(x))]
    maille = next(x["mesh"] for x in g["nodes"] if x["name"].startswith("verre_decor_") and "voile" not in x["name"])
    neufs = []
    for nom, o, x, y, e in sac.vitres:
        if dans(o + (x + y) / 2):
            o, x, y = web(o), web(x), web(y)
            z = np.cross(x, y)
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z / np.linalg.norm(z), o
            neufs.append(dict(name=f"verre_decor_r{len(neufs):02d}", mesh=maille, matrix=M.T.ravel().round(6).tolist(), extras=e))
    print("vitres :", len(vieux), "ôtées,", len(neufs), "posées")
    g["nodes"] = [x for i, x in enumerate(g["nodes"]) if i not in vieux] + neufs
    g["scenes"][0]["nodes"] = list(range(len(g["nodes"])))
    B = tasse(g, B)
    g["asset"]["extras"] = {**g["asset"].get("extras", {}), MARQUE: True}
    ecrit(f, g, B)


if __name__ == "__main__":
    main()
