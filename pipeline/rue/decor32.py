"""Lot DECOR de 1932 : immeubles autour de la zone de marche, lointains, sol au-delà du lot sol, arbres.

    PYTHONPATH=pipeline:blender python pipeline/rue/decor32.py [--ilots] [--tri]

Géométrie : îlots de la première version (pipeline/assemble.py, année 1932), gardés en cache dans data/work/1932/decor/cache.
Seules restent les faces vues de la zone de marche. Matières refaites : enduits cuits par mur, textures scannées ailleurs.
Sortie : build/rue-1932/decor.glb. `--ilots` refait le cache, `--tri` refait le choix des faces.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "blender"), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from config import ROOT, WORK  # noqa: E402

cv2.setNumThreads(2)
TMP = WORK / "1932" / "decor"
CACHE = TMP / "cache"
OUT = ROOT / "build" / "rue-1932" / "decor.glb"
RUE = TMP / "decor_rue.glb"
# Niveaux de détail utiles par îlot.
ILOTS = dict(B099=(0, 1, 2), B106=(0, 1, 2), B114=(0, 1, 2), B092=(1, 2), B105=(0, 1, 2), B100=(0, 1, 2), B115=(1, 2), B091=(2,), B093=(2,), B098=(2,), B101=(2,), B070=(2,),
             B071=(2,), B072=(2,), B080=(2,), B090=(2,), B112=(2,), B113=(1, 2), B121=(2,), B126=(2,))
AUTRES = {"2B813064", "2B813072", "H0003", "H0050", "H0051", "H0052", "H0053"}  # lots F1, F2, F3 : ils cachent, sans être écrits
ZONE = (40, 88, 80, 158)
PORTEE = 600  # m : îlots lointains, tous réels, choisis par lancer de rayons


def ilots():
    """Met en cache la géométrie de 1932 de chaque îlot."""
    import assemble as A

    CACHE.mkdir(parents=True, exist_ok=True)
    for b, niveaux in ILOTS.items():
        for l in niveaux:
            if (CACHE / f"{b}_{l}.npz").exists() and "--ilots" not in sys.argv:
                continue
            m, t = A.compose(b, "1932", l, ground=False)
            r = A.clean(m.arrays(), b)
            r["M"] = np.array(r["M"]).astype("U24")
            np.savez(CACHE / f"{b}_{l}.npz", ids=np.array([x["id"] if x else "" for x in t]), **r)
            print(b, l, len(r["P"]), flush=True)


def couvert(sh):
    """Vrai si une dalle LiDAR téléchargée, ou un relevé déjà en cache, couvre ce bâtiment."""
    from config import ORIGIN, RAW

    if list((WORK / "roofs").glob(f"{sh['id']}_*.pkl")):
        return True
    x, y = sh["v"][:, 0].mean() + ORIGIN[0], sh["v"][:, 1].mean() + ORIGIN[1]
    return any(a <= x < a + 500 and b <= y < b + 500 for a, b in (map(int, f.name.split(".")[0].split("_")) for f in (RAW / "lidar2025").glob("*.copc.laz")))


def ilots_loin():
    """Cache des îlots lointains (détail 2) présents en 1932 à moins de PORTEE m de la zone."""
    import assemble as A
    import shell
    from shapely.geometry import Polygon, box

    import krut.roof as T
    import shapely.ops as O

    # Hors des dalles LiDAR téléchargées (B094), le toit vient de la maquette ; rien n'est écrit dans le cache commun des toits.
    if not hasattr(T, "fit_d32"):
        T.fit_d32 = T.fit
        T.fit = lambda sh, lidar=True, cache=True: T.fit_d32(sh, lidar and couvert(sh), cache)
    if not hasattr(O, "union_d32"):  # profils de voisins croisés (2B822536) : polygones remis en ordre avant l'union
        O.union_d32 = O.unary_union
        O.unary_union = lambda g: O.union_d32([q if q.is_valid else q.buffer(0) for q in ([g] if isinstance(g, O.BaseGeometry) else list(g))])
    z, t, L = box(*ZONE), shell.table(), []
    for b in sorted(t.block.dropna().unique()):
        if b in ILOTS or (CACHE / f"{b}_2.npz").exists() or b in ECHECS:
            continue
        G = [(t.geometry[i] if i in t.index else Polygon(s["mass"]["footprint"])).distance(z) for i, _, s in A.present(b, 1932)]
        if G and min(G) < PORTEE:
            L.append((min(G), b))
    for _, b in sorted(L):
        try:
            m, tb = A.compose(b, "1932", 2, ground=False)
            r = A.clean(m.arrays(), b)
        except Exception as e:  # un îlot impossible à monter ne bloque pas les autres
            print(b, "ÉCHEC", repr(e)[:160], flush=True)
            continue
        r["M"] = np.array(r["M"]).astype("U24")
        np.savez(CACHE / f"{b}_2.npz", ids=np.array([x["id"] if x else "" for x in tb]), **{k: r[k] for k in r if k not in ("UV", "LM", "N")})
        print(b, len(r["P"]), flush=True)


YEUX = [(45, 142), (57, 127), (61, 117), (65, 103), (69, 92), (50, 152), (70, 89), (45, 143), (48, 131)]  # points de contrôle
ECHECS = set()  # îlots à passer ; B094 passe depuis le nettoyage des profils et le toit sans LiDAR


def reperes(P):
    """Normales et coordonnées de matière en mètres, pour les caches qui ne les ont pas."""
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    h = np.stack([-n[:, 1], n[:, 0], 0 * n[:, 0]], 1)
    l = np.linalg.norm(h, axis=1)
    h = np.where(l[:, None] > .02, h / np.maximum(l, 1e-9)[:, None], [1.0, 0, 0])
    v = np.cross(n, h)
    return np.repeat(n[:, None], 3, 1), np.stack([np.einsum("ijk,ik->ij", P, h), np.einsum("ijk,ik->ij", P, v)], -1)


def scene_loin():
    R = {k: [] for k in ("P", "N", "UV", "C", "M", "B")}
    for f in sorted(CACHE.glob("*_2.npz")):
        if f.name[:-6] in ILOTS:
            continue
        d = np.load(f)
        P = d["P"].astype("f8")
        n, uv = reperes(P)
        for c, x in dict(P=P, N=n, UV=uv, C=d["C"] if "C" in d else np.repeat(d["T"][:, None], 3, 1), M=d["M"], B=d["ids"][d["B"]]).items():
            R[c].append(x)
    return {k: np.concatenate(v) for k, v in R.items()}


def trier_loin(S, V):
    """Faces lointaines touchées par un balayage fin de l'horizon, avec leurs voisines tournées vers la rue."""
    import multiprocessing as mp

    import bpy  # noqa: F401
    from mathutils import Vector
    from scipy.spatial import cKDTree

    Lo = scene_loin()
    P = np.concatenate([S["P"].astype("f8"), Lo["P"]])
    n0, A = len(S["P"]), arbre(P)
    E = np.array([*V, *[(x, y, 4.7) for x, y in YEUX]])

    def rayons(T):
        T_ = set()
        for o in T:
            o = Vector(o)
            for a in np.arange(0, 360, .16) + np.random.default_rng(int(o.x * 99)).uniform(0, .16):
                a = math.radians(a)
                sa, ca, e = math.sin(a), math.cos(a), -1.0
                while e < 24:
                    b = math.radians(e)
                    r = A.ray_cast(o, Vector((sa * math.cos(b), ca * math.cos(b), math.sin(b))))[2]
                    if r is None and e > 6:  # plus bas, un vide sous un bâtiment lointain (le sol n'est pas là) n'arrête rien
                        break
                    if r is not None and r >= n0:
                        T_.add(r - n0)
                    e += .2 if e < 9 else .5
        return T_
    ctx = mp.get_context("fork")
    tubes = [ctx.Pipe(False) for _ in range(2)]
    J = [ctx.Process(target=lambda t, l: t.send(rayons(l)), args=(t[1], E[i::2])) for i, t in enumerate(tubes)]
    for p in J:
        p.start()
    T = np.array(sorted(set().union(*[t[0].recv() for t in tubes])))
    for p in J:
        p.join()
    Q, n, B = Lo["P"], Lo["N"][:, 0], Lo["B"]
    c = Q.mean(1)
    face = np.einsum("ij,ij->i", n, np.array([58, 122, 5]) - c) > 0
    k = np.zeros(len(Q), bool)
    k[T] = True
    _, num = np.unique(B, return_inverse=True)
    arb = cKDTree(np.c_[c[T], num[T] * 1e4])
    d, _ = arb.query(np.c_[c, num * 1e4], distance_upper_bound=1.7)
    print("lointain :", len(Q), "faces,", len(T), "touchées,", end=" ")
    k |= np.isfinite(d) & face
    # le toit et les murs d'une maison touchée restent entiers, sinon la silhouette est dentelée
    gros = (np.linalg.norm(np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), axis=1) > .8) & (Lo["M"] != "verre")
    nb = np.bincount(num[T], minlength=num.max() + 1)
    k |= gros & (nb[num] > 0)
    t = np.zeros(len(k), bool)
    t[T] = ~face[T]
    R = {x: Lo[x][k] for x in Lo}
    for x in ("P", "UV"):
        R[x][t[k]] = R[x][t[k]][:, ::-1]
    R["N"][t[k]] *= -1
    print(k.sum(), "gardées,", len(set(B[k])), "bâtiments", flush=True)
    return R


def niveau(d, ls):
    k = 0 if d < 9 else 1 if d < 60 else 2
    return min(ls, key=lambda l: (abs(l - k), l))


def scene():
    """Réunit les îlots, chaque bâtiment au niveau de détail de sa distance à la zone."""
    from shapely.geometry import MultiPoint, box

    z, R = box(*ZONE), {k: [] for k in ("P", "N", "UV", "C", "M", "B")}
    for b, ls in ILOTS.items():
        D = {l: dict(np.load(CACHE / f"{b}_{l}.npz")) for l in ls}
        for d in D.values():
            d["nom"] = d["ids"][d["B"]]
            d.setdefault("C", np.repeat(d["T"][:, None], 3, 1))
        for i in sorted(set(D[ls[-1]]["nom"])):
            p = D[ls[-1]]["P"][D[ls[-1]]["nom"] == i][:, :, :2].reshape(-1, 2)
            dist = MultiPoint(p).convex_hull.distance(z)
            l = niveau(dist, ls)
            if i in AUTRES:
                l = 1
            d = D[l]
            k = d["nom"] == i
            for c in ("P", "N", "UV", "C", "M"):
                R[c].append(d[c][k])
            R["B"].append(np.full(k.sum(), i))
    return {k: np.concatenate(v) for k, v in R.items()}


ENTIERS = {"2B812763", "2B813335"}  # clocher vu creux vers l'azimut 315, maison aux morceaux flottants : toutes leurs faces


PIERRE, BRIQUE, NOIR = (.60, .54, .46), (.482, .424, .373), (.13, .12, .11)


def detail_tour(e, o, Q, C):
    """Relief de la tour (photo madeleine-1912) : noyau sombre fermé, coursive et garde-corps, bandeau, corniche, cadres et abat-sons."""
    def boite(a, d, n, u0, u1, v0, v1, r0, r1, c, bas=True):
        p = lambda u, v, r: np.r_[a + d * u + n * r, v]
        F = [([p(u0, v0, r1), p(u1, v0, r1), p(u1, v1, r1), p(u0, v1, r1)], n), ([p(u0, v0, r0), p(u0, v0, r1), p(u0, v1, r1), p(u0, v1, r0)], -d),
             ([p(u1, v0, r0), p(u1, v0, r1), p(u1, v1, r1), p(u1, v1, r0)], d), ([p(u0, v1, r0), p(u1, v1, r0), p(u1, v1, r1), p(u0, v1, r1)], np.array([0, 0, 1.0]))]
        if bas:
            F.append(([p(u0, v0, r0), p(u1, v0, r0), p(u1, v0, r1), p(u0, v0, r1)], np.array([0, 0, -1.0])))
        for f in F:
            Q.append(f), C.append(c)
    for w in e["facades"]:
        a, b = np.array(w["a"][:2], "f8"), np.array(w["b"][:2], "f8")
        if w["z1"] < 32 or math.dist((a + b) / 2, o) > 6:
            continue
        L = math.dist(a, b)
        d = (b - a) / L
        n = np.array([d[1], -d[0]])
        n = n if n @ ((a + b) / 2 - o) > 0 else -n
        z0, z1 = max(w["z0"], 14.0), w["z1"]
        # noyau : quatre murs sombres 25 cm derrière, qui se croisent aux angles
        q = [np.r_[a + d * u - n * .25, v] for u, v in ((.1, z0), (L - .1, z0), (L - .1, z1 + .4), (.1, z1 + .4))]
        Q.append((q, n)), C.append(NOIR)
        if z1 < 33:  # fût : coursive en pierre et garde-corps
            boite(a, d, n, -.45, L + .45, z1 - .25, z1 + .12, -.3, .45, PIERRE)
            boite(a, d, n, -.40, L + .40, z1 - .55, z1 - .25, -.3, .20, tuple(.9 * x for x in PIERRE))
            boite(a, d, n, -.38, L + .38, z1 + 1.02, z1 + 1.08, .34, .40, NOIR)
            for u in np.linspace(-.36, L + .36, 9):
                boite(a, d, n, u - .025, u + .025, z1 + .12, z1 + 1.02, .35, .39, NOIR, False)
        elif z1 < 42:  # chambre des cloches : bandeau
            boite(a, d, n, -.2, L + .2, z1 - .12, z1 + .16, -.3, .20, PIERRE)
        else:  # attique : corniche à deux ressauts
            boite(a, d, n, -.18, L + .18, z1 - .30, z1 - .05, -.3, .18, PIERRE)
            boite(a, d, n, -.38, L + .38, z1 - .05, z1 + .20, -.3, .38, PIERRE)
        for t in w["openings"]:
            if t["z"] < z0:
                continue
            u0, u1, v0, v1 = t["u"] - t["w"] / 2, t["u"] + t["w"] / 2, t["z"], t["z"] + t["h"]
            k = .16 if t["h"] > 1 else .10
            boite(a, d, n, u0 - k, u0, v0, v1, -.2, .05, PIERRE), boite(a, d, n, u1, u1 + k, v0, v1, -.2, .05, PIERRE)
            boite(a, d, n, u0 - k, u1 + k, v1, v1 + k * 1.3, -.2, .07, PIERRE), boite(a, d, n, u0 - k, u1 + k, v0 - k, v0, -.2, .10, PIERRE)
            if t["h"] > 3:  # abat-sons : lames inclinées
                for v in np.arange(v0 + .12, v1 - .3, .44):
                    q = [np.r_[a + d * u - n * r, z] for u, r, z in ((u0, .02, v), (u1, .02, v), (u1, .19, v + .30), (u0, .19, v + .30))]
                    m = np.r_[n * .87, .49]
                    Q.append((q, m)), C.append((.36, .33, .29))


def souches(S):
    """Souches blanches de deux maisons entre la rue et la tour : ton de vieille brique et d'enduit sali (supposé, comme sur la photo de 1913)."""
    c = S["P"].astype("f8").mean(1)
    for b, z, ton, pts in (("2B813276", 19.0, (.44, .34, .285), ((-47.6, 167.2), (-52.6, 172.7), (-44.0, 168.8), (-50.1, 174.8))), ("2B813265", 15.8, (.46, .41, .35), ((-25.4, 158.5),))):
        for x, y in pts:
            k = (S["B"] == b) & (c[:, 2] > z) & (np.hypot(c[:, 0] - x, c[:, 1] - y) < 1.3) & np.isin(S["M"], ["brique_ancienne", "enduit_ancien"])
            S["C"][k] = np.array(ton) * (.85 + .3 * np.random.default_rng(int(abs(x * 10))).random())
    k = (S["B"] == "2B812763") & (S["M"] == "gres_taille") & (abs(c[:, 2] - 42.3) < .8)
    S["C"][k] = BRIQUE  # petits piliers d'angle de l'attique : presque blancs dans la maquette


def dos_des_baies(S):
    """Panneau sombre derrière chaque baie des nos 3b, 5 et 7 : le ciel passait entre linteau, appui, châssis et mur."""
    P, N, U = [], [], []
    for i in ("2B813073", "2B813075", "2B813079"):
        f = json.loads((ROOT / "data" / "buildings" / f"{i}.json").read_text())
        e = next(x for x in f["states"] if (x.get("from") or 0) <= 1932 < (x.get("to") or 9999))
        p = np.array([[58, 122.0]])[0]
        for w in e["facades"]:
            a, b = np.array(w["a"][:2], "f8"), np.array(w["b"][:2], "f8")
            L = math.dist(a, b)
            d = (b - a) / L
            n = np.array([d[1], -d[0]])
            c = (a + b) / 2
            n = n if n @ (S["P"][S["B"] == i].reshape(-1, 3)[:, :2].astype("f8").mean(0) - c) < 0 else -n
            if n @ (p - c) < 0:
                continue
            for t in w["openings"]:
                u0, u1 = max(.12, t["u"] - t["w"] / 2 - .9), min(L - .12, t["u"] + t["w"] / 2 + .9)
                v0, v1 = t["z"] - .35, min(t["z"] + t["h"] + .4, w["z1"] + .15)
                q = np.array([np.r_[a + d * u - n * .30, v] for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])[[0, 1, 2, 0, 2, 3]].reshape(2, 3, 3)
                if np.cross(q[0, 1] - q[0, 0], q[0, 2] - q[0, 0])[:2] @ n < 0:
                    q = q[:, ::-1]
                P.append(q), N.append(np.tile(np.r_[n, 0], (2, 3, 1))), U.append(np.full(2, i))
    P, N, U = map(np.concatenate, (P, N, U))
    t = np.stack([-N[..., 1], N[..., 0]], -1)
    for x, v in dict(P=P, N=N, UV=np.stack([(P[..., :2] * t).sum(-1), P[..., 2]], -1), C=np.full((len(P), 3, 3), .12), M=np.full(len(P), "enduit_ancien"), B=U).items():
        S[x] = np.concatenate([S[x], v.astype(S[x].dtype) if x not in ("M", "B") else v])
    print("dos des baies :", len(P), "triangles", flush=True)


def tour(S):
    """Murs pleins de la tour de Sainte-Madeleine, au-dessus de 14 m : décrits dans la fiche (plans de 1910, photo de 1912), absents des lots."""
    f = json.loads((ROOT / "data" / "buildings" / "2B812763.json").read_text())
    e = next(x for x in f["states"] if (x.get("from") or 0) <= 1932 < (x.get("to") or 9999))
    o, Q, C = np.array([-117.8, 216.1]), [], []
    for w in e["facades"]:
        a, b = np.array(w["a"][:2], "f8"), np.array(w["b"][:2], "f8")
        if w["z1"] < 32 or math.dist((a + b) / 2, o) > 6:
            continue
        L, z0, z1 = math.dist(a, b), max(w["z0"], 14.0) - .02, w["z1"] + .4
        d = (b - a) / L
        n = np.array([d[1], -d[0]])
        n = n if n @ ((a + b) / 2 - o) > 0 else -n
        T = [t for t in w["openings"] if t["z"] >= z0]
        pave = lambda u0, u1, v0, v1, r: [np.r_[a + d * u - n * r, v] for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        us = sorted({0, L, *[t["u"] + k * t["w"] / 2 for t in T for k in (-1, 1)]})
        vs = sorted({z0, z1, *[t["z"] + k * t["h"] for t in T for k in (0, 1)]})
        for u0, u1 in zip(us[:-1], us[1:]):
            for v0, v1 in zip(vs[:-1], vs[1:]):
                u, v = (u0 + u1) / 2, (v0 + v1) / 2
                if not any(abs(u - t["u"]) < t["w"] / 2 and t["z"] < v < t["z"] + t["h"] for t in T):
                    Q.append((pave(u0, u1, v0, v1, 0), n)), C.append((.482, .424, .373))
        for t in T:
            Q.append((pave(max(0, t["u"] - t["w"] / 2 - .35), min(L, t["u"] + t["w"] / 2 + .35), t["z"] - .3, t["z"] + t["h"] + .3, .2), n)), C.append((.2, .18, .16))
    detail_tour(e, o, Q, C)
    P, N, K = [], [], []
    for (q, n), c in zip(Q, C):
        i = [0, 1, 2, 0, 2, 3]
        t = np.array(q)[i].reshape(2, 3, 3)
        n = np.r_[n, np.zeros(3 - len(n))]
        if np.cross(t[0, 1] - t[0, 0], t[0, 2] - t[0, 0]) @ n < 0:
            t = t[:, ::-1]
        P.append(t), N.append(np.tile(n, (2, 3, 1))), K.append(np.tile(np.array(c), (2, 3, 1)))
    P, N, K = map(np.concatenate, (P, N, K))
    t, h = np.stack([-N[..., 1], N[..., 0]], -1), abs(N[..., 2]) > .5
    uv = np.where(h[..., None], P[..., :2], np.stack([(P[..., :2] * t).sum(-1), P[..., 2]], -1))
    for x, v in dict(P=P, N=N, UV=uv, C=K, M=np.full(len(P), "enduit_ancien"), B=np.full(len(P), "2B812763")).items():
        S[x] = np.concatenate([S[x], v.astype(S[x].dtype) if x not in ("M", "B") else v])
    return len(P)


def completer(S):
    """Rend aux maisons déjà montrées leurs grandes faces tournées vers la rue que le tri n'avait pas touchées (trous de toit, clocher creux)."""
    def cle(q):
        x = np.sort(np.round(q["P"].astype("f8") * 50).astype("i8").reshape(len(q["P"]), -1), 1)
        return [f"{b}|{v.tobytes().hex()}" for b, v in zip(q["B"], x)]
    ici, noms, nb = set(cle(S)), list(set(S["B"].tolist()) - AUTRES), 0
    for q in (scene(), scene_loin()):
        P = q["P"].astype("f8")
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        a, c = np.linalg.norm(n, axis=1) / 2, P.mean(1)
        k = (a > 1.0) & (np.einsum("ij,ij->i", n, np.array([58, 122, 5]) - c) > 0) & (distance(c) > 14) & (q["M"] != "verre")
        k = np.isin(q["B"], noms) & (k | np.isin(q["B"], list(ENTIERS)) & (a > 1e-4))
        k &= ~np.array([x in ici for x in cle(q)])
        nb += int(k.sum())
        for x in ("P", "N", "UV", "C", "M", "B"):
            S[x] = np.concatenate([S[x], q[x][k].astype(S[x].dtype) if x not in ("M", "B") else q[x][k]])
    # Pignon sud du 2B813072, au-dessus de l'atelier : absent des lots, d'où un rectangle noir. Enduit nu supposé.
    A, B, F, m = np.array([63.01, 129.23]), np.array([71.67, 132.34]), np.array([66.54, 130.50]), np.array([.338, -.941])
    p = [np.r_[u + m * .04, z] for u, z in ((A, 9.5), (B, 9.5), (B, 19.75), (F, 23.15), (A, 18.35))]
    T = np.array([[p[0], p[i], p[i + 1]] for i in (1, 2, 3)])
    if np.cross(T[0, 1] - T[0, 0], T[0, 2] - T[0, 0])[:2] @ m < 0:
        T = T[:, ::-1]
    uv = np.stack([T[..., :2] @ np.array([-m[1], m[0]]), T[..., 2]], -1)
    for x, v in dict(P=T, N=np.tile(np.r_[m, 0], (3, 3, 1)), UV=uv, C=np.tile(np.array([.612, .565, .502]), (3, 3, 1)), M=np.full(3, "enduit_ancien"), B=np.full(3, "2B813072")).items():
        S[x] = np.concatenate([S[x], v.astype(S[x].dtype) if x not in ("M", "B") else v])
    # Peau d'enduit sale, 4 cm devant le haut trop lisse du pignon rose de f1 (même contour) : usure supposée.
    A, F, B, m = np.array([59.34, 139.53]), np.array([62.75, 140.75]), np.array([65.46, 141.72]), np.array([.338, -.941])
    p = [np.r_[u + m * .04, z] for u, z in ((A, 12.0), (B, 12.0), (B, 22.84), (F, 25.54), (np.array([59.55, 139.6]), 22.12), (A, 21.91))]
    T = np.array([[p[0], p[i], p[i + 1]] for i in (1, 2, 3, 4)])
    if np.cross(T[0, 1] - T[0, 0], T[0, 2] - T[0, 0])[:2] @ m < 0:
        T = T[:, ::-1]
    uv = np.stack([T[..., :2] @ np.array([-m[1], m[0]]), T[..., 2]], -1)
    for x, v in dict(P=T, N=np.tile(np.r_[m, 0], (4, 3, 1)), UV=uv, C=np.tile(np.array([.655, .575, .525]), (4, 3, 1)), M=np.full(4, "enduit_ancien"), B=np.full(4, "ROSE")).items():
        S[x] = np.concatenate([S[x], v.astype(S[x].dtype) if x not in ("M", "B") else v])
    nt = tour(S)
    print("complété :", nb, "faces, deux pignons et", nt, "triangles de la tour", flush=True)
    return S


def arbre(P):
    import bpy  # noqa: F401  (fournit mathutils)
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(P.reshape(-1, 3).tolist(), np.arange(len(P) * 3).reshape(-1, 3).tolist())


def marche(A):
    """Points de vue : l'espace libre atteint de proche en proche depuis la rue, un tous les 4,5 m."""
    import bpy  # noqa: F401
    from mathutils import Vector

    vu, f, z = {(57, 127)}, deque([(57, 127)]), 4.7
    while f:
        x, y = f.popleft()
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (x + a, y + b)
            if q in vu or not (ZONE[0] <= q[0] <= ZONE[2] and ZONE[1] <= q[1] <= ZONE[3]):
                continue
            if any(A.ray_cast(Vector((x, y, h)), Vector((a, b, 0)), 1.35)[0] for h in (3.6, 4.7)):
                continue
            vu.add(q)
            f.append(q)
    G, L = [], sorted(vu)
    r = np.random.default_rng(3)
    r.shuffle(L)
    for q in L:
        if all(math.dist(q, p) > 4.5 for p in G):
            G.append(tuple(map(int, q)))
    print("points de vue :", len(vu), "m2,", len(G))
    G += [q for q in YEUX if q in vu]
    return np.array([(x, y, z) for x, y in G], "f8")


def trier(neuf):
    """Faces vues d'au moins un point de la zone ; une face vue seulement par son dos est retournée."""
    f = TMP / "tri.npz"
    if f.exists() and not neuf:
        return dict(np.load(f))
    import bpy  # noqa: F401
    from mathutils import Vector

    S = scene()
    P = S["P"].astype("f8")
    A = arbre(P)
    V = marche(A)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    s = np.linalg.norm(n, axis=1)
    n /= np.maximum(s, 1e-12)[:, None]
    E = V[np.argsort(np.linalg.norm(V[:, :2] - [57, 127], axis=1))]
    mienne = ~np.isin(S["B"], list(AUTRES)) & (s > 1e-7)

    def lance(liste, points, vues):
        """Pour chaque face : (face vue, dos vu) depuis `vues` points au plus."""
        R = np.zeros((len(liste), 2), bool)
        for j, i in enumerate(liste):
            q, r = points(i), np.random.default_rng(int(i))
            for v in range(2):
                m = n[i] * (1 - 2 * v)
                if v and R[j, 0]:
                    break
                for c in q:
                    d = E - c
                    d = d[d @ m > .015 * np.linalg.norm(d, axis=1)]
                    if len(d) > vues:
                        d = d[r.permutation(len(d))[:vues]]
                    o = Vector(c + m * .004)
                    for e in d:
                        L = float(np.linalg.norm(e))
                        if A.ray_cast(o, Vector(e / L), L)[0] is None:
                            R[j, v] = True
                            break
                    if R[j, v]:
                        break
        return R

    def deux(liste, points, vues):
        """Même calcul sur deux processus."""
        import multiprocessing as mp

        ctx, L = mp.get_context("fork"), [liste[::2], liste[1::2]]
        tubes = [ctx.Pipe(False) for _ in L]
        J = [ctx.Process(target=lambda t, l: t.send(lance(l, points, vues)), args=(t[1], l)) for t, l in zip(tubes, L)]
        for p in J:
            p.start()
        R = np.zeros((len(liste), 2), bool)
        for q, t in enumerate(tubes):
            R[q::2] = t[0].recv()
        for p in J:
            p.join()
        return R

    T1 = np.array([[1, 1, 1], [2.4, .3, .3], [.3, 2.4, .3], [.3, .3, 2.4]]) / 3

    def un(i):
        q = P[i].mean(0)[None] if s[i] < .3 else T1 @ P[i]
        return q if s[i] < 12 else np.vstack([q, np.random.default_rng(int(i)).dirichlet((1, 1, 1), 16) @ P[i]])

    vu = np.zeros((len(P), 2), bool)
    i = np.where(mienne)[0]
    vu[i] = deux(i, un, 40)
    # second passage, serré : grandes faces, et voisines d'une face gardée (bandes sous les toits, autour des volets)
    k = vu.any(1)
    print("premier passage :", k.sum(), flush=True)
    cle = np.unique(np.round(P.reshape(-1, 3) * 100).astype("i8"), axis=0, return_inverse=True)[1].reshape(-1, 3)
    vus = np.zeros(cle.max() + 1, bool)
    vus[cle[k]] = True
    i = np.where(mienne & ~k & ((s > 3) | vus[cle].any(1) & (s > .006)))[0]
    print("à revoir :", len(i), flush=True)
    vu[i] = deux(i, lambda i: np.vstack([np.eye(3) * .94 + .02, np.random.default_rng(int(i)).dirichlet((.8, .8, .8), int(np.clip(s[i] * 40, 5, 36)))]) @ P[i], 14)
    face, dos = vu.T
    k = face | dos
    R = {c: S[c][k] for c in S}
    t = (dos & ~face)[k]
    for c in ("P", "N", "UV", "C"):
        R[c][t] = R[c][t][:, ::-1]
    R["N"] = np.where((np.einsum("ijk,ik->ij", R["N"], np.where(t[:, None], -n[k], n[k])) < 0)[..., None], -R["N"], R["N"])
    L = trier_loin(S, V)
    R = {c: np.concatenate([R[c], L[c].astype(R[c].dtype) if c != "M" and c != "B" else L[c]]) for c in R}
    R["V"] = V
    print("faces :", len(P), "->", k.sum(), "dont retournées", t.sum())
    np.savez(f, **R)
    return R


# ---------------------------------------------------------------- matières

TEX = ROOT / "assets" / "textures"
TAILLE = {k: v.get("size") for k, v in json.loads((ROOT / "data" / "materials.json").read_text())["materials"].items()}
N = 4096  # atlas des enduits
ENDUIT = {"enduit_ancien", "enduit_lisse", "enduit_vieux", "enduit_gratte", "enduit_torchis", "enduit_tombe", "torchis", "beton", "carrelage"}
# Matière de la première version -> (matière du lot, texture, côté en px, relief, rugosité, métal)
CARREAUX = {
    "d32_enduit": ("enduit_ancien", 512, .7, .93, 0), "d32_gres": ("gres_taille", 1024, .9, .9, 0), "d32_brique": ("brique_ancienne", 1024, .9, .93, 0),
    "d32_tuile_ancienne": ("tuile_ancienne", 1024, 1.0, .88, 0), "d32_tuile_mecanique": ("tuile_mecanique", 512, 1.0, .85, 0), "d32_tuile_plate": ("tuile_plate", 1024, 1.0, .88, 0),
    "d32_ardoise": ("ardoise", 512, .8, .7, 0), "d32_zinc": ("zinc", 512, 0, .55, .25), "d32_bois_peint": ("bois_ecaille", 512, .6, .72, 0),
    "d32_bois_brut": ("bardage_bois", 512, .8, .88, 0), "d32_sol": ("pave_gres_roule", 1024, .8, .92, 0),
}
VERS = {"gravier": "d32_zinc", "cuivre": "d32_zinc", "bac_acier": "d32_zinc", **{k: "d32_enduit" for k in ENDUIT}, "gres_taille": "d32_gres", "gres_moellon": "d32_gres", "pierre_claire": "d32_gres", "dalle_granit": "d32_gres", "brique": "d32_brique", "brique_ancienne": "d32_brique",
        "tuile_ancienne": "d32_tuile_ancienne", "tuile_mecanique": "d32_tuile_mecanique", "tuile_plate": "d32_tuile_plate", "ardoise": "d32_ardoise", "zinc": "d32_zinc", "bitume": "d32_zinc",
        "bois_peint": "d32_bois_peint", "enseigne": "d32_bois_peint", "bois_ecaille": "d32_bois_peint", "bardage_bois": "d32_bois_brut", "bois_colombage": "d32_bois_brut", "bois_brut": "d32_bois_brut",
        "planche_noircie": "d32_bois_brut", "fer_forge": "d32_fer", "metal": "d32_fer", "metal_peint": "d32_fer", "tissu": "d32_toile"}
# Maisons vieilles ou négligées d'après les photos de 1930 à 1942 : part d'enduit tombé.
USURE = {"2B813075": .10, "2B813079": .04, "2B813073": .06, "H0009": .07, "H0010": .10, "H0054": .10, "2B811561": .05, "2B813042": .05, "2B812809": .03, "2B813065": .04, "2B813336": .03, "2B813072": .04, "ROSE": .05}
TON = {"2B812809": "#a59c8a"}  # immeuble de 1930 : crème passé, supposé
TEINTES = ["#c9bfa8", "#b9a684", "#c4b49a", "#a89e8e", "#b8a58f", "#bba38c", "#9f9a90", "#c2ae8a", "#ad9d86", "#b5a9a0"]  # enduits passés des maisons sans photo : supposé


def hache(b, m, k=0):
    """Tirage stable par maison."""
    import zlib

    return zlib.crc32(f"{b}/{k}".encode()) % m


NEUFS = {"2B813334", "2B813335"}  # finis en 1932 : ni suie ni plaque tombée


def hexa(h):
    return lin(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255)


def lin(x):
    x = np.asarray(x, "f4")
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype("f4")


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def jpg(im, q=86):
    return cv2.imencode(".jpg", np.clip(im[..., ::-1] * 255 + .5, 0, 255).astype("u1"), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def scan(nom, px, quoi="albedo"):
    return cv2.resize(cv2.imread(str(TEX / f"{nom}_{quoi}.jpg")), (px, px), interpolation=cv2.INTER_AREA)[..., ::-1].astype("f4") / 255


def neutre(nom, px, couleur=.45):
    """Texture scannée ramenée à une moyenne grise : la teinte vient de la maison. Rend l'image et sa moyenne."""
    a = lin(scan(nom, px))
    a = a / a.mean((0, 1))
    g = a.mean(-1, keepdims=True)
    a = g + (a - g) * couleur
    k = min(.6, 1 / float(np.percentile(a, 99.3)))
    return np.clip(a * k, 0, 1), k


def bruit(r, h, w, s):
    """Bruit lisse d'écart type 1, taille s en px (petite grille agrandie)."""
    f = max(1.0, s / 2)
    a, b = int(h / f) + 6, int(w / f) + 6
    g = cv2.GaussianBlur(r.normal(0, 1, (a, b)).astype("f4"), (0, 0), 2 if s > 2 else max(.4, s))
    g = (g - g.mean()) / max(float(g.std()), 1e-6)
    return cv2.resize(g, (int(b * f), int(a * f)), interpolation=cv2.INTER_CUBIC)[2:h + 2, 2:w + 2]


def distance(P):
    """Distance au rectangle de la zone de marche."""
    x, y = P[..., 0], P[..., 1]
    return np.hypot(np.maximum(np.maximum(ZONE[0] - x, x - ZONE[2]), 0), np.maximum(np.maximum(ZONE[1] - y, y - ZONE[3]), 0))


def plans(P, n, a, B, ecart=.22):
    """Range chaque triangle debout dans un plan de mur de sa maison ; rend le numéro du plan et la liste (normale, décalage)."""
    L, par, num = [], {}, np.zeros(len(P), int)
    c = P.mean(1)
    for i in np.argsort(-a):
        h = n[i, :2] / np.linalg.norm(n[i, :2])
        d = float(h @ c[i, :2])
        for k in par.setdefault(B[i], []):
            if L[k][0] @ h > .9985 and abs(L[k][0] @ c[i, :2] - L[k][1]) < ecart:
                num[i] = k
                break
        else:
            par[B[i]].append(len(L))
            num[i] = len(L)
            L.append((h, d))
    return num, L


RELIEF = 100  # m : en deçà, encadrements, appuis, volets et corniches en volume ; au-delà, peints


def ton_pierre(b):
    return (hexa(["#a3968a", "#b3a692", "#988c7e"][hache(b, 3, 2)]) * .95).astype("f4")


def ton_volet(b):
    """Couleur des volets d'une maison sans relevé, et s'il y en a (supposé). 2B812809 a des volets roulants (fiche)."""
    return hexa(["#5d6b58", "#6f6a5c", "#4f5f63", "#75614c", "#8a8574"][hache(b, 5, 4)]).astype("f4") * .8, hache(b, 10, 5) < 7 and b not in ("2B812809", "2B812763")


def habille(T, M, r, px, moy):
    """Encadrements, bandeaux d'étage, soubassement et volets peints sur les façades sans relevé (supposés)."""
    h, w = M.shape
    if min(h, w) < 20:
        return
    b = r["b"]
    _, _, st, _ = cv2.connectedComponentsWithStats((M[3:-3, 3:-3] == 0).astype("u1"), connectivity=4)
    st = [(x + 3, y + 3, l, e) for x, y, l, e, _ in st[1:] if .5 < l / px < 1.9 and .8 < e / px < 2.9 and x > 1 and y > 1 and x + l < w - 7]
    if len(st) < 3:
        return
    pierre = ton_pierre(b)
    if r["d"] < RELIEF:
        r["baies"] = [((x - 3) / px + r["u"].min(), (x + l - 3) / px + r["u"].min(), r["z"].max() - (y + e - 3) / px, r["z"].max() - (y - 3) / px) for x, y, l, e in st]
    t = max(1, round(.13 * px))
    bas = sorted({round((y + e) / (.8 * px)) for _, y, _, e in st})
    for k in bas:  # un bandeau sous chaque rang de fenêtres
        rang = [y + e for _, y, _, e in st if round((y + e) / (.8 * px)) == k]
        if len(rang) >= 3 and hache(b, 3, 3):
            y = int(np.median(rang) + .42 * px)
            T[y:y + max(1, round(.14 * px))] = pierre
            T[y + max(1, round(.14 * px)):][:max(1, round(.05 * px))] *= .55
    if r["z"].min() < 5:
        T[h - round(.75 * px):] = pierre * .8
    c = max(2, round(.32 * px))  # corniche sous le toit et chaînes d'angle
    T[:c] = pierre * .9
    T[c:c + max(1, c // 3)] *= .5
    if px > 5 and w > 5 * px:
        for y0 in range(0, h, 2 * c):
            for x0, m in ((0, round((.5 if y0 // (2 * c) % 2 else .32) * px)),):
                T[y0:y0 + 2 * c - 1, x0:x0 + m] = pierre * (.9 + .15 * (y0 // (2 * c) % 2))
                T[y0:y0 + 2 * c - 1, w - m:] = pierre * (.9 + .15 * (y0 // (2 * c) % 2))
    if "baies" in r:
        return  # encadrements, appuis et volets : en volume, voir `relief`
    volet, vol = ton_volet(b)
    for x, y, l, e in st:
        haut = (h - y - e) / px + r["z"].min()
        if vol and haut > 5.2 and l / px < 1.5 and px > 5:
            m = max(2, round(l * .5))
            if x - t - m > 0 and x + l + t + m < w:
                for x0 in (x - t - m, x + l + t):
                    T[y - t // 2:y + e, x0:x0 + m] = volet
                    if px > 11:
                        T[y - t // 2:y + e:max(2, round(.09 * px)), x0 + 1:x0 + m - 1] *= .7
                        T[y - t // 2:y + e, x0] *= .5
                    T[y + e:y + e + max(1, t // 2), x0:x0 + m] *= .7
        T[max(0, y - t):y + e + t, max(0, x - t):x + l + t] = pierre
        T[y + e + t:y + e + t + max(1, t // 2), max(0, x - t):x + l + t] *= .6


def fenetres(r, h, P, V):
    """Baies d'un mur sans trou, d'après les vitres posées juste devant ; rien si le mur est percé."""
    J = [list(q[2:]) for q in V.get(r["b"], []) if q[0] @ h > .99 and abs(q[1] - (P[r["i"]][..., :2] @ h).mean()) < .12 and q[2] > r["u"].min() and q[3] < r["u"].max() and q[4] > r["z"].min() - .1 and q[5] < r["z"].max() + .1]
    k = 0
    while k < len(J):  # carreaux d'une même croisée
        for o in range(k + 1, len(J)):
            A, B = J[k], J[o]
            if A[0] - .2 < B[1] and B[0] - .2 < A[1] and A[2] - .2 < B[3] and B[2] - .2 < A[3]:
                J[k] = [min(A[0], B[0]), max(A[1], B[1]), min(A[2], B[2]), max(A[3], B[3])]
                del J[o]
                k = -1
                break
        k += 1
    J = [tuple(q) for q in J if .5 < q[1] - q[0] < 3 and .8 < q[3] - q[2] < 3]
    if len(J) < 3:
        return []
    q = np.concatenate([r["u"][..., None], r["z"][..., None]], -1)  # plein derrière la vitre ?
    plein = 0
    for u0, u1, z0, z1 in J:
        x = np.array([(u0 + u1) / 2 + .07, (z0 + z1) / 2 + .05])
        e = [(q[:, (i + 1) % 3, 0] - q[:, i, 0]) * (x[1] - q[:, i, 1]) - (q[:, (i + 1) % 3, 1] - q[:, i, 1]) * (x[0] - q[:, i, 0]) for i in range(3)]
        plein += bool((np.all(np.array(e) >= 0, 0) | np.all(np.array(e) <= 0, 0)).any())
    return J if plein > len(J) / 2 else []


def enduits(S, a, n, s):
    """Cuit les murs d'enduit dans un atlas. s : faces concernées. Rend (faces, uv, classe), l'image, et les échelles de relief."""
    P, C, B = S["P"][s], lin(S["C"][s].mean(1)), S["B"][s]
    num, L = plans(P, n[s], a[s], B)
    aire = np.bincount(num, a[s], len(L))
    R = []
    for k in np.where(aire > 1.2)[0]:
        i = np.where(num == k)[0]
        h = L[k][0]
        t = np.array([-h[1], h[0]])  # vers la droite, vu de la rue
        q = P[i]
        u, z = q[..., :2] @ t, q[..., 2]
        # un plan peut porter deux murs éloignés : on coupe aux vides de plus de 2 m
        o = np.argsort(u.min(1))
        cut, m = np.zeros(len(i), int), -1e9
        for e in o:
            if u[e].min() > m + 2:
                c0 = cut.max() + (m > -1e8)
            cut[e] = c0
            m = max(m, u[e].max())
        for g in np.unique(cut):
            e = cut == g
            if a[s][i[e]].sum() > .8:
                D = float(distance(q[e]).min())
                R.append(dict(i=i[e], u=u[e], z=z[e], b=str(B[i[0]]), d=D, k=0 if D < 12 else 1 if D < 32 else 2 if D < 70 else 3 if D < 170 else 4))
    PX, V = np.array([64, 36, 18, 9.0, 4.0]), {}
    v = np.flatnonzero((S["M"] == "verre") & (np.abs(n[:, 2]) < .3) & (distance(S["P"]).min(1) < RELIEF + 10))
    for i, h, t, u0, u1, z0, z1, e in morceaux(S, a, n, v):
        V.setdefault(str(S["B"][i[0]]), []).append((h, e, u0, u1, z0, z1))
    f = 1.35
    while True:  # rangement par étagères, l'échelle baisse jusqu'à tenir
        px, x, y, hl, ok = PX * f, 0, 0, 0, True
        for r in R:
            r["w"], r["h"] = int(np.ptp(r["u"]) * px[r["k"]]) + 7, int(np.ptp(r["z"]) * px[r["k"]]) + 7
            ok &= r["w"] < N
        for r in sorted(R, key=lambda r: -r["h"]) if ok else []:
            if x + r["w"] > N:
                x, y, hl = 0, y + hl, 0
            r["x"], r["y"] = x, y
            x, hl = x + r["w"], max(hl, r["h"])
        if ok and y + hl <= N:
            break
        f *= .96
    print("enduits :", len(R), "murs,", round(sum(r["w"] * r["h"] for r in R) / N ** 2, 2), "de l'atlas, px/m", (PX * f).round(1))
    d0 = {}
    for r in R:
        d0[r["b"]] = min(r["d"], d0.get(r["b"], 1e9))
    A, Q, K, F = np.full((N, N, 3), .3, "f4"), np.zeros((len(s), 3, 2)), np.full(len(s), -1), {}
    for j, r in enumerate(R):
        px, w, h = PX[r["k"]] * f, r["w"], r["h"]
        g = np.random.default_rng(j + 11)
        X, Y = (r["u"] - r["u"].min()) * px + 3, (r["z"].max() - r["z"]) * px + 3
        cols, poids = C[r["i"]], a[s][r["i"]]
        moy = np.average(cols, axis=0, weights=poids)
        if d0[r["b"]] >= 14 and moy.mean() > .33 and r["b"] not in NEUFS:  # blanc par défaut de la première version
            cols = cols * (hexa("#8f8779" if r["b"] == "D080" else TON.get(r["b"], TEINTES[hache(r["b"], len(TEINTES))])) * (.8 + .035 * hache(r["b"], 9, 1)) / moy)
            moy = np.average(cols, axis=0, weights=poids)
        T, M = np.tile(moy.astype("f4"), (h, w, 1)), np.zeros((h, w), "u1")
        for e in np.argsort(-poids):
            c = np.round(np.stack([X[e], Y[e]], 1) * 16).astype("i4")
            cv2.fillConvexPoly(T, c, [float(v) for v in cols[e]], cv2.LINE_8, 4)
            cv2.fillConvexPoly(M, c, 1, cv2.LINE_8, 4)
        T = cv2.GaussianBlur(T, (0, 0), .8)
        lum = T.mean(-1, keepdims=True)
        loin = d0[r["b"]] >= 14
        ga, co, mx = (.96, .62, .44) if loin else (1.22, .62, .66)  # au loin : ni blanc ni gris
        T = (lum + (T - lum) * co) * ga  # teintes passées
        T = T * np.clip(lum * ga, .14, mx) / np.maximum(lum * ga, 1e-3)
        if d0[r["b"]] >= 14 and r["d"] < RELIEF and r["b"] != "D080" and (J := fenetres(r, L[num[r["i"][0]]][0], P, V)):
            r["baies"] = J  # mur plein, fenêtres posées devant : l'encadrement peint de la source est effacé, `relief` le refait
            for u0, u1, z0, z1 in J:
                x0, x1, y0, y1 = ((np.array([u0 - .35, u1 + .35]) - r["u"].min()) * px + 3).clip(0, w).tolist() + ((r["z"].max() - np.array([z1 + .35, z0 - .35])) * px + 3).clip(0, h).tolist()
                T[int(y0):int(y1), int(x0):int(x1)] = ((moy.mean() + (moy - moy.mean()) * co) * ga)
        if d0[r["b"]] >= 14 and r["k"] < 4 and r["b"] != "D080":
            habille(T, M, r, px, moy)
        use, neuf = USURE.get(r["b"], .015), r["b"] in NEUFS
        nom = "enduit_lisse" if neuf else ("enduit_ancien", "enduit_vieux")[use > .045 or sum(map(ord, r["b"])) % 3 == 0]

        def carreau(nom):
            if (nom, r["k"]) not in F:
                m = max(8, round(TAILLE[nom] * px))
                F[nom, r["k"]] = lin(scan(nom, min(m, 2048)))
            t = F[nom, r["k"]]
            m = len(t)
            return t[np.ix_((np.arange(h) + int(g.integers(m))) % m, (np.arange(w) + int(g.integers(m))) % m)]
        t = carreau(nom)
        moyen = F[nom, r["k"]].mean((0, 1))
        im = T * (1 + (t / moyen - 1) * (.45 if neuf or r["k"] > 1 else .85))
        # grandes nuances, taches, pluie
        im *= np.exp((.10 if loin else .07 if r["k"] < 2 else .045) * bruit(g, h, w, 1.6 * px) + .035 * bruit(g, h, w, .35 * px))[..., None]
        z0 = r["z"].min()
        z = (r["z"].max() - (np.arange(h) - 3) / px)[:, None]
        pluie = np.repeat(cv2.GaussianBlur(g.normal(0, 1, (1, w)).astype("f4"), (0, 0), max(.5, .05 * px)), h, 0)
        pluie = pluie / max(float(pluie.std()), 1e-6) * np.clip(.6 + .5 * bruit(g, h, w, 1.1 * px), 0, 1.5)
        im *= np.exp(-(.02 if neuf else .055) * np.maximum(pluie, 0))[..., None]
        trou = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))[3:-3, 3:-3] == 0 if min(h, w) > 12 else np.zeros((1, 1), bool)
        if trou.size > 1 and not neuf:  # coulures sous les appuis, suie au-dessus des baies
            v, S1, S2 = np.pad(trou, 3).astype("f4"), np.zeros((h, w), "f4"), np.zeros((h, w), "f4")
            for y in range(1, h):
                S1[y] = np.maximum(v[y], S1[y - 1] * math.exp(-1 / (.75 * px)))
            for y in range(h - 2, -1, -1):
                S2[y] = np.maximum(v[y], S2[y + 1] * math.exp(-1 / (.35 * px)))
            S1 *= np.clip(.45 + .5 * np.repeat(bruit(g, 1, w, .10 * px), h, 0), 0, 1)
            im *= (1 - .30 * cv2.GaussianBlur(S1, (0, 0), .7) - .10 * S2)[..., None]
        if z0 < 4.6:  # pied humide et sali
            b = np.exp(-np.maximum(z - z0, 0) / (.32 + .12 * np.clip(bruit(g, h, w, .8 * px), -1.6, 2)))
            im *= 1 - (.20 if neuf else .42) * b[..., None] * np.array([.9, .95, 1.05], "f4")
        haut = np.exp(-(r["z"].max() - z) / .5)
        im *= (1 - (.05 if neuf else .22) * haut * np.clip(.7 + .3 * bruit(g, h, w, .5 * px), 0, 1.2))[..., None]
        if not neuf and r["d"] < 45:  # plaques d'enduit tombé
            q = bruit(g, h, w, .9 * px) + .55 * bruit(g, h, w, .22 * px) + .25 * bruit(g, h, w, .07 * px) + .9 * np.exp(-np.maximum(z - z0, 0) / 1.1)
            q = (q - np.quantile(q, 1 - use)) * 6
            m = np.clip(q, 0, 1)[..., None]
            bas = carreau("gres_moellon" if r["b"] in ("H0010", "H0054") else "brique_ancienne" if use > .05 else "enduit_tombe")
            im = im * (1 - .28 * np.clip(1 - np.abs(q + .4) / 1.1, 0, 1))[..., None]
            im = im * (1 - m) + (bas * (.45 if loin else .75) + .25 * im) * m  # au loin, plaques moins blanches
        A[r["y"]:r["y"] + h, r["x"]:r["x"] + w] = im
        Q[r["i"]] = np.stack([(X + r["x"]) / N, (Y + r["y"]) / N], -1)
        K[r["i"]] = r["k"]
    MURS[:] = [dict(r, h=L[num[r["i"][0]]][0], q=P[r["i"]].astype("f8")) for r in R if r.get("baies")]
    return Q, K, A, PX * f


MURS = []  # murs à baies repérés par `enduits`, repris par `relief`


def planche_volet():
    """Un vantail de volet à lames : cadre, traverse, lames avec leur ombre (dessin)."""
    im = np.full((256, 96, 3), .5, "f4")
    y = np.arange(256)[:, None] % 9
    im *= np.where(y < 2, .35, np.where(y < 4, .75, 1.1))[..., None]
    for y0, y1, x0, x1 in ((0, 14, 0, 96), (120, 134, 0, 96), (238, 256, 0, 96), (0, 256, 0, 11), (0, 256, 85, 96)):
        im[y0:y1, x0:x1] = .52
    im[14:18, 11:85] *= .45
    im[134:138, 11:85] *= .45
    return np.clip(im * np.exp(.07 * bruit(np.random.default_rng(6), 256, 96, 14))[..., None], 0, 1)


def relief(S, n, a, lot, k0):
    """Façades du fond en volume : encadrement, appui, volets, corniche (supposés, d'après les photos de la place et des rues voisines)."""
    B, M, P = S["B"], S["M"], S["P"].astype("f8")
    c, N_ = P.mean(1), Counter()
    for r in MURS:
        b, h = r["b"], r["h"]
        t = np.array([-h[1], h[0]])
        d = float(np.average((r["q"][..., :2] @ h).mean(1)))
        px = {0: 80, 1: 45, 2: 23}.get(r["k"], 11)
        # bords des baies calés sur les vrais sommets du mur
        su, sz = np.unique((r["q"][..., :2] @ t).round(3)), np.unique(r["q"][..., 2].round(3))

        def cale(x, s):
            i = np.abs(s - x).argmin()
            return float(s[i]) if abs(s[i] - x) < 2.5 / px + .05 else float(x)

        def pan(mat, u0, u1, z0, z1, e, col, taille=None, uv=None):
            q = np.array([[*(h * (d + e) + t * u), z] for u, z in ((u0, z0), (u1, z0), (u1, z1), (u0, z1))])
            if uv:
                i = [0, 1, 2, 0, 2, 3]
                lot.add(mat, q[i], np.tile(np.r_[h, 0], (6, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)[i], np.tile(np.asarray(col, float), (6, 1)))
            else:
                lot.quad(mat, q, taille, col)

        def boite(mat, u0, u1, z0, z1, e0, e1, col, cotes="gdbh", taille=1.0, uv=None):
            pan(mat, u0, u1, z0, z1, e1, col, taille, uv)
            X = lambda u, e, z: [*(h * (d + e) + t * u), z]
            F = dict(g=[X(u0, e0, z0), X(u0, e1, z0), X(u0, e1, z1), X(u0, e0, z1)], d=[X(u1, e1, z0), X(u1, e0, z0), X(u1, e0, z1), X(u1, e1, z1)],
                     b=[X(u0, e0, z0), X(u1, e0, z0), X(u1, e1, z0), X(u0, e1, z0)], h=[X(u0, e1, z1), X(u1, e1, z1), X(u1, e0, z1), X(u0, e0, z1)])
            for w in cotes:
                lot.quad("d32_gres" if uv else mat, F[w], taille, np.asarray(col) * (k0["d32_volet"] / k0["d32_gres"] * .8 if uv else 1))
        k = np.flatnonzero((B == b) & (np.abs(c[:, :2] @ h - d) < .45) & np.isin(M, ["bois_peint", "bois_ecaille", "gres_taille", "bois_colombage", "metal_peint", "fer_forge", "pierre_claire"]))
        cu, cz, ce = c[k, :2] @ t, c[k, 2], c[k, :2] @ h - d
        orne = (ce > .012)
        pierre, (vc, vol) = ton_pierre(b) / k0["d32_gres"], ton_volet(b)
        J = sorted((cale(u0, su), cale(u1, su), cale(z0, sz), cale(z1, sz)) for u0, u1, z0, z1 in r["baies"])
        T_ = TAILLE["gres_taille"]
        for i, (u0, u1, z0, z1) in enumerate(J):
            l, H = u1 - u0, z1 - z0
            deja = orne & (cu > u0 - .75) & (cu < u1 + .75) & (cz > z0 - .3) & (cz < z1 + .3)
            if deja.sum() > 6 or l < .45 or H < .7:  # déjà modelée
                N_["déjà"] += 1
                continue
            w, pres, sobre = .14, r["d"] < 45, r["d"] > 50
            porte = z0 < r["z"].min() + .4 and r["z"].min() < 5
            boite("d32_gres", u0 - w, u0, z0, z1, 0, .05, pierre, "gd" if pres else "" if sobre else "g", T_)
            boite("d32_gres", u1, u1 + w, z0, z1, 0, .05, pierre, "gd" if pres else "" if sobre else "d", T_)
            boite("d32_gres", u0 - w, u1 + w, z1, z1 + .17, 0, .06, pierre * .97, "bh" if pres else "" if sobre else "h", T_)
            if hache(b, 3, 8) == 0 and not sobre:  # petite corniche de fenêtre
                boite("d32_gres", u0 - w - .06, u1 + w + .06, z1 + .17, z1 + .26, 0, .13, pierre, "gdbh", T_)
            if not porte:
                boite("d32_gres", u0 - w - .04, u1 + w + .04, z0 - .13, z0, 0, .12, pierre * 1.04, "b" if sobre else "gdbh", T_)
            N_["encadrements"] += 1
            if vol and not porte and z0 > 5.2 and l < 1.6:
                m = l / 2
                libre = lambda x0, x1: x0 > r["u"].min() + .02 and x1 < r["u"].max() - .02 and not any(q[0] - .1 < x1 and q[1] + .1 > x0 and q[2] < z1 and q[3] > z0 for q in J if q[0] != u0 or q[2] != z0)
                x = [(u0 - w - .01 - m, u0 - w - .01), (u1 + w + .01, u1 + w + .01 + m)]
                if all(libre(*q) for q in x):
                    f = 1 + .12 * (hache(b, 7, i) / 3 - 1)
                    for x0, x1 in x:
                        boite("d32_volet", x0, x1, z0 - .02, z1 + .03, .02, .065, vc * f / k0["d32_volet"], "gdb" if pres else "" if sobre else "gd", 1.0, True)
                        N_["volets"] += 1
        # corniche sous l'égout : là où le haut du mur est droit sur plus de 3 m
        g, zz = np.arange(r["u"].min() + .1, r["u"].max(), .2), []
        qu, qz = r["q"][..., :2] @ t, r["q"][..., 2]
        for x in g:
            m = np.full(1, -1e9)
            for p, o in ((0, 1), (1, 2), (2, 0)):
                k = (qu[:, p] - x) * (qu[:, o] - x) <= 0
                f = (x - qu[k, p]) / np.where(np.abs(qu[k, o] - qu[k, p]) < 1e-6, 1e9, qu[k, o] - qu[k, p])
                m = np.r_[m, qz[k, p] + f * (qz[k, o] - qz[k, p])]
            zz.append(m.max())
        zz, i = np.array(zz), 0
        while i < len(g):
            j = i
            while j + 1 < len(g) and abs(zz[j + 1] - zz[i]) < .12:
                j += 1
            u0, u1, z1 = g[i] - .1, g[j] + .1, float(zz[i:j + 1].min())
            if u1 - u0 > 3 and z1 > 6 and z1 > max(q[3] for q in J) + .3 and not (orne & (cu > u0) & (cu < u1) & (cz > z1 - .5)).sum() > 4:
                boite("d32_gres", u0, u1, z1 - .42, z1 - .22, 0, .07, pierre * .93, "gdb", T_)
                boite("d32_gres", u0, u1, z1 - .22, z1 - .02, 0, .20, pierre, "gdbh", T_)
                N_["corniches"] += 1
            i = j + 1
    print("relief :", dict(N_))


def morceaux(S, a, n, s):
    """Faces debout d'un même plan qui se touchent : (indices, normale, droite, u0, u1, z0, z1, recul du plan)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    P = S["P"][s].astype("f8")
    num, L = plans(P, n[s], a[s], S["B"][s], .06)
    v = np.unique(np.c_[np.repeat(num, 3), np.round(P.reshape(-1, 3) * 100)].astype("i8"), axis=0, return_inverse=True)[1].reshape(-1, 3)
    m = v.max() + 1
    g = connected_components(coo_matrix((np.ones(2 * len(v)), (np.r_[v[:, 0], v[:, 1]], np.r_[v[:, 1], v[:, 2]])), (m, m)), directed=False)[1][v[:, 0]]
    o = np.argsort(g, kind="stable")
    for i in np.split(o, np.flatnonzero(np.diff(g[o])) + 1):
        h = L[num[i[0]]][0]
        t = np.array([-h[1], h[0]])
        q = P[i].reshape(-1, 3)
        u = q[:, :2] @ t
        yield s[i], h, t, u.min(), u.max(), q[:, 2].min(), q[:, 2].max(), float((q[:, :2] @ h).max())


def menuiseries(S, a, n, lot, k0):
    """Bois peint au-delà de 14 m : volets à lames, planches, et croisées des lucarnes que la source laisse aveugles (dessin supposé). Rend les faces reprises."""
    M, B, P = S["M"], S["B"], S["P"].astype("f8")
    c, d, N_ = P.mean(1), distance(P).min(1), Counter()
    debout, pris = np.abs(n[:, 2]) < .3, np.zeros(len(P), bool)
    toit = np.isin(M, ["tuile_ancienne", "tuile_mecanique", "tuile_plate", "ardoise", "zinc"]) & (n[:, 2] > .2)
    peint = np.isin(M, ["bois_peint", "bois_ecaille", "enseigne"])
    s = np.flatnonzero(debout & (d > 14) & (peint | np.isin(M, list(ENDUIT) + ["zinc", "ardoise"])))
    verre = {b: np.flatnonzero((M == "verre") & (B == b)) for b in np.unique(B[s])}
    bas = {b: np.quantile(P[i][:, :, 2].min(1), .1) for b in verre if len(i := np.flatnonzero(toit & (B == b)))}
    cotes = []
    L = list(morceaux(S, a, n, s))
    for i, h, t, u0, u1, z0, z1, e in L:
        if .3 < u1 - u0 < 2.2 and z1 - z0 < 3.2:
            cotes.append((*(h * e + t * (u0 + u1) / 2), (z0 + z1) / 2, *h))
    cotes = np.array(cotes)
    for i, h, t, u0, u1, z0, z1, e in L:
        b, w, H = str(B[i[0]]), u1 - u0, z1 - z0
        v = verre[B[i[0]]]
        q = c[v]
        v = v[(np.abs(q[:, :2] @ h - e) < .5) & (q[:, 2] > z0 - .1) & (q[:, 2] < z1 + .1)]
        cu, x = c[v][:, :2] @ t, np.r_[h * e + t * (u0 + u1) / 2, (z0 + z1) / 2]
        dedans, bord = ((cu > u0) & (cu < u1)).any(), ((cu > u0 - 1.4) & (cu < u1 + 1.4)).any()
        bois = np.isin(M[i], ["bois_peint", "bois_ecaille", "enseigne"]).all()
        plein = a[i].sum() / max(w * H, 1e-6)
        if bois and bord and not dedans and .2 < w < .95 and .7 < H < 2.8 and plein > .8:  # vantail
            uv = np.stack([(P[i][..., :2] @ t - u0) / w, (z1 - P[i][..., 2]) / H], -1)
            lot.add("d32_volet", P[i], S["N"][i], uv, np.clip(lin(S["C"][i]) * .86 / k0["d32_volet"], .004, 1))
            pris[i] = True
            N_["volets"] += 1
            continue
        if not dedans and b in bas and z0 > max(7, bas[b] - 1.5) and .75 < w < 2 and .95 < H < 2.6 and plein > .6 and a[i].sum() > .7:
            # devant de lucarne : pas de face opposée à moins de 1,3 m derrière (ce serait une souche), et un toit derrière
            r = cotes[:, :3] - x
            souche = ((np.abs(r[:, :2] @ t) < .4) & (np.abs(r[:, 2]) < .8) & (r[:, :2] @ h < -.2) & (r[:, :2] @ h > -1.3) & (cotes[:, 3:] @ h < -.9)).any()
            k = np.flatnonzero(toit & (B == b) & (np.abs(c[:, :2] @ h - e) < 6) & (np.abs(c[:, :2] @ t - x[:2] @ t) < 8))
            if not souche and len(k):
                l, y0 = min(.42, w / 2 - .14), z0 + .14
                y1 = min(z1 - .16 - (.25 * w if plein < .93 else 0), y0 + 1.5)
                if y1 - y0 > .6:
                    r = np.random.default_rng(hache(b, 99991, int(x[0] * 3)))
                    m = (u0 + u1) / 2
                    X = lambda u, z, f=.025: [*(h * (e + f) + t * u), z]
                    uv = (np.array([[0, 1], [1, 1], [1, 0], [0, 0]]) * .97 + .015 + [int(r.integers(8)), 0]) / [8, 3]
                    j = [0, 1, 2, 0, 2, 3]
                    lot.add("d32_vitre", np.array([X(m - l, y0), X(m + l, y0), X(m + l, y1), X(m - l, y1)])[j], np.tile(np.r_[h, 0], (6, 1)), uv[j], np.full((6, 3), r.uniform(.6, .95)))
                    N_["croisées de lucarne"] += 1
        if bois and dedans and w < 3.6 and .7 < H < 2.8 and plein > .8:  # deux volets ouverts d'un seul tenant derrière l'encadrement : deux vrais vantaux
            g = P[v][(cu > u0) & (cu < u1)][..., :2] @ t
            g0, g1 = g.min() - .14, g.max() + .14
            if .2 < g0 - u0 < 1 and .2 < u1 - g1 < 1:
                q = lambda x0, x1: np.array([[*(h * e + t * u), z] for u, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])[[0, 1, 2, 0, 2, 3]]
                for x in ((u0, g0), (g1, u1)):
                    lot.add("d32_volet", q(*x), np.tile(np.r_[h, 0], (6, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 0]], float), np.tile(ton_volet(b)[0] / k0["d32_volet"], (6, 1)))
                pris[i] = True
                N_["paires de volets"] += 1
                continue
        if bois:  # portes, portails, devants : planches de 14 cm au lieu du bois écaillé, trop moucheté de loin
            uv = np.stack([P[i][..., :2] @ t, -P[i][..., 2]], -1) / 1.12
            lot.add("d32_planche", P[i], S["N"][i], uv, np.clip((.65 * (q := lin(S["C"][i])) + .35 * q.mean(-1, keepdims=True)) * .82 / k0["d32_planche"], .004, 1))
            pris[i] = True
            N_["planches"] += 1
    print("menuiseries :", dict(N_))
    return pris


def planche_peinte():
    """Huit planches peintes de 14 cm (dessin)."""
    im = np.full((128, 128, 3), .5, "f4") * np.exp(.05 * bruit(np.random.default_rng(9), 128, 128, 20))[..., None]
    im *= np.repeat(np.random.default_rng(10).uniform(.9, 1.08, 8), 16)[None, :, None]
    im[:, ::16] *= .55
    im[:, 1::16] *= .85
    return np.clip(im, 0, 1)


def combles(S, n, a, lot, k0, images=None):
    """Lucarnes et souches des toits du fond qui n'en ont pas (place et nombre supposés ; toutes les photos de 1920 à 1942 en montrent)."""
    from shapely.geometry import Polygon
    import shapely

    B, M, P = S["B"], S["M"], S["P"].astype("f8")
    c, d, N_ = P.mean(1), distance(P).min(1), Counter()
    pente = np.isin(M, ["tuile_ancienne", "tuile_mecanique", "tuile_plate", "ardoise"]) & (n[:, 2] > .3)

    def quad(mat, q, vers, col, taille=1.0):
        q = np.asarray(q, float)
        if np.cross(q[1] - q[0], q[2] - q[0]) @ vers < 0:
            q = q[::-1]
        lot.quad(mat, q, taille, col)

    def tri(mat, q, vers, col, taille=1.0):
        q = np.asarray(q, float)
        m = np.cross(q[1] - q[0], q[2] - q[0])
        if m @ vers < 0:
            q, m = q[::-1], -m
        m /= np.linalg.norm(m)
        x = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
        lot.add(mat, q, np.tile(m, (3, 1)), np.stack([q @ x, -q @ np.cross(m, x)], 1) / taille, np.tile(np.asarray(col, float), (3, 1)))
    for b in np.unique(B[pente]):
        k = B == b
        t = np.flatnonzero(k & pente)
        D = d[k].min()
        if D < 14 or D > 175 or a[t].sum() < 45 or b in AUTRES | NEUFS | {"D080", "2B812763"}:
            continue
        zb, zh = P[t][:, :, 2].min(), P[t][:, :, 2].max()
        if zh - zb < 2:
            continue
        r = np.random.default_rng(hache(b, 99991, 12))
        mur = k & np.isin(M, list(ENDUIT))
        cm = lin(S["C"][mur].mean((0, 1))) if mur.any() else hexa("#9d8f7c")
        cm = cm * min(1, .30 / cm.mean())
        vit = k & (M == "verre") & (c[:, 2] > zb + .5)
        souche = k & np.isin(M, ["brique", "brique_ancienne"]) & (c[:, 2] > zb + 1.5)
        # --- souches
        F = P[t]
        haut = [(np.linalg.norm(e[1] - e[0]), e) for f in F for e in (f[[0, 1]], f[[1, 2]], f[[2, 0]]) if e[:, 2].min() > zh - .5 and np.ptp(e[:, 2]) < .15]
        if not souche.any() and haut:
            l, e = max(haut, key=lambda x: x[0])
            if l > 2.5:
                x = (e[1] - e[0]) / l
                x[2] = 0
                y = np.array([-x[1], x[0], 0])
                for p in ((.18, .82) if l > 7 else (r.choice([.2, .8]),)):
                    o = e[0] + (e[1] - e[0]) * p + y * r.choice([-.45, .45])
                    L_, W, z0, z1 = r.uniform(.45, .75), .27, e[:, 2].min() - .9, e[:, 2].max() + r.uniform(.9, 1.5)
                    A = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                    cb = hexa(["#7d5a4a", "#86685a", "#8d7f70"][int(r.integers(3))]) * .85 / k0["d32_brique"]
                    X = lambda f, z: [np.array([*(o + x * L_ * f[0] * u + y * W * f[1] * v)[:2], z]) for u, v in A]
                    for q0, q1, f0, m, w in ((z0, z1, (1, 1), "d32_brique", cb), (z1, z1 + .14, (1.15, 1.3), "d32_gres", np.full(3, .20) / k0["d32_gres"])):
                        a0, a1 = X(f0, q0), X(f0, q1)
                        for i in range(4):
                            quad(m, [a0[i], a0[(i + 1) % 4], a1[(i + 1) % 4], a1[i]], (a0[i] + a0[(i + 1) % 4]) / 2 - np.array([*o[:2], q0]), w, TAILLE[CARREAUX[m][0]])
                        quad(m, a1, np.array([0, 0, 1.0]), w)
                        if m == "d32_gres":
                            quad(m, a0, np.array([0, 0, -1.0]), w)
                    for u in (-.5, .5):  # mitrons
                        q, z2 = o + x * L_ * u, z1 + .14
                        g = [np.array([q[0] + .11 * math.cos(w), q[1] + .11 * math.sin(w), 0]) for w in np.arange(5) * 2 * math.pi / 5]
                        for i in range(5):
                            v0, v1 = g[i], g[(i + 1) % 5]
                            quad("d32_gres", [v0 + [0, 0, z2], v1 + [0, 0, z2], v1 + [0, 0, z2 + .38], v0 + [0, 0, z2 + .38]], (v0 + v1) / 2 - [q[0], q[1], 0], hexa("#7a4f3c") * .8 / k0["d32_gres"])
                    N_["souches"] += 1
        # --- lucarnes
        if vit.any() or D > 130:
            continue
        pans = {}
        for i in t[np.argsort(-a[t])]:
            for q in pans:
                if n[q] @ n[i] > .995 and abs(n[q] @ (c[i] - c[q])) < .2:
                    pans[q].append(i)
                    break
            else:
                pans[i] = [i]
        for q, i in pans.items():
            m = n[q]
            h = m[:2] / np.linalg.norm(m[:2])
            ce = c[i].mean(0)
            if a[i].sum() < 28 or not .5 < m[2] < .86 or h @ (np.array([58, 122]) - ce[:2]) / math.dist((58, 122), ce[:2]) < .15:
                continue
            u_, tan = np.array([-h[1], h[0]]), np.linalg.norm(m[:2]) / m[2]
            G = shapely.union_all([Polygon(np.c_[p[:, :2] @ u_, p[:, 2]]).buffer(.05) for p in P[i]]).buffer(-.05)
            z0 = P[i][:, :, 2].min() + .75
            dz = float(m @ c[q])
            x0, _, x1, zt = G.bounds
            nb = int((x1 - x0 - 1.4) // 2.9)
            if zt - z0 < 2.4 or nb < 1:
                continue
            w, H, F_ = .55, 1.25, .5  # demi-largeur, hauteur du devant, pignon
            ct = lin(S["C"][i].mean((0, 1)))
            ct = (ct.mean() + (ct - ct.mean()) * .5) * .8
            mt = VERS[str(M[q])]
            mode = hache(b, 2, 13)
            for j in range(min(nb, 7)):
                u = x0 + (x1 - x0) * (j + .5) / min(nb, 7)
                if not G.contains(shapely.box(u - w - .25, z0 - .3, u + w + .25, z0 + H + F_ + .3)):
                    continue
                # point du pan à la cote z, puis avancée horizontale
                S_ = lambda uu, z: (dz - m[2] * z - m[:2] @ (u_ * uu)) / (m[:2] @ h)
                X = lambda uu, z, rec=0.0: np.array([*(u_ * uu + h * (S_(uu, z0) - rec)), z])
                rec = lambda z: (z - z0) / tan
                v = np.array([*h, 0])
                quad("d32_enduit", [X(u - w, z0 - .1), X(u + w, z0 - .1), X(u + w, z0 + H), X(u - w, z0 + H)], v, cm / k0["d32_enduit"])
                uv = (np.array([[0, 1], [1, 1], [1, 0], [0, 0]]) * .97 + .015 + [int(r.integers(8)), 0]) / [8, 3]
                g = np.array([X(u - .38, z0 + .12, -.02), X(u + .38, z0 + .12, -.02), X(u + .38, z0 + H - .1, -.02), X(u - .38, z0 + H - .1, -.02)])[[0, 1, 2, 0, 2, 3]]
                if np.cross(g[1] - g[0], g[2] - g[0]) @ v < 0:
                    g = g[::-1]
                    uv = uv[[0, 1, 2, 0, 2, 3]][::-1]
                else:
                    uv = uv[[0, 1, 2, 0, 2, 3]]
                lot.add("d32_vitre", g, np.tile(v, (6, 1)), uv, np.full((6, 3), r.uniform(.6, .95)))
                for sg in (-1, 1):
                    tri(mt, [X(u + sg * w, z0 - .1, -.0), X(u + sg * w, z0 + H), X(u + sg * w, z0 + H, rec(z0 + H))], np.array([*u_, 0]) * sg, ct * .9 / k0[mt], TAILLE[CARREAUX[mt][0]])
                    e = w + .12
                    if mode:  # à deux pans
                        zf = z0 + H + F_
                        quad(mt, [X(u + sg * e, z0 + H - .08, -.15), X(u, zf, -.15), X(u, zf, rec(zf)), X(u + sg * e, z0 + H - .08, rec(z0 + H - .08))], np.array([*(u_ * sg * F_), w]), ct / k0[mt], TAILLE[CARREAUX[mt][0]])
                if mode:
                    tri("d32_enduit", [X(u - w, z0 + H), X(u + w, z0 + H), X(u, z0 + H + F_ - .05)], v, cm / k0["d32_enduit"])
                else:  # rampante : un seul pan, moins raide que le toit
                    p = .30
                    zr = z0 + H + (H + .02) * p / max(tan - p, .15)
                    quad(mt, [X(u - w - .1, z0 + H - .04, -.15), X(u + w + .1, z0 + H - .04, -.15), X(u + w + .1, zr, rec(zr)), X(u - w - .1, zr, rec(zr))], np.array([*(h * p), 1.0]), ct / k0[mt], TAILLE[CARREAUX[mt][0]])
                N_["lucarnes"] += 1
    print("combles :", dict(N_))


# ---------------------------------------------------------------- sortie

class Lot:
    def __init__(self):
        self.g, self.v, self.n = {}, [], []

    def add(self, mat, P, n, uv, c=None):
        c = np.ones((len(P), 3, 3)) if c is None else c
        self.g.setdefault(mat, []).append(tuple(np.asarray(x, "f8").reshape(-1, 3, k) for x, k in ((P, 3), (n, 3), (uv, 2), (c, 3))))

    def quad(self, mat, q, taille, c):
        """Quadrilatère texturé en mètres."""
        q = np.asarray(q, float)
        x = q[1] - q[0]
        x /= np.linalg.norm(x)
        n = np.cross(q[1] - q[0], q[2] - q[0])
        n /= np.linalg.norm(n)
        uv = np.stack([q @ x, -q @ np.cross(n, x)], 1) / taille
        i = [0, 1, 2, 0, 2, 3]
        self.add(mat, q[i], np.tile(n, (6, 1)), uv[i], np.tile(np.asarray(c, float), (6, 1)))

    def tri(self):
        return {k: sum(len(a[0]) for a in v) for k, v in self.g.items()}


def web(v):
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def ecrire(path, lot, mats, images):
    import struct

    B, vues, acc = bytearray(), [], []

    def vue(d, cible=None):
        B.extend(b"\0" * (-len(B) % 4))
        vues.append(dict(buffer=0, byteOffset=len(B), byteLength=len(d), **({"target": cible} if cible else {})))
        B.extend(d)
        return len(vues) - 1

    def ac(a, cible, mm=False, **q):
        a = np.ascontiguousarray(a)
        acc.append(dict(bufferView=vue(a.tobytes(), cible), componentType={"f4": 5126, "u2": 5123, "u4": 5125, "u1": 5121}[a.dtype.str[1:]], count=len(a),
                        type="SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}", **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if mm else {}), **q))
        return len(acc) - 1

    noms, mn, ext = list(images), list(mats), set()
    imgs = [dict(name=k, mimeType="image/png" if images[k][:4] == b"\x89PNG" else "image/jpeg", bufferView=vue(images[k])) for k in noms]

    def tex(t):
        r = dict(index=noms.index(t["img"]))
        if "rep" in t:
            ext.add("KHR_texture_transform")
            r["extensions"] = {"KHR_texture_transform": dict(scale=[t["rep"]] * 2)}
        if "scale" in t:
            r["scale"] = t["scale"]
        return r

    M = []
    for k, m in mats.items():
        q = dict(name=k, pbrMetallicRoughness=dict(baseColorFactor=[*m.get("color", (1, 1, 1)), 1], metallicFactor=m.get("metal", 0.0), roughnessFactor=m.get("rough", 1.0)))
        if "base" in m:
            q["pbrMetallicRoughness"]["baseColorTexture"] = tex(m["base"])
        if "normal" in m:
            q["normalTexture"] = tex(m["normal"])
        if m.get("feuille"):
            q |= dict(alphaMode="MASK", alphaCutoff=.42, doubleSided=True)
        M.append(q)

    def maille(P, n, uv, c, m):
        A = np.c_[web(P.reshape(-1, 3)).astype("f4"), web(n.reshape(-1, 3)).round(2).astype("f4"), uv.reshape(-1, 2).astype("f4")]
        A[A == 0] = 0
        k = [A] + ([np.r_["-1", np.clip(c.reshape(-1, 3) * 255 + .5, 0, 255).astype("u1"), np.full((len(A), 1), 255, "u1")].copy().view("f4")] if c is not None else [])
        k = np.ascontiguousarray(np.concatenate(k, 1))
        _, f, inv = np.unique(k.view(np.dtype((np.void, k.shape[1] * 4))).ravel(), return_index=True, return_inverse=True)
        A, inv = A[f], inv.ravel()
        at = dict(POSITION=ac(A[:, :3], 34962, True), NORMAL=ac(A[:, 3:6], 34962), TEXCOORD_0=ac(A[:, 6:], 34962))
        if c is not None:
            at["COLOR_0"] = ac(k[f][:, 8:9].copy().view("u1"), 34962, normalized=True)
        return dict(attributes=at, indices=ac(inv.astype("u4" if len(A) > 65535 else "u2"), 34963), material=mn.index(m))

    meshes, nodes = [], []
    for k, L in lot.g.items():
        P, n, uv, c = (np.concatenate([a[i] for a in L]) for i in range(4))
        meshes.append(dict(name=k, primitives=[maille(P, n, uv, None if k.startswith(("d32_mur", "feuillage", "ecorce")) else c, k)]))
        nodes.append(dict(name=k, mesh=len(meshes) - 1))
    if lot.v:  # vitres : carré unité dans le plan x, y, normale z
        at = dict(POSITION=ac(np.float32([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), 34962, True), NORMAL=ac(np.float32([[0, 0, 1]] * 4), 34962), TEXCOORD_0=ac(np.float32([[0, 1], [1, 1], [1, 0], [0, 0]]), 34962))
        meshes.append(dict(name="verre_decor", primitives=[dict(attributes=at, indices=ac(np.uint16([0, 1, 2, 0, 2, 3]), 34963), material=mn.index("verre_decor"))]))
        v = len(meshes) - 1
        for i, (o, x, y, e) in enumerate(lot.v):
            T = np.eye(4)
            o, x, y = web(o), web(x), web(y)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, np.cross(x, y) / np.linalg.norm(np.cross(x, y)), o
            nodes.append(dict(name=f"verre_decor_{i:03d}", mesh=v, matrix=T.T.ravel().round(4).tolist(), extras=e))
    ids = {}
    for nom, prim, q, t, e in lot.n:  # copies de rameaux
        if nom not in ids:
            P, n, uv, m = prim
            meshes.append(dict(name=nom, primitives=[maille(P, n, uv, None, m)]))
            ids[nom] = len(meshes) - 1
        nodes.append(dict(name=nom, mesh=ids[nom], rotation=q, translation=web(np.array(t)).round(3).tolist(), scale=[round(e, 3)] * 3))
    g = dict(asset=dict(version="2.0", generator="krut rue"), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=M, accessors=acc, bufferViews=vues, images=imgs,
             textures=[dict(source=i, sampler=0) for i in range(len(imgs))], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
    if ext:
        g["extensionsUsed"] = sorted(ext)
    B.extend(b"\0" * (-len(B) % 4))
    g["buffers"] = [dict(byteLength=len(B))]
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(B)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(B), 0x004E4942) + bytes(B))


# ---------------------------------------------------------------- vitres, sol, arbres

def vitres(S, a, n, s, lot):
    """Un quadrilatère par carreau ; au-delà de 16 m, fenêtre peinte (châssis, rideaux, reflet du ciel)."""
    P, B = S["P"][s].astype("f8"), S["B"][s]
    num, L = plans(P, n[s], a[s], B, .03)
    v = np.unique(np.c_[np.repeat(num, 3), np.round(P.reshape(-1, 3) * 200)].astype("i8"), axis=0, return_inverse=True)[1].reshape(-1, 3)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = v.max() + 1
    g = connected_components(coo_matrix((np.ones(2 * len(v)), (np.r_[v[:, 0], v[:, 1]], np.r_[v[:, 1], v[:, 2]])), (m, m)), directed=False)[1][v[:, 0]]
    for k in np.unique(g):
        i = np.where(g == k)[0]
        h = L[num[i[0]]][0]
        t = np.array([-h[1], h[0]])
        q = P[i].reshape(-1, 3)
        u, z = q[:, :2] @ t, q[:, 2]
        w, e = np.ptp(u), np.ptp(z)
        if w < .06 or e < .06:
            continue
        o = np.r_[h * (q[:, :2] @ h).mean() + t * u.min(), z.min()]
        b = str(B[i[0]])
        r = np.random.default_rng(abs(hash((sum(map(ord, b)), round(u.min() / 1.6), round(z.min() / 2.9)))) % 2 ** 32)
        if distance(o) < 16:
            lot.v.append((o, np.r_[t, 0] * w, np.array([0, 0, e]), dict(piece=round(float(r.random()), 3), rideau=round(float(r.choice([0, .3, .6, .9]) + .1 * r.random()), 2), store=0.0 if r.random() < .72 else round(float(r.uniform(.15, .6)), 2))))  # stores à demi baissés : supposé
        else:
            x, y = np.r_[t, 0] * w, np.array([0, 0, e])
            k = 2 if w < .32 or e < .5 else 1 if w < .72 else 0
            f, j = int(r.integers(8)), .012
            U = np.array([[f + j, k + 1 - j], [f + 1 - j, k + 1 - j], [f + 1 - j, k + j], [f + j, k + j]]) / [8, 3]
            i = [0, 1, 2, 0, 2, 3]
            lot.add("d32_vitre", np.array([o, o + x, o + x + y, o + y])[i], np.tile(np.r_[h, 0], (6, 1)), U[i], np.full((6, 3), r.uniform(.62, 1)))


def planche_vitres():
    """Fenêtres de 1932 pour les façades au-delà de 16 m : 8 variantes de croisée à deux vantaux, d'un vantail, d'un carreau (dessin supposé)."""
    r, C, H = np.random.default_rng(77), 128, 256
    im = np.zeros((3 * H, 8 * C, 3), "f4")
    v = np.linspace(0, 1, H)[:, None]
    for k in range(3):
        for f in range(8):
            c = np.repeat(.030 + .15 * r.uniform(.2, 1) * (1 - v) ** 1.6, C, 1)[..., None] * np.array([.93, 1, 1.05])
            c = c * np.exp(.25 * bruit(r, H, C, 40))[..., None]
            if r.random() < .75:  # rideaux
                l = lin(np.array([.66, .63, .55])) * r.uniform(.45, .9)
                m, b = int(C * r.uniform(.10, .30)), int(H * r.uniform(.45, .7))
                pli = (.8 + .2 * np.sin(np.arange(C) * r.uniform(.5, .8)))[None, :, None]
                g = np.zeros((H, C), bool)
                if f % 3 == 0:
                    g[b:] = True  # brise-bise
                else:
                    g[:, :m] = g[:, C - m:] = True
                if f % 4 == 1:
                    g[:int(H * r.uniform(.12, .35))] = True  # store
                c = np.where(g[..., None], l * pli * .85 + c * .3, c)
            if k < 2:
                b = lin(np.array([[.62, .59, .52], [.50, .45, .37], [.42, .45, .40]][int(r.integers(3))])).astype("f4")
                e = 7 if k == 0 else 11
                for y0, y1, x0, x1 in [(0, 8, 0, C), (H - 12, H, 0, C), (0, H, 0, e), (0, H, C - e, C), (int(H * .30), int(H * .30) + 8, 0, C), *([(0, H, C // 2 - 6, C // 2 + 6)] if k == 0 else []), (int(H * .64), int(H * .64) + 4, 0, C)]:
                    c[y0:y1, x0:x1] = b
                    c[y1:y1 + 3, x0:x1] *= .5
            c[:10] *= .45  # ombre du linteau
            im[k * H:(k + 1) * H, f * C:(f + 1) * C] = c
    return im


def sol(lot):
    """Sol au-delà du lot sol (x -34..136, y 36..206) : hauteurs LiDAR, pavé, puis couronne plate."""
    from scipy.ndimage import distance_transform_edt

    pas, x0, y0, m = 6.0, -224, -160, 94
    g = np.asarray(np.load(WORK / "calage" / "lidar.npy", mmap_mode="r")[::3])
    g = g[g[:, 3] == 2]
    i, j = ((g[:, 1] - y0) / pas).round().astype(int), ((g[:, 0] - x0) / pas).round().astype(int)
    k = (i >= 0) & (j >= 0) & (i < m) & (j < m)
    H, C = np.zeros((m, m)), np.zeros((m, m))
    np.add.at(H, (i[k], j[k]), g[k, 2])
    np.add.at(C, (i[k], j[k]), 1)
    v = C > 3
    H = np.where(v, H / np.maximum(C, 1), 0)
    H = cv2.GaussianBlur(H[tuple(distance_transform_edt(~v, return_distances=False, return_indices=True))].astype("f4"), (0, 0), 1.0)
    T = TAILLE["pave_gres_roule"]
    c = np.array([.115, .108, .10])
    for i in range(m - 1):
        for j in range(m - 1):
            a, b = x0 + j * pas, y0 + i * pas
            if -30 <= a and a + pas <= 132 and 40 <= b and b + pas <= 202 or math.dist((a, b), (58, 122)) > 270:
                continue
            q = [(a, b, H[i, j]), (a + pas, b, H[i, j + 1]), (a + pas, b + pas, H[i + 1, j + 1]), (a, b + pas, H[i + 1, j])]
            lot.quad("d32_sol", np.array(q) - [0, 0, .08], T, c)
    w = np.radians(np.arange(0, 361, 10))
    P0, P1 = ([(58 + r * math.sin(q), 122 + r * math.cos(q), z) for q in w] for r, z in ((255, 2.35), (560, 2.75)))
    for i in range(len(w) - 1):
        lot.quad("d32_sol", [P0[i], P0[i + 1], P1[i + 1], P1[i]], T, c)


def hauteur():
    """Hauteur du sol (LiDAR, première couche) par plus proches voisins."""
    from scipy.spatial import cKDTree

    g = np.asarray(np.load(WORK / "calage" / "lidar.npy", mmap_mode="r")[::3])
    g = g[g[:, 3] == 2]
    ts = cKDTree(g[:, :2])
    return lambda x, y: float(np.median(g[ts.query((x, y), 8)[1], 2]))


# Objets de data/ground/1932.json et data/decor/1932.json que les lots sol et véhicules ne posent pas : (modèle, x, y, cap).
OBJETS = [("banc_ancien", 20.4, 190.2, 51), ("banc_ancien", 29.5, 182.6, 51), ("banc_ancien", 36.6, 177.3, 51), ("banc_ancien", 49, 176, 140), ("colonne_ancienne", 31.5, 206.5, 0),
          ("vespasienne", 18, 185.2, 30), ("tonneau", 23.65, 207.35, 0), ("tonneau", 24.3, 207, 0),
          # éclairage : modèle et pas de 34 m du plan de 1932, places supposées, rien dans le champ des photos qui n'en montrent pas
          *[("electrique", x, y, c) for x, y, c in ((16.5, 186.5, 230), (40.5, 190.5, 45), (56.5, 172.5, 60), (24.5, 166, 217), (22.6, 82, 270), (18.6, 47, 270), (13.4, 12, 265), (6.5, -22, 255), (66, 186, 200), (100, 176, 30), (4, 213, 45), (-10, 180, 215), (0.5, -52, 250), (-11, -80, 245), (31, -31, 0), (62, -34, 0))]]


def cube(lot, mat, o, t, w, d, h, c, T=1.0, toit=0.0):
    """Boîte posée en o, large de w selon t, profonde de d ; toit : surhauteur du bord arrière."""
    t, b = np.array([*t, 0.0]), np.array([-t[1], t[0], 0.0])
    q = [np.asarray(o, float) + x * t + y * b for x, y in ((0, 0), (w, 0), (w, d), (0, d))]
    H = [np.array([0, 0, h + toit * (i > 1)]) for i in range(4)]
    for i in range(4):
        j = (i + 1) % 4
        lot.quad(mat, [q[i], q[j], q[j] + H[j], q[i] + H[i]], T, c)
    lot.quad("d32_bois_brut" if toit else mat, [q[i] + H[i] for i in range(4)], T, np.array(c) * .6)


def place(lot, z):
    """Mobilier de la place et jardins ouvriers du sud (planches et cabanons lus sur la vue de 1932 ; formes et places supposées)."""
    from shapely.geometry import LineString, Point, Polygon

    from krut import furniture

    for nom, x, y, cap in OBJETS:
        A = furniture.model(nom, 0 if distance(np.array([x, y])) < 30 else 1).arrays()
        a = -math.radians(cap)
        R3 = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        X, n = A["P"].reshape(-1, 3, 3) @ R3 + [x, y, z(x, y)], np.asarray(A["N"]).reshape(-1, 3, 3) @ R3
        m, c = np.array(A["M"]), np.repeat(np.asarray(A["T"], float)[:, None], 3, 1)
        for k in np.unique(m):
            i = m == k
            lot.add("d32_toile" if "bois" in k or "affiche" in k else "d32_fer", X[i], n[i], np.zeros((i.sum(), 3, 2)), np.clip(c[i], .012, .6))
    r = np.random.default_rng(32)
    g = json.loads((ROOT / "data" / "ground" / "1932.json").read_text())
    f = 0
    for o in g["zones"]:
        if o.get("dessin") != "potager":
            continue
        q = Polygon(o["poly"])
        L = LineString([*o["poly"], o["poly"][0]])
        for k in range(int(L.length / 2.5)):  # palissade basse
            a, b = (np.array(L.interpolate(e * 2.5).coords[0]) for e in (k, k + 1))
            if math.dist(a, (58, 122)) > 265 or r.random() < .06:
                continue
            t = (b - a) / max(np.linalg.norm(b - a), .01)
            h = 1.35 + .15 * r.random()
            cube(lot, "d32_bois_brut", [*a, z(*a) - .1], t, float(np.linalg.norm(b - a)), .04, h, np.array([.17, .155, .135]) * r.uniform(.6, 1.15))
        an, (du, dv) = math.radians(o["ang"]), o["parcelle"]
        t, b = np.array([math.cos(an), math.sin(an)]), np.array([-math.sin(an), math.cos(an)])
        c0 = np.array(q.centroid.coords[0])
        for i in range(-14, 15):
            for j in range(-14, 15):
                p = c0 + t * i * du + b * j * dv
                if not q.buffer(-3).contains(Point(p)) or math.dist(p, (58, 122)) > 262:
                    continue
                if r.random() < .07:  # cabanon : l'orthophoto en montre très peu
                    w = r.uniform(1.8, 2.8)
                    cube(lot, "d32_bois_brut", [*p, z(*p) - .1], t, w, r.uniform(1.6, 2.2), 2.0, np.array([[.16, .14, .12], [.09, .085, .08], [.14, .16, .12], [.22, .17, .12]][int(r.integers(4))]), toit=.45)
                    f += 1
                if r.random() < .07:
                    JARDINS.append((*(p + t * 3.8 + b * r.uniform(-2, 3)), r.uniform(3.2, 4.6), r.uniform(2.6, 3.6), 1.1, "tilleul" if r.random() < .6 else "dore"))
        haie(lot, z, r, q, c0, t, b, du, dv)
    for x, y in next(a["pts"] for a in g["arbres"] if "jardins ouvriers" in a["note"]):  # arbustes relevés un à un sur l'orthophoto
        JARDINS.append((x, y, r.uniform(3.4, 4.6), r.uniform(3, 3.8), .8, "tilleul" if r.random() < .6 else "dore"))
    # lus sur l'orthophoto : cabanes, enclos à murs clairs et ses remises ; hauteurs supposées
    bois, clair = np.array([.17, .15, .13]), np.array([.62, .58, .50])
    for x, y, an, w, d, h, mat, c in ((-9, -20, -34, 3.4, 3, 2.3, "d32_bois_brut", bois), (19.5, -44, -33, 3, 2.6, 2.2, "d32_bois_brut", bois), (25, -48, -33, 3.4, 3.2, 2.3, "d32_bois_brut", bois * .7),
                                      (-10, -53, -34, 4, 3.6, 2.4, "d32_bois_brut", bois * .8), (-54, -79, 35, 5, 4, 3, "d32_enduit", clair * .75), (-46, -80, -40, 5.4, 4, 3.2, "d32_enduit", clair * .8), (-46, -85, -40, 6, 5, 2.6, "d32_bois_brut", bois)):
        an = math.radians(an)
        cube(lot, mat, [x, y, z(x, y) - .1], (math.cos(an), math.sin(an)), w, d, h, c, toit=.6)
    for L in (((-37, -60), (-44, -73)), ((-42, -73), (-34, -82), (-46.5, -97.5)), ((-44.5, -56), (-39, -60)), ((-69, -108), (-79, -112), (-71, -120), (-64, -112))):
        for u, w in zip(L[:-1], L[1:]):
            u, w = np.array(u, float), np.array(w, float)
            e = math.dist(u, w)
            cube(lot, "d32_enduit", [*u, z(*u) - .1], (w - u) / e, e, .25, 1.9, clair)
    print("jardins :", f, "cabanons,", len(JARDINS), "fruitiers")


JARDINS = []


def haie(lot, z, r, q, c0, t, b, du, dv):
    """Haies basses et rangs de culture sur les lignes de parcelles de l'orthophoto : cartes de feuillage (hauteurs supposées)."""
    from shapely.geometry import Point

    n = 0
    for d, e, pas, pd in ((t, b, dv, 2), (b, t, du, 3)):
        for j in range(-18, 19):
            if j % pd:
                continue
            for s in np.arange(-90, 90, 1.5):
                p = c0 + d * s + e * j * pas
                if r.random() < .22 or not q.buffer(-1).contains(Point(p)) or math.dist(p, (58, 122)) > 262:
                    continue
                h, w = r.uniform(.7, 1.35), 1.9
                a = math.atan2(d[1], d[0]) + r.normal(0, .25)
                x, o = np.array([math.cos(a), math.sin(a), 0]), np.array([*p, z(*p) - .1])
                m = np.array([-x[1], x[0], .5]) / math.sqrt(1.25)
                u0 = .5 * int(r.integers(2))
                Q = np.array([o - x * w / 2, o + x * w / 2, o + x * w / 2 + [0, 0, h], o - x * w / 2 + [0, 0, h]])
                U = np.array([[u0 + .02, .98], [u0 + .48, .98], [u0 + .48, .55], [u0 + .02, .55]])
                i = [0, 1, 2, 0, 2, 3]
                lot.add("feuillage_buisson", Q[i], np.tile(m, (6, 1)), U[i])
                n += 1
    print("haies :", n, "cartes")


# Arbres : (pied x, y, hauteur, largeur, hauteur du tronc nu, espèce). data/ground/1932.json, et photo jdp4-1942-saint-gothard pour le premier.
# Le premier groupe est l'arbuste irrégulier vu en 1942 entre le pignon courbe et celui de H0054 : plusieurs troncs, 4 à 5 m ; 1932 supposé pareil.
ARBRES = [(45.2, 79.0, 4.9, 2.7, .5, "buisson"), (46.7, 78.2, 5.3, 2.3, .7, "buisson"), (47.4, 80.2, 3.7, 2.2, .4, "buisson"), (44.3, 80.6, 3.3, 2.1, .3, "buisson"), (52.6, 163.6, 15, 14.5, 4.2, "dore"),
          *[(x, y, 3.6, 2.1, 1.7, "tilleul") for x, y in ((15.3, 173.3), (20.3, 169.3), (25.3, 165.7), (29.7, 162.4), (34.8, 158.7), (29.8, 156.7), (34.8, 204.7), (41.6, 193.6), (45.2, 188.1), (51.2, 183.4), (60.3, 181.2),
                                                          (38.2, 199.1), (19.2, 184.0))],
          *[(x, y, 10.5, 9.5, 2.2, "tilleul") for x, y in ((6.5, 232), (7.5, 221), (72, 199), (80, 205))], (103, 30, 7.5, 7, 1.8, "tilleul"), (-15, 263, 10, 9, 2.2, "tilleul"), (-9, 256, 10, 9, 2.2, "tilleul"),
          *[(x, y, 13, 9, 3.5, "dore") for x, y in ((158.5, 158.6), (164.4, 151.6), (170.3, 144.7), (176.2, 137.7))]]


def arbres(lot, mats, images):
    """Houppiers et branches par les fonctions du lot végétation, feuillage d'octobre."""
    import vegetation as V
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    F = {j: V.feuilles(j, r) for j, r in V.JEUX.items()}
    BQ, png = {}, {}
    for e in ("tilleul", "dore", "buisson"):
        c, n = V.brins("tilleul" if e == "buisson" else e, F)
        if e == "buisson":  # feuillage plus vert et plus sombre
            c = np.concatenate([srgb(lin(c[..., :3]) * [.50, .74, .60]), c[..., 3:]], -1)
        c, n = (cv2.resize(x.astype("f4"), (512, 512), interpolation=cv2.INTER_AREA) for x in (c, n))
        k = np.clip(c * 255 + .5, 0, 255).astype("u1")[..., [2, 1, 0, 3]]
        images[f"feuillage_{e}"] = cv2.imencode(".png", k, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()
        images[f"feuillage_{e}_n"] = jpg(n, 85)
        mats[f"feuillage_{e}"] = dict(base=dict(img=f"feuillage_{e}"), normal=dict(img=f"feuillage_{e}_n"), rough=.78, feuille=True)
        for g in range(3):
            (P, n, u, i), _ = V.bouquet(40 + g, 15, .68, .22, 1.30, 1, .85)
            BQ[e, g] = (P[i].reshape(-1, 3, 3), n[i].reshape(-1, 3, 3), u[i].reshape(-1, 3, 2), f"feuillage_{e}")
    c = V.lineaire(cv2.imread(str(V.TIERS / "ecorce" / "bark_willow_02_Diffuse.jpg"))[..., ::-1] / 255.0)
    c = cv2.resize((c * .75 + c.mean(-1, keepdims=True) * .25) * .42, (512, 512), interpolation=cv2.INTER_AREA)
    images["ecorce"] = jpg(srgb(c), 85)
    mats["ecorce_d32"] = dict(base=dict(img="ecorce"), rough=.92)
    g = np.asarray(np.load(WORK / "calage" / "lidar.npy", mmap_mode="r")[::3])
    g = g[g[:, 3] == 2]
    ts = cKDTree(g[:, :2])
    total = 0
    for k, (x, y, H, W, nu, e) in enumerate(ARBRES + JARDINS):
        if (x, y) in {a[:2] for a in V.ARBRES32}:  # repris, plus fins, par le lot végétation
            continue
        r = np.random.default_rng(500 + k)
        z0 = float(np.median(g[ts.query((x, y), 8)[1], 2]))
        loin = float(distance(np.array([x, y])))
        c, d = np.array([x, y, z0 + (H + nu) / 2]), np.array([W / 2, W / 2, (H - nu) / 2])
        q = r.normal(size=(round(420 * (W * W * (H - nu)) ** .5), 3))
        q = q / np.linalg.norm(q, axis=1)[:, None] * r.uniform(.12, 1, len(q))[:, None] ** .45
        for _ in range(11):  # bosses et creux du houppier
            a = r.normal(size=3)
            q *= (1 + .16 * np.exp(-3 * np.maximum(1 - q @ (a / np.linalg.norm(a)), -.3)) * r.choice([-2.2, 1.6]))[:, None]
        q = q * d + c
        P0 = V.voxel(q, .34 if W < 8 else .45)[0]
        f = np.linspace(0, 1, max(4, round((nu + (H - nu) * .45) / .4)))[:, None]
        T = np.array([x, y, z0 - .05]) + f * np.r_[r.normal(0, .02 * H, 2), nu + (H - nu) * .45]
        P0 = np.vstack([T, P0])
        _, par, src = V.charpente(P0, [0])
        ok = np.isfinite(_)
        if loin > 100:  # au loin : peu de rameaux, plus grands
            G0 = 2.1
        else:
            G0 = 1
        pas = G0 * (.42 if W < 3 else .56 if W < 5 else 1.0) * (1.25 if loin > 40 else 1)
        cand = np.where(ok & (np.arange(len(P0)) >= len(T)))[0]
        bord = np.linalg.norm((P0[cand] - c) / d, axis=1)
        G = cand[V.eclaircit(P0[cand], pas, np.argsort(-bord))]
        G = G[np.linalg.norm((P0[G] - c) / d, axis=1) > .38]
        Bt, Q, _ = V.branches(P0, par, list(G), 0, .018 * H + .01, z0)
        for p, n, u, i in Bt[1 if loin < 12 or W > 10 else 2]:
            lot.add("ecorce_d32", p[i], n[i], u[i])
        ech = G0 ** .8 * (.62 if W < 3 else .9 if W < 5 else 1.35) * (1.2 if loin > 40 else 1)
        for j in G:
            b = P0[par[j]] if par[j] >= 0 else c
            v = V.unit(P0[j] - b) + .6 * V.unit((P0[j] - c) / d) + [0, 0, .15]
            R3 = V.A3 @ V.orientation(v, r.uniform(0, 6.28)) @ V.A3.T
            m = int(r.integers(3))
            lot.n.append((f"feuillage_{e}_{m}", BQ[e, m], [round(float(w), 4) for w in Rotation.from_matrix(R3).as_quat()], P0[j] - .25 * ech * V.unit(v), float(ech * r.uniform(.85, 1.15))))
            total += len(BQ[e, m][0])
    print("arbres :", len(ARBRES), len(lot.n), "rameaux,", total, "triangles")
    return total


# ---------------------------------------------------------------- vue du ciel : matières `ciel_*`

def retrait(g, d):
    """Retrait d'un polygone. Le retrait en onglet rend parfois un polygone vide (défaut de la bibliothèque) : on le refait alors autrement."""
    for k in (dict(join_style=2, mitre_limit=2), dict(join_style=1), dict(join_style=3)):
        q = g.buffer(-d, **k)
        if q.area >= g.area - 1.2 * d * g.length - 1e-6:
            return q
    return g


def faces_simples(P, n, a, montre=None, ecart=.18, ferme=.12):
    """Réunit les triangles coplanaires d'une maison en polygones simples : [(normale, contours 3D triangulés, aire)].

    `montre(m, d, x, y, contour)` rend la part du plan déjà dessinée par la rue : elle est découpée, pour ne pas poser deux faces au même endroit."""
    import mapbox_earcut as E
    import shapely
    from shapely.geometry import Polygon

    L, par = [], {}
    c = P.mean(1)
    for i in np.argsort(-a):
        d = n[i] @ c[i]
        for k in par:
            if L[k][0] @ n[i] > .995 and abs(L[k][0] @ c[i] - L[k][1]) < ecart:
                par[k].append(i)
                break
        else:
            par[len(L)] = [i]
            L.append((n[i], d))
    R = []
    for k, i in par.items():
        if a[i].sum() < .3:
            continue
        m, d = L[k]
        x = np.cross([0, 0, 1.0], m) if abs(m[2]) < .95 else np.array([1.0, 0, 0])
        x = x - (x @ m) * m  # sans cela, les pans presque plats sont reposés de travers, en l'air
        x /= np.linalg.norm(x)
        y = np.cross(m, x)
        q = P[i] @ np.stack([x, y], 1)
        g = shapely.union_all([Polygon(t).buffer(ferme, join_style=2, mitre_limit=2) for t in q if Polygon(t).is_valid], grid_size=1e-4)
        g = shapely.union_all([retrait(o, ferme) for o in getattr(g, "geoms", [g])], grid_size=1e-4)
        for o in getattr(g, "geoms", [g]):
            if o.is_empty or o.area < .3:
                continue
            o = Polygon(o.exterior, [h for h in o.interiors if Polygon(h).area > 14]).buffer(0).simplify(.25 if o.area > 6 else .08)  # fenêtres et chiens-assis bouchés
            if m[2] > .3 and o.area > 6:  # encoche d'une lucarne trop près de l'arête : le pan passe dessous
                f = o.buffer(.85, join_style=2, mitre_limit=2).buffer(-.85, join_style=2, mitre_limit=2).difference(o.buffer(1e-3))
                f = [w.buffer(.02) for w in getattr(f, "geoms", [f]) if w.geom_type == "Polygon" and .3 < w.area < 4]
                v = shapely.union_all([o, *f], grid_size=1e-4) if f else o
                o = max(getattr(v, "geoms", [v]), key=lambda w: w.area)
            if montre and not o.is_empty:
                v = montre(m, d, x, y, o)
                if v is not None:
                    o = o.difference(v)
                    o = shapely.union_all([retrait(w, .16) for w in getattr(o, "geoms", [o]) if w.geom_type == "Polygon"], grid_size=1e-4).buffer(.2, join_style=2, mitre_limit=2).simplify(.1)
            for o in getattr(o, "geoms", [o]):
                if o.is_empty or o.geom_type != "Polygon" or o.area < .3:
                    continue
                A = [np.array(h.coords)[:-1] for h in (o.exterior, *o.interiors)]
                V = np.concatenate(A)
                t = E.triangulate_float64(V, np.cumsum([len(h) for h in A]).astype("u4")).reshape(-1, 3)
                X = (V[:, :1] * x + V[:, 1:] * y + m * d)[t]
                f = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) @ m < 0
                X[f] = X[f][:, ::-1]
                R.append((m, X, o.area))
    return R


class Montre:
    """Triangles déjà dessinés (lots de la rue, puis faces du ciel déjà posées), rangés pour retrouver ceux d'un plan."""

    def __init__(self, glbs):
        import shapely

        import decor as D

        X = np.concatenate([D.lire(p)[1] for p in glbs]).astype("f8")
        self.poser(X)
        self.arbre = shapely.STRtree(shapely.box(*X[..., :2].min(1).T, *X[..., :2].max(1).T))
        self.plus = []

    def poser(self, X):
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        self.X, self.n = X, n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]

    def part(self, tol):
        """Fonction pour faces_simples : réunion, dans le repère du plan, des triangles montrés à moins de `tol` m du plan."""
        import shapely

        def f(m, d, x, y, o):
            u0, v0, u1, v1 = o.bounds
            c = np.array([u * x + v * y + m * d for u in (u0, u1) for v in (v0, v1)])
            b = [*(c[:, :2].min(0) - .3), *(c[:, :2].max(0) + .3)]
            i = self.arbre.query(shapely.box(*b))
            i = i[self.n[i] @ m > .97]
            T = self.X[i]
            T = T[np.abs(T.mean(1) @ m - d) < tol]
            L = [T] if len(T) else []
            L += [q for e, k, q in self.plus if k @ m > .99 and e[0] < b[2] and e[2] > b[0] and e[1] < b[3] and e[3] > b[1] and np.abs(q.reshape(-1, 3) @ m - d).max() < .25]
            if not L:
                return None
            q = np.concatenate(L) @ np.stack([x, y], 1)
            e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
            k = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 2e-4
            if not k.any():
                return None
            return shapely.union_all(shapely.make_valid(shapely.polygons(q[k])).tolist(), grid_size=1e-4).buffer(.06, join_style=2, mitre_limit=2).buffer(-.02, join_style=2, mitre_limit=2)
        return f

    def envers(self, X, m):
        """Vrai si la rue a déjà, au même endroit, une face tournée de l'autre côté (intérieur d'un mur, sous-face d'un toit)."""
        import shapely

        q = X.reshape(-1, 3)
        i = self.arbre.query(shapely.box(*q[:, :2].min(0), *q[:, :2].max(0)))
        i = i[self.n[i] @ m < -.97]
        T = self.X[i]
        T = T[np.abs((T - q[0]) @ m).max(1) < .12]
        if not len(T):
            return False
        x = np.cross([0, 0, 1.0], m) if abs(m[2]) < .95 else np.array([1.0, 0, 0])
        x = x - (x @ m) * m
        x /= np.linalg.norm(x)
        e = np.stack([x, np.cross(m, x)], 1)
        a, b = (shapely.union_all([o for o in shapely.make_valid(shapely.polygons(u @ e)) if o.area > 1e-4], grid_size=1e-3) for u in (T, X))
        return a.intersection(b).area > .1

    def ajoute(self, X, m):
        q = X.reshape(-1, 3)
        self.plus.append(((*q[:, :2].min(0), *q[:, :2].max(0)), m, X))


def ton_toit(m, C, b):
    """Couleur d'un toit vu du ciel : la même que dans la rue (tuile noircie, suie)."""
    c = lin(np.asarray(C, "f8").reshape(-1, 3).mean(0))
    t = m in ("tuile_ancienne", "tuile_mecanique", "tuile_plate")
    g = c.mean()
    return (g + (c - g) * (.48 if t else .75)) * (.88 if t else 1) * (1 if b in NEUFS else .86) * .93


def peindre_sol(cote, demi, centre):
    """Plan peint de 1932 : cours, parcelles, rues et eau d'après data/ground/1932.json et le plan topographique."""
    import ground_data as G
    from shapely.geometry import Polygon

    R = json.loads((ROOT / "data" / "ground" / "1932.json").read_text())
    s = G.site()
    r = np.random.default_rng(12)
    im = np.ones((cote, cote, 3), "f4") * hexa("#8f8a80")
    px = cote / (2 * demi)

    def aplat(g, h):
        m = np.zeros((cote, cote), "u1")
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and not q.is_empty:
                f = lambda c: np.round((np.array(c)[:, :2] - centre + demi) * [px, 1] * [1, px]).astype("i4")
                cv2.fillPoly(m, [f(q.exterior.coords), *[f(i.coords) for i in q.interiors]], 1)
        im[m > 0] = hexa(h)

    T = dict(herbe="#66663f", terre="#857455", gravier="#a2957e", terre_herbe="#77704e", potager="#6d6a42", pave_gres="#867d73")
    aplat(s["P"], "#8a8172")
    for z in R["zones"]:
        q = G.shape_of(z).buffer(0)
        aplat(q, z.get("tint") if z.get("mat") not in ("herbe", "potager") else T[z["mat"]])
        if "potager" in str(z) or "jardins ouvriers" in z["nom"]:  # planches de culture, attestées sur la vue aérienne de 1932
            x0, y0, x1, y1 = q.bounds
            for x in np.arange(x0, x1, 7):
                for y in np.arange(y0, y1, 5):
                    o = Polygon([(x, y), (x + 6, y), (x + 6, y + 4.2), (x, y + 4.2)]).intersection(q)
                    if not o.is_empty and r.random() < .8:
                        aplat(o, ["#5f6539", "#6f6b40", "#7d6b4c", "#565c37", "#8b7a5a"][r.integers(5)])
    aplat(G.eau_avant("1932"), "#3f4a44")
    im *= np.exp(.10 * bruit(r, cote, cote, 40 * px) + .08 * bruit(r, cote, cote, 5 * px) + .07 * bruit(r, cote, cote, 2))[..., None].astype("f4")
    return im[::-1]  # nord en haut


def ciel(S, lot, mats, images, glbs):
    """Toits, murs arrière, cours et ville de 1932 vus du ciel ; la rue n'affiche pas ces mailles."""
    import assemble as A
    import mapbox_earcut as E
    import shapely
    import shell
    from shapely.geometry import Point, Polygon

    import decor as D

    deja, c0 = D.Deja(glbs), np.array([58, 122.0])
    r = np.random.default_rng(32)
    # murs : une travée de 3 m sur un étage de 3 m, la teinte vient de la maison
    f = np.ones((256, 256, 3), "f4") * .86
    for i in range(4):
        for j in range(4):
            y, x = 64 * i, 64 * j
            f[y + 10:y + 49, x + 17:x + 46] = .98
            f[y + 13:y + 46, x + 20:x + 43] = np.array([.075, .08, .085]) * r.uniform(.6, 1.8)
            if r.random() < .7:
                f[y + 12:y + 47, x + 8:x + 18] = f[y + 12:y + 47, x + 45:x + 55] = np.array([.36, .37, .31]) * r.uniform(.7, 1.2)
        f[64 * i + 60:64 * i + 63] *= .75
    f *= np.exp(.06 * bruit(r, 256, 256, 9))[..., None]
    images["ciel_mur"] = jpg(srgb(f), 80)
    t, k_t = neutre("tuile_ancienne", 512)
    b = np.exp(.22 * bruit(r, 512, 512, 60) + .12 * bruit(r, 512, 512, 14))[..., None]
    images["ciel_toit"] = jpg(srgb(np.clip(t * b, 0, 1)), 78)
    # toits plats, zinc, gravier, bitume : pas d'écailles ; un grain et de légères bandes de 1,6 m
    v = np.exp(.10 * bruit(r, 256, 256, 3) + .13 * bruit(r, 256, 256, 40))
    v[:, ::128] *= .72
    v[:, 1::128] *= 1.12
    images["ciel_plat"] = jpg(srgb(np.repeat(np.clip(v * .6, 0, 1)[..., None], 3, -1).astype("f4")), 72)
    demi, centre, cote = 330.0, np.array([58.0, 122.0]), 2048
    images["ciel_sol"] = jpg(srgb(peindre_sol(cote, demi, centre)), 80)
    v = np.exp(.35 * bruit(r, 512, 512, 6) + .25 * bruit(r, 512, 512, 30))[..., None] * lin([.47, .45, .38]) * .8
    images["ciel_loin"] = jpg(srgb(v), 72)
    for k in ("mur", "toit", "plat", "sol", "loin"):
        mats[f"ciel_{k}"] = dict(base=dict(img=f"ciel_{k}"), rough=.95)
    mats["ciel_arbre"] = dict(rough=1.0)

    def pose(mat, X, m, col):
        x = np.cross([0, 0, 1.0], m) if abs(m[2]) < .95 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(m, x)
        u, w = X @ x, X @ y
        uv = np.stack([u / 12, -(X[..., 2] - 3.2) / 12], -1) if mat == "ciel_mur" else np.stack([u, -w], -1) / 3.2
        lot.add(mat, X, np.tile(m, (len(X), 3, 1)), uv, np.tile(np.clip(col, .004, 1), (len(X), 3, 1)))

    P, dit = S["P"].astype("f8"), Montre(glbs)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(2 * a, 1e-12)[:, None]
    vus = laisse = 0
    faits = set()
    ton_t = {"tuile_ancienne": "#6f5044", "tuile_mecanique": "#764a3c", "tuile_plate": "#6b4c41", "ardoise": "#565a60", "zinc": "#85898a", "bitume": "#5d5a55", "cuivre": "#6f8f80"}
    ordre = np.argsort(S["B"], kind="stable")
    noms, deb = np.unique(S["B"][ordre], return_index=True)
    for b_, i in zip(noms, np.split(ordre, deb[1:])):
        if not b_:
            continue
        faits.add(b_)
        if np.hypot(*(P[i][..., :2].reshape(-1, 2) - c0).T).min() > 232 and P[i][..., 2].max() < 30:  # les grands monuments gardent leur forme
            faits.discard(b_)
            continue
        M = S["M"][i]
        i = i[(a[i] > .02) & (n[i, 2] > -.3) & ~np.isin(M, ["verre", "fer_forge", "metal", "tissu", "enseigne", "metal_peint"])]
        for m, X, s in faces_simples(P[i], n[i], a[i], dit.part(1.3 if b_ in AUTRES else .4)):
            toit = m[2] > .3
            loin = np.hypot(*(X.reshape(-1, 3)[:, :2].mean(0) - c0))
            if s < ((.5 if loin < 90 else 1.2 if loin < 150 else 4) if toit else (1.7 if loin < 90 else 5 if loin < 150 else 10)):  # un mur manquant de 1 m2 ne se voit pas
                laisse += 1
                continue
            j = i[(n[i] @ m > .99)]
            if toit:
                q = {}
                for u, z in zip(S["M"][j], a[j]):
                    q[u] = q.get(u, 0) + z
                u = max(q, key=q.get)
                e = j[S["M"][j] == u]
                ecaille = u.startswith("tuile") or u == "ardoise"
                col = ton_toit(u, S["C"][e], b_) / (k_t if ecaille else .6)
            else:
                e = j[np.isin(S["M"][j], list(ENDUIT))]
                col = lin(S["C"][e].mean((0, 1))) if len(e) else hexa("#9d8f7c")
                if col.mean() > .33 or col.max() < .2:  # même remplacement du blanc par défaut que dans `enduits`
                    col = hexa(TON.get(b_, TEINTES[hache(b_, len(TEINTES))])) * (.8 + .035 * hache(b_, 9, 1))
                g = col.mean()
                col = (g + (col - g) * .62) * min(1, .44 / g)
            dit.ajoute(X, m)
            pose(("ciel_toit" if ecaille else "ciel_plat") if toit else "ciel_mur", X + m * (.015 if dit.envers(X, m) else -.02), m, col)  # devant la face de dos, sinon elle garde ce mur dans le noir
            vus += 1
    print("ciel :", vus, "faces simples,", laisse, "restes trop petits laissés", {k: v for k, v in lot.tri().items() if k.startswith("ciel")})
    for T in (S,):  # verrières et châssis de toit : absents des façades (vitres debout seulement), ils laissaient des trous
        k = np.flatnonzero((T["M"] == "verre") & (n[:, 2] > .3) & (a > .05) & (np.hypot(*(P.mean(1)[:, :2] - c0).T) < 232))
        for i in k:
            pose("ciel_plat", P[i][None] + n[i] * .01, n[i], np.array([.10, .12, .14]) / .6)
        print("verrières :", len(k), "triangles")
    # au-delà : emprises réelles de 1932, toits à deux pans
    tb = shell.table()
    for bl in sorted(tb.block.dropna().unique()):
        for i, _, f_ in A.present(bl, 1932):
            g = tb.geometry[i] if i in tb.index else Polygon(f_["mass"]["footprint"])
            d = g.distance(Point(*c0))
            if i in faits or d < 1 or d > 1100:
                continue
            for q in getattr(g, "geoms", [g]):
                q = shapely.geometry.polygon.orient(q.buffer(0).simplify(1.5))
                if q.geom_type != "Polygon" or q.area < 40:
                    continue
                h = haut(i, f_, tb)
                b4 = np.array(q.minimum_rotated_rectangle.exterior.coords)[:4]
                p = np.array(q.exterior.coords)[:-1, :2]
                col = hexa(TEINTES[hache(i, len(TEINTES))]) * .8
                plein = q.area / max(Polygon(b4).area, 1)
                pt = b4 if plein > .8 else p
                if Polygon(pt).exterior.is_ccw is False:
                    pt = pt[::-1]
                eg = h - min(4.5, .3 * h)
                if plein > .8:
                    if math.dist(pt[0], pt[1]) < math.dist(pt[1], pt[2]):
                        pt = np.roll(pt, -1, 0)
                    f0, f1 = (pt[1] + pt[2]) / 2, (pt[3] + pt[0]) / 2
                    A4 = [(*z, eg) for z in pt]
                    e0, e1 = (*f0, h), (*f1, h)
                    T = [[A4[0], A4[1], e0], [A4[0], e0, e1], [A4[2], A4[3], e1], [A4[2], e1, e0]]
                    mur = [[A4[1], A4[2], e0], [A4[3], A4[0], e1]]
                else:
                    T = np.c_[p, np.full(len(p), h - 1.5)][E.triangulate_float64(p, np.uint32([len(p)])).reshape(-1, 3)].tolist()
                    mur, eg = [], h - 1.5
                ct = hexa(["#5f524c", "#604d45", "#55575c"][min(2, hache(i, 7, 7) // 3)]) * .95 / k_t
                for L, mat, cc in ((T, "ciel_toit", ct), (mur, "ciel_mur", col)):
                    for X in L:
                        X = np.array(X, "f8")
                        m = np.cross(X[1] - X[0], X[2] - X[0])
                        if np.linalg.norm(m) < 1e-6:
                            continue
                        if mat == "ciel_toit" and m[2] < 0:
                            X, m = X[::-1], -m
                        pose(mat, X[None], m / np.linalg.norm(m), cc)
                for u, w in zip(pt, np.roll(pt, -1, 0)):
                    if math.dist(u, w) < 1.5:
                        continue
                    X = np.array([(*u, 1.5), (*w, 1.5), (*w, eg), (*u, eg)])
                    m = np.cross(X[1] - X[0], X[2] - X[0])
                    pose("ciel_mur", X[[[0, 1, 2], [0, 2, 3]]], m / np.linalg.norm(m), col)
    # sols
    sol_uv = lambda q: np.c_[(q[:, 0] - centre[0] + demi), (centre[1] + demi - q[:, 1])] / (2 * demi)

    def dalle(mat, q, uv, c=1.0):
        q = np.array(q, "f8")
        if np.cross(q[1] - q[0], q[2] - q[0])[2] < 0:
            q = q[::-1]
        lot.add(mat, q[[0, 1, 2, 0, 2, 3]], np.tile([0, 0, 1.0], (6, 1)), uv(q)[[0, 1, 2, 0, 2, 3]], np.full((6, 3), c))

    D.sol_ciel(deja, lambda q: dalle("ciel_sol", q, sol_uv))
    t = np.radians(np.arange(0, 361, 15))
    for r0, r1, z in ((255, 325, 2.6), (322, 1200, 2.9), (1200, 6000, 2.9), (6000, 30000, 2.9)):
        for u, w in zip(t[:-1], t[1:]):
            q = [(58 + s * math.sin(b), 122 + s * math.cos(b), z) for s, b in ((r1, u), (r1, w), (r0, w), (r0, u))]
            dalle("ciel_sol" if r1 == 325 else "ciel_loin", q, sol_uv if r1 == 325 else lambda q: q[:, :2] / 260)
    couronnes(lot, deja)
    print("ciel :", {k: v for k, v in lot.tri().items() if k.startswith("ciel")}, "total", sum(v for k, v in lot.tri().items() if k.startswith("ciel")))


def haut(i, f, tb):
    """Hauteur du faîte : maquette, sinon fiche."""
    if i in tb.index and "zmax" in tb.columns:
        return float(tb.zmax[i])
    m = f["mass"]
    return float(m.get("ridge") or m.get("eave", 9) + 3)


def couronnes(lot, deja):
    """Arbres des cours et jardins : place et taille supposées, dans les seules zones d'herbe et de jardin relevées sur la vue de 1932."""
    import ground_data as G
    from shapely.geometry import Point

    R, r, N = json.loads((ROOT / "data" / "ground" / "1932.json").read_text()), np.random.default_rng(5), 0
    for z in R["zones"]:
        q = G.shape_of(z).buffer(-1.5)
        if q.is_empty or z.get("mat") not in ("herbe", "terre_herbe", "potager") and "jardin" not in z["nom"] or q.distance(Point(58, 122)) > 230:
            continue
        x0, y0, x1, y1 = q.bounds
        for _ in range(min(26, max(1, int(q.area / 130)))):
            x, y = r.uniform(x0, x1), r.uniform(y0, y1)
            if not q.contains(Point(x, y)) or any(math.dist((x, y), a[:2]) < 5 for a in ARBRES + JARDINS):
                continue
            H, m = r.uniform(4, 8.5), 7
            Rr, h, t = H * .34, H * .72, np.arange(m) * 2 * math.pi / m + r.uniform(0, 6)
            an = [np.array([(x + math.sin(k) * Rr * f, y + math.cos(k) * Rr * f, 3 + H - h * e) for k in t]) * 1.0 for f, e in ((.62, .12), (1.0, .5), (.5, .97))]
            for a in an:
                a[:, :2] += r.normal(0, .12 * Rr, (m, 2))
            T, o = [], np.array([x, y, 3 + H - h * .55])
            for k in range(m):
                p = (k + 1) % m
                T += [[an[0][p], an[0][k], (x, y, 3 + H)]] + [w for u, v in zip(an[:-1], an[1:]) for w in ([v[p], v[k], u[k]], [v[p], u[k], u[p]])]
            T = np.array(T)
            f = np.einsum("ij,ij->i", np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), T.mean(1) - o) < 0
            T[f] = T[f][:, ::-1]
            nr = T - o
            c = hexa(["#5d6236", "#6f6a35", "#7c6a34", "#55592f"][r.integers(4)]) * .8
            lot.add("ciel_arbre", T, nr / np.linalg.norm(nr, axis=-1, keepdims=True), T[..., :2] / 3, c * (.75 + .5 * np.clip((T[..., 2:] - 3) / H, 0, 1)) * r.uniform(.85, 1.15, (len(T), 3, 1)))
            N += 1
    print("couronnes :", N)





def rectifier(S):
    """Deux corrections de forme lues sur les photos calées de 1941 et 1942 (écarts mesurés, voir sources)."""
    P, b, m = S["P"], S["B"], S["M"]
    c = P.mean(1)
    # no 5 : la souche est au milieu de l'aile arrière (croisement de deux photos), pas au bout du faîtage sur rue
    k = (b == "2B813075") & (m == "brique") & (c[:, 2] > 12.1) & (c[:, 0] > 76.3) & (c[:, 0] < 78.4) & (c[:, 1] > 92.8)
    Q = P[k]
    if len(Q):
        o = (Q.reshape(-1, 3).min(0) + Q.reshape(-1, 3).max(0)) / 2
        z0, z1 = Q[:, :, 2].min(), Q[:, :, 2].max()
        Q[:, :, :2] += np.array([82.5, 87.9]) - o[:2]
        Q[:, :, 2] = 13.0 + (Q[:, :, 2] - z0) * (16.4 - 13.0) / (z1 - z0)
        P[k] = Q
        print("souche du 5 déplacée :", len(Q), "faces")
    # Immeuble courbe : les bandes de plancher du pignon sont vraies (photo de 1942), mais fines, inégales et à peine plus claires que la brique.
    C, n = S["C"], np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    g = (b == "2B813334") & (m == "enduit_ancien") & (n[:, 1] > .7) & (c[:, 1] > 60) & (c[:, 2] > 5) & (c[:, 0] < 53)
    m[g] = "brique_ancienne"
    C[g] = (np.array([.56, .50, .45]) * np.random.default_rng(42).uniform(.82, 1.06, (int(g.sum()), 1)))[:, None]
    # sa façade : enduit et grès un peu passés, ton supposé (gris moyen sur la photo)
    k = (b == "2B813334") & np.isin(m, ["enduit_lisse", "enduit_ancien", "gres_taille"])
    C[k] = C[k] * np.array([.84, .80, .74])
    # no 7 : en 1941 son mur mitoyen ne se voit pas depuis la place ; il fuit dans l'axe du regard (azimut 130)
    k = b == "2B813079"
    Q = P[k]
    x, y = Q[:, :, 0] - 80.6, Q[:, :, 1] - 98.1
    u, q = x * .888 + y * .46, np.maximum(x * .46 - y * .888, 0)
    d = .235 * q * np.clip(1 - (u - .2 * q) / 5.9, 0, 1)
    Q[:, :, 0] += .888 * d
    Q[:, :, 1] += .46 * d
    P[k] = Q
    n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    S["N"][k] = n[:, None] if S["N"].ndim == 3 else n
    # et la fente de ce mur au-dessus du toit du no 5 : un panneau 5 cm en retrait
    i0, i1 = np.array([80.62, 98.02]), np.array([87.84, 92.05])
    t = (i1 - i0) / math.dist(i0, i1)
    v = np.array([t[1], -t[0]])  # vers le no 5
    i0, i1 = i0 - v * .05, i1 - v * .05
    q = np.array([[*i0, 13.6], [*i1, 13.6], [*i1, 14.7], [*i0, 14.7]])
    X = q[[0, 1, 2, 0, 2, 3]].reshape(2, 3, 3)
    if np.cross(X[0, 1] - X[0, 0], X[0, 2] - X[0, 0])[:2] @ v < 0:
        X = X[:, ::-1]
    # et entre l'angle de sa façade et ce mur, sur 35 cm : un pan de mur
    j0, j1 = np.array([80.60, 98.12]), np.array([81.02, 97.70])
    g = np.array([[*j0, 8.0], [*j1, 8.0], [*j1, 14.7], [*j0, 14.7]])[[0, 1, 2, 0, 2, 3]].reshape(2, 3, 3)
    if np.cross(g[0, 1] - g[0, 0], g[0, 2] - g[0, 0])[:2] @ v < 0:
        g = g[:, ::-1]
    X = np.concatenate([X, g])
    e = np.flatnonzero((b == "2B813079") & np.isin(m, ["enduit_ancien", "enduit_lisse"]))
    ajout = dict(P=X, N=np.tile(np.r_[v, 0], (4, 3, 1)), UV=np.stack([(X[..., :2] @ t), X[..., 2]], -1), C=np.tile(np.median(S["C"][e].reshape(-1, 3), 0), (4, 3, 1)), M=np.full(4, "enduit_ancien"), B=np.full(4, "2B813079"))
    for x, w in ajout.items():
        S[x] = np.concatenate([S[x], w.astype(S[x].dtype) if x not in ("M", "B") else w])
    souches(S)
    dos_des_baies(S)
    return S


def main():
    ilots()
    ilots_loin()
    S = trier("--tri" in sys.argv or "--ilots" in sys.argv)
    S = rectifier(completer(S))
    P = S["P"].astype("f8")
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(n, axis=1)
    n /= np.maximum(a, 1e-12)[:, None]
    a /= 2
    lot, mats, images = Lot(), {}, {}
    debout = np.abs(n[:, 2]) < .3
    M = S["M"]
    s = np.where(np.isin(M, list(ENDUIT)) & debout)[0]
    Q, K, A, px = enduits(S, a, n, s)
    images["murs"] = jpg(srgb(A), 82)
    images["vitres"] = jpg(srgb(planche_vitres()), 84)
    images["enduit_n"] = jpg(scan("enduit_ancien", 512, "normal"), 80)
    for k in range(5):
        i = K == k
        mats[f"d32_mur{k}"] = dict(base=dict(img="murs"), rough=.93, **(dict(normal=dict(img="enduit_n", rep=round(N / (px[k] * TAILLE["enduit_ancien"]), 3), scale=.8)) if k < 2 else {}))
        if i.any():
            lot.add(f"d32_mur{k}", P[s[i]], S["N"][s[i]], Q[i])
    reste = np.ones(len(P), bool)
    reste[s[K >= 0]] = False
    v = np.where((M == "verre") & debout)[0]
    vitres(S, a, n, v, lot)
    reste[M == "verre"] = False
    reste[~np.isin(M, list(VERS))] = False
    print("laissé :", Counter(M[~np.isin(M, list(VERS) + ["verre"])].tolist()))
    k0 = {}
    for m, (t, c, rel, rug, met) in CARREAUX.items():
        im, k0[m] = neutre(t, c)
        images[m] = jpg(srgb(im), 80)
        mats[m] = dict(base=dict(img=m), rough=rug, metal=met)
        if rel:
            images[m + "_n"] = jpg(scan(t, min(c, 512), "normal"), 80)
            mats[m]["normal"] = dict(img=m + "_n", scale=rel)
    im = planche_volet()
    images["volet"], k0["d32_volet"] = jpg(srgb(im), 84), float(im.mean())
    mats["d32_volet"] = dict(base=dict(img="volet"), rough=.8)
    im = planche_peinte()
    images["planche"], k0["d32_planche"] = jpg(srgb(im), 84), float(im.mean())
    mats["d32_planche"] = dict(base=dict(img="planche"), rough=.8)
    reste[menuiseries(S, a, n, lot, k0)] = False
    relief(S, n, a, lot, k0)
    combles(S, n, a, lot, k0)
    mats |= {"d32_fer": dict(rough=.55), "d32_toile": dict(rough=1.0), "d32_vitre": dict(base=dict(img="vitres"), rough=.32), "verre_decor": dict(color=(.03, .035, .04), rough=.06)}
    r = np.random.default_rng(8)
    X = np.random.default_rng(2).normal(0, .5, (6, 3))
    f = np.exp(.045 * np.sin(P @ X.T + r.uniform(0, 6, 6)).sum(-1))  # nuance lente dans l'espace, sans couture
    f *= 1 - .22 * np.exp(-np.maximum(P[..., 2] - 3.2, 0) / .5) * debout[:, None]
    col = lin(S["C"]) * f[..., None]
    g = col.mean(-1, keepdims=True)
    tuile = np.isin(M, ["tuile_ancienne", "tuile_mecanique", "tuile_plate"])[:, None, None]  # tuiles noircies par la fumée : moins orange
    col = (g + (col - g) * np.where(tuile, .48, .75)) * np.where(tuile, .88, 1) * np.where(np.isin(S["B"], list(NEUFS)), 1, .86)[:, None, None]  # suie
    nom = np.array([VERS.get(m, "") for m in M])
    for m in sorted(set(nom[reste])):
        i = reste & (nom == m)
        T = TAILLE[CARREAUX[m][0]] if m in CARREAUX else 1
        uv = S["UV"][i].astype("f8") * [1, -1] / T
        lot.add(m, P[i], S["N"][i], uv, np.clip(col[i] / k0.get(m, 1), .004, 1))
    sol(lot)
    for q in lot.g.get("d32_sol", []):
        q[3][:] = np.clip(q[3] / k0["d32_sol"], 0, 1)
    place(lot, hauteur())
    fe = arbres(lot, mats, images)
    ecrire(RUE, lot, mats, images)  # la rue seule : sert aux rendus et au calcul de ce que la rue montre déjà
    T_ = [scene(), scene_loin()]
    ciel({k: np.concatenate([q[k] for q in T_]) for k in ("P", "C", "M", "B")}, lot, mats, images, [RUE, *(OUT.with_name(f"{k}.glb") for k in ("f1", "f2", "f3", "sol"))])
    ecrire(OUT, lot, mats, images)
    t = lot.tri()
    print(t, len(lot.v), "vitres ;", sum(t.values()) + 2 * len(lot.v) + fe, "triangles,", round(OUT.stat().st_size / 1e6, 2), "Mo ; images", round(sum(map(len, images.values())) / 1e6, 2), "Mo")


if __name__ == "__main__":
    main()
