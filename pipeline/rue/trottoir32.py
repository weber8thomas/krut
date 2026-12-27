"""Trottoir coulé du 4 en 1932 : bandes de coulée, joints, tranchées rebouchées, plaques de fonte (tout supposé).

Retouche build/rue-1932/sol.glb en place, sans refaire le sol : les taches floues peintes aux sommets sont adoucies, puis
la surface est recoupée le long des joints pour que chaque bande ait son ton et un bord net. Ne s'applique qu'une fois.
Usage : PYTHONPATH=pipeline python pipeline/rue/trottoir32.py [entrée.glb]
"""
from __future__ import annotations

import json
import math
import struct
import sys

import numpy as np
import shapely
from config import ROOT
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

SOL = ROOT / "build" / "rue-1932" / "sol.glb"
MARQUE = "trottoir32"
# Tranchées et reprises : axe, largeur, ton. Posées là où l'on passe, entre la façade du 4 et la bordure. Supposées.
TRANCHEES = [([(57.2, 104.6), (60.4, 109.9)], .72, .74), ([(61.9, 101.2), (64.6, 102.3)], .55, 1.16), ([(50.2, 103.2), (45.1, 104.9)], .65, .78),
             ([(60.0, 104.2), (61.7, 105.6)], 1.25, .86), ([(66.0, 94.0), (68.0, 95.0)], .8, .8), ([(54.6, 108.2), (56.2, 108.4)], 1.1, 1.15)]
REGARDS = [(61.35, 107.15, .31), (47.3, 100.6, .31)]  # x, y, rayon
CLES = [(62.75, 104.9), (59.0, 108.0), (63.9, 101.9), (49.3, 109.6)]  # bouches à clé


def lire(f):
    b = f.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def acces(g, B, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    t, m = np.dtype({5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]]), {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    return np.ndarray((a["count"], m), t, B, v.get("byteOffset", 0) + a.get("byteOffset", 0), (v.get("byteStride", t.itemsize * m), t.itemsize)).copy()


def joints(P, F):
    """Fentes droites déjà posées en travers du trottoir : ce sont les reprises de coulée."""
    e = np.r_[F[:, :2], F[:, 1:]]
    k, l = connected_components(coo_matrix((np.ones(len(e)), e.T), (len(P),) * 2), False)
    L = []
    for i in range(k):
        p = P[l == i][:, :2]
        if len(p) < 40:
            continue
        s = np.linalg.svd(p - p.mean(0), compute_uv=False)
        if s[1] < .02 * s[0]:
            L.append((p[0], p[len(p) // 2 - 1]))
    return L


def main():
    f = ROOT / sys.argv[1] if len(sys.argv) > 1 else SOL
    g, B = lire(f)
    if MARQUE in g["asset"].get("extras", {}):
        print("déjà fait")
        return
    nm = [m["name"] for m in g["materials"]]
    prim = {(x["name"], nm[q["material"]]): q for x in g["meshes"] for q in x["primitives"]}
    q = prim["sol_asphalte_proche", "sol_asphalte"]
    P, N, UV, C = (acces(g, B, q["attributes"][k]).astype("f8") for k in ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0"))
    F = acces(g, B, q["indices"]).reshape(-1, 3).astype(int)
    X = P[:, [0, 2]] * [1, -1]
    C = C[:, :3] / 65535
    aire = lambda Q: np.abs((Q[F[:, 1]] - Q[F[:, 0]])[:, 0] * (Q[F[:, 2]] - Q[F[:, 0]])[:, 1] - (Q[F[:, 1]] - Q[F[:, 0]])[:, 1] * (Q[F[:, 2]] - Q[F[:, 0]])[:, 0]).sum()
    ech = math.sqrt(aire(UV) / aire(X))  # images par mètre
    print("image du sol :", round(1 / ech, 2), "m")
    sol = shapely.union_all([Polygon(X[t]) for t in F], grid_size=.001)
    qf = prim["semis", "sol_fente"]
    pf, ff = acces(g, B, qf["attributes"]["POSITION"])[:, [0, 2, 1]] * [1, -1, 1], acces(g, B, qf["indices"]).reshape(-1, 3).astype(int)
    J = joints(pf.astype("f8"), ff)
    dedans = [b for a, b in J if 1.5 < np.hypot(*(b - a))]
    traits = [LineString([a - (b - a) * .08, b + (b - a) / np.hypot(*(b - a)) * .02]) for a, b in J]
    traits.append(LineString([p for p in dedans if np.hypot(*(p - [56, 104])) < 9]))  # joint filant entre les bandes et la façade
    T = [(LineString(l).buffer(w / 2, cap_style=2).intersection(sol), t) for l, w, t in TRANCHEES]
    ligne = unary_union([*traits, *[t.exterior for t, _ in T if t.geom_type == "Polygon"]])
    fer = unary_union([Point(x, y).buffer(r + .13, quad_segs=2) for x, y, r in REGARDS])  # reprise de mortier autour des regards
    joint = ligne.buffer(.0085, cap_style=2, quad_segs=1).intersection(sol)
    x0, y0, x1, y1 = sol.bounds
    pas = .9
    grille = [LineString([(x, y0 - 1), (x, y1 + 1)]) for x in np.arange(x0 + .4, x1, pas)] + [LineString([(x0 - 1, y), (x1 + 1, y)]) for y in np.arange(y0 + .37, y1, pas)]
    bord = shapely.boundary(sol)
    N_ = shapely.union_all([bord, shapely.boundary(joint), *[shapely.boundary(t) for t, _ in T], shapely.boundary(fer), shapely.union_all(grille).intersection(sol)], grid_size=.001)
    cel = [c for c in polygonize(N_) if sol.contains(c.representative_point())]
    cz = np.array([c.representative_point().coords[0] for c in cel])
    # bandes : surfaces entre les joints
    bandes = [b for b in polygonize(shapely.union_all([bord, *traits], grid_size=.001))]
    r = np.random.default_rng(32)
    ton, lot = np.ones(len(cel)), np.zeros(len(cel), int)
    for k, b in enumerate(bandes):
        lot[shapely.contains_xy(b, *cz.T)] = k
        ton[shapely.contains_xy(b, *cz.T)] = 1 + (r.normal(0, .075) if b.area < 60 else 0)
    for k, (t, v) in enumerate(T):
        lot[shapely.contains_xy(t, *cz.T)] = len(bandes) + k
        ton[shapely.contains_xy(t, *cz.T)] = v
    ton[shapely.contains_xy(fer, *cz.T)] = 1.22
    dj = shapely.contains_xy(joint, *cz.T)
    ton[dj] = .34
    # hauteur, normale et saleté lues sur l'ancienne surface
    u, i = np.unique(X.round(4), axis=0, return_index=True)
    V = np.c_[P[i, 1], N[i], np.log(np.maximum(C[i], 1e-3))]
    lis, pres = LinearNDInterpolator(u, V), NearestNDInterpolator(u, V)
    S_, t_ = [], []
    for c, v, k in zip(cel, ton, lot):
        for t in shapely.constrained_delaunay_triangles(c).geoms:
            p = np.array(t.exterior.coords)[:3]
            if t.area > 1e-7:
                S_.append(p if t.exterior.is_ccw else p[::-1])
                t_.append((v, k))
    S_, t_ = np.array(S_), np.repeat(t_, 3, 0)
    a, inv = np.unique(np.c_[S_.reshape(-1, 2).round(4), t_], axis=0, return_inverse=True)
    W = lis(a[:, :2])
    W = np.where(np.isfinite(W), W, pres(a[:, :2]))
    m = np.log(np.maximum(C, 1e-3)).mean(0)
    # la saleté garde ses grandes masses, mais trois fois moins marquées ; petites variations nettes par-dessus
    col = np.exp(m + .33 * (W[:, 4:] - m) + r.normal(0, .02, (len(a), 1))) * a[:, 2:3]
    no = W[:, 1:4] / np.linalg.norm(W[:, 1:4], axis=1)[:, None]
    dec, w = r.random((len(bandes) + len(T), 2)), a[:, 3].astype(int)  # chaque coulée a son propre grain
    uv = a[:, :2] @ np.array([[.96, .28], [-.28, .96]]) * ech + dec[w]
    neuf = dict(POSITION=np.c_[a[:, 0], W[:, 0], -a[:, 1]].astype("<f4"), NORMAL=no.astype("<f4"), TEXCOORD_0=uv.astype("<f4"),
                COLOR_0=np.c_[np.clip(col, 0, 1) * 65535 + .5, np.full(len(a), 65535)].astype("<u2"))
    haut = lambda x, y: float(lis([[x, y]])[0, 0]) if np.isfinite(lis([[x, y]])[0, 0]) else float(pres([[x, y]])[0, 0])
    B = bytearray(B)

    def pose(q, D, idx):
        def vue(d, cible):
            B.extend(b"\0" * (-len(B) % 4))
            g["bufferViews"].append(dict(buffer=0, byteOffset=len(B), byteLength=len(d), target=cible))
            B.extend(d)
            return len(g["bufferViews"]) - 1
        for k, v in D.items():
            v = np.ascontiguousarray(v)
            o = dict(bufferView=vue(v.tobytes(), 34962), componentType=5123 if v.dtype == "<u2" else 5126, count=len(v), type=f"VEC{v.shape[1]}")
            if v.dtype == "<u2":
                o["normalized"] = True
            if k == "POSITION":
                o |= dict(min=v.min(0).tolist(), max=v.max(0).tolist())
            g["accessors"].append(o)
            q["attributes"][k] = len(g["accessors"]) - 1
        g["accessors"].append(dict(bufferView=vue(np.asarray(idx, "<u4").tobytes(), 34963), componentType=5125, count=int(np.size(idx)), type="SCALAR"))
        q["indices"] = len(g["accessors"]) - 1

    pose(q, neuf, inv.reshape(-1))
    # fonte : regards et bouches à clé, ajoutés à la grille existante
    q = prim["mobilier_grille", "mobilier_fonte"]
    D = {k: [acces(g, B, q["attributes"][k])] for k in q["attributes"]}
    I, k0 = [acces(g, B, q["indices"]).reshape(-1).astype(int)], len(D["POSITION"][0])

    def boite(c, a, b, h, z):
        nonlocal k0
        ca, sa = math.cos(a), math.sin(a)
        X_, Y_ = np.array([ca, sa, 0]), np.array([-sa, ca, 0])
        o = np.array([*c, z])
        p = lambda i, j, k: o + X_ * b[0] * i + Y_ * b[1] * j + np.array([0, 0, h * k])
        for w, n in ((((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), (0, 0, 1)), (((-1, -1, 0), (1, -1, 0), (1, -1, 1), (-1, -1, 1)), -Y_), (((1, -1, 0), (1, 1, 0), (1, 1, 1), (1, -1, 1)), X_),
                     (((1, 1, 0), (-1, 1, 0), (-1, 1, 1), (1, 1, 1)), Y_), (((-1, 1, 0), (-1, -1, 0), (-1, -1, 1), (-1, 1, 1)), -X_)):
            D["POSITION"].append(np.array([p(*x) for x in w])[:, [0, 2, 1]] * [1, 1, -1])
            D["NORMAL"].append(np.tile(np.array(n, float)[[0, 2, 1]] * [1, 1, -1], (4, 1)))
            D["TEXCOORD_0"].append(np.zeros((4, 2)))
            I.append(np.array([0, 1, 2, 0, 2, 3]) + k0)
            k0 += 4

    def disque(x, y, r0, r1, z):
        nonlocal k0
        w = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        p = np.r_[np.c_[x + r0 * np.cos(w), y + r0 * np.sin(w)], np.c_[x + r1 * np.cos(w), y + r1 * np.sin(w)]]
        D["POSITION"].append(np.c_[p[:, 0], np.full(len(p), z), -p[:, 1]])
        D["NORMAL"].append(np.tile([0, 1, 0], (len(p), 1)))
        D["TEXCOORD_0"].append(np.zeros((len(p), 2)))
        i, j = np.arange(28), (np.arange(28) + 1) % 28
        I.append(np.c_[i, i + 28, j + 28, i, j + 28, j].reshape(-1) + k0)
        k0 += len(p)

    for x, y, R in REGARDS:
        z = haut(x, y) + .006
        disque(x, y, 0, R - .02, z), disque(x, y, R - .008, R + .035, z + .003)
        for i in np.arange(-R + .05, R - .03, .062):  # pointes de diamant, sans aucune inscription
            for j in np.arange(-R + .05, R - .03, .062):
                if math.hypot(i, j) < R - .055:
                    boite((x + i, y + j), .6, (.019, .019), .006, z)
    for x, y in CLES:
        z = haut(x, y) + .005
        disque(x, y, 0, .062, z), disque(x, y, .068, .088, z + .003), boite((x, y), .4, (.035, .008), .005, z)
    pose(q, {k: np.concatenate(v).astype("<f4") for k, v in D.items()}, np.concatenate(I))
    # tampon refait : seulement ce qui sert encore
    use, sert = sorted({i for x in g["meshes"] for q in x["primitives"] for i in (*q["attributes"].values(), q["indices"])}), []
    num = {a: i for i, a in enumerate(use)}
    g["accessors"] = [g["accessors"][i] for i in use]
    for x in g["meshes"]:
        for q in x["primitives"]:
            q["attributes"], q["indices"] = {k: num[v] for k, v in q["attributes"].items()}, num[q["indices"]]
    sert = sorted({a["bufferView"] for a in g["accessors"]} | {i["bufferView"] for i in g.get("images", [])})
    num, neuves, Z = {a: i for i, a in enumerate(sert)}, [], bytearray()
    for i in sert:
        v = dict(g["bufferViews"][i])
        o = v.get("byteOffset", 0)
        Z.extend(b"\0" * (-len(Z) % 4))
        v["byteOffset"] = len(Z)
        Z.extend(B[o:o + v["byteLength"]])
        neuves.append(v)
    g["bufferViews"] = neuves
    for a in [*g["accessors"], *g.get("images", [])]:
        a["bufferView"] = num[a["bufferView"]]
    Z.extend(b"\0" * (-len(Z) % 4))
    g["buffers"], g["asset"]["extras"] = [dict(byteLength=len(Z))], {**g["asset"].get("extras", {}), MARQUE: True}
    j = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    SOL.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(Z)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(Z), b"BIN\0") + bytes(Z))
    print("trottoir :", len(F), "->", len(S_), "triangles,", len(J), "joints,", len(bandes), "bandes ; aire", round(sol.area, 1), round(float(sum(c.area for c in cel)), 1), "; fonte", sum(map(len, I)) // 3, ";", round(SOL.stat().st_size / 1e6, 2), "Mo")


if __name__ == "__main__":
    main()
