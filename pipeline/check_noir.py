"""Surfaces visibles mais noires : exposées à l'air libre et pourtant sans lumière. Révèle murs en trop, trous et pages mal lues.

    python pipeline/check_noir.py 1932 B114 [B099 ...]

Lit build/<époque>/<îlot>_lod0.glb (sortie brute d'assemble.py) et la page de lumière. Coordonnées affichées : repère local.
"""
import json
import struct
import sys

import cv2
import numpy as np
from config import ROOT
import bpy  # noqa: F401  (rend mathutils disponible)
from mathutils.bvhtree import BVHTree

CT = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)
SKIP = ("feuillage", "herbe", "verre", "eau", "terre")


def load(path):
    """[(matière, P (N,3,3), lumière ou None, UV de page ou None)]"""
    b = path.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, B = json.loads(b[20:20 + n]), memoryview(b)[28 + n:]

    def acc(i):
        a = j["accessors"][i]
        v, t, k = j["bufferViews"][a["bufferView"]], np.dtype(CT[a["componentType"]]), NC[a["type"]]
        s = v.get("byteStride") or t.itemsize * k
        r = np.ndarray((a["count"], k), t, B, v.get("byteOffset", 0) + a.get("byteOffset", 0), (s, t.itemsize)).copy()
        return r / np.iinfo(t).max if a.get("normalized") else r
    for m in j["meshes"]:
        for q in m["primitives"]:
            A, I = q["attributes"], acc(q["indices"]).ravel().reshape(-1, 3)
            P = acc(A["POSITION"]).astype(float)[I]
            P = np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)
            yield (j["materials"][q["material"]]["name"], P,
                   (acc(A["COLOR_1"])[I][..., :3] ** 2 * 4).mean(-1) if "COLOR_1" in A else None, acc(A["TEXCOORD_1"])[I] if "TEXCOORD_1" in A else None)


def check(epoch, block, least=0.02, dark=0.012, rays=48):
    parts = list(load(ROOT / "build" / epoch / f"{block}_lod0.glb"))
    page = cv2.imread(str(ROOT / "web" / "public" / "models" / epoch / f"{block}_lod0_lm.webp"), -1)
    page = (page[..., :3].max(-1) / 255.0) ** 2.2 * 4
    H, W = page.shape
    P, L, M = [], [], []
    g = np.array([(a, b, 1 - a - b) for a in (0.1, 0.35, 0.6) for b in (0.1, 0.35, 0.6) if a + b < 0.95])
    for name, p, vx, uv in parts:
        if vx is None:
            s = np.einsum("kb,ibj->ikj", g, uv)
            x, y = np.clip((s[..., 0] * W).astype(int), 0, W - 1), np.clip((s[..., 1] * H).astype(int), 0, H - 1)
            vx = page[y, x]
        P.append(p), L.append(vx.mean(1)), M.append(np.full(len(p), name))
    P, L, M = np.concatenate(P), np.concatenate(L), np.concatenate(M)
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ar = np.linalg.norm(N, axis=1) / 2
    N /= np.maximum(2 * ar, 1e-12)[:, None]
    cand = np.flatnonzero((L < dark) & (ar > least) & (N[:, 2] > -0.5) & ~np.isin(M, SKIP))
    solid = ~np.isin(M, ("feuillage", "verre"))
    # Les îlots voisins font aussi de l'ombre : une maison peut déborder dans la cellule d'à côté.
    near = [p for f in sorted((ROOT / "build" / epoch).glob("B*_lod2.glb")) if not f.name.startswith(block) for name, p, *_ in load(f) if name not in SKIP]
    lo, hi = P.min((0, 1)) - 60, P.max((0, 1)) + 60
    near = [p[((p > lo) & (p < hi)).all((1, 2))] for p in near]
    S = np.concatenate([P[solid], *near])
    tree = BVHTree.FromPolygons(S.reshape(-1, 3).tolist(), np.arange(len(S) * 3).reshape(-1, 3).tolist())
    rng = np.random.default_rng(1)
    v = rng.normal(size=(rays, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    out = []
    for i in cand:
        c, n = P[i].mean(0) + N[i] * 0.01, N[i]
        free = 0
        for d in v:
            d = d if d @ n > 0 else -d
            if d @ n > 0.1 and d[2] > 0.02:
                free += tree.ray_cast(c.tolist(), d.tolist(), 400.0)[0] is None
        if free / rays > 0.25:
            out.append((ar[i], M[i], c.round(2).tolist(), round(free / rays, 2), round(float(L[i]), 4)))
    out.sort(key=lambda r: -r[0])
    print(f"{block} {epoch} : {len(out)} triangles noirs à l'air libre, {sum(r[0] for r in out):.2f} m² (sur {len(cand)} noirs)")
    for r in out[:14]:
        print(f"   {r[0]:.2f} m² {r[1]} en {r[2]}, ouvert à {r[3]:.0%}, lumière {r[4]}")
    return out


if __name__ == "__main__":
    for b in sys.argv[2:]:
        check(sys.argv[1], b)
