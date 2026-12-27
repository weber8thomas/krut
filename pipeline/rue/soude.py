"""Soude les morceaux du sol, en place : sans cela le ciel se voit par les fentes.

python pipeline/rue/soude.py [build/rue/sol.glb]

Les dalles de finesse différente se touchent sans partager leurs sommets : la hauteur n'y est pas la même
de part et d'autre, jusqu'à 6 cm. Chaque arête de bord reçoit ici les sommets de sa voisine.
Ne s'applique qu'une fois : le fichier garde une marque.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trottoir32 import acces, lire  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MARQUE = "soude"
RETOUCHES = {(44.851, 161.244, 3.117): 3.099}  # pavage posé plus haut que sa bordure (x, y, z) : nouveau z ; 2026
PLAN, HAUT, LOIN, ENTERRE = .006, .03, .09, .08  # écart admis en plan ; en hauteur, entre matières différentes, puis pour une même matière ; pied des bordures


def main():
    f = ROOT / sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/rue/sol.glb"
    g, B = lire(f)
    if MARQUE in g["asset"].get("extras", {}):
        print("déjà fait")
        return
    nm = [m["name"] for m in g["materials"]]
    Q = [q for x in g["meshes"] for q in x["primitives"] if x["name"].startswith("sol_") and "fente" not in nm[q["material"]]]
    A = [{k: acces(g, B, i).astype("f8") for k, i in q["attributes"].items()} for q in Q]
    T = [acces(g, B, q["indices"]).reshape(-1, 3).astype(int) for q in Q]
    avant, ajoutes = sum(map(len, T)), 0
    for tour in range(4):
        # arêtes de bord : portées par un seul triangle, positions confondues à 0,1 mm
        P = np.concatenate([a["POSITION"] for a in A])
        deb = np.r_[0, np.cumsum([len(a["POSITION"]) for a in A])]
        F = np.concatenate([t + d for t, d in zip(T, deb)])
        lot = np.repeat(np.arange(len(T)), [len(t) for t in T])
        mat = np.array([q["material"] for q in Q])
        u, inv = np.unique(P.round(4), axis=0, return_inverse=True)
        inv = inv.ravel()
        E = inv[F][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        _, k, n = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
        bord = np.flatnonzero((n[k.ravel()] == 1) & (E[:, 0] != E[:, 1]))
        som, i = np.unique(E[bord].ravel(), return_index=True)
        smat = mat[lot[bord[i // 2] // 3]]
        a, b = u[E[bord, 0]], u[E[bord, 1]]
        arbre = shapely.STRtree(shapely.linestrings(np.stack([a[:, [0, 2]], b[:, [0, 2]]], 1)))
        s, e = arbre.query(shapely.points(u[som][:, [0, 2]]), "dwithin", PLAN)
        p, d = u[som[s]], b[e] - a[e]
        L2 = d[:, 0] ** 2 + d[:, 2] ** 2
        t = ((p - a[e])[:, 0] * d[:, 0] + (p - a[e])[:, 2] * d[:, 2]) / np.maximum(L2, 1e-12)
        dz = np.abs(p[:, 1] - a[e][:, 1] - t * d[:, 1])
        ok = (t * np.sqrt(L2) > .008) & ((1 - t) * np.sqrt(L2) > .008) & (dz < np.where(smat[s] == mat[lot[bord[e] // 3]], LOIN, HAUT))
        s, e, t, dz = s[ok], e[ok], t[ok], dz[ok]
        coupe = {}  # triangle -> (coin de départ, sommets à poser), un seul côté par tour
        for j in np.lexsort((dz, bord[e])):
            tri, c = divmod(int(bord[e[j]]), 3)
            c0, R = coupe.setdefault(tri, (c, []))
            if c0 == c and all(abs(t[j] - x) * np.sqrt(L2[ok][j]) > .008 for x, _ in R):
                R.append((t[j], u[som[s[j]]]))
        if not coupe:
            break
        for l in range(len(T)):
            miens = [x for x in coupe if lot[x] == l]
            if not miens:
                continue
            base = int(np.flatnonzero(lot == l)[0])
            n0, neufs, tris = len(A[l]["POSITION"]), {k: [] for k in A[l]}, []
            for x in miens:
                c, R = coupe[x]
                i, j, o = T[l][x - base][[c, (c + 1) % 3, (c + 2) % 3]]
                suite = [i]
                for w, pos in sorted(R, key=lambda r: r[0]):
                    for k, v in A[l].items():
                        q = v[i] * (1 - w) + v[j] * w
                        neufs[k].append(pos if k == "POSITION" else q / np.linalg.norm(q) if k == "NORMAL" else q)
                    suite.append(n0 + len(neufs["POSITION"]) - 1)
                suite.append(j)
                tris += [(suite[m], suite[m + 1], o) for m in range(len(suite) - 1)]
                ajoutes += len(R)
            T[l] = np.r_[np.delete(T[l], np.array(miens) - base, 0), np.array(tris)]
            A[l] = {k: np.r_[v, np.array(neufs[k])] for k, v in A[l].items()}
    # Bordures : leurs longs morceaux droits flottent au-dessus d'une chaussée bombée, on enterre leur pied.
    pied = 0
    for l, q in enumerate(Q):
        if "pierre" in nm[q["material"]]:
            P = A[l]["POSITION"]
            C = P[T[l]]
            n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
            droit = np.abs(n[:, 1]) < .3 * np.linalg.norm(n, axis=1)
            bas = (C[..., 1] < C[..., 1].max(1)[:, None] - .03) & droit[:, None]
            plat = np.unique(T[l][~droit])
            i = np.setdiff1d(np.unique(T[l][bas]), plat)
            P[i, 1] -= ENTERRE
            pied += len(i)
    retouche(A)
    B = bytearray(B)

    def vue(d, cible):
        B.extend(b"\0" * (-len(B) % 4))
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(B), byteLength=len(d), target=cible))
        B.extend(d)
        return len(g["bufferViews"]) - 1
    for q, a, t in zip(Q, A, T):
        for k, v in a.items():
            v = np.round(v).astype("<u2") if g["accessors"][q["attributes"][k]]["componentType"] == 5123 else v.astype("<f4")
            o = {**{c: x for c, x in g["accessors"][q["attributes"][k]].items() if c not in ("byteOffset", "min", "max")}, "bufferView": vue(np.ascontiguousarray(v).tobytes(), 34962), "count": len(v)}
            if k == "POSITION":
                o |= dict(min=v.min(0).tolist(), max=v.max(0).tolist())
            g["accessors"].append(o)
            q["attributes"][k] = len(g["accessors"]) - 1
        g["accessors"].append(dict(bufferView=vue(t.astype("<u4").tobytes(), 34963), componentType=5125, count=int(t.size), type="SCALAR"))
        q["indices"] = len(g["accessors"]) - 1
    B = tasse(g, B)
    g["asset"]["extras"] = {**g["asset"].get("extras", {}), MARQUE: True}
    ecrit(f, g, B)
    print("sol :", avant, "->", sum(map(len, T)), "triangles,", ajoutes, "sommets partagés,", pied, "pieds de bordure enterrés")


def retouche(A):
    for (x, y, z), bas in RETOUCHES.items():
        for a in A:
            P = a["POSITION"]
            P[np.abs(P - [x, z, -y]).max(1) < .002, 1] = bas


def tasse(g, B):
    """Retire du tampon ce qui ne sert plus."""
    use = sorted({i for x in g["meshes"] for q in x["primitives"] for i in (*q["attributes"].values(), q["indices"])}
                 | {i for n in g["nodes"] for i in n.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes", {}).values()})
    num = {a: i for i, a in enumerate(use)}
    g["accessors"] = [g["accessors"][i] for i in use]
    for x in g["meshes"]:
        for q in x["primitives"]:
            q["attributes"], q["indices"] = {k: num[v] for k, v in q["attributes"].items()}, num[q["indices"]]
    for n in g["nodes"]:
        e = n.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if e:
            e["attributes"] = {k: num[v] for k, v in e["attributes"].items()}
    sert = sorted({a["bufferView"] for a in g["accessors"]} | {i["bufferView"] for i in g.get("images", [])})
    num, vues, Z = {a: i for i, a in enumerate(sert)}, [], bytearray()
    for i in sert:
        v = dict(g["bufferViews"][i])
        o = v.get("byteOffset", 0)
        Z.extend(b"\0" * (-len(Z) % 4))
        v["byteOffset"] = len(Z)
        Z.extend(B[o:o + v["byteLength"]])
        vues.append(v)
    g["bufferViews"] = vues
    for a in [*g["accessors"], *g.get("images", [])]:
        a["bufferView"] = num[a["bufferView"]]
    return Z


def ecrit(f, g, Z):
    Z = bytes(Z) + b"\0" * (-len(Z) % 4)
    g["buffers"] = [dict(byteLength=len(Z))]
    j = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    f.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(Z)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(Z), b"BIN\0") + Z)


if __name__ == "__main__":
    main()
