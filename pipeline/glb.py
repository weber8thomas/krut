"""Écriture GLB directe depuis des tableaux numpy, selon docs/CONTRAT.md."""
import json
import struct

import numpy as np

from config import ROOT


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_web(v):
    """Repère local (Z haut) -> glTF (Y haut)."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def weld(cols):
    """Fusionne les sommets identiques. cols : tableaux (N, k). Renvoie (premiers indices, index)."""
    key = np.concatenate([np.ascontiguousarray(c).view("u1").reshape(len(c), -1) for c in cols], 1)
    _, first, inv = np.unique(key.view(np.dtype((np.void, key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    return first, inv.ravel()


class Writer:
    def __init__(self):
        self.bin, self.views, self.acc, self.meshes, self.nodes, self.mats = bytearray(), [], [], [], [], []

    def accessor(self, a, target, norm=False, minmax=False, comps=None):
        a = np.ascontiguousarray(a)
        ct = {"f4": 5126, "u2": 5123, "u4": 5125, "u1": 5121, "i1": 5120, "i2": 5122}[a.dtype.str[1:]]
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=a.nbytes, target=target)
        if target == 34962:
            v["byteStride"] = a.strides[0]
        self.views.append(v)
        self.bin += a.tobytes()
        d = dict(bufferView=len(self.views) - 1, componentType=ct, count=len(a),
                 type="SCALAR" if a.ndim == 1 or comps == 1 else f"VEC{comps or a.shape[1]}")
        if norm:
            d["normalized"] = True
        if minmax:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.acc.append(d)
        return len(self.acc) - 1

    def add(self, name, mat, P, N, UV, tint, bati, LUV=None, light=None):
        """Tableaux par sommet non indexés, repère local. tint sRGB, light linéaire."""
        P = to_web(P).astype("f4")
        N = np.clip(np.round(to_web(N) * 127), -127, 127).astype("i1")
        N = np.c_[N, np.zeros(len(N), "i1")]
        B = np.asarray(bati)
        assert B.max(initial=0) < 256, "plus de 255 bâtiments dans un îlot"
        C = np.c_[np.clip(np.round(np.sqrt(linear(tint)) * 255), 0, 255).astype("u1"), B.astype("u1")]
        UV = np.c_[UV[:, 0], -UV[:, 1]].astype("f4")  # glTF : v vers le bas
        cols = [P, N, UV, C]
        if LUV is not None:
            LUV = np.clip(np.round(np.c_[LUV[:, 0], 1 - LUV[:, 1]] * 65535), 0, 65535).astype("u2")
            cols.append(LUV)
        if light is not None:
            Lq = np.clip(np.round(np.sqrt(np.clip(light, 0, 4) / 4) * 255), 0, 255).astype("u1")
            cols.append(Lq)
        first, idx = weld(cols)
        at = dict(POSITION=self.accessor(P[first], 34962, minmax=True), NORMAL=self.accessor(N[first], 34962, True, comps=3),
                  TEXCOORD_0=self.accessor(UV[first], 34962), COLOR_0=self.accessor(C[first], 34962, True))
        if LUV is not None:
            at["TEXCOORD_1"] = self.accessor(LUV[first], 34962, True)
        if light is not None:
            at["COLOR_1"] = self.accessor(Lq[first], 34962, True)
        i = self.accessor(idx.astype("u4" if len(first) > 65535 else "u2"), 34963)
        if mat not in self.mats:
            self.mats.append(mat)
        self.meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=i, material=self.mats.index(mat))]))
        self.nodes.append(dict(name=name, mesh=len(self.meshes) - 1))

    def save(self, path, extras=None):
        g = dict(asset=dict(version="2.0", generator="krutenau-3d"), scene=0, scenes=[dict(nodes=list(range(len(self.nodes))))],
                 nodes=self.nodes, meshes=self.meshes, accessors=self.acc, bufferViews=self.views,
                 buffers=[dict(byteLength=len(self.bin))], extensionsUsed=["KHR_mesh_quantization"], extensionsRequired=["KHR_mesh_quantization"], materials=[dict(name=m) for m in self.mats])
        if extras:
            g["extras"] = extras
        j = json.dumps(g, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        b = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(b)) + struct.pack("<II", len(j), 0x4E4F534A) + j
                         + struct.pack("<II", len(b), 0x004E4942) + b)
        return path


def gltfpack():
    """Chemin de gltfpack (compression meshopt)."""
    p = ROOT / "tools" / "node_modules" / ".bin" / "gltfpack"
    if not p.exists():
        raise SystemExit("gltfpack absent : lancer `npm install` dans tools/")
    return p
