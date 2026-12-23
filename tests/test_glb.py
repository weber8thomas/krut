import json
import struct

import numpy as np

from glb import Writer, linear


def read(path):
    b = path.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g, blob = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        t = {5126: "f4", 5123: "u2", 5125: "u4", 5121: "u1", 5120: "i1"}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        s = v.get("byteStride", np.dtype(t).itemsize * k)
        raw = np.frombuffer(blob, "u1", s * a["count"], v["byteOffset"]).reshape(a["count"], s)
        return raw[:, :np.dtype(t).itemsize * k].copy().view(t).reshape(a["count"], k)

    return g, acc


def test_round_trip(tmp_path):
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], "f8")  # triangle du plan y = 0
    N = np.tile([0, -1.0, 0], (3, 1))
    tint = np.tile([0.8, 0.5, 0.2], (3, 1))
    light = np.array([[0.3, 0.4, 0.5, 1.2]] * 3)
    w = Writer()
    w.add("verre__v", "verre", P, N, P[:, [0, 2]], tint, np.full(3, 7), light=light)
    g, acc = read(w.save(tmp_path / "a.glb"))
    at = g["meshes"][0]["primitives"][0]["attributes"]
    p, i = acc(at["POSITION"]), acc(g["meshes"][0]["primitives"][0]["indices"]).ravel()
    assert np.allclose(sorted(p.tolist()), sorted([[0, 0, 0], [1, 0, 0], [0, 1, 0]]))  # Z haut devient Y haut
    a, b, c = p[i]
    n = np.cross(b - a, c - a)
    assert np.dot(n, acc(at["NORMAL"])[0]) > 0, "sens des faces inversé"
    col = acc(at["COLOR_0"])
    assert (col[:, 3] == 7).all()
    assert np.allclose((col[:, :3] / 255) ** 2, linear(tint), atol=0.01)
    assert np.allclose((acc(at["COLOR_1"]) / 255) ** 2 * 4, light, atol=0.03)
