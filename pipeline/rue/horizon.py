"""Directions où la vue au loin tombe dans le vide, depuis la zone de marche.

    python3 pipeline/rue/horizon.py build/rue [build/rue-1932 ...]

Par azimut : hauteur du bâti au-dessus de l'horizon (degrés) et distance du premier obstacle. Les arbres et véhicules ne comptent pas.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

YEUX = [(45, 142), (57, 127), (61, 117), (65, 103), (69, 92), (50, 152)]
ELS = [.3, 1, 2, 3, 5, 8, 12]


def arbre(d):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for l in ("f1", "f2", "f3", "decor", "sol"):
        bpy.ops.import_scene.gltf(filepath=str(Path(d) / f"{l}.glb"))
    P, F, n = [], [], 0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.split(".")[0].endswith(("_lod1", "_lod2")) or o.name.startswith("ciel_"):
            continue
        m = o.data
        if all(s and s.name.startswith("feuillage") for s in m.materials) and m.materials:
            continue
        m.calc_loop_triangles()
        v = np.empty(len(m.vertices) * 3)
        m.vertices.foreach_get("co", v)
        M = np.array(o.matrix_world)
        t = np.empty(len(m.loop_triangles) * 3, int)
        m.loop_triangles.foreach_get("vertices", t)
        P.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        F.append(t.reshape(-1, 3) + n)
        n += len(P[-1])
    return BVHTree.FromPolygons(np.vstack(P).tolist(), np.vstack(F).tolist())


for d in sys.argv[1:]:
    T = arbre(d)
    print("==", d)
    for x, y in YEUX:
        sol = T.ray_cast(Vector((x, y, 9)), Vector((0, 0, -1)))[0]
        o = Vector((x, y, (sol.z if sol else 3.2) + 1.65))
        vides = []
        for az in range(0, 360, 2):
            h, loin = 0, 0
            for e in ELS:
                a, b = math.radians(az), math.radians(e)
                r = T.ray_cast(o, Vector((math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b))))
                if r[0] is None:
                    break
                h, loin = e, r[3]
            if h < 3:
                vides.append((az, h))
        L, s = [], None
        for az, h in vides:
            if s and az - s[1] <= 2:
                s[1], s[2] = az, min(s[2], h)
            else:
                s = [az, az, h]
                L.append(s)
        print(f"({x},{y}) {len(vides) * 2:3d} deg ouverts :", " ".join(f"{a}-{b}(max {h})" for a, b, h in L))
