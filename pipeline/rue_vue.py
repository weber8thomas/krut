"""Rend des GLB du tronçon témoin (Cycles, ciel couvert) depuis la place exacte d'un panorama, photo à gauche, rendu à droite.

    PYTHONPATH=pipeline python pipeline/rue_vue.py sortie.jpg <pano> az el fov  a.glb [b.glb ...] [--size 900 700] [--samples 16] [--soleil]

<pano> : début d'identifiant (voir data/work/calage/poses.json) ou nom d'un point de vue de data/rue/vues.json (az, el, fov ignorés, mettre 0).
Repère : les GLB sont en mètres, y vers le haut : x = X, y = Z, z = -Y du repère local.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from calage import pano, perspective
from config import ROOT
from projection import poses


def resolve(key, az, el, fov):
    f = ROOT / "data" / "rue" / "vues.json"
    V = json.loads(f.read_text())["vues"] if f.exists() else {}
    if key in V:
        v = V[key]
        return v["pano"], v["az"], v["el"], v["fov"]
    return next(i for i in poses() if i.startswith(key)), az, el, fov


def render(glbs, eye, az, el, fov, size, samples=16, sun=False, threads=2):
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    for g in glbs:
        bpy.ops.import_scene.gltf(filepath=str(g))
    sc = bpy.context.scene
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    r = np.array([math.cos(a), -math.sin(a), 0])
    u = np.cross(r, f)
    cam = bpy.data.cameras.new("c")
    cam.sensor_fit, cam.angle, cam.clip_start, cam.clip_end = "HORIZONTAL", math.radians(fov), 0.05, 2000
    o = bpy.data.objects.new("c", cam)
    o.matrix_world = Matrix([[*map(float, (r[i], u[i], -f[i], eye[i]))] for i in range(3)] + [[0, 0, 0, 1]])
    sc.collection.objects.link(o)
    sc.camera = o
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.80, 0.88, 1.0, 1) if not sun else (0.45, 0.6, 1.0, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    if sun:
        l = bpy.data.lights.new("s", "SUN")
        l.energy, l.angle, l.color = 5, 0.01, (1, 0.9, 0.75)
        s = bpy.data.objects.new("s", l)
        s.rotation_euler = (math.radians(55), 0, math.radians(40))
        sc.collection.objects.link(s)
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = samples, True, 5
    sc.render.threads_mode, sc.render.threads = "FIXED", threads
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.view_settings.view_transform = "Standard"
    with tempfile.TemporaryDirectory() as d:
        sc.render.filepath = str(Path(d) / "r.png")
        bpy.ops.render.render(write_still=True)
        return cv2.imread(sc.render.filepath)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("pano")
    p.add_argument("v", type=float, nargs=3)
    p.add_argument("glb", nargs="*")
    p.add_argument("--size", type=int, nargs=2, default=(900, 700))
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--soleil", action="store_true")
    q = p.parse_args()
    i, az, el, fov = resolve(q.pano, *q.v)
    ph = perspective(pano(dict(id=i, hd=poses()[i]["hd"])), poses()[i], az, el, fov, *q.size)
    out = [ph]
    if q.glb:
        im = render(q.glb, poses()[i]["c"], az, el, fov, q.size, q.samples, q.soleil)
        # Exposition du rendu ramenée à celle de la photo, pour juger matières et formes et non la lumière.
        g = np.median(ph.mean(-1)) / max(np.median(im.mean(-1)), 1)
        out.append(np.clip(im * np.clip(g, 0.4, 2.5), 0, 255).astype("u1"))
    cv2.imwrite(q.out, np.hstack(out), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
