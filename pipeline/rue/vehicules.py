"""Voitures, fourgonnette et vélos du tronçon témoin : modèles d'artistes nettoyés, allégés, posés d'après photos et LiDAR -> build/rue/vehicules.glb

    nice -n 5 python pipeline/rue/vehicules.py [--modeles c3 octavia ...] [--essai dossier] [--livraison]

`--livraison` : écrit aussi un GLB par modèle roulant et ses mesures dans build/livraison/vehicules.

Sources et licences : data/rue/sources-vehicules.json. Places : data/rue/pose-vehicules.json.
Repère d'un véhicule : x vers l'avant, y vers sa gauche, z vers le haut, roues posées sur z = 0, origine au milieu des essieux.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import bmesh
import cv2
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
TIERS = ROOT / "data" / "work" / "tiers" / "vehicules"
SRC = json.loads((ROOT / "data" / "rue" / "sources-vehicules.json").read_text())["modeles"]
POSE = ROOT / "data" / "rue" / "pose-vehicules.json"
TMP = Path(tempfile.mkdtemp(prefix="vehicules_"))
C = bpy.context

# ------------------------------------------------------------------ matières

# nom : (couleur linéaire, rugosité, métal, options)
MAT = {
    "verre_voiture": ((0.03, 0.04, 0.038), 0.03, 0, dict(alpha=0.42)),  # vitrage opaque du moteur, au loin
    "vitre_auto": ((0.012, 0.017, 0.016), 0.03, 0, dict(alpha=0.5)),  # vitrage teinté : l'habitacle se devine derrière
    "plastique_joint": ((0.006, 0.006, 0.006), 0.85, 0, {}),  # fond des joints de portes
    "glace_phare": ((0.75, 0.78, 0.8), 0.05, 0, dict(alpha=0.22)),
    "glace_feu": ((0.33, 0.002, 0.010), 0.08, 0, dict(vernis=1)),
    "glace_clignotant": ((0.75, 0.2, 0.01), 0.1, 0, {}),
    "glace_blanche": ((0.40, 0.385, 0.38), 0.1, 0, {}),
    "ampoule": ((0.8, 0.8, 0.78), 0.15, 0, {}),
    "plastique_noir": ((0.022, 0.022, 0.023), 0.62, 0, {}),
    "noir_brillant": ((0.012, 0.012, 0.013), 0.16, 0, {}),
    "pneu": ((0.032, 0.030, 0.028), 0.88, 0, {}),
    "jante": ((0.42, 0.43, 0.44), 0.36, 0.75, {}),
    "chrome": ((0.72, 0.73, 0.74), 0.16, 1, {}),
    "reflecteur": ((0.62, 0.63, 0.65), 0.22, 1, {}),
    "dessous": ((0.012, 0.012, 0.012), 0.95, 0, {}),
    "habitacle": ((0.055, 0.055, 0.058), 0.85, 0, {}),
    "sieges": ((0.085, 0.085, 0.09), 0.9, 0, {}),
}
# Teintes relevées sur les photos (gris, argent, noir, blanc, bleu) : couleur linéaire, métal, rugosité, poussière
TEINTES = {
    "gris": ((0.115, 0.13, 0.145), 0.55, 0.36, 0.5),
    "argent": ((0.50, 0.51, 0.52), 0.65, 0.34, 0.4),
    "noir": ((0.007, 0.007, 0.008), 0.25, 0.22, 0.35),
    "blanc": ((0.72, 0.73, 0.73), 0.0, 0.32, 0.5),
    "bleu": ((0.022, 0.052, 0.115), 0.45, 0.32, 0.4),
    "gris_vert": ((0.19, 0.235, 0.235), 0.6, 0.35, 0.45),
    "gris_brun": ((0.105, 0.098, 0.090), 0.5, 0.34, 0.5),
    "rouge": ((0.26, 0.007, 0.010), 0.15, 0.28, 0.18),
    "beige": ((0.36, 0.30, 0.215), 0.55, 0.36, 0.45),
}


def image(nom, a, donnee=False):
    """Image Blender depuis un tableau RVB 0..1 déjà encodé (sRGB pour une couleur)."""
    p = TMP / f"{nom}.png"
    cv2.imwrite(str(p), np.clip(a[..., ::-1] * 255 + 0.5, 0, 255).astype("u1"))
    im = bpy.data.images.load(str(p))
    im.name = nom
    im.colorspace_settings.name = "Non-Color" if donnee else "sRGB"
    im.pack()
    return im


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def matiere(nom, couleur, rug, metal, alpha=1.0, vernis=0.0, tex=None, orm=None, normale=None):
    if nom in bpy.data.materials:
        return bpy.data.materials[nom]
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*couleur, 1)
    b.inputs["Roughness"].default_value = rug
    b.inputs["Metallic"].default_value = metal
    if vernis:
        b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = vernis, 0.06
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    if tex:
        t = N.new("ShaderNodeTexImage")
        t.image = tex
        L.new(t.outputs[0], b.inputs["Base Color"])
    if orm:
        t, s = N.new("ShaderNodeTexImage"), N.new("ShaderNodeSeparateColor")
        t.image = orm
        L.new(t.outputs[0], s.inputs[0])
        L.new(s.outputs[1], b.inputs["Roughness"])
        L.new(s.outputs[2], b.inputs["Metallic"])
    if normale:
        t, n = N.new("ShaderNodeTexImage"), N.new("ShaderNodeNormalMap")
        t.image = normale
        L.new(t.outputs[0], n.inputs["Color"])
        L.new(n.outputs[0], b.inputs["Normal"])
    return m


def bruit(n, graine, ech):
    """Bruit lisse qui se raccorde, 0..1."""
    r = np.random.default_rng(graine)
    a = np.zeros((n, n), "f4")
    for e, p in ech:
        g = cv2.resize(np.pad(r.random((e, e)), ((0, 1), (0, 1)), "wrap").astype("f4"), (n + n // e, n + n // e), interpolation=cv2.INTER_CUBIC)[:n, :n]
        a += p * g
    return (a - a.min()) / np.ptp(a)


def salete(n=512):
    """Voile de poussière en fonction de la longueur (u) et de la hauteur (v, bas de caisse en bas de l'image)."""
    v = np.linspace(1, 0, n)[:, None]
    b, c = bruit(n, 3, [(4, 1), (12, 0.6), (40, 0.35)]), bruit(n, 5, [(64, 1), (128, 0.8)])
    bas = np.clip(1 - v / 0.42, 0, 1) ** 1.6
    coul = cv2.GaussianBlur(np.random.default_rng(9).random((1, n)).astype("f4"), (0, 0), 1.2)
    coul = np.clip((coul - coul.mean()) / coul.std(), 0, 2) * 0.05 * np.clip(1.1 - v, 0, 1)
    return np.clip(0.05 + 0.10 * b + bas * (0.25 + 0.55 * b) * (0.7 + 0.5 * c) + coul, 0, 0.8)


def peintures():
    s = salete()
    pous = np.array([0.23, 0.205, 0.175])
    for nom, (coul, met, rug, p) in TEINTES.items():
        m = (s * p)[..., None]
        a = srgb(np.array(coul) * (1 - m) + pous * m)
        o = np.stack([np.ones_like(s), np.clip(rug + 0.55 * s * p + 0.05 * bruit(512, 8, [(8, 1), (32, 0.5)]), 0, 1), met * (1 - s * p)], -1)
        matiere(f"peinture_auto_{nom}", coul, rug, met, vernis=1, tex=image(f"peinture_{nom}", a), orm=image(f"peinture_{nom}_orm", o, True))


def plaque():
    """Plaque blanche, bande bleue, taches grises sans aucun caractère lisible (comme floutée)."""
    a = np.full((64, 288, 3), 0.80, "f4")
    r = np.random.default_rng(4)
    for x in (52, 78, 122, 148, 174, 216, 242):
        for _ in range(3):
            y0, x0 = r.integers(16, 38), x + r.integers(-6, 6)
            a[y0:y0 + 14, x0:x0 + 10] -= 0.35
    a = cv2.GaussianBlur(np.clip(a, 0.1, 1), (0, 0), 7)
    a[:, :22] = a[:, -22:] = (0.06, 0.14, 0.42)
    return matiere("plaque", (0.8, 0.8, 0.8), 0.45, 0, tex=image("plaque", cv2.GaussianBlur(a, (0, 0), 1)))


def matieres():
    for n, (c, r, m, o) in MAT.items():
        matiere(n, c, r, m, **o)
    peintures()
    plaque()


# ------------------------------------------------------------------ outils de maillage

def charge(cle):
    """Importe le modèle source ; renvoie ses objets maillés avec la transformation appliquée."""
    avant = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(TIERS / SRC[cle]["uid"] / "modele.glb"))
    C.view_layer.update()
    neufs = [o for o in bpy.data.objects if o not in avant]
    L = []
    for o in neufs:
        if o.type != "MESH":
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(o.matrix_world)
        if o.matrix_world.determinant() < 0:
            o.data.flip_normals()
        L.append(o)
    for o in L:
        o.parent = None
        o.matrix_world = Matrix()
    for o in neufs:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    return L


def pts(o):
    a = np.empty(len(o.data.vertices) * 3, "f4")
    o.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def pose_pts(o, a):
    o.data.vertices.foreach_set("co", np.asarray(a, "f4").ravel())
    o.data.update()


def boite(L):
    P = np.vstack([pts(o) for o in L if len(o.data.vertices)])
    return P.min(0), P.max(0)


def mat0(o):
    return o.data.materials[0].name if o.data.materials and o.data.materials[0] else ""


def ote(L):
    for o in L:
        bpy.data.objects.remove(o)


def morceaux(o, d=2e-4):
    """Sépare un objet en pièces d'un seul tenant."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d)
    bm.to_mesh(o.data)
    bm.free()
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    C.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return list(C.selected_objects)


def coupe(o, axe, val, garde_moins=True):
    """Garde un seul côté du plan axe = val."""
    n = [0, 0, 0]
    n[axe] = 1
    p = [0, 0, 0]
    p[axe] = val
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=p, plane_no=n, clear_outer=garde_moins, clear_inner=not garde_moins)
    bm.to_mesh(o.data)
    bm.free()


def allege(o, tris, soude=2e-4):
    """Soude, réduit à `tris` triangles, retire les faces nulles."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=soude)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    n = len(bm.faces)
    bm.free()
    if tris and n > tris:
        m = o.modifiers.new("d", "DECIMATE")
        m.ratio, m.use_collapse_triangulate = tris / n, True
        C.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.modifier_apply(modifier="d")
    return len(o.data.polygons)


def lisse(o, angle=38):
    """Normales lissées sous l'angle donné, pondérées par la surface : carrosserie tendue, arêtes nettes."""
    me = o.data
    if me.has_custom_normals:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        C.view_layer.objects.active = o
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(angle))
    m = o.modifiers.new("n", "WEIGHTED_NORMAL")
    m.keep_sharp, m.weight, m.mode = True, 60, "FACE_AREA_WITH_ANGLE"
    C.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier="n")


def echantillons(o, n=160000):
    """Points tirés sur la surface d'origine, lissée, avec leur normale : sert à rendre sa courbure à la tôle réduite."""
    c = o.copy()
    c.data = o.data.copy()
    C.scene.collection.objects.link(c)
    bm = bmesh.new()
    bm.from_mesh(c.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(c.data)
    bm.free()
    lisse(c, 40)
    me = c.data
    P, m = pts(c), len(me.loops)
    k, N = np.empty(m, "i4"), np.empty(m * 3, "f4")
    me.loops.foreach_get("vertex_index", k)
    me.corner_normals.foreach_get("vector", N)
    T, N = P[k].reshape(-1, 3, 3), N.reshape(-1, 3, 3)
    s = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    i = np.random.default_rng(2).choice(len(T), n, p=s / s.sum())
    q = np.random.default_rng(3).dirichlet((1, 1, 1), n)[..., None].astype("f4")
    A, B = (T[i] * q).sum(1), (N[i] * q).sum(1)
    bpy.data.objects.remove(c)
    return np.vstack([A, T.reshape(-1, 3)]), np.vstack([B, N.reshape(-1, 3)])


def courbure(o, E):
    """Normales de la surface d'origine reportées sur la tôle réduite : reflets tendus, sans facettes."""
    from scipy.spatial import cKDTree
    A, B = E
    me = o.data
    m = len(me.loops)
    if not m:
        return
    k, N, F = np.empty(m, "i4"), np.empty(m * 3, "f4"), np.empty(len(me.polygons) * 3, "f4")
    me.loops.foreach_get("vertex_index", k)
    me.corner_normals.foreach_get("vector", N)
    me.polygons.foreach_get("normal", F)
    n = np.empty(len(me.polygons), "i4")
    me.polygons.foreach_get("loop_total", n)
    f = np.repeat(np.arange(len(n)), n)
    N, F = N.reshape(-1, 3), F.reshape(-1, 3)[f]
    P = pts(o)[k]
    c = np.stack([np.bincount(f, P[:, i]) / n for i in range(3)], -1)[f]
    d, j = cKDTree(A).query(P * 0.96 + c * 0.04, 10, workers=2)
    w = ((B[j] * F[:, None]).sum(-1) > 0.72) / (d + 2e-3) ** 2
    s = (B[j] * w[..., None]).sum(1)
    l = np.linalg.norm(s, axis=1)
    N = np.where((l > 1e-6)[:, None], s / np.maximum(l, 1e-9)[:, None], N)
    # Coins d'un même sommet à moins de 8° : même normale, donc un seul sommet dans le fichier
    N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    ordre = np.argsort(k, kind="stable")
    for g in np.split(ordre, np.flatnonzero(np.diff(k[ordre])) + 1):
        reste = list(g)
        while reste:
            i = [j for j in reste if N[j] @ N[reste[0]] > 0.99]
            i = i or reste[:1]
            v = N[i].sum(0)
            N[i] = v / np.linalg.norm(v)
            reste = [j for j in reste if j not in i]
    me.normals_split_custom_set(N.tolist())


def fonds(L):
    """Faces peintes au fond d'un joint (cachées à moins de 4 cm) : matière noire et mate, sinon elles brillent en pointillés."""
    from mathutils.bvhtree import BVHTree
    V, F = [], []
    for o in L:
        if re.search("vitre|verre|glace", mat0(o)):
            continue
        b = len(V)
        V += [v.co[:] for v in o.data.vertices]
        F += [tuple(b + i for i in p.vertices) for p in o.data.polygons]
    T = BVHTree.FromPolygons(V, F)
    g = np.random.default_rng(6).normal(size=(28, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    tot = 0
    for o in L:
        if not mat0(o).startswith("peinture_auto"):
            continue
        o.data.materials.append(bpy.data.materials["plastique_joint"])
        for p in o.data.polygons:
            n = p.normal
            dirs = [d.normalized() for d in (Vector(x) + n * 1.02 for x in g) if d.length > 1e-3]
            for c in [p.center] + [o.data.vertices[i].co.lerp(p.center, 0.12) for i in p.vertices]:  # toute la face doit être cachée
                if sum(T.ray_cast(c + n * 6e-4, d, 0.04)[0] is not None for d in dirs) < 0.6 * len(dirs):
                    break
            else:
                p.material_index = 1
                tot += 1
    print("   faces de joint :", tot)


def joint(L, nom):
    bpy.ops.object.select_all(action="DESELECT")
    for o in L:
        o.select_set(True)
    C.view_layer.objects.active = L[0]
    if len(L) > 1:
        bpy.ops.object.join()
    o = C.view_layer.objects.active
    o.name = o.data.name = nom
    return o


def met(o, nom):
    o.data.materials.clear()
    o.data.materials.append(bpy.data.materials[nom])


def uv_unique(o):
    """Une seule couche UV0 par objet."""
    U = o.data.uv_layers
    while len(U) > 1:
        U.remove(U[-1])
    if not U:
        U.new(name="UVMap")
    U[0].name = "UVMap"


def uv_caisse(o, lo, hi):
    """UV0 de la peinture : longueur en u, hauteur en v (carte de poussière)."""
    uv_unique(o)
    me, P = o.data, pts(o)
    k = np.empty(len(me.loops), "i4")
    me.loops.foreach_get("vertex_index", k)
    q = P[k]
    uv = np.stack([(q[:, 0] - lo[0]) / (hi[0] - lo[0]) + 0.31 * (q[:, 1] > 0), np.clip((q[:, 2] - 0.15) / 1.6, 0.01, 0.99)], -1).astype("f4")
    me.uv_layers[0].data.foreach_set("uv", uv.ravel())


def uv_plaque(o):
    uv_unique(o)
    me, P = o.data, pts(o)
    k = np.empty(len(me.loops), "i4")
    me.loops.foreach_get("vertex_index", k)
    q = P[k]
    lo, hi = P.min(0), P.max(0)
    uv = np.stack([(q[:, 1] - lo[1]) / (hi[1] - lo[1]), (q[:, 2] - lo[2]) / (hi[2] - lo[2])], -1).astype("f4")
    me.uv_layers[0].data.foreach_set("uv", uv.ravel())


def repere(L, R, ech, centre):
    """Passe au repère du véhicule : p' = R (p - centre) * ech."""
    R, ech, centre = np.array(R, "f4"), np.array(ech, "f4"), np.array(centre, "f4")
    for o in L:
        pose_pts(o, ((pts(o) - centre) @ R.T) * ech)
        if np.linalg.det(R) < 0:
            o.data.flip_normals()


def plaque_posee(L, y, z, devant):
    """Pose une plaque 52 x 11 cm sur la première surface rencontrée depuis l'avant (ou l'arrière)."""
    s = 1 if devant else -1
    X = []
    for dz in (-0.04, 0.04):
        best = -9
        for o in L:
            ok, p, n, _ = o.ray_cast(Vector((s * 4, y, z + dz)), Vector((-s, 0, 0)))
            if ok:
                best = max(best, s * p.x)
        X.append(s * best)
    x = [X[0] + (X[1] - X[0]) * (t + 0.04) / 0.08 + s * 0.008 for t in (-0.055, 0.055)]
    v = [(x[0], y - 0.26, z - 0.055), (x[0], y + 0.26, z - 0.055), (x[1], y + 0.26, z + 0.055), (x[1], y - 0.26, z + 0.055)]
    me = bpy.data.meshes.new("plaque")
    me.from_pydata(v, [], [(0, 1, 2, 3) if devant else (3, 2, 1, 0)])
    me.materials.append(bpy.data.materials["plaque"])
    o = bpy.data.objects.new("plaque", me)
    C.scene.collection.objects.link(o)
    return o


def vitres_dehors(o):
    """Vitres à une seule peau : normale tournée vers l'extérieur (une face retournée à la source est invisible dans le moteur). Les doubles peaux restent."""
    lo, hi = boite([o])
    c0 = (lo + hi) / 2
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    vus, n = set(), 0
    for f in bm.faces:
        if f in vus:
            continue
        pile, piece = [f], []
        vus.add(f)
        while pile:
            a = pile.pop()
            piece.append(a)
            for g in {g for e in a.edges for g in e.link_faces} - vus:
                vus.add(g)
                pile.append(g)
        d = sum((np.array(g.normal) * g.calc_area() for g in piece), np.zeros(3))
        c, a = np.mean([g.calc_center_median()[:] for g in piece], 0), sum(g.calc_area() for g in piece)
        v = c - c0
        v = np.array((v[0] * 0.5, v[1], max(v[2], 0)))  # longueur moins comptée : l'axe de la voiture sert de repère
        if np.linalg.norm(d) > 0.5 * a and d @ v < 0:
            bmesh.ops.reverse_faces(bm, faces=piece)
            n += 1
    bm.to_mesh(o.data)
    bm.free()
    if n:
        print("   vitres retournées :", o.name, n)


def assemble(nom, L, regle, teinte, cible, poids=None, angle=38, commun=False):
    """Une matière par objet source (regle : objet -> nom de matière ou None pour retirer), réduction, fusion en un maillage."""
    G = {}
    for o in L:
        m = regle(o)
        if m is None or not len(o.data.polygons):
            bpy.data.objects.remove(o)
            continue
        G.setdefault(m, []).append(o)
    n0 = {m: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in l) for m, l in G.items()}
    poids = poids or {}
    p = {m: n0[m] * poids.get(m, 1.0) for m in G}
    k = min(1.0, cible / sum(p.values()))
    F = []
    # commun : normales prises sur toute la tôle à la fois, sans marche de lumière d'un panneau à l'autre
    tout = [echantillons(o, 30000) for o in G.get("peinture", []) if len(o.data.polygons) > 60] if commun else []
    tout = (np.vstack([e[0] for e in tout]), np.vstack([e[1] for e in tout])) if tout else None
    for m, l in G.items():
        r = min(1.0, k * poids.get(m, 1.0))
        for o in l:  # chaque pièce réduite seule, puis fondue
            n = sum(len(q.vertices) - 2 for q in o.data.polygons)
            tole = m == "peinture" and n > 60
            E = (tout or echantillons(o, 60000)) if tole else None
            z = allege(o, 0 if "net" in o.data.attributes else max(24, int(n * r)))
            if z > 1500: print("   ", o.name, m, n, "->", z)
            for c in list(o.data.color_attributes):
                o.data.color_attributes.remove(c)
            if m != "plaque":
                lisse(o, angle)
            if tole:
                courbure(o, E)
            uv_unique(o)
            met(o, f"peinture_auto_{teinte}" if m == "peinture" else m)
        if m == "plaque":
            for o in l:
                uv_plaque(o)
        F.append(joint(l, f"{nom}_{m}"))
        if m == "vitre_auto":
            vitres_dehors(F[-1])
    lo, hi = boite(F)
    for o in F:
        if o.data.materials[0].name.startswith("peinture_auto"):
            uv_caisse(o, lo, hi)
    if any(mat0(o).startswith("peinture_auto") for o in F):
        fonds(F)
    n = {o.name.replace(nom + "_", ""): len(o.data.polygons) for o in F}
    r = joint(F, nom)
    r.data.validate(clean_customdata=False)
    print(f"{nom} : {sum(n.values())} triangles", n, flush=True)
    return r


def roue(nom, L, regle, cible, poids=None):
    """Roue avant gauche ramenée à son centre ; l'extérieur de la jante regarde +y."""
    lo, hi = boite(L)
    c = (lo + hi) / 2
    for o in L:
        pose_pts(o, pts(o) - c)
    r = assemble(nom, L, regle, "gris", cible, poids, 30)
    return r, c, (hi[2] - lo[2]) / 2


# ------------------------------------------------------------------ modèles

def habitacle_duster():
    """Tableau de bord, sièges et volant du Duster, prêtés aux modèles sans intérieur complet (repère véhicule)."""
    L = charge("duster")
    G = [o for o in L if re.search(r"interior|driving_wheel", o.name) and "chrome" not in o.name]
    ote([o for o in L if o not in G])
    repere(G, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, -9.2, 0))
    return G


LETTRES = []  # petites pièces retirées, pour contrôle


def duster():
    L = charge("duster")
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, -9.2, 0))
    fl = [o for o in L if "_FL_wheel" in o.name]
    ote([o for o in L if re.search(r"_(FR|BL|BR)_wheel", o.name)])
    L = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("duster-11") and o not in fl]
    # Écusson et lettres : pièces chromées ou métal au milieu de la calandre et du hayon
    R = []
    for o in L:
        plast = "plastic" in o.name  # lu avant la découpe, qui supprime l'objet
        if re.search(r"exterior_(chrome|metal|black_plastic)", o.name):
            for q in morceaux(o):
                lo, hi = boite([q])
                d, c = hi - lo, (lo + hi) / 2
                logo = not plast and d.max() < 0.26 and abs(c[1]) < 0.75 and (c[0] < -1.75 or c[0] > 1.9) and d.max() < 0.26 and c[2] > 0.5
                lettre = plast and d.max() < 0.03 and abs(c[1]) < 0.80 and (c[0] < -1.7 or c[0] > 1.9) and c[2] > 0.85  # nom de marque en relief
                if lettre:
                    LETTRES.append((d.round(3).tolist(), c.round(2).tolist()))
                (ote([q]) if logo or lettre else R.append(q))
        else:
            R.append(o)

    # Barre de calandre refaite d'un seul trait, sans l'emplacement de l'écusson au milieu
    barre = [q for q in R if "exterior_metal" in q.name and boite([q])[0][0] > 1.95 and 0.70 < boite([q])[0][2] < 0.80 and np.ptp(boite([q]), 0)[1] > 0.8]
    fond = [q for q in R if "black_plastic" in q.name and boite([q])[0][0] > 1.95 and boite([q])[0][2] > 0.77 and boite([q])[1][2] < 0.90 and len(q.data.polygons) < 20]
    print("   duster : barre", len(barre), "fonds", len(fond))
    P = pts(barre[0])
    f = face_avant(P[(P[:, 2] > 0.825) & (np.abs(P[:, 1]) > 0.13)])
    R = [q for q in R if q not in barre + fond]
    ote(barre + fond)
    R += [bande(f, [(-.452, .897), (.452, .897), (.459, .926), (-.459, .926)], 0, "jante", 20), bande(f, [(-.412, .829), (.412, .829), (.428, .858), (-.428, .858)], 0, "jante", 20),
          bande(f, [(-.40, .855), (.40, .855), (.42, .90), (-.42, .90)], -0.016, "plastique_noir", 12)]
    R += [bande(f, [(s * .385, .829), (s * .412, .829), (s * .459, .926), (s * .415, .926)], 0, "jante", 2) for s in (1, -1)]

    R += [plaque_posee(R, 0, 0.595, True), plaque_posee(R, 0, 0.867, False)]

    def regle(o):
        m, n = mat0(o), o.name
        if m == "plaque" or n.startswith("bande"):
            return m
        if "mirror_" in n:
            return "reflecteur"
        for a, b in (("varnish", "peinture"), ("brakelights", "glace_feu"), ("blinker", "glace_clignotant"), ("rearlights_white", "glace_blanche"),
                     ("front_lamps", "ampoule"), ("rubber", "pneu"), ("brakes", "dessous"), ("metal_dark", "dessous"), ("sits", "sieges"), ("interior", "habitacle"),
                     ("panel", "habitacle"), ("black_plastic", "plastique_noir")):
            if m.startswith(a) or f"_{a}" in m or a in m:
                return b
        if "backlights_glass" in n:
            return None  # verre clair des feux arrière : il délavait le rouge
        if "glass" in m:
            return "glace_phare" if "light" in n else "vitre_auto"
        if m.startswith("chrome"):
            return "reflecteur" if "light" in n else "chrome"
        if m.startswith("metal"):
            return "jante"
        return "plastique_noir"

    w, c, r = roue("roue_duster", fl, regle, 4000)
    v = assemble("duster", R, regle, "gris_brun", 24000)
    return v, w, [(1.4295 - 0.092 + 0.092, 0.788)], dict(essieu=(1.3375, -1.3375), voie=0.788, rayon=0.339)


JOINTS = {}  # tracés des joints par véhicule : reposés sur la tôle de chaque niveau


def rainures(L, traces, large=0.010, haut=0.0015, colle=0.02):
    """Joints de portes : rubans noirs posés sur la tôle le long de tracés. `traces` : (vue, points), vue +1/-1 = côté gauche/droit (x, z), 0 = arrière (y, z)."""
    from mathutils.bvhtree import BVHTree
    V, F = [], []
    for o in L:
        b = len(V)
        V += [v.co[:] for v in o.data.vertices]
        F += [tuple(b + i for i in p.vertices) for p in o.data.polygons]
    T, W, Q = BVHTree.FromPolygons(V, F), [], []
    for vue, pts_ in traces:
        d = Vector((0, -vue, 0)) if vue else Vector((1, 0, 0))
        K = np.array(pts_, float)
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]
        t = np.unique(np.r_[np.linspace(0, s_[-1], max(2, int(s_[-1] / 0.015))), s_])
        U = np.stack([np.interp(t, s_, K[:, 0]), np.interp(t, s_, K[:, 1])], -1)
        D = np.gradient(U, axis=0)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        N = np.stack([-D[:, 1], D[:, 0]], -1) * large / 2
        # hauteur de la tôle sous les deux bords et le milieu du ruban ; on garde la plus sortie, et celle des voisins
        H = np.full((len(U), 3), np.nan)
        for a, (u, n) in enumerate(zip(U, N)):
            for b, c in enumerate((-1, 0, 1)):
                x, z = u + c * n
                p = T.ray_cast(Vector((x, vue * 3.0, z)) if vue else Vector((-4.0, x, z)), d)[0]
                if p is not None:
                    H[a, b] = -p.dot(d)
        bon = np.isfinite(H).all(1)
        h = np.where(bon, np.nanmax(np.where(np.isfinite(H), H, -9), axis=1), np.nan)
        med = np.array([np.nanmedian(h[max(0, a - 6):a + 7]) if bon[max(0, a - 6):a + 7].any() else np.nan for a in range(len(h))])
        h = np.where(np.abs(h - med) > colle, med, h)  # trou ou poignée : le ruban continue tout droit
        h = np.array([np.nanmax(h[max(0, a - 1):a + 2]) if np.isfinite(h[max(0, a - 1):a + 2]).any() else np.nan for a in range(len(h))]) + haut
        garde = [0]  # points utiles seulement
        for a in range(1, len(h) - 1):
            g = garde[-1]
            X = np.c_[U, h][g:a + 2]
            c = X[-1] - X[0]
            e = X - X[0] - np.outer((X - X[0]) @ c / (c @ c), c)
            if not np.isfinite(e).all() or np.abs(e[:, 2]).max() > 0.25 * haut or np.abs(e[:, :2]).max() > 0.002:
                garde.append(a)
        garde.append(len(h) - 1)
        rang = None
        for a in garde:
            if not np.isfinite(h[a]):
                rang = None
                continue
            b = len(W)
            for c in (1, -1):
                x, z = U[a] + c * N[a]
                W.append((x, vue * h[a], z) if vue else (-h[a], x, z))
            if rang is not None and np.abs(np.diff(h[rang[1]:a + 1])).max() < 0.03:
                q = (rang[0], rang[0] + 1, b + 1, b)
                A = [Vector(W[i]) for i in q]
                Q.append(q if (A[1] - A[0]).cross(A[2] - A[0]).dot(d) < 0 else q[::-1])
            rang = (b, a)
    me = bpy.data.meshes.new("joints")
    me.from_pydata(W, [], Q)
    me.materials.append(bpy.data.materials["plastique_joint"])
    me.uv_layers.new(name="UVMap")
    o = bpy.data.objects.new("joints", me)
    C.scene.collection.objects.link(o)
    print("   joints de portes :", len(Q))
    return o


def pose_joints(nom, o, **k):
    """Joints posés après la réduction, sur la tôle telle qu'elle est affichée : posés avant, ils passaient dessous par endroits."""
    if nom not in JOINTS:
        return o
    c = o.copy()
    c.data = o.data.copy()
    C.scene.collection.objects.link(c)
    bm = bmesh.new()
    bm.from_mesh(c.data)
    M = [m.name for m in c.data.materials]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not M[f.material_index].startswith(("peinture", "plastique_noir"))], context="FACES")
    bm.to_mesh(c.data)
    bm.free()
    r = rainures([c], JOINTS[nom], **k)
    ote([c])
    return joint([o, r], nom)


def optique(o):
    """Verre arrière du fourgon : rouge, avec le bloc clair au milieu, bord net."""
    lo, hi = boite([o])
    z0, dz, s = lo[2], hi[2] - lo[2], np.sign((lo + hi)[1])
    a = sorted((abs(lo[1]), abs(hi[1])))
    y0, y1, zb, zh = a[0] + 0.28 * (a[1] - a[0]), a[0] + 0.86 * (a[1] - a[0]), z0 + 0.27 * dz, z0 + 0.70 * dz
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    for co, no in (((0, s * y0, 0), (0, 1, 0)), ((0, s * y1, 0), (0, 1, 0)), ((0, 0, zb), (0, 0, 1)), ((0, 0, zh), (0, 0, 1))):
        bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=co, plane_no=no)
    bm.to_mesh(o.data)
    bm.free()
    o.data.materials.clear()
    for m in ("glace_feu", "glace_blanche"):
        o.data.materials.append(bpy.data.materials[m])
    for p in o.data.polygons:
        c = p.center
        p.material_index = int(y0 < abs(c.y) < y1 and zb < c.z < zh and p.normal.x < 0.3)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    C.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    S = list(C.selected_objects)
    for q in S:
        m = q.data.materials[q.data.polygons[0].material_index]
        q.data.materials.clear()
        q.data.materials.append(m)
        q.data.polygons.foreach_set("material_index", [0] * len(q.data.polygons))
    return S


def ducato():
    L = charge("ducato")
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, -3.6, 0))
    fl = [o for o in L if "_FL_wheel" in o.name]
    ote([o for o in L if re.search(r"_(FR|BL|BR)_wheel", o.name)])
    L = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("ducato-14") and o not in fl]
    R = []
    for o in L:
        plast = "plastic" in o.name  # lu avant la découpe, qui supprime l'objet
        if re.search(r"exterior_(chrome|metal|black_plastic)", o.name):
            for q in morceaux(o):
                lo, hi = boite([q])
                d, c = hi - lo, (lo + hi) / 2
                logo = not plast and d.max() < 0.30 and abs(c[1]) < 0.75 and (c[0] < -2.2 or c[0] > 2.0) and 0.6 < c[2] < 1.7
                lettre = plast and d.max() < 0.03 and abs(c[1]) < 0.80 and (c[0] < -2.2 or c[0] > 2.0) and c[2] > 0.95  # nom de marque en relief
                rond = plast and c[0] > 2.2 and abs(c[1]) < 0.02 and 0.06 < d[1] < 0.15 and 0.80 < c[2] < 0.90 and d[2] > 0.06  # cadre vide de l'écusson
                if rond:
                    print("   fourgonnette retiré : écusson", len(q.data.polygons), d.round(3))
                if lettre:
                    LETTRES.append((d.round(3).tolist(), c.round(2).tolist()))
                (ote([q]) if logo or lettre or rond else R.append(q))
        else:
            R.append(o)
    # Modèle court et bas ; celui des photos est le moyen surélevé (empattement 3,45 m, hauteur 2,52 m) : on allonge la caisse et on relève le toit.
    DL, DH = 0.45, 0.27
    for o in R:
        P = pts(o)
        t = np.clip((0.55 - P[:, 0]) / 1.35, 0, 1)
        P[:, 0] -= t * DL
        h = np.clip((P[:, 2] - 2.065) / 0.10, 0, 1)
        h = h * h * (3 - 2 * h)
        feu = ("varnish" not in mat0(o)) & (P[:, 0] < -2.2) & (np.abs(P[:, 1]) < 0.23) & (np.abs(P[:, 2] - 2.136) < 0.045)
        h = np.where(feu, 1, h)
        P[:, 2] += h * DH
        P[:, 0] -= h * 0.20 * np.clip((P[:, 0] - 0.2) / 0.9, 0, 1)
        P[:, 0] += DL / 2
        pose_pts(o, P)

    # Feux arrière : la coque de verre devient l'optique, l'intérieur part ; troisième feu sans verre
    N = []
    for o in R:
        for q in morceaux(o) if re.search("glass|lamps|lights|blinker|chrome", mat0(o)) else [o]:
            lo, hi = boite([q])
            ar = hi[0] < -2.3 and 0.75 < abs(lo[1] + hi[1]) / 2 and 0.80 < lo[2] and hi[2] < 1.5
            if ar and "glass" in mat0(q) and hi[2] - lo[2] > 0.35:
                N += optique(q)
            elif ar or "glass" in mat0(q) and hi[0] < -2.2 and lo[2] > 2.2:
                ote([q])
            else:
                N.append(q)
    R = N
    # Tôle refermée derrière le troisième feu, dont le logement s'est étiré avec le toit
    caisse = [o for o in R if "varnish" in mat0(o)]
    X = {}
    feux = [boite([o])[0][2] for o in R if "brakelights" in mat0(o) and boite([o])[0][2] > 2.2]
    for z in np.linspace(2.085, min(feux, default=2.36) + 0.004, 8):
        x = [q[1].x for y in (-0.27, 0.27) for o in caisse for q in [o.ray_cast(Vector((-4, y, z)), Vector((1, 0, 0)))] if q[0]]
        if x:
            X[z] = min(x) - 0.002
    zs, me = sorted(X), bpy.data.meshes.new("tole")
    me.from_pydata([(X[z], y, z) for z in zs for y in (0.26, -0.26)], [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(zs) - 1)])
    me.materials.append(next(m for m in caisse[0].data.materials))
    if me.polygons[0].normal.x > 0:
        me.flip_normals()
    q = bpy.data.objects.new("tole", me)
    C.scene.collection.objects.link(q)
    R.append(q)
    cabine = [(1.70, 1.26), (1.42, 1.02), (1.22, 0.90), (1.11, 0.65), (1.08, 0.43)]
    JOINTS["fourgonnette"] = [
        (-1, [(0.42, 0.42), (0.42, 2.075)]), (-1, [(-1.21, 0.45), (-1.21, 2.095)]), (-1, [(-1.21, 0.43), (1.08, 0.43)]), (-1, [(-2.50, 2.125), (0.42, 2.075), (0.95, 2.055)]), (-1, cabine),
        (1, [(0.42, 0.42), (0.42, 2.075)]), (1, [(-1.21, 0.45), (-1.21, 2.095)]), (1, [(-2.50, 2.125), (0.42, 2.075), (0.95, 2.055)]), (1, [(0.42, 0.43), (1.08, 0.43)]), (1, cabine),
        (0, [(0, 0.44), (0, 2.12)]), (0, [(-0.845, 0.44), (-0.845, 2.13), (0.845, 2.13), (0.845, 0.44)])]
    R += [plaque_posee(R, 0, 0.498, True), plaque_posee(R, 0.421, 0.874, False)]
    R.append(bande(lambda y, z: 2.625, [(-0.095, 0.843), (0.095, 0.843), (0.095, 0.864), (-0.095, 0.864)], 0, "plastique_noir", 1))  # lame de calandre raccordée

    def regle(o):
        m, n = mat0(o), o.name
        if m.startswith(("plaque", "glace_", "plastique_")):
            return m
        if "mirror_left" in n or "mirror_right" in n:
            return "glace_clignotant" if "blinker" in n else "reflecteur"
        for a, b in (("varnish", "peinture"), ("brakelights", "glace_feu"), ("blinker", "glace_clignotant"), ("rearlights_white", "glace_blanche"),
                     ("front_lamps", "ampoule"), ("rubber", "pneu"), ("brakes", "dessous"), ("metal_dark", "dessous"), ("sits", "sieges"), ("interior", "habitacle"),
                     ("panel", "habitacle"), ("black_plastic", "plastique_noir")):
            if a in m:
                return b
        if "glass" in m:
            return "glace_phare" if "light" in n else "vitre_auto"
        if m.startswith("chrome"):
            return "reflecteur" if "light" in n else "chrome"
        return "jante"

    w, c, r = roue("roue_ducato", fl, regle, 5200, dict(pneu=2.0))
    v = assemble("fourgonnette", R, regle, "blanc", 32000, dict(glace_feu=3, glace_blanche=3), commun=True)
    v = pose_joints("fourgonnette", v)
    return v, w, None, dict(essieu=(1.50 + DL / 2, -1.50 - DL / 2), voie=0.898, rayon=0.3505)


def c3():
    L = charge("c3")
    num = {int(re.search(r"_(\d+)", o.name).group(1)): o for o in L}
    # Portière droite ouverte dans le modèle : remplacée par le miroir de la gauche (même articulation, position fermée)
    ouverts = [98, 99, 101, 102, 104, 105, 107, 109, 111, 112, 114, 116]
    ote([num.pop(i) for i in ouverts])
    for i in (120, 121, 123, 124, 126, 128, 130, 132, 133, 135, 137, 138, 140):
        o = num[i].copy()
        o.data = num[i].data.copy()
        C.scene.collection.objects.link(o)
        P = pts(o)
        P[:, 0] = 2 * 0.0095 - P[:, 0]
        pose_pts(o, P)
        o.data.flip_normals()
        num[1000 + i] = o
    # Marque (chevrons, lettres), détails invisibles ou illisibles
    ote([num.pop(i) for i in (174, 79, 81, 83, 90, 143, 149, 152, 92, 167, 104, 105) if i in num])
    for i in (89, 142):  # plaque : un seul rectangle aux cotes européennes
        num[i].data.transform(Matrix.Translation((0.0095 - boite([num[i]])[0][0] - np.ptp(pts(num[i])[:, 0]) / 2, 0, 0)))
        P = pts(num[i])
        P[:, 0] = 0.0095 + (P[:, 0] - 0.0095) * 1.18
        pose_pts(num[i], P)
    q = []
    for b in morceaux(num.pop(171)):  # chevrons moulés dans les barres de calandre : barres redressées
        P = pts(b)
        x, k = P[:, 0], np.linspace(-0.6, 0.6, 81)
        i = np.clip(np.digitize(x, k) - 1, 0, 79)
        n = np.bincount(i, minlength=80)
        zc = np.bincount(i, P[:, 2], minlength=80) / np.maximum(n, 1)
        xc, ok = (k[1:] + k[:-1]) / 2, n > 0
        dehors = ok & (np.abs(xc) > 0.20)
        P[:, 2] += np.where(np.abs(x) < 0.20, np.interp(x, xc[dehors], zc[dehors]) - np.interp(x, xc[ok], zc[ok]), 0)
        pose_pts(b, P)
        q.append(b)
    num[171] = joint(q, "Object_171")
    ote([num.pop(i) for i in (264, 266)])
    roues = [260, 262, 265, 268]
    ote([num.pop(i) for i in (270, 272, 274, 275, 276, 278, 280, 282, 283, 284, 286, 288, 290, 292, 293, 294, 296, 298) if i in num])
    # La roue avant est braquée dans le modèle : on prend l'arrière gauche redressée par ses propres axes
    P = np.vstack([pts(num[i]) for i in roues])
    L = list(num.values())
    s = 3.85 / 4.43
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (s, 1.667 / 2.10, s), (0.0095, 0.025, -0.945))
    W = [num[i] for i in roues]
    q = np.vstack([pts(o) for o in W])
    c = (q.min(0) + q.max(0)) / 2
    u, sv, vt = np.linalg.svd(pts(num[265]) - c, full_matrices=False)
    ax = vt[2] * np.sign(vt[2][1])
    a = math.atan2(ax[0], ax[1])
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], "f4")
    for o in W:
        pose_pts(o, (pts(o) - c) @ Rz.T)
    N = {o: i for i, o in num.items()}

    def regle(o):
        i, m = N.get(o, 0), mat0(o)
        if i == 265:
            return "pneu"
        if i in roues:
            return {260: "pneu", 262: "jante", 268: "dessous"}[i]
        if i in (89, 142):
            return "plaque"
        if i in (145, 147, 156, 158, 214, 216, 218):
            return "ampoule" if i > 200 else "reflecteur"
        if i in (112, 133, 1133):
            return "reflecteur"
        if i in (151, 154, 66, 234):
            return "dessous"
        if i in (77,):
            return "peinture"
        return {"Metallic": "peinture", "ZwartDof": "plastique_noir", "InterieurGrijs": "habitacle", "MetallicGland": "chrome", "Glas": "vitre_auto",
                "GlansZwart": "noir_brillant", "GlasNormals": "glace_phare", "RoodGlas": "glace_feu", "Metallic_Dof": "plastique_noir",
                "ZwartSatine": "habitacle", "VloerBedekking": "dessous", "ZwartGlans": "habitacle", "Klok": "habitacle", "Toerenteller": "habitacle",
                "material_0": "habitacle", "Material": "habitacle"}.get(m, "plastique_noir")

    w = assemble("roue_c3", W, regle, "gris", 7000, dict(pneu=0.42, jante=1.0))
    q = pts(w)
    r = (q[:, 2].max() - q[:, 2].min()) / 2
    R = [o for o in num.values() if o not in W]
    poids = dict(habitacle=0.05, plastique_noir=0.05, peinture=0.22, vitre_auto=0.05, noir_brillant=0.35, glace_phare=1.2, glace_feu=0.8, chrome=0.5, reflecteur=1.5, plaque=9, dessous=0.1)
    for o in R:  # très lourds pour rien : baguettes de toit, grilles, sièges
        n = len(o.data.polygons)
        if n > 28000 and mat0(o) in ("ZwartDof", "Metallic_Dof", "InterieurGrijs"):
            allege(o, 2600 if mat0(o) != "Metallic_Dof" else 5200)
    v = assemble("c3", R, regle, "gris", 28000, poids)
    x = [s * (0.025 + 1.40), s * (0.025 - 1.46)]
    return v, w, None, dict(essieu=x, voie=0.735, rayon=float(r))


def feu_relief(q):
    """Feu arrière plat du modèle -> optique en relief : cadre, bandeau en C, bloc blanc, cannelures ; une pièce par matière."""
    from mathutils.bvhtree import BVHTree
    P = pts(q)
    q.data.calc_loop_triangles()
    b = BVHTree.FromPolygons([Vector(map(float, p)) for p in P], [tuple(t.vertices) for t in q.data.loop_triangles])
    sg = 1.0 if P[:, 0].mean() > 0 else -1.0
    d = Vector((0.55 * sg, 0.83, 0)).normalized()
    w = Vector((d.y, -d.x, 0))
    c = Vector(map(float, (P.min(0) + P.max(0)) / 2))
    a = P @ np.array(w)
    a0, a1, z0, z1 = a.min(), a.max(), P[:, 2].min(), P[:, 2].max()
    nu, nv = 56, 44
    H = np.full((nv + 1, nu + 1), None, object)
    for j in range(nv + 1):
        for i in range(nu + 1):
            u, v = i / nu, j / nv
            o = c + w * float(a0 + (a1 - a0) * u - c.dot(w)) + d * 0.6
            o.z = float(z0 + (z1 - z0) * v)
            p, n, _, _ = b.ray_cast(o, -d)
            if p is not None:
                H[j, i] = (p, n if n.dot(d) > 0 else -n)
    ok = np.vectorize(lambda h: h is not None)(H).astype("u1")
    bord = cv2.distanceTransform(np.pad(ok, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ext = 1 if (w.x * sg) > 0 else 0  # côté aile
    U, W = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    U = U if ext else 1 - U  # 0 vers la plaque, 1 vers l'aile
    blanc = (W > 0.36) & (W < 0.58) & (U < 0.50)
    ambre = (W > 0.60) & (W < 0.72) & (U < 0.50)
    bande = (U > 0.60) & (U < 0.80) & (W > 0.16) & (W < 0.86) | (U <= 0.80) & ((W > 0.76) & (W < 0.88) | (W > 0.14) & (W < 0.28))
    h = np.where(bord < 1.5, 0.0005, np.where(bord < 3.2, 0.0060, 0.0025))
    creux = bord >= 3.2
    h = np.where(creux & bande, 0.0065 + 0.0012 * np.sin(np.arange(nv + 1) * math.pi)[:, None], h)
    h = np.where(creux & (blanc | ambre), 0.0035 + 0.0022 * (np.arange(nu + 1) % 2), h)
    h = np.where(creux & ~bande & ~blanc & ~ambre, 0.0012 + 0.0016 * (np.arange(nv + 1) % 2)[:, None], h)
    F = {"glace_feu": [], "glace_blanche": [], "glace_clignotant": []}
    for j in range(nv):
        for i in range(nu):
            K = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            if all(ok[k] for k in K):
                t = "glace_blanche" if all(blanc[k] for k in K) else "glace_clignotant" if all(ambre[k] for k in K) else "glace_feu"
                F[t].append(K)
    S = []
    for t, l in F.items():
        if not l:
            continue
        ids = {k: n for n, k in enumerate(dict.fromkeys(k for f in l for k in f))}
        me = bpy.data.meshes.new("feu")
        me.from_pydata([H[k][0] + H[k][1] * float(h[k]) for k in ids], [], [tuple(ids[k] for k in f) for f in l])
        me.materials.append(bpy.data.materials[t])
        o = bpy.data.objects.new("feu", me)
        C.scene.collection.objects.link(o)
        if len(me.polygons) and me.polygons[0].normal.dot(d) < 0:
            me.flip_normals()
        S.append(o)
    return S

# ------------------------------------------------------------------ pièces refaites et réduction contrôlée

def objet(nom, P, F, mat):
    """Objet neuf, marqué « net » : la réduction ne le touche pas aux niveaux 0 et 1."""
    me = bpy.data.meshes.new(nom)
    me.from_pydata([tuple(map(float, p)) for p in P], [], F)
    me.materials.append(bpy.data.materials[mat])
    me.attributes.new("net", "INT", "FACE").data.foreach_set("value", [1] * len(me.polygons))
    o = bpy.data.objects.new(nom, me)
    o["mat"] = mat
    C.scene.collection.objects.link(o)
    return o


def face_avant(P, milieu=True):
    """Surface x = f(y, z) passant par les points les plus sortis du nuage P."""
    y0 = 0 if milieu else P[:, 1].mean()
    B = (lambda y, z: np.stack([y * 0 + 1, y ** 2, y ** 4, z, z * z, y * y * z], -1)) if milieu else (lambda y, z: np.stack([y * 0 + 1, y, y * y, z, y * z, z * z], -1))
    zm = P[:, 2].mean()
    k = np.ones(len(P), bool)
    for t in (0.0, 0.0, -0.002, -0.003, -0.004):
        c = np.linalg.lstsq(B(P[k, 1] - y0, P[k, 2] - zm), P[k, 0], rcond=None)[0]
        e = P[:, 0] - B(P[:, 1] - y0, P[:, 2] - zm) @ c
        k = e > t
        if k.sum() < 30:
            break
    return lambda y, z: B(np.asarray(y, float) - y0, np.asarray(z, float) - zm) @ c


def bande(f, coins, ep, mat, n=16, fond=0.02, s=1):
    """Barre pleine posée sur la surface f, entre quatre coins (y, z) : bas droit, bas gauche, haut gauche, haut droit ; sortie de `ep`."""
    (y0, z0), (y1, z1), (y2, z2), (y3, z3) = coins
    P, F = [], []
    for t in np.linspace(0, 1, n + 1):
        yb, zb, yh, zh = y0 + (y1 - y0) * t, z0 + (z1 - z0) * t, y3 + (y2 - y3) * t, z3 + (z2 - z3) * t
        a, b = float(f(yb, zb)), float(f(yh, zh))
        P += [(s * (a - fond), yb, zb), (s * (a + ep), yb, zb), (s * (b + ep), yh, zh), (s * (b - fond), yh, zh)]
    for i in range(n):
        F += [(4 * i + j, 4 * i + 4 + j, 4 * i + 5 + j, 4 * i + 1 + j) for j in range(3)]
    F += [(0, 1, 2, 3), (4 * n + 3, 4 * n + 2, 4 * n + 1, 4 * n)]
    F = [q[::-1] for q in F] if (y1 > y0) == (s > 0) else F
    o = objet("bande", P, F, mat)
    c = np.mean(P, 0)
    j = max(o.data.polygons, key=lambda p: abs(p.normal.x) * p.area)
    if j.normal.x * s < 0:
        o.data.flip_normals()
    return o


def grille(P, debout, couche, mat="plastique_noir", creux=0.035, milieu=True, e=0.005):
    """Grille refaite sur l'emprise du nuage P : fond plein, ailettes debout et lames couchées."""
    f, L = face_avant(P, milieu), []
    ys = np.linspace(P[:, 1].min(), P[:, 1].max(), 25)
    zb, zh = [], []
    for y in ys:  # contour bas et haut
        q = P[np.abs(P[:, 1] - y) < 0.022]
        zb.append(q[:, 2].min() if len(q) else np.nan), zh.append(q[:, 2].max() if len(q) else np.nan)
    zb, zh = (np.interp(ys, ys[np.isfinite(a)], np.array(a)[np.isfinite(a)]) for a in (np.array(zb), np.array(zh)))
    B, H = (lambda y: np.interp(y, ys, zb)), (lambda y: np.interp(y, ys, zh))
    Q = [(float(f(y, z)) - creux, y, z) for y in ys for z in (B(y), H(y))]
    L.append(objet("grille", Q, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(24)], "plastique_joint"))
    Q, F = [], []
    for y in np.linspace(ys[0], ys[-1], debout + 2)[1:-1] if debout else ():
        for t in (0, 0.5, 1):
            z = B(y) + (H(y) - B(y)) * t
            x = float(f(y, z))
            Q += [(x - creux, y - 1.6 * e, z), (x, y - e, z), (x, y + e, z), (x - creux, y + 1.6 * e, z)]
        b = len(Q) - 12
        F += [(b + 4 * i + j, b + 4 * i + j + 1, b + 4 * i + j + 5, b + 4 * i + j + 4) for i in (0, 1) for j in range(3)]
    for t in np.linspace(0, 1, couche + 2)[1:-1] if couche else ():
        b = len(Q)
        Y = ys[::2]
        for y in Y:
            z = B(y) + (H(y) - B(y)) * t
            x = float(f(y, z)) - (0.004 if debout else 0)
            Q += [(x - creux, y, z - 1.6 * e), (x, y, z - e), (x, y, z + e), (x - creux, y, z + 1.6 * e)]
        F += [(b + 4 * i + j, b + 4 * i + j + 4, b + 4 * i + j + 5, b + 4 * i + j + 1) for i in range(len(Y) - 1) for j in range(3)]
    L.append(objet("grille", Q, F, mat))
    for o in L:  # vers l'avant
        s = sum(p.normal.x * p.area for p in o.data.polygons)
        if s < 0:
            o.data.flip_normals()
    return L


def bouche(o, d=0.13, ou=lambda c: True):
    """Trous fermés de moins de `d` rebouchés dans la tôle même."""
    bm, n = bmesh.new(), 0
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    suite = {l.link_loop_next.vert: l.vert for e in bm.edges if e.is_boundary for l in e.link_loops}
    vus = set()
    for v in list(suite):
        T = []
        while v in suite and v not in vus:
            vus.add(v)
            T.append(v)
            v = suite[v]
        if len(T) < 5 or v is not T[0]:
            continue
        P = np.array([q.co[:] for q in T])
        c = P.mean(0)
        if np.ptp(P, 0).max() < d and ou(c):
            m = bm.verts.new(c)
            g = T[0].link_faces[0].material_index
            for a, b in zip(T, T[1:] + T[:1]):
                h = bm.faces.new((a, b, m))
                h.material_index = g
            n += 1
            print("   trou rebouché", c.round(3), np.ptp(P, 0).round(3))
    if n:
        bm.normal_update()
        bm.to_mesh(o.data)
    bm.free()


def passages(I, r, y0, y1, zmin=0.16):
    """Passages de roue fermés : voûte et joue intérieure mates."""
    L, R = [], I["rayon"]
    for x in I["essieu"]:
        for s in (1, -1):
            a0 = math.asin(min(1, max(-1, (zmin - R) / r)))
            A = np.linspace(a0, math.pi - a0, 19)
            P = [(x + r * math.cos(a), s * y, R + r * math.sin(a)) for a in A for y in (y0, y1)] + [(x, s * y0, zmin)]
            F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(18)] + [(2 * i + 2, 2 * i, 38) for i in range(18)]
            o = objet("passage", P, F, "dessous")
            if o.data.polygons[9].normal.z > 0:
                o.data.flip_normals()
            L.append(o)
    return L


def tourne(prof, n, axe=0, centre=(0, 0, 0), mat="pneu"):
    """Solide de révolution autour de x : profil (rayon, x)."""
    m = len(prof)
    P = [(x + centre[0], r * math.cos(2 * math.pi * t / n) + centre[1], r * math.sin(2 * math.pi * t / n) + centre[2]) for t in range(n) for r, x in prof]
    F = [(t * m + j, t * m + j + 1, (t + 1) % n * m + j + 1, (t + 1) % n * m + j) for t in range(n) for j in range(m - 1)]
    o = objet("tour", P, F, mat)
    i = max(range(m - 1), key=lambda j: min(prof[j][0], prof[j + 1][0]))
    p = o.data.polygons[i]
    if (p.center - Vector(centre)).dot(p.normal) < 0:
        o.data.flip_normals()
    return o


def arbre_de(P, T):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(P.tolist(), T.tolist())


def ecart_formes(P0, T0, P1, T1):
    """Plus grand écart entre la pièce d'origine et la pièce réduite, dans les deux sens : éclat ou trou."""
    if not len(T1):
        return float(np.ptp(P0[np.unique(T0)], 0).max())

    def grains(P, T, pas=0.03):
        A = P[T]
        G = [A.reshape(-1, 3), A.mean(1)] + [(A[:, i] + A[:, (i + 1) % 3]) / 2 for i in range(3)]
        g = A[np.linalg.norm(np.ptp(A, 1), axis=1) > 2 * pas]
        if len(g):
            t = np.array([(a, b, 6 - a - b) for a in range(1, 6) for b in range(1, 6 - a)]) / 6
            G.append(np.einsum("ij,njk->nik", t, g).reshape(-1, 3))
        return np.vstack(G)
    a, b = arbre_de(P0, T0), arbre_de(P1, T1)
    g0 = grains(P0, T0)
    g0 = g0[:: max(1, len(g0) // 4000)]
    e = max(a.find_nearest(Vector(p))[3] or 0 for p in grains(P1, T1))
    h = [b.find_nearest(Vector(p))[3] or 0 for p in g0]
    return max(e, float(np.percentile(h, 99.5)) * 0.8)


def allege_sur(o, tris, soude, tol, nets=False):
    """Réduction contrôlée pièce par pièce : une pièce qui s'écarte de plus de `tol` de sa forme est refaite avec plus de triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    allege(o, 0, soude)
    me = o.data
    n = len(me.polygons)
    if not n or n <= tris and not nets:
        return n

    def lis(m):
        T = np.empty(len(m.polygons) * 3, "i4")
        m.polygons.foreach_get("vertices", T)
        P = np.empty(len(m.vertices) * 3, "f4")
        m.vertices.foreach_get("co", P)
        return P.reshape(-1, 3), T.reshape(-1, 3)
    P0, T0 = lis(me)
    c = connected_components(coo_matrix((np.ones(2 * n), (np.r_[T0[:, 0], T0[:, 1]], np.r_[T0[:, 1], T0[:, 2]])), (len(P0),) * 2), directed=False)[1][T0[:, 0]]
    a = me.attributes.get("piece") or me.attributes.new("piece", "INT", "FACE")
    a.data.foreach_set("value", c.astype("i4"))
    net = np.zeros(n, "i4")
    if nets and "net" in me.attributes:
        me.attributes["net"].data.foreach_get("value", net)
    garde = set(np.unique(c[net > 0]))
    base = me.copy()

    def extrait(i):
        m = base.copy()
        bm = bmesh.new()
        bm.from_mesh(m)
        l = bm.faces.layers.int["piece"]
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[l] not in i], context="FACES")
        bm.to_mesh(m)
        bm.free()
        q = bpy.data.objects.new("piece", m)
        C.scene.collection.objects.link(q)
        return q

    def reduit(q, t):
        k = len(q.data.polygons)
        if k > t:
            bpy.ops.object.select_all(action="DESELECT")
            m = q.modifiers.new("d", "DECIMATE")
            m.ratio, m.use_collapse_triangulate = t / k, True
            C.view_layer.objects.active = q
            q.select_set(True)
            bpy.ops.object.modifier_apply(modifier="d")
    libres = set(np.unique(c)) - garde
    reste = extrait(libres)
    reduit(reste, max(4, tris))
    P1, T1 = lis(reste.data)
    d = np.empty(len(T1), "i4")
    reste.data.attributes["piece"].data.foreach_get("value", d)
    bons, neufs = set(), [extrait(garde)] if garde else []
    for i in sorted(libres):
        A, B = T0[c == i], T1[d == i]
        taille = np.ptp(P0[np.unique(A)], 0).max()
        if ecart_formes(P0, A, P1, B) < min(tol, 0.3 * taille):
            bons.add(i)
            continue
        t = max(6, len(B))
        while True:
            t = int(t * 1.4) + 2
            q = extrait({i})
            reduit(q, t)
            if t >= len(A) or ecart_formes(P0, A, *lis(q.data)) < min(tol, 0.3 * taille):
                break
            ote([q])
        neufs.append(q)
    bm = bmesh.new()
    bm.from_mesh(reste.data)
    l = bm.faces.layers.int["piece"]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[l] not in bons], context="FACES")
    bm.to_mesh(reste.data)
    bm.free()
    r = joint([reste] + neufs, "reduite")
    o.data = r.data
    bpy.data.objects.remove(r)
    if "piece" in o.data.attributes:
        o.data.attributes.remove(o.data.attributes["piece"])
    print(f"      {len(neufs)} pièces refaites sur {len(libres)} : {tris} -> {len(o.data.polygons)}")
    return len(o.data.polygons)



def octavia_nette(Q):
    """Calandre, grille basse et entrées d'air refaites sur leur emprise ; trous des écussons et des capteurs rebouchés à la teinte de la caisse."""
    R, G = [], dict(calandre=[], basse=[], gauche=[], droite=[])
    for o in Q:
        m, (lo, hi) = mat0(o), boite([o])
        n = len(o.data.polygons)
        if m == "plasty" and lo[0] > 1.8 and n > 700:
            k = "calandre" if lo[2] > 0.5 else "basse" if lo[1] < -0.3 and hi[1] > 0.3 else "gauche" if lo[1] > 0 else "droite"
            G[k].append(pts(o))
            ote([o])
        elif m == "svetla_uni" and lo[0] > 1.8 and hi[2] < 0.48:
            ote([o])  # intérieur des antibrouillards : le verre reste devant un fond noir
        else:
            if m == "kastle" and n > 60:
                bouche(o, ou=lambda c: abs(c[0]) > 1.6)
            R.append(o)
    G = {k: np.vstack(v) for k, v in G.items() if v}
    print("   octavia : grilles", {k: (v.min(0).round(3).tolist(), v.max(0).round(3).tolist()) for k, v in G.items()})
    R += grille(G["calandre"], 21, 0)
    R += grille(G["basse"], 15, 3, creux=0.03, e=0.004)
    for k in ("gauche", "droite"):
        R += grille(G[k], 0, 3, creux=0.03, milieu=False)
    tole = [o for o in R if mat0(o) == "kastle"]  # jour au-dessus de la plaque arrière
    X = [-q[1].x for z in (0.80, 0.93) for y in (-0.2, 0, 0.2) for o in tole for q in [o.ray_cast(Vector((-4, y, z)), Vector((1, 0, 0)))] if q[0] and q[1].x < -2]
    if X:
        x = min(X) + 0.012
        R.append(bande(lambda y, z: x, [(-0.27, 0.86), (0.27, 0.86), (0.27, 0.905), (-0.27, 0.905)], 0, "plastique_noir", 1, s=-1))
    R.append(bande(lambda y, z: 2.397 + 0.255 * (y + 0.473), [(-0.476, 0.463), (-0.424, 0.463), (-0.424, 0.516), (-0.476, 0.516)], 0, "kastle", 1, s=-1))  # cache de remorquage
    return R + passages(dict(essieu=(1.342, -1.342), rayon=0.33), 0.385, 0.47, 0.79)


def octavia():
    L = charge("octavia")
    Q = []
    roues = {"RS_gumaBok", "gumaObvod", "kola", "kola_cerna", "kola_srouby"}
    W = []
    for o in L:
        m = mat0(o)
        for q in morceaux(o):
            lo, hi = boite([q])
            c = (lo + hi) / 2
            lettre = c[1] < -0.8 and 0.2 < c[2] < 0.5 and 0.05 < abs(c[0]) < 0.4 and (hi - lo)[0] < 0.2 and m in ("chrom", "textura_2") or m == "chrom" and (hi - lo).max() < 0.115 and (c[1] > 23 and c[2] > 0.38 or c[1] > 3.4 and c[2] > 0.3)
            if hi[2] > 1.7 or m == "znak_chrom" or lettre:
                ote([q])  # jantes de rechange, écussons et lettres
            elif c[1] > 17:  # arrière break, rangé 20 m plus loin dans le modèle
                if m == "poznavacka" and c[1] < 21:
                    ote([q])
                    continue
                P = pts(q)
                P[:, 1] -= 20
                pose_pts(q, P)
                Q.append(q)
                if m == "textura_2" and hi[2] - lo[2] > 0.2:
                    Q += feu_relief(q)
            elif m in roues:
                (W.append(q) if c[0] > 0 and c[1] < 1 else ote([q]))
            elif m == "sklo" and lo[1] < 0.5 and hi[1] > 2.4 or m == "cernocerna" and lo[1] < 0.4 and hi[1] > 3:
                coupe(q, 1, 1.52)
                Q.append(q)
            elif m == "kastle" and (hi - lo).max() < 0.24 and 2.15 < c[1] < 2.8 and c[2] > 0.5:
                Q.append(q)  # poignée arrière et trappe à carburant, communes aux deux carrosseries
            elif c[1] > 1.7:
                ote([q])  # arrière de la berline, remplacé par le break
            elif m == "cernocerna" and 1.3 < lo[1]:
                ote([q])  # appuis-tête isolés : vrais sièges ajoutés plus bas
            else:
                Q.append(q)
    k = (1, 1, 1)
    repere(Q + W, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], k, (0, 1.262, -0.27))
    Q = octavia_nette(Q)
    I = habitacle_duster()
    for o in I:
        P = pts(o)
        P[:, 0] = P[:, 0] * 0.95 + 0.02
        P[:, 1] *= 0.93
        P[:, 2] = (P[:, 2] - 0.35) * 0.80 + 0.26
        pose_pts(o, P)
        coupe(o, 2, 1.30)
    ids = set(I)

    def regle(o):
        m = mat0(o)
        if m.startswith("glace_") or m in ("noir_brillant", "plastique_noir", "plastique_joint", "dessous"):
            return m
        if o in ids or m == "cernocerna" and o.name.startswith(("Object_6.012", "Object_6.031", "Object_6.032")):
            return "sieges" if m.startswith("sits") else "habitacle"
        lo, hi = boite([o])
        c = (lo + hi) / 2
        if m == "textura_2":
            return "glace_feu" if hi[2] - lo[2] < 0.05 or hi[1] - lo[1] > 0.15 else "plastique_noir"
        return {"kastle": "peinture", "sklo": "vitre_auto", "svetla_uni_sklo": "glace_phare", "svetla_uni": "jante" if c[2] > 0.52 else "noir_brillant", "svetlo_blinkr": "jante",
                "zrcatka": "reflecteur", "chrom": "chrome", "cerny_chrom": "noir_brillant", "klavir": "noir_brillant", "keramik": "noir_brillant", "plasty": "plastique_noir",
                "cernocerna": "plastique_noir", "poznavacka": "plaque", "RS_gumaBok": "pneu", "gumaObvod": "pneu", "kola": "jante", "kola_cerna": "noir_brillant",
                "kola_srouby": "chrome"}.get(m, "plastique_noir")

    w, c, r = roue("roue_octavia", W, regle, 6500)
    v = assemble("octavia", Q + I, regle, "gris_vert", 33000, dict(peinture=0.8, plastique_noir=0.55, habitacle=1, sieges=1, noir_brillant=0.6, glace_feu=3, glace_blanche=3, glace_clignotant=3))
    return v, w, None, dict(essieu=(1.342, -1.342), voie=0.76, rayon=float(r))


# ------------------------------------------------------------------ vélos

def pixels(im):
    a = np.empty(im.size[0] * im.size[1] * 4, "f4")
    im.pixels.foreach_get(a)
    return a.reshape(im.size[1], im.size[0], 4)[::-1, :, :3].copy()


def textures(mat):
    """Images source d'une matière : couleur, ORM, normale."""
    r = {}
    for l in mat.node_tree.links:
        n = l.from_node
        t = l.to_socket.name
        if n.type == "TEX_IMAGE":
            r["couleur" if t == "Base Color" else "normale" if l.to_node.type == "NORMAL_MAP" else "orm" if l.to_node.type == "SEPARATE_COLOR" else t] = n.image
    return r


def tsv(a):
    return cv2.cvtColor(a.astype("f4"), cv2.COLOR_RGB2HSV)


def reteinte(a, masque, coul, clair=1.0, doux=1.0):
    """Remplace la teinte sous le masque (0..1) en gardant les nuances : salissures et éclats restent."""
    masque = cv2.GaussianBlur(masque.astype("f4"), (0, 0), 0.8)[..., None]
    if (masque[..., 0] > 0.5).sum() < 50:
        return a
    g = a.max(-1, keepdims=True)
    g = np.clip(g / max(float(np.median(g[masque[..., 0] > 0.5])), 0.02), 0.3, 2.5)
    g = 1 + (g - 1) * doux  # doux < 1 : taches atténuées
    return a * (1 - masque) + np.clip(np.array(coul) * g * clair, 0, 1) * masque


def dame(cadre):
    def f(m, a):
        t = tsv(a)
        brun = (t[..., 2] < 0.32) & (t[..., 1] > 0.45)
        if m == "lambert2":  # marque et filets dorés peints sur le cadre : effacés
            med = cv2.medianBlur((a * 255).astype("u1"), 41).astype("f4") / 255
            u = tsv(med)
            fond = (u[..., 2] < 0.32) & (u[..., 1] > 0.45)
            fond = cv2.dilate(fond.astype("u1"), np.ones((9, 9))) > 0
            trait = cv2.dilate((fond & (np.abs(a - med).max(-1) > 0.05) & (t[..., 1] > 0.25)).astype("u1"), np.ones((5, 5))) > 0
            a = np.where(trait[..., None], np.array([0.205, 0.07, 0.072]), a)
            t = tsv(a)
            brun = (t[..., 2] < 0.32) & (t[..., 1] > 0.45)
        ocre = (t[..., 0] > 20) & (t[..., 0] < 48) & (t[..., 1] > 0.55) & (t[..., 2] > 0.3)
        rouge = (t[..., 0] < 20) & (t[..., 1] > 0.5) & (t[..., 2] > 0.36) & (t[..., 2] < 0.62)
        a = reteinte(a, ocre, (0.13, 0.128, 0.125))  # pneus et garde-boue : noirs, comme les vélos de la rue
        if m == "lambert3":
            return reteinte(a, ocre, (0.13, 0.128, 0.125)) if not cadre else reteinte(a, brun, cadre)
        a = reteinte(a, rouge, (0.30, 0.20, 0.13))   # selle, poignées, panier : cuir et osier ternis
        return reteinte(a, brun, cadre) if cadre else a
    return f


def ville(cadre):
    def f(m, a):
        t = tsv(a)
        a = a * 0.86 if m in ("metals", "wheel", "seat", "handle") else a
        if m != "body" or not cadre:
            return a
        return reteinte(a, (t[..., 1] > 0.18) & ((t[..., 0] > 300) | (t[..., 0] < 22)), cadre, doux=0.3)
    return f


def velo(cle, long, avant, cible, taille=1024, poids=None, retouches=None, retire=None):
    """Vélo texturé : garde ses UV et ses cartes, réduit pièce par pièce (les rayons gardent leur nombre)."""
    L = charge(cle)
    if retire:
        X = [o for o in L if retire(o)]
        L = [o for o in L if o not in X]
        ote(X)
    lo, hi = boite(L)
    x = int(avant == 0)  # avant = 0 : modèle déjà tourné vers +x
    e = long / (hi - lo)[1 - x]
    repere(L, np.eye(3) if x else [[0, avant, 0], [-avant, 0, 0], [0, 0, 1]], (e, e, e), (*((lo + hi) / 2)[:2], lo[2]))
    G = {}
    for o in L:
        G.setdefault(mat0(o), []).append(o)
    if cle in ("velo_vtt", "velo_chemin"):  # pneus et jantes : matière jumelle, réduits à part pour rester ronds
        for m, l in list(G.items()):
            if cle == "velo_vtt" or m == "wheels":
                def creux(q):  # anneau : aucun sommet près du centre
                    X = pts(q)[:, [0, 2]]
                    d = np.linalg.norm(X - (X.min(0) + X.max(0)) / 2, axis=1)
                    return d.min() > 0.6 * d.max()
                P = [q for o in l for q in morceaux(o)]
                D = {q: np.subtract(*boite([q])[::-1]) for q in P}
                rond = [q for q in P if D[q][0] > 0.5 and D[q][2] > 0.5 and D[q][1] < 0.12 and creux(q)]
                if rond:
                    G[m], G[m + "_roue"] = [q for q in P if q not in rond], rond
    F, tot, VAR = [], {}, {}
    n0 = {m: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in l) for m, l in G.items()}
    for m, l in G.items():
        src = l[0].data.materials[0]
        T = textures(src)
        b = src.node_tree.nodes["Principled BSDF"].inputs
        im = {}
        for k, i in T.items():
            if k not in ("couleur", "orm", "normale"):
                continue
            a = cv2.resize(pixels(i), (taille, taille), interpolation=cv2.INTER_AREA)
            if cle == "velo_ville" and m == "seat":  # mot imprimé et gravé sur le porte-bagages : effacé des trois cartes
                z = np.s_[int(0.42 * taille):int(0.56 * taille), int(0.60 * taille):int(0.68 * taille)]
                a[z] = np.median(a[z].reshape(-1, 3), 0)
            if k == "couleur":
                for v, f in list(retouches.items())[1:]:
                    c = f(m, a)
                    if m.endswith("_roue"):
                        continue
                    if np.abs(c - list(retouches.values())[0](m, a)).max() > 0.02:
                        VAR[m, v] = image(f"{cle}_{m}__{v}", c)
                a = list(retouches.values())[0](m, a)
            im[k] = image(f"{cle}_{m}_{k}", a, k != "couleur")
        nom = f"{cle}_{m}"
        base = (tuple(b["Base Color"].default_value)[:3], b["Roughness"].default_value, b["Metallic"].default_value)
        matiere(nom, *base, tex=im.get("couleur"), orm=im.get("orm"), normale=im.get("normale"))
        for (k, v), t in VAR.items():
            if k == m:
                matiere(f"{nom}__{v}", *base, tex=t, orm=im.get("orm"), normale=im.get("normale"))
        o = joint(l, nom)
        n = tot[m] = allege(o, int(cible * n0[m] * (poids or {}).get(m, 1) / sum(n0[k] * (poids or {}).get(k, 1) for k in n0)), 1e-5)
        lisse(o, 50)
        uv_unique(o)
        met(o, nom)
        F.append(o)
    v = joint(F, cle)
    v.data.validate(clean_customdata=False)
    P = pts(v)
    P[:, 2] -= P[:, 2].min()
    pose_pts(v, P)
    print(f"{cle} : {len(v.data.polygons)} triangles", tot, flush=True)
    return v, None, None, {}


def velo_dame():
    return velo("velo_dame", 1.78, 1, 12500, retouches=dict(brun=dame(None), vert=dame((0.075, 0.115, 0.095)), noir=dame((0.075, 0.075, 0.08))))


def velo_ville():
    return velo("velo_ville", 1.80, -1, 12500, retouches=dict(rouge=ville((0.33, 0.06, 0.075)), bleu=ville((0.10, 0.155, 0.235)), noir=ville((0.085, 0.085, 0.09)), jaune=ville((0.62, 0.36, 0.05)), gris=ville((0.40, 0.41, 0.42))))


def tout_chemin(cadre):
    def f(m, a):
        m = m.replace("_roue", "")
        t = tsv(a)
        if m == "wheels":  # pneus bruns -> noirs
            return reteinte(a, (t[..., 1] > 0.12) & (t[..., 2] > 0.06), (0.115, 0.112, 0.108))
        if m in ("material_2", "material"):  # selle et poignées : cuir noirci
            return reteinte(a, (t[..., 1] > 0.3) & (t[..., 0] < 50), (0.12, 0.10, 0.09))
        return reteinte(a, (t[..., 1] > 0.15) & (t[..., 0] > 130) & (t[..., 0] < 210), cadre) if cadre and m == "frame" else a
    return f


def montagne(cadre, filet):
    def f(m, a):
        t = tsv(a)
        a = np.where((t[..., 1] < 0.12)[..., None] & (t[..., 2] > 0.75)[..., None], a * np.array(cadre) / 0.95, a) if cadre else a
        vif = (t[..., 1] > 0.4) & (t[..., 2] > 0.3)
        return reteinte(a, vif, filet)
    return f


def velo_chemin():
    return velo("velo_chemin", 1.78, -1, 20000, retire=lambda o: mat0(o) == "material_3", retouches=dict(vert=tout_chemin(None), noir=tout_chemin((0.10, 0.10, 0.105)), bordeaux=tout_chemin((0.30, 0.06, 0.07)), gris=tout_chemin((0.52, 0.53, 0.54))), poids=dict(wheels_roue=1.6, wires=9))


def velo_vtt():
    return velo("velo_vtt", 1.80, 0, 20000, poids=dict(Bike_Mongoose_Tyax_roue=1.6), retouches=dict(blanc=montagne((0.80, 0.80, 0.79), (0.45, 0.47, 0.49)), orange=montagne((0.20, 0.20, 0.21), (0.80, 0.33, 0.04)), noir=montagne((0.15, 0.15, 0.16), (0.55, 0.10, 0.08)), bleu=montagne((0.12, 0.23, 0.42), (0.70, 0.72, 0.74))))


def plaque_devant(L, z, devant, dx=0.004):
    """Plaque posée sur la partie la plus sortie du pare-chocs : une grille ajourée ne la perce pas."""
    s, X = 1 if devant else -1, []
    for dz in (-0.05, 0.0, 0.05):
        for y in np.linspace(-0.25, 0.25, 11):
            for o in L:
                ok, p, *_ = o.ray_cast(Vector((s * 4, y, z + dz)), Vector((-s, 0, 0)))
                if ok:
                    X.append((dz, s * p.x))
    X = np.array(X)
    a = [X[np.isclose(X[:, 0], d), 1].max() for d in (-0.05, 0.05) if np.isclose(X[:, 0], d).any()]
    p = float(np.clip((a[-1] - a[0]) / 0.10, -0.35, 0.35))
    b = max(x - p * d for d, x in X) + dx
    v = [(s * (b + p * h), y, z + h) for h, y in ((-0.055, -0.26), (-0.055, 0.26), (0.055, 0.26), (0.055, -0.26))]
    me = bpy.data.meshes.new("plaque")
    me.from_pydata(v, [], [(0, 1, 2, 3) if devant else (3, 2, 1, 0)])
    me.materials.append(bpy.data.materials["plaque"])
    o = bpy.data.objects.new("plaque", me)
    C.scene.collection.objects.link(o)
    return o


def regle_razor(o):
    m, n = mat0(o), o.name
    if m == "plaque":
        return m
    for a, b in (("varnish", "peinture"), ("brakelights", "glace_feu"), ("blinker", "glace_clignotant"), ("rearlights_white", "glace_blanche"),
                 ("front_lamps", "ampoule"), ("rubber", "pneu"), ("brakes", "dessous"), ("metal_dark", "dessous"), ("sits", "sieges"), ("interior", "habitacle"),
                 ("panel", "habitacle"), ("black_plastic", "plastique_noir")):
        if a in m:
            return b
    if "mirror_" in n and "chrome" in m:
        return "reflecteur"
    if "backlights_glass" in n:
        return None  # verre clair des feux arrière : il délavait le rouge
    if "glass" in m:
        return "glace_phare" if "light" in n else "vitre_auto"
    if m.startswith("chrome"):
        return "reflecteur" if "light" in n else "chrome"
    return "jante" if m.startswith("metal") else "plastique_noir"


def razor(cle, prefixe, ym, sigle, plaques, voie, essieu, teinte):
    """Voitures du même auteur que le Duster : mêmes noms de pièces. `sigle(d, c)` : écusson ou lettre à retirer (taille, centre, en mètres)."""
    L = charge(cle)
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, ym, 0))
    fl = [o for o in L if "_FL_wheel" in o.name]
    ote([o for o in L if re.search(r"_(FR|BL|BR)_wheel", o.name)])
    L = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(prefixe) and o not in fl]
    R = []
    for o in L:
        if not re.search(r"exterior_(chrome|metal|black_plastic|varnish)", o.name):
            R.append(o)
            continue
        for q in morceaux(o):
            lo, hi = boite([q])
            d, c = hi - lo, (lo + hi) / 2
            if sigle(d, c):
                LETTRES.append((d.round(3).tolist(), c.round(2).tolist()))
                ote([q])
            else:
                R.append(q)
    R += [plaque_devant(R, z, dev) for z, dev in plaques]
    w, c, r = roue("roue_" + cle, fl, regle_razor, 4000)
    print(f"{cle} : roue avant gauche en {np.round(c, 4)}, rayon {r:.4f}")
    return assemble(cle, R, regle_razor, teinte, 24000), w, None, dict(essieu=essieu, voie=voie, rayon=float(r))


def tucson():
    """Hyundai Tucson de 2015 : SUV."""
    def sigle(d, c):
        return abs(c[1]) < 0.11 and d.max() < 0.20 and (c[0] > 2.05 and 0.75 < c[2] < 0.86 or c[0] < -2.0 and 1.06 < c[2] < 1.16)
    return razor("tucson", "tucson-15", 4.83, sigle, [(0.50, True), (0.80, False)], 0.771, (1.3367, -1.3367), "blanc")


def countryman():
    """Mini Countryman de 2017 : petit monospace surélevé, toit noir."""
    def sigle(d, c):
        return abs(c[1]) < 0.11 and d.max() < 0.21 and (c[0] > 1.9 and 0.86 < c[2] < 0.94 or c[0] < -1.9 and 1.02 < c[2] < 1.09)
    return razor("countryman", "countryman-17", 1.02, sigle, [(0.50, True), (0.90, False)], 0.7575, (1.3379, -1.3379), "rouge")


def astra():
    """Opel Astra GTC de 2011 : compacte à trois portes. Roue arrière gauche prise pour les quatre : à la source, l'avant est braqué."""
    L = charge("astra")
    k = 0.00725
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (k, k * 0.94, k), (1.83, 12.45, -5.3))
    W, R = [], []
    for o in L:
        i = int(re.search(r"Object_(\d+)", o.name).group(1))
        if i in (14, 50, 52, 54, 72, 76):  # écussons des ailes et du hayon, lettres, sol
            ote([o])
        elif i == 34:  # barre de calandre gardée, écusson retiré
            for q in morceaux(o):
                if len(q.data.polygons) > 2500:  # écusson : la barre passe tout droit à sa place
                    ote([q])
                else:
                    R.append(q)
                    P = pts(q)
                    if len(P) > 300 and np.ptp(P, 0)[1] > 0.5:
                        P = P[np.abs(P[:, 1]) > 0.06]
                        f, g = face_avant(P[P[:, 2] > 0.70]), face_avant(P[(P[:, 2] < 0.69) & (np.abs(P[:, 1]) < 0.25)])
                        R += [bande(f, [(-.075, .7045), (.085, .7015), (.085, .7645), (-.075, .7665)], 0.0005, "chrome", 8), bande(g, [(-.06, .665), (.07, .664), (.07, .673), (-.06, .675)], 0, "chrome", 6)]
        elif i in (44, 46, 57, 58, 60, 62):
            for q in morceaux(o):
                c = sum(boite([q])) / 2
                if i == 44 and np.ptp(boite([q]), 0).max() < 0.075:  # écusson au centre de la roue
                    ote([q])
                elif i == 46:
                    q.name = "etrier"
                    R.append(q)
                elif c[1] > 0.4 and c[0] < -0.8:
                    W.append(q)
                else:
                    ote([q])
        else:
            R.append(o)
    ids = {o.name for o in W}
    N = dict(glass="glace_phare", bodypaint="peinture", red_glass="glace_feu", blackness="dessous", plastic="plastique_noir", rubber_masks="pneu", red_chrome="glace_feu", unpaint_black="noir_brillant",
             windshilds="vitre_auto", black_paint="dessous", brake_disk="dessous", plaque="plaque", chrome="chrome")

    def regle(o):
        m = mat0(o).split(".")[0]
        if o.name.startswith("bande"):
            return "chrome"
        if o.name.startswith("etrier"):
            return "dessous"
        return N.get(m) or ("jante" if o.name in ids else "chrome")
    R += [plaque_devant(R, 0.40, True), plaque_devant(R, 0.60, False)]
    w, c, r = roue("roue_astra", W, regle, 6000)
    print(f"astra : roue arrière gauche en {np.round(c, 4)}, rayon {r:.4f}")
    v = assemble("astra", R, regle, "gris", 26000, dict(plastique_noir=0.6, glace_feu=0.4))
    return v, w, None, dict(essieu=(-float(c[0]), float(c[0])), voie=float(c[1]), rayon=float(r))


def scooter():
    """Scooter de ville. Agrandi à la source : ramené à 1,26 m entre les essieux."""
    L = charge("scooter")
    k = 0.0079
    repere(L, np.eye(3), (k,) * 3, (3.9, 0, 0))
    ote([o for o in L if o.name.startswith("Plane.001")])  # écusson du tablier
    L = [o for o in bpy.data.objects if o.type == "MESH" and re.match(r"(Cylinder|Cube|Plane|Torus)", o.name)]
    av = [o for o in L if o.name.startswith(("Torus_Black", "Cylinder_Grey", "Cylinder.008"))]
    ar = [o for o in L if o.name.startswith(("Torus.001", "Cylinder.001"))]
    N = {"Blue": "peinture", "Blue.001": "plastique_noir", "Broun": "sieges", "material": "glace_feu", "Red": "glace_feu", "White": "glace_blanche", "Orange": "glace_clignotant", "Grey": "jante", "Grey.001": "jante", "Black.001": "noir_brillant"}
    ids = {o.name for o in av + ar}

    def regle(o):
        m = mat0(o)
        if m == "plaque":
            return m
        if o.name in ids:
            return "pneu" if m.startswith("Black") else "jante"
        if m == "White" and sum(boite([o]))[0] > 0.6:  # phare : miroir du projecteur
            return "reflecteur"
        return N.get(m, "plastique_noir")
    w, c, r = roue("roue_scooter", av, regle, 3000)
    w2, c2, r2 = roue("roue_scooter_ar", ar, regle, 3000)
    m = (c[0] + c2[0]) / 2
    C_ = [o for o in L if o not in av + ar]
    for o in C_:
        P = pts(o)
        P[:, 0] -= m
        pose_pts(o, P)
    P = plaque_devant(C_, 0.47, False)
    q = pts(P)
    q[:, 1] *= 0.40
    pose_pts(P, q)
    e = float(c[0] - m)
    print(f"scooter : essieux ±{e:.4f}, rayons {r:.4f} {r2:.4f}")
    return assemble("scooter", C_ + [P], regle, "bleu", 15000), w, None, dict(essieu=(e, -e), voie=0.0, rayon=float(r), roue_ar=w2.name, rayon_ar=float(r2))



FIN = dict(velo_chemin_wheels_roue=1.6, velo_vtt_Bike_Mongoose_Tyax_roue=1.6, peinture=2.2, plastique_joint=0.8, vitre_auto=1.3, verre_voiture=1.3, plaque=9, glace_feu=1.0, glace_phare=1.0, habitacle=0.25, sieges=0.4, dessous=0.15, plastique_noir=1.4, noir_brillant=0.9, ampoule=0.1, reflecteur=0.2)

OPAQUE = 1  # premier niveau à vitres opaques et sans intérieur
TOL = (0.008, 0.016, 0.045)  # écart de forme admis par niveau, en mètres


def simplifie(me, k, mat, fond=True):
    """Avant réduction : retire les pièces trop petites pour être vues à cette distance, fond les faces presque coplanaires (les baguettes gardent leur forme)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=4e-4)
    if not mat.startswith(("plaque", "glace", "verre", "velo", "jante", "pneu", "plastique_joint", "vitre")):
        vus, petits = set(), []
        for v in bm.verts:
            if v in vus:
                continue
            pile, piece = [v], []
            vus.add(v)
            while pile:
                a = pile.pop()
                piece.append(a)
                for e in a.link_edges:
                    b = e.other_vert(a)
                    if b not in vus:
                        vus.add(b)
                        pile.append(b)
            P = np.array([a.co[:] for a in piece])
            if np.ptp(P, axis=0).max() < (0.02, 0.05, 0.13)[k]:
                petits += piece
        if len(petits) < len(bm.verts):
            bmesh.ops.delete(bm, geom=petits, context="VERTS")
    if fond and not mat.startswith("velo"):
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians((2.5, 5, 11)[k]), verts=bm.verts, edges=bm.edges, delimit={"UV"} if mat.startswith("plaque") else set())
        bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()


def niveau(o, k, cible):
    """Copie allégée d'un véhicule ou d'une roue (k = 0 : niveau proche, 1 et 2 : plus loin) : chaque matière réduite à part, avec plus de triangles pour la peinture."""
    c = o.copy()
    c.data = o.data.copy()
    C.scene.collection.objects.link(c)
    bpy.ops.object.select_all(action="DESELECT")
    c.select_set(True)
    C.view_layer.objects.active = c
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    L = list(C.selected_objects)
    nm = [L_.data.materials[L_.data.polygons[0].material_index].name for L_ in L]
    p = [len(q.data.polygons) * next((v for a, v in FIN.items() if m.startswith(a)), 0.7) for q, m in zip(L, nm)]
    for q, m, w in zip(L, nm, p):
        E = echantillons(q, 60000) if m.startswith("peinture_auto") or m.endswith("_roue") else None
        B = pts(q)
        B = [B.min(0), B.max(0)]
        if o.name == "astra" and m == "dessous":  # plancher réduit : gardé en retrait des bas de caisse et des roues
            B[0][1], B[1][1] = -0.64, 0.64
        if k >= OPAQUE and m in ("habitacle", "sieges") and genre(o.name) == "auto":  # derrière une vitre opaque
            q.data.clear_geometry()
            continue
        if m == "vitre_auto" and k >= OPAQUE:
            m = "verre_voiture"
        me = q.data
        mat = bpy.data.materials[m]
        me.materials.clear()
        me.materials.append(mat)
        me.polygons.foreach_set("material_index", [0] * len(me.polygons))
        if me.has_custom_normals:
            bpy.ops.object.select_all(action="DESELECT")
            q.select_set(True)
            C.view_layer.objects.active = q
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        if o.name == "c3" and m == "dessous":  # tapis de coffre : réduit, il perçait l'aile et le hayon
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if max(v.co.z for v in f.verts) > 0.60], context="FACES")
            bm.to_mesh(me)
            bm.free()
        if o.name == "c3" and (m == "habitacle" or (k and m == "plastique_noir")):  # garnitures de portière : cachées par la portière, elles perceraient la tôle réduite
            bm = bmesh.new()
            bm.from_mesh(me)
            X = [(f, f.calc_center_median()) for f in bm.faces]
            bmesh.ops.delete(bm, geom=[f for f, c in X if abs(c.y) > 0.50 and 0.2 < c.z < (0.90 if m != "habitacle" else 1.0) and abs(c.x) < 1.35], context="FACES")
            bm.to_mesh(me)
            bm.free()
        if (k and m == "ampoule" and len(L) > 1) or (m == "plastique_joint" and o.name in JOINTS):
            me.clear_geometry()
            continue
        if m == "pneu" and (o.name == "roue_c3" or (k and o.name.startswith("roue_"))):  # sculptures en mille morceaux, ou niveaux lointains : pneu tourné au même profil
            P = pts(q)
            a, e = np.hypot(P[:, 0], P[:, 2]), P[:, 1]
            r1, r0, y0, y1 = a.max(), max(np.percentile(a, 1), 0.55 * a.max()), e.min(), e.max()
            prof = [(r0, y0 + 0.012), (r0 + 0.45 * (r1 - r0), y0), (r1 - 0.012, y0 + 0.012), (r1, y0 + 0.035), (r1, y1 - 0.035), (r1 - 0.012, y1 - 0.012), (r0 + 0.45 * (r1 - r0), y1), (r0, y1 - 0.012)]
            prof = prof if k < 2 else [prof[i] for i in (0, 2, 5, 7)]
            nt, np_ = (48, 36, 16)[k], len(prof)
            V = [(r_ * math.cos(2 * math.pi * t / nt), y, r_ * math.sin(2 * math.pi * t / nt)) for t in range(nt) for r_, y in prof]
            F = [(t * np_ + j, t * np_ + j + 1, (t + 1) % nt * np_ + j + 1, (t + 1) % nt * np_ + j) for t in range(nt) for j in range(np_ - 1)]
            me = q.data = bpy.data.meshes.new("pneu")
            me.from_pydata(V, [], F)
            if me.polygons[2].normal.dot(Vector((V[2][0], 0, V[2][2]))) < 0:
                me.flip_normals()
            me.uv_layers.new(name="UVMap")
            me.materials.append(mat)
            lisse(q, 42)
            continue
        if m == "velo_chemin_wires" and k == 2:
            me.clear_geometry()
            continue
        if m in ("velo_ville_seat", "velo_chemin_wires"):  # selle et porte-bagages : se déchirent si on les réduit
            continue
        if o.name == "c3" and m == "plastique_noir":  # déjà très allégé : seulement les petites pièces retirées
            bm = bmesh.new()  # nid d'abeille de la calandre basse (7 000 triangles) : panneau plein au loin
            bm.from_mesh(me)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if 1.862 < f.calc_center_median().x < 1.895 and 0.265 < f.calc_center_median().z < 0.535 and abs(f.calc_center_median().y) < 0.43], context="FACES")
            bm.faces.new([bm.verts.new(c) for c in ((1.872, -0.42, 0.27), (1.872, 0.42, 0.27), (1.878, 0.42, 0.53), (1.878, -0.42, 0.53))])
            for h in np.arange(0.285, 0.525, 0.03) if not k else ():  # de près : lames de grille en relief devant le panneau
                bm.faces.new([bm.verts.new(c) for c in ((1.888, -0.42, h), (1.888, 0.42, h), (1.878, 0.42, h + 0.014), (1.878, -0.42, h + 0.014))])
            bm.to_mesh(me)
            bm.free()
            simplifie(me, k, m, False)
            allege_sur(q, (6000, 2400, 900)[k], 1e-3, TOL[k])
            lisse(q, 42)
            continue
        simplifie(me, k, m)
        if len(me.polygons):
            t, d = max(2 if m == "plaque" else (150, 40, 12)[k] if m == "dessous" else 12, int(cible * w / sum(p))), (1.5e-3 if "c3" in o.name else 4e-4) * (k or 0.5)
            if o.name == "octavia" and m == "glace_feu" and not k:
                t = 1100
            if m == "plaque" or m == "pneu" and o.name.startswith("roue"):
                allege(q, t, d)
            else:
                allege_sur(q, t, d, TOL[k] * (3 if m in ("habitacle", "sieges", "dessous") else 1) * (0.5 if o.name.startswith("roue") or (not k and o.name.startswith("velo")) else 1), k < 2)
            print("   ", o.name, k, m, int(cible * w / sum(p)), "->", len(me.polygons))
            if m in ("habitacle", "dessous", "sieges"):  # la réduction peut jeter un sommet hors de la pièce (sous la voiture)
                pose_pts(q, np.clip(pts(q), *B))
        lisse(q, 42)
        if E:
            courbure(q, E)
    r = joint(L, f"{o.name}_lod{k}")
    if o.name in JOINTS:  # rubans refaits sur la tôle réduite, un peu plus larges au loin
        JOINTS[r.name] = JOINTS[o.name]
        r = pose_joints(r.name, r, large=(0.010, 0.012, 0.018)[k], haut=(0.002, 0.003, 0.006)[k])
    r.data.validate(clean_customdata=False)
    print(f"{r.name} : {len(r.data.polygons)} triangles", flush=True)
    return r


def proche(o, cible):
    """Niveau proche ramené à `cible` triangles ; il remplace l'original, dont les autres niveaux ont déjà été tirés."""
    nom = o.name
    n, vieux = niveau(o, 0, cible), o.data
    ote([o])
    vieux.name = "ancien"  # libère le nom : le maillage exporté doit s'appeler `nom`
    JOINTS.pop(f"{nom}_lod0", None)
    n.name = n.data.name = nom
    return n


# Triangles du niveau proche (None : original gardé), des deux autres, et distances
NIVEAUX = dict(auto=(15000, (5200, 1700), (0, 18, 38, 1000)), roue=(1900, (650, 160), (0, 18, 38, 1000)), scooter=(12500, (4500, 1400), (0, 9, 20, 1000)), velo=(12500, (5200, 1500), (0, 6, 17, 1000)))
GENRES = dict(roue_scooter="roue_scooter", roue_scooter_ar="roue_scooter")
NIVEAUX["roue_scooter"] = (1500, (500, 160), NIVEAUX["scooter"][2])


def genre(nom):
    return GENRES.get(nom) or next((g for g in ("roue", "velo", "scooter") if nom.startswith(g)), "auto")


MODELES = dict(tucson=tucson, countryman=countryman, astra=astra, scooter=scooter, c3=c3, octavia=octavia, duster=duster, ducato=ducato, velo_dame=velo_dame, velo_ville=velo_ville, velo_chemin=velo_chemin, velo_vtt=velo_vtt)


# ------------------------------------------------------------------ GLB final : maillages partagés, variantes de teinte, poses

def lit(f):
    b = f.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def ecrit(f, g, b):
    b += b"\0" * (-len(b) % 4)
    g["buffers"][0]["byteLength"] = len(b)
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    t = f.with_suffix(".tmp")  # écrit à côté puis remplacé d'un coup : une cuisson peut lire le fichier
    t.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b)
    t.replace(f)


def sol():
    L = np.load(ROOT / "data/work/calage/lidar.npy")
    G = L[L[:, 3] == 2][:, :3]
    from scipy.spatial import cKDTree
    t = cKDTree(G[:, :2])

    def z(x, y, r=0.35):
        i = t.query_ball_point((x, y), r)
        return float(np.median(G[i, 2])) if len(i) >= 4 else float(np.median(G[t.query((x, y), 12)[1], 2]))
    return z


def quat(M):
    q = Matrix([list(map(float, r)) for r in M]).to_quaternion()
    return [q.x, q.y, q.z, q.w]


def gltf_trs(R, t):
    """Pose locale (x est, y nord, z haut) -> rotation et translation glTF (y haut)."""
    A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    return quat(A @ R @ A.T), [float(v) for v in A @ np.asarray(t, float)]


def axes(cap):
    a = math.radians(90 - cap)  # cap : degrés depuis le nord, sens des aiguilles
    f = np.array([math.cos(a), math.sin(a), 0])
    return f, np.array([-f[1], f[0], 0])


def cadre(f, l, s):
    """Repère du véhicule posé sur le plan z = s0 x + s1 y + s2."""
    ex = f + np.array([0, 0, s[0]])
    ex /= np.linalg.norm(ex)
    ey = l + np.array([0, 0, s[1]])
    ey -= ex * (ey @ ex)
    ey /= np.linalg.norm(ey)
    return np.stack([ex, ey, np.cross(ex, ey)], 1)


def arceaux():
    """Arceaux posés par le lot sol : nom -> (points de l'axe du tube, centre, direction)."""
    g, b = lit(ROOT / "build" / "rue" / "sol.glb")
    A = {}
    for n in g["nodes"]:
        if n.get("name", "").startswith("arceau_"):
            x, y, zz, w = n["rotation"]
            t = 2 * math.atan2(y, w)
            d, p = np.array([math.cos(t), math.sin(t), 0]), np.array([n["translation"][0], -n["translation"][2], n["translation"][1]])
            u = np.linspace(0, math.pi, 25)
            L = [p + d * s * 0.27 + [0, 0, h] for s in (-1, 1) for h in np.linspace(0, 0.64, 33)] + [p + d * 0.27 * math.cos(k) + [0, 0, 0.64 + 0.27 * math.sin(k)] for k in u]
            A[n["name"]] = (np.array(L), p, d)
    return A


NUAGES = {}


def nuage(g, b, m):
    """Points tirés sur toute la surface d'un maillage, en repère local (z haut)."""
    if m not in NUAGES:
        r, S = np.random.default_rng(1), []
        for p in g["meshes"][m]["primitives"]:
            def acc(i):
                a = g["accessors"][i]
                v = g["bufferViews"][a["bufferView"]]
                k = 3 if a["type"] == "VEC3" else 1
                return np.frombuffer(b, {5126: "f4", 5125: "u4", 5123: "u2"}[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
            X = acc(p["attributes"]["POSITION"])
            T = X[acc(p["indices"]).ravel().astype("i8").reshape(-1, 3)]
            s = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
            i = r.choice(len(T), int(max(2000, s.sum() / 2 * 40000)), p=s / s.sum())
            q = r.random((len(i), 2))
            q = np.where(q.sum(1, keepdims=True) > 1, 1 - q, q)
            S.append(T[i, 0] + q[:, :1] * (T[i, 1] - T[i, 0]) + q[:, 1:] * (T[i, 2] - T[i, 0]))
        q = np.vstack(S)
        NUAGES[m] = np.stack([q[:, 0], -q[:, 2], q[:, 1]], 1)
    return NUAGES[m]


def pose_velo(v, arc, sol_vu, N):
    """Vélo contre son arceau : le plus près possible sans traverser aucun tube (rayon 3 cm, marge 1 cm)."""
    from scipy.spatial import cKDTree
    T = cKDTree(np.vstack([a[0] for a in arc.values()]))
    _, p, d = arc[v["arceau"]]
    cap = math.degrees(math.atan2(d[0], d[1])) + (180 if v.get("sens", 1) < 0 else 0) + v.get("ecart", 0)
    f, l = axes(cap)
    cote = np.array([-d[1], d[0], 0]) * v["cote"]
    for k in np.arange(0.10, 0.60, 0.01):
        c = p + cote * k + d * v.get("avance", 0)
        h = [sol_vu(*(c + f * x)[:2]) for x in (0.55, -0.55)]
        R = cadre(f, l, [(h[0] - h[1]) / 1.1, 0, 0])
        t = math.radians(v.get("penche", 3)) * np.sign(l @ -cote) * -1  # penche vers l'arceau
        R = R @ np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        o = np.array([c[0], c[1], sum(h) / 2])
        m = float(T.query(N @ R.T + o)[0].min()) - 0.03
        if m > 0.01:
            break
    return (R, o), m


def appuis(I):
    """Roues d'un modèle : (x, y, maillage, rayon). Une seule roue sur un essieu de demi-voie nulle."""
    K = []
    for i, x in enumerate(I["essieu"]):
        v = I["voie"] if i == 0 else I.get("voie_ar", I["voie"])
        n, r = (I["roue"], I["rayon"]) if i == 0 else (I.get("roue_ar", I["roue"]), I.get("rayon_ar", I["rayon"]))
        K += [(x, s * v, n, r) for s in ((1, -1) if v else (0,))]
    return K


def ronde(o, R):
    """Roue réduite remise au rayon exact : la réduction décale l'axe et ronge le pneu."""
    P = pts(o)
    for _ in range(4):
        a = np.arange(0, 2 * math.pi, math.pi / 24)
        h = (P[:, :1] * np.cos(a) + P[:, 2:] * np.sin(a)).max(0)  # tangente au pneu dans chaque direction
        cx, cz, m = np.linalg.lstsq(np.stack([np.cos(a), np.sin(a), np.ones(len(a))], 1), h, rcond=None)[0]
        P[:, 0], P[:, 2] = (P[:, 0] - cx) * R / m, (P[:, 2] - cz) * R / m
    e = np.hypot(P[:, 0], P[:, 2])
    k = e > 0.965 * R  # bande de roulement
    P[k, 0], P[k, 2] = P[k, 0] * R / e[k], P[k, 2] * R / e[k]
    b = np.argmin(P[:, 2])  # un sommet exactement au point de contact
    a = -math.pi / 2 - math.atan2(P[b, 2], P[b, 0])
    P[:, 0], P[:, 2] = P[:, 0] * math.cos(a) - P[:, 2] * math.sin(a), P[:, 0] * math.sin(a) + P[:, 2] * math.cos(a)
    P[:, 1] -= (P[:, 1].min() + P[:, 1].max()) / 2 if o.name.endswith(("lod1", "lod2")) else 0
    pose_pts(o, P)


def degage(o, I):
    """Fond de passage de roue (caché derrière le pneu) repoussé vers l'intérieur : la roue avant peut braquer de 25°."""
    if not I["voie"] or I.get("fige"):
        return
    noms = [m.name if m else "" for m in o.data.materials]
    fonds_ = ("plastique_noir", "dessous", "habitacle", *I.get("degage", ()))
    e, R = I["essieu"][0], I["rayon"]
    bm = bmesh.new()  # grandes faces coupées au ras du passage : seule la partie en face de la roue bougera
    bm.from_mesh(o.data)
    for x in (e - R - 0.1, e + R + 0.1):
        F = [f for f in bm.faces if noms[f.material_index] in fonds_ and min(v.co.x for v in f.verts) < x < max(v.co.x for v in f.verts) and min(v.co.z for v in f.verts) < 2 * R]
        bmesh.ops.bisect_plane(bm, geom=F + list({q for f in F for q in f.edges}) + list({q for f in F for q in f.verts}), plane_co=(x, 0, 0), plane_no=(1, 0, 0))
    bm.to_mesh(o.data)
    bm.free()
    P = pts(o)
    V = {v for f in o.data.polygons if noms[f.material_index] in fonds_ for v in f.vertices} - {v for f in o.data.polygons if noms[f.material_index].startswith(("peinture", "vitre", "verre")) for v in f.vertices}
    R, v = I["rayon"], I["voie"]
    fond = v - R * math.sin(math.radians(25)) - 0.14
    a = np.abs(P[:, 1])
    k = (np.hypot(P[:, 0] - I["essieu"][0], P[:, 2] - R) < R + 0.10) & (a > fond) & (a < v - 0.08)
    k &= np.isin(np.arange(len(P)), list(V))
    P[k, 1] = np.sign(P[k, 1]) * fond
    if k.any():
        pose_pts(o, P)
    bm = bmesh.new()  # freins et dessous logés dans le volume du pneu : retirés (cachés par la jante et le pneu)
    bm.from_mesh(o.data)
    X = []
    for f in bm.faces:
        if noms[f.material_index] == "dessous":
            c = f.calc_center_median()
            h = min(math.hypot(c.x - e, c.z - R) for e in I["essieu"])
            if h < 1.02 * R and v - 0.24 < abs(c.y) < v + 0.12 and max(math.hypot(q.co.x - e, q.co.z - R) for q in f.verts for e in I["essieu"] if abs(q.co.x - e) < 1) > 0.58 * R:
                X.append(f)
    if X:
        print("   ", o.name, ":", len(X), "faces de dessous retirées du volume des roues")
        bmesh.ops.delete(bm, geom=X, context="FACES")
        bm.to_mesh(o.data)
    bm.free()


def finit(info):
    """Tous niveaux : roues rondes, au sol, centrées ; passages de roue dégagés."""
    for nom, I in info.items():
        if not I:
            continue
        for k in ("", "_lod1", "_lod2"):
            degage(bpy.data.objects[nom + k], I)
        for n, R in {(n, r) for _, _, n, r in appuis(I)}:
            for k in ("", "_lod1", "_lod2"):
                ronde(bpy.data.objects[n + k], R)


def poses(brut, info, sortie):
    g, b = lit(brut)
    M = {m["name"]: i for i, m in enumerate(g["meshes"])}
    mats = {m["name"]: i for i, m in enumerate(g["materials"])}
    z = sol()
    P = json.loads(POSE.read_text())
    noeuds, var = [], {}

    def maille(nom, teinte):
        if not teinte or (nom, teinte) in var:
            return var.get((nom, teinte), M[nom])
        m = json.loads(json.dumps(g["meshes"][M[nom]]))
        for p in m["primitives"]:
            a = g["materials"][p["material"]]["name"]
            if a.startswith("peinture_auto"):
                p["material"] = mats[f"peinture_auto_{teinte}"]
            elif f"{a}__{teinte}" in mats:
                p["material"] = mats[f"{a}__{teinte}"]
        m["name"] = f"{nom}_{teinte}"
        g["meshes"].append(m)
        var[nom, teinte] = len(g["meshes"]) - 1
        return var[nom, teinte]

    from vegetation import hauteur_sol
    hs, ecart, arc = hauteur_sol(34, 84, 88, 168), 0.0, arceaux()

    def sol_vu(x, y):
        h = hs(x, y)
        return h if h == h else z(x, y)

    def pose(nom, teinte, R, t):
        """Nœuds jumeaux, un par niveau de détail."""
        D = NIVEAUX[genre(nom)][2]
        q, t = gltf_trs(R, t)
        for k in range(3):
            noeuds.append(dict(name=f"{nom}_{len(noeuds):03d}_lod{k}", mesh=maille(nom + (f"_lod{k}" if k else ""), teinte), rotation=q, translation=t, extras=dict(lod=k, min=D[k], max=D[k + 1])))

    for v in P["vehicules"]:
        nom = v["modele"]
        if nom not in M:
            print(f"ABSENT : {nom}")
            continue
        I = info[nom]
        if not I:
            (R, o), dist = pose_velo(v, arc, sol_vu, nuage(g, b, M[nom]))
            pose(nom, v.get("teinte"), R, o)
            print(f"{nom:12s} {v.get('arceau', '')} {o.round(2)} arceau le plus proche à {dist:.3f} m")
            continue
        f, l = axes(v["cap"])
        c = np.array([*v["xy"], 0.0])
        K = appuis(I)
        A = np.array([[x, y, 1] for x, y, *_ in K])
        for a, ec in sorted(((a, e) for a in np.arange(-0.9, 0.25, 0.08) for e in np.arange(-0.24, 0.25, 0.08)), key=lambda q: math.hypot(*q)):  # plus petit recul qui évite de monter une roue sur la bordure
            c = np.array([*v["xy"], 0.0]) + f * a + l * ec
            H = np.array([sol_vu(*(c + f * x + l * y)[:2]) for x, y, *_ in K])
            s = np.linalg.lstsq(A, H, rcond=None)[0]
            if np.abs(A @ s - H).max() < 0.012 and abs(s[1]) < 0.045:
                break
        R, o = cadre(f, l, s), np.array([c[0], c[1], s[2]])
        if v.get("penche"):  # deux-roues sur sa béquille latérale : penché à gauche
            t = math.radians(v["penche"])
            R = R @ np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
        pose(nom, v.get("teinte"), R, o)
        e = []
        for (x, y, roue_, rayon), h in zip(K, H):  # chaque roue descend ou monte jusqu'au sol modélisé, comme une suspension
            sg = 1 if y >= 0 else -1
            t = math.radians(v.get("braquage", 0) if x > 0 else 0) + (0 if sg > 0 else math.pi)
            W = R @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
            p = o + R @ np.array([x, y, rayon])
            p[2] += h - (o + R @ np.array([x, y, 0]))[2]
            for _ in range(3):
                p[2] += sol_vu(p[0], p[1]) + rayon * R[2, 2] - 0.003 - p[2]
            pose(roue_, None, W, p)
            e.append(p[2] - rayon * R[2, 2] - sol_vu(p[0], p[1]))
        ecart = max(ecart, np.abs(e).max())
        print(f"{nom:12s} {v['xy']} déplacée de {math.hypot(a, ec):.2f} m, sol {H.round(3)} suspension {np.abs(A @ s - H).max():.3f} roue/sol {np.abs(e).max():.4f}")
    print(f"écart maximal roue/sol modélisé : {ecart * 1000:.1f} mm")
    g["nodes"] = noeuds
    g["scenes"], g["scene"] = [dict(name="vehicules", nodes=list(range(len(noeuds))))], 0
    # Matières et maillages inutilisés : retirés de la liste des nœuds, les accesseurs restent partagés
    use = sorted({n["mesh"] for n in noeuds})
    g["meshes"] = [g["meshes"][i] for i in use]
    for n in noeuds:
        n["mesh"] = use.index(n["mesh"])
    menage(g, b, sortie)


def menage(g, b, sortie):
    """Retire matières, textures, images et vues de tampon qui ne servent plus, puis écrit."""
    um = sorted({p["material"] for m in g["meshes"] for p in m["primitives"]})
    for m in g["meshes"]:
        for p in m["primitives"]:
            p["material"] = um.index(p["material"])
    g["materials"] = [g["materials"][i] for i in um]

    def refs(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.endswith("Texture") and isinstance(v, dict):
                    yield v
                yield from refs(v)
    T = [r for m in g["materials"] for r in refs(m)]
    ut = sorted({r["index"] for r in T})
    for r in T:
        r["index"] = ut.index(r["index"])
    g["textures"] = [g["textures"][i] for i in ut]
    ui = sorted({t["source"] for t in g["textures"]})
    for t in g["textures"]:
        t["source"] = ui.index(t["source"])
    g["images"] = [g["images"][i] for i in ui]
    ua = sorted({i for m in g["meshes"] for p in m["primitives"] for i in [p["indices"], *p["attributes"].values()]})
    fait = {}
    for m in g["meshes"]:
        for p in m["primitives"]:
            p["indices"] = ua.index(p["indices"])
            p["attributes"] = {k: ua.index(v) for k, v in p["attributes"].items()}
    g["accessors"] = [g["accessors"][i] for i in ua]
    V, sortieb = [], bytearray()

    def vue(i):
        if i not in fait:
            v = dict(g["bufferViews"][i])
            o = v.get("byteOffset", 0)
            while len(sortieb) % 4:
                sortieb.append(0)
            v["byteOffset"] = len(sortieb)
            sortieb.extend(b[o:o + v["byteLength"]])
            fait[i] = len(V)
            V.append(v)
        return fait[i]
    for a in g["accessors"]:
        a["bufferView"] = vue(a["bufferView"])
    for i in g["images"]:
        i["bufferView"] = vue(i["bufferView"])
    g["bufferViews"] = V
    ecrit(sortie, g, bytes(sortieb))
    tri = lambda m: sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"])
    uniq = {p["indices"]: g["accessors"][p["indices"]]["count"] // 3 for m in g["meshes"] for p in m["primitives"]}
    print(f"{sortie} : {sortie.stat().st_size / 1e6:.1f} Mo, {sum(uniq.values())} triangles uniques, {sum(tri(g['meshes'][n['mesh']]) for n in g['nodes'])} affichés, {len(g['nodes'])} nœuds")


def serre(g, b):
    """Sans perte : retire les UV des matières sans texture et soude les sommets devenus identiques."""
    g["bufferViews"], g["accessors"], V0, A0 = [], [], g["bufferViews"], g["accessors"]
    s, NC = bytearray(), dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)

    def vue(o, cible=None):
        s.extend(b"\0" * (-len(s) % 4))
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(s), byteLength=len(o)) | ({"target": cible} if cible else {}))
        s.extend(o)
        return len(g["bufferViews"]) - 1

    def lu(i):
        a = A0[i]
        v, n = V0[a["bufferView"]], NC[a["type"]]
        t = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        assert "byteStride" not in v
        return np.frombuffer(b, t, a["count"] * n, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, n)

    def acc(d, genre_, comp, cible, bornes=False):
        g["accessors"].append(dict(bufferView=vue(d.tobytes(), cible), componentType=comp, count=len(d), type=genre_) | (dict(min=[float(x) for x in d.min(0)], max=[float(x) for x in d.max(0)]) if bornes else {}))
        return len(g["accessors"]) - 1
    for m in g["meshes"]:
        for p in m["primitives"]:
            tex = "Texture" in json.dumps(g["materials"][p["material"]])
            D = {k: lu(i) for k, i in p["attributes"].items() if tex or not k.startswith("TEXCOORD")}
            T = np.hstack([d.astype("<f4") for d in D.values()])
            _, un, inv = np.unique(np.round(T, 5), axis=0, return_index=True, return_inverse=True)
            ordre = np.argsort(un)  # garde l'ordre d'origine
            rang = np.empty(len(un), int)
            rang[ordre] = np.arange(len(un))
            I = rang[inv.ravel()][lu(p["indices"]).ravel()]
            p["attributes"] = {k: acc(d[un[ordre]], A0[p["attributes"][k]]["type"], A0[p["attributes"][k]]["componentType"], 34962, k == "POSITION") for k, d in D.items()}
            court = len(un) < 65535
            p["indices"] = acc(I.astype("<u2" if court else "<u4").reshape(-1, 1), "SCALAR", 5123 if court else 5125, 34963)
    for i in g.get("images", []):
        v = V0[i["bufferView"]]
        i["bufferView"] = vue(b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])
    return bytes(s)


LIVRAISON = ROOT / "build" / "livraison" / "vehicules"
REPERE = dict(
    repere="Celui de vehicules.py, en mètres : x vers l'avant, y vers la gauche, z vers le haut ; origine au sol, au milieu des essieux ; bas des pneus à z = 0. Les GLB sont écrits en glTF, y vers le haut : (x, y, z) d'ici devient (x, z, -y).",
    noeuds="caisse_lod0..2 et roue_lod0..2 (roue_ar_lod0..2 si la roue arrière diffère), tous à l'origine. Une roue est centrée sur son essieu : la placer en (essieu, ±voie, rayon).",
    roues="Maillage de la roue gauche, face visible vers +y (glTF -z) ; pour la droite, tourner le même maillage de 180° autour de la verticale, comme dans voitures.ts. Avancer de d : rotation glTF z = -d / rayon. Deux-roues : voie = 0, une roue par essieu, pas de demi-tour.",
    voie="Demi-voie : distance entre l'axe de la voiture et le milieu du pneu (même sens que `voie` dans vie.py).",
    matieres="peinture_auto : texture neutre claire à multiplier par baseColorFactor = couleur linéaire d'une teinte. vitre_auto : vitrage proche, alpha 0,30. verre_voiture : vitrage des niveaux lointains.",
    braquage="`braquage_max` en degrés : roue avant seule, contrôlé par calcul. 0 pour les deux et trois-roues : la fourche ou la caisse avant fait partie de la caisse, ne pas tourner la roue seule.",
    siege="Point du coussin sous le bassin du conducteur (x, y, z).")


def livre(epoque, nom, I, teintes, libelle):
    """Écrit un modèle roulant seul (caisse et roues, trois niveaux) et ses mesures dans mobiles.json."""
    from mathutils.bvhtree import BVHTree
    LIVRAISON.mkdir(parents=True, exist_ok=True)
    f, B = LIVRAISON / f"{epoque}_{nom}.glb", bpy.data
    T = {"caisse": nom, "roue": I["roue"]} | ({"roue_ar": I["roue_ar"]} if "roue_ar" in I else {})
    if "neutre" not in TEINTES:
        TEINTES["neutre"] = ((0.92, 0.92, 0.92), 0.4, 0.34, 0.35)
        peintures()
        a, b = (B.materials[n].node_tree.nodes["Principled BSDF"].inputs for n in ("peinture_auto_neutre", f"peinture_auto_{teintes[0]}"))
        a["Coat Weight"].default_value, a["Coat Roughness"].default_value = b["Coat Weight"].default_value, b["Coat Roughness"].default_value
        B.materials["peinture_auto_neutre"].name = "peinture_auto"
    fixe, L, tri = {n for n in ("peinture_auto_noir",) if I.get("teinte_ppale") not in (None, "noir")}, [], {}
    for r, src in T.items():
        for k in range(3):
            o = B.objects[src + (f"_lod{k}" if k else "")].copy()
            o.data = o.data.copy()
            o.name = o.data.name = f"{r}_lod{k}"
            for i, m in enumerate(o.data.materials):
                if m and m.name in fixe:
                    o.data.materials[i] = B.materials["noir_brillant"]
                elif m and m.name.startswith("peinture_auto"):
                    o.data.materials[i] = B.materials["peinture_auto"]
            C.scene.collection.objects.link(o)
            L.append(o)
            o.data.calc_loop_triangles()
            tri[o.name.split(".")[0]] = len(o.data.loop_triangles)
    L[0]["essieu"], L[0]["voie"], L[0]["rayon"], L[0]["rayon_ar"] = [float(x) for x in I["essieu"]], float(I["voie"]), float(I["rayon"]), float(I.get("rayon_ar", I["rayon"]))
    al = B.materials["vitre_auto"].node_tree.nodes["Principled BSDF"].inputs["Alpha"]
    a0, al.default_value = al.default_value, 0.30
    bpy.ops.object.select_all(action="DESELECT")
    for o in L:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(f), use_selection=True, export_yup=True, export_image_format="JPEG", export_image_quality=90, export_tangents=False, export_extras=True, export_animations=False)
    al.default_value = a0
    g, b = lit(f)
    for m in g["materials"]:
        if m["name"] == "peinture_auto":
            m["pbrMetallicRoughness"]["baseColorFactor"] = [*TEINTES[teintes[0]][0], 1]
    for x in g["nodes"] + g["meshes"]:
        x["name"] = re.sub(r"\.\d+$", "", x["name"])  # homonyme numéroté par Blender
    b = serre(g, b)
    ecrit(f, g, b)
    lo, hi = boite([L[0]])
    x, y = I["siege"][:2]
    A = BVHTree.FromObject(L[0], C.evaluated_depsgraph_get())
    h = A.ray_cast(Vector((x, y, I["siege"][2] + 0.25)), Vector((0, 0, -1)))[0]
    P = [pts(o) for o in L if o.name.startswith("roue") and o.name.endswith("lod0")]
    ra = [I["rayon"], I.get("rayon_ar", I["rayon"])]
    e = dict(epoque=epoque, genre=libelle, fichier=f.name, rayon_avant=round(ra[0], 4), rayon_arriere=round(ra[1], 4), essieux=[round(float(v), 4) for v in I["essieu"]], empattement=round(float(I["essieu"][0] - I["essieu"][1]), 3),
             voie=round(float(I["voie"]), 4), voie_arriere=round(float(I.get("voie_ar", I["voie"])), 4), largeur_pneu=[round(float(np.ptp(p[:, 1])), 3) for p in P], siege=[round(v, 3) for v in (x, y, float(h.z) if h else I["siege"][2])], siege_mesure=bool(h), braquage_max=25 if I["voie"] and not I.get("fige") else 0,
             longueur=round(float(hi[0] - lo[0]), 3), largeur=round(float(hi[1] - lo[1]), 3), hauteur=round(float(max(hi[2], 2 * max(ra))), 3), avant=round(float(hi[0]), 3), arriere=round(float(lo[0]), 3), garde_au_sol=round(float(lo[2]), 3),
             teintes={t: dict(couleur=list(TEINTES[t][0]), metal=TEINTES[t][1], rugosite=TEINTES[t][2]) for t in teintes}, triangles=tri,
             proche_affiche=tri["caisse_lod0"] + sum(tri["roue_lod0" if n == I["roue"] else "roue_ar_lod0"] for _, _, n, _ in appuis(I)), poids_mo=round(f.stat().st_size / 1e6, 2), suppose=I.get("suppose", ""))
    j = LIVRAISON / "mobiles.json"
    J = json.loads(j.read_text()) if j.exists() else {}
    J = dict(lecture=REPERE, unites="mètres ; couleurs linéaires 0..1", modeles=dict(sorted({**J.get("modeles", {}), f"{epoque}_{nom}": e}.items())))
    j.write_text(json.dumps(J, ensure_ascii=False, indent=1) + "\n")
    print(f"livré {f.name} : {e['proche_affiche']} triangles de près, {e['poids_mo']} Mo, siège {e['siege']} {'mesuré' if h else 'NON mesuré'}, {e['longueur']} x {e['largeur']} x {e['hauteur']} m")
    ote(L)


# Modèles roulants livrés : teintes possibles, genre, assise du conducteur (x, y, z approché)
ROULANTS = dict(
    c3=(("argent", "gris", "noir", "blanc", "bleu", "rouge"), "citadine", (-0.10, 0.36, 0.55)), octavia=(("argent", "gris", "noir", "gris_vert", "bleu"), "break", (-0.10, 0.37, 0.50)),
    duster=(("gris_brun", "noir", "argent", "beige"), "SUV", (-0.10, 0.36, 0.65)), fourgonnette=(("blanc", "gris", "argent"), "utilitaire", (0.75, 0.45, 0.95)),
    tucson=(("blanc", "gris", "noir", "argent", "beige"), "SUV", (-0.05, 0.37, 0.65)), countryman=(("rouge", "noir", "gris", "blanc", "bleu", "beige"), "petit monospace surélevé", (-0.08, 0.36, 0.62)),
    astra=(("gris", "noir", "blanc", "bleu", "rouge"), "compacte trois portes", (-0.15, 0.36, 0.45)), scooter=(("bleu", "noir", "rouge", "blanc"), "scooter", (-0.25, 0.0, 0.78)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", nargs="*", default=list(MODELES))
    p.add_argument("--essai", help="dossier : écrit chaque modèle seul, sans pose")
    p.add_argument("--livraison", action="store_true")
    p.add_argument("--niveaux", action="store_true", help="avec --essai : écrit aussi les niveaux lointains")
    q = p.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    matieres()
    info, garde = {}, []
    for n in q.modeles:
        v, w, _, I = MODELES[n]()
        print("   lettres retirées :", LETTRES)
        LETTRES.clear()
        if w:
            I["roue"] = w.name
        info[v.name] = I
        garde += [v] + ([w] if w else []) + ([bpy.data.objects[I["roue_ar"]]] if I and "roue_ar" in I else [])
    ote([o for o in bpy.data.objects if o not in garde])
    for o in list(garde):
        n0, N, _ = NIVEAUX[genre(o.name)]
        garde += [niveau(o, k + 1, n) for k, n in enumerate(N)]
        if len(o.data.polygons) > n0:
            garde[garde.index(o)] = proche(o, n0)
    finit(info)
    if q.livraison:
        for nom, I in info.items():
            if nom in ROULANTS:
                t, g, I["siege"] = ROULANTS[nom]
                livre("2026", nom, I, t, g)
    me = bpy.data.meshes.new("palette")  # triangles porteurs : font exporter les matières de variante, retirés ensuite
    V = [m for m in bpy.data.materials if m.name.startswith("peinture_auto") or "__" in m.name]
    me.from_pydata([(i + x, y, -50) for i in range(len(V)) for x, y in ((0, 0), (1, 0), (0, 1))], [], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(V))])
    me.uv_layers.new(name="UVMap")
    for i, m in enumerate(V):
        me.materials.append(m)
        me.polygons[i].material_index = i
    C.scene.collection.objects.link(bpy.data.objects.new("palette", me))
    ex = dict(export_yup=True, export_image_format="JPEG", export_image_quality=92, export_tangents=False, export_extras=False, export_animations=False)
    if q.essai:
        d = Path(q.essai)
        for nom, I in info.items():
            L = [bpy.data.objects[nom]]
            if I:
                for x, y, n, r in appuis(I):
                    o = bpy.data.objects[n].copy()
                    o.matrix_world = Matrix.Translation((x, y, r)) @ Matrix.Rotation(0 if y >= 0 else math.pi, 4, "Z")
                    C.scene.collection.objects.link(o)
                    L.append(o)
            for k in (1, 2) if q.niveaux else ():
                o = bpy.data.objects[f"{nom}_lod{k}"]
                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                bpy.ops.export_scene.gltf(filepath=str(d / f"{nom}_lod{k}.glb"), use_selection=True, **ex)
            bpy.ops.object.select_all(action="DESELECT")
            for o in L:
                o.select_set(True)
            bpy.ops.export_scene.gltf(filepath=str(d / f"{nom}.glb"), use_selection=True, **ex)
        return
    brut = TMP / "brut.glb"
    bpy.ops.export_scene.gltf(filepath=str(brut), **ex)
    out = ROOT / "build" / "rue" / "vehicules.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    poses(brut, info, out)


if __name__ == "__main__":
    main()
