"""Voitures, fourgonnette et vélos du tronçon témoin : modèles d'artistes nettoyés, allégés, posés d'après photos et LiDAR -> build/rue/vehicules.glb

    nice -n 5 python pipeline/rue/vehicules.py [--modeles c3 octavia ...] [--essai dossier]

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
    "verre_voiture": ((0.03, 0.04, 0.038), 0.03, 0, dict(alpha=0.42)),
    "glace_phare": ((0.75, 0.78, 0.8), 0.05, 0, dict(alpha=0.22)),
    "glace_feu": ((0.26, 0.004, 0.006), 0.08, 0, dict(vernis=1)),
    "glace_clignotant": ((0.75, 0.2, 0.01), 0.1, 0, {}),
    "glace_blanche": ((0.55, 0.55, 0.55), 0.1, 0, {}),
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


def assemble(nom, L, regle, teinte, cible, poids=None, angle=38):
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
    for m, l in G.items():
        r = min(1.0, k * poids.get(m, 1.0))
        for o in l:  # chaque pièce réduite seule, puis fondue
            n = sum(len(q.vertices) - 2 for q in o.data.polygons)
            z = allege(o, max(24, int(n * r)))
            if z > 1500: print("   ", o.name, m, n, "->", z)
            for c in list(o.data.color_attributes):
                o.data.color_attributes.remove(c)
            if m != "plaque":
                lisse(o, angle)
            uv_unique(o)
            met(o, f"peinture_auto_{teinte}" if m == "peinture" else m)
        if m == "plaque":
            for o in l:
                uv_plaque(o)
        F.append(joint(l, f"{nom}_{m}"))
    lo, hi = boite(F)
    for o in F:
        if o.data.materials[0].name.startswith("peinture_auto"):
            uv_caisse(o, lo, hi)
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


def duster():
    L = charge("duster")
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, -9.2, 0))
    fl = [o for o in L if "_FL_wheel" in o.name]
    ote([o for o in L if re.search(r"_(FR|BL|BR)_wheel", o.name)])
    L = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("duster-11") and o not in fl]
    # Écusson et lettres : pièces chromées ou métal au milieu de la calandre et du hayon
    R = []
    for o in L:
        if re.search(r"exterior_(chrome|metal)", o.name):
            for q in morceaux(o):
                lo, hi = boite([q])
                d, c = hi - lo, (lo + hi) / 2
                logo = d.max() < 0.26 and abs(c[1]) < 0.75 and (c[0] < -1.75 or c[0] > 1.9) and d.max() < 0.26 and c[2] > 0.5
                (ote([q]) if logo else R.append(q))
        else:
            R.append(o)

    R += [plaque_posee(R, 0, 0.595, True), plaque_posee(R, 0, 0.867, False)]

    def regle(o):
        m, n = mat0(o), o.name
        if m == "plaque":
            return m
        if "mirror_" in n:
            return "reflecteur"
        for a, b in (("varnish", "peinture"), ("brakelights", "glace_feu"), ("blinker", "glace_clignotant"), ("rearlights_white", "glace_blanche"),
                     ("front_lamps", "ampoule"), ("rubber", "pneu"), ("brakes", "dessous"), ("metal_dark", "dessous"), ("sits", "sieges"), ("interior", "habitacle"),
                     ("panel", "habitacle"), ("black_plastic", "plastique_noir")):
            if m.startswith(a) or f"_{a}" in m or a in m:
                return b
        if "glass" in m:
            return "glace_phare" if "light" in n else "verre_voiture"
        if m.startswith("chrome"):
            return "reflecteur" if "light" in n else "chrome"
        if m.startswith("metal"):
            return "jante"
        return "plastique_noir"

    w, c, r = roue("roue_duster", fl, regle, 4000)
    v = assemble("duster", R, regle, "gris_brun", 24000)
    return v, w, [(1.4295 - 0.092 + 0.092, 0.788)], dict(essieu=(1.3375, -1.3375), voie=0.788, rayon=0.339)


def ducato():
    L = charge("ducato")
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01,) * 3, (0, -3.6, 0))
    fl = [o for o in L if "_FL_wheel" in o.name]
    ote([o for o in L if re.search(r"_(FR|BL|BR)_wheel", o.name)])
    L = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("ducato-14") and o not in fl]
    R = []
    for o in L:
        if re.search(r"exterior_(chrome|metal)", o.name):
            for q in morceaux(o):
                lo, hi = boite([q])
                d, c = hi - lo, (lo + hi) / 2
                logo = d.max() < 0.30 and abs(c[1]) < 0.75 and (c[0] < -2.2 or c[0] > 2.0) and 0.6 < c[2] < 1.7
                (ote([q]) if logo else R.append(q))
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
        feu = (P[:, 0] < -2.2) & (np.abs(P[:, 1]) < 0.23) & (np.abs(P[:, 2] - 2.136) < 0.045)
        h = np.where(feu, 1, h)
        P[:, 2] += h * DH
        P[:, 0] -= h * 0.20 * np.clip((P[:, 0] - 0.2) / 0.9, 0, 1)
        P[:, 0] += DL / 2
        pose_pts(o, P)

    R += [plaque_posee(R, 0, 0.498, True), plaque_posee(R, 0.421, 0.874, False)]

    def regle(o):
        m, n = mat0(o), o.name
        if m == "plaque":
            return m
        if "mirror_left" in n or "mirror_right" in n:
            return "glace_clignotant" if "blinker" in n else "reflecteur"
        for a, b in (("varnish", "peinture"), ("brakelights", "glace_feu"), ("blinker", "glace_clignotant"), ("rearlights_white", "glace_blanche"),
                     ("front_lamps", "ampoule"), ("rubber", "pneu"), ("brakes", "dessous"), ("metal_dark", "dessous"), ("sits", "sieges"), ("interior", "habitacle"),
                     ("panel", "habitacle"), ("black_plastic", "plastique_noir")):
            if a in m:
                return b
        if "glass" in m:
            return "glace_phare" if "light" in n else "verre_voiture"
        if m.startswith("chrome"):
            return "reflecteur" if "light" in n else "chrome"
        return "jante"

    w, c, r = roue("roue_ducato", fl, regle, 2600)
    v = assemble("fourgonnette", R, regle, "blanc", 30000)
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
        return {"Metallic": "peinture", "ZwartDof": "plastique_noir", "InterieurGrijs": "habitacle", "MetallicGland": "chrome", "Glas": "verre_voiture",
                "GlansZwart": "noir_brillant", "GlasNormals": "glace_phare", "RoodGlas": "glace_feu", "Metallic_Dof": "plastique_noir",
                "ZwartSatine": "habitacle", "VloerBedekking": "dessous", "ZwartGlans": "habitacle", "Klok": "habitacle", "Toerenteller": "habitacle",
                "material_0": "habitacle", "Material": "habitacle"}.get(m, "plastique_noir")

    w = assemble("roue_c3", W, regle, "gris", 7000, dict(pneu=0.42, jante=1.0))
    q = pts(w)
    r = (q[:, 2].max() - q[:, 2].min()) / 2
    R = [o for o in num.values() if o not in W]
    poids = dict(habitacle=0.05, plastique_noir=0.05, peinture=0.22, verre_voiture=0.05, noir_brillant=0.35, glace_phare=1.2, glace_feu=0.8, chrome=0.5, reflecteur=1.5, plaque=9, dessous=0.1)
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
        if m.startswith("glace_") or m == "noir_brillant":
            return m
        if o in ids:
            return "sieges" if m.startswith("sits") else "habitacle"
        lo, hi = boite([o])
        c = (lo + hi) / 2
        if m == "textura_2":
            return "glace_feu" if hi[2] - lo[2] < 0.05 or hi[1] - lo[1] > 0.15 else "plastique_noir"
        return {"kastle": "peinture", "sklo": "verre_voiture", "svetla_uni_sklo": "glace_phare", "svetla_uni": "noir_brillant", "svetlo_blinkr": "glace_clignotant",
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


def reteinte(a, masque, coul, clair=1.0):
    """Remplace la teinte sous le masque (0..1) en gardant les nuances : salissures et éclats restent."""
    masque = cv2.GaussianBlur(masque.astype("f4"), (0, 0), 0.8)[..., None]
    if (masque[..., 0] > 0.5).sum() < 50:
        return a
    g = a.max(-1, keepdims=True)
    g = np.clip(g / max(float(np.median(g[masque[..., 0] > 0.5])), 0.02), 0.3, 2.5)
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
        return reteinte(a, (t[..., 1] > 0.55) & ((t[..., 0] > 315) | (t[..., 0] < 10)), cadre)
    return f


def velo(cle, long, avant, cible, taille=1024, poids=None, retouches=None):
    """Vélo texturé : garde ses UV et ses cartes, réduit pièce par pièce (les rayons gardent leur nombre)."""
    L = charge(cle)
    lo, hi = boite(L)
    e = long / (hi - lo)[1]
    repere(L, [[0, avant, 0], [-avant, 0, 0], [0, 0, 1]], (e, e, e), (*((lo + hi) / 2)[:2], lo[2]))
    G = {}
    for o in L:
        G.setdefault(mat0(o), []).append(o)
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
    return velo("velo_ville", 1.80, -1, 12500, retouches=dict(rouge=ville(None), bleu=ville((0.10, 0.155, 0.235)), noir=ville((0.085, 0.085, 0.09)), jaune=ville((0.62, 0.36, 0.05)), gris=ville((0.40, 0.41, 0.42))))


FIN = dict(peinture=2.2, verre_voiture=1.3, plaque=9, glace_feu=1.0, glace_phare=1.0, habitacle=0.25, sieges=0.4, dessous=0.15, plastique_noir=1.4, noir_brillant=0.9, ampoule=0.1, reflecteur=0.2)


def simplifie(me, k, mat, fond=True):
    """Avant réduction : retire les pièces trop petites pour être vues à cette distance, fond les faces presque coplanaires (les baguettes gardent leur forme)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=4e-4)
    if not mat.startswith(("plaque", "glace", "verre", "velo", "jante", "pneu")):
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
            if np.ptp(P, axis=0).max() < (0.05 if k == 1 else 0.13):
                petits += piece
        if len(petits) < len(bm.verts):
            bmesh.ops.delete(bm, geom=petits, context="VERTS")
    if fond and not mat.startswith("velo"):
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(5 if k == 1 else 11), verts=bm.verts, edges=bm.edges, delimit={"UV"} if mat.startswith("plaque") else set())
        bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()


def niveau(o, k, cible):
    """Copie allégée d'un véhicule ou d'une roue : chaque matière réduite à part, avec plus de triangles pour la peinture."""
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
        if o.name == "c3" and m in ("habitacle", "plastique_noir"):  # garnitures de portière : invisibles de loin, elles perceraient la tôle réduite
            bm = bmesh.new()
            bm.from_mesh(me)
            X = [(f, f.calc_center_median()) for f in bm.faces]
            bmesh.ops.delete(bm, geom=[f for f, c in X if abs(c.y) > 0.50 and 0.2 < c.z < (0.90 if m != "habitacle" else 1.0) and abs(c.x) < 1.35], context="FACES")
            bm.to_mesh(me)
            bm.free()
        if m == "ampoule" and len(L) > 1:
            me.clear_geometry()
            continue
        if o.name == "roue_c3" and m == "pneu":  # sculptures en mille morceaux : pneu tourné au même profil
            P = pts(q)
            a, e = np.hypot(P[:, 0], P[:, 2]), P[:, 1]
            r1, r0, y0, y1 = a.max(), np.percentile(a, 1), e.min(), e.max()
            prof = [(r0, y0 + 0.012), (r0 + 0.45 * (r1 - r0), y0), (r1 - 0.012, y0 + 0.012), (r1, y0 + 0.035), (r1, y1 - 0.035), (r1 - 0.012, y1 - 0.012), (r0 + 0.45 * (r1 - r0), y1), (r0, y1 - 0.012)]
            prof = prof if k == 1 else [prof[i] for i in (0, 2, 5, 7)]
            nt, np_ = (36, 16)[k - 1], len(prof)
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
        if m == "velo_ville_seat":  # selle et porte-bagages : se déchirent si on les réduit
            continue
        if o.name == "c3" and m == "plastique_noir":  # déjà très allégé : seulement les petites pièces retirées
            simplifie(me, k, m, False)
            continue
        simplifie(me, k, m)
        if len(me.polygons):
            allege(q, max(2 if m == "plaque" else 12, int(cible * w / sum(p))), (1.5e-3 if "c3" in o.name else 4e-4) * k)
            print("   ", o.name, k, m, int(cible * w / sum(p)), "->", len(me.polygons))
        lisse(q, 42)
    r = joint(L, f"{o.name}_lod{k}")
    r.data.validate(clean_customdata=False)
    print(f"{r.name} : {len(r.data.polygons)} triangles", flush=True)
    return r


NIVEAUX = dict(auto=((9400, 3300), (0, 11, 26, 1000)), roue=((1300, 300), (0, 11, 26, 1000)), velo=((5000, 1700), (0, 3.6, 13, 1000)))
MODELES = dict(c3=c3, octavia=octavia, duster=duster, ducato=ducato, velo_dame=velo_dame, velo_ville=velo_ville)


# ------------------------------------------------------------------ GLB final : maillages partagés, variantes de teinte, poses

def lit(f):
    b = f.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def ecrit(f, g, b):
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    b += b"\0" * (-len(b) % 4)
    g["buffers"][0]["byteLength"] = len(b)
    f.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b)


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

    def pose(nom, genre, teinte, R, t):
        """Nœuds jumeaux, un par niveau de détail."""
        D = NIVEAUX[genre][1]
        q, t = gltf_trs(R, t)
        for k in range(3):
            noeuds.append(dict(name=f"{nom}_{len(noeuds):03d}_lod{k}", mesh=maille(nom + (f"_lod{k}" if k else ""), teinte), rotation=q, translation=t, extras=dict(lod=k, min=D[k], max=D[k + 1])))

    for v in P["vehicules"]:
        nom = v["modele"]
        if nom not in M:
            continue
        I = info[nom]
        if not I:
            (R, o), dist = pose_velo(v, arc, sol_vu, nuage(g, b, M[nom]))
            pose(nom, "velo", v.get("teinte"), R, o)
            print(f"{nom:12s} {v.get('arceau', '')} {o.round(2)} arceau le plus proche à {dist:.3f} m")
            continue
        f, l = axes(v["cap"])
        c = np.array([*v["xy"], 0.0])
        K = [(x, s * I["voie"]) for x in I["essieu"] for s in (1, -1)]
        A = np.array([[x, y, 1] for x, y in K])
        for a, ec in sorted(((a, e) for a in np.arange(-0.9, 0.25, 0.08) for e in np.arange(-0.24, 0.25, 0.08)), key=lambda q: math.hypot(*q)):  # plus petit recul qui évite de monter une roue sur la bordure
            c = np.array([*v["xy"], 0.0]) + f * a + l * ec
            H = np.array([sol_vu(*(c + f * x + l * y)[:2]) for x, y in K])
            s = np.linalg.lstsq(A, H, rcond=None)[0]
            if np.abs(A @ s - H).max() < 0.012 and abs(s[1]) < 0.045:
                break
        R, o = cadre(f, l, s), np.array([c[0], c[1], s[2]])
        pose(nom, "auto", v.get("teinte"), R, o)
        e = []
        for (x, y), h in zip(K, H):  # chaque roue descend ou monte jusqu'au sol modélisé, comme une suspension
            sg = np.sign(y)
            t = math.radians(v.get("braquage", 0) if x > 0 else 0) + (0 if sg > 0 else math.pi)
            W = R @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
            p = o + R @ np.array([x, y, I["rayon"]])
            p[2] += h - (o + R @ np.array([x, y, 0]))[2]
            for _ in range(3):
                p[2] += sol_vu(p[0], p[1]) + I["rayon"] * R[2, 2] - 0.003 - p[2]
            pose(I["roue"], "roue", None, W, p)
            e.append(p[2] - I["rayon"] * R[2, 2] - sol_vu(p[0], p[1]))
        ecart = max(ecart, np.abs(e).max())
        print(f"{nom:12s} {v['xy']} déplacée de {math.hypot(a, ec):.2f} m, sol {H.round(3)} suspension {np.abs(np.array([[x, y, 1] for x, y in K]) @ s - H).max():.3f} roue/sol {np.abs(e).max():.4f}")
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", nargs="*", default=list(MODELES))
    p.add_argument("--essai", help="dossier : écrit chaque modèle seul, sans pose")
    p.add_argument("--niveaux", action="store_true", help="avec --essai : écrit aussi les niveaux allégés")
    q = p.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    matieres()
    info, garde = {}, []
    for n in q.modeles:
        v, w, _, I = MODELES[n]()
        if w:
            I["roue"] = w.name
        info[v.name] = I
        garde += [v] + ([w] if w else [])
    ote([o for o in bpy.data.objects if o not in garde])
    if not q.essai or q.niveaux:
        for o in list(garde):
            t = "roue" if o.name.startswith("roue") else "velo" if o.name.startswith("velo") else "auto"
            garde += [niveau(o, k + 1, n) for k, n in enumerate(NIVEAUX[t][0])]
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
                for x in I["essieu"]:
                    for s in (1, -1):
                        o = bpy.data.objects[I["roue"]].copy()
                        o.matrix_world = Matrix.Translation((x, s * I["voie"], I["rayon"])) @ Matrix.Rotation(0 if s > 0 else math.pi, 4, "Z")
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
