"""Ce qui bouge dans la rue : voitures, conducteurs, passants -> build/rue/vie/vie.glb

    PYTHONPATH=pipeline python pipeline/rue/vie.py
    PYTHONPATH=pipeline python pipeline/rue/vie.py --entree build/rue-1932
    PYTHONPATH=pipeline python pipeline/rue/vie.py --trajets [--entree ...]      les trajets seuls, dans le GLB déjà fait

Personnages et marches : Microsoft Rocketbox (MIT), fichiers FBX et TGA dans data/work/tiers/rocketbox/, seulement lus : aucun script de ce dépôt n'est lancé.
Dans le GLB : la voiture regarde +x, un passant +z. Nœud `trajets` : les lignes de trajets.py et, par véhicule et par passant, ce qu'il en fait.

Qui roule et qui marche : data/rue/vie-mobiles.json. Un modèle s'ajoute là, sans toucher au code.
{époque: {
  "pause", "depart"      secondes entre deux voitures, et avant la première. Une seule roule à la fois ; à chaque passage la page tire au sort un modèle
                         autre que le précédent, dans une teinte autre que la précédente.
  "vehicules": {nom: {   nom libre, sans espace, unique
    "source"             GLB, chemin depuis la racine du dépôt ; par défaut vehicules.glb de l'époque
    "caisse"             [près, moyen, loin] : noms de nœuds ou de mailles du GLB. Le dernier est repris pour un niveau manquant.
                         Caisse SANS ses roues ; repère glTF : avant vers +x, haut vers +y, gauche vers -z, sol à y = 0, x = 0 au milieu des essieux (sinon donner "essieux").
    "roue"               [près, moyen, loin] : une seule roue, centrée sur son axe ; axe le long de z, dehors de la jante vers -z.
    "roue_ar"            pareil, si la roue arrière est autre (jumelée, tambour) ; "roue" n'est alors que l'avant
    "decoupe"            au lieu de "roue" quand les roues tiennent à la caisse, en morceaux à part : [[x0, x1, z0, y1] à l'avant, [x0, x1, z0, y1] à l'arrière]. Tout morceau
                         entre x0 et x1, sous y1 et plus loin du milieu que z0 devient roue ; essieux, voie et rayon sont alors mesurés
    "essieux"            [avant, arrière] en x (m) ; ou "empattement" (m) si l'origine est au milieu
    "voie"               du milieu de la voiture au centre d'une roue, en z (m) ; [avant, arrière] si elles diffèrent ; 0 : une seule roue, au milieu
    "braquage"           le plus grand angle des roues avant, en degrés (25 par défaut) ; 0 si elles tiennent à la caisse
    "rayon"              de la roue (m) ; mesuré sur la maille si absent
    "gabarit"            [longueur, largeur] hors tout (m) : place libre à vérifier sur le trajet, distance d'arrêt, ombre au sol
    "peinture"           début du nom de la matière à teinter ; "peinture_auto" par défaut. null : aucune
    "teintes"            [[r, g, b], ...] linéaires, 0 à 1. Prendre d'autres teintes que les voitures garées du même modèle.
    "conducteur"         un nom de "conducteurs", ou null ; "siege" [x, y, z] : décalage du siège par rapport à celui d'une berline ordinaire (m)
    "vitesse"            la plus grande (m/s) ; "trajet" : nom dans trajets.py ("voiture" par défaut) ; "poids" : chances au tirage (1 par défaut) }}
  "conducteurs": {nom: {"modele", "prefixe", "pose"}}
  "passants": {nom: {
    "modele", "prefixe"  FBX et début du nom des textures ; "marche", "attente" : clips
    "allure"             part de la vitesse du clip ; "trajets" : suivis l'un après l'autre (trajets.py) ; "fait" : mètres déjà faits au départ
    "clarte"             1 par défaut ; "efface" [[x0, y0, x1, y1], ...] : motifs gommés de la couleur du corps (parts de l'image)
    "teint"              [[teinte min, max, saturation min, teinte, saturation x, clarté x], ...] : habits recolorés (degrés)
    "habits"             ce que tenue.py ajoute : manteau, jupe, chapeau (son en-tête dit comment) ; vaut aussi pour un conducteur }}
}}
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import bmesh  # noqa: E402  après bpy
import cv2
import numpy as np
from PIL import Image
from mathutils import Matrix, Vector
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trajets  # noqa: E402
from tenue import habille  # noqa: E402
from vehicules import ecrit, lit, menage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "work" / "tiers" / "rocketbox"
TMP = Path(tempfile.mkdtemp(prefix="vie_"))
MOBILES = ROOT / "data" / "rue" / "vie-mobiles.json"
LOIN = 2600                    # triangles d'un passant au-delà de 14 m


def fbx(nom):
    avant = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(SRC / f"{nom}.fbx"))
    return [o for o in bpy.data.objects if o not in avant]


def ote(L):
    for o in L:
        bpy.data.objects.remove(o, do_unlink=True)


def image(nom, a):
    f = TMP / f"{nom}.png"
    cv2.imwrite(str(f), a)
    i = bpy.data.images.load(str(f))
    i.name = nom
    return i


def recolore(k, E):
    """Motifs gommés, habits reteints (BGR)."""
    h, w = k.shape[:2]
    if E.get("efface"):
        m = np.zeros((h, w), "u1")
        for x0, y0, x1, y1 in E["efface"]:
            m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
        k = cv2.inpaint(k, m, 5, cv2.INPAINT_TELEA)
    for bas, haut, smin, teinte, ks, kv in E.get("teint", []):
        q = cv2.cvtColor(k.astype("f4") / 255, cv2.COLOR_BGR2HSV)
        p = np.clip((q[..., 1] - smin) / 0.08, 0, 1) * ((q[..., 0] >= bas) & (q[..., 0] <= haut)) * np.clip(q[..., 2] / 0.04, 0, 1)
        p = cv2.GaussianBlur(p.astype("f4"), (0, 0), 1)[..., None]
        q = np.stack([np.full_like(q[..., 0], teinte), np.clip(q[..., 1] * ks, 0, 1), np.clip(q[..., 2] * kv, 0, 1)], -1)
        k = (k * (1 - p) + cv2.cvtColor(q, cv2.COLOR_HSV2BGR) * 255 * p).clip(0, 255).astype("u1")
    return k


def matiere(nom, prefixe, partie, taille, E):
    """Couleur, et deux fois et quatre fois plus petites, normale et rugosité (tirée de la carte de brillance). `opacity` : cheveux et cils, à découpe."""
    def lis(x):  # OpenCV ne lit pas le TGA ; canaux remis dans son ordre
        a = np.asarray(Image.open(SRC / f"{prefixe}_{partie}_{x}.tga"))
        return a[..., [2, 1, 0, 3][: a.shape[-1]]]

    red = lambda a, d=1: cv2.resize(a, (taille // d,) * 2, interpolation=cv2.INTER_AREA)
    c = lis("color")
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    n, li = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    t = n.new("ShaderNodeTexImage")
    k = red(c)
    if partie == "body":
        k = recolore(k[..., :3].copy(), E)
    k[..., :3] = np.clip(k[..., :3].astype("f4") * E.get("clarte", 1), 0, 255).astype("u1")
    t.image = image(f"{nom}_c", k)
    li.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0
    b.inputs["Roughness"].default_value = 0.8
    if partie.endswith("opacity"):
        s = n.new("ShaderNodeMath")
        s.operation = "GREATER_THAN"
        s.inputs[1].default_value = 0.4
        li.new(t.outputs[1], s.inputs[0])
        li.new(s.outputs[0], b.inputs["Alpha"])
        b.inputs["Roughness"].default_value = 0.6
        m.use_backface_culling = False
        return m
    m.use_backface_culling = True
    t = n.new("ShaderNodeTexImage")
    t.image = image(f"{nom}_n", red(lis("normal"), 2)[..., :3])
    t.image.colorspace_settings.name = "Non-Color"
    q = n.new("ShaderNodeNormalMap")
    li.new(t.outputs[0], q.inputs["Color"])
    li.new(q.outputs[0], b.inputs["Normal"])
    s = red(lis("specular"), 4)[..., :3].astype("f4").mean(-1) / 255
    r = np.clip((0.92 if partie == "body" else 0.68) - 0.55 * s, 0.35, 1)
    orm = np.stack([np.zeros_like(r), r, np.ones_like(r)], -1)
    t = n.new("ShaderNodeTexImage")
    t.image = image(f"{nom}_orm", (orm * 255).astype("u1"))
    t.image.colorspace_settings.name = "Non-Color"
    e = n.new("ShaderNodeSeparateColor")
    li.new(t.outputs[0], e.inputs[0])
    li.new(e.outputs["Green"], b.inputs["Roughness"])
    return m


def personnage(nom, E, tailles=(1024, 512, 512)):
    """Importe un personnage : squelette réduit au corps et aux mains, matières refaites."""
    prefixe = E["prefixe"]
    L = fbx(E["modele"])
    A = next(o for o in L if o.type == "ARMATURE")
    M = next(o for o in L if o.type == "MESH")
    ote([o for o in L if o not in (A, M)])
    for x in (*A.data.bones, *M.vertex_groups):      # les enfants ont d'autres noms d'os
        x.name = x.name.replace("Bip02", "Bip01")
    A.name, M.name, M.data.name = f"squelette_{nom}", f"passant_{nom}", f"passant_{nom}"
    seules = [i for i, m in enumerate(M.data.materials) if "opacity" in m.name and not (SRC / f"{prefixe}_opacity_color.tga").exists()]
    if seules:  # cils sans texture dans la source : faces retirées
        B = bmesh.new()
        B.from_mesh(M.data)
        bmesh.ops.delete(B, geom=[f for f in B.faces if f.material_index in seules], context="FACES")
        B.to_mesh(M.data)
        B.free()
    for i, m in enumerate(M.data.materials):
        if i in seules:
            continue
        p = m.name.split("_")[-1].split(".")[0]
        p = {"glasses": "glasses_opacity"}.get(p, p)
        M.data.materials[i] = matiere(f"passant_{nom}_{p}", prefixe, p, tailles[("body", "head", "opacity").index(p.split("_")[-1])], E)
    # Le visage ne s'anime pas : ses os rejoignent la tête.
    tete = A.data.bones["Bip01 Head"]
    face = [b.name for b in tete.children_recursive]
    g = M.vertex_groups
    if "Bip01 Head" not in g:
        g.new(name="Bip01 Head")
    but, indices = g["Bip01 Head"], {g[n].index for n in face if n in g}
    for v in M.data.vertices:
        w = sum(x.weight for x in v.groups if x.group in indices)
        if w > 0:
            but.add([v.index], w, "ADD")
    for n in face:
        if n in g:
            g.remove(g[n])
    A.animation_data_clear()
    bpy.context.view_layer.objects.active = A
    bpy.ops.object.mode_set(mode="EDIT")
    for n in face:
        A.data.edit_bones.remove(A.data.edit_bones[n])
    bpy.ops.object.mode_set(mode="OBJECT")
    return A, M


def ordre(A):
    f = [b for b in A.data.bones if b.parent is None]
    while f:
        b = f.pop(0)
        yield b.name
        f += list(b.children)


def copie_pose(S, A, k):
    """Donne à A l'orientation de chaque os de S (mêmes noms, mêmes axes) ; bassin à l'échelle k. L'avance est portée par l'objet S : tout passe par le monde."""
    W = A.matrix_world.inverted() @ S.matrix_world
    for n in ordre(A):
        if n not in S.pose.bones:
            continue
        p, s = A.pose.bones[n], W @ S.pose.bones[n].matrix
        o = Vector(s.translation) * k if p.parent is None else (p.parent.matrix @ p.parent.bone.matrix_local.inverted() @ p.bone.matrix_local).translation
        p.matrix = Matrix.LocRotScale(o, s.to_quaternion(), None)
        bpy.context.view_layer.update()


def cle(A, f):
    for p in A.pose.bones:
        p.rotation_mode = "QUATERNION"
        p.keyframe_insert("rotation_quaternion", frame=f)
        if p.parent is None:
            p.keyframe_insert("location", frame=f)


def piste(A, nom):
    """Range l'action en cours dans une piste, qui devient une animation du GLB."""
    a = A.animation_data.action
    t = A.animation_data.nla_tracks.new()
    t.name = a.name = nom
    t.strips.new(nom, 0, a)
    t.mute = True
    A.animation_data.action = None


def tend(A, c, d):
    """Déplace la cheville c de d (repère du squelette) : cuisse et mollet pivotent, le pied garde son orientation."""
    cu, mo, pi = (A.pose.bones[f"Bip01 {c} {n}"] for n in ("Thigh", "Calf", "Foot"))
    H, K, F = (p.matrix.translation.copy() for p in (cu, mo, pi))
    a, b, T = (K - H).length, (F - K).length, F + d
    qc, qm, q = (p.matrix.to_quaternion() for p in (cu, mo, pi))
    u = T - H
    l = min(u.length, a + b - 1e-4)
    u.normalize()
    x = (a * a - b * b + l * l) / (2 * l)
    g = (K - H) - u * (K - H).dot(u)
    k = H + u * x + g.normalized() * math.sqrt(max(a * a - x * x, 0))
    for p, r, avant, apres, o in ((cu, qc, K - H, k - H, H), (mo, qm, F - K, H + u * l - k, k)):
        p.matrix = Matrix.LocRotScale(o, avant.rotation_difference(apres) @ r, None)
        bpy.context.view_layer.update()
    pi.matrix = Matrix.LocRotScale(pi.matrix.translation, q, None)
    bpy.context.view_layer.update()


def appuis(P):
    """Corrections (m) qui tiennent immobile l'avant du pied tant qu'il touche le sol ; P : ses places dans la rue, sur un cycle."""
    n, pas = len(P) - 1, P[-1] - P[0]
    bas = P[:-1, 2] < P[:, 2].min() + 0.02
    suite = lambda i: next((j for j in range(n) if not bas[(i + j) % n]), n)     # le plus long passage au sol ; le pied qui passe rase aussi
    i0 = max((i for i in range(n) if not bas[i - 1]), key=suite)
    idx, fin = np.arange(i0, i0 + n), suite(i0)
    Q = P[idx % n] + (idx // n)[:, None] * pas
    cible = np.median(Q[:fin], axis=0)
    cible[2] = Q[:fin, 2].min()
    D = np.zeros((n, 3))
    D[:fin] = cible - Q[:fin]
    for j in range(fin, n):  # entre deux appuis, la correction passe en douceur de l'une à l'autre
        t = (j - fin + 1) / (n - fin + 1)
        D[j] = D[fin - 1] + (D[0] - D[fin - 1]) * t * t * (3 - 2 * t)
        # un pied qui passe ne rase pas le sol
        D[j, 2] = max(D[j, 2], cible[2] + 0.05 * min(t, 1 - t, 0.4) - Q[j, 2])
    R = np.zeros((n + 1, 3))
    R[idx % n] = D
    R[n] = R[0]
    return R


def semelle(M):
    """Hauteur du point le plus bas, dans la pose en cours."""
    e = M.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = e.to_mesh()
    return min((e.matrix_world @ v.co).z for v in m.vertices)


def marche(A, M, clip):
    """Cycle de marche sur place, avance moyenne retirée, pied posé tenu immobile. Renvoie la foulée et la durée."""
    sc = bpy.context.scene
    L = fbx(clip)
    S = next(o for o in L if o.type == "ARMATURE")
    a, b = map(int, S.animation_data.action.frame_range)
    sc.frame_set(a)
    # Échelle : hauteur de hanche du personnage, comparée à celle de l'animation au repos.
    os_ = lambda X, a, b: (X.data.bones[f"Bip01 L {a}"].head_local - X.data.bones[f"Bip01 L {b}"].head_local).length
    h = lambda X: os_(X, "Thigh", "Calf") + os_(X, "Calf", "Foot")
    k = h(A) / h(S)
    P = lambda f, n="Bip01 Pelvis": (sc.frame_set(f), S.matrix_world @ S.pose.bones[n].matrix.translation)[1]
    av = (P(b) - P(a)) * k
    av.z = 0
    foulee = av.length
    R3 = A.matrix_world.to_3x3()
    av = R3.inverted() @ av
    A.rotation_mode = "QUATERNION"
    A.animation_data_create()
    act = A.animation_data.action = bpy.data.actions.new("marche")
    pieds = {"L": [], "R": []}
    for f in range(a, b + 1):
        sc.frame_set(f if f < b else a)
        copie_pose(S, A, k)
        t = (f - a) / (b - a)
        r = next(p for p in A.pose.bones if p.parent is None)
        m = r.matrix.copy()
        m.translation -= av * (t if f < b else 0)
        r.matrix = m
        bpy.context.view_layer.update()
        cle(A, f - a)
        for c in pieds:
            pieds[c].append(np.array(A.matrix_world @ (A.pose.bones[f"Bip01 {c} Toe0"].matrix.translation + av * t)))
    ote(L)
    D = {c: appuis(np.array(v)) for c, v in pieds.items()}
    for f in range(b - a + 1):
        sc.frame_set(f)
        for c in D:
            tend(A, c, R3.inverted() @ Vector(D[c][f]))
        cle(A, f)
    # Semelle au sol : chaussures et cheville n'ont pas la même hauteur d'un personnage à l'autre.
    bas = R3.inverted() @ Vector((0, 0, np.median([(sc.frame_set(f), semelle(M))[1] for f in range(b - a)])))
    for f in range(b - a + 1):
        sc.frame_set(f)
        r = next(p for p in A.pose.bones if p.parent is None)
        m = r.matrix.copy()
        m.translation -= bas
        r.matrix = m
        bpy.context.view_layer.update()
        cle(A, f)
    print(f"{M.name} : échelle {k:.3f}, foulée {foulee:.3f} m en {(b - a) / 30:.2f} s, pied corrigé de {max(np.abs(d).max() for d in D.values()) * 100:.1f} cm au plus")
    bassin = np.mean([(sc.frame_set(f), A.pose.bones["Bip01 Pelvis"].matrix.translation)[1] for f in range(b - a)], axis=0)
    piste(A, f"marche_{M.name[8:]}")
    return foulee, (b - a) / 30, k, bassin


def attente(A, M, clip, k, bassin, images=150):
    """Debout sur place, le bassin là où la marche le tient ; jouée en va-et-vient."""
    sc = bpy.context.scene
    L = fbx(clip)
    S = next(o for o in L if o.type == "ARMATURE")
    a, b = map(int, S.animation_data.action.frame_range)
    A.animation_data.action = bpy.data.actions.new("attente")
    n = min(images, b - a)
    d = None
    for f in range(0, n + 1, 5):
        sc.frame_set(a + f)
        copie_pose(S, A, k)
        r = next(p for p in A.pose.bones if p.parent is None)
        if d is None:
            d = Vector(bassin) - A.pose.bones["Bip01 Pelvis"].matrix.translation
            haut = A.matrix_world.to_3x3().inverted() @ Vector((0, 0, 1))
            haut.normalize()
            d -= haut * d.dot(haut)
            bpy.context.view_layer.update()
            d -= A.matrix_world.to_3x3().inverted() @ Vector((0, 0, semelle(M)))
        m = r.matrix.copy()
        m.translation += d
        r.matrix = m
        bpy.context.view_layer.update()
        cle(A, f)
    ote(L)
    piste(A, f"attente_{M.name[8:]}")


def exporte(objets, f, anime):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objets:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(f), use_selection=True, export_yup=True, export_image_format="AUTO", export_animations=anime, export_extras=True,
                              export_animation_mode="NLA_TRACKS", export_force_sampling=True, export_optimize_animation_size=False, export_def_bones=False, export_skins=anime)


def allege(M, but):
    """Copie à `but` triangles, même squelette."""
    o = M.copy()
    o.data = M.data.copy()
    o.name = o.data.name = f"{M.name}_lod1"
    bpy.context.collection.objects.link(o)
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    n = sum(len(p.vertices) - 2 for p in o.data.polygons)
    d = o.modifiers.new("d", "DECIMATE")
    d.ratio = min(1, but / n)
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear()
    me.validate()
    o.data, me.name = me, o.name
    o.modifiers.new("squelette", "ARMATURE").object = M.parent
    return o


def morceaux(g, b, m, boites):
    """Sépare d'une maille ce qui tient dans chaque boîte ; renvoie la caisse, et par essieu la roue gauche recentrée, son axe et son rayon."""
    def lis(i):
        a = g["accessors"][i]
        v, t, k = g["bufferViews"][a["bufferView"]], np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]), {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.ndarray((a["count"], k), t, bytes(b), v.get("byteOffset", 0) + a.get("byteOffset", 0), (v.get("byteStride") or t.itemsize * k, t.itemsize)).copy(), a

    def pose(x, a):
        while len(b) % 4:
            b.append(0)
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(b), byteLength=x.nbytes))
        b.extend(x.tobytes())
        g["accessors"].append({k: v for k, v in a.items() if k not in ("byteOffset", "min", "max")} | dict(bufferView=len(g["bufferViews"]) - 1, count=len(x)) | (dict(min=x.min(0).tolist(), max=x.max(0).tolist()) if a["type"] == "VEC3" else {}))
        return len(g["accessors"]) - 1

    lots = [[] for _ in range(1 + len(boites))]
    for p in m["primitives"]:
        A = {k: lis(v) for k, v in p["attributes"].items()}
        (I, ai), P = lis(p["indices"]), A["POSITION"][0]
        _, u = np.unique(np.round(P, 4), axis=0, return_inverse=True)
        u, T = u.ravel(), I.reshape(-1, 3)
        q = u[T]
        n = u.max() + 1
        _, c = connected_components(coo_matrix((np.ones(2 * len(q)), (np.r_[q[:, 0], q[:, 1]], np.r_[q[:, 1], q[:, 2]])), (n, n)), directed=False)
        c, qui = c[u], np.zeros(c.max() + 1, int)
        borne = lambda f, x: (r := np.full(len(qui), np.inf if f is np.minimum else -np.inf), f.at(r, c, x))[0]
        x0, x1, y1, z0, z1 = borne(np.minimum, P[:, 0]), borne(np.maximum, P[:, 0]), borne(np.maximum, P[:, 1]), borne(np.minimum, np.abs(P[:, 2])), borne(np.maximum, P[:, 2])
        for i, (a, e, z, y) in enumerate(boites):
            k = (x0 > a) & (x1 < e) & (z0 > z) & (y1 < y)
            qui[k] = np.where(z1[k] < 0, i + 1, -1)     # à droite : retiré, la gauche sert deux fois
        for i, l in enumerate(lots):
            t = T[qui[c[T[:, 0]]] == i]
            if len(t):
                s, r = np.unique(t, return_inverse=True)
                l.append((p, {k: (v[0][s], v[1]) for k, v in A.items()}, r.reshape(-1, 1).astype("<u4"), ai))
    R = []
    for i, l in enumerate(lots):
        o = np.zeros(3)
        if i:
            Q = np.concatenate([x[1]["POSITION"][0] for x in l])
            o, r = (Q.min(0) + Q.max(0)) / 2, float(np.ptp(Q[:, 1]) / 2)
        n = dict(primitives=[{k: v for k, v in p.items() if k not in ("attributes", "indices")} | dict(indices=pose(I, a | dict(componentType=5125)), attributes={k: pose((v - o.astype("f4")).astype("<f4") if k == "POSITION" else v, x) for k, (v, x) in A.items()})
                             for p, A, I, a in l])
        R.append((n, o, r) if i else n)
    return R


def vehicules(source, L, f):
    """Les modèles tirés d'un même GLB : trois niveaux de caisse et de roue, peinture à part pour chacun."""
    g, b = lit(source)
    b = bytearray(b)
    N = {m["name"]: i for i, m in enumerate(g["meshes"])} | {n["name"]: n["mesh"] for n in g["nodes"] if "mesh" in n and "name" in n}
    mailles, noeuds = [], []

    def maille(noms, k):
        nom = noms[min(k, len(noms) - 1)]
        if nom not in N:
            raise SystemExit(f"{source} : pas de « {nom} » ; il y a {sorted(N)}")
        return copy.deepcopy(g["meshes"][N[nom]])

    def boite(m):
        a = [g["accessors"][p["attributes"]["POSITION"]] for p in m["primitives"]]
        return np.min([x["min"] for x in a], 0), np.max([x["max"] for x in a], 0)

    for nom, V in L.items():
        deux = lambda x: x if isinstance(x, list) else [x, x]
        if "decoupe" in V:
            D = [morceaux(g, b, maille(V["caisse"], k), V["decoupe"]) for k in range(len(V["caisse"]))]
            niveaux = [[d[0], d[1][0], d[2][0]] for d in D]
            (_, av, rav), (_, ar, rar) = D[0][1:]
            e, voie, rayon = [float(av[0]), float(ar[0])], [float(-av[2]), float(-ar[2])], (rav + rar) / 2
            if abs(rav - rar) > 0.02:
                raise SystemExit(f"{nom} : roues de {rav:.3f} et {rar:.3f} m, découpe à revoir")
        else:
            niveaux = [[maille(V["caisse"], k), maille(V["roue"], k), *([maille(V["roue_ar"], k)] if "roue_ar" in V else [])] for k in range(3)]
            for m in niveaux[0][1:]:
                bas, haut = boite(m)
                c, rayon = (bas + haut) / 2, (haut[1] - bas[1]) / 2
                if np.abs(c[:2]).max() > 0.02 or abs(haut[0] - bas[0] - 2 * rayon) > 0.03:
                    raise SystemExit(f"{nom} : roue décentrée ({c.round(3)}) ou axe qui n'est pas z")
            e, voie = V.get("essieux") or [V["empattement"] / 2, -V["empattement"] / 2], deux(V["voie"])
        neuves, debut = {}, V.get("peinture", "peinture_auto")
        for k in range(3):
            m, *roues = niveaux[min(k, len(niveaux) - 1)]
            for p in m["primitives"]:
                i = p["material"]
                if debut and g["materials"][i]["name"].startswith(debut):
                    if i not in neuves:
                        neuves[i] = len(g["materials"])
                        g["materials"].append(copy.deepcopy(g["materials"][i]))
                        g["materials"][-1]["name"] = f"peinture_auto_{nom}"
                        g["materials"][-1].setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [*V["teintes"][0], 1]
                    p["material"] = neuves[i]
            u = dict(essieu=[round(x, 4) for x in e], voie=[round(x, 4) for x in voie], rayon=round(float(V.get("rayon") or rayon), 4), braquage=V.get("braquage", 25), taille=V["gabarit"], assis=V.get("siege", [0, 0, 0]), conducteur=V.get("conducteur"), teintes=V.get("teintes", []) if neuves else [])
            noeuds.append(dict(name=f"{nom}_caisse_lod{k}", mesh=len(mailles), extras=u))
            mailles.append(m | dict(name=f"{nom}_caisse_lod{k}"))
            for x, r in zip(("roue", "roue_ar"), roues):
                noeuds.append(dict(name=f"{nom}_{x}_lod{k}", mesh=len(mailles)))
                mailles.append(r | dict(name=f"{nom}_{x}_lod{k}"))
    g["meshes"], g["nodes"], g["scenes"], g["scene"] = [copy.deepcopy(m) for m in mailles], noeuds, [dict(nodes=list(range(len(noeuds))))], 0
    for m in g["materials"]:  # au soleil, le reflet diffus éclaircit trop une gomme mate
        if m["name"].startswith("pneu") and "baseColorTexture" not in m["pbrMetallicRoughness"]:
            m["pbrMetallicRoughness"].update(baseColorFactor=[0.014, 0.013, 0.012, 1], roughnessFactor=1)
    menage(g, b, f)


def conducteur(nom, E, f):
    A, M = personnage(nom, E, (512, 256, 256))
    if "habits" in E:
        habille(nom, A, M, E["habits"], TMP)
    L = fbx(E["pose"])
    S = next(o for o in L if o.type == "ARMATURE")
    bpy.context.scene.frame_set(1)
    copie_pose(S, A, 1.0)
    me = bpy.data.meshes.new_from_object(M.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o = bpy.data.objects.new(nom, me)
    bpy.context.collection.objects.link(o)
    me.transform(M.matrix_world)
    bassin = A.matrix_world @ A.pose.bones["Bip01 Pelvis"].matrix.translation
    # Personnage tourné de -y vers +x, assis à gauche ; buste un peu couché pour tenir sous le toit.
    me.transform(Matrix.Translation((-0.10, 0.37, 0.50)) @ Matrix.Rotation(math.radians(-10), 4, "Y") @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(0.97, 4) @ Matrix.Translation(-bassin))
    ote([*L, A, M])
    B = bmesh.new()  # jambes sous le plancher : hors de vue
    B.from_mesh(me)
    bmesh.ops.delete(B, geom=[f for f in B.faces if max(v.co.z for v in f.verts) < 0.34], context="FACES")
    B.to_mesh(me)
    B.free()
    d = o.modifiers.new("d", "DECIMATE")
    d.ratio = 0.4
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear()
    o.data = me
    exporte([o], f, False)


def joint(fichiers, sortie, trajets_):
    """Met plusieurs GLB bout à bout dans un seul fichier ; images, textures et matières pareilles n'y sont qu'une fois."""
    G = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[], accessors=[], bufferViews=[], skins=[], animations=[], buffers=[dict(byteLength=0)])
    B, ext, vus = bytearray(), set(), {}

    def range_(k, L, cle):
        """Ajoute à G ce qui n'y est pas déjà ; rend la nouvelle place de chacun."""
        R = []
        for x in L:
            c = (k, cle(x))
            if c not in vus:
                vus[c] = len(G[k])
                G[k].append(x)
            R.append(vus[c])
        return R

    pareil = lambda x: json.dumps(x, sort_keys=True)
    for f in fichiers:
        g, b = lit(f)
        d = {k: len(G[k]) for k in G if isinstance(G[k], list)}
        while len(B) % 4:
            B.append(0)
        o = len(B)
        ext |= set(g.get("extensionsUsed", []))

        def textures(x):
            if isinstance(x, dict):
                for c, v in x.items():
                    if c.endswith("Texture") and isinstance(v, dict):
                        v["index"] = T[v["index"]]
                    textures(v)
        for v in g["bufferViews"]:
            v["byteOffset"], v["buffer"] = v.get("byteOffset", 0) + o, 0
        for a in g["accessors"]:
            a["bufferView"] += d["bufferViews"]
        contenu = lambda i: b[g["bufferViews"][i["bufferView"]]["byteOffset"] - o:][:g["bufferViews"][i["bufferView"]]["byteLength"]]
        C = [contenu(i) for i in g.get("images", [])]
        for i in g.get("images", []):
            i["bufferView"] += d["bufferViews"]
        I, S = range_("images", g.get("images", []), lambda i, C=iter(C): next(C)), range_("samplers", g.get("samplers", []), pareil)
        for t in g.get("textures", []):
            t["source"] = I[t["source"]]
            if "sampler" in t:
                t["sampler"] = S[t["sampler"]]
        T = range_("textures", g.get("textures", []), pareil)
        for m in g["materials"]:
            textures(m)
        K = range_("materials", g["materials"], pareil)
        for m in g["meshes"]:
            for p in m["primitives"]:
                p["material"] = K[p["material"]]
                p["indices"] += d["accessors"]
                p["attributes"] = {k: v + d["accessors"] for k, v in p["attributes"].items()}
        for n in g["nodes"]:
            for k, l in (("mesh", "meshes"), ("skin", "skins")):
                if k in n:
                    n[k] += d[l]
            if "children" in n:
                n["children"] = [c + d["nodes"] for c in n["children"]]
        for s in g.get("skins", []):
            s["joints"] = [j + d["nodes"] for j in s["joints"]]
            s["inverseBindMatrices"] += d["accessors"]
            if "skeleton" in s:
                s["skeleton"] += d["nodes"]
        for a in g.get("animations", []):
            for s in a["samplers"]:
                s["input"] += d["accessors"]
                s["output"] += d["accessors"]
            for c in a["channels"]:
                c["target"]["node"] += d["nodes"]
        G["scenes"][0]["nodes"] += [n + d["nodes"] for n in g["scenes"][g.get("scene", 0)]["nodes"]]
        for k in ("nodes", "meshes", "accessors", "bufferViews", "skins", "animations"):
            G[k] += g.get(k, [])
        B += b
    G["scenes"][0]["nodes"].append(len(G["nodes"]))
    G["nodes"].append(dict(name="trajets", extras=trajets_))
    if ext:
        G["extensionsUsed"] = sorted(ext)
    ecrit(sortie, {k: v for k, v in G.items() if v != []}, bytes(B))


def tout(E):
    """Ce que lit la page : trajets, voitures à tirer au sort, passants."""
    return trajets.extras() | dict(
        flotte=[dict(nom=n, rail=V.get("trajet", "voiture"), vmax=V["vitesse"], poids=V.get("poids", 1)) for n, V in E["vehicules"].items()], pause=E["pause"], depart=E["depart"],
        monde=[dict(nom=n, allure=P["allure"], suite=P["trajets"], fait=P["fait"]) for n, P in E["passants"].items()])


def main():
    global ENTREE
    a = argparse.ArgumentParser()
    a.add_argument("--entree", type=Path, default=ROOT / "build" / "rue")
    a.add_argument("--trajets", action="store_true", help="refait seulement les trajets d'un vie.glb déjà construit")
    o = a.parse_args()
    ENTREE = trajets.ENTREE = o.entree.resolve()
    E, sortie = json.loads(MOBILES.read_text())[trajets.epoque()], ENTREE / "vie" / "vie.glb"
    if o.trajets:
        g, b = lit(sortie)
        next(n for n in g["nodes"] if n.get("name") == "trajets")["extras"] = tout(E)
        return ecrit(sortie, g, b)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False

    def neuf():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    F, S = [], {}
    for nom, V in E["vehicules"].items():
        S.setdefault(ROOT / V["source"] if "source" in V else ENTREE / "vehicules.glb", {})[nom] = V
    for i, (source, L) in enumerate(S.items()):
        F.append(TMP / f"vehicules_{i}.glb")
        vehicules(source, L, F[-1])
    for nom in sorted({V["conducteur"] for V in E["vehicules"].values() if V.get("conducteur")}):
        neuf()
        F.append(TMP / f"{nom}.glb")
        conducteur(nom, E["conducteurs"][nom], F[-1])
    for nom, P in E["passants"].items():
        neuf()
        A, M = personnage(nom, P)
        if "habits" in P:
            habille(nom, A, M, P["habits"], TMP)
        A["foulee"], A["duree"], k, bassin = marche(A, M, P["marche"])
        attente(A, M, P["attente"], k, bassin)
        F.append(TMP / f"{nom}.glb")
        exporte([A, M, allege(M, LOIN)], F[-1], True)
    joint(F, sortie, tout(E))
    g, _ = lit(sortie)
    print(f"{sortie} : {sortie.stat().st_size / 1e6:.1f} Mo,", {m["name"]: sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in g["meshes"]})


if __name__ == "__main__":
    main()
