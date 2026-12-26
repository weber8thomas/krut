"""Ce qui bouge dans la rue de 2026 : une voiture et son conducteur, des passants -> build/rue/vie/vie.glb

    PYTHONPATH=pipeline python pipeline/rue/vie.py

Voiture : reprise de build/rue/vehicules.glb (caisse et roues séparées). Personnages et marches : Microsoft Rocketbox (MIT), fichiers FBX et TGA
dans data/work/tiers/rocketbox/, seulement lus : aucun script de ce dépôt n'est lancé.
Dans le GLB : la voiture regarde +x, un passant +z. extras : `essieu`, `voie`, `rayon` ; `foulee` (mètres avancés par cycle), `duree`.
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajets import extras  # noqa: E402
from vehicules import ecrit, lit, menage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "work" / "tiers" / "rocketbox"
SORTIE = ROOT / "build" / "rue" / "vie" / "vie.glb"
TMP = Path(tempfile.mkdtemp(prefix="vie_"))
# personnage : (FBX, préfixe des textures, marche, clarté de la couleur)
PASSANTS = {
    "homme": ("Male_Adult_07", "m013", "m_walk_neutral_01.max", 1.0),
    "femme": ("Female_Adult_14", "f017", "f_walk_neutral_02.max", 1.0),
}
CONDUCTEUR = ("Male_Adult_13", "m010", "m_sit_table_breathe_01.max")
VOITURE = dict(caisse="octavia", teinte="argent", roue="roue_octavia", essieu=(1.342, -1.342), voie=0.76, rayon=0.301, bleu=(0.09, 0.13, 0.22))  # `bleu` : la même voiture, argent, est garée juste à côté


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


def matiere(nom, prefixe, partie, taille, clair):
    """Couleur, normale et rugosité (tirée de la carte de brillance) réduites. `opacity` : cheveux et cils, à découpe."""
    def lis(x):  # OpenCV ne lit pas le TGA ; canaux remis dans son ordre
        a = np.asarray(Image.open(SRC / f"{prefixe}_{partie}_{x}.tga"))
        return a[..., [2, 1, 0, 3][: a.shape[-1]]]

    red = lambda a: cv2.resize(a, (taille, taille), interpolation=cv2.INTER_AREA)
    c = lis("color")
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    n, li = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    t = n.new("ShaderNodeTexImage")
    k = red(c)
    k[..., :3] = np.clip(k[..., :3].astype("f4") * clair, 0, 255).astype("u1")
    t.image = image(f"{nom}_c", k)
    li.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0
    b.inputs["Roughness"].default_value = 0.8
    if partie == "opacity":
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
    t.image = image(f"{nom}_n", red(lis("normal"))[..., :3])
    t.image.colorspace_settings.name = "Non-Color"
    q = n.new("ShaderNodeNormalMap")
    li.new(t.outputs[0], q.inputs["Color"])
    li.new(q.outputs[0], b.inputs["Normal"])
    s = red(lis("specular"))[..., :3].astype("f4").mean(-1) / 255
    r = np.clip((0.92 if partie == "body" else 0.68) - 0.55 * s, 0.35, 1)
    orm = np.stack([np.zeros_like(r), r, np.ones_like(r)], -1)
    t = n.new("ShaderNodeTexImage")
    t.image = image(f"{nom}_orm", (orm * 255).astype("u1"))
    t.image.colorspace_settings.name = "Non-Color"
    e = n.new("ShaderNodeSeparateColor")
    li.new(t.outputs[0], e.inputs[0])
    li.new(e.outputs["Green"], b.inputs["Roughness"])
    return m


def personnage(nom, modele, prefixe, clair=1.0, tailles=(1024, 512, 512)):
    """Importe un personnage : squelette réduit au corps et aux mains, matières refaites."""
    L = fbx(modele)
    A = next(o for o in L if o.type == "ARMATURE")
    M = next(o for o in L if o.type == "MESH")
    ote([o for o in L if o not in (A, M)])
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
        M.data.materials[i] = matiere(f"passant_{nom}_{p}", prefixe, p, tailles[("body", "head", "opacity").index(p)], clair)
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


def marche(A, M, clip):
    """Cycle de marche sur place, avance moyenne retirée. Renvoie la foulée, la durée et le glissement du pied posé."""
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
    av = A.matrix_world.to_3x3().inverted() @ av
    A.rotation_mode = "QUATERNION"
    A.animation_data_create()
    A.animation_data.action = bpy.data.actions.new(f"marche_{M.name[8:]}")
    haut, pieds = Vector((0, 0, 1)), {}
    for f in range(a, b + 1):
        sc.frame_set(f if f < b else a)
        copie_pose(S, A, k)
        t = (f - a) / (b - a)
        r = next(p for p in A.pose.bones if p.parent is None)
        m = r.matrix.copy()
        m.translation -= av * (t if f < b else 0)
        r.matrix = m
        bpy.context.view_layer.update()
        for p in A.pose.bones:
            p.rotation_mode = "QUATERNION"
            p.keyframe_insert("rotation_quaternion", frame=f - a)
            if p.parent is None:
                p.keyframe_insert("location", frame=f - a)
        for c in ("L", "R"):
            for os_ in ("Toe0", "Foot"):
                q = A.pose.bones.get(f"Bip01 {c} {os_}")
                if q:
                    pieds.setdefault((c, os_), []).append(np.array(A.matrix_world @ (q.matrix.translation + av * t)))
    ote(L)
    glisse = 0
    for v in pieds.values():
        v = np.array(v)
        bas = v[:, 2] < v[:, 2].min() + 0.008
        d = np.linalg.norm(np.diff(v[:, :2], axis=0), axis=1)[bas[1:] & bas[:-1]]
        glisse = max(glisse, float(d.max()) if len(d) else 0)
    # Une clé manquante près d'un demi-tour ferait tourner l'os à l'envers.
    act = A.animation_data.action
    print(f"{M.name} : échelle {k:.3f}, foulée {foulee:.3f} m en {(b - a) / 30:.2f} s, pied posé : {glisse * 1000:.0f} mm par image au plus")
    return foulee, (b - a) / 30


def exporte(objets, f, anime):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objets:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(f), use_selection=True, export_yup=True, export_image_format="AUTO", export_animations=anime, export_extras=True,
                              export_animation_mode="ACTIVE_ACTIONS", export_force_sampling=True, export_optimize_animation_size=False, export_def_bones=False, export_skins=anime)


def voiture(f):
    g, b = lit(ROOT / "build" / "rue" / "vehicules.glb")
    N, V = {m["name"]: i for i, m in enumerate(g["meshes"])}, VOITURE
    noeuds = []
    for k in range(3):
        s = f"_lod{k}" if k else ""
        noeuds.append(dict(name=f"voiture_caisse_lod{k}", mesh=N[f"{V['caisse']}{s}_{V['teinte']}"], extras=dict(essieu=V["essieu"], voie=V["voie"], rayon=V["rayon"])))
        noeuds.append(dict(name=f"voiture_roue_lod{k}", mesh=N[V["roue"] + s]))
    use = sorted({n["mesh"] for n in noeuds})
    g["meshes"] = [g["meshes"][i] for i in use]
    for n in noeuds:
        n["mesh"] = use.index(n["mesh"])
    g["nodes"], g["scenes"], g["scene"] = noeuds, [dict(nodes=list(range(len(noeuds))))], 0
    for m in g["materials"]:
        if m["name"].startswith("peinture_auto"):
            m.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [*V["bleu"], 1]
    menage(g, b, f)


def conducteur(f):
    modele, prefixe, pose = CONDUCTEUR
    A, M = personnage("conducteur", modele, prefixe, 1.0, (512, 256, 256))
    L = fbx(pose)
    S = next(o for o in L if o.type == "ARMATURE")
    bpy.context.scene.frame_set(1)
    copie_pose(S, A, 1.0)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(M.evaluated_get(dg))
    o = bpy.data.objects.new("voiture_conducteur", me)
    bpy.context.collection.objects.link(o)
    me.transform(M.matrix_world)
    bassin = A.matrix_world @ A.pose.bones["Bip01 Pelvis"].matrix.translation
    # Personnage tourné de -y vers +x, assis à gauche ; buste un peu couché pour tenir sous le toit.
    me.transform(Matrix.Translation((-0.10, 0.37, 0.50)) @ Matrix.Rotation(math.radians(-10), 4, "Y") @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(0.97, 4) @ Matrix.Translation(-bassin))
    ote([*L, A, M])
    bpy.context.view_layer.objects.active = o
    B = bmesh.new()  # jambes sous le plancher : hors de vue
    B.from_mesh(me)
    bmesh.ops.delete(B, geom=[f for f in B.faces if max(v.co.z for v in f.verts) < 0.34], context="FACES")
    B.to_mesh(me)
    B.free()
    d = o.modifiers.new("d", "DECIMATE")
    d.ratio = 0.45
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.clear()
    o.data = me
    co = np.array([v.co for v in me.vertices])
    print("conducteur : boîte", co.min(0).round(2), co.max(0).round(2))
    exporte([o], f, False)
    return o


def joint(fichiers, sortie):
    """Met plusieurs GLB bout à bout dans un seul fichier."""
    G = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[], accessors=[], bufferViews=[], skins=[], animations=[], buffers=[dict(byteLength=0)])
    B, ext = bytearray(), set()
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
                        v["index"] += d["textures"]
                    textures(v)
        for v in g["bufferViews"]:
            v["byteOffset"], v["buffer"] = v.get("byteOffset", 0) + o, 0
        for a in g["accessors"]:
            a["bufferView"] += d["bufferViews"]
        for i in g.get("images", []):
            i["bufferView"] += d["bufferViews"]
        for t in g.get("textures", []):
            t["source"] += d["images"]
            if "sampler" in t:
                t["sampler"] += d["samplers"]
        for m in g["materials"]:
            textures(m)
        for m in g["meshes"]:
            for p in m["primitives"]:
                p["material"] += d["materials"]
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
            a["name"] = f"marche_{Path(f).stem}"
            for s in a["samplers"]:
                s["input"] += d["accessors"]
                s["output"] += d["accessors"]
            for c in a["channels"]:
                c["target"]["node"] += d["nodes"]
        G["scenes"][0]["nodes"] += [n + d["nodes"] for n in g["scenes"][g.get("scene", 0)]["nodes"]]
        for k in ("nodes", "meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews", "skins", "animations"):
            G[k] += g.get(k, [])
        B += b
    G["scenes"][0]["nodes"].append(len(G["nodes"]))
    G["nodes"].append(dict(name="trajets", extras=extras()))
    if ext:
        G["extensionsUsed"] = sorted(ext)
    ecrit(sortie, {k: v for k, v in G.items() if v != []}, bytes(B))


def main():
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    F = [TMP / "voiture.glb", TMP / "conducteur.glb"]
    voiture(F[0])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    conducteur(F[1])
    for nom, (modele, prefixe, clip, clair) in PASSANTS.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30
        A, M = personnage(nom, modele, prefixe, clair)
        fo, du = marche(A, M, clip)
        A["foulee"], A["duree"] = fo, du
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end = 0, round(du * 30)
        f = TMP / f"{nom}.glb"
        exporte([A, M], f, True)
        F.append(f)
    joint(F, SORTIE)
    g, _ = lit(SORTIE)
    print(f"{SORTIE} : {SORTIE.stat().st_size / 1e6:.1f} Mo,", {m["name"]: sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in g["meshes"]})


if __name__ == "__main__":
    main()
