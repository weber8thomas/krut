"""Rendus Cycles d'un Mesh : aperçus de travail et images finales.

    from krut.render import preview
    preview(mesh, "sortie.png", eye=(x, y, z), target=(x, y, z))
"""
from __future__ import annotations

import math

import numpy as np


def linear(c):
    c = np.asarray(c, "f8")
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def reset():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def simple_material(name):
    """Matière de repli : teinte par sommet, quelques réglages selon le nom."""
    import bpy

    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    n = mat.node_tree.nodes
    b = n.get("Principled BSDF") or next(x for x in n if x.type == "BSDF_PRINCIPLED")
    a = n.new("ShaderNodeAttribute")
    a.attribute_name = "tint"
    mat.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.08 if "verre" in name or "eau" in name else 0.45 if "metal" in name or "zinc" in name else 0.9
    if "metal" in name or "zinc" in name or name == "fer_forge":
        b.inputs["Metallic"].default_value = 0.6
    return mat


def material(name):
    """Matière complète si la bibliothèque existe, sinon matière simple."""
    try:
        from .materials import blender_material
        return blender_material(name) or simple_material(name)
    except ImportError:
        return simple_material(name)


def to_bpy(mesh, name="ilot"):
    """Mesh -> objet Blender : UV0 en mètres, attribut de face-coin « tint » (linéaire), normales."""
    import bpy

    a = mesh.arrays()
    P = a["P"].reshape(-1, 3)
    n = len(P)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", P.astype("f4").ravel())
    me.loops.add(n)
    me.loops.foreach_set("vertex_index", np.arange(n, dtype="i4"))
    me.polygons.add(n // 3)
    me.polygons.foreach_set("loop_start", np.arange(0, n, 3, dtype="i4"))
    names = sorted(set(a["M"]))
    me.polygons.foreach_set("material_index", np.searchsorted(names, a["M"]).astype("i4"))
    for m in names:
        me.materials.append(material(m))
    me.uv_layers.new(name="UV0").data.foreach_set("uv", a["UV"].reshape(-1, 2).astype("f4").ravel())
    t = np.c_[linear(a["C"].reshape(-1, 3) if "C" in a else np.repeat(a["T"], 3, 0)), np.ones(n)]
    me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", t.astype("f4").ravel())
    me.update()
    me.normals_split_custom_set(a["N"].reshape(-1, 3).astype("f4"))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def sky(sun_az=215.0, sun_el=42.0, strength=1.0, sun=3.2, angle=0.6, color=(0.70, 0.72, 0.77)):
    """Ciel uni plus soleil. sun_az : azimut du soleil, degrés depuis le nord.

    color : ciel de la cuisson ramené à 24 % de sa teinte, comme le fait le site (surface.ts) ; sinon l'ombre bleuit et les crèmes virent au blanc."""
    import bpy

    sc = bpy.context.scene
    w = bpy.data.worlds.new("ciel")
    if not w.node_tree:
        w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*color, 1)
    bg.inputs[1].default_value = strength
    sc.world = w
    L = bpy.data.lights.new("soleil", "SUN")
    L.energy, L.angle, L.color = sun, math.radians(angle), (1.0, 0.93, 0.83)
    o = bpy.data.objects.new("soleil", L)
    o.rotation_euler = (math.radians(90 - sun_el), 0, math.radians(180 - sun_az))
    sc.collection.objects.link(o)
    return o


def camera(eye, target, fov=60.0, axes=None, shift=(0.0, 0.0)):
    """axes : (droite, haut, avant) exacts, pour une photo calée. shift : décentrement, en part du grand côté."""
    import bpy
    from mathutils import Vector

    c = bpy.data.cameras.new("cam")
    c.angle, c.clip_end = math.radians(fov), 3000
    o = bpy.data.objects.new("cam", c)
    o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    if axes is not None:
        from mathutils import Matrix
        o.matrix_world = Matrix([[*(axes[k][i] * (-1 if k == 2 else 1) for k in range(3)), eye[i]] for i in range(3)] + [[0, 0, 0, 1]])
    c.shift_x, c.shift_y = shift
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o
    return o


def shoot(out, res=(1200, 800), samples=32, exposure=0.0, look="AgX - Medium High Contrast"):
    import bpy

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples, sc.cycles.use_denoising = samples, True
    sc.cycles.max_bounces = 6
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = look
    except TypeError:
        pass
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = "PNG" if str(out).endswith("png") else "JPEG"
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)


def preview(mesh, out, eye, target, fov=60.0, res=(1200, 800), samples=32, ground_z=None, axes=None, shift=(0.0, 0.0), **sky_kw):
    """Aperçu rapide. ground_z : ajoute un sol neutre à cette altitude."""
    reset()
    if ground_z is not None:
        from .mesh import Mesh
        g = Mesh()
        x, y = target[:2]
        g.poly([(x - 200, y - 200, ground_z), (x + 200, y - 200, ground_z), (x + 200, y + 200, ground_z), (x - 200, y + 200, ground_z)], "sol", "#8f8c86")
        g.extend(mesh)
        mesh = g
    to_bpy(mesh)
    sky(**sky_kw)
    camera(eye, target, fov, axes, shift)
    shoot(out, res, samples)
