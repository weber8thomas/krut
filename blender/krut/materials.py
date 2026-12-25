"""Matières Blender de la bibliothèque data/materials.json.

    from krut.materials import blender_material
    mat = blender_material("tuile_plate")      # None si la clé est inconnue

Lit l'attribut de couleur « tint » (linéaire) et la carte UV « UV0 » (en mètres).
Couleur = albedo * 2 * tint, puis variation à grande échelle selon la position dans le monde.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


@lru_cache(1)
def library():
    p = ROOT / "data" / "materials.json"
    return json.loads(p.read_text()) if p.exists() else {"materials": {}}


class _Nodes:
    """Petit assistant pour écrire un graphe de nœuds."""

    def __init__(self, mat):
        self.t = mat.node_tree
        self.x = 0

    def add(self, kind, **props):
        n = self.t.nodes.new("ShaderNode" + kind)
        n.location = (self.x, 0)
        self.x += 180
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def put(self, sock, v):
        if hasattr(v, "is_output"):
            self.link(v, sock)
        elif v is not None:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.add("Math", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def vec(self, op, a, b=None, scale=None):
        n = self.add("VectorMath", operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs["Scale"], scale)
        return n.outputs[0]

    def image(self, path, uv, data):
        import bpy

        im = bpy.data.images.load(str(path), check_existing=True)
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"
        n = self.add("TexImage", image=im, interpolation="Smart")
        self.link(uv, n.inputs[0])
        return n

    def noise(self, pos, scale, seed):
        """Bruit lent, environ -1..1. scale : taille des taches en mètres."""
        p = self.vec("ADD", self.vec("SCALE", pos, scale=1.0 / scale), (seed * 7.1, seed * 3.7, seed * 5.3))
        n = self.add("TexNoise", noise_dimensions="3D")
        self.link(p, n.inputs["Vector"])
        n.inputs["Scale"].default_value = 1.0
        n.inputs["Detail"].default_value = 3.0
        n.inputs["Roughness"].default_value = 0.55
        fac = n.outputs["Factor"] if "Factor" in n.outputs else n.outputs[0]
        return self.math("MINIMUM", self.math("MAXIMUM", self.math("MULTIPLY", self.math("SUBTRACT", fac, 0.5), 3.4), -1.0), 1.0)


def blender_material(name):
    import bpy

    lib = library()
    e = lib["materials"].get(name)
    if e is None:
        return None
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    folder = ROOT / lib["path"]
    files = {k: folder / f for k, f in e["files"].items()}
    if not all(f.exists() for f in files.values()):
        return None
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    mat.node_tree.nodes.clear()
    g = _Nodes(mat)

    uv = g.vec("SCALE", g.add("UVMap", uv_map="UV0").outputs[0], scale=1.0 / e["size"])
    pos = g.add("NewGeometry").outputs["Position"]
    tint = g.add("Attribute", attribute_name="tint").outputs["Color"]
    alb = g.image(files["albedo"], uv, False)
    orm = g.add("SeparateColor")
    g.link(g.image(files["orm"], uv, True).outputs["Color"], orm.inputs[0])
    occ, rough, metal = orm.outputs[0], orm.outputs[1], orm.outputs[2]

    # Couleur : albedo * 2 * tint, assombrie dans les creux, variée à grande échelle.
    v = e["variation"]
    col = g.vec("SCALE", g.vec("MULTIPLY", alb.outputs["Color"], tint), scale=2.0)
    col = g.vec("SCALE", col, scale=g.math("MULTIPLY_ADD", occ, 0.35, 0.65))
    n1 = g.noise(pos, v["scale"], 1)
    if v["value"]:
        col = g.vec("SCALE", col, scale=g.math("MULTIPLY_ADD", n1, v["value"], 1.0))
    if v["hue"]:
        n2 = g.noise(pos, v["scale"] * 0.4, 2)
        c = g.add("CombineXYZ")
        g.link(g.math("MULTIPLY_ADD", n2, v["hue"], 1.0), c.inputs[0])
        c.inputs[1].default_value = 1.0
        g.link(g.math("MULTIPLY_ADD", n2, -v["hue"], 1.0), c.inputs[2])
        col = g.vec("MULTIPLY", col, c.outputs[0])
    rough = g.math("MULTIPLY_ADD", n1, v["rough"], rough, clamp=True)

    nm = g.add("NormalMap", space="TANGENT", uv_map="UV0")
    g.link(g.image(files["normal"], uv, True).outputs["Color"], nm.inputs["Color"])

    b = g.add("BsdfPrincipled")
    out = g.add("OutputMaterial")
    g.link(col, b.inputs["Base Color"])
    g.link(rough, b.inputs["Roughness"])
    g.link(metal, b.inputs["Metallic"])
    g.link(nm.outputs[0], b.inputs["Normal"])
    shader = b.outputs[0]

    if e["kind"] == "verre":
        # Vitre sans épaisseur : transparente et teintée, reflet selon l'angle.
        b.inputs["Base Color"].default_value = (0, 0, 0, 1)
        g.t.links.remove(b.inputs["Base Color"].links[0])
        g.t.links.remove(b.inputs["Metallic"].links[0])
        b.inputs["IOR"].default_value = 1.5
        tr = g.add("BsdfTransparent")
        g.link(g.vec("MULTIPLY", tint, (0.92, 0.94, 0.93)), tr.inputs[0])
        fr = g.add("Fresnel")
        fr.inputs["IOR"].default_value = 1.5
        g.link(nm.outputs[0], fr.inputs["Normal"])
        gl = g.add("BsdfAnisotropic") if hasattr(bpy.types, "ShaderNodeBsdfAnisotropic") else g.add("BsdfGlossy")
        gl.inputs["Roughness"].default_value = 0.03
        g.link(nm.outputs[0], gl.inputs["Normal"])
        mx = g.add("MixShader")
        g.link(g.math("MINIMUM", g.math("MULTIPLY", fr.outputs[0], 1.9), 1.0), mx.inputs[0])  # deux faces
        g.link(tr.outputs[0], mx.inputs[1])
        g.link(gl.outputs[0], mx.inputs[2])
        shader = mx.outputs[0]
        g.t.nodes.remove(b)
    elif e["kind"] == "eau":
        # Eau trouble et profonde : fond teinté, reflet net.
        b.inputs["IOR"].default_value = 1.333
        nm.inputs["Strength"].default_value = 0.8
    if e["flags"]["alpha"]:
        # Feuilles : lumière traversante, puis découpe.
        tl = g.add("BsdfTranslucent")
        g.link(g.vec("MULTIPLY", col, (1.15, 1.25, 0.55)), tl.inputs[0])
        g.link(nm.outputs[0], tl.inputs["Normal"])
        m1 = g.add("MixShader")
        m1.inputs[0].default_value = 0.38
        g.link(shader, m1.inputs[1])
        g.link(tl.outputs[0], m1.inputs[2])
        cut = g.math("GREATER_THAN", alb.outputs["Alpha"], 0.5)
        m2 = g.add("MixShader")
        g.link(cut, m2.inputs[0])
        g.link(g.add("BsdfTransparent").outputs[0], m2.inputs[1])
        g.link(m1.outputs[0], m2.inputs[2])
        shader = m2.outputs[0]
    g.link(shader, out.inputs[0])
    return mat
