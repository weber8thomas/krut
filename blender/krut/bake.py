"""Éclairage précalculé dans Cycles : lightmap des grandes surfaces, lumière par sommet des détails.

Trois passes, combinées ensuite dans le site :
  ciel   : lumière directe du ciel et ses rebonds
  rebond : lumière du soleil après au moins un rebond
  soleil : soleil direct, pour les petits appareils
"""
from __future__ import annotations

import numpy as np

from .render import linear, reset


def unwrap(P, size, padding=2):
    """UV de lightmap (N,3,2) dans une page carrée de `size` texels. Renvoie (uv, texels par mètre)."""
    import xatlas

    v = np.round(P.reshape(-1, 3), 3).astype("f4")
    u, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3).astype("u4")
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2
    tpm = np.sqrt(size * size * 0.62 / area)
    ch, pk = xatlas.ChartOptions(), xatlas.PackOptions()
    ch.max_iterations, ch.normal_deviation_weight, ch.max_cost = 1, 6.0, 1.0
    pk.padding, pk.resolution, pk.bilinear, pk.create_image = padding, size, True, False
    for _ in range(12):
        at = xatlas.Atlas()
        at.add_mesh(u, f)
        pk.texels_per_unit = float(tpm)
        at.generate(ch, pk)
        if at.atlas_count == 1 and max(at.width, at.height) <= size:
            break
        tpm *= 0.93
    vm, fi, uv = at[0]
    uv = uv * np.array([at.width, at.height]) / size  # xatlas normalise par la page réelle
    out = np.full((len(f), 3, 2), 0.0)
    ok = np.arange(len(fi))
    out[ok] = uv[fi]
    return out, float(tpm)


def corner_atlas(n):
    """Trois texels par triangle, un près de chaque coin ; deux triangles par case de 3 x 3.

    Renvoie (côté de l'image, uv (n,3,2), texels (n,3,2) en ligne, colonne)."""
    k = np.arange(n) // 2
    cols = int(np.ceil(np.sqrt((n + 1) // 2)))
    size = cols * 3
    o = np.stack([k % cols, k // cols], 1) * 3.0
    a = np.array([[0, 0], [3, 0], [0, 3.0]])
    ta = np.array([[0, 0], [1, 0], [0, 1]])
    odd = (np.arange(n) % 2)[:, None, None]
    uv = np.where(odd, 3 - a, a) + o[:, None]
    tx = np.where(odd, 2 - ta, ta) + o[:, None].astype(int)
    return size, uv / size, tx[..., ::-1]


def _object(name, P, N, tint, mats):
    import bpy

    n = P.shape[0] * 3
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", P.reshape(-1).astype("f4"))
    me.loops.add(n)
    me.loops.foreach_set("vertex_index", np.arange(n, dtype="i4"))
    me.polygons.add(n // 3)
    me.polygons.foreach_set("loop_start", np.arange(0, n, 3, dtype="i4"))
    names = sorted(set(mats))
    me.polygons.foreach_set("material_index", np.searchsorted(names, mats).astype("i4"))
    for m in names:
        me.materials.append(_material(m))
    t = np.repeat(np.c_[linear(tint), np.ones(len(tint))], 3, 0)
    me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", t.astype("f4").ravel())
    me.update()
    if N is not None:
        me.normals_split_custom_set(N.reshape(-1, 3).astype("f4"))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def _material(name):
    """Matière simplifiée pour la lumière : diffuse ; feuillage translucide, verre sombre."""
    import bpy

    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "tint"
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(a.outputs["Color"], d.inputs["Color"])
    if name == "feuillage":  # cartes de feuilles : couverture partielle sans lire l'atlas
        mix, tr = nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeBsdfTransparent")
        mix.inputs[0].default_value = 0.45
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(d.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs[0])
    else:
        nt.links.new(d.outputs[0], out.inputs[0])
    return mat


def _bake(obj, image, samples, what, margin=6):
    import bpy

    sc = bpy.context.scene
    sc.cycles.samples = samples
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for m in obj.data.materials:
        n = m.node_tree.nodes.get("cible") or m.node_tree.nodes.new("ShaderNodeTexImage")
        n.name, n.image = "cible", image
        m.node_tree.nodes.active = n
    # Les réglages de la scène sont ignorés hors interface : tout passe en arguments.
    bpy.ops.object.bake(type="DIFFUSE", pass_filter=what, use_clear=True, margin=margin, target="IMAGE_TEXTURES")
    w, h = image.size
    px = np.empty(w * h * 4, "f4")
    image.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[..., :3]  # ligne 0 en bas


def _oidn():
    """Open Image Denoise, livré avec bpy, appelé par ctypes."""
    import ctypes as C
    from pathlib import Path

    import bpy

    lib = C.CDLL(str(Path(bpy.__file__).parent / "lib" / "libOpenImageDenoise.so.2"))
    for n, res in (("oidnNewDevice", C.c_void_p), ("oidnNewFilter", C.c_void_p), ("oidnGetDeviceError", C.c_int)):
        getattr(lib, n).restype = res
    return lib


def denoise(img):
    """Débruite une lightmap linéaire (H,W,3). Médian léger si la bibliothèque manque."""
    import ctypes as C

    import cv2

    a = np.ascontiguousarray(img, "f4")
    try:
        lib = _oidn()
    except OSError:
        return cv2.medianBlur(a, 3)
    vp, sz = C.c_void_p, C.c_size_t
    dev = vp(lib.oidnNewDevice(C.c_int(1)))
    lib.oidnCommitDevice(dev)
    h, w = a.shape[:2]
    for kind in (b"RTLightmap", b"RT"):
        out = np.zeros_like(a)
        f = vp(lib.oidnNewFilter(dev, C.c_char_p(kind)))
        for key, buf in ((b"color", a), (b"output", out)):
            lib.oidnSetSharedFilterImage(f, C.c_char_p(key), buf.ctypes.data_as(vp), C.c_int(3), sz(w), sz(h), sz(0), sz(0), sz(0))
        lib.oidnSetFilterBool.argtypes = [vp, C.c_char_p, C.c_bool]
        if kind == b"RT":
            lib.oidnSetFilterBool(f, b"hdr", True)
        lib.oidnCommitFilter(f)
        lib.oidnExecuteFilter(f)
        msg = C.c_char_p()
        err = lib.oidnGetDeviceError(dev, C.byref(msg))
        lib.oidnReleaseFilter(f)
        if not err and out.any():
            lib.oidnReleaseDevice(dev)
            return out
        print("débruitage", kind.decode(), ":", (msg.value or b"").decode())
    lib.oidnReleaseDevice(dev)
    return cv2.medianBlur(a, 3)


def bake(arr, context=None, size=2048, samples=48, sun=dict(az=215.0, el=42.0, strength=3.2, angle=0.6, color=(1.0, 0.93, 0.83)),
         sky=dict(color=(0.62, 0.73, 0.94), strength=1.0), with_sun=True):
    """arr : Mesh.arrays() de l'îlot ; context : tableaux des voisins, qui masquent et réfléchissent.

    Renvoie dict(uv (N,3,2) ou 0 pour les détails, lm {passe: image (H,W,3)}, vx {passe: (N,3,3)}, tpm)."""
    import bpy

    sc = reset()
    sc.render.engine, sc.cycles.device = "CYCLES", "CPU"
    sc.cycles.use_denoising, sc.cycles.max_bounces, sc.cycles.diffuse_bounces = False, 4, 3
    big = arr["LM"]
    uv = np.zeros((len(big), 3, 2))
    A, tpm = None, 0.0
    if big.any():
        uv[big], tpm = unwrap(arr["P"][big], size)
        A = _object("grand", arr["P"][big], None, arr["T"][big], arr["M"][big])
        lay = A.data.uv_layers.new(name="LM")
        lay.data.foreach_set("uv", uv[big].reshape(-1).astype("f4"))
        A.data.uv_layers.active = lay
    small = ~big
    D = _object("detail", arr["P"][small], arr["N"][small], arr["T"][small], arr["M"][small]) if small.any() else None
    if D:
        # La cuisson vers les sommets est sans effet hors interface (Blender 5.2) : on passe par une image.
        dsize, duv, dtx = corner_atlas(int(small.sum()))
        dl = D.data.uv_layers.new(name="LM")
        dl.data.foreach_set("uv", duv.reshape(-1).astype("f4"))
    if context is not None:
        _object("voisins", context["P"], None, context["T"], np.full(len(context["P"]), "voisin"))
    w = bpy.data.worlds.new("ciel")
    if not w.node_tree:
        w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    sc.world = w
    L = bpy.data.lights.new("soleil", "SUN")
    L.angle, L.color = np.radians(sun["angle"]), sun["color"]
    lo = bpy.data.objects.new("soleil", L)
    lo.rotation_euler = (np.radians(90 - sun["el"]), 0, np.radians(180 - sun["az"]))
    sc.collection.objects.link(lo)
    lm, vx = {}, {}
    todo = [("ciel", {"DIRECT", "INDIRECT"}, 1, 0), ("rebond", {"INDIRECT"}, 0, 1)] + ([("soleil", {"DIRECT"}, 0, 1)] if with_sun else [])
    for name, what, s_sky, s_sun in todo:
        bg.inputs[0].default_value = (*sky["color"], 1)
        bg.inputs[1].default_value = sky["strength"] * s_sky
        L.energy = sun["strength"] * s_sun
        spp = samples if name != "soleil" else max(8, samples // 4)
        def target(n):
            im = bpy.data.images.new(name, n, n, float_buffer=True, alpha=False)
            im.colorspace_settings.name = "Non-Color"
            return im
        if A:
            lm[name] = denoise(np.flipud(_bake(A, target(size), spp, what)))
        if D:
            px = _bake(D, target(dsize), spp * 2, what, margin=0)
            full = np.zeros((len(big), 3, 3), "f4")
            full[small] = smooth(arr["P"][small], arr["N"][small], px[dtx[..., 0], dtx[..., 1]])
            vx[name] = full
    return dict(uv=uv, lm=lm, vx=vx, tpm=tpm)


def smooth(P, N, v):
    """Moyenne des coins qui partagent position et normale : retire le bruit sans adoucir les arêtes."""
    k = np.c_[np.round(P.reshape(-1, 3) * 200), np.round(N.reshape(-1, 3) * 8)].astype("i4")
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    c = np.bincount(inv)
    x = v.reshape(-1, 3)
    m = np.stack([np.bincount(inv, x[:, i]) / c for i in range(3)], 1)
    return m[inv].reshape(v.shape).astype("f4")
