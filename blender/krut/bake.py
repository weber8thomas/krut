"""Éclairage précalculé dans Cycles : lightmap des grandes surfaces, lumière par sommet des détails.

Trois passes, combinées ensuite dans le site :
  ciel   : lumière directe du ciel et ses rebonds
  rebond : lumière du soleil après au moins un rebond
  soleil : soleil direct, pour les petits appareils
"""
from __future__ import annotations

import numpy as np

from .render import linear, reset


def _connected(faces, n):
    """Numéro de composante de chacun des n sommets, d'après les arêtes des triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i, j = np.r_[faces[:, 0], faces[:, 1]], np.r_[faces[:, 1], faces[:, 2]]
    return connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)), directed=False)[1]


def _apart(q, area):
    """Triangles projetés (N,3,2) à garder pour que rien ne se recouvre : de deux triangles superposés, le plus petit sort."""
    from shapely import STRtree, area as surface, buffer, intersection, polygons

    keep = np.ones(len(q), bool)
    f = buffer(polygons(q), -0.002)
    i, j = STRtree(f).query(f, predicate="intersects")
    i, j = i[i < j], j[i < j]
    if len(i):
        hit = surface(intersection(f[i], f[j])) > 1e-4
        i, j = i[hit], j[hit]
        o = np.argsort(-np.maximum(area[i], area[j]), kind="stable")
        for a, b in zip(i[o], j[o]):
            if keep[a] and keep[b]:
                keep[a if area[a] < area[b] else b] = False
    return keep


def _planes(P, B, tol=0.004, cos=0.99995, least=1.0, bow=0.06, turn=0.985, dip=0.6, tile=24.0):
    """Pans plans d'un même bâtiment : (numéro de pan par triangle, ou -1 ; repères (origine, axe u, axe v)).

    Un mur vieilli ou percé est découpé en centaines de triangles qui ne partagent pas leurs arêtes.
    Seule la géométrie dit qu'ils forment un seul mur. Un pan de moins de `least` m² n'est pas retenu.
    Un mur debout peut aussi être bombé : jusqu'à `bow` mètres de son plan moyen, tant que rien ne s'y superpose.
    Un sol ondule davantage : jusqu'à `dip` mètres, vu d'en haut, par carreaux de `tile` mètres. Sans cela chaque triangle de chaussée
    aurait sa propre lumière, et la rue paraîtrait taillée à facettes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from shapely import STRtree, box

    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).astype("f8")
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(2 * area, 1e-12)[:, None]
    lab, frames = np.full(len(P), -1), []
    for b in np.unique(B):
        left = np.flatnonzero(B == b)
        left = left[np.argsort(-area[left])]
        while len(left) and area[left].sum() >= least and area[left[0]] > 0.002:
            s = left[0]
            d = np.abs((P[left] - P[s, 0]) @ n[s]).max(1)
            # un triangle filiforme a une normale imprécise : sa position suffit
            on = (d < tol) & ((n[left] @ n[s] > cos) | ((area[left] < 0.01) & (n[left] @ n[s] > 0.9)))
            on[0] = True
            o, m = P[s, 0].astype("f8"), n[s]
            bent = abs(m[2]) < 0.5 or m[2] > 0.985
            if bent:
                near, far, zone = on, bow, True
                if m[2] > 0.985:
                    cell = np.floor(P[left].mean(1)[:, :2] / tile)
                    far, zone = dip, (cell == cell[0]).all(1)
                for _ in range(3):  # le plan moyen se recale sur les triangles qu'il attrape
                    w = area[left] * near
                    m = (n[left] * w[:, None]).sum(0)
                    m /= np.linalg.norm(m)
                    o = (P[left].mean(1) * w[:, None]).sum(0) / w.sum()
                    near = (np.abs((P[left] - o) @ m).max(1) < far) & (n[left] @ m > turn) & zone
                    near[0] = True
                if area[left[near]].sum() > area[left[on]].sum():
                    on = near
                else:
                    o, m = P[s, 0].astype("f8"), n[s]
            u = np.cross([0, 0, 1.0], m) if abs(m[2]) < 0.5 else P[s, 1] - P[s, 0]
            u = u - (u @ m) * m
            u = u / np.linalg.norm(u)
            v = np.cross(m, u)
            q = np.stack([(P[left] - o) @ u, (P[left] - o) @ v], -1)
            if bent:
                k = np.flatnonzero(on)
                on[k[~_apart(q[k], area[left[k]])]] = False
                on[0] = True
            q, mine, left = q[on], left[on], left[~on]
            if area[mine].sum() < least:
                continue
            lo, hi = q.min(1) - 0.01, q.max(1) + 0.01
            boxes = box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])
            i, j = STRtree(boxes).query(boxes, predicate="intersects")
            _, part = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(len(mine),) * 2), directed=False)
            sums = np.bincount(part, area[mine])
            for k in np.flatnonzero(sums >= least):
                lab[mine[part == k]] = len(frames)
                frames.append((o, u, v))
    return lab, frames


def unwrap(P, size, B=None, padding=2):
    """UV de lightmap dans une page carrée de `size` texels.

    Renvoie (uv (N,3,2), texels par mètre, triangles trop petits pour recevoir un texel)."""
    import xatlas
    from scipy.spatial import ConvexHull

    lab, frames = _planes(P, np.zeros(len(P), int) if B is None else B)
    P = P.astype("f8")
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    # Pièces : les pans plans, puis les surfaces courbes ou menues d'un seul tenant.
    free = np.flatnonzero(lab < 0)
    piece = lab.copy()
    if len(free):
        w, inv = np.unique(np.round(P[free].reshape(-1, 3), 3), axis=0, return_inverse=True)
        g = inv.reshape(-1, 3)
        piece[free] = len(frames) + _connected(g, len(w))[g[:, 0]]
    count = piece.max() + 1
    order = np.argsort(piece, kind="stable")
    cut = np.searchsorted(piece[order], np.arange(count + 1))
    sums = np.bincount(piece, area)
    wide, flat = np.zeros((count, 2)), {}
    for k in range(count):
        t = order[cut[k]:cut[k + 1]]
        if k < len(frames):
            o, u, v = frames[k]
            q = np.stack([(P[t] - o) @ u, (P[t] - o) @ v], -1)
            flat[k] = t, q
            wide[k] = np.ptp(q.reshape(-1, 2), axis=0)
        else:
            long = max(np.ptp(P[t].reshape(-1, 3), axis=0).max(), 1e-6)
            wide[k] = long, sums[k] / long
    # Finesse que la page permet, marges comprises, sans compter les pièces qui y tiendraient sur moins de huit texels.
    # Les deux vont ensemble : plus la page est fine, plus elle garde de pièces. Le besoin croît donc avec la finesse.
    def kept(tpm):
        return (sums * tpm * tpm >= 8) & (sums / np.maximum(wide.max(1), 1e-6) * tpm >= 1.5)

    lo, hi = 0.05, 200.0
    for _ in range(50):
        tpm = np.sqrt(lo * hi)
        full = (np.ceil(wide[kept(tpm)] * tpm) + padding + 2).prod(1).sum() > 0.80 * size * size
        lo, hi = (lo, tpm) if full else (tpm, hi)
    tpm, keep = lo, kept(lo)
    small = ~keep[piece]
    out = np.zeros((len(P), 3, 2))
    if small.all():
        return out, float(tpm), small
    verts, faces, hulls, base = [], [], [], 0
    for k in np.flatnonzero(keep[:len(frames)]):  # chaque pan est représenté par son enveloppe convexe
        t, q = flat[k]
        h = q.reshape(-1, 2)
        h = h[ConvexHull(h).vertices]
        c = len(h)
        verts.append(np.c_[h, np.zeros(c)] + [0, 0, 100.0 * (k + 1)])  # écartées : aucune arête commune
        faces.append(base + np.stack([np.zeros(c - 2, int), np.arange(1, c - 1), np.arange(2, c)], 1))
        hulls.append((t, q, h, base))
        base += c
    free = free[~small[free]]
    if len(free):
        w, inv = np.unique(np.round(P[free].reshape(-1, 3), 3), axis=0, return_inverse=True)
        verts.append(w - [0, 0, 1e4])
        faces.append(base + inv.reshape(-1, 3))
    V, F = np.concatenate(verts).astype("f4"), np.concatenate(faces).astype("u4")
    ch, pk = xatlas.ChartOptions(), xatlas.PackOptions()
    ch.max_iterations, ch.normal_deviation_weight, ch.max_cost = 1, 6.0, 1.0
    pk.padding, pk.resolution, pk.bilinear, pk.create_image = padding, size, True, False
    for _ in range(16):
        at = xatlas.Atlas()
        at.add_mesh(V, F)
        pk.texels_per_unit = float(tpm)
        at.generate(ch, pk)
        if at.atlas_count == 1 and max(at.width, at.height) <= size:
            break
        tpm *= 0.94
    vm, fi, uv = at[0]
    uv = uv * np.array([at.width, at.height]) / size  # xatlas normalise par la page réelle
    f0 = 0
    for t, q, h, b0 in hulls:  # la similitude enveloppe -> page s'applique à tous les triangles du pan
        nf = len(h) - 2
        c = fi[f0:f0 + nf].ravel()
        f0 += nf
        src = np.c_[h[vm[c] - b0], np.ones(len(c))]
        M, *_ = np.linalg.lstsq(src, uv[c], rcond=None)
        if np.abs(src @ M - uv[c]).max() * size > 0.75:  # enveloppe coupée en deux : cas anormal
            small[t] = True
            continue
        out[t] = np.concatenate([q, np.ones((*q.shape[:2], 1))], -1) @ M
    if len(free):
        g = fi[f0:]
        out[free] = uv[g]
        piece[free] = count + _connected(g, len(uv))[g[:, 0]]  # xatlas a pu couper une pièce
    on = np.flatnonzero(~small)
    small[on[_unlit(out[on] * size, piece[on])]] = True
    out[small] = 0
    return out, float(tpm), small


def _unlit(T, chart, reach=1.6):
    """Triangles (texels) dont un point est à plus de `reach` texels du premier texel cuit de leur pièce.

    Cycles ne cuit que les texels dont le centre est couvert : une bande plus fine peut n'en avoir aucun."""
    from scipy.spatial import cKDTree

    lo = np.floor(T.min(1) - 0.5).astype(int)
    n = np.ceil(T.max(1) - 0.5).astype(int) - lo + 1
    cells, found = n.prod(1), []
    for part in np.array_split(np.arange(len(T)), max(1, int(cells.sum() // 4_000_000))):
        k = np.repeat(part, cells[part])
        m = np.arange(len(k)) - np.repeat(np.cumsum(cells[part]) - cells[part], cells[part])
        x, y = lo[k, 0] + m % n[k, 0] + 0.5, lo[k, 1] + m // n[k, 0] + 0.5
        side = np.stack([(T[k, b, 0] - T[k, a, 0]) * (y - T[k, a, 1]) - (T[k, b, 1] - T[k, a, 1]) * (x - T[k, a, 0])
                         for a, b in ((0, 1), (1, 2), (2, 0))])
        hit = (side > 0).all(0) | (side < 0).all(0)
        found.append(np.unique(np.c_[x, y, chart[k] * 1e4][hit], axis=0))
    tree = cKDTree(np.concatenate(found))
    # points de contrôle : tous les deux texels environ le long des côtés
    steps = np.maximum(2, np.ceil(np.linalg.norm(T - np.roll(T, -1, 1), axis=2).max(1) / 2)).astype(int)
    bad = np.zeros(len(T), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        k = np.repeat(np.arange(len(T)), steps)
        f = (np.arange(len(k)) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps, steps)
        q = T[k, a] + (T[k, b] - T[k, a]) * f[:, None]
        d, _ = tree.query(np.c_[q, chart[k] * 1e4], distance_upper_bound=reach)
        bad[k[~np.isfinite(d)]] = True
    return bad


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


THROUGH = 0.35  # part de la lumière qui traverse une feuille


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
        # Les houppiers portent environ deux fois trop de cartes : 0,20 leur rend l'ombre d'un vrai feuillage.
        mix.inputs[0].default_value = 0.20
        leaf, back, warm = nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeBsdfTranslucent"), nt.nodes.new("ShaderNodeVectorMath")
        warm.operation, warm.inputs[1].default_value = "MULTIPLY", (1.15, 1.25, 0.45)  # une feuille traversée est vert-jaune
        nt.links.new(a.outputs["Vector"], warm.inputs[0])
        nt.links.new(warm.outputs[0], back.inputs["Color"])
        leaf.inputs[0].default_value = THROUGH
        nt.links.new(d.outputs[0], leaf.inputs[1])
        nt.links.new(back.outputs[0], leaf.inputs[2])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(leaf.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs[0])
    else:
        nt.links.new(d.outputs[0], out.inputs[0])
    return mat


COVERED, CLOSE = 0.08, 0.9  # un objet plaqué à moins de 8 cm cache le point ; on reprend la lumière à moins de 90 cm


def _data(obj, size, what):
    """Position ou normale de chaque texel couvert : (H,W,3), et masque des texels couverts."""
    import bpy

    im = bpy.data.images.new(what, size, size, float_buffer=True, alpha=True)
    im.colorspace_settings.name = "Non-Color"
    px = _bake(obj, im, 1, None, margin=0, kind=what)
    return px[..., :3], px[..., 3] > 0.5


class Hidden:
    """Points que l'œil ne voit jamais mais dont le noir déborde sur leurs voisins : mur sous un volet plaqué, trottoir qui passe
    sous une maison, pied de mur enterré. Chacun reprend la lumière des points visibles les plus proches, sur une surface de même orientation."""

    def __init__(self, obj, arr, size, sky):
        from mathutils.bvhtree import BVHTree
        from scipy.spatial import cKDTree

        P, on = _data(obj, size, "POSITION")
        N = _data(obj, size, "NORMAL")[0] * 2 - 1
        self.on = on
        solid = ~np.isin(arr["M"], ("feuillage", "verre", "tissu"))
        Q = arr["P"][solid]
        tree = lambda Q: BVHTree.FromPolygons(Q.reshape(-1, 3).tolist(), np.arange(len(Q) * 3).reshape(-1, 3).tolist())  # noqa: E731
        self.tree, self.soil = tree(Q), tree(arr["P"][solid & (arr["B"] == 0)])
        lum = sky.max(-1)
        dim = on & (lum < 0.45 * np.quantile(lum[on], 0.8))  # un point clair n'est jamais caché
        y, x = np.nonzero(dim)
        hid = self.test(P[y, x], N[y, x])
        self.y, self.x = y[hid], x[hid]
        good = on.copy()
        good[self.y, self.x] = False
        self.gy, self.gx = np.nonzero(good)
        self.kd = cKDTree(np.c_[P[good], 0.6 * N[good]]) if good.any() else None
        self.look = self.find(P[self.y, self.x], N[self.y, self.x])

    def test(self, P, N):
        """Vrai si un objet est plaqué devant le point, ou si le point est à l'intérieur d'une maison."""
        cast, out = self.tree.ray_cast, np.zeros(len(P), bool)
        tilt = [np.array(v) / np.linalg.norm(v) for v in ((0, 0, 1), (1, 0, 0.8), (-1, 0, 0.8), (0, 1, 0.8), (0, -1, 0.8))]
        soil = self.buried(P, N)
        for i, (p, n) in enumerate(zip(P.astype("f8"), N.astype("f8"))):
            if soil[i]:
                out[i] = True
            elif cast((p + n * 0.003).tolist(), n.tolist(), COVERED)[0] is not None:
                out[i] = True
            elif n[2] > 0.7:  # sol : du dedans, on voit l'envers des murs et du toit
                back = 0
                for d in tilt:
                    h = cast((p + n * 0.01).tolist(), d.tolist(), 60.0)
                    back += h[0] is not None and h[1].dot(d.tolist()) > 0
                out[i] = back >= 4
        return out

    def buried(self, P, N, deep=3.0):
        """Vrai si le point est sous le sol : à sa verticale, le sol se présente par-dessous."""
        cast, out = self.soil.ray_cast, np.zeros(len(P), bool)
        for i, q in enumerate((P + N * 0.01).tolist()):
            h = cast(q, (0.0, 0.0, 1.0), deep)
            out[i] = h[0] is not None and h[1].z > 0.5
        return out

    def corners(self, P, N, lum):
        """Coins des détails enterrés, et points visibles des grandes surfaces dont ils reprennent la lumière."""
        inner = 0.98 * P + 0.02 * P.mean(1, keepdims=True)
        k = np.flatnonzero(lum.reshape(-1) < 0.1)
        k = k[self.buried(inner.reshape(-1, 3)[k], N.reshape(-1, 3)[k])]
        look = self.find(inner.reshape(-1, 3)[k], N.reshape(-1, 3)[k])
        return k[look[2]], look

    def find(self, P, N):
        if self.kd is None or not len(P):
            return np.zeros((0, 4), int), np.zeros((0, 4)), np.zeros(0, bool)
        d, j = self.kd.query(np.c_[P, 0.6 * N], k=4, distance_upper_bound=CLOSE)
        w = np.where(np.isfinite(d), 1 / (d + 0.02) ** 2, 0.0)
        return np.minimum(j, len(self.gy) - 1), w, w.sum(1) > 0

    def read(self, img, look):
        j, w, ok = look
        v = img[self.gy[j], self.gx[j]]
        return (v * w[..., None]).sum(1)[ok] / w.sum(1)[ok, None], ok

    def fill(self, img, margin=6):
        """Remplace les points cachés de l'image, puis refait la marge autour d'eux."""
        import cv2

        v, ok = self.read(img, self.look)
        out = img.copy()
        out[self.y[ok], self.x[ok]] = v
        touched = np.zeros(self.on.shape, "u1")
        touched[self.y[ok], self.x[ok]] = 1
        ring = cv2.dilate(touched, np.ones((2 * margin + 1,) * 2, "u1")).astype(bool) & ~self.on
        known = self.on.copy()
        for _ in range(margin):
            k = known.astype("f4")
            c = cv2.blur(k, (3, 3), borderType=cv2.BORDER_CONSTANT)
            m = cv2.blur(out * k[..., None], (3, 3), borderType=cv2.BORDER_CONSTANT)
            new = ring & ~known & (c > 1e-3)
            out[new] = m[new] / c[new][:, None]
            known |= new
        return out


def _bake(obj, image, samples, what, margin=6, kind="DIFFUSE"):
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
    more = dict(pass_filter=what) if kind == "DIFFUSE" else dict(normal_space="OBJECT") if kind == "NORMAL" else {}
    bpy.ops.object.bake(type=kind, use_clear=True, margin=margin, target="IMAGE_TEXTURES", **more)
    w, h = image.size
    px = np.empty(w * h * 4, "f4")
    image.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[..., : 3 if kind == "DIFFUSE" else 4]  # ligne 0 en bas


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

    Met à jour arr["LM"] : les triangles trop petits pour la page passent aux détails.
    Renvoie dict(uv (N,3,2) ou 0 pour les détails, lm {passe: image (H,W,3)}, vx {passe: (N,3,3)}, tpm)."""
    import bpy

    sc = reset()
    sc.render.engine, sc.cycles.device = "CYCLES", "CPU"
    sc.cycles.use_denoising, sc.cycles.max_bounces, sc.cycles.diffuse_bounces = False, 4, 3
    big = arr["LM"] = arr["LM"].copy()
    uv = np.zeros((len(big), 3, 2))
    A, tpm = None, 0.0
    if big.any():
        k = np.flatnonzero(big)
        uv[k], tpm, tiny = unwrap(arr["P"][k], size, arr["B"][k])
        uv[k[tiny]] = 0
        big[k[tiny]] = False  # trop petits pour la page : lumière par sommet, comme les détails
        A = _object("grand", arr["P"][big], arr["N"][big], arr["T"][big], arr["M"][big])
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
    lm, vx, veil, under = {}, {}, None, None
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
            page = _bake(A, target(size), spp, what)
            veil = veil or Hidden(A, arr, size, page)
            lm[name] = denoise(np.flipud(veil.fill(page)))
        if D:
            px = _bake(D, target(dsize), spp * 2, what, margin=0)
            full = np.zeros((len(big), 3, 3), "f4")
            v = px[dtx[..., 0], dtx[..., 1]]
            if A:
                under = under or veil.corners(arr["P"][small], arr["N"][small], v.max(-1))
                v.reshape(-1, 3)[under[0]] = veil.read(np.flipud(lm[name]), under[1])[0]
            full[small] = smooth(arr["P"][small], arr["N"][small], v)
            vx[name] = full
    leaves = arr["M"] == "feuillage"
    if vx and with_sun and leaves.any():  # lumière réfléchie et lumière transmise s'ajoutent ; un peu de soleil diffuse entre les couches
        vx["ciel"][leaves] /= 1 - THROUGH
        vx["rebond"][leaves] = (vx["rebond"][leaves] + 0.4 * vx["soleil"][leaves]) / (1 - THROUGH)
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
