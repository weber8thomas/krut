"""Habits de 1932 ajoutés aux personnages Rocketbox : pan de manteau ou de jupe, chapeau. Tout est supposé, d'après des photos de rue de 1930 à 1933 (sources-1932-vie.json).

Dans data/rue/vie-mobiles.json, "habits" d'un passant ou d'un conducteur :
  "pan"      {"haut", "bas"} hauteurs (m) où il commence, sous l'habit d'origine, et où il finit ; "ample" : évasement en bas (m) ; "boutons" : nombre, sur un manteau croisé qui s'ouvre devant (0 : jupe)
             "tissu" : [r, v, b] de 0 à 255, sinon la couleur de l'habit à sa hauteur de départ
  "chapeau"  {"forme": "feutre", "casquette", "cloche" ou "beret", "teinte": [r, v, b], "ruban": [r, v, b]}
  "cheveux"  hauteur (m) sous laquelle une queue de cheval est coupée
"""
from __future__ import annotations

import bmesh
import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector

N = 40                         # colonnes d'un pan
JAMBES = ("Pelvis", "Thigh", "Calf", "Foot", "Toe0", "Spine")


def _monde(M):
    P = np.array([M.matrix_world @ v.co for v in M.data.vertices])
    noms = {g.index: g.name for g in M.vertex_groups}
    chef = [noms[max(v.groups, key=lambda g: g.weight).group] if v.groups else "" for v in M.data.vertices]
    return P, np.array(chef)


def _rayons(Q, c, A):
    """Distance du centre à l'enveloppe convexe de Q, dans chaque direction A."""
    H = cv2.convexHull((Q - c).astype("f4"))[:, 0].astype(float)
    a, b = H, np.roll(H, -1, 0)
    R = np.zeros(len(A))
    for i, t in enumerate(A):
        u = np.array([np.sin(t), -np.cos(t)])
        n = np.stack([(b - a)[:, 1], -(b - a)[:, 0]], -1)
        d = n @ u
        k = np.where(np.abs(d) > 1e-9, (n * a).sum(1) / np.where(np.abs(d) > 1e-9, d, 1), 9)
        R[i] = k[k > 0].min()
    return R


def _bruit(h, w, s, g):
    e = int(4 * s) + 1
    b = cv2.GaussianBlur(np.pad(np.random.default_rng(g).normal(size=(h, w)).astype("f4"), e, "wrap"), (0, 0), s)[e:-e, e:-e]
    return b / b.std()


def _anneaux(L, UV, mat):
    """Faces et coordonnées d'une suite d'anneaux fermés de même taille."""
    n = len(L[0])
    V = [p for a in L for p in a]
    F, T = [], []
    for j in range(len(L) - 1):
        for i in range(n):
            k = (i + 1) % n
            F.append((j * n + i, (j + 1) * n + i, (j + 1) * n + k, j * n + k))
            T.append([UV(i / n, j), UV(i / n, j + 1), UV((i + 1) / n, j + 1), UV((i + 1) / n, j)])
    return V, F, T


def _couleur(M, P, chef, z, image):
    """Couleur de l'habit à cette hauteur, lue sur la texture finie."""
    k, uv, R = cv2.imread(image), M.data.uv_layers.active.data, []
    for f in M.data.polygons:
        if "body" in M.data.materials[f.material_index].name and all(abs(P[i, 2] - z) < 0.07 and any(j in chef[i] for j in JAMBES) for i in f.vertices):
            u = np.mean([uv[l].uv for l in f.loop_indices], 0) % 1
            R.append(k[int((1 - u[1]) * (k.shape[0] - 1)), int(u[0] * (k.shape[1] - 1))])
    return np.median(R, 0)


def _pan(M, E, P, chef, os_):
    """Pan lofté sur les deux jambes ; en haut il suit l'habit d'origine, plus bas les cuisses, puis un peu les mollets."""
    haut, bas = E["haut"], E["bas"]
    A = np.arange(N) / N * 2 * np.pi          # 0 : devant (-y), puis vers la gauche du personnage (+x)
    corps = np.array([any(j in c for j in JAMBES) for c in chef])
    Z = np.linspace(haut, bas, max(5, int((haut - bas) / 0.055)))
    q = P[corps & (np.abs(P[:, 2] - haut) < 0.05), :2]
    c = (q.min(0) + q.max(0)) / 2
    R = []
    for z in Z:
        q = P[corps & (np.abs(P[:, 2] - z) < 0.05), :2]
        r = _rayons(q, c, A)
        R.append(np.maximum(r, R[-1]) if R else r)     # l'étoffe tombe droit depuis l'endroit le plus large
    R = np.array(R)
    t = np.linspace(0, 1, len(Z))[:, None]
    lisse = np.apply_along_axis(lambda x: np.convolve(np.r_[x[-2:], x, x[:2]], [0.1, 0.2, 0.4, 0.2, 0.1], "valid"), 1, R)
    R = R * (1 - np.minimum(1, 3 * t)) + lisse * np.minimum(1, 3 * t) + 0.004 + E.get("ample", 0.04) * t ** 1.3
    R = R + t * (0.007 * np.sin(6 * A + 1) + 0.005 * np.sin(11 * A + 4 * t))
    if E.get("boutons"):       # côté croisé : une marche fine
        R = R + 0.005 * ((A >= 0) & (A < np.pi)) * np.minimum(1, 4 * t)
    # Le manteau s'ouvre devant vers le bas : ses deux bords s'écartent.
    B = A + bool(E.get("boutons")) * 0.6 * np.clip(t - 0.45, 0, 1) ** 1.5 * np.where(A < np.pi, 1, -1) * np.exp(-np.minimum(A, 2 * np.pi - A) / 0.5)
    L = [[(c[0] + r[i] * np.sin(b[i]), c[1] - r[i] * np.cos(b[i]), z) for i in range(N)] for r, b, z in zip(R, B, Z)]
    L += [[(c[0] + (x - c[0]) * 0.96, c[1] + (y - c[1]) * 0.96, z + 0.03) for x, y, z in L[-1]]]     # ourlet rentré
    V, F, T = _anneaux(L, lambda u, j: (u, 0.02 + 0.70 * min(1, j / (len(Z) - 1))), 0)
    if E.get("boutons"):
        ouvert = [i for i, f in enumerate(F) if f[0] % N == N - 1 and t[min(f[0] // N, len(Z) - 1), 0] >= 0.45]
        F, T = ([x for i, x in enumerate(l) if i not in ouvert] for l in (F, T))
    hanche, genou = (os_[f"Bip01 L {n}"].z for n in ("Thigh", "Calf"))
    W, noms = [], {g.index: g.name for g in M.vertex_groups}
    ici = np.flatnonzero(corps & (np.abs(P[:, 2] - haut) < 0.12))
    for x, y, z in V:
        g = np.clip(0.5 + x / 0.26, 0, 1)
        g = g * g * (3 - 2 * g)
        b = np.clip((hanche + 0.02 - z) / 0.26, 0, 1) * 0.94
        m = np.clip((genou + 0.05 - z) / 0.22, 0, 1) * 0.5
        w = {"Bip01 Pelvis": 1 - b, "Bip01 L Thigh": b * (1 - m) * g, "Bip01 R Thigh": b * (1 - m) * (1 - g), "Bip01 L Calf": b * m * g, "Bip01 R Calf": b * m * (1 - g)}
        if (h := np.clip(1 - (haut - z) / 0.13, 0, 1)) > 0:
            q = {noms[k.group]: k.weight for k in M.data.vertices[ici[np.linalg.norm(P[ici] - (x, y, z), axis=1).argmin()]].groups}
            w = {k: w.get(k, 0) * (1 - h) + q.get(k, 0) * h for k in w | q}
        W.append(w)
    return V, F, T, W, (haut - 0.03, bas + 0.06)


def _chapeau(E, P, chef):
    """Anneaux posés sur le tour de tête : (hauteur au-dessus du bord, écart au tour de tête, avancée, zone de texture)."""
    tete = P[(chef == "Bip01 Head")]
    haut = tete[:, 2].max()
    f = E["forme"]
    z0 = haut - {"feutre": 0.098, "casquette": 0.085, "cloche": 0.108, "beret": 0.07}[f] - E.get("bas", 0)
    A = np.arange(24) / 24 * 2 * np.pi
    q = tete[np.abs(tete[:, 2] - z0) < 0.025, :2]
    c = (q.min(0) + q.max(0)) / 2
    r = np.maximum(_rayons(q, c, A), 0.06)
    r = 0.5 * r + 0.25 * np.roll(r, 1) + 0.25 * np.roll(r, -1) + 0.004
    av, ar = np.clip(np.cos(A), 0, 1), np.clip(-np.cos(A), 0, 1)
    cote = np.abs(np.sin(A))
    F, B = 0, 1                 # feutre, ruban
    if f == "feutre":
        bord = 0.052 + 0.006 * av
        releve = 0.012 * cote ** 2 - 0.010 * av ** 2 + 0.004 * ar
        S = [(0.004, -0.004, F), (releve * 0.5 + 0.000, bord * 0.55, F), (releve, bord, F), (releve + 0.004, bord - 0.001, F), (releve * 0.5 + 0.005, bord * 0.55, F), (0.006, 0.002, F), (0.007, 0.004, B), (0.032, 0.002, B), (0.034, 0.0, F),
             (0.075 + 0.006 * av, -0.008 - 0.010 * cote * av, F), (0.108 + 0.010 * av - 0.004 * ar, -0.022 - 0.014 * cote * av, F), (0.113 + 0.010 * av - 0.004 * ar, -0.034 - 0.012 * cote * av, F), (0.098 + 0.004 * av, -0.058, F), (0.094, -0.085, F)]
    elif f == "casquette":
        v = np.clip((np.cos(A) - 0.35) / 0.3, 0, 1)
        v = v * v * (3 - 2 * v)
        S = [(0.0, -0.004, F), (-0.014 * v, 0.050 * v, F), (-0.012 * v + 0.002, 0.051 * v, F), (0.010, 0.003, F), (0.020, 0.005, B), (0.036, 0.022 + 0.012 * av, F), (0.050 + 0.004 * ar, 0.027 + 0.010 * av, F), (0.064 + 0.010 * ar, 0.012, F),
             (0.076 + 0.012 * ar, -0.025, F), (0.082 + 0.012 * ar, -0.070, F)]
    elif f == "cloche":
        S = [(-0.004 * av, -0.003, F), (-0.018 + 0.010 * av, 0.022 + 0.006 * cote, F), (-0.016 + 0.010 * av, 0.023 + 0.006 * cote, F), (0.006, 0.006, F), (0.012, 0.008, B), (0.034, 0.007, B), (0.038, 0.004, F), (0.066, 0.0, F), (0.092, -0.014, F), (0.110, -0.036, F), (0.119, -0.064, F)]
    else:
        p = 0.022 * np.sin(A)
        S = [(0.0, -0.003, F), (0.014, 0.004, B), (0.022, 0.026 + p, F), (0.038, 0.036 + p, F), (0.054, 0.024 + p, F), (0.066, -0.010, F), (0.071, -0.060, F)]
    L = []
    for h, e, _ in S:
        rr = np.maximum(r + e, 0.012)
        L.append([(c[0] + rr[i] * np.sin(A[i]), c[1] - rr[i] * np.cos(A[i]), z0 + (h + np.zeros(24))[i]) for i in range(24)])
    haut_ = np.mean(L[-1], 0)
    L.append([tuple(haut_ + (np.array(p) - haut_) * 0.02) for p in L[-1]])
    zone = [s[2] for s in S] + [F]
    V, Fa, T = _anneaux(L, lambda u, j: ((0.02 + 0.46 * u if not zone[min(j, len(zone) - 1)] else 0.54 + 0.42 * u), 0.78 + 0.20 * (j % 2)), 0)
    # Posé un peu vers l'avant, incliné sur un côté.
    R = Matrix.Translation(Vector((*c, z0))) @ Matrix.Rotation(np.radians(4), 4, "X") @ Matrix.Rotation(np.radians(E.get("penche", 3)), 4, "Y") @ Matrix.Translation(-Vector((*c, z0)))
    return [tuple(R @ Vector(p)) for p in V], Fa, T, [{"Bip01 Head": 1.0}] * len(V), z0


def _texture(nom, tissu, H, boutons, dossier):
    n = 256
    k = np.zeros((n, n, 3), "f4")
    g = 1 + 0.045 * _bruit(n, n, 0.7, 1) + 0.03 * _bruit(n, n, 9, 2)
    k[:] = np.array(tissu, "f4") if tissu is not None else 40
    # Plis : ombre et lumière très douces, dans le sens de la chute.
    x = np.arange(n) / n * 2 * np.pi
    g *= 1 + 0.07 * np.sin(6 * x + 1) + 0.05 * np.sin(11 * x + 2)
    if boutons:
        g[:, :2] *= 0.45
        g[:, n // 2:n // 2 + 1] *= 0.6
        for b in range(boutons):
            y = int((0.10 + 0.17 * b) * 0.7 * n)
            cv2.circle(g, (11, y), 2, 0.4, -1)
    k *= g[..., None]
    a = int(0.75 * n)
    if H:
        k[a:, : n // 2] = np.array(H["teinte"][::-1], "f4") * (1 + 0.05 * _bruit(n - a, n // 2, 0.8, 3))[..., None]
        k[a:, n // 2:] = np.array(H.get("ruban", H["teinte"])[::-1], "f4") * (1 + 0.03 * _bruit(n - a, n // 2, 0.8, 4))[..., None]
    f = dossier / f"passant_{nom}_habits_c.png"
    cv2.imwrite(str(f), k.clip(0, 255).astype("u1"))
    i = bpy.data.images.load(str(f))
    i.name = f.stem
    m = bpy.data.materials.new(f"passant_{nom}_habits")
    m.use_nodes = True
    m.use_backface_culling = False
    b = m.node_tree.nodes["Principled BSDF"]
    t = m.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = i
    m.node_tree.links.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0
    b.inputs["Roughness"].default_value = 0.9
    return m


def habille(nom, A, M, E, dossier):
    """Ajoute à la maille du personnage, au repos, ce que dit E ; ôte ce que l'étoffe cache."""
    P, chef = _monde(M)
    os_ = {b.name: A.matrix_world @ b.head_local for b in A.data.bones}
    morceaux, caches, tissu = [], [], None
    if p := E.get("pan"):
        tissu = p["tissu"][::-1] if "tissu" in p else _couleur(M, P, chef, p["haut"], str(dossier / f"passant_{nom}_body_c.png"))
        *m, (a, b) = _pan(M, p, P, chef, os_)
        morceaux.append(m)
        jambe = np.array([any(j in c for j in JAMBES) for c in chef])
        caches.append(jambe & (P[:, 2] < a) & (P[:, 2] > b))
    if h := E.get("chapeau"):
        *m, z0 = _chapeau(h, P, chef)
        morceaux.append(m)
        caches.append((chef == "Bip01 Head") & (P[:, 2] > z0 + 0.012))
    if z := E.get("cheveux"):
        tete = np.zeros(len(P), bool)
        for f in M.data.polygons:
            if "body" not in M.data.materials[f.material_index].name:
                tete[list(f.vertices)] = True
        caches.append(tete & (P[:, 2] < z) & (P[:, 1] > os_["Bip01 Neck"].y + 0.055))
    M.data.materials.append(_texture(nom, tissu, h, (p or {}).get("boutons", 0), dossier))
    im, inv = len(M.data.materials) - 1, M.matrix_world.inverted()
    B = bmesh.new()
    B.from_mesh(M.data)
    uv, poids = B.loops.layers.uv.active, B.verts.layers.deform.verify()
    B.verts.ensure_lookup_table()
    vieux = list(B.verts)
    for V, F, T, W in morceaux:
        N_ = [B.verts.new(inv @ Vector(p)) for p in V]
        for v, w in zip(N_, W):
            for n, x in w.items():
                if x > 1e-3:
                    v[poids][(M.vertex_groups.get(n) or M.vertex_groups.new(name=n)).index] = float(x)
        for f, t in zip(F, T):
            f = B.faces.new([N_[i] for i in f])
            f.material_index, f.smooth = im, True
            for l, c in zip(f.loops, t):
                l[uv].uv = (c[0], 1 - c[1])
    morts = [f for f in {f for v in vieux for f in v.link_faces} if any(all(c[v.index] for v in f.verts if v.index < len(P)) and f.verts[0].index < len(P) for c in caches)]
    bmesh.ops.delete(B, geom=morts, context="FACES")
    bmesh.ops.delete(B, geom=[v for v in B.verts if not v.link_faces], context="VERTS")
    B.to_mesh(M.data)
    B.free()
    M.data.update()
