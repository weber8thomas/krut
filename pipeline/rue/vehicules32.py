"""Rue de 1932 : berlines, fourgon, camionnette, triporteur, voiture à bras, deux vélos, seaux et caisses -> build/rue-1932/vehicules.glb

    nice -n 5 python pipeline/rue/vehicules32.py [--modeles berline ...] [--essai dossier] [--livraison]

Modèles tiers et licences : data/rue/sources-1932-vehicules.json. Places : data/rue/pose-1932-vehicules.json.
Vélos et seaux modélisés ici. Outils, matières et repère : ceux de vehicules.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import vehicules as V
from vehicules import C, ROOT, boite, image, mat0, matiere, met, pose_pts, pts, repere

V.TIERS = ROOT / "data" / "work" / "tiers" / "vehicules32"
V.SRC = json.loads((ROOT / "data" / "rue" / "sources-1932-vehicules.json").read_text())["modeles"]
POSE = ROOT / "data" / "rue" / "pose-1932-vehicules.json"
DIR = ROOT / "build" / "rue-1932"

# Nitrocellulose passée, poussiéreuse ; nickel terni (teintes supposées)
V.TEINTES = {"noir": ((0.011, 0.0105, 0.010), 0.0, 0.40, 0.42), "bordeaux": ((0.048, 0.0085, 0.0075), 0.0, 0.40, 0.50), "bleu_nuit": ((0.012, 0.021, 0.043), 0.0, 0.40, 0.45),
             "vert": ((0.016, 0.034, 0.021), 0.0, 0.42, 0.50), "gris": ((0.120, 0.118, 0.105), 0.0, 0.42, 0.45)}
V.MAT.update({
    "vitre_auto": ((0.02, 0.026, 0.023), 0.05, 0, dict(alpha=0.42)),
    "chrome": ((0.40, 0.375, 0.33), 0.36, 1, {}),
    "reflecteur": ((0.50, 0.49, 0.46), 0.30, 1, {}),
    "pneu": ((0.040, 0.037, 0.034), 0.92, 0, {}),
    "jante": ((0.036, 0.031, 0.027), 0.55, 0, {}),
    "habitacle": ((0.075, 0.055, 0.040), 0.92, 0, {}),
    "sieges": ((0.060, 0.036, 0.022), 0.80, 0, {}),
    "cuir": ((0.085, 0.036, 0.016), 0.55, 0, {}),
    "nickel": ((0.43, 0.405, 0.36), 0.38, 1, {}),
    "chaine": ((0.075, 0.060, 0.048), 0.62, 0.7, {}),
    "bois": ((0.140, 0.068, 0.028), 0.60, 0, {}),
    "patin": ((0.09, 0.045, 0.035), 0.9, 0, {}),
})


def plaque_noire():
    """Plaque noire, traces pâles sans aucun caractère lisible."""
    a, r = np.full((96, 160, 3), 0.10, "f4"), np.random.default_rng(4)
    for y in (24, 60):
        for x in range(18, 140, 24):
            a[y + r.integers(-3, 4):y + 14, x + r.integers(-4, 5):x + 13] += 0.42
    return matiere("plaque", (0.02, 0.02, 0.02), 0.6, 0, tex=image("plaque32", cv2.GaussianBlur(a, (0, 0), 7)))


def zinc(n=256):
    b, c = V.bruit(n, 21, [(8, 1), (24, 0.8), (64, 0.5)])[..., None], V.bruit(n, 22, [(5, 1), (16, 0.7)])[..., None]
    a = np.array([0.50, 0.505, 0.50]) * (0.72 + 0.4 * b)
    r = np.clip((c - 0.62) * 4, 0, 1) * 0.7
    a = a * (1 - r) + np.array([0.36, 0.25, 0.17]) * r
    o = np.concatenate([np.ones_like(b), 0.50 + 0.25 * b + 0.2 * r, 0.75 * (1 - r)], -1)
    matiere("zinc", (0.4, 0.4, 0.4), 0.6, 0.7, tex=image("zinc", a), orm=image("zinc_orm", o, True))


def calandre(n=128):
    """Nid d'abeilles sombre du radiateur."""
    y, x = np.mgrid[0:n, 0:n] * 8 / n
    d = np.minimum(np.hypot((x + 0.5 * (np.floor(y) % 2)) % 1 - 0.5, y % 1 - 0.5), 0.5) * 2
    a = np.repeat((0.13 + 0.24 * np.clip((d - 0.62) * 5, 0, 1))[..., None], 3, -1) * np.array([1, 0.96, 0.88])
    matiere("calandre", (0.05, 0.05, 0.045), 0.6, 0.3, tex=image("calandre", a))


def matieres():
    V.OPAQUE = 2
    V.TOL = (0.010, 0.024, 0.07)  # 150 000 triangles au plus
    V.fonds = lambda F: None  # noircit des morceaux d'ailes à double tôle : inutile ici
    V.plaque = plaque_noire
    V.matieres()
    zinc()
    V.FIN = {**V.FIN, "chrome": 2.6}
    calandre()
    for m in bpy.data.materials:
        if m.name.startswith("peinture_auto"):  # vernis mince et mat
            b = m.node_tree.nodes["Principled BSDF"].inputs
            b["Coat Weight"].default_value, b["Coat Roughness"].default_value = 0.3, 0.28


# ------------------------------------------------------------------ modèles tiers

def charge(cle):
    """Comme V.charge, en écartant les noms de matières des sources précédentes : Blender numérote les homonymes."""
    for m in bpy.data.materials:
        if m.get("source"):
            m.name, m["source"] = f"ancienne_{m.name}", 0
    avant = set(bpy.data.materials)
    L = V.charge(cle)
    for m in set(bpy.data.materials) - avant:
        m["source"] = 1
    return L


def berline():
    L = charge("berline")
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (0.01663, 0.0157, 0.01663), (-0.7, 2.24, -17.69))
    V.ote([o for o in L if o.name.startswith("wheel") and not o.name.startswith("wheel front left")])
    L = [o for o in bpy.data.objects if o.type == "MESH"]
    roue = [o for o in L if o.name.startswith("wheel")]
    # Écusson ovale du radiateur retiré ; roue de secours : pneu, flanc et jante refaits au tour
    N, cs = [], (-1.7725, 0.026, 0.7735)
    for o in L:
        if o in roue or not o.name.startswith(("body_metal", "spare")):
            N.append(o)
            continue
        n = o.name
        for q in V.morceaux(o):
            P = pts(q)
            r = np.hypot(P[:, 1] - cs[1], P[:, 2] - cs[2])
            ecusson = n.startswith("body_metal") and P[:, 0].min() > 1.44 and np.ptp(P, 0).max() < 0.12 and P[:, 2].min() > 1.15
            if ecusson or n.startswith(("spare_grille", "spare_white", "spare_rims")):
                print("   berline retiré :", n, len(P), P.min(0).round(3), P.max(0).round(3), "r", r.min().round(3), r.max().round(3))
                V.ote([q])
            else:
                N.append(q)
    L = N
    a, b = -1.842, -1.718
    L += [V.tourne([(0.252, a + 0.018), (0.285, a + 0.003), (0.325, a), (0.358, a + 0.012), (0.3765, a + 0.036), (0.3825, a + 0.062), (0.3765, b - 0.036), (0.358, b - 0.012), (0.325, b), (0.252, b - 0.018)], 48, centre=(0, cs[1], cs[2]), mat="pneu"),
          V.tourne([(0.222, b - 0.03), (0.222, a + 0.03), (0.240, a + 0.018), (0.256, a + 0.010), (0.258, a + 0.02)], 48, centre=(0, cs[1], cs[2]), mat="jante")]
    L.append(V.tourne([(0.012, a - 0.004), (0.045, a - 0.002), (0.058, a + 0.010), (0.058, a + 0.075), (0.012, a + 0.080)], 20, centre=(0, cs[1], cs[2]), mat="jante"))
    P, F = [], []  # rayons fins, du moyeu à la jante, en deux nappes
    for i in range(24):
        t = 2 * math.pi * i / 24
        u, v, x0, x1 = np.array((0, math.cos(t), math.sin(t))), np.array((0, -math.sin(t), math.cos(t))), a + (0.012 if i % 2 else 0.070), a + 0.045
        n = len(P)
        for g, x, e in ((0.050, x0, 0.0035), (0.228, x1, 0.0030)):
            P += [np.array((x, cs[1], cs[2])) + g * u + d for d in (e * v, np.array((e, 0, 0)), -e * v, np.array((-e, 0, 0)))]
        F += [(n + j, n + (j + 1) % 4, n + 4 + (j + 1) % 4, n + 4 + j) for j in range(4)]
    L.append(V.objet("tour_rayons", P, F, "jante"))
    R = {"body_1": "peinture_auto_noir", "body_2": "peinture", "body": "noir_brillant", "Glass": "vitre_auto", "interior": "habitacle", "metal": "chrome",
         "mirror": "reflecteur", "rims": "jante", "white_wall": "pneu", "number_plate": "plaque", "rear_glass": "glace_feu", "tail_light": "glace_feu", "light": "reflecteur"}

    def regle(o):
        m = mat0(o).split(".0")[0]
        if o.name.startswith("tour"):
            return m
        if m == "Material":
            return None  # écusson de marque
        if m == "grille":
            return "calandre" if o.name.startswith("body") else "pneu"
        if o.name.startswith("seat"):
            return "sieges"
        return "glace_phare" if m == "Glass" and o.name.startswith("light") else R[m]
    w, c, r = V.roue("roue_berline", roue, regle, 4000)
    v = V.assemble("berline", [o for o in L if o not in roue], regle, "bordeaux", 30000)
    uv_calandre(v)
    return v, w, dict(essieu=(float(c[0]), -float(c[0])), voie=float(c[1]), rayon=float(r), teinte_ppale="bordeaux")


def uv_calandre(v):
    me, i = v.data, [m.name for m in v.data.materials].index("calandre")
    for p in me.polygons:
        if p.material_index == i:
            for j in p.loop_indices:
                s = me.vertices[me.loops[j].vertex_index].co
                me.uv_layers[0].data[j].uv = (s.y / 0.09, s.z / 0.09)


def par_piece(L, f):
    """Morceaux de chaque objet, matière donnée par f(objet source, bas, haut) ; None : retiré."""
    R = []
    for o in L:
        n, m = o.name, mat0(o).split(".0")[0]
        for q in V.morceaux(o):
            k = f(n, m, *boite([q]))
            if k:
                q["mat"] = k
                R.append(q)
            else:
                V.ote([q])
    return R


def pv4():
    """Petite berline carrée à quatre portes, type fin des années 1920 (source : Volvo PV4 ; écusson et barre de calandre retirés)."""
    L, k = charge("pv4"), 0.00863
    X = [o for o in L if o.name.startswith(("Text", "Circle_", "Circle.002", "Circle.003")) or o.name == "Circle"]
    L = [o for o in L if o not in X]
    V.ote(X)
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (k,) * 3, (0, -31.0, -108.23))

    def regle(n, m, lo, hi):
        d, c = (hi - lo) / k, (lo + hi) / 2 / k
        if n.startswith("Circle"):
            return "roue"
        if n.startswith(("Cylinder_metallic", "Cylinder_body")):
            return None  # barre en travers du radiateur et écusson
        if m == "tyre":
            return "pneu" if n.startswith("Cube") else "dessous"
        if m.startswith("headlight"):
            return "glace_phare"
        if m == "glass":
            return "vitre_auto"
        if m == "black":
            return "calandre"
        if m == "metallic":
            return "reflecteur" if n.startswith(("Cube.001", "Cube.002")) else "chrome"
        if m == "body texture":
            if n.startswith("Cube.019"):
                return "bois"
            return "dessous" if c[0] > 130 else "sieges" if 95 < d[1] < 110 else "habitacle"
        if n.startswith("Cube_"):  # caisse : ailes, marchepieds et châssis noirs, roue de secours sombre
            return "jante" if d[0] < 15 and c[0] < -230 else "peinture" if hi[2] / k > 140 else "peinture_auto_noir"
        return "peinture" if n[:8] in ("Cube.008", "Cube.009", "Cube.011", "Cube.012") else "dessous"
    R = par_piece(L, regle)
    roue, R = [o for o in R if o["mat"] == "roue"], [o for o in R if o["mat"] != "roue"]
    q = (np.add(*boite(roue))) / 2
    for o in roue:  # pneu, jante et rais de bois, moyeu
        P = pts(o)
        a = np.hypot(P[:, 0] - q[0], P[:, 2] - q[2]) / k
        o["mat"] = "pneu" if a.max() > 40 else "chrome" if a.max() < 12.8 else "jante" if a.min() > 25 else "bois"
    w, c, r = V.roue("roue_pv4", roue, lambda o: o["mat"], 2600)
    print("pv4 : roue arrière en", c.round(3), "rayon", round(r, 3))
    j = V.rainures([o for o in R if o["mat"] == "peinture"], [(s, [(x, 0.75), (x + 0.012, 0.93)]) for s in (1, -1) for x in np.arange(0.56, 1.13, 0.045)], large=0.013)  # ouïes du capot
    j["mat"] = "plastique_joint"
    R.append(j)
    v = V.assemble("pv4", R, lambda o: o["mat"], "bleu_nuit", 30000)
    uv_calandre(v)
    return v, w, dict(essieu=(-float(c[0]), float(c[0])), voie=float(c[1]), rayon=float(r), teinte_ppale="bleu_nuit")


def fourgon32():
    """Fourgon de livraison tôlé (source : ambulance sur châssis Ford AA ; croix, inscriptions et feux retirés, peinture unie)."""
    L, k = charge("fourgon32"), 3.33 / 224.8
    X = [o for o in L if o.name.startswith(("Cube__0", "amberlamps", "Plane_curtain", "wheel front.001", "wheel rear.001")) or "Material.002" in mat0(o)]
    L = [o for o in L if o not in X]
    V.ote(X)
    repere(L, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], (k,) * 3, (-0.6, 35.5, -34.98))
    M = {"body_1": "peinture", "body_2": "peinture", "body 1": "peinture", "body 2": "peinture", "body": "noir_brillant", "Glass": "vitre_auto", "interior": "habitacle", "metal": "chrome", "wheel steel": "jante",
         "mirror": "reflecteur", "number plate": "plaque", "number_plate": "plaque", "rear glass": "glace_feu", "rear_glass": "glace_feu", "tail light": "glace_feu", "tail_light": "glace_feu", "light": "reflecteur"}

    def regle(n, m, lo, hi):
        d, c = (hi - lo) / k, (lo + hi) / 2 / k
        if n.startswith("wheel"):
            return "pneu" if m == "grille" else "jante"
        if n.startswith("seat"):
            return "sieges"
        if m == "grille":
            return "calandre" if n.startswith("body") and d[0] < 5 else "noir_brillant"
        if n.startswith("light"):
            return "glace_phare" if m == "Glass" else "reflecteur" if m == "light" else "noir_brillant"
        if n.startswith(("fenders", "frame", "license plate")) and m.startswith("body"):
            return "peinture_auto_noir"
        if n.startswith("bumper"):
            return "noir_brillant"
        if n.startswith("body") and m == "metal" and c[0] > 118 and 4 < d[1] < 8:
            return None  # cerclage de l'écusson
        if n.startswith("body") and m == "body 1" and hi[2] / k > 148:
            return "noir_brillant"  # toit de la cabine : toile vernie
        return M[m]
    R = par_piece(L, regle)
    av, ar, C_ = ([o for o in R if f(o.name)] for f in (lambda n: n.startswith("wheel front"), lambda n: n.startswith("wheel rear"), lambda n: not n.startswith("wheel")))
    f = lambda o: o["mat"]  # noqa: E731
    w, c, r = V.roue("roue_fourgon32", av, f, 2600)
    w2, c2, r2 = V.roue("roue_fourgon32_ar", ar, f, 2600)
    m = (c[0] + c2[0]) / 2
    repere(C_, np.eye(3), (1, 1, 1), (m, 0, 0))
    print("fourgon32 : roues", c.round(3), c2.round(3), "rayons", round(r, 3), round(r2, 3))
    v = V.assemble("fourgon32", C_, f, "vert", 40000)
    uv_calandre(v)
    e = float(c[0] - m)
    return v, w, dict(essieu=(e, -e), voie=float(c[1]), voie_ar=float(c2[1]), rayon=float(r), roue_ar=w2.name, rayon_ar=float(r2), degage=("noir_brillant",), teinte_ppale="vert")


def cartes(nom, L, couleur=None, rug=None, taille=lambda m: 512):
    """Modèle texturé : UV et normales gardées, cartes retouchées et réduites, une matière par matière source."""
    for src in {o.data.materials[0] for o in L}:
        T, im = V.textures(src), {}
        T = {("couleur" if k == "A" else k): v for k, v in T.items()}
        b, t = src.node_tree.nodes["Principled BSDF"].inputs, taille(src.name)
        for k in ("couleur", "orm", "normale"):
            if k in T:
                a = cv2.resize(V.pixels(T[k]), (t, t), interpolation=cv2.INTER_AREA)
                a = couleur(src.name, a) if k == "couleur" and couleur else rug(src.name, a) if k == "orm" and rug else a
                im[k] = image(f"{nom}_{src.name}_{k}", a, k != "couleur")
        matiere(f"{nom}_{src.name}", tuple(b["Base Color"].default_value)[:3], b["Roughness"].default_value, b["Metallic"].default_value, tex=im.get("couleur"), orm=im.get("orm"), normale=im.get("normale"))
    for o in L:
        met(o, f"{nom}_{o.data.materials[0].name}")
        V.uv_unique(o)
        for c in list(o.data.color_attributes):
            o.data.color_attributes.remove(c)
    r = V.joint(L, nom)
    r.data.validate(clean_customdata=False)
    print(f"{nom} : {sum(len(p.vertices) - 2 for p in r.data.polygons)} triangles", flush=True)
    return r


def grise(a, f, clair=1.0, teinte=(1.0, 0.97, 0.92)):
    """Bois gris : couleur ramenée vers un gris un peu chaud."""
    g = a.mean(-1, keepdims=True)
    return np.clip((a * (1 - f) + g * np.array(teinte) * f) * clair, 0, 1)


def mat_rug(lo):
    def f(m, a):
        a = a.copy()
        a[..., 1] = np.clip(lo + (1 - lo) * a[..., 1], 0, 1)
        return a
    return f


def camionnette():
    L = charge("camionnette")
    R = []
    for o in L:
        if "Bed" not in mat0(o):
            R.append(o)
            continue
        for q in V.morceaux(o, 1e-6):  # bras de levage dressé derrière la cabine : retiré
            lo, hi = boite([q])
            (V.ote([q]) if lo[0] > -12 and (hi[2] > 95 or abs(lo[1] + 1.9) < 0.05) else R.append(q))
    lo, hi = boite(R)
    e = 5.05 / (hi - lo)[0]

    def couleur(m, a):
        if "Bed" in m:
            return grise(a, 0.75, 1.05)
        t = V.tsv(a)
        vert = (t[..., 0] > 50) & (t[..., 0] < 150) & (t[..., 1] > 0.22)
        return V.reteinte(a, vert, (0.235, 0.275, 0.305), doux=0.7)
    V.repere(R, np.eye(3), (e,) * 3, (0, 0, lo[2]))
    o = cartes("camionnette", R, couleur, mat_rug(0.38), lambda m: 1024)
    p = bpy.data.meshes.new("parebrise")  # pare-brise absent du modèle
    X = [(x * e, y * e, (h - lo[2]) * e) for x, y, h in ((46.4, -28, 65.9), (46.4, 28, 65.9), (45.9, 28, 85.7), (45.9, -28, 85.7))]
    p.from_pydata(X, [], [(0, 1, 2, 3)])
    p.uv_layers.new(name="UVMap")
    q = bpy.data.objects.new("parebrise", p)
    C.scene.collection.objects.link(q)
    met(q, "vitre_auto")
    return V.joint([o, q], "camionnette"), None, None


def charrette():
    L = charge("charrette")
    roues = [o for o in L if mat0(o) == "wheel"]
    e = 2.75 / 225.0
    c = (np.add(*boite(roues))) / 2
    repere(L, [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], (e,) * 3, c)
    P, W = np.vstack([pts(o) for o in L if o.name.startswith("base_3")]), pts(roues[0])
    rayon = float(np.ptp(np.vstack([pts(o) for o in roues])[:, 2]) / 2)
    for t in np.radians(np.arange(0, 30, 0.05)):  # bascule en avant jusqu'à poser les béquilles
        if (P[:, 2] * math.cos(t) - P[:, 0] * math.sin(t)).min() <= -rayon:
            break
    print("   charrette : bascule", round(math.degrees(t), 1), "roues", round(2 * rayon, 2), "m")
    repere(L, [[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]], (1, 1, 1), (0, 0, 0))
    repere(L, np.eye(3), (1, 1, 1), (0, 0, -rayon))
    o = cartes("charrette", L, lambda m, a: grise(a, 0.7, 1.0 if m == "Binding" else 1.75), mat_rug(0.45), lambda m: 1024 if m in ("Body", "Base") else 512)
    return o, None, None


def caisse():
    L = charge("caisse")
    lo, hi = boite(L)
    e = 0.56 / (hi - lo)[0]
    repere(L, np.eye(3), (e,) * 3, (*((lo + hi) / 2)[:2], lo[2]))
    return cartes("caisse", L, lambda m, a: grise(a, 0.6, 1.15), mat_rug(0.4)), None, None


# ------------------------------------------------------------------ modélisation

class Pieces:
    """Maillage par matière ; q : finesse (voir Q)."""

    def __init__(self, q):
        self.q, self.M, self.T = q, {}, None

    def met(self, mat, P, F, uv=None):
        P = np.asarray(P, float)
        if self.T is not None:
            P = self.T(P)
        A = self.M.setdefault(mat, ([], [], []))
        b = len(A[0])
        A[0].extend(P.tolist())
        A[1].extend([[b + i for i in f] for f in F])
        A[2].extend(uv.tolist() if uv is not None else [[0.5, 0.5]] * len(P))

    def tube(self, mat, X, r, n=10, ferme=False, bouts=True, plat=1.0):
        """Tube le long de X (rayon constant ou par point)."""
        X = np.asarray(X, float)
        n = max(3, round(n * self.q))
        r = np.broadcast_to(np.asarray(r, float), len(X))
        T = np.roll(X, -1, 0) - np.roll(X, 1, 0) if ferme else np.gradient(X, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        u = np.cross(T[0], [0, 1, 0] if abs(T[0][1]) < 0.9 else [1, 0, 0])
        a, P = 2 * np.pi * np.arange(n) / n, []
        for x, t, k in zip(X, T, r):
            u = u - t * (u @ t)
            u /= np.linalg.norm(u)
            P.append(x + k * (np.cos(a)[:, None] * u * plat + np.sin(a)[:, None] * np.cross(t, u)))
        m = len(X)
        F = [[i * n + j, i * n + (j + 1) % n, (i + 1) % m * n + (j + 1) % n, (i + 1) % m * n + j] for i in range(m if ferme else m - 1) for j in range(n)]
        if bouts and not ferme:
            F += [list(range(n))[::-1], [(m - 1) * n + j for j in range(n)]]
        self.met(mat, np.vstack(P), F)

    def tour(self, mat, prof, n, c=(0, 0, 0), axe=1, ferme=False, arc=(0, 2 * math.pi)):
        """Profil (rayon, hauteur) tourné autour de l'axe y (1) ou z (2)."""
        prof, plein = np.asarray(prof, float), arc[1] - arc[0] > 6.28
        n, m = max(8, round(n * self.q)), len(prof)
        a = np.linspace(*arc, n + 1)
        k = n + 1
        P = np.zeros((k, m, 3))
        i, j = ((2, 0) if axe == 1 else (0, 1))
        P[..., i], P[..., j], P[..., axe] = np.cos(a)[:, None] * prof[:, 0], np.sin(a)[:, None] * prof[:, 0], prof[:, 1]
        uv = np.stack(np.broadcast_arrays(np.linspace(0, 2, k)[:, None], np.linspace(0, 1, m)[None]), -1).reshape(-1, 2)
        F = [[t * m + s, (t + 1) * m + s, (t + 1) * m + (s + 1) % m, t * m + (s + 1) % m] for t in range(n) for s in range(m if ferme else m - 1)]
        if not plein and ferme:
            F += [list(range(m)), [n * m + s for s in range(m)][::-1]]
        self.met(mat, P.reshape(-1, 3) + np.array(c), F, uv)

    def bloc(self, mat, c, d, R=np.eye(3)):
        S = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2
        self.met(mat, (S * d) @ np.asarray(R).T + c, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])

    def objet(self, nom, angle=42):
        O = []
        for mat, (P, F, uv) in self.M.items():
            me = bpy.data.meshes.new(nom)
            me.from_pydata(P, [], F)
            k = np.empty(len(me.loops), "i4")
            me.loops.foreach_get("vertex_index", k)
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(uv, "f4")[k].ravel())
            o = bpy.data.objects.new(nom, me)
            C.scene.collection.objects.link(o)
            met(o, mat)
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
            V.lisse(o, angle)
            O.append(o)
        lo, hi = boite(O)
        for o in O:
            if mat0(o).startswith("peinture_auto"):
                V.uv_caisse(o, lo, hi)
        r = V.joint(O, nom)
        r.data.validate(clean_customdata=False)
        print(f"{nom} : {len(r.data.polygons)} triangles", flush=True)
        return r


def courbe(P, n=8):
    """Courbe lisse passant par les points."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(s, P)(np.linspace(0, s[-1], (len(P) - 1) * n + 1))


def rouage(m, c, r=0.352, jante="nickel"):
    """Roue de vélo : pneu, jante, rayons croisés, moyeu."""
    q, N = m.q, "nickel"
    fin, n = q > 0.5, max(2, round(14 * q))
    t = 2 * np.pi * np.arange(n) / n
    m.tour("pneu", np.stack([r - 0.0185 + 0.0185 * np.cos(t), 0.0175 * np.sin(t)], -1), 72, c, ferme=True)
    m.tour(jante, [(0.3215, -0.0145), (0.3085, -0.013), (0.3035, 0), (0.3085, 0.013), (0.3215, 0.0145)], 72, c)
    m.tour(N, [(0.004, -0.052), (0.011, -0.05), (0.022, -0.034), (0.022, -0.031), (0.0125, -0.026), (0.0125, 0.026), (0.022, 0.031), (0.022, 0.034), (0.011, 0.05), (0.004, 0.052)], 16, c)
    nr = 36 if fin else 24 if q > 0.4 else 14
    for i in range(nr):
        a, y = 2 * math.pi * i / nr, (1 if i % 2 else -1)
        b = a + (1 if (i // 2) % 2 else -1) * 1.15
        m.tube(N, [c + np.array([0.021 * math.cos(b), y * 0.0325, 0.021 * math.sin(b)]), c + np.array([0.306 * math.cos(a), y * 0.004, 0.306 * math.sin(a)])], 0.0011 if fin else 0.0014, 4 if fin else 3, bouts=False)


def velo32(nom, dame, q, braque=0.0, avant=None):
    """Vélo de ville vers 1930 : roues de 700, garde-boue, freins à tringle, garde-chaîne, selle de cuir à ressorts."""
    m, E, N = Pieces(q), "peinture_auto_noir", "nickel"
    fin = q > 0.5
    k = lambda n: max(2, round(n * q))  # noqa: E731
    av, ar, r = np.array([0.575, 0, 0.352]), np.array([-0.575, 0, 0.352]), 0.352
    bp = np.array([-0.105, 0, 0.285])
    u, f = np.array([-0.391, 0, 0.920]), np.array([0.920, 0, 0.391])  # axe de direction, vers l'avant
    pied = av - f * 0.075
    s = np.array([-0.391, 0, 0.920])
    selle = bp + s * (0.50 if dame else 0.565)
    bas, haut = pied + u * 0.415, pied + u * 0.565
    # Cadre
    if dame:
        m.tube(E, courbe([haut - u * 0.03, haut * 0.55 + bp * 0.45 + [-0.02, 0, 0.02], bp + s * 0.17]), 0.0125, 12)
    else:
        m.tube(E, [haut - u * 0.03, selle - s * 0.02], 0.0127, 12)
    m.tube(E, [bas + u * 0.02, bp], 0.0143, 12)
    m.tube(E, [bp, selle + s * 0.012], 0.0143, 12)
    m.tube(E, [bas - u * 0.002, haut + u * 0.004], 0.0175, 14)
    for p in (bas, haut):
        m.tube(N, [p - u * 0.006, p + u * 0.006], 0.021, 14)
    if fin:  # raccords
        for p, d in ((haut - u * 0.03, selle - haut), (bas + u * 0.02, bp - bas), (selle - s * 0.02, haut - selle), (bp, s), (bp, bas - bp)):
            d = d / np.linalg.norm(d)
            if not (dame and p is not bp and abs(d[2]) < 0.6 and p[2] > 0.7):
                m.tube(E, [p, p + d * 0.05, p + d * 0.062], [0.0168, 0.0168, 0.0146], 12, bouts=False)
    m.tube(E, [bp - [0, 0.036, 0], bp + [0, 0.036, 0]], 0.021, 14)
    m.tube(N, [bp - [0, 0.06, 0], bp + [0, 0.06, 0]], 0.009, 8)
    for y in (1, -1):
        m.tube(E, courbe([bp + [-0.02, y * 0.022, 0], bp * 0.55 + ar * 0.45 + [0, y * 0.046, 0], ar + [0.012, y * 0.058, 0]], 4), 0.0085, 8)
        m.tube(E, [selle + [0.006, y * 0.017, -0.03], ar + [0.004, y * 0.058, 0.006]], 0.0072, 8)
        m.bloc(E, ar + [0.002, y * 0.058, 0], (0.045, 0.005, 0.032))

    def garde(c, a0, a1, l=0.030):
        """Garde-boue : bande bombée de l'angle a0 à a1 (0 = haut, positif vers l'avant), épaisse de 1 mm."""
        y = np.linspace(-1, 1, max(3, k(9)))
        pr = [(0.367 + 0.013 * (1 - v * v), l * v) for v in y]
        m.tour(E, pr + [(a - 0.0012, b) for a, b in pr[::-1]], 44 if fin else 40, c, ferme=True, arc=(a0, a1))

    def haubans(c, a, dy=0.058):
        x = c + 0.369 * np.array([math.sin(a), 0, math.cos(a)])
        for y in (1, -1):
            m.tube(N, [c + [0, y * dy, 0], x + [0, y * 0.029, 0]], 0.0022, 6, bouts=False)

    def etrier(c, a, vers):
        """Étrier de frein à tringle : deux patins sous la jante, arceau, tige."""
        d, t = np.array([math.sin(a), 0, math.cos(a)]), np.array([math.cos(a), 0, -math.sin(a)])
        p = c + d * 0.300
        for y in (1, -1):
            m.bloc("patin", p + [0, y * 0.018, 0], (0.050, 0.010, 0.012), np.stack([t, [0, 1, 0], d], -1))
            m.tube(N, courbe([p + [0, y * 0.022, 0] - d * 0.004, p + [0, y * 0.036, 0] + d * 0.03, p + [0, y * 0.034, 0] + d * 0.085, vers + [0, y * 0.012, 0]], 4), 0.0032, 6)
        m.tube(N, [vers - [0, 0.014, 0], vers + [0, 0.014, 0]], 0.004, 6)

    jante = E if dame else N
    if not avant:
        rouage(m, ar, r, jante)
    garde(ar, math.radians(-118), math.radians(52))
    haubans(ar, math.radians(-100))
    haubans(ar, math.radians(-52))
    tr = ar + 0.300 * np.array([math.sin(1.05), 0, math.cos(1.05)])
    # Transmission : plateau à cinq branches, chaîne, garde-chaîne, manivelles, pédales
    yc = -0.045
    m.tour(N, [(0.085, yc - 0.002), (0.093, yc - 0.002), (0.093, yc + 0.002), (0.085, yc + 0.002)], 46, bp, ferme=True)
    m.tour(N, [(0.005, yc - 0.003), (0.026, yc - 0.003), (0.026, yc + 0.003), (0.005, yc + 0.003)], 20, bp, ferme=True)
    for i in range(5):
        a = 2 * math.pi * i / 5 + 0.3
        d = np.array([math.cos(a), 0, math.sin(a)])
        m.tube(N, [bp + d * 0.02 + [0, yc, 0], bp + d * 0.088 + [0, yc, 0]], 0.005, 6, plat=1)
    m.tour("chaine", [(0.02, yc - 0.002), (0.036, yc - 0.002), (0.036, yc + 0.002), (0.02, yc + 0.002)], 22, ar, ferme=True)
    d = bp - ar
    a = math.atan2(d[2], d[0])
    b = math.acos((0.092 - 0.036) / np.linalg.norm(d))
    ch = [bp + 0.0925 * np.array([math.cos(a + t), 0, math.sin(a + t)]) for t in np.linspace(-(math.pi - b), math.pi - b, k(26))]
    ch += [ar + 0.036 * np.array([math.cos(a + t), 0, math.sin(a + t)]) for t in np.linspace(math.pi - b, math.pi + b, k(14))]
    m.tube("chaine", np.array(ch) + [0, yc, 0], 0.0042, 5, ferme=True)
    g = np.array([bp + 0.112 * np.array([math.cos(t), 0, math.sin(t)]) for t in np.linspace(0.1, 1.55, k(9))] + [ar + 0.058 * np.array([math.cos(t), 0, math.sin(t)]) for t in np.linspace(1.62, 2.6, k(5))])
    y0, y1 = yc - 0.020, yc + 0.014
    m.met(E, np.vstack([np.stack([g[:, 0], np.full(len(g), y), g[:, 2] - z], -1) for y, z in ((y1, 0), (y0 + 0.004, 0), (y0, 0.004), (y0, 0.028))]), [[j * len(g) + i, j * len(g) + i + 1, (j + 1) * len(g) + i + 1, (j + 1) * len(g) + i] for j in range(3) for i in range(len(g) - 1)])
    am = math.radians(-28)
    for y, sg in ((-0.062, 1), (0.062, -1)):
        d = sg * np.array([math.cos(am), 0, math.sin(am)])
        p = bp + d * 0.165 + [0, y, 0]
        m.tube(N, [bp + [0, y, 0] - d * 0.012, p + d * 0.010], 0.0075, 8, plat=0.8)
        o = np.sign(y)
        m.tube(N, [p, p + [0, o * 0.095, 0]], 0.005, 6)
        for x in (-0.030, 0.030):
            m.bloc("pneu", p + [x, o * 0.053, 0], (0.022, 0.078, 0.019))
        if fin:
            for yy in (0.016, 0.092):
                m.bloc(N, p + [0, o * yy, 0], (0.080, 0.003, 0.016))
    # Selle de cuir, ressorts à boudin, sacoche à outils
    t = selle + s * (0.105 if not dame else 0.12)
    m.tube(N, [selle, t + [0, 0, -0.012]], 0.0125, 10)
    sx = np.linspace(0, 1, k(20) + 1) ** 1.25
    X = t + np.stack([0.155 - 0.285 * sx, 0 * sx, 0.048 - 0.018 * np.sin(np.pi * sx) + 0.020 * sx ** 3 - 0.034 * np.clip(1 - sx / 0.09, 0, 1) ** 2], -1)
    la = np.interp(sx, [0, 0.06, 0.25, 0.5, 0.72, 0.9, 1], [0.006, 0.020, 0.028, 0.050, 0.092, 0.100, 0.080])
    w = np.linspace(-1, 1, max(5, k(16) + 1))
    P = np.stack([X + np.stack([-0.012 * np.abs(v) ** 2 * (sx > 0.95), la * math.sin(v * 1.45), -(0.030 + 0.022 * (1 - sx)) * (1 - math.cos(v * 1.45))], -1) for v in w], 1)
    nw = len(w)
    P = np.vstack([P.reshape(-1, 3), P.reshape(-1, 3) - [0, 0, 0.004]])
    h = (len(sx)) * nw
    F = [[i * nw + j, i * nw + j + 1, (i + 1) * nw + j + 1, (i + 1) * nw + j] for i in range(len(sx) - 1) for j in range(nw - 1)]
    tr_ = [(i * nw, (i + 1) * nw) for i in range(len(sx) - 1)] + [(i * nw + nw - 1, (i + 1) * nw + nw - 1) for i in range(len(sx) - 1)] + [(j, j + 1) for j in range(nw - 1)] + [((len(sx) - 1) * nw + j, (len(sx) - 1) * nw + j + 1) for j in range(nw - 1)]
    m.met("cuir", P, F + [[i + h for i in x[::-1]] for x in F] + [[a_, b_, b_ + h, a_ + h] for a_, b_ in tr_])
    for y in (1, -1):
        m.tube(N, courbe([t + [0.135, y * 0.008, 0.028], t + [0.04, y * 0.022, 0.0], t + [-0.05, y * 0.038, -0.012], t + [-0.098, y * 0.062, -0.012]], 5), 0.0035, 6)
        a = np.linspace(0, 5 * 2 * np.pi, 5 * k(12))
        if fin or q > 0.4:
            m.tube(N, t + np.stack([-0.098 + 0.015 * np.cos(a), y * 0.062 + 0.015 * np.sin(a), -0.012 + 0.052 * a / a[-1]], -1), 0.0025, 5)
    m.tube(N, [t + [-0.012, -0.03, -0.008], t + [-0.012, 0.03, -0.008]], 0.010, 8)
    if not dame:
        c = t + [-0.150, 0, -0.022]
        a = np.linspace(0, 2 * np.pi, k(16), endpoint=False)
        pr = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.6 * 0.024, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.6 * 0.032], -1)
        n = len(a)
        P = np.vstack([np.stack([c[0] + pr[:, 0] * e_, np.full(n, y), c[2] + pr[:, 1] * e_], -1) for y, e_ in ((-0.075, 0.8), (-0.07, 1), (0.07, 1), (0.075, 0.8))])
        m.met("cuir", P, [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(3) for j in range(n)] + [list(range(n))[::-1], [3 * n + j for j in range(n)]])
        m.tube(E, [bp + s * 0.10 + [0.030, 0, 0], bp + s * 0.42 + [0.030, 0, 0]], 0.0105, 10)  # pompe
    else:  # porte-bagages
        z = 0.352 + 0.405
        for y in (0.055, 0.0, -0.055):
            m.tube(E, [[-0.40, y, z], [-0.72, y, z]], 0.004, 6)
        for x in (-0.40, -0.56, -0.72):
            m.tube(E, [[x, -0.058, z], [x, 0.058, z]], 0.004, 6)
        for y in (1, -1):
            m.tube(E, [ar + [0, y * 0.060, 0.01], [-0.66, y * 0.057, z]], 0.0045, 6)
    # Frein arrière : tringle le long du tube oblique, étrier sous la jante
    v0, v1 = bas + [0.0, 0.022, -0.045], bp + [0.03, 0.026, 0.050]
    m.tube(N, [v0, v1], 0.0028, 6)
    m.tube(N, [v1, bp + [-0.03, 0.026, 0.040], tr + [0.055, 0.012, -0.06]], 0.0028, 6)
    etrier(ar, 1.05, tr + np.array([0.07, 0, -0.012]))
    if avant:  # triporteur : la caisse et ses deux roues remplacent la fourche
        avant(m, E, N, bas, haut, garde)
        return m
    # Avant : tourne autour de l'axe de direction
    ca, sa = math.cos(braque), math.sin(braque)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    Rb = np.eye(3) + sa * K + (1 - ca) * K @ K
    m.T = lambda P: (P - bas) @ Rb.T + bas
    for y in (1, -1):
        m.tube(E, courbe([bas + [0, y * 0.046, 0] - u * 0.012, bas * 0.55 + (pied + u * 0.12) * 0.45 + [0, y * 0.049, 0], pied + u * 0.12 + f * 0.006 + [0, y * 0.052, 0], av + u * 0.03 - f * 0.018 + [0, y * 0.054, 0], av + [0, y * 0.055, 0]], 5), np.interp(np.linspace(0, 1, 21), [0, 0.4, 1], [0.0125, 0.0115, 0.0068]), 10)
    m.tube(E, [bas + [0, -0.056, 0] - u * 0.012, bas + [0, 0.056, 0] - u * 0.012], 0.0155, 10)
    rouage(m, av, r, jante)
    garde(av, math.radians(-105), math.radians(34))
    haubans(av, math.radians(-84), 0.056)
    # Guidon relevé, poignées, leviers et tringles
    g0 = haut + u * 0.085
    m.tube(N, [haut, g0], 0.0112, 10)
    bras = lambda y: courbe([g0 + [0, y * 0.0, 0], g0 + [0.040, y * 0.050, 0.004], g0 + [0.052, y * 0.150, 0.022], g0 + [0.0, y * 0.245, 0.042], g0 + [-0.090, y * 0.275, 0.034], g0 + [-0.205, y * 0.285, 0.016]], 7)  # noqa: E731
    for y in (1, -1):
        B = bras(y)
        m.tube(N, B, 0.0111, 10)
        m.tube("pneu", B[-9:] + [[0, 0, 0]], [0.0145, 0.0155, 0.0150, 0.0158, 0.0152, 0.0158, 0.0152, 0.0160, 0.0140], 12)
        G = B[3:-3] + [0.0, 0, -0.030]  # levier et tringle sous le cintre
        G[-9:, 2] -= 0.006
        G[0] = g0 + [0.052, y * 0.012, -0.030]
        m.tube(N, G, 0.0035, 6)
        for i in (7, 17):
            m.tube(N, [B[i], B[i] + [0, 0, -0.032]], 0.0045, 6)
    cr = av + 0.300 * np.array([0, 0, 1.0])
    h0, h1 = g0 + np.array([0.052, 0, -0.030]), bas + f * 0.050 + u * 0.02
    m.tube(N, [h0 + [0, -0.013, 0], h0 + [0, 0.013, 0]], 0.0045, 6)
    m.tube(N, [h0, h1], 0.0034, 6)
    etrier(av, math.radians(-13), h1)
    # Phare et sonnette
    c = haut + f * 0.105 + u * 0.005
    ax = np.array([1.0, 0, 0])
    m.tube(N, [haut + f * 0.018, c - ax * 0.03], 0.005, 6)
    m.tube(E, c + np.array([[-0.052], [-0.046], [-0.030], [0.0], [0.024], [0.030]]) * ax, [0.006, 0.018, 0.031, 0.041, 0.043, 0.043], 18)
    m.tube(N, c + np.array([[0.028], [0.036]]) * ax, [0.0455, 0.0435], 18)
    m.tube("glace_blanche", c + np.array([[0.036], [0.041]]) * ax, [0.040, 0.012], 18)
    if fin:
        p = bras(-1)[10] + [0, 0, 0.012]
        m.tour(N, [(0.024, 0), (0.0245, 0.006), (0.020, 0.015), (0.010, 0.0205), (0.001, 0.022)], 18, p, axe=2)
    m.T = None
    return m.objet(nom)


DEC = 0.1125  # milieu des essieux du triporteur dans le repère du cadre


def triporteur(nom, q):
    """Triporteur de livraison : arrière de vélo, caisse de bois peint entre deux roues avant. Caisse sans roue."""
    X0, X1, Y, Z0, Z1, xe, ye = 0.415, 1.165, 0.315, 0.47, 0.955, 0.80, 0.405
    P = "peinture_auto_vert"

    def avant(m, E, N, bas, haut, garde):
        fin = m.q > 0.5
        n = 4 if m.q > 0.4 else 1
        h = (Z1 - Z0) / n
        jeu = 0.005 if n > 1 else 0
        for i in range(n):  # planches horizontales, joints creux
            z = Z0 + h * (i + 0.5)
            for y in (1, -1):
                m.bloc(P, [(X0 + X1) / 2, y * Y, z], (X1 - X0, 0.018, h - jeu))
            for x in (X0, X1):
                m.bloc(P, [x, 0, z], (0.018, 2 * Y, h - jeu))
        if n > 1:
            m.bloc("dessous", [(X0 + X1) / 2, 0, (Z0 + Z1) / 2], (X1 - X0 - 0.022, 2 * Y - 0.022, Z1 - Z0 - 0.01))
        m.bloc("bois", [(X0 + X1) / 2, 0, Z0 - 0.012], (X1 - X0 + 0.03, 2 * Y + 0.03, 0.024))
        a = math.radians(-3.5)  # couvercle en pente vers l'avant, cornière tout autour
        R = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        c = np.array([(X0 + X1) / 2, 0, Z1 + 0.018])
        m.met(P, [[X0, y, Z1 - 0.01] for y in (-Y, Y)] + [[X0, y, Z1 + 0.036] for y in (Y, -Y)], [[0, 1, 2, 3]])
        for y in (1, -1):
            m.met(P, [[X0, y * Y, Z1 - 0.01], [X1, y * Y, Z1 - 0.01], [X0, y * Y, Z1 + 0.036]], [[0, 1, 2]])
        m.bloc(P, c + [0, 0, 0.004], (X1 - X0 + 0.05, 2 * Y + 0.05, 0.020), R)
        m.bloc(E, c + [0, 0, -0.009], (X1 - X0 + 0.056, 2 * Y + 0.056, 0.012), R)
        for x in (X0, X1):  # cornières d'angle et ceinture
            for y in (1, -1):
                s = 1 if x > 0.8 else -1
                m.bloc(E, [x + s * 0.0105, y * (Y - 0.012), (Z0 + Z1) / 2], (0.003, 0.042, Z1 - Z0))
                m.bloc(E, [x - s * 0.012, y * (Y + 0.0105), (Z0 + Z1) / 2], (0.042, 0.003, Z1 - Z0))
        if fin:
            for y in (0.17, -0.17):  # pentures et moraillon
                m.bloc(E, c + R @ np.array([-0.27, y, 0.0155]), (0.20, 0.028, 0.004), R)
            m.bloc(N, [X1 + 0.012, 0, Z1 - 0.03], (0.006, 0.035, 0.075))
            m.tube(N, courbe([[X1 + 0.016, -0.014, Z1 - 0.045], [X1 + 0.022, -0.012, Z1 - 0.075], [X1 + 0.022, 0.012, Z1 - 0.075], [X1 + 0.016, 0.014, Z1 - 0.045]], 4), 0.003, 6)
        # Essieu coudé sous la caisse, deux ressorts à lames, garde-boue
        ax = np.array([xe, 0, 0.352])
        m.tube(E, courbe([ax + [0, -ye, 0], ax + [0, -ye + 0.055, 0], ax + [0, -Y + 0.03, -0.045], ax + [0, 0, -0.05], ax + [0, Y - 0.03, -0.045], ax + [0, ye - 0.055, 0], ax + [0, ye, 0]], 4), 0.0125, 10)
        for y in (0.235, -0.235):
            for i in range(3 if fin else 1):
                l = 0.27 - 0.07 * i
                m.tube(E, courbe([[xe - l, y, Z0 - 0.03 - 0.012 * i - 0.075 * (1 - (l / 0.27) ** 2)], [xe, y, Z0 - 0.105 - 0.009 * i], [xe + l, y, Z0 - 0.03 - 0.012 * i - 0.075 * (1 - (l / 0.27) ** 2)]], 5), 0.014, 6, plat=0.3)
            m.bloc(E, [xe, y, 0.333], (0.05, 0.045, 0.06))
        for y in (ye, -ye):
            garde(np.array([xe, y, 0.352]), math.radians(-75), math.radians(48))
            for t in (-62, 36):
                t = math.radians(t)
                m.tube(E, [[xe + 0.372 * math.sin(t), y, 0.352 + 0.372 * math.cos(t)], [xe + 0.372 * math.sin(t) * 0.9, math.copysign(Y, y), 0.352 + 0.372 * math.cos(t) - 0.01]], 0.005, 6)
        # Pivot : la colonne descend sur une traverse liée à l'essieu
        p = np.array([bas[0] + 0.03, 0, 0.36])
        m.tube(E, [bas, p], 0.016, 10)
        for y in (0.20, -0.20):
            m.tube(E, [p, [xe, y, 0.318]], 0.0125, 8)
            m.tube(E, [p + [0, 0, 0.02], [X0 + 0.03, y, Z0 - 0.02]], 0.010, 8)
        # Guidon : arceau fixé à l'arrière de la caisse, poignées
        z = Z1 + 0.095
        G = courbe([[X0 - 0.005, -0.265, Z1 - 0.15], [X0 - 0.055, -0.285, Z1 - 0.02], [X0 - 0.13, -0.285, z - 0.015], [X0 - 0.20, -0.255, z], [X0 - 0.215, -0.16, z], [X0 - 0.215, 0, z], [X0 - 0.215, 0.16, z], [X0 - 0.20, 0.255, z], [X0 - 0.13, 0.285, z - 0.015], [X0 - 0.055, 0.285, Z1 - 0.02], [X0 - 0.005, 0.265, Z1 - 0.15]], 5 if fin else 3)
        m.tube(N, G, 0.0115, 10)
        for y in (1, -1):
            m.tube("bois", [[X0 - 0.2165, y * 0.07, z], [X0 - 0.2165, y * 0.12, z], [X0 - 0.2165, y * 0.19, z]], [0.0145, 0.017, 0.0145], 10)
            for zz in (Z1 - 0.15, Z1 - 0.06):
                m.bloc(E, [X0 - 0.012, y * 0.266, zz], (0.012, 0.045, 0.030))
        m.tube(N, [[X0 - 0.21, -0.055, z - 0.03], [X0 - 0.215, -0.24, z - 0.032]], 0.0035, 6)
        # Lanterne à l'angle de la caisse
        o = np.array([X1 - 0.10, Y + 0.075, Z1 - 0.12])
        m.tube(E, o + np.array([[-0.05, 0, 0], [-0.042, 0, 0], [0.0, 0, 0], [0.03, 0, 0]]), [0.012, 0.03, 0.04, 0.04], 14)
        m.tube("glace_blanche", o + np.array([[0.03, 0, 0], [0.036, 0, 0]]), [0.036, 0.012], 14)
        m.tube(E, [o + [-0.01, 0, 0], [X1 - 0.11, Y, Z1 - 0.12]], 0.006, 6)
    m = velo32(nom, False, q, 0.0, avant)
    for A in m.M.values():
        for p in A[0]:
            p[0] -= DEC
    return m.objet(nom)


def seau32(nom, q):
    """Seau en tôle galvanisée : bord roulé, deux moulures, pied, anse."""
    m = Pieces(q)
    t = np.linspace(0, 2 * np.pi, 7)[:-1]
    ex = [(0.101, 0.0), (0.103, 0.012), (0.103, 0.022), (0.1055, 0.028), (0.119, 0.13), (0.1225, 0.134), (0.1225, 0.140), (0.1205, 0.144), (0.140, 0.268)]
    ro = [(0.1435 + 0.0045 * math.cos(a), 0.272 + 0.0045 * math.sin(a)) for a in np.linspace(-2.2, 2.6, 6)]
    m.tour("zinc", ex + ro + [(0.1375, 0.266), (0.1045, 0.026), (0.0, 0.024)], 44, axe=2)
    for y in (1, -1):
        m.bloc("zinc", [0, y * 0.1395, 0.245], (0.045, 0.006, 0.036))
    a = np.linspace(0, np.pi, 24)
    an = math.radians(74)  # anse rabattue
    P = np.stack([0.151 * np.sin(a), 0.147 * np.cos(a), 0 * a], -1)
    P = np.stack([P[:, 0] * math.sin(an), P[:, 1], 0.250 + P[:, 0] * math.cos(an) * 0.35 + 0.02 * np.sin(a)], -1)
    m.tube("nickel", P, 0.0033, 8)
    return m.objet(nom, 35)


# ------------------------------------------------------------------ niveaux

def reduit(o, k, cible):
    """Niveau allégé d'un modèle texturé : chaque matière réduite à part, UV gardées."""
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
    n = [len(q.data.polygons) for q in L]
    for q, a in zip(L, n):
        m = q.data.materials[q.data.polygons[0].material_index].name
        if q.data.has_custom_normals:
            C.view_layer.objects.active = q
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        met(q, m)
        q.data.polygons.foreach_set("material_index", [0] * a)
        V.allege(q, max(12, int(cible * a / sum(n))), 1e-3 * k)
        V.lisse(q, 45)
    r = V.joint(L, f"{o.name}_lod{k}")
    r.data.validate(clean_customdata=False)
    print(f"{r.name} : {len(r.data.polygons)} triangles", flush=True)
    return r


Q = (0.62, 0.4, 0.18)
VELOS = {"velo_homme": (False, 0.20), "velo_dame32": (True, -0.16)}
TIERS32 = dict(berline=berline, pv4=pv4, fourgon32=fourgon32, camionnette=camionnette, charrette=charrette, caisse=caisse)
MODELES = [*TIERS32, *VELOS, "seau", "triporteur"]
AUTOS = ("berline", "pv4", "fourgon32")
PROCHE = dict(berline=13500, pv4=15000, fourgon32=14000)  # triangles du niveau proche
CIBLES = dict(berline=(4600, 1500), roue_berline=(700, 200), pv4=(4600, 1500), roue_pv4=(700, 200), fourgon32=(4600, 1500), roue_fourgon32=(700, 200), roue_fourgon32_ar=(800, 240), camionnette=(4000, 1300), charrette=(2400, 1000), caisse=(130, 60))
DIST = dict(auto=(0, 18, 38, 1000), roue=(0, 18, 38, 1000), camionnette=(0, 15, 32, 1000), charrette=(0, 11, 26, 1000), velo=(0, 7, 17, 1000), petit=(0, 8, 18, 1000))


def genre(nom):
    return "velo" if nom in ("triporteur", "roue_triporteur") else "auto" if nom in AUTOS else "roue" if nom.startswith("roue") else "velo" if nom.startswith("velo") else nom if nom in DIST else "petit"


# ------------------------------------------------------------------ poses

def arbre(noms, prefixe=None):
    """Arbre de rayons des GLB voisins, puis retrait des objets."""
    P, F = [], []
    for n in noms:
        if not (DIR / n).exists():
            continue
        avant = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(DIR / n))
        C.view_layer.update()
        for o in [o for o in bpy.data.objects if o not in avant]:
            if o.type == "MESH" and (not prefixe or o.name.startswith(prefixe)):
                b = len(P)
                P += [o.matrix_world @ v.co for v in o.data.vertices]
                F += [tuple(b + i for i in p.vertices) for p in o.data.polygons]
            bpy.data.objects.remove(o)
    for m in list(bpy.data.materials):
        if m.users == 0:
            bpy.data.materials.remove(m)
    return BVHTree.FromPolygons(P, F)


def poses(brut, info, nuages, sol, murs, sortie):
    g, b = V.lit(brut)
    M = {m["name"]: i for i, m in enumerate(g["meshes"])}
    noeuds, ecart = [], 0.0

    def z(x, y):
        p = sol.ray_cast(Vector((x, y, 9)), Vector((0, 0, -1)))[0]
        return p.z if p else 3.0

    def pose(nom, R, t):
        q, t = V.gltf_trs(R, t)
        D = DIST[genre(nom)]
        for k in range(3):
            noeuds.append(dict(name=f"{nom}_{len(noeuds):03d}_lod{k}", mesh=M[nom + (f"_lod{k}" if k else "")], rotation=q, translation=t, extras=dict(lod=k, min=D[k], max=D[k + 1])))

    for v in json.loads(POSE.read_text())["vehicules"]:
        nom = v["modele"]
        if nom not in M:
            print("ABSENT :", v["modele"])
            continue
        f, l = V.axes(v["cap"])
        N = nuages[nom]
        if nom.startswith("velo"):  # roues au sol, penché jusqu'à toucher le mur du côté donné
            cote, t = v["cote"], math.radians(v.get("penche", 7))
            W = np.array([[1, 0, 0], [0, math.cos(t), cote * math.sin(t)], [0, -cote * math.sin(t), math.cos(t)]])
            R = np.stack([f, l, [0, 0, 1]], -1) @ W
            n, o = l * cote, np.array([*v["xy"], 0.0])
            bas = N[N[:, 2] < 0.05]
            for _ in range(3):
                h = np.array([z(*p[:2]) for p in bas @ R.T + o])
                av = bas[:, 0] > 0
                d = [(h[c] - (bas[c] @ R.T)[:, 2]).max() for c in (av, ~av)]
                pente = (d[0] - d[1]) / 1.15
                S = V.cadre(f, l, [pente, 0, 0])
                R = S @ W
                o[2] = max(h - (bas @ R.T)[:, 2]) - 0.004
                E = N[::7] @ R.T + o
                r = [murs.ray_cast(Vector(p - n * 0.5), Vector(n))[3] for p in E]
                j = min(x for x in r if x) - 0.5
                o += n * (j - 0.004)
            pose(nom, R, o)
            print(f"{nom:12s} {o.round(2)} mur atteint, déplacé de {math.dist(o[:2], v['xy']):.2f} m")
            continue
        I = info.get(nom)
        if I:
            K = V.appuis(I)
        elif nom == "camionnette":
            K = [(x, y) for x in I_CAM[0] for y in I_CAM[1]]
        else:
            B = N[N[:, 2] < 0.03]
            K = [(x, y) for x in (B[:, 0].min(), B[:, 0].max()) for y in (B[:, 1].min(), B[:, 1].max())]
        A = np.array([[x, y, 1] for x, y, *_ in K])
        c = np.array([*v["xy"], v.get("sur", 0.0)])
        H = np.array([z(*(c + f * x + l * y)[:2]) for x, y, *_ in K])
        s = np.linalg.lstsq(A, H, rcond=None)[0]
        res = np.abs(A @ s - H).max()
        R, o = V.cadre(f, l, s), np.array([c[0], c[1], s[2] + c[2] - (0 if I else 0.004)])
        pose(nom, R, o)
        for (x, y, roue, rayon), h in zip(K if I else (), H):  # suspension : chaque roue au sol
            t = math.radians(v.get("braquage", 0) if x > 0 else 0) + (0 if y >= 0 else math.pi)
            p = o + R @ np.array([x, y, rayon])
            for _ in range(3):
                p[2] = z(p[0], p[1]) + rayon * R[2, 2] - 0.003
            pose(roue, R @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]), p)
        ecart = max(ecart, res)
        print(f"{nom:12s} {v['xy']} sol {H.round(3)} écart au plan {res * 1000:.0f} mm")
    print(f"écart maximal au plan du sol : {ecart * 1000:.0f} mm")
    g["nodes"], g["scenes"], g["scene"] = noeuds, [dict(name="vehicules", nodes=list(range(len(noeuds))))], 0
    use = sorted({n["mesh"] for n in noeuds})
    g["meshes"] = [g["meshes"][i] for i in use]
    for n in noeuds:
        n["mesh"] = use.index(n["mesh"])
    V.menage(g, b, sortie)


# Modèles roulants livrés : teintes possibles (supposées), genre, assise du conducteur (x, y, z approché)
ROULANTS = dict(berline=(("bordeaux", "noir", "bleu_nuit", "vert", "gris"), "berline", (-0.15, 0.32, 0.75)), pv4=(("bleu_nuit", "noir", "vert", "bordeaux", "gris"), "petite berline", (0.05, 0.27, 0.75)),
                fourgon32=(("vert", "noir", "gris", "bleu_nuit", "bordeaux"), "fourgon de livraison", (0.05, 0.25, 0.85)), triporteur=(("vert", "noir", "gris", "bleu_nuit", "bordeaux"), "triporteur", (-0.48, 0.0, 0.94)))
I_CAM = [(1.55, -1.75), (0.72, -0.72)]  # appuis des roues de la camionnette, relevés sur le maillage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", nargs="*", default=MODELES)
    p.add_argument("--essai", help="dossier : écrit chaque modèle seul, avec ses niveaux")
    p.add_argument("--livraison", action="store_true", help="écrit aussi chaque modèle roulant dans build/livraison/vehicules")
    q = p.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sol, murs = (None, None) if q.essai else (arbre(["sol.glb"], ("sol_", "bordure")), arbre(["f1.glb", "f2.glb", "f3.glb"]))
    matieres()
    info, garde = {}, []
    for n in q.modeles:
        if n in TIERS32:
            v, w, I = TIERS32[n]()
            if I:
                info[n] = dict(I, roue=w.name)
            for o in [v] + ([w] if w else []) + ([bpy.data.objects[I["roue_ar"]]] if I and "roue_ar" in I else []):
                garde += [o] + [(V.niveau if n in AUTOS else reduit)(o, k + 1, c) for k, c in enumerate(CIBLES[o.name])]
                if o.name in PROCHE:
                    garde[garde.index(o)] = V.proche(o, PROCHE[o.name])
            if n == "camionnette":
                P = pts(v)
                P = P[P[:, 2] < 0.04]
                for s in (P[:, 0] > 0, P[:, 0] < 0):
                    print("   appui", P[s].min(0).round(2), P[s].max(0).round(2))
                I_CAM[0] = [float((P[s, 0].min() + P[s, 0].max()) / 2) for s in (P[:, 0] > 0, P[:, 0] < 0)]
        elif n == "triporteur":
            info[n] = dict(essieu=(0.80 - DEC, -0.575 - DEC), voie=0.405, voie_ar=0.0, rayon=0.352, roue="roue_triporteur", teinte_ppale="vert", fige=True)
            for k, f in enumerate(Q):
                s = f"_lod{k}" if k else ""
                garde.append(triporteur(n + s, f))
                m = Pieces(f)
                rouage(m, np.zeros(3), jante="peinture_auto_noir")
                garde.append(m.objet("roue_" + n + s))
        else:
            for k, f in enumerate(Q):
                nom = n + (f"_lod{k}" if k else "")
                garde.append(velo32(nom, VELOS[n][0], f, VELOS[n][1]) if n in VELOS else seau32(nom, f))
    V.ote([o for o in bpy.data.objects if o not in garde])
    V.finit(info)
    if q.livraison:
        for n in info:
            t, g, info[n]["siege"] = ROULANTS[n]
            V.livre("1932", n, info[n], t, g)
    ex = dict(export_yup=True, export_image_format="JPEG", export_image_quality=92, export_tangents=False, export_extras=False, export_animations=False)
    if q.essai:
        for o in garde:
            L = [o]
            if o.name in info:
                I = info[o.name]
                for x, y, n, r in V.appuis(I):
                    w = bpy.data.objects[n].copy()
                    w.matrix_world = Matrix.Translation((x, y, r)) @ Matrix.Rotation(0 if y >= 0 else math.pi, 4, "Z")
                    C.scene.collection.objects.link(w)
                    L.append(w)
            bpy.ops.object.select_all(action="DESELECT")
            for w in L:
                w.select_set(True)
            bpy.ops.export_scene.gltf(filepath=str(Path(q.essai) / f"{o.name}.glb"), use_selection=True, **ex)
        return
    nuages = {o.name: pts(o).astype(float) for o in garde}
    brut = V.TMP / "brut.glb"
    bpy.ops.export_scene.gltf(filepath=str(brut), **ex)
    poses(brut, info, nuages, sol, murs, DIR / "vehicules.glb")


if __name__ == "__main__":
    main()
