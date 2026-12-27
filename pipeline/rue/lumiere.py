"""Lumière cuite du tronçon témoin : UV1, cartes d'irradiance par lot, sondes en volume, ciels.

    PYTHONPATH=pipeline python pipeline/rue/lumiere.py [--vite] [--entree build/rue] [--sortie build/rue/lumiere] [--fils 4] [--ech 32]

Lit tous les GLB de l'entrée et écrit dans la sortie :
  <lot>.glb                    mêmes matières, nœuds uniques fondus par matière, UV1 (u < 0 : lire les sondes et non la carte)
  <lot>_{couvert,soleil}.webp    irradiance / pi, ciel et rebonds, soleil direct exclu, codée racine(v / echelle)
  sondes_{couvert,soleil}.webp   même grandeur dans l'air, six directions par point (véhicules, plantes, menus objets)
  ciel_{couvert,soleil}.webp     ciel, colonne = azimut depuis le nord vers l'est, codé de même
  masses.bin                   bâtiments alentour, pour l'ombre du soleil
  lumiere.json                 échelles, volume des sondes, soleil, boîtes de reflets
Unité : 1 = sol horizontal dégagé sous le ciel seul.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ROOT, WORK  # noqa: E402

CALQUE = re.compile("decalque|feuilles_mortes")
RESERVE = re.compile(r"^(verre|peinture_auto|feuillage|emissif)")
CIEL = "ciel_"  # matières des toits et des cours : montrées en vue du ciel seulement, ni cuites ni heurtées
VOLUME = ("vehicules", "vegetation")  # lots éclairés par les sondes seules
DENSITE = dict(f1=48, f2=48, f3=48, sol=38, decor=16)  # texels par mètre à moins de 8 m de la marche
MARCHE = np.array([(48.0, 150.0, 3.7), (66.0, 92.0, 3.7)])  # axe de la marche, à hauteur d'œil
MARGE = 2
# Le ciel du soleil est celui, physique, de Blender, sans nuage ; le disque est à part, en temps réel dans la page.
CIELS = dict(couvert="overcast_soil_puresky", soleil="physique")
CIEL_ECHELLE = 6.0
OMBRE = 0.7  # saturation gardée du ciel bleu pour la cuisson : les ombres à ciel ouvert étaient trop bleues
# Après-midi de mai ou de fin juillet à Strasbourg. couleur et force (éclairement de face / pi) : mesurées sur le ciel physique par ciels().
SOLEIL = dict(az=255.0, el=38.0)
BATI = {"f1": ["2B813064"], "f2": ["2B813072"], "f3": ["2B813066"], "decor": ["2B813333", "2B813075", "2B813069", "2B812808", "2B812800"]}


def annee_de(entree):
    """Année d'un dossier de lots : `rue-1932` -> 1932, `rue` -> None (aujourd'hui)."""
    m = re.fullmatch(r"rue-(\d{4})", Path(entree).resolve().name)
    return int(m[1]) if m else None


def batis(annee=None, rayon=130):
    """Bâtiments debout cette année-là autour de la rue : [(identifiant, emprise, bas, faîte)]."""
    import geopandas as gpd
    from shapely.geometry import MultiPoint, Point, Polygon

    centre = Point(60, 120)
    d = gpd.read_file(WORK / "buildings.gpkg")
    d = d[d.distance(centre) < rayon]
    if annee is None:
        return list(zip(d.id, d.geometry, d.zmin, d.zmax))
    import importlib.util

    sys.path.append(str(ROOT / "blender"))
    m = importlib.util.spec_from_file_location("assemble_v1", ROOT / "pipeline" / "assemble.py")
    A = importlib.util.module_from_spec(m)
    m.loader.exec_module(A)
    par, R = {i: (g, a, b) for i, g, a, b in zip(d.id, d.geometry, d.zmin, d.zmax)}, []
    for b in sorted(d.block.dropna().unique()):
        for i, _, e in A.present(b, annee):
            v = e["mass"]
            if v["type"] == "lod2":
                if (i := v.get("of", i)) in par:
                    R.append((i, *par[i]))
                continue
            P = np.array([p for f in v.get("faces", []) for p in f["pts"]], "f8")
            g = Polygon(v["footprint"]).buffer(0) if v.get("footprint") else MultiPoint(P[:, :2]).convex_hull
            haut = v.get("ridge") or (P[:, 2].max() if len(P) else v["eaves"] + 3)
            if v.get("eaves"):  # le volume simple, à 86 % de la hauteur, reste sous le milieu du toit
                haut = min(haut, v["ground"] + ((v["eaves"] + haut) / 2 - v["ground"]) / 0.86)
            if g.distance(centre) < rayon:
                R.append((i, g, v["ground"], haut))
    return R


def tenus(B, lots, pieces, annee):
    """{bâtiment: lot qui dessine ses murs}. Connu d'avance aujourd'hui ; sinon le lot dont les murs longent le plus son emprise."""
    if annee is None:
        return {i: l for l in lots for i in BATI.get(l, [])}
    from scipy.spatial import cKDTree

    arbres = {}
    for l in lots:
        t = pieces.get(l)
        if l in VOLUME or l == "sol" or t is None or not len(t):
            continue
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        t = t[np.abs(n[:, 2]) < 0.3 * np.linalg.norm(n, axis=1)]
        w = np.random.default_rng(1).dirichlet((1, 1, 1), 12)
        q = np.concatenate([t[..., :2].reshape(-1, 2), np.einsum("kj,njd->nkd", w, t[..., :2]).reshape(-1, 2)])
        if len(q):
            arbres[l] = cKDTree(q)
    R = {}
    for i, g, *_ in B:
        c = g.boundary
        q = np.array([c.interpolate(k).coords[0][:2] for k in np.arange(0, c.length, 0.5)])
        n = {l: int((a.query(q, distance_upper_bound=0.8)[0] < 0.8).sum()) for l, a in arbres.items()}
        if n and max(n.values()) > 0:
            R[i] = max(n, key=n.get)
    return R


# ---------------------------------------------------------------- GLB

TYPES = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
COMP = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)


class Glb:
    """Lecture d'un GLB simple (sans compression), en tableaux numpy."""

    def __init__(self, path):
        b = Path(path).read_bytes()
        assert b[:4] == b"glTF", f"{path} : pas un GLB"
        n = struct.unpack("<I", b[12:16])[0]
        self.g = json.loads(b[20:20 + n])
        self.bin = b[28 + n:]
        for k in ("nodes", "meshes", "materials", "textures", "images", "samplers"):
            self.g.setdefault(k, [])

        def jeu(o):  # jeu d'UV -1, écrit par certains exports : lu comme le premier
            for v in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
                if isinstance(v, dict) and v.get("texCoord", 0) not in (0, 1):
                    v["texCoord"] = 0
                jeu(v)

        jeu(self.g["materials"])

    def view(self, i):
        v = self.g["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return self.bin[o:o + v["byteLength"]]

    def acc(self, i):
        a = self.g["accessors"][i]
        t, k, v = np.dtype("<" + TYPES[a["componentType"]]), COMP[a["type"]], self.g["bufferViews"][a["bufferView"]]
        o, s = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or t.itemsize * k
        r = np.ndarray((a["count"], k), t, self.bin, o, (s, t.itemsize)).copy()
        if a.get("normalized"):
            r = np.maximum(r.astype("f4") / np.iinfo(t).max, -1)
        return r[:, 0] if k == 1 else r

    def noeuds(self):
        """(nœud, matrice monde) de chaque nœud qui porte un maillage."""
        def local(n):
            if "matrix" in n:
                return np.array(n["matrix"], "f8").reshape(4, 4).T
            M = np.eye(4)
            x, y, z, w = n.get("rotation", (0, 0, 0, 1))
            M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * n.get("scale", (1, 1, 1))
            M[:3, 3] = n.get("translation", (0, 0, 0))
            return M

        out, pile = [], [(i, np.eye(4)) for i in self.g["scenes"][self.g.get("scene", 0)]["nodes"]]
        while pile:
            i, M = pile.pop()
            n = self.g["nodes"][i]
            M = M @ local(n)
            if "mesh" in n:
                out.append((n, M))
            pile += [(c, M) for c in n.get("children", [])]
        return out

    def matiere(self, prim):
        m = prim.get("material")
        return self.g["materials"][m] if m is not None else {"name": "sans"}


class Ecrit:
    """Écriture d'un GLB qui reprend telles quelles les matières et les images d'une source."""

    def __init__(self, src: Glb | None = None):
        self.bin, self.views, self.acc, self.meshes, self.nodes, self.ext = bytearray(), [], [], [], [], set()
        self.src = src.g if src else {}
        self.images = []
        for im in self.src.get("images", []):
            self.images.append({**{k: v for k, v in im.items() if k != "bufferView"}, "bufferView": self.vue(src.view(im["bufferView"]))})

    def vue(self, data, target=None):
        self.bin += b"\0" * (-len(self.bin) % 4)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v["target"] = target
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, a, target, minmax=False):
        a = np.ascontiguousarray(a)
        d = dict(bufferView=self.vue(a.tobytes(), target), componentType={v: k for k, v in TYPES.items()}[a.dtype.str[1:]], count=len(a),
                 type="SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}")
        if minmax:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.acc.append(d)
        return len(self.acc) - 1

    def prim(self, P, N, UV=None, UV1=None, C=None, mat=None):
        """Triangles non indexés (K, 3, n) -> primitive soudée."""
        cols = [np.asarray(P, "f4").reshape(-1, 3), np.asarray(N, "f4").reshape(-1, 3)]
        noms = ["POSITION", "NORMAL"]
        for nom, a in (("TEXCOORD_0", UV), ("TEXCOORD_1", UV1), ("COLOR_0", C)):
            if a is not None:
                cols.append(np.asarray(a, "f4").reshape(len(cols[0]), -1))
                noms.append(nom)
        key = np.ascontiguousarray(np.concatenate(cols, 1) + 0.0).view(np.dtype((np.void, 4 * sum(c.shape[1] for c in cols)))).ravel()
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        at = {k: self.accessor(c[first], 34962, k == "POSITION") for k, c in zip(noms, cols)}
        d = dict(attributes=at, indices=self.accessor(inv.ravel().astype("u4" if len(first) > 65535 else "u2"), 34963))
        if mat is not None:
            d["material"] = mat
        return d

    def maillage(self, nom, prims):
        self.meshes.append(dict(name=nom, primitives=prims))
        return len(self.meshes) - 1

    def noeud(self, nom, mesh, M=None, extras=None):
        n = dict(name=nom, mesh=mesh)
        if M is not None and not np.allclose(M, np.eye(4)):
            n["matrix"] = np.asarray(M).T.ravel().tolist()
        if extras:
            n["extras"] = extras
        self.nodes.append(n)

    def instances(self, nom, mesh, Ms, extras=None):
        """Copies d'un maillage en un seul nœud (EXT_mesh_gpu_instancing). Renvoie les matrices qui ne s'y prêtent pas."""
        from scipy.spatial.transform import Rotation

        Ms = np.asarray(Ms, "f8")
        e = np.linalg.norm(Ms[:, :3, :3], axis=1)
        R = Ms[:, :3, :3] / e[:, None]
        droit = (np.abs(R.transpose(0, 2, 1) @ R - np.eye(3)).max((1, 2)) < 1e-3) & (np.linalg.det(R) > 0)
        if droit.sum() < 4:
            return Ms
        q = Rotation.from_matrix(R[droit]).as_quat().astype("f4")
        a = {k: self.accessor(v.astype("f4"), None) for k, v in (("TRANSLATION", Ms[droit, :3, 3]), ("ROTATION", q), ("SCALE", e[droit]))}
        self.ext.add("EXT_mesh_gpu_instancing")
        n = dict(name=nom, mesh=mesh, extensions=dict(EXT_mesh_gpu_instancing=dict(attributes=a)))
        if extras:
            n["extras"] = extras
        self.nodes.append(n)
        return Ms[~droit]

    def ecrit(self, path):
        g = dict(asset=dict(version="2.0", generator="krutenau-rue"), scene=0, scenes=[dict(nodes=list(range(len(self.nodes))))], nodes=self.nodes,
                 meshes=self.meshes, accessors=self.acc, bufferViews=self.views)
        for k in ("materials", "textures", "samplers", "extensionsUsed", "extensionsRequired"):
            if self.src.get(k):
                g[k] = self.src[k]
        if self.ext:
            g["extensionsUsed"] = sorted({*g.get("extensionsUsed", []), *self.ext})
        if self.images:
            g["images"] = self.images
        self.bin += b"\0" * (-len(self.bin) % 4)
        g["buffers"] = [dict(byteLength=len(self.bin))]
        j = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode()
        j += b" " * (-len(j) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(self.bin)) + struct.pack("<I4s", len(j), b"JSON") + j)
            f.write(struct.pack("<I4s", len(self.bin), b"BIN\0") + self.bin)


def tableau(G: Glb, prim, M):
    """Primitive -> dict de tableaux par triangle dans le repère monde glTF."""
    at = prim["attributes"]
    P = G.acc(at["POSITION"]).astype("f8")
    I = G.acc(prim["indices"]).astype("i8") if "indices" in prim else np.arange(len(P))
    I = I[:len(I) // 3 * 3]
    if np.linalg.det(M[:3, :3]) < 0:
        I = I.reshape(-1, 3)[:, ::-1].ravel()
    P = P @ M[:3, :3].T + M[:3, 3]
    T = P[I].reshape(-1, 3, 3)
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ok = np.linalg.norm(fn, axis=1) > 1e-10
    if "NORMAL" in at:
        N = G.acc(at["NORMAL"]).astype("f8") @ np.linalg.inv(M[:3, :3])
        N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9))[I].reshape(-1, 3, 3)
    else:
        N = np.repeat((fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12))[:, None], 3, 1)
    r = dict(P=T[ok], N=N[ok], UV=None, C=None)
    if "TEXCOORD_0" in at:
        r["UV"] = G.acc(at["TEXCOORD_0"]).astype("f4")[I].reshape(-1, 3, 2)[ok]
    if "COLOR_0" in at:
        c = G.acc(at["COLOR_0"]).astype("f4")
        r["C"] = (c if c.shape[1] == 4 else np.c_[c, np.ones(len(c), "f4")])[I].reshape(-1, 3, 4)[ok]
    return r


def colle(L):
    """Met bout à bout des tableaux de `tableau`."""
    r = {k: np.concatenate([a[k] for a in L]) for k in ("P", "N")}
    r["UV"] = np.concatenate([a["UV"] if a["UV"] is not None else np.zeros((len(a["P"]), 3, 2), "f4") for a in L]) if any(a["UV"] is not None for a in L) else None
    r["C"] = np.concatenate([a["C"] if a["C"] is not None else np.ones((len(a["P"]), 3, 4), "f4") for a in L]) if any(a["C"] is not None for a in L) else None
    return r


def niveau(n):
    """Niveau de détail d'un nœud « x_lod1 », ou None."""
    m = re.search(r"_lod(\d)$", n.get("name", ""))
    return int(m[1]) if m else None


def tri(G: Glb, lot):
    """Sépare un lot : fixes {matière: tableau}, instances [(maillage, prims, [(nom, M, extras)])], vitres [(nœud, prims)],
    pièces vues du ciel seulement {matière: tableau}."""
    N, usage = G.noeuds(), {}
    for n, M in N:
        usage.setdefault(n["mesh"], []).append((n, M))
    fixes, instances, vitres, hauts = {}, [], [], {}
    for m, L in usage.items():
        prims = [p for p in G.g["meshes"][m]["primitives"] if p.get("mode", 4) == 4]
        if any(G.matiere(p)["name"].startswith(CIEL) for p in prims):
            for n, M in L:
                for p in prims:
                    hauts.setdefault(p.get("material"), []).append(tableau(G, p, M))
            continue
        if any(G.matiere(p)["name"].startswith("verre_") and "voiture" not in G.matiere(p)["name"] for p in prims):
            vitres += [(n, M, prims) for n, M in L]
            continue
        lo = np.array([G.g["accessors"][p["attributes"]["POSITION"]]["min"] for p in prims]).min(0)
        hi = np.array([G.g["accessors"][p["attributes"]["POSITION"]]["max"] for p in prims]).max(0)
        if niveau(L[0][0]) is not None or len(L) >= 2 and (lot in VOLUME or (hi - lo).max() < 2.5):
            instances.append((m, prims, L))
            continue
        for n, M in L:
            for p in prims:
                fixes.setdefault(p.get("material"), []).append(tableau(G, p, M))
    return {k: colle(v) for k, v in fixes.items()}, instances, vitres, {k: colle(v) for k, v in hauts.items()}


# ---------------------------------------------------------------- dépliage

def dist_marche(C):
    """Distance de points (repère local) au segment de la marche."""
    a, b = MARCHE
    t = np.clip(((C - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(C - (a + t[:, None] * (b - a)), axis=1)


def deplie(T, dens):
    """Triangles (repère local, Z haut) -> UV1 en texels et numéro de carte ; -1 : pièce trop menue, laissée aux sondes.

    Une carte = des triangles voisins de même orientation (huit azimuts, dessus, dessous), projetés sur leur plan moyen :
    pas de recouvrement, murs toujours droits."""
    K = len(T)
    _, v = np.unique(np.round(T.reshape(-1, 3) / 1e-3).astype("i8"), axis=0, return_inverse=True)
    v = v.reshape(K, 3)
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ar = np.linalg.norm(fn, axis=1)
    n = fn / ar[:, None]
    # Bacs d'azimut centrés sur la direction de mur la plus étendue.
    mur = np.abs(n[:, 2]) < 0.7
    az = np.degrees(np.arctan2(n[:, 1], n[:, 0]))
    h = np.bincount((np.round(az[mur]).astype(int) % 45), ar[mur], 45) if mur.any() else np.ones(45)
    bac = np.where(mur, np.floor(((az - h.argmax() + 22.5) % 360) / 45), np.where(n[:, 2] > 0, 8, 9)).astype(int)
    # Zones d'éloignement séparées : la chaussée proche ne partage pas sa carte avec le quartier entier.
    long = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1)
    zone = np.where(long > 60, 4, np.digitize(dist_marche(T.mean(1)), (13, 26, 60)))
    bac += 10 * np.where(bac >= 8, zone, 0)
    e = np.sort(np.stack([v, np.roll(v, -1, 1)], -1).reshape(-1, 2), 1)
    f = np.repeat(np.arange(K), 3)
    o = np.lexsort((bac[f], e[:, 1], e[:, 0]))
    same = (np.diff(e[o], axis=0) == 0).all(1) & (np.diff(bac[f[o]]) == 0)
    a, b = f[o][:-1][same], f[o][1:][same]
    nc, c = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (K, K)), directed=False)
    m = np.stack([np.bincount(c, fn[:, i], nc) for i in range(3)], 1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    # Repère de carte : v vers le haut pour un mur, plus longue arête pour un plan couché.
    t = np.stack([-m[:, 1], m[:, 0], np.zeros(nc)], 1)
    ed = np.roll(T, -1, 1) - T
    le = np.linalg.norm(ed, axis=2)
    k = le.argmax(1)
    o = np.argsort(le.max(1), kind="stable")
    long_ = np.zeros((nc, 3))
    long_[c[o]] = ed[o, k[o]]
    couche = np.abs(m[:, 2]) > 0.7
    t[couche] = long_[couche]
    t -= (t * m).sum(1, keepdims=True) * m
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    w = np.cross(m, t)
    uv = np.stack([np.einsum("ijk,ik->ij", T, t[c]), np.einsum("ijk,ik->ij", T, w[c])], -1)
    cc = np.stack([np.bincount(c, T.mean(1)[:, i] * ar, nc) for i in range(3)], 1) / np.bincount(c, ar, nc)[:, None]
    r = 8 / np.maximum(dist_marche(cc), 1)
    d = dens * np.where(r > 0.4, np.minimum(r, 1), np.maximum(r * r / 0.4, 0.02))  # la ville au loin : un texel pour deux ou trois mètres
    lo, hi = np.full((nc, 2), 1e9), np.full((nc, 2), -1e9)
    for i in range(3):
        np.minimum.at(lo, c, uv[:, i])
        np.maximum.at(hi, c, uv[:, i])
    d = np.minimum(d, np.where((hi - lo).max(1) > 120, 256, 4000) / np.maximum((hi - lo).max(1), 0.01))  # un sol de quartier entier reste grossier
    taille = (hi - lo) * d[:, None]
    aire = np.bincount(c, ar / 2, nc)
    garde = (taille.max(1) > 3) & (aire * d ** 2 > 4) & (aire > 0.001)
    uv = (uv - lo[c][:, None]) * d[c][:, None, None]
    swap = taille[:, 1] > taille[:, 0]
    uv[swap[c]] = uv[swap[c]][..., ::-1]
    taille[swap] = taille[swap][:, ::-1]
    return uv, np.where(garde[c], c, -1), taille, garde


def range_(taille, garde, maxi):
    """Étagères : cartes couchées, triées par hauteur. Renvoie positions et dimensions de l'image, ou None si trop grand."""
    ids = np.flatnonzero(garde)
    wh = np.ceil(taille[ids]).astype(int) + 1 + 2 * MARGE
    if not len(ids):
        return np.zeros((len(taille), 2)), (64, 64)
    cote = max(wh[:, 0].max(), math.sqrt(wh.prod(1).sum() * 1.08))
    for W in (512, 1024, 2048, 3072, 4096):
        if W < min(cote, maxi) or W > maxi or W < wh[:, 0].max():
            continue
        pos, x, y, haut = np.zeros((len(taille), 2)), 0, 0, 0
        for i in np.argsort(-wh[:, 1], kind="stable"):
            w, h = wh[i]
            if x + w > W:
                x, y, haut = 0, y + haut, 0
            haut = max(haut, h)
            pos[ids[i]] = x, y
            x += w
        H = (y + haut + 63) // 64 * 64
        if H <= maxi:
            return pos, (W, H)
    return None


def uv1(T, dens, maxi):
    """Dépliage complet : UV1 (K, 3, 2) en 0..1, v vers le bas ; dimensions."""
    while True:
        uv, c, taille, garde = deplie(T, dens)
        r = range_(taille, garde, maxi)
        if r:
            break
        dens *= 0.9
    pos, (W, H) = r
    out = (uv + pos[np.maximum(c, 0)][:, None] + MARGE + 0.5) / (W, H)
    out[c < 0] = -1
    return out, c, (W, H), dens


def croix(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def recouvrement(U, W, H):
    """Part des texels revendiqués par deux triangles de cartes différentes (contrôle)."""
    n = np.zeros((H, W), "u1")
    m = np.zeros((H, W), "u1")
    for t in U[U[:, 0, 0] >= 0] * (W, H) - 0.5:
        cv2.fillConvexPoly(m, np.round(t).astype("i4"), 1)
    n = m
    a = np.abs(croix(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]))[U[:, 0, 0] >= 0].sum() / 2 * W * H
    return a / max(n.sum(), 1), n


# ---------------------------------------------------------------- ciels

def sobre(a, k):
    """Garde la part k de la saturation."""
    g = a @ np.array([0.2126, 0.7152, 0.0722], "f4")
    return (g[..., None] + (a - g[..., None]) * k).astype("f4")


NUES_HAUT = 1024
# Ciels montrés. Couvert : source, part gardée du dégradé en hauteur et du relief, saturation, médiane et plafond de lumière affichée.
# Soleil : ciel physique, avec les nuages de cette source et leur force.
NUES = dict(couvert=("overcast_soil_puresky", 0.45, 1.0, 1.0, 0.19, 0.6), soleil=("wasteland_clouds_puresky", 0.75))


def hdri(src):
    """Image du ciel (CC0, Poly Haven), téléchargée une fois."""
    d = WORK / "tiers" / "moteur" / "hdri"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{src}_4k.hdr"
    if not f.exists():
        import urllib.request

        q = urllib.request.Request(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/{f.name}", headers={"User-Agent": "Mozilla/5.0"})
        f.write_bytes(urllib.request.urlopen(q, timeout=300).read())
    return cv2.imread(str(f), -1)[..., ::-1].astype("f4")


def nuages(src, w):
    """Quelques nuages détachés d'un ciel réel : (part couverte, relief), colonne = azimut ; rien autour du soleil."""
    a = np.maximum(hdri(src), 1e-4)
    a = a[:a.shape[0] // 2]
    L = a @ np.array([0.2126, 0.7152, 0.0722], "f4")
    # Un nuage est plus blanc que le ciel autour de lui, à la même hauteur.
    t = a[..., 0] / a[..., 2]
    tour = lambda x, s: cv2.GaussianBlur(np.concatenate([x, x, x], 1), (0, 0), s)[:, w:2 * w]
    fond = np.minimum(tour(t, 60), np.percentile(t, 40, axis=1)[:, None] * 1.25)
    k = np.clip((t - fond * 1.06) / (fond * 0.55), 0, 1)
    rel = np.clip(L / tour(L, 40), 0.6, 1.6)
    u0 = cv2.GaussianBlur(np.minimum(L[len(L) // 3:], 1e4), (0, 0), 6).max(0).argmax()
    # Seule la moitié du ciel opposée au soleil a de petits nuages nets : elle sert deux fois, en miroir.
    ecart = ((np.arange(w) - u0) / w + 0.5) % 1 - 0.5
    k = k * np.clip((-ecart - 0.12) / 0.08, 0, 1) * np.clip((ecart + 0.5) / 0.06, 0, 1)
    s = int(round(SOLEIL["az"] / 360 * w))
    k, rel = (np.roll(x, s - u0, 1) for x in (k, rel))
    m = lambda x: np.roll(np.roll(x[:, ::-1], 2 * s + 1, 1), -w // 14, 1)
    q = m(k) * 0.8
    return np.maximum(k, q), np.where(q > k, m(rel), rel)


def nues(out, cie):
    """Ciels tels qu'on les voit, nuages compris : n'éclairent rien. Demi-sphère haute, colonne = azimut, ligne 0 = zénith.
    Renvoie {nom: {echelle, voile}} ; voile : couleur de l'horizon, moyenne puis parts suivant l'est et le sud."""
    r = {}
    for nom, (src, *regle) in NUES.items():
        if CIELS[nom] == "physique":
            w = 4 * NUES_HAUT
            a = cv2.resize(cie[nom][:len(cie[nom]) // 2], (w, NUES_HAUT), interpolation=cv2.INTER_CUBIC)
            a = np.minimum(a, 12 * np.median(a))
            k, rel = nuages(src, w)
            k = (k * regle[0])[..., None]
            # Nuage : blanc un peu chaud, éclairé par le même soleil.
            a = (a * (1 - k) + np.array([1.0, 0.97, 0.93]) * np.median(a[-300:]) * 1.9 * rel[..., None] * k).astype("f4")
        else:
            degrade, relief, sat, milieu, plafond = regle
            a = hdri(src)
            w = a.shape[1]
            a = np.maximum(a[:a.shape[0] // 2], 1e-4)
            L = a @ np.array([0.2126, 0.7152, 0.0722], "f4")
            bande = L[len(L) // 3:]
            u0 = cv2.GaussianBlur(np.minimum(bande, 1e4), (0, 0), 6).max(0).argmax()
            a, L = (np.roll(x, int(round(SOLEIL["az"] / 360 * w - u0)), 1) for x in (a, L))
            # Dégradé du zénith à l'horizon adouci : sinon le bas du ciel, seul vu de la rue, est tout sombre ou tout blanc.
            g = cv2.GaussianBlur(np.median(np.log(L), 1)[:, None], (0, 0), 60, borderType=cv2.BORDER_REPLICATE)
            m = np.exp((np.log(L) - g) * relief + (g - np.median(g)) * degrade) * milieu
            m = m / (1 + (m / plafond) ** 4) ** 0.25  # soleil et trouées plafonnés
            a = sobre(a / L[..., None], sat) * m[..., None]
        # Horizon fondu dans une couleur simple, la même que le voile des lointains.
        t = (np.arange(w) + 0.5) / w * 2 * np.pi
        B = np.stack([np.ones(w), np.sin(t), -np.cos(t)], 1)  # glTF : x est, z sud
        c = np.linalg.lstsq(B, a[-90:-10].mean(0), rcond=None)[0]
        c[1:] *= 0.6
        c = sobre(c, 0.6 if nom == "couvert" else 0.85)
        k = np.clip((np.arange(len(a)) - (len(a) - 110)) / 100, 0, 1)
        k = (k * k * (3 - 2 * k))[:, None, None]
        a = a * (1 - k) + (B @ c)[None] * k
        e = float(math.ceil(a.max() * 20) / 20)
        im = np.round(np.sqrt(np.clip(a / e, 0, 1))[..., ::-1] * 255 + np.random.default_rng(1).uniform(-0.4, 0.4, a.shape)).clip(0, 255).astype("u1")
        im = im if len(im) == NUES_HAUT else cv2.resize(im, (4 * NUES_HAUT, NUES_HAUT), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"nues_{nom}.webp"), im, [cv2.IMWRITE_WEBP_QUALITY, 90])
        r[nom] = dict(echelle=e, voile=np.round(c, 4).tolist())
    return r


def physique():
    """Ciel physique de Blender sans son disque (2048 x 1024, colonne = azimut) et éclairement de face du soleil seul."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine, s.cycles.device = "CYCLES", "CPU"
    s.cycles.samples, s.cycles.use_denoising = 4, False
    w = s.world = bpy.data.worlds.new("w")
    w.use_nodes = True
    k = w.node_tree.nodes.new("ShaderNodeTexSky")
    k.sun_elevation, k.sun_rotation = math.radians(SOLEIL["el"]), math.radians(SOLEIL["az"])
    w.node_tree.links.new(k.outputs[0], w.node_tree.nodes["Background"].inputs[0])
    c = bpy.data.cameras.new("c")
    o = bpy.data.objects.new("c", c)
    s.collection.objects.link(o)
    s.camera, s.render.resolution_percentage = o, 100
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "OPEN_EXR", "32"

    def rend(W, H, disque):
        k.sun_disc = disque
        s.render.resolution_x, s.render.resolution_y = W, H
        with tempfile.TemporaryDirectory(prefix="ciel-") as t:
            s.render.filepath = f"{t}/c.exr"
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(s.render.filepath)
            a = np.empty(W * H * 4, "f4")
            im.pixels.foreach_get(a)
        return a.reshape(H, W, 4)[::-1, :, :3].copy()

    # Vue étroite sur le disque : ce qu'il ajoute au ciel.
    c.type, c.angle = "PERSP", math.radians(1.2)
    o.rotation_euler = (math.radians(90 + SOLEIL["el"]), 0, math.radians(-SOLEIL["az"]))
    E = (rend(256, 256, True) - rend(256, 256, False)).sum((0, 1)) * (2 * math.tan(c.angle / 2) / 256) ** 2
    c.type, c.panorama_type = "PANO", "EQUIRECTANGULAR"
    o.rotation_euler = (math.radians(90), 0, 0)
    a = np.roll(rend(2048, 1024, False), 1024, 1)  # le nord était au centre
    u = cv2.GaussianBlur(a[:512].sum(-1), (0, 0), 3).max(0).argmax()
    assert abs(u - SOLEIL["az"] / 360 * 2048) < 12, f"soleil en colonne {u}"
    return a, E.astype("f8")


def ciels(out):
    """Prépare les deux ciels. Renvoie {nom: image linéaire 1024 x 512, colonne = azimut}."""
    d = WORK / "tiers" / "moteur" / "hdri"
    d.mkdir(parents=True, exist_ok=True)
    r = {}
    for nom, src in CIELS.items():
        fait, cle = d / f"{nom}.npz", f"{src} {SOLEIL['az']} {SOLEIL['el']} {CIEL_ECHELLE} v3"
        if fait.exists() and (z := np.load(fait))["cle"] == cle:
            if "disque" in z:
                SOLEIL.update(couleur=z["disque"][:3].tolist(), force=float(z["disque"][3]))
            (out / f"ciel_{nom}.webp").write_bytes(z["webp"].tobytes())
            r[nom] = z["im"]
            continue
        disque = None
        if src == "physique":
            a, disque = physique()
        else:
            a = hdri(src)
        h, w, _ = a.shape
        v = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
        if disque is None:
            L = a @ np.array([0.2126, 0.7152, 0.0722], "f4")
            u0 = L[:h // 2].max(0).argmax()
            # Couverture plus unie, comme sur les photos : moitié du contraste des nuages.
            p = np.concatenate([a, a, a], 1)[:, w - 512:2 * w + 512]
            a = 0.45 * a + 0.55 * cv2.GaussianBlur(p, (0, 0), 130)[:, 512:-512]
            a = np.roll(a, int(round(SOLEIL["az"] / 360 * w - u0)), 1)
        bas = v < 0
        E = (a[~bas] * (np.sin(v) * np.cos(v))[~bas, None, None]).sum((0, 1)) * (np.pi / h) * (2 * np.pi / w) / np.pi
        a /= E[1]
        plus = {}
        if disque is not None:
            f = disque / E[1] / np.pi
            plus["disque"] = np.array([*(f / f.max()), f.max()])
            SOLEIL.update(couleur=(f / f.max()).tolist(), force=float(f.max()))
            print(f"soleil : couleur {np.round(f / f.max(), 3)}, force {f.max():.2f}, éclairement du ciel au sol {E[1]:.3f} x pi", flush=True)
        a[bas] = np.array([0.15, 0.145, 0.14]) * (E / E[1])
        out_ = np.sqrt(np.clip(a / CIEL_ECHELLE, 0, 1))
        cv2.imwrite(str(out / f"ciel_{nom}.webp"), np.round(out_[..., ::-1] * 255 + np.random.default_rng(1).uniform(-0.4, 0.4, a.shape)).clip(0, 255).astype("u1"),
                    [cv2.IMWRITE_WEBP_QUALITY, 93])
        r[nom] = cv2.resize(a, (1024, 512), interpolation=cv2.INTER_AREA)
        np.savez(fait, cle=cle, im=r[nom], webp=np.frombuffer((out / f"ciel_{nom}.webp").read_bytes(), "u1"), **plus)
        print(f"ciel {nom} : {src}, blanc {np.round(E / E[1], 2)}", flush=True)
    return r


# ---------------------------------------------------------------- Blender

def local(p):
    """glTF -> repère local."""
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def active(bpy, genre):
    """Allume les cartes graphiques d'un genre (METAL, HIP...). Refuse de continuer sans elles : sinon Cycles repasse au processeur sans le dire."""
    p = bpy.context.preferences.addons["cycles"].preferences
    try:
        p.compute_device_type = genre
    except TypeError:
        raise SystemExit(f"carte {genre} inconnue de ce Blender")
    p.refresh_devices()
    for d in p.devices:
        d.use = d.type == genre
    noms = [d.name for d in p.devices if d.use]
    if not noms:
        raise SystemExit(f"aucune carte {genre} trouvée")
    return ", ".join(noms)


class Scene:
    def __init__(self, fils, tmp, carte=None):
        import bpy

        self.bpy, self.tmp, self.mats, self.modes = bpy, tmp, {}, []
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = self.s = bpy.context.scene
        s.render.engine = "CYCLES"
        self.appareil = active(bpy, carte) if carte else "processeur"
        s.cycles.device = "GPU" if carte else "CPU"
        self.duree = 0.0
        s.render.threads_mode, s.render.threads = "FIXED", fils
        s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.transparent_max_bounces = 4, 4, 64
        s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
        s.cycles.sample_clamp_indirect = 6
        s.render.bake.margin = 0
        w = s.world = bpy.data.worlds.new("w")
        w.use_nodes = True
        t = w.node_tree
        self.fond, self.env = t.nodes["Background"], t.nodes.new("ShaderNodeTexEnvironment")
        t.links.new(self.env.outputs[0], self.fond.inputs[0])
        w.cycles.sampling_method, w.cycles.sample_map_resolution = "MANUAL", 512
        l = bpy.data.lights.new("s", "SUN")
        l.color, l.angle = SOLEIL["couleur"], math.radians(0.545)
        self.soleil = bpy.data.objects.new("s", l)
        self.soleil.rotation_euler = (math.radians(90 - SOLEIL["el"]), 0, math.radians(180 - SOLEIL["az"]))
        s.collection.objects.link(self.soleil)
        self.l = l

    def image(self, nom, a):
        """Image linéaire en mémoire (ligne 0 en haut)."""
        im = self.bpy.data.images.new(nom, a.shape[1], a.shape[0], float_buffer=True, alpha=False, is_data=True)
        im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((*a.shape[:2], 1), "f4")], -1).astype("f4").ravel())
        im.update()
        return im

    def matiere(self, nom, couleur=(0.5, 0.5, 0.5), tex=None, alpha=False, cible=None):
        """Matière diffuse et sa variante de contrôle (les revers brillent)."""
        m = self.bpy.data.materials.new(nom)
        # Sans cela, le contrôle ferait une lampe de chaque triangle de la scène.
        m.cycles.emission_sampling = "NONE"
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        N, L = t.nodes.new, t.links.new
        out, dif, em, add, geo = (N(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfDiffuse", "ShaderNodeEmission", "ShaderNodeAddShader", "ShaderNodeNewGeometry"))
        dif.inputs[0].default_value = (*(max(float(c), 0.02) for c in couleur[:3]), 1)
        fin = dif.outputs[0]
        if tex is not None:
            im, uv, mul = N("ShaderNodeTexImage"), N("ShaderNodeUVMap"), N("ShaderNodeVectorMath")
            uv.uv_map, im.image = "UV0", tex
            mul.operation = "MULTIPLY_ADD"
            mul.inputs[1].default_value, mul.inputs[2].default_value = couleur[:3], (0.015, 0.015, 0.015)
            L(uv.outputs[0], im.inputs[0])
            L(im.outputs[0], mul.inputs[0])
            L(mul.outputs[0], dif.inputs[0])
            if alpha:
                mix, tr, seuil = N("ShaderNodeMixShader"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMath")
                seuil.operation, seuil.inputs[1].default_value = "GREATER_THAN", 0.45
                L(im.outputs[1], seuil.inputs[0])
                L(seuil.outputs[0], mix.inputs[0])
                L(tr.outputs[0], mix.inputs[1])
                L(dif.outputs[0], mix.inputs[2])
                fin = mix.outputs[0]
        elif alpha and len(couleur) > 3 and couleur[3] < 0.95:  # vitrage transparent : laisse passer le jour
            mix, tr = N("ShaderNodeMixShader"), N("ShaderNodeBsdfTransparent")
            mix.inputs[0].default_value = float(couleur[3])
            L(tr.outputs[0], mix.inputs[1])
            L(dif.outputs[0], mix.inputs[2])
            fin = mix.outputs[0]
        if alpha and CALQUE.search(nom):  # posé au sol : vu de dessous il n'existe pas, sinon le sol qu'il laisse voir est noir
            mix, tr = N("ShaderNodeMixShader"), N("ShaderNodeBsdfTransparent")
            L(geo.outputs["Backfacing"], mix.inputs[0])
            L(fin, mix.inputs[1])
            L(tr.outputs[0], mix.inputs[2])
            fin = mix.outputs[0]
        em.inputs[0].default_value = (1, 1, 1, 1)
        L(geo.outputs["Backfacing"], em.inputs[1])
        L(dif.outputs[0], add.inputs[0])
        L(em.outputs[0], add.inputs[1])
        if cible is not None:
            c = N("ShaderNodeTexImage")
            c.image, c.select = cible, True
            t.nodes.active = c
        L(fin, out.inputs[0])
        self.modes.append((t, out.inputs[0], fin, None if alpha else add.outputs[0]))
        return m

    def controle(self, oui):
        for t, i, a, b in self.modes:
            t.links.new(b if oui and b else a, i)

    def maillage(self, nom, T, N=None, UV=None, U1=None, mats=(), idx=None):
        """Triangles dans le repère local -> donnée de maillage."""
        me, K = self.bpy.data.meshes.new(nom), len(T)
        me.vertices.add(K * 3)
        me.vertices.foreach_set("co", T.astype("f4").ravel())
        me.loops.add(K * 3)
        me.loops.foreach_set("vertex_index", np.arange(K * 3, dtype="i4"))
        me.polygons.add(K)
        me.polygons.foreach_set("loop_start", np.arange(0, K * 3, 3, dtype="i4"))
        for m in mats:
            me.materials.append(m)
        if idx is not None:
            me.polygons.foreach_set("material_index", idx.astype("i4"))
        for k, u in (("UV0", UV), ("UV1", U1)):
            if u is not None:
                l = me.uv_layers.new(name=k, do_init=False)
                q = u.reshape(-1, 2).astype("f4").copy()
                q[:, 1] = 1 - q[:, 1]
                l.uv.foreach_set("vector", q.ravel())
        me.update(calc_edges=True)
        if N is not None:
            me.normals_split_custom_set(N.reshape(-1, 3).astype("f4"))
        return me

    def objet(self, nom, me, M=None):
        o = self.bpy.data.objects.new(nom, me)
        if M is not None:
            from mathutils import Matrix

            o.matrix_world = Matrix(M.tolist())
        self.s.collection.objects.link(o)
        return o

    def cuit(self, o, im, ech, passes, genre="DIFFUSE"):
        """Cuit l'éclairement / pi de l'objet dans l'image. Renvoie (H, W, 3), ligne 0 en haut."""
        b = self.bpy
        for x in b.context.view_layer.objects:
            x.select_set(x == o)
        b.context.view_layer.objects.active = o
        self.s.cycles.samples = ech
        b.context.view_layer.update()
        with b.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
            t = time.time()
            b.ops.object.bake(type=genre, pass_filter=passes, margin=0, use_clear=True, uv_layer="UV1", target="IMAGE_TEXTURES")
            self.duree += time.time() - t
        w, h = im.size
        a = np.empty(w * h * 4, "f4")
        im.pixels.foreach_get(a)
        return a.reshape(h, w, 4)[::-1, :, :3].copy()

    def ciel(self, im, soleil=False):
        self.env.image = im
        self.fond.inputs[1].default_value = 0.0 if im is None or soleil else 1.0
        self.l.energy = SOLEIL["force"] * math.pi if soleil else 0.0


def reflets(B):
    """Points de vue des deux sondes de reflets et boîte de rue de chacun : distance courante aux murs, dans l'axe de la rue."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    u = unary_union([g for _, g, *_ in B if g.distance(Point(60, 120)) < 90])
    axe = (MARCHE[1] - MARCHE[0])[:2] / np.linalg.norm((MARCHE[1] - MARCHE[0])[:2])
    r = []
    for x, y in ((50.0, 137.5), (61.0, 114.5)):
        L = []
        for k in range(4):  # avant, gauche, arrière, droite
            q = []
            for a in np.radians(np.arange(-24, 25, 4)) + k * np.pi / 2:
                v = np.array([axe[0] * math.cos(a) - axe[1] * math.sin(a), axe[0] * math.sin(a) + axe[1] * math.cos(a)])
                c = LineString([(x, y), (x + v[0] * 60, y + v[1] * 60)]).intersection(u)
                q.append(60 if c.is_empty else Point(x, y).distance(c) * math.cos(a - k * np.pi / 2))
            L.append(round(float(np.median(q)), 2))
        r.append(dict(pos=[x, 6.2, -y], axe=[float(axe[0]), float(-axe[1])], avant=L[0], gauche=L[1], arriere=L[2], droite=L[3], bas=2.6, haut=20.0))
    return r


def retraits(t, g, h, prof=6.0):
    """Murs modelés en retrait dans l'emprise : (ce qu'il faut ôter du noyau g, hauteur où cela commence), ou None.
    Sans cela le noyau passe devant le mur, qui sort noir de la cuisson."""
    from shapely import contains_xy, prepare
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union

    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    c = t.mean(1)
    prepare(g)
    k = (np.abs(n[:, 2]) < 0.1 * a) & (a > 0.6) & (c[:, 2] < h) & contains_xy(g, c[:, 0], c[:, 1])
    R, bas = [], []
    for q, u, m in zip(t[k], n[k][:, :2], c[k][:, :2]):
        u = u / np.linalg.norm(u)
        s = LineString([m + 0.02 * u, m + prof * u]).intersection(g)
        if s.length > prof - 0.1 or s.length < 0.05:  # tourné vers l'intérieur, ou déjà dehors
            continue
        v = np.array([-u[1], u[0]])
        x = q[:, :2] @ v
        if np.ptp(x) < 0.5:  # tableaux de fenêtre, souches
            continue
        A, C = (m + (w - m @ v) * v for w in (x.min(), x.max()))
        R.append(Polygon([A - 0.1 * u, C - 0.1 * u, C + (s.length + 0.3) * u, A + (s.length + 0.3) * u]))
        bas.append(q[:, 2].min())
    if not R:
        return None
    r = unary_union(R).intersection(g)
    return (r, float(min(bas)) - 0.05) if r.area > 0.5 else None


def masses(S, B, lots, out, pieces, loin, annee):
    """Bâtiments alentour extrudés, plus un noyau en retrait derrière les façades modelées, et le sol lointain.
    pieces : triangles de chaque lot ; le noyau s'ouvre autour d'un rez-de-chaussée modelé (hall)."""
    from shapely import constrained_delaunay_triangles, contains_xy
    from shapely.geometry import MultiPoint

    faits = tenus(B, lots, pieces, annee)
    T = []
    if loin:  # la ville alentour est déjà dans le décor : des blocs superposés la rendraient grise
        B = [b for b in B if b[0] in faits]
    B = sorted(B, key=lambda b: b[0] not in faits)  # noyaux des bâtiments modelés d'abord
    if annee:
        print("noyaux :", ", ".join(f"{i} {l}" for i, l in faits.items() if l != "decor"), f"; decor {sum(l == 'decor' for l in faits.values())} ; volumes nus {len(B) - sum(b[0] in faits for b in B)}", flush=True)
    noyaux = 0
    for i, g, z0, z1 in B:
        h = z0 + (z1 - z0) * 0.86
        if i in faits:
            g, h = g.buffer(-0.7), h - 1.2
        volumes = [(g, 0.5, h)]
        if i in faits:
            lot = faits[i]
            t = pieces.get(lot, np.zeros((0, 3, 3)))
            c = t.mean(1)
            # Jamais au-dessus du toit modelé.
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            a = np.linalg.norm(n, axis=1)
            k = (n[:, 2] > 0.3 * a) & (c[:, 2] > z0 + 0.5 * (z1 - z0)) & contains_xy(g, c[:, 0], c[:, 1])
            if annee and a[k].sum() <= 10:  # toit modelé bien plus bas que la hauteur relevée : le noyau en sortirait, noir
                b = (n[:, 2] > 0.3 * a) & (c[:, 2] > z0 + 1.5) & contains_xy(g, c[:, 0], c[:, 1])
                k = b if a[b].sum() > g.area else k  # a : deux fois l'aire
            if a[k].sum() > 10:
                o = np.argsort(t[k][..., 2].min(1))
                q = np.cumsum(a[k][o])
                h = min(h, float(t[k][..., 2].min(1)[o][np.searchsorted(q, 0.03 * q[-1])]) - 0.3)
                volumes = [(g, 0.5, h)]
            t = t[(t[..., 2].max(1) < z0 + 4.7) & contains_xy(g, c[:, 0], c[:, 1])] if lot != "decor" else t[:0]
            if len(t) > 20:
                haut = float(t[..., 2].max()) + 0.05
                volumes = [(g.difference(MultiPoint(t.reshape(-1, 3)[:, :2]).convex_hull.buffer(0.25)), 0.5, haut), (g, haut, h)]
            if lot == "decor" and annee and (r := retraits(pieces[lot], g, h)):
                z = min(max(r[1], 0.5), h)
                print(f"noyau {i} : {r[0].area:.1f} m² ôtés sur {g.area:.0f} au-dessus de {z:.1f}", flush=True)
                r = r[0].buffer(1.2).buffer(-1.18)  # angles entre deux murs, puis languettes
                volumes = [(g, 0.5, z), (g.difference(r).buffer(-0.6, join_style="mitre").buffer(0.59, join_style="mitre"), z, h)]
        for p, bas, h in [(p, bas, h) for v, bas, h in volumes for p in getattr(v, "geoms", [v])]:
            if p.is_empty or p.area < 2:
                continue
            p = p.simplify(0.05)
            for j, r in enumerate((p.exterior, *p.interiors)):
                a = np.array(r.coords)[:, :2]
                a = a if r.is_ccw == (j == 0) else a[::-1]
                for (x0, y0), (x1, y1) in zip(a[:-1], a[1:]):
                    A, B, C, D = (x0, y0, bas), (x1, y1, bas), (x1, y1, h), (x0, y0, h)
                    T += [(A, B, C), (A, C, D)]
            for t in constrained_delaunay_triangles(p).geoms:
                q = np.array(t.exterior.coords)[:3, :2]
                if croix(q[1] - q[0], q[2] - q[0]) < 0:
                    q = q[::-1]
                T.append([(*k, h) for k in q])
        if i in faits:
            noyaux = len(T)
    m = S.matiere("masse", (0.36, 0.33, 0.29))
    T = np.array(T, "f8")
    S.objet("masses", S.maillage("masses", T, mats=[m]))
    # Pour l'ombre du soleil dans le moteur : centimètres autour de (60, 0, -120), repère glTF, entiers 16 bits.
    w = np.stack([T[..., 0] - 60, T[..., 2], 120 - T[..., 1]], -1)
    (out / "masses.bin").write_bytes(np.round(w * 100).clip(-32767, 32767).astype("<i2").tobytes())
    z, r = 1.3, 160
    q = np.array([[(60 - r, 120 - r, z), (60 + r, 120 - r, z), (60 + r, 120 + r, z)], [(60 - r, 120 - r, z), (60 + r, 120 + r, z), (60 - r, 120 + r, z)]], "f8")
    S.objet("plaine", S.maillage("plaine", q, mats=[S.matiere("plaine", (0.13, 0.125, 0.12))]))
    return noyaux


# ---------------------------------------------------------------- traitement des cartes

def comble(a, bon, passes=9):
    """Remplit les texels sans valeur depuis leurs voisins valables, par niveaux de plus en plus grossiers."""
    bon = bon.astype("f4")
    A, W = [a * bon[..., None]], [bon]
    for _ in range(passes):
        if min(A[-1].shape[:2]) < 4:
            break
        n = ((A[-1].shape[1] + 1) // 2, (A[-1].shape[0] + 1) // 2)
        A.append(cv2.resize(A[-1], n, interpolation=cv2.INTER_AREA))
        W.append(cv2.resize(W[-1], n, interpolation=cv2.INTER_AREA))
    r = A[-1] / np.maximum(W[-1], 1e-6)[..., None]
    for x, w in zip(A[-2::-1], W[-2::-1]):
        up = cv2.resize(r, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(w, 0, 1)[..., None]
        r = np.where(k > 0.999, x, x + up * (1 - k))
    return r


def debruite(S, a, tmp):
    """Débruiteur OIDN de Blender, par le compositeur."""
    return oidn(S.bpy, a, tmp)


_COMPO = None


def oidn(bpy, a, tmp):
    global _COMPO
    h, w, _ = a.shape
    if _COMPO is None:
        s = bpy.data.scenes.new("debruite")
        t = bpy.data.node_groups.new("debruite", "CompositorNodeTree")
        s.compositing_node_group = t
        t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        i, d, o = t.nodes.new("CompositorNodeImage"), t.nodes.new("CompositorNodeDenoise"), t.nodes.new("NodeGroupOutput")
        for q in d.inputs:
            if q.name == "HDR":
                q.default_value = True
        t.links.new(i.outputs[0], d.inputs[0])
        t.links.new(d.outputs[0], o.inputs[0])
        s.render.engine, s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CYCLES", "CPU", 1, False
        s.render.compositor_device = "CPU"
        s.camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
        s.collection.objects.link(s.camera)
        s.render.use_compositing, s.render.use_sequencer = True, False
        s.render.image_settings.file_format = "OPEN_EXR"
        s.render.image_settings.color_depth = "32"
        s.view_settings.view_transform = "Raw"
        _COMPO = s, i
    s, node = _COMPO
    im = bpy.data.images.new("b", w, h, float_buffer=True, alpha=False, is_data=True)
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), "f4")], -1).astype("f4").ravel())
    im.update()
    node.image = im
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.render.filepath = str(Path(tmp) / "d.exr")
    bpy.ops.render.render(write_still=True, scene=s.name)
    r = bpy.data.images.load(s.render.filepath, check_existing=False)
    q = np.empty(w * h * r.channels, "f4")
    r.pixels.foreach_get(q)
    q = q.reshape(h, w, -1)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    bpy.data.images.remove(r)
    return np.maximum(q, 0)


def lisse(a, occupe):
    """Mouchetures : surfaces doublées à moins d'un millimètre, dont un texel sur deux se croit à l'ombre.
    Là où presque tous les texels s'écartent de leur voisinage, prend le haut de ce voisinage ; les ombres nettes restent."""
    L = a.mean(-1)
    m = cv2.medianBlur(L.astype("f4"), 5)
    e = (np.abs(L - m) > 0.035 * np.maximum(m, 0.03)).astype("f4")
    o = occupe.astype("f4")
    part = cv2.blur(e * o, (13, 13)) / np.maximum(cv2.blur(o, (13, 13)), 0.05)
    w = np.clip((part - 0.42) / 0.16, 0, 1)
    w = cv2.blur(w, (5, 5))[..., None] * o[..., None]
    if w.max() <= 0:
        return a
    h = np.stack([ndimage.percentile_filter(a[..., k], 65, size=7) for k in range(3)], -1)
    h = cv2.GaussianBlur(h, (0, 0), 1.5)
    return (a * (1 - w) + h * w).astype("f4")


def taches(a, occupe):
    """Taches noires : amas de texels bien plus sombres que leur voisinage immédiat. Renvoie leur nombre et leur masque."""
    L = a.mean(-1)
    f = cv2.GaussianBlur(L * occupe, (0, 0), 7) / np.maximum(cv2.GaussianBlur(occupe.astype("f4"), (0, 0), 7), 1e-3)
    m = occupe & (L < 0.12 * f) & (f > 0.04)
    lab, n = ndimage.label(m)
    if not n:
        return 0, m
    s = np.bincount(lab.ravel())
    s[0] = 0
    return int((s >= 6).sum()), (s >= 6)[lab]


def recoins(S, m, lieu, sens, volumes, enferme=False):
    """Écarte les taches qu'un obstacle vrai couvre à moins de trois mètres, vu par l'avant. Un texel enterré voit des revers : il reste,
    sauf si `enferme` : après remplissage, un texel cerné de toutes parts est hors de vue. À ciel ouvert, le noir est toujours une erreur."""
    from mathutils import Vector

    dg = S.bpy.context.evaluated_depsgraph_get()
    libres = {o.name for L in volumes.values() for o in L}  # carrosseries ouvertes : revers admis
    lab, n = ndimage.label(m)
    reste, admis = m.copy(), 0
    a = np.arange(24) + 0.5
    D = np.stack([np.sqrt(a / 24) * np.cos(a * 2.39996), np.sqrt(a / 24) * np.sin(a * 2.39996), np.sqrt(1 - a / 24)], 1)
    for k in range(1, n + 1):
        yx = np.argwhere(lab == k)
        y, x = yx[len(yx) // 2]
        N = sens[y, x] / max(np.linalg.norm(sens[y, x]), 1e-6)
        t = np.cross(N, (0, 0, 1) if abs(N[2]) < 0.9 else (1, 0, 0))
        t /= np.linalg.norm(t)
        b, couvert = np.cross(N, t), 0
        for d in D[:, :1] * t + D[:, 1:2] * b + D[:, 2:] * N:
            p = Vector(lieu[y, x] + N * 0.002)
            for _ in range(5):  # calques et feuilles au sol : traversés
                ok, q, nq, f, o, _ = S.s.ray_cast(dg, p, Vector(d), distance=3.0)
                if not ok or not CALQUE.search(o.data.materials[o.data.polygons[f].material_index].name):
                    break
                p = q + Vector(d) * 0.001
            couvert += ok and (enferme or o.name in libres or nq.dot(Vector(d)) < 0)
        if couvert >= 14:
            reste[lab == k] = False
            admis += len(yx) >= 6
    return reste, admis


def surfaces(S, volumes):
    """Arbre de recherche de tout ce qui est fixe, et par triangle : est-ce un calque ? Tester la scène objet par objet prend des dizaines de minutes."""
    from mathutils.bvhtree import BVHTree

    libres = {o.name for L in volumes.values() for o in L} | {"sondes"}
    P, calque = [], []
    for o in S.s.objects:
        if o.type != "MESH" or o.name in libres:
            continue
        me = o.data
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        v, t, k = np.empty(len(me.vertices) * 3, "f4"), np.empty(n * 3, "i4"), np.empty(n, "i4")
        me.vertices.foreach_get("co", v)
        me.loop_triangles.foreach_get("vertices", t)
        me.loop_triangles.foreach_get("material_index", k)
        M = np.array(o.matrix_world)
        P.append((v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])[t])
        noms = np.array([bool(m and CALQUE.search(m.name)) for m in me.materials] or [False])
        calque.append(noms[np.clip(k, 0, len(noms) - 1)])
    P = np.concatenate(P)
    return BVHTree.FromPolygons(P.tolist(), np.arange(len(P)).reshape(-1, 3).tolist(), all_triangles=True), np.concatenate(calque)


def dessous(arbre, revers, lieu, sens):
    """Texels passés de quelques centimètres sous une autre surface (sol sous des pavés en relief), même en partie : leur ombre est fausse."""
    from mathutils import Vector

    bvh, calque = arbre
    m = np.zeros(revers.shape, bool)
    for y, x in np.argwhere((revers > 0.04) & (np.abs(lieu).sum(-1) > 0)):
        N = Vector(sens[y, x])
        if N.length < 0.1:
            continue
        N.normalize()
        _, nq, f, _ = bvh.ray_cast(Vector(lieu[y, x]) + N * 0.0002, N, 0.05)
        m[y, x] = f is not None and nq.dot(N) > 0 and not calque[f]
    return ndimage.binary_dilation(m, np.ones((3, 3), bool)) & (revers > 0.04)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entree", default=ROOT / "build" / "rue", type=Path)
    p.add_argument("--sortie", type=Path)
    p.add_argument("--vite", action="store_true", help="moitié de la définition, 8 échantillons")
    p.add_argument("--annee", type=int, help="bâtiments alentour de cette année ; lue dans le nom de l'entrée (rue-1932)")
    p.add_argument("--vues", type=Path, help="sans effet ici : même commande que assemble.py")
    p.add_argument("--fils", type=int, default=4)
    p.add_argument("--ech", type=int)
    p.add_argument("--carte", choices=["METAL", "HIP", "CUDA", "OPTIX"], help="cuit sur la carte graphique ; sans elle, sur processeur")
    p.add_argument("--lots", nargs="*")
    p.add_argument("--brut", action="store_true", help="garde les cartes avant traitement")
    q = p.parse_args()
    t0 = time.time()
    dit = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    out = q.sortie or q.entree / "lumiere"
    out.mkdir(parents=True, exist_ok=True)
    annee = q.annee or annee_de(q.entree)
    ech = q.ech or (8 if q.vite else 16)
    lots = [f.stem for f in sorted(q.entree.glob("*.glb")) if not q.lots or f.stem in q.lots]
    if not lots:
        raise SystemExit(f"aucun GLB dans {q.entree}")
    cie = ciels(out)
    vus = nues(out, cie)
    dossier = tempfile.TemporaryDirectory(prefix="lumiere-")  # effacé à la fin
    tmp = dossier.name
    S = Scene(q.fils, tmp, q.carte)
    dit(f"cuisson sur : {S.appareil}")
    recoit, pieces, loin = {}, {}, False
    volumes, clairs = {}, {}  # objets des lots sans carte ; triangles à matière transparente
    for lot in lots:
        avant = set(S.bpy.data.objects) if lot in VOLUME else None
        G = Glb(q.entree / f"{lot}.glb")
        fixes, instances, vitres, hauts = tri(G, lot)
        E = Ecrit(G)
        # Images de matière réduites, pour la couleur des rebonds.
        tex = {}

        def texture(i, G=G, lot=lot, tex=tex):
            t = G.g["textures"][i]
            s = t.get("source", (t.get("extensions", {}).get("EXT_texture_webp") or {}).get("source"))
            if s not in tex:
                a = cv2.imdecode(np.frombuffer(G.view(G.g["images"][s]["bufferView"]), "u1"), cv2.IMREAD_UNCHANGED)
                k = 1024 / max(a.shape[:2])
                a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a
                f = f"{tmp}/{lot}_{s}.png"
                cv2.imwrite(f, a)
                tex[s] = S.bpy.data.images.load(f)
            return tex[s]

        faites = {}

        def mat(i, cible=None, G=G, lot=lot, faites=faites, fixes=fixes):
            k = (i, cible is not None)
            if k not in faites:
                m = G.g["materials"][i] if i is not None else {"name": "sans"}
                b = m.get("pbrMetallicRoughness", {})
                c = b.get("baseColorFactor", (1, 1, 1, 1) if "baseColorTexture" in b else (0.5, 0.5, 0.5, 1))
                C = fixes.get(i, {}).get("C")
                if C is not None:  # teinte par sommet : sa moyenne suffit aux rebonds
                    c = (*(float(x * y) for x, y in zip(c[:3], C.reshape(-1, C.shape[-1])[:, :3].mean(0))), c[3])
                if m["name"].startswith("verre"):
                    faites[k] = S.matiere(m["name"], (0.09, 0.1, 0.1), cible=cible)
                else:
                    t = texture(b["baseColorTexture"]["index"]) if "baseColorTexture" in b else None
                    faites[k] = S.matiere(f"{lot}_{m['name']}", c, t, m.get("alphaMode", "OPAQUE") != "OPAQUE", cible)
            return faites[k]

        pieces[lot] = local(np.concatenate([a["P"] for a in fixes.values()])) if fixes and lot not in VOLUME else np.zeros((0, 3, 3))
        loin = loin or lot == "decor" and any(m["name"].endswith("_loin") for m in G.g["materials"])
        nom = lambda i: G.g["materials"][i]["name"] if i is not None else "sans"
        cles = list(fixes)
        carte = [k for k in cles if lot not in VOLUME and not RESERVE.match(nom(k))]
        U = {k: np.full((len(fixes[k]["P"]), 3, 2), -1.0) for k in cles}
        if carte:
            T = local(np.concatenate([fixes[k]["P"] for k in carte]))
            dens = DENSITE.get(lot, 40) * (0.5 if q.vite else 1)
            u, c, (W, H), d = uv1(T, dens, 4096)
            sur, _ = recouvrement(u, W, H)
            n = 0
            for k in carte:
                U[k] = u[n:n + len(U[k])]
                n += len(U[k])
            im = S.bpy.data.images.new(f"carte_{lot}", W, H, float_buffer=True, alpha=False, is_data=True)
            N = local(np.concatenate([fixes[k]["N"] for k in carte]))
            UV = np.concatenate([fixes[k]["UV"] if fixes[k]["UV"] is not None else np.zeros((len(U[k]), 3, 2), "f4") for k in carte])
            I = np.concatenate([np.full(len(U[k]), i) for i, k in enumerate(carte)])
            M = [mat(k, im) for k in carte]
            g = c >= 0
            clairs[lot] = np.concatenate([np.full(len(U[k]), k is not None and G.g["materials"][k].get("alphaMode", "OPAQUE") != "OPAQUE") for k in carte]) & g
            recoit[lot] = (S.objet(lot, S.maillage(lot, T[g], N[g], UV[g], u[g], M, I[g])), im, u)
            if (~g).any():
                S.objet(f"{lot}_menu", S.maillage(f"{lot}_menu", T[~g], N[~g], UV[~g], None, M, I[~g]))
            dit(f"{lot} : {len(T)} triangles, {len(np.unique(c)) - 1} cartes, {W} x {H}, {d:.0f} texels/m, aires/texels {sur:.2f}, aux sondes {np.mean(~g):.0%}")
        for k in cles:
            a = fixes[k]
            if k not in carte:
                S.objet(f"{lot}_{k}", S.maillage(f"{lot}_{k}", local(a["P"]), local(a["N"]), a["UV"], None, [mat(k)]))
            E.noeud(f"{lot}_{nom(k)}", E.maillage(f"{lot}_{nom(k)}", [E.prim(a["P"], a["N"], a["UV"], U[k] if k in carte else None, a["C"], k)]))
        base = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # glTF -> local
        for m, prims, L in instances:
            P = [tableau(G, x, np.eye(4)) for x in prims]
            idm = E.maillage(G.g["meshes"][m].get("name", f"m{m}"), [E.prim(a["P"], a["N"], a["UV"], None, a["C"], x.get("material")) for a, x in zip(P, prims)])
            mm = [S.maillage(f"{lot}_i{m}_{j}", local(a["P"]), local(a["N"]), a["UV"], None, [mat(x.get("material"))]) for j, (a, x) in enumerate(zip(P, prims))]
            groupes = {}
            for n, Mw in L:
                groupes.setdefault(json.dumps(n.get("extras"), sort_keys=True), []).append((n, Mw))
            for g in groupes.values():
                n = g[0][0]
                for Mw in E.instances(n.get("name", "i"), idm, [Mw for _, Mw in g], n.get("extras")):
                    E.noeud(n.get("name", "i"), idm, Mw, n.get("extras"))
            for n, Mw in L:
                if niveau(n):  # la cuisson ne voit que le niveau le plus fin
                    continue
                for me in mm:
                    S.objet("i", me, base @ Mw @ base.T)
        for n, Mw, prims in vitres:
            P = [tableau(G, x, Mw) for x in prims]
            E.noeud(n.get("name", "vitre"), E.maillage(n.get("name", "vitre"), [E.prim(a["P"], a["N"], a["UV"], None, None, x.get("material")) for a, x in zip(P, prims)]), extras=n.get("extras"))
            for a, x in zip(P, prims):
                S.objet("v", S.maillage("v", local(a["P"]), mats=[mat(x.get("material"))]))
        for k, a in hauts.items():  # hors de la cuisson : la rue ne les voit pas
            nk = G.g["materials"][k]["name"]
            E.noeud(nk, E.maillage(nk, [E.prim(a["P"], a["N"], a["UV"], None, a["C"], k)]))
        if avant is not None:
            volumes[lot] = [o for o in S.bpy.data.objects if o not in avant]
        E.ecrit(out / f"{lot}.glb")
        dit(f"{lot} : écrit, {len(E.nodes)} nœuds")
    B = batis(annee)
    noyaux = masses(S, B, lots, out, pieces, loin, annee)

    # Sondes : cubes menus dont chaque face reçoit un texel, invisibles aux rayons.
    pas = 1.0 if q.vite else 0.7
    mini, maxi = np.array([40.0, 88.0, 2.0]), np.array([80.0, 158.0, 17.0])
    nb = np.ceil((maxi - mini) / pas).astype(int) + 1
    X, Y, Z = np.meshgrid(*[np.arange(k) for k in nb], indexing="ij")
    ijk = np.stack([X, Y, Z], -1).transpose(2, 1, 0, 3).reshape(-1, 3)  # z, y, x
    C = mini + ijk * pas
    D = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], "f8")
    # Image : nx de large ; bandes de ny lignes, une par (direction, z), rangées en colonnes.
    cols = 8 * 6
    lig = -(-nb[2] * 6 // cols)
    WS, HS = nb[0] * cols, nb[1] * lig
    T, UU = [], []
    for k, n in enumerate(D):
        t = np.roll(n, 1)
        b = np.cross(n, t)
        s = 0.012
        co = [C + n * 0.004 + (a * t + c * b) * s for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        r = k * nb[2] + ijk[:, 2]
        px, py = (r % cols) * nb[0] + ijk[:, 0], (r // cols) * nb[1] + ijk[:, 1]
        uv = [np.stack([(px + a) / WS, (py + c) / HS], 1) for a, c in ((0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98))]
        for f in ((0, 1, 2), (0, 2, 3)):
            T.append(np.stack([co[i] for i in f], 1))
            UU.append(np.stack([uv[i] for i in f], 1))
    imS = S.bpy.data.images.new("sondes", WS, HS, float_buffer=True, alpha=False, is_data=True)
    oS = S.objet("sondes", S.maillage("sondes", np.concatenate(T), None, None, np.concatenate(UU), [S.matiere("sondes", cible=imS)]))
    for a in ("diffuse", "glossy", "transmission", "shadow", "volume_scatter"):
        setattr(oS, f"visible_{a}", False)
    recoit["sondes"] = (oS, imS, None)
    dit(f"sondes : {nb.tolist()} points, {WS} x {HS}")

    # Cuisson
    cie["soleil"] = sobre(cie["soleil"], OMBRE)
    monde = {k: S.image(f"ciel_{k}", np.roll(v, -0, 1)) for k, v in cie.items()}
    for k, v in cie.items():  # Blender : colonne = 0,75 + azimut / 360
        a = np.roll(v, int(0.75 * v.shape[1]), 1)
        monde[k].pixels.foreach_set(np.concatenate([a[::-1], np.ones((*a.shape[:2], 1), "f4")], -1).astype("f4").ravel())
        monde[k].update()
    S.ciel(None)
    S.controle(True)
    S.s.cycles.max_bounces = 1
    revers, lieu, sens = {}, {}, {}
    for lot, (o, im, _) in recoit.items():
        if lot != "sondes":  # place de chaque texel : dit aussi lesquels existent, même dans le noir complet
            lieu[lot] = S.cuit(o, im, 1, set(), "POSITION")
            sens[lot] = S.cuit(o, im, 1, set(), "NORMAL") * 2 - 1
        # Une carrosserie ouverte montre ses revers au sol : ce sol est à l'ombre, pas enterré.
        for v in (v for L in volumes.values() for v in L):
            v.hide_render = lot != "sondes"
        revers[lot] = S.cuit(o, im, 6 if q.vite else 12, {"DIRECT"})[..., 0]
    for v in (v for L in volumes.values() for v in L):
        v.hide_render = False
    S.controle(False)
    S.s.cycles.max_bounces = 4
    dit("texels enterrés repérés")
    arbre = surfaces(S, volumes)
    dit(f"surfaces fixes rangées, {len(arbre[1])} triangles")
    info, echecs = {}, []
    for lot, (o, im, u) in recoit.items():
        oS.hide_viewport = lot != "sondes"  # les cubes des sondes ne sont pas des obstacles
        sondes = lot == "sondes"
        n = ech * 2 if sondes else ech
        R = {}
        S.ciel(monde["couvert"])
        R["couvert"] = S.cuit(o, im, n, {"DIRECT", "INDIRECT"})
        S.ciel(monde["soleil"])
        R["soleil"] = S.cuit(o, im, n, {"DIRECT", "INDIRECT"})
        S.ciel(None, True)
        R["soleil"] = R["soleil"] + S.cuit(o, im, n, {"INDIRECT"})
        if sondes:
            occ = np.ones(revers[lot].shape, bool)
            bon = revers[lot] < 0.35
            # Une sonde est enterrée si la plupart de ses faces voient des revers.
            q6 = np.zeros((6, nb[2], nb[1], nb[0]), bool)
            case = lambda k, z: (slice((k * nb[2] + z) // cols * nb[1], ((k * nb[2] + z) // cols + 1) * nb[1]), slice((k * nb[2] + z) % cols * nb[0], ((k * nb[2] + z) % cols + 1) * nb[0]))
            for k in range(6):
                for z in range(nb[2]):
                    q6[k, z] = bon[case(k, z)]
            vif = q6.sum(0) >= 4
            idx = ndimage.distance_transform_edt(~vif, return_distances=False, return_indices=True)
            for l, a in R.items():
                for k in range(6):
                    v = np.stack([a[case(k, z)] for z in range(nb[2])])
                    v = v[tuple(idx)]
                    for z in range(nb[2]):
                        a[case(k, z)] = v[z]
        else:
            H, W = revers[lot].shape
            _, occ = recouvrement(u, W, H)
            occ = occ.astype(bool)
            touche = np.abs(lieu[lot]).sum(-1) > 0
            # Calques : là où ils sont transparents la cuisson rend zéro, ce n'est pas de l'ombre.
            if clairs[lot].any():
                _, k = recouvrement(u[clairs[lot]], W, H)
                touche &= ~k.astype(bool) | (np.maximum.reduce([a.max(-1) for a in R.values()]) > 0.004)
            sous = dessous(arbre, revers[lot], lieu[lot], sens[lot])
            dit(f"{lot} : {int(sous.sum())} texels sous une autre surface")
            bon = touche & (revers[lot] < 0.45) & ~sous
            if q.brut:
                np.savez(out / f"{lot}_brut.npz", revers=revers[lot], occ=occ, **R)
            for l in R:
                a = comble(R[l], bon)
                a = lisse(debruite(S, a, tmp), occ & touche)
                nt, m = taches(a, occ & touche)
                if nt:  # sous une caisse, entre deux murs accolés, dans un volet plié : le noir est juste
                    m, nr = recoins(S, m, lieu[lot], sens[lot], volumes)
                    if m.any():  # restes : texels à demi enterrés que le contrôle des revers a laissés
                        a = comble(a, ~ndimage.binary_dilation(m, iterations=2))
                    _, m = taches(a, occ & touche)
                    m, nr = recoins(S, m, lieu[lot], sens[lot], volumes, True)
                    lab, _ = ndimage.label(m)
                    nt = int((np.bincount(lab.ravel())[1:] >= 6).sum())
                    dit(f"{lot} {l} : {nr} recoins sombres vérifiés, {nt} taches")
                if nt > max(3, occ.sum() / 1e6 * 3):
                    echecs.append(f"{lot} {l} : {nt} taches noires")
                    y, x = np.argwhere(m)[0]
                    echecs[-1] += f" (texel {x}, {y})"
                R[l] = a
        e = float(np.clip(max(np.percentile(a[occ], 99.95) for a in R.values()), 0.25, 6))
        for l, a in R.items():
            v = np.round(np.sqrt(np.clip(a / e, 0, 1)) * 255).astype("u1")[..., ::-1]
            cv2.imwrite(str(out / f"{lot}_{l}.webp"), v, [cv2.IMWRITE_WEBP_QUALITY, 101 if sondes else 94])
        info[lot] = dict(echelle=round(e, 4), taille=[int(k) for k in im.size])
        dit(f"{lot} cuit : échelle {e:.2f}, médianes " + ", ".join(f"{l} {np.median(a[occ]):.2f}" for l, a in R.items()))
    s = info.pop("sondes")
    ref = json.dumps(dict(
        version=1, noyaux=noyaux, lots=info, reflets=reflets(B), vite=q.vite, ciel=dict(echelle=CIEL_ECHELLE, sources=CIELS, nues=vus),
        sondes=dict(echelle=s["echelle"], min=[mini[0], mini[2], -mini[1]], pas=pas, n=nb.tolist(), colonnes=cols),
        soleil=dict(az=SOLEIL["az"], el=SOLEIL["el"], couleur=SOLEIL["couleur"], force=SOLEIL["force"])), indent=1, default=float)
    (out / "lumiere.json").write_text(ref)
    dit(f"rayons seuls : {S.duree:.0f} s sur {S.appareil}")
    dit(f"fini : {sum(f.stat().st_size for f in out.glob('*.webp')) / 1e6:.1f} Mo de cartes")
    if echecs:
        raise SystemExit("ÉCHEC\n" + "\n".join(echecs))


if __name__ == "__main__":
    main()
