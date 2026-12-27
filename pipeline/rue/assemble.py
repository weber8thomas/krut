"""Assemble le tronçon témoin pour le site : textures WebP (ou KTX2), maillages compressés, lumière, collision, scene.json.

    PYTHONPATH=pipeline python pipeline/rue/assemble.py [--entree build/rue] [--sortie web/public/rue] [--vues data/rue/vues.json] [--ktx] [--webp 88]

Prend les GLB présents dans l'entrée. Un lot passé par lumiere.py est lu dans <entree>/lumiere (avec UV1 et ses cartes) ;
sans lumière à jour, il part tel quel et le moteur l'éclaire par les sondes ou le ciel.
WebP par défaut : à poids égal, l'orthophoto y garde plus de grain qu'en ETC1S, et la mémoire de la machine visée suffit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, WORK  # noqa: E402
from lumiere import BATI, Ecrit, annee_de, batis, Glb, local, niveau, tableau  # noqa: E402

GLTFPACK = ROOT / "tools" / "node_modules" / "gltfpack" / "cli.js"
KTX = Path(os.environ.get("KRUT_KTX", WORK / "ktx" / "KTX-Software-4.4.2-Linux-x86_64"))
ORDRE = ["sol", "f2", "f3", "f1", "decor", "vehicules", "vegetation"]
APRES = {"vehicules", "vegetation"}  # chargés après la première image
HAUT = "ciel"  # pièces vues du ciel seulement (matières ciel_) : un fichier à part, chargé en tout dernier
OEIL = 1.65
DEPART = "v2_rue_sud"  # vue de départ
ZONE = (40.0, 88.0, 80.0, 158.0)
# Grain de près : textures Poly Haven (CC0), 1 m de côté à 1024 px.
DETAIL = dict(enduit=("grey_plaster_03", 1.0), sol=("asphalt_01", 2.08), pierre=("concrete_wall_005", 1.15))


# ---------------------------------------------------------------- textures

def roles(g):
    """Rôle de chaque texture : couleur, normale ou orm."""
    r = {}
    for m in g.get("materials", []):
        b = m.get("pbrMetallicRoughness", {})
        for d, k in ((b.get("metallicRoughnessTexture"), "orm"), (m.get("occlusionTexture"), "orm"), (m.get("normalTexture"), "normale"),
                     (b.get("baseColorTexture"), "couleur"), (m.get("emissiveTexture"), "couleur")):
            if d:
                r[d["index"]] = k
    return r


def image(data, role, q, tmp):
    """Réencode une image. Renvoie (octets, type)."""
    a = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_UNCHANGED)
    if a.dtype == np.uint16:
        a = (a / 257).round().astype("u1")
    k = 8192 / max(a.shape[:2])
    if k < 1:
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if q.ktx:
        s, d = f"{tmp}/i.png", f"{tmp}/i.ktx2"
        h, w = (n // 4 * 4 for n in a.shape[:2])
        cv2.imwrite(s, a[:h, :w])
        srgb = role == "couleur"
        enc = ["--encode", "uastc", "--uastc-quality", 2, "--uastc-rdo", "--uastc-rdo-l", 1.5 if role == "normale" else 2.5, "--zstd", 18]
        fmt = ("R8G8B8A8" if a.ndim == 3 and a.shape[2] == 4 else "R8G8B8") + ("_SRGB" if srgb else "_UNORM")
        r = subprocess.run([str(KTX / "bin" / "ktx"), "create", "--format", fmt, "--assign-tf", "srgb" if srgb else "linear", "--assign-primaries", "bt709",
                            "--generate-mipmap", "--threads", "2", *map(str, enc), s, d], env={**os.environ, "LD_LIBRARY_PATH": str(KTX / "lib")}, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr or r.stdout)
        return Path(d).read_bytes(), "image/ktx2"
    qual = q.webp if role == "couleur" else min(q.webp + 3, 96) if role == "normale" else q.webp - 6
    ok, b = cv2.imencode(".webp", a, [cv2.IMWRITE_WEBP_QUALITY, qual])
    return b.tobytes(), "image/webp"


def couverture(a):
    """Facteur d'alpha par niveau réduit qui garde la part de feuille au seuil 0,5 : ni feuillage mangé, ni masse opaque."""
    a = a.astype("f4") / 255
    but, r = float((a > 0.5).mean()), [1.0]
    while min(a.shape) > 4 and len(r) < 9:
        a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
        r.append(round(float(np.clip(0.5 / max(np.quantile(a, 1 - but), 1e-3), 0.5, 4)), 3))
    return r


def compresse(src, dst, q, tmp):
    """GLB -> GLB : images réencodées puis maillages par gltfpack (nœuds, matières et UV1 gardés)."""
    G = Glb(src)
    g, R = G.g, roles(G.g)
    ext = "KHR_texture_basisu" if q.ktx else "EXT_texture_webp"
    for m in g["materials"]:
        t = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if t and m["name"].startswith("feuillage"):
            d = g["textures"][t["index"]]
            i = d["source"] if "source" in d else next(iter(d["extensions"].values()))["source"]
            a = cv2.imdecode(np.frombuffer(G.view(g["images"][i]["bufferView"]), "u1"), cv2.IMREAD_UNCHANGED)
            if a.ndim == 3 and a.shape[2] == 4 and a.shape[0] % 16 == a.shape[1] % 16 == 0:
                m.setdefault("extras", {})["couverture"] = couverture(a[..., 3])
    # Une image par usage (rarement deux) ; l'extension remplace la source.
    vues = {im["bufferView"] for im in g["images"]}
    data = {}
    for i, t in enumerate(g["textures"]):
        s = t.pop("source", None)
        if s is None:
            s = next(iter(t.get("extensions", {}).values()))["source"]
        if s not in data:
            data[s] = image(G.view(g["images"][s]["bufferView"]), R.get(i, "couleur"), q, tmp)
        t["extensions"] = {ext: dict(source=s)}
    b = bytearray()
    for i, v in enumerate(g["bufferViews"]):
        if i in vues:
            continue
        d = G.view(i)
        b += b"\0" * (-len(b) % 4)
        v.update(buffer=0, byteOffset=len(b), byteLength=len(d))
        b += d
    for s, im in enumerate(g["images"]):
        if s not in data:
            data[s] = (b"\0" * 4, "image/png")
        d, mime = data[s]
        b += b"\0" * (-len(b) % 4)
        g["bufferViews"][im["bufferView"]] = dict(buffer=0, byteOffset=len(b), byteLength=len(d))
        im["mimeType"] = mime
        b += d
    if g["textures"]:
        g["extensionsUsed"] = sorted({*g.get("extensionsUsed", []), ext})
        g["extensionsRequired"] = sorted({*g.get("extensionsRequired", []), ext})
    for k in ("images", "textures", "samplers", "materials"):
        if not g.get(k):
            g.pop(k, None)
    copies = marque(g)
    ecrit_brut(f"{tmp}/m.glb", g, b)
    # Un horizon à des kilomètres étirerait la grille des positions entières jusqu'au mètre, des toits à 500 m jusqu'au centimètre : décimales dans ce cas.
    large = max((abs(x) for m in g["meshes"] for q in m["primitives"] for a in [g["accessors"][q["attributes"]["POSITION"]]] for x in a["min"] + a["max"]), default=0)
    pack(f"{tmp}/m.glb", dst, ["-kn", "-km", "-ke", "-kv", "-vtf", *(["-vpf"] if large > 300 else []), "-vp", "16", "-vn", "10", "-vc", "10", "-cc"])
    if copies:
        demarque(dst, copies)


INST = "EXT_mesh_gpu_instancing"


def du_ciel(G):
    """Numéros des nœuds vus du ciel seulement."""
    r = set()
    for i, n in enumerate(G.g["nodes"]):
        if "mesh" in n:
            c = {G.matiere(p)["name"].startswith("ciel_") for p in G.g["meshes"][n["mesh"]]["primitives"]}
            assert len(c) == 1, f"{n.get('name')} : matières du ciel et de la rue mêlées"
            if c.pop():
                r.add(i)
    return r


def extrait(G, garde, dst):
    """Écrit un GLB avec ces seuls nœuds (sans hiérarchie), et seulement les maillages, matières et images dont ils se servent."""
    g = json.loads(json.dumps(G.g))
    if any("children" in n for n in g["nodes"]):
        raise SystemExit(f"{dst} : nœuds emboîtés, à mettre à plat d'abord")
    vus = {k: {} for k in ("meshes", "materials", "textures", "samplers", "images", "accessors", "bufferViews")}
    num = lambda k, i: vus[k].setdefault(i, len(vus[k]))
    N = [g["nodes"][i] for i in sorted(garde)]
    for n in N:
        if "mesh" in n:
            n["mesh"] = num("meshes", n["mesh"])
        for a in [n.get("extensions", {}).get(INST, {}).get("attributes", {})]:
            a.update({k: num("accessors", v) for k, v in a.items()})
    M = [g["meshes"][i] for i in vus["meshes"]]
    for p in (p for m in M for p in m["primitives"]):
        p["attributes"] = {k: num("accessors", v) for k, v in p["attributes"].items()}
        for k, l in (("indices", "accessors"), ("material", "materials")):
            if k in p:
                p[k] = num(l, p[k])
    A = [g["accessors"][i] for i in vus["accessors"]]

    def textures(d):
        for k, v in d.items():
            if isinstance(v, dict) and k != "extras":
                if k.endswith("Texture"):
                    v["index"] = num("textures", v["index"])
                textures(v)

    mat = [g["materials"][i] for i in vus["materials"]]
    for m in mat:
        textures(m)
    T = [g["textures"][i] for i in vus["textures"]]
    for t in T:
        if "sampler" in t:
            t["sampler"] = num("samplers", t["sampler"])
        for d in (t, *t.get("extensions", {}).values()):
            if "source" in d:
                d["source"] = num("images", d["source"])
    im = [g["images"][i] for i in vus["images"]]
    for a in (*A, *im):
        if "bufferView" in a:
            a["bufferView"] = num("bufferViews", a["bufferView"])
    b, V = bytearray(), []
    for i in vus["bufferViews"]:
        d = G.view(i)
        b += b"\0" * (-len(b) % 4)
        V.append({**g["bufferViews"][i], "buffer": 0, "byteOffset": len(b), "byteLength": len(d)})
        b += d
    g.update(nodes=N, scenes=[dict(nodes=list(range(len(N))))], scene=0, meshes=M, materials=mat, textures=T, images=im, accessors=A, bufferViews=V,
             samplers=[g["samplers"][i] for i in vus["samplers"]])
    ecrit_brut(dst, g, b)


def marque(g):
    """gltfpack oublie les distances (extras) des nœuds de copies : elles voyagent dans le nom des matières. Renvoie les copies par niveau."""
    faits, copies = {}, {}
    for n in g["nodes"]:
        e = n.get("extras") or {}
        if INST not in n.get("extensions", {}) or "max" not in e:
            continue
        t = f"@{e.get('lod', 0)}@{e.get('min', 0)}@{e['max']}"
        c = g["accessors"][n["extensions"][INST]["attributes"]["TRANSLATION"]]["count"]
        if ("maille", n["mesh"], t) not in faits:
            m = json.loads(json.dumps(g["meshes"][n["mesh"]]))
            for q in m["primitives"]:
                k = (q["material"], t)
                if k not in faits:
                    a = json.loads(json.dumps(g["materials"][q["material"]]))
                    a["name"] += t
                    g["materials"].append(a)
                    faits[k] = len(g["materials"]) - 1
                q["material"] = faits[k]
            g["meshes"].append(m)
            faits["maille", n["mesh"], t] = len(g["meshes"]) - 1
        n["mesh"] = faits["maille", n["mesh"], t]
        copies[t] = copies.get(t, 0) + c * len(g["meshes"][n["mesh"]]["primitives"])
    return copies


def demarque(path, copies):
    """Rend les distances aux nœuds et les matières d'origine aux maillages."""
    G = Glb(path)
    g, base, vus = G.g, {}, {}
    noms = [m.get("name", "") for m in g["materials"]]
    for i, n in enumerate(noms):
        base.setdefault(n.split("@")[0], i)
    for n in g["nodes"]:
        if "mesh" not in n:
            continue
        P = g["meshes"][n["mesh"]]["primitives"]
        t = {noms[q["material"]].partition("@")[2] for q in P if "material" in q}
        if t == {""} or not t:
            continue
        assert len(t) == 1, f"{path} : niveaux mêlés {t}"
        t = t.pop()
        lod, mini, maxi = (float(x) for x in t.split("@"))
        n["extras"] = dict(lod=int(lod), min=mini, max=maxi)
        c = g["accessors"][n["extensions"][INST]["attributes"]["TRANSLATION"]]["count"] if INST in n.get("extensions", {}) else 1
        vus["@" + t] = vus.get("@" + t, 0) + c * len(P)
    for m in g["meshes"]:
        for q in m["primitives"]:
            if "material" in q:
                q["material"] = base[noms[q["material"]].split("@")[0]]
    for i, n in enumerate(noms):
        g["materials"][i]["name"] = n.split("@")[0]
    if vus != copies:
        raise SystemExit(f"{path} : copies sans niveau de détail, {copies} attendues, {vus} trouvées")
    ecrit_brut(path, g, G.bin)


def ecrit_brut(path, g, b):
    import struct

    b += b"\0" * (-len(b) % 4)
    g["buffers"] = [dict(byteLength=len(b)), *g.get("buffers", [])[1:]]  # le second : tampon de secours de meshopt
    j = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + bytes(b))


def pack(src, dst, args):
    r = subprocess.run(["node", str(GLTFPACK), "-i", str(src), "-o", str(dst), *args], capture_output=True, text=True)
    if r.returncode or not Path(dst).exists():
        raise SystemExit(f"gltfpack : {r.stdout}\n{r.stderr}")
    for l in (r.stdout + r.stderr).splitlines():
        if "arning" in l:
            print("  ", l)


# ---------------------------------------------------------------- collision

def lots_monde(entree):
    """{lot: [(nom de matière, triangles en repère local, identifiant de nœud)]}"""
    out = {}
    for f in sorted(entree.glob("*.glb")):
        G = Glb(f)
        out[f.stem] = [(G.matiere(p)["name"], local(tableau(G, p, M)["P"]), i) for i, (n, M) in enumerate(G.noeuds()) if not niveau(n)
                       for p in G.g["meshes"][n["mesh"]]["primitives"] if p.get("mode", 4) == 4 and not G.matiere(p)["name"].startswith("ciel_")]
    return out


def prisme(poly, z0, z1):
    """Prisme fermé (sans fond) d'un polygone shapely."""
    from shapely import constrained_delaunay_triangles

    T = []
    for p in getattr(poly, "geoms", [poly]):
        if p.is_empty or p.geom_type != "Polygon":
            continue
        for j, r in enumerate((p.exterior, *p.interiors)):
            a = np.array(r.coords)[:, :2]
            a = a if r.is_ccw == (j == 0) else a[::-1]
            for (x0, y0), (x1, y1) in zip(a[:-1], a[1:]):
                A, B, C, D = (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)
                T += [(A, B, C), (A, C, D)]
        for t in constrained_delaunay_triangles(p).geoms:
            q = np.array(t.exterior.coords)[:3, :2]
            if (q[1] - q[0])[0] * (q[2] - q[0])[1] - (q[1] - q[0])[1] * (q[2] - q[0])[0] < 0:
                q = q[::-1]
            T.append([(*k, z1) for k in q])
    return T


class Sol:
    """Hauteur du sol sur une grille : la plus haute face tournée vers le haut à moins de 50 cm de la plus basse."""

    def __init__(self, T, pas=0.2):
        x0, y0, x1, y1 = ZONE
        self.pas, self.o, self.n = pas, (x0, y0), (int((x1 - x0) / pas) + 1, int((y1 - y0) / pas) + 1)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        T = T[n[:, 2] > 0.55 * np.linalg.norm(n, axis=1)]
        T = T[T[:, :, 2].max(1) < np.percentile(T[..., 2], 50) + 2]
        bas = self.trace(T, False)
        c = np.nan_to_num(self.lit(bas, T.mean(1)), nan=1e9)
        self.z = self.trace(T[T[..., 2].max(1) < c + 0.5], True)

    def trace(self, T, haut):
        """Hauteur la plus grande (ou la plus petite) des triangles à chaque nœud de la grille."""
        z = np.full(self.n[::-1], -np.inf if haut else np.inf)
        for t in T:
            a = (t[:, :2] - self.o) / self.pas
            i0, j0 = np.maximum(np.ceil(a.min(0) - 1e-6), 0).astype(int)
            i1, j1 = np.minimum(np.floor(a.max(0) + 1e-6), np.array(self.n) - 1).astype(int)
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
            (ax, ay), (bx, by), (cx, cy) = a
            d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(d) < 1e-12:
                continue
            u = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / d
            v = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / d
            w = 1 - u - v
            m = (u > -1e-6) & (v > -1e-6) & (w > -1e-6)
            h = u * t[0, 2] + v * t[1, 2] + w * t[2, 2]
            s = z[j0:j1 + 1, i0:i1 + 1]
            s[m] = np.maximum(s[m], h[m]) if haut else np.minimum(s[m], h[m])
        z[~np.isfinite(z)] = np.nan
        return z

    def lit(self, z, p):
        i = np.clip(np.round((p[..., 0] - self.o[0]) / self.pas).astype(int), 0, self.n[0] - 1)
        j = np.clip(np.round((p[..., 1] - self.o[1]) / self.pas).astype(int), 0, self.n[1] - 1)
        return z[j, i]

    def triangles(self):
        z = self.z.copy()
        # Petits trous (plaques, pieds de poteau) rebouchés.
        trou = np.isnan(z)
        lab, _ = ndimage.label(trou)
        s = np.bincount(lab.ravel())
        petit = trou & (s[lab] < 60)
        idx = ndimage.distance_transform_edt(trou, return_distances=False, return_indices=True)
        z[petit] = z[tuple(idx)][petit]
        self.z = z
        X = self.o[0] + np.arange(self.n[0]) * self.pas
        Y = self.o[1] + np.arange(self.n[1]) * self.pas
        P = np.stack([*np.meshgrid(X, Y), z], -1)
        A, B, C, D = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
        T = np.concatenate([np.stack([A, B, C], -2).reshape(-1, 3, 3), np.stack([A, C, D], -2).reshape(-1, 3, 3)])
        return T[~np.isnan(T).any((1, 2))]


def amas(P, pas=0.18):
    """Regroupe des points par cases voisines en plan. Renvoie la liste des groupes."""
    ij = np.floor(P[:, :2] / pas).astype(int)
    ij -= ij.min(0)
    m = np.zeros(ij.max(0) + 1, bool)
    m[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(m, np.ones((3, 3)))
    l = lab[ij[:, 0], ij[:, 1]]
    o = np.argsort(l, kind="stable")  # un seul tri : bien plus rapide qu'un passage par groupe
    return np.split(P[o], np.searchsorted(l[o], np.arange(2, n + 1)))


def seme(T, pas=0.12):
    """Points semés sur des triangles : leurs sommets et l'intérieur des grands."""
    P = [T.reshape(-1, 3)]
    L = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1)
    for t in T[L > pas]:
        n = min(int(math.ceil(np.linalg.norm(np.roll(t, -1, 0) - t, axis=1).max() / pas)), 60)
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        a, b = a[a + b <= n] / n, b[a + b <= n] / n
        P.append(t[0] + a[:, None] * (t[1] - t[0]) + b[:, None] * (t[2] - t[0]))
    return np.concatenate(P)


def collision(L, tmp, dst, vue, annee):
    from shapely import concave_hull
    from shapely.geometry import MultiPoint, Point, Polygon, box
    from shapely.ops import unary_union

    M, obst = {}, []
    ts = np.concatenate([t for _, t, _ in L["sol"]]) if "sol" in L else np.array([[(20, 70, 2.6), (100, 70, 2.6), (100, 180, 2.6)], [(20, 70, 2.6), (100, 180, 2.6), (20, 180, 2.6)]], "f8")
    sol = Sol(ts)
    M["sol_rue"] = sol.triangles()
    zsol = float(np.nanmedian(sol.z))

    def haut(P):
        """Hauteur de points au-dessus du sol."""
        h = sol.lit(sol.z, P)
        return P[:, 2] - np.where(np.isnan(h), zsol, h)

    def objets(nom, T, zmin, zmax, serre, monte):
        """Volumes verticaux autour des amas de matière entre zmin et zmax au-dessus du sol."""
        out = []
        P = seme(T)
        h = haut(P)
        P = P[(h > zmin) & (h < zmax) & (np.abs(P[:, 0] - 60) < 24) & (np.abs(P[:, 1] - 123) < 39)]
        for g in amas(P) if len(P) else []:
            if len(g) < 3:
                continue
            q = MultiPoint(np.unique(np.round(g[:, :2], 2), axis=0))
            c = (q.convex_hull if len(g) < 12 or q.convex_hull.area < 0.3 else concave_hull(q, ratio=serre)).buffer(0.03, quad_segs=1).simplify(0.03)
            z = g[:, 2].max()
            b = zsol - 0.4
            out += prisme(c, b, max(z, b + 0.4) + monte)
            obst.append(c)
        if out:  # une même matière revient dans plusieurs nœuds : on ajoute, sans remplacer
            M[nom] = np.concatenate([M[nom], out]) if nom in M else np.array(out)

    # Bâtiments : emprises à pleine hauteur, plus le relief des façades modelées.
    faits = {i for l in L for i in BATI.get(l, [])}
    T, emprises = [], []
    for i, g, z0, z1 in batis(annee):
        g = g.buffer(-0.06 if i not in faits and not annee else -0.25, join_style="mitre").simplify(0.04)
        T += prisme(g, 0.5, z0 + (z1 - z0) * 0.92)
        emprises.append(g)
    M["mur_masses"] = np.array(T)
    for l in L:
        if l not in ("f1", "f2", "f3", "decor"):
            continue
        G = []
        for nom, t, _ in L[l]:
            d = (t.max(1) - t.min(1)).max(1)
            G.append(t[(d > 0.35)])
        t = np.concatenate(G)
        if len(t):
            M[f"mur_{l}"] = t
            c = haut(t.reshape(-1, 3)).reshape(-1, 3).min(1) < 2.2
            for g in amas(seme(t[c], 0.15), 0.2) if c.any() else []:
                u = unary_union([box(x, y, x + 0.25, y + 0.25) for x, y in np.unique(np.floor(g[:, :2] / 0.25), axis=0) * 0.25])
                obst.append(u)
    if "sol" in L:  # mobilier livré avec le sol : ce qui dépasse 75 cm bloque
        for nom, t, _ in L["sol"]:
            objets(f"mur_sol_{nom}", t, 0.75, 3, 0.4, 0)
    for l in ("vehicules",):
        if l in L:
            objets(f"mur_{l}", np.concatenate([t for _, t, _ in L[l]]), 0.18, 3, 0.35, 0)
    if "vegetation" in L:
        bois = [t for n, t, _ in L["vegetation"] if not n.startswith("feuillage")]
        if bois:
            objets("mur_troncs", np.concatenate(bois), 0.75, 1.8, 0.4, 1.5)
        F = [t for n, t, _ in L["vegetation"] if n.startswith("feuillage")]
        if F:  # arbustes : assez de feuilles à hauteur d'homme
            c = np.concatenate(F).mean(1)
            h = haut(c)
            c = c[(h > 0.3) & (h < 1.4)]
            ij, n = np.unique(np.floor(c[:, :2] / 0.4).astype(int), axis=0, return_counts=True) if len(c) else (np.zeros((0, 2)), np.zeros(0))
            ij = ij[n >= 14]
            if len(ij):
                u = unary_union([box(x * 0.4, y * 0.4, x * 0.4 + 0.4, y * 0.4 + 0.4) for x, y in ij]).buffer(0.05, join_style="mitre").simplify(0.1)
                M["mur_arbustes"] = np.array(prisme(u, zsol - 0.4, zsol + 1.5))
                obst.append(u)

    # Zone de marche : sol dégagé des bâtiments, morceau qui contient l'axe de la rue.
    axe = np.array([(48.0, 150.0), (56.5, 126.0), (66.0, 92.0)])
    ok = ~np.isnan(sol.z)
    j, i = np.nonzero(ok)
    d = sol.pas / 2 + 0.02  # les rangées se recouvrent
    dallage = unary_union([box(ZONE[0] + a * sol.pas - d, ZONE[1] + b * sol.pas - d, ZONE[0] + c * sol.pas + d, ZONE[1] + b * sol.pas + d)
                           for b in np.unique(j) for a, c in _suites(i[j == b])])
    libre = dallage.buffer(-0.15).difference(unary_union(emprises).buffer(0.35)).intersection(box(*ZONE))
    from shapely.geometry import LineString

    parts = sorted(getattr(libre, "geoms", [libre]), key=lambda p: -p.intersection(LineString(axe)).length)
    marche = Polygon(parts[0].exterior).simplify(0.12)
    if marche.area < 60:
        raise SystemExit(f"zone de marche trop petite : {marche.area:.1f} m2")
    # Départ : la vue de contrôle « rue, vers le sud », les pieds sur le sol.
    v = vue
    x, y = v["c"][:2]
    z = float(sol.lit(sol.z, np.array([x, y])))
    libre_a = Point(x, y).distance(unary_union([o.buffer(0) for o in obst])) if obst else 9
    if not marche.contains(Point(x, y)) or np.isnan(z) or libre_a < 0.35:
        print(f"ATTENTION : départ encombré ({libre_a:.2f} m du premier obstacle), la page prendra le point libre le plus proche")
    depart = dict(x=round(x, 2), y=round((zsol if np.isnan(z) else z) + OEIL, 2), z=round(-y, 2), az=v["az"], el=v["el"])

    E = Ecrit()
    web = lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)
    n = 0
    for k, t in M.items():
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a = np.linalg.norm(fn, axis=1)
        t, fn = t[a > 1e-7], fn[a > 1e-7]
        w = web(t)
        fw = np.zeros_like(w)
        fw[..., 1] = 1  # normales constantes : sommets bien soudés
        k = k.replace(" ", "_")
        E.noeud(k, E.maillage(k, [E.prim(w, fw)]))
        n += len(t)
    E.ecrit(f"{tmp}/c.glb")
    avant = n
    pack(f"{tmp}/c.glb", dst, ["-kn", "-si", "0.25", "-se", "0.0006", "-vp", "16", "-cc"])
    print(f"collision : {avant} triangles avant simplification, {Path(dst).stat().st_size / 1e3:.0f} ko, {', '.join(M)}")
    return depart, [[round(a, 2), round(-b, 2)] for a, b in marche.exterior.coords[:-1]]


def _suites(i):
    """Suites d'entiers consécutifs -> (début, fin)."""
    i = np.sort(i)
    c = np.flatnonzero(np.diff(i) > 1)
    return zip(np.r_[i[0], i[c + 1]], np.r_[i[c], i[-1]])


# ---------------------------------------------------------------- grain de près

def details(out):
    """Rouge : écart de clarté (0,5 = neutre) ; vert, bleu : normale. Bords fondus pour se répéter."""
    d = WORK / "tiers" / "moteur" / "detail"
    d.mkdir(parents=True, exist_ok=True)
    for nom, (src, cote) in DETAIL.items():
        dst = d / f"detail_{nom}.webp"
        if not dst.exists():
            I = []
            for k in ("diff", "nor_gl"):
                f = d / f"{src}_{k}_2k.jpg"
                if not f.exists():
                    q = urllib.request.Request(f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{src}/{f.name}", headers={"User-Agent": "Mozilla/5.0"})
                    f.write_bytes(urllib.request.urlopen(q, timeout=120).read())
                I.append(cv2.imread(str(f)).astype("f4") / 255)
            n = round(1.12 / cote * 2048)  # 1 m utile et 12 cm de fondu
            pave = n <= 2048
            a = np.concatenate([(I[0] ** 2.2).mean(-1, keepdims=True), I[1][..., 2:0:-1]], -1)
            a = a[:n, :n] if pave else a
            a = cv2.resize(a, (1147, 1147) if pave else (1024, 1024), interpolation=cv2.INTER_AREA if n > 1147 else cv2.INTER_CUBIC)
            if pave:
                w = np.linspace(0, 1, 123)[:, None, None]
                w = w * w * (3 - 2 * w)
                a[:123] = a[:123] * w + a[1024:] * (1 - w)
                a = a[:1024]
                w = w.transpose(1, 0, 2)
                a[:, :123] = a[:, :123] * w + a[:, 1024:] * (1 - w)
                a = a[:, :1024]
            c3 = np.tile(a, (3, 3, 1))
            bas = cv2.GaussianBlur(c3, (0, 0), 24)[1024:2048, 1024:2048]
            L = a[..., 0] / np.maximum(bas[..., 0], 1e-3) - 1
            L *= 0.16 / max(L.std(), 1e-3) if L.std() > 0.16 else 1
            N = a[..., 1:] - bas[..., 1:]
            r = np.stack([0.5 + L * 0.5, 0.5 + N[..., 0], 0.5 + N[..., 1]], -1).clip(0, 1)
            cv2.imwrite(str(dst), np.round(r[..., ::-1] * 255).astype("u1"), [cv2.IMWRITE_WEBP_QUALITY, 92])
        (out / dst.name).write_bytes(dst.read_bytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entree", default=ROOT / "build" / "rue", type=Path)
    p.add_argument("--sortie", default=ROOT / "web" / "public" / "rue", type=Path)
    p.add_argument("--vues", type=Path, help="points de vue ; par défaut vues.json, ou vues-<année>.json s'il existe")
    p.add_argument("--annee", type=int, help="bâtiments alentour de cette année ; lue dans le nom de l'entrée (rue-1932)")
    p.add_argument("--ktx", action="store_true", help="textures KTX2 UASTC, plus lourdes, si l'encodeur est là")
    p.add_argument("--webp", type=int, default=88)
    q = p.parse_args()
    annee = q.annee or annee_de(q.entree)
    if q.vues is None:
        q.vues = ROOT / "data" / "rue" / (f"vues-{annee}.json" if annee else "vues.json")
    if annee and q.sortie.resolve() == (ROOT / "web" / "public" / "rue").resolve():
        raise SystemExit(f"{annee} : donner --sortie web/public/rue-{annee}")
    if q.ktx and not (KTX / "bin" / "ktx").exists():
        print("encodeur KTX absent : WebP")
        q.ktx = False
    src = {f.stem: f for f in q.entree.glob("*.glb")}
    if not src:
        raise SystemExit(f"aucun GLB dans {q.entree}")
    q.sortie.mkdir(parents=True, exist_ok=True)
    for f in q.sortie.glob("*"):
        if f.is_file():
            f.unlink()
    lum = q.entree / "lumiere"
    info = json.loads((lum / "lumiere.json").read_text()) if (lum / "lumiere.json").exists() else None
    if info:
        for f in ("lumiere.json", "ciel_couvert.webp", "ciel_soleil.webp", "nues_couvert.webp", "nues_soleil.webp", "sondes_couvert.webp", "sondes_soleil.webp", "masses.bin"):
            if f.startswith("nues_") and not (lum / f).exists():
                (q.sortie / f).unlink(missing_ok=True)  # lumière cuite avant les nuages : la page garde l'ancien ciel
                continue
            (q.sortie / f).write_bytes((lum / f).read_bytes())
    else:
        print("sans lumière cuite : lancer pipeline/rue/lumiere.py")
    details(q.sortie)
    glb, tot = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for lot in sorted(src, key=lambda l: (ORDRE.index(l) if l in ORDRE else 5, l)):
            f, e = lum / f"{lot}.glb", dict(fichier=f"{lot}.glb")
            cuit = f.exists() and f.stat().st_mtime >= src[lot].stat().st_mtime
            if not cuit:
                print(f"ATTENTION {lot} : lumière absente ou plus ancienne que le modèle, éclairé par les sondes")
            f = f if cuit else src[lot]
            G = Glb(f)
            if haut := du_ciel(G):
                extrait(G, haut, f"{tmp}/{HAUT}.glb")
                extrait(G, set(range(len(G.g["nodes"]))) - haut, f"{tmp}/{lot}.glb")
                f = f"{tmp}/{lot}.glb"
            compresse(f, q.sortie / f"{lot}.glb", q, tmp)
            e.update(octets=(q.sortie / f"{lot}.glb").stat().st_size, premiere=lot not in APRES)
            if cuit and info and lot in info["lots"]:
                e["cartes"] = {}
                for l in ("couvert", "soleil"):
                    n = f"{lot}_{l}.webp"
                    (q.sortie / n).write_bytes((lum / n).read_bytes())
                    e["cartes"][l] = n
                e["echelle"] = info["lots"][lot]["echelle"]
            glb.append(e)
            tot += e["octets"]
            print(f"{lot} : {src[lot].stat().st_size / 1e6:.1f} -> {e['octets'] / 1e6:.2f} Mo", flush=True)
        if Path(f"{tmp}/{HAUT}.glb").exists():
            compresse(f"{tmp}/{HAUT}.glb", q.sortie / f"{HAUT}.glb", q, tmp)
            glb.append(dict(fichier=f"{HAUT}.glb", octets=(q.sortie / f"{HAUT}.glb").stat().st_size, premiere=False, dernier=True))
            print(f"{HAUT} : {glb[-1]['octets'] / 1e6:.2f} Mo, chargé en dernier", flush=True)
        # Voitures et passants : pas de lumière cuite, chargés quand la rue est complète.
        vie = q.entree / "vie" / "vie.glb"
        if vie.exists():
            compresse(vie, q.sortie / "vie.glb", q, tmp)
            print(f"vie : {vie.stat().st_size / 1e6:.1f} -> {(q.sortie / 'vie.glb').stat().st_size / 1e6:.2f} Mo", flush=True)
        V = json.loads(q.vues.read_text())["vues"]
        depart, marche = collision(lots_monde(q.entree), tmp, q.sortie / "collision.glb", V.get(DEPART) or next(iter(V.values())), annee)
    vues = {}
    for k, v in V.items():  # champ horizontal d'une image 900 x 700 -> champ vertical de la caméra
        x, y, z = v["c"]
        vues[k] = dict(x=x, y=z, z=-y, az=v["az"], el=v["el"], fov=round(2 * math.degrees(math.atan(math.tan(math.radians(v["fov"] / 2)) * 700 / 900)), 3))
    s = dict(version=1, glb=glb, collision="collision.glb", depart=depart, vues=vues, marche=marche)
    if (q.sortie / "vie.glb").exists():
        s["vie"] = dict(fichier="vie.glb", octets=(q.sortie / "vie.glb").stat().st_size)
    (q.sortie / "scene.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    poids = sum(f.stat().st_size for f in q.sortie.glob("*")) / 1e6
    print(f"{q.sortie} : {poids:.1f} Mo en tout, départ {depart}, marche {len(marche)} points")
    if poids > 40:
        print("ATTENTION : plus de 40 Mo")


if __name__ == "__main__":
    main()
