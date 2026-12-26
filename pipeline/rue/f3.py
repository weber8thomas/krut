"""Lot F3 : 3c rue des Forges (2B813066), immeuble de 1958 en enduit blanc et parme.

    PYTHONPATH=pipeline python pipeline/rue/f3.py [--textures]     -> build/rue/f3.glb

Deux temps : les textures (orthophotos redressées sur le vrai relief, nettoyées, rangées dans un atlas gardé dans data/work/f3/),
puis la géométrie. --textures refait l'atlas. Façade ouest : u depuis a (gauche vu de la rue), d vers la rue, z local.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import projection as P  # noqa: E402
from calage import rectify, sample  # noqa: E402
from config import ROOT, WORK  # noqa: E402

cv2.setNumThreads(2)
TMP = WORK / "f3"
TEX = ROOT / "assets" / "textures"
OUT = ROOT / "build" / "rue" / "f3.glb"
PX = 180
AT = 4096
GRAIN = .8
PXS = 90  # mur sud, vu de plus loin et derrière un arbre


# --------------------------------------------------------------------------------------------------- outils communs (repris par decor.py)
class Plan:
    """Repère d'un mur : u le long de a -> b, d vers la rue, z."""

    def __init__(self, a, b):
        self.a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
        self.L = float(np.linalg.norm(b - self.a))
        self.t = (b - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])

    def p(self, u, z, d=0.0):
        u, z, d = np.broadcast_arrays(np.asarray(u, "f8"), np.asarray(z, "f8"), np.asarray(d, "f8"))
        q = self.a + self.t * u[..., None] + self.n * d[..., None]
        return np.concatenate([q, z[..., None]], -1)

    def h(self, u, d=0.0):
        return tuple(self.a + self.t * u + self.n * d)


class Sac:
    """Triangles par matière. Un quadrilatère se donne dans le sens direct vu de l'extérieur."""

    def __init__(self):
        self.g, self.vitres = {}, []

    def add(self, mat, p, uv, n=None):
        p, uv = np.asarray(p, "f8").reshape(-1, 3, 3), np.asarray(uv, "f8").reshape(-1, 3, 2)
        c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        L = np.linalg.norm(c, axis=1)
        ok = L > 1e-9
        n = np.repeat((c / np.maximum(L, 1e-12)[:, None])[:, None], 3, 1) if n is None else np.asarray(n, "f8").reshape(-1, 3, 3)
        self.g.setdefault(mat, []).append((p[ok], uv[ok], n[ok]))

    def quads(self, mat, q, uv, n=None):
        q, uv = np.asarray(q, "f8").reshape(-1, 4, 3), np.asarray(uv, "f8").reshape(-1, 4, 2)
        i = [0, 1, 2, 0, 2, 3]
        self.add(mat, q[:, i], uv[:, i], None if n is None else np.asarray(n, "f8").reshape(-1, 4, 3)[:, i])

    def vitre(self, nom, o, x, y, extras=None):
        """Vitre : coin bas gauche vu de la rue, vecteurs largeur et hauteur. Un seul carré partagé, un nœud par vantail."""
        self.vitres.append((nom, np.asarray(o, "f8"), np.asarray(x, "f8"), np.asarray(y, "f8"), extras or {}))

    def ntri(self):
        return sum(len(a[0]) for v in self.g.values() for a in v) + 2 * len(self.vitres)


def web(v):
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def ecrire(path, sac, mats, images, nom):
    """GLB : images = {nom: octets JPEG ou PNG}, mats = {nom: dict glTF où les textures portent un nom d'image et, facultatif, une répétition}."""
    B, views, acc = bytearray(), [], []

    def view(data, target=None):
        while len(B) % 4:
            B.append(0)
        v = dict(buffer=0, byteOffset=len(B), byteLength=len(data))
        if target:
            v["target"] = target
        B.extend(data)
        views.append(v)
        return len(views) - 1

    def accessor(a, target, mm=False):
        a = np.ascontiguousarray(a)
        d = dict(bufferView=view(a.tobytes(), target), componentType={"f4": 5126, "u2": 5123, "u4": 5125}[a.dtype.str[1:]], count=len(a),
                 type="SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}")
        if mm:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        acc.append(d)
        return len(acc) - 1

    noms = list(images)
    imgs = [dict(name=k, mimeType="image/png" if images[k][:4] == b"\x89PNG" else "image/jpeg", bufferView=view(images[k])) for k in noms]
    ext = set()

    def tex(t):
        r = dict(index=noms.index(t["img"]))
        if "rep" in t:
            ext.add("KHR_texture_transform")
            s = t["rep"]
            r["extensions"] = {"KHR_texture_transform": dict(scale=[s, s] if np.isscalar(s) else list(s))}
        if "scale" in t:
            r["scale"] = t["scale"]
        return r

    M = []
    for k, m in mats.items():
        q = dict(name=k, pbrMetallicRoughness=dict(baseColorFactor=[*m.get("color", (1, 1, 1)), 1], metallicFactor=m.get("metal", 0.0), roughnessFactor=m.get("rough", 1.0)))
        if "base" in m:
            q["pbrMetallicRoughness"]["baseColorTexture"] = tex(m["base"])
        if "orm" in m:
            q["pbrMetallicRoughness"]["metallicRoughnessTexture"] = tex(m["orm"])
        if "normal" in m:
            q["normalTexture"] = tex(m["normal"])
        if m.get("alpha"):
            q["alphaMode"] = "BLEND"
        if m.get("deux"):
            q["doubleSided"] = True
        M.append(q)
    mn, nodes, meshes = list(mats), [], []
    prims = []
    for k, L in sac.g.items():
        p, uv, n = (np.concatenate([a[i] for a in L]).reshape(-1, w) for i, w in ((0, 3), (1, 2), (2, 3)))
        A = np.c_[web(p).astype("f4"), web(n).round(3).astype("f4"), uv.astype("f4")]
        A[A == 0] = 0
        key = A.view(np.dtype((np.void, A.shape[1] * 4))).ravel()
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        A, inv = A[first], inv.ravel()
        prims.append((k, dict(attributes=dict(POSITION=accessor(A[:, :3], 34962, True), NORMAL=accessor(A[:, 3:6], 34962), TEXCOORD_0=accessor(A[:, 6:], 34962)),
                              indices=accessor(inv.astype("u4" if len(A) > 65535 else "u2"), 34963), material=mn.index(k))))
    for k, pr in prims:
        meshes.append(dict(name=f"{nom}_{k}", primitives=[pr]))
        nodes.append(dict(name=f"{nom}_{k}", mesh=len(meshes) - 1))
    # Vitres : carré unité dans le plan x, y, normale z.
    if sac.vitres:
        at = dict(POSITION=accessor(np.float32([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), 34962, True), NORMAL=accessor(np.float32([[0, 0, 1]] * 4), 34962),
                  TEXCOORD_0=accessor(np.float32([[0, 1], [1, 1], [1, 0], [0, 0]]), 34962))
        ix = accessor(np.uint16([0, 1, 2, 0, 2, 3]), 34963)
        by = {}
        for i, (m, o, x, y, e) in enumerate(sac.vitres):
            if m not in by:
                by[m] = len(meshes)
                meshes.append(dict(name=m, primitives=[dict(attributes=at, indices=ix, material=mn.index(m))]))
            o, x, y = web(o), web(x), web(y)
            z = np.cross(x, y)
            z /= np.linalg.norm(z)
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, o
            nodes.append(dict(name=f"{m}_{i:03d}", mesh=by[m], matrix=T.T.ravel().round(6).tolist(), extras=e))
    g = dict(asset=dict(version="2.0", generator="krut rue"), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=M,
             accessors=acc, bufferViews=views)
    if imgs:
        g |= dict(images=imgs, textures=[dict(source=i, sampler=0) for i in range(len(imgs))], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
    if ext:
        g["extensionsUsed"] = sorted(ext)
    while len(B) % 4:
        B.append(0)
    g["buffers"] = [dict(byteLength=len(B))]
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(B)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(B), 0x004E4942) + bytes(B))


def jpg(im, q=92):
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def ident(L):
    return [next(j for j in P.poses() if j.startswith(i)) for i in L]


def flou(x, s):
    """Flou large, calculé en petit."""
    f = max(1, int(s / 4))
    h, w = x.shape[:2]
    y = cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA) if f > 1 else x
    y = cv2.GaussianBlur(y, (0, 0), s / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR) if f > 1 else y


def grain(S, h, w, s=30, bloc=110):
    """Grain d'une matière (moyenne 1), par carrés tirés au hasard dans un morceau propre et fondus : ni miroir ni répétition visible."""
    S = S / np.maximum(flou(S, s), 1e-4) - 1
    r, bh, bw = np.random.default_rng(h * 7919 + w), min(bloc, S.shape[0]), min(bloc, S.shape[1])
    ph, pw = max(1, bh * 2 // 3), max(1, bw * 2 // 3)
    out, tot = np.zeros((h + 2 * bh, w + 2 * bw, 3), "f4"), np.full((h + 2 * bh, w + 2 * bw), 1e-6, "f4")
    W = np.outer(np.hanning(bh + 2)[1:-1], np.hanning(bw + 2)[1:-1]).astype("f4") ** .5
    for y in range(0, h + bh, ph):
        for x in range(0, w + bw, pw):
            a, b = r.integers(0, S.shape[0] - bh + 1), r.integers(0, S.shape[1] - bw + 1)
            out[y:y + bh, x:x + bw] += S[a:a + bh, b:b + bw] * W[..., None]
            tot[y:y + bh, x:x + bw] += W**2
    return 1 + (out / np.sqrt(tot)[..., None])[bh:bh + h, bw:bw + w]


def combler(im, trou, valide, src, s=30, bord=6):
    """Remplit `trou` : teinte lente reprise des pixels valides autour, grain repris d'un morceau propre `src` (y0, y1, x0, x1) répété en miroir."""
    h, w = trou.shape
    ys, xs = np.where(trou)
    if not len(ys):
        return im
    m = int(6 * s)
    y0, y1, x0, x1 = max(0, ys.min() - m), min(h, ys.max() + m), max(0, xs.min() - m), min(w, xs.max() + m)
    I, T = im[y0:y1, x0:x1], trou[y0:y1, x0:x1]
    V = (valide[y0:y1, x0:x1] & ~T).astype("f4")
    num, den = np.zeros_like(I), np.zeros(I.shape[:2], "f4")
    for k, q in ((1, 1.0), (4, 1e-3), (16, 1e-6)):
        num += q * flou(I * V[..., None], s * k)
        den += q * flou(V, s * k)
    low = num / np.maximum(den, 1e-12)[..., None]
    S = grain(im[src[0]:src[1], src[2]:src[3]], *T.shape, s)
    a = cv2.GaussianBlur(cv2.dilate(T.astype("f4"), np.ones((bord, bord))), (0, 0), bord / 2)[..., None]
    im[y0:y1, x0:x1] = I * (1 - a) + low * S * a
    return im


# --------------------------------------------------------------------------------------------------- relevé (orthophotos du 25 décembre, poses corrigées)
OU = Plan((62.942, 129.289), (69.459, 110.73))
SU = Plan((69.459, 110.73), (77.595, 113.836))
U0, U1, Z0, Z1 = -0.30, 19.70, 2.40, 18.10
UD = .078  # début du mur : bord droit de la chaîne d'angle du 3b, lu sur cinq photos
RUE = [  # fenêtres : bord d'encadrement, bords du passage, bord d'encadrement ; rangs : dessus d'appui, haut du passage, bas et haut de l'encadrement
    (.386, .456, 1.642, 1.721), (2.009, 2.091, 3.241, 3.316), (4.602, 4.700, 5.860, 5.941), (6.227, 6.293, 7.484, 7.566), (8.866, 8.938, 10.133, 10.201), (15.113, 15.178, 16.362, 16.449)]
RANG = [(7.575, 8.98, 7.425, 9.065), (10.405, 11.785, 10.23, 11.868), (13.15, 14.52, 12.945, 14.59), (15.93, 17.335, 15.73, 17.41)]
RDC = [(.379, .480, 1.667, 1.798), (2.307, 2.472, 3.661, 3.849), (4.445, 4.621, 5.800, 5.963), (6.608, 6.773, 7.962, 8.127), (8.767, 8.926, 10.115, 10.286), (15.006, 15.165, 16.362, 16.533), (17.157, 17.322, 18.510, 18.681)]
RDCZ = (4.76, 6.17, 4.52, 6.33)
SUD = [(1.79, 1.14), (3.74, 1.14)]
# Volets au 3 octobre 2025, part ouverte ; "g" ou "d" : vantail en oscillo-battant.
VOLET = [[(1, "g"), (1, "g"), (1, "g"), (1, "g"), (0.13, ""), (1, "")],
         [(0, ""), (0.03, ""), (0.72, ""), (0.12, ""), (0.76, ""), (0.76, "")],
         [(1, "g"), (1, ""), (1, ""), (1, ""), (0.02, ""), (1, "")],
         [(0, ""), (0.86, ""), (1, ""), (1, ""), (0, ""), (0.36, "")]]
VOLET0 = [0.06, 0.06, 0.06, 0.06, 1, 0.06, 0.06]
VSUD = [[0.05, 0], [0, 0], [0.86, 0.35], [0, 0]]
A0, A1 = 10.66, 14.61  # avant-corps
LOG = [  # loggias : bas de l'allège, dessus de la tablette, haut du châssis, bas et haut du bandeau de dalle au-dessous
    (6.70, 7.595, 9.055, 6.36, 6.70), (9.47, 10.405, 11.75, 9.055, 9.49), (12.16, 13.165, 14.53, 11.745, 12.18), (14.95, 15.965, 17.31, 14.525, 14.965)]
SOUP = [(2.76, 3.43, 3.08, 3.60), (7.03, 7.68, 3.10, 3.61), (17.50, 18.17, 3.00, 3.60)]
D_PAR, D_BAN, D_ALL, D_CHA, D_VIT = 0.875, 0.90, 0.94, 0.90, 0.82  # plans de l'avant-corps


def relief_ouest(z):
    """Saillie du mur, du bandeau et de la corniche selon la hauteur."""
    return np.interp(z, [2.4, 3.655, 3.66, 6.335, 6.34, 6.40, 6.405, 6.60, 6.605, 6.68, 6.70, 17.46, 17.62, 17.72, 17.80, 18.1],
                     [.03, .03, 0, 0, .04, .04, .065, .065, .10, .10, 0, 0, .05, .17, .33, .36])


def relief_avant(u, z):
    d = np.full(u.shape, D_PAR)
    for zb, zt, zh, b0, b1 in LOG:
        d[(z > b0) & (z < b1)] = D_BAN
        d[(z > zt) & (z < zh) & (u > 10.86) & (u < 14.44)] = D_CHA
        d[(z > zb) & (z < zt) & (u > 10.84) & (u < 14.48)] = D_ALL
    return np.where(z > 17.31, np.interp(z, [17.31, 17.50, 17.66, 17.78, 18.1], [D_BAN, D_BAN, D_BAN + .1, D_BAN + .28, D_BAN + .33]), d)


VO = ["152c36c2", "91cfc59b", "b5a6e57e", "fede558d", "ba85c4b0", "fa79b891", "c7122661", "1685d710", "76f53272", "203df806", "24d08469", "eea0818a"]


def grille(u0, u1, z0, z1, px):
    w, h = round((u1 - u0) * px), round((z1 - z0) * px)
    return np.meshgrid(u0 + (np.arange(w) + 0.5) / px, z1 - (np.arange(h) + 0.5) / px)


def ortho(nom, pl, u0, u1, z0, z1, px, d, vues, neuf):
    """Orthophoto sur le relief d(u, z), en lumière linéaire, gardée sur le disque."""
    f = TMP / f"{nom}.npy"
    if f.exists() and not neuf:
        return np.load(f).astype("f4")
    u, z = grille(u0, u1, z0, z1, px)
    im, bad, V = P.ortho(pl.h(u0), pl.h(u1), z0, z1, px, len(vues), depth=-np.broadcast_to(d, u.shape), views=ident(vues), align=False)
    np.save(f, im.astype("f2"))
    cv2.imwrite(str(TMP / f"{nom}.jpg"), P.srgb(im))
    print(nom, im.shape, [(i[:8], round(float(w.mean()), 2)) for i, _, w in V], flush=True)
    return im


# --------------------------------------------------------------------------------------------------- nettoyage
def masque(forme, u0, z1, rects):
    m = np.zeros(forme, bool)
    for a, b, c, d in rects:
        m[max(0, round((z1 - d) * PX)):max(0, round((z1 - c) * PX)), max(0, round((a - u0) * PX)):max(0, round((b - u0) * PX))] = True
    return m


def ouest_propre(brut):
    im = brut.copy()
    F = im.shape[:2]
    R = lambda *r: masque(F, U0, Z1, r)
    src = lambda a, b, c, d: (round((Z1 - d) * PX), round((Z1 - c) * PX), round((a - U0) * PX), round((b - U0) * PX))
    tout = np.ones(F, bool)
    pl = R((U0, U1, Z0, 3.64))
    baies = R(*[(q[0] - .02, q[3] + .02, r[2] - .02, r[3] + .02) for r in RANG for q in RUE], *[(q[0] - .02, q[3] + .02, RDCZ[2] - .02, RDCZ[3]) for q in RDC])
    entree = R((10.86, 14.45, 2.4, 6.34))
    avc = R((10.52, 14.88, 6.70, 18.1))
    pave = src(4.25, 5.95, 2.95, 3.6)
    # Soubassement : voitures, borne et pied du mur.
    autos = R((.42, 2.76, 2.4, 3.66), (3.43, 4.0, 2.4, 3.66), (6.0, 7.75, 2.4, 3.66), (2.6, 3.6, 2.4, 3.05), (7.7, 8.7, 2.4, 3.03), (15.5, 18.32, 2.4, 3.66), (U0, U1, 2.4, 2.90)) & ~entree
    soup = R(*[(a - .02, b + .02, c - .05, d + .02) for a, b, c, d in SOUP])
    net = pl & ~entree & ~R((7.9, 8.45, 2.9, 3.6), (18.6, 19.0, 3.4, 3.7), (U0, .4, 2.4, 3.7), (19.27, U1, 2.4, 3.7)) & ~R(*[(a - .15, b + .15, c - .15, d + .1) for a, b, c, d in SOUP])
    im = combler(im, (autos | soup) & pl, net, pave, 80)
    im = combler(im, (entree | R((-.3, .5, 2.4, 3.64), (19.27, U1, 2.4, 3.64))) & pl, net, pave, 80)
    im[pl] *= np.interp(grille(U0, U1, Z0, Z1, PX)[1][pl], [2.80, 2.98], [.72, 1])[:, None].astype("f4")  # pied du mur sali
    # Haut du soubassement et enduit juste au-dessus, là où passait une voiture.
    enl, eng = src(1.95, 2.25, 4.6, 6.2), src(5.0, 8.5, 3.85, 4.45)
    im = combler(im, R((.95, 1.75, 3.64, 3.85), (15.9, 17.3, 3.645, 3.76), (6.1, 6.7, 3.645, 3.76)), ~pl, eng, 25)
    # Reste d'un lampadaire sur deux teintes d'enduit, puis tuyaux de descente.
    im = combler(im, R((4.16, 4.47, 3.66, 4.95)), R((3.9, 4.47, 3.66, 6.3)) & ~baies, enl, 25)
    im = combler(im, R((4.47, 4.62, 3.66, 4.50)), R((4.47, 6.5, 3.66, 4.45)), eng, 25)
    blanc = src(17.0, 19.1, 9.5, 14.0)
    haut = R((U0, U1, 6.70, 17.46)) & ~avc & ~baies
    im = combler(im, avc, haut, blanc, 40)
    tuy = R((-.3, .42, 6.72, 17.46), (19.27, 19.56, 6.72, 17.46))
    im = combler(im, tuy, haut & ~tuy, blanc, 30)
    for y in range(round((Z1 - 6.72) * PX), round((Z1 - 6.335) * PX)):  # bandeau derrière l'avant-corps
        a, b, n = round((10.50 - U0) * PX), round((14.92 - U0) * PX), round(.75 * PX)
        im[y, a:a + n], im[y, b - n:b] = im[y, a - n:a][::-1], im[y, b:b + n][::-1]
    bas = R((U0, U1, 3.66, 6.33)) & ~baies & ~entree
    for a, b in ((-.3, .36), (19.27, 19.56)):
        t = R((a, b, 3.66, 6.33))
        im = combler(im, t, bas & ~t, enl if a < 1 else eng, 25)
        t = R((a, b, 6.33, 6.72))
        for y in np.where(t.any(1))[0]:  # bandeau : on prolonge la ligne voisine
            x = np.where(t[y])[0]
            k = x[-1] + 1 if a < 1 else x[0] - len(x) - 1
            im[y, x] = im[y, k:k + len(x)]
    # Passages des baies : ton de la pierre, pour que rien ne bave au bord.
    pierre = src(5.0, 5.6, 8.99, 9.05)
    trous = R(*[(q[1] - .01, q[2] + .01, r[0], r[1]) for r in RANG for q in RUE], *[(q[1] - .01, q[2] + .01, RDCZ[0], RDCZ[1]) for q in RDC], (11.13, 14.15, 3.0, 6.17))
    im[trous] = np.median(im[pierre[0]:pierre[1], pierre[2]:pierre[3]].reshape(-1, 3), 0)
    a, b, n, y = round((5.80 - U0) * PX), round((7.962 - U0) * PX), round(.16 * PX), slice(round((Z1 - 6.17) * PX), round((Z1 - 4.77) * PX))
    im[y, a:a + n] = im[y, b:b + n]  # lames restées sur un montant : montant voisin
    # Ombre portée sous l'avant-corps et sous la corniche, relevée à moitié.
    u, z = grille(U0, U1, Z0, Z1, PX)
    s = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    g = 1 + .55 * s((u - 10.5) / .5) * s((14.8 - u) / .5) * s((z - 3.6) / 2.2) * (z < 6.34) + .12 * s((z - 16.9) / .5) * (z < 17.5)
    im *= g[..., None].astype("f4")
    return im


def sud_propre(im, ouest):
    """Mur sud : trop de branches devant pour garder la photo ; peinture et grain du mur ouest, encadrements photographiés."""
    h, w = im.shape[:2]
    u, z = grille(0, 6.9, Z0, Z1, PXS)
    zones = [(z > 6.70), (z > 3.62) & (z < 6.33), (z < 3.62), (z >= 6.33) & (z <= 6.70)]
    K = [(17.0, 19.1, 9.5, 14.0), (1.95, 2.25, 4.6, 6.2), (4.25, 5.95, 2.95, 3.6), (1.0, 4.0, 6.42, 6.58)]
    lib = np.ones((h, w), bool)
    for c, ww in SUD:
        for r in RANG:
            lib &= ~((abs(u - c) < ww / 2 + .13) & (z > r[2] - .05) & (z < r[3] + .05))
    out = im.copy()
    for m, (a, b, c, d) in zip(zones, K):
        s = ouest[round((Z1 - d) * PX):round((Z1 - c) * PX), round((a - U0) * PX):round((b - U0) * PX)]
        s = cv2.resize(s, None, fx=PXS / PX, fy=PXS / PX, interpolation=cv2.INTER_AREA)
        g = grain(s, h, w, 20, 60)
        T = np.median(ouest[round((Z1 - d) * PX):round((Z1 - c) * PX), round((a - U0) * PX):round((b - U0) * PX)].reshape(-1, 3), 0)
        out[m & lib] = (T * g)[m & lib]  # même peinture que la façade ouest
    return out


# --------------------------------------------------------------------------------------------------- atlas
class Atlas:
    def __init__(self):
        self.im = np.full((AT, AT, 3), 0.4, "f4")
        self.rects = [[3602, 0, 54, 2826], [2128, 3455, 1968, 641], [3658, 0, 438, 2826], [3545, 2830, 551, 621]]
        self.st = [[r[0], r[1], 0] for r in self.rects]
        self.loc = {}

    def poser(self, nom, im, x, y):
        h, w = im.shape[:2]
        self.im[y:y + h, x:x + w] = im
        self.loc[nom] = [x, y, w, h]

    def ranger(self, nom, im, tour=False):
        """Petite pièce, avec 2 pixels de bord répétés. tour : couchée."""
        if tour:
            im = np.rot90(im, -1)
        im = cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
        h, w = im.shape[:2]
        for k, (X, Y, W, H) in enumerate(self.rects):
            if (k == 0) != nom.startswith("tuyau"):
                continue
            x, y, l = self.st[k]
            if x + w > X + W:
                x, y, l = X, y + l, 0
            if x + w <= X + W and y + h <= Y + H:
                self.im[y:y + h, x:x + w] = im
                self.st[k] = [x + w, y, max(l, h)]
                self.loc[nom] = [x + 2, y + 2, w - 4, h - 4, bool(tour)]
                return
        raise ValueError(f"atlas plein : {nom} {w}x{h}")


def piece(X, nor, vues, ref=None):
    """Lit une petite surface (points h, w, 3) dans la vue qui la voit le mieux. ref = (points, couleurs) : accorde l'exposition."""
    c, best = X.reshape(-1, 3).mean(0), None
    for i in ident(vues):
        v = np.asarray(P.poses()[i]["c"]) - c
        r = np.linalg.norm(v)
        k = float(v @ nor) / r
        if k > .08 and (best is None or min(k, .7) / r > best[0]):
            best = (min(k, .7) / r, i)
    if best is None:
        return None
    i = best[1]
    po = P.poses()[i]
    lire = lambda Y: P.linear(sample(P.image(i), (Y - np.asarray(po["c"])) @ np.asarray(po["R"]).T))
    im = lire(X.astype("f8"))
    if ref is not None:
        im = im * (np.median(ref[1].reshape(-1, 3), 0) / np.maximum(np.median(lire(ref[0]).reshape(-1, 3), 0), 1e-3)).astype("f4")
    return im


V24 = ["152c36c2", "fede558d", "ba85c4b0", "1685d710", "203df806", "fa79b891", "76f53272"]


def baies_ouest():
    """(nom, u0, u1, appui, haut, bas et haut d'encadrement, largeur d'encadrement, part ouverte, vantail basculé)"""
    B = [(f"r{k + 1}c{i + 1}", b, c, *r, (b - a, d - c), *VOLET[k][i]) for k, r in enumerate(RANG) for i, (a, b, c, d) in enumerate(RUE)]
    return B + [(f"r0c{i + 1}", b, c, *RDCZ, (b - a, d - c), VOLET0[i], "") for i, (a, b, c, d) in enumerate(RDC)]




def textures(neuf):
    TMP.mkdir(parents=True, exist_ok=True)
    fa, fl = TMP / "atlas.png", TMP / "atlas.json"
    if fa.exists() and fl.exists() and not neuf:
        return fa, json.loads(fl.read_text())
    brutes = "--brut" in sys.argv
    u, z = grille(U0, U1, Z0, Z1, PX)
    brut = ortho("ouest", OU, U0, U1, Z0, Z1, PX, relief_ouest(z), VO, brutes)
    u, z = grille(10.6, 14.7, 6.3, 18.1, PX)
    av = ortho("avant", OU, 10.6, 14.7, 6.3, 18.1, PX, relief_avant(u, z), VO[:6], brutes)
    N, S = Plan(OU.h(A0, -.05), OU.h(A0, 1.0)), Plan(OU.h(A1, 1.0), OU.h(A1, -.05))
    an = ortho("avant_n", N, 0, 1.05, 6.3, 18.1, PX, 0, ["24d08469", "080a9db0", "5bce6c51", "10dd5118", "1685d710"], brutes)
    as_ = ortho("avant_s", S, 0, 1.05, 6.3, 18.1, PX, 0, ["b317df27", "796ca42d", "aa88d703", "203df806"], brutes)
    su = ortho("sud", SU, 0, 6.9, Z0, Z1, PXS, 0, ["691f0370", "99a7c1f6", "584e08f6", "0fae8e6d"], brutes)
    om = ouest_propre(brut)
    # L'exposition des vues monte avec la hauteur : la joue parme et les allèges reprennent partout le ton du rez-de-chaussée.
    zv = 18.1 - (np.arange(av.shape[0]) + .5) / PX
    parme = np.median(om[round((Z1 - 6.2) * PX):round((Z1 - 5.0) * PX), round((8.15 - U0) * PX):round((8.65 - U0) * PX)].reshape(-1, 3), 0)
    lav = np.ones(len(zv), bool)
    for zb, zt, zh, b0, b1 in LOG:
        lav &= ~((zv > b0 - .06) & (zv < b1 + .06))
    lav &= zv < 17.25
    for q, a, b in ((an, 20, 150), (as_, 40, 170), (av, 14, 38)):
        m = np.median(q[:, a:b], 1)
        m = np.stack([np.interp(-zv, -zv[lav], m[lav, c]) for c in range(3)], -1)
        m = np.stack([np.convolve(np.pad(m[:, c], 90, "edge"), np.ones(181) / 181, "valid") for c in range(3)], -1)
        q *= (parme / m)[:, None].astype("f4")
    for zb, zt, zh, b0, b1 in LOG:
        y0, y1, x0, x1 = round((18.1 - zh) * PX), round((18.1 - zb) * PX), round(.2 * PX), round(3.9 * PX)
        al = av[round((18.1 - zt + .12) * PX):round((18.1 - zb - .08) * PX), round(.5 * PX):round(3.6 * PX)]
        av[y0:y1, x0:x1] *= (np.array([.51, .515, .515]) / np.median(al.reshape(-1, 3), 0)).astype("f4")
    # Au-delà de la joue lavande, les retours voient la loggia : on prolonge le bord propre.
    for q, sens in ((an, 1), (as_, -1)):
        q = q if sens > 0 else q[:, ::-1]
        k = round((D_PAR + .02) * PX)
        q[:, k:] = q[:, 2 * k - q.shape[1]:k][:, ::-1]
        q[:, :14] = q[:, 14:28][:, ::-1]
    su = sud_propre(su, om)
    # Repère d'albédo : enduit blanc à 0,68, menuiserie blanche neutre.
    y = om[round((Z1 - 14) * PX):round((Z1 - 9.5) * PX), round((17.0 - U0) * PX):round((19.1 - U0) * PX)].reshape(-1, 3)
    pvc = av[round((18.1 - 7.4) * PX):round((18.1 - 6.85) * PX), round(.4 * PX):round(1.8 * PX)]
    b = np.median(pvc.reshape(-1, 3), 0)
    bal = b.mean() / b
    g = 0.66 / np.median(y.mean(-1)) * bal
    print("enduit", np.median(y, 0).round(3), "pvc", b.round(3), "gain", g.round(3))
    A = Atlas()
    A.poser("ouest", om, 0, 0)
    yb = 2830
    A.poser("avant", np.rot90(av, -1), 0, yb)
    A.poser("avant_n", np.rot90(an, -1), 0, yb + 742)
    A.poser("avant_s", np.rot90(as_, -1), 0, yb + 742 + 193)
    A.poser("sud", np.rot90(su, -1), 2128, yb)
    # Tuyaux tels que photographiés.
    k = lambda u: round((u - U0) * PX)
    zi = lambda z: round((Z1 - z) * PX)
    for nom, a, b_ in (("tuyau_g", .225, .345), ("tuyau_d", 19.345, 19.465)):
        A.ranger(nom, brut[zi(17.55):zi(2.8), k(a):k(b_)])
    p = pvc.copy()
    A.ranger("pvc", p / flou(p, 25) * np.median(p.reshape(-1, 3), 0))
    vo = Plan(OU.h(0, -.165), OU.h(19.67, -.165))
    i = ident(["fede558d"])[0]
    v = P.linear(rectify(P.image(i), P.poses()[i], vo.h(7.0), vo.h(7.75), 4.95, 6.05, PX))
    v = cv2.GaussianBlur(v, (0, 0), sigmaX=1.0, sigmaY=9)
    A.ranger("volet", v * (np.array([.27, .315, .365]) / np.median(v.reshape(-1, 3), 0)).astype("f4"))
    # Entrée : tableaux de 46 cm, linteau, marche.
    vv = ["fede558d", "152c36c2", "203df806", "76f53272", "ba85c4b0"]
    um = np.linspace(11.2, 14.1, 60)
    ref = (OU.p(um, np.full(60, 6.26), .025), om[zi(6.26), [k(q) for q in um]])
    dd = (np.arange(round(.46 * PX)) + .5) / PX
    D, Z = np.meshgrid(dd, 6.17 - (np.arange(round(3.17 * PX)) + .5) / PX)
    t3 = np.r_[OU.t, 0]
    A.ranger("eg", piece(OU.p(11.13, Z, -D), t3, vv, ref), True)
    A.ranger("ed", piece(OU.p(14.15, Z, -D[:, ::-1]), -t3, vv, ref), True)
    U, D = np.meshgrid(11.13 + (np.arange(round(3.02 * PX)) + .5) / PX, dd)
    A.ranger("eh", piece(OU.p(U, 6.17, -D), np.array([0, 0, -1.0]), vv, ref))
    U, D = np.meshgrid(10.98 + (np.arange(round(3.35 * PX)) + .5) / PX, .56 - (np.arange(round(.56 * PX)) + .5) / PX)
    A.ranger("marche", piece(OU.p(U, 2.965 + .035 * D / .56, .10 - D), np.array([0, 0, 1.0]), ["fede558d"], None))
    U, Z = np.meshgrid(10.98 + (np.arange(round(3.35 * PX)) + .5) / PX, 2.965 - (np.arange(round(.17 * PX)) + .5) / PX)
    A.ranger("nez", piece(OU.p(U, Z, .10), np.r_[OU.n, 0], ["fede558d"], None))
    U, Z = np.meshgrid(14.06 + (np.arange(round(.24 * PX)) + .5) / PX, 3.50 - (np.arange(round(.54 * PX)) + .5) / PX)
    q = piece(OU.p(U, Z, .08), np.r_[OU.n, 0], ["fede558d", "152c36c2"], None)
    A.ranger("dedd", q)
    A.ranger("dedg", q[:, ::-1])
    # Grain fin du crépi, flou sur les orthophotos : relevé du scan CC0, posé sur l'enduit seul.
    n = round(1.28 * PX)
    t = P.linear(cv2.resize(cv2.imread(str(TEX / "enduit_gratte_albedo.jpg")), (n, n), interpolation=cv2.INTER_AREA)).mean(-1)
    t = np.clip(t / cv2.GaussianBlur(np.tile(t, (3, 3)), (0, 0), 12)[n:2 * n, n:2 * n], .6, 1.5) ** GRAIN
    F = om.shape[:2]
    m = masque(F, U0, Z1, [(U0, U1, 3.665, 17.46)]) & ~masque(F, U0, Z1, [(U0, U1, 6.33, 6.71), (10.86, 14.45, 2.4, 6.34)] + [(a - s[0], b + s[1], zb, zt) for _, a, b, zs, zh, zb, zt, s, *_ in baies_ouest()])
    G = np.tile(t, (AT // n + 1, AT // n + 1))[:AT, :AT, None]
    A.im[:F[0], :F[1]][m] *= G[:F[0], :F[1]][m]
    A.im[yb + 742:, :2125] *= G[yb + 742:, :2125]
    im = A.im * g.astype("f4")
    im = np.where(im > .8, .8 + .1 * np.tanh((im - .8) / .3), im)
    cv2.imwrite(str(fa), P.srgb(im))
    fl.write_text(json.dumps(A.loc))
    return fa, A.loc


# --------------------------------------------------------------------------------------------------- géométrie
MATS = {
    "f3_enduit": dict(base=dict(img="atlas"), normal=dict(img="enduit_n", rep=AT / PX / 1.28, scale=1.6), orm=dict(img="enduit_orm", rep=AT / PX / 1.28)),
    "f3_mouchete": dict(base=dict(img="atlas"), normal=dict(img="enduit_n", rep=AT / PX / 3.4, scale=2.2), rough=.95),
    "f3_pierre": dict(base=dict(img="atlas"), normal=dict(img="pierre_n", rep=AT / PX / 1.6, scale=.6), rough=.85),
    "f3_peint": dict(base=dict(img="atlas"), rough=.6),
    "f3_pvc": dict(base=dict(img="atlas"), rough=.32, color=(.95, .93, .895)),
    "f3_volet": dict(base=dict(img="atlas"), rough=.45),
    "f3_alu": dict(color=(.42, .44, .45), rough=.4, metal=.0),
    "f3_fer": dict(color=(.017, .019, .022), rough=.42),
    "f3_tablette": dict(color=(.13, .12, .105), rough=.5),
    "f3_inox": dict(color=(.55, .55, .54), rough=.3, metal=.9),
    "f3_joint": dict(color=(.02, .02, .02), rough=.8),
    "f3_sombre": dict(color=(.012, .011, .010), rough=1.0),
    "f3_zinc": dict(color=(.27, .29, .305), rough=.45, metal=.3),
    "f3_tuile": dict(base=dict(img="tuile_a"), normal=dict(img="tuile_n"), rough=.9, color=(.62, .56, .52)),
    "verre_fenetre": dict(color=(.03, .035, .04), rough=.04),
    "verre_loggia": dict(color=(.03, .035, .04), rough=.04),
    "f3_metal_vitrage": dict(base=dict(img="vitrage"), rough=.02, metal=1.0, alpha=True),
    "f3_hall_sol": dict(color=(.10, .062, .040), rough=.35),
    "f3_hall_mur": dict(color=(.60, .55, .47), rough=.8),
    "f3_hall_boite": dict(color=(.62, .60, .55), rough=.45),
    "f3_hall_vert": dict(color=(.03, .22, .06), rough=.6),
    "f3_hall_rouge": dict(color=(.32, .03, .03), rough=.6),
    "f3_hall_porte": dict(color=(.20, .13, .08), rough=.55),
}


class Bati:
    """Pièces courantes dans le repère d'un mur. uv : fonction (u, z) -> atlas."""

    def __init__(self, sac, pl, loc, pref="f3_"):
        self.s, self.pl, self.loc, self.k = sac, pl, loc, pref
        self.f = None  # déformation facultative des points (vantail basculé)
        self.r = np.random.default_rng(3)

    def q(self, mat, pts, uv):
        """pts : (n, 4, 3) en (u, z, d), sens direct vu de la rue."""
        a = np.asarray(pts, "f8").reshape(-1, 4, 3)
        if self.f:
            a = self.f(a)
        self.s.quads(self.k + mat, self.pl.p(a[..., 0], a[..., 1], a[..., 2]), uv)

    def coin(self, nom, m=(0, 0, 1, 1)):
        x, y, w, h = self.loc[nom][:4]
        return (np.array([x, x, x + w, x + w])[[0, 3, 2, 1]] / AT), (np.array([y + h, y + h, y, y])[[0, 1, 2, 3]] / AT)

    def tache(self, nom, a, b):
        """UV d'une pièce de a x b mètres prise au hasard dans un morceau de matière de l'atlas (a : longueur)."""
        x, y, w, h = self.loc[nom][:4]
        lw, lh = min(a * PX, w - 1), min(b * PX, h - 1)
        ox, oy = x + self.r.random() * (w - lw), y + self.r.random() * (h - lh)
        return np.array([[ox, oy + lh], [ox + lw, oy + lh], [ox + lw, oy], [ox, oy]]) / AT

    def cadre(self, mat, u0, u1, z0, z1, prof, tex=None):
        """Profil (retrait, d) balayé sur les quatre côtés, coupes d'onglet."""
        for (i0, d0), (i1, d1) in zip(prof[:-1], prof[1:]):
            A = [(u0 + i0, z0 + i0, d0), (u1 - i0, z0 + i0, d0), (u1 - i0, z1 - i0, d0), (u0 + i0, z1 - i0, d0)]
            B = [(u0 + i1, z0 + i1, d1), (u1 - i1, z0 + i1, d1), (u1 - i1, z1 - i1, d1), (u0 + i1, z1 - i1, d1)]
            for c in range(4):
                e = (c + 1) % 4
                L = math.dist(A[c][:2], A[e][:2])
                self.q(mat, [A[c], A[e], B[e], B[c]], self.tache(tex, L, math.dist((i0, d0), (i1, d1))) if tex else np.zeros((4, 2)))

    def boite(self, mat, u0, u1, z0, z1, d0, d1, uv=None, tex=None, faces="fghbd"):
        """f : devant, g/d : côtés, h/b : dessus/dessous. uv(u, z) ou morceau de matière."""
        F = dict(f=[(u0, z0, d1), (u1, z0, d1), (u1, z1, d1), (u0, z1, d1)], g=[(u0, z0, d0), (u0, z0, d1), (u0, z1, d1), (u0, z1, d0)],
                 d=[(u1, z0, d1), (u1, z0, d0), (u1, z1, d0), (u1, z1, d1)], h=[(u0, z1, d1), (u1, z1, d1), (u1, z1, d0), (u0, z1, d0)],
                 b=[(u0, z0, d0), (u1, z0, d0), (u1, z0, d1), (u0, z0, d1)], a=[(u1, z0, d0), (u0, z0, d0), (u0, z1, d0), (u1, z1, d0)])
        e = d1 - d0
        for c in faces:
            p = F[c]
            if uv:
                g = {"f": p, "g": [(u0 + d1 - q[2], q[1]) for q in p], "d": [(u1 - d1 + q[2], q[1]) for q in p],
                     "h": [(q[0], z1 - (d1 - q[2])) for q in p], "b": [(q[0], z0 + (d1 - q[2])) for q in p], "a": p}[c]
                t = [uv(q[0], q[1]) for q in g]
            elif tex:
                t = self.tache(tex, *((u1 - u0, z1 - z0) if c in "fa" else (e, z1 - z0) if c in "gd" else (u1 - u0, e)))
            else:
                t = np.zeros((4, 2))
            self.q(mat, p, t)

    def tube(self, mat, pts, r, n=10, uv=None, bout=False):
        """Tube le long de points (u, z, d). uv : (nom de bande verticale) pour les descentes."""
        X = self.pl.p(*np.asarray(pts, "f8").T)
        T = np.gradient(X, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        w = np.array([0.31, 0.17, 0.93]) if abs(T[0] @ [0, 0, 1]) < .9 else np.r_[self.pl.n, 0]
        A = []
        for x, t in zip(X, T):
            a = w - (w @ t) * t
            a /= np.linalg.norm(a)
            b = np.cross(t, a)
            th = np.arange(n + 1) * 2 * np.pi / n
            A.append((np.cos(th)[:, None] * a + np.sin(th)[:, None] * b, x))
            w = a
        Q, N, UV = [], [], []
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        for i in range(len(X) - 1):
            for j in range(n):
                q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                Q.append([A[k][1] + r * A[k][0][m] for k, m in q])
                N.append([A[k][0][m] for k, m in q])
                UV.append([uv(m / n, X[k][2]) if uv else (0, 0) for k, m in q])
        self.s.quads(self.k + mat, Q, UV, N)


def fenetre(B, u0, u1, z0, z1, d, bascule="", verre="verre_fenetre", bas=.0, piece=0.0, ext=None):
    """Fenêtre PVC à deux vantails : dormant, ouvrants à parclose biseautée, battement, poignée de paumelle, vitre par vantail."""
    if bas:
        B.boite("pvc", u0, u1, z0, z0 + bas, d - .06, d + .005, tex="pvc", faces="fh")
        z0 += bas
    B.cadre("pvc", u0, u1, z0, z1, [(0, d - .06), (0, d), (.036, d), (.040, d - .004), (.040, d - .03)], "pvc")
    m = (u0 + u1) / 2
    for c, a, b in (("g", u0 + .034, m + .004), ("d", m - .004, u1 - .034)):
        e = d + .014
        if bascule == c:
            pied, an = (z0 + .036, d - .03), math.radians(7.5)

            def f(p, pied=pied, an=an):
                p = p.copy()
                y, w = p[..., 1] - pied[0], p[..., 2] - pied[1]
                p[..., 1], p[..., 2] = pied[0] + y * math.cos(an) + w * math.sin(an), pied[1] - y * math.sin(an) + w * math.cos(an)
                return p
            B.f = f
        y0, y1 = z0 + .034, z1 - .034
        B.cadre("pvc", a, b, y0, y1, [(0, e - .055), (0, e - .003), (.003, e), (.046, e), (.052, e - .004), (.062, e - .014), (.066, e - .022)], "pvc")
        B.cadre("joint", a + .066, b - .066, y0 + .066, y1 - .066, [(0, e - .022), (.004, e - .0225)])
        g = [(a + .068, y0 + .068, e - .0225), (b - .068, y0 + .068, e - .0225), (a + .068, y1 - .068, e - .0225)]
        g = [np.array(x) for x in g]
        if B.f:
            g = [B.f(x[None])[0] for x in g]
        X = [B.pl.p(*x) for x in g]
        B.s.vitre(verre, X[0], X[1] - X[0], X[2] - X[0], {"piece": round(piece, 3), **(ext or {})})
        B.f = None
        if bascule == c:  # derrière le vantail basculé, l'ombre de la pièce : fond et retours
            p, q, r, t, h, k = a - .05, b + .05, y0 - .05, y1 + .08, d - .06, d - .55
            B.q("sombre", [[(p, r, k), (q, r, k), (q, t, k), (p, t, k)], [(p, r, h), (p, r, k), (p, t, k), (p, t, h)], [(q, r, k), (q, r, h), (q, t, h), (q, t, k)], [(p, t, k), (q, t, k), (q, t, h), (p, t, h)]], np.zeros((4, 4, 2)))
    B.boite("pvc", m - .022, m + .022, z0 + .05, z1 - .05, d + .014, d + .026, tex="pvc") if not bascule else None


def volet(B, u0, u1, z0, z1, ouvert, d=-.165, bavette=0):
    """Volet roulant : coulisses, lames galbées de 5,2 cm, lame finale et ses deux butées. La part ouverte laisse voir la fenêtre."""
    for a in (u0, u1 - .032):
        B.boite("alu", a, a + .032, z0, z1, d - .022, d + .016, faces="fgd")
    if bavette and ouvert < .1:
        B.boite("pvc", u0 + .005, u1 - .005, z0, z0 + bavette, d - .02, d + .02, tex="pvc", faces="fh")
    zb = z0 + (bavette if ouvert < .1 else 0) + (z1 - z0) * (ouvert if not bavette or ouvert > .1 else 0) if ouvert < 1 else z1 - .045
    a, b = u0 + .026, u1 - .026
    B.boite("alu", a, b, zb, zb + .055, d - .006, d + .008, faces="fb")
    for x in (a + .12, b - .12):
        B.boite("joint", x - .007, x + .007, zb + .004, zb + .042, d + .008, d + .032)
    pas, z = .052, zb + .055
    x, y, w, h = B.loc["volet"][:4]
    ox = B.r.random() * (w - 8 - 60)
    prof = [(0, -.009), (.004, .001), (.014, .0065), (.030, .0075), (.043, .004), (.049, -.001), (.0515, -.009)]
    P_, T_, N_ = [], [], []
    while z < z1 + .01:
        o = B.r.random() * .0012
        ym = y + 6 + (h - 20) * min(1, max(0, (z1 - z) / 1.5))
        for (h0, e0), (h1, e1) in zip(prof[:-1], prof[1:]):
            P_.append([(a, z + h0, d + e0 + o), (b, z + h0, d + e0 + o), (b, z + h1, d + e1 + o), (a, z + h1, d + e1 + o)])
            T_.append([(x + 4, ym), (x + w - 4, ym), (x + w - 4, ym - 2), (x + 4, ym - 2)])
        z += pas
    if not P_:
        return
    P_ = np.array(P_)
    top = z1 + .012
    P_[..., 1] = np.minimum(P_[..., 1], top)
    B.q("volet", P_, np.array(T_) / AT)


def baie(B, uvm, nom, u0, u1, zs, zh, zb, zt, s, ouvert, bascule, prof=.0, jx=None):
    """Baie complète : encadrement de pierre, appui saillant, tableaux photographiés, volet, fenêtre."""
    e = .025 + prof
    # Bandeaux plats de l'encadrement, puis leur chant.
    o, rdc, s = (u0 - s[0], u1 + s[1]), zs < 7, min(s)
    plat = [(o[0], u0, zs, zh), (u1, o[1], zs, zh), (*o, zh, zt), (*o, zb, zs)]
    for a, b, c, f in plat:
        B.q("pierre", [(a, c, e), (b, c, e), (b, f, e), (a, f, e)], [uvm(a, c), uvm(b, c), uvm(b, f), uvm(a, f)])
    B.boite("pierre", *o, zb, zt, prof - .01, e, uvm, faces="gdhb")
    # Appui : nez de 6 cm, dessus en pente.
    za = zs - (.09 if not rdc else .08)
    a, b = u0 - .065, u1 + .065
    n = e + .055
    B.q("pierre", [[(a, za, n), (b, za, n), (b, zs - .012, n), (a, zs - .012, n)], [(a, za, e), (b, za, e), (b, za, n), (a, za, n)],
                   [(a, za, e), (a, za, n), (a, zs - .012, n), (a, zs, e)], [(b, za, n), (b, za, e), (b, zs, e), (b, zs - .012, n)],
                   [(a, zs - .012, n), (b, zs - .012, n), (b, zs, e), (a, zs, e)], [(u0, zs, e), (u1, zs, e), (u1, zs + .012, -.26), (u0, zs + .012, -.26)]],
        [[uvm(a, za), uvm(b, za), uvm(b, zs - .015), uvm(a, zs - .015)], [uvm(a, za + .03), uvm(b, za + .03), uvm(b, za), uvm(a, za)],
         [uvm(a, za), uvm(a + .05, za), uvm(a + .05, zs), uvm(a, zs)], [uvm(b - .05, za), uvm(b, za), uvm(b, zs), uvm(b - .05, zs)],
         [uvm(a, zs - .05), uvm(b, zs - .05), uvm(b, zs - .01), uvm(a, zs - .01)], [uvm(u0, zs - .06), uvm(u1, zs - .06), uvm(u1, zs - .02), uvm(u0, zs - .02)]])
    # Tableaux et linteau : la pierre photographiée de l'encadrement, repliée dans la profondeur (les photos n'y montrent que coulisse et volet).
    pas = [e, e - s * .85, e - 2 * s * .85, -.27] if e - 2 * s * .85 > -.27 else [e, e - s * .85, -.27]
    pli = lambda d: abs(((e - d) / (s * .85) + 1) % 2 - 1) * s * .85 + s * .12
    for d0, d1 in zip(pas[:-1], pas[1:]):
        t0, t1 = pli(d0), pli(d1)
        B.q("pierre", [[(u0, zs, d0), (u0, zs, d1), (u0, zh, d1), (u0, zh, d0)], [(u1, zs, d1), (u1, zs, d0), (u1, zh, d0), (u1, zh, d1)],
                       [(u0, zh, d1), (u1, zh, d1), (u1, zh, d0), (u0, zh, d0)]],
            [[uvm(u0 - t0, zs), uvm(u0 - t1, zs), uvm(u0 - t1, zh), uvm(u0 - t0, zh)], [uvm(u1 + t1, zs), uvm(u1 + t0, zs), uvm(u1 + t0, zh), uvm(u1 + t1, zh)],
             [uvm(u0, zh + t1 * .6), uvm(u1, zh + t1 * .6), uvm(u1, zh + t0 * .6), uvm(u0, zh + t0 * .6)]])
    volet(B, u0, u1, zs + .008, zh, ouvert, bavette=.075 if rdc else 0)
    if nom == "r1c5":  # planche blanche à poignée ovale, coincée sous le volet
        B.boite("pvc", u0 + .03, u1 - .03, zs + .01, zs + .23, -.185, -.172, tex="pvc", faces="fh")
        o, r = u0 + .36, .032
        th = np.linspace(0, 2 * np.pi, 25)
        c = np.c_[o + np.sign(np.cos(th)) * .055 + r * np.cos(th), zs + .155 + r * np.sin(th), np.full(25, -.1705)]
        B.q("joint", [[(o, zs + .155, -.1705), a, b, b] for a, b in zip(c[:-1], c[1:])], np.zeros((24, 4, 2)))
    if ouvert > .02:
        r = float(B.r.random())
        fenetre(B, u0 + .008, u1 - .008, zs + .012, zh - .01, -.215, bascule, bas=.075 if rdc or nom.endswith("c5") else .03, piece=r,
                ext={"rideau": round(float(B.r.random() * .8), 2), "store": 0.0})


def mur_plan(B, us, zs, dz, trous, uvm, mat, dd=None):
    """Mur percé : grille de cellules sans raccord en T. dz(z) : saillie."""
    us, zs = np.unique(np.round(us, 4)), np.unique(np.round(zs, 4))
    P_, T_, M_ = [], [], []
    for z0, z1 in zip(zs[:-1], zs[1:]):
        d0, d1 = float(dz(z0)), float(dz(z1))
        for a, b in zip(us[:-1], us[1:]):
            m, k = (a + b) / 2, (z0 + z1) / 2
            if any(t[0] < m < t[1] and t[2] < k < t[3] for t in trous):
                continue
            f = dd or (lambda u, d: u)
            q = [(f(a, d0), z0, d0), (f(b, d0), z0, d0), (f(b, d1), z1, d1), (f(a, d1), z1, d1)]
            P_.append(q)
            T_.append([uvm(a, z0), uvm(b, z0), uvm(b, z1), uvm(a, z1)])
            M_.append(mat(k))
    P_, T_, M_ = np.array(P_), np.array(T_), np.array(M_)
    for m in np.unique(M_):
        B.q(m, P_[M_ == m], T_[M_ == m])


def soupirail(B, uvm, a, b, c, f):
    e, p = .03, -.32
    k = [uvm(a - .1, c + .1), uvm(a - .02, c + .1), uvm(a - .02, f - .1), uvm(a - .1, f - .1)]
    B.q("mouchete", [[(a, c, e), (a, c, p), (a, f, p), (a, f, e)], [(b, c, p), (b, c, e), (b, f, e), (b, f, p)], [(a, f, p), (b, f, p), (b, f, e), (a, f, e)],
                     [(a, c, e), (b, c, e), (b, c + .03, p), (a, c + .03, p)]], [k] * 4)
    B.q("sombre", [(a, c, p), (b, c, p), (b, f, p), (a, f, p)], np.zeros((4, 2)))
    B.boite("fer", a, b, c + .03, c + .045, -.05, -.035)
    B.boite("fer", a, b, f - .045, f - .03, -.05, -.035)
    for x in np.linspace(a, b, 8)[1:-1]:
        B.tube("fer", [(x, c, -.042), (x, f, -.042)], .008, 6)


def entree(B, uvm):
    """Grille d'entrée en fer noir et vitrages, dans son retrait de 46 cm ; dés de pierre et marche."""
    u0, u1, z0, z1 = 11.13, 14.15, 3.0, 6.17
    e = .025
    for a, b, c, f in ((10.98, u0, 3.45, z1), (u1, 14.31, 3.45, z1), (10.98, 14.31, z1, 6.335)):
        B.q("pierre", [(a, c, e), (b, c, e), (b, f, e), (a, f, e)], [uvm(a, c), uvm(b, c), uvm(b, f), uvm(a, f)])
    B.boite("pierre", 10.98, 14.31, 3.64, 6.335, -.01, e, uvm, faces="gd")
    for a, b in ((10.89, u0), (u1, 14.41)):  # dalle du soubassement derrière les dés
        B.boite("pierre", a, b, 2.4, 3.64, 0, .045, uvm, faces="fgdh")
    def R(n):
        x, y, w, h = B.loc[n][:4]
        return x / AT, y / AT, (x + w) / AT, (y + h) / AT
    x0, y0, x1, y1 = R("eg")  # couché : le haut de la pièce est à droite, le fond en bas
    B.q("pierre", [(u0, z0, e), (u0, z0, -.46), (u0, z1, -.46), (u0, z1, e)], [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])
    x0, y0, x1, y1 = R("ed")
    B.q("pierre", [(u1, z0, -.46), (u1, z0, e), (u1, z1, e), (u1, z1, -.46)], [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])
    x0, y0, x1, y1 = R("eh")
    B.q("pierre", [(u0, z1, -.46), (u1, z1, -.46), (u1, z1, e), (u0, z1, e)], [(x0, y1), (x1, y1), (x1, y0), (x0, y0)])
    for n, a, b in (("dedg", 10.98, 11.22), ("dedd", 14.06, 14.30)):
        x0, y0, x1, y1 = R(n)
        t = lambda u, z: (x0 + (x1 - x0) * np.clip((u - a) / (b - a), 0, 1), y0 + (y1 - y0) * np.clip((3.5 - z) / .54, 0, 1))
        d, z, p = .085, 3.46, -.30
        B.boite("pierre", a, b, 2.9, z, p, d, lambda u, k: t(u, k), faces="fgd")
        i = .03  # chanfrein
        B.q("pierre", [[(a, z, d), (b, z, d), (b - i, z + .045, d - i), (a + i, z + .045, d - i)], [(b, z, d), (b, z, p), (b - i, z + .045, p), (b - i, z + .045, d - i)],
                       [(a, z, p), (a, z, d), (a + i, z + .045, d - i), (a + i, z + .045, p)], [(a + i, z + .045, d - i), (b - i, z + .045, d - i), (b - i, z + .045, p), (a + i, z + .045, p)]],
            [[t(a, 3.47), t(b, 3.47), t(b, 3.5), t(a, 3.5)]] * 4)
    x0, y0, x1, y1 = R("marche")
    B.q("pierre", [(10.98, 2.965, .10), (14.33, 2.965, .10), (14.33, 3.0, -.46), (10.98, 3.0, -.46)], [(x0, y1), (x1, y1), (x1, y0), (x0, y0)])
    x0, y0, x1, y1 = R("nez")
    B.q("pierre", [[(10.98, 2.6, .10), (14.33, 2.6, .10), (14.33, 2.8, .10), (10.98, 2.8, .10)], [(10.98, 2.8, .10), (14.33, 2.8, .10), (14.33, 2.965, .10), (10.98, 2.965, .10)],
                   [(10.98, 2.6, 0), (10.98, 2.6, .10), (10.98, 2.965, .10), (10.98, 2.965, 0)], [(14.33, 2.6, .10), (14.33, 2.6, 0), (14.33, 2.965, 0), (14.33, 2.965, .10)]],
        [[(x0, y1), (x1, y1), (x1, y1), (x0, y1)], [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]] + [[(x0, y1), (x0 + .01, y1), (x0 + .01, y0), (x0, y0)]] * 2)
    # Bâti métallique.
    d = -.42
    fer = lambda a, b, c, f, k=d, ep=.05: B.boite("fer", a, b, c, f, k - ep, k)
    for a, b, c, f in ((u0, u1, 6.105, z1), (u0, 11.175, z0, 6.105), (14.10, u1, z0, 6.105), (11.175, 14.10, 5.175, 5.24), (12.605, 12.635, 5.24, 6.105),
                       (12.05, 12.115, 3.345, 5.175), (13.145, 13.205, 3.345, 5.175)):
        fer(a, b, c, f)
    fer(11.175, 14.10, z0, 3.345, d - .012, .038)
    for a, b, c, f in ((12.12, 12.20, 3.02, 5.17), (13.07, 13.14, 3.02, 5.17), (12.20, 13.07, 5.09, 5.17), (12.20, 13.07, 3.02, 3.345)):  # porte
        fer(a, b, c, f, d + .012, .045)
    for a, b in ((11.175, 12.05), (12.20, 13.07), (13.205, 14.10)):
        fer(a, b, 4.262, 4.274, d + .018, .012)
    B1 = [11.28, 11.45, 11.62, 11.79, 11.96], [12.29, 12.46, 12.63, 12.80, 12.97], [13.31, 13.48, 13.65, 13.82, 13.99]
    k = d + .025
    for j, L in enumerate(B1):
        for i, x in enumerate(L):
            haut = 5.09 if j == 1 else 5.175
            fer(x - .007, x + .007, 3.345, haut, k, .014)
            if (i + (j == 1)) % 2 == 0:
                fer(x - .006, x + .006, 5.24, 5.33, k, .012)
                B.tube("fer", [(x, 5.32, k - .006), (x + .004, 5.345, k), (x + .012, 5.352, k + .018), (x + .014, 5.335, k + .03)], .005, 6)
                for zc, sg in ((haut - .03, 1), (3.375, -1)):  # volutes en C
                    for c in (-1, 1):
                        th = np.linspace(-.5 * np.pi, 1.0 * np.pi, 9)
                        B.tube("fer", np.c_[x + c * (.022 + .017 * np.cos(th)), zc + sg * .017 * np.sin(th), np.full(9, k - .007)], .0035, 5)
    B.tube("inox", [(12.205, 3.36, d + .075), (12.205, 4.25, d + .075)], .016, 12)
    for z in (3.40, 4.21):
        B.tube("inox", [(12.16, z, d + .01), (12.16, z, d + .06), (12.205, z, d + .075)], .012, 8)
    B.boite("inox", 12.135, 12.165, 3.96, 4.06, d + .012, d + .022)
    for a, b, c, f in ((11.175, 12.605, 5.24, 6.105), (12.635, 14.10, 5.24, 6.105), (11.175, 12.05, 3.345, 5.175), (12.20, 13.07, 3.345, 5.09), (13.205, 14.10, 3.345, 5.175)):
        B.q("metal_vitrage", [(a, c, d - .035), (b, c, d - .035), (b, f, d - .035), (a, f, d - .035)], [(0, 1), (1, 1), (1, 0), (0, 0)])
    hall(B)
    B.boite("fer", 14.13, 14.15, 4.32, 4.58, -.25, -.12)  # interphone


def hall(B):
    """Hall d'entrée vu à travers la grille. Boîtes aux lettres, plinthe noire, sol brun et angles relevés sur sept photos ; plafond et porte du fond supposés."""
    a, b, z0, z1, d0, d1 = 10.75, 14.16, 3.0, 6.18, -.475, -5.0
    o = np.zeros((4, 2))
    B.q("hall_sol", [(a, z0, d0), (b, z0, d0), (b, z0, d1), (a, z0, d1)], o)
    B.q("hall_mur", [[(a, z1, d1), (b, z1, d1), (b, z1, d0), (a, z1, d0)], [(a, z0, d1), (b, z0, d1), (b, z1, d1), (a, z1, d1)],
                     [(a, z0, d0), (a, z0, d1), (a, z1, d1), (a, z1, d0)], [(b, z0, d1), (b, z0, d0), (b, z1, d0), (b, z1, d1)],
                     [(11.14, z0, d0), (a, z0, d0), (a, z1, d0), (11.14, z1, d0)]], np.zeros((5, 4, 2)))
    B.boite("sombre", a, b, z0, z0 + .12, d1, d1 + .015, faces="fh")  # plinthe
    B.boite("sombre", a, a + .015, z0, z0 + .12, d1, d0, faces="dh")
    B.boite("sombre", b - .015, b, z0, z0 + .12, d1, d0, faces="gh")
    # Boîtes aux lettres : bloc de deux colonnes de six sur le mur de droite.
    c0, c1, e0, e1, f = -2.35, -1.60, 3.52, 4.87, 14.03
    B.boite("sombre", f, b, e0, e1, c0, c1, faces="gfahb")
    lw, lh = (c1 - c0 - .03) / 2, (e1 - e0 - .03) / 6
    for i in range(2):
        for j in range(6):
            p, q = c0 + .015 + i * lw + .012, e0 + .015 + j * lh + .012
            B.boite("hall_boite", f - .012, f, q, q + lh - .024, p, p + lw - .024, faces="gfahb")
            B.boite("sombre", f - .014, f - .0125, q + lh - .075, q + lh - .05, p + .05, p + lw - .075, faces="g")
    # Consignes verte et rouge, sans texte.
    B.boite("hall_vert", b - .02, b, 4.46, 4.70, -3.82, -3.58, faces="gfahb")
    B.boite("hall_rouge", b - .02, b, 4.30, 4.455, -3.82, -3.58, faces="gfahb")
    # Porte intérieure au fond.
    B.boite("hall_porte", 12.9, 13.8, z0, z0 + 2.05, d1, d1 + .04, faces="fgdh")


def avant_corps(B, loc):
    ox, oy, W, H = loc["avant"]
    uvA = lambda u, z: ((ox + W - (18.1 - z) * PX) / AT, (oy + (u - 10.6) * PX) / AT)  # couché : le haut est à droite

    def cote(nom, sens):
        x, y, w, h = loc[nom]
        return lambda d, z: ((x + w - (18.1 - z) * PX) / AT, (y + ((d + .05) if sens > 0 else (1.0 - d)) * PX) / AT)
    N, S = cote("avant_n", 1), cote("avant_s", -1)
    u0, u1, h = A0, A1, 17.31
    # Voiles parme : devant (percé des loggias) et joues.
    tr = [(10.90, 14.41, l[1] - .10, l[2] - .02) for l in LOG]
    mur_plan(B, [u0, u1] + [x for t in tr for x in t[:2]], [6.36, 17.50] + [x for t in tr for x in t[2:]], lambda z: D_PAR, tr, uvA, lambda z: "enduit")
    zs = [6.36, 17.50]
    B.q("enduit", [(u0, zs[0], 0), (u0, zs[0], D_PAR), (u0, zs[1], D_PAR), (u0, zs[1], 0)], [N(0, zs[0]), N(D_PAR, zs[0]), N(D_PAR, zs[1]), N(0, zs[1])])
    B.q("enduit", [(u1, zs[0], D_PAR), (u1, zs[0], 0), (u1, zs[1], 0), (u1, zs[1], D_PAR)], [S(D_PAR, zs[0]), S(0, zs[0]), S(0, zs[1]), S(D_PAR, zs[1])])
    # Bandeaux gris des dalles, sur trois côtés.
    e = D_BAN - D_PAR
    for z0, z1 in [(l[3], l[4]) for l in LOG] + [(17.31, 17.50)]:
        a, b, d = u0 - e, u1 + e, D_BAN
        B.q("peint", [(a, z0, d), (b, z0, d), (b, z1, d), (a, z1, d)], [uvA(a, z0), uvA(b, z0), uvA(b, z1), uvA(a, z1)])
        B.q("peint", [(a, z0, 0), (a, z0, d), (a, z1, d), (a, z1, 0)], [N(0, z0), N(d, z0), N(d, z1), N(0, z1)])
        B.q("peint", [(b, z0, d), (b, z0, 0), (b, z1, 0), (b, z1, d)], [S(d, z0), S(0, z0), S(0, z1), S(d, z1)])
        t = lambda *p: [uvA(np.clip(u, 11, 14.4), z0 + .08 + k) for u, k in p]
        B.q("peint", [[(a, z1, d), (b, z1, d), (b, z1, D_PAR), (a, z1, D_PAR)], [(a, z1, 0), (a, z1, d), (u0, z1, d), (u0, z1, 0)], [(u1, z1, 0), (u1, z1, d), (b, z1, d), (b, z1, 0)]],
            [t((a, .1), (b, .1), (b, .13), (a, .13))] * 3)
        if z0 > 7:
            B.q("peint", [[(a, z0, D_PAR), (b, z0, D_PAR), (b, z0, d), (a, z0, d)], [(a, z0, d), (a, z0, 0), (u0, z0, 0), (u0, z0, d)], [(u1, z0, d), (u1, z0, 0), (b, z0, 0), (b, z0, d)]],
                [t((a, 0), (b, 0), (b, .03), (a, .03))] * 3)
    # Dessous de l'avant-corps : retombée sur trois côtés, fond remonté de 11 cm.
    a, b, z, r, zf = u0 - e, u1 + e, 6.36, .20, 6.47
    t = lambda *p: [uvA(np.clip(u, 11, 14.4), 6.42 + .25 * d) for u, d in p]
    f = lambda q: (B.q("peint", q, t(*[(x[0], x[2]) for x in q])))
    f([(a, z, 0), (a + r, z, 0), (a + r, z, D_BAN), (a, z, D_BAN)])
    f([(b - r, z, 0), (b, z, 0), (b, z, D_BAN), (b - r, z, D_BAN)])
    f([(a + r, z, D_BAN - r), (b - r, z, D_BAN - r), (b - r, z, D_BAN), (a + r, z, D_BAN)])
    f([(a + r, zf, 0), (b - r, zf, 0), (b - r, zf, D_BAN - r), (a + r, zf, D_BAN - r)])
    f([(a + r, z, D_BAN - r), (a + r, z, 0), (a + r, zf, 0), (a + r, zf, D_BAN - r)])
    f([(b - r, z, 0), (b - r, z, D_BAN - r), (b - r, zf, D_BAN - r), (b - r, zf, 0)])
    f([(b - r, z, D_BAN - r), (a + r, z, D_BAN - r), (a + r, zf, D_BAN - r), (b - r, zf, D_BAN - r)])
    v = np.linspace(10.9, 14.4, 15)
    B.tube("joint", np.c_[v, 6.33 - .05 * np.sin(np.linspace(0, np.pi, 15)), np.full(15, .045)], .006, 6)  # câble qui pend au-dessus de la porte
    # Loggias.
    for i, (zb, zt, zh, b0, b1) in enumerate(LOG):
        a, b, m = 10.845, 14.475, 12.655
        c = zt - .035
        B.boite("pvc", a, b, zb, c, D_PAR, D_ALL - .012, uvA, faces="fgdbh")
        # Montants et traverses de l'allège, 1,2 cm en avant du panneau.
        for x0, x1, y0, y1 in ((a, a + .095, zb, c), (b - .095, b, zb, c), (m - .045, m + .045, zb, c), (a + .095, m - .045, zb, zb + .055), (m + .045, b - .095, zb, zb + .055)):
            B.boite("pvc", x0, x1, y0, y1, D_ALL - .012, D_ALL, uvA)
        for x0, x1 in ((a + .095, m - .045), (m + .045, b - .095)):  # moulure sous la tablette
            B.boite("pvc", x0, x1, c - .045, c, D_ALL - .012, D_ALL + .004, uvA, faces="fb")
        B.boite("pvc", a - .01, b + .01, c, zt - .012, D_VIT, D_ALL + .012, tex="pvc", faces="fgdb")
        B.boite("tablette", a - .025, b + .025, zt - .012, zt, D_VIT, D_ALL + .03, faces="fgdhb")
        # Châssis : cadre, montant central, deux fenêtres de deux vantails.
        x0, x1, y0, y1 = 10.90, 14.41, zt - .03, zh
        B.cadre("pvc", x0, x1, y0, y1, [(0, D_PAR - .01), (0, D_CHA), (.085, D_CHA), (.085, D_VIT - .04)], "pvc")
        B.boite("pvc", m - .065, m + .065, y0 + .085, y1 - .085, D_VIT - .04, D_CHA, tex="pvc", faces="fgd")
        for k, (p, q) in enumerate(((x0 + .085, m - .065), (m + .065, x1 - .085))):
            B.boite("pvc", p, q, y1 - .135, y1 - .085, D_VIT - .04, D_VIT + .03, tex="pvc", faces="fb")  # coffre
            if i == 1:
                B.boite("joint", p + .45, q - .75, y1 - .115, y1 - .107, D_VIT + .03, D_VIT + .033)  # entrée d'air
            fenetre(B, p, q, zt - .005, y1 - .135, D_VIT, "g" if (i, k) == (1, 1) else "", "verre_loggia", piece=.1 + .2 * i + .07 * k, ext={"rideau": [.1, .7, .6, .2][i], "store": 0.0})
    return uvA


def corniche(sac, B, uvm, us, dd, za=17.46):
    """Coyau de bois peint et gouttière demi-ronde en zinc."""
    pr = [(0, 17.46), (.05, 17.62), (.17, 17.72), (.20, 17.76)]
    for (d0, z0), (d1, z1) in zip(pr[:-1], pr[1:]):
        for a, b in zip(us[:-1], us[1:]):
            q = [(dd(a, d0), z0, d0), (dd(b, d0), z0, d0), (dd(b, d1), z1, d1), (dd(a, d1), z1, d1)]
            B.q("peint", q, [uvm(np.clip(x, .6, 9.8), z) for x, z in ((a, z0), (b, z0), (b, z1), (a, z1))])
    gouttiere(B, us[0], us[-1], dd)


def joue(B, uvm, zz):
    """Chant du mur, du coyau et de la gouttière contre le 3b, dont le nu est en retrait de 1 à 5 cm."""
    zs = sorted(zz)
    for a, b in zip(zs[:-1], zs[1:]):
        p, q = float(relief_ouest(a)), float(relief_ouest(b))
        B.q("enduit" if a >= 6.7 else "peint" if a > 6.337 else "enduit" if a >= 3.655 else "mouchete", [(UD, a, -.15), (UD, a, p), (UD, b, q), (UD, b, -.15)],
            [uvm(.6, a), uvm(.6 + .15 + p, a), uvm(.6 + .15 + q, b), uvm(.6, b)])
    pr = [(0, 17.46), (.05, 17.62), (.17, 17.72), (.20, 17.76)]
    for (d0, z0), (d1, z1) in zip(pr[:-1], pr[1:]):
        B.q("peint", [(UD, z0, -.15), (UD, z0, d0), (UD, z1, d1), (UD, z1, -.15)], [uvm(.8, 17.6)] * 4)
    B.q("zinc", [(UD, 17.76, -.15), (UD, 17.76, .20), (UD, 17.95, .25), (UD, 17.95, -.15)], np.zeros((4, 2)))
    th = np.linspace(0, np.pi, 11)
    for a, b in zip(th[:-1], th[1:]):
        B.q("zinc", [(UD, 17.90, .285), (UD, 17.90 - .085 * math.sin(b), .285 + .085 * math.cos(b)), (UD, 17.90 - .085 * math.sin(a), .285 + .085 * math.cos(a)), (UD, 17.90, .285)], np.zeros((4, 2)))


def gouttiere(B, a, b, dd, d=.285, z=17.90, r=.085):
    th = np.linspace(0, np.pi, 11)
    arc = [(d + r * math.cos(t), z - r * math.sin(t)) for t in th]
    P_, N_ = [], []
    for (d0, z0), (d1, z1), t0, t1 in zip(arc[:-1], arc[1:], th[:-1], th[1:]):
        P_.append([(dd(a, d1), z1, d1), (dd(b, d1), z1, d1), (dd(b, d0), z0, d0), (dd(a, d0), z0, d0)])
        N_.append([(t1,), (t1,), (t0,), (t0,)])
    n = np.array(N_)[..., 0]
    X = np.array(P_)
    nn = np.cos(n)[..., None] * np.r_[B.pl.n, 0] - np.sin(n)[..., None] * np.array([0, 0, 1.0])
    B.s.quads("f3_zinc", B.pl.p(X[..., 0], X[..., 1], X[..., 2]), np.zeros((len(X), 4, 2)), nn)
    B.tube("zinc", [(dd(a, d + r), z + .004, d + r), (dd(b, d + r), z + .004, d + r)], .009, 6)  # ourlet
    B.q("zinc", [(dd(a, d - r), z - .01, d - r), (dd(a, d + r), z - .01, d + r), (dd(b, d + r), z - .01, d + r), (dd(b, d - r), z - .01, d - r)][::-1][::-1], np.zeros((4, 2)))


def toiture(sac, B):
    """Toit à deux pentes et croupe au sud, égouts et faîtage lus sur le LiDAR 2025."""
    def pan(p, axe):
        p = np.asarray(p, "f8")
        X = OU.p(p[:, 0], p[:, 1], p[:, 2])
        n = np.cross(X[1] - X[0], X[2] - X[0])
        n /= np.linalg.norm(n)
        h = np.r_[OU.t, 0] if axe == "u" else np.r_[OU.n, 0]
        v = np.cross(n, h)
        uv = np.c_[X @ h, X @ v * (-1 if v[2] > 0 else 1)] / 2.8
        for i in range(1, len(X) - 1):
            sac.add("f3_tuile", X[[0, i, i + 1]], uv[[0, i, i + 1]])
    g, f, c, h, e = UD, 15.5, 19.93, 22.2, .25  # bord gauche, bout du faîtage, égout sud
    ze, zk = 17.95, 18.47
    B0 = [(g, ze, e), (c, ze, e), (c - .85, zk, -.6), (g, zk, -.6)]
    pan(B0, "u")
    pan([(g, zk, -.6), (c - .85, zk, -.6), (f, h, -5.12), (g, h, -5.12)], "u")
    pan([(c, ze, e), (c, ze, -10.55), (c - .85, zk, -9.7), (c - .85, zk, -.6)], "d")
    pan([(c - .85, zk, -.6), (c - .85, zk, -9.7), (f, h, -5.12)], "d")
    pan([(c, ze, -10.55), (g, ze, -10.55), (g, zk, -9.7), (c - .85, zk, -9.7)], "u")
    pan([(c - .85, zk, -9.7), (g, zk, -9.7), (g, h, -5.12), (f, h, -5.12)], "u")
    a, b = A0 - .30, A1 + .30  # toit de l'avant-corps
    pan([(a, 17.95, D_BAN + .25), (b, 17.95, D_BAN + .25), (b, 18.43, .35), (a, 18.43, .35)], "u")
    pan([(a, 18.43, .35), (b, 18.43, .35), (b, 18.43, -.60), (a, 18.43, -.60)], "u")
    for u, s in ((a, -1), (b, 1)):
        q = [(u, 17.70, D_BAN + .2), (u, 17.95, D_BAN + .25), (u, 18.43, .35), (u, 18.43, -.6), (u, 17.70, 0)]
        q = q if s > 0 else q[::-1]
        X = OU.p(*np.array(q).T)
        for i in range(1, 4):
            sac.add("f3_zinc", X[[0, i, i + 1]], np.zeros((3, 2)))
    B.tube("tuile", [(g, h - .03, -5.12), (f, h - .03, -5.12)], .11, 10)
    B.tube("tuile", [(f, h - .03, -5.12), (c - .85, zk, -.6), (c, ze, e)], .10, 8)
    # Souches : positions de la fiche (LiDAR).
    for x, y, w, l, t in ((69.5, 123.5, .6, .9, 22.95), (71.2, 123.8, .6, .9, 23.03), (71.9, 117.2, .6, .9, 22.35), (73.6, 117.3, .6, .9, 21.97)):
        q = np.array([x, y]) - OU.a
        u, d = q @ OU.t, q @ OU.n
        B.boite("zinc", u - l / 2, u + l / 2, 19, t, d - w / 2, d + w / 2, faces="fagdh")
        B.boite("zinc", u - l / 2 - .06, u + l / 2 + .06, t, t + .07, d - w / 2 - .06, d + w / 2 + .06, faces="fagdhb")


def descente(B, u, z0, z1, bande, tete):
    """Tuyau photographié : la bande de l'atlas couvre la moitié visible. Colliers et coude vers la gouttière."""
    x, y, w, h = B.loc[bande][:4]
    # t = 0 regarde la rue ; on étale la bande de part et d'autre.
    uv = lambda t, z: ((x + 1 + (w - 2) * np.clip(.5 + .5 * math.sin(2 * math.pi * t), 0, 1)) / AT, (y + np.clip(17.55 - z, 0, 14.7) * PX) / AT)
    B.tube("peint", [(u, z, .085) for z in np.linspace(z0, z1, 40)], .052, 14, uv)
    B.tube("zinc", [(u, z1 - .02, .085), (u, z1 + .06, .10), (u + (tete - u) * .5, z1 + .20, .19), (tete, z1 + .33, .285), (tete, z1 + .45, .285)], .05, 12)
    for z in (3.62, 5.5, 7.4, 9.35, 11.3, 13.2, 15.1, 17.0):
        B.tube("zinc", [(u, z - .017, .085), (u, z + .017, .085)], .059, 14)
        B.boite("zinc", u - .012, u + .012, z - .012, z + .012, 0, .04)


def construire(fa, loc):
    sac = Sac()
    W = lambda u, z: ((u - U0) * PX / AT, (Z1 - z) * PX / AT)
    B = Bati(sac, OU, loc)
    # Angle avec le mur sud : coupe d'onglet des saillies.
    kw = lambda u, d: u + (d * 1.03 if u > OU.L - .01 else 0)
    baies = baies_ouest()
    trous = [(a - s[0], b + s[1], zb, zt) for _, a, b, zs, zh, zb, zt, s, *_ in baies] + SOUP
    ent = (10.98, 14.31, 2.4, 6.335)
    zz = [2.4, 3.655, 3.66, 6.335, 6.34, 6.40, 6.405, 6.60, 6.605, 6.68, 6.70, 17.46]
    us = [UD, OU.L, A0, A1, ent[0], ent[1]] + [x for t in trous for x in t[:2]] + list(np.arange(1, 19.5, 1.0))
    avc = (A0, A1, 6.48, 18.0)
    # Le bandeau s'arrête contre l'avant-corps.
    mur_plan(B, us, zz + [6.48] + [x for t in trous for x in t[2:]], relief_ouest, trous + [ent, avc], W, lambda z: "mouchete" if z < 3.655 else "peint" if 6.337 < z < 6.70 else "enduit", kw)
    for nom, a, b, zs, zh, zb, zt, s, o, bas in baies:
        baie(B, W, nom, a, b, zs, zh, zb, zt, s, o, bas)
    for t in SOUP:
        soupirail(B, W, *t)
    entree(B, W)
    avant_corps(B, loc)
    corniche(sac, B, W, [UD, A0 - .02], kw)
    joue(B, W, zz)
    corniche(sac, B, W, [A1 + .02, OU.L], kw)
    # Corniche de l'avant-corps, retournée sur les côtés.
    for pl, L in ((Plan(OU.h(A0 - .0, D_BAN), OU.h(A1 + .0, D_BAN)), A1 - A0), (Plan(OU.h(A0, 0), OU.h(A0, D_BAN)), D_BAN), (Plan(OU.h(A1, D_BAN), OU.h(A1, 0)), D_BAN)):
        C = Bati(sac, pl, loc)
        g = lambda u, d, L=L, pl=pl: u + (d if (u > L - .01 and L != D_BAN or (L == D_BAN and u > L - .01 and pl.t @ OU.n > 0)) else -d if u < .01 and not (L == D_BAN and pl.t @ OU.n > 0) else 0)
        corniche(sac, C, lambda u, z: W(3 + u, z), [0, L], g)
    # Mur sud.
    x, y, w, h = loc["sud"]
    Ws = lambda u, z: ((x + w - (Z1 - z) * PXS) / AT, (y + np.clip(u, 0.02, 6.88) * PXS) / AT)
    S = Bati(sac, SU, loc)
    ks = lambda u, d: u - (d * 1.03 if u < .01 else 0)
    bs = [(f"s{k}{i}", c - w_ / 2, c + w_ / 2, *r, (.09, .09), VSUD[k][i], "") for k, r in enumerate(RANG) for i, (c, w_) in enumerate(SUD)]
    tr = [(a - s[0], b + s[1], zb, zt) for _, a, b, zs, zh, zb, zt, s, *_ in bs]
    mur_plan(S, [0, SU.L] + list(np.arange(1, 8.5)) + [q for t in tr for q in t[:2]], zz + [q for t in tr for q in t[2:]], relief_ouest, tr, Ws, lambda z: "mouchete" if z < 3.655 else "peint" if 6.337 < z < 6.70 else "enduit", ks)
    for nom, *r in bs:
        baie(S, lambda u, z: W(u - r[0] + 5.28 - .58, z - r[2] + 7.575), nom, *r)
    corniche(sac, S, lambda u, z: W(3 + u, z), [0, SU.L], ks)
    toiture(sac, B)
    descente(B, .285, 2.6, 17.43, "tuyau_g", .10)
    descente(B, 19.40, 2.6, 17.43, "tuyau_d", 19.62)
    descente(S, 6.55, 2.6, 17.43, "tuyau_d", 6.55)
    # Double vitrage de l'entrée : un tiers de reflet, le reste laisse voir le hall.
    vit = cv2.imencode(".png", np.full((4, 4, 4), (196, 200, 198, 84), "u1"))[1].tobytes()
    ims = dict(vitrage=vit, atlas=jpg(cv2.imread(str(fa)), 92), enduit_n=(TEX / "enduit_gratte_normal.jpg").read_bytes(), enduit_orm=(TEX / "enduit_gratte_orm.jpg").read_bytes(),
               pierre_n=(TEX / "beton_normal.jpg").read_bytes(), tuile_a=(TEX / "tuile_mecanique_albedo.jpg").read_bytes(), tuile_n=(TEX / "tuile_mecanique_normal.jpg").read_bytes())
    ecrire(OUT, sac, {k: v for k, v in MATS.items() if k in sac.g or any(k == q[0] for q in sac.vitres)}, ims, "f3")
    print(OUT, sac.ntri(), "triangles", round(OUT.stat().st_size / 1e6, 2), "Mo", {k: sum(len(a[0]) for a in v) for k, v in sac.g.items()}, len(sac.vitres), "vitres")


if __name__ == "__main__":
    construire(*textures("--textures" in sys.argv or "--brut" in sys.argv))
