"""Sol de 1932 du tronçon témoin -> build/rue-1932/sol.glb

    PYTHONPATH=pipeline nice -n 5 python pipeline/rue/sol32.py

Tracés : data/ground/1932.json, découpés par pipeline/ground_data.py (gardés dans data/work/1932/sol/v1).
Niveaux : relief LiDAR de sol.py, raccordé aux pieds de façade des fiches de 1932.
Repère : x est, y nord, z haut, en mètres. Dans le GLB : x = X, y = Z, z = -Y.
"""
from __future__ import annotations

import json
import math
import pickle
import struct
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union
from shapely.strtree import STRtree

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import sol
from config import ROOT
from sol import LUT, bruit, jpeg, orm_de, scan, srgb, triangule, tube, tour

AN = 1932
W = ROOT / "data" / "work" / "1932" / "sol"
SORTIE = ROOT / "build" / "rue-1932" / "sol.glb"
TEX = ROOT / "assets" / "textures"
CADRE = box(*sol.LARGE)
PROCHE = box(36, 84, 88, 160)
MOYEN = box(16, 66, 110, 180)
HAUT = 0.12         # hauteur de bordure
LB = 0.28           # largeur d'une bordure
RANG = 0.11         # largeur d'un rang de pavés
DALLE, NR = 4.4, 40  # côté de la dalle répétée, nombre de rangs
CANIV = 0.24        # deux files de pavés au pied des bordures
LIN = 0.485         # clarté moyenne des textures, ramenées au gris
GRILLE = (50.6, 138.5)  # point bas des deux rigoles : bouche d'égout


# ---------- Tracés

@lru_cache(1)
def plan():
    """Découpage du sol de 1932 par la v1 (sans Blender), calculé une fois."""
    f = W / "v1" / "plan.pkl"
    if not f.exists():
        import ground_data as g

        f.parent.mkdir(parents=True, exist_ok=True)
        g.OUT = f.parent
        g.yard_materials = lambda Q: ["terre"] * len(Q)
        f.write_bytes(pickle.dumps(g.plan_past(str(AN))))
    return pickle.loads(f.read_bytes())[0]


@lru_cache(1)
def releve():
    return json.loads((ROOT / "data" / "ground" / f"{AN}.json").read_text())


def faces_plates(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-3]


@lru_cache(1)
def fiches():
    """Façades et emprises debout en 1932 : ([(a, b, z0, id)], [(polygone, id)])."""
    F, E = [], []
    for q in sorted((ROOT / "data" / "buildings").glob("*.json")):
        d = json.loads(q.read_text())
        for s in d.get("states", []):
            if not (s.get("from") or 0) <= AN < (s.get("to") or 9999):
                continue
            m = s.get("mass") or {}
            if m.get("footprint"):
                E.append((Polygon(m["footprint"]).buffer(0), d["id"]))
            for w in s.get("facades", []):
                a, b = np.array(w["a"][:2], "f8"), np.array(w["b"][:2], "f8")
                if math.dist(a, b) > 0.3 and CADRE.contains(Point(a)) and w.get("z0") is not None:
                    F.append((a, b, float(w["z0"]), d["id"], s.get("from")))
    return F, E


@lru_cache(1)
def zones():
    """Emprises : bas (chaussée, ruelle), trottoir, cour ; bordures ; caniveaux et rigoles pavés."""
    P = [dict(f, poly=f["poly"].intersection(CADRE)) for f in plan() if f["poly"].intersects(CADRE)]
    P = [f for f in P if f["poly"].area > 0.01]
    bas = unary_union([f["poly"] for f in P if f["cls"] in ("chaussee", "ruelle", "eau")]).buffer(0.005)
    haut = unary_union([f["poly"] for f in P if f["cls"] in ("trottoir", "ilot", "quai")]).buffer(0.005)
    # Bordures arrondies : les coins vifs du relevé sont repris au rayon de la photo.
    r = 0.9
    ext = CADRE.buffer(20)
    libre = unary_union([bas, haut])
    bas = bas.buffer(-r / 2).buffer(r / 2 + r).buffer(-r).intersection(libre).union(bas.difference(haut.buffer(r)))
    haut = libre.difference(bas)
    haut = haut.buffer(-0.16).buffer(0.16).intersection(haut)  # ni pointe ni languette de trottoir
    bas = libre.difference(haut)
    bas, haut = (unary_union([q for q in faces_plates(g) if q.area > 0.6]) for g in (bas, haut))
    l = haut.boundary.intersection(bas.buffer(0.012)).intersection(CADRE.buffer(-0.02))
    l = linemerge([q for q in getattr(l, "geoms", [l]) if q.geom_type == "LineString" and q.length > 0])
    lignes = [q.simplify(0.01) for q in getattr(l, "geoms", [l]) if q.length > 0.4]
    rig = [LineString(q["ligne"] if isinstance(q, dict) else q) for q in rigoles_()]
    return dict(faces=P, bas=bas, haut=haut, lignes=lignes, bordure=unary_union(lignes), rigoles=rig, rigole=unary_union(rig), ext=ext)


def rigoles_():
    return [[[54.97, 126.93], [53.31, 131.28], [52.27, 133.98], [50.6, 138.5]], [[48.1, 124.87], [49.16, 130.1], [49.74, 133.15], [50.6, 138.5]]]


# ---------- Niveaux

def _pts(x, y):
    x, y = np.atleast_1d(np.asarray(x, "f8")), np.atleast_1d(np.asarray(y, "f8"))
    return x, y, shapely.points(x, y)


def rampe(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def cote_haut(l):
    """1 si le trottoir est à gauche de la ligne, -1 sinon (avis de plusieurs points)."""
    n = 0
    for s in np.linspace(0.05, 0.95, 25) * l.length:
        a, b = (np.array(l.interpolate(s + d).coords[0][:2]) for d in (-0.02, 0.02))
        t = (b - a) / max(math.dist(a, b), 1e-9)
        n += 1 if zones()["haut"].contains(Point(a + np.array([-t[1], t[0]]) * 0.08)) else -1
    return 1 if n > 0 else -1


def _z_bas(x, y):
    """Chaussée : relief d'aujourd'hui, léger bombement, caniveaux et rigoles creusés, grille au point bas."""
    x, y, p = _pts(x, y)
    Z = zones()
    z = sol.z_route(x, y)
    b, r = shapely.distance(p, Z["bordure"]), shapely.distance(p, Z["rigole"])
    z = z + 0.022 * rampe(b / 2.2) - 0.010 * np.exp(-(b / 0.22) ** 2)
    g = np.hypot(x - GRILLE[0], y - GRILLE[1])
    return z - 0.038 * np.exp(-(r / 0.27) ** 2) - 0.03 * np.exp(-(g / 0.7) ** 2)


@lru_cache(1)
def z_grille():
    return float(_z_bas(*GRILLE)[0])


def z_bas(x, y):
    """Niveau de la chaussée ; plan sous la grille."""
    x, y = np.atleast_1d(np.asarray(x, "f8")), np.atleast_1d(np.asarray(y, "f8"))
    k = rampe((np.hypot(x - GRILLE[0], y - GRILLE[1]) - 0.40) / 0.35)
    return z_grille() + (_z_bas(x, y) - z_grille()) * k


@lru_cache(1)
def seuils():
    """Points (x, y, z) au pied des façades de 1932."""
    out = []
    t = sol.zones()["trottoir"]
    for a, b, z0, _, debut in fiches()[0]:
        n = max(2, int(math.dist(a, b)))
        u = (b - a) / math.dist(a, b)
        m = np.array([u[1], -u[0]])
        for s in np.linspace(0, 1, n):
            q = a + (b - a) * s
            w = q + m * 0.35
            z = float(sol.z_route(w[:1], w[1:])[0])
            if (debut or 0) < AN and shapely.contains_xy(t, *w) and z0 is not None:
                z0_ = min(z0, float(sol.z_trottoir(w[:1], w[1:])[0]))
            else:
                z0_ = z0
            out.append((*q, float(np.clip(z0_, z + 0.03, z + 0.32))))
    return np.array(out)


def _seuil(x, y):
    from scipy.spatial import cKDTree

    S = seuils()
    d, i = cKDTree(S[:, :2]).query(np.c_[x, y], k=40)
    w = 1 / np.maximum(d, 0.7) ** 2
    return (S[i, 2] * w).sum(1) / w.sum(1), d[:, 0]


def h_bordure(x, y):
    """Vue de bordure : 12 cm, presque rien aux passages de porte relevés."""
    x, y, p = _pts(x, y)
    d = np.full(len(x), 9.0)
    for q in releve().get("abaisses", []):
        l = q.get("ligne", q.get("pts")) if isinstance(q, dict) else q
        d = np.minimum(d, shapely.distance(p, LineString(l)))
    return HAUT * (1 - 0.85 * rampe(1 - d / 1.6))


def z_haut(x, y):
    """Trottoir : bordure, faible pente vers les murs, pied de façade à la cote des fiches."""
    x, y, p = _pts(x, y)
    zr = sol.z_route(x, y)
    b = shapely.distance(p, zones()["bordure"])
    z = zr + h_bordure(x, y) + np.minimum(0.015 * b, 0.03)
    s, d = _seuil(x, y)
    s = np.clip(s, zr + 0.03, zr + 0.32)
    k = np.clip(b / np.maximum(b + d, 1e-3), 0, 1) * rampe(1 - d / 2.6)
    return z + (s - z) * k


def z_cour(x, y):
    """Cour et terrain vague : raccord entre chaussée et trottoir selon le plus proche."""
    x, y, p = _pts(x, y)
    a, b = shapely.distance(p, zones()["bas"]), shapely.distance(p, zones()["haut"])
    k = a / np.maximum(a + b, 1e-3)
    s, d = _seuil(x, y)
    lo = sol.z_route(x, y) + 0.02 * rampe(a)
    z = z_bas(x, y) * (1 - rampe(a)) + lo * rampe(a)
    z = z + (z_haut(x, y) - z) * k
    s = np.clip(s, lo - 0.05, lo + 0.3)
    return z + (s - z) * rampe(1 - d / 1.5) * rampe(a / 0.6)


# ---------- Esplanade devant le no 4 : sable tassé (matière et dessin supposés, forme relevée)

ESPLANADE = box(42, 94, 66, 115)
SABLE = np.array([0.262, 0.212, 0.152])  # sable du Rhin sec et tassé, beige gris


@lru_cache(1)
def sable():
    """Emprise : la partie large du trottoir lisse, sans les bandes étroites le long des rues."""
    return unary_union([q for q, _, m, *_ in morceaux()[0] if m == "sol_sable"])


def _b(x, y, e, g):
    from scipy.ndimage import map_coordinates

    return map_coordinates(bruit(512, 512, 6, g), [np.mod(y * e + 7.3 * g, 511), np.mod(x * e + 3.1 * g, 511)], order=1) - 0.5


# Passages : roues d'une charrette à bras qui coupe l'angle, deux fois.
ORNIERES = [LineString([(64.2, 108.2), (61.4, 107.6), (57.5, 106.6), (53.0, 105.9), (47.0, 106.6), (43.0, 108.0)]),
            LineString([(56.8, 113.4), (57.4, 110.4), (58.0, 107.4), (57.2, 103.6), (55.4, 100.4), (54.0, 96.0)])]


def _sable(x, y):
    """Relief et marques du sable en chaque point : creux, flaque sèche, ornière, gravier, bord."""
    x, y, p = _pts(x, y)
    lisse = lambda v, a, c: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (c - a), 0, 1))
    bord = shapely.distance(p, sable().boundary)
    large = _b(x, y, 2.6, 51) + 0.45 * _b(x, y, 7.0, 52)
    flaque = lisse(-large + 0.10 * _b(x, y, 22, 53), 0.17, 0.26) * lisse(bord, 0.3, 0.9)
    roue = np.zeros(len(x))
    for l in ORNIERES:
        d = shapely.distance(p, l) + 0.05 * _b(x, y, 4.0, 54)
        roue = np.maximum(roue, np.exp(-((d - 0.55) / 0.05) ** 2) * lisse(_b(x, y, 3.0, 55), -0.22, 0.12))
    gravier = lisse(_b(x, y, 9.0, 56) + 0.5 * _b(x, y, 26, 57) + 0.30 * np.exp(-(bord / 0.55) ** 2), 0.02, 0.34) * (1 - flaque)
    pas_ = _b(x, y, 24, 58)  # creux et bosses laissés par les pieds
    dz = 0.020 * large + 0.007 * pas_ * (1 - 0.8 * flaque) - 0.014 * roue - 0.004 * flaque
    return dz * lisse(bord, 0.02, 0.45), flaque, roue, gravier, bord, large


def z_sable(x, y):
    return z_haut(x, y) + _sable(x, y)[0]


def ton_sable(x, y):
    dz, flaque, roue, gravier, bord, large = _sable(x, y)
    x, y, _ = _pts(x, y)
    mur = _seuil(x, y)[1]
    k = np.exp(0.22 * _b(x, y, 1.7, 59) + 0.20 * _b(x, y, 8.0, 60) + 0.42 * _b(x, y, 34, 61))
    k = k * (1 - 0.30 * np.exp(-(mur / 0.45) ** 2)) * (1 - 0.14 * np.exp(-(bord / 0.30) ** 2)) * (1 - 0.30 * roue)
    lisere = np.exp(-((flaque - 0.35) / 0.22) ** 2)  # dépôt brun au bord de la flaque
    k = k * (1 + 0.16 * flaque) * (1 - 0.20 * lisere) * (1 - 0.12 * gravier)
    t = SABLE * k[:, None]
    t = t * (1 + (0.35 * gravier)[:, None] * [-0.05, 0.0, 0.10])  # gravier plus gris que le sable
    mousse = np.clip(np.exp(-(np.minimum(mur, bord) / 0.16) ** 2) * (0.1 + 1.4 * _b(x, y, 6, 62)), 0, 0.35)[:, None]
    return t * (1 - mousse * [0.30, 0.12, 0.42]) / LIN


@lru_cache(1)
def cailloux():
    """Image de 2,4 m du sable tassé : grains fins et gravillons roulés de 4 à 18 mm, couleur, normale, occlusion et rugosité."""
    N, T = 1024, 2.4
    r = np.random.default_rng(77)
    flou = lambda a, s: cv2.GaussianBlur(np.tile(a, (3, 3)), (0, 0), s)[N:2 * N, N:2 * N]
    g = lambda s: (lambda a: a / a.std())(flou(r.normal(0, 1, (N, N)).astype("f4"), s))
    H = 0.0007 * g(1.1) + 0.0009 * g(4) + 0.0016 * g(17)
    C = np.exp(0.10 * g(0.7) + 0.06 * g(3) + 0.06 * g(24))[..., None] * np.ones(3)
    amas = flou(r.normal(0, 1, (N, N)).astype("f4"), 34)
    amas = (amas - amas.min()) / np.ptp(amas)
    yy, xx = np.mgrid[-13:14, -13:14].astype("f4")
    for _ in range(9500):
        i, j = r.integers(0, N, 2)
        if r.random() > amas[j, i] ** 1.6 * 1.6:
            continue
        a = np.clip(r.lognormal(math.log(0.0042), 0.50), 0.0022, 0.014) / T * N
        b, t = a * r.uniform(0.6, 0.95), r.uniform(0, 3.14)
        u, v = xx * math.cos(t) + yy * math.sin(t), -xx * math.sin(t) + yy * math.cos(t)
        d = 1 - (u / a) ** 2 - (v / b) ** 2
        m = np.clip(d * 1.6 + 0.3, 0, 1)
        q = np.ix_(np.arange(j - 13, j + 14) % N, np.arange(i - 13, i + 14) % N)
        H[q] = np.where(d > 0, np.maximum(H[q], np.sqrt(np.clip(d, 0, 1)) * b * T / N * 0.62), H[q])
        ton = r.choice([0.55, 0.90, 1.30, 1.75], p=[0.25, 0.35, 0.28, 0.12]) * r.uniform(0.9, 1.1) * np.array([1 + r.normal(0, 0.03), 1.0, 1 + r.normal(0.02, 0.05)])
        C[q] = C[q] * (1 - m[..., None]) + ton * m[..., None]
        o = np.clip((d + 1.1) / 1.1, 0, 1) * (d <= 0)  # ombre de contact
        C[q] *= 1 - 0.45 * o[..., None]
    C *= LIN / C.mean((0, 1))
    gx, gy = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * N / T / 2, (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * N / T / 2
    n = np.dstack([-gx, gy, np.ones_like(H)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    occ = np.clip(1 - 60 * (flou(H, 5) - H), 0.6, 1)
    return srgb(C)[..., ::-1], ((n[..., ::-1] * 0.5 + 0.5) * 255 + 0.5).astype("u1"), cv2.resize(orm_de(occ * 255, np.full_like(H, 238)), (512, 512), interpolation=cv2.INTER_AREA)


def z(x, y):
    """Niveau du sol de 1932 en tout point (utile aux autres lots)."""
    x, y, p = _pts(x, y)
    h, b = shapely.contains(zones()["haut"], p), shapely.contains(zones()["bas"], p)
    e = shapely.contains(sable(), p)
    h_ = z_haut(x, y) + (np.where(e, _sable(x, y)[0], 0) if e.any() else 0)
    return np.where(h, h_, np.where(b, z_bas(x, y), z_cour(x, y)))


# ---------- Dalle de pavés en rangs : une image répétée et les mêmes pavés en volume

@lru_cache(1)
def rangs():
    """Pavés de la dalle : [(4 coins x, y en m, creux de teinte)]. Rangs de 11 cm, longueurs et pose irrégulières."""
    r = np.random.default_rng(32)
    e = DALLE / NR
    s = np.linspace(0, 2 * math.pi, 129)[:-1]
    ondes = [sum(a * np.sin(k * s + f) for k, a, f in zip((1, 2, 3, 5), r.normal(0, (0.005, 0.004, 0.003, 0.002)), r.uniform(0, 6.28, 4))) for _ in range(NR)]
    ligne = lambda j, x: j * e + np.interp(np.mod(x, DALLE), np.r_[s, 2 * math.pi] / (2 * math.pi) * DALLE, np.r_[ondes[j % NR], ondes[j % NR][0]])
    out = []
    for j in range(NR):
        n = []
        while sum(n) < DALLE:
            n.append(float(np.clip(r.normal(0.128, 0.022), 0.085, 0.185)))
        n = np.array(n) * DALLE / sum(n)
        x = np.r_[0, np.cumsum(n)] + r.uniform(0, 0.13)
        biais = r.normal(0, 0.005, len(n))
        biais = np.r_[biais, biais[0]]
        for i in range(len(n)):
            a, b, c, d = x[i] - biais[i], x[i + 1] - biais[i + 1], x[i + 1] + biais[i + 1], x[i] + biais[i]
            out.append(np.array([[a, ligne(j, a)], [b, ligne(j, b)], [c, ligne(j + 1, c)], [d, ligne(j + 1, d)]]) + r.normal(0, 0.0015, (4, 2)))
    return out


def _grains():
    """Grain de roche relevé sur des scans, ramené à une moyenne de 1."""
    G = []
    for n in ("Granite005A/*_Color.jpg", "Concrete047A/*_Color.jpg", "Granite002A/*_Color.jpg"):
        a = LUT[scan(n, 1024)]
        a = (a / np.maximum(cv2.GaussianBlur(a, (0, 0), 60), 1e-3)).mean(-1)
        if n[0] == "G":  # granit : grain gardé, grosses taches presque effacées
            a = 1 + (a - cv2.GaussianBlur(a, (0, 0), 3)) * 0.55 + (cv2.GaussianBlur(a, (0, 0), 3) - 1) * 0.30
        G.append(np.clip(a, 0.55, 1.5))
    return G


def dalle_rangs(px=2048):
    """Dalle de 4,4 m : couleur, normale, occlusion et rugosité, joints de terre, têtes de pavés usées."""
    r = np.random.default_rng(33)
    m = px / DALLE
    H = np.full((px, px), -0.013, "f4")
    C = np.zeros((px, px, 3), "f4")
    T = np.zeros((px, px), "f4")  # 1 dans un pavé
    terre = LUT[scan("Ground023/*_Color.jpg", 1024)]
    terre = np.tile(terre, (2, 2, 1))[:px, :px]
    terre = terre / terre.mean((0, 1)) * np.array([0.155, 0.205, 0.255])
    gros = cv2.resize(np.tile(bruit(256, 256, 3, 7), (1, 1)), (px, px), interpolation=cv2.INTER_CUBIC)
    fin = cv2.GaussianBlur(r.normal(0, 1, (px, px)).astype("f4"), (0, 0), 2.2, borderType=cv2.BORDER_REFLECT)
    fin /= fin.std()
    H += fin * 0.0009 + (gros - gros.mean()) * 0.004
    G = _grains()
    # Teintes BVR relatives : grès beige, grès rose, gris, gris bleu, brun.
    tons = np.array([(0.87, 0.98, 1.06), (0.84, 0.91, 1.06), (0.96, 1.0, 1.02), (1.02, 1.0, 0.97), (0.72, 0.82, 0.92)])
    for q in rangs():
        lo, hi = np.floor((q.min(0) - 0.006) * m).astype(int), np.ceil((q.max(0) + 0.006) * m).astype(int)
        X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        x, y = (X + 0.5) / m, (Y + 0.5) / m
        D = []
        for a, b in zip(q, np.roll(q, -1, 0)):
            t = (b - a) / np.linalg.norm(b - a)
            D.append(t[0] * (y - a[1]) - t[1] * (x - a[0]))
        D = np.stack(D) - r.uniform(0.0025, 0.0065, 4)[:, None, None]
        k = 0.010  # coins arrondis
        d = -np.log(np.exp(-D / k * 1.6).sum(0)) * k / 1.6
        h, w = d.shape
        d = d + cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype("f4"), (0, 0), 3.0) * 0.010
        c = q.mean(0)
        g = r.normal(0, 1, 2)
        dome = 1 - np.clip((((x - c[0]) / 0.075) ** 2 + ((y - c[1]) / 0.06) ** 2), 0, 1.3)
        z_ = 0.0095 * (1 - np.exp(-np.clip(d, 0, 1) / 0.0065)) + 0.0025 * dome + ((x - c[0]) * g[0] + (y - c[1]) * g[1]) * 0.016 + r.normal(0, 0.0012) - 0.0085
        gi = G[r.integers(0, 3)]
        i, j = r.integers(0, 1024 - h), r.integers(0, 1024 - w)
        gr = gi[i:i + h, j:j + w]
        z_ = z_ + (gr - 1) * 0.0016
        ton = tons[r.choice(5, p=(0.34, 0.2, 0.24, 0.12, 0.10))] * np.exp(r.normal(0, 0.12)) * 0.50
        al = np.clip(d / 0.0022, 0, 1)
        usure = 0.80 + 0.24 * np.clip(d / 0.02, 0, 1)
        Yi, Xi = (px - 1 - Y) % px, X % px  # image : ligne 0 en haut
        dessus = z_ > H[Yi, Xi]
        al = al * dessus
        C[Yi, Xi] = C[Yi, Xi] * (1 - al[..., None]) + (ton * (gr * usure)[..., None]) * al[..., None]
        H[Yi, Xi] = np.where(dessus & (d > 0), np.maximum(z_, H[Yi, Xi]), H[Yi, Xi])
        T[Yi, Xi] = np.maximum(T[Yi, Xi], al)
    # Terre dans les joints et poussière prise dans les creux des têtes.
    C += terre * (1 - T)[..., None]
    pous = np.clip(0.12 + (gros - 0.5) * 1.5, 0, 0.5) * T
    C = C * (1 - pous[..., None]) + np.array([0.36, 0.41, 0.45]) * pous[..., None]
    b = 24
    B = cv2.copyMakeBorder(H, b, b, b, b, cv2.BORDER_WRAP)
    n = sol.normale_de(B, m / sol.TX * 0.85)[b:-b, b:-b]
    creux = np.clip((cv2.GaussianBlur(B, (0, 0), 7) - B)[b:-b, b:-b] / 0.006, 0, 1)
    occ = 255 * (1 - 0.55 * creux)
    rug = 255 * np.clip(0.90 - 0.16 * T * np.clip((H + 0.002) / 0.006, 0, 1), 0, 1)
    C *= LIN / C.mean()
    C *= (1 - 0.18 * creux)[..., None]
    n = cv2.resize(n, (1600, 1600), interpolation=cv2.INTER_AREA)
    return srgb(C), n, cv2.resize(orm_de(occ, rug), (1024, 1024), interpolation=cv2.INTER_AREA)


# ---------- Matières

BOUE = LUT[[0x6F, 0x64, 0x55]] / LIN  # terre des caniveaux
AXES = {"Rue du Jeu de Paume": 112.5, "Place de Zurich": 98.0}
PARTAGE = [(43, 97), (46.5, 112), (48.1, 124.87), (49.16, 130.1), (49.74, 133.15), (50.6, 138.5), (50, 153)]


def lin(hexa):
    return LUT[[int(hexa[i:i + 2], 16) for i in (1, 3, 5)]]  # RVB


def axe_de(q, nom):
    if nom in AXES:
        return AXES[nom]
    c = np.asarray(q.minimum_rotated_rectangle.exterior.coords)[:, :2]
    d = np.diff(c, axis=0)[:2]
    v = d[int(np.argmax(np.linalg.norm(d, axis=1)))]
    return math.degrees(math.atan2(v[1], v[0])) % 180


@lru_cache(1)
def morceaux():
    """Faces prêtes à mailler : [(polygone, niveau, matière, teinte, axe, décalage de texture)]."""
    Z = zones()
    G = [z_ for z_ in releve()["zones"] if z_.get("cls") == "cour"]
    out = []
    ouest = Polygon([(-60, 60), (43, 60), *PARTAGE, (50, 170), (-60, 170)])
    pris = []
    r = np.random.default_rng(3)
    canal = Z["bordure"].buffer(CANIV).intersection(Z["bas"])
    rig = Z["rigole"].buffer(0.21).intersection(Z["bas"])
    canal = unary_union([canal, rig]).intersection(PROCHE)
    # Reprises : pavés déposés puis reposés, un peu autres.
    repr_ = [rotate(box(-a / 2, -b / 2, a / 2, b / 2), t).__class__([(x + X, y + Y) for x, y in rotate(box(-a / 2, -b / 2, a / 2, b / 2), t).exterior.coords])
             for X, Y, a, b, t in ((44.6, 131.2, 2.6, 1.43, 170.5), (56.2, 121.4, 1.8, 2.09, 18), (73.0, 88.5, 1.6, 2.2, 22.5), (41.2, 143.6, 5.2, 0.88, 170.5), (53.6, 145.8, 1.32, 1.1, 18))]
    for f in Z["faces"]:
        q, k = f["poly"], f["cls"]
        if k in ("chaussee", "ruelle", "eau"):
            q = q.buffer(0.02).intersection(Z["bas"])
        elif k in ("trottoir", "ilot", "quai"):
            q = q.buffer(0.02).intersection(Z["haut"])
        q = q.difference(unary_union(pris)) if pris else q
        pris.append(q)
        f["q"] = q
    # Ce que l'arrondi des coins a libéré va à la face voisine.
    reste = {"bas": Z["bas"].difference(unary_union(pris)), "haut": Z["haut"].difference(unary_union(pris))}
    for c, g in reste.items():
        for q in faces_plates(g):
            V = [f for f in Z["faces"] if (f["cls"] in ("chaussee", "ruelle")) == (c == "bas") and f["cls"] != "cour"]
            v = min(V, key=lambda f: f["q"].distance(q))
            v["q"] = unary_union([v["q"], q.buffer(0.001)])
    # Partie large du trottoir du no 4, d'un seul tenant : l'esplanade en sable.
    espl = unary_union([f["q"].buffer(0.02) for f in Z["faces"] if f["cls"] in ("trottoir", "ilot", "quai") and f["mat"] == "asphalte" and f["poly"].centroid.y < 113])
    espl = espl.intersection(ESPLANADE).difference(Z["bas"].buffer(LB - 0.012)).buffer(-1.6).buffer(1.6)
    out.append((max(faces_plates(espl), key=lambda g: g.area), z_sable, "sol_sable", np.ones(3), 17.0, (0, 0)))
    for f in Z["faces"]:
        k, nom = f["cls"], f["nom"]
        q = f["q"]
        ton = lin(f["tint"]) / LIN
        dec = tuple(r.uniform(0, 1, 2))
        if k in ("chaussee", "ruelle", "eau"):
            q = q.difference(canal)
            mat = "sol_asphalte" if f["mat"] == "asphalte" else "sol_pave_rangs"
            if nom == "Rue du Saint-Gothard" and k == "chaussee":
                L = [(q.intersection(ouest), 80.5, dec), (q.difference(ouest), 108.0, (dec[1], dec[0]))]
            else:
                L = [(q, axe_de(q, nom), dec)]
            for g, a, dd in L:
                for i, p in enumerate(repr_):
                    e = g.intersection(p)
                    if e.area > 0.3:
                        out.append((e, z_bas, mat, ton * (0.86, 0.87, 0.90) if i % 2 else ton * (1.10, 1.07, 1.03), a + (1.5, -2, 1, 0, 2)[i], (dd[0] + 0.37, dd[1] + 0.21)))
                        g = g.difference(p)
                out.append((g, z_bas, mat, ton * (0.95, 1.0, 1.08), a, dd))  # grès gris : moins orange
        elif k == "cour":
            for z_ in G:
                p = Polygon(z_["poly"]).buffer(0) if "poly" in z_ else LineString(z_["ligne"]).buffer(z_.get("largeur", 1.2) / 2)
                e = q.intersection(p)
                if e.area > 0.05:
                    m = {"terre_herbe": "sol_terre_herbe", "herbe": "sol_terre_herbe", "potager": "sol_terre", "gravier": "sol_gravier"}.get(z_["mat"], "sol_terre")
                    out.append((e, z_cour, m, lin(z_["tint"]) / LIN, 0.0, (0, 0)))
                    q = q.difference(p)
            # Cours pavées, seulement ce qu'un passant peut entrevoir ; le reste en terre battue.
            out.append((q, z_cour, "sol_pave_rangs" if f["mat"].startswith("pave") else "sol_terre", ton * 0.9, 20.0, dec))
        else:
            q = q.difference(Z["bas"].buffer(LB - 0.012))
            m = {"gravier": "sol_gravier", "terre": "sol_terre"}.get(f["mat"], "sol_dalle")
            if f["mat"] == "asphalte" and f["poly"].centroid.y < 113:
                m = "sol_asphalte"  # trottoir lisse du no 4, vu en 1930 et en 1942 ; en face, des dalles
                ton = ton * (0.73, 0.715, 0.69)
                q = unary_union([g for g in faces_plates(q.difference(espl.buffer(-0.02))) if g.area > 0.05])
            a = axe_de(q, nom) if q.area > 0.05 else 0
            if nom == "Rue du Saint-Gothard":
                for g, a in ((q.intersection(box(-60, 0, 43, 300)), 80.5), (q.difference(box(-60, 0, 43, 300)), 108.0)):
                    out.append((g, z_haut, m, ton * 0.85, a, dec))
                continue
            out.append((q, z_haut, m, ton * 0.85, a, dec))
    out.append((canal.buffer(0.03).difference(Z["haut"]), lambda x, y: z_bas(x, y) - 0.004, "sol_terre", BOUE, 0.0, (0, 0)))
    return [m for m in out if m[0].area > 0.004], canal


TAILLE = dict(sol_pave_rangs=DALLE, sol_dalle=5.2, sol_asphalte=4.0, sol_terre=3.0, sol_terre_herbe=3.0, sol_gravier=2.0, sol_sable=2.4, bordure_granit=4.0)


def uv_de(x, y, mat, axe, dec):
    """Texture dans l'axe de la rue : les rangs de pavés vont d'un trottoir à l'autre."""
    a = math.radians(axe)
    u, v = -x * math.sin(a) + y * math.cos(a), x * math.cos(a) + y * math.sin(a)
    if mat == "sol_dalle":  # rangs de dalles le long de la bordure
        u, v = v, -u
    t = TAILLE[mat]
    return np.c_[u / t + dec[0], 1 - (v / t + dec[1])]


def salete(x, y, bas=True):
    """Teinte posée aux sommets : boue au pied des bordures et des murs, usure et taches au hasard."""
    from scipy.ndimage import map_coordinates

    x, y, p = _pts(x, y)
    n = lambda e, g: map_coordinates(bruit(256, 256, 6, g), [np.mod(y * e, 255), np.mod(x * e, 255)], order=1) - 0.5
    b, r = shapely.distance(p, zones()["bordure"]), shapely.distance(p, zones()["rigole"])
    k = np.exp((0.20 if bas else 0.14) * n(1.3, 5) + (0.28 if bas else 0.18) * n(4.0, 6))
    if bas:
        k = k * (1 - 0.20 * np.exp(-(b / 0.40) ** 2)) * (1 - 0.22 * np.exp(-(r / 0.42) ** 2))
    else:
        k = k * (1 - 0.38 * np.exp(-(_seuil(x, y)[1] / 0.35) ** 2)) * (1 - 0.16 * np.exp(-(b / 0.5) ** 2))
    s = 0.08 * n(0.9, 8)[:, None]
    t = k[:, None] * (1 + s * np.array([1.0, 0.0, -1.0]))
    if not bas:  # terre apportée par les pas, taches d'eau séchée, passage poli au milieu : dessin supposé
        d = lambda v, a, c: np.clip((v - a) / (c - a), 0, 1)
        terre = d(n(1.1, 21) + 0.55 * n(3.1, 22), 0.05, 0.30)[:, None]
        eau = d(n(0.75, 23) + 0.35 * n(2.3, 24), 0.12, 0.17)[:, None]
        poli = np.exp(-((b - 1.35 - 0.8 * n(0.5, 25)) / 0.45) ** 2)[:, None]
        t = t * (1 - terre * [0.24, 0.30, 0.38]) * (1 - 0.16 * eau) * (1 + 0.10 * poli)
    return t


def coule(x, y):
    """Asphalte coulé : gris chaud plutôt que sable, coulées de teintes différentes, plaques usées et taches sombres (supposé)."""
    from scipy.ndimage import map_coordinates

    n = lambda e, g: map_coordinates(bruit(256, 256, 6, g), [np.mod(np.asarray(y) * e, 255), np.mod(np.asarray(x) * e, 255)], order=1) - 0.5
    d = lambda v, a, c: np.clip((v - a) / (c - a), 0, 1)
    k = np.exp(0.45 * n(1.7, 41) + 0.55 * n(5.0, 42) + 0.5 * n(13.0, 43))
    k = k * (1 - 0.42 * d(n(3.4, 44) + 0.6 * n(9.0, 45), 0.20, 0.42)) * (1 + 0.16 * d(n(2.6, 46) + 0.5 * n(8.0, 47), 0.18, 0.40))
    return k[:, None] * np.array([0.74, 0.80, 0.90])


def grain_coule(a):
    """Image de l'asphalte : gravillons plus francs, petits trous et nuages ; clarté moyenne inchangée."""
    v = a.astype("f4") / 255
    m = v.mean((0, 1))
    h, w = v.shape[:2]
    r = np.random.default_rng(47)
    flou = lambda s: (lambda b: (b - b.mean()) / b.std())(cv2.GaussianBlur(np.tile(r.standard_normal((h, w), "f4") if s else 0, (3, 3)), (0, 0), s)[h:2 * h, w:2 * w])
    g, n1, n2, n3 = flou(1.6), flou(3.5), flou(14), flou(45)
    k = 1 + 0.045 * g + 0.025 * n1 + 0.02 * n2 + 0.012 * n3 - 0.22 * np.clip(n1 - 2.2, 0, 1) + 0.12 * np.clip(g - 2.1, 0, 1)
    v = (m + (v - m) * 1.25) * k[..., None]
    return np.clip(v * (m / v.mean((0, 1))) * 255, 0, 255).astype("u1")


# ---------- Maillages

def sols(M):
    L, canal = morceaux()
    fin = zones()["rigole"].buffer(0.85)  # creux des rigoles : maille serrée
    murs = unary_union([q.buffer(-0.5) for q, _ in fiches()[1]])
    for q, niv, mat, ton, axe, dec in L:
        q = q.difference(murs)
        if mat == "sol_sable":  # maille fine devant la vue nord et au bord, plus large ailleurs
            pres = Point(64.5, 104.5).buffer(8.5)
            for zone, pas in ((pres, 0.075), (CADRE.difference(pres), 0.20)):
                p, f = triangule(unary_union([g for g in faces_plates(q.intersection(zone.buffer(0.01))) if g.area > 0.02]), pas)
                M("sol_sable_proche|sol_sable").ajoute(np.c_[p, niv(*p.T)], sol.pente(niv, *p.T, 0.06), uv_de(*p.T, mat, axe, dec), f, np.clip(ton_sable(*p.T), 0, 1))
            continue
        for c, zone, pas in (("proche", fin, 0.17), ("proche", PROCHE.difference(fin), 0.55), ("moyen", MOYEN.difference(PROCHE), 1.6), ("loin", CADRE.difference(MOYEN), 5.0)):
            g = q.intersection(zone.buffer(0.02))  # recouvrement : aucune fente entre deux mailles
            if g.is_empty or g.area < 0.004:
                continue
            if niv is z_haut and pas == 0.55:
                pas = 0.30  # la terre et les taches des trottoirs demandent une maille plus fine
            if ton is BOUE and c == "proche":
                pas = 0.22
            p, f = triangule(g, pas if mat != "sol_pave_rangs" or niv is not z_cour else pas * 2)
            if not len(f):
                continue
            z_ = niv(*p.T)
            n = sol.pente(niv, *p.T)
            c_ = np.clip(ton * salete(*p.T, niv is not z_haut) * (coule(*p.T) if mat == "sol_asphalte" else 1), 0, 1)
            M(f"{mat}_{c}|{mat}").ajoute(np.c_[p, z_], n, uv_de(*p.T, mat, axe, dec), f, c_)


def comble(M):
    """Sol simple partout où il n'y en a pas : sous les bâtiments, derrière eux et dans les miettes du découpage."""
    murs = unary_union([q.buffer(-0.5) for q, _ in fiches()[1]])
    vide = CADRE.difference(unary_union([m[0] for m in morceaux()[0]]).difference(murs).buffer(0.004))
    dalles = [m for m in morceaux()[0] if m[1] is z_haut]
    terre = (lambda x, y: z(x, y) - 0.006, "sol_terre", BOUE, 0.0, (0, 0))
    for c, zone, pas in (("proche", PROCHE, 2.5), ("moyen", MOYEN.difference(PROCHE), 5.0), ("loin", CADRE.difference(MOYEN), 12.0)):
        g = vide.intersection(zone.buffer(0.02))
        for q in [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-5]:
            # Une miette au bord d'un trottoir continue ses dalles, au même niveau ; le reste est en terre.
            v = min(dalles, key=lambda m: m[0].distance(q))
            miette = c == "proche" and q.area < 1 and v[0].distance(q) < 0.02
            niv, mat, ton, axe, dec = v[1:] if miette else terre
            p, f = triangule(q.buffer(0.01 if miette else 0.05, join_style=2).simplify(0.005 if miette else 0.02 if c == "proche" else 0.045), 0.4 if miette else pas)
            if len(f):
                t = np.clip(ton * salete(*p.T, not miette), 0, 1)
                M(f"{mat}_{c}|{mat}").ajoute(np.c_[p, niv(*p.T)], sol.pente(niv, *p.T), uv_de(*p.T, mat, axe, dec), f, t)
    # Chant des dalles là où le trottoir finit sur une cour : la marche n'est plus ouverte dessous.
    l = zones()["haut"].boundary.difference(zones()["bordure"].buffer(0.05)).difference(murs).intersection(PROCHE)
    l = linemerge([q for q in getattr(l, "geoms", [l]) if q.geom_type == "LineString"])
    for q in getattr(l, "geoms", [l]):
        n = max(2, math.ceil(q.length / 1.2) + 1)
        p = np.array([q.interpolate(t).coords[0][:2] for t in np.linspace(0, q.length, n)])
        h, b = z_haut(*p.T), z_cour(*p.T)
        for i in np.flatnonzero(np.maximum(h - b, np.r_[(h - b)[1:], 0])[:-1] > 0.015):
            a, c = p[i], p[i + 1]
            u = (c - a) / max(math.dist(a, c), 1e-6)
            m = np.array([u[1], -u[0]])
            if zones()["haut"].contains(Point((a + c) / 2 + m * 0.05)):
                a, c, m, j, k = c, a, -m, i + 1, i
            else:
                j, k = i, i + 1
            P = np.array([[*a, b[j] - 0.03], [*c, b[k] - 0.03], [*c, h[k]], [*a, h[j]]])
            L = math.dist(a, c) / 4
            M("bordure_granit|bordure_granit").ajoute(P, np.tile([*m, 0.0], (4, 1)), np.array([[0, 0.1], [L, 0.1], [L, 0.07], [0, 0.07]]), np.array([[0, 1, 2], [0, 2, 3]]), np.full((4, 3), 0.7))


def bordures(M):
    """Longues pierres de granit : arête arrondie, joints dessinés par la texture."""
    Z = zones()
    prof = [(0.0, None, 0.19), (0.0, -0.030, 0.045), (0.006, -0.012, 0.028), (0.020, -0.003, 0.012), (0.040, 0.0, 0.0), (LB, 0.002, -0.24), (LB + 0.004, -0.05, -0.26)]
    ang = np.radians([90, 80, 50, 22, 4, 0, 0])
    r = np.random.default_rng(9)
    tot = 0
    for l in Z["lignes"]:
        c = np.asarray(l.coords)[:, :2]
        sens = cote_haut(l)
        s = [0.0]
        for a, b in zip(c[:-1], c[1:]):
            d = math.dist(a, b)
            k = max(1, math.ceil(d / (0.5 if LineString([a, b]).intersects(PROCHE) else 3.0)))
            s += list(s[-1] + np.arange(1, k + 1) * d / k)
        s = np.array(s)
        p = np.array([l.interpolate(v).coords[0][:2] for v in s])
        d = np.diff(p, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        ferme = math.dist(p[0], p[-1]) < 1e-6
        A, B = np.vstack([d[-1:] if ferme else d[:1], d]), np.vstack([d, d[:1] if ferme else d[-1:]])
        na, nb = (np.c_[-v[:, 1], v[:, 0]] * sens for v in (A, B))
        nm = na + nb
        nm = nm / np.maximum((nm * na).sum(1), 0.6)[:, None]
        nu = nm / np.linalg.norm(nm, axis=1)[:, None]
        zr, hb = z_bas(*(p - nu * 0.03).T), h_bordure(*p.T)
        zt = sol.z_route(*p.T) + hb
        if len(p) > 8 and s[-1] > 4:  # pierres posées au cordeau : pas d'ondulation courte
            x = np.arange(0, s[-1] + 0.25, 0.25)
            y = np.pad(np.interp(x, s, zt), 12, mode="wrap" if ferme else "edge")
            g = np.exp(-(np.arange(-12, 13) * 0.25 / 1.1) ** 2)
            zt = np.interp(s, x, np.convolve(y, g / g.sum(), "valid"))
        zt = np.maximum(zt, zr + 0.015)
        zi = z_haut(*(p + nu * LB).T)
        V, N, T = [], [], []
        o = r.random()
        for (dd, dz, v), a in zip(prof, ang):
            e = p + nm * dd
            zz = zr - 0.04 if dz is None else (zt + (zi - zt) * min(dd / LB, 1) + dz)
            V.append(np.c_[e, zz])
            N.append(np.c_[-nu * math.sin(a), np.full(len(p), math.cos(a))])
            T.append(np.c_[s / 4.0 + o, np.full(len(p), 0.40 + v / 4.0)])
        V, N, T = map(np.vstack, (V, N, T))
        k = len(p)
        i = (np.arange(len(prof) - 1)[:, None] * k + np.arange(k - 1)[None]).ravel()
        f = np.r_[np.c_[i, i + 1, i + k], np.c_[i + 1, i + k + 1, i + k]]
        if sens < 0:
            f = f[:, ::-1]
        ton = lin("#aaa196") / LIN * salete(*V[:, :2].T, False)
        pied = np.repeat([0.52, 0.72, 0.92, 1.0, 1.0, 0.96, 0.5], k)[:, None]
        M("bordure|bordure_granit").ajoute(V, N, T, f, np.clip(ton * pied, 0, 1))
        tot += l.length
    print("bordures :", len(Z["lignes"]), "lignes,", round(tot), "m", flush=True)


FP = np.array([[4, 5, 6], [4, 6, 7]] + [t for i in range(4) for t in ((i, (i + 1) % 4, 4 + (i + 1) % 4), (i, 4 + (i + 1) % 4, 4 + i))])


def _paves(M, nom, C, U, haut, ton, bas_=0.004):
    """Volumes de 10 triangles : C (n, 4, 2) coins au sol, U (n, 4, 2) mêmes coins dans la texture, haut (n)."""
    n = len(C)
    if not n:
        return
    r = np.random.default_rng(17)
    m, mu = C.mean(1, keepdims=True), U.mean(1, keepdims=True)
    e, t = 0.93, 0.70
    b, h = m + (C - m) * e, m + (C - m) * t
    zb = z_bas(*b.reshape(-1, 2).T).reshape(n, 4) - bas_
    zh = z_bas(*h.reshape(-1, 2).T).reshape(n, 4) + haut[:, None] + (r.normal(0, 0.0016, (n, 4)) + r.normal(0, 0.0016, (n, 1))) * np.clip(haut / 0.008, 0, 1)[:, None]
    V = np.concatenate([np.dstack([b, zb]), np.dstack([h, zh])], 1).reshape(-1, 3)
    d = (C - m) / np.maximum(np.linalg.norm(C - m, axis=2, keepdims=True), 1e-9)
    N = np.concatenate([np.dstack([d * 0.60, np.full((n, 4), 0.8)]), np.dstack([d * 0.12, np.full((n, 4), 0.99)])], 1).reshape(-1, 3)
    T = np.concatenate([mu + (U - mu) * e, mu + (U - mu) * t], 1).reshape(-1, 2)
    c = np.clip(ton * salete(*m[:, 0].T), 0, 1)
    c = np.concatenate([np.repeat(c[:, None] * 0.62, 4, 1), np.repeat(c[:, None], 4, 1)], 1).reshape(-1, 3)
    # Trois maillages du sud au nord : index courts, et seul le morceau en vue est dessiné.
    part = np.digitize(m[:, 0, 1], (107, 126))
    for k in range(3):
        q = part == k
        v = np.repeat(q, 8)
        if q.any():
            M(nom.replace("|", f"_{k + 1}|")).ajoute(V[v], N[v], T[v], (np.arange(q.sum())[:, None, None] * 8 + FP).reshape(-1, 3), c[v])


def paves(M):
    """Pavés en volume près des bordures, des rigoles et du milieu de la rue : ceux de la dalle, à la même place."""
    L, canal = morceaux()
    Z = zones()
    R = np.array(rangs())
    pres = box(38.5, 88, 82, 152)
    coeur = unary_union([Z["bordure"].buffer(0.60), Z["rigole"].buffer(0.65), LineString([(45.5, 118), (47, 130), (47.5, 140)]).buffer(1.3), LineString([(56.5, 121), (54.5, 129)]).buffer(1.3)]).intersection(pres)
    nb = 0
    for q, niv, mat, ton, axe, dec in L:
        if mat != "sol_pave_rangs" or niv is not z_bas:
            continue
        g = q.intersection(coeur)
        if g.area < 0.1:
            continue
        a = math.radians(axe)
        c = np.asarray(g.envelope.buffer(0.3).exterior.coords)
        u, v = -c[:, 0] * math.sin(a) + c[:, 1] * math.cos(a) + dec[0] * DALLE, c[:, 0] * math.cos(a) + c[:, 1] * math.sin(a) + dec[1] * DALLE
        shapely.prepare(g)
        for i in range(math.floor(u.min() / DALLE) - 1, math.ceil(u.max() / DALLE) + 1):
            for j in range(math.floor(v.min() / DALLE) - 1, math.ceil(v.max() / DALLE) + 1):
                P = R + np.array([i, j]) * DALLE
                U = np.dstack([P[..., 0] / DALLE, 1 - P[..., 1] / DALLE])
                s, t = P[..., 0] - dec[0] * DALLE, P[..., 1] - dec[1] * DALLE
                C = np.dstack([-s * math.sin(a) + t * math.cos(a), s * math.cos(a) + t * math.sin(a)])
                # Le repère (u, v) est direct ou non : l'ordre des coins est refait plus bas.
                ok = shapely.contains_xy(g, *C.mean(1).T)
                if not ok.any():
                    continue
                C, U = C[ok], U[ok]
                w = np.cross(np.c_[C[:, 1] - C[:, 0], np.zeros(len(C))], np.c_[C[:, 2] - C[:, 0], np.zeros(len(C))])[:, 2]
                if w[0] < 0:
                    C, U = C[:, ::-1], U[:, ::-1]
                bord = shapely.distance(shapely.points(C.mean(1)), g.boundary)
                autre = shapely.distance(shapely.points(C.mean(1)), coeur.boundary)
                h = 0.0015 + 0.0075 * rampe(autre / 0.35)
                ok = (bord > 0.035) & (np.hypot(*(C.mean(1) - GRILLE).T) > 0.43)  # rien ne dépasse sur les caniveaux
                _paves(M, "paves|sol_pave_rangs", C[ok], U[ok], h[ok], ton)
                nb += int(ok.sum())
    # Files de pavés au pied des bordures et dans les rigoles : longs côtés dans le fil de l'eau.
    r = np.random.default_rng(21)
    lignes = [(l, [0.065, 0.178], True) for l in Z["lignes"]] + [(l, [-0.152, -0.05, 0.05, 0.152], False) for l in Z["rigoles"]]
    Cs, Us = [], []
    for l, D, cote in lignes:
        if not l.intersects(pres.buffer(4)):
            continue
        sens = -cote_haut(l) if cote else 1
        for d in D:
            s = r.uniform(0, 0.1)
            while s < l.length - 0.1:
                n = r.uniform(0.12, 0.19)
                a, b = (np.array(l.interpolate(min(x, l.length)).coords[0][:2]) for x in (s, s + n))
                s += n
                if not pres.contains(Point(a)) or math.dist(a, b) < 0.05 or math.dist(a, GRILLE) < 0.42:
                    continue
                w = (b - a) / math.dist(a, b)
                m = np.array([-w[1], w[0]]) * sens
                e = 0.052
                q = np.array([a + m * (d - e), b + m * (d - e), b + m * (d + e), a + m * (d + e)]) + r.normal(0, 0.002, (4, 2))
                k = R[r.integers(0, len(R))]
                u = np.c_[k[:, 0] / DALLE, 1 - k[:, 1] / DALLE]
                if np.cross(np.r_[q[1] - q[0], 0], np.r_[q[2] - q[0], 0])[2] < 0:
                    q, u = q[::-1], u[::-1]
                if canal.buffer(0.01).contains(Point(q.mean(0))):
                    Cs.append(q), Us.append(u)
    ton = lin("#8b8278") / LIN
    _paves(M, "paves|sol_pave_rangs", np.array(Cs), np.array(Us), np.full(len(Cs), 0.007), ton, 0.008)
    print("pavés en volume :", nb, "en rangs,", len(Cs), "en files", flush=True)


# ---------- Herbe, feuilles, crottin

def _carte(G, o, u, w, c, n=(0, 0, 1.0)):
    a, b, c, d = c
    G.ajoute([o - u, o + u, o + u + w, o - u + w], [n] * 4, [(a, d), (c, d), (c, b), (a, b)], [[0, 1, 2], [0, 2, 3]])


def herbes(M):
    """Herbe rare : derrière les bordures, au pied des murs, et plus haute sur le terrain vague."""
    r = np.random.default_rng(31)
    G = M("herbes|feuilles_mortes")
    Z = zones()
    case = lambda k: (k * 0.25 + 0.003, 0.753, k * 0.25 + 0.247, 0.997)
    P = []
    pres = box(37, 87, 84, 157)
    murs = unary_union([q for q, _ in fiches()[1]])
    v = bruit(1, 6000, 25, 41)[0]
    lignes = [(l, -LB, 0.02, 0.07, 0.72) for l in Z["lignes"]] + [(q.exterior, 0, 0.03, 0.12, 0.60) for q in faces_plates(murs)]
    for l, ecart, a, b, seuil in lignes:
        for s in np.cumsum(r.gamma(1.1, 0.24, int(l.length / 0.2))):
            if s > l.length:
                break
            p, q = (np.array(l.interpolate(min(s + d, l.length)).coords[0][:2]) for d in (0, 0.05))
            if not pres.contains(Point(p)) or v[int(s * 8 + 37 * a * 1000) % 6000] + r.normal(0, 0.1) < seuil:
                continue
            t = (q - p) / max(np.linalg.norm(q - p), 1e-6)
            m = np.array([-t[1], t[0]])
            c = p + m * 0.05
            if ecart:
                m = m if Z["haut"].contains(Point(c)) else -m
                p = p + m * (LB + 0.01)
            else:
                p = p + (m if not murs.contains(Point(c)) else -m) * 0.03
                if murs.contains(Point(p)):
                    continue
            P.append((*p, a + (b - a) * r.random() ** 2))
    L, _ = morceaux()
    vague = unary_union([q for q, niv, m, *_ in L if m in ("sol_terre_herbe", "sol_terre") and niv is z_cour]).intersection(box(28, 84, 84, 160)).difference(murs.buffer(0.1))
    if vague.area > 1:
        x0, y0, x1, y1 = vague.bounds
        c = r.uniform((x0, y0), (x1, y1), (9000, 2))
        c = c[shapely.contains_xy(vague, *c.T)]
        b = bruit(256, 256, 8, 13)
        c = c[b[(c[:, 1] * 3 % 256).astype(int), (c[:, 0] * 3 % 256).astype(int)] > 0.52][:900]
        P += [(*q, r.uniform(0.08, 0.30)) for q in c]
    # Bord de l'esplanade : le long de la bordure et surtout au pied des murs (place supposée).
    l = sable().boundary
    for s in np.cumsum(r.gamma(0.9, 0.055, 2600)):
        if s > l.length:
            break
        p = np.array(l.interpolate(s).coords[0][:2])
        mur = murs.distance(Point(p))
        if v[int(s * 9) % 6000] + r.normal(0, 0.10) + (0.22 if mur < 0.4 else 0) > 0.60:
            q = p + r.normal(0, 0.07, 2)
            if sable().contains(Point(q)):
                P.append((*q, (0.05 + 0.16 * r.random() ** 2) if mur < 0.4 else (0.03 + 0.07 * r.random() ** 2)))
    P = np.array(P)
    for (x, y, h), z_ in zip(P, z(*P[:, :2].T)):
        t = r.uniform(0, math.pi)
        for a in (t, t + math.pi / 2):
            u = np.array([math.cos(a), math.sin(a), 0]) * h * r.uniform(0.5, 0.8)
            _carte(G, np.array([x, y, z_ - 0.004]), u, np.array([*r.normal(0, 0.15, 2) * h, h]), case(int(r.integers(0, 2))))
    print("touffes :", len(P))


def gravillons(M):
    """Petites pierres posées sur le sable, serrées dans les creux et contre la bordure (supposées)."""
    r = np.random.default_rng(64)
    x0, y0, x1, y1 = sable().bounds
    c = r.uniform((x0, y0), (x1, y1), (60000, 2))
    c = c[shapely.contains_xy(sable().buffer(-0.03), *c.T)]
    g = _sable(*c.T)
    d = np.hypot(*(c - (64.5, 104.5)).T)
    c = c[r.random(len(c)) < (0.03 + 0.9 * g[3] ** 2) * np.exp(-(d / 6.5) ** 2) * (1 - g[1])][:1700]
    G = M("semis|sol_caillou")
    Z_ = z_sable(*c.T)
    for (x, y), h in zip(c, Z_):
        e = float(np.clip(r.lognormal(math.log(0.0095), 0.42), 0.005, 0.026))
        k = 5
        a = r.uniform(0, 6.28) + np.arange(k) * 2 * math.pi / k + r.normal(0, 0.16, k)
        b = e * r.uniform(0.75, 1.2, k)
        P = np.r_[np.c_[x + np.cos(a) * b, y + np.sin(a) * b * 0.8, np.full(k, h - 0.002)], [[x + r.normal(0, e * 0.2), y + r.normal(0, e * 0.2), h + e * r.uniform(0.5, 0.9)]]]
        N = np.r_[np.c_[np.cos(a), np.sin(a), np.full(k, 0.5)] / math.sqrt(1.25), [[0, 0, 1.0]]]
        G.ajoute(P, N, np.zeros((k + 1, 2)), np.array([[i, (i + 1) % k, k] for i in range(k)]), np.tile(SABLE * r.choice([0.65, 0.95, 1.25, 1.6], p=[0.3, 0.35, 0.25, 0.1]) * [0.95, 1.0, 1.12], (k + 1, 1)))
    print("gravillons :", len(c))


def feuilles(M):
    """Quelques feuilles mortes d'octobre, amenées par le vent dans les caniveaux."""
    r = np.random.default_rng(12)
    Z = zones()
    libre = unary_union([Z["bas"], Z["haut"]]).difference(unary_union([q for q, _ in fiches()[1]]).buffer(0.1))
    c = r.uniform((38, 87), (84, 157), (6000, 2))
    d = shapely.distance(shapely.points(c), unary_union([Z["bordure"], Z["rigole"]]))
    c = c[shapely.contains_xy(libre, *c.T) & (r.random(len(c)) < 0.05 + 0.6 * np.exp(-(d / 0.35) ** 2))][:650]
    G = M("feuilles|feuilles_mortes")
    for (x, y), h in zip(c, z(*c.T)):
        k = int(r.choice(12, p=np.r_[np.full(8, 0.105), np.full(4, 0.04)]))
        t = r.uniform(0.045, 0.085) / 2
        a, e = r.uniform(0, 6.28), r.normal(0, 0.12, 2)
        u, w = np.array([math.cos(a), math.sin(a), e[0]]) * t, np.array([-math.sin(a), math.cos(a), e[1]]) * t
        n = np.cross(u, w)
        o = np.array([x, y, h + 0.010 + t * abs(e).sum() * 0.8])
        i, j = k % 8, k // 8
        _carte(G, o - w, u, 2 * w, ((i + 0.01) / 8, (j + 0.01) / 8, (i + 0.99) / 8, (j + 0.99) / 8), n / np.linalg.norm(n))
    print("feuilles :", len(c))


def fissures(M):
    """Trottoir coulé du no 4 : reprises de coulée en travers et fines fentes (supposées)."""
    r = np.random.default_rng(8)
    L, _ = morceaux()
    g = unary_union([q for q, _, m, *_ in L if m == "sol_asphalte"]).intersection(box(42, 90, 70, 115)).buffer(-0.03)
    G = M("semis|sol_fente")

    def trait(p, l):
        p = np.asarray(p)
        q = shapely.contains_xy(g, *p.T)
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        n = np.c_[-t[:, 1], t[:, 0]] * (l * r.uniform(0.5, 1.2, len(p)) / 2)[:, None]
        a, b = p + n, p - n
        V = np.r_[np.c_[a, z_haut(*a.T) + 0.003], np.c_[b, z_haut(*b.T) + 0.003]]
        k = np.array([i for i in range(len(p) - 1) if q[i] and q[i + 1]], "i8")
        if len(k):
            m = len(p)
            G.ajoute(V, np.tile([0, 0, 1.0], (2 * m, 1)), np.zeros((2 * m, 2)), np.r_[np.c_[k, k + m, k + m + 1], np.c_[k, k + m + 1, k + 1]])

    bord = [l for l in zones()["lignes"] if l.distance(Point(50, 113.6)) < 1][0]
    c = Point(56, 104)
    for s in np.arange(1.2, bord.length, 2.6):
        a = np.array(bord.interpolate(s + r.normal(0, 0.15)).coords[0][:2])
        if box(42, 90, 70, 115).contains(Point(a)):
            d = np.array([c.x, c.y]) - a
            u = np.linspace(0.02, 1, 40)[:, None]
            trait(a + d * u * min(1, 5.5 / np.linalg.norm(d)) + r.normal(0, 0.004, (40, 2)), 0.007)
    for _ in range(12):
        x0, y0, x1, y1 = g.bounds
        a, t = r.uniform((x0, y0), (x1, y1)), r.uniform(0, 6.28)
        w = t + np.cumsum(r.normal(0, 0.35, 34))
        trait(a + np.cumsum(np.c_[np.cos(w), np.sin(w)] * 0.06, 0), 0.005)


def crottin(M):
    """Deux petits tas de crottin et leurs miettes (supposés : charrettes au relevé de décor)."""
    r = np.random.default_rng(5)
    G = M("semis|sol_crottin")
    for x, y, n in ((62.4, 109.8, 4), (47.6, 137.9, 4)):
        q = np.vstack([r.normal(0, 0.065, (n, 2)), r.normal(0, 0.24, (n * 2, 2))]) + (x, y)
        t = np.r_[r.uniform(0.024, 0.036, n), r.uniform(0.004, 0.011, n * 2)]
        for (a, b), e, h in zip(q, t, z(*q.T)):
            P, N, T, F = tour([(0.001, -0.5), (0.8, -0.35), (1, 0.05), (0.75, 0.5), (0.001, 0.72)], 7 if e > 0.02 else 5)
            g = r.uniform(0, 6.28)
            R = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
            k = np.array([1.25, 0.9, 0.85]) * e
            N = N / k
            N /= np.linalg.norm(N, axis=1)[:, None]
            G.ajoute((P * k * (1 + r.normal(0, 0.02, (len(P), 1)))) @ R.T + (a, b, h + 0.006 + e * 0.3), N @ R.T, T, F)


# ---------- Mobilier

def boite(G, o, ax, ay, az):
    """Boîte de coin o et d'arêtes ax, ay, az (repère direct)."""
    o, ax, ay, az = (np.asarray(v, "f8") for v in (o, ax, ay, az))
    for a, b, c in ((ax, ay, az), (ay, az, ax), (az, ax, ay)):
        n = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        G.ajoute([o + c, o + c + a, o + c + a + b, o + c + b], [n] * 4, [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)], [[0, 1, 2], [0, 2, 3]])
        G.ajoute([o, o + b, o + a + b, o + a], [-n] * 4, [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)], [[0, 1, 2], [0, 2, 3]])


def lanterne(M):
    """Lanterne à gaz sur console, angle nord-est du no 4 : photo de 1930. Cotes estimées sur la photo."""
    a, b = np.array([67.864, 92.734]), np.array([64.238, 102.886])  # façade est de H0050
    t = (b - a) / math.dist(a, b)
    e = np.array([-t[1], t[0]])
    e = e if e[0] > 0 else -e  # vers la rue
    o = np.r_[b - t * 0.35, 6.60]  # photos de 1930 et 1941 : 0,55 m plus haut que la première pose
    e, t, h = np.r_[e, 0], np.r_[t, 0], np.array([0, 0, 1.0])
    p = lambda x, v, l=0.0: o + e * x + h * v + t * l
    F, L = M("mobilier_lanterne|mobilier_fer"), 1.15
    boite(F, p(-0.02, -0.62, 0.025), e * 0.035, -t * 0.05, h * 0.78)  # patte contre le mur
    boite(F, p(0, -0.012, 0.012), e * (L + 0.03), -t * 0.024, h * 0.024)
    s = np.linspace(0, 1, 15)
    F.ajoute(*tube([p(0.015 + (L - 0.12) * u, -0.56 * (1 - u) ** 1.7 - 0.02) for u in s], 0.010, 6))
    # Volutes de plus en plus petites sous la barre.
    for x, r in ((0.17, 0.125), (0.42, 0.090), (0.63, 0.062), (0.80, 0.042)):
        for sens in (1, -1):
            w = np.linspace(0, 1, 26)
            g = 2.6 * math.pi * w
            q = r * (1 - 0.78 * w)
            c = p(x, -0.018 - r)
            F.ajoute(*tube([c + e * (sens * k * math.sin(v)) * 0.8 + h * k * math.cos(v) + t * 0.012 * sens for k, v in zip(q, g)], 0.0065, 5))
    F.ajoute(*tube([p(L + 0.10 * math.sin(v), 0.02 - 0.09 * (1 - math.cos(v)) * 0.6 - 0.02) for v in np.linspace(0, 4.2, 14)], 0.008, 5))
    F.ajoute(*tube([p(L, 0.0), p(L, 0.08), p(L, 0.17)], 0.016, 8))
    # Cage : quatre pans évasés, toit, cheminée.
    z0, z1, r0, r1 = 0.17, 0.56, 0.095, 0.175
    k4 = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    bas_, haut_ = ([p(L + i * r, v, j * r) for i, j in k4] for r, v in ((r0, z0), (r1, z1)))
    V = M("mobilier_lanterne|mobilier_verre")
    for i in range(4):
        j = (i + 1) % 4
        F.ajoute(*tube([bas_[i], (bas_[i] + haut_[i]) / 2, haut_[i]], 0.008, 5))
        for q in (bas_, haut_):
            F.ajoute(*tube([q[i], (q[i] + q[j]) / 2, q[j]], 0.009, 5))
        n = np.cross(bas_[j] - bas_[i], haut_[i] - bas_[i])
        n /= np.linalg.norm(n)
        c = p(L, 0.36)
        n = n if n @ (bas_[i] - c) > 0 else -n
        q = np.array([bas_[i], bas_[j], haut_[j], haut_[i]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        f = f if np.cross(q[1] - q[0], q[2] - q[0]) @ n > 0 else f[:, ::-1]
        V.ajoute(q, [n] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)], f)
    boite(F, p(L - r0, z0 - 0.012, r0), e * 2 * r0, -t * 2 * r0, h * 0.014)
    R = np.stack([e, -t, h], 1)
    def tourne(G, prof, n, dec=0.0):
        P, N, T, f = tour(prof, n)
        c, s_ = math.cos(dec), math.sin(dec)
        A = R @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        g = np.linalg.det(A) > 0
        G.ajoute(P @ A.T + p(L, 0), N @ A.T, T, f if g else f[:, ::-1])
    q2 = math.sqrt(2)
    tourne(F, [(0.02, z1), (r1 * q2 + 0.03, z1), (r1 * q2 + 0.03, z1 + 0.012), (0.12, z1 + 0.13), (0.075, z1 + 0.16)], 4, math.pi / 4)
    tourne(F, [(0.07, z1 + 0.13), (0.07, z1 + 0.20), (0.095, z1 + 0.205), (0.05, z1 + 0.25), (0.014, z1 + 0.265), (0.022, z1 + 0.29), (0.001, z1 + 0.33)], 12)
    tourne(F, [(0.012, z0), (0.012, z0 + 0.13), (0.03, z0 + 0.14), (0.03, z0 + 0.155), (0.001, z0 + 0.16)], 8)
    tourne(M("mobilier_lanterne|mobilier_manchon"), [(0.026, z0 + 0.155), (0.032, z0 + 0.19), (0.028, z0 + 0.235), (0.001, z0 + 0.26)], 10)


def mobilier(M):
    lanterne(M)
    # Bouche d'égout au point bas : cadre et barreaux de fonte sur un puits noir.
    G, B = M("mobilier_grille|mobilier_fonte"), M("mobilier_grille|mobilier_noir")
    x, y = GRILLE
    a = math.radians(18)
    e, t, h = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]), np.array([0, 0, 1.0])
    c = 0.27
    zs = float(z_bas([x], [y])[0]) + 0.010
    o = np.array([x, y, zs])
    B.ajoute([o - e * c - t * c - h * 0.008, o + e * c - t * c - h * 0.008, o + e * c + t * c - h * 0.008, o - e * c + t * c - h * 0.008], [h] * 4, [(0, 0)] * 4, [[0, 1, 2], [0, 2, 3]])
    for s in (-1, 1):
        boite(G, o - e * c + t * (s * c - 0.025) - h * 0.05, e * 2 * c, t * 0.05, h * 0.05)
        boite(G, o + e * (s * c - 0.025) - t * (c - 0.025) - h * 0.05, e * 0.05, t * (2 * c - 0.05), h * 0.05)
    for k in np.linspace(-0.205, 0.205, 7):
        boite(G, o + e * (k - 0.0125) - t * (c - 0.025) - h * 0.03, e * 0.025, t * (2 * c - 0.05), h * 0.028)
    # Poubelles rondes du relevé de décor.
    D = json.loads((ROOT / "data" / "decor" / f"{AN}.json").read_text())["objets"]
    n = 0
    for d in D:
        if "poubelle" not in d["type"]:
            continue
        for x, y, *_ in d["pts"]:
            if not MOYEN.contains(Point(x, y)):
                continue
            P, N, T, F = tour([(0.17, 0.0), (0.19, 0.02), (0.205, 0.46), (0.215, 0.47), (0.215, 0.50), (0.12, 0.545), (0.02, 0.555), (0.02, 0.585), (0.001, 0.59)], 18)
            M("mobilier_poubelle|mobilier_tole").ajoute(P + (x, y, float(z([x], [y])[0])), N, T, F)
            n += 1
    print("poubelles :", n)


def images():
    I = {}
    I.update(zip(("c_rangs", "n_rangs", "o_rangs"), map(jpeg, dalle_rangs())))

    def pris(nom, src, t, tn):
        for k, c, e in (("c", "albedo", t), ("n", "normal", tn), ("o", "orm", tn // 2)):
            a = cv2.imread(str(TEX / f"{src}_{c}.jpg"))
            if (nom, k) == ("asphalte", "c"):
                a = grain_coule(cv2.resize(a, (e, e), interpolation=cv2.INTER_AREA))
            I[f"{k}_{nom}"] = jpeg(cv2.resize(a, (e, e), interpolation=cv2.INTER_AREA))
    I.update(zip(("c_sable", "n_sable", "o_sable"), map(jpeg, cailloux())))
    pris("dalle", "dalle_usee", 1448, 1024)
    pris("asphalte", "asphalte", 1024, 1024)
    pris("terre", "terre", 768, 512)
    pris("terre_herbe", "terre_herbe", 768, 512)
    pris("gravier", "gravier", 512, 512)
    # Bordure : joints en travers de la pierre, donc image couchée.
    pris("bordure", "bordure_granit", 1024, 1024)
    a = sol.planche_nature()
    I["c_feuilles"] = bytes(cv2.imencode(".png", np.dstack([srgb(a[..., :3]) & 0xF8, (a[..., 3] * 255).astype("u1")]), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
    return I


def materiaux():
    D = {f"sol_{n}": dict(c=f"c_{i}", n=f"n_{i}", o=f"o_{i}", force=f) for n, i, f in (("pave_rangs", "rangs", 1.0), ("dalle", "dalle", 1.0), ("asphalte", "asphalte", 0.8), ("terre", "terre", 1.0), ("terre_herbe", "terre_herbe", 1.0), ("gravier", "gravier", 1.0))}
    D["sol_sable"] = dict(c="c_sable", n="n_sable", o="o_sable", force=1.0)
    D["sol_caillou"] = dict(couleur=(1.0, 1.0, 1.0), rug=0.95)
    D["bordure_granit"] = dict(c="c_bordure", n="n_bordure", o="o_bordure")
    D["feuilles_mortes"] = dict(c="c_feuilles", alpha="MASK", rug=0.75, double=True)
    D["sol_crottin"] = dict(couleur=(0.150, 0.108, 0.062), rug=0.95)
    D["sol_fente"] = dict(couleur=(0.075, 0.068, 0.060), rug=0.95)
    D["mobilier_fonte"] = dict(couleur=(0.050, 0.046, 0.042), rug=0.62)
    D["mobilier_fer"] = dict(couleur=(0.030, 0.034, 0.032), rug=0.55)
    D["mobilier_verre"] = dict(couleur=(0.62, 0.66, 0.62), rug=0.08, alpha="BLEND", double=True)
    D["mobilier_manchon"] = dict(couleur=(0.72, 0.70, 0.62), rug=0.8)
    D["mobilier_noir"] = dict(couleur=(0.012, 0.011, 0.010), rug=1.0)
    D["mobilier_tole"] = dict(couleur=(0.20, 0.21, 0.20), metal=0.5, rug=0.6)
    return D


def retouche(f):
    """Vitres de la lanterne : transparence, que l'écriture commune ne connaît pas."""
    b = f.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    J = json.loads(b[20:20 + n])
    J["asset"]["generator"] = "krut sol32.py"
    for m in J["materials"]:
        if m["name"] == "mobilier_verre":
            m["pbrMetallicRoughness"]["baseColorFactor"][3] = 0.22
    j = json.dumps(J, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    r = b[20 + n:]
    f.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(j) + len(r)) + struct.pack("<I4s", len(j), b"JSON") + j + r)


def main():
    cv2.setNumThreads(2)
    M_ = {}
    M = lambda n: M_.setdefault(n, sol.Maille())
    sols(M)
    comble(M)
    bordures(M)
    paves(M)
    herbes(M)
    feuilles(M)
    gravillons(M)
    crottin(M)
    fissures(M)
    mobilier(M)
    sol.materiaux = materiaux
    I = images()
    print({k: round(len(v) / 1e6, 2) for k, v in I.items()})
    sol.ecrit(M_, {}, [], I, SORTIE)
    retouche(SORTIE)


if __name__ == "__main__":
    main()
