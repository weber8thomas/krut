"""Lot DECOR : immeubles qui ferment la vue autour du tronçon témoin, lointains et sol au-delà du lot sol.

    PYTHONPATH=pipeline python pipeline/rue/decor.py [--brut]

Murs proches : relief et baies des fiches, orthophotos à 70 px/m prises à la vraie profondeur. Le reste : maquette 2022
et ses textures, faces vues de la zone de marche seulement. Sortie : build/rue/decor.glb.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import projection as P  # noqa: E402
from config import ROOT, WORK  # noqa: E402
from f3 import TEX, Bati, Plan, Sac, ecrire, grain, jpg  # noqa: E402

cv2.setNumThreads(2)
TMP = WORK / "decor"
OUT = ROOT / "build" / "rue" / "decor.glb"
PX = 70
AT = 4096


def fiche(i):
    return [s for s in json.loads((ROOT / "data" / "buildings" / f"{i}.json").read_text())["states"] if s["to"] is None][-1]


# Murs décrits par une fiche et vus de la zone de marche ; vues écartées après contrôle.
MURS = ["2B813333_02", "2B813333_03", "2B813333_04", "2B813333_05", "2B813075_04", "2B813075_05", "2B813069_05", "2B813069_00",
        "2B812808_02", "2B812808_03", "2B812808_04", "2B812800_01"]


class Mur:
    px = PX  # finesse de la texture
    """Mur d'une fiche : relief en marches (zones, bandeaux, volets ouverts), baies, plan."""

    def __init__(self, cle):
        self.charger(cle, cle[:8], next(x for x in fiche(cle[:8])["facades"] if x.get("key") == cle))

    def charger(self, cle, id_, f):
        self.cle, self.id, self.f = cle, id_, f
        q = REGLE.get(cle, {})
        self.pl = Plan(f["a"], f["b"])
        self.z0, self.z1 = f["z0"] - .25, f["z1"]
        L = self.pl.L
        R = []  # (u0, u1, z0, z1, d, absolu)
        for z in f.get("zones", []):
            u = z.get("u", 0)
            R.append((u, u + z.get("w", L), z["z"], z["z"] + z["h"], z["d"], True))
        for z in f.get("bands", []):
            R.append((0, L, z["z"], z["z"] + z["h"], max(z["d"], .03), False))
        self.baies = []
        for o in f.get("openings", []):
            a, b, c, e = o["u"] - o["w"] / 2, o["u"] + o["w"] / 2, o["z"], o["z"] + o["h"]
            dz = q.get("dz", 0)
            dz = dz.get(o["z"], 0) if isinstance(dz, dict) else dz
            a, b, c, e = max(a + q.get("du", 0), .02), min(b + q.get("du", 0), L - .02), c + dz, min(e + dz, self.z1 - .02)
            v = o.get("shutters") or {}
            if v.get("kind", "").startswith("battants"):  # persiennes ouvertes, plaquées au mur
                k = (b - a) / 2
                R += [(max(0, a - k - .05), a - .06, c, e, .05, False), (b + .06, min(L, b + k + .05), c, e, .05, False)]
            self.baies.append((a, b, c, e, o))
        self.R = [(max(0, a), min(L, b), max(self.z0, c), min(self.z1, e), d, k) for a, b, c, e, d, k in R]
        self.R = [r for r in self.R if r[1] - r[0] > .01 and r[3] - r[2] > .01]
        self.us = np.unique(np.round([0, L] + [x for r in self.R for x in r[:2]] + [x for b in self.baies for x in b[:2]], 3))
        self.zs = np.unique(np.round([self.z0, self.z1] + [x for r in self.R for x in r[2:4]] + [x for b in self.baies for x in b[2:4]], 3))
        um, zm = (self.us[1:] + self.us[:-1]) / 2, (self.zs[1:] + self.zs[:-1]) / 2
        D = np.zeros((len(zm), len(um)))
        for a, b, c, e, d, k in self.R:
            m = np.ix_((zm > c) & (zm < e), (um > a) & (um < b))
            D[m] = d if k else np.maximum(D[m], D[m] + d if d == .05 else d)
        self.mur = D.copy()
        self.trou = np.full(D.shape, -1)
        for i, (a, b, c, e, o) in enumerate(self.baies):
            m = np.ix_((zm > c) & (zm < e), (um > a) & (um < b))
            if D[m].size:
                D[m] = np.median(D[m]) - (o.get("recess") or .16)
                self.trou[m] = i
        self.D = D

    def profondeur(self, px):
        w, h = round(self.pl.L * px), round((self.z1 - self.z0) * px)
        u, z = (np.arange(w) + .5) / px, self.z1 - (np.arange(h) + .5) / px
        i, j = np.clip(np.searchsorted(self.zs, z) - 1, 0, len(self.zs) - 2), np.clip(np.searchsorted(self.us, u) - 1, 0, len(self.us) - 2)
        return self.D[np.ix_(i, j)].astype("f4")

    def ortho(self, neuf, vues=None):
        f = TMP / f"{self.cle}.npy"
        if f.exists() and not neuf:
            return np.load(f).astype("f4")
        im, doute, U = P.ortho(self.pl.a, self.pl.a + self.pl.t * self.pl.L, self.z0, self.z1, PX, 7, -self.profondeur(PX), vues, align=False)
        print(self.cle, im.shape, [i for i, *_ in U])
        np.save(f, im.astype("f2"))
        return im


def lin(c):
    """Couleur #rrggbb -> linéaire BGR."""
    return P.linear(np.array([[[int(c[k:k + 2], 16) for k in (5, 3, 1)]]], "u1"))[0, 0]


# Corrections lues sur les orthophotos : décalage des baies (du, dz) et morceau propre du mur (u0, u1, z0, z1) qui porte la couleur de la fiche.
REGLE = {
    "2B813333_02": dict(dz={7.4: .22}, net=(4.4, 5.0, 7.8, 9.4), teinte="#b08973"),
    "2B813333_03": dict(net=(.6, 3.8, 7.75, 9.1), teinte="#b08973"),
    "2B813333_04": dict(net=(6.2, 9.7, 7.75, 9.1), teinte="#b08973"),
    "2B813333_05": dict(net=(3.45, 4.0, 7.9, 9.0), teinte="#b08973"),
    "2B813075_04": dict(du=-.09, dz=.1, net=(7.0, 7.9, 5.4, 6.3), teinte="#c9bfb2"),
    "2B813075_05": dict(du=.02, dz=.1, net=(1.0, 4.5, 5.0, 6.0), teinte="#bfab98"),
    "2B813069_05": dict(net=(1.6, 2.2, 5.7, 6.1), teinte="#dedcd6"),
    "2B813069_00": dict(net=(.25, .9, 7.1, 8.4), teinte="#dedcd6"),
    "2B812808_02": dict(net=(3.9, 5.4, 8.1, 9.5), teinte="#cdc1ab"),
    "2B812808_03": dict(net=(.1, .55, 5.0, 6.1), teinte="#bbae96"),
    "2B812808_04": dict(du=-.2, net=(4.1, 5.4, 8.1, 9.5), teinte="#cdc1ab"),
    "2B812800_01": dict(net=(6.0, 17.0, 16.05, 16.5), teinte="#d3c7b9"),
}


class Toile:
    """Atlas : rangées par hauteur décroissante, pastilles unies à la demande."""

    def __init__(self, n=AT):
        self.n, self.im = n, np.full((n, n, 3), .3, "f4")
        self.L, self.r = {}, []

    def ranger(self, pieces):
        R, bas = [], 0  # places libres : [x, y, largeur, hauteur]
        for nom, im in sorted(pieces.items(), key=lambda q: -q[1].shape[0]):
            a, b = im.shape[:2]
            r = min((r for r in R if r[3] >= a and r[2] >= b), key=lambda r: r[3], default=None)
            if r is None:
                assert bas + a <= self.n, f"atlas plein : {nom}"
                r = [0, bas, self.n, a]
                bas += a + 4
            else:
                R.remove(r)
            x, y, w, h = r
            R += [[x + b + 4, y, w - b - 4, h], [x, y + a + 4, b, h - a - 4]]
            self.im[y:y + a, x:x + b] = im
            self.L[nom] = (x, y, b, a)

    def uv(self, nom, px=PX):
        """(u, z depuis le haut) en mètres -> UV, serrées dans la pièce."""
        x, y, w, h = self.L[nom]
        return lambda u, v: ((x + min(max(u * px, 1.5), w - 1.5)) / self.n, (y + min(max(v * px, 1.5), h - 1.5)) / self.n)


def bloc(im, z1, src, dst):
    """Recopie un morceau de mur (u0, u1, z0, z1) à partir de (u, z0) avec fondu de 12 cm."""
    a, b, c, e = [round(q * PX) for q in (src[0], src[1], z1 - src[3], z1 - src[2])]
    a, c = max(a, 0), max(c, 0)
    S = im[c:e, a:b].copy()
    x, y = round(dst[0] * PX), round((z1 - dst[1]) * PX) - S.shape[0]
    y0, x0 = max(0, -y), max(0, -x)
    S = S[y0:, x0:]
    y, x = y + y0, x + x0
    S = S[:max(0, im.shape[0] - y), :max(0, im.shape[1] - x)]
    if not S.size:
        return
    m = np.zeros(S.shape[:2], "f4")
    k = 4
    m[k:-k, k:-k] = 1
    m = cv2.GaussianBlur(m, (0, 0), 2.5)[..., None]
    D = im[y:y + S.shape[0], x:x + S.shape[1]]
    D[:] = D * (1 - m) + S * m


def aplat(im, z1, r, coul, src=None, bruit=.5):
    """Rectangle repeint : couleur unie, grain pris dans un morceau propre du même mur."""
    a, b, c, e = [round(q * PX) for q in (max(r[0], 0), r[1], z1 - r[3], z1 - r[2])]
    c = max(c, 0)
    D = im[c:e, a:b]
    g = 1.0
    if src:
        q = [round(v * PX) for v in (src[0], src[1], z1 - src[3], z1 - src[2])]
        g = 1 + (grain(im[q[2]:q[3], q[0]:q[1]].copy(), *D.shape[:2], 12, 40).mean(-1, keepdims=True) - 1) * bruit
    D[:] = coul * g


def lisser(im, garde=.15):
    """Les vues s'éclaircissent vers le ciel : tendance verticale du mur ramenée à celle du bas des étages."""
    t = np.percentile(im, 72, axis=1).astype("f4")
    n = round(1.6 * PX)
    t = np.stack([np.convolve(np.pad(t[:, c], n, "edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid") for c in range(3)], -1)
    ref = np.median(t[round(len(t) * .55):round(len(t) * .75)], 0)
    return im * ((ref / t) ** (1 - garde))[:, None].astype("f4")


def feuilles(im):
    """Feuillage resté sur un mur de brique et de béton : remplacé par la moyenne du mur autour, avec son grain."""
    B_, G_, R_ = np.moveaxis(im, -1, 0)
    v = ((G_ > .93 * R_) & (B_ < .85 * G_)) | ((B_ < .5 * G_) & (R_ < 1.5 * G_))
    v = cv2.dilate(cv2.morphologyEx(v.astype("u1"), cv2.MORPH_OPEN, np.ones((2, 2), "u1")), np.ones((7, 7), "u1")).astype("f4")
    n = 1 - v
    f, g = cv2.GaussianBlur(im * n[..., None], (0, 0), sigmaX=22, sigmaY=5), cv2.GaussianBlur(n, (0, 0), sigmaX=22, sigmaY=5)[..., None]
    k = cv2.GaussianBlur(v, (0, 0), 1.5)[..., None]
    t = f / np.maximum(g, .02) * np.random.default_rng(2).normal(1, .06, im.shape[:2]).astype("f4")[..., None]
    im[:] = im * (1 - k) + np.where(g > .03, t, np.median(im.reshape(-1, 3), 0)) * k


def salir(im, z1, et, cle):
    """Salissures propres à chaque étage : ton des panneaux, coulures sous les bandeaux, nuages."""
    r = np.random.default_rng(sum(map(ord, cle)) + 7)
    h, w = im.shape[:2]
    n = sum(cv2.resize(r.normal(0, a, (max(2, round(h / PX / k)), max(2, round(w / PX / k)))).astype("f4"), (w, h), interpolation=cv2.INTER_CUBIC) for k, a in ((2.4, .035), (.7, .03), (.2, .02)))
    G = 1 + n
    z = z1 - (np.arange(h) + .5) / PX
    for e in [*et, 24.2]:  # coulures : traînées sous le bandeau de chaque étage
        t = np.clip((e - .1 - z) / r.uniform(.7, 1.6), 0, None)
        v = np.where((t > 0) & (t < 1), (1 - t) ** 1.5, 0)[:, None]
        c = cv2.GaussianBlur(np.clip(r.normal(-.1, 1, (1, w)), 0, 3).astype("f4"), (0, 0), 4) + .5 * cv2.GaussianBlur(np.clip(r.normal(-.8, 1, (1, w)), 0, 3).astype("f4"), (0, 0), 1.5)
        G = G * (1 - .42 * v * np.clip(c, 0, 1))
        G = G * np.where((z > e) & (z < e + 2.9), r.uniform(.94, 1.05), 1)[:, None]
    im *= np.clip(G, .55, 1.2).astype("f4")[..., None]


# Volets roulants de 2B813333 lus sur les photos de 2024 et 2025 (part ouverte, de gauche à droite, du 1er au 6e étage).
STORES = {"2B813333_03": [(1, 1, .02), (1, 1, 1), (1, .8, 1), (.75, .6, .9), (.9, .5, .5), (.65, .6, .02)],
          "2B813333_04": [(.02, .15, 1, 1), (1, 1, 1, 1), (1, .3, .25, 1), (.8, 1, 1, 1), (.5, .4, .25, .5), (.6, 1, .85, 1)]}


def stores(m):
    if m.cle in STORES:
        et = sorted({round(b[2], 2) for b in m.baies if 7 < b[2] < 24 and b[4]["t"] != "brique"})
        for z, L in zip(et, STORES[m.cle]):
            for b, v in zip(sorted((b for b in m.baies if round(b[2], 2) == z and b[4]["t"] != "brique"), key=lambda b: b[0]), L):
                b[4]["shutters"]["open"] = v
    if m.id == "2B813333":
        for b in m.baies:
            if b[2] > 25:
                b[4]["sash"] = {**(b[4].get("sash") or {}), "color": "#3f3d3c"}


REC = 1.45  # retrait du dernier niveau de 2B813333 : rupture de pente du toit sur le LiDAR


def attique(murs, im, T, sac):
    """Dernier niveau de 2B813333 en retrait : mur rose, terrasse, débord de toit ; véranda d'angle. Rend les murs à bâtir."""
    k = {m.cle[-2:]: m for m in murs if m.id == "2B813333"}
    zb, zt = 24.79, 27.10
    L = [(m.pl.p(0, 0, -REC)[:2], m.pl.p(m.pl.L, 0, -REC)[:2]) for m in (k["03"], k["04"], k["05"])]

    def coupe(p, q):
        d, e = p[1] - p[0], q[1] - q[0]
        return p[0] + d * np.linalg.det([q[0] - p[0], e]) / np.linalg.det([d, e])
    P_ = [k["03"].pl.p(1.9, 0, -REC)[:2], coupe(L[0], L[1]), coupe(L[1], L[2]), L[2][1]]
    neufs = []
    for i, c in enumerate(("03", "04", "05")):
        m, a, b = k[c], P_[i], P_[i + 1]
        u0 = float((a - m.pl.a) @ m.pl.t)
        n = Mur.__new__(Mur)
        ov = [{**o, "u": o["u"] - u0, "z": max(o["z"], 24.95), "h": min(o["h"], 1.75), "sash": {**(o.get("sash") or {}), "color": "#3f3d3c"}} for o in m.f["openings"] if o["z"] > 25]
        n.charger(m.cle + "h", m.id, dict(key=m.cle + "h", a=a.tolist(), b=b.tolist(), z0=zb + .25, z1=zt, openings=ov))
        n.px = 16
        t = np.ones((round((zt - zb) * 16), round(n.pl.L * 16), 3), "f4") * lin("#e2c8bb")
        t *= 1 + cv2.resize(np.random.default_rng(i).normal(0, .03, (5, 14)).astype("f4"), t.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
        im[n.cle] = t
        neufs.append(n)
        # Le mur du dessous s'arrête au plancher de la terrasse.
        f = {**m.f, "z1": 24.65, "zones": [z for z in m.f["zones"] if z["z"] < 24.6], "openings": [o for o in m.f["openings"] if o["z"] < 25] + getattr(m, "briques", []),
             "balconies": [{**q, "rail": "grillage", "under_color": "#b79a88"} if q["z"] > 24 else q for q in m.f["balconies"]]}
        im[m.cle] = im[m.cle][round((m.z1 - 24.65) * PX):]
        m.charger(m.cle, m.id, f)
        stores(m)

    def suite():
        U = T.uni
        for i, c in enumerate(("03", "04", "05")):
            m, n = k[c], neufs[i]
            e = -.02 if c != "05" else -1.2  # bord du toit
            a, b = [float((q - m.pl.a) @ m.pl.t) for q in (P_[i], P_[i + 1])]
            B = Bati(sac, m.pl, T.L, "decor_")
            g0, g1 = (0 if c == "03" else 0), m.pl.L
            B.q("peint", [(g0, zb, 0), (g1, zb, 0), (b, zb, -REC), (a if c != "03" else 0, zb, -REC)], [U("#8f8a80")()] * 4)
            r0, r1 = (1.9, m.pl.L) if c == "03" else (0, m.pl.L)
            if c == "05":
                r0 = b * 0 + a
            B.q("peint", [(a, zt, -REC), (b, zt, -REC), (r1, zt, e), (r0, zt, e)], [U("#c9b5aa")()] * 4)
            B.boite("peint", r0, r1, zt, zt + .24, e - .03, e + .03, U("#3c3d3f"), faces="fbhgd")
        m = k["03"]
        B = Bati(sac, m.pl, T.L, "decor_")
        S = U("#3f3d3c")
        fenetre(B, T, .06, 1.84, zb, 26.72, -.12, dict(sash=dict(leaves=2, rows=2, color="#3f3d3c")), np.random.default_rng(5))
        for g in ((0, .06), (1.84, 1.9)):
            B.boite("peint", *g, zb, 26.72, -.2, -.05, S, faces="fgd")
        B.boite("peint", 0, 1.9, 26.72, 26.86, -REC, .02, S, faces="fghdb")
        B.boite("peint", 1.86, 1.9, zb, 26.72, -REC, -.2, S, faces="d")
    return neufs, suite


def preparer(m, im):
    """Couleur ramenée à la fiche ; arbres, voitures, vélos, étals et enseignes retirés."""
    q, z1, L = REGLE[m.cle], m.z1, m.pl.L
    if m.id in ("2B812808", "2B812800") and m.cle != "2B812808_03":
        im = lisser(im)
    a, b, c, e = q["net"]
    net = im[round((z1 - e) * PX):round((z1 - c) * PX), round(a * PX):round(b * PX)]
    im = im * (lin(q["teinte"]) / np.median(net.reshape(-1, 3), 0)).astype("f4")
    c, net = m.cle[2:], q["net"]
    if c.startswith("813333"):
        et = [7.4, 10.19, 13.02, 15.92, 18.75, 21.67] if c[-2:] in ("02", "05") else [7.52, 10.46, 13.31, 16.2, 19.05, 21.93]
        k = .42 if c[-1] in "25" else .09  # sous l'étage 1, _03 et _04 ont une frise blanche
        if c[-1] in "25":
            for z in et[1:]:
                bloc(im, z1, (0, L, et[0] - k, et[0] + 2.92 - k), (0, z - k))
        else:  # deux étages nets, alternés ; les panneaux de brique changent encore de place et de sens
            b0, b1 = (.45, 4.0) if c[-1] == "3" else (6.2, 9.7)
            S = [im[round((z1 - z - 2.10) * PX):round((z1 - z - .30) * PX), round(b0 * PX):round(b1 * PX)].copy() for z in et[:2]]
            for i, z in enumerate(et[2:]):
                s = et[i % 2]
                bloc(im, z1, (0, L, s - k, s + 2.90 - k), (0, z - k))
                y, x = round((z1 - z - 2.10) * PX), round(b0 * PX)
                im[y:y + S[0].shape[0], x:x + S[0].shape[1]] = [S[1][:, ::-1], S[0][::-1], S[1][::-1, ::-1], S[0][:, ::-1]][i]
        feuilles(im)
        if c[-1] in "34":  # entre deux portes-fenêtres : dormants blancs et meneau de béton
            for z in et:
                R = sorted([b for b in m.baies if abs(b[2] - z) < .3], key=lambda b: b[0])
                for i, b in enumerate(R):
                    g = R[i + 1][0] if i + 1 < len(R) else b[1] + .1
                    if g - b[1] < 1.0:
                        aplat(im, z1, (b[1], min(g, L), z, z + 2.3), lin("#948d80"), net, .4)
                        aplat(im, z1, (max(b[1] - .02, 0), min(b[1] + .07, L), z, z + 2.2), lin("#dcdad4"))
                    aplat(im, z1, (max(b[0] - .07, 0), b[0] + .02, z, z + 2.2), lin("#dcdad4"))
        salir(im, z1, et, m.cle)
        if c[-1] == "2":  # dernier niveau vitré, bâti sombre
            aplat(im, z1, (0, L, 24.65, z1), lin("#4b4744"), net, .3)
        aplat(im, z1, (0, L, 24.2, 24.65), lin("#8e887c"), net, .4)
        if c[-1] in "34":
            v = [z for z in m.f["zones"] if z["material"] == "enseigne"]
            for z in v:
                aplat(im, z1, (z["u"], min(L, z["u"] + z["w"]), z["z"], z["z"] + z["h"]), lin("#1f5a48"), net, .3)
            for z in m.f["zones"] + [dict(b, u=0, w=L) for b in m.f["bands"]]:
                if z["color"] == "#dfe3e4":  # frise et piliers blancs
                    aplat(im, z1, (z["u"], min(L, z["u"] + z["w"]), z["z"] + (3 if z["h"] > 3 else 0), z["z"] + z["h"]), lin("#cdd0ce"), net, .3)
            br = [z for z in m.f["zones"] if z["material"] == "brique" and z["z"] < 4]
            for z in br:
                aplat(im, z1, (z["u"], z["u"] + z["w"], m.z0, 5.62), lin("#875f4e"), net, 1)
            for z in m.f["zones"]:
                if z["material"] == "bois_peint":
                    aplat(im, z1, (z["u"], min(L, z["u"] + z["w"]), m.z0, 5.95), lin("#2f2b28"), net, .5)
        if c[-1] == "2":  # panneau de rue devant le mur
            bloc(im, z1, (6.5, 8.1, 2.75, 6.5), (4.55, 2.75))
    if c == "812808_02":
        aplat(im, z1, (0, 9.2, m.z0, 4.10), lin("#97958f"), net, 1)
    if c == "812808_04":  # l'arbre cache les derniers étages : même dessin que l'autre rue
        p = 14.05 - 10.95
        O = TMP / "2B812808_02.npy"
        A = lisser(np.load(O).astype("f4"))
        A *= (lin("#cdc1ab") / np.median(A[round((z1 - 9.5) * PX):round((z1 - 8.1) * PX), round(3.9 * PX):round(5.4 * PX)].reshape(-1, 3), 0)).astype("f4")
        for a, b, u in ((.75, 4.75, 1.05), (.75, 4.75, 4.93), (.75, 4.9, 8.8)):
            S = A[:round((z1 - 13.6) * PX), round(a * PX):round(b * PX)]
            x = round(u * PX)
            D = im[:S.shape[0], x:x + S.shape[1]]
            r = np.clip(np.arange(D.shape[1]) / 14, 0, 1)[None, :, None].astype("f4") * np.clip((S.shape[0] - np.arange(S.shape[0])) / 10, 0, 1)[:, None, None].astype("f4")
            D[:] = D * (1 - r) + S[:, :D.shape[1]] * r
        aplat(im, z1, (4.95, L, m.z0, 6.35), lin("#cfc4ae"), net, 1)
        aplat(im, z1, (0, L, m.z0, 4.0), lin("#97958f"), net, 1)
    if c == "812800_01":
        bloc(im, z1, (3.5, 9.55, 3.0, 5.2), (13.2, 3.0))
        bloc(im, z1, (3.5, 8.3, 3.0, 5.2), (19.2, 3.0))
    return im


def fenetre(B, T, a, b, c, e, d, o, r):
    """Fenêtre du décor : dormant, vantaux, petits bois, une vitre par vantail, volet roulant descendu."""
    s = o.get("sash") or {}
    C = "#%02x%02x%02x" % tuple(min(int(s.get("color", "#efeeea")[k:k + 2], 16), 232) for k in (1, 3, 5))
    uv = T.uni(C)
    n, w = max(1, s.get("leaves", 1)), .055
    v = o.get("shutters") or {}
    ferme = 1 - v.get("open", 1) if v.get("kind") == "roulant" else 0
    if ferme > .03:
        z = e - (e - c) * ferme
        x, y, W, H = T.L["lames"]
        t = lambda u, q: ((x + 2 + (u - a) / max(b - a, .1) * (W - 4)) / T.n, (y + min((e - q) * PX, H - 2)) / T.n)
        B.boite("mur", a, b, z, e, d + .02, d + .07, t, faces="fb")
        if ferme > .95:
            return
        haut = z + .02
    else:
        haut = e
    B.boite("peint", a, b, c, c + w, d - .04, d + .03, uv, faces="fh")
    B.boite("peint", a, b, e - w, e, d - .04, d + .03, uv, faces="fb") if haut == e else None
    B.boite("peint", a, a + w, c + w, haut, d - .04, d + .03, uv, faces="fd")
    B.boite("peint", b - w, b, c + w, haut, d - .04, d + .03, uv, faces="fg")
    L = (b - a - 2 * w) / n
    seed, rid = float(r.random()), float(r.random())
    voile = o.get("guard") == "grillage" and rid > .3  # 2B813333 : voilages clairs à deux fenêtres sur trois
    rid = .55 + .45 * rid if voile else rid * .8
    for i in range(n):
        p, q = a + w + i * L, a + w + (i + 1) * L
        if i:
            B.boite("peint", p - .05, p + .05, c + w, haut, d - .04, d + .035, uv, faces="fgd")
        m0, m1 = p + (.05 if i else 0), q - (.05 if i < n - 1 else 0)
        for k in range(1, s.get("rows", 1)):
            z = c + w + (e - c - 2 * w) * k / s["rows"]
            if z < haut:
                B.boite("peint", m0, m1, z - .014, z + .014, d - .02, d + .015, uv, faces="fhb")
        X = [B.pl.p(*g) for g in ((m0, c + w, d - .015), (m1, c + w, d - .015), (m0, haut - (w if haut == e else 0), d - .015))]
        B.s.vitre("verre_decor_voile" if voile else "verre_decor", X[0], X[1] - X[0], X[2] - X[0], {"piece": round(seed, 3), "rideau": round(rid, 2), "store": 0.0})


def fenetre_loin(B, T, a, b, c, e, d, o, r):
    """Fenêtre vue de loin : dormant et meneaux à plat, vitre, store descendu."""
    s, v = o.get("sash") or {}, o.get("shutters") or {}
    C = T.uni("#%02x%02x%02x" % tuple(round(min(int(s.get("color", "#d9d7d2")[k:k + 2], 16), 220) * .93) for k in (1, 3, 5)))
    q = lambda x0, x1, z0, z1, dd, c_: B.q("peint", [(x0, z0, dd), (x1, z0, dd), (x1, z1, dd), (x0, z1, dd)], [c_(0, 0)] * 4)
    haut = e
    if v.get("kind") == "roulant" and v.get("open", 1) < .97:
        haut = max(e - (e - c) * (1 - v["open"]), c)
        q(a, b, haut, e, d + .05, T.uni("#b7b3aa"))
        if haut < c + .1:
            return
    w, n = .07, max(1, s.get("leaves", 1))
    L = (b - a - w) / n
    for i in range(n + 1):
        q(a + i * L, a + i * L + w, c, haut, d + .02, C)
    q(a + w, b - w, c, c + w, d + .021, C)
    q(a + w, b - w, haut - w, haut, d + .021, C)
    X = [B.pl.p(*g) for g in ((a + .01, c + .01, d), (b - .01, c + .01, d), (a + .01, haut - .01, d))]
    B.s.vitre("verre_decor", X[0], X[1] - X[0], X[2] - X[0], {"piece": round(float(r.random()), 3), "rideau": round(float(r.random()), 2), "store": 0.0})


def grille(B, a, b, z0, z1, d, pas=.115, cotes=0, coul="fer"):
    """Garde-corps à barreaux ; cotes : profondeur des retours."""
    B.boite(coul, a, b, z1 - .035, z1, d - .035, d)
    B.boite(coul, a, b, z0, z0 + .025, d - .03, d - .005)
    for u in np.arange(a + .02, b, pas):
        B.boite(coul, u - .007, u + .007, z0 + .025, z1 - .035, d - .025, d - .011, faces="fgd")
    for u in (a, b - .03) if cotes else ():
        B.boite(coul, u, u + .03, z1 - .035, z1, d - cotes, d - .035, faces="gdhb")
        for v in np.arange(d - cotes + .05, d - .05, pas):
            B.boite(coul, u + .008, u + .022, z0, z1 - .035, v - .007, v + .007, faces="gdf")


def batir(m, T, sac, zmax=None):
    """Mur en marches : faces avant par rangées, chants, puis baies, balcons, corniche, stores."""
    B = Bati(sac, m.pl, T.L, "decor_")
    r = np.random.default_rng(sum(map(ord, m.cle)))
    uv = T.uv(m.cle, m.px)
    loin = m.px != PX
    V = lambda u, z: uv(u, m.z1 - z)
    us, zs, D = m.us, m.zs, m.D
    F, G = [], []
    plein = np.isin(m.trou, [i for i, b in enumerate(m.baies) if b[4]["t"] in ("fenetre", "porte_fenetre", "vitrine", "brique")])
    for j in range(len(zs) - 1):
        i = 0
        while i < len(us) - 1:
            k = i
            # Mur lointain : cases entières, sommets communs ; sinon ses bandes sont trop menues pour la carte de lumière du moteur (bandes orange).
            while not loin and k + 1 < len(us) - 1 and D[j, k + 1] == D[j, i] and m.trou[j, k + 1] == m.trou[j, i]:
                k += 1
            if not plein[j, i]:
                q = [(us[i], zs[j]), (us[k + 1], zs[j]), (us[k + 1], zs[j + 1]), (us[i], zs[j + 1])]
                F.append([(*p, D[j, i]) for p in q])
                G.append([V(*p) for p in q])
            i = k + 1

    def chant(p, q, d0, d1, dedans):
        """Chant de p à q entre deux profondeurs ; la matière est celle du bord saillant."""
        e = min(abs(d1 - d0), .12)
        F.append([(*p, d1), (*q, d1), (*q, d0), (*p, d0)])  # sens direct vu de la rue : sinon le moteur l'efface
        t = [(p[0] + dedans[0] * x, p[1] + dedans[1] * x) for x in (0, 0, e, e)]
        t[1], t[2] = (q[0] + dedans[0] * 0, q[1] + dedans[1] * 0), (q[0] + dedans[0] * e, q[1] + dedans[1] * e)
        G.append([V(x + dedans[0] * .03, y + dedans[1] * .03) for x, y in (t[3], t[2], t[1], t[0])])
    for j in range(len(zs) - 1):
        for i in range(1, len(us) - 1):
            a, b = D[j, i - 1], D[j, i]
            if a > b + 1e-4:
                chant((us[i], zs[j + 1]), (us[i], zs[j]), b, a, (-1, 0))
            elif b > a + 1e-4:
                chant((us[i], zs[j]), (us[i], zs[j + 1]), a, b, (1, 0))
    for j in range(1, len(zs) - 1):
        for i in range(len(us) - 1):
            a, b = D[j - 1, i], D[j, i]
            if a > b + 1e-4:
                chant((us[i], zs[j]), (us[i + 1], zs[j]), b, a, (0, -1))
            elif b > a + 1e-4:
                chant((us[i + 1], zs[j]), (us[i], zs[j]), a, b, (0, 1))
    for i, c in ((0, 0), (len(us) - 1, -1)):  # bouts du mur, là où il est en saillie
        for j in range(len(zs) - 1):
            if D[j, c] > .2:
                p, q = (us[i], zs[j]), (us[i], zs[j + 1])
                chant(*((p, q) if i == 0 else (q, p)), 0, D[j, 0 if i == 0 else -1], (1 if i == 0 else -1, 0))
            elif D[j, c] < -.02:  # en retrait : joue qui ferme l'angle avec le mur voisin
                p, q = (us[i], zs[j]), (us[i], zs[j + 1])
                chant(*((p, q) if i else (q, p)), D[j, c], 0, (1 if i == 0 else -1, 0))
    F = np.array(F)
    X = m.pl.p(F[..., 0], F[..., 1], F[..., 2])
    sac.quads("decor_mur", X, np.array(G))
    for i, (a, b, c, e, o) in enumerate(m.baies):
        k = np.argwhere(m.trou == i)
        if not len(k):
            continue
        d = D[tuple(k[0])]
        if o["t"] in ("fenetre", "porte_fenetre", "vitrine"):
            (fenetre_loin if loin else fenetre)(B, T, a, b, c, e, d, o, r)
        if o["t"] == "brique":  # photo du mur, une des trois, retournée ou non
            x, y, w, h = o["place"]
            t = lambda u, z: (x + w * (u if o["sens"] else 1 - u), y + h * (1 - z))
            B.q("brique", [(a, c, d), (b, c, d), (b, e, d), (a, e, d)], [t(0, 0), t(1, 0), t(1, o["part"]), t(0, o["part"])])
        if o.get("guard") in ("grillage", "fer_forge") and o["t"] != "porte":
            dm = m.mur[tuple(k[0])]
            grille(B, a, b, c + .06, c + 1.0, dm + .06, .45 if loin else .115)
        elif o.get("guard") == "barreaux":
            for u in np.arange(a + .08, b, .45 if loin else .13):
                B.boite("fer", u - .009, u + .009, c, e, d + .05, d + .068, faces="fgd")
    ronds = {round(x["z"], 1): x for x in m.f.get("extras", []) if x["kind"] == "balcon_demi_rond"}
    for i, b in enumerate(m.f.get("balconies", [])):
        if round(b["z"], 1) in ronds:
            tambour(B, T, ronds[round(b["z"], 1)])
            continue
        u0, u1, z, d = max(b["u"], -.3), b["u"] + b["w"], b["z"], b["d"]
        C = T.uni(b.get("slab_color", "#b9b2a4"))
        if b["rail"] == "beton" and f"{m.cle}b{i}" in T.L:
            h = T.L[f"{m.cle}b{i}"][3] / PX - .1
            W = T.uv(f"{m.cle}b{i}")
            R = .85 if u0 > 10 else 0  # bout en quart de rond
            pts = [(u0, d)] + [(u1 - R + R * math.sin(t), d - R + R * math.cos(t)) for t in np.linspace(0, math.pi / 2, 7)] + [(u1, 0)] if R else [(u0, 0), (u0, d), (u1, d), (u1, 0)]
            for (p, dp), (q, dq) in zip(pts[:-1], pts[1:]):
                B.q("mur", [(p, z - .02, dp), (q, z - .02, dq), (q, z + h, dq), (p, z + h, dp)], [W(p - u0, h), W(q - u0 if q != p else p - u0 + .5, h), W(q - u0 if q != p else p - u0 + .5, .1), W(p - u0, .1)])
            for zz, s in ((z - .02, 1), (z + .15, -1), (z + h, -1)):
                for (p, dp), (q, dq) in zip(pts[:-1], pts[1:]):
                    if abs(q - p) > .01:
                        g = [(p, zz, 0), (q, zz, 0), (q, zz, dq), (p, zz, dp)]
                        B.q("mur", g if s > 0 else g[::-1], [T.uni("#8d8172" if zz > z + .5 else "#a89c8f")(0, 0)] * 4)
            continue
        B.boite("peint", u0, u1, z, z + .16, 0, d, C, faces="fgdh")
        B.boite("peint", u0, u1, z - .002, z, 0, d, T.uni(b.get("under_color", "#a59686")), faces="b")
        if b["rail"] == "beton":
            B.boite("peint", u0, u1, z + .16, z + (1.05 if loin else .34), d - .1, d, T.uni(b.get("rail_color", "#b9b2a4")))
        else:
            grille(B, u0 + .03, u1 - .03, z + .20, z + 1.12, d - .03, .45 if loin else .115, cotes=d - .06)
        if b.get("consoles"):
            for u in (u0 + .4, u1 - .4):
                B.boite("peint", u - .1, u + .1, z - .45, z, 0, d * .6, C, faces="fgdb")
    k = m.f.get("cornice")
    if k:
        C = T.uni(k["color"])
        B.boite("peint", 0, m.pl.L, m.z1 - k["h"], m.z1, 0, k["d"], C, faces="fbhgd")
        if k.get("profile") == "modillons" and not loin:
            for u in np.arange(.3, m.pl.L - .1, .62):
                B.boite("peint", u - .09, u + .09, m.z1 - k["h"] - .22, m.z1 - k["h"], 0, k["d"] * .8, C, faces="fgdb")
        B.boite("zinc", 0, m.pl.L, m.z1, m.z1 + .1, k["d"] - .02, k["d"] + .1, faces="fbhgda")
    for x in m.f.get("extras", []):
        u, z = x.get("u", 0), x.get("z", 0)
        if x["kind"] == "descente":
            B.tube("zinc", [(min(max(u, .06), m.pl.L - .06), q, .09) for q in (z - .3, min(z + x.get("h", 99), m.z1 - .1))], .05, 8)
        elif x["kind"] == "store_banne":
            a, b = (u, u + x["w"]) if m.cle[:8] == "2B813333" else (u - x["w"] / 2, u + x["w"] / 2)
            a, b = max(a, .02), min(b, m.pl.L - .02)
            C, h, d, v = T.uni(x["color"]), x["h"], x["d"], .22
            if m.cle[:8] == "2B813333":  # presque replié sur toutes les photos : coffre clair, toile courte, lambrequin
                C, haut = T.uni("#5a1a2a"), z + h
                h, d, v = (.14, .45, .34) if d < 1.8 else (.24, 1.2, .20)
                z = haut - h
                B.boite("peint", a, b, haut - .02, haut + .09, .02, .16, T.uni("#c9c6bd"), faces="fhbgd")
            if x["d"] == 1.9 and m.cle == "2B812800_01":  # presque replié sur les photos de 2025 et 2026
                h, d = .35, .7
            if m.cle[:8] != "2B813333":
                z -= h
            d0 = 1.05 if m.cle == "2B812800_01" and z > 20 else 0
            for s in (1, -1):
                g = [(a, z, d0 + d), (b, z, d0 + d), (b, z + h, d0 + .02), (a, z + h, d0 + .02)]
                B.q("toile", g if s > 0 else [(p, q - .01, w) for p, q, w in g[::-1]], [C(0, 0)] * 4)
            B.boite("toile", a, b, z - v, z, d0 + d - .012, d0 + d, C, faces="fa")
        elif x["kind"] == "lucarne":
            lucarne(B, T, x, m.z1, r)
        elif x["kind"] == "lucarne_fronton":
            fronton(B, T, x, r)
        elif x["kind"] == "boite":  # oriel, couvertine, auvent
            a, b = u - x["w"] / 2, u + x["w"] / 2
            C = T.uni(x["color"])
            B.boite("peint", a, b, z, z + x["h"], x.get("d0", 0), x["d"], C, faces="fhbgd")
            for o in x.get("baies", []):
                fenetre_loin(B, T, o["u"] - o["w"] / 2, o["u"] + o["w"] / 2, o["z"], o["z"] + o["h"], x["d"] + .02, dict(sash=dict(leaves=1, color="#8b9092")), r)
        elif x["kind"] == "lisses":  # garde-corps de terrasse : deux lisses et des montants
            a, b = u - x["w"] / 2, u + x["w"] / 2
            for y in (z + x["h"], z + x["h"] * .55):
                B.boite("fer", a, b, y - .05, y, -.14, -.09, faces="fbhgd")
            for u in np.arange(a + .02, b, 1.5):
                B.boite("fer", u, u + .05, z, z + x["h"], -.14, -.09, faces="fgd")
        elif x["kind"] == "colonne" and loin and x["d"] > 0:
            C = T.uni(x["color"])
            B.tube("peint", [(u, q, x["d"] - .16) for q in (z, z + x["h"])], x["diametre"] / 2, 10, uv=lambda *_: C(0, 0))
        elif x["kind"] == "marches":
            C = T.uni(x["color"])
            for i in range(3):
                B.boite("peint", u - x["w"] / 2 - .1 * (2 - i), u + x["w"] / 2 + .1 * (2 - i), m.z0, z + x["h"] * (i + 1) / 3, 0, x["d"] * (3 - i) / 3, C, faces="fgdh")


def tambour(B, T, x):
    """Balcon en demi-cylindre plein, sous-face claire."""
    C, S, z = T.uni(x["color"]), T.uni("#d9d3cd"), x["z"]
    t = np.linspace(0, math.pi, 13)
    P_ = [(x["u"] - x["w"] / 2 * math.cos(a), x["d"] * math.sin(a) ** .8) for a in t]
    for (p, e), (q, g) in zip(P_[:-1], P_[1:]):
        B.q("peint", [(p, z - .05, e), (q, z - .05, g), (q, z + 1.05, g), (p, z + 1.05, e)], [C(0, 0)] * 4)
        B.q("peint", [(p, z - .05, 0), (q, z - .05, 0), (q, z - .05, g), (p, z - .05, e)], [S(0, 0)] * 4)
        B.q("peint", [(p, z + 1.05, e), (q, z + 1.05, g), (q, z + 1.05, max(g - .12, 0)), (p, z + 1.05, max(e - .12, 0))], [C(0, 0)] * 4)


def fronton(B, T, x, r):
    """Grande lucarne à fronton et deux baies de 2B813076."""
    a, b, z, h, f, d = x["u"] - x["w"] / 2, x["u"] + x["w"] / 2, x["z"], x["h"], x["faite"], .04
    C, K, fond = T.uni("#e4dfda"), T.uni("#8d9296"), -3.5
    us = sorted({a, b, *(v for o in x["baies"] for v in (o["u"] - o["w"] / 2, o["u"] + o["w"] / 2))})
    c, e = x["baies"][0]["z"], x["baies"][0]["z"] + x["baies"][0]["h"]
    haut = min(z + h, f - .5)
    q = lambda u, v, y, w: B.q("peint", [(u, y, d), (v, y, d), (v, w, d), (u, w, d)], [C(0, 0)] * 4)
    q(a, b, z - .3, c)
    q(a, b, e, haut)
    for u, v in zip(us[::2], us[1::2]):
        q(u, v, c, e)
    for o in x["baies"]:
        fenetre_loin(B, T, o["u"] - o["w"] / 2, o["u"] + o["w"] / 2, c, e, d - .1, dict(sash=dict(leaves=2)), r)
    m = (a + b) / 2
    B.q("peint", [(a, haut, d), (b, haut, d), (m, f, d), (m, f, d)], [C(0, 0)] * 4)
    B.q("peint", [[(a - .1, haut - .06, d + .12), (m, f + .05, d + .12), (m, f + .05, fond), (a - .1, haut - .06, fond)], [(m, f + .05, d + .12), (b + .1, haut - .06, d + .12), (b + .1, haut - .06, fond), (m, f + .05, fond)]][::1], [[K(0, 0)] * 4] * 2)
    for u, s in ((a, 1), (b, -1)):
        g = [(u, z - .3, fond), (u, z - .3, d), (u, haut, d), (u, haut, fond)]
        B.q("peint", g if s > 0 else g[::-1], [C(0, 0)] * 4)


def lucarne(B, T, x, z1, r):
    a, b, z, h, d, f = x["u"] - x["w"] / 2, x["u"] + x["w"] / 2, x["z"], x["h"], x.get("d", -.75 * max(x["z"] - z1, .4)), x.get("faite", x["z"] + x["h"] + x.get("fronton", .4))
    C, K = T.uni(x.get("teinte", x["color"])), T.uni("#8d9296" if x.get("couverture") == "zinc" else "#6f4b3e")
    o = x["baie"]
    p, q, c, e = x["u"] - o["w"] / 2, x["u"] + o["w"] / 2, z + .1, z + .1 + o["h"]
    for g in ((a, p, z - .4, z + h), (q, b, z - .4, z + h), (p, q, z - .4, c), (p, q, e, z + h)):
        B.boite("peint", *g, d - .05, d, C, faces="f")
    fenetre(B, T, p, q, c, e, d - .06, dict(sash=o), r)
    fond = d - 3.2
    if x.get("toit") == "batiere":
        m, s = (a + b) / 2, f - z - h
        B.q("peint", [(a, z + h, d), (b, z + h, d), (m, f, d), (m, f, d)], [C(0, 0)] * 4)
        B.q("peint", [[(a - .08, z + h - .06, d + .1), (m, f + .04, d + .1), (m, f + .04, fond), (a - .08, z + h - .06, fond)], [(m, f + .04, d + .1), (b + .08, z + h - .06, d + .1), (b + .08, z + h - .06, fond), (m, f + .04, fond)]], [[K(0, 0)] * 4] * 2)
        for u, t in ((a, 1), (b, -1)):
            g = [(u, z - .4, fond), (u, z - .4, d), (u, z + h, d), (u, z + h, fond)]
            B.q("peint", g if t > 0 else g[::-1], [C(0, 0)] * 4)
    else:
        n = (f - z - h) / 1.6
        fond = d - 1.9
        g = [(a - .1, z + h, d + .15), (b + .1, z + h, d + .15), (b + .1, z + h + n * 2.05, fond), (a - .1, z + h + n * 2.05, fond)]
        B.q("peint", g, [K(0, 0)] * 4)
        B.boite("peint", a - .1, b + .1, z + h - .1, z + h, d, d + .15, K, faces="fbgd")
        for u, t in ((a, 1), (b, -1)):
            g = [(u, z - .4, fond), (u, z - .4, d), (u, z + h, d), (u, z + h + n * 2.0, fond)]
            B.q("peint", g if t > 0 else g[::-1], [C(0, 0)] * 4)


# ------------------------------------------------------------------------------------------------------------ maquette
# Couverture (texture, couleur de la fiche ou lue sur photo ; brisis à part).
TOITS = {"2B812808": ("tuile_mecanique", "#a4644c"), "2B813075": ("tuile_plate", "#85705c"), "2B813069": ("tuile_mecanique", "#b0694f"), "2B812800": ("tuile_mecanique", "#8c5c4e"),
         "2B813336": ("tuile_mecanique", "#74503f"), "2B813076": ("tuile_plate", "#5a5352"), "2B813042": ("tuile_plate", "#5b5e63")}
BRISIS = {"2B813075": ("tuile_plate", "#7d4c3e")}
# Façades de la maquette étirées ou couvertes d'arbres : refaites, enduit uni de la bonne teinte et rangs de fenêtres.
REFAITES = {"2B813337": "#bfa898", "2B813336": "#cfccc4", "2B813272": "#c8c3b9", "2B813342": "#d6bba8", "2B813076": "#e6e1dc", "2B813042": "#d8d3ca", "2B813053": "#d3ccc0", "2B813071": "#cfc3b2", "2B811561": "#dcd6ca", "2B811562": "#d2c9bb", "2B811558": "#d2c9bb", "2B813387": "#cdc3b3", "2B813386": "#c2b7a8",
            "2B812805": "#dcd5ca", "2B812807": "#d6cfc4", "2B812809": "#d9d1c2", "2B813073": "#d6cdbd", "2B813079": "#cbbfae", "2B813344": "#ab8a7b", "2B813346": "#a58577"}


def facade_ville(w, h, coul, px, r, st, rel=None):
    """Façade lointaine d'une maison : même teinte, mêmes volets et mêmes étages sur tous ses murs (dessin supposé).
    rel reçoit les pièces en relief : (genre, u0, u1, z0, z1, saillie)."""
    rel = [] if rel is None else rel
    H, W = max(4, round(h * px)), max(4, round(w * px))
    mur = lin(coul)
    im = np.ones((H, W, 3), "f4") * mur
    n = cv2.resize(r.normal(0, .05, (max(2, H // 40), max(2, W // 30))).astype("f4"), (W, H), interpolation=cv2.INTER_CUBIC)
    c = cv2.GaussianBlur(r.normal(0, 1, (1, W)).astype("f4"), (0, 0), 1.0) * .03
    z = (np.arange(H) + .5)[:, None] / H
    im *= (1 + n + c * z - .10 * z ** 4)[..., None]

    def q(a, b, c, e, v):
        im[max(0, round((h - e) * px)):max(0, round((h - c) * px)), max(0, round(a * px)):max(0, round(b * px))] = np.float32(v)

    def vitre(a, b, c, e, cadre):
        q(a, b, c, e, cadre)
        i, j, k, l = [max(0, round(x * px)) for x in (h - e + .07, h - c - .07, a + .07, b - .07)]
        if j > i and l > k:  # reflet du ciel en haut, pièce sombre en bas
            t = r.uniform(.6, 1.3)
            im[i:j, k:l] = np.linspace(.17 * t, .035, j - i)[:, None, None] * np.float32([1.12, 1.03, .92]) * np.ones((1, im[i:j, k:l].shape[1], 1), "f4")
        if b - a < 2.4:
            q((a + b) / 2 - .05, (a + b) / 2 + .05, c, e, cadre)
        v = r.random()
        bas = e
        if v < st["store"]:
            bas = e - (e - c) * r.choice([.2, .35, .5, 1.0])
        if bas > c + .2:
            rel.append(("vitre", a + .05, b - .05, c + .05, bas - .02, .035))
            if b - a < 2.4:
                rel.append(("plat", (a + b) / 2 - .05, (a + b) / 2 + .05, c, bas, .055))
        if bas < e:
            q(a + .05, b - .05, bas, e, lin(st["volet"]) if st["neuf"] else [.62, .64, .65])
    if h < 4.5 or w < 1.5:
        return im
    gres, V = lin(st["gres"]), lin(st["volet"])
    et = st["etage"]
    rez = 3.5
    if st["neuf"]:
        q(0, w, 0, rez - .3, mur * .62)
        for u in np.arange(.4, w - 1.5, 3.4):
            vitre(u, min(u + 2.8, w - .3), .7, 2.7, [.16, .16, .16])
        q(0, w, rez - .4, rez - .3, mur * .35)
        n = max(1, round(w / st["trame"]))
        for k, z in enumerate(np.arange(rez, h - 1.9, et)):
            if st["ruban"]:
                q(0, w, z - .1, z + .95, mur * 1.06)
                rel.append(("bande", 0, w, z - .1, z + .95, .10))
                q(0, w, z + .95, z + 1.02, mur * .5)
            for i in range(n):
                c, l = (i + .5) * w / n, w / n * (.47 if st["ruban"] else .30)
                if st["balcon"] and i % 3 == 1 and w > 6:  # loggia et garde-corps
                    l = w / n * .44
                    q(c - l, c + l, z - .1, z + 2.35, mur * .42)
                    vitre(c - l * .6, c + l * .6, z, z + 2.15, [.55, .57, .58])
                    q(c - l, c + l, z - .15, z + .95, mur * 1.12)
                    rel.append(("balcon", c - l, c + l, z - .15, z + .95, .75))
                    q(c - l, c + l, z - .32, z - .15, mur * .45)
                    continue
                q(c - l - .06, c + l + .06, z + .86, z + .95, mur * .55)
                if not st["ruban"]:
                    rel.append(("appui", c - l - .06, c + l + .06, z + .86, z + .95, .12))
                vitre(c - l, c + l, z + .95, z + 2.35, [.62, .64, .65])
        q(0, w, h - .45, h, mur * 1.12)
        q(0, w, h - .53, h - .45, mur * .5)
        return im
    q(0, w, 0, rez - .1, gres * .85)
    if w > 4:  # devantures, porte
        for i, u in enumerate(np.arange(.5, w - 1.6, 3.1)):
            if (i + st["porte"]) % 4 == 0:
                q(u + .5, u + 1.8, .1, 2.8, lin(st["volet"]) * .45)
                q(u + .75, u + 1.55, 1.9, 2.6, .06)
            elif st["boutique"]:
                q(u - .12, u + 2.62, .1, 3.05, lin(st["enseigne"]))
                vitre(u, u + 2.5, .55, 2.5, lin(st["enseigne"]) * .5)
            else:
                vitre(u + .6, u + 1.8, .95, 2.6, [.6, .6, .58])
    q(0, w, rez - .1, rez + .1, gres * 1.15)
    rel.append(("bande", 0, w, rez - .1, rez + .1, .10))
    q(0, w, rez - .18, rez - .1, mur * .4)
    n = max(1, int(w / st["trame"]))
    haut = np.arange(rez + .75, h - 2.0, et)
    for k, z in enumerate(haut):
        if st["bandeau"] and k:
            q(0, w, z - .78, z - .62, gres)
            rel.append(("bande", 0, w, z - .78, z - .62, .07))
            q(0, w, z - .84, z - .78, mur * .55)
        for i in range(n):
            c, l, e = (i + .5) * w / n, min(.56, w / n * .28), min(1.8, et - 1.15)
            q(c - l - .16, c + l + .16, z - .16, z + e + .2, gres * 1.05)
            rel += [("cadre", c - l - .16, c - l, z, z + e, .10), ("cadre", c + l, c + l + .16, z, z + e, .10), ("appui", c - l - .16, c + l + .16, z + e, z + e + .2, .12), ("appui", c - l - .2, c + l + .2, z - .16, z, .17)]
            q(c - l - .2, c + l + .2, z - .26, z - .16, mur * .42)
            if st["battants"] and w / n > 2.05:
                d = r.random() < .1
                for x in ((c - l, c) if d else (c - 2 * l - .1, c + l + .1)):
                    q(x, x + l, z, z + e, V)
                    rel.append(("cadre", x, x + l, z, z + e, .05 if d else .13))
                    q(x + .07, x + l - .07, z + .1, z + e - .1, V * .78)
                if d:
                    continue
            vitre(c - l, c + l, z, z + e, [.68, .69, .68])
            q(c - l, c + l, z + e - .09, z + e, .05)  # ombre du linteau
    q(0, w, h - .42, h, gres * 1.2)
    q(0, w, h - .62, h - .42, mur * .42)
    return im


def relief(sac, uv, X, n, h_, u0, z0, rel, pts):
    """Pièces en saillie d'une façade lointaine, qui reprennent la peinture du mur dessous ; côtés vus de la zone de marche seulement."""
    from shapely.geometry import Polygon, box

    n, h_ = np.r_[n[:2], 0] / math.hypot(*n[:2]), np.asarray(h_)
    O = X[0] - h_ * (X[0] @ h_ - u0)
    O[2] = z0
    P_ = Polygon(np.c_[X @ h_ - u0, X[:, 2] - z0]).buffer(.03)
    D = np.array([[x - O[0], y - O[1]] for x, y in pts])
    D = D[D @ n[:2] > .5]
    if not len(D):
        return
    f = lambda u, z, d: O + h_ * u + n * d + [0, 0, z]
    # Corniche ou gouttière : le long des bords hauts et plats du mur.
    q = [np.r_[x @ h_ - u0, x[2] - z0] for x in X]
    for a, b in zip(q, q[1:] + q[:1]):
        if abs(a[1] - b[1]) < .05 and abs(a[0] - b[0]) > .8 and a[1] > 4.2 and not P_.contains(box(*sorted((a[0], b[0])), a[1] + .1, a[1] + .3).centroid):
            a, b = sorted((a[0], b[0])) + [], a[1]
            rel = rel + [("corniche", a[0], a[1], b - .42, b, .30), ("gouttiere", a[0], a[1], b - .13, b + .02, .42)]
    for k, a, b, c, e, d in rel:
        if k not in ("corniche", "gouttiere") and not P_.contains(box(a, c, b, e)):
            continue
        if k == "vitre":
            sac.quads("verre_decor", [[f(a, c, d), f(b, c, d), f(b, e, d), f(a, e, d)]], np.array([[[0, 1], [1, 1], [1, 0], [0, 0]]]))
            continue
        mat = "decor_zinc" if k == "gouttiere" else "decor_loin"
        t = lambda *p: np.array([[uv(min(max(u, a + .02), b - .02), min(max(z, c + .02), e - .02)) for u, z in p]])
        sac.quads(mat, [[f(a, c, d), f(b, c, d), f(b, e, d), f(a, e, d)]], t((a, c), (b, c), (b, e), (a, e)))
        if k == "plat":
            continue
        g, r_ = (D @ h_[:2] < a).any(), (D @ h_[:2] > b).any()
        if g:
            sac.quads(mat, [[f(a, c, 0), f(a, c, d), f(a, e, d), f(a, e, 0)]], t((a, c), (a, c), (a, e), (a, e)))
        if r_:
            sac.quads(mat, [[f(b, c, d), f(b, c, 0), f(b, e, 0), f(b, e, d)]], t((b, c), (b, c), (b, e), (b, e)))
        if k != "cadre" or b - a > .3:
            if z0 + c > 5.2:
                sac.quads(mat, [[f(a, c, 0), f(b, c, 0), f(b, c, d), f(a, c, d)]], t((a, c), (b, c), (b, c), (a, c)))
            elif z0 + e < 4.6:
                sac.quads(mat, [[f(a, e, d), f(b, e, d), f(b, e, 0), f(a, e, 0)]], t((a, e), (b, e), (b, e), (a, e)))


ENDUITS_ = ("#d9cfba", "#cdb795", "#d6c2ad", "#c9a98d", "#dcd8cd", "#c4b8a3", "#d3b9a6", "#bfa98a", "#ddd2c4", "#b98f78", "#cfc7ae", "#c8c9c2")
VOLETS_ = ("#8a8d8c", "#5c6b5c", "#6b4a3a", "#b9b7ae", "#4f5f6b", "#7b3a30", "#a49a86")


def style(b, mediane, plat, impose=None):
    """Traits d'une maison lointaine, tirés de son identifiant ; teinte tirée vers celle de la maquette quand elle est franche."""
    r = np.random.default_rng(sum(ord(c) * 31 ** i for i, c in enumerate(b[-4:])))
    t = P.srgb(np.clip(lin(r.choice(ENDUITS_ if not plat else ENDUITS_[4:])), 0, 1)[None, None])[0, 0].astype("f4")[::-1]
    m = np.asarray(mediane, "f4")[::-1]
    if m[0] > 1.12 * m[2] and m.mean() > 70:  # rouge ou ocre franc dans la maquette
        t = .45 * t + .55 * m * min(1.7, t.mean() / m.mean())
    c = impose or "#%02x%02x%02x" % tuple(int(np.clip(x, 0, 235)) for x in t)
    return dict(coul=c, neuf=plat, gres=str(r.choice(["#c0a08a", "#b98f7c", "#cbbda6", "#b8a792"])), volet="#c9c8c2" if plat else str(r.choice(VOLETS_)), etage=2.85 if plat else float(r.uniform(3.0, 3.3)),
                trame=float(r.uniform(3.0, 3.9) if plat else r.uniform(2.25, 2.8)), ruban=bool(plat and r.random() < .4), balcon=bool(r.random() < .55), store=.32 if plat else .16, porte=int(r.integers(4)),
                boutique=bool(r.random() < .6), enseigne=str(r.choice(["#4a5a50", "#6a3a35", "#3f4a58", "#8b8578", "#54483c"])), bandeau=bool(r.random() < .6), battants=bool(r.random() < .55))


def lod(tile, b):
    """Maquette 2022, aile ouest de 2B813336 remontée : faîte à 23,1 m au LiDAR contre 21,3 dans la maquette."""
    import facades as F

    v, vt, faces, tex = F.lod2(tile, b)
    if b == "2B813042":  # aile ouest : terrasse fausse à 26,9 m, égout à 23,6 m au LiDAR, toit posé par toits_refaits()
        v = np.array(v, "f8")
        v[(v[:, 2] > 26.5) & (v[:, 2] < 27.1) | (v[:, 0] < 60) & (v[:, 2] > 24), 2] = 23.6
    if b == "2B813336":
        v = np.array(v, "f8")
        k = (v[:, 2] > 13.7) & (v[:, 1] > 23) & (v[:, 0] < 100)
        v[k, 2] = 13.7 + (v[k, 2] - 13.7) * 1.237
        for a, c in (((89.3, 36.3), (90.4, 39.6)), ((88.1, 32.9), (87.4, 30.2))):  # faîte long de 10 m au LiDAR contre 3,6 m
            q = np.hypot(*(v[:, :2] - a).T) < .35
            v[q & (v[:, 2] > 22), :2] = c
        # Aile est : égout à 13,5 m et faîte à 19,5 m au LiDAR 2025, contre 14,3 et 18,7 (jour entre mur et toit).
        k = (v[:, 0] > 103.5) & (v[:, 0] < 117.3) & (v[:, 1] > 12) & (v[:, 1] < 32) & (v[:, 2] > 14.1) & (v[:, 2] < 21)
        v[k, 2] = 13.5 + (v[k, 2] - 14.28) * 1.36
    return v, vt, faces, tex


MONUMENTS = {"2B820276"}  # cathédrale : photo de la maquette gardée


def pieces_combles():
    v = np.ones((32, 28, 3), "f4") * lin("#b9b2a6") * .8
    v[6:28, 5:23] = [.55, .56, .56]
    v[8:27, 7:21] = np.linspace(.16, .04, 19)[:, None, None]
    v[8:27, 13:15] = .5
    c = np.ones((24, 16, 3), "f4") * lin("#8f6552")
    c[::4] *= .75
    c[:4] = lin("#a89c8c")
    g = np.ones((24, 48, 3), "f4") * [.62, .60, .57]
    g[:2] = g[-2:] = g[:, ::12] = .3
    return dict(verriere=g, lucarne=v, joue=np.ones((8, 8, 3), "f4") * lin("#8d877c") * .8, chem=c * .85)


def combles(sac, pans, F_):
    """Cheminées sur les faîtes et lucarnes sur les longs pans des maisons lointaines (supposé, usage du quartier)."""
    from shapely.geometry import Polygon, box

    # Verrière du grand toit de 2B813336, coins lus sur la photo 24d08469 (azimut 158, champ 30).
    A, f = math.radians(158), 450 / math.tan(math.radians(15))
    c, e = math.cos(math.radians(3)), math.sin(math.radians(3))
    av, dr, ht = np.array([math.sin(A) * c, math.cos(A) * c, e]), np.array([math.cos(A), -math.sin(A), 0]), np.array([-math.sin(A) * e, -math.cos(A) * e, c])
    O = np.array([56.6, 126.7, 5.0])
    rais = [av * f + dr * (x - 450) + ht * (300 - y) for x, y in ((528, 113), (566, 115), (541, 76), (504, 73))]
    best = None
    for X, nn, *_ in pans.get("2B813336", []):
        if not .3 < nn[2] < .95 or nn @ av > 0:
            continue
        Q = np.array([O + d * ((X[0] - O) @ nn) / (d @ nn) for d in rais])
        if Polygon(X[:, :2]).buffer(.3).contains(Polygon(Q[:, :2]).centroid) and (best is None or math.dist(Q[0], O) < best[0]):
            best = math.dist(Q[0], O), Q + nn * .08
    if best:
        F_.append(("verriere", best[1], np.array([[0, 1], [1, 1], [1, 0], [0, 0]], "f8")))
    print("verrière :", best and round(best[0]))
    n = [0, 0]
    plein = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], "f8")
    for b, L in pans.items():
        r = np.random.default_rng(sum(map(ord, b)))
        z = max(X[:, 2].max() for X, *_ in L)
        for X, nn, h_, nom, dist in L:
            if not .3 < nn[2] < .95 or b in MONUMENTS:
                continue
            v = np.cross(nn, h_)
            v = v * (1 if v[2] > 0 else -1)
            uv = np.c_[X @ h_, X @ v]
            u0, u1, v0, v1 = *(uv.min(0)[0], uv.max(0)[0]), *(uv.min(0)[1], uv.max(0)[1])
            O = X[0] - h_ * uv[0, 0] - v * uv[0, 1]
            hor = np.r_[nn[:2], 0] / math.hypot(*nn[:2])
            i = [k for k in range(len(X)) if min(X[k, 2], X[k - 1, 2]) > z - .3 and math.dist(X[k], X[k - 1]) > 3]
            if i and dist < 420 and b != "2B813336":  # souches à cheval sur le faîte
                a, c = X[i[0]], X[i[0] - 1]
                for t in ((.14, .82) if math.dist(a, c) > 9 else (.2,)):
                    p, e = a + (c - a) * t, (c - a) / math.dist(a, c)
                    f = np.array([-e[1], e[0], 0])
                    l, w, top = r.uniform(.45, .8), .28, r.uniform(1.0, 1.7)
                    q = [p + e * l * x + f * w * y for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    for k in range(4):
                        A, B = q[k], q[(k + 1) % 4]
                        F_.append(("chem", np.array([A - [0, 0, .7], B - [0, 0, .7], B + [0, 0, top], A + [0, 0, top]]), plein))
                    q = [p + e * (l * x + .07 * x) + f * (w + .07) * y + [0, 0, top] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    for k in range(4):  # couronne en saillie
                        F_.append(("joue", np.array([q[k], q[(k + 1) % 4], q[(k + 1) % 4] + [0, 0, .14], q[k] + [0, 0, .14]]), plein))
                    F_.append(("joue", np.array(q) + [0, 0, .14], plein))
                    n[0] += 1
            if b in LOIN or dist > 330 or u1 - u0 < 6 or v1 - v0 < 3.6 or nn[2] < .4:
                continue
            P_ = Polygon(uv).buffer(0)
            m = max(1, int((u1 - u0) / r.uniform(3.6, 5.2)))
            pente = nn[2] / math.hypot(*nn[:2])  # recul horizontal par mètre de hausse
            for k in range(m):
                u, y = u0 + (k + .5) * (u1 - u0) / m, v0 + 1.1
                hh = 1.45
                rec = hh * pente
                if not P_.contains(box(u - .8, y - .1, u + .8, y + math.hypot(hh, rec) + .1)):
                    continue
                p = O + h_ * u + v * y + nn * .02
                H = np.array([0, 0, hh])
                g = h_ if np.cross(h_, H) @ hor > 0 else -h_
                A, B = p - g * .65, p + g * .65
                C, D = B + H, A + H
                bk = -hor * rec
                F_.append(("lucarne", np.array([A, B, C, D]), plein))
                F_.append(("joue", np.array([B, C + bk, C]), plein[:3]))
                F_.append(("joue", np.array([A, D, D + bk]), plein[:3]))
                T = np.array([D + hor * .15 - g * .12, C + hor * .15 + g * .12, C + bk + g * .12, D + bk - g * .12])
                sac.quads(nom, T[None], np.array([[0, 0], [.55, 0], [.55, .5], [0, .5]])[None])
                n[1] += 1
    return n


SOMBRE = .76  # blancs lointains ramenés sous ceux des photos, le ciel blanc du moteur les éclaircit
AUTRES = {"2B813064", "2B813072", "2B813066"}  # lots F1, F2, F3
PRES = {c[:8] for c in MURS}


def maquette(T2, sac, murs):
    """Faces de la maquette 2022 vues de la zone de marche (lancer de rayons), texture réduite."""
    import bpy  # noqa: F401  (fournit mathutils)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    g = P.walls()
    c = np.array([58, 122.0])

    ids = [(r.id, r.tile) for r in g.itertuples() if r.geometry.distance(__import__("shapely").geometry.Point(*c)) < 760]
    V, Q, T_ = [], [], []
    for b, t in ids:
        try:
            v, vt, faces, tex = lod(t, b)
        except KeyError:
            continue
        for f, ft in faces:
            Q.append([len(V) + k for k in range(len(f))])
            V += [tuple(x) for x in v[f]]
            T_.append((b, t, f, ft))
    arbre = BVHTree.FromPolygons(V, Q)
    vus = np.zeros(len(Q), int)
    pts = [(48, 150), (44, 142), (50, 154), (56, 157), (64, 157.5), (52, 146), (47, 136), (53, 135), (56, 127), (59, 120), (61, 114), (63, 108), (65, 102), (66, 96), (67, 92), (62, 122), (69, 92), (58, 130), (45, 142), (41, 150), (57, 127), (61, 117), (50, 152)]
    el = np.radians(np.r_[np.arange(-1, 14, .4), np.arange(14, 50, 1.5)])
    for x, y in pts:
        for a in np.radians(np.arange(0, 360, .3)):
            for e in el:
                h = arbre.ray_cast(Vector((x, y, 4.6)), Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))), 900)
                if h[2] is not None:
                    vus[h[2]] += 1
    print("maquette :", len(Q), "faces,", (vus > 0).sum(), "vues")
    morceaux, F_, gains, tuiles, saillies = {}, [], {}, {}, []
    pied, plats, grand, pans = {}, {}, {}, {}
    for b, t, f, ft in T_:
        X = lod(t, b)[0][f]
        pied[b] = min(pied.get(b, 99), float(X[:, 2].min()))
        n = sum(np.cross(X[k] - X[0], X[k + 1] - X[0]) for k in range(1, len(X) - 1)) / 2
        s = np.linalg.norm(n) + 1e-9
        if n[2] / s > .3:
            q = plats.setdefault(b, [0, 0])
            q[int(n[2] / s < .95)] += s
        elif abs(n[2]) / s < .3 and s > grand.get(b, (0,))[0]:
            grand[b] = (s, ft)
    plats = {b: q[0] > q[1] for b, q in plats.items()}
    styles = {}

    def le_style(b, t):
        if b not in styles:
            _, vt, _, tex = lod(t, b)
            H, W = tex.shape[:2]
            q = np.clip(np.c_[vt[grand[b][1]][:, 0] * W, (1 - vt[grand[b][1]][:, 1]) * H].astype(int), 0, [W - 1, H - 1]) if b in grand else np.zeros((1, 2), int)
            a0, a1 = q.min(0), q.max(0) + 1
            w = tex[a0[1]:a1[1], a0[0]:a1[0]].reshape(-1, 3)
            styles[b] = style(b, np.percentile(w[::max(1, len(w) // 4000)], 65, axis=0), plats.get(b, False), REFAITES.get(b))
        return styles[b]
    for i in np.where(vus > 0)[0]:
        b, t, f, ft = T_[i]
        if b in AUTRES:
            continue
        v, vt, _, tex = lod(t, b)
        X = v[f]
        n = sum(np.cross(X[k] - X[0], X[k + 1] - X[0]) for k in range(1, len(X) - 1))
        s = np.linalg.norm(n) / 2
        if s < .02:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < .5 and any(m.id == b and abs(n[:2] @ m.pl.n) > .6 and np.abs((X[:, :2] - m.pl.a) @ m.pl.n).max() < 1.6 and ((X[:, :2] - m.pl.a) @ m.pl.t).min() > -.4 and ((X[:, :2] - m.pl.a) @ m.pl.t).max() < m.pl.L + .4 for m in murs):
            continue
        if b == "2B813333" and 24 < X[:, 2].min() and X[:, 2].max() < 25.6:
            continue  # faux toit sur la terrasse du dernier niveau
        h_ = np.r_[-n[1], n[0], 0] / max(math.hypot(n[0], n[1]), 1e-6) if math.hypot(n[0], n[1]) > .02 else np.r_[1.0, 0, 0]
        H, W = tex.shape[:2]
        q = np.c_[vt[ft][:, 0] * W, (1 - vt[ft][:, 1]) * H]
        a0, a1 = np.floor(q.min(0)).astype(int) - 1, np.ceil(q.max(0)).astype(int) + 2
        a0, a1 = np.maximum(a0, 0), np.minimum(a1, [W, H])
        a0 = np.maximum(np.minimum(a0, a1 - 2), 0)
        a1 = np.maximum(a1, a0 + 2)
        aire = abs(sum(np.linalg.det([q[k] - q[0], q[k + 1] - q[0]]) for k in range(1, len(q) - 1))) / 2
        dist = np.linalg.norm(X[:, :2].mean(0) - c)
        w8 = tex[a0[1]:a1[1], a0[0]:a1[0]].reshape(-1, 3).astype("f4")
        if b == "2B813336" and X[:, 0].min() > 105 and X[:, 0].max() < 109 and X[:, 1].min() > 28 and X[:, 2].max() < 11:
            continue  # annexe absente des photos aa88d703 et 5289d496
        if b == "2B813387" and (n[2] > .12 or X[:, 2].min() > 14.9):
            continue  # toit pris dans la fiche
        if b == "2B813076" and X[:, 1].max() < 88 and X[:, 0].max() < 93 and X[:, 2].min() > 12.5 and X[:, 2].max() < 16.4 and (n[:2] @ [-.6, .8] > .25 or n[0] < -.3 and X[:, 1].min() > 78.3):
            continue  # étage faux du corps jaune : brisis de toits_refaits()
        if b == "2B813075" and n[2] > .12:
            continue  # pointe fausse à 15,1 m : voir toits_refaits()
        if n[2] >= .3 or (b in TOITS and n[2] > .12):  # toits : tuile ou couverture unie
            med = np.median(w8, 0)
            t = BRISIS[b] if b in BRISIS and n[2] < .62 else TOITS.get(b)
            if not t and n[2] < .95 and (med[2] > 1.10 * med[0] or sum(map(ord, b)) % 4 and not plats.get(b)):
                t = ("tuile_mecanique", ("#6e4c3f", "#8a5a45", "#7d4a38", "#94664e")[sum(map(ord, b)) % 4])
            v = np.cross(n, h_)
            uv = np.c_[X @ h_, X @ v * (-1 if v[2] > 0 else 1)] / 2.8
            nom = f"decor_{t[0]}_{t[1][1:]}" if t else "decor_couverture"
            pans.setdefault(b, []).append((X, n, h_, nom, dist))
            tuiles[nom] = t
            for k in range(1, len(X) - 1):
                sac.add(nom, X[[0, k, k + 1]], uv[[0, k, k + 1]])
            continue
        if abs(n[2]) < .3 and b not in PRES and b not in MONUMENTS:
            u = X @ h_
            z0 = min(pied.get(b, 99), X[:, 2].min())
            w_, hh = u.max() - u.min(), X[:, 2].max() - z0
            if w_ < .05 or hh < .05:
                continue
            px = 18 if dist < 75 else 14 if dist < 130 else 9 if dist < 230 else 5 if dist < 400 else 3
            e = le_style(b, T_[i][1])
            rel = [] if dist < 175 and b not in LOIN else None
            morceaux[f"f{i}"] = SOMBRE * facade_ville(w_, hh, e["coul"], px, np.random.default_rng(int(i)), e, rel)
            if rel is not None and w_ > 1:
                saillies.append((f"f{i}", X, n, h_, u.min(), z0, w_, hh, rel))
            F_.append((f"f{i}", X, np.c_[(u - u.min()) / w_, 1 - (X[:, 2] - z0) / hh]))
            continue
        k = min(1, (12 if dist < 75 else 8 if dist < 130 else 6) / max(math.sqrt(aire / s), .1))
        im = P.linear(cv2.resize(tex[a0[1]:a1[1], a0[0]:a1[0]], None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else tex[a0[1]:a1[1], a0[0]:a1[0]])
        # Textures de la maquette bleutées, sombres à l'ombre : chaque face ramenée à un ton moyen de mur ou de toit.
        q8 = im.reshape(-1, 3)[:: max(1, im.shape[0] * im.shape[1] // 5000)]
        h = np.percentile(q8, 70, axis=0) + .004
        mur = abs(n[2]) < .3
        if s > 8:
            gains[b, mur] = np.clip((.29 if mur else .14) / h.mean(), .7, 3.2) * (h.mean() / h) ** (1.0 if mur else .25)
        im = im * gains.get((b, mur), np.ones(3)).astype("f4")
        g = im.mean(-1, keepdims=True)  # taches bleues et violettes de la maquette : couleur ramenée vers un gris chaud
        im = g * np.array([.93, 1, 1.05], "f4") * .7 + im * .3
        morceaux[f"f{i}"] = im
        F_.append((f"f{i}", X, (q - a0) / (a1 - a0)))
    G_ = combles(sac, pans, F_)
    print("combles :", G_, "| texture lointaine :", sum(m.shape[0] * m.shape[1] for m in morceaux.values()) / 1e6, "Mpx")
    libre = .84 * T2.n ** 2 - T2.pieces_sol.shape[0] * T2.pieces_sol.shape[1]
    e = min(1, math.sqrt(libre / sum((m.shape[0] + 4) * (m.shape[1] + 4) for m in morceaux.values())))
    if e < 1:
        print("réduction des façades lointaines :", round(e, 2))
        morceaux = {k: cv2.resize(m, (max(2, round(m.shape[1] * e)), max(2, round(m.shape[0] * e))), interpolation=cv2.INTER_AREA) for k, m in morceaux.items()}
    morceaux |= pieces_combles()
    autos = garees(arbre, pts)
    morceaux |= {f"t{k}": np.ones((6, 6, 3), "f4") * np.float32(k) for k in {q[1] for q in autos}}
    T2.ranger(morceaux)
    for T, k in autos:
        x, y, w, h = T2.L[f"t{k}"]
        sac.add("decor_auto", T, np.full((len(T) * 3, 2), [(x + w / 2) / T2.n, (y + h / 2) / T2.n]))
    k = sac.ntri()
    for nom, X, n, h_, u0, z0, w_, hh, rel in saillies:
        x, y, w, h = T2.L[nom]
        relief(sac, lambda u, z: ((x + .5 + u / w_ * (w - 1)) / T2.n, (y + .5 + (1 - z / hh) * (h - 1)) / T2.n), X, n, h_, u0, z0, rel, pts)
    print("relief lointain :", len(saillies), "murs,", sac.ntri() - k, "triangles")
    arbres_loin(sac, arbre, pts)
    bordures(sac, arbre, pts)
    for nom, X, q in F_:
        x, y, w, h = T2.L[nom]
        uv = np.c_[x + .5 + q[:, 0] * (w - 1), y + .5 + q[:, 1] * (h - 1)] / T2.n
        for k in range(1, len(X) - 1):
            sac.add("decor_loin", X[[0, k, k + 1]], uv[[0, k, k + 1]])
    return tuiles


def vu(arbre, pts, p, z=4.8):
    """Le point p se voit-il d'un des points de marche, par-dessus rien d'autre que du bâti."""
    from mathutils import Vector

    for x, y in pts:
        d = Vector((p[0] - x, p[1] - y, p[2] - z))
        if arbre.ray_cast(Vector((x, y, z)), d.normalized(), d.length - .6)[2] is None:
            return True
    return False


def sol_z(xy):
    """Hauteur du sol au LiDAR (médiane des 7 points les plus proches)."""
    global _SOL
    from scipy.spatial import cKDTree

    if "_SOL" not in globals():
        g = releve()
        g = g[g[:, 3] == 2][::4]
        _SOL = cKDTree(g[:, :2]), g[:, 2]
    return np.median(_SOL[1][_SOL[0].query(xy, 7)[1]], axis=-1)


def objet(nom, lod_, x, y, cap, z):
    """Modèle léger de la première version, posé : [(triangles, couleur BGR linéaire)]."""
    sys.path.append(str(ROOT / "blender"))
    from krut import furniture

    A = furniture.model(nom, lod_).arrays()
    a = -math.radians(cap)
    R_ = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
    X = A["P"].reshape(-1, 3, 3) @ R_ + [x, y, z]
    c = np.asarray(A["T"], "f4")[:, ::-1].copy()
    c[np.array(A["M"]) == "verre"] = [.05, .045, .04]
    c = np.round(np.clip(c, .012, .8), 2)
    return [(X[(c == k).all(1)], tuple(round(float(v), 2) for v in k)) for k in np.unique(c, axis=0)]


def garees(arbre, pts):
    """Voitures garées relevées au LiDAR et sur photo (data/decor/2026.json), hors de celles du lot véhicules ; lampadaires supposés."""
    b = (ROOT / "build" / "rue" / "vehicules.glb").read_bytes()
    g = json.loads(b[20:20 + int.from_bytes(b[12:16], "little")])
    deja = np.array([(n["translation"][0], -n["translation"][2]) for n in g["nodes"] if "translation" in n] or [(1e6, 1e6)])
    out, n = [], [0, 0]
    for o in json.loads((ROOT / "data" / "decor" / "2026.json").read_text())["objets"]:
        if not o["type"].startswith(("berline26", "citadine26", "mini26", "suv26", "ludo26", "fourgon26", "utilitaire26")):
            continue
        for x, y, cap in o["pts"]:
            d = math.dist((x, y), (58, 122))
            if d > 330 or np.hypot(*(deja - [x, y]).T).min() < 3.2:
                continue
            z = float(sol_z([x, y]))
            if not vu(arbre, pts, (x, y, z + 1.2)):
                continue
            pres = min(math.dist((x, y), q) for q in pts) < 62 and n[0] < 14
            n[0] += pres
            n[1] += not pres
            out += objet(o["type"], 1 if pres else 2, x, y, cap, z)
    print("voitures au loin (près, loin) :", n)
    return out


TEINTE = np.array([.92, 1.02, 1.06], "f4")  # vers le vert des arbres de la place sur 79bfe639 et 01961a0f


def planche_feuilles():
    """Quatre rameaux ramifiés, détourés, à petites feuilles (2 clairs, 2 sombres pour le dedans), d'après les feuilles du lot végétation."""
    import vegetation as V

    F_ = {j: V.feuilles(j, r) for j, r in V.JEUX.items()}
    r, n = np.random.default_rng(3), 512
    c = V.brins("tilleul", F_)[0].astype("f4")
    teintes = cv2.GaussianBlur(c, (0, 0), 2)[::5, ::5][c[::5, ::5, 3] > .9][:, :3]
    teintes = teintes.mean(0) * .62 + teintes * .38
    im = np.zeros((2 * n, 2 * n, 4), "f4")
    for k in range(4):
        t = np.zeros((n, n, 4), "f4")
        L, fin = [], []  # brindilles : du bas au milieu vers le haut, en éventail inégal
        for a in np.linspace(-1.15, 1.15, 7) + r.normal(0, .1, 7):
            o, l = np.array([n / 2, n * .93 - n * .25 * r.random()]), n * r.uniform(.55, .82) * (1 - .25 * abs(a))
            q = [o + l * u * np.array([math.sin(a * (.6 + .4 * u)), -math.cos(a * (.6 + .4 * u))]) for u in np.linspace(0, 1, 9)]
            L.append(np.array(q))
            fin += [(q[i] + r.normal(0, 15, 2), i / 8) for i in range(2, 9) for _ in range(3)]
        for q in L:
            g = np.zeros((n, n), "f4")
            cv2.polylines(g, [np.round(q[:8] * 16).astype(int)], False, 1.0, 3, cv2.LINE_AA, 4)
            t = t * (1 - g[..., None]) + np.concatenate([np.full((n, n, 3), [.045, .06, .075], "f4"), np.ones((n, n, 1), "f4")], -1) * g[..., None]
        r.shuffle(fin)
        fin = np.repeat(np.array([[*o, u] for o, u in fin]), 4, 0)
        for i, (x, y, u) in enumerate(fin):  # feuilles de 5 cm, pointues, teinte tirée du rameau de tilleul
            e, l = r.uniform(0, 6.28), r.uniform(13, 22)
            o = np.clip([x + r.normal(0, 25), y + r.normal(0, 25)], 28, n - 28)
            t_, g_ = np.array([math.cos(e), math.sin(e)]), np.array([-math.sin(e), math.cos(e)]) * l * r.uniform(.25, .5)
            q = np.array([o - t_ * l, o - t_ * l * .3 + g_, o + t_ * l * .35 + g_ * .8, o + t_ * l, o + t_ * l * .35 - g_ * .8, o - t_ * l * .3 - g_])
            coul = teintes[r.integers(len(teintes))] * TEINTE * (.8, .7, .55, .44)[k] * r.uniform(.4, 1.5) * (.75 + .4 * i / len(fin))
            cv2.fillPoly(t, [np.round(q * 16).astype(int)], (*coul.tolist(), 1.0), cv2.LINE_AA, 4)
        plein = t[..., 3] > .5
        t[..., :3] = np.where(plein[..., None], t[..., :3], t[..., :3][plein].mean(0))
        im[(k // 2) * n:(k // 2 + 1) * n, (k % 2) * n:(k % 2 + 1) * n] = t
    a = np.clip(im[..., 3:] * 1.35, 0, 1)
    return np.concatenate([(np.clip(im[..., 2::-1], 0, 1) * 255).astype("u1"), (a * 255).astype("u1")], -1)


def tige(sac, mat, pts, ray, m=6):
    """Branche à m côtés le long de points, rayon par point."""
    t = np.arange(m) * 2 * math.pi / m
    pts = np.array(pts, "f8")
    e = np.gradient(pts, axis=0)
    e /= np.linalg.norm(e, axis=1)[:, None]
    g = np.cross(e, [.31, .95, .08])
    g /= np.linalg.norm(g, axis=1)[:, None]
    w = np.cross(e, g)
    D = np.cos(t)[None, :, None] * g[:, None] + np.sin(t)[None, :, None] * w[:, None]
    X, j = pts[:, None] + D * np.array(ray)[:, None, None], np.roll(np.arange(m), -1)
    for A, B, da, db in zip(X[:-1], X[1:], D[:-1], D[1:]):
        sac.quads(mat, np.stack([A, A[j], B[j], B], 1), np.tile([[0, 1], [.3, 1], [.3, 0], [0, 0]], (m, 1, 1)), np.stack([da, da[j], db[j], db], 1))


# Formes de couronne : masses, rayon d'une masse, étalement, aplatissement, nu du tronc, feuillage serré ou clair.
FORMES = dict(rond=dict(m=18, q=.37, large=1.0, bas=.27, dens=1.0), etale=dict(m=16, q=.34, large=1.15, bas=.34, dens=.9),
              haut=dict(m=15, q=.40, large=.82, bas=.22, dens=.95), leger=dict(m=15, q=.32, large=1.05, bas=.24, dens=.6), buisson=dict(m=6, q=.55, large=1.0, bas=.0, dens=1.0))


def houppier(sac, x, y, z0, z1, R_, r, n, forme="rond", pres=True, mat="feuillage_loin", tronc="decor_tronc"):
    """Arbre lointain : maîtresses branches vers une douzaine de masses inégales, rameaux feuillus sur chaque masse, du ciel entre elles."""
    f = FORMES[forme]
    H = z1 - z0
    nu = min(4.2, f["bas"] * H)
    c, d = np.array([x, y, z0 + (H + nu) / 2]), np.array([R_ * f["large"], R_ * f["large"], (H - nu) / 2])
    cap, ov = r.uniform(0, 6.28), r.uniform(.82, 1.0)
    # Masses : réparties en spirale, décalées et de tailles inégales ; la plus haute touche le sommet relevé.
    m = f["m"]
    h = np.linspace(-.72, .95, m) + r.normal(0, .07, m)
    a = cap + np.arange(m) * 2.4 + r.normal(0, .35, m)
    q = f["q"] * r.uniform(.72, 1.25, m)
    ho = np.sqrt(np.clip(1 - np.clip(h, -.95, .95) ** 2, .05, 1)) * r.uniform(.72, 1.12, m) * np.where(h < -.4, 1.1, 1)
    u = np.stack([np.cos(a) * ho * ov, np.sin(a) * ho, h], 1)
    u = u * np.clip(1 - q, .4, .8)[:, None]
    u[:, 2] += 1 - (u[:, 2] + q * .8).max()
    if forme == "buisson":
        u[:, 2] = r.uniform(-.75, .4, m)
    C = c + u * d
    Q = q[:, None] * d * [1, 1, 1] * [1, 1, .8]
    Q[:, 2] = np.minimum(Q[:, 2], Q[:, 0] * 1.15)
    # Bois.
    if forme != "buisson":
        k = 5 if pres else 3
        pli = r.normal(0, .035 * H, 2)
        T = [np.array([x, y, z0 - .1]), np.array([x + pli[0] * .3, y + pli[1] * .3, z0 + nu]), np.array([x + pli[0], y + pli[1], z0 + nu + .3 * (H - nu)]), np.array([x + pli[0] * .6, y + pli[1] * .6, z0 + nu + .72 * (H - nu)])]
        g = (.013 if forme == "leger" else .017) * H + .04
        tige(sac, tronc, T, [g, g * .8, g * .5, g * .16], 7 if pres else 5)
        for i in np.argsort(C[:, 2])[: m if pres else 5]:
            v = np.clip((C[i, 2] - z0 - nu) / (H - nu) * .62 - .12, 0, .62) / .72
            A = T[1] + (T[2] - T[1]) * min(1, v / .42) if v < .42 else T[2] + (T[3] - T[2]) * (v - .42) / .58
            M_ = (A + C[i]) / 2 + [*r.normal(0, .1 * R_, 2), -.05 * H * r.random()]
            tige(sac, tronc, [A, M_, C[i]], [g * .42, g * .27, g * .13], k)
            for _ in range(3 if pres else 0):
                e = r.normal(size=3) + [0, 0, .5] + 1.2 * u[i]
                tige(sac, tronc, [M_ + (C[i] - M_) * r.random(), C[i] + e / np.linalg.norm(e) * Q[i] * .85], [g * .13, g * .04], 3)
    # Rameaux : tige vers le dehors de la masse, face plutôt tournée vers la zone de marche.
    n = round(n * f["dens"])
    i = r.choice(m, n, p=(q ** 2) / (q ** 2).sum())
    p = r.normal(size=(n, 3)) + .55 * u[i] + [0, 0, .15]
    p /= np.linalg.norm(p, axis=1)[:, None]
    ry = r.uniform(.1, 2.3 if forme == "leger" else 1.4, n) ** .5  # quelques rameaux dépassent la masse
    o = C[i] + p * Q[i] * ry[:, None] * .92
    s = np.clip(.1 * R_, .4, .47) * r.uniform(.7, 1.35, n) * (1 if pres else 1.55)
    oeil = np.array([58, 122, 5.0]) - o
    oeil /= np.linalg.norm(oeil, axis=1)[:, None]
    v = p + r.normal(0, .55, (n, 3)) + [0, 0, -.1]
    v /= np.linalg.norm(v, axis=1)[:, None]
    fa = oeil + r.normal(0, .6, (n, 3))
    t = np.cross(v, fa)
    t /= np.linalg.norm(t, axis=1)[:, None]
    v, t = v * s[:, None], t * s[:, None]
    X = np.stack([o - t - v, o + t - v, o + t + v, o - t + v], 1)
    k = r.integers(2, size=n) + 2 * ((ry + .35 * p[:, 2] + r.normal(0, .15, n)) < .55)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]]) * .49 + .005
    uv = uv[None] + np.stack([k % 2, k // 2], 1)[:, None] * .5
    N = p * .7 + u[i] * .4 + oeil * .25 + [0, 0, .25] + r.normal(0, .42, (n, 3))
    N = np.repeat((N / np.linalg.norm(N, axis=1)[:, None])[:, None], 4, 1)
    sac.quads(mat, X, uv, N)


def sommets():
    """Arbres du LiDAR (points hauts de la végétation) : x, y, sommet, rayon."""
    from scipy.ndimage import maximum_filter

    g = releve()
    g = g[g[:, 3] == 5]
    x0, y0, n = -182, -118, 242
    i, j = ((g[:, 1] - y0) / 2).astype(int), ((g[:, 0] - x0) / 2).astype(int)
    k = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    Z = np.zeros((n, n))
    np.maximum.at(Z, (i[k], j[k]), g[k, 2])
    S = cv2.GaussianBlur(Z.astype("f4"), (0, 0), 1.0)
    out = []
    for i, j in np.argwhere((S == maximum_filter(S, 5)) & (S > 6.5)):
        z = float(Z[max(0, i - 1):i + 2, max(0, j - 1):j + 2].max())
        a = (Z[max(0, i - 3):i + 4, max(0, j - 3):j + 4] > z * .55).mean() * 49 * 4
        out.append((x0 + 2 * j + 1, y0 + 2 * i + 1, z, float(np.clip(math.sqrt(a / math.pi) * .9, 1.5, 5.0))))
    return out


# Devant 2B813042, vus sur 103a4fdc, 302dbcf2, 88c4d257 et e40e0f0d : deux arbres clairs à feuilles fines (hauteurs du LiDAR), buissons au pied du mur.
DEVANT = ((61.2, 185.1, 15.9, 2.7, "leger", 1300), (65.2, 184.7, 17.0, 3.2, "leger", 1600),
          (60.2, 184.9, 4.7, 1.2, "buisson", 170), (61.8, 185.7, 4.4, 1.2, "buisson", 150), (63.5, 186.4, 4.6, 1.2, "buisson", 150), (65.3, 186.2, 5.2, 1.5, "buisson", 220), (67.0, 187.0, 5.6, 1.5, "buisson", 220))


def arbres_loin(sac, arbre, pts):
    n, k0 = 0, sac.ntri()
    for k, (x, y, z, R_) in enumerate(sommets()):
        z0 = float(sol_z([x, y]))
        if z - z0 < 3.5 or DANS_RUE(x, y) or not any(vu(arbre, pts, (x, y, z0 + (z - z0) * f)) for f in (.5, .85)):
            continue
        d = min(math.dist((x, y), q) for q in pts)
        if d < 14:
            continue
        r = np.random.default_rng(k)
        # 53,183 a la couronne ronde et serrée de la photo ; les autres varient.
        forme = "rond" if math.dist((x, y), (53, 183)) < 3 else ("etale", "haut", "rond", "etale")[n % 4]
        houppier(sac, x, y, z0, z, R_ * r.uniform(.86, 1.08), r, round((2350 if d < 32 else 1050 if d < 60 else 480 if d < 120 else 200) * (.4 + R_ / 8)), forme, d < 60)
        n += 1
    for k, (x, y, z, R_, forme, m) in enumerate(DEVANT):
        houppier(sac, x, y, float(sol_z([x, y])), z, R_, np.random.default_rng(100 + k), m, forme)
    print("arbres au loin :", n, "+", len(DEVANT), "devant 2B813042,", sac.ntri() - k0, "triangles")


def pied_3042(sac):
    """Le lot sol s'arrête à 40 cm du pied de certains pans de 2B813042 : bande de sol juste dessous, qui ferme le jour."""
    Q = [(f["a"], f["b"]) for f in immeuble_3042()] + [((63.4, 187.8), (67.2, 190.28))]
    for a, b in Q:
        a, b = np.array(a), np.array(b)
        t = (b - a) / np.linalg.norm(b - a)
        e = np.array([t[1], -t[0]])
        z = float(sol_z((a + b) / 2)) - .02
        P4 = [(*(a - t * .1 - e * .5), z), (*(a - t * .1 + e * 1.5), z), (*(b + t * .1 + e * 1.5), z), (*(b + t * .1 - e * .5), z)]
        P4 = P4 if np.cross(np.subtract(P4[1], P4[0]), np.subtract(P4[2], P4[0]))[2] > 0 else P4[::-1]
        sac.quads("decor_pied", np.array([P4]), np.zeros((1, 4, 2)))


def bordures(sac, arbre, pts):
    """Bordures de granit au-delà du lot sol, au droit des trottoirs peints, et lampadaires (écartement supposé)."""
    from shapely.geometry import Point
    from shapely.ops import unary_union

    W = P.walls()
    c = Point(58, 122)
    bat = unary_union(W[W.geometry.distance(c) < 250].geometry.buffer(0).values).buffer(2.6).simplify(.3)
    n, mats_ = 0, []
    for g in getattr(bat, "geoms", [bat]):
        for l in (g.exterior, *g.interiors):
            q = np.array(l.segmentize(6).coords)
            z = sol_z(q[:, :2])
            for a, b, za, zb in zip(q[:-1], q[1:], z[:-1], z[1:]):
                m, L = (a + b) / 2, math.dist(a, b)
                if L < .3 or -33 < m[0] < 135 and 37 < m[1] < 205 or math.dist(m, (58, 122)) > 225 or not vu(arbre, pts, (*m, (za + zb) / 2 + .3)):
                    continue
                t = (b - a) / L
                e = np.array([t[1], -t[0]])
                if g.contains(Point(m + e * .4)):
                    e = -e
                A, B, h, o = np.r_[a, za], np.r_[b, zb], np.array([0, 0, .1]), np.r_[e, 0]
                Q = [[A + o * .08 - h, B + o * .08 - h, B + o * .08 + h, A + o * .08 + h], [A + o * .08 + h, B + o * .08 + h, B - o * .14 + h, A - o * .14 + h]]
                if np.cross(Q[1][1] - Q[1][0], Q[1][2] - Q[1][0])[2] < 0:
                    Q = [x[::-1] for x in Q]
                sac.quads("decor_bordure", Q, np.zeros((2, 4, 2)))
                n += 1
                p = np.r_[m - e * .5, (za + zb) / 2]
                if math.dist(m, (58, 122)) > 70 and all(math.dist(p, w) > 30 for w in mats_):
                    mats_.append(p)
                    for T, k in objet("mat_1978", 2, *p[:2], math.degrees(math.atan2(*e)), p[2]):
                        sac.add("decor_fer", T, np.zeros((len(T) * 3, 2)))
    print("bordures :", n, "lampadaires :", len(mats_))


def croupe(sac, nom, Q, z, pente, recul=0.0):
    """Toit à croupes sur un plan convexe, coins dans le sens direct : un pan par côté, coupé par les autres."""
    Q = np.array(Q)
    e = np.roll(Q, -1, 0) - Q
    e /= np.linalg.norm(e, axis=1)[:, None]
    m = np.stack([-e[:, 1], e[:, 0]], 1)  # vers l'intérieur
    d = lambda i, p: (p - Q[i]) @ m[i] - recul
    c = Q.mean(0)
    for i in range(len(Q)):
        g = [c + 30 * np.array(k) for k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for f in [lambda p, i=i: d(i, p)] + [lambda p, i=i, j=j: d(j, p) - d(i, p) for j in range(len(Q)) if j != i]:
            o = []
            for a, b in zip(g, g[1:] + g[:1]):
                x, y = f(a), f(b)
                if x >= 0:
                    o.append(a)
                if x * y < 0:
                    o.append(a + (b - a) * x / (x - y))
            g = o
        X = np.array([[*p, z + pente * d(i, p)] for p in g])
        uv = np.c_[X[:, :2] @ e[i], -(X[:, 2] - z) * math.hypot(1, 1 / pente)] / 1.6
        for k in range(1, len(X) - 1):
            sac.add(nom, X[[0, k, k + 1]], uv[[0, k, k + 1]])


def toits_refaits(sac, tuiles):
    """Toits que la maquette 2022 donne faux, repris au LiDAR 2025."""
    def nom(t):
        n = f"decor_{t[0]}_{t[1][1:]}"
        tuiles[n] = t
        return n
    # Terrasson de 2B813075 : deux corps qui se croisent au-dessus du brisis, faîte à 13,5 m.
    t = nom(TOITS["2B813075"])
    for Q in ([(74.2, 95.1), (83.0, 83.9), (89.0, 88.0), (80.4, 98.2)], [(73.1, 94.6), (75.3, 89.5), (77.5, 90.9), (77.0, 96.5)]):
        croupe(sac, t, Q, 10.50, .84, .36)
    # 2B813042 : aile ouest à faîte de 30 m, corps d'angle, tour d'escalier à 32 m, tout en ardoise.
    t = nom(TOITS["2B813042"])
    for Q in ([(46.0, 199.8), (52.2, 188.8), (64.4, 195.6), (58.3, 206.7)], [(50.4, 196.1), (55.4, 187.1), (65.8, 192.9), (60.7, 201.9)]):
        croupe(sac, t, Q, 23.4, .97)
        sac.quads("decor_corniche", np.array([[[*q, 23.4] for q in Q[::-1]]]), np.zeros((1, 4, 2)))  # sous-face : sans elle le ciel passe sous le toit
    T_ = [(62.3, 189.6), (66.2, 191.8), (64.3, 195.2), (60.4, 193.0)]
    croupe(sac, t, T_, 29.6, 1.0)
    for a, b in zip(T_, T_[1:] + T_[:1]):
        w = math.dist(a, b) / 1.6
        sac.quads(t, np.array([[[*a, 23.4], [*b, 23.4], [*b, 29.6], [*a, 29.6]]]), np.array([[[0, 3.9], [w, 3.9], [w, 0], [0, 0]]]))
    # 2B813076 : corps jaune, brisis sombre de 12,3 à 15,2 m derrière un chéneau de zinc, puis pente douce.
    t = nom(TOITS["2B813076"])
    Q = np.array([(81.8, 82.0), (84.7, 78.2), (92.3, 84.2), (89.4, 88.0), (84.4, 84.8)])
    e = np.roll(Q, -1, 0) - Q
    e /= np.linalg.norm(e, axis=1)[:, None]
    m = np.stack([-e[:, 1], e[:, 0]], 1)

    def bord(d):  # polygone rentré de d
        return np.array([np.linalg.solve([m[i - 1], m[i]], [m[i - 1] @ Q[i] + d, m[i] @ Q[i] + d]) for i in range(5)])
    A = [np.c_[bord(d), np.full(5, z)] for d, z in ((-.18, 12.0), (-.18, 12.35), (.1, 12.35), (1.9, 15.2))]
    c = np.r_[A[3][:, :2].mean(0), 15.75]
    for i in range(5):
        k = (i + 1) % 5
        for a, b in zip(A[:2], A[1:3]):
            sac.quads("decor_zinc", np.array([[a[i], a[k], b[k], b[i]]]), np.zeros((1, 4, 2)))
        X = np.array([A[2][i], A[2][k], A[3][k], A[3][i]])
        u = X[:, :2] @ e[i] / 1.6
        sac.quads(t, X[None], np.c_[u, [0, 0, -2.1, -2.1]][None])
        sac.add(t, np.array([A[3][i], A[3][k], c]), np.array([[0, 0], [2, 0], [1, -1.2]]))
    # Corps blanc : toit à deux pentes de chaque côté (faîte 18,8 m au LiDAR 2025) et pignon nord plein, rampant blanc sur 5289d496.
    o, v = np.array([85.75, 78.0]), np.array([.349, -.937])
    w = np.array([-v[1], v[0]])
    P_ = [(0, 15.0), (2.1, 17.3), (5.75, 18.8), (9.4, 17.3), (11.5, 15.0)]
    X = [[np.r_[o + w * d + v * s, z] for d, z in P_] for s in (0, 15.5)]
    for i in range(4):
        h = math.dist(P_[i], P_[i + 1]) / 1.6
        g = [X[1][i], X[0][i], X[0][i + 1], X[1][i + 1]]
        sac.quads(t, np.array([g if np.cross(g[1] - g[0], g[2] - g[0])[2] > 0 else g[::-1]]), np.array([[[0, 0], [9.7, 0], [9.7, -h], [0, -h]]]))
    pied = [np.r_[X[0][k][:2], 12.3] for k in (0, 4)]
    g = [pied[1], pied[0], *X[0]]
    for k in range(1, 6):
        sac.add("decor_corniche", np.array([g[0], g[k], g[k + 1]]), np.zeros((3, 2)))
    # 2B813387 : brisis et terrasson de la fiche (égout à 15 m), la maquette laisse un vide derrière les lucarnes.
    t = nom(("tuile_mecanique", "#7d5346"))
    for f in fiche("2B813387")["mass"]["faces"]:
        X = np.array(f["pts"], "f8")
        n = sum(np.cross(X[k] - X[0], X[k + 1] - X[0]) for k in range(1, len(X) - 1))
        n /= np.linalg.norm(n)
        if n[2] < 0:
            X, n = X[::-1], -n
        h = np.r_[-n[1], n[0], 0] / max(math.hypot(n[0], n[1]), 1e-6) if n[2] < .999 else np.r_[1.0, 0, 0]
        uv = np.c_[X @ h, -(X @ np.cross(n, h))] / 2.8
        for k in range(1, len(X) - 1):
            sac.add("decor_zinc" if f.get("material") == "zinc" else t, X[[0, k, k + 1]], uv[[0, k, k + 1]])


def pignon(m, T, sac):
    """Pignon aveugle de 2B813386 : haut découpé au profil du toit mesuré derrière (LiDAR 2025)."""
    x, y, w, h = T.L[m.cle]
    P_ = [(0, m.z0), (m.pl.L, m.z0), (m.pl.L, 20.4), (5.0, 23.4), (3.6, 25.7), (1.9, 26.9), (.9, 27.65), (0, 27.3)]
    X = np.array([m.pl.p(u, z, 0) for u, z in P_])
    uv = np.array([((x + 1 + u / m.pl.L * (w - 2)) / T.n, (y + 1 + (m.z1 - z) / (m.z1 - m.z0) * (h - 2)) / T.n) for u, z in P_])
    for k in range(1, len(X) - 1):
        sac.add("decor_mur", X[[0, k, k + 1]], uv[[0, k, k + 1]])
    for (u, z), (v, q) in zip(P_[3:], P_[2:]):  # rive de zinc
        A = [m.pl.p(a, b, d) for a, b, d in ((u, z - .12, .07), (v, q - .12, .07), (v, q + .1, .07), (u, z + .1, .07), (v, q + .1, -.3), (u, z + .1, -.3))]
        sac.quads("decor_zinc", np.array([A[:4], [A[3], A[2], A[4], A[5]]]), np.zeros((2, 4, 2)))


def brisis(murs, sac, tuiles):
    """Brisis de tuiles rouges de 2B813075 : la maquette y met un mur droit. Profil d'après la photo et la place des lucarnes."""
    M_ = [next(m for m in murs if m.cle == f"2B813075_0{k}") for k in (4, 5, 0, 1)]
    A = M_[0]
    t = BRISIS[A.id]
    nom = f"decor_{t[0]}_{t[1][1:]}"
    tuiles[nom] = t

    def bord(d, z):  # départ, angles communs, fin
        o = [A.pl.p(0, 0, d)[:2]]
        for m, n in zip(M_[:-1], M_[1:]):
            p, q, a, b = m.pl.p(0, 0, d)[:2], n.pl.p(0, 0, d)[:2], m.pl.t, n.pl.t
            o.append(p + a * np.linalg.det([q - p, b]) / np.linalg.det([a, b]))
        return [np.r_[x, z] for x in (*o, M_[-1].pl.p(M_[-1].pl.L, 0, d)[:2])]
    toits_refaits(sac, tuiles)
    pr = [(.40, 8.44), (-.26, 9.05), (-.60, 10.40)]
    v = 0
    for (d0, z0), (d1, z1) in zip(pr[:-1], pr[1:]):
        P0, P1, h = bord(d0, z0), bord(d1, z1), math.hypot(d1 - d0, z1 - z0)
        for i, m in enumerate(M_):
            X = np.array([P0[i], P0[i + 1], P1[i + 1], P1[i]])
            u = X[:, :2] @ m.pl.t
            sac.quads(nom, X[None], np.c_[u, [-v, -v, -v - h, -v - h]][None] / 1.6)
        v += h
    zc = [bord(d, z) for d, z in ((-.60, 10.40), (-.36, 10.40), (-.36, 10.52))]  # corniche sous le terrasson
    for a, b in zip(zc[:-1], zc[1:]):
        for i in range(len(M_)):
            sac.quads("decor_corniche", np.array([[a[i], a[i + 1], b[i + 1], b[i]]])[:, ::1], np.zeros((1, 4, 2)))


def sol(T2, sac):
    """Sol au-delà du lot sol (x -34..136, y 36..206) : hauteurs du LiDAR puis du pied des maquettes, chaussée et trottoirs unis."""
    from scipy.ndimage import distance_transform_edt
    from shapely import contains_xy
    from shapely.ops import unary_union

    pas, x0, y0, n = 4.0, -170, -106, 114
    A = np.load(WORK / "calage" / "lidar.npy", mmap_mode="r")
    g = np.asarray(A[::3])
    g = g[g[:, 3] == 2]
    H, N = np.zeros((n, n)), np.zeros((n, n))
    i, j = ((g[:, 1] - y0) / pas).round().astype(int), ((g[:, 0] - x0) / pas).round().astype(int)
    np.add.at(H, (i, j), g[:, 2])
    np.add.at(N, (i, j), 1)
    v = N > 3
    H = np.where(v, H / np.maximum(N, 1), 0)
    k = distance_transform_edt(~v, return_distances=False, return_indices=True)
    H = cv2.GaussianBlur(H[tuple(k)].astype("f4"), (0, 0), 1.0)
    px = 2.2
    m = round(pas * (n - 1) * px)
    X, Y = np.meshgrid(x0 + (np.arange(m) + .5) / px, y0 + pas * (n - 1) - (np.arange(m) + .5) / px)
    W = P.walls()
    bat = unary_union(W[W.intersects(__import__("shapely").geometry.box(x0, y0, x0 + 460, y0 + 460))].geometry.buffer(0).values)
    trot = contains_xy(bat.buffer(2.6), X, Y)
    r = np.random.default_rng(1)
    im = np.where(trot[..., None], np.array([.17, .175, .18]), np.array([.098, .10, .103])).astype("f4")
    im = cv2.GaussianBlur(im, (0, 0), .6) * cv2.GaussianBlur(r.normal(1, .22, im.shape[:2]).astype("f4"), (0, 0), .8)[..., None]
    T2.ranger_sol = im
    x, y, w, h = T2.L["sol"]
    uv = lambda a, b: ((x + (a - x0) * px) / T2.n, (y + (y0 + pas * (n - 1) - b) * px) / T2.n)
    T2.im[y:y + h, x:x + w] = im[:h, :w]
    ch = np.argwhere(cv2.erode((~trot).astype("u1"), np.ones((15, 15))))[0]
    T2.im[y + ch[0] - 4:y + ch[0] + 5, x + ch[1] - 4:x + ch[1] + 5] = [.098, .10, .103]
    horizon(T2, sac, x + ch[1] + .5, y + ch[0] + .5)
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = x0 + j * pas, y0 + i * pas
            if -32 <= a and a + pas <= 134 and 38 <= b and b + pas <= 204 or math.dist((a, b), (58, 122)) > 215:
                continue
            q = [(a, b, H[i, j]), (a + pas, b, H[i, j + 1]), (a + pas, b + pas, H[i + 1, j + 1]), (a, b + pas, H[i + 1, j])]
            sac.quads("decor_loin", np.array([q]) - [0, 0, .07], [[uv(*p[:2]) for p in q]])


def horizon(T2, sac, x, y):
    """Couronne plate au-delà du sol détaillé, jusqu'au pied des derniers immeubles."""
    a = np.radians(np.arange(0, 361, 10))
    P0, P1 = ([(58 + r * math.sin(q), 122 + r * math.cos(q), z) for q in a] for r, z in ((205, 2.35), (520, 2.75)))
    X = np.array([[P0[i], P0[i + 1], P1[i + 1], P1[i]][::-1] for i in range(len(a) - 1)])
    dessous = np.array([[(80, 70, 2.75), (90, 70, 2.75), (90, 84, 2.75), (80, 84, 2.75)]])  # creux entre le trottoir et 2B813076
    sac.quads("decor_loin", np.vstack([X, dessous]), np.tile(np.array([x, y]) / T2.n, (len(X) + 1, 4, 1)))


def oriel(m):
    """Trois murs de l'oriel d'angle, d'après le plan de la fiche."""
    o = m.f["oriel"][0]
    pts = [m.pl.h(*p) for p in o["plan"]]
    out = []
    for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        c = Mur.__new__(Mur)
        L = math.dist(p, q)
        z = [(b[2], b[3]) for b in m.baies if b[4]["t"] == "fenetre"]
        w = 1.28 if k == 1 else .72
        s = dict(sash=dict(leaves=2 if k == 1 else 1, rows=1, color="#efeeea"), shutters=dict(kind="roulant", open=1))
        f = dict(key=f"{m.cle}_o{k}", a=list(p), b=list(q), z0=o["z"] + .25, z1=m.f["z1"], bands=[b for b in m.f["bands"] if b["d"] > .03 and b["z"] > 7], cornice=dict(m.f["cornice"], d=.3),
                 openings=[dict(t="fenetre", u=L / 2 + (0 if k == 1 else .12 if k == 0 else -.12), w=w, z=a, h=b - a, **s) for a, b in z])
        c.charger(f["key"], m.id, f)
        out.append(c)
    return out


# Immeubles lointains dont la fiche donne les baies ; murs visibles de la zone de marche seulement.
LOIN = ["2B813336", "2B813337", "2B813342", "2B812805", "2B812807", "2B812809", "2B813387", "2B813386", "2B813272", "2B811561", "2B813053", "2B813071", "2B813076", "2B813075"]
# Murs lointains à texture photo : vues choisies à l'œil, bas du mur caché par les voitures (repeint sous cette hauteur).
PHOTO = {"2B812805_00": (("cc313005", "3b2eb50a", "dbf6b319", "087e795d", "35907086"), 0), "2B812807_01": (("cc313005", "3b2eb50a", "dbf6b319", "087e795d", "2c120ed2"), 0),
         "2B813336_14": (("01350d25", "691f0370", "0fae8e6d", "f4b0748e", "99a7c1f6", "c16c1945"), 3.7), "2B811561_03": (("07ffa3f5", "d28f74e7", "f47ff7e5", "e40e0f0d", "9363ef80"), 0),
         "2B811561_1": (("07ffa3f5", "d28f74e7", "f47ff7e5", "e40e0f0d", "9363ef80"), 0), "2B813273_p": (("5076bbe7", "0fdbeebc", "98aa85aa", "01961a0f"), 5.6)}


def peindre(m, f):
    """Texture d'un mur lointain d'après sa fiche : enduit, zones, bandeaux, encadrements, volets, coulures légères."""
    px, L, z1 = m.px, m.pl.L, m.z1
    r = np.random.default_rng(sum(map(ord, m.cle)))
    h, w = max(4, round((z1 - m.z0) * px)), max(4, round(L * px))
    im = np.ones((h, w, 3), "f4") * lin(f["wall"]["color"])

    def q(a, b, c, e, v):
        a, b, c, e = [round(x * px) for x in (max(a, 0), min(b, L), z1 - min(e, z1), z1 - max(c, m.z0))]
        if b > a and e > c:
            im[c:e, a:b] = v
    for z in f.get("zones", []):
        q(z.get("u", 0), z.get("u", 0) + z.get("w", L), z["z"], z["z"] + z["h"], lin(z["color"]))
    for z in f.get("bands", []):
        q(z.get("u", 0), z.get("u", 0) + z.get("w", L), z["z"], z["z"] + z["h"], lin(z["color"]))
        q(z.get("u", 0), z.get("u", 0) + z.get("w", L), z["z"] - .06, z["z"], lin(z["color"]) * .55)
    for o in f.get("openings", []):
        a, b, c, e = o["u"] - o["w"] / 2, o["u"] + o["w"] / 2, o["z"], o["z"] + o["h"]
        s, v = o.get("surround") or {}, o.get("shutters") or {}
        if s:
            k = s["w"]
            q(a - k, b + k, c - k * .7, e + s.get("top", k), lin(s["color"]))
            q(a - k, b + k, c - k * .7 - .05, c - k * .7, lin(f["wall"]["color"]) * .6)
        if v.get("kind", "").startswith("battants"):
            C, k = lin(v["color"]) * .8, (b - a) / 2
            if ferme(o):
                q(a, b, c, e, C)
                q((a + b) / 2 - .03, (a + b) / 2 + .03, c, e, C * .4)
            else:
                for x in (a - k - .04, b + .04):
                    q(x, x + k, c, e, C)
                    q(x + .08, x + k - .08, c + .1, e - .1, C * .72)
        elif o["t"] not in ("fenetre", "porte_fenetre", "vitrine"):
            q(a, b, c, e, lin("#656a69" if o["t"] == "garage" else "#4a443e"))
            for y in np.arange(c + .2, e, .2) if o["t"] == "garage" else ():  # lames des portes, couchées
                q(a, b, y, y + .055, lin("#474c4d"))
    n = sum(cv2.resize(r.normal(0, a, (max(2, round(h / px / k)), max(2, round(w / px / k)))).astype("f4"), (w, h), interpolation=cv2.INTER_CUBIC) for k, a in ((3, .04), (.6, .025)))
    t = cv2.GaussianBlur(r.normal(0, 1, (1, w)).astype("f4"), (0, 0), 1.2) * .035
    z = (np.arange(h) + .5)[:, None] / h
    return im * (1 + n + t * z - .06 * z ** 3)[..., None].astype("f4") * SOMBRE


def ferme(o):
    v = o.get("shutters") or {}
    return v.get("kind", "").startswith("battants") and (v.get("open") == 0 or (v.get("angles") and max(x or 0 for x in v["angles"]) < 40))


def immeuble_3042():
    """2B813042 n'a pas de fiche : pans de mur au tracé de la maquette, baies et balcons au rythme lu à travers les arbres (dessin approché)."""
    out = []
    for k, (a, b, z1) in enumerate((((46.2, 199.8), (51.4, 190.6), 23.6), ((51.4, 190.6), (53.3, 191.7), 23.6), ((53.3, 191.7), (55.6, 187.4), 23.6), ((55.6, 187.4), (58.0, 188.8), 23.6),
                                    ((58.0, 188.8), (59.6, 185.8), 23.6), ((59.6, 185.8), (63.4, 187.8), 23.6), ((68.0, 189.0), (69.5, 186.6), 23.1), ((69.5, 186.6), (74.6, 189.6), 23.1), ((74.6, 189.6), (75.2, 188.8), 23.1),
                                    ((75.2, 188.8), (81.3, 192.2), 23.1), ((81.3, 192.2), (81.9, 191.4), 23.1), ((81.9, 191.4), (90.1, 195.9), 23.1),
                                    ((90.1, 195.9), (90.7, 195.1), 23.1), ((90.7, 195.1), (94.1, 197.1), 23.1), ((67.2, 190.28), (68.0, 189.0), 23.1))):
        L, r = math.dist(a, b), np.random.default_rng(k)
        O, W = [], []
        m = int(L / 2.95) if L > 3.6 and k != 5 else 0  # pan 5 nu, hors la fente vitrée de droite (88c4d257)
        for j, z in enumerate(np.arange(6.1, z1 - 2.3, 2.85)):
            for i in range(m):
                u = (i + .5) * L / m
                if (i + j) % 2:
                    O.append(dict(t="porte_fenetre", u=u, z=z, w=2.0, h=2.15, recess=.2, sash=dict(leaves=2, color="#c9c9c6"), shutters=dict(kind="roulant", open=float(r.choice([1, 1, .6, .3])))))
                    W.append(dict(u=u - 1.35, w=2.7, z=z - .2, d=1.05, rail="beton", rail_color="#b9aea5", slab_color="#c9bfb5"))
                else:
                    O.append(dict(t="fenetre", u=u, z=z + .9, w=1.5, h=1.25, recess=.2, sash=dict(leaves=2, color="#c9c9c6"), shutters=dict(kind="roulant", open=float(r.choice([1, 1, .5, .02])))))
            if k == 3:  # un balcon par étage dans l'angle, fenêtre au fond à droite (88c4d257, e40e0f0d)
                O.append(dict(t="porte_fenetre", u=L - .85, z=z, w=1.35, h=2.15, recess=.2, sash=dict(leaves=2, color="#8d8a85"), shutters={}))
                W.append(dict(u=L - .9, w=1.7, z=z - .2, d=1.15, rail="beton", rail_color="#b9aea5", slab_color="#c9bfb5"))
            if k == 5:
                O.append(dict(t="fenetre", u=L - .32, z=z - .3, w=.36, h=2.2, recess=.15, sash=dict(leaves=1, color="#c9c9c6"), shutters={}))
        if k == 3:
            O.append(dict(t="vitrine", u=L - .9, z=3.1, w=1.2, h=2.2, recess=.35, sash=dict(leaves=1, color="#6b5240")))
        for i in range(m):
            O.append(dict(t="vitrine", u=(i + .5) * L / m, z=3.0, w=min(3.0, L / m - .5), h=2.2, recess=.25, sash=dict(leaves=2, color="#6d7072")))
        out.append(dict(key=f"2B813042_{k}", a=a, b=b, z0=2.2, z1=z1, wall=dict(color="#e2d8cf"), zones=[dict(z=2.3, h=3.3, color="#85868a", d=0)] if m or k == 3 else [], openings=O, balconies=W))
    return out


def lointains(neuf, im):
    C = np.array([p["c"][:2] for p in P.poses().values()])
    F_ = [(b, dict(f)) for b in LOIN for f in fiche(b)["facades"] if f.get("key") not in MURS] + [("2B813042", f) for f in immeuble_3042()]
    F_.append(("2B813273", dict(key="2B813273_p", a=(-11.1, 170.4), b=(-4.0, 180.2), z0=2.9, z1=12.9, wall=dict(color="#d8d0c2"))))
    # Volumes roses de 2B813337 vus au-dessus des garages : retours nord hors fiche, hauteurs du LiDAR, fenêtres approchées.
    for k, a, b, z1, O in ((1, (79.2, 65.1), (68.5, 62.5), 14.7, [(4.6, 12.6, 1.4, 1.4)]), (2, (77.0, 69.0), (73.1, 68.1), 12.0, [(1.2, 9.55, .85, 1.55), (1.2, 5.95, .85, 2.05), (3.3, 5.95, .9, 2.05)])):
        F_.append(("2B813337", dict(key=f"2B813337_n{k}", a=a, b=b, z0=3.0, z1=z1, wall=dict(color="#c5b0a2"),
                                    bands=[dict(z=z1 - .14, h=.14, color="#8f7b70"), dict(z=5.72, h=.12, color="#8f7b70")] + [dict(z=8.72, h=.8, u=.78, w=.84, color="#7f8d80"), dict(z=8.62, h=.08, u=.72, w=.96, color="#8a7a6c")] * (k == 2),
                                    openings=[dict(t="fenetre", u=u, z=z, w=w, h=h, recess=.12, sash=dict(leaves=1, color="#77787a"), shutters=dict(kind="roulant", open=.02 if z < 6 else 1.0)) for u, z, w, h in O])))
    # Parapet de la terrasse basse derrière les garages et tour d'escalier de 14,7 m : bords lus au LiDAR 2025.
    for k, a, b, z0, z1 in (("t0", (75.17, 72.5), (59.5, 68.6), 5.9, 6.56), ("t1", (74.7, 67.5), (72.3, 66.9), 11.8, 15.0), ("t2", (74.9, 64.9), (74.7, 67.5), 11.8, 15.0), ("t3", (72.3, 66.9), (72.5, 64.0), 11.8, 15.0)):
        F_.append(("2B813337", dict(key=f"2B813337_{k}", a=a, b=b, z0=z0, z1=z1, wall=dict(color="#c5b0a2"), bands=[dict(z=z1 - .14, h=.14, color="#8f7b70")])))
    n, out = {}, []
    for b, f in F_:
        n[b] = n.get(b, -1) + 1
        f["key"] = f.get("key") or f"{b}_{n[b]}"
        if b == "2B813076":  # mur de pignon et corps principal : blancs sur 5289d496 et aa88d703
            f = {**f, "wall": {**f["wall"], "color": {"#a3958f": "#ded8d3", "#ddd6d2": "#ebe7e3"}.get(f["wall"]["color"], f["wall"]["color"])}}
        if b in ("2B813337", "2B813342"):  # rapport au blanc de la maison voisine, lu sur aa88d703
            f = json.loads(json.dumps(f).replace("#c5b0a2", "#c2ab9b").replace("#a39e94", "#88857e"))
        if b == "2B813387":  # brun de la fiche trop foncé à côté des vues 79bfe639 et 103a4fdc
            f = json.loads(json.dumps(f).replace("#97816c", "#b39d89").replace("#9a8876", "#b3a290"))
        a, c = np.array(f["a"], "f8"), np.array(f["b"], "f8")
        L_, plus = float(np.linalg.norm(c - a)), []
        if b == "2B813337" and f["z1"] in (6.56, 9.85, 12.06) and L_ > 2 and f["key"] != "2B813337_05":  # couvertine et lisses des terrasses
            plus = [dict(kind="boite", u=L_ / 2, w=L_ + .1, z=f["z1"] - .05, h=.1, d0=-.3, d=.07, color="#a08c80"), dict(kind="lisses", u=L_ / 2, w=L_, z=f["z1"] + .05, h=.62)]
        if f["key"] == "2B813342_05":  # auvent de zinc des garages
            plus = [dict(kind="boite", u=L_ / 2, w=L_ + .1, z=5.75, h=.2, d=.27, color="#84857f")]
        if f["key"] == "2B813076_02":  # oriel clos de 9 à 12,35 m (aa88d703)
            f["zones"] = [z for z in f["zones"] if z.get("d") != .3]
            f["openings"] = [o for o in f["openings"] if o["t"] != "porte_fenetre"]
            plus = [dict(kind="boite", u=1.55, w=2.95, z=9.0, h=3.35, d=1.05, color="#b3aaa5", baies=[dict(u=.85, w=1.2, z=9.4, h=2.55), dict(u=2.25, w=1.2, z=9.4, h=2.55)])]
        t = (c - a) / np.linalg.norm(c - a)
        d = C - (a + c) / 2
        if ((d @ [t[1], -t[0]]) / np.linalg.norm(d, axis=1) > .12).sum() < 5 and b != "2B813075" or "cour" in f["key"] or "avancee" in f["key"]:
            continue
        m = Mur.__new__(Mur)
        m.px = 40 if b == "2B813075" else 24 if f["key"] in PHOTO else 18
        ouv = [{**o, "shutters": {} if (o.get("shutters") or {}).get("kind", "").startswith("battants") else o.get("shutters")} for o in f.get("openings", []) if not ferme(o)]
        g = {**f, "bands": [], "zones": [z for z in f.get("zones", []) if abs(z.get("d", 0)) >= .1], "openings": [o for o in ouv if o["t"] in ("fenetre", "porte_fenetre", "vitrine")],
             "extras": [{**e, "teinte": "#%02x%02x%02x" % tuple(round(int(e["color"][k:k + 2], 16) * .84) for k in (1, 3, 5))} for e in f.get("extras", []) if e["kind"] == "lucarne" and "baie" in e and isinstance(e["baie"], dict)] + [e for e in f.get("extras", []) if b == "2B813076" and e["kind"] in ("balcon_demi_rond", "colonne", "descente", "lucarne_fronton") and not (f["key"] == "2B813076_27")]}
        g["extras"] = g["extras"] + plus
        m.charger(f["key"], b, g)
        if f["key"] == "2B813336_14":
            m.baies = []  # la photo porte déjà les fenêtres et le soubassement
            m.us, m.zs, m.D, m.trou = np.array([0, m.pl.L]), np.array([m.z0, m.z1]), np.zeros((1, 1)), np.full((1, 1), -1)
        if f["key"] == "2B813336_14":  # second rang de lucarnes, vu sur la photo de v2, absent de la fiche
            m.f["extras"] = [{**e, "d": -.5} for e in m.f["extras"]] + [{**e, "z": 16.9, "h": 1.45, "d": -1.75, "baie": {**e["baie"], "h": 1.0}} for e in m.f["extras"] if e["u"] > 9]
        T_ = peindre(m, f)
        if f["key"] in PHOTO:
            vues, bas = PHOTO[f["key"]]
            c_ = TMP / f"loin_{f['key']}_{m.px}.npy"
            if neuf or not c_.exists():
                q = P.ortho(a, c, m.z0, m.z1, m.px, 7, 0.0, [next(i for i in P.poses() if i.startswith(v)) for v in vues], align=False)[0]
                np.save(c_, q.astype("f2"))
            q = np.load(c_).astype("f4")
            ref = np.percentile(q[: round(len(q) * .8)].reshape(-1, 3), 72, axis=0)
            q = np.minimum(q * (lin(f["wall"]["color"]) * SOMBRE / ref), .72).astype("f4")
            k = round((m.z1 - bas) * m.px) if bas else len(q)
            T_ = T_[:len(q), :q.shape[1]]
            T_[:k] = q[:k]
        im[m.cle] = T_
        out.append(m)
    return out


def briques(murs):
    """Trois panneaux de brique redressés de près (220 px/m), remontés à la teinte de la photo de v2."""
    k = {m.cle[-2:]: m for m in murs if m.id == "2B813333"}
    px, w, h = 220, 3.42, 2.2
    P_ = []
    for c, v, u, z in (("03", "0f5bbabf", .52, 7.55), ("03", "0f5bbabf", .52, 10.42), ("04", "e4cf186d", 6.26, 7.55)):
        i, pl = next(i for i in P.poses() if i.startswith(v)), k[c].pl
        q = P.linear(P.rectify(P.image(i), P.poses()[i], pl.p(u, 0, 0)[:2], pl.p(u + w, 0, 0)[:2], z, z + h, px, 0.0)).astype("f4")
        q = q / cv2.GaussianBlur(q, (0, 0), 130)
        P_.append(np.clip(1 + (q / q.mean((0, 1)) - 1) * 1.35, .25, 2.2) * lin("#ba8d73"))
    im = np.vstack(P_)
    H = len(im)
    place = [(0, i / 3 + 2 / H, 1, 1 / 3 - 4 / H) for i in range(3)]
    for c, u0, u1 in (("03", .45, 4.0), ("04", 6.2, 9.72)):
        zs = [(7.45, 9.83), (10.35, 12.66), (13.18, 15.56), (16.08, 18.39), (18.91, 21.31), (21.83, 24.18), (5.64, 6.95)]
        k[c].briques = [dict(t="brique", u=(u0 + u1) / 2, w=u1 - u0, z=a, h=b - a, recess=.015, place=place[(i + (c == "04")) % 3], sens=i % 4 < 2, part=min(1, (b - a) / 2.36)) for i, (a, b) in enumerate(zs)]
    return im


def detourer(path):
    """Feuillages en découpe franche (alphaMode MASK), que l'écrivain commun ne sait pas noter."""
    b = path.read_bytes()
    n = int.from_bytes(b[12:16], "little")
    g = json.loads(b[20:20 + n])
    for m in g["materials"]:
        if m["name"].startswith("feuillage_"):
            m |= dict(alphaMode="MASK", alphaCutoff=.5)
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    r = b[20 + n:]
    path.write_bytes(b[:8] + (20 + len(j) + len(r)).to_bytes(4, "little") + len(j).to_bytes(4, "little") + b"JSON" + j + r)


def construire(neuf):
    TMP.mkdir(parents=True, exist_ok=True)
    murs = [Mur(c) for c in MURS]
    k = next(i for i, m in enumerate(murs) if m.cle == "2B812808_03")
    murs += oriel(murs[k])
    T, T2, sac = Toile(), Toile(), Sac()
    im = {}
    for m in murs:
        o = m.ortho(neuf)
        if "_o" in m.cle:
            o = lisser(o)
            q = o[round((m.z1 - 10.6) * PX):round((m.z1 - 9.7) * PX), round(.3 * PX):-round(.3 * PX)]
            im[m.cle] = o * (lin("#cdc1ab") / np.median(q.reshape(-1, 3), 0)).astype("f4")
        else:
            im[m.cle] = preparer(m, o)
            stores(m)
        for i, b in enumerate(m.f.get("balconies", [])):
            if b["rail"] == "beton" and m.id == "2B812800":
                f = TMP / f"{m.cle}b{i}.npy"
                if neuf or not f.exists():
                    q, *_ = P.ortho(m.pl.h(b["u"]), m.pl.h(b["u"] + b["w"]), b["z"] - .1, b["z"] + 1.28, PX, 4, -b["d"], align=False)
                    np.save(f, q.astype("f2"))
                q = np.load(f).astype("f4")
                im[f"{m.cle}b{i}"] = q * (lin("#d3c7b9") / np.median(q[25:75].reshape(-1, 3), 0)).astype("f4")
    # Volet roulant : lames de 5 cm.
    l = np.where((np.arange(180) / PX / .05) % 1 < .22, .72, 1.0)[:, None, None]
    im["lames"] = (lin("#d9d7d2") * l * np.ones((180, 60, 1))).astype("f4")
    T.coul = {}
    brique = briques(murs)
    neufs, suite = attique(murs, im, T, sac)
    murs += neufs + lointains(neuf, im)
    im["pastilles"] = np.full((96, 400, 3), .5, "f4")
    T.ranger(im)

    def uni(c):
        if c not in T.coul:
            n = len(T.coul)
            x, y = T.L["pastilles"][:2]
            x, y = x + 4 + 12 * (n % 33), y + 4 + 12 * (n // 33)
            T.im[y - 4:y + 8, x - 4:x + 8] = lin(c)
            T.coul[c] = ((x + 2) / T.n, (y + 2) / T.n)
        return lambda *a: T.coul[c]
    T.uni = uni
    for m in murs:
        pignon(m, T, sac) if m.cle == "2B813386_pignon" else batir(m, T, sac)
    suite()
    # Dessous et dessus de l'oriel.
    m = murs[k]
    o = m.f["oriel"][0]
    X = np.array([m.pl.p(u, o["z"], d) for u, d in o["plan"]])
    for a, b in ((0, 1), (0, 2)):
        t = [0, 1 + a, 2 + a]
        sac.add("decor_peint", X[t], np.array([uni("#a99d88")()] * 3)) if np.cross(X[t[1]] - X[t[0]], X[t[2]] - X[t[0]])[2] < 0 else sac.add("decor_peint", X[t[::-1]], np.array([uni("#a99d88")()] * 3))
    T2.pieces_sol = np.zeros((round(4 * 113 * 2.2),) * 2 + (3,), "f4")
    r0 = T2.ranger
    T2.ranger = lambda q: r0({**q, "sol": T2.pieces_sol})
    tuiles = maquette(T2, sac, murs)
    brisis(murs, sac, tuiles)
    sol(T2, sac)
    pied_3042(sac)
    im = np.clip(T.im, 0, .85)
    cv2.imwrite(str(TMP / "atlas.png"), P.srgb(im))
    cv2.imwrite(str(TMP / "loin.png"), P.srgb(np.clip(T2.im, 0, .85)))
    M = {"decor_mur": dict(base=dict(img="mur"), rough=.88), "decor_peint": dict(base=dict(img="mur"), rough=.55), "decor_loin": dict(base=dict(img="loin"), rough=.9),
         "decor_fer": dict(color=(.05, .056, .055), rough=.5), "decor_toile": dict(base=dict(img="mur"), rough=1.0), "decor_brique": dict(base=dict(img="brique"), rough=.92), "decor_zinc": dict(color=(.27, .29, .305), rough=.45, metal=.3), "verre_decor": dict(color=(.03, .035, .04), rough=.05), "verre_decor_voile": dict(color=(.22, .22, .215), rough=.05)}
    M["decor_auto"] = dict(base=dict(img="loin"), rough=.35)
    M["decor_bordure"] = dict(color=(.30, .295, .28), rough=.85)
    M["decor_pied"] = dict(color=(.19, .185, .175), rough=.95)
    M["decor_tronc"] = dict(color=(.075, .06, .048), rough=.95)
    M["feuillage_loin"] = dict(base=dict(img="feuillage_loin"), rough=.95, deux=True)
    M["decor_corniche"] = dict(color=(.55, .49, .42), rough=.7)
    ims = dict(brique=jpg(P.srgb(np.clip(brique, 0, .9)), 92))
    for nom, t in tuiles.items():
        if not t:
            M[nom] = dict(color=(.135, .135, .137), rough=.7)
            continue
        if t[0] not in ims:
            ims[t[0]] = jpg(cv2.resize(cv2.imread(str(TEX / f"{t[0]}_albedo.jpg")), (512, 512), interpolation=cv2.INTER_AREA))
        moy = P.linear(cv2.imread(str(TEX / f"{t[0]}_albedo.jpg"))[::8, ::8]).reshape(-1, 3).mean(0)
        M[nom] = dict(base=dict(img=t[0]), rough=.9, color=tuple(np.clip(lin(t[1]) / moy * .58, 0, 1)[::-1].round(3).tolist()))
    ims |= dict(mur=jpg(P.srgb(im), 92), loin=jpg(P.srgb(np.clip(T2.im, 0, .85)), 92))
    rue = TMP / "decor_rue.glb"  # sans la vue du ciel : sert à savoir ce que la rue montre déjà
    ims["feuillage_loin"] = cv2.imencode(".png", planche_feuilles(), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()
    ecrire(rue, sac, M, ims, "decor")
    detourer(rue)
    print("rue :", sac.ntri(), "triangles", round(rue.stat().st_size / 1e6, 2), "Mo")
    ciel(sac, M, ims, [rue, *(OUT.parent / f"{k}.glb" for k in ("f1", "f2", "f3", "sol"))])
    ecrire(OUT, sac, M, ims, "decor")
    detourer(OUT)
    print(OUT, sac.ntri(), "triangles", round(OUT.stat().st_size / 1e6, 2), "Mo", {k: sum(len(a[0]) for a in v) for k, v in sac.g.items()}, len(sac.vitres), "vitres")


# ---------------------------------------------------------------- vue du ciel

def lire(p):
    """Triangles d'un GLB du lot, sans feuillage ni matière `ciel_*` : (matières, triangles)."""
    import json
    import struct

    b = Path(p).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g, bn = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        d, c = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2", 5122: "<i2", 5121: "u1", 5120: "i1"}[a["componentType"]]), {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        o, w = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", d.itemsize * c)
        r = np.lib.stride_tricks.as_strided(np.frombuffer(bn, "u1", w * (a["count"] - 1) + d.itemsize * c, o), (a["count"], d.itemsize * c), (w, 1)).copy()
        return r.view(d).reshape(-1, c)
    N_, X_ = [], []

    def noeud(i, M):
        from scipy.spatial.transform import Rotation

        q, m = g["nodes"][i], np.eye(4)
        if "matrix" in q:
            m = np.array(q["matrix"]).reshape(4, 4).T
        else:
            m[:3, :3] = Rotation.from_quat(q.get("rotation", [0, 0, 0, 1])).as_matrix() * np.array(q.get("scale", [1, 1, 1]))
            m[:3, 3] = q.get("translation", [0, 0, 0])
        M = M @ m
        for r in g["meshes"][q["mesh"]]["primitives"] if "mesh" in q else []:
            nom = g["materials"][r["material"]]["name"]
            if nom.startswith(("feuillage", "ciel_")):
                continue
            X = acc(r["attributes"]["POSITION"]).astype("f8") @ M[:3, :3].T + M[:3, 3]
            f = acc(r["indices"]).reshape(-1, 3).astype(int) if "indices" in r else np.arange(len(X)).reshape(-1, 3)
            X_.append(np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1)[f])
            N_.extend([nom] * len(f))
        for c in q.get("children", []):
            noeud(c, M)
    for i in g["scenes"][0]["nodes"]:
        noeud(i, np.eye(4))
    return np.array(N_), np.concatenate(X_)


class Deja:
    """Ce que la rue montre déjà : dit si un point d'une face est couvert par une face de même sens, à 1,3 m près."""

    def __init__(self, glbs):
        import bpy  # noqa: F401
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        self.V = Vector
        X = np.concatenate([lire(p)[1] for p in glbs])
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        L = np.linalg.norm(n, axis=1)
        X, self.n = X[L > 1e-7], (n / np.maximum(L, 1e-12)[:, None])[L > 1e-7]
        self.a = BVHTree.FromPolygons(X.reshape(-1, 3).tolist(), np.arange(len(X) * 3).reshape(-1, 3).tolist())

    def part(self, T, n, e=1.3):
        """T : triangles d'une face plane de normale n."""
        r = np.random.default_rng(1)
        s = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        k = int(np.clip(s.sum() * .6, 6, 40))
        q = np.einsum("ij,ijk->ik", r.dirichlet((1, 1, 1), k), T[r.choice(len(T), k, p=s / s.sum())])
        o = 0
        for p in q:
            d = 2 * e
            c = p + n * e
            for _ in range(4):  # passe les faces de dos
                h = self.a.ray_cast(self.V(c), self.V(-n), d)
                if h[2] is None:
                    break
                if self.n[h[2]] @ n > .7:
                    o += 1
                    break
                d -= h[3] + .01
                c = c - n * (h[3] + .01)
                if d <= 0:
                    break
        return o / k

    def sol(self, x, y, z):
        h = self.a.ray_cast(self.V((x, y, z + 1.2)), self.V((0, 0, -1)), 3)
        return h[0][2] if h[2] is not None else None


ORTHO = TMP / "ciel"
CENTRE, PRES_, LOIN_ = np.array([60.0, 122.0]), 280.0, 2600.0


def ortho():
    """Photographie aérienne actuelle (BD ORTHO, IGN) : 560 m autour de la rue, et 5,2 km pour l'horizon."""
    import subprocess

    ORTHO.mkdir(parents=True, exist_ok=True)
    for nom, r, n in (("pres", PRES_, 3500), ("loin", LOIN_, 2600)):
        f = ORTHO / f"{nom}.jpg"
        if not f.exists():
            x, y = 2050700 + CENTRE[0], 7275100 + CENTRE[1]
            subprocess.run(["curl", "-sf", "-m", "180", "-o", str(f), "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=HR.ORTHOIMAGERY.ORTHOPHOTOS&STYLES=&CRS=EPSG:3948"
                            f"&BBOX={x - r},{y - r},{x + r},{y + r}&WIDTH={n}&HEIGHT={n}&FORMAT=image/jpeg"], check=True)
    I = []
    for k in ("pres", "loin"):
        i = (P.linear(cv2.imread(str(ORTHO / f"{k}.jpg"))) * [.80, .96, 1.10]).astype("f4")  # voile bleu ôté
        v = np.clip(i[..., 1:2] / (i[..., 2:] + .004) - 1.12, 0, .3) / .3  # feuillages : le vert canard redevient vert olive
        I.append(P.srgb(np.clip(i * (1 + v * [-.55, -.08, .35]), 0, 1)))
    return I


def releve():
    """Sol (2) et végétation haute (5) du LiDAR 2025 dans les 235 m : x, y, z, classe."""
    f = ORTHO / "lidar.npy"
    if not f.exists():
        from lidar import read_window

        q = read_window(-180, -115, 296, 360, (2, 5), 7)
        np.save(f, np.c_[q["x"], q["y"], q["z"], q["cls"]].astype("f4"))
    return np.load(f)


def terrain(pas, x0, y0, n):
    """Hauteur du sol (LiDAR), grille lissée [ligne y, colonne x]."""
    from scipy.ndimage import distance_transform_edt

    g = releve()
    g = g[g[:, 3] == 2]
    i, j = ((g[:, 1] - y0) / pas).round().astype(int), ((g[:, 0] - x0) / pas).round().astype(int)
    k = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    H, C = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(H, (i[k], j[k]), g[k, 2])
    np.add.at(C, (i[k], j[k]), 1)
    v = C > 3
    H = np.where(v, H / np.maximum(C, 1), 0)[tuple(distance_transform_edt(~v, return_distances=False, return_indices=True))]
    return cv2.GaussianBlur(H.astype("f4"), (0, 0), .8)


def sol_ciel(deja, add):
    """Sol des cours et des rues autour du lot sol : au-dessus du sol lointain, sous le sol de la rue. add(quadrilatère)."""
    for pas, x0, y0, n, creux in ((4.0, -40, 30, 47, None), (12.0, -220, -160, 49, (-40, 32, 140, 212))):
        H = terrain(pas, x0, y0, n)
        Z = np.zeros((n, n))
        lot, dessus = np.zeros((n, n), bool), np.zeros((n, n), bool)
        for i in range(n):
            for j in range(n):
                x, y = x0 + j * pas, y0 + i * pas
                h = [deja.sol(x + a, y + b, H[i, j]) for a in (-.4 * pas, 0, .4 * pas) for b in (-.4 * pas, 0, .4 * pas)]
                v = [q for q in h if q is not None]
                lot[i, j] = len(v) == 9 and -34 < x < 136 and 36 < y < 206
                Z[i, j] = min(v) - .3 if lot[i, j] else max([H[i, j], *v]) + .16
                # hors de la zone de marche, la photo aérienne remplace le sol nu du lot : posée juste dessus
                if lot[i, j] and not (32 <= x <= 88 and 82 <= y <= 166):
                    lot[i, j], Z[i, j] = False, max(v) + .05
                    dessus[i, j] = True
        W = np.where(lot, Z, 99)
        W = -cv2.dilate(-W.astype("f4"), np.ones((3, 3)))  # sous les murs de la rue : au niveau bas du voisin
        Z = np.where(~lot & ~dessus & (W < 90), W, Z)
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = x0 + j * pas, y0 + i * pas
                if creux and creux[0] <= a and a + pas <= creux[2] and creux[1] <= b and b + pas <= creux[3] or lot[i:i + 2, j:j + 2].all():
                    continue
                add([(a, b, Z[i, j]), (a + pas, b, Z[i, j + 1]), (a + pas, b + pas, Z[i + 1, j + 1]), (a, b + pas, Z[i + 1, j])])


def ciel(sac, M, ims, glbs, cote=3584):
    """Vue du ciel : toits, murs arrière, cours, arbres et ville au loin, dans des matières `ciel_*` que la rue n'affiche pas."""
    import facades as F
    from shapely.geometry import Point

    D = Deja(glbs)
    O1, O2 = ortho()
    lin1 = P.linear(O1)
    g = P.walls()
    c = np.array([58, 122.0])
    px1 = len(O1) / (2 * PRES_)
    uv1 = lambda q: np.c_[(q[:, 0] - CENTRE[0] + PRES_), (CENTRE[1] + PRES_ - q[:, 1])] / (2 * PRES_)
    uv2 = lambda q: np.c_[(q[:, 0] - CENTRE[0] + LOIN_), (CENTRE[1] + LOIN_ - q[:, 1])] / (2 * LOIN_)
    im, F_, laisse = {}, [], 0
    for r in g[(g.geometry.distance(Point(*c)) < 232) | g.id.isin(MONUMENTS)].itertuples():
        try:
            v, vt, faces, tex = lod(r.tile, r.id)
        except KeyError:
            continue
        H, W = tex.shape[:2]
        # ton des toits : celui de la photo aérienne sur l'emprise
        m = np.zeros(O1.shape[:2], "u1")
        for q in getattr(r.geometry, "geoms", [r.geometry]):
            cv2.fillPoly(m, [np.round(uv1(np.array(q.exterior.coords)[:, :2]) * len(O1)).astype("i4")], 1)
        ton = lin1[m > 0].mean(0) if m.any() else np.full(3, .15)
        for k, (f, ft) in enumerate(faces):
            X = v[f]
            n = sum(np.cross(X[i] - X[0], X[i + 1] - X[0]) for i in range(1, len(X) - 1))
            s = np.linalg.norm(n) / 2
            if s < .08:
                continue
            n = n / (2 * s)
            if n[2] < -.5:
                continue
            T = X[[[0, i, i + 1] for i in range(1, len(X) - 1)]]
            w = D.part(T, n)
            if w > .88:
                laisse += 1
                continue
            if w > .04:  # en partie déjà montrée : en retrait, pour ne pas la traverser
                X = X - n * .35 - [0, 0, .12 if n[2] < .5 else .1]
            q = np.c_[vt[ft][:, 0] * W, (1 - vt[ft][:, 1]) * H]
            a0, a1 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0), np.minimum(np.ceil(q.max(0)).astype(int) + 2, [W, H])
            if (a1 - a0).min() < 2:
                a0, a1 = np.array([0, 0]), np.array([2, 2])
                q = np.ones_like(q)
            t = tex[a0[1]:a1[1], a0[0]:a1[0]]
            aire = abs(sum(np.linalg.det([q[i] - q[0], q[i + 1] - q[0]]) for i in range(1, len(q) - 1))) / 2
            d = np.linalg.norm(X[:, :2].mean(0) - c)
            z = min(1, (8 if d < 110 else 6 if d < 170 else 5 if d < 300 else 3) * (1.25 if n[2] > .3 else .6) / max(math.sqrt(aire / s), .1))
            if z < 1:
                t = cv2.resize(t, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
            t = P.linear(t).astype("f4")
            h = t.reshape(-1, 3).mean(0) + .004
            if n[2] > .3:
                G = .8 * (ton / h) + .2 * (ton.mean() / h.mean())
                t = t * G * min(1, .3 / ton.mean())
            else:
                h = np.percentile(t.reshape(-1, 3)[::3], 70, axis=0) + .004
                l = t.mean(-1, keepdims=True)
                t = (l * [.86, .98, 1.06] * .6 + t * .4) * np.clip(.26 / h.mean(), .7, 2.6)
            if n[2] < .3 and s < (.25 if d < 90 else .9):  # ressauts trop petits pour la vue du ciel
                continue
            nom = f"{r.id}_{k}"
            im[nom] = np.maximum(t, 0).astype("f4")
            F_.append((nom, "ciel_toit" if n[2] > .3 else "ciel_mur", X, (q - a0) / (a1 - a0)))
    # façades simples de la ville au loin : 6 teintes, 12 travées, 8 niveaux
    r = np.random.default_rng(4)
    for i, t in enumerate(("#c9c0b0", "#b7a68c", "#c4b3a2", "#a89a8b", "#bfc0bb", "#b08d78")):
        e = np.ones((96, 144, 3), "f4") * lin(t) * .8
        for a in range(8):
            for b in range(12):
                e[4 + 12 * a:11 + 12 * a, 4 + 12 * b:9 + 12 * b] = lin("#4b4f52") * r.uniform(.6, 1.4)
        im[f"ville{i}"] = e
    for i, t in enumerate(("#5d6236", "#6f6a35", "#7c6a34")):  # feuillage d'octobre
        e = np.clip(cv2.GaussianBlur(r.normal(1, 1.3, (64, 64, 1)).astype("f4"), (0, 0), 1.1), .25, 2.2)
        im[f"feuil{i}"] = (e[..., None] * lin(t) * .75).astype("f4")
    print("ciel :", len(F_), "faces,", laisse, "déjà montrées,", round(sum(m.shape[0] * m.shape[1] for m in im.values()) / 1e6, 2), "Mpx")
    z = min(1, math.sqrt(.62 * cote ** 2 / sum((m.shape[0] + 4) * (m.shape[1] + 4) for m in im.values())))
    im = {k: m if k[:5] in ("ville", "feuil") else cv2.resize(m, (max(2, round(m.shape[1] * z)), max(2, round(m.shape[0] * z))), interpolation=cv2.INTER_AREA) for k, m in im.items()}
    print("réduction", round(z, 2))
    A = Toile(cote)
    A.ranger(im)
    for nom, mat, X, q in F_:
        x, y, w, h = A.L[nom]
        uv = np.c_[x + .5 + q[:, 0] * (w - 1), y + .5 + q[:, 1] * (h - 1)] / A.n
        for k in range(1, len(X) - 1):
            sac.add(mat, X[[0, k, k + 1]], uv[[0, k, k + 1]])
    # ville au-delà : emprises simplifiées, murs droits, dessus à la photo aérienne
    import mapbox_earcut as E

    d = g.geometry.distance(Point(*c))
    for r_ in g[(d >= 232) & (d < 760) & ~g.id.isin(MONUMENTS)].itertuples():  # la cathédrale garde sa vraie forme, plus haut
        for q in getattr(r_.geometry, "geoms", [r_.geometry]):
            q = __import__("shapely").geometry.polygon.orient(q.buffer(0).simplify(1.5) if q.is_valid else q.convex_hull)
            if q.geom_type != "Polygon" or q.area < 45:
                continue
            p = np.array(q.exterior.coords)[:-1, :2]
            haut = r_.zmax - min(4.5, .3 * (r_.zmax - 3)) * (r_.zmax < 60)
            sac.add("ciel_loin", *(lambda T: (np.c_[T, np.full(len(T), haut)], uv2(T)))(p[E.triangulate_float64(p, np.uint32([len(p)]))][:].reshape(-1, 2)))
            x, y, w, h = A.L[f"ville{sum(map(ord, r_.id)) % 6}"]
            for a, b in zip(p, np.roll(p, -1, 0)):
                L = math.dist(a, b)
                if L < 2:
                    continue
                m, e = min(12, max(1, round(L / 3))), min(8, max(1, round((haut - 2.5) / 3)))
                u0, u1, v0, v1 = (x + .5) / A.n, (x + 12 * m - .5) / A.n, (y + .5) / A.n, (y + 12 * e - .5) / A.n
                sac.quads("ciel_mur", [[(*a, 1.5), (*b, 1.5), (*b, haut), (*a, haut)]], [[(u0, v1), (u1, v1), (u1, v0), (u0, v0)]])
    # sol
    sol_ciel(D, lambda q: sac.quads("ciel_sol", [q], uv1(np.array(q))[None]))
    a = np.radians(np.arange(0, 360, 15))
    lim = [274, 520, 1100, 2590]
    for i, (r0, r1) in enumerate(zip(lim[:-1], lim[1:])):
        for k in range(24):
            b0, b1 = a[k], a[k] + math.radians(15)
            q = np.array([(58 + s * math.sin(t), 122 + s * math.cos(t), 2.3 if s < 300 else 2.0 + .85 * (s == 520)) for s, t in ((r1, b0), (r1, b1), (r0, b1), (r0, b0))][::-1])
            sac.quads("ciel_loin", [q if np.cross(q[1] - q[0], q[2] - q[0])[2] > 0 else q[::-1]], [uv2(q if np.cross(q[1] - q[0], q[2] - q[0])[2] > 0 else q[::-1])])
    # coins du sol proche hors du premier anneau, puis plaine jusqu'à l'horizon (teinte du bord de la photo)
    t = uv2(CENTRE[None] + [1500, -2450])[0]
    for k in range(24):
        q = np.array([(58 + s * math.sin(b), 122 + s * math.cos(b), 1.9) for s, b in ((2580, a[k]), (2580, a[k] + math.radians(15)), (30000, a[k] + math.radians(15)), (30000, a[k]))])
        sac.quads("ciel_loin", [q if np.cross(q[1] - q[0], q[2] - q[0])[2] > 0 else q[::-1]], [np.tile(t, (4, 1))])
    houppiers(sac, A)
    f = lambda i, n, q: cv2.imencode(".jpg", cv2.resize(i, (n, n), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
    lig = max(y + h for x, y, w, h in A.L.values())
    assert lig <= A.n
    ims |= {"ciel_ville": jpg(P.srgb(np.clip(A.im, 0, .85)), 74), "ciel_photo": f(O1, 2400, 74), "ciel_plaine": f(O2, 1500, 68)}
    M |= {"ciel_toit": dict(base=dict(img="ciel_ville"), rough=.95), "ciel_mur": dict(base=dict(img="ciel_ville"), rough=.95), "ciel_sol": dict(base=dict(img="ciel_photo"), rough=1.0, color=(.8,) * 3),
          "ciel_arbre": dict(base=dict(img="ciel_ville"), rough=1.0), "ciel_loin": dict(base=dict(img="ciel_plaine"), rough=1.0, color=(.8,) * 3)}
    print("ciel :", {k: sum(len(a[0]) for a in v) for k, v in sac.g.items() if k.startswith("ciel_")}, {k: round(len(v) / 1e6, 2) for k, v in ims.items() if k.startswith("ciel_")}, "Mo")


def houppiers(sac, A):
    """Arbres des cours et des rues : volumes ronds posés sur les sommets de végétation du LiDAR."""
    from scipy.ndimage import maximum_filter

    g = releve()
    g = g[g[:, 3] == 5]
    x0, y0, n = -175, -110, 235
    i, j = ((g[:, 1] - y0) / 2).astype(int), ((g[:, 0] - x0) / 2).astype(int)
    k = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    Z = np.zeros((n, n))
    np.maximum.at(Z, (i[k], j[k]), g[k, 2])
    S = cv2.GaussianBlur(Z.astype("f4"), (0, 0), 1.0)
    pic = np.argwhere((S == maximum_filter(S, 5)) & (S > 7.5))
    r, N = np.random.default_rng(9), 0
    for i, j in sorted(map(tuple, pic), key=lambda p: -S[p]):
        x, y, z = x0 + 2 * j + 1, y0 + 2 * i + 1, float(Z[i, j])
        if -34 < x < 136 and 36 < y < 206 and DANS_RUE(x, y) or math.dist((x, y), (58, 122)) > 230:
            continue
        a = (Z[max(0, i - 3):i + 4, max(0, j - 3):j + 4] > z * .55).mean() * 49 * 4
        R = float(np.clip(math.sqrt(a / math.pi) * .95, 1.8, 5.5))
        h = min(z - 3.5, 2.1 * R)
        m = 7
        t = np.arange(m) * 2 * math.pi / m + r.uniform(0, 6)
        an = [np.array([(x + math.sin(q) * R * f * w, y + math.cos(q) * R * f * w, z - h * e) for q, w in zip(t, r.uniform(.82, 1.15, m))]) for f, e in ((.55, .10), (1.0, .48), (.62, .97))]
        top = np.array([x, y, z])
        a, b, w, _ = A.L[f"feuil{r.integers(3)}"]
        uv = lambda q: np.c_[a + 2 + (w - 4) * np.clip(.5 + (q[:, 0] - x + .4 * (q[:, 2] - z)) / 14, 0, 1), b + 2 + (w - 4) * np.clip(.5 + (q[:, 1] - y + .4 * (q[:, 2] - z)) / 14, 0, 1)] / A.n
        for q in range(m):
            p = (q + 1) % m
            T = [[an[0][p], an[0][q], top]] + [w for u, v in zip(an[:-1], an[1:]) for w in ([v[p], v[q], u[q]], [v[p], u[q], u[p]])]
            T = np.array(T)
            nrm = T - [x, y, z - h * .55]
            T = np.where((np.einsum("ij,ij->i", np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), nrm.mean(1)) < 0)[:, None, None], T[:, ::-1], T)
            nrm = T - [x, y, z - h * .55]
            sac.add("ciel_arbre", T, uv(T.reshape(-1, 3)), nrm / np.linalg.norm(nrm, axis=-1, keepdims=True))
        N += 1
    print("houppiers :", N)


def DANS_RUE(x, y):
    """Arbres déjà modelés par le lot végétation."""
    global _VEG
    if "_VEG" not in globals():
        import json

        b = (ROOT / "build" / "rue" / "vegetation.glb").read_bytes()
        g = json.loads(b[20:20 + int.from_bytes(b[12:16], "little")])
        t = np.array([(n["translation"][0], -n["translation"][2], n["translation"][1]) for n in g["nodes"] if "translation" in n])
        _VEG = t[t[:, 2] > 6][:, :2]
    return len(_VEG) and np.hypot(*(_VEG - [x, y]).T).min() < 4


if __name__ == "__main__":
    construire("--brut" in sys.argv)
