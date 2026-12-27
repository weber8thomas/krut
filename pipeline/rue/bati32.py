"""Lot F3 de 1932 : atelier Greiner (H0003) et no 4 rue du Jeu-de-Paume (H0050 à H0053).

    PYTHONPATH=pipeline python pipeline/rue/bati32.py [--textures]        -> build/rue-1932/f3.glb
    PYTHONPATH=pipeline python pipeline/rue/bati32.py --vues [nom ...]    -> data/work/1932/f3/<nom>.jpg (photo ou v1 à gauche, rendu à droite)

Les façades ont chacune leur texture cuite (enduit, brique, plaques tombées, suie, coulures), sans répétition. Bois, pierre et métal
viennent d'un atlas en bandes, les tuiles d'un atlas de cases. Cotes : fiches data/buildings, photos calées data/poses.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ROOT, WORK  # noqa: E402
from f3 import Plan, Sac, ecrire, flou, grain, jpg  # noqa: E402

cv2.setNumThreads(2)
TMP = WORK / "1932" / "f3"
TEX = ROOT / "assets" / "textures"
OUT = ROOT / "build" / "rue-1932" / "f3.glb"
UP = np.array([0, 0, 1.0])
TAILLE = dict(enduit_ancien=4.0, enduit_vieux=4.5, brique_ancienne=3.65, gres_taille=3.25, bois_brut=1.2, bois_peint=1.2, bois_colombage=1.8, zinc=2.4, metal_peint=1.0)


def lin(c):
    v = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], "f4") / 255 if isinstance(c, str) else np.asarray(c, "f4")
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype("f4")


def srgb(x):
    x = np.clip(x, 0, 1)
    return (np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - .055) * 255 + .5).astype("u1")


def scan(nom, ppm, quoi="albedo"):
    """Scan du dossier de textures à l'échelle voulue, linéaire pour l'albédo."""
    im = cv2.imread(str(TEX / f"{nom}_{quoi}.jpg"))[..., ::-1]
    n = max(8, round(TAILLE[nom] * ppm))
    im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA if n < im.shape[0] else cv2.INTER_CUBIC).astype("f4") / 255
    return lin(im) if quoi == "albedo" else im


def doux(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------------------------------- textures de façade
class Mur:
    """Albédo linéaire et relief (mm) d'un mur entier, en mètres : u vers la droite, z vers le haut."""

    def __init__(self, L, z0, z1, ppm, seed):
        self.L, self.z0, self.z1, self.ppm = L, z0, z1, ppm
        self.w, self.h = round(L * ppm), round((z1 - z0) * ppm)
        self.r = np.random.default_rng(seed)
        self.u = ((np.arange(self.w) + .5) / self.w * L).astype("f4")[None]
        self.z = (z1 - (np.arange(self.h) + .5) / self.h * (z1 - z0)).astype("f4")[:, None]
        self.a, self.H = np.zeros((self.h, self.w, 3), "f4"), np.zeros((self.h, self.w), "f4")

    def bruit(self, e, oct=4, ez=None, gain=.55):
        """Bruit lissé centré, écart type d'environ 1 ; e = maille en mètres."""
        out, amp, tot, ez = np.zeros((self.h, self.w), "f4"), 1.0, 0.0, ez or e
        for _ in range(oct):
            gh, gw = max(2, math.ceil((self.z1 - self.z0) / ez) + 3), max(2, math.ceil(self.L / e) + 3)
            g = self.r.normal(size=(min(gh, self.h), min(gw, self.w))).astype("f4")
            out += amp * cv2.resize(g, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
            tot, amp, e, ez = tot + amp**2, amp * gain, e / 2, ez / 2
        return out / math.sqrt(tot) * 1.4

    def enduit(self, col, nom="enduit_ancien", force=1.0, relief=1.2):
        g = grain(scan(nom, self.ppm), self.h, self.w, s=.35 * self.ppm, bloc=int(.9 * self.ppm))
        g = np.clip(g, .4, 1.7) ** force
        lum = g.mean(-1)
        return lin(col) * g * (1 + .10 * self.bruit(1.6) + .05 * self.bruit(.3))[..., None], (lum - 1) * 9 * relief

    def brique(self, col, contraste=1.0):
        s = scan("brique_ancienne", self.ppm)
        s = s / flou(s, .8 * self.ppm)
        k = doux(self.bruit(.9, 2), -.25, .25)[..., None]
        out = 0
        for q, (t, dy, dx) in enumerate(((s, 0, 0), (s[:, ::-1], int(.93 * self.ppm), int(1.7 * self.ppm)))):
            iy, ix = (np.arange(self.h) + dy) % s.shape[0], (np.arange(self.w) + dx) % s.shape[1]
            out = out + t[iy][:, ix] * (k if q else 1 - k)
        lum = out.mean(-1)
        teinte = lin(col) * (1 + .16 * self.bruit(.22, 2, .08) + .1 * self.bruit(1.4))[..., None]
        teinte = teinte * (1 + np.stack([.045, 0, -.045], -1).astype("f4") * self.bruit(.3, 2, .1)[..., None])
        return teinte * np.clip(out, .3, 1.8) ** contraste, (lum - 1) * 14

    def rect(self, u0, u1, z0, z1, flouté=.01, bord=0.0, e=.12):
        """Masque de rectangle ; bord = amplitude (m) des bords irréguliers."""
        s = np.minimum(np.minimum(self.u - u0, u1 - self.u), np.minimum(self.z - z0, z1 - self.z))
        if bord:
            s = s + bord * self.bruit(e, 4)
        return doux(s, -flouté, flouté)

    def tache(self, L):
        """Champ de taches molles : liste de (u, z, ru, rz, force)."""
        f = np.zeros((self.h, self.w), "f4")
        for u, z, a, b, k in L:
            f += k * np.exp(-((self.u - u) / a) ** 2 - ((self.z - z) / b) ** 2)
        return f

    def poly(self, P, bord=.05, e=.15):
        m = np.zeros((self.h, self.w), "u1")
        q = np.array([[u * self.w / self.L, (self.z1 - z) / (self.z1 - self.z0) * self.h] for u, z in P])
        cv2.fillPoly(m, [q.round().astype("i4")], 1)
        s = (cv2.distanceTransform(m, 2, 5) - cv2.distanceTransform(1 - m, 2, 5)) / self.ppm
        return doux(s + bord * self.bruit(e, 5), -.006, .006)

    def coulure(self, u0, u1, z, lon, serré=.05):
        """Coulures sous une arête horizontale : longueur variable d'une colonne à l'autre."""
        n = max(4, int(self.L / serré))
        g = cv2.resize(self.r.random((1, n)).astype("f4"), (self.w, 1), interpolation=cv2.INTER_CUBIC)
        f = cv2.resize(self.r.random((1, n * 3)).astype("f4"), (self.w, 1), interpolation=cv2.INTER_CUBIC)
        k = np.clip(.75 * g + .45 * f - .25, 0, 1)
        cote = doux(np.minimum(self.u - u0, u1 - self.u), -.05, .05)
        dz = z - self.z
        return cote * k * np.exp(-np.maximum(dz, 0) / (lon * (.25 + k))) * (dz > 0)

    def teinter(self, m, k):
        """Multiplie l'albédo par k là où m vaut 1."""
        self.a *= 1 + m[..., None] * (np.asarray(k, "f4") - 1)

    def poser(self, m, a, H):
        self.a += m[..., None] * (a - self.a)
        self.H += m * (H - self.H)

    def ecailler(self, m, a, H, ep=11, liseré=1.25):
        """Enduit tombé : a, H dessous, bord net avec tranche claire."""
        l = np.clip(4 * m * (1 - m), 0, 1)
        large = flou(m, .012 * self.ppm) * (1 - m)
        self.poser(m, a, H - ep)
        self.teinter(l * .6 + large * .5, liseré)

    def pied(self, z, haut, k):
        """Bas de mur mouillé et éclaboussé."""
        self.teinter(doux(z + haut * (1 + .5 * self.bruit(.5)) - self.z, -.15, .5 * haut), k)

    def suie(self, force=.25):
        self.teinter(doux(self.bruit(.9, 5, 2.2), -.2, 2.2), 1 - force)

    def images(self, n_div=1, q=92):
        H = self.H
        if n_div > 1:
            H = cv2.resize(H, (self.w // n_div, self.h // n_div), interpolation=cv2.INTER_AREA)
        p = self.ppm / n_div / 1000
        gx, gy = cv2.Sobel(H, cv2.CV_32F, 1, 0, scale=1 / 8) * p, cv2.Sobel(H, cv2.CV_32F, 0, 1, scale=1 / 8) * p
        n = np.stack([-gx, gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return jpg(srgb(np.clip(self.a, .012, .8))[..., ::-1], q), jpg(((n * .5 + .5) * 255 + .5).astype("u1")[..., ::-1], q)


# Baies relevées sur les fiches : (centre u, z bas, largeur, hauteur).
G_ET = [(u, 7.72, 1.28, 1.82) for u in (3.48, 5.12, 7.63, 9.27, 11.78, 13.42, 15.93, 17.57)] + [(1.15, 7.72, 1.2, 1.82)]
G_RDC = [(u, 3.9, 1.22, 2.1) for u in (3.56, 5.04, 7.71, 9.19, 11.86, 13.34)] + [(1.15, 3.9, 1.2, 2.1)]
G_PET = [(u, 10.2, .6, .34) for u in (4.0, 8.15, 12.3, 16.45)]
G_POT = (2.1, 6.25, 10.35, 14.47, 18.47)
G_PORTE = (16.68, 2.94, 1.62, 2.9, .42)
F_ET = [(1.54, 7.16, 1.04, 1.46), (3.55, 7.16, 1.07, 1.46)]
F_PORCHE = (2.49, 2.86, 2.87, 2.78, .93)
BAS = 2.28  # pied des murs, au moins 30 cm sous le sol
COIN_P, COIN_R, COIN_H = .127, .104, .62  # prolongements à l'angle nord-est de H0050 : porche, rue, étage
R0 = 11.25  # début de H0050 sur le mur de la rue, compté depuis l'angle sud de H0051
R_ET = [(1.8, 7.17, 1.2, 1.5, 1), (4.85, 7.15, 1.2, 1.5, 1), (9.1, 7.12, 1.2, 1.5, 0), (R0 + 1.63, 7.12, 1.15, 1.52, 0), (R0 + 9.3, 7.15, 1.2, 1.5, 0)]
R_RDC = [(5.1, 3.96, 1.0, 1.28), (R0 + 1.8, 3.95, 1.0, 1.3), (R0 + 8.53, 4.55, .66, .88)]
R_PORTE = (1.45, 3.0, 1.75, 2.4)
O_ET = [(6.93, 6.75, 1.15, 1.5), (1.33, 6.75, 1.15, 1.5)]
O_RDC = [(5.93, 4.17, 1.0, 1.02), (1.63, 4.17, 1.0, 1.02)]
AFF = [(.25, .87, 0), (1.35, .9, 0), (2.5, 1.18, 1), (4.12, .95, 0)]


def sous_appuis(m, baies, k_sombre=.55, k_clair=1.18, lon=.7, clair=True):
    for u, z, w, h, *_ in baies:
        if clair:
            m.teinter(m.coulure(u - w / 2 + .05, u + w / 2 - .05, z - .06, lon * .9, .09), k_clair)
        for s in (-1, 1):
            m.teinter(m.coulure(u + s * w / 2 - .16, u + s * w / 2 + .16, z - .04, lon * 1.4, .04), k_sombre)
        m.teinter(m.coulure(u - w / 2 - .1, u + w / 2 + .1, z - .05, lon * .3, .03), k_sombre + .1)


def t_greiner():
    m = Mur(19.337, 2.54, 11.45, 212, 3)
    m.a, m.H = m.enduit("#b9af9c")
    m.H += 2.2 * m.bruit(.8, 3)
    # reprises d'enduit, bas de mur plus gris
    a, H = m.enduit("#a59a86", "enduit_vieux", 1.1)
    m.poser(m.rect(-1, 30, 2, 3.78, .02, .05, .4) * .75, a, H)
    for q in ((9.7, 12.0, 6.95, 7.5), (2.5, 3.3, 5.2, 6.4), (15.1, 15.75, 3.4, 5.2), (6.9, 8.0, 9.62, 10.1)):
        m.poser(m.rect(*q, .015, .06, .3) * .55, lin("#c5bba8") * (m.a / flou(m.a, 60)), m.H + 1)
    m.suie(.30)
    m.teinter(doux(m.z + .25 * m.bruit(.6, 4, 1.2), 9.6, 11.1), .62)
    m.teinter(m.coulure(-1, 30, 6.66, .8, .06), .74)
    m.teinter(m.coulure(-1, 30, 10.95, .9, .08), .72)
    for u in G_POT:
        m.teinter(m.rect(u - .05, u + .35, 2, 11.5, .12, .05) * .5, .6)
    sous_appuis(m, G_ET, .52, 1.3, .55)
    sous_appuis(m, G_RDC, .55, 1.22, .45)
    m.teinter(m.coulure(G_PORTE[0] - 1.1, G_PORTE[0] + 1.1, 6.0, .4), .75)
    # quelques plaques tombées au pied et sous la frise
    b, HB = m.brique("#7d6759")
    f = m.bruit(.45, 6) + m.tache([(6.4, 3.0, .7, .5, 2.2), (13.9, 2.9, .5, .45, 2.0), (18.9, 3.4, .35, .8, 2.3), (.2, 3.0, .4, .7, 2.2), (10.2, 3.1, .35, .5, 1.6), (18.9, 7.0, .3, .5, 1.6)])
    m.ecailler(doux(f, 2.55, 2.62), b, HB)
    fi = np.abs(m.bruit(1.3, 5)) + .5 * (1 - doux(m.bruit(1.7, 2), .2, 1.2))
    m.teinter(1 - doux(fi, .004, .02), .5)  # fissures
    m.pied(2.84, .55, (.62, .60, .56))
    return m.images(2)


def t_porche():
    m = Mur(5.8, 2.54, 9.0, 205, 11)
    m.a, m.H = m.enduit("#776c5b", "enduit_vieux", 1.1, 1.5)
    m.H += 3.5 * m.bruit(.6, 3)
    a, H = m.enduit("#6a5f51")
    m.poser(doux(m.bruit(.8), -.3, .5) * .7, a, H)
    # voile clair passé sous les fenêtres, enduit clair resté en place
    a, H = m.enduit("#a39985")
    m.poser(doux(m.bruit(.5, 5, .7) + m.tache([(.3, 6.7, .5, .5, 1), (4.0, 6.65, .8, .3, 1)]), .75, 1.6) * (m.z > 6.2) * .6, a, H)
    a, H = m.enduit("#cdc1ab")
    f = m.bruit(.3, 6) + m.tache([(1.25, 6.55, .22, .16, 2.6), (1.8, 6.62, .35, .10, 2.5), (1.0, 6.85, .1, .2, 1.8), (2.95, 6.8, .12, .12, 2.3), (3.9, 6.85, .22, .13, 2.5),
                                  (2.5, 6.48, .08, .08, 2.2), (3.6, 6.35, .35, .05, 1.8), (.75, 4.25, .08, .12, 2.2), (.3, 3.6, .22, .15, 1.5), (.7, 3.5, .08, .4, 1.8)])
    m.poser(doux(f, 2.2, 2.3), a, H + 5)
    b, HB = m.brique("#6d5b4d")
    f = m.bruit(.4, 6) + m.tache([(4.95, 5.4, .3, .5, 2.8), (4.6, 5.6, .3, .2, 1.8), (.2, 3.1, .35, .5, 2.2), (.55, 5.3, .3, .25, 1.7), (.0, 7.2, .2, .6, 1.7), (2.35, 6.45, .3, .08, 1.6), (5.1, 7.5, .15, .5, 1.6), (4.7, 3.2, .3, .3, 1.6)])
    m.ecailler(doux(f, 2.4, 2.47), b, HB)
    m.suie(.4)
    m.a *= .80
    sous_appuis(m, F_ET, .6, 1.15, .5, False)
    m.teinter(doux(m.z, 5.4, 5.95) * (m.z < 5.95), .62)
    m.pied(2.84, .8, (.62, .60, .55))
    return m.images(2)


def t_rue():
    m = Mur(22.6, 2.54, 9.5, 147, 21)
    m.a, m.H = m.enduit("#c6bba5")
    m.H += 3 * m.bruit(.9, 3)
    a, H = m.enduit("#a99d88", "enduit_vieux")
    m.poser(doux(m.bruit(1.1, 5), .1, 1.0) * .7, a, H)
    # rez-de-chaussée : brique, enduit tombé presque partout
    b, HB = m.brique("#8a7767", .9)
    c, HC = m.brique("#998773", .8)
    k = doux(m.bruit(.8), -.6, .6)[..., None]
    b = b * k + c * (1 - k)
    # reste de lait de chaux et de poussière sur la brique
    voile = (.45 * doux(m.bruit(.5, 5, .3), -.6, 1.6))[..., None]
    b = b * (1 - voile) + voile * lin("#a59883") * np.clip(m.a / flou(m.a, 40), .5, 1.5)
    ouvert = 1.1 + m.tache([(12.8, 3.4, 1.8, .7, -2.2), (17.5, 3.2, 2.5, .5, -2.0), (7.8, 4.9, 2.4, .7, -1.7), (4, 5.4, 1.2, .3, -2.0), (3.6, 4.2, .6, .9, -1.6), (10, 3.2, 1.2, .5, -2.2), (20.7, 5.4, 1.5, .4, 1), (.2, 4, .5, 2, -2.5)])
    bas = doux(m.bruit(.7, 6) + ouvert, .0, .07) * (m.z < 5.95)
    m.teinter((m.z < 5.95) * 1.0, .80)
    m.ecailler(bas, b, HB, 16, 1.12)
    # à l'étage, seulement quelques trous
    f = m.bruit(.45, 6) + m.tache([(11.6, 7.0, .35, .3, 1.6), (21.9, 6.8, .3, .5, 1.5), (3.3, 6.5, .5, .2, 1.4), (16.8, 6.5, .5, .15, 1.2)])
    m.ecailler(doux(f, 2.55, 2.62) * (m.z > 6.35), b, HB)
    m.suie(.28)
    m.teinter(doux(m.z + .15 * m.bruit(.5, 3, 1), 8.2, 9.1), .66)
    sous_appuis(m, R_ET, .55, 1.12, .5)
    sous_appuis(m, R_RDC, .62, 1.1, .5)
    m.teinter(m.coulure(-1, 30, 5.88, .5, .06), .7)
    m.pied(2.84, .6, (.60, .59, .54))
    return m.images(2)


def t_pignon():
    m = Mur(11.265, 2.65, 17.9, 104, 31)
    m.a, m.H = m.brique("#6f6256", .8)
    a, H = m.enduit("#6f6455", "enduit_vieux")
    c, HC = m.enduit("#857867")
    m.poser(m.rect(-1, 20, 2, 8.35, .02, .03), a, H + 8)
    m.poser(doux(m.bruit(.9, 5) + m.tache([(1.1, 12.2, 1.3, .6, 1.5), (7.2, 12.0, 1.6, .9, 1.3), (5.4, 15.5, .5, 1.5, .8), (4, 10.8, 3, .3, .8)]), 1.1, 1.35) * (m.z > 8.35) * .85, c, HC + 6)
    cl, HL = m.enduit("#c0b5a0")
    for q in ([[3.35, 11.35], [3.95, 11.3], [4.1, 11.75], [3.9, 12.3], [3.6, 12.25], [3.3, 11.8]], [[.75, 11.2], [1.1, 11], [1.65, 11.1], [1.55, 11.4], [1, 11.45]], [[2.2, 11.05], [2.7, 11], [2.6, 11.55], [2.25, 11.6]]):
        m.poser(m.poly(q, .09, .2) * .9, cl, HL + 8)
    m.poser(m.rect(5.35, 5.95, 10.05, 12, .01, .03) * .7, lin("#a89c86") * (a / lin("#6f6455")), H + 4)
    # baies murées : joints creux ; bandeau
    m.teinter(m.rect(5.5, 6.25, 14.2, 15.7, .03, .03), .72)
    m.H -= 30 * m.rect(5.5, 6.25, 14.2, 15.7, .012, .01)
    for u in (2.5, 4.12, 5.55, 6.65, 8.08, 9.85):
        j = m.rect(u, u + .08, 8.4, 10, .01, .012)
        m.teinter(j, .45)
        m.H -= 25 * j
    m.teinter(m.rect(-1, 20, 8.28, 8.37, .015, .012), .5)
    m.teinter(m.coulure(-1, 20, 8.3, 1.2, .1), .72)
    m.teinter(m.coulure(-1, 20, 12.95, 2.2, .12), .75)
    # affiches : deux rangs, aplats et cadres seulement
    m.poser(m.rect(0, 5.2, 3.75, 4.38, .01, .02) * .9, lin("#c0b69f") * (a / lin("#6f6455")), H + 9)
    p = 1 + .05 * m.bruit(.12, 3)
    for k, z in enumerate((4.93, 6.53)):
        for u, w, cadre in AFF:
            u, dz = u + m.r.normal(0, .012), m.r.normal(0, .012)
            r = m.rect(u, u + w, z + dz, z + dz + 1.46, .008, .004, .1)
            fond = lin("#9b907b") * (.86 + .2 * m.r.random())
            m.poser(r, fond * p[..., None], 9 + .4 * m.bruit(.25, 3))
            # aplat uni et bandeau, sans dessin
            c = ("#928670", "#7d6a5c", "#978c77", "#70706a")[(int(u) + 2 * k) % 4]
            s = m.rect(u + .07, u + w - .07, z + dz + (.07 if cadre else .33), z + dz + 1.39, .005)
            m.poser(s * .9, lin(c) * (p * (1 + .10 * m.bruit(.4, 3)))[..., None], m.H)
            if not cadre:
                m.poser(m.rect(u + .07, u + w - .07, z + dz + .09, z + dz + .25, .005) * .55, lin("#5b5347") * p[..., None], m.H)
            m.teinter(r * doux(m.bruit(.3, 4, 1.2), 0, 2), .72)
            # papier lavé et déchiré : le mur reparaît (1942 : il ne reste que le cadre)
            dech = doux(m.bruit(.25, 5) + m.tache([(u + w * m.r.random(), z + dz + 1.46 * m.r.random(), .2, .16, 2.4) for _ in range(3)]), 1.5, 1.62) * r
            m.poser(dech, a, H + 8)
    m.suie(.35)
    m.pied(3.1, .6, (.66, .64, .58))
    m.a *= .9
    return m.images(2)


def t_h52():
    m = Mur(10.93, 2.7, 8.95, 105, 41)
    m.a, m.H = m.enduit("#b5a994")
    a, H = m.enduit("#9d917c", "enduit_vieux")
    m.poser(m.rect(-1, 20, 2, 5.45, .02, .04), a, H)
    b, HB = m.brique("#8f735e")
    m.ecailler(doux(m.bruit(.7, 6) + m.tache([(3.8, 3.2, 1, .5, 1.3), (9.5, 3.4, .8, .7, 1.4)]), 2.0, 2.08), b, HB)
    m.suie(.32)
    sous_appuis(m, O_ET + O_RDC, .6, 1.1, .5)
    m.pied(3.0, .6, (.62, .6, .56))
    return m.images(2)


# --------------------------------------------------------------------------------------------------- atlas de bandes (bois, pierre, métal)
DB, NB, HB_ = 300, 16, 128  # px par mètre, nombre de bandes, hauteur d'une bande
#         nom: (scan, teinte, part usée, teinte dessous, relief)
BANDES = {
    "chassis_gris": ("bois_peint", "#8b8474", .30, "#6d665c", 1.0), "chassis": ("bois_peint", "#a89d87", .28, "#756c5f", 1.0),
    "chassis_blanc": ("bois_peint", "#c9c3b4", .25, "#8a8173", 1.0), "persienne": ("bois_brut", "#565047", .30, "#7a7267", 1.0),
    "poteau": ("bois_colombage", "#575148", .30, "#6f685d", 1.6), "porte": ("bois_brut", "#40382f", .22, "#6a5f52", 1.2),
    "bois_gris": ("bois_colombage", "#7c7568", .35, "#948c7e", 1.6), "volet_clair": ("bois_brut", "#aaa390", .35, "#847a6b", 1.0),
    "gres_brun": ("gres_taille", "#76695a", .30, "#8c7f6d", 2.0), "gres": ("gres_taille", "#a3967f", .30, "#7d7260", 2.0),
    "zinc": ("metal_peint", "#75726c", .35, "#55524d", .4), "fer": ("metal_peint", "#2c2825", .25, "#5a3b28", .8),
    "bandeau": ("bois_peint", "#b8af9d", .30, "#7d7464", 1.2), "porche": ("bois_colombage", "#4c4134", .30, "#665a4b", 1.6),
    "mortier": ("enduit_vieux", "#8f8573", .30, "#6d6455", 3.0), "noir": ("bois_colombage", "#241f1a", .20, "#30291f", 1.0),
}
NOMS = list(BANDES)


def demi(n):
    """Normales en JPEG, à demi-résolution."""
    n = cv2.resize(n.astype("f4"), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    return jpg(((n / np.linalg.norm(n, axis=-1, keepdims=True) * .5 + .5) * 255 + .5).astype("u1")[..., ::-1])


def t_bandes():
    r, W = np.random.default_rng(5), 2048
    A, N = np.zeros((NB * HB_, W, 3), "f4"), np.zeros((NB * HB_, W, 3), "f4")
    for i, (sc, col, usure, sous, rel) in enumerate(BANDES.values()):
        s = scan(sc, max(DB, 512 / TAILLE[sc]))
        s = s / flou(s, 60)
        # morceaux tirés au hasard et fondus, bouclés sur la largeur
        out, tot, n, lg = np.zeros((HB_, W, 3), "f4"), np.full((1, W, 1), 1e-6, "f4"), 12, 300
        for k in range(n):
            y, x = r.integers(0, s.shape[0] - HB_), r.integers(0, s.shape[1] - lg)
            c = s[y:y + HB_, x:x + lg][:, ::r.choice((-1, 1))]
            p = np.clip(np.minimum(np.arange(lg), np.arange(lg)[::-1]) / 60, .001, 1).astype("f4")[None, :, None]
            ix = (np.arange(lg) + k * W // n) % W
            out[:, ix] += c * p
            tot[:, ix] += p
        g = np.clip(out / tot, .35, 1.8)

        def br(ex, ey, o=4):
            f, amp = 0, 1.0
            for _ in range(o):
                q = r.normal(size=(max(3, HB_ // ey), max(3, W // ex))).astype("f4")
                q = np.concatenate([q, q[:, :1]], 1)  # raccord approché
                f, amp, ex, ey = f + amp * cv2.resize(q, (W, HB_), interpolation=cv2.INTER_CUBIC), amp * .6, max(2, ex // 2), max(2, ey // 2)
            return f / 1.3
        m = doux(br(180, 24) + .8 * (g.mean(-1) - 1) * 4, 1.3 - usure * 2.4, 1.6 - usure * 2.0)[..., None]
        if sc in ("gres_taille", "enduit_vieux"):
            m = .45 * doux(br(26, 26, 3), -.4, 1.6)[..., None]
        elif sc != "metal_peint":
            m = m * .7
        a = (lin(col) * (1 - m) + lin(sous) * m) * g * (1 + .10 * br(300, 64, 2))[..., None]
        if sc == "metal_peint" and "2c28" not in col:
            a = a * .85 + .15 * lin(col)
        A[i * HB_:(i + 1) * HB_] = a
        H = (g.mean(-1) - 1) * 1.6 * rel - .35 * rel * m[..., 0]
        gx, gy = cv2.Sobel(H, cv2.CV_32F, 1, 0, scale=1 / 8) * DB / 1000, cv2.Sobel(H, cv2.CV_32F, 0, 1, scale=1 / 8) * DB / 1000
        N[i * HB_:(i + 1) * HB_] = np.stack([-gx, gy, np.ones_like(gx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return jpg(srgb(np.clip(A, .008, .75))[..., ::-1]), demi(N)


def t_tuiles():
    """16 x 16 cases de 64 px : rangs 0-7 tuile plate sombre, 8-15 tuile mécanique."""
    r = np.random.default_rng(9)
    g = np.clip(grain(scan("enduit_vieux", 330), 1024, 1024, 40, 150), .5, 1.6)
    A, H = np.zeros((1024, 1024, 3), "f4"), (g.mean(-1) - 1) * 5
    y, x = np.mgrid[0:64, 0:64] / 63
    pal = [["#554d45", "#5a5148", "#625247", "#4a443d", "#675a4e", "#524b45"], ["#755546", "#80604f", "#6b5347", "#7a6153", "#5d4c43", "#86654f"]]
    for j in range(16):
        for i in range(16):
            c = lin(pal[j // 8][r.integers(6)]) * r.normal(1, .10) * np.array([r.normal(1, .03), 1, r.normal(1, .03)])
            q = c * (1 - .30 * doux(y, .75, 1) - .22 * doux(1 - y, .7, 1))[..., None]
            b = cv2.resize(r.normal(size=(6, 6)).astype("f4"), (64, 64), interpolation=cv2.INTER_CUBIC) + .5 * cv2.resize(r.normal(size=(20, 20)).astype("f4"), (64, 64), interpolation=cv2.INTER_CUBIC)
            t = r.random()
            m = doux(b, 1.0 if t < .35 else 1.7, 2.2)[..., None]
            q = q * (1 - m) + m * lin("#8f8c7d" if t < .6 else "#4a4c34")
            A[j * 64:j * 64 + 64, i * 64:i * 64 + 64] = q
    gx, gy = cv2.Sobel(H, cv2.CV_32F, 1, 0, scale=1 / 8) * .32, cv2.Sobel(H, cv2.CV_32F, 0, 1, scale=1 / 8) * .32
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return jpg(srgb(np.clip(A * g, .01, .6))[..., ::-1]), demi(n)


def t_enduit():
    s = cv2.imread(str(TEX / "enduit_vieux_albedo.jpg"))[..., ::-1]
    s = lin(cv2.resize(s, (1024, 1024), interpolation=cv2.INTER_AREA).astype("f4") / 255)
    n = cv2.resize(cv2.imread(str(TEX / "enduit_vieux_normal.jpg")), (640, 640), interpolation=cv2.INTER_AREA)
    return jpg(srgb(s / s.mean((0, 1)) * .55)[..., ::-1], 90), jpg(n, 90)


TEXTURES = dict(greiner=t_greiner, porche=t_porche, rue=t_rue, pignon=t_pignon, h52=t_h52, bandes=t_bandes, tuiles=t_tuiles, enduit=t_enduit)


def textures(refaire):
    ims = {}
    TMP.mkdir(parents=True, exist_ok=True)
    for k, f in TEXTURES.items():
        a, n = TMP / f"{k}_a.jpg", TMP / f"{k}_n.jpg"
        if not a.exists() or refaire is not None and (not refaire or k in refaire):
            A, N = f()
            a.write_bytes(A)
            n.write_bytes(N)
            print(k, len(A) // 1000, len(N) // 1000, "ko", flush=True)
        ims[f"{k}_a"], ims[f"{k}_n"] = a.read_bytes(), n.read_bytes()
    return ims


def mat(img, rough=.92, **k):
    return dict(base=dict(img=img + "_a"), normal=dict(img=img + "_n"), rough=rough, **k)


def teinte(c):
    return tuple(float(x) for x in np.minimum(lin(c) / .55, 1))


MATS = {
    "b32_greiner": mat("greiner"), "b32_porche": mat("porche"), "b32_rue": mat("rue"), "b32_pignon": mat("pignon"), "b32_h52": mat("h52"),
    "b32_bois": mat("bandes", .8), "b32_metal": mat("bandes", .5, metal=.35), "b32_tuile": mat("tuiles", .9, deux=True),
    "b32_enduit_clair": mat("enduit", color=teinte("#b3a791")), "b32_enduit_gris": mat("enduit", color=teinte("#8d8170")), "b32_enduit_sombre": mat("enduit", color=teinte("#74675a")),
    "verre_fenetre": dict(color=(.03, .035, .04), rough=.06),
}


# --------------------------------------------------------------------------------------------------- géométrie
S = Sac()
R = np.random.default_rng(1932)


def unit(v):
    v = np.asarray(v, "f8")
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def barres(bande, C, X, Y, hx, hy, hz, ch=.0, bouts=True, dos=True):
    """Barres : centre, axe long X, axe Y, demi-cotes, chanfrein. Le fil suit X ; chaque face prend un bout au hasard dans sa bande."""
    C = np.atleast_2d(np.asarray(C, "f8"))
    n = len(C)
    X, Y = (np.broadcast_to(np.asarray(v, "f8"), (n, 3)) for v in (X, Y))
    Z = np.cross(X, Y)
    hx, hy, hz, ch = (np.broadcast_to(np.asarray(v, "f8"), (n,)) for v in (hx, hy, hz, ch))
    if ch.max() > 0:
        a, b = hy - ch, hz - ch
        s = np.stack([np.stack([hy, -b], -1), np.stack([hy, b], -1), np.stack([a, hz], -1), np.stack([-a, hz], -1), np.stack([-hy, b], -1), np.stack([-hy, -b], -1), np.stack([-a, -hz], -1), np.stack([a, -hz], -1)], 1)
        faces = ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))
    else:
        s = np.stack([np.stack([hy, -hz], -1), np.stack([hy, hz], -1), np.stack([-hy, hz], -1), np.stack([-hy, -hz], -1)], 1)
        faces = ((0, 1, 2, 3),)
    k = s.shape[1]
    nf = k if dos else k - 3 if k == 8 else k - 1
    p = C[:, None] + s[..., :1] * Y[:, None] + s[..., 1:] * Z[:, None]
    e = (hx[:, None] * X)[:, None]
    P0, P1 = p - e, p + e
    i, j = np.arange(nf), (np.arange(nf) + 1) % k
    q = np.stack([P1[:, i], P0[:, i], P0[:, j], P1[:, j]], 2)
    lf = np.linalg.norm(s[:, j] - s[:, i], axis=-1)
    dv, m = 1 / (NB * HB_), 5
    t = np.minimum(lf * DB, HB_ - 2 * m)
    v0 = (NOMS.index(bande) * HB_ + m + R.random(t.shape) * (HB_ - 2 * m - t)) * dv
    v1, u0 = v0 + t * dv, R.random(t.shape)
    u1 = u0 + 2 * hx[:, None] * DB / 2048
    uv = np.stack([np.stack([u1, v0], -1), np.stack([u0, v0], -1), np.stack([u0, v1], -1), np.stack([u1, v1], -1)], 2)
    M = "b32_metal" if bande in ("zinc", "fer") else "b32_bois"
    S.quads(M, q, uv)
    vb = (NOMS.index(bande) + .5) / NB
    r0 = R.random((n, 1))
    for b in faces if bouts else ():
        for PP, o in ((P1, b), (P0, b[::-1])):
            q = PP[:, list(o)]
            uu = r0 + (s[:, list(o), 0]) * DB / 2048
            vv = vb + np.clip(s[:, list(o), 1] * DB * dv, -.4 / NB, .4 / NB)
            S.quads(M, q, np.stack([uu, vv], -1))


def pav(P, bande, u0, u1, z0, z1, d0, d1, ch=.004, bouts=True):
    """Pavés dans le repère d'un mur (tableaux acceptés), fil dans le sens le plus long."""
    u0, u1, z0, z1, d0, d1 = (np.atleast_1d(a) for a in np.broadcast_arrays(*(np.asarray(v, "f8") for v in (u0, u1, z0, z1, d0, d1))))
    C = P.p((u0 + u1) / 2, (z0 + z1) / 2, (d0 + d1) / 2)
    T, N = np.r_[P.t, 0], np.r_[P.n, 0]
    a, b, c = (u1 - u0) / 2, (z1 - z0) / 2, (d1 - d0) / 2
    v = b > a
    if (~v).any():
        barres(bande, C[~v], T, UP, a[~v], b[~v], c[~v], ch, bouts, False)
    if v.any():
        barres(bande, C[v], UP, -T, b[v], a[v], c[v], ch, bouts, False)


def tube(bande, pts, r, k=10):
    """Tuyau le long d'une ligne brisée, normales douces."""
    p = np.asarray(pts, "f8")
    t = unit(np.diff(p, axis=0))
    tt = unit(np.r_[t[:1], t[:-1] + t[1:], t[-1:]])
    ref = np.array([.31, .17, .93]) if abs(t[:, 2]).max() < .5 else np.array([.83, .55, .05])
    y = unit(np.cross(tt, ref))
    x = np.cross(y, tt)
    a = np.arange(k + 1) / k * 2 * np.pi
    n = np.cos(a)[None, :, None] * x[:, None] + np.sin(a)[None, :, None] * y[:, None]
    q = p[:, None] + r * n
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] * DB / 2048 + R.random()
    v = (NOMS.index(bande) + .06 + .88 * np.arange(k + 1) / k) / NB
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(k), indexing="ij")
    ix = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
    S.quads("b32_metal", np.stack([q[a] for a in ix], -2), np.stack([np.stack([L[a], v[b]], -1) for a, b in ix], -2), np.stack([n[a] for a in ix], -2))


class Face:
    """Texture de façade posée sur un mur : décalage u0 dans l'image, cotes de l'image."""

    def __init__(self, m, P, L, z0, z1, u0=0.0):
        self.m, self.P, self.L, self.z0, self.z1, self.u0 = m, P, L, z0, z1, u0

    def uv(self, u, z):
        return np.stack(np.broadcast_arrays((np.asarray(u, "f8") + self.u0) / self.L, (self.z1 - np.asarray(z, "f8")) / (self.z1 - self.z0)), -1)

    def quad(self, u, z, d):
        """Quadrilatère par ses 4 coins (u, z, d), sens direct vu de la rue."""
        u, z, d = (np.asarray(v, "f8") for v in (u, z, d))
        S.quads(self.m, self.P.p(u, z, d), self.uv(u, z))

    def poly(self, pts, d=0.0):
        """Polygone convexe (u, z) en sens direct."""
        for i in range(1, len(pts) - 1):
            q = np.array([pts[0], pts[i], pts[i + 1]], "f8")
            S.add(self.m, self.P.p(q[:, 0], q[:, 1], d), self.uv(q[:, 0], q[:, 1]))

    def tableau(self, u0, u1, z0, z1, d, p, haut=True):
        """Quatre joues d'un percement, vers l'intérieur."""
        q = [((u0, u0, u0, u0), (z0, z0, z1, z1), (d, d - p, d - p, d), (0, -p, -p, 0), 0), ((u1, u1, u1, u1), (z0, z0, z1, z1), (d - p, d, d, d - p), (p, 0, 0, p), 0),
             ((u0, u1, u1, u0), (z0, z0, z0, z0), (d, d, d - p, d - p), (0, 0, 0, 0), 1)]
        if haut:
            q.append(((u0, u1, u1, u0), (z1, z1, z1, z1), (d - p, d - p, d, d), (0, 0, 0, 0), -1))
        for u, z, dd, e, s in q:
            u, z, dd, e = (np.array(v, "f8") for v in (u, z, dd, e))
            if s == 0:
                # joue gauche regarde vers +u, joue droite vers -u
                S.quads(self.m, self.P.p(u, z, dd), self.uv(u + e, z))
            else:
                S.quads(self.m, self.P.p(u, z, dd), self.uv(u, z - s * (d - dd)))

    def mur(self, u0, u1, z0, z1, trous, d=0.0):
        """Mur plein percé de trous (u0, u1, z0, z1, profondeur[, haut])."""
        us = np.unique(np.round([u0, u1, *[t[k] for t in trous for k in (0, 1)]], 4))
        zs = np.unique(np.round([z0, z1, *[t[k] for t in trous for k in (2, 3)]], 4))
        us, zs = us[(us >= u0 - 1e-3) & (us <= u1 + 1e-3)], zs[(zs >= z0 - 1e-3) & (zs <= z1 + 1e-3)]
        for a, b in zip(us[:-1], us[1:]):
            for c, e in zip(zs[:-1], zs[1:]):
                if not any(t[0] < (a + b) / 2 < t[1] and t[2] < (c + e) / 2 < t[3] for t in trous):
                    self.quad((a, b, b, a), (c, c, e, e), d)
        for t in trous:
            self.tableau(*t[:4], d, t[4], t[5] if len(t) > 5 else True)

    def relief(self, u0, u1, z0, z1, d, d0=0.0, biseau=0.0):
        """Saillie du même enduit, dessus en biseau."""
        zt = z1 - biseau
        self.quad((u0, u1, u1, u0), (z0, z0, zt, zt), d)
        self.quad((u0, u1, u1, u0), (zt, zt, z1, z1), (d, d, d0, d0)) if biseau else self.quad((u0, u1, u1, u0), (z1 - 1e-4, z1 - 1e-4, z1, z1), (d, d, d0, d0))
        self.quad((u0, u1, u1, u0), (z0, z0, z0 + 1e-4, z0 + 1e-4), (d0, d0, d, d))
        for u, s in ((u0, 1), (u1, -1)):
            q = [(u, z0, d0), (u, z0, d), (u, zt, d), (u, z1, d0)]
            q = q if s > 0 else q[::-1]
            S.quads(self.m, self.P.p(*np.array(q, "f8").T), self.uv(np.array([u + s * (d - x[2]) for x in q]), [x[1] for x in q]))


def arc(F, u, w, zt, rise, d, p, ellipse=True, n=20):
    """Coins au-dessus d'un arc et sa sous-face. Rend les points de l'arc."""
    x = np.linspace(-1, 1, n + 1)
    if ellipse:
        x = -np.cos(np.linspace(0, np.pi, n + 1))
        y = np.sqrt(np.maximum(1 - x**2, 0)) * rise
    else:
        r = ((w / 2) ** 2 + rise**2) / (2 * rise)
        y = np.sqrt(r**2 - (x * w / 2) ** 2) - (r - rise)
    U, Z = u + x * w / 2, zt - rise + y
    for i in range(n):
        F.quad((U[i], U[i + 1], U[i + 1], U[i]), (Z[i], Z[i + 1], zt, zt), d)
        F.quad((U[i], U[i + 1], U[i + 1], U[i]), (Z[i], Z[i + 1], Z[i + 1], Z[i]), (d - p, d - p, d, d))
    return U, Z


def claveaux(P, bande, U, Z, ep, d0, d1, n, cle=True):
    """Pierres d'un arc, une par une."""
    L = np.r_[0, np.cumsum(np.hypot(np.diff(U), np.diff(Z)))]
    s = np.linspace(0, L[-1], n + 1)
    m = (s[1:] + s[:-1]) / 2
    u, z = np.interp(m, L, U), np.interp(m, L, Z)
    a = np.stack([np.interp(m + .04, L, U) - np.interp(m - .04, L, U), np.interp(m + .04, L, Z) - np.interp(m - .04, L, Z)], -1)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    T, N = np.r_[P.t, 0], np.r_[P.n, 0]
    X = a[:, :1] * T + a[:, 1:] * UP
    Y = np.cross(N, X)
    k = np.zeros(n)
    if cle:
        k[n // 2] = .05
    h = ep / 2 + k / 2
    C = P.p(u, z, (d0 + d1) / 2 + k / 4) + Y * h[:, None]
    barres(bande, C, X, Y, L[-1] / n / 2 * 1.04, h, (d1 - d0) / 2 + k / 4 + R.random(n) * .006, .008)


RV = np.random.default_rng(1932)


def tirage():
    """Rideau et store tirés au sort (supposés) : une vitre sur deux nue, stores baissés rares."""
    a, b, c, d = RV.random(4)
    return (0.0 if a < .5 else .25 + .5 * b), (0.0 if c < .8 else round(.15 + .4 * d, 2))


def chassis(P, bande, u, z, w, h, d, rangs=4, imposte=0.0, rideau=0.0, vantaux=2):
    """Croisée de bois : dormant, vantaux, petits-bois, un verre par vantail."""
    x0, x1, z1 = u - w / 2, u + w / 2, z + h
    e = .045
    pav(P, bande, [x0, x1 - e], [x0 + e, x1], z, z1, d - .06, d, .005, False)
    pav(P, bande, x0 + e, x1 - e, [z, z1 - e], [z + .06, z1], d - .06, d, .005, False)
    zones = [(z + .06, z1 - e, rangs)]
    if imposte:
        zt = z1 - imposte
        pav(P, bande, x0 + e, x1 - e, zt - .035, zt + .035, d - .05, d + .018, .008, False)
        zones = [(z + .06, zt - .035, rangs), (zt + .035, z1 - e, 1)]
    X = np.linspace(x0 + e, x1 - e, vantaux + 1)
    piece = float(R.random())
    for a, b, rg in zones:
        for i in range(vantaux):
            xa, xb = X[i] + .003, X[i + 1] - .003
            dv = d - .012 + R.normal(0, .002)
            pav(P, bande, [xa, xb - .042], [xa + .042, xb], a + .003, b - .003, dv - .038, dv, .006, False)
            pav(P, bande, xa + .042, xb - .042, [a + .003, b - .045], [a + .058, b - .003], dv - .038, dv, .006, False)
            if rg > 1:
                zz = np.linspace(a + .058, b - .045, rg + 1)[1:-1]
                pav(P, bande, xa + .042, xb - .042, zz - .012, zz + .012, dv - .034, dv - .006, .006, False)
            o = P.p(xa + .03, a + .04, dv - .030)
            S.vitre("verre_fenetre", o, np.r_[P.t, 0] * (xb - xa - .06), UP * (b - a - .075) + np.r_[P.n, 0] * R.normal(0, .003), dict(piece=round(piece, 3), rideau=round(float(rideau or tirage()[0]), 2), store=tirage()[1]))
        for x in X[1:-1]:
            pav(P, bande, x - .024, x + .024, a, b, dv - .01, d + .008, .007, False)


def encadrer(P, bande, u, z, w, h, l=.12, d=.03, d0=0.0, appui=None, ch=.006, oreille=0.0):
    """Encadrement (jambages, linteau) et appui saillant, un peu irréguliers."""
    x0, x1, z1 = u - w / 2, u + w / 2, z + h
    j = R.normal(0, .003, 4)
    pav(P, bande, [x0 - l + j[0], x1], [x0, x1 + l + j[1]], z, z1, d0 - .1, d0 + d + j[2:4], ch)
    pav(P, bande, x0 - l - oreille, x1 + l + oreille, z1, z1 + l, d0 - .1, d0 + d + .008, ch)
    if appui:
        pav(P, appui, x0 - l - .05, x1 + l + .05, z - .09, z, d0 - .16, d0 + d + .055, .012)


def volet(P, ug, z, w, h, cote, d=.03, ang=4.0, bande="persienne", lames=True, gonds=True):
    """Vantail pendu en ug, ouvert du côté `cote` (-1 gauche, +1 droite), presque à plat sur le mur."""
    a = math.radians(ang)
    T, N = np.r_[P.t, 0], np.r_[P.n, 0]
    X = math.cos(a) * T + cote * math.sin(a) * N
    Z = np.cross(X, UP)
    O = P.p(ug, z, d + .02)

    def q(x, y, dz, hx, hy, hz, vert, ch, bande=bande):
        x, y, dz = np.broadcast_arrays(np.asarray(x, "f8"), np.asarray(y, "f8"), np.asarray(dz, "f8"))
        C = O + cote * x.reshape(-1, 1) * X + y.reshape(-1, 1) * UP + dz.reshape(-1, 1) * Z
        barres(bande, C, UP if vert else X, -X if vert else UP, hy if vert else hx, hx if vert else hy, hz, ch)
    if lames:
        q([.035, w - .035], h / 2, 0, .035, h / 2, .018, True, .005)
        y = [.045, h * .52, h - .04]
        q(w / 2, y, 0, w / 2 - .07, .042, .016, False, .005)
        n = int((h - .2) / .046)
        yy = .10 + (np.arange(n) + .5) * (h - .19) / n
        yy = yy[(abs(yy - h * .52) > .055) & (R.random(n) > .012)]
        t = np.radians(R.normal(42, 2.5, len(yy)))[:, None]
        C = O + cote * (w / 2) * X + yy[:, None] * UP
        barres(bande, C, X, np.cos(t) * UP - np.sin(t) * Z, w / 2 - .066, .029, .0045, bouts=False)
    else:
        n = max(3, round(w / .14))
        b = np.linspace(0, w, n + 1)
        q((b[1:] + b[:-1]) / 2, h / 2 + R.normal(0, .003, n), R.normal(0, .0015, n), w / n / 2 - .002, h / 2, .012, True, .003)
        q(w / 2, [h * .16, h * .84], .023, w / 2 - .02, .045, .011, False, .006)
    if gonds:
        q(.02, [.18, h - .2], .02, .05, .014, .006, False, 0, "fer")
        q(-.01, [.18, h - .2], .0, .012, .03, .014, True, .004, "fer")
        q(w + .02, .03, .012, .012, .035, .006, True, 0, "fer")


# --------------------------------------------------------------------------------------------------- toits
def onde(p, a=.016):
    x, y = p[..., 0], p[..., 1]
    return a * (np.sin(.9 * x + 1.3 * y) + .7 * np.sin(2.1 * x - 1.7 * y + 2) + .5 * np.sin(4.1 * x + 3.3 * y + 1))


GAB = {
    # points (tx, ty), hauteur (lèvre, haut), triangles du dessus, lèvre
    "ecaille": ([(0, 1.14), (0, .30), (.14, .11), (.5, 0), (.86, .11), (1, .30), (1, 1.14)], [0] * 7, [(0, 1, 2), (0, 2, 3), (0, 3, 6), (3, 4, 6), (4, 5, 6)], [1, 2, 3, 4, 5]),
    "droite": ([(0, 1.14), (0, 0), (1, 0), (1, 1.14)], [0] * 4, [(0, 1, 2), (0, 2, 3)], [1, 2]),
    "meca": ([(x, y) for y in (1.1, 0) for x in (0, .17, .36, 1)], [0, .028, 0, .004] * 2, [t for i in range(3) for t in ((i, i + 4, i + 5), (i, i + 5, i + 1))], [4, 5, 6, 7]),
}


def envers(pts, h=.05, fleche=0.0, fond=True):
    """Dessous et tranches d'un pan de toit, pour qu'on ne voie jamais les tuiles de dos."""
    p = np.asarray(pts, "f8")
    N = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
    if N[2] < 0:
        p, N = p[::-1], -N
    g = (p[:, 2] - p[:, 2].min()) / max(np.ptp(p[:, 2]), 1e-6)
    b = p - unit(N) * (h + fleche * (.25 + .75 * g))[:, None]
    v = (NOMS.index("noir") + .5) / NB
    Q = [[b[0], b[i + 1], b[i]] for i in range(1, len(p) - 1)] if fond else []
    for i in range(len(p)):
        j = (i + 1) % len(p)
        Q += [[b[i], b[j], p[j]], [b[i], p[j], p[i]]]
    S.add("b32_bois", np.array(Q), np.broadcast_to([[0, v], [.1, v], [.1, v + .1 / NB]], (len(Q), 3, 2)))


def pan(pts, forme="droite", pw=.17, pur=.15, trous=(), fleche=0.0, ep=.014, dessous=True, fond=True):
    """Pan de toit plan couvert de tuiles une à une. pts : polygone convexe 3D."""
    p = np.asarray(pts, "f8")
    O = p.mean(0)
    N = sum(np.cross(p[i] - O, p[(i + 1) % len(p)] - O) for i in range(len(p)))
    N = unit(N if N[2] > 0 else -N)
    envers(p, fleche=fleche, fond=fond and not trous)
    f = unit(UP - N[2] * N)
    e = np.cross(f, N)
    q = np.stack([(p - O) @ e, (p - O) @ f], -1)
    v0, v1, x0, x1 = q[:, 1].min(), q[:, 1].max(), q[:, 0].min(), q[:, 0].max()

    def bornes(v):
        v = np.clip(v, v0 + 1e-4, v1 - 1e-4)
        L, D = np.full(v.shape, np.inf), np.full(v.shape, -np.inf)
        for i in range(len(q)):
            a, b = q[i], q[(i + 1) % len(q)]
            if abs(a[1] - b[1]) < 1e-9:
                continue
            t = (v - a[1]) / (b[1] - a[1])
            x, ok = a[0] + t * (b[0] - a[0]), (t >= 0) & (t <= 1)
            L, D = np.where(ok, np.minimum(L, x), L), np.where(ok, np.maximum(D, x), D)
        return L, D

    def monde(x, v, h):
        s, g = np.clip((x - x0) / (x1 - x0), 0, 1), np.clip((v - v0) / (v1 - v0), 0, 1)
        r = O + x[..., None] * e + v[..., None] * f + h[..., None] * N
        r[..., 2] += onde(r) - fleche * np.sin(np.pi * s) * (.25 + .75 * g)
        return r
    n = max(1, round((v1 - v0) / pur))
    pas = (v1 - v0) / n
    G = [[], [], []]
    for k in range(n):
        vb = v0 + k * pas
        (Lb, Db), (Lh, Dh) = ([float(x) for x in bornes(np.array(v))] for v in (vb, vb + pas * 1.14))
        dec = pw * (.5 * (k % 2) if forme != "meca" else .0) + R.normal(0, .006)
        X = np.arange(math.floor((min(Lb, Lh) - x0 - dec) / pw), math.ceil((max(Db, Dh) - x0) / pw) + 1) * pw + x0 + dec
        a, b = X + .002, X + pw - .003
        A = np.stack([np.clip(a, Lb, Db), np.clip(a, Lh, Dh), np.clip(b, Lb, Db), np.clip(b, Lh, Dh)], -1)
        ok = np.maximum(A[:, 2] - A[:, 0], A[:, 3] - A[:, 1]) > .02
        for t in trous:
            c = O + (X + pw / 2)[:, None] * e + (vb + pas / 2) * f
            ok &= ~t(c)
        G[0].append(A[ok])
        G[1].append(np.full(ok.sum(), vb))
        if dessous:
            m = max(1, round((max(Db, Dh) - min(Lb, Lh)) / (.12 if trous else 1.4)))
            s = np.linspace(0, 1, m + 1)
            for i in range(m):
                x = np.array([Lb + (Db - Lb) * s[i], Lb + (Db - Lb) * s[i + 1], Lh + (Dh - Lh) * s[i + 1], Lh + (Dh - Lh) * s[i]])
                c = O + x.mean() * e + (vb + pas / 2) * f
                if not any(t(c[None])[0] for t in trous):
                    G[2].append((x, np.array([vb, vb, vb + pas, vb + pas])))
    if G[2]:
        x, v = np.array([a[0] for a in G[2]]), np.array([a[1] for a in G[2]])
        vb = (NOMS.index("noir") + np.array([.2, .2, .8, .8])) / NB
        S.quads("b32_bois", monde(x, v, np.full(x.shape, -.004)), np.stack([x * .15, np.broadcast_to(vb, x.shape)], -1))
    A, V = np.concatenate(G[0]), np.concatenate(G[1])
    m = len(A)
    pt, bosse, tri, lev = GAB[forme]
    pt, bosse = np.array(pt), np.array(bosse, "f8")
    tx, ty = pt[:, 0], pt[:, 1]
    w = np.clip(ty / 1.14, 0, 1)
    g, d = A[:, :1] * (1 - w) + A[:, 1:2] * w, A[:, 2:3] * (1 - w) + A[:, 3:4] * w
    x = g + (d - g) * tx
    v = V[:, None] + ty * pas + R.normal(0, .005, (m, 1)) + R.normal(0, .004, (m, 1)) * (tx - .5)
    lift = (ep * 2 + .002 + np.abs(R.normal(0, .003, (m, 1)))) * (1 - w) + .004 * w + bosse + R.normal(0, .003, (m, 1)) * (tx - .5)
    H = monde(x, v, lift)
    cx, cy = R.integers(0, 16, (m, 1)), R.integers(0, 8, (m, 1)) + (8 if forme == "meca" else 0)
    uv = np.stack([(cx + .06 + .88 * tx) / 16, (cy + .06 + .88 * (1 - np.clip(ty, 0, 1))) / 16], -1)
    t = np.array(tri)
    # normale par tuile (bombée en travers), pour partager les sommets
    jx, jy = R.normal(0, .03, (m, 1)), .10 + R.normal(0, .03, (m, 1))
    pe = np.array([-.45, 0, .4, .05] * 2) if forme == "meca" else (tx - .5) * .25
    nn = unit(N + (jx + pe)[..., None] * e - jy[..., None] * f)
    S.add("b32_tuile", H[:, t].reshape(-1, 3, 3), uv[:, t].reshape(-1, 3, 2), nn[:, t].reshape(-1, 3, 3))
    B = H[:, lev] - N * ep
    T, ub = H[:, lev], uv[:, lev]
    nl = np.broadcast_to(unit(-f + ((tx[lev] - .5) * 1.6)[:, None] * e * (forme == "ecaille")), T.shape)
    ix = [np.arange(len(lev) - 1), np.arange(1, len(lev))]
    Q = np.stack([B[:, ix[0]], B[:, ix[1]], T[:, ix[1]], T[:, ix[0]]], 2)
    S.quads("b32_tuile", Q, np.stack([ub[:, ix[0]] - [0, .01], ub[:, ix[1]] - [0, .01], ub[:, ix[1]], ub[:, ix[0]]], 2), np.stack([nl[:, ix[0]], nl[:, ix[1]], nn[:, lev][:, ix[1]], nn[:, lev][:, ix[0]]], 2))


def lucarne(P, u, d, w, h, z, pente, pl=.30):
    """Petite lucarne en appentis posée sur un pan de pente donnée ; z = toit au droit de la face."""
    pav(P, "bois_gris", [u - w / 2, u + w / 2 - .09], [u - w / 2 + .09, u + w / 2], z - .1, z + h, d - .1, d, .006)
    pav(P, "bois_gris", u - w / 2 + .09, u + w / 2 - .09, [z - .1, z + h - .09], [z + .07, z + h], d - .1, d - .004, .006)
    chassis(P, "chassis_gris", u, z + .07, w - .18, h - .16, d - .04, 1, vantaux=1)
    r = h / (pente - pl)
    for s in (-1, 1):
        q = [P.p(u + s * w / 2, z - .1, d - .02), P.p(u + s * w / 2, z + h, d - .02), P.p(u + s * w / 2, z + r * pente, d - r)]
        enduit_plat("b32_enduit_sombre", q if s < 0 else q[::-1])
    b = lambda x, y: P.p(x, z + h + .02 + pl * y, d - y)  # noqa: E731
    pan([b(u - w / 2 - .12, -.16), b(u + w / 2 + .12, -.16), b(u + w / 2 + .12, r), b(u - w / 2 - .12, r)], "ecaille", .165, .15)
    pav(P, "bois_gris", u - w / 2 - .11, u + w / 2 + .11, z + h - .07, z + h - .045, d - .1, d + .14, .003)


def faitage(A, B, r=.115, lg=.36, meca=False, fleche=0.0, k=6):
    """Faîtières ou arêtiers posés un par un sur un bain de mortier."""
    A, B = np.asarray(A, "f8"), np.asarray(B, "f8")
    L = np.linalg.norm(B - A)
    n = max(1, round(L / lg))
    s = np.arange(n + 1) / n
    p = A + (B - A) * s[:, None]
    p[:, 2] += onde(p) - fleche * np.sin(np.pi * s)
    X = unit(p[1:] - p[:-1])
    Y = unit(np.cross(UP, X))
    Z = np.cross(X, Y)
    a = np.linspace(-.12, 1.12, k + 1) * np.pi
    j = R.normal(0, .007, (n, 3))
    def anneau(c, r):
        return c[:, None] + r * (np.cos(a)[None, :, None] * Y[:, None] + np.sin(a)[None, :, None] * Z[:, None]) - .035 * Z[:, None]
    P0, P1 = anneau(p[:-1] + j - X * .025, r * 1.1), anneau(p[1:] + j, r * .93)
    P2 = anneau(p[:-1] + j - X * .025, r * 1.1 - .016)
    c = (R.integers(0, 16, n)[:, None, None], (R.integers(0, 8, n) + (8 if meca else 0))[:, None, None])
    t = np.arange(k) / k
    uu, vv = (c[0] + .08 + .84 * np.stack([t, t, t + 1 / k, t + 1 / k], -1)) / 16, (c[1] + .08 + .84 * np.array([1, 0, 0, 1])) / 16
    uv = np.stack(np.broadcast_arrays(uu, vv), -1)
    S.quads("b32_tuile", np.stack([P0[:, :-1], P1[:, :-1], P1[:, 1:], P0[:, 1:]], 2)[:, :, ::-1], uv[:, :, ::-1])
    S.quads("b32_tuile", np.stack([P0[:, :-1], P0[:, 1:], P2[:, 1:], P2[:, :-1]], 2), uv)
    barres("mortier", (p[1:] + p[:-1]) / 2 - .06 * Z, X, Y, L / n / 2, r * 1.0, .05, .02)


def gouttiere(A, B, dehors, r=.075, pente=.03):
    """Gouttière pendante de zinc, crochets de fer."""
    A, B, D = np.asarray(A, "f8"), np.asarray(B, "f8"), np.r_[dehors, 0]
    L = np.linalg.norm(B - A)
    n = max(2, round(L / 1.1))
    s = np.arange(n + 1) / n
    p = A + (B - A) * s[:, None]
    p[:, 2] += -pente * s + R.normal(0, .006, n + 1)
    X = unit(B - A)
    a = np.linspace(-.04, 1.04, 9) * np.pi
    pr = lambda r: -np.cos(a)[:, None] * D - np.sin(a)[:, None] * UP  # noqa: E731
    q, qi = p[:, None] + r * pr(r), p[:, None] + (r - .005) * pr(r)
    sens = np.cross(X, UP) @ D > 0
    for Q, inv in ((q, False), (qi, True)):
        i, j = np.meshgrid(np.arange(n), np.arange(8), indexing="ij")
        ix = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        if inv != sens:
            ix = ix[::-1]
        uv = [np.stack([s[a] * L * DB / 2048, (NOMS.index("zinc") + .1 + b * .1) / NB], -1) for a, b in ix]
        S.quads("b32_metal", np.stack([Q[a] for a in ix], -2), np.stack(uv, -2))
    tube("zinc", p + r * D, .009, 6)
    m = max(2, round(L / .75))
    c = A + (B - A) * ((np.arange(m) + .5) / m)[:, None] - UP * pente * ((np.arange(m) + .5) / m)[:, None]
    barres("fer", c - UP * (r + .006), D, X, r * .8, .012, .003)
    barres("fer", c + D * (r + .004), UP, D, r * .9, .003, .012)
    return p


def enduit_plat(m, pts, rep=4.5):
    """Polygone 3D convexe en enduit répétable, repère local du plan."""
    p = np.asarray(pts, "f8")
    N = unit(np.cross(p[1] - p[0], p[2] - p[0]))
    e = unit(np.cross(UP, N)) if abs(N[2]) < .95 else np.array([1.0, 0, 0])
    f = np.cross(N, e)
    for i in range(1, len(p) - 1):
        q = p[[0, i, i + 1]]
        S.add(m, q, np.stack([q @ e / rep, -(q @ f) / rep], -1))


def souche(m, C, X, lx, ly, z0, z1, mitres=0):
    """Souche de cheminée : fût, couronnement en deux assises, mitres de terre cuite."""
    X = np.r_[unit(X), 0]
    Y = np.cross(UP, X)

    def bloc(a, b, c0, c1):
        o = np.r_[C, 0]
        k = [o + s * a / 2 * X + t * b / 2 * Y for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            u, v = k[i], k[(i + 1) % 4]
            enduit_plat(m, [u + UP * c0, v + UP * c0, v + UP * c1, u + UP * c1], 2.6)
        enduit_plat(m, [x + UP * c1 for x in k], 2.6)
        enduit_plat(m, [x + UP * c0 for x in k[::-1]], 2.6)
    bloc(lx, ly, z0, z1 - .22)
    bloc(lx + .08, ly + .08, z1 - .22, z1 - .12)
    bloc(lx + .18, ly + .18, z1 - .12, z1)
    for i in range(mitres):
        o = np.r_[C, 0] + X * lx * ((i + .5) / mitres - .5) + UP * z1
        a = np.arange(11) / 10 * 2 * np.pi
        c = np.cos(a)[:, None] * X + np.sin(a)[:, None] * Y
        for (r0, h0), (r1, h1) in (((.12, 0), (.09, .3)), ((.09, .3), (.12, .34)), ((.12, .34), (.11, .4)), ((.11, .4), (.0, .36))):
            q = np.stack([o + r0 * c[:-1] + UP * h0, o + r0 * c[1:] + UP * h0, o + r1 * c[1:] + UP * h1, o + r1 * c[:-1] + UP * h1], 1)
            j = R.integers(0, 16), R.integers(8, 16)
            t = np.arange(10) / 10
            S.quads("b32_tuile", q, np.stack([np.stack([(j[0] + .1 + .8 * x) / 16, np.full(10, (j[1] + y) / 16)], -1) for x, y in ((t, .9), (t + .1, .9), (t + .1, .1), (t, .1))], 1))


# --------------------------------------------------------------------------------------------------- atelier Greiner
def porte_atelier(P):
    u, z, w, h, _ = G_PORTE
    d, zt = -.24, z + h
    for s in (-1, 1):
        a, b = (u - w / 2, u - .004) if s < 0 else (u + .004, u + w / 2)
        pav(P, "porte", [a, b - .1], [a + .1, b], z + .02, zt, d - .05, d, .007)
        zz = np.array([z + .02, z + .62, z + 1.34, z + 1.5])
        pav(P, "porte", a + .1, b - .1, zz, zz + [.2, .1, .165, .09], d - .05, d - .002, .007)
        # panneaux bas, moulure en saillie
        for p0, p1 in ((z + .22, z + .62), (z + .72, z + 1.34)):
            pav(P, "porte", a + .1, b - .1, p0, p1, d - .04, d - .025, 0)
            pav(P, "porte", a + .16, b - .16, p0 + .06, p1 - .06, d - .03, d - .008, .012)
        # haut vitré
        xm = (a + b) / 2
        pav(P, "porte", xm - .013, xm + .013, z + 1.59, zt, d - .036, d - .006, .006)
        zz = np.arange(z + 1.95, zt - .1, .34)
        pav(P, "porte", a + .1, b - .1, zz - .013, zz + .013, d - .036, d - .008, .006)
        S.vitre("verre_fenetre", P.p(a + .09, z + 1.58, d - .034), np.r_[P.t, 0] * (b - a - .18), UP * (zt - z - 1.58), dict(piece=.31, rideau=0.0, store=0.0))
    pav(P, "porte", u - .03, u + .03, z + .02, zt, d - .01, d + .02, .008)
    pav(P, "fer", u + .06, u + .085, z + 1.12, z + 1.34, d - .0, d + .03, .004)
    pav(P, "fer", u + .05, u + .1, z + 1.02, z + 1.42, d - .004, d + .004, 0)
    pav(P, "gres", u - w / 2 - .05, u + w / 2 + .05, BAS, z + .015, -.3, .10, .02)


def greiner():
    A = [np.array(q) for q in ((62.85, 129.4), (69.1, 111.1), (78.3, 115.0), (72.6, 131.6))]
    P = Plan(A[0], A[1])
    F = Face("b32_greiner", P, 19.337, 2.54, 11.45)
    zm = 11.42
    pr = .20
    tr = [(u - w / 2, u + w / 2, z, z + h, pr + .06) for u, z, w, h in G_ET + G_RDC] + [(u - w / 2, u + w / 2, z, z + h, .12) for u, z, w, h in G_PET]
    pu, pz, pw_, ph, pa = G_PORTE
    tr.append((pu - pw_ / 2, pu + pw_ / 2, BAS, pz + ph, .30, False))
    F.mur(0, P.L, BAS, zm, tr)

    def travees(P, et, rdc, pet, pot, L, F, porte=None):
        for u, z, w, h in et:
            encadrer(P, "gres", u, z, w, h, .12, .03, appui="bois_gris")
            chassis(P, "chassis_gris", u, z, w, h, -pr, 4)
        for u, z, w, h in rdc:
            encadrer(P, "gres", u, z, w, h, .12, .03, appui="gres")
            chassis(P, "chassis_gris", u, z, w, h, -pr, 4)
        for u, z, w, h in pet:
            encadrer(P, "bois_gris", u, z, w, h, .06, .02)
            chassis(P, "chassis_gris", u, z, w, h, -.07, 1, vantaux=1)
        # poteaux de bois sur dé de pierre
        pt = np.array(pot)
        pav(P, "poteau", pt, pt + .3, 3.38, 11.0, -.04, .12 + R.normal(0, .004, len(pt)), .014)
        pav(P, "gres", pt - .04, pt + .34, BAS, 3.38, -.04, .17, .025)
        # frise : denticules de brique entre deux filets, interrompue par les poteaux
        for a, b in zip([0, *(pt + .3)], [*pt, L]):
            if b - a < .1:
                continue
            pav(P, "mortier", a, b, [6.66, 6.87], [6.71, 6.93], -.02, [.06, .075], .008)
            n = int((b - a) / .15)
            x = a + (np.arange(n) + .5) * (b - a) / n
            pav(P, "mortier", x - .04, x + .04, 6.71, 6.87, -.02, .05 + R.normal(0, .003, n), .006)
            # soubassement, coupé par la porte
            for c, d in ([(a, porte[0]), (porte[1], b)] if porte and a < porte[0] < b else [(a, b)]):
                F.relief(c, d, BAS, 3.6 + R.normal(0, .004), .035, 0, .03)
            if porte is None or not a < porte[0] < b:
                continue
        # sablière et planche de rive sous le toit
        pav(P, "bois_gris", 0, L, 10.86, 11.02, -.02, .16, .012)

    travees(P, G_ET, G_RDC, G_PET, G_POT, P.L, F, (pu - pw_ / 2 - .26, pu + pw_ / 2 + .26))
    # porte charretière
    U, Z = arc(F, pu, pw_, pz + ph, pa, 0, .30)
    claveaux(P, "gres", U, Z, .24, -.05, .055, 9)
    x0, x1, zi = pu - pw_ / 2, pu + pw_ / 2, pz + ph - pa
    zz = np.array([BAS, 3.45, 4.0, 4.5, 4.98])
    for s, a, b in ((-1, x0 - .24, x0), (1, x1, x1 + .24)):
        for i, (c, e) in enumerate(zip(zz, [*zz[1:], zi])):
            o = .06 * (i % 2)
            pav(P, "gres", a - o * (s < 0), b + o * (s > 0), c, e - .004, -.05, .05 + R.normal(0, .003), .008)
        pav(P, "gres", a - .06 * (s < 0) - .02, b + .06 * (s > 0) + .02, zi - .02, zi + .1, -.05, .08, .012)
    porte_atelier(P)
    # mur sud : non documenté, même dessin en deux travées
    Q = Plan(A[1], A[2])
    F2 = Face("b32_greiner", Q, 19.337, 2.54, 11.45, 2.25)
    k = lambda L: [(u - 2.25, *q) for u, *q in L if 2.6 < u < 11.0]  # noqa: E731
    et, rdc, pet = k(G_ET), k(G_RDC), k(G_PET)
    F2.mur(0, Q.L, BAS, zm, [(u - w / 2, u + w / 2, z, z + h, pr + .06) for u, z, w, h in et + rdc] + [(u - w / 2, u + w / 2, z, z + h, .12) for u, z, w, h in pet])
    travees(Q, et, rdc, pet, [.02, 4.0, 8.1], Q.L, F2)
    for a, b in ((2, 3), (3, 0)):
        enduit_plat("b32_enduit_gris", [np.r_[A[a], BAS], np.r_[A[b], BAS], np.r_[A[b], zm], np.r_[A[a], zm]])
    # toit en croupe : égout 11,05 débordant de 0,78, faîte 13,6
    c = sum(A) / 4
    E, deb = [], .78
    for i in range(4):
        n0, n1 = Plan(A[i - 1], A[i]).n, Plan(A[i], A[(i + 1) % 4]).n
        E.append(A[i] + np.linalg.solve(np.array([n0, n1]), [deb] * 2))
    E = [np.r_[e, 10.98] for e in E]
    m0, m1 = (A[0] + A[3]) / 2, (A[1] + A[2]) / 2
    ax = unit(m1 - m0)
    F0, F1 = np.r_[m0 + ax * 4.6, 13.6], np.r_[m1 - ax * 4.6, 13.6]
    for q, f in (([E[0], E[1], F1, F0], .06), ([E[1], E[2], F1], 0)):
        pan(q, "meca", .24, .38, fleche=f, fond=False)  # voliges plus bas
    pan([E[2], E[3], F0, F1], "droite", .5, .45, fleche=.06)
    pan([E[3], E[0], F0], "droite", .5, .45)
    faitage(F0, F1, .13, .38, True, .06)
    for e, f in ((E[0], F0), (E[1], F1), (E[2], F1), (E[3], F0)):
        faitage(e, f, .12, .38, True)
    # sous-face : voliges et chevrons apparents
    for i, PP in ((0, P), (1, Q)):
        a, b = E[i], E[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        T, N = np.r_[PP.t, 0], np.r_[PP.n, 0]
        pente = (13.6 - 10.98) / 5.4
        D = unit(-N + UP * pente)  # vers le haut du toit
        W = np.cross(T, D)
        W = W if W[2] > 0 else -W
        n = 7
        o = (a + b) / 2
        s = (np.arange(n) + .5) * .145
        barres("bois_gris", o + D * s[:, None] - W * .045, T, D, L / 2 - s * .8, .0715, .010, .002)
        nc = round(L / .52)
        x = (np.arange(nc) + .5) / nc * L - L / 2 + R.normal(0, .01, nc)
        x = x[abs(x) < L / 2 - .75]
        barres("bois_gris", o + T * x[:, None] + D * .53 - W * .115, D, T, .5, .04, .06, .006)
        pav(PP, "bois_gris", -.74, PP.L + .74, 10.80, 10.96, .735, .76, .004)
        g = gouttiere(np.r_[PP.p(-.78, 0, .84)[:2], 10.97], np.r_[PP.p(PP.L + .78, 0, .84)[:2], 10.97], PP.n, .08, .05)
    # descente à l'angle sud, en biais sous l'égout
    tube("zinc", [P.p(P.L + .1, 10.86, .84), P.p(P.L + .05, 10.62, .80), P.p(P.L - .22, 10.05, .16), P.p(P.L - .22, 9.7, .13), P.p(P.L - .22, BAS, .13)], .048)
    zc = np.array([4.0, 6.2, 8.4])
    pav(P, "fer", P.L - .28, P.L - .16, zc, zc + .03, -.01, .185, 0)


# --------------------------------------------------------------------------------------------------- no 4 rue du Jeu-de-Paume
def porche():
    P = Plan((64.077, 102.972), (58.827, 102.472))
    F = Face("b32_porche", P, 5.8, 2.54, 9.0, .5)
    L, dj = P.L, .5
    u, z, w, h, a = F_PORCHE
    # les deux murs se rejoignent à l'arête : rez-de-chaussée prolongé de COIN_P ici, de COIN_R sur la rue
    F.mur(-COIN_P, L, BAS, 5.95, [(u - w / 2, u + w / 2, BAS, z + h, .36, False)])
    U, Z = arc(F, u, w, z + h, a, 0, .36, False, 24)
    claveaux(P, "gres_brun", U, Z, .2, -.06, .03, 13)
    zi = z + h - a
    zz = np.linspace(BAS, zi, 5)
    for s, x0, x1 in ((-1, u - w / 2 - .2, u - w / 2), (1, u + w / 2, u + w / 2 + .2)):
        for i in range(4):
            o = .07 * (i % 2)
            pav(P, "gres_brun", x0 - o * (s < 0), x1 + o * (s > 0), zz[i], zz[i + 1] - .004, -.06, .025 + R.normal(0, .004), .012)
    # fond sombre derrière les planches
    pav(P, "noir", u - w / 2, u + w / 2, 2.7, z + h, -.36, -.345, 0)
    # vantaux : planches larges couchées à gauche, guichet, planches debout
    d, x0, x1 = -.30, u - w / 2, u + w / 2
    zp = np.array([2.88, 3.36, 3.84, 4.32, 4.80, 5.28, 5.72])
    pav(P, "porche", x0, 2.44, zp[:-1] + .004, zp[1:] - .004, d - .05, d + R.normal(0, .003, 6), .006)
    pav(P, "porche", [x0 + .02, 1.68, 2.36], [x0 + .13, 1.8, 2.46], 2.88, 5.7, d - .02, d + .035, .008)
    pav(P, "porche", [2.47, 3.38], [2.56, 3.5], 2.88, 5.7, d - .05, d + .02, .008)
    pav(P, "porche", 2.56, 3.38, 4.78, 4.9, d - .05, d + .018, .008)
    xs = np.linspace(2.56, 3.38, 6)
    pav(P, "porche", xs[:-1] + .003, xs[1:] - .003, 2.88, 4.77, d - .055, d - .02 + R.normal(0, .002, 5), .004)
    pav(P, "porche", xs[:-1] + .003, xs[1:] - .003, 4.9, 5.7, d - .055, d - .012, .004)
    xs = np.linspace(3.5, x1, 4)
    pav(P, "porche", xs[:-1] + .003, xs[1:] - .003, 2.88, 5.7, d - .055, d - .01 + R.normal(0, .002, 3), .004)
    pav(P, "porche", 2.58, 3.36, [3.15, 4.3], [3.27, 4.42], d - .03, d + .008, .006)
    pav(P, "fer", 2.56, 3.05, [3.19, 4.34], [3.23, 4.38], d - .0, d + .016, .002)
    pav(P, "fer", 3.24, 3.33, 3.76, 3.92, d - .02, d + .003, 0)
    pav(P, "fer", 3.26, 3.28, 3.78, 3.9, d - .0, d + .04, .003)
    pav(P, "gres_brun", x0 - .1, x1 + .1, BAS, 2.875, -.38, .06, .02)
    # contrefort à sommet en pente, assises de pierre
    zz = np.array([BAS, 3.1, 3.55, 4.05, 4.6, 5.05])
    dd = np.array([.50, .47, .455, .445, .43])
    pav(P, "gres_brun", 4.33 + R.normal(0, .006, 5), L + R.normal(0, .004, 5), zz[:-1] + .002, zz[1:] - .003, -.05, dd, .018)
    T, N = np.r_[P.t, 0], np.r_[P.n, 0]
    a, b = P.p((4.33 + L) / 2, 5.03, .44), P.p((4.33 + L) / 2, 5.8, .0)
    D = unit(b - a)
    k = np.array([.2, .6])
    barres("gres_brun", a + (b - a) * k[:, None] + [0, 0, .0], T, D, (L - 4.33) / 2, np.linalg.norm(b - a) * .205, .05, .015)
    for x, s in ((4.35, 1), (L - .02, -1)):
        q = [(x, 5.0, 0), (x, 5.0, .42), (x, 5.77, 0)]
        q = q if s > 0 else q[::-1]
        S.add("b32_porche", P.p(*np.array(q, "f8").T), F.uv([x + v[2] for v in q], [v[1] for v in q]))
    # encorbellement : sommiers, plancher, poutre de rive
    xs = np.array([.02, .95, 1.9, 2.85, 3.8, L - .2])
    pav(P, "porche", xs, xs + .18, 5.72, 5.93, -.05, dj - .06 + R.normal(0, .02, 6), .012)
    pav(P, "porche", [-COIN_P, -.09, -.04], L, [5.93, 5.93, 5.93], [5.955] * 3, [0, .17, .34], [.168, .338, dj], 0)
    pav(P, "porche", -.02, L + .01, 5.94, 6.27, dj - .3, dj + .045, .016)
    pav(P, "porche", -.03, L + .015, 6.275, 6.32, dj - .1, dj + .065, .01)
    pr = .14
    F.mur(0, L, 6.27, 9.0, [(q[0] - q[2] / 2, q[0] + q[2] / 2, q[1], q[1] + q[3], pr + .05) for q in F_ET], dj)
    for i, (x, zb, ww, hh) in enumerate(F_ET):
        encadrer(P, "chassis", x, zb, ww, hh, .07, .02, dj, "chassis", oreille=.0)
        chassis(P, "chassis", x, zb, ww, hh, dj - pr, 2, .6, (.85, .6)[i])
    for x, c, an in ((1.54 - .56, -1, 3), (1.54 + .56, 1, 5), (3.55 - .575, -1, 2.5), (3.55 + .575, 1, 6)):
        volet(P, x, 7.12, .60, 1.55, c, dj + .02, an)
    # joues de l'encorbellement
    W = Plan((58.827, 102.472), (58.72, 97.45))
    pr0 = [(1.08, 8.94), (.87, 9.68), (.54, 10.88), (.43, 11.27)]
    enduit_plat("b32_enduit_sombre", [W.p(W.L * .5, 11.3), W.p(W.L, 11.3), [58.93, 96.05, 11.4], [58.72, 99.61, 13.62]])
    FW = Face("b32_pignon", W, 11.265, 2.65, 17.9, 5.9)
    FW.quad((0, W.L, W.L, 0), (BAS, BAS, 11.35, 11.35), 0)
    enduit_plat("b32_enduit_sombre", [P.p(L, 5.94, dj), P.p(L, 5.94, 0), P.p(L, 9.0, 0), P.p(L, 9.0, dj)])
    enduit_plat("b32_enduit_sombre", [P.p(L, z_, d_) for d_, z_ in [(0, 8.9), *pr0[:1], *pr0[1:], (0, 11.6)]][::-1])
    enduit_plat("b32_enduit_sombre", [W.p(0, 11.3), W.p(W.L * .5, 11.3), [58.72, 99.61, 13.62]])
    # brisis : trois brisures, deux petites baies
    B = [(1.0, 1.94), (2.97, 3.95)]
    trou = lambda c: np.any([(np.abs((c[:, :2] - P.a) @ P.t - (a + b) / 2) < (b - a) / 2) & (c[:, 2] > 9.74) & (c[:, 2] < 10.95) for a, b in B], 0)  # noqa: E731
    for (d0, z0), (d1, z1) in zip(pr0[:-1], pr0[1:]):
        pan([P.p(-.38, z0, d0), P.p(L + .03, z0, d0), P.p(L + .03, z1, d1), P.p(-.38, z1, d1)], "ecaille", .165, .145, [trou])
        envers([P.p(-.38, z0, d0), P.p(.02, z0, d0), P.p(.02, z1, d1), P.p(-.38, z1, d1)])  # débord sur la rue
    dp = lambda z: np.interp(z, [q[1] for q in pr0], [q[0] for q in pr0])  # noqa: E731
    for a, b in B:
        df = .90
        pav(P, "bois_gris", [a, b - .15], [a + .15, b], 9.70, 10.86, .45, df, .008)
        pav(P, "bois_gris", a + .15, b - .15, [9.70, 10.62], [9.84, 10.86], .5, df - .004, .008)
        chassis(P, "chassis_gris", (a + b) / 2, 9.84, b - a - .3, .78, df - .07, 2, vantaux=1)
        pan([P.p(a - .16, 10.84, 1.02), P.p(b + .16, 10.84, 1.02), P.p(b + .16, 11.32, .42), P.p(a - .16, 11.32, .42)], "ecaille", .165, .145)
        pav(P, "bois_gris", a - .15, b + .15, 10.78, 10.835, .55, 1.0, .004)
    # égout : sous-face, planche de rive, gouttière, descente coudée
    pav(P, "bois_gris", -.36, L + .02, 8.90, 8.925, [dj, .69, .88], [.685, .875, 1.05], 0)
    gouttiere(P.p(-.4, 8.90, 1.14), P.p(L + .04, 8.90, 1.14), P.n, .07, .04)
    tube("zinc", [P.p(4.92, 8.84, 1.12), P.p(4.92, 8.62, 1.02), P.p(4.95, 8.4, dj + .1), P.p(4.95, 6.92, dj + .1), P.p(4.42, 6.5, dj + .12), P.p(4.37, 6.3, dj + .12), P.p(4.36, 5.88, dj + .12), P.p(4.28, 5.36, .07), P.p(4.27, BAS, .06)], .042)
    pav(P, "fer", 4.89, 5.01, [7.2, 8.3], [7.225, 8.325], dj, dj + .15, 0)
    # haut du toit
    X, Y = np.array([62.37, 99.98, 13.68]), np.array([58.72, 99.61, 13.68])
    n0, n1 = P.p(-.36, 11.25, .46), P.p(L + .05, 11.25, .46)
    e = np.array([66.37, 96.767, 11.72])
    pan([n0, n1, Y, X], "droite", .185, .17)
    pan([e, np.r_[n0[:2], 11.25], X], "droite", .185, .17)
    pan([[58.93, 96.05, 11.4], e, X, Y], "droite", .33, .3)
    faitage(X, Y)
    faitage(n0, X)
    # corps en retour, deux pans
    q = [np.array(v) for v in ((67.11, 94.69), (66.37, 96.77), (63.59, 95.77), (64.33, 93.7))]
    m0, m1 = np.r_[(q[0] + q[3]) / 2, 13.0], np.r_[(q[1] + q[2]) / 2, 13.0]
    x = np.r_[Plan(q[0], q[1]).n, 0] * .25 - UP * .2
    pan([np.r_[q[0], 11.78] + x, np.r_[q[1], 11.78] + x, m1, m0], "droite", .185, .17)
    pan([np.r_[q[2], 11.78], np.r_[q[3], 11.78], m0, m1], "droite", .33, .3)
    faitage(m0, m1)
    for i, j, m in ((3, 0, m0), (1, 2, m1)):
        enduit_plat("b32_enduit_gris", [np.r_[q[i], 9.0], np.r_[q[j], 9.0], np.r_[q[j], 11.78], m, np.r_[q[i], 11.78]])
    # fond sombre des combles, contre les jours vus de la rue
    pav(P, "noir", .02, L - .02, 9.0, 11.2, .30, .32, 0)
    # deux lucarnes en appentis
    for o, w_, Q, tri in (((61.27, 102.3), .66, P, (n0, n1, X)), ((64.15, 100.22), 1.2, Plan((71.647, 82.139), (64.238, 102.886)), (e, np.r_[n0[:2], 11.25], X))):
        o = np.array(o)
        nn = np.cross(np.subtract(tri[1], tri[0]), np.subtract(tri[2], tri[0]))
        zp = lambda q: tri[0][2] - ((q - tri[0][:2]) @ nn[:2]) / nn[2]  # noqa: E731
        lucarne(Q, (o - Q.a) @ Q.t, (o - Q.a) @ Q.n, w_, .6, float(zp(o)), float(zp(o - Q.n) - zp(o)))
    return P


def rue():
    P = Plan((71.647, 82.139), (64.238, 102.886))
    F = Face("b32_rue", P, 22.6, 2.54, 9.5)
    L, pr = P.L, .17
    zt = 9.2
    pu, pz, pw_, ph = R_PORTE
    et, rdc = [q[:4] for q in R_ET], R_RDC
    tr = [(u - w / 2, u + w / 2, z, z + h, pr + .05) for u, z, w, h in et + rdc] + [(pu - pw_ / 2, pu + pw_ / 2, BAS, pz + ph, .3), (R0 + 5.85, R0 + 6.35, 3.65, 4.17, .12)]
    F.mur(0, L + COIN_R, BAS, zt, tr)
    # l'étage avance de 50 cm au bout nord, au-dessus de la rue du porche
    F.quad((L + COIN_R, L + COIN_H, L + COIN_H, L + COIN_R), (5.94, 5.94, zt, zt), 0)
    enduit_plat("b32_enduit_sombre", [P.p(R0 + 5.85, 3.65, -.12), P.p(R0 + 6.35, 3.65, -.12), P.p(R0 + 6.35, 4.17, -.12), P.p(R0 + 5.85, 4.17, -.12)])
    # double bandeau de bois, posé par longueurs
    x = np.array([0, 3.9, 7.3, 11.27, 15.1, 18.8, L + COIN_H])
    dz = np.cumsum(R.normal(0, .006, 7))[:-1] * .6
    pav(P, "bandeau", x[:-1] + .003, x[1:] - .003, 5.9 + dz, 6.06 + dz, -.03, .09, .014)
    pav(P, "bandeau", x[:-1] + .003, x[1:] - .003, 6.10 + dz, 6.30 + dz, -.03, .06, .012)
    pav(P, "noir", 0, L + COIN_H - .02, 6.05, 6.11, -.02, .03, 0)
    for k, (u, z, w, h, clos) in enumerate(R_ET):
        encadrer(P, "chassis_gris", u, z, w, h, .08, .02, 0, "gres")
        chassis(P, "chassis", u, z, w, h, -pr, 2, .6, (.5, .7, .3, .8, .6)[k])
        if clos:
            volet(P, u - w / 2 + .01, z + .01, w / 2 - .015, h - .02, 1, -.045, 0, gonds=False)
            volet(P, u + w / 2 - .01, z + .01, w / 2 - .015, h - .02, -1, -.045, 0 if k else -3, gonds=False)
        else:
            volet(P, u - w / 2 - .02, z - .03, w / 2 + .02, h + .05, -1, .03, 3 + 4 * R.random())
            volet(P, u + w / 2 + .02, z - .03, w / 2 + .02, h + .05, 1, .03, 3 + 4 * R.random())
    for k, (u, z, w, h) in enumerate(rdc):
        encadrer(P, "gres_brun", u, z, w, h, .1, .015, 0, "gres_brun", .012)
        chassis(P, "chassis_gris", u, z, w, h, -pr, 2 if h > 1 else 1, 0, .2)
    u, z, w, h = rdc[1]
    volet(P, u - w / 2 - .02, z - .02, w / 2, h + .04, -1, .03, 5, "volet_clair", False)
    volet(P, u + w / 2 + .02, z - .02, w / 2, h + .04, 1, .03, 9, "volet_clair", False)
    n = 4
    zz = np.linspace(rdc[2][1] + .06, rdc[2][1] + .8, n)  # barreaux de la petite baie
    pav(P, "fer", rdc[2][0] - .33, rdc[2][0] + .33, zz - .008, zz + .008, -.09, -.074, .003)
    # porte à lames
    x0, x1 = pu - pw_ / 2, pu + pw_ / 2
    encadrer(P, "gres_brun", pu, 2.6, pw_, ph + .4, .2, .03, 0, None, .014)
    xs = np.linspace(x0, x1, 13)
    pav(P, "volet_clair", xs[:-1] + .003, xs[1:] - .003, 3.02, pz + ph, -.26, -.22 + R.normal(0, .002, 12), .005)
    for a in (3.25, 4.95):
        pav(P, "volet_clair", [x0 + .02, pu + .02], [pu - .02, x1 - .02], a, a + .14, -.23, -.19, .006)
    pav(P, "fer", pu + .05, pu + .09, 4.0, 4.18, -.22, -.17, .004)
    pav(P, "gres_brun", x0 - .1, x1 + .1, BAS, 3.01, -.32, .1, .02)
    tube("zinc", [P.p(.12, 8.95, .42), P.p(.12, 8.7, .3), P.p(.12, 8.45, .07), P.p(.12, BAS, .07)], .042)
    # combles de H0050 en retrait de la rive de tuiles
    a0, a1 = R0 + 2.1, L
    ba = [(R0 + 9.25, 10.0, 1.05, 1.3), (R0 + 2.85, 10.15, 1.05, 1.2)]
    G = Face("b32_rue", P, 22.6, 6.4, 13.36, 0)  # la même image, remontée sur la partie enduite
    G.uv = lambda u, z: np.stack(np.broadcast_arrays((np.asarray(u, "f8") * .97) / 22.6, (9.5 - (6.9 + (np.asarray(z, "f8") - 9.2) * .62)) / 6.96), -1)
    G.mur(a0, a1, 9.1, 11.45, [(u - w / 2, u + w / 2, z, z + h, .12) for u, z, w, h in ba], -.06)
    G.poly([(L, 9.1), (L + 1.0, 9.1), (L + .80, 9.68), (L + .47, 10.88), (L + .40, 11.27), (L, 11.45)], -.06)
    G.poly([(L, 8.92), (L + 1.05, 8.92), (L + 1.0, 9.1), (L, 9.1)], -.06)
    G.quad((a0, R0 + 4.31, R0 + 4.31, a0), (11.45, 11.45, 11.75, 11.75), -.06)
    for u, z, w, h in ba:
        encadrer(P, "bois_gris", u, z, w, h, .09, .02, -.06, "bois_gris")
        chassis(P, "chassis_gris", u, z, w, h, -.15, 2)
    pan([P.p(a0, 8.87, .40), P.p(L + .5, 8.87, .40), P.p(L + .5, 9.42, -.06), P.p(a0, 9.42, -.06)], "droite", .185, .17)
    pav(P, "bois_gris", a0, L + .5, 8.83, 8.86, [0, .18], [.175, .36], 0)
    # toit de H0051
    q = [np.array(v) for v in ((71.63, 82.19), (67.17, 94.66), (64.35, 93.66), (68.8, 81.18))]
    m0, m1 = np.r_[(q[0] + q[3]) / 2, 11.35], np.r_[(q[1] + q[2]) / 2, 11.35]
    Q = Plan(q[0], q[1])
    bas = 9.16 - .38 * (11.35 - 9.16) / 1.5 + .18
    e0, e1 = np.r_[Q.p(0, 0, .38)[:2], bas], np.r_[Q.p(Q.L, 0, .38)[:2], bas]
    pan([e0, e1, m1, m0], "droite", .18, .165, fleche=.10)
    pan([np.r_[q[2], 9.16], np.r_[q[3], 9.16], m0, m1], "droite", .33, .3, fleche=.10)
    faitage(m0, m1, fleche=.10)
    pav(P, "bois_gris", 0, a0, 8.74, 8.77, [0, .185], [.18, .36], 0)
    nc = 22
    xc = (np.arange(nc) + .5) / nc * a0
    barres("bois_gris", P.p(xc, 8.72, .16), np.r_[P.n, 0], np.r_[P.t, 0], .17, .035, .045, .005)
    gouttiere(P.p(-.05, 8.80, .46), P.p(a0, 8.80, .46), P.n, .065, .05)
    enduit_plat("b32_enduit_gris", [np.r_[q[3], BAS], np.r_[P.a, BAS], np.r_[P.a, 9.2], m0, np.r_[q[3], 9.16]])
    enduit_plat("b32_enduit_gris", [np.r_[q[1], 9.0], np.r_[q[2], 9.0], np.r_[q[2], 9.16], m1, np.r_[q[1], 9.16]])
    enduit_plat("b32_enduit_gris", [np.r_[q[2], BAS], np.r_[q[3], BAS], np.r_[q[3], 9.16], np.r_[q[2], 9.16]])  # arrière, supposé
    # souche contre le comble
    souche("b32_enduit_sombre", P.h(R0 + 5.815, -.465), P.t, 1.15, .55, 10.2, 14.15, 2)
    return P


def h52():
    P = Plan((76.0, 72.5), (71.53, 82.47))
    F = Face("b32_h52", P, 10.93, 2.7, 8.95)
    F.mur(0, P.L, BAS, 8.9, [(u - w / 2, u + w / 2, z, z + h, .2) for u, z, w, h in O_ET + O_RDC])
    pav(P, "bandeau", 0, P.L, [5.44, 5.62], [5.56, 5.76], -.02, [.08, .05], .012)
    for u, z, w, h in O_ET:
        encadrer(P, "chassis_gris", u, z, w, h, .09, .02, 0, "gres")
        chassis(P, "chassis", u, z, w, h, -.15, 2, .6, .5)
        for s in (-1, 1):
            volet(P, u + s * (w / 2 + .02), z - .02, w / 2, h + .04, s, .03, 4)
    for u, z, w, h in O_RDC:
        encadrer(P, "chassis_gris", u, z, w, h, .09, .02, 0, "gres")
        chassis(P, "chassis_blanc", u, z, w, h, -.15, 3, 0, .4)
        for s in (-1, 1):
            volet(P, u + s * (w / 2 + .02), z - .02, w / 2, h + .04, s, .03, 4, "volet_clair", False)
    q = [np.array(v) for v in ((76.0, 72.5), (71.53, 82.47), (63.32, 78.79), (67.06, 70.45), (73.7, 72.3))]
    for i, j in ((1, 2), (4, 0)):
        enduit_plat("b32_enduit_gris", [np.r_[q[i], BAS], np.r_[q[j], BAS], np.r_[q[j], 8.87], np.r_[q[i], 8.87]])
    # arrière et pignon sud, supposés : ferment le volume
    enduit_plat("b32_enduit_gris", [np.r_[q[2], BAS], np.r_[q[3], BAS], np.r_[q[3], 8.6], np.r_[q[2], 8.6]])
    enduit_plat("b32_enduit_gris", [np.r_[q[2], 8.6], np.r_[q[3], 8.6], [67.931, 70.693, 10.45], [64.138, 79.157, 10.45]])
    enduit_plat("b32_enduit_gris", [np.r_[q[3], BAS], np.r_[q[4], BAS], [73.7, 72.3, 11.643], [71.44, 71.67, 13.75], [67.931, 70.693, 10.45], np.r_[q[3], 8.6]])
    enduit_plat("b32_enduit_gris", [np.r_[q[4], 8.8], np.r_[q[0], 8.8], [75.028, 72.415, 10.5], [73.7, 72.3, 11.643]])
    # pignon nord de la fiche
    enduit_plat("b32_enduit_gris", [[71.53, 82.47, 8.8], [63.317, 78.789, 8.6], [64.138, 79.157, 10.45], [67.424, 80.63, 13.75], [70.69, 82.094, 10.5]])
    e = np.r_[P.n, 0] * .3 - UP * .35
    pan([np.array([75.998, 72.5, 8.86]) + e, np.array([71.53, 82.47, 8.86]) + e, [70.69, 82.094, 10.5], [75.028, 72.415, 10.5]], "droite", .185, .17, fleche=.05)
    pan([[70.69, 82.094, 10.5], [67.424, 80.63, 13.75], [71.44, 71.67, 13.75], [73.7, 72.3, 11.643], [75.028, 72.415, 10.5]], "droite", .2, .18)
    pan([[67.424, 80.63, 13.75], [64.138, 79.157, 10.45], [67.931, 70.693, 10.45], [71.44, 71.67, 13.75]], "droite", .34, .3)
    faitage([67.424, 80.63, 13.75], [71.44, 71.67, 13.75])
    gouttiere(P.p(0, 8.50, .38), P.p(P.L, 8.50, .38), P.n, .065)
    # comble bâti, souches : volumes de la fiche
    s = next(x for x in json.loads((ROOT / "data/buildings/H0052.json").read_text())["states"] if (x.get("from") or 0) <= 1932 < (x.get("to") or 9999))
    for f in s["extra_masses"][0]["faces"]:
        p = np.array(f["pts"], "f8")
        N = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(N) < 1e-6:
            continue
        N = unit(N)
        if f["material"] == "tuile_plate" and abs(N[2]) > .5 and np.ptp(p, 0).max() > .6:
            pan(p, "droite", .165, .15)
        elif f["material"].startswith("enduit"):
            enduit_plat("b32_enduit_sombre" if f["color"].lower() < "#8" else "b32_enduit_clair", p)
        elif f["material"] == "verre" and len(p) == 4 and abs(N[2]) < .3:
            k = max(range(4), key=lambda k: -abs(p[(k + 1) % 4][2] - p[k][2]) - p[k][2])
            o, x, y = p[k], p[(k + 1) % 4] - p[k], p[k - 1] - p[k]
            S.vitre("verre_fenetre", o, x, y, dict(piece=.6, rideau=.3, store=0.0))
        else:
            e = unit(p[1] - p[0])
            g = np.cross(N, e)
            v = (NOMS.index("chassis_gris" if f["material"] != "tuile_plate" else "noir") + .5) / NB
            for i in range(1, len(p) - 1):
                q3 = p[[0, i, i + 1]]
                S.add("b32_bois", q3, np.stack([(q3 @ e) * DB / 2048, v + np.clip(((q3 - p[0]) @ g) * .1, -.45, .45) / NB], -1))


def magasin():
    P = Plan((58.75, 97.6), (48.25, 93.52))
    F = Face("b32_pignon", P, 11.265, 2.65, 17.9)
    pf = [(0, 13), (2.2, 13), (5.3, 17.8), (7.7, 14.45), (9.2, 12.3), (11.265, 10)]
    for (a, za), (b, zb) in zip(pf[:-1], pf[1:]):
        F.quad((a, b, b, a), (BAS, BAS, zb, za), 0)
    # entre le rampant et la ligne droite du toit
    enduit_plat("b32_enduit_sombre", [P.p(u, z, -.03) for u, z in ((9.2, 12.3), (11.265, 10), (5.3, 17.8), (7.7, 14.45))])
    # retour du mur en surépaisseur, bloc gauche
    e = np.r_[P.n, 0] * -.4
    a, b = P.p(0, 13), P.p(2.2, 13)
    enduit_plat("b32_enduit_gris", [a, b, b + e, a + e])
    enduit_plat("b32_enduit_gris", [b + e, a + e, a + e - UP * 3.6, b + e - UP * 3.6][::-1])
    enduit_plat("b32_enduit_gris", [a + e, a, a - UP * 3.6, a + e - UP * 3.6][::-1])
    W = Plan((61.7, 84.2), (58.75, 97.6))
    enduit_plat("b32_enduit_gris", [W.p(0, BAS), W.p(W.L, BAS), W.p(W.L, 9.7), W.p(0, 7.95)])
    W = Plan((48.25, 93.52), (48.8, 81.5))
    enduit_plat("b32_enduit_gris", [W.p(0, BAS), W.p(W.L, BAS), W.p(W.L, 8.6), W.p(0, 10.05)])
    enduit_plat("b32_enduit_gris", [[48.8, 81.5, BAS], [61.7, 84.2, BAS], [61.7, 84.2, 7.85], [55.55, 82.9, 17.8], [48.8, 81.5, 8.552]])  # pignon sud, supposé
    o = np.r_[P.n, 0] * .07
    A, B, C, D = (np.array(v) for v in ((58.75, 97.6, 9.62), (53.81, 95.68, 17.8), (55.55, 82.9, 17.8), (61.7, 84.2, 7.85)))
    b = P.p(2.35, 13.0) + o
    pan([A + e, b + e, B + o, C, D], "droite", .29, .27)
    E, G = np.array((48.25, 93.52, 10.0)), np.array((48.8, 81.5, 8.552))
    pan([E + o, G, C, B + o], "droite", .5, .45)
    faitage(B + o, C, fleche=.12)
    # solin clair le long du rampant
    for p, q in ((P.p(2.2, 12.95), P.p(5.3, 17.75)), (P.p(5.3, 17.75), P.p(9.2, 12.28)), (P.p(9.2, 12.28), P.p(11.265, 9.98))):
        X = unit(q - p)
        L = np.linalg.norm(q - p)
        n = round(L / .7)
        s = (np.arange(n) + .5) / n
        barres("mortier", p + (q - p) * s[:, None] + np.r_[P.n, 0] * -.03, X, np.r_[P.n, 0], L / n / 2, .1, .05 + R.normal(0, .004, n), .015)
    # une seule souche à chapeau : croisement des photos de 1930 et 1942 (écart 0,07 degré)
    k = np.array([56.61, 92.44])
    souche("b32_enduit_gris", k, P.t, .42, .42, 12.2, 15.27)
    for s in (-1, 1):
        barres("mortier", [np.r_[k + P.t * s * .15, 15.44]], UP, np.r_[P.t, 0], .17, .035, .15, .005)
    barres("mortier", [np.r_[k, 15.65]], np.r_[P.t, 0], np.r_[P.n, 0], .25, .24, .045, .01)


def vues(noms):
    """Rendus de contrôle : photo calée à gauche, rendu à droite."""
    import tempfile

    import bpy
    from mathutils import Matrix

    from pose import axes
    v = json.loads((ROOT / "data" / "rue" / "vues.json").read_text())["vues"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(OUT))
    sc = bpy.context.scene
    if (OUT.parent / "sol.glb").exists():
        bpy.ops.import_scene.gltf(filepath=str(OUT.parent / "sol.glb"))
    bpy.ops.mesh.primitive_plane_add(size=600, location=(60, 110, 1.5))
    g = bpy.data.materials.new("sol")
    g.diffuse_color = (.2, .19, .17, 1)
    g.use_nodes = True
    g.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.2, .19, .17, 1)
    bpy.context.object.data.materials.append(g)
    cam = bpy.data.cameras.new("c")
    o = bpy.data.objects.new("c", cam)
    sc.collection.objects.link(o)
    sc.camera = o
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.85, .92, 1, 1)
    l = bpy.data.lights.new("s", "SUN")
    l.energy, l.angle, l.color = 2.2, .12, (1, .94, .85)
    s = bpy.data.objects.new("s", l)
    s.rotation_euler = (math.radians(48), 0, math.radians(-70))
    sc.collection.objects.link(s)
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 14, True, 3
    sc.render.threads_mode, sc.render.threads = "FIXED", 2
    sc.view_settings.view_transform = "Standard"
    libres = dict(greiner_pres=dict(x=58.6, y=117.5, z=4.6, heading=62, pitch=12, roll=0, fov=62), greiner_porte=dict(x=63.6, y=111.5, z=4.5, heading=65, pitch=8, roll=0, fov=60),
                  greiner_detail=dict(x=63.6, y=121.5, z=4.6, heading=70, pitch=10, roll=0, fov=50), porche_pres=dict(x=61.0, y=109.5, z=4.5, heading=182, pitch=14, roll=0, fov=58),
                  rue_pres=dict(x=71.0, y=101.5, z=4.5, heading=205, pitch=10, roll=0, fov=60), toits=dict(x=74, y=112, z=17, heading=205, pitch=-18, roll=0, fov=55),
                  r3_coin=dict(x=61.57, y=117.92, z=4.57, heading=183.17, pitch=-12.25, roll=0, fov=54),
                  coin_h50_ne=dict(x=62.0, y=112.5, z=4.6, heading=178, pitch=-14, roll=0, fov=70), coin_h50_ne_haut=dict(x=68.0, y=108.5, z=4.6, heading=212, pitch=14, roll=0, fov=70),
                  coin_h50_no=dict(x=54.5, y=107.0, z=4.6, heading=145, pitch=12, roll=0, fov=75), coin_magasin_no=dict(x=42.5, y=101.0, z=4.6, heading=135, pitch=14, roll=0, fov=75),
                  coin_h51_h52=dict(x=78.0, y=85.5, z=4.6, heading=258, pitch=10, roll=0, fov=80), coin_h52_se=dict(x=81.5, y=67.0, z=4.6, heading=315, pitch=14, roll=0, fov=75),
                  coin_greiner_s=dict(x=67.0, y=104.5, z=4.6, heading=17, pitch=12, roll=0, fov=80), coin_greiner_n=dict(x=57.0, y=135.0, z=4.6, heading=120, pitch=12, roll=0, fov=75),
                  greiner_haut=dict(x=55, y=108, z=13, heading=45, pitch=-8, roll=0, fov=60))
    for n in noms:
        ph = None
        if n in v:
            q = v[n]; q = q | dict(eye=q["c"])
            e = q.get("eye") or q.get("oeil") or [q["x"], q["y"], q["z"]]
            c, size = dict(x=e[0], y=e[1], z=e[2], heading=q["az"], pitch=q["el"], roll=0, fov=q["fov"]), (1200, 900)
            ech = 80
        elif n in libres:
            c, size = libres[n], (1430, 915) if n == "r3_coin" else (1200, 900)
        else:
            c = json.loads(next((ROOT / "data" / "poses").glob(n + ".json")).read_text())["camera"]
            ph = cv2.imread(str(next((ROOT / "web/public/data/images").glob(n + ".*"))))
            size = (ph.shape[1], ph.shape[0])
        ech = 70
        r, u, f = axes(c)
        o.matrix_world = Matrix([[*map(float, (r[i], u[i], -f[i], (c["x"], c["y"], c["z"])[i]))] for i in range(3)] + [[0, 0, 0, 1]])
        cam.sensor_fit, cam.angle, cam.clip_start, cam.clip_end = "HORIZONTAL", math.radians(c["fov"]), .05, 500
        cam.shift_x, cam.shift_y = -c.get("cx", 0) / size[0], c.get("cy", 0) / size[0]
        sc.render.resolution_x, sc.render.resolution_y = size
        sc.render.resolution_percentage = ech
        with tempfile.TemporaryDirectory() as d:
            sc.render.filepath = d + "/r.png"
            bpy.ops.render.render(write_still=True)
            im = cv2.imread(d + "/r.png")
        cv2.imwrite(str(TMP / f"{n}.jpg"), im if ph is None else np.hstack([cv2.resize(ph, im.shape[1::-1], interpolation=cv2.INTER_AREA), im]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(n, flush=True)


def main():
    a = sys.argv[1:]
    if a and a[0] == "--vues":
        return vues(a[1:] or ["jdp4-1930", "jdp4-1942-place", "jdp4-1942-porche", "greiner_pres"])
    ims = textures(a[1:] if a and a[0] == "--textures" else None)
    greiner()
    porche()
    rue()
    h52()
    magasin()
    M = {k: v for k, v in MATS.items() if k in S.g or any(k == q[0] for q in S.vitres)}
    ecrire(OUT, S, M, ims, "f3")
    print({k: len(v) // 1000 for k, v in ims.items()})
    print(S.ntri(), "triangles", {k: sum(len(x[0]) for x in v) for k, v in S.g.items()}, len(S.vitres), "verres", OUT.stat().st_size / 1e6, "Mo")


if __name__ == "__main__":
    main()
