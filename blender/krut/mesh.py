"""Noyau géométrique commun : accumule des triangles, sans dépendre de Blender.

Conventions
- repère local du projet (voir pipeline/config.py) : X est, Y nord, Z haut, mètres ;
- UV0 en mètres : la taille réelle de chaque matière est appliquée à l'affichage ;
- tint : couleur de la surface, sRGB 0..1 ou « #rrggbb », ou (K,3,3) : une couleur par sommet, fondue sur le triangle ;
- lm=True : grande surface éclairée par lightmap ; lm=False : petit détail éclairé par sommet.
"""
from __future__ import annotations

import math

import mapbox_earcut as earcut
import numpy as np


def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return tuple(c)


def triangulate(rings):
    """rings : [extérieur, trou, ...] en 2D -> indices de triangles (M,3)."""
    v = np.vstack([np.asarray(r, "f8") for r in rings])
    ends = np.cumsum([len(r) for r in rings]).astype("u4")
    return v, earcut.triangulate_float64(v, ends).reshape(-1, 3).astype(int)


class Mesh:
    """Sac de triangles non indexés, groupés par matière au moment de l'export."""

    def __init__(self):
        self.P, self.N, self.UV, self.T, self.M, self.LM, self.B = [], [], [], [], [], [], []
        self.bati = 0  # indice du bâtiment courant dans l'îlot (0 : rien)

    def tris(self, p, uv, mat, tint, n=None, lm=False):
        """p (K,3,3), uv (K,3,2), n (K,3,3) ou None (normales planes).

        Une teinte par sommet voyage à la suite de l'UV, en trois colonnes de plus : découpes et déformations l'interpolent."""
        fade = np.asarray(tint, "f8") if np.ndim(tint) == 3 else None
        p, uv = np.asarray(p, "f8").reshape(-1, 3, 3), np.asarray(uv, "f8").reshape(-1, 3, 2)
        if not len(p):
            return
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        ln = np.linalg.norm(fn, axis=1)
        ok = ln > 1e-10
        p, uv, fn = p[ok], uv[ok], fn[ok] / ln[ok, None]
        n = np.repeat(fn[:, None], 3, 1) if n is None else np.asarray(n, "f8").reshape(-1, 3, 3)[ok]
        k = len(p)
        self.P.append(p)
        self.UV.append(uv if fade is None else np.concatenate([uv, fade[ok]], -1))
        self.N.append(n)
        self.T.append(np.tile(rgb(tint), (k, 1)) if fade is None else fade[ok].mean(1))
        self.M += [mat] * k
        self.LM.append(np.full(k, bool(lm)))
        self.B.append(np.full(k, self.bati, "u2"))

    def poly(self, pts, mat, tint, uv=None, lm=True, holes=()):
        """Polygone plan 3D, trous possibles, sens direct vu de l'extérieur."""
        rings = [np.asarray(r, "f8") for r in (pts, *holes)]
        a = rings[0]
        n = sum(np.cross(a[i] - a[0], a[(i + 1) % len(a)] - a[0]) for i in range(1, len(a)))
        if np.linalg.norm(n) < 1e-9:
            return
        n = n / np.linalg.norm(n)
        ux = np.array([-n[1], n[0], 0.0])
        ux = np.array([1.0, 0, 0]) if np.linalg.norm(ux) < 1e-3 else ux / np.linalg.norm(ux)
        uy = np.cross(n, ux)
        v2, f = triangulate([np.stack([r @ ux, r @ uy], 1) for r in rings])
        v3 = np.vstack(rings)
        t = v3[f]
        flip = np.einsum("ij,j->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), n) < 0
        f[flip] = f[flip][:, ::-1]
        U = v2 if uv is None else np.vstack([np.asarray(q, "f8") for q in ([uv] if len(rings) == 1 else uv)])
        self.tris(v3[f], U[f], mat, tint, lm=lm)

    def quad(self, a, b, c, d, mat, tint, lm=False, uv0=(0.0, 0.0)):
        """Quadrilatère a, b, c, d en sens direct ; UV en mètres depuis a, u le long de ab."""
        a, b, c, d = (np.asarray(q, "f8") for q in (a, b, c, d))
        w, h = np.linalg.norm(b - a), np.linalg.norm(d - a)
        U = np.array([[0, 0], [w, 0], [w, h], [0, h]]) + uv0
        P = np.array([a, b, c, d])
        self.tris(P[[[0, 1, 2], [0, 2, 3]]], U[[[0, 1, 2], [0, 2, 3]]], mat, tint, lm=lm)

    def box(self, o, ex, ey, ez, mat, tint, skip="", lm=False):
        """Boîte d'origine o et d'arêtes ex, ey, ez (vecteurs, trièdre direct).

        skip : faces à omettre parmi « x X y Y z Z » (minuscule : côté origine)."""
        o, ex, ey, ez = (np.asarray(q, "f8") for q in (o, ex, ey, ez))
        F = dict(x=(o, ez, ey), X=(o + ex, ey, ez), y=(o, ex, ez), Y=(o + ey, ez, ex), z=(o, ey, ex), Z=(o + ez, ex, ey))
        for k, (p, u, v) in F.items():
            if k not in skip:
                self.quad(p, p + u, p + u + v, p + v, mat, tint, lm)

    def sweep(self, path, profile, mat, tint, closed=False, up=(0, 0, 1), caps=True, lm=False):
        """Balaye un profil [(d, z), ...] le long d'un chemin 3D : corniches, bandeaux, gouttières.

        d : saillie vers la droite du sens de marche (extérieur pour un anneau direct), z : hauteur.
        Le profil se lit de bas en haut côté extérieur. Angles en onglet."""
        path, up = [np.asarray(p, "f8") for p in path], np.asarray(up, "f8")
        n = len(path)
        seg = [(path[(i + 1) % n] - path[i]) for i in range(n if closed else n - 1)]
        seg = [s / np.linalg.norm(s) for s in seg]
        side = [np.cross(s, up) for s in seg]
        rows = []
        for i in range(n):
            i0, i1 = (i - 1) % len(seg) if closed else max(i - 1, 0), i % len(seg) if closed else min(i, len(seg) - 1)
            m = side[i0] + side[i1]
            m = m / max(np.linalg.norm(m), 1e-6)
            m = m / max(float(m @ side[i1]), 0.35)
            rows.append(np.array([path[i] + m * d + up * z for d, z in profile]))
        pl = np.r_[0, np.cumsum([math.dist(profile[k], profile[k + 1]) for k in range(len(profile) - 1)])]
        s = 0.0
        for i in range(len(seg)):
            A, B = rows[i], rows[(i + 1) % n]
            L = float(np.linalg.norm(path[(i + 1) % n] - path[i]))
            for k in range(len(profile) - 1):
                P = np.array([A[k], B[k], B[k + 1], A[k + 1]])
                U = np.array([[s, pl[k]], [s + L, pl[k]], [s + L, pl[k + 1]], [s, pl[k + 1]]])
                self.tris(P[[[0, 1, 2], [0, 2, 3]]], U[[[0, 1, 2], [0, 2, 3]]], mat, tint, lm=lm)
            s += L
        if caps and not closed and len(profile) > 2:
            self.poly(rows[0][::-1], mat, tint, lm=False)
            self.poly(rows[-1], mat, tint, lm=False)

    def extend(self, other: "Mesh"):
        for k in ("P", "N", "UV", "T", "M", "LM", "B"):
            getattr(self, k).extend(getattr(other, k))

    def arrays(self):
        """Tableaux mis bout à bout. T : teinte par triangle ; C (N,3,3) : teinte par sommet, présente seulement si un lot en porte."""
        if not self.P:
            return None
        a = dict(P=np.concatenate(self.P), N=np.concatenate(self.N), UV=np.concatenate([u[..., :2] for u in self.UV]), T=np.concatenate(self.T),
                 M=np.array(self.M), LM=np.concatenate(self.LM), B=np.concatenate(self.B))
        if any(u.shape[-1] > 2 for u in self.UV):
            a["C"] = np.concatenate([u[..., 2:] if u.shape[-1] > 2 else np.repeat(t[:, None], 3, 1) for u, t in zip(self.UV, self.T)])
        return a

    @property
    def ntris(self):
        return sum(len(p) for p in self.P)


class Frame:
    """Repère de façade : u le long du mur (gauche -> droite vu de la rue), z altitude, d saillie vers la rue."""

    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, "f8"), np.asarray(b, "f8")
        self.L = float(np.linalg.norm(self.b - self.a))
        t = (self.b - self.a) / self.L
        self.t, self.n, self.up = np.array([*t, 0]), np.array([t[1], -t[0], 0]), np.array([0, 0, 1.0])

    def __call__(self, u, z, d=0.0):
        return np.array([self.a[0], self.a[1], 0.0]) + self.t * u + self.up * z + self.n * d

    def box(self, m: Mesh, u, z, w, h, d0, d1, mat, tint, skip="", lm=False):
        """Bloc posé sur la façade : u, z coin bas gauche, saillie de d0 à d1. Face arrière omise."""
        m.box(self(u, z, d1), self.t * w, -self.n * (d1 - d0), self.up * h, mat, tint, skip + "Y", lm)
