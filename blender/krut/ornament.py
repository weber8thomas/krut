"""Outils de forme des façades et décor : bandeaux, corniches, chaînes d'angle, balcons, ferronneries.

Tout se dessine en coordonnées de façade (u, z, d) dans un repère `Local`, trièdre direct :
u le long du mur, z altitude, d saillie vers la rue. Une face écrite en sens direct vue de la rue
(u vers la droite, z vers le haut) regarde donc la rue.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import shapely

from .mesh import rgb

STONES = {"gres_taille", "gres_moellon", "pierre_claire"}  # celles que `salissure` assombrit
MATS = set("enduit_lisse enduit_ancien brique gres_taille gres_moellon pierre_claire beton carrelage bardage_bois bois_colombage bois_peint bois_brut metal_peint "
           "metal fer_forge zinc cuivre verre tuile_plate tuile_mecanique ardoise bitume gravier vegetal bac_acier pave_gres pave_beton dalle_granit bordure_granit "
           "asphalte terre herbe eau ecorce feuillage tissu enseigne enduit_vieux enduit_tombe enduit_torchis torchis brique_ancienne planche_noircie "
           "tuile_ancienne bois_ecaille dalle_usee pave_gres_roule pave_autobloquant dalle_beton pave_eventail potager terre_herbe enduit_gratte gravillon_lave".split())
ALIAS = dict(bois="bois_peint", pvc="metal_peint", tole="metal_peint", acier="metal", aluminium="metal", fonte="fer_forge", fer="fer_forge", gres="gres_taille", pierre="pierre_claire",
             enduit="enduit_lisse", tuile="tuile_plate", platre="enduit_lisse", stuc="enduit_lisse", crepi="enduit_gratte")


def matter(name):
    """Clé de matière du contrat ; les fiches écrivent parfois « bois » ou « tole »."""
    return name if name in MATS else ALIAS.get(name, "enduit_lisse")


# --------------------------------------------------------------------------- hasard et couleurs

def h01(*key):
    """Nombre de 0 à 1, toujours le même pour la même clé."""
    s = "|".join(f"{k:.3f}" if isinstance(k, float) else str(k) for k in key)
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=6).digest(), "big") / 2**48


def pick(seq, *key):
    return seq[min(int(h01(*key) * len(seq)), len(seq) - 1)]


def stone_of(f):
    """Pierre de la façade : celle des encadrements, sinon grès."""
    for o in f.get("openings", []):
        m = (o.get("surround") or {}).get("material")
        if m in ("gres_taille", "gres_moellon", "pierre_claire", "beton"):
            return m
    return f["wall"]["material"] if f["wall"]["material"] in ("pierre_claire", "gres_taille") else "gres_taille"


def shade(c, k, toward=None):
    """Couleur multipliée par k, ou mêlée à `toward` avec le poids k."""
    c = np.array(rgb(c))
    return tuple(np.clip(c * k if toward is None else c * (1 - k) + np.array(rgb(toward)) * k, 0, 1))


# --------------------------------------------------------------------------- repère local

class Local:
    """Repère posé sur un Mesh. Porte aussi le niveau de détail et la finesse (q, de 0,4 à 1)."""

    def __init__(self, m, o, t, n, lod=0, q=1.0, uv=(0.0, 0.0), seed=0):
        self.m, self.lod, self.q, self.uv, self.seed = m, lod, q, np.asarray(uv, "f8"), seed
        self.worn = self.peel = False  # mur bombé (usure) ; bois peint écaillé
        self.iron, self.z0 = 999.0, 0.0  # triangles permis par motif de ferronnerie, pied de façade
        self.o, self.R = np.asarray(o, "f8"), np.stack([np.asarray(t, "f8"), [0, 0, 1.0], np.asarray(n, "f8")])

    @classmethod
    def of(cls, m, F, lod=0, **kw):
        return cls(m, [F.a[0], F.a[1], 0.0], F.t, F.n, lod, **kw)

    @property
    def pitch(self):
        """Pas des motifs de ferronnerie, élargi quand la façade en compte beaucoup."""
        return 0.4 if self.iron > 90 else 0.52 if self.iron > 60 else 0.62

    def at(self, u=0.0, z=0.0, d=0.0, turn=0.0, uv=None):
        """Repère déplacé, puis tourné de `turn` radians autour de la verticale (u vers la rue si positif)."""
        c, s = math.cos(turn), math.sin(turn)
        t, up, n = self.R
        L = Local(self.m, self.o + np.array([u, z, d]) @ self.R, t * c + n * s, n * c - t * s, self.lod, self.q, self.uv + (u, z) if uv is None else uv, self.seed)
        L.iron, L.z0, L.peel = self.iron, self.z0, self.peel
        return L

    def skin_of(self, mat):
        mat = matter(mat)
        return "bois_ecaille" if self.peel and mat == "bois_peint" else mat

    def tris(self, p, uv, mat, tint, n=None, lm=False):
        mat, p = self.skin_of(mat), np.asarray(p, "f8").reshape(-1, 3, 3)
        if len(p):
            self.m.tris(self.o + p @ self.R, np.asarray(uv, "f8").reshape(-1, 3, 2) + self.uv, mat, tint,
                        None if n is None else np.asarray(n, "f8").reshape(-1, 3, 3) @ self.R, lm)

    def quads(self, q, mat, tint, uv=None, n=None, lm=False):
        """q (K,4,3) en sens direct. UV par défaut : les deux axes du plan le plus proche."""
        q = np.asarray(q, "f8").reshape(-1, 4, 3)
        if uv is None:
            uv = planar(q)
        i = [0, 1, 2, 0, 2, 3]
        self.tris(q[:, i], np.asarray(uv, "f8")[:, i], mat, tint, None if n is None else np.asarray(n)[:, i], lm)

    def box(self, u0, u1, z0, z1, d0, d1, mat, tint, skip="d", bevel=0.0, lm=False):
        """Bloc. skip : faces omises parmi u U z Z d D (minuscule : côté le plus petit). bevel : arêtes de devant abattues."""
        if u1 - u0 < 1e-4 or z1 - z0 < 1e-4 or d1 - d0 < 1e-4:
            return
        b = min(bevel, (u1 - u0) * 0.45, (z1 - z0) * 0.45, (d1 - d0) * 0.95)
        e = d1 - b
        F = dict(D=((u0 + b, z0 + b, d1), (u1 - b, z0 + b, d1), (u1 - b, z1 - b, d1), (u0 + b, z1 - b, d1)),
                 d=((u1, z0, d0), (u0, z0, d0), (u0, z1, d0), (u1, z1, d0)),
                 U=((u1, z0, e), (u1, z0, d0), (u1, z1, d0), (u1, z1, e)), u=((u0, z0, d0), (u0, z0, e), (u0, z1, e), (u0, z1, d0)),
                 Z=((u0, z1, e), (u1, z1, e), (u1, z1, d0), (u0, z1, d0)), z=((u0, z0, d0), (u1, z0, d0), (u1, z0, e), (u0, z0, e)))
        q = [F[k] for k in "DdUuZz" if k not in skip]
        if b > 0 and "D" not in skip:
            q += [((u0, z0, e), (u1, z0, e), (u1 - b, z0 + b, d1), (u0 + b, z0 + b, d1)),
                  ((u1, z0, e), (u1, z1, e), (u1 - b, z1 - b, d1), (u1 - b, z0 + b, d1)),
                  ((u1, z1, e), (u0, z1, e), (u0 + b, z1 - b, d1), (u1 - b, z1 - b, d1)),
                  ((u0, z1, e), (u0, z0, e), (u0 + b, z0 + b, d1), (u0 + b, z1 - b, d1))]
        self.quads(q, mat, tint, lm=lm)

    def poly(self, pts, mat, tint, holes=(), lm=False, d=None):
        """Polygone plan, trous possibles. d : saillie si les points sont donnés en (u, z)."""
        def w(r):
            r = np.asarray(r, "f8")
            return self.o + (r if r.shape[1] == 3 else np.c_[r, np.full(len(r), d or 0.0)]) @ self.R
        self.m.poly(w(pts), self.skin_of(mat), tint, lm=lm, holes=[w(h) for h in holes])

    def skin(self, rows, mat, tint, crease=35.0, closed=False, flip=False, lm=False, uvscale=None):
        """Peau tendue sur une grille (R,K,3). La face regarde du côté (sens K) x (sens R).

        crease : au-dessous de cet angle entre facettes, l'éclairage est lissé."""
        g = np.asarray(rows, "f8")
        if closed:
            g = np.concatenate([g, g[:, :1]], 1)
        R, K = g.shape[:2]
        A, B, C, D = g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]
        fn = np.cross(C - A, D - B)
        s = np.r_[0, np.linalg.norm(np.diff(g, axis=1), axis=2).mean(0).cumsum()]
        t = np.r_[0, np.linalg.norm(np.diff(g, axis=0), axis=2).max(1).cumsum()]
        S, T = np.meshgrid(s, t)
        uv = np.stack([S, T], -1)
        q = np.stack([A, B, C, D], 2).reshape(-1, 4, 3)
        w = np.stack([uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]], 2).reshape(-1, 4, 2)
        n = None
        if crease > 0:
            un = fn / np.maximum(np.linalg.norm(fn, axis=2, keepdims=True), 1e-12)
            cos = math.cos(math.radians(crease))
            pf, pu = (np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="wrap" if closed else "constant") for x in (fn, un))
            if closed:
                pf[[0, -1]] = pu[[0, -1]] = 0
            corners = []
            for dr, dk in ((0, 0), (0, 1), (1, 1), (1, 0)):
                acc = np.zeros_like(fn)
                for i in (0, 1):
                    for j in (0, 1):
                        sl = (slice(dr + i, dr + i + R - 1), slice(dk + j, dk + j + K - 1))
                        acc += pf[sl] * (np.einsum("rkc,rkc->rk", pu[sl], un) > cos)[..., None]
                corners.append(acc)
            n = np.stack(corners, 2)
            n = (n / np.maximum(np.linalg.norm(n, axis=3, keepdims=True), 1e-12)).reshape(-1, 4, 3)
        if flip:
            q, w = q[:, ::-1], w[:, ::-1]
            n = None if n is None else -n[:, ::-1]
        self.quads(q, mat, tint, w, n, lm)

    def tube(self, path, r, mat, tint, sides=6, closed=False, caps=True, up=None, r2=None, phase=0.5):
        """Barre de section régulière le long d'un chemin (u, z, d). r2 : demi-épaisseur en d si différente."""
        p = np.asarray(path, "f8")
        n = len(p)
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        ref = np.array([0, 0, 1.0]) if up is None else np.asarray(up, "f8")
        if abs(t @ ref).max() > 0.95:
            ref = np.array([1.0, 0, 0]) if abs(t[:, 0]).max() < 0.95 else np.array([0, 1.0, 0])
        x = np.cross(ref, t)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        y = np.cross(t, x)
        a = 2 * math.pi * (np.arange(sides) + phase) / sides
        g = p[:, None] + r * np.cos(a)[None, :, None] * x[:, None] + (r2 or r) * np.sin(a)[None, :, None] * y[:, None]
        if closed:
            g = np.concatenate([g, g[:1]])
        self.skin(g, mat, tint, 50 if sides > 4 else 0, closed=True)
        if caps and not closed:
            self.poly(g[0][::-1], mat, tint)
            self.poly(g[-1], mat, tint)

    def lathe(self, u, z, d, prof, mat, tint, sides=8, half=False, crease=40.0):
        """Tournage : prof [(rayon, hauteur), ...] de bas en haut. half : moitié côté rue seulement, ou l'angle dont elle déborde vers le mur."""
        e = 0.0 if half is True else float(half)
        a = np.linspace(-e, math.pi + e, sides // 2 + 1) if half else 2 * math.pi * (np.arange(sides) + 0.5) / sides
        r, h = np.asarray(prof, "f8").T
        g = np.stack([u - np.outer(r, np.cos(a)), z + np.repeat(h[:, None], len(a), 1), d + np.outer(r, np.sin(a))], -1)
        self.skin(g, mat, tint, crease, closed=not half)


def planar(q):
    n = np.abs(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]))
    ax = n.argmax(1)
    pairs = np.array([[2, 1], [0, 2], [0, 1]])[ax]
    return np.take_along_axis(q, pairs[:, None, :].repeat(4, 1), 2)


# --------------------------------------------------------------------------- polygones plans

def offset(pts, w, closed=True):
    """Décale une ligne de points (u, z) de w vers sa gauche (vers l'intérieur d'un anneau direct), onglets compris."""
    p = np.asarray(pts, "f8")
    e = np.diff(np.concatenate([p, p[:1]]) if closed else p, axis=0)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    nn = np.stack([-e[:, 1], e[:, 0]], 1)
    a, b = (np.roll(nn, 1, 0), nn) if closed else (np.concatenate([nn[:1], nn]), np.concatenate([nn, nn[-1:]]))
    m = a + b
    return p + m * (w / np.maximum((m * b).sum(1), 0.35))[:, None]


def rect(u0, u1, z0, z1):
    return np.array([(u0, z0), (u1, z0), (u1, z1), (u0, z1)], "f8")


def _cross(a, b):
    """Altitudes où les côtés de deux polygones se coupent."""
    p, r = a, np.roll(a, -1, 0) - a
    q, s = b, np.roll(b, -1, 0) - b
    den = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    w = q[None] - p[:, None]
    with np.errstate(all="ignore"):
        t = (w[..., 0] * s[None, :, 1] - w[..., 1] * s[None, :, 0]) / den
        v = (w[..., 0] * r[:, None, 1] - w[..., 1] * r[:, None, 0]) / den
    ok = (np.abs(den) > 1e-9) & (t > 1e-6) & (t < 1 - 1e-6) & (v > 1e-6) & (v < 1 - 1e-6)
    i, _ = np.nonzero(ok)
    return (p[i, 1] + t[ok] * r[i, 1]).tolist()


def fill(regions, holes=()):
    """Remplit des polygones simples percés de trous qui peuvent se chevaucher ou toucher les bords.

    regions : [(étiquette, polygone), ...], les suivantes recouvrent les précédentes. -> {étiquette: (M,3,2)}
    Découpe en tranches horizontales ; les triangles voisins partagent tous leurs sommets (pas de jour)."""
    P = [np.round(np.asarray(p, "f8"), 5) for _, p in regions] + [np.round(np.asarray(h, "f8"), 5) for h in holes]
    nr = len(regions)
    lo, hi = np.array([p.min(0) for p in P]), np.array([p.max(0) for p in P])
    zs = [z for p in P for z in p[:, 1].tolist()]
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if (lo[i] < hi[j]).all() and (lo[j] < hi[i]).all():
                zs += _cross(P[i], P[j])
    zs = np.unique(np.round(zs, 5))
    zs = zs[np.r_[True, np.diff(zs) > 2e-5]]
    A = np.concatenate(P)
    B = np.concatenate([np.roll(p, -1, 0) for p in P])
    own = np.repeat(np.arange(len(P)), [len(p) for p in P])
    up = A[:, 1] > B[:, 1]
    A[up], B[up] = B[up].copy(), A[up].copy()
    cells, live = [], {}  # cellule : [étiquette, z bas, z haut, (ug, ud) bas, (ug, ud) haut]
    for za, zb in zip(zs[:-1], zs[1:]):
        zm = (za + zb) / 2
        k = np.nonzero((A[:, 1] < zm) & (B[:, 1] > zm))[0]
        f = (B[k, 0] - A[k, 0]) / (B[k, 1] - A[k, 1])
        ua, ub = A[k, 0] + f * (za - A[k, 1]), A[k, 0] + f * (zb - A[k, 1])
        order = np.argsort((ua + ub) / 2, kind="stable")
        inside = np.zeros(len(P), bool)
        run, nxt = [], {}
        for a, i in enumerate(order):
            inside[own[k[i]]] ^= True
            if a + 1 < len(order):
                j = order[a + 1]
                if (ua[j] + ub[j]) - (ua[i] + ub[i]) < 4e-5:
                    continue
                lab = None if inside[nr:].any() or not inside[:nr].any() else int(np.nonzero(inside[:nr])[0][-1])
                L, R = (float(ua[i]), float(ub[i])), (float(ua[j]), float(ub[j]))
                if run and run[-1][0] == lab:
                    run[-1][2] = R
                else:
                    run.append([lab, run[-1][2] if run else L, R])
        for a, (lab, L, R) in enumerate(run):
            if lab is None:
                continue
            free = (a == 0 or run[a - 1][0] is None) and (a + 1 == len(run) or run[a + 1][0] is None)
            key = (lab, round(L[0], 4), round(R[0], 4))
            if free and abs(L[0] - L[1]) < 1e-6 and abs(R[0] - R[1]) < 1e-6:
                c = live.get(key)
                if c is None:
                    c = [lab, za, zb, (L[0], R[0]), (L[1], R[1])]
                    cells.append(c)
                c[2], c[4] = zb, (L[1], R[1])
                nxt[key] = c
            else:
                cells.append([lab, za, zb, (L[0], R[0]), (L[1], R[1])])
        live = nxt
    knots = {}
    for _, za, zb, a, b in cells:
        knots.setdefault(za, set()).update(a)
        knots.setdefault(zb, set()).update(b)
    knots = {z: np.array(sorted(s)) for z, s in knots.items()}

    def chain(z, a, b):
        s = knots[z]
        s = s[(s > a + 1e-5) & (s < b - 1e-5)]
        return [a, *s.tolist(), b] if b - a > 1e-5 else [a]

    out = {}
    for lab, za, zb, a, b in cells:
        lo_, hi_ = chain(za, *a), chain(zb, *b)
        i = j = 0
        T = []
        span = max(lo_[-1] - lo_[0], 1e-9), max(hi_[-1] - hi_[0], 1e-9)
        while i + 1 < len(lo_) or j + 1 < len(hi_):
            fi = (lo_[i + 1] - lo_[0]) / span[0] if i + 1 < len(lo_) else 9
            fj = (hi_[j + 1] - hi_[0]) / span[1] if j + 1 < len(hi_) else 9
            if fi <= fj:
                T.append(((lo_[i], za), (lo_[i + 1], za), (hi_[j], zb)))
                i += 1
            else:
                T.append(((hi_[j + 1], zb), (hi_[j], zb), (lo_[i], za)))
                j += 1
        out.setdefault(regions[lab][0], []).extend(T)
    return {k: np.array(v) for k, v in out.items()}


def plane(G, tri, d, mat, tint, lm=False, turn=False):
    """Pose à la saillie d des triangles (M,3,2) issus de `fill`. turn : matière tournée d'un quart de tour."""
    tri = np.asarray(tri)
    if len(tri):
        G.tris(np.concatenate([tri, np.full((*tri.shape[:2], 1), d)], -1), tri[..., ::-1] if turn else tri, mat, tint, lm=lm)


# Grands blocs des matières à joints (u, v, largeur, hauteur en mètres), lus sur l'image : entre deux joints.
SOLID = {"gres_taille": [(1.80, 1.965, 0.83, 0.29), (1.58, 0.985, 0.80, 0.32), (1.97, 0.665, 0.78, 0.29)],
         "dalle_granit": [(1.962, 1.370, 1.039, 0.39), (2.936, 0.470, 0.943, 0.42), (2.176, 2.220, 0.928, 0.41)]}


def whole(G, first, each=False):
    """Pierre d'un seul morceau : les triangles posés depuis le lot `first` prennent leur grain dans un bloc de la matière,
    sans ses joints. each : un bloc par triangle (peau faite de longues bandes) au lieu d'un par lot."""
    m = G.m
    k = sum(len(p) for p in m.P[:first]) if len(m.P) > first else 0
    for i in range(first, len(m.P)):
        n, uv = len(m.P[i]), m.UV[i]
        blocks_ = SOLID.get(m.M[k]) if n else None
        k += n
        if not blocks_:
            continue
        ax = 1 if each else (0, 1)
        a, b = uv[..., :2].min(ax, keepdims=True), uv[..., :2].max(ax, keepdims=True)
        s = b - a
        x, y, w, h = blocks_[int(h01(G.seed, "bloc", *np.round(m.P[i][0, 0], 2)) * len(blocks_)) % len(blocks_)]
        turn = s[..., 1:] > s[..., :1]
        q = np.where(turn, (uv[..., :2] - a)[..., ::-1], uv[..., :2] - a)
        s = np.where(turn, s[..., ::-1], s)
        r = np.minimum(1.0, (np.array([w, h]) / np.maximum(s, 1e-6)).min(-1, keepdims=True))
        m.UV[i] = np.concatenate([q * r + (x, y) + (np.array([w, h]) - s * r) * 0.5, uv[..., 2:]], -1)


# --------------------------------------------------------------------------- profils filants

def arc(d0, z0, d1, z1, n=4, hollow=False):
    """Quart de moulure entre deux points (d, z) : bombé (tore, talon) ou creux (cavet)."""
    a = np.linspace(0, math.pi / 2, n + 1)
    f, g = (1 - np.cos(a), np.sin(a)) if hollow else (np.sin(a), 1 - np.cos(a))
    return [(d0 + (d1 - d0) * x, z0 + (z1 - z0) * y) for x, y in zip(f, g)]


def cornice_profile(kind, h, d, lod=0):
    """Profil [(d, z)] de bas en haut, z de 0 à h, fermé contre le mur en haut."""
    n = 4 if lod == 0 else 2
    if kind == "simple" or lod > 0:
        return [(0, 0), (0.12 * d, 0), (0.12 * d, 0.25 * h), *arc(0.12 * d, 0.25 * h, 0.85 * d, 0.62 * h, n, True), (d, 0.66 * h), (d, h), (0, h)]
    if kind == "bois":  # caisson mouluré d'une maison ancienne
        return [(0, 0), (0.14 * d, 0), (0.14 * d, 0.13 * h), (0.2 * d, 0.15 * h), *arc(0.2 * d, 0.17 * h, 0.55 * d, 0.45 * h, n, True),
                (0.6 * d, 0.46 * h), (0.6 * d, 0.56 * h), *arc(0.62 * d, 0.58 * h, 0.9 * d, 0.8 * h, n), (d, 0.82 * h), (d, h), (0, h)]
    a = [(0, 0), (0.07 * d, 0), (0.07 * d, 0.1 * h), (0.1 * d, 0.12 * h), *arc(0.1 * d, 0.13 * h, 0.24 * d, 0.24 * h, n)]
    if kind in ("denticules", "modillons"):  # bandeau lisse derrière les blocs, puis larmier
        a += [(0.24 * d, 0.56 * h), (0.72 * d, 0.58 * h)]
    else:
        a += [(0.3 * d, 0.27 * h), (0.3 * d, 0.36 * h), *arc(0.32 * d, 0.38 * h, 0.55 * d, 0.55 * h, n, True), (0.72 * d, 0.57 * h)]
    return a + [(0.72 * d, 0.55 * h), (0.76 * d, 0.55 * h), (0.76 * d, 0.73 * h), (0.79 * d, 0.75 * h),
                *arc(0.79 * d, 0.76 * h, 0.97 * d, 0.92 * h, n, True), (d, 0.93 * h), (d, h), (0, h)]


def band_profile(kind, h, d):
    if kind == "tore":
        a = np.linspace(-math.pi / 2, math.pi / 2, 7)
        return [(0, 0), *((d * math.cos(x), h / 2 + h / 2 * math.sin(x)) for x in a), (0, h)]
    if kind == "cavet":
        return [(0, 0), (0.2 * d, 0), *arc(0.2 * d, 0.1 * h, 0.9 * d, 0.7 * h, 4, True), (d, 0.72 * h), (d, h * 0.95), (0, h)]
    if kind == "larmier":
        return [(0, 0), (0.3 * d, 0), (0.3 * d, 0.3 * h), *arc(0.3 * d, 0.32 * h, 0.7 * d, 0.5 * h, 3), (0.86 * d, 0.5 * h), (0.86 * d, 0.46 * h),
                (d, 0.46 * h), (d, 0.8 * h), (0, h)]
    b = min(0.012, h * 0.2, d * 0.4)
    return [(0, 0), (d - b, 0), (d, b), (d, h - b), (d - b, h), (0, h)]


def cuts(L, step):
    n = max(1, math.ceil(L / step - 1e-6))
    return np.linspace(0, 1, n + 1)


# Haut du mur en ligne brisée [[u, z], ...] : pignons, gradins, décrochements.

def top_at(f, u):
    """Altitude du haut de la façade f à l'abscisse u."""
    t = f.get("top")
    if not t:
        return f["z1"]
    z = [a[1] + (b[1] - a[1]) * (min(max(u, a[0]), b[0]) - a[0]) / (b[0] - a[0]) for a, b in zip(t, t[1:]) if b[0] - a[0] > 1e-6 and a[0] - 1e-6 <= u <= b[0] + 1e-6]
    return min(z) if z else t[0][1] if u < t[0][0] else t[-1][1]


def skyline(f, L):
    """Ligne de haut nettoyée, de 0 à L ; None si le mur finit à l'horizontale à z1."""
    t = f.get("top")
    if not t or len(t) < 2:
        return None
    p = [[min(max(float(u), 0.0), L), min(float(z), f["z1"])] for u, z in t]
    if p[0][0] > 1e-3:
        p.insert(0, [0.0, p[0][1]])
    if p[-1][0] < L - 1e-3:
        p.append([L, p[-1][1]])
    p[0][0], p[-1][0] = 0.0, L
    return [q for i, q in enumerate(p) if i == 0 or math.dist(q, p[i - 1]) > 1e-3]


def above(top, z):
    """Intervalles de u où le mur n'atteint pas l'altitude z."""
    out = []
    for (a, p), (b, q) in zip(top, top[1:]):
        if b - a < 1e-6 or min(p, q) >= z:
            continue
        x = a + (b - a) * (z - p) / (q - p) if max(p, q) > z else None
        out.append((a, b) if x is None else (a, x) if p < z else (x, b))
    return out


def crest(G, top, L, c, mat, tint, ends=(None, None)):
    """Corniche qui suit le haut du mur : droite sur les parties plates, rampante sur les pentes, coupée aux gradins."""
    runs, cur = [], [top[0]]
    for a, b in zip(top, top[1:]):
        if b[0] - a[0] < 0.15 * abs(b[1] - a[1]):
            runs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    h, prof = c["h"], cornice_profile(c.get("profile", "simple"), c["h"], c["d"], max(G.lod, 1))
    for r in [*runs, cur]:
        if len(r) < 2 or r[-1][0] - r[0][0] < 0.12:
            continue
        a, b = r[0][0], r[-1][0]
        if max(z for _, z in r) - min(z for _, z in r) < 0.01:
            S = G.at(a, 0, 0, uv=G.uv + (a, 0))
            cornice(S, b - a, r[0][1], c, mat, tint, (ends[0] if a < 1e-3 else None, ends[1] if b > L - 1e-3 else None))
            continue
        ln, rows = np.array(r, "f8"), []
        k = [math.hypot(1.0, (q[1] - p[1]) / (q[0] - p[0])) for p, q in ((ln[0], ln[1]), (ln[-2], ln[-1]))]
        for p, y in prof:
            o = offset(ln, y - h, False)
            o[0], o[-1] = (a, ln[0, 1] + (y - h) * k[0]), (b, ln[-1, 1] + (y - h) * k[1])  # bouts coupés d'aplomb
            rows.append(np.c_[o, np.full(len(o), p)])
        g = np.stack(rows)
        G.skin(g, mat, tint, 30)
        G.poly(g[:, 0], mat, tint)
        G.poly(g[:, -1][::-1], mat, tint)


def parapet(G, top, L, mat, tint, t=0.35):
    """Dessus, redents et dos d'un mur qui dépasse du toit (pignon à gradins ou chantourné)."""
    e = 0.006  # au-dessus des raccords que le module des toits pose à la même altitude
    G.quads([[(a[0], a[1] + e, 0), (b[0], b[1] + e, 0), (b[0], b[1] + e, -t), (a[0], a[1] + e, -t)] for a, b in zip(top, top[1:])], mat, tint)
    z0, z1 = min(z for _, z in top), max(z for _, z in top)
    if z1 - z0 > 0.05:
        tri = fill([("dos", rect(0, L, z0, z1))], [lid(top, z1)]).get("dos")
        if tri is not None:
            plane(G, tri[:, ::-1], -t, mat, tint)


def lid(top, z1):
    """Partie à retirer au-dessus de la ligne de haut."""
    return np.array([*top, (top[-1][0] + 1, top[-1][1]), (top[-1][0] + 1, z1 + 1), (-1, z1 + 1), (-1, top[0][1])], "f8")


class Cut(float):
    """Onglet fermé par une face : la façade voisine porte un autre relief à cette hauteur."""


def closed(e):
    return e is None or isinstance(e, Cut)


def sunk(G, prof):
    """Profil d'une moulure ; sur un mur bombé, ce qui touche le mur s'y enfonce d'un centimètre."""
    p = np.array(prof, "f8")
    if G.worn:
        p[p[:, 0] < 1e-6, 0] = -0.012
    return p


def run(G, u0, u1, z, prof, mat, tint, d0=0.0, end0=None, end1=None, step=3.0, crease=35.0, lm=False):
    """Moulure horizontale de u0 à u1. end0, end1 : None pour une coupe droite fermée, sinon tangente de
    l'onglet (saillie x tangente ajoutée à la longueur), pour rejoindre la moulure de la façade voisine."""
    p = sunk(G, prof)
    ts = cuts(u1 - u0, step if G.lod == 0 else 99)
    a, b = u0 - p[:, 0] * (end0 or 0), u1 + p[:, 0] * (end1 or 0)
    g = np.stack([a[:, None] * (1 - ts) + b[:, None] * ts, np.repeat(z + p[:, 1:], len(ts), 1), np.repeat(d0 + p[:, :1], len(ts), 1)], -1)
    G.skin(g, mat, tint, crease, lm=lm)
    if closed(end0):
        G.poly(g[:, 0], mat, tint)
    if closed(end1):
        G.poly(g[:, -1][::-1], mat, tint)


def wrap(G, plan, z, prof, mat, tint, crease=35.0, caps=(True, True), ends=(None, None)):
    """Moulure le long d'un tracé en plan [(u, d), ...] de gauche à droite, angles en onglet (retours, oriels, frontons).
    ends : tangentes des onglets aux deux bouts, comme dans `run`."""
    pl, p = np.asarray(plan, "f8"), sunk(G, prof)
    g = np.stack([np.concatenate([o := offset(pl, a, False), np.full((len(pl), 1), z + b)], 1)[:, [0, 2, 1]] for a, b in p])
    g[:, 0, 0] -= g[:, 0, 2] * (ends[0] or 0)
    g[:, -1, 0] += g[:, -1, 2] * (ends[1] or 0)
    G.skin(g, mat, tint, crease)
    if caps[0]:
        G.poly(g[:, 0], mat, tint)
    if caps[1]:
        G.poly(g[:, -1][::-1], mat, tint)


def free(L0, L1, blocks, eps=0.02):
    """Parties de [L0, L1] hors des intervalles `blocks`."""
    out, s = [], L0
    for a, b in sorted(blocks):
        if min(a, L1) - s > eps:
            out.append((s, min(a, L1)))
        s = max(s, b)
    if L1 - s > eps:
        out.append((s, L1))
    return out


# --------------------------------------------------------------------------- corniches et chaînes

def cornice(G, L, z1, c, mat, tint, ends=(None, None), spans=None):
    """Corniche sous z1, sur [0, L] ou sur les parties `spans`."""
    h, d, kind = c["h"], c["d"], c.get("profile", "simple")
    prof = cornice_profile(kind, h, d, G.lod)
    for a, b in spans or [(0, L)]:
        run(G, a, b, z1 - h, prof, mat, tint, end0=ends[0] if a == 0 else None, end1=ends[1] if b == L else None, step=2.4)
        if G.lod == 0:
            cornice_blocks(G, a, b, z1, c, mat, tint)


def cornice_blocks(G, a, b, z1, c, mat, tint):
    """Denticules ou modillons sous le larmier, entre a et b."""
    h, d, zz = c["h"], c["d"], z1 - c["h"]
    if c.get("profile") == "denticules":
        w = max(0.06, 0.2 * h)
        n = max(1, round((b - a) / (w * 1.65)))
        u = a + (b - a) / n * (np.arange(n) + 0.5)
        blocks(G, u - w / 2, u + w / 2, zz + 0.29 * h, zz + 0.55 * h, 0.2 * d, 0.56 * d, mat, tint)
    elif c.get("profile") == "modillons":
        n = max(1, round((b - a) / max(0.45, 1.05 * h)))
        for i in range(n):
            corbel(G, a + (b - a) / n * (i + 0.5), zz + 0.57 * h, 0.24 * h, 0.3 * h, 0.24 * d, 0.68 * d, mat, tint, n=4)


def blocks(G, u0, u1, z0, z1, d0, d1, mat, tint):
    """Suite de petits blocs identiques (denticules) : face, joues, dessous."""
    u0, u1 = np.asarray(u0), np.asarray(u1)
    c = lambda u, z, d: np.stack([u, np.full_like(u, z), np.full_like(u, d)], -1)  # noqa: E731
    q = [[c(u0, z0, d1), c(u1, z0, d1), c(u1, z1, d1), c(u0, z1, d1)], [c(u0, z0, d0), c(u1, z0, d0), c(u1, z0, d1), c(u0, z0, d1)],
         [c(u1, z0, d1), c(u1, z0, d0), c(u1, z1, d0), c(u1, z1, d1)], [c(u0, z0, d0), c(u0, z0, d1), c(u0, z1, d1), c(u0, z1, d0)]]
    G.quads(np.stack([np.stack(x, 1) for x in q], 1).reshape(-1, 4, 3), mat, tint)


# Profils de console (saillie, hauteur) en fractions, du pied au sommet, relevés sur photo.
CORBELS = {
    "volute": [(0.0, -1.0), (0.14, -0.96), (0.23, -0.915), (0.25, -0.86), (0.25, -0.79), (0.26, -0.72), (0.295, -0.64), (0.36, -0.565), (0.46, -0.5),
               (0.59, -0.455)],  # la suite est l'arc de la volute
    "lobe": [(0.0, -1.0), (0.12, -0.99), (0.24, -0.95), (0.33, -0.87), (0.37, -0.78), (0.42, -0.7), (0.51, -0.635), (0.62, -0.6), (0.7, -0.59), (0.7, -0.555), (0.8, -0.535),
             (0.91, -0.46), (0.96, -0.36), (0.94, -0.26), (0.91, -0.215), (0.925, -0.185), (0.955, -0.16), (0.955, 0.0)],
}


def band(G, x, Q, w, e, mat, tint):
    """Filet en relief de e sur une joue de console, au plan u = x : suit la ligne Q (d, z), son bord droit sur la ligne."""
    q, s = np.asarray(Q, "f8"), 1 if e > 0 else -1
    w = np.broadcast_to(w, len(q))
    m = offset(q, 1.0, False) - q
    m = q + m * (np.minimum(1, 1.4 / np.linalg.norm(m, axis=1)) * w)[:, None]
    f = lambda p, y: np.c_[np.full(len(p), x + y), p[:, 1], p[:, 0]]  # noqa: E731
    G.skin([f(q, 0), f(q, e), f(m, e), f(m, 0)][:: s], mat, tint, 40)


def scroll_corbel(G, u, z, w, h, d0, D, mat, tint, style):
    """Console vue de près. volute : face à deux canaux, filet qui s'enroule sur les joues, rouleau couché au pied.
    lobe : gorge, lobe et tablette lisses, cercle gravé sur les joues."""
    near = z + G.o[2] < G.z0 + 6.5  # au-dessus : même silhouette, moins de pans, pas de filet sur les joues
    s = np.array(CORBELS[style]) * (D, h)
    eye, r0 = np.array([0.985 * D - 0.2 * h, -0.2 * h]), 0.2 * h
    if style == "volute":
        s = np.concatenate([s, eye + r0 * np.array([(math.cos(q), math.sin(q)) for q in (-1.35, -0.9, -0.45, 0.0, 0.45, 0.85)]), [(eye[0] + 0.74 * r0, 0.0)]])
    t = np.arange(0, len(s) - 0.9, 0.5)  # courbe passant par les points
    T = np.gradient(s, axis=0) * 0.5
    i = np.minimum(t.astype(int), len(s) - 2)
    v = (t - i)[:, None]
    p = (2 * v**3 - 3 * v**2 + 1) * s[i] + (v**3 - 2 * v**2 + v) * T[i] + (3 * v**2 - 2 * v**3) * s[i + 1] + (v**3 - v**2) * T[i + 1]
    if style == "lobe":  # arêtes franches de la tablette et du ressaut
        p = p[(t % 1 == 0) | (t < 7.6) | ((t > 10) & (t < 13))]
    keep = shapely.LineString(p).simplify(0.0025 if near else 0.008).coords  # une facette là où la courbe tourne
    keep = np.array([k for k, q in enumerate(p) if tuple(q) in set(keep)])
    p, t = p[keep], t[keep] if len(t) >= keep.max() + 1 and style == "volute" else np.zeros(len(keep))
    y = p[:, 1] / h
    n = np.gradient(p, axis=0)
    n = np.c_[n[:, 1], -n[:, 0]] / np.linalg.norm(n, axis=1)[:, None]
    cut = 0.028 * np.clip((y + 0.78) / 0.06, 0, 1) * np.clip((-0.05 - y) / 0.06, 0, 1) if style == "volute" else 0 * y
    U = ((-1, 0), (-0.76, 0), (-0.58, 0.9), (-0.26, 0.9), (-0.08, 0), (0.08, 0), (0.26, 0.9), (0.58, 0.9), (0.76, 0), (1, 0)) if style == "volute" else ((-1, 0), (1, 0))
    if not near and style == "volute":
        U = ((-1, 0), (-0.8, 0), (-0.42, 1), (0, 0), (0.42, 1), (0.8, 0), (1, 0))
    g = np.stack([np.stack([np.full(len(p), u + x * w / 2), z + p[:, 1] - e * cut * n[:, 1], d0 + np.maximum(p[:, 0] - e * cut * n[:, 0], 0)], -1) for x, e in U], 1)
    G.skin(g, mat, tint, 40)
    side = np.concatenate([p, [(0, 0)]])
    dz = lambda q: np.asarray(q) + (d0, z)  # noqa: E731
    for x in (-1, 1):
        X = u + x * w / 2
        G.poly(np.c_[np.full(len(side), X), z + side[:, 1], d0 + side[:, 0]][::-x], mat, tint)
        if not near:
            continue
        if style == "lobe":
            c, r = np.array([0.66 * D, -0.36 * h]), 0.15 * h
            a = np.linspace(0, 2 * math.pi, 15)
            band(G, X, dz(c + r * np.c_[np.cos(a), np.sin(a)]), 0.012, x * 0.007, mat, shade(tint, 0.94))
            continue
        c, a = eye, np.linspace(-1.35, 3.4 * math.pi, 21)
        r = r0 * (1 - 0.72 * np.clip((a - 0.4) / (3.4 * math.pi - 0.4), 0, 1))
        front = p[(y > -0.77) & (t < len(CORBELS[style]) - 0.4)]
        Q = np.concatenate([front, c + r[:, None] * np.c_[np.cos(a), np.sin(a)]])
        band(G, X, dz(Q), np.concatenate([np.full(len(front), 0.034), np.linspace(0.034, 0.016, len(a))]), x * 0.014, mat, tint)
        q = np.linspace(0, 2 * math.pi, 8)[:-1]
        e = [np.c_[np.full(7, X + x * o), z + c[1] + k * np.sin(q), d0 + c[0] + k * np.cos(q)] for k, o in ((0.045 * h, 0), (0.038 * h, 0.016), (0.0, 0.022))]
        G.skin(np.stack(e)[:, :: -x], mat, tint, 50, closed=True)
    if style == "volute":  # rouleau du pied
        N = 7 if near else 5
        a = np.linspace(-0.72, 0.72, N) * math.pi
        c, r = (d0 + 0.2 * D + 0.01, z - 0.845 * h), 0.078 * h
        L = [(-1, -0.018, 0.75), (-1, -0.01, 1.0), (1, 0.01, 1.0), (1, 0.018, 0.75)]
        R = np.stack([np.c_[np.full(N, u + x * w / 2 + e), c[1] + r * k * np.sin(a), c[0] + r * k * np.cos(a)] for x, e, k in L], 1)
        G.skin(R, mat, shade(tint, 1.04), 50)
        G.poly(R[::-1, 0], mat, tint)
        G.poly(R[:, -1], mat, tint)


def corbel(G, u, z, w, h, d0, d1, mat, tint, n=5, ribs=False, style=None):
    """Console, dessus à l'altitude z : profil en S extrudé sur la largeur w. ribs : console vers 1900, à volute enroulée,
    deux canaux sur la face et un œil sur chaque joue. style : « volute » ou « lobe », voir scroll_corbel."""
    D = d1 - d0
    if G.lod == 0 and (style or ribs and z + G.o[2] < G.z0 + 6):
        scroll_corbel(G, u, z, w, min(h, 0.9) if ribs else h, d0, D, mat, tint, style or "volute")
        return
    if ribs:
        near = z + G.o[2] < G.z0 + 9
        h = min(h, 0.86)
        s = np.array([(0.0, -1.0), (0.22, -0.95), (0.33, -0.9), (0.33, -0.83), (0.24, -0.8), (0.27, -0.66), (0.38, -0.53), (0.56, -0.45), (0.8, -0.42), (0.93, -0.33), (0.95, -0.22), (0.86, -0.12), (0.8, -0.09), (1.0, -0.075), (1.0, 0.0)])
        p = s * (D, h)
        t = np.gradient(p, axis=0)
        v = np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None]
        cut = 0.03 * ((s[:, 1] > -0.8) & (s[:, 1] < -0.1))  # les canaux s'arrêtent au pied et sous la tablette
        g = np.stack([np.stack([np.full(len(p), u + x * w / 2), z + p[:, 1] - e * cut * v[:, 1], d0 + np.maximum(p[:, 0] - e * cut * v[:, 0], 0)], -1) for x, e in (((-1, 0), (-0.82, 0), (-0.45, 1), (0, 0), (0.45, 1), (0.82, 0), (1, 0)) if near else ((-1, 0), (-0.5, 1), (0, 0), (0.5, 1), (1, 0)))], 1)
        G.skin(g, mat, tint, 40)
        a = np.linspace(0, 2 * math.pi, 9)[:-1]
        for x in (-1, 1) if near else ():
            e = np.stack([np.full(8, u + x * (w / 2 + 0.014)), z - 0.265 * h + 0.105 * h * np.sin(a), d0 + 0.7 * D + 0.105 * h * np.cos(a)], -1)
            G.poly(e[::-x], mat, shade(tint, 1.05))
            G.skin([e, e - (x * 0.014, 0, 0)][::-x], mat, tint, 0, closed=True)
    else:
        s = [(D, 0), (D, -0.2 * h), (0.93 * D, -0.36 * h)]
        s += [(D * (0.93 - 0.63 * math.sin(a)), -h * (0.36 + 0.34 * (1 - math.cos(a)))) for a in np.linspace(0, math.pi / 2, n)[1:]]
        s += [(0.27 * D, -0.8 * h), (0.22 * D, -0.94 * h), (0.0, -h)]
        p = np.array(s)[::-1]
        g = np.stack([np.stack([np.full(len(p), u + x * w / 2), z + p[:, 1], d0 + p[:, 0]], -1) for x in (-1, 1)], 1)
        G.skin(g, mat, tint, 40)
    side = np.concatenate([p, [(0, 0)]])
    for x in (-1, 1):
        G.poly(np.stack([np.full(len(side), u + x * w / 2), z + side[:, 1], d0 + side[:, 0]], -1)[::-x], mat, tint)


def iron_corbel(G, u, z, h, D, c=None):
    """Console de fer forgé sous un balcon : fer plat au mur et sous la dalle, grande crosse et volute dans l'angle. z : dessous de la dalle."""
    A, e, c = G.at(u, z, 0, math.pi / 2), 0.02, c or IRON
    A.box(0, D, -0.014, 0, -e, e, "fer_forge", c, skip="uZ")
    A.box(0, 0.014, -h, -0.014, -e, e, "fer_forge", c, skip="uZ")
    if G.lod:
        A.tube([(0.02, -h + 0.03, 0), (0.45 * D, -0.36 * h, 0), (D - 0.03, -0.02, 0)], 0.02, "fer_forge", c, sides=4, caps=False)
        return
    t, r = np.linspace(0, 1, 9)[:, None], 0.13 * min(h, D)
    P = [np.array(p) for p in ((0.03, -h + 0.02), (0.42 * D, -0.95 * h), (0.55 * D, -0.12 * h), (D - r, -0.03))]
    q = (1 - t) ** 3 * P[0] + 3 * t * (1 - t) ** 2 * P[1] + 3 * t * t * (1 - t) * P[2] + t**3 * P[3]
    end = spiral((D - r, -0.03 - r), r, 0.3 * r, math.pi / 2, -1.6 * math.pi, 12)
    R = 0.3 * min(h, D)
    curl = spiral((0.03 + R, -0.035 - R), R, 0.2 * R, math.pi, -1.9 * math.pi, 22)
    for line, k in ((np.r_[q, end[1:]], 0.011), (curl, 0.009)):
        A.tube(np.c_[line, np.zeros(len(line))], k, "fer_forge", c, sides=4, r2=0.016)


def tall_corbel(G, u, z, w, h, d0, d1, mat, tint):
    """Grande console en crosse vers 1900 : tête arrondie sous la dalle, longue courbe creuse jusqu'au pied, deux canaux sur la face,
    un panneau creux sur chaque joue."""
    from shapely.geometry import Polygon
    D, lod0 = d1 - d0, G.lod == 0
    s = [(1.0, 0.0), (1.0, -0.13), (0.975, -0.175), (0.92, -0.205), (0.84, -0.225), (0.72, -0.27), (0.6, -0.35), (0.49, -0.47), (0.4, -0.61), (0.33, -0.76), (0.29, -0.89), (0.27, -0.965), (0.2, -1.0), (0.0, -1.0)]
    p = np.array(s if lod0 else s[:2] + s[4:9:2] + s[-2:])[::-1] * (D, h)
    t = np.gradient(p, axis=0)
    v = np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None]
    deep = 0.018 * ((p[:, 1] < -0.2 * h) & (p[:, 1] > -0.95 * h))
    cols = ((-1, 0), (-0.62, 0), (-0.52, 1), (-0.16, 1), (-0.06, 0), (0.06, 0), (0.16, 1), (0.52, 1), (0.62, 0), (1, 0)) if lod0 else ((-1, 0), (1, 0))
    G.skin(np.stack([np.stack([np.full(len(p), u + x * w / 2), z + p[:, 1] - e * deep * v[:, 1], d0 + np.maximum(p[:, 0] - e * deep * v[:, 0], 0)], -1) for x, e in cols], 1), mat, tint, 30)
    ring = np.concatenate([p, [(0, 0)]])  # (saillie, hauteur)
    inner = Polygon(ring).buffer(-0.055 * min(1, D / 0.5), join_style=1, quad_segs=2) if lod0 else None
    for x in (-1, 1):
        at = lambda q, e: np.stack([np.full(len(q), u + x * (w / 2 - e)), z + q[:, 1], d0 + q[:, 0]], -1)  # noqa: B023, E731
        if inner is None or inner.is_empty or inner.geom_type != "Polygon":
            G.poly(at(ring, 0)[::-x], mat, tint)
            continue
        q = np.asarray(inner.simplify(0.003).exterior.coords)[:-1]
        q = q if inner.exterior.is_ccw else q[::-1]
        G.poly(at(ring, 0)[::-x], mat, tint, holes=[at(q, 0)])
        G.skin([at(q, 0), at(q, 0.014)][::-x], mat, shade(tint, 0.94), 30, closed=True)
        G.poly(at(q, 0.014)[::-x] if Polygon(ring).exterior.is_ccw else at(q, 0.014)[::x], mat, shade(tint, 0.97))


def fluted(G, u0, u1, z0, z1, d0, d1, mat, tint, n=3, stop=0.03, round_=True):
    """Bloc à n cannelures creusées dans sa face, arrêtées à `stop` des deux bouts ; joues et dessous compris, dessus caché."""
    F = lambda a, b, c, e: [(a, c, d1), (b, c, d1), (b, e, d1), (a, e, d1)]  # noqa: E731
    q = [[(u0, z0, d0), (u0, z0, d1), (u0, z1, d1), (u0, z1, d0)], [(u1, z0, d1), (u1, z0, d0), (u1, z1, d0), (u1, z1, d1)], [(u0, z0, d0), (u1, z0, d0), (u1, z0, d1), (u0, z0, d1)]]
    if not n or G.lod:
        G.quads([*q, F(u0, u1, z0, z1)], mat, tint)
        return
    a, b = z0 + stop, z1 - stop
    s = (u1 - u0) / (1.75 * n + 0.9)  # largeur d'une cannelure ; les listels en font les trois quarts
    g, x = min(0.34 * s, 0.01, 0.6 * (d1 - d0)), u0 + 0.825 * s + 1.75 * s * np.arange(n)
    q += [F(u0, u1, z0, a), F(u0, u1, b, z1)] + [F(l, r, a, b) for l, r in zip([u0, *(x + s)], [*x, u1])]
    G.quads(q, mat, tint)
    sec = [(0.0, 0.0), (0.24, g), (0.76, g), (1.0, 0.0)] if round_ else [(0.0, 0.0), (0.5, g), (1.0, 0.0)]
    r = [0.0, 0.35 * s, 0.35 * s, 0.0] if round_ else [0.0, 0.0, 0.0]  # bouts en biais, comme arrondis
    dark = shade(tint, 0.95)
    G.quads([[(y + t0 * s, a + r0, d1 - e0), (y + t1 * s, a + r1, d1 - e1), (y + t1 * s, b - r1, d1 - e1), (y + t0 * s, b - r0, d1 - e0)] for y in x for (t0, e0), (t1, e1), r0, r1 in zip(sec, sec[1:], r, r[1:])], mat, dark)
    for y in x:
        for v, k in ((a, 1), (b, -1)):
            G.poly([(y + t * s, v + k * c, d1 - e) for (t, e), c in zip(sec, r)][::k], mat, tint if k > 0 else shade(tint, 0.88))


def quoins(G, L, q, z0, z1, mat, tint, ends=(None, None), h=0.38, d=0.03, base=lambda u, z: 0.0):
    """Chaînes d'angle : blocs longs et courts alternés, joints marqués par un chanfrein."""
    n = max(1, round((z1 - z0) / (h if G.lod == 0 else 2 * h)))
    p = (z1 - z0) / n
    for side, on in enumerate((q.get("left"), q.get("right"))):
        if not on:
            continue
        for i in range(n):
            w = max(q["w"]) if q.get("w") and i % 2 else min(q["w"]) if q.get("w") else 0.5 if i % 2 else 0.32
            b0 = base(0.05 if side == 0 else L - 0.05, z0 + (i + 0.5) * p)
            e = (ends[side] or 0) * (b0 + d)
            a, b = (-e, w) if side == 0 else (L - w, L + e)
            t = shade(tint, 0.92 + 0.14 * h01(G.seed, "quoin", side, i))
            skip = "d" + ("" if closed(ends[side]) else "uU"[side])
            near = G.lod == 0 and i * p < 6
            if near and not i % 2:
                skip += "Zz"  # le bloc court se cache entre deux longs
            j = 0.004 if near else 0.006
            G.box(a, b, z0 + i * p + j, z0 + (i + 1) * p - j, b0, b0 + d, mat, t, skip=skip, bevel=0.016 if near else 0)
            if G.lod == 0 and i:  # joint creux et sombre entre deux blocs, large comme le plus court
                s, y = min(q["w"]) if q.get("w") else 0.32, b0 + 0.4 * d
                x0, x1 = (-e, s) if side == 0 else (L - s, L + e)
                G.quads([[(x0, z0 + i * p - j, y), (x1, z0 + i * p - j, y), (x1, z0 + i * p + j, y), (x0, z0 + i * p + j, y)]], mat, shade(tint, 0.55))


def grime(G, first, tri, f, L, k):
    """Pierre de taille encrassée de 0 à 1 : teinte en dégradé, par sommet, sur les pierres ajoutées depuis `first` (listes) et
    `tri` (triangles). L'eau salit le pied du mur, les dessus, la tranche des appuis, bandeaux et balcons, le bas des montants ;
    sous une saillie, la pierre reste plus claire."""
    high = f.get("pied") is False or "_pied" in f or f.get("_haut")  # façade qui commence loin du sol : son pied ne se salit pas
    edge = [(o["u"] - o["w"] / 2 - 0.3, o["u"] + o["w"] / 2 + 0.3, o["z"] - 0.13, o["z"]) for o in f.get("openings", []) if o["t"] == "fenetre"]
    edge += [(b.get("u", 0.0), b.get("u", 0.0) + b.get("w", L), b["z"], b["z"] + b["h"]) for b in f.get("bands", [])]
    edge += [(b["u"] - 0.05, b["u"] + b["w"] + 0.05, b["z"] - 0.25, b["z"]) for b in f.get("balconies", [])]
    for i in range(first, len(G.m.P)):
        n = len(G.m.P[i])
        on = np.array([x in STONES for x in G.m.M[tri:tri + n]])
        tri += n
        if not on.any() or G.m.UV[i].shape[-1] > 2:
            continue
        u, z = ((G.m.P[i].reshape(-1, 3) - G.o) @ G.R.T)[:, :2].T
        v = 0.0 * z if high else 0.8 * np.exp(-np.maximum(z - G.z0, 0) / 0.7)
        for a, b, y0, y1 in edge:
            w = np.where(z < y0 - 0.01, 0, np.where(z < y1 + 0.01, 0.15 + 0.6 * (z - y0) / (y1 - y0), 0.55 * np.exp(-np.maximum(z - y1, 0) / 0.3)))
            v = np.maximum(v, np.where((u > a) & (u < b), w, 0))
        v = v + 0.4 * (G.m.N[i].reshape(-1, 3)[:, 2] > 0.6) + 0.14 * np.sin(3.1 * u + 1.3 * np.sin(1.7 * z)) + 0.08 * np.sin(2.3 * z + 5 * u)
        old = np.repeat(G.m.T[i], 3, 0)
        t = np.where(np.repeat(on, 3)[:, None], np.clip(old * (1 - 0.45 * k * np.clip(v, 0, 1)[:, None]), 0, 1), old).reshape(n, 3, 3)
        G.m.UV[i], G.m.T[i] = np.concatenate([G.m.UV[i], t], -1), t.mean(1)


# --------------------------------------------------------------------------- frontons et couronnements

def crown(G, kind, u, w, z, d, mat, tint, style="classique", rise=None):
    """Couronnement au-dessus d'un encadrement : u milieu, w largeur du chambranle, z dessus, d saillie de base.
    rise : flèche du fronton en mètres, si la fiche la donne."""
    if kind in (None, "aucun"):
        return 0.0
    hw = w / 2
    if G.lod > 0:
        h = {"fronton_triangle": 0.24 * w, "fronton_segment": 0.2 * w}.get(kind, 0.16)
        if rise and kind.startswith("fronton_") and kind != "fronton_plat":
            h = rise + 0.1
        G.box(u - hw - 0.06, u + hw + 0.06, z, z + 0.1, 0, d + 0.1, mat, tint)
        if kind == "fronton_triangle":
            pts = [(u - hw, z + 0.1), (u + hw, z + 0.1), (u, z + h)]
            G.poly(pts, mat, tint, d=d + 0.03)
        return h
    if kind == "fronton_aplati":  # corniche en bâtière, sans base ni tympan
        rise, o = rise or 0.065 * w, 0.09
        top = [(u - hw - o, z), (u, z + rise), (u + hw + o, z)]
        k = 1 - o / (hw + o)
        G.poly([(u - hw, z), (u + hw, z), (u + hw, z + rise * (1 - k) + 0.01), (u, z + rise + 0.01), (u - hw, z + rise * (1 - k) + 0.01)], mat, tint, d=d - 0.006)
        rake(G, top, [(0.0, 0.0), (0.0, d + 0.012), (0.03, d + 0.02), (0.045, d + 0.055), (0.052, d + o), (0.095, d + o + 0.005), (0.11, d + 0.06), (0.125, 0.0)], mat, tint, cut=False)
        return rise + 0.125
    fh = 0.0
    if kind in ("fronton_plat", "corniche") and style == "classique" or kind == "fronton_plat":
        fh = 0.16 if kind == "fronton_plat" else 0.07  # frise lisse sous la moulure
        G.box(u - hw, u + hw, z, z + fh, 0, d - 0.006, mat, tint, skip="dzZ")
    s = 0.13 if kind != "fronton_plat" else 0.16
    prof = [(0, 0), (0.12 * s, 0), (0.12 * s, 0.2 * s), *arc(0.14 * s, 0.22 * s, 0.7 * s, 0.6 * s, 3, True), (0.85 * s, 0.62 * s), (0.85 * s, 0.9 * s), (0, s)]
    zc = z + fh
    plan = [(u - hw, 0), (u - hw, d), (u + hw, d), (u + hw, 0)]
    wrap(G, plan, zc, prof, mat, tint, caps=(False, False))
    if kind in ("corniche", "fronton_plat"):
        return fh + s
    # Fronton : tympan en retrait et rampants moulurés posés sur la corniche.
    o = 0.85 * s
    rise = rise or (0.21 if kind == "fronton_triangle" else 0.17) * (w + 2 * o)
    zb = zc + 0.9 * s
    if kind == "fronton_triangle":
        top = [(u - hw - o, zb), (u, zb + rise), (u + hw + o, zb)]
    else:
        R = ((hw + o) ** 2 + rise**2) / (2 * rise)
        a = math.asin(min(1, (hw + o) / R))
        top = [(u + R * math.sin(x), zb + rise - R + R * math.cos(x)) for x in np.linspace(-a, a, 11)]
    G.poly([*top[::-1]], mat, tint, d=d + 0.01)
    rake(G, top, [(0.0, 0.0), (0.0, d + 0.035), (0.028, d + 0.045), (0.045, d + o * 0.75), (0.052, d + o), (0.085, d + o), (0.1, 0.0)], mat, tint)
    return fh + s + rise + 0.1


def rake(G, line, sect, mat, tint, crease=30.0, cut=True):
    """Moulure suivant une ligne (u, z) dans le plan du mur. sect : [(hauteur au-dessus de la ligne, saillie), ...].
    cut : les pieds se coupent à l'horizontale, sinon les bouts restent d'aplomb."""
    ln = np.asarray(line, "f8")
    g = np.stack([np.concatenate([offset(ln, a, False), np.full((len(ln), 1), b)], 1) for a, b in sect])
    if cut:
        g[..., 1] = np.maximum(g[..., 1], ln[:, 1].min())
    else:
        g[:, [0, -1], 0] = ln[[0, -1], 0]
    G.skin(g, mat, tint, crease)
    G.poly(g[:, 0], mat, tint)
    G.poly(g[:, -1][::-1], mat, tint)


# --------------------------------------------------------------------------- ferronnerie

IRON = "#1d1f22"


def spiral(c, r0, r1, a0, a1, n):
    """Volute (u, z) autour de c, rayon de r0 à r1 entre les angles a0 et a1."""
    t = np.linspace(0, 1, n)
    a, r = a0 + (a1 - a0) * t, r0 + (r1 - r0) * t**0.8
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def scroll_c(p, h, n):
    """Grande volute en C ouverte à droite, inscrite dans [0, p] x [0, h] : deux enroulements reliés."""
    r = min(0.5 * p, 0.27 * h)
    up = spiral((r, h - r), 0.25 * r, r, -0.7 * math.pi, math.pi, n)  # enroulement du haut, finit à gauche
    return np.concatenate([up, (up * (1, -1) + (0, h))[::-1]])


# Balustre de bois à deux renflements, relevé sur la galerie de la cour du Corbeau (photo de 1897) : (rayon relatif, hauteur relative).
TOURNE = [(0.86, 0), (0.86, 0.1), (1.0, 0.13), (0.62, 0.165), (0.98, 0.205), (0.52, 0.225), (0.93, 0.385), (0.66, 0.445), (1.0, 0.475), (1.0, 0.545), (0.66, 0.58), (1.0, 0.655), (0.53, 0.83),
          (0.94, 0.85), (0.62, 0.87), (0.95, 0.895), (0.84, 0.92), (0.84, 1)]
TOURNE_SIMPLE = [(0.92, 0), (0.54, 0.19), (0.94, 0.385), (0.64, 0.445), (1.04, 0.51), (0.64, 0.58), (1.0, 0.66), (0.53, 0.84), (0.95, 0.89), (0.84, 1)]


def strand(G, q, d, r, c, ridge=False, back=True):
    """Fer cintré suivant q (u, z) dans le plan d : fer plat, ou arête vers la rue avec `ridge`. back : dos dessiné, au même tracé."""
    q = np.asarray(q, "f8")
    A, B = ribbon(q, 2 * r)
    at = lambda p, e: np.c_[p, np.full(len(p), d + e)]  # noqa: E731
    rows = [at(B, -0.6 * r), at(q, 1.1 * r), at(A, -0.6 * r)] if ridge else [at(B, 0.004), at(A, 0.004)]
    if back:
        rows += [at(A, -0.6 * r if ridge else -0.004), at(B, -0.6 * r if ridge else -0.004)]
    pairs = [(a, b) for k, (a, b) in enumerate(zip(rows, rows[1:])) if not back or k != len(rows) - 3]  # la tranche, de 8 mm, n'est pas dessinée
    G.quads(np.concatenate([np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1) for a, b in pairs]), "fer_forge", c)


def turned_rail(G, w, h, d, c, size, near):
    """Balustres de bois tournés entre une lisse et une main courante moulurée. size : d diamètre, pas, material."""
    D, mat, foot, top = size.get("d", 0.078), size.get("material", "bois_peint"), 0.05, 0.11
    k, H = max(1, round(w / size.get("pas", 0.15))), h - foot - top
    prof = TOURNE if near and k <= 60 else TOURNE_SIMPLE  # longue galerie : moins de moulures, moins de pans
    for i in range(k):
        x, t = (i + 0.5) * w / k, shade(c, 0.92 + 0.16 * h01(G.seed, "balustre", i, w))
        if G.lod:  # quatre pans de la largeur moyenne
            e = 0.385 * D
            G.box(x - e, x + e, foot, foot + H, d - e, d + e, mat, c, skip="zZ")
        else:
            G.lathe(x, foot, d, [(q * D / 2, y * H) for q, y in prof], mat, t, sides=6 if prof is TOURNE else 5, crease=80)
    G.box(0, w, 0, foot, d - 0.05, d + 0.05, mat, c, skip="", bevel=0.008 if G.lod == 0 else 0)
    G.box(0, w, h - top, h - 0.045, d - 0.045, d + 0.045, mat, shade(c, 0.95), skip="Z")
    G.box(-0.01, w + 0.01, h - 0.045, h, d - 0.065, d + 0.065, mat, c, skip="", bevel=0.014 if G.lod == 0 else 0)


def rail_panel(G, w, h, kind, color, n=0, d=0.0, ends=True, near=True, size=None, back=True):
    """Garde-corps plan de largeur w et de hauteur h, dans le plan d d'un repère local. size : cotes des balustres tournés.
    back : le dos des fers se voit (balcon) ; False devant une fenêtre."""
    c = color or (None if kind in ("verre", "verre_depoli", "tole", "beton", "bois", "bois_decoupe", "tourne", "pierre") else IRON)
    if w < 0.05:
        return
    if kind == "tourne":
        turned_rail(G, w, h, d, c or "#6d4a32", size or {}, near)
        return
    if G.lod > 0:
        kind = "bois" if kind == "bois_decoupe" else kind
        if kind in ("barre_appui", "barre_appui_double", "croisillons"):
            for z in (h - 0.03, 0.0)[: 1 if kind == "barre_appui" else 2]:
                G.box(0, w, z, z + 0.03, d - 0.015, d + 0.015, "fer_forge", c or IRON, skip="uU")
            return
        if kind in ("fer_forge", "barreaux", "fer_forge_galbe", "fonte_anneaux", "grillage", "art_nouveau"):
            k = max(1, round(w / (0.3 if G.lod == 1 else 1)))
            u = np.linspace(0, w, k + 1)
            for x in u:
                G.box(x - 0.01, x + 0.01, 0, h, d - 0.01, d + 0.01, "fer_forge", c, skip="zZ")
            for z in (0.05, h * 0.8, h - 0.03):
                G.box(0, w, z, z + 0.03, d - 0.015, d + 0.015, "fer_forge", c, skip="")
            return
    if kind in ("verre", "verre_depoli"):  # dépoli ou teinté dans la masse : on ne voit rien au travers
        G.box(0.02, w - 0.02, 0.06, h - 0.05, d - 0.008, d + 0.008, *(("verre", c or "#dfe8e6") if kind == "verre" else ("enseigne", c or "#b4c0bb")), skip="")
        G.box(0, w, h - 0.045, h, d - 0.022, d + 0.022, "metal", "#b9bcbd", skip="", bevel=0.006)
        for x in np.linspace(0.03, w - 0.03, max(2, round(w / 1.1) + 1)):
            G.box(x - 0.018, x + 0.018, 0, h - 0.045, d - 0.045, d - 0.012, "metal", "#a9acae", skip="zZ")
        return
    if kind == "tole":
        G.box(0, w, 0.07, h - 0.04, d - 0.012, d + 0.012, "metal_peint", c or "#8f979b", skip="")
        k = max(1, round(w / 0.16))
        x = np.linspace(0, w, k + 1)[:-1] + w / k / 2
        blocks(G, x - 0.03, x + 0.03, 0.09, h - 0.06, d + 0.011, d + 0.026, "metal_peint", c or "#8f979b")
        G.box(-0.01, w + 0.01, h - 0.04, h, d - 0.03, d + 0.03, "metal_peint", shade(c or "#8f979b", 0.8), skip="", bevel=0.008)
        return
    if kind == "beton":
        G.box(0, w, -0.02, h - 0.06, d - 0.05, d + 0.05, "beton", c or "#b9b4aa", skip="", bevel=0.01)
        G.box(-0.02, w + 0.02, h - 0.06, h, d - 0.075, d + 0.075, "beton", shade(c or "#b9b4aa", 0.94), skip="", bevel=0.01)
        return
    if kind == "bois":
        cc = c or "#6d4a32"
        k = max(2, round(w / 0.145))
        x = np.linspace(0, w, k + 1)
        for i in range(k):
            G.box(x[i] + 0.012, x[i + 1] - 0.012, 0.08, h - 0.07, d - 0.012, d + 0.012, "bois_peint", shade(cc, 0.93 + 0.14 * h01(G.seed, "lame", i)), skip="zZ")
        G.box(-0.01, w + 0.01, h - 0.07, h, d - 0.04, d + 0.04, "bois_peint", cc, skip="", bevel=0.01)
        G.box(0, w, 0.12, 0.19, d - 0.035, d - 0.012, "bois_peint", cc, skip="")
        G.box(0, w, h - 0.22, h - 0.15, d - 0.035, d - 0.012, "bois_peint", cc, skip="")
        return
    if kind == "bois_decoupe":  # planches chantournées, jours en fuseau entre deux
        cc = c or "#6d4a32"
        k = max(2, round(w / 0.17))
        z, s = np.array([0.0, 0.08, 0.14, 0.3, 0.46, 0.6, 0.72, 0.8, 0.88, 1.0]) * (h - 0.13) + 0.07, np.array([0.48, 0.48, 0.38, 0.26, 0.38, 0.46, 0.3, 0.27, 0.47, 0.47]) * w / k
        for i in range(k):
            m, t = (i + 0.5) * w / k, shade(cc, 0.93 + 0.14 * h01(G.seed, "lame", i))
            for q, y in ((np.r_[np.c_[m + s, z], np.c_[m - s, z][::-1]], d + 0.012), (np.r_[np.c_[m - s, z], np.c_[m + s, z][::-1]], d - 0.012)):
                G.poly(q, "bois_peint", t, d=y)
            for v in (-1, 1):
                a, e = np.c_[m + v * s, z, np.full(len(z), d + 0.012)], np.c_[m + v * s, z, np.full(len(z), d - 0.012)]
                G.skin([a, e] if v < 0 else [e, a], "bois_peint", shade(t, 0.9), 40)
        G.box(-0.01, w + 0.01, h - 0.07, h, d - 0.045, d + 0.045, "bois_peint", cc, skip="", bevel=0.01)
        G.box(0, w, 0.02, 0.08, d - 0.03, d + 0.03, "bois_peint", cc, skip="", bevel=0.006)
        return
    if kind == "pierre":
        cc = c or "#c1a08d"
        G.box(-0.03, w + 0.03, 0, 0.1, d - 0.09, d + 0.09, "gres_taille", cc, skip="z", bevel=0.012)
        G.box(-0.04, w + 0.04, h - 0.13, h, d - 0.1, d + 0.1, "gres_taille", cc, skip="", bevel=0.02)
        H = h - 0.23
        prof = [(0.075, 0), (0.075, 0.05 * H), (0.045, 0.1 * H), (0.075, 0.28 * H), (0.068, 0.42 * H), (0.036, 0.72 * H), (0.05, 0.8 * H), (0.04, 0.86 * H), (0.07, 0.93 * H), (0.07, H)]
        if G.q < 0.8:
            prof = [prof[i] for i in (0, 2, 3, 5, 8, 9)]
        k = max(1, round((w - 0.3) / 0.21))
        for x in np.linspace(0.15, w - 0.15, k + 1):
            if G.lod:  # de loin : quatre pans de la largeur moyenne, pour garder le même vide entre deux balustres
                G.box(x - 0.053, x + 0.053, 0.1, 0.1 + H, d - 0.053, d + 0.053, "gres_taille", cc, skip="zZ")
            else:
                G.lathe(x, 0.1, d, prof, "gres_taille", cc, sides=8 if G.q >= 0.8 else 6)
        return
    # Fer : lisses haute et basse, puis barreaux ou volutes.
    iron = lambda *a, **k: G.box(*a, "fer_forge", c, **k)  # noqa: E731
    if kind in ("barre_appui", "barre_appui_double", "croisillons"):
        iron(0, w, h - 0.03, h, d - 0.017, d + 0.017, skip="uU", bevel=0.006 if near else 0)
        if kind != "barre_appui":
            iron(0, w, 0, 0.022, d - 0.012, d + 0.012, skip="uU")
        if kind == "croisillons":  # croix de Saint-André entre les deux lisses
            k = max(1, round(w / (1.05 * h)))
            for i in range(k):
                a, e = (i + 0.02) * w / k, (i + 0.98) * w / k
                for j, (p, q) in enumerate((((a, 0.02), (e, h - 0.028)), ((a, h - 0.028), (e, 0.02)))):
                    t = np.subtract(q, p) / math.dist(p, q)
                    s, y = np.array([-t[1], t[0]]) * 0.009, d - 0.008 + 0.009 * j  # l'une passe devant l'autre
                    f = lambda v: [(*np.subtract(p, s), v), (*np.subtract(q, s), v), (*np.add(q, s), v), (*np.add(p, s), v)]  # noqa: E731
                    A, B = f(y + 0.0085), f(y)
                    G.quads([A, B[::-1], [B[0], B[1], A[1], A[0]], [A[3], A[2], B[2], B[3]]], "fer_forge", c)
        return
    iron(-0.004, w + 0.004, h - 0.022, h, d - 0.022, d + 0.022, skip="", bevel=0.006 if near else 0)
    if kind == "fonte_anneaux":
        cast(G, w, h, d, c, ends, near)
        return
    if kind == "art_nouveau":
        whiplash(G, w, h, d, c, ends, near)
        return
    if kind == "grillage":  # métal déployé tendu dans un cadre
        iron(0, w, 0.05, 0.075, d - 0.0125, d + 0.0125, skip="uU")
        k = max(1, round(w / 1.6))
        x = np.linspace(0, w, k + 1)
        posts = [*([0, w] if ends else []), *(x[1:-1] - 0.05), *(x[1:-1] + 0.05)]  # montants par paires entre deux panneaux
        for m in posts:
            iron(m - 0.0125, m + 0.0125, 0, h - 0.022, d - 0.0125, d + 0.0125, skip="zZ")
        for i in range(k):
            lattice(G, x[i] + 0.05 * (i > 0), x[i + 1] - 0.05 * (i < k - 1), 0.075, h - 0.022, d, 0.09 if near else 0.15, 0.0035 if near else 0.006, c)
        return
    iron(0, w, 0.06, 0.076, d - 0.012, d + 0.012, skip="")
    if kind == "barreaux":
        k = max(1, round(w / 0.115))
        x = np.linspace(0, w, k + 1)[1:-1]
        bars(G, x, 0.07, h - 0.02, d, 0.008, c, back)
        if ends:
            for x in (0, w):
                iron(x - 0.01, x + 0.01, 0, h - 0.02, d - 0.01, d + 0.01, skip="zZ")
        return
    k = n or max(1, round(w / G.pitch))
    p, tall = w / k, h > 0.6
    # Balcon proche : fers plats à deux faces ; garde-corps de fenêtre : arête vers la rue, sans dos ; plus haut, fers plats vus de la rue.
    lev = (3 if G.iron > 290 else 2 if G.iron > 195 else 1) - (0 if near else 1)
    fr = h - 0.17 if tall else h - 0.022  # frise haute
    if tall:
        iron(0, w, fr, fr + 0.014, d - 0.011, d + 0.011, skip="duU" if lev < 2 else "")
    s, H = (7, 7, 7, 8)[max(lev, 0)] if near else 6, fr - 0.076
    body = scroll_c(p * 0.49, H * 0.98, s)
    tube = lambda q, r: strand(G, q, d, r, c, near and not back, near and back)  # noqa: E731
    bars(G, np.arange(0 if ends else 1, k + (1 if ends else 0)) * p, 0.0, h - 0.02, d, 0.009, c, back)
    mid = []
    for i in range(k):
        m = (i + 0.5) * p
        for x in (-1, 1):  # deux grandes volutes en C, dos aux montants
            tube((body * (x, 1) + (i * p + 0.012 if x > 0 else (i + 1) * p - 0.012, 0.08 + 0.01 * H))[::x], 0.009)
        if tall and lev > 0:  # frise : arc et boucles sous la main courante
            t = np.linspace(0, math.pi, 6)
            tube(np.c_[m - (p / 2 - 0.012) * np.cos(t), fr + 0.018 + 0.11 * np.sin(t)], 0.008)
        if tall and lev > 1:  # cœur : anneau entre les volutes, fleuron dessous
            t = np.linspace(0, 2 * math.pi, 7)
            tube(np.c_[m + 0.036 * np.sin(t), 0.08 + H * 0.5 + 0.062 * np.cos(t)], 0.007)
            bars(G, [m], 0.076, 0.08 + H * 0.5 - 0.062, d, 0.006, c, back)
            bars(G, [m], 0.08 + H * 0.5 + 0.062, fr, d, 0.006, c, back)
        elif tall:
            mid.append(m)
    bars(G, mid, 0.076, fr, d, 0.006, c, back)


def lattice(G, u0, u1, z0, z1, d, p, r, c, k=2.0, mat="fer_forge"):
    """Losanges de fil plat, de largeur p et de hauteur k*p, coupés au cadre ; deux nappes dos à dos."""
    q = []
    for s in (1, -1):
        for i in range(math.floor((u0 - (z1 - z0) / k) / p), math.ceil((u1 + (z1 - z0) / k) / p) + 1):
            f = lambda z: i * p + s * (z - (z0 if s > 0 else z0)) / k  # noqa: B023, E731
            a, b = sorted((z0 + s * k * (u0 - i * p), z0 + s * k * (u1 - i * p)))
            a, b = max(a, z0), min(b, z1)
            if b - a > 0.01:
                y, e = d + 0.0015 * s, r * math.hypot(1, 1 / k)
                q.append([(f(a) - e, a, y + 0.0035), (f(a) + e, a, y + 0.0035), (f(b) + e, b, y + 0.0035), (f(b) - e, b, y + 0.0035)])
                q.append([(f(a) + e, a, y - 0.0035), (f(a) - e, a, y - 0.0035), (f(b) - e, b, y - 0.0035), (f(b) + e, b, y - 0.0035)])
    if q:
        G.quads(q, mat, c)


WHIP = (  # relevé au 50 rue de Zurich ; x de l'axe (0) à l'angle (1), z du bas à la main courante
    [(0.05, 0.72), (0.2, 0.775), (0.4, 0.785), (0.58, 0.71), (0.68, 0.55), (0.73, 0.34), (0.8, 0.17), (0.9, 0.07)],
    [(0.05, 0.57), (0.14, 0.59), (0.26, 0.53), (0.38, 0.465), (0.5, 0.48), (0.58, 0.57), (0.59, 0.69)],
    [(0.05, 0.455), (0.15, 0.465), (0.29, 0.38), (0.45, 0.33), (0.58, 0.39), (0.655, 0.51), (0.66, 0.61)],
    [(0.05, 0.31), (0.17, 0.32), (0.33, 0.23), (0.5, 0.195), (0.64, 0.255), (0.72, 0.38)],
    [(0.05, 0.16), (0.2, 0.18), (0.36, 0.1), (0.5, 0.075), (0.56, 0.115), (0.52, 0.15), (0.46, 0.135)],
    [(0.985, 0.88), (0.94, 0.8), (0.9, 0.7), (0.92, 0.61), (0.985, 0.56)],
    [(0.985, 0.5), (0.93, 0.42), (0.875, 0.3), (0.865, 0.18), (0.9, 0.09), (0.96, 0.075)])


def whiplash(G, w, h, d, c, ends, near):
    """Garde-corps Art nouveau : fers en coup de fouet partant d'une paire de montants à plaque, et plongeant vers l'angle."""
    n = max(1, round(w / 1.25))  # panneaux ; une face de balcon en a deux, dos à dos sur la paire de montants
    p, q, deg = w / n, [], 24 if near else 55
    H = h - 0.022
    for z in (0.045, 0.885 * h):
        G.box(0, w, z, z + 0.014, d - 0.011, d + 0.011, "fer_forge", c, skip="uU")
    for i in range(n + 1):
        x, pair = i * p, n == 1 and i == 0 or i % 2 == 1
        if 0 < i < n or ends:
            for v in ((-0.02, 0.02) if pair and 0 < i < n else (0.0,)):
                G.box(x + v - 0.008, x + v + 0.008, 0, H, d - 0.008, d + 0.008, "fer_forge", c, skip="zZ")
        if pair and near:
            a, e = max(x - 0.05, 0.0), min(x + 0.05, w)
            G.box(a, e, 0.68 * h, 0.77 * h, d - 0.013, d + 0.013, "fer_forge", c, skip="", bevel=0.005)
    for i in range(n):
        s, x = (1, i * p) if n == 1 or i % 2 else (-1, (i + 1) * p)  # de la paire de montants vers l'angle
        for j, k in enumerate(WHIP):
            if not near and j in (4, 6):
                continue
            L = fer([(x + s * u * p, z * h) for u, z in k], deg)
            t = np.interp(np.arange(len(L)), [0, 0.5 * len(L), len(L) - 1], [0.011, 0.016, 0.011])
            A, B = (np.c_[y, np.full(len(y), d)] for y in ribbon(L, t))
            for e in (0.0025, -0.0025):  # deux faces dos à dos
                a, b = (A, B) if e > 0 else (B, A)
                q.append(np.stack([b[:-1], b[1:], a[1:], a[:-1]], 1) + (0, 0, e))
        if near:  # feuille de fer à l'angle
            m = x + s * 0.965 * p
            G.box(m - 0.022, m + 0.022, 0.49 * h, 0.58 * h, d - 0.012, d + 0.014, "fer_forge", c, skip="", bevel=0.009)
    G.quads(np.concatenate(q), "fer_forge", c)


def cast(G, w, h, d, c, ends, near):
    """Garde-corps de fonte (4 rue du Renard-Prêchant) : barreaux entre deux chaînes d'anneaux, poteaux à pot."""
    P = max(1, round(w / 1.15))
    n = max(2, round(w / P / 0.115))
    p, lines = w / P / n, (0.045, 0.165, h - 0.145)
    for z in lines:
        G.box(0, w, z - 0.006, z + 0.006, d - 0.011, d + 0.011, "fer_forge", c, skip="uU")
    x = (np.arange(P * n) + 0.5) * p
    bars(G, x, lines[1], lines[2], d, 0.008, c)
    for z, r in ((sum(lines[:2]) / 2, 0.5 * (lines[1] - lines[0]) - 0.014), (h - 0.0835, 0.041)):
        r = min(r, 0.46 * p)
        Q = []
        a = np.linspace(0, 2 * math.pi, 11 if near else 7)
        for y in (d + 0.007, d - 0.007):  # face de rue, puis revers
            C = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
            o, i = r * C + (0, z, y), (r - 0.012) * C + (0, z, y)
            q = np.stack([i[:-1], o[:-1], o[1:], i[1:]], 1) if y > d else np.stack([o[:-1], i[:-1], i[1:], o[1:]], 1)
            Q.append((q[None] + np.c_[x, 0 * x, 0 * x][:, None, None]).reshape(-1, 4, 3))
        g, k = x[:-1] + p / 2, p / 2 - r + 0.004  # maillons entre les anneaux
        for s, y in ((1, d + 0.006), (-1, d - 0.006)):
            Q.append(np.stack([np.stack([g + s * u * k, 0 * g + z + v * 0.007, 0 * g + y], -1) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1))
        G.quads(np.concatenate(Q), "fer_forge", c)
    if near:  # barreaux évasés en pied et en tête
        for z0, z1 in ((lines[1] + 0.005, lines[1] + 0.035), (lines[2] - 0.005, lines[2] - 0.035)):
            for s, y in ((1, d + 0.0095), (-1, d - 0.0095)):
                s *= 1 if z1 > z0 else -1
                G.quads(np.stack([np.stack([x + s * u, 0 * x + v, 0 * x + y], -1) for u, v in ((-0.017, z0), (0.017, z0), (0.007, z1), (-0.007, z1))], 1), "fer_forge", c)
    post = np.linspace(0, w, P + 1)
    for i, m in enumerate(post):
        corner = i in (0, P)
        if corner and not ends:
            continue
        G.box(m - 0.014, m + 0.014, 0, h + (0.02 if corner else 0.012), d - 0.014, d + 0.014, "fer_forge", c, skip="z", bevel=0.004 if near else 0)
        if corner and near:
            G.lathe(m, h + 0.018, d, [(0.014, 0), (0.026, 0.012), (0.012, 0.028), (0.027, 0.055), (0.022, 0.078), (0.008, 0.095), (0.002, 0.115)], "fer_forge", c, sides=8)


def bars(G, x, z0, z1, d, r, c, back=True):
    """Barreaux verticaux de section triangulaire, arête vers la rue. back : la face arrière est dessinée."""
    x = np.atleast_1d(np.asarray(x, "f8"))
    if not len(x):
        return
    a = math.pi / 2 + 2 * math.pi * np.arange(4) / 3
    o = np.stack([-r * 1.15 * np.cos(a), r * 1.15 * np.sin(a)], 1)  # sens horaire vu du dessus : faces dehors
    q = [np.stack([np.stack([x + o[i, 0], np.full_like(x, z0), np.full_like(x, d + o[i, 1])], -1), np.stack([x + o[i + 1, 0], np.full_like(x, z0), np.full_like(x, d + o[i + 1, 1])], -1),
                   np.stack([x + o[i + 1, 0], np.full_like(x, z1), np.full_like(x, d + o[i + 1, 1])], -1), np.stack([x + o[i, 0], np.full_like(x, z1), np.full_like(x, d + o[i, 1])], -1)], 1) for i in ((0, 1, 2) if back else (0, 2))]
    G.quads(np.concatenate(q), "fer_forge", c)


def outline(pts, courbe=False, n=6):
    """Tracé en plan relevé [[u, d], ...], de gauche à droite, fermé sur le mur. courbe : courbe lisse par tous les points."""
    P = np.array(pts, "f8")
    P[:, 1] = np.maximum(P[:, 1], 0.0)
    P = P[::-1] if P[0, 0] > P[-1, 0] else P
    if courbe and len(P) > 2:
        Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        P = np.concatenate([*(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3) for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:])), P[-1:]])
        P[:, 1] = np.maximum(P[:, 1], 0.0)
    wall = lambda p: [(p[0], 0.0)] if p[1] > 0.01 else []  # noqa: E731
    P[0, 1], P[-1, 1] = (0.0 if P[i, 1] <= 0.01 else P[i, 1] for i in (0, -1))
    return [*wall(P[0]), *map(tuple, P.tolist()), *wall(P[-1])]


def nosing(nez, t):
    """Profil (saillie, hauteur) d'un chant de dalle épais de t, de bas en haut, et le rang où commence le nez.
    boudin : demi-rond. cavet : nez mince et rond au-dessus d'une gorge. Sans nom : quart-de-rond sous un bandeau droit."""
    if nez == "boudin":
        a = np.linspace(-0.5, 0.5, 9) * math.pi
        return [*((0.012 - t / 2 + t / 2 * math.cos(q), t / 2 + t / 2 * math.sin(q)) for q in a)], 0
    if nez == "cavet":
        return [(-0.15, 0.0), (-0.142, 0.032), (-0.118, 0.064), (-0.082, 0.088), (-0.036, 0.1), (-0.02, 0.104), (-0.018, 0.122), (0.0, 0.127), (0.01, 0.14), (0.013, 0.158), (0.008, 0.18), (-0.006, 0.194), (-0.03, t)], 6
    return [(-0.05, 0), (-0.04, 0.0), (-0.04, 0.03), *arc(-0.035, 0.035, 0.0, 0.09, 3, True), (0.012, 0.1), (0.012, 0.18), (0.0, t)], 0


def rounded(P, r=0.1, n=3):
    """Ligne ouverte aux angles arrondis de rayon r."""
    Q = [np.asarray(P[0], "f8")]
    for a, b, c in zip(P, P[1:], P[2:]):
        a, b, c = (np.asarray(q, "f8") for q in (a, b, c))
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        s, e = b + r * u, b + r * v
        Q += [(1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e for t in np.linspace(0, 1, n + 1)]
    return np.array([*Q, np.asarray(P[-1], "f8")])


def level(G, ring, z, up, mat, tint):
    """Face horizontale de contour ring [(u, d), ...], donné dans un sens ou dans l'autre, tournée vers le ciel ou vers le sol."""
    u, d = np.asarray(ring, "f8").T
    ccw = (u * np.roll(d, -1) - np.roll(u, -1) * d).sum() > 0
    G.poly([(p, z, q) for p, q in zip(u, d)][:: -1 if ccw == bool(up) else 1], mat, tint)


def slab(G, line, b, t, mat, tint, wall=()):
    """Dalle à nez profilé (`nez`, `nez_color`) le long de la ligne (u, d), de mur à mur, dessus à z = 0. wall : points du mur entre les deux bouts."""
    pr, k = nosing(b["nez"], t)
    Q = rounded(line) if b["nez"] == "boudin" else np.asarray(line, "f8")
    soft = 60 if b["nez"] == "boudin" else 35
    if k and b.get("nez_color"):
        wrap(G, Q, -t, pr[: k + 1], mat, tint, soft, caps=(False, False))
        wrap(G, Q, -t, pr[k:], mat, b["nez_color"], soft, caps=(False, False))
    else:
        wrap(G, Q, -t, pr, mat, b.get("nez_color") or tint, soft, caps=(False, False))
    top, low = offset(Q, pr[-1][0], False), offset(Q, pr[0][0], False)
    back = [tuple(q) for q in wall][::-1]
    level(G, [*top, *back], 0.0, True, mat, b.get("nez_color") or tint)
    ring, c = np.array([*low, *back]), b.get("under_color") or shade(tint, 0.95)
    if b["nez"] == "cavet":  # caisson creux de 3 cm sous un balcon d'angle, plusieurs sous un balcon droit
        if not back:
            (u0, _), (u1, d1) = low[0], low[-2]
            under(G, u0, u1, d1, -t, mat, c, max(1, round((u1 - u0) / 1.4)))
            return
        x, y = ring.T
        P = ring if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) > 0 else ring[::-1]
        F = lambda p, e: np.c_[p[:, 0], np.full(len(p), e - t), p[:, 1]]  # noqa: E731
        Q = offset(P, 0.13)
        S = offset(Q, 0.03)
        G.skin([F(P, 0), F(Q, 0), F(S, 0.03)], mat, c, 0, closed=True)
        G.poly(F(S, 0.03), mat, c)
        return
    level(G, ring, -t, False, mat, c)


def free_balcony(G, P, b, mat, tint, kind, c, ribs):
    """Balcon de tracé libre P [(u, d), ...], du mur au mur : dalle, consoles et garde-corps suivent la ligne."""
    P, lod0 = np.array(P), G.lod == 0
    carved = mat.startswith(("gres", "pierre")) and lod0
    t, e = (0.2, 0.06) if carved else (0.15, 0.0)
    pr = [(-0.05, 0), (-0.04, 0.03), *arc(-0.035, 0.035, 0.0, 0.09, 3, True), (0.012, 0.1), (0.012, 0.18), (0.0, t)] if carved else [(0, 0), (0, t)]
    Q = offset(P, -e, False) if e else P
    Q[[0, -1], 1] = 0.0
    wrap(G, Q, -t, pr, mat, tint, caps=(False, False), crease=40)
    level(G, Q, 0.0, True, mat, tint)
    under_ = offset(P, -e - 0.05, False) if e else P
    level(G, np.c_[under_[:, 0], np.maximum(under_[:, 1], 0)], -t, False, mat, b.get("under_color") or shade(tint, 0.95))
    n = b.get("consoles")
    if n:
        w = P[-1, 0] - P[0, 0]
        for x in b.get("console_u") or np.linspace(P[0, 0] + 0.27, P[-1, 0] - 0.27, n if type(n) is int else 2 if w < 4 else 3 if w < 7 else 4):
            D = 0.84 * float(np.interp(x, P[:, 0], P[:, 1])) if P[0, 0] < x < P[-1, 0] else 0.0
            if D > 0.12 and b.get("console_forme") == "fer":
                iron_corbel(G, x, -t, b.get("console_h", 0.85 * D), D, b.get("console_color") or IRON)
            elif D > 0.12 and b.get("console_forme") == "crosse":
                tall_corbel(G, x, -t, 0.25, b.get("console_h", 1.1 * D), 0, D, mat, tint)
            elif D > 0.12 and b.get("console_h"):
                corbel(G, x, -t, 0.24, b["console_h"], 0, D, mat, tint, n=5 if lod0 else 2)
            elif D > 0.12:
                corbel(G, x, -t, 0.24, min(1.15, 1.05 * D + 0.2), 0, D, mat, tint, n=5 if lod0 else 2, ribs=ribs and lod0)
    R = [q for q in offset(P, -0.11 if kind in ("pierre", "beton") else -0.08 if kind == "tourne" else -min(0.15, 0.25 * P[:, 1].max()) if kind == "fer_forge_galbe" and lod0 else -0.05, False)]
    side = b.get("sides", ["gauche", "droite"])
    if "gauche" not in side and abs(P[0, 0] - P[1, 0]) < 0.35 * (P[1, 1] - P[0, 1]):
        R = R[1:]
    if "droite" not in side and abs(P[-1, 0] - P[-2, 0]) < 0.35 * (P[-2, 1] - P[-1, 1]):
        R = R[:-1]
    K = [R[0]]  # panneaux d'au moins 30 cm le long d'une courbe, les angles francs gardés
    for i in range(1, len(R)):
        s, o = R[i] - K[-1], (R[i + 1] - R[i]) if i + 1 < len(R) else None
        sharp = o is None or abs(math.atan2(s[0] * o[1] - s[1] * o[0], float(s @ o))) > 0.5
        if sharp or np.linalg.norm(s) > 0.3:
            K.append(R[i])
    if kind == "fer_forge_galbe" and lod0:
        swell(G, K, b.get("rail_h", 0.98), c or IRON)
        return
    ln = [float(np.linalg.norm(q - p)) for p, q in zip(K, K[1:])]
    for i, (p, q) in enumerate(zip(K, K[1:])):
        rail_panel(G.at(p[0], 0, p[1], turn=math.atan2(q[1] - p[1], q[0] - p[0])), ln[i], b.get("rail_h", 0.98), "barreaux" if kind in ("fer_forge", "art_nouveau") and ln[i] < 0.25 else kind, c,
                   n=max(1, round(ln[i] / G.pitch)), ends=ln[i] > 0.6 or i % 3 == 0, near=G.o[2] < G.z0 + 9 and ln[i] > 0.6, size=b.get("balustre"))


def balcony(G, b, L, wall_mat, stones=None, base_d=0.0, ribs=False):
    """Balcon : dalle dessus à z, consoles, garde-corps. u : bord gauche. stones : {pierre: teinte}. `sides` : côtés qui portent
    un retour de garde-corps, les deux par défaut. `plan` : tracé libre [[u, d], ...], `courbe` pour le lisser."""
    u, z, w, d = b["u"], b["z"], b["w"], b["d"]
    mat = b.get("slab") or ("beton" if wall_mat in ("beton", "enduit_lisse", "enduit_gratte", "gravillon_lave", "carrelage") else "gres_taille")
    tint = (stones or {}).get(mat) or {"beton": "#b3aea4", "bois_peint": "#7a5b45", "pierre_claire": "#cfc3ab", "metal": "#7d8285"}.get(mat, "#b09484")
    tint = b.get("slab_color") or tint
    below = b.get("under_color")
    kind = b.get("rail", "fer_forge")
    c = b.get("rail_color") or (tint if kind == "pierre" and mat in ("gres_taille", "pierre_claire") else None)
    H = G.at(u, z, base_d)
    if b.get("plan"):
        free_balcony(G.at(0, z, base_d), outline(b["plan"], b.get("courbe"), 6 if G.lod == 0 else 3), b, mat, tint, kind, c, ribs)
        return
    if b.get("round"):
        round_balcony(H, w, d, mat, tint, kind, c)
        return
    side = b.get("sides", ["gauche", "droite"])
    carved = mat.startswith(("gres", "pierre"))
    if d > 0.12:
        if carved and G.lod == 0 and b.get("nez"):
            t = 0.17 if b["nez"] == "boudin" else 0.2
            slab(H, [(0.06, 0), (0.06, d - 0.06), (w - 0.06, d - 0.06), (w - 0.06, 0)], b, t, mat, tint)
        elif carved and G.lod == 0:  # dalle moulurée, sous-face à caissons
            t, e = 0.2, 0.06
            pr, _ = nosing(None, t)
            wrap(H, [(e, 0), (e, d - e), (w - e, d - e), (w - e, 0)], -t, pr, mat, tint, caps=(False, False))
            H.quads([[(e, 0, d - e), (w - e, 0, d - e), (w - e, 0, 0), (e, 0, 0)]], mat, tint)
            under(H, e + 0.05, w - e - 0.05, d - e - 0.05, -t, mat, below or shade(tint, 0.95), max(1, round(w / 1.4)))
        else:
            H.box(0, w, -0.15, 0, 0, d, mat, tint, skip="dz" if below else "d", bevel=0.01 if G.lod == 0 else 0)
            if below:
                g = 0.01 if G.lod == 0 else 0
                H.quads([[(g, -0.15, 0), (w - g, -0.15, 0), (w - g, -0.15, d - g), (g, -0.15, d - g)]], "enduit_lisse" if mat == "beton" else mat, below)
    if b.get("consoles") and d > 0.3:
        n = b["consoles"] if type(b["consoles"]) is int else 2 if w < 4 else 3 if w < 7 else 4
        cw = 0.22 if d < 0.8 else 0.27
        for x in [v - u for v in b["console_u"]] if b.get("console_u") else np.linspace(0.14 + cw / 2, w - 0.14 - cw / 2, n):
            if b.get("console_forme") == "fer":
                iron_corbel(H, x, -0.2 if carved and G.lod == 0 else -0.15, b.get("console_h", 0.72 * d), d - 0.06, b.get("console_color") or IRON)
            elif b.get("console_forme") == "crosse":
                tall_corbel(H, x, -0.2 if carved and G.lod == 0 else -0.15, cw, b.get("console_h", 1.1 * d), 0, d * 0.88, mat, tint)
            elif b.get("console_h") and G.lod == 0:
                corbel(H, x, -0.2 if carved else -0.15, cw, b["console_h"], 0, d * 0.84, mat, tint, n=6)
            elif G.lod == 0:
                corbel(H, x, -0.2 if carved else -0.15, cw, min(1.15, 1.05 * d + 0.1), 0, d * 0.84, mat, tint, n=5 if ribs else 6, ribs=ribs)
            else:
                H.box(x - cw / 2, x + cw / 2, -0.6, -0.15, 0, d * 0.5, mat, tint)
    rh, i = b.get("rail_h", 0.98), 0.05  # garde-corps en retrait du bord
    if kind in ("pierre", "beton", "tourne"):
        i = 0.11 if kind != "tourne" else 0.08
    if d <= 0.2:  # loggia ou garde-corps au nu
        rail_panel(H.at(0, 0, d), w, rh, kind, c, size=b.get("balustre"))
        return
    if kind == "fer_forge_galbe" and G.lod == 0:
        e = min(0.15, 0.3 * d)  # posé en retrait du nez de la dalle, que son ventre dépasse à peine
        swell(H, [*([(i, 0.0), (i, d - e)] if "gauche" in side else [(0.0, d - e)]), *([(w - i, d - e), (w - i, 0.0)] if "droite" in side else [(w, d - e)])], rh, c or IRON)
        return
    k = max(1, round((w - 2 * i) / G.pitch))
    ks = max(1, round((d - i) / G.pitch))
    near, size = z < G.z0 + 9 and not (kind == "tourne" and w > 4.5), b.get("balustre")
    i0, i1 = i if "gauche" in side else 0.0, i if "droite" in side else 0.0  # sans retour, la face va jusqu'au mur voisin
    rail_panel(H.at(i0, 0, d - i), w - i0 - i1, rh, kind, c, n=k, near=near, size=size)
    if "gauche" in side:
        rail_panel(H.at(i, 0, 0.0, turn=math.pi / 2), d - i, rh, kind, c, n=ks, ends=False, near=near, size=size)
    if "droite" in side:
        rail_panel(H.at(w - i, 0, d - i, turn=-math.pi / 2), d - i, rh, kind, c, n=ks, ends=False, near=near, size=size)


def fer(points, deg=22.5):
    """Fer cintré passant par les points donnés, sans angle ; un segment tous les `deg` degrés, plus serrés dans les grandes courbes,
    moins dans l'œil des volutes."""
    p = np.asarray(points, "f8")
    p = np.r_[2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]
    k = np.cumsum(np.r_[0, np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1))])  # Catmull-Rom, paramètre centripète
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(k[i], k[i + 1], 9)[:-1, None]
        mix = lambda a, b, j, l: (a * (k[l] - t) + b * (t - k[j])) / (k[l] - k[j])  # noqa: E731
        A = [mix(p[j], p[j + 1], j, j + 1) for j in (i - 1, i, i + 1)]
        out.append(mix(mix(A[0], A[1], i - 1, i + 1), mix(A[1], A[2], i, i + 2), i, i + 1))
    q = np.r_[(*out, p[-2:-1])]
    e = np.diff(q, axis=0)
    turn = np.abs((np.diff(np.arctan2(e[:, 1], e[:, 0])) + np.pi) % (2 * np.pi) - np.pi)
    step = np.linalg.norm(e, axis=1)
    r = step[1:] / np.maximum(turn, 1e-6)
    cap = np.radians(deg) * np.where(r > 0.06, 0.88, np.where(r > 0.021, 1, 1.5))
    u = np.r_[0, 0, np.cumsum(turn / cap)]
    u[-1] = u[-2] + 1e-6
    n = max(2, math.ceil(u[-1]) + 1)
    s = np.r_[0, np.cumsum(step)]
    v = np.interp(np.linspace(0, u[-1], n), u, s)
    return np.c_[np.interp(v, s, q[:, 0]), np.interp(v, s, q[:, 1])]


def ribbon(q, w, close=False):
    """Bord gauche et bord droit d'un fer plat de largeur w suivant la ligne q ; w peut varier d'un point à l'autre."""
    q = np.asarray(q, "f8")
    e = np.diff(np.r_[q[-1:], q, q[:1]] if close else np.r_[2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]], axis=0)
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
    t = e[:-1] + e[1:]
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    k = np.maximum((t * e[1:]).sum(1), 0.6)  # onglet
    n = np.c_[-t[:, 1], t[:, 0]] * (0.5 * np.broadcast_to(w, len(q)) / k)[:, None]
    return q + n, q - n


def swell(G, corners, h, c, r=0.05, i=0.15):
    """Garde-corps galbé vers 1900, d'un seul tenant sur toute la ligne `corners`, relevé au 1 rue du Jeu-de-Paume : ventre au
    tiers de la hauteur ; par pas de 41 cm, un anneau sous la ceinture, une corbeille à deux grandes volutes, un vase, une lyre
    dont les volutes touchent la frise et les montants, de petites crosses, un Y à volutes dans la frise. i : saillie du ventre."""
    near = 2 if G.o[2] < G.z0 + 9 else 0  # au 4e étage, enroulements plus courts
    P, mark, n = [np.array(corners[0], "f8")], [0], 4 if near else 3
    for a, b, e in zip(corners, corners[1:], corners[2:]):  # angles arrondis en plan
        a, b, e = (np.array(q, "f8") for q in (a, b, e))
        s, t = (a - b) / np.linalg.norm(a - b), (e - b) / np.linalg.norm(e - b)
        k = min(r, 0.3 * np.linalg.norm(a - b), 0.3 * np.linalg.norm(e - b))
        mark.append(len(P) + (n - 1) / 2)
        P += [b + s * k * (1 - x) ** 2 + t * k * x**2 for x in np.linspace(0, 1, n)]
    mark.append(len(P))
    P = np.array([*P, corners[-1]], "f8")
    long = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]  # noqa: E731
    T = np.gradient(P, long(P), axis=0)
    N = np.c_[-T[:, 1], T[:, 0]] / np.linalg.norm(T, axis=1)[:, None]
    S = long(P + 0.7 * i * N)  # longueurs prises sur le ventre : pas de motif étiré à l'angle
    top = 0.37

    def belly(z):
        t = np.clip(np.asarray(z, "f8") / h, 0, 1)
        return i * np.where(t < top, np.sin(0.5 * np.pi * t / top), 0.5 + 0.5 * np.cos(np.pi * np.clip((t - top) / (0.81 - top), 0, 1)))

    def put(q, out=0.0):  # (abscisse le long du garde-corps, hauteur, avancée) -> repère du balcon
        q = np.asarray(q, "f8")
        e = belly(q[:, 1]) + out
        x, d = (np.interp(q[:, 0], S, P[:, j]) + e * np.interp(q[:, 0], S, N[:, j]) for j in (0, 1))
        return np.c_[x, q[:, 1], d]
    lo, fr = 0.21 * h, 0.82 * h
    for z, a, b in ((lo, 0.01, 0.014), (fr, 0.009, 0.013), (h - 0.024, 0.02, 0.024)):
        o = float(belly(z))
        wrap(G, P, z, [(o - a, 0), (o + a, 0), (o + a, b), (o - a, b), (o - a, 0)], "fer_forge", c, crease=30, caps=(False, False))
    quads = []

    def flat(q, w, close=False, e=0.004):
        """Fer plat : face avant et, à 8 mm, face arrière à grands pas, cachée par l'avant (aucune au 4e étage)."""
        q, w = np.asarray(q, "f8"), np.broadcast_to(w, len(q))
        sides = [(q, w, e)]
        if near:
            j = list(range(0, len(q), 2)) if close else [0]
            while j[-1] < len(q) - 1 and not close:  # corde la plus longue qui reste à moins de 9 mm du fer
                m = j[-1] + 1
                while m < len(q) - 1:
                    a, t = q[j[-1]], q[m + 1] - q[j[-1]]
                    x = q[j[-1] + 1:m + 1] - a
                    if np.abs(x[:, 0] * t[1] - x[:, 1] * t[0]).max() > 0.009 * np.linalg.norm(t) or (x @ t).max() > t @ t:
                        break
                    m += 1
                j.append(m)
            sides.append((q[j], w[j] * (0.6 if len(j) < len(q) else 1), -e))
        for q, w, o in sides:
            A, B = (put(x, o) for x in ribbon(q, w, close)[:: 1 if o > 0 else -1])
            j = np.arange(len(A) if close else len(A) - 1)
            m = (j + 1) % len(A)
            quads.append(np.stack([B[j], B[m], A[m], A[j]], 1))
    deg = 22.5 if near else 72
    v = h / 0.98
    dot = lambda x, z, w=0.022, t=0.02: flat([(x, z - t / 2), (x, z + t / 2)], w, e=0.0095)  # noqa: E731
    basket = fer([(0.041, 0.457), (0.1, 0.443), (0.155, 0.406), (0.189, 0.354), (0.198, 0.3), (0.172, 0.248), (0.115, 0.221), (0.05, 0.238), (0.014, 0.288),
                  (0.028, 0.33), (0.07, 0.348), (0.11, 0.33), (0.121, 0.297), (0.107, 0.27), (0.085, 0.265), (0.071, 0.28), (0.079, 0.299), (0.093, 0.297)], deg)
    vase = [(0.041, 0.451), (0.043, 0.48), (0.074, 0.492), (0.094, 0.514)]
    lyre = np.r_[vase if near else vase[:1], fer([(0.092, 0.522), (0.056, 0.56), (0.024, 0.606), (0.008, 0.645), (0.006, 0.67), (0.012, 0.7), (0.031, 0.737), (0.062, 0.773), (0.104, 0.79), (0.155, 0.781),
                  (0.191, 0.75), (0.199, 0.716), (0.182, 0.682), (0.148, 0.67), (0.112, 0.683), (0.098, 0.711), (0.109, 0.735), (0.133, 0.741), (0.152, 0.727), (0.149, 0.706), (0.131, 0.703), (0.128, 0.718)], deg)]
    fork = fer([(0.018, 0.812), (0.007, 0.848), (0.006, 0.873), (0.017, 0.905), (0.044, 0.93), (0.081, 0.935), (0.109, 0.912), (0.104, 0.885), (0.081, 0.875), (0.063, 0.889), (0.068, 0.907), (0.084, 0.908), (0.086, 0.897)], 1.4 * deg)
    hook = fer([(0.0, 0.0), (0.011, 0.022), (0.03, 0.038), (0.049, 0.035), (0.057, 0.02), (0.047, 0.008), (0.036, 0.016)], 2 * deg)
    crook = np.r_[(hook * (-1, 1))[:0:-1], hook * -1] + (0.203, 0.576)
    taper = lambda q, w: np.interp(np.arange(len(q)), [0, 0.55 * len(q), len(q) - 1], [w, w, 0.72 * w])  # noqa: E731
    zz = np.array([0, 0.2, 0.4, 0.75, 0.98] if near else [0, 0.34, 0.98]) * h
    M = np.interp(mark, np.arange(len(P)), S)  # chaque pan a un nombre entier de motifs, un montant à chaque angle
    for u0, u1 in zip(M, M[1:]):
        n = max(1, round((u1 - u0) / 0.415))
        p = (u1 - u0) / n
        for k in range(n + (u1 == M[-1])):
            G.tube(put(np.c_[np.full(len(zz), u0 + k * p), zz]), 0.0095, "fer_forge", c, sides=3, caps=False)
            if near and 0 < k < n:
                dot(u0 + k * p, 0.325 * v, 0.036, 0.03)
                dot(u0 + k * p, 0.72 * v, 0.032)
        for k in range(n):
            m, x = u0 + (k + 0.5) * p, p / 0.406
            for q, w in ((basket, 0.0145), (lyre, 0.0145), (fork, 0.0125), *(((crook, 0.0115),) if near else ())):
                q = np.minimum(q, (0.2, 9))
                for f in (1, -1):
                    flat((q * (f * x, v) + (m, 0)), taper(q, w) if q is not crook else w)
            a = np.linspace(0, 2 * math.pi, 17 if near else 7)[:-1]
            flat(np.c_[m + 0.072 * np.sin(a), lo - 0.077 + 0.072 * np.cos(a)], 0.0125, True)
            flat([(m, 0.0), (m, lo - 0.145)], 0.012)
            if near:
                dot(m, 0.67 * v, 0.03)
                dot(m, 0.868 * v)
    G.quads(np.concatenate(quads), "fer_forge", c)


def round_balcony(G, w, d, mat, tint, kind, c):
    """Balcon en demi-cercle : dalle et garde-corps suivent une demi-ellipse."""
    n = 14 if G.lod == 0 else 7
    t = np.linspace(math.pi, 0, n + 1)
    P = np.stack([w / 2 + w / 2 * np.cos(t), d * np.sin(t)], 1)
    P[0, 1] = P[-1, 1] = 0.0
    solid = kind in ("beton", "pierre", "tole")
    m, cc = ("beton", c or tint) if kind != "tole" else ("metal_peint", c or "#8f979b")
    flat = lambda q, z, up: G.quads([[(q[i, 0], z, q[i, 1]), (q[i + 1, 0], z, q[i + 1, 1]), (q[i + 1, 0], z, 0.0), (q[i, 0], z, 0.0)][:: 1 if up else -1] for i in range(len(q) - 1)], mat, tint)  # noqa: E731
    if solid:
        e, h = (0.1, 1.0) if kind != "tole" else (0.03, 1.0)
        wrap(G, P, 0, [(0, -0.16), (0, h - 0.07), (0.02, h - 0.07), (0.02, h), (-e - 0.02, h), (-e - 0.02, h - 0.07), (-e, h - 0.07), (-e, 0)], m, cc, caps=(False, False))
        Q = np.maximum(offset(P, -e, False), 0)
        flat(Q, 0.0, True)
    else:
        wrap(G, P, 0, [(0, -0.16), (0, 0)], mat, tint, caps=(False, False))
        flat(P, 0.0, True)
        Q = offset(P, -0.05, False)
        ln = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        for i in range(n):
            a = Q[i + 1] - Q[i]
            rail_panel(G.at(Q[i, 0], 0, Q[i, 1], turn=math.atan2(a[1], a[0])), float(ln[i]), 0.98, "barreaux" if kind == "fer_forge" and ln[i] < 0.25 else kind, c, n=1, ends=i % 3 == 0, near=False)
    flat(P, -0.16, False)


def under(G, u0, u1, d, z, mat, tint, n):
    """Sous-face de balcon à caissons peu profonds, vue d'en bas."""
    F = lambda p, y: np.c_[p[:, 0], np.full(4, z + y), p[:, 1]]  # noqa: E731
    x = np.linspace(u0, u1, n + 1)
    for a, b in zip(x, x[1:]):
        P = rect(a, b, 0, d)
        m = min(0.1, d * 0.2)
        Q = rect(a + m, b - m, m, d - m)
        R = offset(Q, 0.03)
        G.skin([F(P, 0), F(Q, 0), F(R, 0.035)], mat, tint, 0, closed=True)
        G.quads([F(R, 0.035)], mat, tint)


# --------------------------------------------------------------------------- petits éléments

def downpipe(G, u, z, z1, color=None, mat="zinc", d0=0.0, foot=1.4):
    """Descente d'eau : tuyau, colliers, dauphin en fonte au pied. Le coude vers la gouttière vient du module des toits."""
    c = color or "#8d9296"
    r, d = 0.048, 0.09 + d0
    s, e = (10 if G.lod == 0 else 6), 0.45  # cinq pans tournés vers la rue (trois de loin) ; le dos, à 4 cm du mur, ne se voit pas
    pipe = lambda r, zs, m, c: G.lathe(u, 0, d, [(r, h) for h in zs], m, c, sides=s, half=e, crease=75)  # noqa: E731
    if z1 - z < 1:
        return
    foot = min(z + foot, (z + z1) / 2)
    low = z < G.z0 + 0.6
    zs = np.linspace(foot if low else z, z1, max(2, math.ceil((z1 - foot) / 3) + 1))
    pipe(r, zs, mat, c)
    if low:
        G.lathe(u, foot + 0.04, d, [(r * 1.14, z + 0.12 - foot), (r * 1.14, 0), (r, 0.01)], "metal_peint", shade(c, 0.55), sides=s, half=e, crease=75)
        G.tube([(u, z + 0.16, d), (u, z + 0.09, d + 0.02), (u, z + 0.05, d + 0.09)], r * 1.14, "metal_peint", shade(c, 0.55), sides=6 if G.lod == 0 else 5)
    if G.lod:
        return
    for h in np.arange(foot if low else z + 0.3, z1 - 0.3, 2.1):
        ring = [(r, -0.022), (r + 0.01, -0.02), (r + 0.01, 0.02), (r, 0.022)]
        G.lathe(u, h, d, ring if h < G.z0 + 9 else ring[1:3], mat, shade(c, 0.85), sides=s, half=e, crease=75)


def lamp(G, u, z, color=None):
    """Lanterne murale sur potence."""
    c = color or "#22262a"
    if G.lod:
        G.box(u - 0.09, u + 0.09, z - 0.2, z + 0.15, 0.3, 0.48, "metal_peint", c, skip="")
        return
    G.box(u - 0.05, u + 0.05, z + 0.08, z + 0.34, 0, 0.02, "metal_peint", c, bevel=0.006)
    a = np.linspace(0, math.pi * 0.95, 9)
    G.tube([(u, z + 0.14 + 0.2 * math.sin(x), 0.2 - 0.2 * math.cos(x)) for x in a], 0.011, "fer_forge", c, sides=5)
    G.lathe(u, z - 0.26, 0.4, [(0.05, 0), (0.075, 0.015), (0.12, 0.27)], "verre", "#f4e6c0", sides=6, crease=0)
    G.lathe(u, z + 0.01, 0.4, [(0.12, 0), (0.15, 0.005), (0.15, 0.02), (0.06, 0.1), (0.045, 0.14), (0.012, 0.18)], "metal_peint", c, sides=6, crease=0)
    G.lathe(u, z - 0.3, 0.4, [(0.001, 0), (0.025, 0.02), (0.055, 0.045)], "metal_peint", c, sides=6, crease=0)


def niche(G, u, z, w=0.7, h=1.5, mat="gres_taille", tint="#b39a8a"):
    """Statue de niche, silhouette drapée neutre, sous un dais et sur un culot."""
    G.lathe(u, z - 0.34, 0.0, [(0.02, 0), (0.1, 0.08), (0.14, 0.2), (0.26, 0.27), (0.28, 0.34)], mat, tint, sides=12, half=True)
    G.poly([(u + 0.28 * math.cos(a), z, 0.28 * math.sin(a)) for a in np.linspace(math.pi, 0, 9)][::1], mat, tint)
    H, near = h * 0.86, G.lod == 0
    n = 26 if near else 8
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)[::-1]
    # drapé : (hauteur, demi-largeur, demi-épaisseur, avancée, creux des plis), des pieds au cou, hanchement léger
    P = [(0, 0.17, 0.15, 0.0, 0.1), (0.02, 0.185, 0.16, 0.0, 0.12), (0.18, 0.165, 0.14, 0.01, 0.13), (0.38, 0.16, 0.125, 0.015, 0.11), (0.5, 0.155, 0.12, 0.01, 0.07),
         (0.6, 0.14, 0.11, 0.005, 0.04), (0.72, 0.175, 0.115, 0.0, 0.02), (0.785, 0.17, 0.095, 0.0, 0.0), (0.825, 0.08, 0.07, 0.005, 0.0), (0.85, 0.045, 0.045, 0.01, 0.0)]
    k, t = min(1.0, H / 1.1), shade(tint, 1.04)
    rows = []
    for y, w_, d_, f, c in P if near else P[::2] + P[-1:]:
        r = 1 + c * np.sin(7 * a + 1.5 * y + 2.0 * np.sin(a)) * (np.sin(a) > -0.6)
        lean = 0.025 * math.sin(3.2 * y) * k
        rows.append(np.c_[u + lean + k * w_ * r * np.cos(a), np.full(n, z + y * H), 0.15 + k * (f + d_ * r * np.sin(a))])
    G.skin(rows, mat, t, 50, closed=True)
    m = u + 0.025 * math.sin(3.2 * 0.85) * k
    G.lathe(m, z + 0.835 * H, 0.15 + 0.012 * k, [(0.04 * k, 0), (0.066 * k, 0.045 * H), (0.075 * k, 0.09 * H), (0.066 * k, 0.13 * H), (0.03 * k, 0.16 * H), (0.004, 0.165 * H)], mat, t, sides=12 if near else 6)
    if near:  # bras repliés, mains jointes sur la poitrine
        for x in (-1, 1):
            G.tube([(m + x * 0.155 * k, z + 0.75 * H, 0.15), (m + x * 0.19 * k, z + 0.62 * H, 0.16 + 0.03 * k), (m + x * 0.1 * k, z + 0.6 * H, 0.15 + 0.14 * k), (m + x * 0.02 * k, z + 0.665 * H, 0.15 + 0.15 * k)], 0.042 * k, mat, t, sides=7, r2=0.026 * k)
    wrap(G, [(u - 0.26, 0), (u - 0.2, 0.26), (u + 0.2, 0.26), (u + 0.26, 0)], z + h, [(0, 0), (0.03, 0.02), (0.03, 0.1), (0.06, 0.14), (0.06, 0.2), (-0.12, 0.42)], mat, tint, caps=(False, False))
    G.quads([[(u - 0.26, z + h, 0), (u + 0.26, z + h, 0), (u + 0.2, z + h, 0.26), (u - 0.2, z + h, 0.26)]], mat, tint)


def anchor(G, u, z, h=0.55, color=IRON):
    """Ancre de tirant en fer, posée sur le mur."""
    s = np.array([(0.09, 0.5), (0.03, 0.46), (0, 0.32), (0, -0.32), (-0.03, -0.46), (-0.09, -0.5)]) * (1, h)
    G.tube(np.c_[s + (u, z), np.full(len(s), 0.022)], 0.016, "fer_forge", color, sides=4)


VERTS = ("#4f6b34", "#5d7a3c", "#6b8246", "#47603a")


def cards(rng, cell, n, side):
    """`trees.cards`, avec l'atlas de feuillage en place : celui de 4 x 4 cases, ou l'ancien, qui n'a que quatre arbres."""
    from . import trees
    if hasattr(trees, "CELL"):
        return trees.cards(rng, cell, n, side)
    return trees.cards(rng, cell if cell in trees.ATLAS else "tilleul", n, side, min(1.0, 2.4 * side))


def foliage(G, p, v, face, side, feuille, hues, key, nrm=None):
    """Rameaux de l'atlas « feuillage » : p attache, v sens de la pousse, face orientation, en repère local (u, z, d).
    side : côté moyen d'une carte, le rameau entier est réduit d'autant (voir trees.cards)."""
    p, v, face = (np.asarray(q, "f8").reshape(-1, 3) for q in (p, v, face))
    if not len(p):
        return
    rng = np.random.default_rng(int(h01(G.seed, *key) * 2**31))
    uv, size = cards(rng, feuille, len(p), side)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    n = face - v * (face * v).sum(1)[:, None]
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None]
    u = np.cross(v, n) * size[:, :1] / 2
    a, b = p - v * size[:, 1:] * 0.15, p + v * size[:, 1:] * 0.85
    q = np.stack([a - u, a + u, b + u, b - u], 1)
    k = rng.integers(0, len(hues), len(p))
    m = n if nrm is None else np.asarray(nrm, "f8").reshape(-1, 3)
    m = m / np.linalg.norm(m, axis=1)[:, None]
    back = (m * n).sum(1) < 0  # carte à deux faces : l'endroit regarde vers la lumière
    q[back], uv[back] = q[back][:, [1, 0, 3, 2]], uv[back][:, [1, 0, 3, 2]]
    for j, c in enumerate(hues):
        G.quads(q[k == j], "feuillage", c, uv[k == j] - G.uv, np.repeat(m[k == j][:, None], 4, 1))


def bush(G, u, z, d, r, h, n, key, hues=VERTS, side=0.2, feuille="tilleul", flat=1.0):
    """Touffe : rameaux tirés d'une souche vers le haut et le pourtour. r : rayon au sol, h : hauteur, flat : épaisseur relative en d."""
    K = np.array([[h01(G.seed, *key, i, j) for j in range(5)] for i in range(n)])
    a = 2 * math.pi * (K[:, 0] + np.arange(n)) / n * 1.0
    s = np.sqrt(K[:, 1])
    out = np.c_[np.cos(a) * s, 0 * a, np.sin(a) * s * flat]
    p = np.array([u, z, d]) + out * (0.55 * r) + np.c_[0 * a, h * (0.05 + 0.5 * K[:, 2]), 0 * a]
    v = out * 0.8 + np.c_[0.3 * (K[:, 3] - 0.5), 0.75 + 0 * a, 0.3 * (K[:, 4] - 0.5)]
    foliage(G, p, v, out + (0, 0.35, 0.25), side, feuille, hues, (*key, "bush"), out + (0, 0.6, 0.3))


def pot(G, u, z, d, r):
    """Plante en pot : r rayon du pot."""
    G.lathe(u, z, d, [(0.7 * r, 0), (r, 1.7 * r), (1.08 * r, 1.75 * r), (1.08 * r, 2 * r)], "carrelage", pick(("#a65f42", "#d9d2c4", "#6f7f86"), G.seed, "pot", u, z), sides=8)
    bush(G, u, z + 1.8 * r, d, 1.4 * r, 3 * r, 9 if G.lod == 0 else 4, ("feuilles", u, z), side=2.2 * r if G.lod == 0 else 3 * r)


def climbing(G, sorte, u, z, d, w, h, tint, key, free=None):
    """Lierre, vigne ou géraniums de `trees.grimpante`, posés sur w x h mètres à partir du coin (u, z). free(u, z) : cartes à garder."""
    from . import trees
    if not hasattr(trees, "grimpante"):  # ancien atlas : rameaux de tilleul semés sur la surface
        k = int(min(260, 34 * w * h + 8)) if G.lod == 0 else int(min(44, 6 * w * h + 4))
        K = np.random.default_rng(int(h01(G.seed, *key) * 2**31)).random((k, 6))
        x, y = u + w * K[:, 0], z + h * K[:, 1]
        ok = np.ones(k, bool) if free is None else free(x, y)
        p = np.c_[x, y, d + 0.04 + 0.1 * K[:, 2]][ok]
        v = np.c_[K[:, 3] - 0.5, np.full(k, 0.7), 0.5 * K[:, 4] - 0.1][ok]
        foliage(G, p, v, np.c_[K[:, 4] - 0.5, 0.3 * K[:, 3], np.ones(k)][ok], 0.3 if G.lod == 0 else 0.6, "tilleul", [shade(tint, q) for q in (0.75, 0.9, 1.05, 1.2)], key)
        return
    q, uv, n, t = trees.grimpante(sorte, w, h, int(h01(G.seed, *key) * 2**31), G.lod)
    q = q + (u, z, d)
    c = q.mean(1)
    ok = np.ones(len(q), bool) if free is None else free(c[:, 0], c[:, 1])
    step = np.clip(np.round((t - 0.7) / 0.11), 0, 5)
    for k in np.unique(step[ok]):
        i = ok & (step == k)
        G.quads(q[i], "feuillage", shade(tint, 0.7 + 0.11 * k), uv[i] - G.uv, np.repeat((n[i] / np.linalg.norm(n[i], axis=1)[:, None])[:, None], 4, 1))


def planter(G, u, z, w=0.9, color="#8a5a40", d=0.05):
    """Jardinière garnie de géraniums, posée sur un appui : ils débordent un peu devant le bac."""
    G.box(u - w / 2, u + w / 2, z, z + 0.17, d, d + 0.18, "metal_peint", color, skip="", bevel=0.01)
    climbing(G, "geranium", u - w / 2 - 0.03, z + 0.02, d + 0.03, w + 0.06, 0.46, pick(VERTS, G.seed, "vert", u, z), ("plante", u, z))
