"""Éléments isolés d'une façade (`extras` des fiches) : descentes, marches, stores, plaques, auvents, treilles...

`u` est le bord gauche ou l'axe selon les fiches : `centred` tranche façade par façade, `left` donne le bord gauche. Tout ce qui tient au
toit (lucarnes, châssis, tourelles...) appartient à `roof.py` et se saute ici, comme tout genre inconnu.
"""
from __future__ import annotations

import math

import numpy as np

from . import ornament as O
from . import signs
from .objets import OBJETS
from .ornament import h01, pick, rect, shade

CENTER = {"marches", "degres", "frise", "allege_consoles", "tablette_consoles", "consoles_appui", "plaque_numero", "lampe", "lanterne", "projecteur", "pot_mural", "statue", "niche", "ancre", "applique",
          "applique_ovale", "medaillon", "medaillon_sculpte", "fleuron_accolade", "allege_sculptee", "colonne", "panneau_rond", "horloge", "motif_vitrine", "film_vague", "soleil_peint"}
SAME = {"degres": "marches", "consoles_appui": "allege_consoles", "allege_sculptee": "frise", "relief_sculpte": "frise", "plante_grimpante": "vigne", "store_replie": "store_banne", "auvent_toile": "store_banne",
        "descente_fonte": "descente", "ventilation": "grille_ventilation", "auvent_beton": "marquise", "auvent_verre": "marquise", "panneau_enseigne": "panneau", "porte_menu": "panneau_menu", "pilastre_cannele": "pilastre",
        "coffret_technique": "coffret", "boite_interphone": "interphone", "entablement": "entablement_devanture", "corbeau": "console"}
FLAT = dict(  # genre : (matière, teinte, épaisseur, cadre)
    plaque=("metal", "#7d7768", 0.018, 0), panneau=("enseigne", "#b9b4a8", 0.025, 1), panneau_menu=("enseigne", "#e6e2d6", 0.03, 1), ardoise_menu=("enseigne", "#26292a", 0.03, 1),
    panneau_parchemin=("enseigne", "#d9bd8a", 0.02, 0), plaque_accessibilite=("enseigne", "#2f7fb5", 0.008, 0), coffret=("metal_peint", "#cfcabd", 0.04, 1), interphone=("metal", "#8c8f90", 0.02, 1),
    boites_lettres=("metal_peint", "#5b5f61", 0.12, 0), boite_eau=("zinc", "#8b8f92", 0.16, 0), panneau_interdit=("enseigne", "#e8e6e2", 0.012, 0), medaillon=("enseigne", "#e3c98e", 0.02, 1))


def centred(f, L):
    """La fiche donne-t-elle l'axe des éléments larges ? Un élément hors du mur tranche, sinon l'alignement sur les baies."""
    big = [x for x in f.get("extras", []) if x["kind"] not in CENTER and x.get("w", 0) > 0.3 and x["kind"] not in ("lucarne", "chassis_toit", "baie_comble")]
    if any(x["u"] - x["w"] / 2 < -0.12 for x in big):
        return False
    if any(x["u"] + x["w"] > L + 0.12 for x in big):
        return True
    axes = [o["u"] for o in f.get("openings", [])] + [b["u"] + b["w"] / 2 for b in f.get("balconies", [])]
    near = lambda v: any(abs(v - a) < 0.12 for a in axes)  # noqa: E731
    return sum(near(x["u"]) - near(x["u"] + x["w"] / 2) for x in big) > 0


def left(x, f, L):
    """Bord gauche d'un élément."""
    w = x.get("w", 0.0)
    if x["kind"] == "jardiniere" and w > 0.3:  # la lecture qui la pose le mieux sur un balcon ou un appui
        on = [(b["u"], b["u"] + b["w"]) for b in f.get("balconies", []) if b["z"] < x["z"] < b["z"] + 1.4]
        on = on or [(o["u"] - o["w"] / 2 - 0.15, o["u"] + o["w"] / 2 + 0.15) for o in f.get("openings", []) if abs(o["z"] - x["z"]) < 1.3 and o["z"] > f["z0"] + 0.4]
        fit = [max([min(b, u + w) - max(a, u) for a, b in on] or [0.0]) for u in (x["u"], x["u"] - w / 2)]
        if abs(fit[0] - fit[1]) > 0.05:
            return x["u"] - (w / 2 if fit[1] > fit[0] else 0.0)
    mid = x["kind"] in CENTER or centred(f, L) or x["u"] + w > L + 0.12
    return x["u"] - w / 2 if mid and x["u"] - w / 2 > -0.12 else x["u"]


def cables(H, u, z, x, c, L):
    """Potence de ligne aérienne d'après rp-1950 : deux bras en V, deux traverses vers la rue, isolateurs de porcelaine, fils.
    Les fils longent le mur et franchissent la rue au-delà de l'angle le plus proche, sur `portee` mètres ou jusqu'au point `vers`
    [x, y, z]. `isolateurs` : nombre par traverse. `fils` : false pour une potence nue. `coupe` : il n'en reste que deux moignons."""
    l, c, s = max(x.get("l", 1.2), 0.4), c or "#3b3a37", 1 if u > L / 2 else -1
    feet = [min(max(u + s * a, 0.06), L - 0.06) for a in (-0.5, 0.12)]
    if x.get("coupe"):
        for k, a in enumerate(feet):
            H.tube([(a, z, -0.01), (a + 0.05 * s, z - 0.02, 0.09), (a + 0.09 * s, z - 0.05 + 0.04 * k, 0.15)], 0.011, "fer_forge", "#4a3a30", sides=4)
        return
    bars, d0, d1 = [u + s * a for a in (0.06, 0.53)], 0.76 * l, 1.25 * l
    tip = (u + 0.31 * s, z, 0.93 * l)
    for a in feet:
        H.tube([(a, z, -0.01), tip], 0.019, "fer_forge", c, sides=4 if H.lod else 6)
        if H.lod == 0:
            H.lathe(a, z - 0.05, 0.004, [(0.045, 0), (0.045, 0.1)], "fer_forge", c, sides=6, half=True)
    H.box(min(bars) - 0.02, max(bars) + 0.02, z + 0.016, z + 0.036, tip[2] - 0.02, tip[2] + 0.02, "fer_forge", c, skip="")
    n = max(1, int(x.get("isolateurs", 4)))
    D = np.linspace(d0 + 0.04, d1 - 0.04, n) if n > 1 else np.array([tip[2]])
    for b in bars:
        H.box(b - 0.013, b + 0.013, z + 0.036, z + 0.056, d0, d1, "fer_forge", c, skip="")
        for d in D if H.lod == 0 else ():
            H.lathe(b, z + 0.056, d, [(0.008, 0), (0.008, 0.035)], "fer_forge", c, sides=4)
            H.lathe(b, z + 0.08, d, [(0.012, 0.008), (0.038, 0), (0.04, 0.03), (0.025, 0.048), (0.032, 0.066), (0.029, 0.09), (0.004, 0.1)], "enseigne", "#ded9cb", sides=7)
    if H.lod or x.get("fils") is False:
        return
    y = z + 0.128  # gorge de l'isolateur
    end = (np.asarray(x["vers"], "f8") - H.o) @ H.R.T if x.get("vers") else np.array([bars[1] + s * x.get("portee", 24.0), y, D.mean()])
    t = np.linspace(0, 1, 11)[:, None]
    for d in D:
        o, e = np.array([bars[1], y, d]), end + (0, 0, d - D.mean())
        q = o + (e - o) * t - np.array([0, 0.06, 0]) * np.linalg.norm(e - o) * t * (1 - t)  # flèche : 1,5 % de la portée
        H.tube([(bars[0] - 0.05 * s, y, d), *q], 0.004, "metal", "#2b2a28", sides=3, caps=False)


def pane(bays, u, z):
    """Baie vitrée qui contient ce point, et la profondeur où une découpe se colle sur sa vitre."""
    b = next((b for b in bays if b.t in ("vitrine", "porte", "fenetre", "porte_fenetre") and b.ul < u < b.ur and b.zb < z < b.zt), None)
    return b, b and b.df - (0.028 if b.t == "porte" else 0.02)


def build(G, x, f, W, S, bays=()):
    k = SAME.get(x["kind"], x["kind"])
    L = S["u1"]
    u, z = x["u"], x["z"]
    a, w, h = left(x, f, L), x.get("w", 0.3), x.get("h", 0.3)
    m = min(max(a + w / 2, 0.05), L - 0.05)
    d = max(W.base(m if "w" in x else min(max(u, 0.02), L - 0.02), z + min(h, 1) / 2), -0.2)
    r = S["relief"]
    if "pose" in x:  # profondeur de la surface qui porte l'objet, prise telle quelle
        d, r = x["pose"], 0.0
    H = G.at(0, 0, d) if d else G
    c = x.get("color")
    if k in ("descente", "gouttiere"):
        under = O.top_at(f, u) - (f.get("cornice") or {}).get("h", 0.0) - 0.12
        top = x.get("z1") or (z + x["h"] if x.get("h") else under)
        O.downpipe(H, min(max(u, 0.07), L - 0.07), z, min(top, under), c, x.get("material", "zinc"), r, x.get("dauphin", 1.4))
    elif k == "support_cables":
        cables(H, u, z, x, c, L)
    elif k == "lampe":
        O.lamp(H, u, z, c)
    elif k == "lanterne":
        s, D = h / 0.45, x.get("d", 0.16)  # d : de l'axe de la lanterne au mur
        J = H.at(u, z, r)
        if D < 0.3:
            J.tube([(0, h, 0), (0, h + 0.03, 0.56 * D), (0, h - 0.02, D)], 0.008, "fer_forge", O.IRON, sides=4)
        else:  # potence : bras, crosse et platine
            J.box(-0.03, 0.03, h - 0.3, h + 0.16, 0, 0.012, "fer_forge", O.IRON)
            J.tube([(0, h + 0.1, 0), (0, h + 0.1, D + 0.03)], 0.013, "fer_forge", O.IRON, sides=5)
            J.tube([(0, h - 0.24 + 0.34 * math.sin(q), 0.75 * D * (1 - math.cos(q))) for q in np.linspace(0, math.pi / 2, 7 if G.lod == 0 else 3)], 0.009, "fer_forge", O.IRON, sides=4, caps=False)
            J.tube([(0, h + 0.1, D), (0, h - 0.02, D)], 0.007, "fer_forge", O.IRON, sides=4)
        J.lathe(0, 0, D, [(0.05 * s, 0), (0.1 * s, 0.28 * s)], "verre", "#f2e3bb", sides=6, crease=0)
        J.lathe(0, 0.28 * s, D, [(0.12 * s, 0), (0.12 * s, 0.015), (0.03 * s, 0.13 * s), (0.005, 0.16 * s)], "metal_peint", c or O.IRON, sides=6, crease=0)
        J.lathe(0, -0.03 * s, D, [(0.01, 0), (0.055 * s, 0.02 * s), (0.055 * s, 0.035 * s)], "metal_peint", c or O.IRON, sides=6, crease=0)
    elif k == "projecteur":
        J = H.at(u, z, 0)
        J.box(-0.02, 0.02, -0.02, 0.02, 0, 0.12, "metal_peint", c or "#4a4f52")
        J.box(-0.09, 0.09, -0.1, 0.05, 0.1, 0.17, "metal_peint", c or "#4a4f52", skip="", bevel=0.015 if G.lod == 0 else 0)
    elif k in ("statue", "niche"):
        O.niche(H, u, z, x.get("w", 0.7), x.get("h", 1.4), x.get("material", "gres_taille"), c or "#b39482")
    elif k == "ancre":
        O.anchor(H, u, z, x.get("h", 0.55), c or O.IRON)
    elif k == "jardiniere":
        jardiniere(H, a, z, w, h, c or "#8a5a40", x.get("d"), f, S)
    elif k == "pot_mural":
        O.planter(H, u, z, min(w, 0.25), c or "#a35f48", r + 0.01)
    elif k == "chasse_roue":
        t = c or "#9a8578"
        if "w" in x and w > 0.3:
            H.lathe(a + w / 2, z, 0.0, [(w / 2, 0), (0.46 * w, 0.4 * h), (0.3 * w, 0.85 * h), (0.02, h)], "gres_taille", t, sides=12 if G.lod == 0 else 6, half=True)
        else:
            H.lathe(u, z - 0.05, 0.0, [(0.22, 0), (0.2, 0.1), (0.15, 0.4), (0.12, 0.55), (0.07, 0.64), (0.005, 0.67)], "gres_taille", t, sides=12 if G.lod == 0 else 6, half=True)
    elif k == "marches":
        marches(H, a, z, w, h, x.get("d", 0.3), c or "#a88672", x.get("material", "gres_taille"))
    elif k == "plaque_numero":
        t = str(x.get("texte", ""))
        ww, hh = x.get("w", 0.1 + 0.045 * len(t)), x.get("h", 0.13)
        signs.build(H, {"text": t or " ", "u": u - ww / 2, "z": z, "w": ww, "h": hh, "kind": "plaque_rue", "bg": x.get("bg") or c or signs.PLAQUE, "color": "#f3f2ee"}, r)
    elif k in ("frise", "allege"):
        frise(H, a, z, w, h, c or shade(S["wall"][1], 0.95), S, x.get("motif"))
    elif k == "colonne":
        r0, y, D = x.get("diametre", 0.3) / 2, z + x.get("h", 3.0), x.get("d", 0.0)
        t, s, m = c or "#b9b2a6", 14 if G.lod == 0 else 7, O.matter(x.get("material") or "beton")
        G.lathe(u, z - 0.1, D, [(r0 * 1.25, 0), (r0 * 1.25, 0.22), (r0, 0.27)] if G.lod == 0 else [(r0, 0), (r0, 0.2)], m, t, sides=s)
        G.tube([(u, z + 0.1, D), (u, y, D)], r0, m, t, sides=s, caps=False)
        G.poly([(u + r0 * math.cos(q), y, D - r0 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, s, endpoint=False)], m, t)
    elif k in ("applique", "medaillon_sculpte"):
        if k == "applique":
            H.box(a, a + w, z, z + h, r, r + 0.7 * w, "metal_peint", c or "#4a4f52", bevel=0.1 * w if G.lod == 0 else 0)
        else:
            q = np.linspace(0, 2 * math.pi, 14 if G.lod == 0 else 7, endpoint=False)[::-1]
            E = lambda s, y: np.c_[u + s * w / 2 * np.cos(q), z + h / 2 + s * h / 2 * np.sin(q), np.full(len(q), y)]  # noqa: E731
            m_ = S["wall"][0] if S["wall"][0] != "brique" else "gres_taille"
            H.skin([E(0.35, 0.05), E(0.72, 0.035), E(0.78, 0.02), E(0.86, 0.04), E(1, 0.034), E(1, 0)], m_, c or S["wall"][1], 40, closed=True)
            H.poly(E(0.35, 0.05)[::-1], m_, c or S["wall"][1])
    elif k == "fleuron_accolade" and x.get("texte"):
        date_relief(H, u, z, w, h, r, x.get("material") or O.stone_of(f), c or S["wall"][1], str(x["texte"]))
    elif k == "fleuron_accolade":
        st, t = O.stone_of(f), c or S["wall"][1]
        n = 6 if G.lod == 0 else 3
        q = np.linspace(0, 1, n + 1)
        side = np.c_[0.5 * w * (1 - q) ** 1.8, h * 0.72 * q]
        ln = np.concatenate([side * (-1, 1), side[-2::-1]]) + (u, z)
        g = [np.c_[O.offset(ln, e, False), np.full(len(ln), y)] for e, y in ((0, r), (0, r + 0.06), (0.05, r + 0.06), (0.05, r))]
        H.skin(g, st, t, 30)
        H.lathe(u, z + 0.68 * h, r + 0.03, [(0.02, 0), (0.05, 0.05), (0.03, 0.1), (0.055, 0.16), (0.01, 0.32 * h)], st, t, sides=6)
    elif k == "lunette_ceramique":
        lunette(H, a, z, w, h, c or "#5f8f8d", S, f)
    elif k == "cannelures" or k == "denticules" and h > 1.8 * w:  # montant cannelé, à fleur du chambranle
        first = len(G.m.P)
        O.fluted(H, a, a + w, z, z + h, 0, x.get("d", 0.05), O.stone_of(f), c or S["wall"][1], x.get("n", max(2, round(w / 0.045))), 0.045, round_=z < G.z0 + 5)
        O.whole(G, first)
        H.quads([[(a, z + h, x.get("d", 0.05)), (a + w, z + h, x.get("d", 0.05)), (a + w, z + h, 0), (a, z + h, 0)]], O.stone_of(f), c or S["wall"][1])
    elif k == "moulure_arc":
        q = np.linspace(math.pi, 0, 13 if G.lod == 0 else 7)
        D = x.get("d", 0.08)
        O.rake(H, np.c_[a + w / 2 + w / 2 * np.cos(q), z + (h - 0.08) * np.sin(q)], [(0, 0), (0, 0.6 * D), (0.03, D), (0.08, D), (0.08, 0)], O.stone_of(f), c or S["wall"][1])
    elif k == "denticules" and "h" in x:
        n = max(2, round(w / max(1.65 * h, 0.12)))
        q = a + w / n * (np.arange(n) + 0.5)
        O.blocks(H, q - 0.3 * w / n, q + 0.3 * w / n, z, z + h, 0, min(x.get("d", 0.06), 0.3), O.stone_of(f), c or S["wall"][1])
    elif k in ("corbeaux", "consoles_entablement", "console"):
        n = max(1, round(w / 0.55)) if k != "console" else 1
        for i in range(n):
            O.corbel(H, a + w / n * (i + 0.5), z + h, min(0.18, 0.5 * w / n) if n > 1 else min(w, 0.3), h, 0, x.get("d", 0.8 * h), O.stone_of(f), c or S["wall"][1], n=5 if G.lod == 0 else 2, style=x.get("style") if x.get("style") in O.CORBELS else None)
    elif k == "pilastre":
        D, t, st = x.get("d", 0.05), c or S["wall"][1], O.stone_of(f)
        H.box(a, a + w, z, z + h, 0, D, st, t, skip="dzZ", lm=w * h > 2)
        for y0, y1 in ((z, z + 0.16), (z + h - 0.2, z + h)):
            H.box(a - 0.03, a + w + 0.03, y0, y1, 0, D + 0.03, st, t, bevel=0.012 if G.lod == 0 else 0)
        n = max(2, round(w / 0.09))
        if G.lod == 0:  # listels entre les cannelures
            q = a + 0.03 + (w - 0.06) * (np.arange(n) + 0.5) / n
            O.blocks(H, q - 0.014, q + 0.014, z + 0.2, z + h - 0.24, D - 0.001, D + 0.012, st, t)
    elif k == "chaine_angle":
        n = max(1, round(h / 0.38))
        for i in range(n):
            j = 0.004
            H.box(a, a + w, z + i * h / n + j, z + (i + 1) * h / n - j, 0, 0.03, O.stone_of(f), shade(c or S["wall"][1], 0.95 + 0.1 * h01(G.seed, "chaine", a, i)), bevel=0.012 if G.lod == 0 and i * h / n < 6 else 0)
    elif k == "volet_coulissant":
        t, y = c or "#8a5a40", r + 0.03
        H.box(a, a + w, z, z + h, y, y + 0.025, "bois_peint", shade(t, 0.8), skip="", bevel=0)
        n = max(4, round(h / 0.09))
        if G.lod == 0:
            q = z + h * (np.arange(n) + 0.5) / n
            for v in q:
                H.box(a + 0.02, a + w - 0.02, v - 0.028, v + 0.028, y + 0.025, y + 0.045, "bois_peint", t, skip="d")
        H.box(a - 0.3 * w, a + 1.3 * w, z + h + 0.005, z + h + 0.05, r, y + 0.05, "metal", "#8d9296")
    elif k == "tablette_garde_corps":
        H.box(a, a + w, z + h - 0.05, z + h, x.get("d", 0.3) - 0.08, x.get("d", 0.3) + 0.12, "bois_peint", c or "#6d4a32", skip="", bevel=0.01 if G.lod == 0 else 0)
    elif k in ("motif_vitrine", "film_vague", "soleil_peint"):
        signs.motif(G, x, a, [(b, pane([b], b.u, (b.zb + b.zt) / 2)[1]) for b in bays if b.t in ("vitrine", "porte", "fenetre", "porte_fenetre")])
    elif k == "panneau_rond":
        R = x.get("diametre", w) / 2
        b, y = pane(bays, u, z)
        if b and "pose" not in x:  # pastille collée sur la vitre
            signs.motif(G, {"formes": [], "motif": "disque", **x}, u - R, [(b, y)], (z - R, 2 * R, 2 * R))
            return
        ban = "interdit" in str(x.get("motif", ""))
        q = np.linspace(0, 2 * math.pi, 20 if G.lod == 0 else 8, endpoint=False)
        E = lambda s, y: np.c_[u + s * R * np.cos(q), z + s * R * np.sin(q), np.full(len(q), y)]  # noqa: E731
        H.poly(E(1, r + 0.02), "enseigne", "#b3282d" if ban else c or "#d8d5cc")
        H.skin([E(1, r + 0.02)[::-1], E(1, r)[::-1]], "metal", "#9a9c9c", closed=True)
        if ban:
            H.poly(E(0.78, r + 0.0255), "enseigne", "#2456a6")
            s = R * 0.76 * math.sqrt(0.5)
            H.quads([[(u - s - 0.012, z + s - 0.012, r + 0.031), (u + s - 0.012, z - s - 0.012, r + 0.031), (u + s + 0.012, z - s + 0.012, r + 0.031), (u - s + 0.012, z + s + 0.012, r + 0.031)]], "enseigne", "#b3282d")
    elif k in ("allege_consoles", "tablette_consoles"):
        D, t, st = x.get("d", 0.18), c or S["wall"][1], O.stone_of(f)
        if k == "tablette_consoles":
            H.box(a, a + w, z + h - 0.09, z + h, 0, D, st, t, bevel=0.015 if G.lod == 0 else 0)
            z, h, D = z, h - 0.09, D * 0.85
        for y in (a + 0.14, a + w - 0.14):
            if G.lod == 0:
                O.corbel(H, y, z + h, 0.15, h, 0, D * (0.8 if k == "allege_consoles" else 1), st, t, n=4)
            else:
                H.box(y - 0.07, y + 0.07, z, z + h, 0, D * 0.6, st, t)
    elif k == "store_banne":
        store(H, a, z, w, h, x.get("d", 1.0), c or "#a13c33", x.get("color2"), x.get("ouvert", 1 if x.get("d", 1.0) > 0.5 else 0), x.get("festons"))
    elif k == "marquise":
        marquise(H, a, z, w, h, x.get("d", 1.0), c or "#5d6668", x.get("forme"))
    elif k in ("auvent_tuiles", "auvent_ardoise", "auvent_zinc", "auvent"):
        auvent(H, a, z, w, h, x.get("d", 0.9), c, "ardoise" if "ardoise" in k else "zinc" if "zinc" in k else "tuile_plate")
    elif k == "entablement_devanture":
        D, t = x.get("d", 0.3), c or "#4b3a30"
        O.wrap(H, [(a, 0), (a, D * 0.55), (a + w, D * 0.55), (a + w, 0)], z, [(0, 0), (0.02, 0.0), (0.02, 0.05), (0, 0.06), (0, 0.6 * h), *O.arc(0.02, 0.62 * h, 0.38 * D, 0.85 * h, 3, True), (0.45 * D, 0.87 * h), (0.45 * D, h)],
               "bois_peint", t, caps=(False, False))
        H.quads([[(a, z, 0), (a + w, z, 0), (a + w, z, D * 0.55), (a, z, D * 0.55)]], "bois_peint", shade(t, 0.8))
        e = 0.45 * D
        H.quads([[(a - e, z + h, D), (a + w + e, z + h, D), (a + w + e, z + h + 0.06, 0), (a - e, z + h + 0.06, 0)]], "zinc", x.get("couverture_couleur") or "#8f979b")
    elif k == "pilastre_devanture":
        D, t = x.get("d", 0.1), c or "#4b3a30"
        b = 0.01 if G.lod == 0 else 0
        H.box(a, a + w, z, z + h, 0, D, "bois_peint", t, skip="dzZ")
        H.box(a - 0.02, a + w + 0.02, z, z + 0.24, 0, D + 0.025, "bois_peint", t, bevel=b)
        H.box(a - 0.025, a + w + 0.025, z + h - 0.16, z + h, 0, D + 0.03, "bois_peint", t, bevel=b)
        if G.lod == 0:
            from .windows import panel
            panel(H, a + 0.03, a + w - 0.03, z + 0.32, z + h - 0.24, D, "bois_peint", t, 0.45)
    elif k == "boule_pierre":  # boule sur un dé, au bout d'un muret ou d'un perron
        R, st, t = w / 2, x.get("material") or O.stone_of(f), c or "#a39a8a"
        zb, y, n, e = z + max(h - 2 * R, 0.03), x.get("d", 0.0), 7 if G.lod == 0 else 4, 0.7 * R
        q = math.pi * np.r_[np.linspace(-0.36, 0, n // 2 + 1)[:-1], np.linspace(0, 0.5, n // 2 + 1)]
        H.box(u - e, u + e, z, zb - 0.02, y - e, y + e, st, t, skip="z", bevel=0.015 if G.lod == 0 else 0)
        H.lathe(u, zb - 0.02, y, [(0.5 * R, 0), *((max(R * math.cos(p), 0.002), 0.02 + R + R * math.sin(p)) for p in q)], st, t, sides=16 if G.lod == 0 else 8)
    elif k == "tuyau_poele":
        R, t, D = x.get("diametre", 0.16) / 2, c or "#4a4744", x.get("d", 0.22)
        n = 10 if G.lod == 0 else 5
        H.tube([(u, z, -0.02), (u, z, D - R), (u, z + 0.6 * R, D - 0.3 * R), (u, z + 1.6 * R, D), (u, z + h, D)], R, "metal_peint", t, sides=n, caps=False)
        H.lathe(u, z + h + 0.07, D, [(0.0, 0.0), (1.9 * R, 0.0), (0.1 * R, 1.1 * R), (0.002, 1.12 * R)], "metal_peint", t, sides=n)
        if G.lod == 0:
            for i in range(3):
                g = 2 * math.pi * i / 3
                H.box(u + 0.8 * R * math.cos(g) - 0.006, u + 0.8 * R * math.cos(g) + 0.006, z + h - 0.05, z + h + 0.075, D + 0.8 * R * math.sin(g) - 0.003, D + 0.8 * R * math.sin(g) + 0.003, "metal_peint", t, skip="zZ")
            for y in np.arange(z + 0.5, z + h - 0.1, 1.0):
                H.lathe(u, y, D, [(1.0 * R, 0), (1.12 * R, 0.004), (1.12 * R, 0.03), (1.0 * R, 0.034)], "metal_peint", shade(t, 1.15), sides=n)
                H.box(u - 0.008, u + 0.008, y + 0.008, y + 0.026, 0, D - R, "metal_peint", shade(t, 0.8), skip="dD")
    elif k == "grille_extensible":  # losanges seuls ; `ouvert` : part libre au milieu ; `rubans` : teintes des rubans noués
        t, op = c or "#5f666b", x.get("ouvert", 0.0)
        for i, (p, q) in enumerate(((a, a + w * (1 - op) / 2), (a + w * (1 + op) / 2, a + w)) if op else ((a, a + w),)):
            H.box(p, p + 0.018, z, z + h, r, r + 0.03, "fer_forge", t)
            H.box(q - 0.018, q, z, z + h, r, r + 0.03, "fer_forge", t)
            O.lattice(H, p + 0.018, q - 0.018, z, z + h, r + 0.015, 0.11 if G.lod == 0 else 0.3, 0.006, t, k=1.6)
            if x.get("rubans") and G.lod == 0:
                n, m = int(170 * (q - p) * h), max(1, round((q - p) / 0.085))  # en guirlandes serrées, un brin tous les 8 cm
                K = np.array([[h01(G.seed, "ruban", a, i, j, s) for s in range(7)] for j in range(n)]).T
                U, Z = p + (q - p) * (np.arange(n) % m + 0.5) / m + 0.022 * (K[0] - 0.5), z + 0.08 + (h - 0.08) * K[1] ** 0.9
                l, e, Y, hue = 0.05 + 0.08 * K[2], 0.0035 + 0.003 * K[3], r + 0.026 + 0.03 * K[4], (K[5] * 97 % 1 * len(x["rubans"])).astype(int)
                s = np.stack([0 * U, 1.1 * l * (K[5] - 0.5), 1.1 * l * (K[5] + 0.7 * K[6] - 0.85)])  # noué en haut, plié au milieu
                L = lambda i, v: np.stack([U + s[i] + v * e, np.maximum(Z - i * l, z), Y + 0.006 * (i == 1)], -1)  # noqa: B023, E731
                Q = np.concatenate([np.stack([L(i + 1, -1), L(i + 1, 1), L(i, 1), L(i, -1)], 1) for i in (0, 1)])
                hue = np.r_[hue, hue]
                for j, tt in enumerate(x["rubans"]):
                    H.quads(Q[hue == j], "tissu", tt)  # le revers n'est visible que du dedans
    elif k in ("grille", "grille_ventilation"):
        t = c or "#5f666b"
        H.box(a, a + w, z, z + h, r, r + 0.012, "metal_peint", shade(t, 0.35))
        n = max(2, round((h if k == "grille_ventilation" else w) / (0.045 if k == "grille_ventilation" else 0.1)))
        if G.lod == 0:
            for i in range(n):
                if k == "grille_ventilation":
                    y = z + (i + 0.5) * h / n
                    H.box(a, a + w, y - 0.012, y + 0.008, r + 0.012, r + 0.024, "metal_peint", t, skip="duU")
                else:
                    y = a + (i + 0.5) * w / n
                    H.box(y - 0.008, y + 0.008, z, z + h, r + 0.012, r + 0.03, "fer_forge", t, skip="dzZ")
    elif k in ("vigne", "lierre"):
        climber(H, a, z, w, h, c or ("#4f6b34" if k == "lierre" else "#6f7d3a"), r, x, bays)
    elif k == "banc_bois":
        t = c or "#6b4a37"
        for i in range(3):
            H.box(a, a + w, z + 0.44, z + 0.475, 0.08 + 0.13 * i, 0.19 + 0.13 * i, "bois_peint", shade(t, 0.95 + 0.05 * i), skip="", bevel=0.005 if G.lod == 0 else 0)
        for y in (0.54, 0.66):
            H.box(a, a + w, z + y, z + y + 0.09, r + 0.02, r + 0.05, "bois_peint", t, skip="", bevel=0.005 if G.lod == 0 else 0)
        for y in (a + 0.12, a + w - 0.18):
            H.box(y, y + 0.06, z, z + 0.44, 0.1, 0.42, "bois_peint", shade(t, 0.8), skip="zZ")
    elif k == "rampe":
        t, D = c or "#4d5350", x.get("d", 1.2)
        O.rail_panel(H.at(a, z, D), w, h, "barreaux", t)
    elif k == "applique_ovale":
        H.lathe(u, z, r, [(0.02, 0), (w / 2, 0.45 * h), (0.45 * w, 0.7 * h), (0.02, h)], "verre", c or "#e9e2cf", sides=10, half=True)
    elif k == "drapeau_enseigne":
        more = {p: x[p] for p in ("forme", "e", "attache", "cercle", "centre", "couronne", "font") if p in x}
        signs.build(H, {**more, "text": x.get("texte", " "), "u": u, "z": z, "w": x.get("d", 0.6), "h": h, "kind": "drapeau", "bg": c or "#2f3133", "color": x.get("encre")}, r)
    elif k in OBJETS:
        OBJETS[k](H, x, a, dict(r=r, f=f, S=S, bays=bays, d=d))
    elif k in FLAT:
        mat, t, th, cadre = FLAT[k]
        w, h = x.get("w", 0.25), x.get("h", x.get("w", 0.25))
        t = c or t
        th = x["d"] if 0 < x.get("d", 0) < 0.6 else th
        H.box(a, a + w, z, z + h, 0, r + th, mat, t, bevel=min(0.006, th / 3) if G.lod == 0 else 0)
        if cadre and G.lod == 0 and min(w, h) > 0.12:
            e = 0.028 if min(w, h) > 0.3 else 0.014
            P = rect(a + 0.007, a + w - 0.007, z + 0.007, z + h - 0.007)[::-1]
            y = r + th
            tc = x.get("cadre") or shade(t, 0.8 if sum(O.rgb(t)) > 0.9 else 2.2)
            H.skin([np.c_[O.offset(P, -e), np.full(4, q)] if i < 2 else np.c_[P, np.full(4, q)] for i, q in enumerate((y, y + 0.009, y + 0.009, y))], "bois_peint", tc, 0, closed=True)
        if x.get("texte"):
            signs.text(H, str(x["texte"]), "sans", a + 0.1 * w, z + 0.15 * h, 0.8 * w, 0.7 * h, r + th + 0.005, 0, "enseigne", "#2c2c2c" if sum(O.rgb(t)) > 1.5 else "#f0eee8")


def marches(G, a, z, w, h, d, c, mat):
    if d < 0.06:
        return
    n = max(1, round(h / 0.18))
    out = max(1, min(n, round(d / 0.26)))  # marches hors du mur ; les autres sont dans l'épaisseur
    for i in range(out):
        G.box(a, a + w, z + h * i / n - (0.15 if i == 0 else 0), z + h * (i + 1) / n - (0.003 if i + 1 == n else 0), 0.001, max(d, 0.2) * (out - i) / out + 0.05, mat, shade(c, 0.98 - 0.03 * (i % 2)), skip="dz",
              bevel=0.012 if G.lod == 0 else 0)


def jardiniere(G, a, z, w, h, c, d, f, S):
    """Bac fleuri : posé sur un appui, accroché à un balcon, ou massif au sol si profond."""
    if d and d > 0.6:  # plate-bande maçonnée au pied du mur
        G.box(a, a + w, z - 0.2, z + h, 0, d, "beton", c, skip="dz", bevel=0.02 if G.lod == 0 else 0)
        n = max(1, int(w / 0.35))
        for i in range(n):
            k = [h01(G.seed, "massif", a, i, j) for j in range(3)]
            O.bush(G, a + w * (i + 0.5) / n, z + h - 0.03, d * (0.5 + 0.4 * (k[0] - 0.5)), 0.3 + 0.1 * k[1], 0.45 + 0.25 * k[2], 22 if G.lod == 0 else 5, ("massif", a, i), side=0.26 if G.lod == 0 else 0.45)
        return
    on = next((b for b in f.get("balconies", []) if b["u"] - 0.2 < a + w / 2 < b["u"] + b["w"] + 0.2 and b["z"] < z < b["z"] + 1.4), None)
    if on:  # accrochée à la main courante, côté rue
        a0, a1 = max(a, on["u"] + 0.04), min(a + w, on["u"] + on["w"] - 0.04)
        z, y = min(z, on["z"] + 0.86), on["d"]
        O.planter(G, (a0 + a1) / 2, z, a1 - a0, c, y - 0.015)
        if G.lod == 0:
            for t in np.linspace(a0 + 0.12, a1 - 0.12, max(2, round((a1 - a0) / 0.9))):
                G.tube([(t, z + 0.02, y + 0.17), (t, z - 0.012, y + 0.08), (t, z - 0.012, y - 0.03), (t, on["z"] + 0.99, y - 0.03), (t, on["z"] + 0.99, y - 0.08)], 0.006, "fer_forge", O.IRON, sides=3, caps=False)
        return
    sd = max([(o.get("surround") or {}).get("d", 0.03) for o in f.get("openings", []) if abs(o["u"] - a - w / 2) < 0.4] or [0.03])
    O.planter(G, a + w / 2, z, w, c, max(sd, S["relief"]) + 0.01)


def frise(G, a, z, w, h, c, S, motif):
    """Panneau sculpté : cadre, rinceaux en faible relief autour d'une rosace."""
    mat = S["wall"][0] if S["wall"][0] != "brique" else "gres_taille"
    if motif == "croix":
        cross(G, a, z, w, h, mat, c)
        return
    G.box(a, a + w, z, z + h, 0, 0.022, mat, c, bevel=0.008 if G.lod == 0 else 0)
    if G.lod or motif is None and w < 0.4:
        return
    m, y, r = a + w / 2, z + h / 2, 0.36 * h
    near = z < G.z0 + 7.5
    t = shade(c, 1.05)
    q = np.linspace(0, 2 * math.pi, 8 if near else 6, endpoint=False)
    G.skin([np.c_[m + 0.5 * r * np.cos(q)[::-1], y + 0.5 * r * np.sin(q)[::-1], np.full(len(q), 0.045)], np.c_[m + r * np.cos(q)[::-1], y + r * np.sin(q)[::-1], np.full(len(q), 0.022)]], mat, t, 0, closed=True)
    G.poly(np.c_[m + 0.5 * r * np.cos(q), y + 0.5 * r * np.sin(q)], mat, t, d=0.045)
    x0, x1 = r + 0.06 * h, w / 2 - 0.08 * h  # rinceaux : tige ondulante et volutes, de la rosace vers les bords
    n = max(1, round((x1 - x0) / (0.72 * h)))
    p, R = (x1 - x0) / n, min(0.3 * h, 0.42 * (x1 - x0) / n)
    for s in (-1, 1):
        for i in range(n):
            up = 1 if i % 2 else -1
            v = O.spiral((0, 0), R, 0.3 * R, up * 0.5 * math.pi, -up * 1.1 * math.pi, 8 if near else 5)
            x = x0 + p * (i + 0.55) + v[:, 0]
            H = np.c_[m + s * x, y + v[:, 1] + up * 0.06 * h, np.full(len(v), 0.023)]
            G.tube(H, 0.038 * h + 0.003, mat, t, sides=4 if near else 3, caps=False, phase=0)
        k = np.linspace(0, 1, 2 * n + 1)
        G.tube(np.c_[m + s * (x0 + (x1 - x0) * k), y + 0.3 * h * np.sin(k * n * math.pi), np.full(len(k), 0.022)], 0.026 * h + 0.003, mat, t, sides=3, caps=False)


def cross(G, a, z, w, h, mat, c):
    """Allège vers 1900 : cadre à double listel, croix fleuronnée en faible relief autour d'un anneau."""
    P = rect(a, a + w, z, z + h)[::-1]
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    if G.lod:
        G.quads([up(P, 0.012)[::-1]], mat, c)
        return
    first, J = len(G.m.P), O.offset(P, -0.036)
    G.skin([up(J, 0.006)] + [up(O.offset(P, -q), d) for q, d in ((0.03, 0.014), (0.02, 0.008), (0.012, 0.018), (0, 0.018), (0, 0))], mat, c, 0, closed=True)
    G.quads([up(J, 0.006)[::-1]], mat, shade(c, 0.93))
    O.whole(G, first)
    m, y, t, d = a + w / 2, z + h / 2, shade(c, 1.02), 0.018
    k = min(1.0, 0.42 * w / 0.34, 0.4 * h / 0.12)  # demi-croix de 34 x 12 cm, réduite dans un petit panneau

    def plate(p, inner=None):
        p = np.asarray(p, "f8") * k + (m, y)
        p = p[::-1] if (p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum() < 0 else p
        G.poly(p, mat, t, holes=[inner] if inner is not None else (), d=d)
        G.skin([up(p[::-1], d), up(O.offset(p, 0.007)[::-1], 0.006)], mat, t, 0, closed=True)
        if inner is not None:
            G.skin([up(inner, 0.009), up(inner, d)][::-1], mat, shade(t, 0.8), 0, closed=True)
            G.poly(inner, mat, shade(c, 0.9), d=0.009)
    # Un quart du cœur : fleuron du haut, flanc creux, bague et naissance du bras ; puis les bras et leurs fleurs.
    q = np.array([(0.0, 0.12), (0.024, 0.11), (0.04, 0.094), (0.02, 0.076), (0.038, 0.047), (0.074, 0.014), (0.1, 0.034), (0.112, 0.014), (0.132, 0.006)])
    core = np.concatenate([q, q[::-1] * (1, -1), q[1:] * (-1, -1), q[:0:-1] * (-1, 1)])
    b = np.linspace(0, 2 * math.pi, 9)[:-1]
    plate(core, np.c_[m + 0.036 * k * np.cos(b), y + 0.036 * k * np.sin(b)])
    e = np.array([(0.132, 0.006), (0.236, 0.006), (0.25, 0.022), (0.252, 0.046), (0.274, 0.04), (0.28, 0.02), (0.31, 0.013), (0.342, 0.0)])
    arm = np.concatenate([e, e[-2::-1] * (1, -1)])
    plate(arm)
    plate(arm * (-1, 1))


def date_relief(G, u, z, w, h, r, mat, c, text):
    """Fronton sculpté au-dessus d'une porte : contour en accolade à épaulements, champ creusé, millésime et rinceau."""
    q = np.array([(0.5, 0.0), (0.47, 0.11), (0.4, 0.22), (0.35, 0.37), (0.35, 0.47), (0.27, 0.47), (0.26, 0.57), (0.2, 0.75), (0.11, 0.9), (0.0, 1.0)]) * (w, h)
    P = np.concatenate([q, q[-2::-1] * (-1, 1)]) + (u, z)
    up = lambda p, d: np.c_[p, np.full(len(p), d)]  # noqa: E731
    first, D = len(G.m.P), r + 0.065
    if G.lod:
        G.poly(P, mat, c, d=D)
        G.skin([up(P, D)[::-1], up(P, r - 0.05)[::-1]], mat, c, 0, closed=True)
        return
    I, J = O.offset(P, -0.022), O.offset(P, -0.03)
    G.skin([up(J, D - 0.03), up(J, D - 0.012), up(I, D), up(P, D), up(P, r - 0.05)][::-1], mat, c, 25, closed=True, flip=True)
    G.poly(J, mat, shade(c, 0.8), d=D - 0.03)
    G.poly(P[::-1], mat, c, d=r - 0.05)
    O.whole(G, first, each=True)
    if text:
        signs.text(G, text, "serif", u - 0.17 * w, z + 0.37 * h, 0.34 * w, 0.36 * h, D - 0.024, 0, mat, shade(c, 1.05))
    x = np.linspace(-1, 1, 11)
    G.tube(np.c_[u + 0.34 * w * x, z + h * (0.2 - 0.08 * np.abs(x) ** 3 + 0.06 * np.cos(2 * math.pi * x)), np.full(11, D - 0.024)], 0.008, mat, shade(c, 1.05), sides=4, caps=False)
    for s in (-1, 1):
        G.lathe(u + 0.34 * w * s, z + 0.15 * h, D - 0.026, [(0.004, 0), (0.016, 0.012), (0.004, 0.026)], mat, shade(c, 1.05), sides=6)


def valance(x):
    """Lambrequin d'un store banne : altitude basse, hauteur, saillie où poser une inscription."""
    d = x.get("d", 1.0)
    if not x.get("ouvert", d > 0.5) or d < 0.5:
        return x["z"] - 0.12, 0.18, min(d, 0.22) + 0.018
    return x["z"], 0.2 * min(x["h"], 1), d + 0.006


def lunette(G, a, z, w, h, c, S, f):
    """Demi-lune de céramique : fond émaillé bombé, cadre de pierre, trois fleurs."""
    n, m = (12 if G.lod == 0 else 6), a + w / 2
    t = np.linspace(math.pi, 0, n + 1)
    P = np.concatenate([np.stack([m + w / 2 * np.cos(t), z + h * np.sin(t)], 1)])
    up = lambda p, y: np.c_[p, np.full(len(p), y)]  # noqa: E731
    e = min(0.07, 0.12 * w)
    I = O.offset(P, -e)
    st = S["wall"][0] if S["wall"][0] != "brique" else O.stone_of(f)
    G.skin([up(I, 0.012), up(I, 0.05), up(P, 0.05), up(P, 0)], st, S["wall"][1], 30, closed=True)
    G.poly(I[::-1], "carrelage", c, d=0.012)
    if G.lod:
        return
    for x, y, r in ((0, 0.5, 0.2), (-0.27, 0.32, 0.15), (0.27, 0.32, 0.15)):
        R = r * min(w, 1.4 * h)
        q = np.linspace(0, 2 * math.pi, 10, endpoint=False)
        k = R * np.where(np.arange(10) % 2, 1.0, 0.55)
        o = np.array([m + x * w, z + y * h])
        ring = np.c_[o[0] + k * np.cos(q), o[1] + k * np.sin(q), np.full(10, 0.02)]
        G.tris([[ring[i], ring[(i + 1) % 10], (*o, 0.045)] for i in range(10)], np.zeros((10, 3, 2)) + 0.01, "carrelage", "#efece2")


def store(G, a, z, w, h, d, c, c2, opened, fest=False):
    """Store banne ; replié, il ne reste que le coffre et la barre de charge."""
    if not opened or d < 0.5:
        G.box(a, a + w, z, z + h * 0.7, 0, min(d, 0.22), "metal_peint", "#dedbd4", skip="d", bevel=0.03 if G.lod == 0 else 0)
        G.box(a, a + w, z - 0.12, z + 0.06, min(d, 0.22) - 0.02, min(d, 0.22) + 0.012, "tissu", c, skip="")
        return
    b, near = 0.2 * min(h, 1), G.lod == 0
    zf = z + b
    n = max(2, round(w / 0.3)) if c2 or near else 1
    x = np.linspace(a, a + w, n + 1)
    t = np.linspace(0, 1, 5 if near else 2)
    Y = z + h + (zf - z - h) * t - 0.045 * min(d, 1.5) * np.sin(np.pi * t)  # la toile creuse un peu entre le coffre et la barre
    D = 0.02 + (d - 0.02) * t
    for i in range(n):
        k = c2 if c2 and i % 2 else c
        p, q = x[i], x[i + 1]
        L, R = (np.c_[np.full(len(t), u), Y, D] for u in (p, q))
        G.quads(np.stack([L[1:], R[1:], R[:-1], L[:-1]], 1), "tissu", k)
        G.quads(np.stack([R[1:], L[1:], L[:-1], R[:-1]], 1) - (0, 0.012, 0), "tissu", shade(k, 0.9))
        e = np.linspace(0, math.pi, 5 if fest and near else 2)
        low = np.c_[p + (q - p) * (1 - np.cos(e)) / 2, z + (0.3 * b * (1 - np.sin(e)) if fest else 0 * e)]  # lambrequin droit ou à festons
        P = np.r_[low, [(q, zf), (p, zf)]]
        G.poly(P, "tissu", k, d=d)
        G.poly(P[::-1], "tissu", shade(k, 0.9), d=d - 0.006)
    G.box(a - 0.01, a + w + 0.01, zf - 0.045, zf - 0.002, d - 0.056, d - 0.012, "metal_peint", "#c9c7c1", skip="", bevel=0.008 if near else 0)
    G.box(a - 0.02, a + w + 0.02, z + h - 0.06, z + h + 0.09, 0, 0.13, "metal_peint", "#d9d7d1", bevel=0.02 if G.lod == 0 else 0)
    if G.lod == 0:
        for u in (a + 0.06, a + w - 0.06):
            G.tube([(u, z + h - 0.5 * d, 0.03), (u, zf - 0.03, d - 0.03)], 0.014, "metal", "#a4a6a6", sides=4)


def marquise(G, a, z, w, h, d, c, forme):
    """Marquise : verrière sur armature de fer, plate, en pente ou cintrée."""
    if d < 0.6 and h < 0.2:  # simple dalle au-dessus d'une porte
        G.box(a, a + w, z, z + h, 0, d, "beton", c, bevel=0.015 if G.lod == 0 else 0)
        return
    n = max(2, round(w / 0.7)) if G.lod == 0 else 2
    x = np.linspace(a, a + w, n + 1)
    lift = lambda u: h * 0.75 * math.sin(math.pi * (u - a) / w) if forme == "arc" else 0.0  # noqa: E731
    zb = lambda u: z + 0.1 + lift(u) + (0 if forme == "arc" else 0.0)  # noqa: E731
    back = 0.0 if forme == "arc" else h - 0.12
    top = [[(p, zb(p), d), (q, zb(q), d), (q, zb(q) + back, 0), (p, zb(p) + back, 0)] for p, q in zip(x, x[1:])]
    G.quads(top, "verre", "#cfdbd8")
    G.quads([[(u, y - 0.012, e) for u, y, e in q[::-1]] for q in top], "verre", "#cfdbd8")
    for u in x:
        G.tube([(u, zb(u) + back + 0.012, 0), (u, zb(u) + 0.012, d + 0.01)], 0.018, "metal_peint", c, sides=4, phase=0.5)
    G.tube([(u, zb(u), d) for u in x], 0.035, "metal_peint", c, sides=4, phase=0.5)
    if G.lod == 0:
        for u in (a + 0.05, a + w - 0.05):
            G.tube([(u, zb(u) - 0.02, d - 0.05), (u, z - 0.35 * d, 0.02)], 0.016, "metal_peint", c, sides=5)


def auvent(G, a, z, w, h, d, c, mat):
    """Petit toit en appentis contre le mur, sur chevrons."""
    t = c or {"ardoise": "#55575b", "zinc": "#8f979b"}.get(mat, "#a0644c")
    e = 0.07
    G.quads([[(a, z + e, d), (a + w, z + e, d), (a + w, z + h, 0), (a, z + h, 0)]], mat, t, uv=[[(0, 0), (w, 0), (w, math.hypot(d, h)), (0, math.hypot(d, h))]], lm=w * d > 3)
    G.quads([[(a, z, d), (a + w, z, d), (a + w, z + e, d), (a, z + e, d)], [(a, z + h - e, 0), (a + w, z + h - e, 0), (a + w, z, d), (a, z, d)],
             [(a, z + h - e, 0), (a, z, d), (a, z + e, d), (a, z + h, 0)], [(a + w, z, d), (a + w, z + h - e, 0), (a + w, z + h, 0), (a + w, z + e, d)]], "bois_peint", "#6b5443")
    if G.lod == 0:
        n = max(2, round(w / 0.8))
        for u in np.linspace(a + 0.05, a + w - 0.05, n + 1):
            G.quads([[(u - 0.04, z + h - e - 0.09, 0), (u + 0.04, z + h - e - 0.09, 0), (u + 0.04, z - 0.07, d - 0.05), (u - 0.04, z - 0.07, d - 0.05)],
                     [(u - 0.04, z + h - e - 0.09, 0), (u - 0.04, z - 0.07, d - 0.05), (u - 0.04, z + 0.01, d - 0.05), (u - 0.04, z + h - e, 0)],
                     [(u + 0.04, z - 0.07, d - 0.05), (u + 0.04, z + h - e - 0.09, 0), (u + 0.04, z + h - e, 0), (u + 0.04, z + 0.01, d - 0.05)],
                     [(u - 0.04, z - 0.07, d - 0.05), (u + 0.04, z - 0.07, d - 0.05), (u + 0.04, z + 0.01, d - 0.05), (u - 0.04, z + 0.01, d - 0.05)]], "bois_peint", "#5f4938")


def climber(G, a, z, w, h, c, r, x, bays=()):
    """Vigne ou lierre : nappes de l'atlas à leur vraie taille, baies dégagées, tiges au pied."""
    key = (x["kind"], a, z)

    def free(u, y):
        ok = np.ones(len(u), bool)
        for b in bays:
            ok &= ~((u > b.ul - 0.1) & (u < b.ur + 0.1) & (y > b.zb - 0.15) & (y < b.zt + 0.1))
        return ok
    O.climbing(G, "lierre" if x["kind"] == "lierre" else "vigne", a, z, r, w, h, c, key, free)
    if G.lod == 0:
        for i in range(max(1, round(w / 1.8))):
            m = a + w * (i + 0.5) / max(1, round(w / 1.8))
            G.tube([(m + 0.1 * math.sin(3 * t + 5 * h01(G.seed, *key, "tige", i)), z + 0.8 * h * t, r + 0.03) for t in np.linspace(0, 1, 6)], 0.02 - 0.004 * (i % 2), "ecorce", "#6b5a48", sides=4)
