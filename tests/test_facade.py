"""Kit de façades : fiches types du quartier, trous, orientation, budgets."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))
from krut import facade as K  # noqa: E402
from krut import ornament, signs, trees, windows  # noqa: E402
from krut.mesh import Frame, Mesh  # noqa: E402

BASE = dict(certainty=3, sources=["panoramax"])
GRES, PVC = "#a08c7c", "#eceae4"


def win(u, z, w, h, **k):
    return {"t": "fenetre", "u": u, "z": z, "w": w, "h": h, **k}


def brique_1905():
    """Immeuble de rapport en brique, encadrements de grès, frontons, balcon de fer forgé (2B813064)."""
    op, stone = [], lambda **k: {"w": 0.2, "d": 0.05, "material": "gres_taille", "color": GRES, "sill": True, **k}
    roul = lambda o: {"kind": "roulant", "color": "#b9a08f", "open": o}  # noqa: E731
    pvc = {"leaves": 2, "rows": 1, "color": PVC, "material": "pvc"}
    cols = [(1.35, 1.1), (4.55, 1.2), (7.73, 0.98), (9.03, 0.96), (12.15, 1.15)]
    for i, (u, w) in enumerate(cols):
        op.append(win(u, 3.98, w, 2.35, head="segment", rise=0.16, surround=stone(crown="fronton_segment"), sash={"leaves": 2, "rows": 2, "color": "#d9d6cd", "material": "bois"},
                      shutters={"kind": "battants_persiennes", "color": "#8d4a37", "open": 1} if i in (0, 2, 3) else {"kind": "roulant", "color": "#b9a08f"}))
        op.append(win(u, 7.85, w, 1.85, surround=stone(w=0.22), sash=pvc, shutters=roul([0.25, 1, 0.1, 0.05, 0.3][i])))
        twin = i in (2, 3)
        op.append({**win(u, 11.0 if twin else 11.46, w, 2.12 if twin else 1.66, surround=stone(crown="fronton_triangle"), sash=pvc, shutters=roul([1, 0.9, 0.4, 0.5, 0.7][i])), "t": "porte_fenetre" if twin else "fenetre"})
        op.append(win(u, 15.0, w, 1.62, surround=stone(crown="fronton_triangle"), sash=pvc, shutters=roul([1, 0.75, 1, 0.0, 0.8][i])))
        op.append(win(u, 18.55, w, 1.35, surround=stone(crown="fronton_plat"), sash=pvc, shutters=roul(1)))
        op.append({"t": "soupirail", "u": u, "z": 2.32, "w": 0.7, "h": 0.36})
    return {**BASE, "key": "2B813064_04", "a": [71.242, 152.651], "b": [56.855, 151.423], "z0": 2.15, "z1": 22.6, "wall": {"material": "brique", "color": "#a8765a"},
            "zones": [{"z": 2.15, "h": 0.85, "material": "gres_taille", "color": "#8f6f62", "d": 0.06},
                      *({"u": u - w / 2 - 0.2, "w": w + 0.4, "z": 3.2, "h": 0.68, "material": "gres_taille", "color": GRES, "d": 0.03} for u, w in cols)],
            "bands": [{"z": 2.96, "h": 0.18, "d": 0.1, "profile": "larmier", "color": GRES}, {"z": 6.72, "h": 0.22, "d": 0.12, "profile": "larmier", "color": GRES},
                      {"z": 19.72, "h": 0.2, "d": 0.03, "color": GRES}],
            "cornice": {"h": 1.35, "d": 0.6, "profile": "classique", "material": "gres_taille", "color": "#c9b8a4"},
            "quoins": {"left": True, "right": True, "material": "gres_taille", "color": GRES, "z0": 3.2},
            "balconies": [{"u": 6.4, "z": 11.0, "w": 4.0, "d": 0.95, "slab": "gres_taille", "rail": "fer_forge", "consoles": True}],
            "openings": op}


def colombage():
    """Maison à colombages colorée, café au rez-de-chaussée (2B813065)."""
    lilas, violet, bois = "#8f7488", "#8c4a93", "#63352c"
    enc = {"w": 0.22, "d": 0.05, "material": "bois_peint", "color": lilas, "sill": True}
    gres = {"w": 0.19, "d": 0.03, "material": "gres_taille", "color": "#a99c8d"}
    sash = {"leaves": 2, "rows": 2, "color": "#e6e2d8", "material": "bois"}
    tb = [[0.0, 7.84, 7.59, 7.84, 0.1], [0.05, 6.47, 7.55, 6.47, 0.13], [0.2, 5.52, 6.6, 5.52, 0.62], [6.5, 5.3, 7.33, 5.3, 0.2], [0.62, 7.14, 7.1, 7.14, 0.1],
          [0.36, 5.8, 0.36, 7.9, 0.4], [7.12, 5.35, 7.12, 7.9, 0.3], [0.62, 6.42, 0.85, 5.84, 0.16], [6.98, 6.55, 6.72, 7.86, 0.17], [6.95, 6.4, 6.8, 5.35, 0.14],
          *([u, 5.84, u, 6.44, w] for u, w in ((1.22, 0.18), (1.85, 0.15), (2.5, 0.18), (2.88, 0.2), (3.55, 0.18), (4.22, 0.22), (4.67, 0.2), (5.33, 0.14), (5.98, 0.15))),
          [2.54, 6.5, 2.54, 7.85, 0.13], [4.33, 6.5, 4.33, 7.85, 0.13]]
    return {**BASE, "key": "2B813065_04", "a": [86.353, 151.372], "b": [78.932, 152.963], "z0": 2.9, "z1": 8.88, "wall": {"material": "enduit_ancien", "color": "#74b79c"},
            "timber": {"color": bois, "relief": 0.018, "members": tb}, "bands": [{"z": 5.03, "h": 0.16, "d": 0.09, "profile": "cavet", "material": "bois_peint", "color": "#77566c"}],
            "cornice": {"h": 0.95, "d": 0.45, "profile": "bois", "material": "bois_peint", "color": "#743f4e"},
            "openings": [*(win(u, 6.54, w, 1.17, head="segment", rise=0.07, surround=enc, sash=sash) for u, w in ((1.75, 1.04), (3.47, 1.15), (5.25, 1.08))),
                         {"t": "vitrine", "u": 1.93, "z": 3.83, "w": 1.45, "h": 1.2, "surround": gres, "sash": {"leaves": 1, "color": "#e2ded4", "material": "bois"}},
                         {"t": "porte", "u": 4.62, "z": 3.0, "w": 0.85, "h": 1.87, "surround": gres, "door": {"style": "vitree", "color": "#d9d5ca"}},
                         {"t": "porte", "u": 6.2, "z": 2.95, "w": 1.26, "h": 1.88, "surround": gres, "door": {"style": "vitree", "color": violet, "leaves": 1}}],
            "signs": [{"text": "café - boutique", "u": 2.04, "z": 5.38, "w": 2.56, "h": 0.36, "kind": "lettres", "font": "serif", "color": "#f0ece4"}],
            "extras": [{"kind": "descente", "u": 7.42, "z": 2.9, "color": "#8c9095"}, {"kind": "plaque", "u": 3.46, "z": 3.7, "w": 0.54, "h": 0.63, "color": "#2b2d2c"}]}


def maison_18e():
    """Maison enduite du 18e siècle, grès, volets, porte à clef."""
    enc = {"w": 0.17, "d": 0.03, "material": "gres_taille", "color": "#b98f7c", "sill": True}
    cols = [1.3, 3.2, 5.1, 7.0, 8.9]
    op = [win(u, z, 1.02, h, head="segment", rise=0.12, surround={**enc, "keystone": True}, sash={"leaves": 2, "rows": 3, "cols": 1, "color": PVC},
              shutters={"kind": k, "color": "#5f7d72", "open": 1})
          for z, h, k in ((6.6, 1.75, "battants_persiennes"), (9.9, 1.55, "battants_persiennes")) for u in cols]
    op += [win(u, 3.7, 1.02, 1.7, head="segment", rise=0.12, surround=enc, sash={"leaves": 2, "rows": 3, "color": PVC}, shutters={"kind": "battants_pleins", "color": "#5f7d72", "open": 1}, **g)
           for u, g in ((1.3, {}), (3.2, {"guard": "barreaux"}), (8.9, {}))]
    op += [{"t": "porte", "u": 5.9, "z": 3.35, "w": 1.25, "h": 2.45, "head": "segment", "rise": 0.18, "surround": {"w": 0.24, "d": 0.05, "material": "gres_taille", "color": "#b98f7c", "keystone": True, "crown": "corniche"},
            "door": {"style": "panneaux", "leaves": 2, "color": "#4c5f4f", "transom": 0.45}},
           {"t": "oculus", "u": 5.1, "z": 12.0, "w": 0.6, "h": 0.6, "surround": {"w": 0.14, "d": 0.03, "material": "gres_taille", "color": "#b98f7c"}},
           {"t": "soupirail", "u": 1.3, "z": 3.08, "w": 0.6, "h": 0.3, "surround": {"w": 0.1, "d": 0.02, "material": "gres_taille", "color": "#b98f7c"}}]
    return {**BASE, "a": [0, 0], "b": [10.2, 0], "z0": 3.0, "z1": 13.3, "wall": {"material": "enduit_ancien", "color": "#e2d2ab"},
            "zones": [{"z": 3.0, "h": 0.55, "material": "gres_moellon", "color": "#a78877", "d": 0.03}], "cornice": {"h": 0.45, "d": 0.42, "profile": "bois", "color": "#8a6a55"},
            "quoins": {"left": True, "right": True, "color": "#b98f7c"}, "openings": op,
            "extras": [{"kind": "descente", "u": 10.0, "z": 3.0}, {"kind": "ancre", "u": 4.15, "z": 9.2}, {"kind": "lampe", "u": 7.05, "z": 5.6}, {"kind": "niche", "u": 7.95, "z": 6.9, "h": 1.2, "w": 0.6}],
            "signs": [{"text": "Rue de la Krutenau\nKrutenaustrasse", "u": 0.35, "z": 5.75, "w": 0.8, "h": 0.42, "kind": "plaque_rue"}]}


def allemande_1895():
    """Immeuble allemand à enduit orné : oriel, frontons, bossage, balcon de pierre, modillons."""
    enc = lambda c: {"w": 0.2, "d": 0.07, "material": "pierre_claire", "color": "#d3c5a8", "sill": True, "crown": c}  # noqa: E731
    sash = {"leaves": 2, "rows": 1, "transom": 0.55, "color": "#e8e3d6"}
    op = []
    for u in (1.6, 3.5, 10.5, 12.4):
        op += [win(u, 8.0, 1.1, 2.2, surround=enc("fronton_triangle"), sash=sash), win(u, 12.0, 1.1, 2.1, surround=enc("fronton_segment"), sash=sash),
               win(u, 15.8, 1.1, 1.8, head="plein_cintre", surround={**enc("aucun"), "keystone": True}, sash=sash), win(u, 4.0, 1.2, 2.3, head="plein_cintre", surround={**enc("aucun"), "keystone": True, "sill": False}, sash=sash)]
    op += [win(u, z, 0.85, 2.1, surround={"w": 0.12, "d": 0.04, "material": "pierre_claire", "color": "#d3c5a8", "sill": True}, sash=sash) for z in (8.0, 12.0) for u in (6.35, 7.65)]
    op += [{"t": "porte_fenetre", "u": 7.0, "z": 15.35, "w": 1.3, "h": 2.4, "surround": enc("fronton_plat"), "sash": sash},
           {"t": "porte_cochere", "u": 7.0, "z": 3.0, "w": 2.6, "h": 3.4, "head": "plein_cintre", "surround": {"w": 0.3, "d": 0.08, "material": "pierre_claire", "color": "#d3c5a8", "keystone": True}, "door": {"color": "#5a3b28", "leaves": 2}}]
    return {**BASE, "a": [0, 0], "b": [14, 0], "z0": 3.0, "z1": 19.3, "wall": {"material": "enduit_lisse", "color": "#cbb793"},
            "zones": [{"z": 3.0, "h": 4.0, "material": "gres_taille", "color": "#b89c84", "d": 0.05}],
            "bands": [{"z": 7.0, "h": 0.28, "d": 0.16, "profile": "larmier", "color": "#d3c5a8", "material": "pierre_claire"}, {"z": 11.1, "h": 0.2, "d": 0.08, "profile": "tore", "color": "#d3c5a8"}, {"z": 15.0, "h": 0.2, "d": 0.1, "profile": "cavet", "color": "#d3c5a8"}],
            "cornice": {"h": 0.8, "d": 0.7, "profile": "modillons", "material": "pierre_claire", "color": "#d3c5a8"}, "oriel": [{"u": 5.4, "w": 3.2, "d": 0.85, "z": 7.6, "h": 7.6, "shape": "trapeze"}],
            "balconies": [{"u": 5.6, "z": 15.33, "w": 2.8, "d": 0.8, "rail": "pierre", "slab": "pierre_claire"}, {"u": 0.7, "z": 11.9, "w": 3.7, "d": 0.75, "rail": "fer_forge", "consoles": True, "slab": "pierre_claire"}],
            "quoins": {"left": True, "right": True, "material": "pierre_claire", "color": "#d3c5a8", "z0": 7.3}, "openings": op}


def bloc_1958():
    """Immeuble de 1958 : béton et enduit, loggias en creux, garde-corps de tôle, garage."""
    op, zones, balc = [], [], []
    sash = {"leaves": 2, "rows": 1, "color": PVC, "material": "pvc"}
    for k in range(4):
        z = 6.0 + 2.8 * k
        zones += [{"u": 4.2, "w": 3.6, "z": z - 0.02, "h": 2.45, "material": "enduit_lisse", "color": "#b9c4bd", "d": -1.2}]
        balc += [{"u": 4.2, "z": z, "w": 3.6, "d": 0.06, "rail": ["tole", "beton", "verre", "barreaux"][k], "rail_color": ["#c98d3f", "#c2bdb2", "#d6e4e0", "#33526b"][k]}]
        op += [{"t": "porte_fenetre", "u": 5.4, "z": z, "w": 1.6, "h": 2.15, "sash": sash}, win(7.0, z + 0.9, 0.9, 1.25, sash={**sash, "leaves": 1})]
        op += [win(u, z + 0.85, 1.4, 1.4, sash=sash, shutters={"kind": "roulant", "color": "#c7c2b5", "open": o}) for u, o in ((1.2, 1), (3.1, 0.5), (9.0, 1), (10.9, 0.0))]
    op += [{"t": "garage", "u": 1.9, "z": 3.0, "w": 2.6, "h": 2.2}, {"t": "porte", "u": 6.0, "z": 3.0, "w": 1.6, "h": 2.3, "door": {"style": "moderne", "leaves": 2, "color": "#3d464b"}},
           {"t": "vitrine", "u": 9.9, "z": 3.1, "w": 3.2, "h": 2.4, "sash": {"leaves": 3, "color": "#54595c", "material": "metal", "transom": 0.5}, "shutters": {"kind": "store", "color": "#a13c33", "open": 0.2}}]
    return {**BASE, "a": [0, 0], "b": [12, 0], "z0": 3.0, "z1": 17.4, "wall": {"material": "enduit_lisse", "color": "#d6cfbd"},
            "zones": [{"z": 3.0, "h": 2.7, "material": "carrelage", "color": "#8f9a99", "d": 0.02}, *zones], "bands": [{"z": 5.68, "h": 0.14, "d": 0.06, "material": "beton"}],
            "cornice": {"h": 0.25, "d": 0.35, "profile": "simple", "material": "beton"}, "balconies": balc, "openings": op,
            "signs": [{"text": "PRESSING", "u": 8.5, "z": 5.15, "w": 2.8, "h": 0.42, "kind": "bandeau", "font": "sans", "bg": "#20445e", "color": "#f2f2ee"}]}


def passage():
    """Façade à passage, porte cochère en anse, boutiques, enseignes d'époque, baies de toutes formes."""
    enc = {"w": 0.2, "d": 0.04, "material": "gres_taille", "color": "#ad8573"}
    op = [{"t": "passage", "u": 2.0, "z": 3.0, "w": 2.6, "h": 3.1, "head": "anse", "surround": {**enc, "keystone": True}},
          {"t": "porte_cochere", "u": 5.6, "z": 3.0, "w": 2.5, "h": 3.2, "head": "anse", "surround": {**enc, "keystone": True}, "door": {"color": "#3f5a4d", "leaves": 2}},
          {"t": "vitrine", "u": 9.2, "z": 3.05, "w": 2.9, "h": 2.9, "sash": {"leaves": 2, "color": "#4b2f25", "material": "bois", "transom": 0.55, "cols": 3}},
          {"t": "porte", "u": 11.7, "z": 3.3, "w": 0.95, "h": 2.2, "surround": enc, "door": {"style": "lames", "color": "#6b4b35"}},
          win(1.4, 7.2, 1.0, 1.8, head="ogive", surround=enc, sash={"leaves": 2, "rows": 2, "color": PVC}), win(3.6, 7.2, 1.0, 1.8, head="plein_cintre", surround=enc, sash={"leaves": 2, "rows": 3, "cols": 2, "color": PVC}),
          win(5.9, 7.2, 1.5, 1.7, sash={"leaves": 3, "rows": 2, "color": PVC}, guard="fer_forge", surround=enc), {"t": "aveugle", "u": 8.2, "z": 7.2, "w": 1.0, "h": 1.7, "surround": {**enc, "sill": True}},
          win(10.6, 7.2, 1.1, 1.7, surround={**enc, "sill": True}, shutters={"kind": "battants_pleins", "color": "#7a3f36", "open": 0.45})]
    return {**BASE, "a": [0, 0], "b": [13, 0], "z0": 3.0, "z1": 10.4, "wall": {"material": "enduit_ancien", "color": "#cfa98a"}, "zones": [{"u": 0, "w": 13, "z": 3, "h": 0.5, "material": "gres_taille", "d": 0.03}],
            "bands": [{"z": 6.7, "h": 0.15, "d": 0.05, "material": "gres_taille", "color": "#ad8573"}], "cornice": {"h": 0.45, "d": 0.4, "profile": "denticules", "material": "gres_taille"}, "openings": op,
            "oriel": [], "signs": [{"text": "Weinstube", "u": 4.6, "z": 6.95, "w": 0.75, "h": 0.6, "kind": "drapeau", "font": "gothique"}, {"text": "Bäckerei Conditorei", "u": 7.75, "z": 6.05, "w": 2.9, "h": 0.5, "kind": "bandeau", "font": "gothique", "bg": "#3a2a20", "color": "#d9b65c"},
                                  {"text": "Café de l'Ill", "u": 6.7, "z": 9.2, "w": 2.9, "h": 0.5, "kind": "peint", "font": "artdeco"}, {"text": "Coiffeur", "u": 11.1, "z": 5.75, "w": 1.2, "h": 0.35, "kind": "lettres", "font": "script", "color": "#2c4a6b"}],
            "extras": [{"kind": "chasse_roue", "u": 0.62, "z": 3.0}, {"kind": "chasse_roue", "u": 3.38, "z": 3.0}, {"kind": "jardiniere", "u": 3.6, "z": 7.22}]}


SPECS = dict(brique_1905=brique_1905, colombage=colombage, maison_18e=maison_18e, allemande_1895=allemande_1895, bloc_1958=bloc_1958, passage=passage)


# --------------------------------------------------------------------------- pignons, reculs, creux

STONE = {"w": 0.16, "d": 0.03, "material": "gres_taille", "color": "#b39482", "sill": True}
SASH = {"leaves": 2, "rows": 3, "cols": 1, "color": "#ece8dd", "material": "bois"}


def pignon():
    """Pignon à colombages : le haut du mur coupe bandeau, bois et corniche."""
    op = [win(u, z, 1.0, 1.4, surround=STONE, sash=SASH) for u, z in ((1.5, 1.0), (5.8, 1.0), (2.2, 3.7), (5.2, 3.7), (3.75, 6.6))]
    return {**BASE, "a": [0, 0], "b": [7.5, 0], "z0": 0, "z1": 11, "top": [[0, 6], [3.75, 11], [7.5, 6]], "wall": {"material": "enduit_ancien", "color": "#e8dcc2"}, "openings": op,
            "zones": [{"z": 0, "h": 0.7, "material": "gres_moellon", "color": "#a98a78", "d": 0.04}, {"z": 5.95, "h": 5.05, "material": "enduit_lisse", "color": "#e8dcc2", "d": 0.02}],
            "bands": [{"z": 3.0, "h": 0.18, "d": 0.05, "profile": "larmier"}, {"z": 8.2, "h": 0.12, "d": 0.04}],
            "cornice": {"h": 0.18, "d": 0.22, "profile": "bois", "material": "bois_peint", "color": "#6b4a36"},
            "timber": {"color": "#5a3a2a", "members": [[0, 5.9, 7.5, 5.9, 0.2], [3.75, 5.9, 3.75, 11], [0.1, 3.3, 0.1, 11], [0, 8.4, 7.5, 8.4], [0, 6, 3.75, 11, 0.2], [1.5, 5.9, 2.6, 8.4]]}}


def redents():
    """Pignon à gradins et porche profond."""
    top = [[0, 7], [1, 7], [1, 8.4], [2, 8.4], [2, 9.8], [3, 9.8], [3, 11.2], [5, 11.2], [5, 9.8], [6, 9.8], [6, 8.4], [7, 8.4], [7, 7], [8, 7]]
    return {**BASE, "a": [0, 0], "b": [0, 8], "z0": 0, "z1": 11.2, "top": top, "wall": {"material": "enduit_lisse", "color": "#d9c9a5"}, "quoins": {"left": True, "right": True},
            "cornice": {"h": 0.12, "d": 0.08, "profile": "simple"},
            "openings": [win(1.8, 1.2, 1, 1.5, surround=STONE), win(4, 7.8, 0.9, 1.3, surround=STONE),
                         {"t": "porte", "u": 4, "z": 0, "w": 1.2, "h": 2.6, "recess": 1.4, "head": "plein_cintre", "surround": {**STONE, "sill": False}, "door": {"style": "panneaux"}}]}


def recul():
    """Rez-de-chaussée en recul de 1,6 m."""
    return {**BASE, "a": [0, 0], "b": [9, 0], "z0": 0, "z1": 5.8, "setback": 1.6, "wall": {"material": "beton", "color": "#c9c3b6"},
            "openings": [{"t": "vitrine", "u": 2.5, "z": 0.05, "w": 3.4, "h": 2.6}, {"t": "porte", "u": 6.5, "z": 0.02, "w": 1.1, "h": 2.4}, win(2, 3.6, 1, 1.5)]}


SPECS.update(pignon=pignon, redents=redents, recul=recul)
BUDGET = dict(brique_1905=17000, colombage=6000, maison_18e=11500, allemande_1895=18000, bloc_1958=8000, passage=12000, pignon=4000, redents=4000, recul=2500)
MATS = ornament.MATS


def made(spec, lod=0, **k):
    m = Mesh()
    K.build(m, spec, lod, **k)
    return m


def local(spec, P):
    """Sommets (M,3,3) dans le repère de la façade : u, z, d."""
    F = Frame(spec["a"], spec["b"])
    q = P - [*F.a, 0]
    return np.stack([q @ F.t, q[..., 2], q @ F.n], -1)


def normals(P):
    return np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])


@pytest.mark.parametrize("name", SPECS)
def test_specs_valides(name):
    import jsonschema
    sc = json.loads((ROOT / "data" / "schema" / "building.schema.json").read_text())
    v = jsonschema.Draft202012Validator({"$defs": sc["$defs"], "$ref": "#/$defs/facade"})
    assert [e.message for e in v.iter_errors(SPECS[name]())] == []


@pytest.mark.parametrize("lod", (0, 1))
@pytest.mark.parametrize("name", SPECS)
def test_geometrie_saine(name, lod):
    spec = SPECS[name]()
    before = copy.deepcopy(spec)
    a = made(spec, lod).arrays()
    assert spec == before  # la fiche n'est pas modifiée
    assert all(np.isfinite(a[k]).all() for k in ("P", "N", "UV"))
    assert set(np.unique(a["M"])) <= MATS
    n = normals(a["P"])
    area = np.linalg.norm(n, axis=1)
    assert (area < 1e-9).mean() < 0.01  # presque aucun triangle plat
    ok = area > 1e-7
    assert (np.einsum("ij,ij->i", n[ok], a["N"].reshape(-1, 3, 3)[ok].mean(1)) > 0).mean() > 0.995  # normales du côté de la face
    p = local(spec, a["P"])
    assert p[..., 2].max() < 3.5 and p[..., 1].max() < spec["z1"] + 0.6


@pytest.mark.parametrize("name", SPECS)
def test_mur_tourne_vers_la_rue(name):
    spec = SPECS[name]()
    a = made(spec).arrays()
    F, n, LM = Frame(spec["a"], spec["b"]), normals(a["P"]), np.asarray(a["LM"]).reshape(len(a["P"]), -1)[:, 0].astype(bool)
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    flat = LM & (abs(n @ F.n) > 0.999)  # grandes surfaces parallèles au mur
    assert flat.sum() > 10 and (n[flat] @ F.n > 0).all()


def covered(p, q, d, tol=0.004):
    """Un triangle du plan d recouvre-t-il le point q ?"""
    t = p[(abs(p[..., 2] - d) < tol).all(1)][..., :2]
    if not len(t):
        return False
    e = [(t[:, (i + 1) % 3] - t[:, i], q - t[:, i]) for i in range(3)]
    s = [a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] for a, b in e]
    return bool(((np.array(s) > 1e-9).all(0) | (np.array(s) < -1e-9).all(0)).any())


@pytest.mark.parametrize("head,area", (("droit", 1.2 * 1.6), ("plein_cintre", 1.2 * 1.0 + np.pi * 0.36 / 2), ("segment", None), ("anse", None), ("ogive", None)))
def test_trous_perces(head, area):
    spec = {**BASE, "a": [3, 1], "b": [3, 11], "z0": 2, "z1": 8, "wall": {"material": "enduit_lisse", "color": "#ddd5c5"},
            "openings": [win(3, 3.5, 1.2, 1.6, head=head), win(6.5, 3.5, 1.2, 1.6, head=head, surround=STONE)]}
    a = made(spec).arrays()
    p = local(spec, a["P"])
    lm = np.asarray(a["LM"]).reshape(len(p), -1)[:, 0].astype(bool)
    wall = lm & (abs(p[..., 2]) < 1e-6).all(1)
    got = np.linalg.norm(normals(a["P"][wall]), axis=1).sum() / 2
    b = [windows.Bay(o, K.style(spec, 10.0)) for o in spec["openings"]]
    poly = lambda q: abs(signs.signed(q))  # noqa: E731
    holes = sum(poly(x.cut()) for x in b)
    assert got == pytest.approx(10 * (6 + K.SKIRT) - holes, rel=2e-3)
    if area:
        assert poly(b[0].path) == pytest.approx(area, rel=0.02)
    for x in b:
        assert not covered(p, np.array([x.u, 4.1]), 0.0)  # la vue passe
        assert p[(p[..., 0].min(1) < x.u) & (p[..., 0].max(1) > x.u)][..., 2].min() < -0.5  # une pièce derrière


def test_niveaux():
    for name, spec in SPECS.items():
        n = [made(spec(), lod).ntris for lod in (0, 1, 2)]
        assert n[2] == 0 and n[1] < 0.55 * n[0] and n[0] < BUDGET[name], (name, n)


def test_resultat_stable():
    a, b = (made(allemande_1895()).arrays() for _ in range(2))
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["T"], b["T"])


def test_haut_en_ligne_brisee():
    for spec in (pignon(), redents()):
        for lod in (0, 1):
            p = local(spec, made(spec, lod).arrays()["P"]).reshape(-1, 3)
            L = Frame(spec["a"], spec["b"]).L
            lim = np.array([ornament.top_at(spec, min(max(u, 0), L)) for u in p[:, 0]])
            near = np.array([min(abs(u - q[0]) for q in spec["top"]) < 0.06 for u in p[:, 0]])  # chaque bord de gradin
            assert (p[~near, 1] <= lim[~near] + 0.03).all()
            tops = [q[1] for q in spec["top"]]
            assert p[:, 1].max() == pytest.approx(max(tops), abs=0.02)
    area = lambda q: abs(signs.signed(np.array(q)))  # noqa: E731
    s = {k: v for k, v in pignon().items() if k not in ("openings", "zones", "bands", "cornice", "timber")}
    a = made(s).arrays()
    assert np.linalg.norm(normals(a["P"]), axis=1).sum() / 2 == pytest.approx(7.5 * (6 + K.SKIRT) + area([(0, 6), (7.5, 6), (3.75, 11)]), rel=1e-3)


def test_recul():
    s = recul()
    a = made(s).arrays()
    p, n = local(s, a["P"]), normals(a["P"])
    lm = np.asarray(a["LM"]).reshape(len(p), -1)[:, 0].astype(bool)
    F = Frame(s["a"], s["b"])
    assert not (lm & (abs(p[..., 2]) < 0.01).all(1) & (abs(p[..., 0]).max(1) > 0.1) & (p[..., 0].max(1) < 8.9)).any()  # plus rien sur la ligne a-b
    for side, sg in ((0.0, 1), (9.0, -1)):  # deux joues tournées vers le creux
        k = (abs(p[..., 0] - side) < 0.03).all(1) & (n @ F.t * sg > 0.1)
        q = p[k]
        assert q[..., 2].min() == pytest.approx(-1.6, abs=0.01) and q[..., 2].max() == pytest.approx(0, abs=0.01)
    # Deux façades reculées ensemble se rejoignent à l'angle.
    m = Mesh()
    e = {**BASE, "z0": 0, "z1": 3, "setback": 1.0, "wall": {"material": "beton", "color": "#c9c3b6"}}
    K.build_all(m, [{**e, "a": [0, 0], "b": [10, 0]}, {**e, "a": [10, 0], "b": [10, 10]}])
    q = m.arrays()["P"].reshape(-1, 3)
    w = q[(abs(q[:, 1] - 1) < 1e-6) & (q[:, 2] > 2.9)]
    assert w[:, 0].max() == pytest.approx(9.0, abs=0.01)


@pytest.mark.parametrize("d", (0.05, 0.18, 1.5))
def test_creux(d):
    s = {**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 5, "wall": {"material": "enduit_lisse", "color": "#ddd5c5"}, "openings": [{"t": "porte_fenetre", "u": 3, "z": 1, "w": 2.4, "h": 2.3, "recess": d}]}
    a = made(s).arrays()
    p = local(s, a["P"])
    glass = p[a["M"] == "verre"][..., 2]
    assert -d - 0.08 < glass.min() <= glass.max() < -d + 0.03
    if d > 1:  # joues, sol et plafond : le pourtour du creux est fermé
        n = normals(a["P"])
        F = Frame(s["a"], s["b"])
        deep = (p[..., 2].min(1) < -1.4) & (p[..., 2].max(1) > -0.3)
        for v in (F.t, -F.t, F.up, -F.up):
            assert (n[deep] @ v > 0.1).any()


def test_genre_inconnu_ignore():
    s = colombage()
    n = made({**s, "extras": []}).ntris
    assert made({**s, "extras": [{"kind": "soucoupe", "u": 1, "z": 4, "w": 1, "h": 1}, {"kind": "tourelle", "u": 1, "z": 4}]}).ntris == n


def test_angles_et_uv():
    s = [{**BASE, "a": a, "b": b, "z0": 0, "z1": 6, "wall": {"material": "brique", "color": "#a8765a"}, "cornice": {"h": 0.5, "d": 0.4, "profile": "simple"}} for a, b in (([0, 0], [8, 0]), ([8, 0], [8, 5]))]
    m = Mesh()
    K.build_all(m, s)
    P = m.arrays()["P"].reshape(-1, 3)
    assert P[:, 0].max() == pytest.approx(8.4, abs=0.01) and P[:, 1].min() == pytest.approx(-0.4, abs=0.01)
    assert (abs(P - [8.4, -0.4, 6]).max(1) < 0.02).any()  # onglet fermé
    m2 = Mesh()
    K.build(m2, s[1], 0, 8.0)
    assert m2.arrays()["UV"].reshape(-1, 2)[:, 0].max() > 12


def vieux(**k):
    """Maison basse de 1920 : enduit tombé par plaques, cadres minces, volets dépareillés."""
    cadre = {"w": 0.07, "d": 0.008, "material": "bois_peint", "color": "#8a8272", "sill": False}
    vol = lambda *a: {"kind": "battants_persiennes", "color": "#7f8a78", "angles": list(a)}  # noqa: E731
    return {**BASE, "a": [0, 0], "b": [9.5, 0], "z0": 0, "z1": 6.2, "usure": 0.7, "wall": {"material": "enduit_ancien", "color": "#bfb39b"},
            "cornice": {"h": 0.2, "d": 0.25, "profile": "bois", "material": "bois_peint", "color": "#6b5a48"},
            "plaques": [{"poly": [[0.2, 2.6], [1.3, 3.0], [1.6, 2.2], [1.2, 1.3], [0.3, 1.1]], "material": "brique", "creux": 0.018},
                        {"poly": [[4.2, 3.6], [5.6, 3.7], [5.9, 2.9], [4.3, 2.9]], "material": "torchis", "creux": 0.02},
                        {"poly": [[1.8, 0.6], [3.4, 0.6], [3.4, 1.8], [1.8, 1.8]], "material": "enduit_ancien", "color": "#ddd6c6", "creux": 0}],
            "openings": [win(2.4, 0.95, 0.95, 1.35, recess=0.05, surround=cadre, sash={"leaves": 2, "rows": 3}, shutters=vol(150, 40)),
                         win(7.5, 3.9, 0.95, 1.35, recess=0.05, surround=cadre, shutters=vol(None, 180)),
                         {"t": "porte_cochere", "u": 6.6, "z": 0, "w": 2.2, "h": 2.5, "head": "plein_cintre", "door": {"style": "lames", "transom": 0, "leaves": 2, "color": "#6d665a"}}], **k}


SPECS.update(vieux=vieux, etage=lambda: vieux(encorbellement=[{"z": 3.1, "saillie": 0.4}]), rond=lambda: vieux(b=[8.9, 0], arrondi=1.2))
BUDGET.update(vieux=9000, etage=9500, rond=13000)


def test_matieres_du_contrat():
    known = set(json.loads((ROOT / "data" / "materials.json").read_text())["materials"])
    assert MATS <= known
    assert all(m.startswith(("pave_", "dalle_")) for m in known - MATS)  # pavages : jamais sur une façade


def test_mur_use():
    a, b = made(vieux()).arrays(), made(vieux()).arrays()
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["T"], b["T"])
    m = set(a["M"])
    assert {"enduit_vieux", "bois_ecaille", "brique_ancienne", "torchis"} <= m
    assert "bois_ecaille" not in made(vieux(usure=0.4)).arrays()["M"] and "enduit_vieux" not in made(vieux(usure=0.2, plaques=[])).arrays()["M"]
    p = local(vieux(), a["P"])
    lm = np.asarray(a["LM"]).astype(bool)
    x = vieux()["openings"][0]
    c = p[lm][..., :2].mean(1)
    assert not ((abs(c[:, 0] - x["u"]) < 0.4) & (abs(c[:, 1] - 1.6) < 0.5)).any()  # une plaque ne bouche pas la fenêtre
    wood = p[a["M"] == "bois_ecaille"][..., :2].reshape(-1, 2)
    assert wood[abs(wood[:, 0] - 6.6) < 0.4][:, 1].max() > 2.2  # vantaux pleins jusque dans l'arc


@pytest.mark.parametrize("top", ([[0, 6], [3.75, 11], [7.5, 6]], [[0, 7.4], [1.5, 7.4], [3.6, 11], [5.1, 8.6], [7.5, 5.2]], None))
def test_usure_dans_le_mur(top):
    """Taches, plaques, auréoles et fissures restent dans le contour du mur, baies déduites."""
    from shapely import MultiPolygon, Polygon, area, box, difference, polygons
    line = top or [[0, 8], [7.5, 8]]
    holes = [(1.2, 1.0, 1.0, 1.6), (5.4, 1.0, 1.0, 1.6), (3.7, 5.2, 1.0, 1.6)]
    zone = {"z": 0, "h": 1.4, "material": "enduit_ancien", "color": "#8f8878", "d": 0.04}
    edge = Polygon([(0, -K.SKIRT), (7.5, -K.SKIRT), *line[::-1]]).difference(MultiPolygon([box(u - w / 2, z, u + w / 2, z + h) for u, z, w, h in holes]))
    cracks = 0
    for i in range(5):  # cinq lieux, cinq tirages
        s = {**BASE, "a": [3.0 * i, 0], "b": [3.0 * i + 7.5, 0], "z0": 0, "z1": max(z for _, z in line), "usure": 1.0, "wall": {"material": "enduit_ancien", "color": "#bfb39b"}, "zones": [zone],
             "openings": [{"t": "aveugle", "u": u, "z": z, "w": w, "h": h, "recess": 0.3} for u, z, w, h in holes],
             "plaques": [{"poly": [[-1, 4.5], [3, 4.5], [5, 12], [-1, 12]], "material": "brique", "creux": 0.02}, {"poly": [[4.5, 0.5], [9, 0.5], [9, 6], [4.5, 7]], "material": "enduit", "creux": 0}],
             **({"top": top} if top else {})}
        a = made(s).arrays()
        p, n = local(s, a["P"]), normals(a["P"])
        n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        face = (n @ Frame(s["a"], s["b"]).n > 0.9) & (p[..., 2].min(1) > -0.15)
        t = polygons(p[face][..., :2])
        assert area(difference(t, edge.buffer(1e-3))).max() < 1e-7, i
        cracks += (np.asarray(a["T"])[face].sum(1) < 0.75).sum()
    assert cracks > 20


def maison(to=1950, roof=None, **f):
    """Maison à pignon sur rue, toit compris : façade A en gouttereau, façade B en pignon."""
    from krut import param
    m, r = Mesh(), 14.8
    wall = {"wall": {"material": "enduit_ancien", "color": "#bfb39b"}, "z0": 0, "certainty": 2}
    fs = [{**wall, "a": [0, 0], "b": [10, 0], "z1": 10, **f.get("A", {})},
          {**wall, "a": [10, 0], "b": [10, 8], "z1": r, "top": [[0, 10], [4, r], [8, 10]], **f.get("B", {})}]
    s = {"from": None, "to": to, "certainty": 2, "facades": fs, "roof": {"material": "tuile_plate", **(roof or {})},
         "mass": {"type": "param", "footprint": [[0, 0], [10, 0], [10, 8], [0, 8]], "ground": 0, "eaves": 10, "ridge": r, "roof": "batiere", "ridge_dir": 90}}
    param.build(m, s)
    n = len(m.P)
    K.build_all(m, fs)
    a = m.arrays()
    return a["P"], np.asarray(a["T"]).reshape(len(a["P"]), -1)[:, :3], np.array(m.M), sum(len(p) for p in m.P[:n])


def test_etage_en_saillie_sous_le_toit():
    """Le retrait du rez-de-chaussée ne laisse ni sous-face ni retour d'enduit au niveau du toit."""
    P, _, M, n = maison(B={"setback": 0.8, "encorbellement": [{"z": 3.2, "saillie": 0.8}]})
    N = normals(P[:n])
    slope = abs(N[:, 2]) / np.maximum(np.linalg.norm(N, axis=1), 1e-12)
    odd = (slope > 0.2) & np.char.startswith(M[:n].astype(str), "enduit") & (P[:n, :, 2].min(1) > 5) & (P[:n, :, 0].min(1) > 9) & (abs(P[:n, :, 1] - 4).max(1) > 0.2)  # mortier du faîtage exclu
    assert not odd.any()


def test_teinte_des_gouttieres():
    from krut.mesh import rgb
    pipe = {"kind": "descente", "u": 9.7, "z": 0}

    def zinc(to, roof=None, **x):
        P, T, M, n = maison(to, roof, A={"extras": [{**pipe, **x}]})
        k = (M == "zinc") & (P[..., 1].max(1) < 0)  # hors des solins de la couverture
        return [{tuple(np.round(t, 3)) for t in T[i][k[i]]} for i in (slice(0, n), slice(n, None))]
    near = lambda c, s: min(np.abs(np.array(t) - rgb(c)).max() for t in s) < 0.02  # noqa: E731
    old, new = zinc(1950), zinc(None)
    assert max(max(t) for t in old[0] | old[1]) < 0.75 * max(max(t) for t in new[0])  # terni avant 1970
    assert all(near("#7a4a2a", s) for s in zinc(1950, {"gutter_color": "#7a4a2a"}))
    assert all(near("#a02020", s) for s in zinc(1950, {"gutter_color": "#7a4a2a"}, color="#a02020"))  # col de cygne et tuyau assortis


def test_gouttiere_sans_descente():
    def low(roof, **f):
        P, _, M, n = maison(roof=roof, **f)
        return ((M[:n] == "zinc") & (P[:n, :, 2].min(1) < 5)).sum(), (M[:n] == "zinc").sum()
    auto, none = low({}), low({"gutter": "sans_descente"})
    assert auto[0] > 0 and none[0] == 0 and none[1] > 0
    kept = low({"gutter": "sans_descente"}, A={"extras": [{"kind": "descente", "u": 9.7, "z": 0}]})
    assert kept[1] > none[1]  # le col de cygne d'une descente décrite reste


def test_ligne_aerienne():
    x = {"kind": "support_cables", "u": 9.6, "z": 6.0, "l": 1.2}
    bare = maison(A={})
    old, bald, now = maison(A={"extras": [x]}), maison(A={"extras": [{**x, "fils": False}]}), maison(None, A={"extras": [x]})
    white = lambda h: (h[2] == "enseigne").sum()  # noqa: E731
    assert white(old) == white(bald) > 100 and white(now) == 0
    assert old[0][..., 0].max() > 30 > 12 > bald[0][..., 0].max()  # les fils franchissent la rue au-delà de l'angle
    assert 0 < (now[2] == "fer_forge").sum() <= 40  # aujourd'hui : deux moignons
    assert len(old[0]) - len(bare[0]) < 1200
    to = maison(A={"extras": [{**x, "vers": [22.0, -9.0, 8.0]}]})[0].reshape(-1, 3)
    assert np.linalg.norm(to - [22.0, -9.0, 8.0], axis=1).min() < 0.5


def test_petits_pans_seulement():
    for w, m in ((4.0, "enduit_tombe"), (9.0, "enduit_vieux")):
        s = {**BASE, "a": [0, 0], "b": [w, 0], "z0": 0, "z1": 4, "wall": {"material": "enduit_tombe", "color": "#b5a994"}}
        assert set(made(s).arrays()["M"]) == {m}


def test_encorbellement():
    s = vieux(usure=0, plaques=[], encorbellement=[{"z": 3.1, "saillie": 0.4}])
    a = made(s).arrays()
    p = local(s, a["P"])
    wall = p[np.asarray(a["LM"]).astype(bool) & (a["M"] == "enduit_ancien")]
    up = wall[..., 1].min(1) > 3.05
    assert np.allclose(wall[~up & (wall[..., 1].max(1) < 3.15)][..., 2], 0, atol=1e-6)
    assert wall[up][..., 2].max() == pytest.approx(0.4, abs=1e-6)


def test_mur_arrondi():
    s = {**BASE, "a": [0, 0], "b": [4, 0], "arrondi": 1.0, "z0": 0, "z1": 4, "wall": {"material": "enduit_ancien", "color": "#bfb39b"}}
    a = made(s).arrays()
    p, R = local(s, a["P"]).reshape(-1, 3), 2.5  # corde 4, flèche 1
    r = np.hypot(p[:, 0] - 2, p[:, 2] + 1.5)
    assert r == pytest.approx(R, abs=0.01) and p[:, 2].max() == pytest.approx(1.0, abs=0.01)
    N = local({**s, "a": [0, 0]}, a["N"]).reshape(-1, 3)
    out = np.stack([p[:, 0] - 2, p[:, 2] + 1.5], 1) / R
    assert (N[:, 0] * out[:, 0] + N[:, 2] * out[:, 1]).min() > 0.99
    h, m = np.arcsin(2 / R), Mesh()  # à la suite d'un mur droit tangent, aucune couture
    K.build_all(m, [{**s, "a": [-5 * np.cos(h), 5 * np.sin(h)], "b": [0, 0], "arrondi": 0}, s])
    q = m.arrays()["P"].reshape(-1, 3)
    q = q[np.hypot(q[:, 0], q[:, 1]) < 0.05]
    assert len(q) > 5 and np.hypot(q[:, 0], q[:, 1]).max() < 1e-3


def plaque(**k):
    return {**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 6, "wall": {"material": "enduit_ancien", "color": "#cdc3ae"},
            "plaques": [{"poly": [[1, 1.5], [4.5, 1.2], [5, 3.8], [2.2, 4.6]], "material": "enduit_ancien", "color": "#766c5c", **k}]}


@pytest.mark.parametrize("lod", (0, 1))
def test_plaque_fondue(lod):
    """Une reprise d'enduit se fond dans le mur : pas de cerne plus sombre, bord net sur un tiers du tour au plus."""
    s = plaque()
    m = Mesh()
    K.build(m, s, lod)
    a = m.arrays()
    wall, dark = ornament.rgb("#cdc3ae"), ornament.rgb("#766c5c")
    assert (a["C"] > np.array(dark) - 1e-6).all() and (a["C"] < np.array(wall) * 1.05).all()
    v = (a["C"][..., 0] - dark[0]) / (wall[0] - dark[0])  # 0 dans la plaque, 1 sur le mur
    p = local(s, a["P"])
    size = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    mid = v.mean(1)
    assert size[(mid > 0.1) & (mid < 0.9)].sum() > 1.0  # m2 de dégradé
    _, i = np.unique(p.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    i, c = i.ravel(), v.ravel()
    lo, hi = np.full(i.max() + 1, 9.0), np.full(i.max() + 1, -9.0)
    np.minimum.at(lo, i, c), np.maximum.at(hi, i, c)
    jump, edge = hi - lo > 0.3, (lo < 0.9) & (hi > 0.1)
    assert jump.sum() <= 0.35 * edge.sum() and (lod == 0 or not jump.any())


def test_bord_net():
    """Le bord net tient sur un tiers du tour au plus, 5 à 15 mm d'épaisseur ; sans contraste, il disparaît."""
    from krut import ancien
    seen, keep = [], ancien.Wear.finish
    ancien.Wear.finish = lambda self, W: (seen.extend(self.P), keep(self, W))[1]
    try:
        for x in ({}, {"creux": 0.05}, {"color": "#cbc1ac"}, {"material": "brique", "creux": 0.03}):
            made(plaque(**x))
    finally:
        ancien.Wear.finish = keep
    assert len(seen) == 4
    for q in seen:
        step = np.diff(q.s)
        assert (step * (np.minimum(q.k[1:], q.k[:-1]) > 0.25)).sum() <= 0.35 * q.s[-1] and np.abs(q.e).max() <= 0.0151
    assert seen[0].k.max() > 0.9 and seen[2].k.max() == 0


def test_budget_mur_plaque():
    """27 plaques sur deux façades : moins de la moitié de ce que coûtaient les plaques cernées (12 337 et 15 148)."""
    f = json.loads((ROOT / "data" / "buildings" / "H0058.json").read_text())["states"][0]["facades"]
    assert [made(x).ntris < 7000 for x in f[:2]] == [True, True]


def test_polices_livrees():
    """Chaque style a sa police dans le dépôt, avec une licence qui permet la redistribution."""
    from fontTools.ttLib import TTFont
    d = ROOT / "assets" / "fonts"
    for style, names in signs.FONTS.items():
        t = TTFont(d / names[0])
        assert "Open Font License" in (d / (names[0].split("-")[0] + "-OFL.txt")).read_text() and t["OS/2"].fsType == 0, style
        assert all(ord(c) in t.getBestCmap() for c in "ABCabcéèäöü"), style
    assert {p.name for p in d.glob("*.ttf")} == {n[0] for n in signs.FONTS.values()}


def immeuble_1905(**baie):
    """Mur de brique à zones de grès, une baie : style des immeubles de 1905."""
    o = win(3, 4.6, 1.2, 2.2, **{"surround": {**STONE, "w": 0.17, "d": 0.05, "sill": True}, "sash": {"leaves": 2}, **baie})
    return {**BASE, "a": [0, 0], "b": [6, 0], "z0": 2.9, "z1": 9, "wall": {"material": "brique", "color": "#b08468"},
            "zones": [{"z": 2.9, "h": 0.8, "material": "gres_taille", "color": GRES, "d": 0.06}], "openings": [o]}


def pieces(a, spec, mat):
    """Triangles d'une matière, dans le repère de la façade."""
    return local(spec, a["P"])[np.asarray(a["M"]).reshape(len(a["P"]), -1)[:, 0] == mat]


@pytest.mark.parametrize("crown", ("fronton_segment", "fronton_triangle", "accolade"))
def test_linteau_creuse(crown):
    """Le fronton est creusé dans le linteau, dont `top` donne la hauteur : rien ne dépasse au-dessus."""
    for top in (0.33, 0.5):
        spec = immeuble_1905(surround={**STONE, "w": 0.17, "d": 0.05, "sill": True, "top": top, "crown": crown})
        p = pieces(made(spec).arrays(), spec, "gres_taille")
        lin = p[(abs(p[..., 0] - 3) < 0.9).all(1) & (p[..., 1] > 6.78).all(1)]
        assert lin[..., 1].max() == pytest.approx(6.8 + top, abs=0.02) and lin[..., 2].max() < 0.055
        face = lin[(np.ptp(lin[..., 2], axis=1) < 1e-4) & (np.ptp(lin[..., 1], axis=1) > 0.02)][..., 2].mean(1)
        assert len(np.unique(np.round(face[face > 0], 3))) >= 2  # nu du linteau et tympan en retrait


def test_petits_bois_a_hauteur_donnee():
    hits = []
    for bars in ([0.66], [0.3]):
        spec = immeuble_1905(sash={"leaves": 2, "color": PVC, "material": "pvc", "bars": bars})
        p = pieces(made(spec).arrays(), spec, "metal_peint")
        q = p[(np.ptp(p[..., 0], axis=1) > 0.3) & (np.ptp(p[..., 1], axis=1) < 0.05)]
        hits.append([bool((abs(q[..., 1].mean(1) - (4.6 + 2.2 * f)) < 0.08).any()) for f in (0.66, 0.3)])
    assert hits == [[True, False], [False, True]]


def test_lames_au_milieu_du_volet():
    def etendue(**k):  # hauteurs où des lames inclinées traversent le vantail fermé, en fraction
        spec = immeuble_1905(shutters={"kind": "battants_persiennes", "color": "#b5654c", "angles": [0, 0], **k})
        p = pieces(made(spec).arrays(), spec, "bois_peint")
        n = np.abs(normals(p) / np.maximum(np.linalg.norm(normals(p), axis=1), 1e-12)[:, None])
        q = p[(np.ptp(p[..., 0], axis=1) > 0.35) & (n[:, 1] > 0.05) & (n[:, 2] > 0.05) & (np.ptp(p[..., 1], axis=1) > 0.03)]
        return (q[..., 1].min() - 4.6) / 2.2, (q[..., 1].max() - 4.6) / 2.2
    assert etendue()[0] < 0.1 and etendue()[1] > 0.9
    a, b = etendue(lames=[0.33, 0.7])
    assert 0.3 < a < 0.4 and 0.6 < b < 0.72


def test_chaine_par_cote():
    q = {"left": {"w": [0.52, 0.64]}, "right": True, "w": [0.28, 0.41], "material": "gres_taille", "color": GRES, "z0": 3.8}
    spec = {**immeuble_1905(), "quoins": q, "openings": []}
    p = pieces(made(spec).arrays(), spec, "gres_taille")
    p = p[(p[..., 1] > 4).all(1)]
    assert p[p[..., 0].max(1) < 3][..., 0].max() == pytest.approx(0.64, abs=0.02)
    assert 6 - p[p[..., 0].min(1) > 3][..., 0].min() == pytest.approx(0.41, abs=0.02)


@pytest.mark.parametrize("n", (2, 3))
def test_nombre_de_consoles(n):
    b = {"u": 1.0, "z": 6.0, "w": 4.0, "d": 0.9, "slab": "gres_taille", "rail": "barreaux", "consoles": n}
    spec = {**immeuble_1905(), "openings": [], "balconies": [b]}
    p = pieces(made(spec).arrays(), spec, "gres_taille")
    u = np.sort(p[(p[..., 1].max(1) < 5.6) & (p[..., 2].max(1) > 0.1) & (p[..., 1].min(1) > 4)][..., 0].ravel())
    assert 1 + (np.diff(u) > 0.5).sum() == n


def test_porte_vitree_cintree():
    d = {"style": "vitree_cintree", "color": "#5f4a3a", "rows": 4, "cols": 3, "foot": 0.42, "barres": 4}
    spec = immeuble_1905()
    spec["openings"] = [{"t": "porte", "u": 3, "z": 2.9, "w": 0.94, "h": 2.74, "surround": STONE, "door": d}]
    a = made(spec).arrays()
    verre = np.concatenate([pieces(a, spec, m) for m in MATS if "vitre" in m or "verre" in m])
    assert verre[..., 1].min() == pytest.approx(2.9 + 0.42 * 2.74, abs=0.08)  # rien de vitré sous la traverse
    assert len(pieces(a, spec, "fer_forge")) > 20 and len(pieces(a, spec, "laiton" if "laiton" in MATS else "fer_forge"))


def test_bandeau_devant_une_porte_creusee():
    """Le bandeau s'arrête à une zone en retrait de 10 à 30 cm, passe devant une loggia et ne laisse pas de bout perdu."""
    def plein(d, u=2.0, w=1.0):
        spec = {**immeuble_1905(), "openings": [], "bands": [{"z": 4.0, "h": 0.2, "d": 0.15, "color": GRES}]}
        spec["zones"] = [{"z": 2.9, "h": 3, "u": u, "w": w, "material": "bois_peint", "color": "#5f4a3a", "d": d}]
        p = local(spec, made(spec).arrays()["P"])
        p = p[(p[..., 2] > 0.07).any(1)]
        return [bool(((p[..., 0].min(1) < x) & (p[..., 0].max(1) > x)).any()) for x in (0.5, 2.5, 5.96)]
    assert plein(-0.2) == [True, False, True]
    assert plein(-1.5) == [True, True, True] and plein(-0.05) == [True, True, True]
    assert plein(-0.2, 4.9, 1.0) == [True, True, False]


def morceaux(P):
    """Nombre de morceaux séparés d'un paquet de triangles, sommets soudés au dixième de millimètre."""
    ids, up = {}, []

    def root(i):
        while up[i] != i:
            i = up[i]
        return i
    for t in np.round(P, 4):
        k = []
        for q in map(tuple, t):
            if q not in ids:
                ids[q] = len(up)
                up.append(len(up))
            k.append(root(ids[q]))
        up[k[1]] = up[k[2]] = k[0]
        up[root(ids[tuple(t[1])])] = up[root(ids[tuple(t[2])])] = root(ids[tuple(t[0])])
    return len({root(i) for i in range(len(up))})


@pytest.mark.parametrize("rail", ("fer_forge_galbe", "barreaux"))
def test_balcon_d_angle(rail):
    """Garde-corps galbé d'un seul tenant autour du pan coupé : main courante sans coupure, du mur au mur."""
    from krut import turret
    P = [(0.0, 0.0), (10.0, 0.0), (12.0, 2.0), (12.0, 12.0)]
    F = [{"a": list(a), "b": list(b), "z0": 2.9, "z1": 20.0} for a, b in zip(P, P[1:])]
    x = {"kind": "balcon_angle", "u": 0, "z": 7.28, "d": 0.9, "retour": 1.0, "color": GRES, "rail": rail}
    m = Mesh()
    turret.corner_balcony(m, F[1], x, {"facades": F}, 0)
    a = m.arrays()
    fer = a["P"][np.asarray(a["M"]).reshape(len(a["P"]), -1)[:, 0] == "fer_forge"]
    main = fer[(fer[..., 2] > 7.28 + 0.93).all(1)]
    assert main[..., 2].max() == pytest.approx(7.28 + 0.98, abs=0.03)
    if rail == "fer_forge_galbe":
        n = max(morceaux(main[(np.ptp(main.reshape(len(main), -1)[:, k::3], axis=1) < 9)]) for k in (0,))
        assert n == 1
        for w in (P[1], P[2]):  # la main courante passe devant chaque arête du mur, à moins d'un mètre et demi
            assert np.linalg.norm(main[..., :2].reshape(-1, 2) - w, axis=1).min() < 1.5


def garde_corps(z, L=3.32):
    """Garde-corps galbé droit, posé à la hauteur z : (triangles du fer, nombre)."""
    from krut import ornament as O
    m = Mesh()
    O.swell(O.Local.of(m, Frame((0, 0), (L, 0))).at(0, z, 0), [(0, 0), (L, 0)], 0.98, "#2c2b29")
    a = m.arrays()
    return a["P"] - (0, 0, z), len(a["P"])


def tours(q):
    e = np.diff(q, axis=0)
    return (np.diff(np.arctan2(e[:, 1], e[:, 0])) + np.pi) % (2 * np.pi) - np.pi, np.linalg.norm(e, axis=1)[1:]


def test_garde_corps_galbe(monkeypatch):
    """Volutes de près : un tour et demi, au moins 16 segments par tour, fer de 12 à 15 mm ; plus simples au 4e étage."""
    from krut import ornament as O
    p, n = garde_corps(5)
    assert n / 8 < 700 and garde_corps(15)[1] < 0.3 * n
    assert p[..., 2].max() == pytest.approx(0.98, abs=0.02) and -p[..., 1].min() == pytest.approx(0.16, abs=0.02)  # ventre
    fers, ribbon = [], O.ribbon
    monkeypatch.setattr(O, "ribbon", lambda q, w, close=False: fers.append((np.asarray(q), np.broadcast_to(w, len(q)), close)) or ribbon(q, w, close))
    garde_corps(5)
    grands = [(q, w) for q, w, close in fers if not close and len(q) > 25]
    assert len(grands) >= 32  # 8 pas, deux corbeilles et deux lyres chacun
    for q, w in grands:
        t, long = tours(q)
        assert abs(t[-24:].sum()) > 3 * np.pi * 0.95 and 0.0115 < w.max() < 0.016 and w.min() > 0.009
        assert np.degrees(np.abs(t[-24:][long[-24:] > 0.015])).mean() < 23.5


def porte_1905(**porte):
    spec = immeuble_1905()
    spec["openings"] = [{"t": "porte", "u": 3, "z": 3.17, "w": 0.94, "h": 2.7, "recess": 0.26, "door": {"style": "panneaux", "color": "#5f4a3a", **porte},
                         "surround": {**STONE, "w": 0.16, "d": 0.03, "sill": False, "pied": {"h": 0.7, "color": "#c02020", "arret": 0.26}}}]
    return {**spec, "zones": []}


def test_pied_de_montant():
    """Le bas des montants change de pierre à la hauteur donnée, et rien d'autre."""
    a = made(porte_1905()).arrays()
    p, red = local(porte_1905(), a["P"]), a["T"][:, 0] > 4 * a["T"][:, 1]
    assert red.sum() > 20 and p[red][..., 1].max() == pytest.approx(3.87, abs=0.01) and p[red][..., 1].min() == pytest.approx(3.17, abs=0.01)
    face = (abs(abs(p[..., 0] - 3) - 0.55) < 0.079).all(1) & (p[..., 1] < 3.86).all(1) & (p[..., 1] > 3.2).any(1) & (p[..., 2] > 0.02).all(1)
    assert face.any() and red[face].all()


def test_marches_de_porte():
    def marche(**k):
        spec = porte_1905(**k)
        a = made(spec).arrays()
        p = local(spec, a["P"])
        return set(np.asarray(a["M"])[(p[..., 1] < 3.171).all(1) & (p[..., 2] > 0.15).any(1)])
    assert marche() == {"gres_taille"} and not marche(marches=False)
    assert marche(marches={"material": "dalle_granit", "color": "#a5a19a"}) == {"dalle_granit"}


def test_salissure():
    """La pierre fonce au pied et sur la tranche de l'appui ; brique, vitre et géométrie ne changent pas."""
    a, b = made(immeuble_1905()).arrays(), made({**immeuble_1905(), "salissure": 0.8}).arrays()
    assert np.array_equal(a["P"], b["P"])
    pierre = np.isin(np.asarray(a["M"]), ("gres_taille", "gres_moellon", "pierre_claire"))
    k = b["C"].mean((1, 2)) / a["T"].mean(1)
    assert np.allclose(k[~pierre], 1, atol=1e-6) and k[pierre].min() > 0.6 and k[pierre].max() <= 1 + 1e-6
    z = a["P"][..., 2].mean(1)
    haut = k[pierre & (z > 6.9)].mean()
    assert k[pierre & (z < 3.2)].mean() < haut - 0.05 and k[pierre & (abs(z - 4.56) < 0.05)].mean() < haut - 0.05


MUR = {**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 7, "wall": {"material": "enduit_lisse", "color": "#d9cdb4"}}


def persienne(**k):
    spec = {**MUR, "openings": [win(3, 1.0, 1.2, 2.0, surround={**STONE, "w": 0.16, "d": 0.04}, shutters={"kind": "battants_persiennes", "color": "#8a9a86", **k})]}
    a = made(spec).arrays()
    k = np.asarray(a["M"]) == "bois_peint"
    return local(spec, a["P"])[k], a["T"][k]


def ombre(p, t):
    return t.mean(1) < 0.6 * np.median(t.mean(1))


@pytest.mark.parametrize("angles,cote", (([0, 0], 1), ([90, 90], 1), ([90, 90], -1), ([120, 120], -1)))
def test_lames_des_deux_cotes(angles, cote):
    """Un fond d'ombre derrière les lames, volet fermé, ouvert ou vu de dos."""
    p, t = persienne(angles=angles)
    gauche = p[..., 0].mean(1) < 3
    n = normals(p)
    phi = np.radians(angles[0])
    face = n @ np.array([-np.sin(phi), 0, np.cos(phi)]) * cote  # face extérieure du vantail de gauche, ou son dos
    k = gauche & ombre(p, t) & (face > 0.9 * np.linalg.norm(n, axis=1)) & (np.linalg.norm(n, axis=1) > 1e-3)
    assert np.linalg.norm(n[k], axis=1).sum() / 2 > 0.5 * 0.6 * 2.0 * 0.6


def test_traverse_des_persiennes():
    def pleine(f):  # la traverse coupe le fond d'ombre à cette hauteur
        p, t = persienne(angles=[0, 0], traverse=f) if f else persienne(angles=[0, 0])
        q = p[ombre(p, t)][..., 1]
        z = 1.01 + (f or 0.45) * 1.98
        return not ((q.min(1) < z) & (q.max(1) > z)).any()
    assert pleine(None) and pleine(0.64)


def test_vantail_disparu():
    """Le vantail qui reste garde sa largeur même si le trumeau d'en face est étroit."""
    spec = {**MUR, "openings": [win(3, 1.0, 1.2, 2.0, shutters={"kind": "battants_pleins", "color": "#8a9a86", "angles": [None, 175]}),
                                 win(1.6, 1.0, 1.2, 2.0)]}
    p = pieces(made(spec).arrays(), spec, "bois_peint")
    assert p[..., 0].max() > 3.6 + 0.5


def test_fronton_aplati_et_fleche():
    def haut(**k):
        spec = {**MUR, "openings": [win(3, 1.0, 1.2, 2.0, surround={**STONE, "w": 0.18, "d": 0.05, **k})]}
        p = pieces(made(spec).arrays(), spec, "gres_taille")
        milieu = p[(abs(p[..., 0] - 3) < 0.9).any(1)][..., 1].max()
        return milieu - 3.18
    assert haut(crown="fronton_aplati", crown_h=0.1) == pytest.approx(0.1 + 0.125, abs=0.02)
    assert haut(crown="fronton_aplati") < 0.26 < haut(crown="fronton_triangle")
    assert haut(crown="fronton_triangle", crown_h=0.2) == pytest.approx(haut(crown="fronton_triangle", crown_h=0.3) - 0.1, abs=0.01)


@pytest.mark.parametrize("kind,h", (("barre_appui", 0.06), ("barre_appui_double", 0.2), ("croisillons", 0.33)))
def test_fers_d_appui(kind, h):
    for z in (0.6, 4.0):  # au rez-de-chaussée aussi, jamais une grille pleine
        spec = {**MUR, "openings": [win(3, z, 1.2, 1.8, guard=kind, guard_color="#8b2a20")]}
        a = made(spec).arrays()
        p, t = pieces(a, spec, "fer_forge"), a["T"][np.asarray(a["M"]) == "fer_forge"]
        assert np.ptp(p[..., 1]) < h + 0.01 and p[..., 1].max() < z + 0.45 and (t[:, 0] > 2 * t[:, 1]).all()
        croix = (np.ptp(p[..., 1], axis=1) > 0.2) & (np.ptp(p[..., 0], axis=1) > 0.2)
        assert croix.any() == (kind == "croisillons")


def test_coffre_sous_le_toit():
    """Le coffre entre corniche et égout monte jusqu'au toit et ne le perce jamais, même courbé."""
    for bow in (0, 0.6):
        spec = {**MUR, "b": [8, 0], "z1": 6.0, "cornice": {"h": 0.3, "d": 0.6, "profile": "simple"}, **({"arrondi": bow} if bow else {})}
        m = Mesh()
        pente = lambda x, y: 6.0 + 0.45 * (y + 1.6) + 0.03 * np.sin(1.7 * x)  # noqa: E731  l'égout descend vers la rue (y < 0)
        g = np.linspace(-1, 9, 41)
        for a, b in zip(g, g[1:]):
            q = [(a, -1.5), (b, -1.5), (b, 3), (a, 3)]
            m.tris(np.array([[(*q[i], pente(*q[i])) for i in t] for t in ((0, 1, 2), (0, 2, 3))]), np.zeros((2, 3, 2)), "tuile_plate", "#905040")
        n = m.ntris
        K.build_all(m, [spec], 0)
        p = m.arrays()["P"][n:].reshape(-1, 3)
        k = p[(p[:, 1] < -0.45) & (p[:, 2] > 6.02)]
        assert len(k) and (k[:, 2] <= pente(k[:, 0], k[:, 1]) + 0.012).all() and k[:, 2].max() > 6.35


ORIEL = {"u": 1.0, "z": 3.0, "w": 3.0, "h": 3.0, "d": 0.8, "plan": [[1.0, 0], [1.4, 0.8], [3.6, 0.8], [4.0, 0]]}


def test_oriel_releve():
    """Tracé relevé, dessous plat, bandeau tout le tour et allège d'une autre matière."""
    def grab(mat="enduit_lisse", **k):
        spec = {**MUR, "openings": [win(2.0, 3.8, 0.8, 1.5), win(3.0, 3.8, 0.8, 1.5)], "oriel": [{**ORIEL, **k}]}
        return pieces(made(spec).arrays(), spec, mat)
    p = grab(dessous="plat")
    assert p[p[..., 2] > 0.1][:, 1].min() > 2.99 and p[..., 2].max() == pytest.approx(0.93, abs=0.05)
    assert (lambda q: q[q[..., 2] > 0.1][:, 1].min())(grab()) < 2.5  # culot par défaut
    c = grab(dessous="consoles", consoles=2)
    c = c[(c[..., 1].max(1) < 2.995) & (c[..., 2].max(1) > 0.1)]
    assert len(c) and c[..., 0].min() > 1.4 and c[..., 0].max() < 3.6
    b = grab("gres_taille", bands=[{"z": 5.5, "h": 0.2, "d": 0.06, "material": "gres_taille"}])
    b = b[(b[..., 1] > 5.45).all(1) & (b[..., 1] < 5.75).all(1)]
    assert b[..., 0].min() < 1.1 and b[..., 0].max() > 3.9 and b[..., 2].max() == pytest.approx(0.86, abs=0.02)
    z = grab("brique", zones=[{"u": 1.4, "w": 1.0, "z": 3.1, "h": 0.6, "material": "brique"}])
    assert z[..., 0].min() == pytest.approx(1.4, abs=0.02) and z[..., 0].max() == pytest.approx(2.4, abs=0.02)


@pytest.mark.parametrize("rail", ("barreaux", "fer_forge", "fer_forge_galbe"))
def test_balcon_cotes_et_trace(rail):
    def grab(mat="fer_forge", lod=0, **k):
        spec = {**MUR, "balconies": [{"u": 1.0, "z": 3.0, "w": 3.0, "d": 1.0, "rail": rail, **k}]}
        return pieces(made(spec, lod).arrays(), spec, mat)
    for lod in (0, 1):
        p = grab(lod=lod, sides=["droite"])
        mur = p[(p[..., 2] < 0.5).all(1)]  # retours, près du mur
        assert mur[..., 0].min() > 3.7 and p[..., 0].min() < 1.05
        assert not (grab(lod=lod, sides=[])[..., 2] < 0.5).any()
    plan = [[1, 0], [1.6, 0.8], [2.5, 1.1], [3.4, 0.8], [4, 0]]
    for lod in (0, 1):
        p, dalle = grab(lod=lod, plan=plan, courbe=True), grab("beton", lod=lod, plan=plan, courbe=True)
        assert dalle[..., 2].max() == pytest.approx(1.1, abs=0.03) and p[..., 2].max() < 1.2 and p[..., 2].max() > 0.95
        bord = lambda u: np.interp(u, *np.array(plan).T)  # noqa: E731
        assert (p[..., 2] < bord(p[..., 0]) + 0.16).all()


def test_volets_brises():
    def grab(angles):
        spec = {**MUR, "openings": [win(3, 1.0, 1.2, 2.0, shutters={"kind": "battants_pleins", "color": "#8a9a86", "brises": True, "angles": angles})]}
        p = pieces(made(spec).arrays(), spec, "bois_peint")
        return p[(p[..., 2] > 0.02).all(1)]
    p = grab([60, 60])
    d = p[..., 2]
    assert 0.2 < d.max() < 0.36  # deux feuilles de 30 cm : le pli sort moitié moins qu'un vantail d'un seul tenant
    g = p[(p[..., 0] < 3).all(1)]
    assert g[(g[..., 2] < 0.08).all(1)][..., 0].size and g[..., 0].max() < 2.4 + 0.45
    assert grab([175, 175])[..., 0].min() > 2.4 - 0.36  # replié, la moitié de la largeur sur le mur


def test_motif_vitrine():
    base = {**MUR, "openings": [{"t": "vitrine", "u": 2.0, "z": 0.3, "w": 2.0, "h": 2.4}]}
    vide = made(base).ntris

    def grab(**k):
        spec = {**base, "extras": [{"u": 2.0, "z": 1.0, "w": 1.0, "h": 1.0, "color": "#e3c02c", **k}]}
        a = made(spec).arrays()
        n = np.asarray(a["M"]) == "enseigne"
        return local(spec, a["P"])[n], a["T"][n]
    for kind in ("disque", "soleil", "lotus", "main", "vagues", "depoli"):
        p, _ = grab(kind="motif_vitrine", motif=kind)
        assert len(p) and np.ptp(p[..., 2]) < 1e-9 and p[..., 2].max() < -0.05  # à plat, derrière le nu du mur
        assert (p[..., 0] > 1.49).all() and (p[..., 0] < 2.51).all() and (normals(p)[:, 2] > 0).all()
    assert made({**base, "extras": [{"kind": "film_vague", "u": 2, "z": 1, "w": 1, "h": 1}]}).ntris > vide
    f = [{"poly": [[0.2, 1], [3.8, 1], [3.8, 2], [0.2, 2]], "color": "#345c3a"}, {"poly": [[1.8, 1.3], [2.2, 1.3], [2.2, 1.7], [1.8, 1.7]], "color": "#f2efe4"}]
    p, t = grab(kind="motif_vitrine", formes=f)
    aire = np.linalg.norm(normals(p), axis=1) / 2
    assert p[..., 0].min() > 0.99 and p[..., 0].max() < 3.01 and aire.sum() == pytest.approx(2.0, abs=0.02)  # coupé, sans recouvrement
    assert aire[t[:, 0] > 0.8].sum() == pytest.approx(0.16, abs=0.005)
    p, _ = grab(kind="panneau_rond", diametre=0.46, z=1.8)
    assert np.ptp(p[..., 2]) < 1e-9 and p[..., 2].max() < -0.05
    assert grab(kind="panneau_rond", diametre=0.46, z=1.8, pose=-0.3)[0][..., 2].max() == pytest.approx(-0.28, abs=0.01)


def test_meneau():
    def grab(mat="gres_taille", lod=0, **k):
        spec = {**MUR, "openings": [win(3, 1.0, 1.8, 2.0, surround={**STONE, "w": 0.18, "d": 0.05}, **k)]}
        p = pieces(made(spec, lod).arrays(), spec, mat)
        return p[((p[..., 0] > 2.15) & (p[..., 0] < 3.85)).all(1) & ((p[..., 1] > 1.02) & (p[..., 1] < 2.98)).any(1)]
    for lod in (0, 1):
        assert not len(grab(lod=lod))
        p = grab(lod=lod, meneau={"n": 1, "w": 0.24, "chapiteau": True})
        assert p[..., 0].min() == pytest.approx(2.88, abs=0.02) and p[..., 0].max() == pytest.approx(3.12, abs=0.02)
        assert p[..., 1].min() < 1.03 and p[..., 1].max() > 2.95 and 0.0 < p[..., 2].max() < 0.05
    q = grab(meneau={"n": 2, "w": 0.14}, head="segment")
    assert sorted(set((q[..., 0].mean(1) > 3).tolist())) == [False, True]


def test_allege_de_vitrine():
    def bas(**k):
        spec = {**MUR, "openings": [{"t": "vitrine", "u": 2.0, "z": 0.1, "w": 2.0, "h": 2.6, "sash": k}]}
        p = pieces(made(spec).arrays(), spec, "verre")
        return p[..., 1].min() - 0.1
    assert bas() == pytest.approx(0.47, abs=0.03) and bas(allege=False) < 0.09 and bas(allege=0.2) == pytest.approx(0.25, abs=0.03)


def test_bardage_debout():
    def sens(**k):
        spec = {**MUR, "wall": {"material": "bardage_bois", "color": "#8d7667", **k}}
        a = made(spec).arrays()
        p, uv = local(spec, a["P"]), a["UV"]
        i = np.ptp(p[..., 0], axis=1).argmax()
        return abs(np.ptp(uv[i, :, 0]) - np.ptp(p[i, :, 0])) < 1e-6
    assert sens() and not sens(vertical=True)


def test_rails_de_photo():
    """Fonte à anneaux, grillage et planches chantournées : dans le cadre du garde-corps, sans face cachée simple."""
    def grab(rail, lod=0, **k):
        spec = {**MUR, "balconies": [{"u": 1.0, "z": 3.0, "w": 3.4, "d": 0.8, "slab": "beton", "rail": rail, **k}]}
        a = made(spec, lod).arrays()
        return local(spec, a["P"]), np.asarray(a["M"]), a["T"]
    n = {}
    for rail, mat in (("fonte_anneaux", "fer_forge"), ("grillage", "fer_forge"), ("bois_decoupe", "bois_peint"), ("barreaux", "fer_forge")):
        p, m, _ = grab(rail)
        q = p[m == mat]
        n[rail] = len(q)
        assert q[..., 1].min() > 2.99 and 3.97 < q[..., 1].max() < 4.15 and q[..., 0].min() > 0.95 and q[..., 0].max() < 4.45
        assert (grab(rail, 1)[1] == mat).sum() <= 500
        s = normals(q).sum(0)  # objet fermé, ou deux nappes dos à dos
        assert np.linalg.norm(s) < 0.06 * np.linalg.norm(normals(q), axis=1).sum()
    assert n["fonte_anneaux"] > 6 * n["barreaux"]
    p, m, t = grab("barreaux", slab_color="#d6d1c6", under_color="#a87f6a")
    z = (p[..., 1] < 2.86).all(1) & (p[..., 2] > 0.01).any(1)
    assert z.any() and (t[z][:, 0] > 1.2 * t[z][:, 2]).all()


def test_appui_incorpore():
    def grab(sill):
        spec = {**MUR, "openings": [win(3, 1.0, 1.0, 1.5, surround={**STONE, "w": 0.18, "d": 0.05, "sill": sill})]}
        return pieces(made(spec).arrays(), spec, "gres_taille")
    p, q, r = grab("incorpore"), grab(True), grab(False)
    assert p[..., 0].min() == pytest.approx(r[..., 0].min(), abs=1e-6) and q[..., 0].min() < p[..., 0].min() - 0.03  # ne déborde pas
    assert p[..., 2].max() > r[..., 2].max() + 0.03


@pytest.mark.parametrize("w,n", ((0.95, 1), (1.0, 2)))
def test_grille_de_porte(w, n):
    d = {"color": "#5f8390", "style": "vitree", "leaves": n, "foot": 0.42}
    def grab(**k):
        spec = {**MUR, "openings": [{"t": "porte", "u": 3, "z": 0, "w": w, "h": 2.4, "door": {**d, **k}}]}
        a = made(spec).arrays()
        return local(spec, a["P"]), np.asarray(a["M"]), a["T"]
    p, m, t = grab(guard="volutes", guard_color="#8b2a20")
    k = m == "fer_forge"
    q = p[k]
    assert 300 < k.sum() < 3000 and (t[k][:, 0] > 2 * t[k][:, 1]).all()
    assert q[..., 1].min() > 0.95 and q[..., 1].max() < 2.36 and abs(q[..., 0].min() + q[..., 0].max() - 6) < 0.01  # dans la vitre, symétrique
    vitre = p[m == "verre"]
    assert q[..., 2].min() > vitre[..., 2].max()
    assert len(grab(head="ogive")[0]) > len(grab()[0]) + 20 and len(grab(rive=True)[0]) > len(grab()[0]) + 20


def test_porte_vitree_sous_un_arc():
    """Sans imposte, le vantail vitré suit l'arc : la vitre monte dans le cintre, au lieu d'un panneau plein."""
    for style in ("vitree", "moderne"):
        spec = {**MUR, "openings": [{"t": "porte", "u": 3, "z": 0, "w": 1.1, "h": 2.5, "head": "segmentaire", "rise": 0.2,
                                     "door": {"color": "#4a3328", "style": style, "leaves": 1, "transom": False}}]}
        for lod in (0, 1):
            v = pieces(made(spec, lod).arrays(), spec, "verre")
            v = v[(v[..., 0] > 2.4).all(1) & (v[..., 0] < 3.6).all(1)]
            assert len(v) and v[..., 1].max() > 2.32 and np.ptp(v[..., 0]) > 0.75


def test_nez_de_dalle():
    """Boudin et cavet : dalle fermée dessus et dessous, rien de plus large que la dalle, sous-face jamais devant la gorge."""
    def grab(**k):
        spec = {**MUR, "balconies": [{"u": 1.0, "z": 3.0, "w": 3.0, "d": 0.9, "slab": "gres_taille", "rail": "barreaux", **k}]}
        return pieces(made(spec).arrays(), spec, "gres_taille")
    for nez, t in (("boudin", 0.17), ("cavet", 0.2)):
        p = grab(nez=nez)
        assert p[..., 0].min() > 1.0 and p[..., 0].max() < 4.0 and p[..., 2].max() < 0.9
        assert p[..., 1].max() == pytest.approx(3.0, abs=1e-6) and p[..., 1].min() == pytest.approx(3.0 - t, abs=1e-6)
        n = normals(p)
        assert abs(n.sum(0)[[0, 1]] if nez == "boudin" else n.sum(0)[0]).max() < 0.02  # autant de dessus que de dessous
    bas = lambda q: q[(q[..., 1] < 2.81).all(1), :, 2].max()  # noqa: E731
    assert bas(grab(nez="cavet")) < 0.9 - 0.06 - 0.14


def test_balcon_angle_sous_face():
    """La sous-face du balcon d'angle s'arrête au pied de la moulure : elle ne cache plus la gorge."""
    from krut import turret
    P = [(0.0, 0.0), (10.0, 0.0), (12.0, 2.0), (12.0, 12.0)]
    F = [{"a": list(a), "b": list(b), "z0": 0.0, "z1": 9.0} for a, b in zip(P, P[1:])]
    out = {}
    for nez in (None, "cavet"):
        for lod in (0, 1):
            m = Mesh()
            turret.corner_balcony(m, F[1], {"kind": "balcon_angle", "z": 4.0, "d": 0.9, "retour": 0.8, "color": "#978a7b", "rail": "barreaux", "nez": nez, "console_u": 0.4}, {"facades": F}, lod)
            a = m.arrays()
            p = np.asarray(a["P"])[a["T"]] if np.asarray(a["P"]).ndim == 2 else np.asarray(a["P"])
            p = p[np.asarray(a["M"]) == "gres_taille"]
            q = p[(abs(p[..., 2] - 3.8) < 1e-6).all(1)].reshape(-1, 3)  # sous-face : saillie devant la première façade
            d = -q[q[:, 0] < 10.0, 1]
            out[nez, lod] = len(p)
            if lod == 0:
                assert len(d) and 0.6 < d.max() < 0.9 - 0.06 - 0.03
    assert out["cavet", 1] == out[None, 1] and out["cavet", 0] < out[None, 0] + 150


@pytest.mark.parametrize("style", ("volute", "lobe"))
def test_console_relevee(style):
    spec = {**MUR, "extras": [{"kind": "console", "u": 2.0, "z": 3.0, "w": 0.27, "h": 0.9, "d": 0.7, "style": style, "color": "#978a7b"}]}
    p = pieces(made(spec).arrays(), spec, "gres_taille")
    assert 200 < len(p) < 1600 and p[..., 1].min() == pytest.approx(3.0, abs=1e-3) and p[..., 1].max() == pytest.approx(3.9, abs=1e-3)
    assert 0.62 < p[..., 2].max() <= 0.7 and np.ptp(p[..., 0]) < 0.33 and p[..., 2].min() > -1e-6
    x = p[..., 0].mean()
    assert abs(p[..., 0].min() + p[..., 0].max() - 2 * x) < 0.02  # symétrique
    n = normals(p)
    assert abs(n.sum(0)[0]) < 0.01  # deux joues tournées vers l'extérieur
    joue = n[(p[..., 0] < p[..., 0].min() + 0.03).all(1)]
    assert joue[:, 0].sum() < 0


def test_petits_objets():
    def grab(mat, **k):
        spec = {**MUR, "extras": [{"u": 3.0, "z": 1.0, **k}]}
        return pieces(made(spec).arrays(), spec, mat)
    b = grab("gres_taille", kind="boule_pierre", w=0.3, h=0.5, d=0.4)
    assert b[..., 1].max() == pytest.approx(1.5, abs=0.01) and np.ptp(b[..., 0]) == pytest.approx(0.3, abs=0.01) and b[..., 2].max() == pytest.approx(0.55, abs=0.02)
    t = grab("metal_peint", kind="tuyau_poele", h=3.0, diametre=0.16, d=0.25)
    assert 4.0 < t[..., 1].max() < 4.25 and t[..., 2].max() < 0.45
    g = grab("fer_forge", kind="grille_extensible", w=1.4, h=1.5, ouvert=0.3)
    x = g[..., 0]
    assert not ((x.min(1) > 3.52) & (x.max(1) < 3.88)).any() and len(g) and x.min() > 2.99 and x.max() < 4.41  # libre au milieu
    assert len(grab("tissu", kind="grille_extensible", w=1.4, h=1.5, rubans=["#c8384a", "#e09a3c"])) > 300


def test_portail_date():
    """Portail de grès daté et vantail sculpté : aucun jour, rien vu à l'envers, fronton devant la baie du dessus."""
    d = json.loads((ROOT / "data" / "buildings" / "2B813064.json").read_text())
    f = next(f for f in d["states"][-1]["facades"] if any(o.get("surround", {}).get("crown") == "linteau_echancre" for o in f["openings"]))
    f = {**f, "openings": [o for o in f["openings"] if abs(o["u"] - 10.11) < 0.3 and o["z"] < 7], "extras": [], "balconies": []}
    assert len(f["openings"]) == 2
    a = made(f).arrays()
    p = local(f, a["P"])
    p = p[(p[..., 0].max(1) > 9.4) & (p[..., 0].min(1) < 10.8) & (p[..., 1].min(1) < 6.9) & (p[..., 1].max(1) > 3.1)]
    assert 12000 < len(p) < 32000
    q = np.stack(np.meshgrid(np.arange(9.42, 10.8, 0.0231), np.arange(3.18, 6.9, 0.0311)), -1).reshape(-1, 2)
    best, face = np.full(len(q), -9.0), np.zeros(len(q))
    e, g = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]  # > 0 : la face regarde la rue
    for t, e1, g1, k in zip(p, e, g, det):
        if abs(k) < 1e-10:
            continue
        j = np.flatnonzero(((q >= t[:, :2].min(0)) & (q <= t[:, :2].max(0))).all(1))
        x = q[j] - t[0, :2]
        u, v = (x[:, 0] * g1[1] - x[:, 1] * g1[0]) / k, (e1[0] * x[:, 1] - e1[1] * x[:, 0]) / k
        z = t[0, 2] + u * e1[2] + v * g1[2]
        ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > best[j])
        best[j[ok]], face[j[ok]] = z[ok], np.sign(k)
    assert best.min() > -0.9, q[best <= -0.9]
    assert (face > 0).mean() > 0.998, q[face <= 0]
    tympan = (abs(q[:, 0] - 10.11) < 0.15) & (abs(q[:, 1] - 6.15) < 0.1)
    assert best[tympan].min() > -0.08


REAL = [(p.stem, f) for p in sorted((ROOT / "data" / "buildings").glob("*.json")) for st in json.loads(p.read_text())["states"] for f in st.get("facades", [])]


def test_fiches_reelles():
    for i, (k, f) in enumerate(REAL):
        a = made(f, 1).arrays()
        assert a is not None and np.isfinite(a["P"]).all(), (k, f.get("key"))
        if i % 16 == 0:
            a = made(f).arrays()
            assert np.isfinite(a["P"]).all() and np.isfinite(a["UV"]).all(), (k, f.get("key"))


@pytest.mark.parametrize("bid, most", (("2B813226", 1600), ("2B813247", 1300)))
def test_enduit_de_loin(bid, most):
    """Quai des Bateliers, niveau 1 (vu à 70 m) : le vieil enduit fondu reste léger et l'arête adoucie n'y recoupe plus le mur."""
    for st in json.loads((ROOT / "data" / "buildings" / f"{bid}.json").read_text())["states"]:
        m = Mesh()
        K.build_all(m, st["facades"], 1)
        n = sum(x.startswith("enduit") for x in m.arrays()["M"].tolist())
        assert n < most, (st.get("from"), n)


@pytest.mark.parametrize("attache", ("potence", "bras"))
def test_enseigne_ronde(attache):
    """Drapeau rond : même objet par `signs` ou par l'extra, cerclé, rattaché au mur, sans lettre quand le texte est illisible."""
    more = {"forme": "rond", "e": 0.28, "attache": attache}
    a = made({**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 6, "wall": {"material": "enduit", "color": "#cccccc"}, "signs": [{"kind": "drapeau", "text": " ", "u": 3, "z": 3, "w": 1.1, "h": 1.1, "bg": "#6d6a5e", **more}]}).arrays()
    b = made({**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 6, "wall": {"material": "enduit", "color": "#cccccc"}, "extras": [{"kind": "drapeau_enseigne", "u": 3, "z": 3, "d": 1.1, "h": 1.1, "color": "#6d6a5e", **more}]}).arrays()
    assert len(a["P"]) == len(b["P"]) < 2600
    P, M = a["P"], np.asarray(a["M"], str)
    d = -P[..., 1]  # la rue est du côté des y négatifs
    face = P[M == "enseigne"]
    x, z = -face[..., 1], face[..., 2]
    r = np.hypot(x - 0.67, z - 3.55)
    assert r.max() < 0.551 and abs(np.ptp(x) - 1.04) < 0.03  # rond, pas de coin
    assert np.ptp(P[M == "metal_peint"][..., 0]) == pytest.approx(0.28, abs=1e-6)
    assert d[M == "fer_forge"].min() < 0.002  # tient au mur
    say = lambda **k: made({**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 6, "wall": {"material": "enduit", "color": "#cccccc"}, "signs": [{"kind": "drapeau", "text": " ", "u": 3, "z": 3, "w": 1.1, "h": 1.1, **more, **k}]}).ntris  # noqa: E731
    assert say() < say(text="1900") < say(text="1900", couronne="HAUT|BAS")


PAROI = {**BASE, "a": [0, 0], "b": [12, 0], "z0": 0, "z1": 6, "wall": {"material": "enduit", "color": "#cccccc"}}


def seen_from_behind(m, eyes, first=0):
    """Part de surface vue de dos depuis la rue, parmi les faces ajoutées après `first` : le site ne montre pas ces faces-là."""
    P = m.arrays()["P"].astype("f8")
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    size = np.linalg.norm(n, axis=1)
    keep = size > 1e-9
    P, n, size, c = P[keep], n[keep], size[keep], P[keep].mean(1)
    pick = np.flatnonzero(np.arange(len(keep))[keep] >= first)
    pick = pick[:: max(1, len(pick) // 500)]
    e1, e2, seen, wrong = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], 0.0, 0.0
    for e in np.array(eyes, "f8"):
        v = c[pick] - e
        p = np.cross(v[:, None], e2[None])
        with np.errstate(all="ignore"):
            det = (p * e1).sum(-1)
            s = e - P[:, 0]
            a, q = (p * s).sum(-1) / det, np.cross(s, e1)
            b, t = (v[:, None] * q).sum(-1) / det, (e2 * q).sum(-1) / det
        t = np.where((np.abs(det) > 1e-12) & (a > -1e-6) & (b > -1e-6) & (a + b < 1 + 1e-6) & (t > 1e-6), t, np.inf)
        j = t.argmin(1)
        ok = np.isfinite(t.min(1)) & (j >= np.flatnonzero(keep).searchsorted(first))
        back = (n[j] * v).sum(1) > 0.05 * size[j] * np.linalg.norm(v, axis=1)
        hits = {int(k): bool(w) for k, w, o in zip(j, back, ok) if o}
        seen += sum(size[k] for k in hits)
        wrong += sum(size[k] for k, w in hits.items() if w)
    return wrong / max(seen, 1e-9)


STREET = ((2.5, -5, 1.7), (6.5, -5, 1.7), (4.5, -4, 4.5))


@pytest.mark.parametrize("lod", (0, 1))
def test_objets(lod):
    """Chaque objet du catalogue se dessine, sain, à sa place et dans son budget."""
    from krut.objets import OBJETS
    base = made({**PAROI, "openings": [win(9, 1, 1, 1.5, shutters={"kind": "battants_pleins", "color": "#444444", "open": 1}, surround={"w": 0.1, "d": 0.03, "material": "gres_taille", "color": "#aa9988"})]}, lod)
    for k in OBJETS:
        x = {"kind": k, "u": 4.0, "z": 1.2, "w": 1.6, "h": 0.9, "d": 0.6, "color": "#6b7a50"}
        m = made({**PAROI, "openings": [win(9, 1, 1, 1.5, shutters={"kind": "battants_pleins", "color": "#444444", "open": 1}, surround={"w": 0.1, "d": 0.03, "material": "gres_taille", "color": "#aa9988"})], "extras": [x]}, lod)
        n = m.ntris - base.ntris
        assert 0 < n < (3600 if lod == 0 and k == "galerie" else 2600 if lod == 0 else 420) or lod == 1 and k in ("rinceaux", "arrets_volets") and n == 0, (k, n)
        a = m.arrays()
        assert np.isfinite(a["P"]).all() and set(a["M"].tolist()) <= ornament.MATS, k
        fn = np.cross(a["P"][:, 1] - a["P"][:, 0], a["P"][:, 2] - a["P"][:, 0])
        flat = np.linalg.norm(fn, axis=1) > 1e-9
        assert (np.einsum("ij,ikj->ik", fn, a["N"])[flat & (a["M"] != "feuillage")] > -1e-9).all(), k
        if n and k not in ("haie", "plante", "treillage", "garde_corps_terrasse"):  # cartes et claires-voies : le dos se voit au travers
            assert seen_from_behind(m, STREET, base.ntris) < 0.06, k


@pytest.mark.parametrize("sign", ({"kind": "drapeau", "forme": "rond", "attache": "bras", "e": 0.3, "w": 1.0, "h": 1.0}, {"kind": "drapeau", "forme": "rond", "w": 1.0, "h": 1.0},
                                  {"kind": "lettres", "text": "BAINS", "w": 2.0, "h": 0.4}, {"kind": "bandeau", "text": "BAINS", "bg": "#224433", "w": 2.0, "h": 0.4}))
def test_enseignes_a_l_endroit(sign):
    bare = made(PAROI)
    assert seen_from_behind(made({**PAROI, "signs": [{"text": "", "u": 4, "z": 2.6, **sign}]}), STREET, bare.ntris) < 0.04


def test_feuillage_de_facade():
    """Vigne et bacs fleuris : nappes entières de l'atlas, baies dégagées, niveau 1 léger."""
    o = win(6, 2, 1.2, 1.6)
    for k in ("vigne", "lierre", "plante_grimpante"):
        a, b = (made({**PAROI, "openings": [o], "extras": [{"kind": k, "u": 3, "z": 0, "w": 6, "h": 5}]}, lod).arrays() for lod in (0, 1))
        leaf = a["M"] == "feuillage"
        P, uv = a["P"][leaf], a["UV"][leaf]
        assert 250 < leaf.sum() < 1200 and 0 < (b["M"] == "feuillage").sum() < 0.6 * leaf.sum()
        assert np.median(np.ptp(uv, 1)) > (0.7 if hasattr(trees, "CELL") else 0.2)  # une carte couvre une case entière ou une découpe, pas un coin vide de l'atlas
        c = P.mean(1)
        inside = (abs(c[:, 0] - 6) < 0.45) & (c[:, 2] > 2.2) & (c[:, 2] < 3.4)
        assert inside.mean() < 0.02
    a = made({**PAROI, "openings": [o], "extras": [{"kind": "jardiniere", "u": 5.4, "z": 2.02, "w": 1.2, "h": 0.2}]}).arrays()
    assert (a["M"] == "feuillage").sum() >= 4


def test_pied_en_hauteur():
    """Une façade d'étage posée au-dessus d'une autre ne descend pas devant elle et ne reçoit pas de marche."""
    low = {**PAROI, "z1": 3.2}
    high = {**PAROI, "a": [0, -0.4], "b": [12, -0.4], "z0": 3.2, "z1": 6, "openings": [{"t": "porte", "u": 4, "z": 3.5, "w": 1, "h": 2.1}]}
    m = Mesh()
    K.build_all(m, [low, high], 0)
    P = m.arrays()["P"]
    assert P[P[..., 1] < -0.35][:, 2].min() > 3.19
    m = Mesh()  # commencée un peu plus haut, elle descend jusqu'à celle du dessous : ni fente, ni bande qui pend
    K.build_all(m, [low, {**high, "z0": 3.4}], 0)
    P = m.arrays()["P"]
    assert P[P[..., 1] < -0.35][:, 2].min() == pytest.approx(3.2, abs=0.002)
    assert made(high).arrays()["P"][..., 2].min() < 3.0  # seule, elle va jusqu'au sol
    assert made({**high, "pied": False}).arrays()["P"][..., 2].min() > 3.19


def test_simple_seuil():
    """Un seuil bas sans marche relevée reste au nu du mur ; `marches` garde la marche."""
    door = {"t": "porte", "u": 4, "z": 0.18, "w": 1, "h": 2.1}
    low = lambda **k: max(-made({**PAROI, "openings": [{**door, "door": k}]}).arrays()["P"][..., 1].min() for _ in (0,))  # noqa: E731
    assert low() < 0.12 and low(marches={"material": "gres"}) > 0.25


def test_enseignes_posees():
    """Texte oblique, disque peint, lettres sur châssis, saillie imposée."""
    s = {"text": "SAVON", "u": 3, "z": 2, "w": 3, "h": 0.6, "kind": "peint", "color": "#112233"}
    box = lambda **k: (lambda a: a["P"][a["M"] == "enseigne"])(made({**PAROI, "signs": [{**s, **k}]}).arrays())  # noqa: E731
    flat, tilt = box(), box(angle=30)
    assert np.ptp(tilt[..., 2]) > np.ptp(flat[..., 2]) + 0.5 and abs(tilt[..., 0].mean() - flat[..., 0].mean()) < 0.2
    r = box(forme="rond", w=1.2, h=1.2, couronne="A|B")
    assert np.hypot(r[..., 0] - 3.6, r[..., 2] - 2.6).max() < 0.601 and -r[..., 1].min() < 0.02
    assert -box(d=0.4)[..., 1].max() > 0.39
    a = made({**PAROI, "signs": [{**s, "kind": "lettres", "z": 6.4, "pieds": 0.4}]}).arrays()
    iron = a["P"][a["M"] == "fer_forge"]
    assert iron[..., 2].min() < 6.01 and len(iron) > 20


def test_fenetre_ouverte():
    """`sash.ouvert` tourne les vantaux vers l'intérieur, `rideau` choisit l'étoffe, la lanterne se tient à `d` du mur."""
    get = lambda **k: made({**PAROI, "openings": [win(4, 1, 1.1, 1.6, sash={"leaves": 2, "color": "#ffffff", **k})]}).arrays()  # noqa: E731
    shut, wide = get(rideau=False), get(ouvert=1, rideau=True)
    depth = lambda a, m: np.ptp(a["P"][a["M"] == m][..., 1])  # noqa: E731
    assert depth(shut, "verre") < 0.02 and depth(wide, "verre") > 0.4
    assert "tissu" not in shut["M"] and "tissu" in wide["M"]
    lamp = made({**PAROI, "extras": [{"kind": "lanterne", "u": 4, "z": 3, "h": 0.5, "d": 0.7}]}).arrays()
    assert abs(-lamp["P"][lamp["M"] == "verre"][..., 1].mean() - 0.7) < 0.02


def test_balcon_art_nouveau():
    """Garde-corps en coup de fouet, consoles placées et hautes comme relevé, hauteur du garde-corps."""
    b = {"u": 3, "z": 3, "w": 3, "d": 1, "slab": "gres_taille", "slab_color": "#8f7a70", "rail": "art_nouveau", "rail_h": 1.1, "consoles": 2, "console_u": [3.6, 4.9], "console_h": 1.4, "console_forme": "crosse"}
    for lod in (0, 1):
        a = made({**PAROI, "balconies": [b]}, lod).arrays()
        iron, stone = a["P"][a["M"] == "fer_forge"], a["P"][a["M"] == "gres_taille"]
        assert abs(iron[..., 2].max() - 4.1) < 0.03 and iron[..., 0].min() > 2.95 and iron[..., 0].max() < 6.05
        low = stone[stone[..., 2] < 2.6]
        assert abs(low[..., 2].min() - (3 - 1.4 - (0.2 if lod == 0 else 0.15))) < 0.02
        assert all(min(abs(u - 3.6), abs(u - 4.9)) < 0.15 for u in low[..., 0])


def test_volet_a_echarpe():
    """Un jour découpé traverse le volet, l'écharpe ajoute son relief ; les teintes et le nombre de vantaux ne bougent pas."""
    get = lambda **k: made({**PAROI, "openings": [win(4, 1, 1.0, 1.5, shutters={"kind": "battants_pleins", "color": "#aabbcc", "open": 1, **k})]})  # noqa: E731
    plain, both = get(), get(echarpe=True, jour="losange")
    assert both.ntris > plain.ntris
    a = both.arrays()
    n = a["N"][a["M"] == "bois_peint"].reshape(-1, 3)
    tilt = (np.abs(n[:, 0]) > 0.3) & (np.abs(n[:, 2]) > 0.3)
    assert tilt.sum() >= 24  # chants obliques du losange et de l'écharpe


def test_porte_dans_vitrine():
    """La porte coupe le bas plein de la devanture : du verre descend plus bas que l'allège, à sa place seulement."""
    shop = {"t": "vitrine", "u": 5, "z": 0.1, "w": 4, "h": 2.8, "head": "anse", "sash": {"color": "#6b4436", "material": "bois"}}
    for lod in (0, 1):
        low = lambda **k: (lambda a: a["P"][a["M"] == "verre"][..., 2].min())(made({**PAROI, "openings": [{**shop, **k}]}, lod).arrays())  # noqa: B023, E731
        assert low() > 0.45 and low(porte={"u": 3.7, "w": 0.9, "h": 2.1}) < 0.25


def test_ebrasement_et_corniche_partielle():
    """Les joues biaises s'évasent sur la largeur de l'encadrement ; une corniche avec u et w ne court que là."""
    s = {"w": 0.4, "d": 0.0, "material": "gres_taille", "color": "#a58b7f", "ebrasement": True}
    a = made({**PAROI, "openings": [win(5, 0, 1, 2.2, t="porte", surround=s)], "cornice": {"h": 0.3, "d": 0.25, "u": 2, "w": 5, "material": "gres_taille", "color": "#a58b7f"}}).arrays()
    P, N = a["P"][a["M"] == "gres_taille"], a["N"][a["M"] == "gres_taille"].reshape(-1, 3, 3)[:, 0]
    jamb = (P[..., 2].max(1) < 2.6) & (np.abs(N[:, 0]) > 0.2) & (N[:, 1] < -0.2)
    assert jamb.any()
    top = P[P[..., 2].min(1) > 5.6]
    assert abs(top[..., 0].min() - 2) < 0.05 and abs(top[..., 0].max() - 7) < 0.05


def test_deux_polices():
    """Une seconde inscription se lit sur le panneau d'enseigne ; une enseigne passe devant la moulure d'un fronton."""
    board = {"text": "", "kind": "bandeau", "u": 3, "z": 3, "w": 4, "h": 0.8, "bg": "#204030"}
    a = made({**PAROI, "signs": [board, {"text": "MAISON", "kind": "peint", "u": 4, "z": 3.2, "w": 2, "h": 0.4, "color": "#ffffff"}]}).arrays()
    white = a["P"][(a["M"] == "enseigne") & (a["T"].min(1) > 0.9)]
    assert len(white) and -white[..., 1].min() > 0.05
    o = win(5, 1, 1.2, 1.6, surround={"w": 0.15, "d": 0.04, "material": "gres_taille", "color": "#a58b7f", "crown": "fronton_triangle"})
    f = {**PAROI, "openings": [o], "signs": [{"text": "A", "kind": "lettres", "u": 4.7, "z": 2.85, "w": 0.6, "h": 0.3}]}
    m = made(f).arrays()
    assert -m["P"][m["M"] == "enseigne"][..., 1].min() > 0.17


@pytest.mark.parametrize("side", ("gauche", "droite"))
def test_encorbellement_ouvert(side):
    """Rue du Brochet : sous l'étage en surplomb d'une façade d'angle, la façade voisine ne descend plus en joue pleine."""
    wall = {"material": "enduit_lisse", "color": "#c9c1b0"}
    g = {**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 7, "wall": wall, "setback": 0.8, "encorbellement": [{"z": 3, "saillie": 0.8, "abouts": False, "consoles": True, "ouvert": [side]}]}
    f = {**BASE, "a": [0, 8] if side == "gauche" else [6, 0], "b": [0, 0] if side == "gauche" else [6, 8], "z0": 0, "z1": 7, "wall": wall, "openings": [win(4, 1, 1, 1.4), win(4, 4, 1, 1.4)]}
    m = Mesh()
    K.build_all(m, [f, g], 0)
    P = m.arrays()["P"]
    x = 0.0 if side == "gauche" else 6.0
    here = lambda y, z: any(np.ptp(t[:, 0]) < 0.05 and abs(t[0, 0] - x) < 0.05 and Polygon(t[:, 1:]).buffer(1e-6).contains(Point(y, z)) for t in P)  # noqa: E731
    assert not here(0.4, 1.5) and here(1.0, 1.5) and here(0.4, 4.5) and here(6.5, 1.5)
    glass = m.arrays()["P"][m.arrays()["M"] == "verre"]
    assert abs(glass[..., 1].mean() - 4) < 0.05  # la fenêtre du bas n'a pas glissé


def test_encorbellement_ouvert_en_biais():
    """Angle de 80 ou 100 degrés, murs usés : le mur en recul rejoint exactement la façade voisine, sans fente."""
    wall = {"material": "enduit_ancien", "color": "#c9c1b0"}
    for deg in (80, 100):
        v = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))]) * 8
        g = {**BASE, "a": [0, 0], "b": [6, 0], "z0": 0, "z1": 7, "wall": wall, "usure": 0.6, "setback": 0.8, "encorbellement": [{"z": 3, "saillie": 0.8, "abouts": False, "ouvert": ["gauche"]}]}
        f = {**BASE, "a": v.tolist(), "b": [0, 0], "z0": 0, "z1": 7, "wall": wall, "usure": 0.6}
        m = Mesh()
        K.build_all(m, [f, g], 0)
        P = m.arrays()["P"].reshape(-1, 3)
        P = P[(P[:, 2] > 0.5) & (P[:, 2] < 2.7)]
        corner = np.array([0.8 / math.tan(math.radians(deg)), 0.8])
        n = np.hypot(*(P[:, :2] - corner).T)
        assert (n < 0.012).sum() > 6  # les deux murs ont des sommets à l'angle
        behind = P[np.abs(P[:, 1] - 0.8) < 0.012]  # mur en recul : rien au-delà de l'angle
        assert behind[:, 0].min() > corner[0] - 0.03


def test_bouts_d_un_mur_use():
    """Le bombement s'annule aux deux bouts, même libres : pas de jour entre la façade et le pignon ou la maison voisine."""
    m = made({**PAROI, "wall": {"material": "enduit_ancien", "color": "#cccccc"}, "usure": 0.8})
    P = m.arrays()["P"].reshape(-1, 3)
    end = P[(P[:, 0] < 0.004) | (P[:, 0] > 11.996)]
    assert len(end) > 8 and np.abs(end[:, 1]).max() < 0.003 and P[:, 1].min() < -0.01


@pytest.mark.parametrize("sol, clean", ((0, True), (1.7, False), (2.6, False), (None, False)))
def test_pied_propre_loin_du_sol(sol, clean):
    """Un étage au-dessus du pied du bâtiment, le bas du mur reste aussi clair que son milieu ; l'égout sali reste. À 1,30 m, c'est une cour ou un quai : rien ne change."""
    f = {**BASE, "a": [0, 0], "b": [8, 0], "z0": 3, "z1": 10, "usure": 0.45, "wall": {"material": "enduit_ancien", "color": "#d8cdb8"}, "openings": [win(4, 5.5, 1, 1.5)]}
    m = Mesh()
    m.etat = {"bati": m.bati, "zinc": "#888888", "actuel": True, "sol": sol}
    K.build_all(m, [f], 0)
    a = m.arrays()
    wall = np.char.startswith(a["M"].astype(str), "enduit") & (np.abs(a["N"].reshape(-1, 3, 3)[:, 0, 1]) > 0.9)
    z, t = a["P"][wall][..., 2].reshape(-1), a["C"][wall].reshape(-1, 3).mean(1)
    at = lambda p, q: t[(z > p) & (z < q)].mean()  # noqa: E731
    assert (at(3.02, 3.35) > at(4.2, 5.2) - 0.05) == clean
    assert at(9.8, 10) < at(7.5, 9)  # sous l'égout


@pytest.mark.parametrize("extra", ({}, {"nez": "boudin"}, {"nez": "cavet"}, {"plan": [[3, 0], [3, 1], [6, 1], [6, 0]]}, {"plan": [[3, 0], [3.2, 0.7], [4.5, 1.1], [5.8, 0.7], [6, 0]], "courbe": True}))
def test_dalle_endroit(extra):
    """Le dessus d'un balcon regarde le ciel, sa sous-face le sol : le site ne montre pas les faces vues de dos."""
    for lod in (0, 1):
        a = made({**PAROI, "balconies": [{"u": 3, "z": 3, "w": 3, "d": 1, "slab": "gres_taille", "rail": "barreaux", **extra}]}, lod).arrays()
        P = a["P"][a["M"] == "gres_taille"]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2] / 2
        out = P[..., 1].min(1) < -0.4
        top = (np.abs(P[..., 2] - 3) < 0.004).all(1) & out
        low = (P[..., 2] < 2.93).all(1) & (P[..., 2] > 2.7).all(1) & out
        assert n[top].sum() > 1.5 and n[top].min() > -1e-6, lod
        assert n[low].sum() < -1.2, lod


def test_lettres_larges():
    """`etire` remplit la largeur de l'enseigne, `espace` écarte les lettres sans les déformer."""
    wide = lambda **k: np.ptp((lambda a: a["P"][a["M"] == "enseigne"][..., 0])(made({**PAROI, "signs": [{"text": "BAINS", "kind": "peint", "u": 3, "z": 3, "w": 5, "h": 0.4, **k}]}).arrays()))  # noqa: E731
    assert wide() < 2 and wide(etire=True) > 4.4 and 1.4 * wide() < wide(espace=True) < 4


@pytest.mark.parametrize("extra", ({"bands": [{"u": 0.2, "w": 0.6, "z": 1.5, "h": 0.2, "d": 0.05}]}, {"extras": [{"kind": "refends", "u": 0.2, "z": 0.5, "w": 0.6, "h": 4, "d": 0.05}]}))
def test_bandeau_court(extra):
    """Un bandeau partiel ou des refends s'arrêtent à leur largeur, même avec des baies plus loin à la même hauteur."""
    f = {**PAROI, "openings": [win(3, 1, 1, 1.6), win(6, 1, 1, 1.6)]}
    n = made(f).ntris
    P = made({**f, **extra}).arrays()["P"]
    proud = (P[..., 1].min(1) < -0.012) & (P[..., 0].max(1) < 2.3)
    assert len(P) > n and 0.7 < P[proud][..., 0].max() < 0.86
    strip = (P[..., 0].min(1) < 0.3) & (P[..., 1].min(1) < -0.012)
    assert P[strip][..., 0].max() < 0.86


def test_murs_alignes():
    """Deux façades dans le même plan, séparées de 5 cm : pas de fente noire entre elles."""
    m = Mesh()
    K.build_all(m, [{**PAROI, "b": [5, 0]}, {**PAROI, "a": [5.05, 0]}], 0)
    P = m.arrays()["P"]
    wall = P[np.abs(P[..., 1]).max(1) < 0.002]
    assert abs(np.unique(wall[..., 0][(wall[..., 0] > 4.9) & (wall[..., 0] < 5.2)]) - 5.05).max() < 1e-6


def test_balustres_de_loin():
    """Niveau 1 : autant de balustres de pierre que de près, quatre pans chacun, même part de vide."""
    seen = []
    for lod in (0, 1):
        m = Mesh()
        ornament.rail_panel(ornament.Local(m, (0, 0, 0), (1, 0, 0), (0, -1, 0), lod), 5.0, 1.0, "pierre", None)
        P = m.arrays()["P"]
        P = P[(P[..., 2].min(1) > 0.09) & (P[..., 2].max(1) < 0.88) & (np.ptp(P[..., 0], 1) < 0.2)]  # sans socle ni main courante
        c = np.sort(P[(P[..., 2].min(1) < 0.55) & (P[..., 2].max(1) > 0.55)].mean(1)[:, 0])  # au col, où le vide est le plus grand
        first = P[P[..., 0].max(1) < 0.25]
        z = np.linspace(0.12, 0.85, 40)  # largeur moyenne du premier balustre, de face
        wide = [np.ptp([p + (q - p) * (h - a) / (b - a) for t in first for (p, a), (q, b) in (((t[i, 0], t[i, 2]), (t[i - 1, 0], t[i - 1, 2])) for i in range(3)) if (a - h) * (b - h) < 0]) for h in z]
        seen.append((1 + int((np.diff(c) > 0.08).sum()), len(P), np.mean(wide)))
    (n0, _, w0), (n1, t1, w1) = seen
    assert n0 == n1 > 20 and t1 == 8 * n1 and abs(w0 - w1) < 0.004, seen


def test_consoles_de_fer():
    """`console_forme: "fer"` : fer forgé sous la dalle, jamais plus bas que `console_h`, faces à l'endroit, plus simple au niveau 1."""
    b = {"u": 1, "z": 4, "w": 4, "d": 0.9, "slab": "gres_taille", "slab_color": "#8f7a70", "rail": "barreaux", "consoles": 3}
    f = {**PAROI, "balconies": [{**b, "console_forme": "fer", "console_h": 0.7}]}
    sans, fer = made({**PAROI, "balconies": [{**b, "consoles": False}]}), made(f)
    n = fer.ntris - sans.ntris
    assert 300 < n < 2400
    P, M = fer.arrays()["P"], fer.arrays()["M"]
    iron = P[M == "fer_forge"] if M.dtype.kind in "UO" else P
    low = iron[iron[..., 2] < 3.99]
    assert low[..., 2].min() > 4 - 0.7 - 0.25
    assert seen_from_behind(fer, [(-1, -4, 2.2), (3, -4, 1.7), (7, -4, 2.2)]) < 0.005
    assert 0 < made(f, 1).ntris - made({**PAROI, "balconies": [{**b, "consoles": False}]}, 1).ntris < 200


def test_balustres_tournes():
    """Rail `tourne` : diamètre et pas suivent `balustre`, bois et non pierre, allègement au niveau 1, longue galerie simplifiée."""
    def rail(w, lod=0, **k):
        b = {"u": 0.5, "z": 3, "w": w, "d": 1.4, "slab": "bois_peint", "slab_color": "#8b7f70", "consoles": False, "sides": [], "rail_h": 0.9, "rail_color": "#a79b8a", **k}
        f = {**PAROI, "b": [w + 1.0, 0.0], "balconies": [b]}
        return made(f, lod), made({**f, "balconies": [{**b, "rail": "barre_appui"}]}, lod)
    m, nu = rail(3.0, rail="tourne")
    fin = m.ntris - nu.ntris
    assert 1500 < fin < 5500
    serre, _ = rail(3.0, rail="tourne", balustre={"d": 0.078, "pas": 0.1})
    assert serre.ntris > m.ntris + 0.3 * fin
    gros, _ = rail(3.0, rail="tourne", balustre={"d": 0.16, "pas": 0.15})

    def depth(q):  # épaisseur des fûts, entre la lisse et la main courante
        P = q.arrays()["P"]
        P = P[(P[..., 2] > 3.1).all(1) & (P[..., 2] < 3.75).all(1) & (P[..., 1] < -0.5).all(1)]
        return np.ptp(P[..., 1])
    assert depth(m) == pytest.approx(0.078, abs=0.012) and depth(gros) == pytest.approx(0.16, abs=0.024)
    long, base = rail(12.0, rail="tourne")
    assert (long.ntris - base.ntris) / 12 < 0.75 * fin / 3
    loin, sans = rail(12.0, 1, rail="tourne")
    assert 0 < loin.ntris - sans.ntris < 12 / 0.15 * 9 + 60
    assert seen_from_behind(m, [(-1, -5, 4), (2, -5, 3.5), (5, -5, 4)]) < 0.005


@pytest.mark.parametrize("head", ("droit", "plein_cintre"))
def test_abat_son(head):
    """Baie aveugle à lames fixes : noir derrière, lames prises dans la baie même cintrée, à l'endroit vues de la rue."""
    o = {"t": "aveugle", "u": 4, "z": 3, "w": 0.9, "h": 1.8, "guard_color": "#6f6253", **({"head": head} if head != "droit" else {})}
    nu, m = made({**PAROI, "openings": [o]}), made({**PAROI, "openings": [{**o, "guard": "abat_son"}]})
    assert 40 < m.ntris - nu.ntris < 500
    P = m.arrays()["P"][m.arrays()["M"] == "bois_peint"]
    assert P[..., 0].min() > 3.54 and P[..., 0].max() < 4.46 and P[..., 2].max() < 4.801 and P[..., 1].min() > 0
    if head == "plein_cintre":  # les lames du haut sont plus courtes
        assert np.ptp(P[P[..., 2] > 4.6][:, 0]) < 0.75
    assert seen_from_behind(m, STREET) < 0.01
    assert made({**PAROI, "openings": [{**o, "guard": "abat_son"}]}, 1).ntris < m.ntris


def test_tourelle_usee(monkeypatch):
    """Petite tourelle à pans de bois usée : ses arêtes tenues par un poteau ne sont pas recoupées."""
    r = 1.6
    C = [(r * math.cos(k * math.pi / 4), r * math.sin(k * math.pi / 4)) for k in range(8)]
    L = math.dist(C[0], C[1])
    bois = {"color": "#6b5a49", "members": [[0.06, 0, 0.06, 6, 0.12], [L - 0.06, 0, L - 0.06, 6, 0.12], [0, 3, L, 3, 0.14]]}
    F = [{**BASE, "a": C[k], "b": C[(k + 1) % 8], "z0": 0, "z1": 6, "wall": {"material": "enduit_ancien", "color": "#cccccc"}, "timber": bois} for k in range(8)]

    def n(us):
        m = Mesh()
        K.build_all(m, [{**f, "usure": us} for f in F], 0)
        return m.ntris
    vif = n(0.6)
    assert vif < 3 * n(0)
    monkeypatch.setattr(K, "braced", lambda *a: False)
    assert vif < 0.6 * n(0.6)


def test_vantail_absent():
    """Trumeau étroit : le vantail absent d'une baie laisse toute la place à celui de la voisine, qui garde sa largeur."""
    def leaf(angles):
        s = {"kind": "battants_persiennes", "color": "#446677"}
        m = made({**PAROI, "openings": [win(4, 1, 1.0, 1.5, shutters={**s, "angles": angles}), win(5.7, 1, 1.0, 1.5, shutters={**s, "angles": [178, 178]})]}).arrays()
        P = m["P"][(m["M"] == "bois_peint")]
        P = P[(P[..., 0] > 4.51).all(1) & (P[..., 0] < 5.25).all(1) & (P[..., 1] < -0.015).all(1)]
        return np.ptp(P[..., 0])
    assert 0.46 < leaf([178, None]) < 0.53  # un seul vantail, entier
    assert leaf([178, 178]) > 0.6  # deux vantaux rétrécis, côte à côte
    a = made({**PAROI, "openings": [win(4, 1, 1.0, 1.5, guard="barreaux")]}).arrays()
    b = made({**PAROI, "openings": [win(4, 1, 1.0, 1.5, guard="barreaux", guard_h=0.6)]}).arrays()
    top = lambda m: m["P"][m["M"] == "fer_forge"][..., 2].max()  # noqa: E731
    assert top(a) > 2.3 and 1.5 < top(b) < 1.75


def test_crossettes_et_volets_replies():
    """Oreilles de pierre sur un mur enduit ; volets rangés dans l'embrasure même quand le trumeau est large."""
    s = {"w": 0.2, "d": 0.03, "material": "gres_taille", "color": "#a08c7c"}
    wide = lambda **k: np.ptp((lambda a: a["P"][a["M"] == "gres_taille"])(made({**PAROI, "openings": [win(4, 1, 1.0, 1.6, surround={**s, **k})]}).arrays())[..., 0])  # noqa: E731
    assert wide(crossettes=True) == pytest.approx(wide() + 0.26, abs=0.02)
    v = {"kind": "battants_pleins", "color": "#446677"}

    def span(**k):
        a = made({**PAROI, "openings": [win(4, 1, 1.0, 1.6, shutters={**v, **k})]}).arrays()
        P = a["P"][a["M"] == "bois_peint"]
        return np.ptp(P[(P[..., 2] > 1.2).all(1)][..., 0])  # sans l'appui
    assert span() > 1.8 and span(replies=True) < 1.05


def test_devanture_sans_faces_confondues():
    """Porte prise dans une devanture à imposte : montants et traverse ne sont pas dans le même plan."""
    o = {"t": "vitrine", "u": 4, "z": 0.3, "w": 3.4, "h": 2.7, "sash": {"cols": 3, "transom": 0.3, "color": "#8a4a35"}, "porte": {"u": 2.9, "w": 0.9, "h": 2.1}}
    a = made({**PAROI, "openings": [o]}).arrays()
    P = a["P"][a["M"] == "bois_peint"]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    k = (np.ptp(P[..., 1], axis=1) < 1e-5) & (n[:, 1] < -1e-6)  # faces tournées vers la rue
    faces = [(p[0, 1], Polygon(p[:, [0, 2]])) for p in P[k]]
    for i, (d, p) in enumerate(faces):
        for e, q in faces[i + 1:]:
            assert abs(d - e) > 0.004 or p.intersection(q).area < 2e-5


def test_marches_depuis_la_rue(monkeypatch):
    """Les marches se comptent depuis la rue de l'époque, 0,6 m devant la porte, et non depuis le pied de façade de la fiche."""
    from krut import terrain
    asked = []
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: (asked.extend(np.asarray(xy).tolist()), np.full(len(xy), 3.0 if epoch == "1932" else np.nan))[1])

    def steps(z0, epoch, **k):
        m = Mesh()
        m.epoch = epoch
        K.build_all(m, [{**PAROI, "z0": z0, "z1": 9, "openings": [{"t": "porte", "u": 4, "z": 3.34, "w": 1, "h": 2.1}], **k}], 0)
        a = m.arrays()
        P = a["P"][a["M"] == "gres_taille"]
        return P[np.lexsort(P.reshape(len(P), -1).T)]
    juste, bas = steps(3.0, "1932"), steps(2.8, "1932")
    assert len(juste) and juste.shape == bas.shape and np.allclose(juste, bas)
    assert abs(juste[..., 2].min() - 2.88) < 1e-3  # la première marche descend 12 cm sous la rue
    assert np.allclose(asked[0], (4, -0.6))
    assert np.allclose(steps(2.8, "1895"), steps(2.8, None)) and len(steps(2.8, None)) > len(bas)  # sol inconnu : le pied de la façade
    asked.clear()
    steps(2.8, "1932", arrondi=2.0)
    assert not np.allclose(asked[0], (4, -0.6), atol=0.2)  # mur courbe : le point est pris devant l'arc


def test_drapeau_droit():
    """`w` est la saillie vers la rue, `e` l'épaisseur ; les crochets tiennent la plaque par le haut, sans potence."""
    def box(**k):
        spec = {**PAROI, "signs": [{"kind": "drapeau", "text": "", "u": 3, "z": 3, "w": 0.6, "h": 0.4, "bg": "#22303a", **k}]}
        P = made(spec).arrays()["P"]
        P = P[(P[..., 1] < -0.05).all(1) & (P[..., 2] > 2.9).all(1)]
        return np.ptp(P, axis=(0, 1)), P[..., 2].max()
    for e in (0.03, 0.12):
        size, _ = box(e=e, attache="crochets")
        assert size[0] == pytest.approx(e, abs=0.02) and size[1] == pytest.approx(0.6, abs=0.12)
    tops = {k: box(**({"attache": k} if k else {}))[1] for k in (None, "bras", "crochets")}
    assert tops["bras"] < 3.42 < tops["crochets"] < 3.6 and tops[None] > 3.42


def test_verre_depoli():
    """Garde-corps dépoli : panneau opaque de la teinte demandée, devant des volets fermés."""
    shut = {"kind": "battants_persiennes", "color": "#eeece4", "open": 0}

    def pane(kind, **k):
        a = made({**PAROI, "openings": [win(4, 3.5, 1.0, 1.8, guard=kind, guard_color="#a59db8", surround={"w": 0.1, "d": 0.07}, **k)]}).arrays()
        P = a["P"][a["M"] == "enseigne"]
        return -P[..., 1].min() if len(P) else None, -a["P"][a["M"] == "bois_peint"][..., 1].min()
    assert pane("verre")[0] is None
    d, _ = pane("verre_depoli")
    e, wood = pane("verre_depoli", shutters=shut)
    assert e > d + 0.05 and e > wood  # vissé au tableau, il passe devant les lames
    b = made({**PAROI, "balconies": [{"u": 3, "z": 3, "w": 2, "d": 0.9, "slab": "beton", "rail": "verre_depoli"}]}).arrays()
    assert (b["M"] == "enseigne").any() and not (b["M"] == "verre").any()


def test_baies_laterales_d_un_oriel():
    """Une fenêtre par côté, sur un côté droit comme sur un côté en biais qui passe derrière le nu du mur."""
    side = [{"kind": "fenetre_laterale", "u": u, "z": 3.8, "w": 0.4, "h": 1.5} for u in (1.0, 4.0)]

    def glass(x, **k):
        a = made({**PAROI, "openings": [win(2.5, 3.8, 1.0, 1.5)], "oriel": [{"u": 1.0, "z": 3.0, "w": 3.0, "h": 3.0, "d": 0.95, **k}], "extras": x}).arrays()
        P = a["P"][a["M"] == "verre"]
        return len(P[P[..., 0].mean(1) < 1.7]), len(P[P[..., 0].mean(1) > 3.3])
    for k in ({"shape": "rectangle"}, {"plan": [[0.4, -0.44], [1.0, 0.95], [4.0, 0.95], [4.6, -0.44]]}):
        both, left = glass(side, **k), glass(side[:1], **k)
        assert glass([], **k) == (0, 0) and both[0] == both[1] == left[0] > 0 and left[1] == 0


def test_degres_sans_marches_en_double(monkeypatch):
    """`degres` relevé devant une porte remplace les marches posées d'office."""
    from krut import terrain
    monkeypatch.setattr(terrain, "soil", lambda epoch, xy: np.full(len(xy), 3.0))

    def steps(x):
        m = Mesh()
        m.epoch = "2026"
        K.build_all(m, [{**PAROI, "z0": 3.0, "z1": 9, "openings": [{"t": "porte", "u": 4, "z": 3.34, "w": 1, "h": 2.1}], "extras": x}], 0)
        a = m.arrays()
        P = a["P"][a["M"] == "gres_taille"]
        return len({round(float(p[0, 2]), 3) for p in P if np.ptp(p[:, 2]) < 1e-5 and 3.02 < p[0, 2] < 3.35 and p[:, 1].min() < -0.15})
    x = {"u": 4, "z": 3.0, "w": 1.6, "h": 0.34}
    assert steps([{"kind": "degres", **x}]) == steps([{"kind": "marches", **x}]) <= steps([])


def test_seuil_de_pierre():
    """Seuil bas : pierre du soubassement ou grès, jamais la teinte claire de l'encadrement, au nu des montants ; rien avec `marches: false`."""
    door = {"t": "porte", "u": 4, "z": 0.18, "w": 1, "h": 2.1, "surround": {"w": 0.15, "d": 0.03, "material": "enduit_lisse", "color": "#f2eee4"}}

    def foot(zones=(), **k):
        a = made({**PAROI, "zones": list(zones), "openings": [{**door, "door": k}]}).arrays()
        i = (a["P"][..., 2] < 0.181).all(1) & (abs(a["P"][..., 0] - 4) < 0.7).all(1) & np.isin(a["M"], ("gres_taille", "enduit_lisse")) & (a["P"][..., 2].min(1) > -0.06)
        return a["M"][i], a["T"][i].reshape(i.sum(), -1)[:, :3], -a["P"][i][..., 1].min() if i.any() else 0
    m, t, d = foot()
    assert set(m) == {"gres_taille"} and t.mean(1).max() < 0.65 and d < 0.035
    _, t, _ = foot([{"z": 0, "h": 0.9, "material": "gres_taille", "color": "#604038"}])
    assert np.allclose(t / t[0], 1, atol=0.02) and t.mean() < 0.3
    assert len(foot(marches=False)[0]) < len(m)


def test_volets_a_cote_de_l_encadrement():
    """Rabattus, ils laissent voir l'encadrement ; un trumeau étroit ou le bout du mur les amincit, sans qu'ils en sortent."""
    s = {"w": 0.16, "d": 0.03, "material": "gres_taille", "color": "#a08c7c"}
    v = {"kind": "battants_persiennes", "color": "#445544", "angles": [180, 180]}

    def bois(*u):
        a = made({**PAROI, "openings": [win(x, 3, 1.0, 1.6, surround=s, shutters=v, sash={"leaves": 2, "material": "pvc"}) for x in u]}).arrays()
        p = a["P"][a["M"] == "bois_peint"]
        return p[(p[..., 1] < -0.03).all(1)][..., 0]  # devant l'encadrement
    x = bois(4.0)
    assert not ((x > 3.345) & (x < 4.655)).any() and x.min() > 2.8 and x.max() < 5.2
    x = bois(1.1)
    assert x.min() > -0.005  # 60 cm de mur à gauche
    x = bois(3.0, 4.6)
    assert ((x > 3.5) & (x < 3.8)).any() and ((x > 3.8) & (x < 4.1)).any() and not ((x.min(1) < 3.799) & (x.max(1) > 3.801)).any()  # chacun sa moitié du trumeau


def test_poteau_entre_porte_et_vitrine():
    """Trois centimètres de mur entre une porte et une vitrine : un poteau de la devanture. Un vrai trumeau reste un mur."""
    def devant(gap):
        f = {**PAROI, "openings": [{"t": "porte", "u": 2, "z": 0.1, "w": 1, "h": 2.4}, {"t": "vitrine", "u": 3.5 + gap, "z": 0.1, "w": 2, "h": 2.4, "sash": {"color": "#204030", "material": "bois"}}]}
        a = made(f).arrays()
        p = a["P"]
        k = (abs(p[..., 0] - 2.5 - gap / 2) < gap / 2 + 0.004).all(1) & (p[..., 2] > 0.09).all(1) & (p[..., 2] < 2.51).all(1) & (p[..., 1] < -0.011).all(1)
        return set(a["M"][k])
    assert devant(0.03) == {"bois_peint"} and not devant(0.3)
