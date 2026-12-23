"""Kit de façades : fiches types du quartier, trous, orientation, budgets."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))
from krut import facade as K  # noqa: E402
from krut import ornament, signs, windows  # noqa: E402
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
BUDGET = dict(brique_1905=15000, colombage=6000, maison_18e=11500, allemande_1895=18000, bloc_1958=8000, passage=12000, pignon=4000, redents=4000, recul=2500)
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


REAL = [(p.stem, f) for p in sorted((ROOT / "data" / "buildings").glob("*.json")) for st in json.loads(p.read_text())["states"] for f in st.get("facades", [])]


def test_fiches_reelles():
    for i, (k, f) in enumerate(REAL):
        a = made(f, 1).arrays()
        assert a is not None and np.isfinite(a["P"]).all(), (k, f.get("key"))
        if i % 16 == 0:
            a = made(f).arrays()
            assert np.isfinite(a["P"]).all() and np.isfinite(a["UV"]).all(), (k, f.get("key"))
