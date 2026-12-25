"""Ramène l'état actuel d'un bâtiment à une époque ancienne, quand aucun état propre à l'époque n'est modélisé.

Retire ce qui n'existait pas, remplace le reste par l'usage courant du moment. C'est une supposition :
la certitude tombe à 2 au plus. Un état modélisé d'après une source n'est jamais modifié.
"""
import colorsys
import copy
import math
import zlib

# Équipements récents, avec l'année à partir de laquelle ils sont plausibles.
RECENT = {k: 2000 for k in """interphone boite_interphone coffret coffret_technique film_vague panneau_menu ardoise_menu porte_menu
panneau_interdit panneau_rond elephant_decor guirlande_lumineuse motif_vitrine volet_coulissant garde_corps_terrasse potelets
soleil_peint pot_mural drapeau_enseigne grille_ventilation ventilation climatisation""".split()}
RECENT.update(projecteur=1960, store_banne=1920, auvent_toile=1920, chassis_toit=1960, jardiniere=1950)

# Teintes de chaux et d'ocre courantes ; les façades vives d'aujourd'hui sont récentes.
LIME = ["#d9ceb4", "#cfc2a6", "#d6c9b8", "#c9bda8", "#d8cfc0", "#cdb99a", "#c4b8a4", "#d3c3a2"]
# Enduits des maisons sans fiche, avant 1970. Les photos anciennes calées donnent l'écart de clarté d'une maison à sa voisine
# (0,48 en log2 dans une même rue, soit 0,35 une fois ôté le contraste des tirages) ; les nuances, elles, sont supposées.
PLASTER = """dcd6c8 d9ceb4 d6c9b8 d8c79c d3c3a2 cdb483 c2a672 cfb09c c39c86 c9bda8 c4b8a4 c8c3b6 b9baa6 b5ada0 a39c90 b09a7c 9c9082""".split()
JOINERY = ["#d8d2c2", "#7d6a52", "#8a8674", "#5e6a5c", "#c9c1ae"]
SHUTTER = ["#5f6e60", "#6d6a58", "#7a5f49", "#8a8f86", "#4f5d56"]


def pick(seq, *key):
    return seq[zlib.crc32("|".join(map(str, key)).encode()) % len(seq)]


def plaster(bid):
    """Teinte d'enduit supposée d'une maison sans fiche à une époque ancienne : la même à toutes, puisque rien ne la date."""
    return "#" + pick(PLASTER, bid, "enduit")


def back(state, bid):
    """Enduit supposé des murs qu'une fiche ne décrit pas (cours, pignons) : celui de ses façades s'il est de chaux ou d'ocre, sinon une teinte courante."""
    size = {}
    for f in state.get("facades", []):
        w = f["wall"]
        if w["material"].startswith("enduit") and not vivid(w["color"]):
            size[w["color"]] = size.get(w["color"], 0) + math.dist(f["a"][:2], f["b"][:2]) * (f["z1"] - f["z0"])
    if not size:
        return plaster(bid)
    c = max(size, key=size.get)
    rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    m = 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]
    # Côté cour, l'enduit est repeint moins souvent : même clarté, moitié moins de couleur au-delà du beige courant.
    return "#%02x%02x%02x" % tuple(min(255, round(0.5 * v + 0.5 * m * k)) for v, k in zip(rgb, (1.05, 1.0, 0.86)))


def vivid(c):
    """Vrai si la teinte sort de la gamme des chaux et des ocres."""
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, sat, _ = colorsys.rgb_to_hsv(r, g, b)
    return sat > 0.42 or (sat > 0.12 and not 0.03 < h < 0.17)


def opening(o, year, bid, built):
    s = o.get("sash")
    if s and year < 1970:
        s["material"] = "bois"
        s["color"] = pick(JOINERY, bid, "menuiserie")
        if o["t"] in ("fenetre", "porte_fenetre") and s.get("rows", 1) < 2 and o["h"] > 0.9:
            # Le grand vitrage sans petits bois est rare avant les années 1950.
            s["leaves"] = max(2 if o["w"] > 0.7 else 1, s.get("leaves", 1))
            s["rows"] = 3 if o["h"] > 1.4 else 2
            s["cols"] = s.get("cols", 1)
    v = o.get("shutters")
    # Les volets roulants de bois sont courants dans les immeubles de la période allemande.
    if v and year < 1955 and v["kind"] in ("roulant", "store") and built < 1890:
        if o["t"] in ("fenetre", "porte_fenetre"):
            v.update(kind="battants_persiennes", open=1, color=pick(SHUTTER, bid, "volets"))
        else:
            o.pop("shutters")
    d = o.get("door")
    if d and year < 1955 and d.get("style") in ("moderne", "vitree", "pleine"):
        d.update(style="panneaux", color=pick(SHUTTER, bid, "porte"))
    if o["t"] == "garage" and year < 1925:
        o["t"] = "porte_cochere"
    if o.get("guard") == "verre" and year < 1990:
        o["guard"] = "barreaux"


def old_roof(spec, bid, year, built):
    """Toit d'avant 1970 : tuiles patinées ; faîtage un peu fléchi si la maison est vieille. Un réglage relevé l'emporte."""
    if year >= 1970:
        return spec
    h = zlib.crc32(f"{bid}|toit".encode()) % 1000 / 1000
    out = {"age": round(0.4 + 0.4 * h, 2)}
    if year < 1960:
        out["chassis"] = False  # les châssis de toit datent des combles aménagés
    if built < 1850:
        out["fleche"] = round(0.04 + 0.08 * h, 2)
    return {**out, **(spec or {})}


SUPPOSED_TILE = "#8d5f4a"  # tuile neuve posée par défaut sur les volumes sans photo : ce n'est pas un relevé


def old_state(state, bid, year):
    """État ancien modélisé : son toit prend l'âge qu'il avait, sauf si la fiche en donne déjà un d'après photo."""
    spec = state.get("roof") or {}
    if year >= 1970 or "age" in spec or state.get("ruin"):
        return state
    spec = {k: v for k, v in spec.items() if (k, v) != ("color", SUPPOSED_TILE)}
    built = state["from"] or 0
    roof = old_roof(spec, bid, year, built)
    if year - built < 40:  # couverture encore jeune à cette date
        roof["age"] = round(0.1 + 0.3 * (year - built) / 40, 2)
    return {**state, "roof": roof}


def age(state, bid, year):
    """Copie de l'état ramenée à l'année donnée."""
    s = copy.deepcopy(state)
    if year < 1970 and (r := s.get("roof")):  # la couleur relevée est celle des tuiles d'aujourd'hui
        for x in (r, r.get("brisis") or {}):
            if str(x.get("material", r.get("material", "tuile_plate"))).startswith("tuile"):
                x.pop("color", None)
    if roof := old_roof(s.get("roof"), bid, year, state["from"] or 0):
        s["roof"] = roof
    s["certainty"] = min(s["certainty"], 2)
    for f in s.get("facades", []):
        f["certainty"] = min(f["certainty"], 2)
        # Numéros et plaques gardés ; les enseignes d'aujourd'hui n'ont pas de sens avant.
        f["signs"] = [x for x in f.get("signs", []) if x.get("kind") == "plaque_rue"]
        f["extras"] = [x for x in f.get("extras", []) if year >= RECENT.get(x["kind"], 0)]
        for o in f.get("openings", []):
            opening(o, year, bid, state["from"] or 0)
        for b in f.get("balconies", []):
            if b.get("rail") in ("verre", "tole") and year < 1950:
                b["rail"], b["rail_color"] = "barreaux", "#2f3130"
        plaster = f["wall"]["material"].startswith("enduit")
        if year < 1970 and plaster:
            f["wall"]["material"] = "enduit_ancien"
            f.setdefault("usure", 0.45 if (state["from"] or 0) < 1870 else 0.25)
            if vivid(f["wall"]["color"]):
                f["wall"]["color"] = pick(LIME, bid, "mur")
            for z in f.get("zones", []):
                if z["material"].startswith("enduit") and z.get("color") and vivid(z["color"]):
                    z["color"] = f["wall"]["color"]
        if year < 1950 and f.get("timber"):
            # Les pans de bois étaient le plus souvent enduits (docs/recherche/pilote.md).
            f.pop("timber")
    return s
