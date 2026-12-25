"""Bibliothèque de matières : téléchargement, modélisation, normalisation, écriture, contrôle.

    python pipeline/materials.py [clé ...]        fabrique les matières (toutes par défaut), puis data/materials.json
    python pipeline/materials.py --meta           réécrit seulement data/materials.json
    python pipeline/materials.py --web [clé ...]  produit web/public/textures/ (KTX2, jeu complet et jeu allégé)
    python pipeline/materials.py --check          contrôle les fichiers

Les réglages de chaque matière sont ici, sa fabrication dans blender/make_textures/. data/materials.json est produit
par ce programme : on ne le modifie pas à la main. Voir docs/MATIERES.md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))
OUT = ROOT / "assets" / "textures"
META = ROOT / "data" / "materials.json"
WEB = ROOT / "web" / "public" / "textures"
WORK = Path(os.environ.get("KRUT_MAT_WORK", "/home/user/krut-work/materials"))
MAITRES = WORK / "maitres"  # images de plus de 2048 px, pour le site : trop lourdes pour le dépôt, refaites par ce programme
DEPOT = 2048  # plus grande image rangée dans assets/textures/, lue par Blender
KTX = Path(os.environ.get("KRUT_KTX", WORK / "ktx" / "KTX-Software-4.4.2-Linux-x86_64"))

ImageFile.MAXBLOCK = 2**26  # JPEG optimisés de grande taille
MODELE = "Modélisé pour le projet"
# Pierres entières et sans joint de l'image, (x, y, largeur, hauteur) en mètres depuis le bas gauche : marches, seuils et colonnes y prennent leur grain.
BLOCS = {"gres_taille": [(1.80, 1.965, 0.83, 0.29), (1.58, 0.985, 0.80, 0.32), (1.97, 0.665, 0.78, 0.29)],
         "dalle_granit": [(1.962, 1.370, 1.039, 0.39), (2.936, 0.470, 0.943, 0.42), (2.176, 2.220, 0.928, 0.41)]}


def V(scale, value, hue=0.0, rough=0.0, hex=False):
    """Variation à grande échelle : taille du bruit (m), amplitude de clarté, de chaleur, de rugosité.

    hex : matière sans motif, dont le shader peut mélanger des copies décalées pour casser la répétition."""
    return dict(scale=scale, value=value, hue=hue, rough=rough, hex=hex)


def D(fn, fr, de, tint, variation, src=(), px=1024, demi=False, loin=False, **flags):
    """demi : normales à demi-définition et albédo plus compressé, pour les sols en grain fin dont l'image pèserait le double des autres.
    loin : toits et murs, que l'œil n'approche pas comme un sol. Normales à demi-définition ; au-delà de 1024 px, ORM au quart."""
    return dict(demi=demi, loin=loin, fn=fn, label=dict(fr=fr, de=de), tint=tint, variation=variation, src=src, px=px,
                flags={k: flags.get(k, False) for k in ("double_sided", "alpha", "transparent")}, kind=flags.get("kind", "standard"))


SCANS_PAVES = ["ph:cobblestone_floor_05", "ph:cobblestone_05", "ph:cobblestone_01", "ph:cobblestone_floor_07", "ph:cobblestone_floor_08", "ph:cobblestone_floor_04",
               "ph:mossy_cobblestone", "ph:gravel_floor_02", "acg:Moss001"]
SCANS_JOINTS = ["ph:rock_surface", "ph:gravel_floor_02", "acg:Moss001"]
DEFS = {
    "enduit_lisse": D("divers.enduit_lisse", "Enduit lisse", "Glattputz", "#ddd6c8", V(5.0, 0.05, 0.010, 0.03, True), ["ph:plastered_wall_04"]),
    "enduit_gratte": D("divers.enduit_gratte", "Crépi à grain gratté", "Kratzputz", "#d2c8b6", V(5.0, 0.06, 0.010, 0.02), ["ph:plastered_wall_04"], demi=True),
    "gravillon_lave": D("divers.gravillon_lave", "Gravillon lavé", "Waschbeton", "#a59b8c", V(4.0, 0.05, 0.010, 0.02), ["ph:concrete_wall_006"], demi=True),
    "enduit_ancien": D("divers.enduit_ancien", "Enduit ancien à la chaux", "Alter Kalkputz", "#d8c9ab", V(3.5, 0.08, 0.018, 0.04, True), ["ph:plastered_wall_03"], 2048, loin=True),
    "brique": D("murs.brique", "Brique", "Backstein", "#a4785c", V(3.0, 0.07, 0.015, 0.03), ["ph:rock_surface"], 2048, loin=True),
    "gres_taille": D("murs.gres_taille", "Grès des Vosges taillé", "Behauener Vogesensandstein", "#a37568", V(3.0, 0.07, 0.020, 0.03), ["ph:rock_surface", "ph:red_sandstone_pavement"], 2048),
    "gres_moellon": D("divers.gres_moellon", "Moellons de grès", "Bruchstein aus Sandstein", "#a88672", V(3.0, 0.08, 0.020, 0.03), ["ph:yellow_stone_wall"], loin=True),
    "pierre_claire": D("divers.pierre_claire", "Pierre de taille claire", "Heller Werkstein", "#c9bda6", V(4.0, 0.05, 0.012, 0.03), ["ph:sandstone_blocks_08"]),
    "beton": D("divers.beton", "Béton", "Beton", "#a5a29b", V(4.0, 0.07, 0.008, 0.04, True), ["ph:concrete_wall_006"]),
    "carrelage": D("murs.carrelage", "Carrelage émaillé", "Glasierte Fliesen", "#c9c4b4", V(2.5, 0.03, 0.004, 0.03)),
    "bardage_bois": D("divers.bardage_bois", "Bardage de bois", "Holzverschalung", "#8a6a4e", V(2.5, 0.08, 0.020, 0.04), ["ph:wooden_planks"]),
    "bois_colombage": D("divers.bois_colombage", "Bois de colombage", "Fachwerkholz", "#5a3a2c", V(1.5, 0.10, 0.015, 0.05), ["ph:rough_wood"], 2048, loin=True),
    "bois_peint": D("divers.bois_peint", "Bois peint", "Lackiertes Holz", "#8a9389", V(1.5, 0.04, 0.005, 0.05), ["acg:PaintedWood009A"]),
    "bois_brut": D("divers.bois_brut", "Bois brut", "Rohes Holz", "#96734f", V(1.5, 0.08, 0.020, 0.04), ["acg:PaintedWood007C"]),
    "metal_peint": D("divers.metal_peint", "Métal peint", "Lackiertes Metall", "#5d6669", V(1.5, 0.04, 0.004, 0.06)),
    "metal": D("divers.metal", "Métal brossé", "Gebürstetes Metall", "#b4b6b8", V(2.0, 0.03, 0.0, 0.06)),
    "fer_forge": D("divers.fer_forge", "Fer forgé", "Schmiedeeisen", "#2b2d2f", V(1.0, 0.08, 0.010, 0.06)),
    "zinc": D("toits.zinc", "Zinc à joints debout", "Stehfalz-Zinkblech", "#8f979c", V(4.0, 0.08, 0.006, 0.06)),
    "cuivre": D("divers.cuivre", "Cuivre patiné", "Patiniertes Kupfer", "#7a9c8a", V(2.5, 0.08, 0.030, 0.05), ["acg:Metal058C"]),
    "verre": D("divers.verre", "Verre", "Glas", "#dfe8e6", V(2.0, 0.0, 0.0, 0.02), (), 512, transparent=True, kind="verre"),
    "tuile_plate": D("toits.tuile_plate", "Tuile plate en écaille", "Biberschwanzziegel", "#80624f", V(5.0, 0.16, 0.035, 0.03), ["ph:rock_surface", "ph:grey_plaster_02"], 2048, loin=True),
    "tuile_mecanique": D("toits.tuile_mecanique", "Tuile mécanique", "Falzziegel", "#8f5a46", V(6.0, 0.11, 0.030, 0.03), ["ph:rock_surface", "ph:grey_plaster_02"], loin=True),
    "ardoise": D("toits.ardoise", "Ardoise", "Schiefer", "#5b6068", V(6.0, 0.09, 0.012, 0.06), ["ph:rock_surface"], loin=True),
    "bitume": D("toits.bitume", "Étanchéité bitumée", "Bitumenbahn", "#5e5e5c", V(5.0, 0.10, 0.008, 0.04), loin=True),
    "gravier": D("divers.gravier", "Gravier", "Kies", "#a39c8f", V(4.0, 0.09, 0.015, 0.02, True), ["ph:gravel_floor_02"]),
    "vegetal": D("divers.vegetal", "Toiture végétalisée", "Dachbegrünung", "#6b7044", V(3.0, 0.14, 0.060, 0.02, True), ["acg:Moss001"], loin=True),
    "bac_acier": D("toits.bac_acier", "Bac acier", "Trapezblech", "#7b8285", V(5.0, 0.05, 0.004, 0.05)),
    "pave_gres": D("paves.pave_gres", "Pavés de grès", "Sandsteinpflaster", "#797566", V(5.0, 0.10, 0.025, 0.05), SCANS_PAVES, 4096),
    "pave_gres_roule": D("paves.pave_gres_roule", "Pavés de grès roulés", "Befahrenes Sandsteinpflaster", "#837d74", V(6.0, 0.09, 0.015, 0.06), SCANS_PAVES, 4096),
    "pave_eventail": D("paves.pave_eventail", "Petits pavés en éventail", "Kleinpflaster im Segmentbogen", "#8f8a78", V(5.0, 0.08, 0.015, 0.05), SCANS_PAVES, 2048),
    "pave_beton": D("sols.pave_beton", "Pavés de béton", "Betonpflaster", "#9b968d", V(5.0, 0.09, 0.012, 0.03), SCANS_JOINTS, 2048),
    "pave_autobloquant": D("sols.pave_autobloquant", "Pavés de béton emboîtés", "Verbundpflaster", "#8b867d", V(5.0, 0.11, 0.015, 0.03), SCANS_JOINTS, 2048),
    "dalle_beton": D("sols.dalle_beton", "Grandes dalles de béton", "Große Betonplatten", "#a68f82", V(6.0, 0.09, 0.012, 0.03), SCANS_JOINTS, 2048),
    "dalle_granit": D("sols.dalle_granit", "Dalles de granit", "Granitplatten", "#9c9a96", V(5.0, 0.09, 0.010, 0.05), SCANS_JOINTS, 2048),
    "bordure_granit": D("sols.bordure_granit", "Bordure de granit", "Granitbordstein", "#a3a09b", V(4.0, 0.10, 0.010, 0.04), SCANS_JOINTS, 2048),
    "asphalte": D("sols.asphalte", "Asphalte", "Asphalt", "#656564", V(9.0, 0.12, 0.010, 0.05, True), px=2048),
    "terre": D("sols.terre", "Terre battue", "Erdboden", "#7d6a52", V(5.0, 0.14, 0.030, 0.02, True), ["ph:park_dirt"], 2048),
    "terre_herbe": D("jardins.terre_herbe", "Terre battue et herbe rase", "Erdboden mit kurzem Gras", "#746d56", V(4.0, 0.12, 0.035, 0.02, True), ["ph:park_dirt", "acg:Grass004", "acg:Foliage007"], 2048, demi=True),
    "potager": D("jardins.potager", "Potager en rangs", "Gemüsebeet in Reihen", "#5b583f", V(4.0, 0.10, 0.030, 0.02), ["ph:park_dirt", "acg:LeafSet016", "acg:LeafSet024", "acg:LeafSet025", "acg:Foliage008"], 2048, demi=True),
    "herbe": D("jardins.herbe", "Pré, herbe non tondue", "Wiese, ungemähtes Gras", "#716f4b", V(7.0, 0.32, 0.080, 0.02, True),
               ["acg:Grass004", "ph:withered_grass", "ph:sparse_grass", "acg:Foliage001", "acg:Foliage006", "acg:Foliage007", "acg:LeafSet022", "acg:LeafSet026"], 2048, demi=True),
    "eau": D("divers.eau", "Eau", "Wasser", "#3f4a3c", V(14.0, 0.08, 0.010, 0.03), kind="eau"),
    "ecorce": D("divers.ecorce", "Écorce", "Rinde", "#6e6154", V(1.5, 0.10, 0.025, 0.02), ["ph:bark_willow_02"]),
    "feuillage": D("feuillage.feuillage", "Feuillage", "Laub", "#5b6d34", V(3.0, 0.16, 0.070, 0.04),
                   ["acg:LeafSet010", "acg:LeafSet013", "acg:LeafSet014", "acg:LeafSet023"], 1024, double_sided=True, alpha=True, kind="feuillage"),
    "tissu": D("divers.tissu", "Toile de store", "Markisenstoff", "#a5402f", V(2.0, 0.06, 0.012, 0.02), ["ph:rough_linen"], 1024, double_sided=True),
    "enseigne": D("divers.enseigne", "Panneau d'enseigne", "Schildtafel", "#efe9dc", V(2.0, 0.03, 0.004, 0.05), (), 512),
    # Époques passées, d'après les photos d'archives.
    "enduit_vieux": D("anciens.enduit_vieux", "Vieil enduit taché et repris", "Alter, geflickter Kalkputz", "#bdb4a2", V(3.5, 0.12, 0.020, 0.04), ["ph:rough_plaster_broken", "ph:grey_plaster_02"], 2048, loin=True),
    "enduit_tombe": D("anciens.enduit_tombe", "Enduit tombé sur moellons", "Abgefallener Putz auf Bruchstein", "#a89e8e", V(3.5, 0.10, 0.020, 0.03), ["ph:rough_plaster_broken", "ph:grey_plaster_02", "ph:yellow_stone_wall"]),
    "enduit_torchis": D("anciens.enduit_torchis", "Enduit tombé sur torchis", "Abgefallener Putz auf Lehmgefach", "#a4978a", V(3.0, 0.10, 0.020, 0.03), ["ph:rough_plaster_broken", "ph:grey_plaster_02"]),
    "torchis": D("anciens.torchis", "Torchis", "Lehmgefach", "#8f7354", V(3.0, 0.10, 0.020, 0.03), loin=True),
    "brique_ancienne": D("anciens.brique_ancienne", "Brique ancienne encrassée", "Alter, verschmutzter Backstein", "#72665c", V(3.0, 0.14, 0.030, 0.03), ["ph:worn_brick_wall"], 2048, loin=True),
    "planche_noircie": D("anciens.planche_noircie", "Planches de pignon noircies", "Geschwärzte Giebelbretter", "#4a4038", V(2.0, 0.12, 0.015, 0.04), ["ph:weathered_planks"]),
    "tuile_ancienne": D("toits.tuile_ancienne", "Vieille tuile en écaille", "Alter Biberschwanzziegel", "#6a5a4e", V(5.0, 0.18, 0.040, 0.03), ["ph:rock_surface", "ph:grey_plaster_02"], 2048, loin=True),
    "bois_ecaille": D("anciens.bois_ecaille", "Bois à peinture écaillée", "Holz mit abblätternder Farbe", "#6d675b", V(1.5, 0.08, 0.012, 0.05), ["ph:wood_peeling_paint_weathered"]),
    "dalle_usee": D("sols.dalle_usee", "Dalles de trottoir usées", "Abgetretene Gehwegplatten", "#94897c", V(4.0, 0.12, 0.018, 0.05), SCANS_JOINTS, 2048),
}
ATLAS = {"tilleul": [0, 0, 0.5, 0.5], "platane": [0.5, 0, 1, 0.5], "marronnier": [0, 0.5, 0.5, 1], "saule": [0.5, 0.5, 1, 1]}


# --- normalisation et écriture -------------------------------------------------------------------

def normalise(A, alpha=None):
    """Albédo linéaire ramené à une moyenne de 0,5 par canal, hautes lumières adoucies plutôt qu'écrêtées."""
    w = np.ones(A.shape[:2], "f4") if alpha is None else (alpha > 0.5).astype("f4")
    s = w.sum()
    A = np.maximum(A, 0) * (0.5 / np.maximum((A * w[..., None]).sum((0, 1), dtype="f8") / s, 1e-5)).astype("f4")
    k = 0.72
    for _ in range(60):
        B = np.where(A > k, 1 - (1 - k) * np.exp(-(A - k) / (1 - k)), A)
        m = (B * w[..., None]).sum((0, 1), dtype="f8") / s  # en double : sur 16 millions de pixels, la simple précision perd 5 %
        if np.abs(m - 0.5).max() < 5e-4:
            break
        A = A * (0.5 / m).astype("f4")
    return B.astype("f4")


def _u8(a):
    return np.clip(np.round(a * 255), 0, 255).astype("u1")


def save(name, m):
    from make_textures.outils import srgb

    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob(f"{name}_*"):
        if f.stem.rsplit("_", 1)[0] == name:
            f.unlink()
    alpha = m.get("alpha")
    A, N = normalise(m["A"], alpha), m["N"]
    big = A.shape[0] > 1024
    orm = np.stack([m["O"], np.clip(m["R"], 0, 1), np.clip(m["M"], 0, 1)], -1)
    if len(A) > DEPOT:
        MAITRES.mkdir(parents=True, exist_ok=True)
        for k, v in (("albedo", srgb(A)), ("normal", N * 0.5 + 0.5), ("orm", orm)):
            Image.fromarray(_u8(v)).save(MAITRES / f"{name}_{k}.jpg", quality=96, subsampling=0)
        f = len(A) // DEPOT
        A, N, orm = (q.reshape(DEPOT, f, DEPOT, f, 3).mean((1, 3)) for q in (A, N, orm))
        N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    demi, loin = DEFS[name]["demi"], DEFS[name]["loin"]
    if demi or loin:
        N = N.reshape(len(N) // 2, 2, -1, 2, 3).mean((1, 3))
        N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    A = srgb(A)
    files = {}
    if alpha is not None:
        im = Image.fromarray(np.dstack([_u8(A), _u8(alpha)]), "RGBA")
        files["albedo"] = f"{name}_albedo.webp"
        im.save(OUT / files["albedo"], quality=92, method=6, exact=True, alpha_quality=100)
    else:
        files["albedo"] = f"{name}_albedo.jpg"
        Image.fromarray(_u8(A)).save(OUT / files["albedo"], quality=78 if demi else 84 if big else 90, subsampling=0, optimize=True)
    for _ in range(0 if len(orm) <= 512 else 2 if loin and big else 1):  # demi-définition, comme sur le site : peu de détail propre
        orm = orm.reshape(len(orm) // 2, 2, -1, 2, 3).mean((1, 3))
    for k, v, q in (("normal", N * 0.5 + 0.5, 81 if big else 88), ("orm", orm, 80 if big else 85)):
        files[k] = f"{name}_{k}.jpg"
        Image.fromarray(_u8(v)).save(OUT / files[k], quality=q, subsampling=0, optimize=True)
    return files


def build(name):
    import importlib

    d = DEFS[name]
    mod, fn = d["fn"].split(".")
    size, m = getattr(importlib.import_module(f"make_textures.{mod}"), fn)()
    assert m["A"].shape[0] == d["px"], (name, m["A"].shape, d["px"])
    files = save(name, m)
    info = dict(size=size, files=files, roughness=round(float(m["R"].mean()), 3), metallic=round(float(m["M"].mean()), 3))
    (WORK / "info").mkdir(parents=True, exist_ok=True)
    (WORK / "info" / f"{name}.json").write_text(json.dumps(info))
    return info


def write_meta():
    from make_textures.scans import source

    old = json.loads(META.read_text())["materials"] if META.exists() else {}
    out = {}
    for name, d in DEFS.items():
        p = WORK / "info" / f"{name}.json"
        info = json.loads(p.read_text()) if p.exists() else {k: old[name][k] for k in ("size", "files", "roughness", "metallic")} if name in old else None
        if info is None:
            continue
        src = [source(*s.split(":")) for s in d["src"]]
        e = dict(label=d["label"], size=info["size"], px=min(d["px"], DEPOT), files=info["files"], tint=d["tint"], kind=d["kind"], flags=d["flags"],
                 roughness=info["roughness"], metallic=info["metallic"], variation=d["variation"],
                 method="scan" if src and d["fn"].startswith(("divers.", "feuillage.", "anciens.", "paves.", "sols.")) else "modele", made_by=f"blender/make_textures/{d['fn'].replace('.', '.py:')}",
                 sources=src, license="CC0-1.0" if src else "projet", license_url=src[0]["license_url"] if src else None, credit=", ".join(f"{s['id']} ({s['site']})" for s in src) or MODELE)
        if d["px"] > DEPOT:
            e["px_site"] = d["px"]
        if name == "feuillage":
            e["atlas"] = ATLAS
        if name in BLOCS:
            e["blocs"] = BLOCS[name]
        out[name] = e
    doc = dict(about="Produit par pipeline/materials.py. Taille en mètres, albédo sRGB de moyenne linéaire 0,5 : couleur = albedo * 2 * tint. "
                     "Licence « projet » : œuvre originale, même licence que le dépôt. Normales OpenGL. ORM : occlusion, rugosité, métal. Images : ligne 0 en haut, v vers le haut.",
               path="assets/textures/", materials=out)
    META.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    return out


# --- web -----------------------------------------------------------------------------------------

def _ktx(args):
    env = {**os.environ, "LD_LIBRARY_PATH": str(KTX / "lib")}
    r = subprocess.run([str(KTX / "bin" / "ktx"), *map(str, args)], env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr or r.stdout)


def mips(name, e, px):
    """Niveaux successifs des trois cartes, première ligne en haut (repère glTF : v vers le bas, comme dans les GLB).

    Réduits à la main : albédo moyenné en linéaire, découpe des feuilles conservée au loin, rugosité augmentée
    de ce que les normales perdent en se moyennant (sinon tout brille à distance)."""
    from make_textures.outils import srgb
    import cv2

    rd = lambda k: np.asarray(Image.open(MAITRES / f"{name}_{k}.jpg" if px > e["px"] else OUT / e["files"][k]))
    a = rd("albedo")
    al = a[..., 3].astype("f4") / 255 if a.shape[2] == 4 else None
    A, N, R = linear(a[..., :3]).astype("f4"), rd("normal").astype("f4") / 127.5 - 1, rd("orm").astype("f4") / 255
    fit = lambda q, n: q if q.shape[0] == n else cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA)
    if al is not None:
        w = np.maximum(fit(al, px), 1e-3)[..., None]
        A, al = fit(A * np.maximum(al, 1e-3)[..., None], px) / w, w[..., 0]
        cover = (al > 0.5).mean()
    A, N, R = fit(A, px), fit(N, px), fit(R, px)
    out, n = [], px
    while n >= 4:
        ln = np.linalg.norm(N, axis=-1)
        var = np.clip((1 - ln) / np.maximum(ln, 0.3), 0, 0.5)
        r = np.clip((R[..., 1] ** 4 + 0.6 * var) ** 0.25, 0, 1)
        orm = np.stack([R[..., 0], r, R[..., 2]], -1)
        rgb = srgb(A)
        if al is not None:
            k = 1.0
            if n < px:  # même surface de feuilles à chaque niveau
                q = np.quantile(al, 1 - cover)
                k = 0.5 / max(q, 0.05)
            rgb = np.dstack([rgb, np.clip(al * k, 0, 1)])
        out.append((_u8(rgb), _u8(N / np.maximum(ln, 1e-3)[..., None] * 0.5 + 0.5), _u8(orm)))
        half = lambda q: q.reshape(n // 2, 2, n // 2, 2, *q.shape[2:]).mean((1, 3))
        if al is not None:
            w = np.maximum(al, 1e-3)[..., None]
            A = half(A * w) / half(w)
            al = half(al)
        else:
            A = half(A)
        N, R, n = half(N), half(R), n // 2
    return out


def encode(name, e, px, folder, q):
    """Écrit <clé>_{albedo,normal,orm}.ktx2 (ETC1S)."""
    tmp = WORK / "mips" / folder.name / name
    tmp.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    L = mips(name, e, px)
    size = 0
    for i, (k, quality) in enumerate(zip(("albedo", "normal", "orm"), q)):
        # La carte ORM est livrée à demi-définition : elle porte peu de détail propre. Les normales aussi dans les grandes images du jeu allégé.
        # Une matière réduite dans le dépôt (demi, loin) l'est autant ici : rien à gagner à agrandir.
        leger, d = folder.name == "lite", DEFS[name]
        moitie = k == "orm" and (px > 512 or leger and e["size"] >= 3) or k == "normal" and px > 512 and (leger or d["demi"] or d["loin"])
        lv = [m[i] for m in L][2 if k == "orm" and d["loin"] and px > 1024 else 1 if moitie else 0:]
        pngs = []
        for j, im in enumerate(lv):
            pngs.append(tmp / f"{k}_{j}.png")
            Image.fromarray(im).save(pngs[-1], compress_level=1)
        ch = "R8G8B8A8" if lv[0].shape[2] == 4 else "R8G8B8"
        srgb_ = k == "albedo"
        dest = folder / f"{name}_{k}.ktx2"
        _ktx(["create", "--format", f"{ch}_{'SRGB' if srgb_ else 'UNORM'}", "--assign-tf", "srgb" if srgb_ else "linear", "--assign-primaries",
              "bt709", "--levels", len(pngs), "--encode", "basis-lz", "--clevel", 2, "--qlevel", quality, *pngs, dest])
        for f in pngs:
            f.unlink()
        size += dest.stat().st_size
    return size


def maitre(name):
    return all((MAITRES / f"{name}_{k}.jpg").exists() for k in ("albedo", "normal", "orm"))


def web(names):
    doc = json.loads(META.read_text())["materials"]
    if not (KTX / "bin" / "ktx").exists():
        raise SystemExit(f"encodeur absent : {KTX}. Voir docs/MATIERES.md, « Refaire les fichiers du site ».")
    tot = {}
    for n in names:
        if "px_site" in doc[n] and not maitre(n):
            print(f"{n} : image de {doc[n]['px_site']} px absente, site en {doc[n]['px']} px. La refaire : pipeline/materials.py {n}", flush=True)
    # Jeu allégé : 512 px, 1024 quand l'image couvre plus de six mètres, pour garder autant de pixels par mètre.
    cote = lambda n, sub: doc[n]["px_site" if "px_site" in doc[n] and maitre(n) else "px"] if sub == "full" else min(doc[n]["px"], 1024 if doc[n]["size"] > 6 and doc[n]["px"] >= DEPOT else 512)
    for sub in ("full", "lite"):
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda n: encode(n, doc[n], cote(n, sub), WEB / sub, (110, 120, 80) if sub == "full" else (150, 130, 90)), names))
        tot[sub] = sum(f.stat().st_size for f in (WEB / sub).glob("*.ktx2")) / 1e6
    keep = ("size", "px", "tint", "kind", "flags", "variation", "roughness", "metallic", "atlas", "label")
    lib = {n: {**{k: e[k] for k in keep if k in e}, "files": {k: f"{n}_{k}.ktx2" for k in ("albedo", "normal", "orm")}} for n, e in doc.items()}
    (WEB / "materials.json").write_text(json.dumps(dict(
        about="Produit par pipeline/materials.py --web. Repère glTF : première ligne en haut de l'image, v vers le bas. Échantillonner en TEXCOORD_0 / size, sans retournement. Normales : vert vers le haut de l'image.",
        sets=dict(full="full/", lite="lite/"), materials=lib), ensure_ascii=False, indent=1) + "\n")
    print(f"web : complet {tot['full']:.1f} Mo, allégé {tot['lite']:.1f} Mo")


# --- contrôle ------------------------------------------------------------------------------------

def linear(u8):
    c = np.asarray(u8, "f4") / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def seam(a):
    """Écart au raccord, au-dessus de 1 la couture se voit.

    Comparé aux écarts entre pixels voisins de toute l'image (95e centile) ; si un joint tombe sur le bord, au plus fort
    des autres joints."""
    a = np.asarray(a, "f4")
    a = a if a.ndim == 3 else a[..., None]
    out = []
    for ax in (0, 1):
        d = np.abs(a - np.roll(a, -1, ax)).mean((1 - ax, 2))
        out.append(float(min(d[-1] / max(np.percentile(d[:-1], 95) * 1.35, 0.8), d[-1] / max(d[:-1].max() * 1.05, 0.8))))
    return max(out)


def check(names=None):
    doc = json.loads(META.read_text())["materials"]
    bad = []
    for name, e in doc.items():
        if names and name not in names:
            continue
        im = Image.open(OUT / e["files"]["albedo"])
        a = np.asarray(im)
        A = linear(a[..., :3])
        mean = A[a[..., 3] > 127].mean(0) if a.shape[2] == 4 else A.mean((0, 1))
        s = [seam(np.asarray(Image.open(OUT / e["files"][k]).convert("RGB"))) for k in ("albedo", "normal", "orm")]
        kb = [(OUT / f).stat().st_size // 1024 for f in e["files"].values()]
        ok = np.abs(mean / 0.5 - 1).max() < 0.02 and max(s) < 1 and im.size == (e["px"], e["px"])
        bad += [] if ok else [name]
        print(f"{'ok ' if ok else 'NON'} {name:16s} {e['size']:5.2f} m {e['px']} px  moy {np.round(mean, 3)}  raccord {np.round(s, 2)}  Ko {kb}")
    print(f"total {sum(f.stat().st_size for f in OUT.glob('*')) / 1e6:.1f} Mo ; en défaut : {bad or 'aucune'}")
    return bad


def main(argv):
    names = [a for a in argv if not a.startswith("-")]
    unknown = [n for n in names if n not in DEFS]
    if unknown:
        raise SystemExit(f"clés inconnues : {unknown}")
    if "--check" in argv:
        raise SystemExit(1 if check(names) else 0)
    if "--web" not in argv and "--meta" not in argv:
        for n in names or DEFS:
            t = time.time()
            info = build(n)
            write_meta()
            print(f"{n:16s} {info['size']:.2f} m  {time.time() - t:.0f} s", flush=True)
    write_meta()
    if "--web" in argv:
        web(names or list(DEFS))


if __name__ == "__main__":
    main(sys.argv[1:])
