import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from materials import DEFS, KTX, OUT, linear, seam  # noqa: E402

DOC = json.loads((ROOT / "data" / "materials.json").read_text())
LIB = DOC["materials"]


def contract_keys():
    line = next(x for x in (ROOT / "docs" / "CONTRAT.md").read_text().splitlines() if x.startswith("Clés de `data/materials.json`"))
    return line.split(": `")[1].split("`")[0].split()


def load(name, k):
    return np.asarray(Image.open(OUT / LIB[name]["files"][k]))


def test_cles_du_contrat():
    """Toutes les clés du contrat existent ; la bibliothèque peut en avoir d'autres (matières anciennes)."""
    assert set(contract_keys()) <= set(LIB) and sorted(LIB) == sorted(DEFS)


def test_le_kit_connait_toutes_les_matieres():
    """Une matière inconnue du kit sortirait en enduit lisse : une chaussée pavée deviendrait un sol nu."""
    sys.path.insert(0, str(ROOT / "blender"))
    from krut import ornament

    assert {m for m in LIB if ornament.matter(m) != m} == set()


def test_poids_total():
    assert sum(f.stat().st_size for f in OUT.glob("*")) < 80e6


def test_aucun_fichier_orphelin():
    assert {f.name for f in OUT.glob("*")} == {f for e in LIB.values() for f in e["files"].values()}


@pytest.mark.parametrize("name", sorted(LIB))
def test_matiere(name):
    e = LIB[name]
    assert 0.2 <= e["size"] <= 10
    assert re.fullmatch(r"#[0-9a-f]{6}", e["tint"])
    assert set(e["files"]) == {"albedo", "normal", "orm"}
    assert set(e["flags"]) == {"double_sided", "alpha", "transparent"}
    assert set(e["variation"]) == {"scale", "value", "hue", "rough", "hex"}
    assert e["label"]["fr"] and e["label"]["de"]

    a = load(name, "albedo")
    assert a.shape[:2] == (e["px"], e["px"])
    assert (a.shape[2] == 4) == e["flags"]["alpha"]
    A = linear(a[..., :3])
    mean = A[a[..., 3] > 127].mean(0) if e["flags"]["alpha"] else A.mean((0, 1))
    assert np.abs(mean / 0.5 - 1).max() < 0.02, mean

    n = load(name, "normal")[..., :3] / 127.5 - 1
    assert n[..., 2].mean() > 0.6 and np.abs(np.linalg.norm(n, axis=-1).mean() - 1) < 0.03
    if not e["flags"]["alpha"]:
        assert np.abs(n[..., :2].mean((0, 1))).max() < 0.06  # pas de pente d'ensemble
    for k in ("albedo", "normal", "orm"):
        assert seam(load(name, k)[..., :3]) < 1, k


@pytest.mark.parametrize("name", sorted(LIB))
def test_licence(name):
    e = LIB[name]
    assert e["license"] == ("CC0-1.0" if e["sources"] else "projet") and e["credit"]
    for s in e["sources"]:
        assert s["license"] == "CC0-1.0" and s["id"] and s["license_url"].startswith("https://")
        assert s["url"].startswith(("https://polyhaven.com/a/", "https://ambientcg.com/a/"))


def test_pas_des_paves():
    """Le sol règle ses rangs de pavés sur le pas de la texture : les deux fichiers doivent dire la même chose."""
    src = (ROOT / "blender" / "krut" / "ground.py").read_text()
    row = float(re.search(r'ROW = \{"pave_gres": ([\d.]+)', src).group(1))
    assert abs(LIB["pave_gres"]["size"] / 40 - row) < 0.003
    assert LIB["pave_gres_roule"]["size"] == LIB["pave_gres"]["size"]


PAVES = ["pave_gres", "pave_gres_roule"]


@pytest.mark.parametrize("name", PAVES)
def test_pave_sans_trame(name):
    """Le pavé d'avant était un même scan posé quatre fois : à 5 m, l'œil retrouvait les mêmes pierres. Aucune zone ne doit
    ressembler à l'image décalée d'un nombre entier de rangs."""
    a = linear(load(name, "albedo")).mean(-1)
    a = a.reshape(512, 4, 512, 4).mean((1, 3))
    f = np.fft.rfft2((a - a.mean()) / a.std())
    c = np.fft.irfft2(np.abs(f) ** 2) / a.size
    c[:20, :20] = c[:20, -20:] = c[-20:, :20] = c[-20:, -20:] = 0
    lignes = c.mean(1, keepdims=True)  # la trame des rangs, elle, est voulue
    assert (c - lignes).max() < 0.25


@pytest.mark.parametrize("name", PAVES)
def test_pave_sans_tache(name):
    """Vu de 50 m, une tache claire ou sombre se verrait à chaque répétition."""
    a = linear(load(name, "albedo")).mean(-1).reshape(8, 256, 8, 256).mean((1, 3))
    assert a.std() / a.mean() < 0.03


def joints(name):
    """Part de la surface prise par les joints, et clarté des joints rapportée à celle des pierres."""
    a = (linear(load(name, "albedo")) @ [0.2126, 0.7152, 0.0722]).reshape(1024, 2, 1024, 2).mean((1, 3))
    r = load(name, "orm")[..., 1] / 255
    return (r > 0.88).mean(), a[r > 0.92].mean() / a[r < 0.75].mean()


def test_pave_joints():
    """Place Sainte-Madeleine, 2026 : joints de terre et de mousse plus clairs que les pierres ; c'était l'inverse.
    Chaussées roulées d'avant 1978 : joints de sable bien plus minces."""
    part, clair = joints("pave_gres")
    assert 0.25 < part < 0.45 and 1.3 < clair < 1.9
    assert joints("pave_gres_roule")[0] < 0.7 * part


PRES = ["asphalte", "pave_beton", "pave_autobloquant", "dalle_beton", "dalle_granit", "dalle_usee", "bordure_granit", "terre", "pave_eventail", "terre_herbe", "potager", "herbe"] + PAVES


@pytest.mark.parametrize("name", PRES)
def test_matiere_vue_de_pres(name):
    """Assez de pixels à hauteur d'œil : 500 par mètre environ sur le site."""
    e = LIB[name]
    px = e.get("px_site", e["px"])
    assert e["px"] >= 2048 and px / e["size"] >= 490


@pytest.mark.parametrize("name", PRES)
def test_sans_tache(name):
    """Vu de 50 m, une zone plus claire ou plus sombre que le reste se retrouve à chaque répétition. Bordure et dalles : une teinte par pierre ; potager : une par rang ; herbe : plages sèches et vertes."""
    a = linear(load(name, "albedo")).mean(-1).reshape(8, 256, 8, 256).mean((1, 3))
    assert a.std() / a.mean() < {"bordure_granit": 0.07, "dalle_usee": 0.05, "potager": 0.08, "herbe": 0.045}.get(name, 0.035)


def test_enduit_vieux_vu_de_loin():
    """À 25 m, les reprises de l'enduit formaient une peau de léopard : elles se devinent, sans trancher."""
    a = linear(load("enduit_vieux", "albedo")).mean(-1).reshape(64, 32, 64, 32).mean((1, 3))
    assert 0.06 < a.std() / a.mean() < 0.13


@pytest.mark.parametrize("name", [n for n in sorted(LIB) if DEFS[n]["loin"]])
def test_toits_et_murs_alleges(name):
    """Normales à demi-définition, ORM au quart : assez pour un mur à trois mètres, et dix mégaoctets de moins. Jamais pour un sol."""
    e = LIB[name]
    n, o = len(load(name, "normal")), len(load(name, "orm"))
    assert name not in PRES and n == e["px"] // 2 and o == min(e["px"] // 4 if e["px"] > 1024 else 512, 512)
    assert n / e["size"] > 120


def test_herbe_de_pre():
    """Un pré, pas un gazon : du vert, du sec et de la terre dans l'image, une teinte par défaut éteinte, de grandes plages données au site."""
    e = LIB["herbe"]
    a = linear(load("herbe", "albedo")).reshape(256, 8, 256, 8, 3).mean((1, 3))  # carrés de 16 mm : la touffe, pas le brin
    vert = a[..., 1] / a[..., 0]
    assert (vert > 1.05).mean() > 0.25 and (vert < 0.95).mean() > 0.2
    l = a.mean(-1)
    assert l.std() / l.mean() > 0.2
    r, g, b = (int(e["tint"][i:i + 2], 16) for i in (1, 3, 5))
    assert abs(r - g) < 8 and b > 0.6 * g
    assert e["variation"]["value"] > 0.25 and e["variation"]["scale"] >= 6


def test_potager_en_rangs():
    """Les rangs suivent u : le sol tourne la matière dans la longueur de la planche."""
    a = linear(load("potager", "albedo"))
    vert = a[..., 1] / np.maximum(a[..., 0], 0.02)
    assert vert.mean(1).std() > 4 * vert.mean(0).std()


@pytest.mark.parametrize("name", ["gres_taille", "dalle_granit"])
def test_blocs_sans_joint(name):
    """Une marche ou un seuil prend son grain dans une pierre entière : aucun joint creux ne doit traverser le bloc."""
    e, im = LIB[name], load(name, "normal")
    n, k = im / 127.5 - 1, im.shape[0] / e["size"]
    pente = np.hypot(n[..., 0], n[..., 1])
    for x, y, w, h in e["blocs"]:
        assert x + w <= e["size"] and y + h <= e["size"]
        q = pente[round((e["size"] - y - h) * k):round((e["size"] - y) * k), round(x * k):round((x + w) * k)]
        assert max(q.mean(0).max(), q.mean(1).max()) < 1.6 * np.median(pente.mean(1)), name


def test_normales_opengl():
    """Tuile plate : les bouts arrondis font face au bas de la pente, donc vert < 0 sur l'arête, v vers le haut."""
    n = load("tuile_plate", "normal")[..., 1] / 127.5 - 1
    assert (n < -0.4).sum() > 3 * (n > 0.4).sum()


def test_jeu_web():
    web = ROOT / "web" / "public" / "textures"
    if not (web / "materials.json").exists():
        pytest.skip("jeu du site non produit")
    lib = json.loads((web / "materials.json").read_text())
    assert sorted(lib["materials"]) == sorted(LIB)
    for sub, cap in (("full", 60e6), ("lite", 6e6)):
        size = 0
        for e in lib["materials"].values():
            for f in e["files"].values():
                p = web / sub / f
                assert p.read_bytes()[:8] == b"\xabKTX 20\xbb"
                size += p.stat().st_size
        assert size < cap


def test_sens_des_fichiers_du_site(tmp_path):
    """Première ligne en haut, comme dans les GLB : sinon les tuiles pointent vers le faîte."""
    f = ROOT / "web" / "public" / "textures" / "lite" / "tuile_plate_albedo.ktx2"
    ktx = KTX / "bin" / "ktx"
    if not f.exists() or not ktx.exists():
        pytest.skip("jeu du site ou encodeur absent")
    out = tmp_path / "t.png"
    subprocess.run([str(ktx), "extract", "--transcode", "rgba8", "--level", "0", str(f), str(out)], check=True, capture_output=True,
                   env={**os.environ, "LD_LIBRARY_PATH": str(KTX / "lib")})
    im = Image.open(out).convert("L")
    a = np.asarray(im, "f4")
    b = np.asarray(Image.open(OUT / LIB["tuile_plate"]["files"]["albedo"]).convert("L").resize(im.size, Image.BOX), "f4")
    same, flipped = (np.corrcoef(a.ravel(), q.ravel())[0, 1] for q in (b, b[::-1]))
    assert same > 0.9 > flipped
