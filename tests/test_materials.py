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


def test_poids_total():
    assert sum(f.stat().st_size for f in OUT.glob("*")) < 60e6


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
    assert abs(LIB["pave_gres"]["size"] / 20 - row) < 0.003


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
    for sub, cap in (("full", 25e6), ("lite", 6e6)):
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
