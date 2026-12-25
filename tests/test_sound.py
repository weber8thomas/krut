"""Ambiances sonores : durée, poids, niveau, boucle, et pour chaque enregistrement un crédit et une licence libre."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "web/public/sound"
LISTE = json.loads((ROOT / "data/sounds.json").read_text())
SOURCES = json.loads((ROOT / "data/sources.json").read_text())
EPOQUES = ("1895", "1913", "1932", "1945", "1978", "2026")
LIBRES = {"CC0 1.0", "Domaine public", "CC BY 3.0", "CC BY 4.0"}
CITES = sorted({k for e in LISTE.values() for k in e["sources"]})


def test_une_ambiance_par_epoque():
    assert tuple(LISTE) == EPOQUES
    assert sorted(p.name for p in DIR.iterdir()) == sorted(e["file"] for e in LISTE.values())
    ts = (ROOT / "web/src/epochs.ts").read_text()
    for k, e in LISTE.items():
        assert f"'{k}': epoch('{e['file']}'" in ts, k


@pytest.mark.parametrize("k", CITES)
def test_credit_et_licence(k):
    s = SOURCES[k]
    assert k.startswith("son-") and s["licence"] in LIBRES
    assert s["title"] and s["title_de"] and s["author"] and s["url"].startswith("https://archive.org/details/")
    assert "@" not in s["author"]


def test_credits_tous_utilises():
    assert sorted(k for k in SOURCES if k.startswith("son-")) == CITES


def test_page_sources_dit_que_ce_n_est_pas_une_archive():
    for f, mot in (("fr", "pas des archives"), ("de", "keine Archivaufnahmen")):
        assert mot in re.search(r"creditsSoundNote: '([^']+)'", (ROOT / f"web/src/i18n/{f}.ts").read_text())[1]


def test_lecteur_et_recette_d_accord():
    ts, py = (ROOT / "web/src/sound.ts").read_text(), (ROOT / "pipeline/sound.py").read_text()
    L, marge = map(float, re.search(r"SR, L, MARGE, NIVEAU = \d+, ([\d.]+), ([\d.]+),", py).groups())
    assert float(re.search(r"const LOOP = ([\d.]+)", ts)[1]) == L and float(re.search(r"const PAD = ([\d.]+)", ts)[1]) == marge
    assert re.search(r"\n  on = false\n", ts), "muet au départ"


@pytest.mark.parametrize("ep", EPOQUES)
def test_fichier(ep):
    f, e = DIR / LISTE[ep]["file"], LISTE[ep]
    assert f.stat().st_size <= 1_000_000
    assert 60 <= e["seconds"] <= 90
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg absent")
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True, check=True).stdout, "f4").reshape(-1, 2)
    assert abs(len(x) / 48000 - e["seconds"] - 1) < 0.05
    assert np.abs(x).max() < 0.9, "saturé"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(f), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert abs(float(re.search(r"I:\s+(-?[\d.]+) LUFS", r[r.rindex("Summary:"):])[1]) + 24) <= 0.7, "niveau différent des autres époques"
    a, t = int(0.3 * 48000), int(e["seconds"] * 48000)  # la fin reprend le début : la boucle est sans couture
    assert np.corrcoef(x[a:a + 9600, 0], x[a + t:a + t + 9600, 0])[0, 1] > 0.9
    n = 19200
    bas = 10 * np.log10((x[: len(x) // n * n].reshape(-1, n * 2) ** 2).mean(1) + 1e-12)
    assert bas[1:-1].min() > -45 and bas.max() - np.median(bas) < 14, "trou ou bruit isolé trop fort"
