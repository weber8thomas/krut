import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from period import RECENT, SUPPOSED_TILE, age, old_state, vivid

ROOT = Path(__file__).parents[1]
SCHEMA = Draft202012Validator(json.loads((ROOT / "data/schema/building.schema.json").read_text()))
FILES = sorted((ROOT / "data/buildings").glob("2B*.json"))


@pytest.mark.parametrize("year", [1895, 1913, 1932, 1945, 1978])
def test_aged_states_stay_valid(year):
    for f in FILES:
        r = json.loads(f.read_text())
        before = copy.deepcopy(r)
        a = {**r, "states": [age(s, r["id"], year) for s in r["states"]]}
        assert r == before, "l'original est modifié"
        assert not list(SCHEMA.iter_errors(a)), f.name


def test_nothing_modern_in_1895():
    for f in FILES:
        r = json.loads(f.read_text())
        for s in r["states"]:
            for w in age(s, r["id"], 1895).get("facades", []):
                assert w["certainty"] <= 2
                assert not [x for x in w["signs"] if x["kind"] != "plaque_rue"]
                assert not [x for x in w["extras"] if x["kind"] in RECENT]
                for o in w.get("openings", []):
                    if (s["from"] or 0) < 1890:
                        assert o.get("shutters", {}).get("kind") != "roulant"
                    assert o.get("sash", {}).get("material") != "pvc"
                    assert o["t"] != "garage"


def test_vivid_plaster():
    assert vivid("#7fc4b8") and vivid("#c0392b") and vivid("#8fb0d8")
    assert not vivid("#d9ceb4") and not vivid("#cdb99a") and not vivid("#e8e8e6")


def test_toit_ancien_vieilli_sauf_releve():
    """Une tuile neuve posée par défaut vieillit ; un réglage tiré d'une photo reste tel quel."""
    base = {"from": None, "to": 1937, "certainty": 2, "mass": {"type": "param"}}
    s = old_state({**base, "roof": {"material": "tuile_plate", "color": SUPPOSED_TILE}}, "H1", 1932)
    assert s["roof"]["age"] >= 0.4 and "color" not in s["roof"]
    kept = {**base, "roof": {"material": "tuile_plate", "color": "#71665a", "age": 0.7}}
    assert old_state(kept, "H1", 1932) is kept
    assert old_state({**base, "from": 1930}, "H1", 1932)["roof"]["age"] < 0.2
    assert old_state(kept, "H1", 1978) is kept


def test_enduits_varies_comme_sur_les_photos():
    """D'une maison à l'autre, la clarté des enduits supposés s'écarte autant que sur les photos anciennes calées (0,35 en log2, contraste du tirage ôté)."""
    import math

    from period import PLASTER, plaster

    def clarte(c):
        r, g, b = (((int(c[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (1, 3, 5))
        return math.log2(0.2126 * r + 0.7152 * g + 0.0722 * b)

    x = [clarte(plaster(f"2B81{i:04d}")) for i in range(2000)]
    m = sum(x) / len(x)
    assert 0.28 < (sum((v - m) ** 2 for v in x) / len(x)) ** 0.5 < 0.40 and 0.42 < 2 ** m < 0.54
    assert plaster("2B813001") == plaster("2B813001") and not any(vivid("#" + c) for c in PLASTER)


def test_murs_de_cour_comme_la_facade():
    """Les murs qu'une fiche ne décrit pas prennent l'enduit de sa plus grande façade ; brique, pierre et couleurs vives ne passent pas dans la cour."""
    from period import back, plaster

    def f(c, L, m="enduit_ancien"):
        return dict(wall=dict(material=m, color=c), a=[0, 0], b=[L, 0], z0=0, z1=10)

    c = back(dict(facades=[f("#d4a89c", 9), f("#d6cfc0", 4)]), "2B1")
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    assert abs(0.3 * r + 0.59 * g + 0.11 * b - (0.3 * 0xD4 + 0.59 * 0xA8 + 0.11 * 0x9C)) < 3 and 8 < r - g < 0xD4 - 0xA8
    assert back(dict(facades=[f("#9a5040", 9, "brique"), f("#3f6fb0", 9)]), "2B1") == plaster("2B1") == back({}, "2B1")


def test_enduit_suppose_sur_la_coque():
    """Le toit et les façades automatiques d'une maison lisent la même teinte, et les murs gardent un léger écart entre eux."""
    from krut.roof import repaint, wall_tint

    murs = [([0, 0], [10, 0], (0.80, 0.76, 0.69), 50.0), ([10, 0], [10, 8], (0.70, 0.66, 0.60), 40.0)]
    r = repaint(murs, "#c39c86")
    assert repaint([], "#c39c86") == [] and r[0][:2] == murs[0][:2]
    a, b = r[0][2], r[1][2]
    assert a[0] > b[0] and a[0] - a[2] > 0.15 and abs((a[0] + b[0]) / 2 - 0xC3 / 255) < 0.03

    class R:
        walls = r

    assert wall_tint(R, [0, 0], [10, 0]) == a
