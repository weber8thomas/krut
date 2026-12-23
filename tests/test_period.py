import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from period import RECENT, age, vivid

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
