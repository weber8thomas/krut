"""Plan du site (web/scripts/plan.json) : à jour, et cohérent avec les bâtiments présents à chaque époque."""
import json

import pytest

plan = pytest.importorskip("plan", exc_type=ImportError)
from config import ROOT, WORK, detail_polygon  # noqa: E402

FILE = json.loads((ROOT / "web" / "scripts" / "plan.json").read_text())
local = pytest.mark.skipif(not (WORK / "buildings.gpkg").exists(), reason="données de travail absentes")


def test_epoques_et_contours():
    assert FILE["epochs"] == list(plan.EPOCHS)
    for b in FILE["buildings"]:
        assert 0 < b["e"] < 64 and b["p"], b["id"]
        assert all(len(r) >= 6 and len(r) % 2 == 0 for q in b["p"] for r in q), b["id"]


@local
def test_a_jour():
    """Une date ou une emprise a changé sans que le plan soit refait : relancer pipeline/plan.py."""
    now = {(b["id"], b.get("s", 0), b["e"]) for b in plan.buildings()}
    old = {(b["id"], b.get("s", 0), b["e"]) for b in FILE["buildings"]}
    assert now == old, sorted(now ^ old)[:6]


def test_photos_de_rue():
    from shapely.geometry import Point

    P = FILE["photos"]
    zone = detail_polygon().buffer(61)
    assert len({p[0] for p in P}) == len(P) > 500
    assert all(zone.contains(Point(p[1], p[2])) for p in P)
    assert all(p[3] >= "2023" for p in P)
