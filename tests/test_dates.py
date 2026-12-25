"""Dates des bâtiments actuels et bâtiments disparus : identifiants, intervalles, emprises, pas de double occupation."""
import json
import sys
from pathlib import Path

import pytest
import shapely
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "blender")]

VIEW = {"1895": 1895, "1913": 1913, "1932": 1932, "1945": 1947, "1978": 1978}  # « 1945 » est jugé sur la photo de 1947
PILOTE = {"B099", "B100", "B105", "B106", "B114", "B115"}
DATES = json.loads((ROOT / "data" / "dates.json").read_text())
GONE = json.loads((ROOT / "data" / "disparus.json").read_text())
SOURCES = set(json.loads((ROOT / "data" / "sources.json").read_text()))


@pytest.fixture(scope="module")
def table():
    shell = pytest.importorskip("shell")
    try:
        return shell.table()
    except (FileNotFoundError, OSError):
        pytest.skip("table des bâtiments absente : lancer pipeline/shell.py")


def known(source):
    return source.split(":")[0] in SOURCES


def coherent(present, start, end=(9999, 9999)):
    """Un oui ou un non ne contredit pas les intervalles ; une époque présente ne précède pas une époque absente puis présente."""
    for epoch, year in VIEW.items():
        if present[epoch] is True:
            assert start[1] is not None and start[1] <= year, (epoch, start)
            assert end[1] > year or end[0] >= year, (epoch, end)
        elif present[epoch] is False:
            assert (start[0] is not None and start[0] >= year) or end[1] <= year, (epoch, start, end)
    seen = [present[e] for e in VIEW]
    if True in seen:
        i, j = seen.index(True), len(seen) - 1 - seen[::-1].index(True)
        assert False not in seen[i:j], seen


def interval(v):
    assert len(v) == 2
    assert v[0] is None or v[1] is None or v[0] <= v[1], v


def test_every_building_once(table):
    assert set(DATES) == set(table.index)
    assert list(DATES) == sorted(DATES)


def test_one_line_per_entry():
    assert len((ROOT / "data" / "dates.json").read_text().splitlines()) == len(DATES) + 2
    assert len((ROOT / "data" / "disparus.json").read_text().splitlines()) == len(GONE) + 2


def test_dates():
    for bid, d in DATES.items():
        assert set(d) == {"from", "present", "certainty", "sources", "note"}, bid
        assert list(d["present"]) == list(VIEW), bid
        interval(d["from"])
        coherent(d["present"], d["from"])
        assert d["certainty"] in range(1, 6) and all(map(known, d["sources"])), bid
        if d["certainty"] >= 3:
            assert d["sources"], bid  # pas de certitude sans source


def test_gone_records():
    assert [g["id"] for g in GONE] == [f"D{n:03d}" for n in range(1, len(GONE) + 1)]
    for g in GONE:
        interval(g["from"])
        interval(g["to"])
        assert g["to"][0] is not None and g["to"][1] is not None, g["id"]
        assert g["from"][0] is None or g["from"][0] <= g["to"][1], g["id"]
        coherent(g["present"], g["from"], g["to"])
        assert g["block"] not in PILOTE, g["id"]
        assert g["certainty"] in range(1, 6) and g["sources"] and all(map(known, g["sources"])), g["id"]


def test_gone_footprints():
    for g in GONE:
        p = Polygon(g["footprint"])
        assert 4 <= len(g["footprint"]) <= 12 or (len(g["footprint"]) == 3 and "triangulaire" in g["name"]), (g["id"], len(g["footprint"]))
        assert p.is_valid and p.area > (5 if g.get("edicule") else 40), (g["id"], p.area)  # édicule déclaré : kiosque, guérite


def together(a, b):
    return any(a[e] and b[e] for e in VIEW)


def test_gone_do_not_overlap_buildings(table):
    geoms, ids = table.geometry.values, list(table.index)
    tree = shapely.STRtree(geoms)
    for g in GONE:
        p = Polygon(g["footprint"])
        for k in tree.query(p, "intersects"):
            if together(g["present"], DATES[ids[k]]["present"]):
                assert p.intersection(geoms[k]).area < 1.5, (g["id"], ids[k])


def test_gone_do_not_overlap_each_other():
    P = [Polygon(g["footprint"]) for g in GONE]
    for i, a in enumerate(GONE):
        for j in range(i):
            if together(a["present"], GONE[j]["present"]):
                assert P[i].intersection(P[j]).area < 1.5, (a["id"], GONE[j]["id"])


def plan(s):
    """Emprise d'un état, ailes comprises."""
    return shapely.unary_union([Polygon(m["footprint"]).buffer(0) for m in [s["mass"], *s.get("extra_masses", [])] if m.get("footprint")])


def records():
    """Fiches H…, avec leurs emprises aux cinq époques."""
    for f in sorted((ROOT / "data" / "buildings").glob("H*.json")):
        b = json.loads(f.read_text())
        S = [(plan(s), {e: (s["from"] or -9999) <= int(e) < (s["to"] or 9999) for e in VIEW}) for s in b["states"] if (s.get("mass") or {}).get("footprint")]
        yield b, S


def test_gone_do_not_repeat_records():
    """Une fiche H… déjà établie l'emporte : aucun disparu au même endroit à la même époque, sauf s'il est déclaré remplacé."""
    R = list(records())
    done = {d for b, _ in R for d in b.get("replaces", ())}
    assert done <= {g["id"] for g in GONE}
    for b, S in R:
        for q, on in S:
            for g in GONE:
                if g["id"] not in done and together(g["present"], on):
                    assert Polygon(g["footprint"]).intersection(q).area < 1.5, (g["id"], b["id"])


def test_replaced_volumes_leave_no_hole():
    """Un disparu remplacé est couvert par les fiches qui le remplacent, à toutes les époques où il était debout.
    Un vide réel (bout abattu, hangar ouvert) se déclare avec sa raison dans « vides » ; il ne dépasse pas la moitié."""
    for g in GONE:
        S = [s for b, T in records() if g["id"] in b.get("replaces", ()) for s in T]
        if S:
            p = Polygon(g["footprint"])
            for e in VIEW:
                if g["present"][e]:
                    cover = shapely.unary_union([q for q, on in S if on[e]]).intersection(p).area / p.area
                    vide = g.get("vides", {}).get(e)
                    assert cover > (0.5 if vide else 0.7), (g["id"], e, round(cover, 2))
                    assert not vide or cover < 0.7, (g["id"], e, "vide déclaré sans raison d'être")
