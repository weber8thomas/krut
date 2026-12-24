"""Contrôle des fiches : schéma, sources, chevauchements dans le temps, licences.

    python pipeline/validate.py [id ...]
"""
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"


def load(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def check(ids=None):
    errs = []
    v = Draft202012Validator(json.loads((D / "schema" / "building.schema.json").read_text()))
    src, img = load(D / "sources.json", {}), load(D / "images.json", {})
    src = {**src, **{k: i for k, i in img.items() if i.get("publish") is not False}}  # une image montrée dans le site vaut source
    files = sorted((D / "buildings").glob("*.json")) if not ids else [D / "buildings" / f"{i}.json" for i in ids]
    for f in files:
        b = json.loads(f.read_text())
        e = [f"{f.name}: {'/'.join(map(str, x.absolute_path))}: {x.message[:160]}" for x in v.iter_errors(b)]
        errs += e
        if e:
            continue
        if b["id"] != f.stem:
            errs.append(f"{f.name}: id différent du nom de fichier")
        spans = sorted((s["from"] if s["from"] is not None else -9999, s["to"] if s["to"] is not None else 9999) for s in b["states"])
        errs += [f"{f.name}: états qui se chevauchent {p} {q}" for p, q in zip(spans, spans[1:]) if q[0] < p[1]]
        errs += [f"{f.name}: état vide {p}" for p in spans if p[0] >= p[1]]
        for s in b["states"]:
            for r in s["sources"] + [r for a in s.get("facades", []) for r in a["sources"]]:
                if r.split(":")[0] not in src:
                    errs.append(f"{f.name}: source inconnue {r}")
            for a in s.get("facades", []):
                L = ((a["a"][0] - a["b"][0]) ** 2 + (a["a"][1] - a["b"][1]) ** 2) ** 0.5
                for o in a.get("openings", []):
                    if o["u"] - o["w"] / 2 < -0.05 or o["u"] + o["w"] / 2 > L + 0.05:
                        errs.append(f"{f.name}: baie hors façade {a.get('key', '')} u={o['u']}")
                    if o["z"] + o["h"] > a["z1"] + 0.05 or o["z"] < a["z0"] - 1.0:
                        errs.append(f"{f.name}: baie hors hauteur {a.get('key', '')} z={o['z']}")
        errs += [f"{f.name}: image inconnue {i}" for i in b.get("images", []) if i not in img]
    for k, i in img.items():
        errs += [f"images.json: {k} sans {c}" for c in ("licence", "credit", "url") if not i.get(c)]
    return errs, len(files)


if __name__ == "__main__":
    e, n = check(sys.argv[1:])
    print("\n".join(e[:200]))
    print(f"{n} fiches, {len(e)} erreurs")
    sys.exit(bool(e))
