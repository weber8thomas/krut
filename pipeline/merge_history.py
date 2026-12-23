"""Reporte les dates, adresses, résumés et images de data/history dans data/buildings.

    python pipeline/merge_history.py B100 [B114 ...]

Seul l'état actuel (to = null) est daté. Les états antérieurs proposés restent dans data/history
tant qu'ils ne sont pas modélisés.
"""
import json
import sys

from config import ROOT

D = ROOT / "data"

if __name__ == "__main__":
    img = json.loads((D / "images.json").read_text())
    n = 0
    for k in sys.argv[1:]:
        for bid, h in json.loads((D / "history" / f"{k}.json").read_text())["buildings"].items():
            f = D / "buildings" / f"{bid}.json"
            if not f.exists():
                print("sans fiche :", bid)
                continue
            r = json.loads(f.read_text())
            r["address"], r["summary"] = h["address"], h["summary"]
            im = [i for i, v in img.items() if bid in v.get("buildings", [])]
            if im:
                r["images"] = im
            cur = [s for s in r["states"] if s["to"] is None]
            assert len(cur) == 1, bid
            # Avec d'autres états déjà modélisés, la date de l'état actuel est celle fixée par le modeleur.
            if len(r["states"]) == 1:
                cur[0]["from"] = h["proposed"]["from"]
                cur[0]["sources"] = cur[0]["sources"] + [s for s in h["sources"] if s not in cur[0]["sources"]]
            keys = ("id", "block", "address", "name", "landmark", "summary", "images", "states")
            f.write_text(json.dumps({q: r[q] for q in keys if q in r}, ensure_ascii=False, indent=1) + "\n")
            n += 1
    print(n, "fiches datées")
