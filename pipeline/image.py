"""Ajoute ou met à jour une image d'archives dans data/images.json, sans gêner un autre programme qui y écrit.

    python pipeline/image.py <id> <fiche.json> [photo.jpg]

La photo est copiée dans assets/archives/<id>.jpg (2400 pixels au plus) et ses dimensions sont notées.
Une image sans licence claire est refusée, sauf avec "publish": false : elle n'est alors ni versionnée ni affichée.
"""
import fcntl
import json
import sys

import cv2

from config import ROOT

FREE = ("domaine public", "cc0", "cc by", "cc-by", "licence ouverte")
NEEDS = ("title", "date", "author", "url", "licence", "credit")


def check(e):
    lack = [k for k in NEEDS if not e.get(k)]
    if lack:
        raise SystemExit(f"champs manquants : {', '.join(lack)}")
    if not {"fr", "de"} <= set(e["title"]):
        raise SystemExit("title : fr et de")
    low = e["licence"].lower()
    if e.get("publish") is not False and (not any(k in low for k in FREE) or "nc" in low.replace("-", " ").split() or "nd" in low.replace("-", " ").split()):
        raise SystemExit(f"licence non réutilisable : {e['licence']} (sinon \"publish\": false)")


def main(i, sheet, photo=None):
    e = json.loads(open(sheet).read())
    check(e)
    if photo:
        im = cv2.imread(photo)
        k = min(1.0, 2400 / max(im.shape[:2]))
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        e["file"] = f"assets/archives/{i}.jpg"
        cv2.imwrite(str(ROOT / e["file"]), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        e["size"] = [im.shape[1], im.shape[0]]
        ignore = ROOT / ".gitignore"
        lines = [x for x in ignore.read_text().splitlines() if x != e["file"]]
        ignore.write_text("\n".join(lines + ([e["file"]] if e.get("publish") is False else [])) + "\n")
    p = ROOT / "data" / "images.json"
    with open(p, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        d = json.loads(f.read())
        d.get("images", d)[i] = {**d.get("images", d).get(i, {}), **e}
        f.seek(0)
        f.write(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
        f.truncate()
    print(i, "enregistrée", e.get("size", ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
