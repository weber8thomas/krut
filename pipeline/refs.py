"""Dossier d'étude d'un bâtiment : photos d'Archi-Wiki et de Wikimedia Commons, avec auteur et licence.

    PYTHONPATH=pipeline python pipeline/refs.py 2B813064 [...] | --blocks B099 B105

Écrit data/work/refs/<id>/ (hors dépôt) : images, planche.jpg, refs.json.
Étude seulement : une image sans licence libre se regarde et se cite, elle n'est ni versionnée ni affichée sur le site.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

from config import ROOT, WORK

DATA = ROOT / "data"
UA = {"User-Agent": "krutenau-3d/0.1"}
ARCHI, COMMONS = "https://www.archi-wiki.org/api.php", "https://commons.wikimedia.org/w/api.php"
FREE = re.compile(r"cc[- ]?(by|0|zero)|public domain|domaine public|pd-", re.I)


def get(url, **q):
    """Une requête à la fois, une par seconde ; si le serveur demande d'attendre, on attend ce qu'il dit."""
    r = urllib.request.Request(url + ("?" + urllib.parse.urlencode({**q, "format": "json"}) if q else ""), headers=UA)
    for n in range(4):
        time.sleep(1.0)
        try:
            b = urllib.request.urlopen(r, timeout=30).read()
            return json.loads(b) if q else b
        except urllib.error.HTTPError as e:
            if e.code != 429 or n == 3:
                raise
            time.sleep(min(int(e.headers.get("Retry-After") or 0) or 20 * (n + 1), 90))


def strip(t):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[\[(?:[^|\]]*\|)?|\]\]|\{\{(?:Modèle:)?|\}\}", "", t or "")).strip()


def archi(address):
    """Fichiers d'une page d'adresse. Le site écrit « rue du Jeu de Paume », sans traits d'union, mais « Renard-Prêchant » avec."""
    out = []
    for a in {address, address.replace("Jeu-de-Paume", "Jeu de Paume"), address.replace("-", " ")}:
        for p in get(ARCHI, action="query", titles=f"Adresse:{a} (Strasbourg)", prop="images", imlimit=100, redirects=1)["query"]["pages"].values():
            out += [i["title"] for i in p.get("images", [])]
    out = [t for t in dict.fromkeys(out) if t.lower().endswith((".jpg", ".jpeg", ".png"))]
    res = []
    for i in range(0, len(out), 20):
        q = get(ARCHI, action="query", titles="|".join(out[i:i + 20]), prop="imageinfo|revisions", iiprop="url|size", rvprop="content")
        for p in q["query"]["pages"].values():
            if "imageinfo" not in p:
                continue
            c = (p.get("revisions") or [{}])[0].get("*", "")
            f = {k: strip(m[1]) if (m := re.search(rf"\|\s*{k}\s*=\s*(.*?)(?=\n?\s*\|\s*\w+\s*=|\n?\}}\}}\s*$|$)", c, re.S)) else "" for k in ("description", "date", "auteur", "licence")}
            res.append(dict(title=p["title"], url=p["imageinfo"][0]["url"], page="https://www.archi-wiki.org/" + urllib.parse.quote(p["title"].replace(" ", "_")), site="archi-wiki", **f))
    return res


def commons(address):
    q = get(COMMONS, action="query", generator="search", gsrnamespace=6, gsrlimit=12, gsrsearch=f'"{address.replace("-", " ")}" Strasbourg',
            prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=2000)
    res = []
    for p in q.get("query", {}).get("pages", {}).values():
        i = p["imageinfo"][0]
        e = {k: strip(v.get("value") if isinstance(v.get("value"), str) else "") for k, v in i["extmetadata"].items()}
        res.append(dict(title=p["title"], url=i.get("thumburl") or i["url"], page=i["descriptionurl"], site="commons", description=e.get("ImageDescription", "")[:300],
                        date=e.get("DateTimeOriginal", "")[:40], auteur=e.get("Artist", ""), licence=e.get("LicenseShortName", "")))
    return res


def folder(bid):
    r = json.loads((DATA / "buildings" / f"{bid}.json").read_text())
    d = WORK / "refs" / bid
    d.mkdir(parents=True, exist_ok=True)
    found = {}
    for a in r.get("address") or []:
        for f in (archi, commons):
            try:
                for x in f(a):
                    found.setdefault(x["url"], x)
            except Exception as e:
                print(f"  {bid} {a} {f.__name__} : {e!r}"[:160])
    items, tiles = [], []
    for n, x in enumerate(found.values()):
        p = d / f"{n:02d}{'.png' if x['url'].lower().endswith('.png') else '.jpg'}"
        try:
            if not p.exists():
                p.write_bytes(get(x["url"]))
        except Exception as e:
            print(f"  {x['title']} : {e!r}"[:160])
            continue
        im = cv2.imread(str(p))
        if im is None:
            p.unlink()
            continue
        s = 480 / max(im.shape[:2])
        t = np.full((520, 480, 3), 30, "u1")
        q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t[:q.shape[0], :q.shape[1]] = q
        cv2.putText(t, f"{p.name}  {x['date'][:10]}", (6, 510), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
        items.append(dict(file=p.name, size=[im.shape[1], im.shape[0]], free=bool(FREE.search(x["licence"])), **x))
    (d / "refs.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    if tiles:
        w = min(4, len(tiles))
        tiles += [np.full((520, 480, 3), 30, "u1")] * (-len(tiles) % w)
        cv2.imwrite(str(d / "planche.jpg"), np.vstack([np.hstack(tiles[i:i + w]) for i in range(0, len(tiles), w)]))
    return len(items), sum(i["free"] for i in items)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("ids", nargs="*")
    a.add_argument("--blocks", nargs="*", default=[])
    o = a.parse_args()
    ids = o.ids + [r["id"] for p in sorted((DATA / "buildings").glob("2B*.json")) if (r := json.loads(p.read_text())).get("block") in o.blocks and r.get("address")]
    for b in dict.fromkeys(ids):
        n, k = folder(b)
        print(b, n, "images dont", k, "libres", flush=True)
