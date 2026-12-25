"""Envoie le site construit sur Cloudflare : fichiers dans R2, puis un petit programme Pages qui les sert.

    python tools/mise_en_ligne.py <dossier du site> --projet <nom> [--branche essai]

Seuls les fichiers nouveaux ou modifiés partent. La clé vient de CLOUDFLARE_API_TOKEN, ou du réseau de l'environnement. Rien n'est référencé :
le nom du projet, qui donne l'adresse, n'est donc pas écrit dans ce dépôt.
"""
import argparse
import hashlib
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.cloudflare.com/client/v4"
TYPES = {".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".webp": "image/webp", ".wasm": "application/wasm", ".woff2": "font/woff2", ".woff": "font/woff", ".m4a": "audio/mp4", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json; charset=utf-8", ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8"}
PAR_SECONDE = 3.5  # Cloudflare accepte 1 200 appels en cinq minutes
_verrou, _suivant = threading.Lock(), [0.0]


def appel(methode, chemin, corps=None, type_="application/json", essais=5):
    tete = {"Content-Type": type_, "User-Agent": "mise-en-ligne/1"}
    if cle := os.environ.get("CLOUDFLARE_API_TOKEN"):
        tete["Authorization"] = f"Bearer {cle}"
    for k in range(essais):
        with _verrou:
            t = _suivant[0] = max(time.monotonic(), _suivant[0] + 1 / PAR_SECONDE)
        time.sleep(max(0, t - time.monotonic()))
        try:
            with urllib.request.urlopen(urllib.request.Request(API + chemin, corps, tete, method=methode), timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == essais - 1:
                raise SystemExit(f"{methode} {chemin.split('?')[0].split('/', 3)[-1]} : {e.code} {e.read()[:300]!r}") from None
        except OSError:
            if k == essais - 1:
                raise
        time.sleep(4 * 2**k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dossier", type=Path)
    p.add_argument("--projet", required=True, help="nom commun au projet Pages et au bucket R2")
    p.add_argument("--branche", default="essai")
    o = p.parse_args()
    compte = "/accounts/" + appel("GET", "/accounts")["result"][0]["id"]
    objets = f"{compte}/r2/buckets/{o.projet}/objects"
    la, curseur = {}, ""
    while True:
        r = appel("GET", f"{objets}?per_page=1000" + (f"&cursor={urllib.parse.quote(curseur, safe='')}" if curseur else ""))
        la |= {x["key"]: x["etag"].strip('"') for x in r["result"]}
        curseur = (r.get("result_info") or {}).get("cursor")
        if not curseur or not r["result"]:
            break
    ici = {str(f.relative_to(o.dossier)): f for f in sorted(o.dossier.rglob("*")) if f.is_file() and not f.name.startswith(("_", "."))}
    a_faire = [k for k, f in ici.items() if la.get(k) != hashlib.md5(f.read_bytes()).hexdigest()]
    a_faire.sort(key=lambda k: k.endswith((".html", ".json")))  # les index en dernier, quand leurs fichiers sont là
    print(f"{len(ici)} fichiers, {len(a_faire)} à envoyer ({sum(ici[k].stat().st_size for k in a_faire) / 1e6:.0f} Mo)", flush=True)

    def envoi(k):
        type_ = TYPES.get(ici[k].suffix) or mimetypes.guess_type(k)[0] or "application/octet-stream"
        appel("PUT", f"{objets}/{urllib.parse.quote(k)}", ici[k].read_bytes(), type_)

    gros = [k for k in a_faire if not k.endswith((".html", ".json"))]
    for lot in (gros, a_faire[len(gros):]):
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(envoi, lot))
    lien = {"r2_buckets": {"SITE": {"name": o.projet}}}
    appel("PATCH", f"{compte}/pages/projects/{o.projet}", json.dumps({"deployment_configs": {"preview": lien, "production": lien}}).encode())
    code, b = (Path(__file__).parent / "site_worker.js").read_text(), uuid.uuid4().hex
    parts = [("manifest", "", "{}"), ("branch", "", o.branche), ("_worker.js", '; filename="_worker.js"', code)]
    corps = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{n}"{x}\r\n\r\n{v}\r\n' for n, x, v in parts) + f"--{b}--\r\n"
    r = appel("POST", f"{compte}/pages/projects/{o.projet}/deployments", corps.encode(), f"multipart/form-data; boundary={b}")["result"]
    print("en ligne :", *(r.get("aliases") or []), r["url"])


if __name__ == "__main__":
    main()
