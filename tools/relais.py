"""Garde hors de git ce que la rue demande et qui est long à refaire, pour changer de machine.

    python tools/relais.py envoyer --projet <nom>      # vers R2, sous relais/ : rien d'autre n'y est touché
    python tools/relais.py envoyer --projet <nom> --adresse https://<site> --lots livraison    # ce lot seul, les autres gardés
    python tools/relais.py reprendre --adresse https://<site>

Le site peut servir ces fichiers à qui connaît leur adresse : ne jamais y mettre data/work/panos ni une photo de rue non floutée.
Un fichier déjà présent et différent n'est pas remplacé, sauf avec --remplacer.
"""
import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
LOTS = {
    "rue-2026": ["build/rue"],
    "rue-1932": ["build/rue-1932"],
    "calage": ["data/work/calage/lidar.npy", "data/work/calage/poses.json"],
    "decor": ["data/work/buildings.gpkg", "data/work/blocks.gpkg", "data/work/cells.gpkg", "data/work/decor/outils", "data/work/decor/decor_rue.glb",
              "data/work/1932/decor/tri.npz", "data/work/1932/decor/decor_rue.glb"],
    "decor-cache": ["data/work/1932/decor/cache"],
    "moteur": ["data/work/tiers/moteur/detail", "data/work/references"],
    "vegetation-sources": ["data/work/tiers/vegetation"],
    "livraison": ["build/livraison"],
}
A_PART = {"livraison"}    # travail d'une autre session : seulement si --lots le nomme


def md5(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "md5").hexdigest()


def lit(adresse, nom):
    q = urllib.request.Request(f"{adresse.rstrip('/')}/relais/{nom}", headers={"User-Agent": "relais/1", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(q, timeout=600) as r:
        return r.read()


def envoyer(o):
    sys.path.insert(0, str(RACINE / "tools"))
    from mise_en_ligne import appel
    objets = f"/accounts/{appel('GET', '/accounts')['result'][0]['id']}/r2/buckets/{o.projet}/objects/relais/"
    index = json.loads(lit(o.adresse, "index.json")) if o.lots else {}
    for lot, chemins in LOTS.items():
        if lot not in o.lots if o.lots else lot in A_PART:
            continue
        fichiers = sorted(f for c in chemins for f in ([RACINE / c] if (RACINE / c).is_file() else (RACINE / c).rglob("*")) if f.is_file())
        manque = [c for c in chemins if not (RACINE / c).exists()]
        if manque:
            raise SystemExit(f"absent : {', '.join(manque)}")
        with tempfile.TemporaryDirectory(dir=RACINE / "data" / "work") as d:
            a = Path(d) / "lot.tar.gz"
            with tarfile.open(a, "w:gz", compresslevel=1) as t:
                for f in fichiers:
                    t.add(f, str(f.relative_to(RACINE)))
            parts = []
            with open(a, "rb") as h:
                while bloc := h.read(90_000_000):
                    nom = f"{lot}.{len(parts):02d}"
                    appel("PUT", objets + nom, bloc, "application/octet-stream")
                    parts.append({"nom": nom, "md5": hashlib.md5(bloc).hexdigest()})
            print(f"{lot} : {len(fichiers)} fichiers, {a.stat().st_size / 1e6:.0f} Mo", flush=True)
        index[lot] = {"parts": parts, "fichiers": {str(f.relative_to(RACINE)): md5(f) for f in fichiers}}
    appel("PUT", objets + "index.json", json.dumps(index).encode())


def reprendre(o):
    (RACINE / "data" / "work").mkdir(parents=True, exist_ok=True)
    for lot, x in json.loads(lit(o.adresse, "index.json")).items():
        if lot not in o.lots if o.lots else lot in A_PART:
            continue
        autres = {c for c, m in x["fichiers"].items() if (RACINE / c).exists() and md5(RACINE / c) != m}
        if autres and not o.remplacer:
            print(f"{lot} : gardés tels quels car différents : {', '.join(sorted(autres))}")
        with tempfile.TemporaryDirectory(dir=RACINE / "data" / "work") as d:
            a = Path(d) / "lot.tar.gz"
            with open(a, "wb") as h:
                for p in x["parts"]:
                    b = lit(o.adresse, p["nom"])
                    if hashlib.md5(b).hexdigest() != p["md5"]:
                        raise SystemExit(f"{p['nom']} : fichier abîmé, relancer")
                    h.write(b)
            with tarfile.open(a) as t:
                t.extractall(RACINE, [m for m in t if m.name in x["fichiers"] and (o.remplacer or m.name not in autres)], filter="data")
        faux = [c for c, m in x["fichiers"].items() if c not in autres and md5(RACINE / c) != m]
        print(f"{lot} : {len(x['fichiers'])} fichiers" + (f", MAUVAIS : {faux}" if faux else ", vérifiés"), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["envoyer", "reprendre"])
    p.add_argument("--projet", help="bucket R2")
    p.add_argument("--adresse", help="adresse du site")
    p.add_argument("--lots", nargs="*", choices=list(LOTS))
    p.add_argument("--remplacer", action="store_true")
    o = p.parse_args()
    if not (o.projet and (o.adresse or not o.lots) if o.action == "envoyer" else o.adresse):
        p.error("--projet pour envoyer (et --adresse avec --lots), --adresse pour reprendre")
    (envoyer if o.action == "envoyer" else reprendre)(o)


if __name__ == "__main__":
    main()
