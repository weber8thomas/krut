"""Mesure la cuisson de la lumière sur cette machine : processeur puis carte graphique, et compare les deux résultats.

    python tools/essai_cuisson.py --carte METAL              # deux cuissons rapides
    python tools/essai_cuisson.py --carte METAL --complet    # puis la cuisson complète, sur la carte si elle est juste et plus rapide

Écrit seulement dans build/essai-cuisson/ : la lumière déjà cuite n'est pas touchée.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "build" / "essai-cuisson"


def cuit(nom, entree, *options):
    """Lance une cuisson. Renvoie (durée totale, durée des rayons)."""
    d = SORTIE / nom
    d.mkdir(parents=True, exist_ok=True)
    t = time.time()
    print(f"\n=== {nom}", flush=True)
    cmd = [sys.executable, "pipeline/rue/lumiere.py", "--entree", str(entree), "--sortie", str(d), "--fils", str(os.cpu_count()), *options]
    p = subprocess.Popen(cmd, cwd=RACINE, env={**os.environ, "PYTHONPATH": "pipeline"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rayons = None
    with open(d / "journal.txt", "w") as j:
        for l in p.stdout:
            j.write(l)
            if re.match(r"\[ *\d+ s\]|ÉCHEC|Traceback|\w*Error", l):
                print(l, end="", flush=True)
            if m := re.search(r"rayons seuls : (\d+) s", l):
                rayons = int(m[1])
    if p.wait() and rayons is None:  # des taches noires seules n'empêchent pas de mesurer
        raise SystemExit(f"{nom} a échoué : voir {d / 'journal.txt'}")
    return time.time() - t, rayons


def ecarts(a, b):
    """Par carte : rapport des moyennes, et écart moyen une fois le grain lissé."""
    ia, ib = (json.loads((SORTIE / x / "lumiere.json").read_text()) for x in (a, b))
    r = {}
    for lot in ia["lots"]:
        for l in ("couvert", "soleil"):
            A, B = ((cv2.imread(str(SORTIE / x / f"{lot}_{l}.webp")).astype("f4") / 255) ** 2 * i["lots"][lot]["echelle"] for x, i in ((a, ia), (b, ib)))
            if A.shape != B.shape:
                raise SystemExit(f"{lot} : tailles différentes")
            A, B = cv2.blur(A, (15, 15)), cv2.blur(B, (15, 15))
            r[f"{lot}_{l}"] = (float(B.mean() / A.mean()), float(np.abs(A - B).mean() / A.mean()))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entree", type=Path, default=RACINE / "build" / "rue")
    p.add_argument("--carte", required=True)
    p.add_argument("--complet", action="store_true")
    o = p.parse_args()
    vite = ("--vite", "--ech", "4")
    bilan = []
    tp, rp = cuit("rapide-processeur", o.entree, *vite)
    bilan.append(f"rapide, processeur : {tp / 60:.1f} min, dont rayons {rp / 60:.1f}")
    # Premier passage sur une seule façade : Blender y prépare ses programmes pour la carte, long mais une seule fois.
    tm, _ = cuit("mise-en-route", o.entree, "--lots", "f3", *vite, "--carte", o.carte)
    bilan.append(f"mise en route de la carte, une seule fois : {tm / 60:.1f} min")
    tc, rc = cuit("rapide-carte", o.entree, *vite, "--carte", o.carte)
    bilan.append(f"rapide, carte : {tc / 60:.1f} min, dont rayons {rc / 60:.1f}")
    E = ecarts("rapide-processeur", "rapide-carte")
    for k, (m, e) in E.items():
        bilan.append(f"  {k} : moyenne x {m:.3f}, écart {e:.1%}")
    juste = all(abs(m - 1) < 0.03 for m, _ in E.values())
    bilan.append("lumière : " + ("mêmes moyennes" if juste else "DIFFÉRENTE, ne pas utiliser la carte sans regarder"))
    if o.complet:
        carte = juste and rc < rp
        t, r = cuit("complet", o.entree, *(("--carte", o.carte) if carte else ()))
        bilan.append(f"complète, {'carte' if carte else 'processeur'} : {t / 60:.1f} min, dont rayons {r / 60:.1f}")
    texte = "\n".join(bilan)
    (SORTIE / "bilan.txt").write_text(texte + "\n")
    print("\n===== BILAN =====\n" + texte)


if __name__ == "__main__":
    main()
