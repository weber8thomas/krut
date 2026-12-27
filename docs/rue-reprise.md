# Rue du Jeu-de-Paume : point de reprise (27 décembre 2026)

Contrats : `docs/RUE.md` (2026), `docs/RUE-1932.md`, `docs/rue-vie.md` (rue vivante, preuve 2026 faite, avis du propriétaire attendu). Moteur : `docs/rue-moteur.md` (parle encore de `soir`, remplacé par `soleil`).

## Reprendre sur une machine neuve

```
python tools/relais.py reprendre --adresse https://<site>    # 1,5 Go : GLB des lots, LiDAR, cache du décor 1932, sources des arbres
pip install bpy==5.3.1 numpy scipy opencv-python-headless pillow shapely geopandas rasterio laspy trimesh pycolmap mapbox_earcut lazrs
pip install pytest fonttools brotli xatlas   # pour les tests
(cd web && npm ci) ; (cd tools && npm ci)
```

L'adresse du site n'est pas écrite ici : la demander au propriétaire. Pas dans le relais, inutile pour cuire et assembler : photos Panoramax (`data/work/panos`), travail des façades et du sol (`data/work/f2`, `f3`, `sol`), modèles d'origine des véhicules, `data/raw`. Pour refaire une façade ou le sol, il faut les reconstituer (`pipeline/fetch.py`, `pipeline/panoramax.py`, `pipeline/calage.py`, adresses dans `data/rue/sources-*.json`) : long.

## État

| Partie | État |
|---|---|
| Façades, sol, véhicules, 2 époques | Faits. Porte de 1905 et corrections de la première version rétablies |
| Décor 2026 | 181 622 triangles, 24 Mo. Horizon : 2° ouverts sur un seul azimut (318). Teinte des arbres lointains refaite |
| Décor 1932 | Environ 344 000 triangles, 23,4 Mo. Horizon encore ouvert depuis 4 des 6 points de vue ; au-delà de 74 m derrière la place, immeubles sans fenêtres ; façades du fond supposées |
| Place au nord-ouest, 1932 | Refaite le 27 décembre (`place32.py`, `trottoir32.py`) : pignon aveugle, palissade, terrain clos, clocher de brique, trottoir coulé. `trottoir32.py` retouche `build/rue-1932/sol.glb` en place, une seule fois ; à relancer après chaque `sol32.py`. Sans `data/raw/vecteurs/osm.json`, `decor32.py` reprend telles quelles les parties `ciel_*` du décor précédent |
| Fentes du sol, deux époques | Bouchées le 27 décembre par `soude.py` : les bords des morceaux partagent leurs sommets, le pied des bordures descend de 8 cm. Rayons perdus sur 1 958 400 : 83 → 11 en 2026, 15 → 11 en 1932, tous isolés. À relancer après chaque `sol.py`, et en 1932 après `trottoir32.py` |
| Rez-de-chaussée 2026 du 2B813333_02 et garages 2B813342_05 | `reprise26.py` retouche `build/rue/decor.glb` en place, une seule fois : portes et bandeau recalés sur la photo (fiche corrigée), poteaux en béton, cinq portes de garage en relief. À relancer après `decor.py` |
| Moteur | Causes des saccades corrigées. Bascule 2026/1932 (`?epoque=1932`), rideau de comparaison, nuages, voile au loin, soleil en temps réel : écrits, essayés sur scènes réduites seulement |
| Lumière | **À refaire pour les deux époques.** Aucune cuisson `soleil` n'est allée au bout. `assemble.py` jamais lancé avec `*_soleil` |
| Rue vivante | Écrite aux deux époques : vent, nuages, véhicules, 8 passants par époque. Vue seulement avec la cuisson rapide (`--vite --ech 4`) ; fluidité jamais mesurée sur une vraie carte graphique |
| Vue du ciel | `assemble.py` la sort de `decor.glb` : `ciel.glb` (6,1 Mo en 2026, 1,4 Mo en 1932), chargé en tout dernier, après les passants. Lots écrits et comptés, pas encore vue dans le moteur |
| En ligne | Depuis le 26 décembre au soir : 2026 vivante, cuisson **rapide**, code et données ensemble. Pas de 1932 (le bouton reste caché). Première version intacte |

Typecheck et `pipeline/validate.py` passent. Robot, notes de fidélité, taches noires et trous : à refaire après la cuisson.
Dernières notes de fidélité (avant corrections), sur 10 : v1 5, v2 5, v3 5, v4 6, v5 6,5, v6 6.
M1 Max, avant la correction des saccades : première image 4,1 s, tout 6,4 s, 57 images/s, 9,6 sur le 1 % le plus lent, pire image 500 ms.

## Suite, dans l'ordre

1. Fonds de rue : rendus au nord et au sud le 26 décembre, plus de vide dans l'axe aux deux époques. Restent à comparer aux photos ; façades lointaines de 1932 trop lisses, feuillage 2026 presque noir.
2. Préparer la rue vivante côté formes (voir `docs/rue-vie.md`) **avant** de cuire : sortir du lot cuit ce qui bougera.
3. Une cuisson par époque, puis assemblage :
```
nice -n 5 env PYTHONPATH=pipeline python pipeline/rue/lumiere.py --fils 2
nice -n 5 env PYTHONPATH=pipeline python pipeline/rue/lumiere.py --entree build/rue-1932 --fils 2
PYTHONPATH=pipeline python pipeline/rue/assemble.py
PYTHONPATH=pipeline python pipeline/rue/assemble.py --entree build/rue-1932 --sortie web/public/rue-1932 --vues data/rue/vues-1932.json
```
Avec une carte graphique : `--carte METAL`, essayé sur M1 Max : 2026 complète 22 min au processeur, 1932 complète 14 min sur la carte, même lumière. `python tools/essai_cuisson.py --carte METAL --complet` mesure processeur et carte, compare les deux lumières et n'écrit que dans `build/essai-cuisson/`.
   Essai rapide : ajouter `--vite --ech 4` à `lumiere.py`. Une cuisson complète a pris 73 min, machine libre.
4. Caler `RENDU.soleil` (`web/src/rue/moteur/decor.ts`, exposition 0,49 et contraste 1,5 : valeurs de départ) sur les références de `data/work/references/`, faites par `pipeline/rue/soleil.py`.
   Tests : `PYTHONPATH=pipeline:blender python -m pytest -q tests` (environ 15 min ; trois tests demandent `data/raw/maquette2022`).
5. Contrôles, mise en ligne séparée, `?bench` sur le Mac du propriétaire.

## Défauts connus

- 1932 du ciel : morceaux de tuiles flottants, trous dans quelques toits, toits trop orange, rues floues, 1,1 à 4,4 % de faces de dos.
- 1932 de près : mince trait clair au 3b, tache sombre au sol, rectangle noir sur un pignon, sol presque brûlé en `couvert`.
- Îlot B094 (à 326 m) : aucune face visible de la rue, le message « ÉCHEC » de `decor32.py` est sans effet.
- Essai non retenu : esplanade du no 4 en sable tassé, code dans l'historique (commit 0dadf14, `sol32.py`) ; l'asphalte est gardé, supposé lui aussi.
- Feuillage : le noir venait de trois assombrissements multipliés, corrigé ; de près les feuilles restent grossières. Lointains un peu pâles.
- Rue vivante : passants qui apparaissent au bout de leur chemin, voiture qui apparaît rue du Saint-Gothard, personne ne s'arrête devant le visiteur, coût par image non mesuré.
- Ombres par beau temps éclaircies d'un facteur 3,3 (`debouche` dans `lumiere.ts`) : mur à l'ombre 1,4 et 2,4 diaphragmes sous le soleil avec 2,6, 1,1 et 1,9 avec 4 ; pas mesuré à 3,3, contre 0,7 à 1,8 sur les photos.
- À revérifier en 2026 : lunette arrière des berlines, tapis de feuilles rouges sous l'érable, brique étirée sur les bouts d'appuis, trou de collision vers (75,2 ; -105,4).

Voulus, à garder : goulotte blanche à droite du n° 3, barres de fer de la porte du n° 1.

## Pièges

- 1932, rectangle noir devant une façade : noyau sombre (`masses` dans `lumiere.py`) plus haut que le toit modelé. Il n'est dans aucun glb, seulement dans `masses.bin`.
- Trouver l'objet derrière un pixel : lancer un rayon dans la page par le champ `avant` d'un plan de `film.mjs` (`m.actif.scene`), les glb ne disent pas tout.
- Un seul rendu lourd ou Blender à la fois (15 Go), sinon arrêt brutal. `horizon.py` est aussi un Blender.
- Repère : la vue web (x, y, z) s'écrit (x, -z, y) dans `rue_vue.py` et `planche.py`.
- Cycles montre les faces de dos et les `ciel_*` ; le moteur les cache. Pour juger la rue, rendre `data/work/decor/decor_rue.glb` ou `data/work/1932/decor/decor_rue.glb`.
- Construire façades et sol avant le décor. `decor32.py` : `--tri` après tout changement du choix des faces.
- Une carte citée dans `scene.json` mais absente bloque le chargement sans message : `web/scripts/essais/diag.mjs`.
- WebGPU : 16 textures au plus par étage, comparaisons d'ombre hors de tout `If`. Garder `-vpf` dans `assemble.py` au-delà de 1000 m.
- `web/scripts/essais/film.mjs` montre l'aspect, pas la fluidité : 3 à 8 s de calcul par image sans carte graphique.
- Lissage de three : ses seuils de profondeur sont une part de la distance `far` (40 km ici). Garder ceux de `image.ts`, en mètres, sinon tout ce qui bouge laisse des points.
- `pipeline/fetch.py` peut modifier `data/manifest.json` : le remettre.
- Stockage en ligne commun à toutes les branches : **ne jamais envoyer `index.html`**, il remplacerait la première version. N'envoyer que `rue.html`, ses `assets/`, `icon.svg`, `rue/`, `rue-1932/`.
