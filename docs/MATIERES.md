# Matières

46 matières répétables : les 37 clés de `docs/CONTRAT.md`, plus 9 matières anciennes pour les époques passées. Chacune a trois images dans `assets/textures/` : albédo, normales, ORM (occlusion, rugosité, métal).

`data/materials.json` est produit par `pipeline/materials.py`. On ne le modifie pas à la main : les réglages sont dans la table `DEFS` du programme, la fabrication dans `blender/make_textures/`.

## Conventions

- **Taille** : `size` est le côté d'une répétition, en mètres. Coordonnée de texture = `UV0 / size`.
- **Couleur** : l'albédo a une moyenne linéaire de 0,5 par canal. Couleur finale = `albedo * 2 * tint`, en linéaire. La teinte d'un bâtiment est donc sa couleur moyenne réelle. `tint` dans le JSON n'est qu'une valeur par défaut.
- **Sens** : ligne 0 en haut de l'image, v vers le haut. Murs : u horizontal. Toits : u le long de l'égout, v vers le faîte (les arrondis pointent vers le bas). Bois : u le long du fil.
- **Normales** : OpenGL, vert vers le haut.
- **Drapeaux** : `double_sided`, `alpha`, `transparent`. `kind` vaut `standard`, `verre`, `eau` ou `feuillage`.

## Variation à grande échelle

Une texture répétée se voit de loin. Le shader ajoute un bruit lent selon la position dans le monde :

```glsl
float n1 = bruit(P / scale), n2 = bruit(P / (0.4 * scale));   // -1..1
couleur *= 1.0 + value * n1;
couleur *= vec3(1.0 + hue * n2, 1.0, 1.0 - hue * n2);
rugosite += rough * n1;
```

`hex: true` désigne une matière sans motif (enduit, béton, terre, herbe). Le shader peut y mélanger deux copies décalées. Ne pas le faire sur une matière appareillée : les joints se croiseraient.

Dans Blender, la couleur est aussi multipliée par `0.65 + 0.35 * occlusion`.

## Feuillage

Quatre cases de 0,8 m dans une image de 1,6 m. Coordonnées u, v avec v vers le haut :

| Espèce | u | v | Attache du rameau |
|---|---|---|---|
| Tilleul | 0 à 0,5 | 0 à 0,5 | milieu du bord bas |
| Platane | 0,5 à 1 | 0 à 0,5 | milieu du bord bas |
| Marronnier | 0 à 0,5 | 0,5 à 1 | milieu du bord bas |
| Saule | 0,5 à 1 | 0,5 à 1 | milieu du bord haut, le rameau pend |

Une carte de feuillage prend une case, soit 0,8 m sur 0,8 m de `UV0`. Sur l'image entière (0 à 1), elle montrerait les quatre espèces. Découpe à alpha 0,5.

## Blender

```python
from krut.materials import blender_material
mat = blender_material("tuile_plate")   # gardée en mémoire, None si la clé est inconnue
```

Lit l'attribut `tint` et la carte UV `UV0` (mètres). Le verre est une vitre sans épaisseur : transparence teintée et reflet de Fresnel, sans réfraction, pour que le soleil entre dans les pièces sans caustiques. L'eau est un Principled opaque d'indice 1,333.

## Refaire les images

```sh
PY=/home/user/krut-work/venv/bin/python
tools/queue.sh $PY pipeline/materials.py                 # tout, environ 10 minutes
tools/queue.sh $PY pipeline/materials.py brique ardoise  # quelques clés
$PY pipeline/materials.py --check                        # moyennes, raccords, poids
$PY -m pytest tests/test_materials.py
```

Les scans sont téléchargés une fois dans `$KRUT_MAT_WORK/raw` (par défaut `/home/user/krut-work/materials`). Les matières modélisées sont des reliefs calculés avec numpy : normales exactes, raccord garanti, tirages fixes.

## Refaire les fichiers du site

`web/public/textures/` contient deux jeux KTX2 (ETC1S) : `full/` et `lite/` (512 px), plus `materials.json`.

1. Télécharger l'encodeur KTX-Software 4.4.2 :
   `https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Linux-x86_64.tar.bz2`
   (sha256 `a8781bad05f9624edbf910b7f258cd0a4ba7d3e63b49ecc0a0ab440bf6a0a245`).
2. Le décompresser dans `$KRUT_MAT_WORK/ktx/`, ou donner son dossier dans `KRUT_KTX`.
3. `tools/queue.sh $PY pipeline/materials.py --web`, environ 2 minutes.

Les images gardent leur première ligne en haut : c'est le repère glTF, v vers le bas, celui des GLB. Les réductions sont faites à la main : albédo moyenné en linéaire, surface des feuilles conservée au loin, rugosité augmentée de ce que perdent les normales. La carte ORM est à demi-définition, dans `assets/textures/` comme sur le site.

À refaire après tout changement dans `assets/textures/`.

## Budgets

| Dossier | Limite |
|---|---|
| `assets/textures/` | 60 Mo |
| `web/public/textures/full/` | 25 Mo |
| `web/public/textures/lite/` | 6 Mo |

## Choix tirés des photos

- **Brique** : les façades redressées du quartier montrent des boutisses (petits côtés), pas des panneresses de 25 cm. Module 13 x 7,65 cm, joints sombres en retrait, écart de clarté d'environ 6 % d'une brique à l'autre.
- **Tuile plate** : écaille de 17 cm, pureau de 14,6 cm, double recouvrement. Terre cuite brune, voile sombre, mousse dans les joints.
- **Grès taillé** : assises de 30 à 35 cm, joints discrets, car les encadrements portent déjà leurs propres joints.
- **Pavés de grès** : scan de vrais pavés posé quatre fois sur 4,1 m, chaque pavé reteinté pour effacer la trame. Vingt rangs de 20,5 cm par image. `blender/krut/ground.py` connaît ce pas (`ROW`) et ramène les rangs à la mesure prise sur photo, 15,5 cm vers 1900. Changer l'un oblige à changer l'autre : `tests/test_materials.py` le vérifie.

## Matières anciennes

Pour les époques d'avant-guerre. Motif et échelle viennent des photos d'archives, surtout les deux vues calées de la rue du Jeu-de-Paume vers 1920. Ces photos sont en noir et blanc : **les teintes sont supposées**.

| Clé | Pour | Taille réelle du motif |
|---|---|---|
| `enduit_vieux` | mur courant taché et repris | reprises de 30 cm à 1,5 m, éclats de 10 à 30 cm |
| `enduit_tombe` | mur abîmé, enduit tombé sur moellons | plaques de 10 à 80 cm sur un tiers du mur, moellons de 10 à 30 cm |
| `enduit_torchis` | remplissage de colombage abîmé | plaques de 10 à 60 cm, brins de paille de 2 à 7 cm |
| `torchis` | terre et paille mises à nu, sans enduit | lattes tous les 9 cm, brins de paille de 2 à 7 cm |
| `brique_ancienne` | grand mur aveugle du 8 rue du Jeu-de-Paume, pignons, cheminées | assises de 8,3 cm, boutisses d'environ 14 cm |
| `planche_noircie` | pignons de planches | planches debout de 22 cm |
| `tuile_ancienne` | toits d'avant-guerre | écailles de 17 cm, pureau de 14,6 cm |
| `bois_ecaille` | volets, portes, huisseries usés | plages écaillées de 5 à 40 cm |
| `dalle_usee` | trottoirs anciens | dalles d'environ 65 x 48 cm |

- `enduit_tombe` et `enduit_torchis` se répètent à l'œil dès 6 m de mur : les garder pour un petit pan ou un soubassement. Quand une photo montre la forme des plaques, mieux vaut les découper dans le mur (`blender/krut/ancien.py`) sur un fond `gres_moellon` ou `torchis`.
- `planche_noircie` a ses planches debout, selon v, contrairement aux autres bois.

## Sources

Tous les scans sont en CC0, de Poly Haven (`ph`) et ambientCG (`acg`). Identifiant, adresse et licence de chacun : champ `sources` de `data/materials.json`. Les matières sans source sont des œuvres originales du projet (`license: "projet"`) : elles suivent la licence du dépôt, qui reste à choisir.

| Clé | Taille | Pixels | Origine |
|---|---|---|---|
| `enduit_lisse` | 3,2 m | 1024 | `ph:plastered_wall_04` |
| `enduit_ancien` | 4,0 m | 2048 | `ph:plastered_wall_03` |
| `brique` | 2,6 m | 2048 | modélisée, grain de `ph:rock_surface` |
| `gres_taille` | 3,25 m | 2048 | modélisée, grain de `ph:rock_surface`, `ph:red_sandstone_pavement` |
| `gres_moellon` | 2,0 m | 1024 | `ph:yellow_stone_wall` |
| `pierre_claire` | 2,0 m | 1024 | `ph:sandstone_blocks_08` |
| `beton` | 2,0 m | 1024 | `ph:concrete_wall_006` |
| `carrelage` | 1,2 m | 1024 | modélisée |
| `bardage_bois` | 2,0 m | 1024 | `ph:wooden_planks` |
| `bois_colombage` | 1,8 m | 2048 | `ph:rough_wood` |
| `bois_peint` | 1,2 m | 1024 | `acg:PaintedWood009A` |
| `bois_brut` | 1,2 m | 1024 | `acg:PaintedWood007C` |
| `metal_peint` | 1,0 m | 1024 | modélisée |
| `metal` | 1,0 m | 1024 | modélisée |
| `fer_forge` | 0,8 m | 1024 | modélisée |
| `zinc` | 2,4 m | 1024 | modélisée |
| `cuivre` | 1,6 m | 1024 | `acg:Metal058C` |
| `verre` | 2,0 m | 512 | modélisée |
| `tuile_plate` | 4,08 m | 2048 | modélisée, grain de `ph:rock_surface`, `ph:grey_plaster_02` |
| `tuile_mecanique` | 2,8 m | 1024 | modélisée, grain de `ph:rock_surface`, `ph:grey_plaster_02` |
| `ardoise` | 2,64 m | 1024 | modélisée, grain de `ph:rock_surface` |
| `bitume` | 4,0 m | 1024 | modélisée |
| `gravier` | 2,0 m | 1024 | `ph:gravel_floor_02` |
| `vegetal` | 1,35 m | 1024 | `acg:Moss001` |
| `bac_acier` | 2,0 m | 1024 | modélisée |
| `pave_gres` | 4,1 m | 2048 | `ph:cobblestone_floor_08` |
| `pave_beton` | 2,0 m | 1024 | `ph:concrete_pavers_02` |
| `dalle_granit` | 1,8 m | 1024 | `ph:granite_tile_03` |
| `bordure_granit` | 2,0 m | 1024 | `acg:Granite005B` |
| `asphalte` | 4,6 m | 1024 | `acg:Asphalt020L` |
| `terre` | 3,0 m | 1024 | `ph:park_dirt` |
| `herbe` | 1,4 m | 1024 | `acg:Grass004` |
| `eau` | 6,0 m | 1024 | modélisée |
| `ecorce` | 1,6 m | 1024 | `ph:bark_willow_02` |
| `feuillage` | 1,6 m | 1024 | `acg:LeafSet010`, `acg:LeafSet013`, `acg:LeafSet014`, `acg:LeafSet023` |
| `tissu` | 0,54 m | 1024 | `ph:rough_linen` |
| `enseigne` | 1,0 m | 512 | modélisée |
| `enduit_vieux` | 4,5 m | 2048 | `ph:rough_plaster_broken`, `ph:grey_plaster_02`, reprises modélisées |
| `enduit_tombe` | 3,0 m | 1024 | `ph:rough_plaster_broken`, `ph:grey_plaster_02`, `ph:yellow_stone_wall`, cassures modélisées |
| `enduit_torchis` | 2,4 m | 1024 | `ph:rough_plaster_broken`, `ph:grey_plaster_02`, torchis modélisé |
| `torchis` | 2,4 m | 1024 | modélisée |
| `brique_ancienne` | 3,65 m | 2048 | `ph:worn_brick_wall` |
| `planche_noircie` | 2,0 m | 1024 | `ph:weathered_planks` |
| `tuile_ancienne` | 4,08 m | 2048 | modélisée, grain de `ph:rock_surface`, `ph:grey_plaster_02` |
| `bois_ecaille` | 1,5 m | 1024 | `ph:wood_peeling_paint_weathered` |
| `dalle_usee` | 2,0 m | 1024 | `ph:stone_pavers` |
