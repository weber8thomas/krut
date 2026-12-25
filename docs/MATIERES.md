# Matières

54 matières répétables : les 39 clés de `docs/CONTRAT.md`, 9 matières anciennes pour les époques passées, et six sols ajoutés (`pave_gres_roule`, `pave_autobloquant`, `dalle_beton`, `pave_eventail`, `terre_herbe`, `potager`). Chacune a trois images dans `assets/textures/` : albédo, normales, ORM (occlusion, rugosité, métal).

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

**Images de 4096 px** (`px_site` dans `data/materials.json`). `assets/textures/` n'en garde qu'une copie de 2048 px, pour Blender et pour le poids du dépôt. L'original va dans `$KRUT_MAT_WORK/maitres/`, d'où `--web` tire le jeu complet. Si l'original manque, le site reçoit la version de 2048 px et le programme le dit : le refaire avec `pipeline/materials.py <clé>`. Jeu allégé : 512 px. Une matière qui couvre plus de six mètres y reste en 1024 px, avec ses normales à demi-définition. Dans ce jeu, la carte ORM des surfaces de trois mètres et plus est à demi-définition. `potager`, `terre_herbe` et `herbe`, tout en grain fin, ont des normales à demi-définition partout (`demi` dans `DEFS`), sinon chacune pèserait deux fois un pavé.

**Toits et murs** (`loin` dans `DEFS`) : treize matières que l'œil n'approche pas comme un sol ont des normales à demi-définition et, au-delà de 1024 px, une ORM au quart. L'albédo ne change pas. Écart mesuré à la distance la plus proche (murs à 3 m, toits à 8 m) : 0,5 à 2,9 niveaux sur 255 en moyenne. Les sols, les bordures et `gres_taille`, où marches et seuils prennent leur grain, gardent toute leur définition.

## Budgets

| Dossier | Limite |
|---|---|
| `assets/textures/` | 80 Mo |
| `web/public/textures/full/` | 60 Mo |
| `web/public/textures/lite/` | 6 Mo |

## Choix tirés des photos

- **Brique** : les façades redressées du quartier montrent des boutisses (petits côtés), pas des panneresses de 25 cm. Module 13 x 7,65 cm, joints sombres en retrait, écart de clarté d'environ 6 % d'une brique à l'autre.
- **Tuile plate** : écaille de 17 cm, pureau de 14,6 cm, double recouvrement. Terre cuite brune, voile sombre, mousse dans les joints.
- **Grès taillé** : assises de 30 à 35 cm, joints discrets, car les encadrements portent déjà leurs propres joints.
- **Asphalte** : gravillons gris de 4 à 12 mm serrés dans un liant plus sombre, d'après le sol de 2026. Fissures, rustines et traces de roues n'y sont pas : elles se répéteraient. Elles viennent du sol (`ground.py`), en teinte ou en morceaux.
- **Pavés de béton** : `pave_beton`, rangs de 20 x 21 cm, d'après la rue Sainte-Madeleine ; `pave_autobloquant`, pavés à bords ondulés, d'après la rue du Renard-Prêchant et la rue des Bouchers ; `dalle_beton`, grandes dalles rosées de 40 x 30 à 65 cm, d'après la rue d'Austerlitz et le quai des Bateliers.
- **Pavés de grès** : modèle, la place Sainte-Madeleine en 2026 (panorama de l'Eurométropole, `284dcbbe`). Pierres gris-bleu usées, quelques brunes et roses ; joints larges de terre brune, de sable et de mousse, plus clairs que les pierres ; rangs de 15,3 cm. La teinte se règle sur la bordure de granit voisine : les pavés ont la moitié de sa clarté. `paves.py` découpe les pierres entières de sept scans, écarte celles qu'on reconnaîtrait, et en pose environ 1 700, une par une, retournées et tournées au hasard. Au loin, c'est l'écart de couleur entre pierres et joints qui compte : `marbre` tache les joints de brun, de vert et de sombre sur un à six centimètres, sinon ils font des traits jaunes sur un fond bleu. Teinte mesurée : `#797566`. Une teinte plus claire ou plus beige écrite dans le sol fausse la matière.
- **Pavés roulés** (`pave_gres_roule`) : les mêmes pierres sur les chaussées d'avant 1978, d'après la rue des Bouchers en 1941 et 1942. Pierres serrées, joints de sable fins, mousse rare, dessus aplatis et polis par les roues. Teinte supposée, un peu plus claire que `pave_gres`. La version moussue reste pour 2026, les cours et les bords peu passants.
- **Pavés en éventail** (`pave_eventail`) : le parvis de Sainte-Madeleine en 2026 (même panorama). Pierres de 8 à 10 cm, gris beige, quelques-unes rosées, en arcs superposés de 2 m de large ; rangs de 10 cm, plus minces aux bouts de l'arc. Teinte mesurée par rapport aux pavés de grès voisins : `#8f8a78`. Les arcs montent vers v croissant.
- **Terre et herbe** (`terre_herbe`) : la même terre battue que `terre`, avec des touffes d'herbe rase et usée sur un tiers environ.
- **Herbe** (`herbe`) : un pré ou un terrain vague, pas un gazon. Quatre mètres de côté : herbe dense, herbe sèche et terre usée en plages de 10 à 60 cm, touffes de 10 à 30 cm, rosettes de pissenlit et de plantain, brins couchés. Les grandes plages, de deux à dix mètres, viennent du site (`variation` : clarté 0,32, chaleur 0,08) : dans l'image, elles se reverraient à chaque répétition. Teinte mesurée sur le mélange : `#716f4b`. Une teinte plus verte écrite dans le sol rend tout le pré vert vif, terre comprise.
- **Herbes folles** : ce ne sont pas des images. `blender/krut/herbes.py` pose de vraies touffes, voir plus bas.
- **Potager** (`potager`) : douze rangs tous les 33 cm, laitues, choux, poireaux, carottes, haricots, semis et un rang de terre nue. Les rangs suivent u : le sol doit tourner la matière dans la longueur de la planche. Les cultures sont supposées. La teinte mêle terre et feuilles : ne pas l'écrire verte ou brune dans une fiche, garder celle de la matière.
- **Pas des pavés** : quarante rangs de 20,5 cm sur 8,2 m. `blender/krut/ground.py` connaît ce pas (`ROW`) et ramène les rangs à la mesure prise sur photo, vers 15,5 cm. Changer l'un oblige à changer l'autre : `tests/test_materials.py` le vérifie. Les détails (mousse, grains, brins) sont à l'échelle pour des rangs de 15,5 cm.

## Herbes folles

`blender/krut/herbes.py`, appelé par `trees.build`, au premier niveau de détail seulement. Brins, rosettes et orties en vrais triangles, avec la matière `feuillage` prise sur une foliole pleine de l'atlas : aucune image de plus. Densités et espèces sont supposées.

- **Où** : le long des murs (emprises de `web/scripts/plan.json`), des garde-corps et des haies, autour des troncs, et en semis dans l'herbe, la terre et le gravier. Jamais sur une chaussée, un caniveau, l'eau ou dans un bâtiment.
- **Combien** : selon la matière et la classe de la face (`SEMIS`, `PIED`, `CLASSE`), et l'époque (`ENTRETIEN`). Le semis s'éclaircit entre 10 et 28 m d'une rue. Au plus 300 triangles dans chaque carreau de 10 m².
- **Le sol corrige** : une face qui porte l'attribut facultatif `herbe` multiplie cette densité. 0 : cour balayée ; 1 : valeur par défaut ; 2 : friche.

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
| `dalle_usee` | trottoirs anciens | dalles de 45 à 90 cm, usées et fendues |

- `enduit_tombe` et `enduit_torchis` se répètent à l'œil dès 6 m de mur : les garder pour un petit pan ou un soubassement. Quand une photo montre la forme des plaques, mieux vaut les découper dans le mur (`blender/krut/ancien.py`) sur un fond `gres_moellon` ou `torchis`.
- `planche_noircie` a ses planches debout, selon v, contrairement aux autres bois.

## Sources

Tous les scans sont en CC0, de Poly Haven (`ph`) et ambientCG (`acg`). Identifiant, adresse et licence de chacun : champ `sources` de `data/materials.json`. Les matières sans source sont des œuvres originales du projet (`license: "projet"`) : elles suivent la licence du dépôt, qui reste à choisir.

| Clé | Taille | Pixels | Origine |
|---|---|---|---|
| `enduit_lisse` | 3,2 m | 1024 | `ph:plastered_wall_04` |
| `enduit_gratte` | 1,28 m | 1024 | grains modélisés, `ph:plastered_wall_04` |
| `gravillon_lave` | 1,28 m | 1024 | galets modélisés, `ph:concrete_wall_006` |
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
| `pave_gres` | 8,2 m | 2048, 4096 sur le site | pierres de `ph:cobblestone_floor_05`, `ph:cobblestone_05`, `ph:cobblestone_01`, `ph:cobblestone_floor_07`, `ph:cobblestone_floor_08`, `ph:cobblestone_floor_04`, `ph:mossy_cobblestone` ; joints de `ph:gravel_floor_02`, `acg:Moss001` |
| `pave_gres_roule` | 8,2 m | 2048, 4096 sur le site | comme `pave_gres` |
| `pave_beton` | 4,0 m | 2048 | modélisée, `ph:rock_surface`, `ph:gravel_floor_02`, `acg:Moss001` |
| `pave_autobloquant` | 4,0 m | 2048 | comme `pave_beton` |
| `dalle_beton` | 4,0 m | 2048 | comme `pave_beton` |
| `dalle_granit` | 4,0 m | 2048 | comme `pave_beton` |
| `bordure_granit` | 4,0 m | 2048 | comme `pave_beton` |
| `asphalte` | 4,0 m | 2048 | modélisée |
| `pave_eventail` | 4,0 m | 2048 | comme `pave_gres` |
| `terre` | 3,0 m | 2048 | `ph:park_dirt` |
| `terre_herbe` | 3,0 m | 2048 | `ph:park_dirt`, `acg:Grass004`, `acg:Foliage007` |
| `potager` | 4,0 m | 2048 | `ph:park_dirt`, `acg:LeafSet016`, `acg:LeafSet024`, `acg:LeafSet025`, `acg:Foliage008` |
| `herbe` | 4,0 m | 2048 | `acg:Grass004`, `ph:withered_grass`, `ph:sparse_grass`, `acg:Foliage001`, `acg:Foliage006`, `acg:Foliage007`, `acg:LeafSet022`, `acg:LeafSet026` |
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
| `dalle_usee` | 4,0 m | 2048 | comme `pave_beton` |
