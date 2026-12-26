# Moteur de rendu de la rue

## Chaîne

```
nice -n 5 env PYTHONPATH=pipeline python pipeline/rue/lumiere.py --fils 2   # cuit build/rue/*.glb (--vite : brouillon)
PYTHONPATH=pipeline python pipeline/rue/assemble.py                         # écrit web/public/rue/ (--ktx : textures KTX2)
```

`lumiere.py` ajoute une UV1 et écrit dans `build/rue/lumiere/` les cartes `couvert` et `soir`, les sondes, les ciels et `lumiere.json`. Il échoue s'il reste des taches noires. `assemble.py` compresse, fabrique la collision et la zone de marche, et écrit `scene.json`. Les deux prennent les GLB présents, sans exiger les autres.

## Lumière

- Unité : 1 = sol dégagé éclairé par le ciel seul. Une carte vaut (texel² x `echelle`) = éclairement / pi, soleil direct exclu.
- UV1 négative, véhicules et feuillages : lumière lue dans le volume de sondes (six directions par point).
- Le soleil de `soir` est une seule carte d'ombre, calculée une fois. `couvert` n'en a pas.
- `masses.bin` : bâtiments alentour. Ils font de l'ombre et ferment l'horizon ; les `noyaux` premiers triangles sont des volumes sombres derrière les façades modelées.
- Reflets : deux vues tout autour, prises dans la rue au chargement puis à chaque changement d'ambiance, corrigées par une boîte alignée sur la rue.

## Rue vivante (`web/src/rue/vie/`)

| Fichier | Rôle |
|---|---|
| `vent.ts` | un seul champ pour branches, feuilles et ombres du feuillage ; écrit aussi la vitesse de chaque sommet |
| `nuages.ts` | ombres de nuages : soleil direct jusqu'à -90 %, lumière cuite jusqu'à -30 % |
| `rail.ts`, `voitures.ts`, `passants.ts` | trajets, allure, roues, marche liée à la distance |
| `contact.ts` | ombre du ciel sous ce qui se déplace |

Fabrication : `pipeline/rue/trajets.py` (chemins et hauteurs, contrôle des distances) puis `pipeline/rue/vie.py` (écrit `build/rue/vie/vie.glb`, pris par `assemble.py`). `?vie=0` ou le réglage « moins d'animations » du système coupent tout ; `&pauvre` retire les ombres mobiles.

Ombres du soleil : quatre cartes. Large et proche, fixes ; feuillage, fixe mais lue décalée par le vent ; mobiles, refaite à chaque image. Calques 1 et 3 fixe, 2 feuillage, 4 mobiles. En WebGL2 : deux cartes fixes seulement.

Lissage : l'image d'avant est relue par une courbe de Catmull-Rom (`nette()` dans `image.ts`), sans quoi le feuillage au vent se brouille. La part d'image neuve suit le temps réel (0,2 s).

Vidéo d'essai, image par image : `web/scripts/essais/film.mjs`.

## Moteur (`web/src/rue/moteur/`)

| Fichier | Rôle |
|---|---|
| `index.ts` | classe `Moteur`, ajout progressif, soleil, sondes de reflet, définition variable |
| `lumiere.ts` | cartes, volume de sondes, ciel, reflets |
| `matieres.ts` | matières des GLB, grain à moins de 4 m, peinture auto, feuillage |
| `vitres.ts` | pièces en trompe-l'œil, rideaux, stores, ondulation du verre |
| `image.ts` | GTAO, lissage temporel avec mise à l'échelle, halo, courbe AgX, vignette, grain |

Exposition et contraste par ambiance : constante `RENDU` de `index.ts`. En WebGL2 : anticrénelage simple, ni GTAO ni lissage temporel.

Adresse : `&webgl` force le repli, `&definition=0.75` fige la définition, `&densite=1` les pixels par point, `&sonde=256&ombre=1024` allègent les essais sans carte graphique.

Pas de réflexions à l'écran (SSR) : les sondes suffisent aux vitres et aux voitures, pour un coût bien moindre.
