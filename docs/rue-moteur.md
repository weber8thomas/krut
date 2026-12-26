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
