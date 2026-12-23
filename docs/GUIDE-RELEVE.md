# Guide de relevé des façades

But : décrire chaque façade sur rue pour qu'elle soit reconnaissable par quelqu'un qui passe devant tous les jours.

## Ce dont on part

Pour chaque bâtiment, `data/work/facades/<id>.json` liste ses façades vues de la rue. Pour chacune :

- `<clé>.jpg` : planche cotée. À gauche le gabarit de la maquette (flou, mais à sa place), puis deux photos ajustées. Grille d'un mètre : `u` en bas, `z` (altitude locale) à gauche.
- `<clé>a.jpg`, `b`, `c` : photos en pleine résolution, 60 pixels par mètre. À découper pour voir de près les détails.
- `ground` et `eaves` : pied de façade mesuré au LiDAR, haut du mur d'après la maquette. `eaves` peut inclure un brisis de toit : vérifier sur la photo.

Planches manquantes : `cd pipeline && python facades.py <îlot ou id>`.

## Méthode

1. Lire la planche. Si le gabarit et la photo se contredisent, le gabarit donne la position, la photo donne la forme. Un `fit` nul signale une photo non ajustée.
2. Compter étages et travées. Reporter la même cote pour les baies alignées : on relève un ordre architectural, pas du bruit de mesure. Garder les vraies irrégularités, fréquentes sur les maisons anciennes.
3. Regarder de près une fenêtre de chaque type, chaque porte, chaque vitrine, la corniche, les angles, les ferronneries.
4. Colombages : relever chaque pièce visible, dans l'ordre poteaux, sablières, décharges, potelets.
5. Couleurs : prélever sur une zone éclairée et propre, puis corriger l'ombre et la dominante.
6. Écrire la fiche, lancer `pipeline/validate.py <id>` puis `pipeline/check_facade.py <id>`, ouvrir le résultat, corriger jusqu'à ce que les cadres tombent sur les baies (écart visé : 10 cm).

## Repères

| Élément | Ordre de grandeur |
|---|---|
| Fenêtre courante | 0,9 à 1,2 m sur 1,5 à 2,1 m |
| Étage 19e et 1900 | 3,0 à 3,6 m |
| Étage ancien à colombages | 2,3 à 2,7 m |
| Encadrement en grès | 0,14 à 0,22 m, saillie 2 à 6 cm |

- Une partie cachée (arbre, camion) se déduit de la travée voisine. Certitude 3 pour la façade si plus d'un tiers est caché, 4 si un peu, 5 si tout est vu.
- Volets roulants : `open` = 1 si relevé. Mettre 1 par défaut, quelques-uns à mi-course là où la photo le montre.
- Enseignes : relever les commerces visibles sur la photo la plus récente. Pas de plaque de nom de personne, pas de sonnette, pas de graffiti nominatif.
- Personnes et plaques d'immatriculation : jamais décrites.
- `address` : numéro et rue lisibles sur la photo ou dans OSM. `states` : au moins l'état actuel, `from` = année de construction si elle est sourcée. La date BD TOPO (`bt_date_d_apparition` dans `data/work/buildings.gpkg`) est indicative : certitude 2 si elle est seule.
