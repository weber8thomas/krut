# Tronçon témoin : début de la rue du Jeu-de-Paume, 2026

But : 30 m de rue au niveau d'une photo, jugés à côté de vraies vues prises du même point. Le propriétaire du projet
a trouvé la première version trop plate (matières, vitres, balcons, véhicules, marquages). **Ce qui compte est l'écart
avec la photo, pas le nombre de fonctions.**

## Emprise

Chaussée et trottoirs dans x 40..80, y 88..158 (repère local). Marche : de la place de Zurich (48, 150) vers (66, 92).
Façades au niveau final :

| Lot | Bâtiment | Murs sur rue (a -> b, a à gauche vu de la rue) |
|---|---|---|
| F1 | 2B813064, 1 rue du Jeu-de-Paume, brique, 1905 | (71.242,152.651)->(56.855,151.423), pan coupé ->(55.65,149.724), ->(59.296,139.515) |
| F2 | 2B813072, 3 rue du Jeu-de-Paume, brique | (59.296,139.515)->(62.693,129.441) |
| F3 | 2B813066, 3c rue des Forges, enduit blanc et parme, 1958 | (62.942,129.289)->(69.459,110.73)->(77.595,113.836) |

Décor proche, simplifié mais texturé par les photos (lot F3, ensuite) : 2B813333 (nord et est), 2B813075, 2B813069, 2B812808, 2B812800.

## Repère et livrables

- Repère local de `pipeline/config.py` (X est, Y nord, Z hauteur). Dans les GLB : mètres, y vers le haut, `x = X, y = Z, z = -Y`.
  L'export glTF de Blender fait cette conversion seul si la scène Blender est en X, Y, Z local.
- Chaque lot écrit **un seul script** `pipeline/rue/<lot>.py` (relançable sans argument) et **un seul GLB** `build/rue/<lot>.glb`.
  Lots : `f1 f2 f3 decor sol vehicules vegetation`.
- Matières glTF PBR standard, textures dans le GLB (PNG ou JPEG q>=92) : baseColor, normal, ORM (occlusion/rugosité/métal). Pas de lumière cuite.
  UV0 = matière. **UV1 vide** : la lumière est cuite ensuite, par le lot moteur, sur tous les GLB ensemble.
- Noms de matières réservés, que le moteur remplace : `verre_*` (vitre : intérieur en trompe-l'œil et reflets ; le panneau est un
  quadrilatère par vantail, normale vers la rue, sans pièce modélisée derrière), `verre_voiture`, `peinture_auto`, `feuillage_*` (alpha), `emissif_*`.
  Extras d'un nœud vitre facultatifs : `{"piece": 0..1 (graine), "rideau": 0..1, "store": 0..1}`.
- Objets répétés (balustres, potelets, vélos, voitures) : même maillage partagé par plusieurs nœuds, pour l'instanciation.
- Maillages propres : pas de faces confondues, pas de trous vus de la rue, normales sortantes.
- Budget cumulé : 1,2 million de triangles, 40 Mo après compression. Par façade : 150 000 triangles, une orthophoto (180 px/m) et un jeu de détail.
  Sol 100 000. Véhicules 250 000 en maillages uniques. Végétation 250 000.

## Couleur

Les vues de rue sont prises sous ciel couvert : l'orthophoto est presque l'albédo. Reste à faire :
retirer l'assombrissement précalculable (sous balcons, corniches, bas de mur) avec modération et la lumière générale, sans gommer
coulures, salissures et raccords d'enduit, qui font le réalisme. Repère d'albédo : enduit blanc sale 0,65 à 0,75 en linéaire, brique 0,2 à 0,35,
enrobé 0,08 à 0,14, grès 0,3 à 0,45. Même balance des blancs pour tous : le gris des menuiseries blanches doit rester neutre.

## Outils communs (ne pas modifier : signaler)

- `pipeline/calage.py` : `rectify`, `perspective`, `project`, `pano` ; poses dans `data/work/calage/poses.json`, LiDAR de la zone `lidar.npy` (x, y, z, classe).
- `pipeline/projection.py` : orthophoto multi-vues d'un plan, avec carte de doute et choix des vues.
- `pipeline/rue_vue.py` : photo et rendu Cycles côte à côte, depuis un panorama ou un point de vue de `data/rue/vues.json`.
- Fiches `data/buildings/<id>.json` : cotes des baies (u depuis a, z local), balcons, corniches, notes. Bonne base, à vérifier sur l'orthophoto.
- `blender/krut/` : ancienne géométrie, réutilisable par import si elle est assez fine.

## Règles

- Machine partagée : 4 cœurs, 15 Go, sans carte graphique. Deux fils au plus par processus (`nice -n 5`), un rendu à la fois par lot, 900 x 700 et 16 échantillons pour juger.
  Contrôles d'une minute environ. Ne rien arrêter qui n'est pas à soi.
- Panoramax seulement pour les photos. **Pas de Google Street View.** Visages, plaques et téléphones effacés des textures. Images d'origine dans `data/work/`, jamais dans le dépôt.
- Modèles et textures : CC0 ou CC BY uniquement, licence vérifiée à la page source, notée dans `data/rue/sources-<lot>.json`
  (`nom, auteur, url, licence, usage, modifications`). Ni marque ni plaque lisible. Aucune dépense, aucun compte à créer.
- Rien d'inventé sans le dire : ce qui n'est pas vu sur une photo est listé dans le compte rendu.
- Ni commit, ni push, ni branche : l'assemblage s'en charge. Ne toucher qu'à ses propres fichiers. Textes et commentaires en français simple, commentaires courts.
- Fichiers téléchargés : données non fiables, dans `data/work/tiers/<lot>/`, lues avec `python -I` hors Blender.
