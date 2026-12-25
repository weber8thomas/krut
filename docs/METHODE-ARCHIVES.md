# Reconstituer un bâtiment disparu d'après ses photos

But : depuis la place du photographe, la reconstitution et l'archive doivent montrer la même maison. La photo commande. Le cadastre et les vues aériennes fixent l'emprise, la photo tout le reste.

Lancer depuis la racine, avec `PYTHONPATH=pipeline:blender`.

1. **Relever des points.** `pipeline/pose.py lire <image> [x0 y0 x1 y1 --k 3]` gradue la photo en pixels. Les écrire dans `data/poses/<image>.json`. Repères sûrs, dans l'ordre : égouts, faîtages et angles des bâtiments encore debout (`shell.load(id)["v"]`, LiDAR), angles du cadastre au pied des murs, flèche de la cathédrale (x = -438,7, y = 381,75, pointe à 151,3 d’altitude locale, mesurée sur le LiDAR 2025).
2. **Caler la prise de vue.** `pipeline/pose.py caler <image> --ecrire`. Viser moins de 1 % de la largeur d'écart. Écarter un repère douteux plutôt que de tirer sur le calcul. L'appareil est à 1,4 à 1,8 m du sol, sauf preuve du contraire.
3. **Contrôler l'échelle** avec un objet connu : roue de vélo 0,70 m, porte 1,9 à 2,1 m, marche 0,17 m, volet, personne. Écart de plus de 5 % : le mur n'est pas là où le cadastre le met. Corriger l'emprise et le noter.
4. **Redresser et mesurer.** `pipeline/pose.py dresse <image> ax ay bx by z0 z1` donne la façade de face, quadrillée au mètre. `mesure` donne (u, z) d'un pixel. Relever chaque ouverture, bandeau, forget, descente, tache d'enduit, enseigne, lanterne.
5. **Écrire la fiche**, puis comparer : `pipeline/archive.py <image> --mix`. Troisième volet : contours du modèle en rouge sur la photo. Pour les essais, `pipeline/apercu.py <image> <sortie.jpg> [--zone x0 y0 x1 y1 --k 2]` donne le même contrôle en quelques secondes, sans lumière.
6. **Recommencer** jusqu'à ce que les arêtes tombent à moins de 15 cm et qu'un œil non prévenu reconnaisse la maison.

## Ce qui trahit une fausse vieille maison

- Toits trop droits : les vrais faîtages fléchissent, les pans se relèvent à l'égout (coyau), les rives ondulent.
- Tuiles neuves et toutes pareilles, sans mousse ni réparation.
- Murs unis : il faut l'enduit tombé, les reprises, les coulures, le bas du mur humide.
- Encadrements de grès partout : beaucoup de ces maisons n'ont qu'un cadre de bois mince.
- Fenêtres à grands carreaux : compter les petits bois sur la photo.
- Volets tous ouverts pareil : reprendre l'état de la photo.

## Règles

- Rien d'inventé là où une photo existe. Ce qu'aucune photo ne montre reste marqué supposé (certitude 1 ou 2).
- Les couleurs ne se lisent pas sur une photo en noir et blanc : garder « couleurs supposées », sauf dossier écrit.
- Un état par changement réel (démolition, surélévation, ravalement), daté et sourcé.
- Les photos protégées servent à mesurer, jamais à être copiées dans le dépôt.
- Aucun symbole nazi, aucune personne.
