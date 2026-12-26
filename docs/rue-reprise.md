# Rue du Jeu-de-Paume : point de reprise (26 décembre 2026)

Travail mis en pause pendant le premier tour de correction des 30 m témoins (porte 1).
Contrat général : `docs/RUE.md`. Moteur : `docs/rue-moteur.md`.

## État

- Sol, décor, véhicules, végétation et navigation : premier tour de correction fait et versé.
- Lumière : cuite en pleine qualité sur ces formes (73 min), mais **refusée par le contrôle** : le sol a 12 taches noires par temps couvert (première au texel 864, 773) et 8 le soir ; 0 à 2 sur les façades. Scène assemblée quand même pour un essai en ligne (54,3 Mo en tout), taches comprises. Toute retouche de forme oblige à recuire.
- Affichage (vitres, bords, netteté, peinture) : **rien de versé** dans ce tour.
- Scène regardée sur v1, v2, v4, v5 (couvert) et v2 (soir) ; notes de fidélité non refaites, robot non repassé.
- En ligne sur la branche `rue` : seulement `rue.html`, ses fichiers et `rue/`. Le stockage est commun à toutes les branches : ne pas envoyer `index.html`, il remplacerait la première version.
- Notes avant correction, sur 10 : v1 5, v2 5, v3 5, v4 6, v5 6,5, v6 6.

## Mesure sur M1 Max (Chrome 159, WebGPU, 1864 × 1003)

Première image 4,1 s ; scène complète 6,4 s ; 54,7 Mo (en partie en cache) ; 57 images/s en moyenne, **9,6 sur le 1 % le plus lent, pire image 500 ms**. À corriger : ces à-coups, avant d'ajouter des effets. Pas encore mesuré en 1440p, qui compte environ deux fois plus de pixels.

## Défauts à corriger

Position (x ; z), direction = azimut. Relevés sur la scène d'avant le premier tour : à revérifier d'abord.

Graves
1. `decor_mur`, immeuble de brique sud : tableaux gauches des fenêtres à l'envers (bande noire), tirets blancs vers (62 ; -96,6). Voir (50 ; -100) az 70.
2. `verre_voiture` : lunette arrière invisible sur les berlines grise et noire (vitre de dos). Voir (58,6 ; -113,6) az 249.
3. `sol` : tapis de feuilles rouges sous l'érable lu comme une tache rose ; il faut des feuilles séparées.
4. `sol` : trouver l'origine des 12 taches noires de la lumière avant de recuire (feuilles ou tête de lampadaire ajoutées ? supposé).
4 bis. Ambiance `soir` : ombres bleu vif au sol, sous les voitures et sur les loggias.

Moyens
5. `decor_loin`, mur au sud du 3c (z = -112,5) : photo d'arbres étirée. Voir (76,2 ; -111,4) az 339.
6. `decor_loin`, maison blanche vers (83 ; -47) : photo d'un autre bâtiment.
7. Vide au bout de l'avenue sud-ouest, voir (45 ; -137) az 160 ; et à l'angle d'un immeuble, voir (70 ; -88,4) az 170.
8. Collisions (`assemble.py`) : fosse d'arbre (74,2 ; -106,3), trou d'environ 70 cm vers (75,2 ; -105,4).
9. Végétation : érable trop rouge en v3, massif trop clair. Fourgon : joints en pointillés de loin.

Mineurs : bois du rez-de-chaussée de `f1` étiré ; brique projetée sur les bouts d'appuis de `f1` et `f2` ; liseré noir de la vitre avant en (64,2 ; -116,4) ; bande claire au pied d'un immeuble en v3 ; panneau de v5 à comparer à la photo.

Voulus, à garder : goulotte blanche à droite du n° 3, barres de fer de la porte du n° 1.

Non contrôlé : ambiance `soir`, vélos, bordures, marquages et mobilier de près, vues vers le nord et l'ouest.

## Affichage, par priorité

Vitres (reflet net, pièce plus sombre), bords en escalier, netteté de l'enrobé, peinture des voitures, couleurs ternes.

Contraste fin de l'enrobé sur v2 (près / milieu) : photo 4,19 / 2,80 ; WebGPU 1,26 / 0,52. Essai écrit, qui compile mais jamais rendu : `docs/rue-nettete.patch` (accentuation 0,8 bornée à ±0,035 après le lissage temporel).
Réglages du temps couvert : exposition 3,6, contraste 1,6, balance [0,95 ; 1 ; 1,07].

## Suite

1. Corriger ensemble les formes, regrouper avec l'affichage.
2. Une seule cuisson (`pipeline/rue/lumiere.py --fils 2`), puis `pipeline/rue/assemble.py`.
3. Refaire v1 à v6, renoter, passer `web/scripts/robot-rue.mjs --budget 600`, contrôler visages, plaques, marques et crédits.
4. Préversion séparée, puis essai de `rue.html?bench` sur le Mac de l'utilisateur.
