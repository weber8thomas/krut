# Rue vivante : contrat (preuve 2026 faite, le reste à construire)

Demande du propriétaire (26 décembre 2026) : un environnement « beaucoup plus vivant et mouvant » : arbres, lumière, voitures qui roulent, passants. Elle remplace l'ancienne règle « pas de personnage ». Temps réel dans `web/rue.html`, pas un film.

## Ce qu'on reprend de Gary Cao

Source : `github.com/garycaogan/gary-hometown-3d` (code MIT, scène et textes CC BY 4.0). Film Blender calculé hors ligne, sans personnage : on reprend la méthode, pas le code.

- Au moins 5 vraies photos avant de faire un objet, au moins 5 tours « rendre, regarder, corriger les 3 défauts les plus visibles ». Effort réparti selon la distance et le temps à l'écran. Ce qui reste faux est retiré.
- **Lumière mesurée** : sur 52 photos, le mur à l'ombre est 0,7 à 1,8 diaphragme sous le mur au soleil, et un peu bleu. C'est ce réglage qui a le plus apporté.
- **Vent** : bruit lent qui avance dans la direction du vent (rafales) ; tronc immobile, branches fines plus rapides, feuille qui suit sa branche avec son propre tremblement (environ 5 mm au milieu de la distribution).
- **Feuilles** : à contre-jour vives et jaunes, de face gris-bleu (reflet du ciel) ; au moins 10 formes ; teinte variable d'une feuille à l'autre.
- **Saleté dirigée** : coule sous corniches et appuis, monte du pied de mur, grandes zones propres entre les deux.
- Couleurs peu saturées (médiane 15 à 23 %).

## Travaux

Code nouveau dans `web/src/rue/vie/`, un fichier par sujet. Réglage `?vie=0` pour tout couper et comparer.

1. **Arbres** (`matieres.ts`, `feuillage()`, souffle uniforme aujourd'hui) : rafales qui traversent la rue, amplitude selon l'épaisseur, contre-jour, variété, feuillage proche plus fin. Garder la vitesse écrite dans `mrtNode`, vent compris si possible. Quelques feuilles tombent ou glissent au sol.
2. **Lumière** : nuages qui passent devant le soleil, lentement, avec ombre qui balaie la rue. Rapport soleil/ombre mesuré et tenu dans la fourchette. Ombres de feuillage mouvantes : un masque animé suffit.
3. **Voitures** : 1 ou 2 à la fois, de temps en temps, pas un flux. Trajet sur une courbe dans l'axe de la voie, sens réel de circulation vérifié en 2026, supposé et noté en 1932. Vitesse 15 à 25 km/h, moins en 1932 ; roues qui tournent sans glisser, roues avant braquées, ralentissement en virage et devant un passant ou la caméra. Conducteur au moins en silhouette derrière la vitre. Entrée et sortie masquées par un angle de rue, jamais par une apparition. 1932 : berline, camionnette, charrette, vélos ; un vélo ne roule jamais sans cycliste.
4. **Passants** : 4 à 8 par époque, à plus de 3 m de la caméra d'abord. Pied posé qui ne glisse pas, départs décalés, tailles et allures variées, ils s'évitent et contournent la caméra. Trottoir et traversées seulement.
   - 2026, piste : Microsoft Rocketbox, 115 personnages articulés, licence MIT, 417 animations. Page du dépôt lue ; présence d'une marche, poids et niveau de détail **à vérifier** avant de choisir. Autre piste : « Nathan Animated 003 » de Renderpeople sur Sketchfab, CC BY.
   - 1932 : aucun modèle libre convaincant trouvé. Adapter les vêtements (manteau, chapeau, casquette) et noter « supposé ».
   - Personne réelle reproduite : non. **Si le résultat fait poupée à 5 m, on n'en met qu'au loin, ou pas.** Le propriétaire a dit « peut-être ».
5. **Son** : seulement après accord.

## Points techniques

- Mobiles : liste dans `Decor`, mise à jour dans `dessine()` avant `img.dessine()`, posés avec `installe()` pour être précompilés.
- Lumière : sans UV1, `ecl.irradiance()` lit les sondes à la position courante. Ne pas cuire ces objets ; retirer du lot cuit tout véhicule appelé à rouler, sinon son ombre reste au sol.
- Vitesse pour le lissage temporel : automatique pour un `Mesh` si `matrixAutoUpdate` reste actif ; à écrire soi-même pour instances, os et déplacements en shader. Sinon, traînées.
- Ombres : les deux cartes du soleil sont fixes. Ajouter une petite carte pour les seuls mobiles, multipliée dans `shadowNode` de `soleil.ts`, et une ombre de contact par temps couvert.
- Reflets : masquer les mobiles pendant le calcul des sondes.
- Budget en plus par époque : 150 000 triangles affichés, 8 Mo, 2 ms par image sur M1 Max (à mesurer par le propriétaire avec `?bench`). Chargé après la rue, sans retarder la première image.

## Recette

- Vidéo ou suite d'images de 5 s par sujet et par époque, regardée avant de conclure.
- Aucune traînée derrière une voiture ou un passant ; aucun pied ni pneu qui glisse ; aucune collision en 10 min simulées.
- Aucun programme compilé pendant la marche.
- `prefers-reduced-motion` coupe les mouvements.
- Sources et licences dans `data/rue/sources-vie.json`, crédits affichés.
