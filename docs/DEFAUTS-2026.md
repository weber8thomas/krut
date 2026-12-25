# Défauts de méthode révélés par 2026

Relevés en comparant les façades d'aujourd'hui aux photos de rue. À corriger dans le kit avant de reprendre les époques anciennes.

| Domaine | Défaut | Fréquence (lot 1, 19 à 35 rue de la Krutenau) |
|---|---|---|
| Lumière | Dominante bleue à l'ombre : venait de l'outil de comparaison, pas du site. **Corrigé** | 8 sur 8 |
| Calage | Panoramas 2026 décalés d'environ 0,65 m en hauteur et penchés de 2 à 3° | 8 sur 8 |
| Kit | Seuils clairs et marches ajoutés d'office. **Corrigé** : marche seulement si la rue est 22 cm plus bas | 8 sur 8 |
| Kit | Persiennes qui cachent l'encadrement. **Corrigé** sauf environ 100 vantaux sur 4 219, faute de mur | 5 sur 8 |
| Kit | Ferronneries, consoles et portes sculptées trop lourdes en triangles. **Allégées** de 30 à 60 % | 4 sur 8 |
| Matières | Crépi à grain et gravillon lavé absents. **Ajoutés** : `enduit_gratte`, `gravillon_lave` ; restent à poser dans les fiches | 4 sur 8 |
| Toits | Tuiles deux fois trop vives et presque toutes de même clarté. **Corrigé** : saturation médiane de 26 à 19 | 265 versants mesurés |
| Matières | Grès trop rouge ; bois sombres trop noirs | 3 sur 8 chacun |
| Toits | Toit de la maquette faux ou sans brisis | 3 sur 8 |
| Kit | Lucarnes de brisis posées trop haut ; trait de mur entre porte et vitrine. **Corrigé** ; reste H0122 | 2 sur 8 chacun |

Autres lots : ferronneries de balcon trop simples et chaînes d'angle trop lisses (46 rue de la Krutenau).

À éclaircir : les contrôles des états vieillis ont échoué une fois (5 cas), puis réussi sans changement connu.

## Sols, quais et mobilier

LiDAR sur tout le quartier ; photos comparées en 8 vues. Chaussées et trottoirs sont justes : moins de 1 cm d'écart médian, 3 à 5 cm au 95e centile.

| Domaine | Défaut | Étendue |
|---|---|---|
| Cours | Murs et rampes lissés dans une même face ; remède : le découpage fait aux Bains | 118 endroits, 1 656 m² |
| Quais | Talus traités en trottoir ou en îlot, surtout rive gauche et en aval | 22 endroits |
| Marquages | Livraison, vélos et doubles lignes absents | 5 vues sur 8 |
| Potelets | Posés par règle : inventés ou manquants | 2 vues sur 8 |
| Revêtements | Caniveau en pavés ou trottoir en enrobé mal rendus | 2 vues sur 8 |
| Arceaux | Du mauvais côté de la rue, vers (379 ; 298) | 1 vue sur 8 |

Contrôles à reprendre : `test_trottoir_jusqu_au_mur` (époques passées, après les nouveaux contours de la rue de la Krutenau), `caserne-cour-1900` (attend H0287), `test_herbes::test_le_sol_decide` (matière `terre_herbe`).

## Murs sans relevé

Mesuré sur 1 295 murs de rue automatiques : 435 n'avaient aucune ouverture au rez-de-chaussée, et 146 presque aucune fenêtre à l'étage, cachée par les arbres sur la vue aérienne. **Complété** par `pipeline/rez.py` dans 478 bâtiments : commerces et entrées d'OpenStreetMap, le reste aligné sur les étages. Tout est noté supposé (certitude 1), et une façade relevée d'après photo l'emporte. Reste à faire : 130 commerces sans mur proche.

## Passe du 25 décembre, comparée aux photos

- **Murs mitoyens absents** derrière une maison remodelée en retrait : corrigé, les voisins sont désormais ceux qui sont construits (`assemble.across`).
- **Façades plus hautes que leur toit** : 433 murs sur 1 859 dans l'échantillon, des lucarnes étaient cachées. Corrigé (`facade_auto.capped`).
- **Chaussée à facettes** : lumière calculée triangle par triangle. Corrigé (`bake._planes`, sols regroupés par carreaux de 24 m).
- **Contrôle des trous** : `tools/check_trous.py`, 0,27 % des rayons touchent un envers. Reste un pignon ouvert, 2B812784 (B037).
- **Reste à faire** : sol nu au-delà des limites en vue aérienne, voitures garées rares, marquages jaunes et zigzags de la rue de la Krutenau.
