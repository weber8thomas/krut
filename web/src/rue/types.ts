// Contrat entre le moteur (moteur/), la navigation (nav/) et le chargement (charge.ts) du tronçon témoin.
import type { Monde } from './nav/monde'
import type * as THREE from 'three'

/** Repère du site : x = X, y = Z, z = -Y, en mètres. */
export interface Pose {
  x: number
  y: number
  z: number
  /** Degrés depuis le nord, vers l'est. */
  az: number
  /** Degrés vers le haut. */
  el: number
}

export type Lumiere = 'couvert' | 'soleil'

/** Décrit par scene.json (web/public/rue/ ou rue-1932/), écrit par pipeline/rue/assemble.py. */
export interface SceneFile {
  version: 1
  /** GLB du tronçon, chargés dans cet ordre ; `premiere` : nécessaires à la première image ; `dernier` : invisibles à pied, chargés après les passants. */
  glb: { fichier: string; octets: number; premiere: boolean; dernier?: boolean; cartes?: Record<Lumiere, string>; echelle?: number }[]
  /** Voitures et passants, absents si rien ne se déplace. */
  vie?: { fichier: string; octets: number }
  /** GLB sans matière : triangles de collision simplifiés (sol et obstacles, noms `sol_*` et `mur_*`). */
  collision: string
  depart: Pose
  /** Points de vue de contrôle, repris de data/rue/vues.json. */
  vues: Record<string, Pose & { fov: number }>
  /** Contour au sol où l'on peut marcher, [x, z][]. */
  marche: [number, number][]
}

export type Epoque = '2026' | '1932'

/** La rue à une époque : ses maillages, sa lumière, ses reflets. */
export interface Decor {
  /** Ajoute un GLB déjà décodé (remplace les matières réservées, pose la lumière cuite). */
  ajoute(racine: THREE.Object3D, cartes?: Partial<Record<Lumiere, THREE.Texture>>, echelle?: number): Promise<void>
  /** Ajoute ce qui se déplace : maillages, squelettes et marches. */
  anime?(racine: THREE.Object3D, clips: THREE.AnimationClip[]): Promise<void>
  /** Calcule ombres et reflets par petits morceaux, puis dessine sans montrer : l'affichage est ensuite immédiat. */
  prepare(): Promise<void>
  /** Rend toute la mémoire. */
  libere(): void
}

export interface Moteur {
  readonly camera: THREE.PerspectiveCamera
  readonly api: 'webgpu' | 'webgl2'
  /** Poste modeste : une seule époque en mémoire, pas de comparaison. Connu après init. */
  readonly faible: boolean
  /** Pour reconnaître les textures compressées lisibles ici. */
  readonly renderer: unknown
  init(): Promise<void>
  /** Prépare un décor vide, d'après la lumière cuite du dossier. */
  decor(base: string): Promise<Decor>
  montre(d: Decor): void
  /** Coupe l'image en deux : le premier décor à gauche de `part` (0 à 1), le second à droite. Null : un seul décor. */
  compare(paire: [Decor, Decor] | null, part?: number): void
  lumiere(l: Lumiere, immediat?: boolean): void
  taille(w: number, h: number): void
  /** Dessine une image. dt en secondes, bouge : la caméra a bougé depuis la dernière. */
  image(dt: number, bouge: boolean): void
  mesures(): { appels: number; triangles: number; ms: number }
}

export interface Nav {
  /** À appeler une fois la collision chargée. */
  monde(monde: Monde, scene: SceneFile): void
  /** Avance d'un pas et place la caméra ; vrai si elle a bougé. */
  pas(dt: number): boolean
  va(p: Pose, duree?: number): void
  mode: 'rue' | 'ciel'
}
