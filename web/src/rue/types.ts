// Contrat entre le moteur (moteur/), la navigation (nav/) et le chargement (charge.ts) du tronçon témoin.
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

export type Lumiere = 'couvert' | 'soir'

/** Décrit par web/public/rue/scene.json, écrit par pipeline/rue/assemble.py. */
export interface SceneFile {
  version: 1
  /** GLB du tronçon, chargés dans cet ordre ; `premiere` : nécessaires à la première image. */
  glb: { fichier: string; octets: number; premiere: boolean; cartes?: Record<Lumiere, string>; echelle?: number }[]
  /** GLB sans matière : triangles de collision simplifiés (sol et obstacles, noms `sol_*` et `mur_*`). */
  collision: string
  depart: Pose
  /** Points de vue de contrôle, repris de data/rue/vues.json. */
  vues: Record<string, Pose & { fov: number }>
  /** Contour au sol où l'on peut marcher, [x, z][]. */
  marche: [number, number][]
}

export interface Moteur {
  readonly camera: THREE.PerspectiveCamera
  readonly api: 'webgpu' | 'webgl2'
  init(): Promise<void>
  /** Ajoute un GLB déjà décodé à la scène (remplace les matières réservées, pose la lumière cuite). */
  ajoute(racine: THREE.Object3D, cartes?: Partial<Record<Lumiere, THREE.Texture>>, echelle?: number): Promise<void>
  lumiere(l: Lumiere, immediat?: boolean): void
  taille(w: number, h: number): void
  /** Dessine une image. dt en secondes, bouge : la caméra a bougé depuis la dernière. */
  image(dt: number, bouge: boolean): void
  mesures(): { appels: number; triangles: number; ms: number }
}

export interface Nav {
  /** À appeler une fois la collision chargée. */
  monde(collision: THREE.Object3D, scene: SceneFile): void
  /** Avance d'un pas et place la caméra ; vrai si elle a bougé. */
  pas(dt: number): boolean
  va(p: Pose, duree?: number): void
  mode: 'rue' | 'ciel'
}
