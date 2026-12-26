// Passants : le pas est lié à la distance parcourue, le pied posé ne glisse donc pas.
import * as THREE from 'three/webgpu'
import { tache } from './contact'
import type { Rail } from './rail'

const V = new THREE.Vector3()

export class Passant {
  readonly groupe = new THREE.Group()
  private melangeur: THREE.AnimationMixer
  private foulee: number
  private duree: number

  /** Part à l'instant `depart`, puis toutes les `tour` secondes. Un même tour pour tous : ils se croisent toujours au même endroit, là où il y a la place. */
  constructor(corps: THREE.Object3D, marche: THREE.AnimationClip, private rail: Rail, private depart: number, private tour: number) {
    const u = corps.userData as { foulee: number; duree: number }
    this.foulee = u.foulee
    this.duree = marche.duration
    this.vitesse = u.foulee / u.duree
    this.groupe.add(corps, tache(0.5, 0.36, 0.3, 0.55))
    corps.traverse((o) => (o.frustumCulled = false))
    this.melangeur = new THREE.AnimationMixer(corps)
    this.melangeur.clipAction(marche).play()
  }
  private vitesse: number

  avance(t: number) {
    const s = ((((t - this.depart) % this.tour) + this.tour) % this.tour) * this.vitesse
    this.groupe.visible = s < this.rail.longueur
    if (!this.groupe.visible) return
    this.rail.en(s, V)
    this.groupe.position.copy(V)
    // Le corps regarde +z ; il anticipe un peu les virages.
    this.groupe.rotation.y = this.rail.cap(s + 0.15, 1.1) + Math.PI / 2
    this.melangeur.setTime(((s / this.foulee) % 1) * this.duree)
  }
}
