// Ce qui se déplace dans la rue. Coupé par ?vie=0 et par le réglage « moins d'animations » du système.
import * as THREE from 'three/webgpu'
import { Passant } from './passants'
import { Rail } from './rail'
import { Voiture } from './voitures'

export const VIVANTE = new URLSearchParams(location.search).get('vie') !== '0' && !matchMedia('(prefers-reduced-motion: reduce)').matches

interface Trajets {
  pas: number
  voiture: number[]
  homme: number[]
  femme: number[]
}

export class Vie {
  readonly groupe = new THREE.Group()
  private voitures: Voiture[] = []
  private passants: Passant[] = []

  constructor(racine: THREE.Object3D, clips: THREE.AnimationClip[]) {
    const noms = new Map<string, THREE.Object3D>()
    racine.traverse((o) => noms.set(o.name, o))
    const T = noms.get('trajets')?.userData as Trajets | undefined
    this.groupe.userData.mobile = true
    if (!T) return
    if (noms.has('voiture_caisse_lod0')) this.voitures.push(new Voiture((n) => noms.get(n), new Rail(T.voiture, T.pas), 36, 22))
    for (const [n, depart] of [['femme', 41], ['homme', 21.3]] as const) {
      const corps = noms.get(`squelette_${n}`), clip = clips.find((c) => c.name === `marche_${n}`)
      if (corps && clip && T[n]) this.passants.push(new Passant(corps, clip, new Rail(T[n], T.pas), depart, 44))
    }
    for (const x of [...this.voitures, ...this.passants]) this.groupe.add(x.groupe)
  }

  avance(t: number, oeil: THREE.Vector3) {
    for (const v of this.voitures) v.avance(t, oeil)
    for (const p of this.passants) p.avance(t)
  }
}
