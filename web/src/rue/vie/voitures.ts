// Voiture qui suit un rail : roues à la bonne vitesse, roues avant braquées, caisse posée sur la pente et penchée en virage.
import * as THREE from 'three/webgpu'
import { tache } from './contact'
import { Allure, ecart, Rail } from './rail'

/** Distances d'affichage des trois niveaux de détail. */
const NIVEAUX = [13, 34, Infinity]
const X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), M = new THREE.Matrix4(), AR = new THREE.Vector3(), AV = new THREE.Vector3()

export class Voiture {
  readonly groupe = new THREE.Group()
  private caisse = new THREE.Group()
  private pivots: THREE.Group[] = []
  private axes: THREE.Group[] = []
  private niveaux: THREE.Object3D[][] = [[], [], []]
  private allure: Allure
  private e: [number, number]
  private rayon: number

  constructor(prends: (nom: string) => THREE.Object3D | undefined, private rail: Rail, private depart: number, private pause: number) {
    this.allure = new Allure(rail, 6.4)
    const c0 = prends('voiture_caisse_lod0')!, u = c0.userData as { essieu: [number, number]; voie: number; rayon: number }
    this.e = u.essieu
    this.rayon = u.rayon
    this.groupe.add(this.caisse, tache(4.5, 1.75, 0.55, 0.88))
    for (let k = 0; k < 3; k++) {
      const c = prends(`voiture_caisse_lod${k}`)
      if (c) this.caisse.add(c), this.niveaux[k].push(c)
    }
    const conducteur = prends('voiture_conducteur')
    if (conducteur) this.caisse.add(conducteur)
    for (const x of u.essieu)
      for (const cote of [-1, 1]) {
        const pivot = new THREE.Group(), axe = new THREE.Group(), sens = new THREE.Group()
        // Gauche : -z. Le dehors de la jante regarde -z ; la roue droite est retournée.
        pivot.position.set(x, u.rayon, cote * u.voie)
        sens.rotation.y = cote > 0 ? Math.PI : 0
        for (let k = 0; k < 3; k++) {
          const r = prends(`voiture_roue_lod${k}`)?.clone()
          if (r) sens.add(r), this.niveaux[k].push(r)
        }
        this.groupe.add(pivot.add(axe.add(sens)))
        this.pivots.push(pivot)
        this.axes.push(axe)
      }
  }

  avance(t: number, oeil: THREE.Vector3) {
    const tour = this.allure.duree + this.pause, u = (((t - this.depart) % tour) + tour) % tour, s = this.allure.place(u), r = this.rail
    this.groupe.visible = u > 0 && u < this.allure.duree
    if (!this.groupe.visible) return
    r.en(s + this.e[1], AR)
    r.en(s + this.e[0], AV)
    X.subVectors(AV, AR).normalize()
    Z.crossVectors(X, Y.set(0, 1, 0)).normalize()
    Y.crossVectors(Z, X)
    this.groupe.position.lerpVectors(AR, AV, 0.5)
    this.groupe.quaternion.setFromRotationMatrix(M.makeBasis(X, Y, Z))
    // Un pneu qui avance vers +x tourne de +y vers +x.
    const angle = -s / this.rayon, cap = Math.atan2(-X.z, X.x), braque = ecart(r.cap(s + this.e[0], 0.8), cap)
    this.axes.forEach((a) => (a.rotation.z = angle))
    this.pivots[0].rotation.y = this.pivots[1].rotation.y = braque
    // Prise de roulis et de tangage : quelques millièmes de radian, mais une caisse raide sonne faux.
    const d = 0.35, v = (this.allure.place(u + d) - this.allure.place(u - d)) / (2 * d), v1 = (this.allure.place(u + 2 * d) - s) / (2 * d), v0 = (s - this.allure.place(u - 2 * d)) / (2 * d)
    const courbe = ecart(r.cap(s + 1.5, 2), r.cap(s - 1.5, 2)) / 3
    this.caisse.rotation.set(v * v * courbe * 0.011, 0, ((v1 - v0) / (2 * d)) * 0.007 + 0.0015 * Math.sin(s * 1.9) * Math.min(1, v / 5))
    const dist = this.groupe.position.distanceTo(oeil), k = NIVEAUX.findIndex((m) => dist < m)
    this.niveaux.forEach((l, i) => l.forEach((x) => (x.visible = i === k)))
  }
}
