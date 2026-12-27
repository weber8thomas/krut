// Passants : le pas est lié à la distance parcourue, le pied posé ne glisse donc pas. Chacun regarde 4 s devant lui et choisit son côté.
import * as THREE from 'three/webgpu'
import { tache } from './contact'
import { borne, ecart, type Rail } from './rail'
import { montre } from './voitures'

/** Instants où l'on compare les places : tous les 0,4 s. */
export const VUE = 11
/** Au-delà de cette distance, la maille allégée. */
const LOIN = 18
const DT = 0.4, V = new THREE.Vector3()

/** Ce qu'un passant évite : ses places à venir (x, z) et la distance à garder. */
export interface Gene {
  futur: Float32Array
  garde: number
  ici: boolean
}

export class Passant implements Gene {
  readonly groupe = new THREE.Group()
  readonly futur = new Float32Array(VUE * 2)
  readonly garde = 0.82
  ici = true
  rail!: Rail
  /** Mètres le long du rail, et écart à l'axe (gauche positif). */
  s = 0
  o = 0
  v = 0
  x = 0
  z = 0
  private y = 0
  private cote = 0
  private but = 0
  private derive = 0
  private cap = 0
  private phase = 0
  private repos = 0
  private absence = 0
  private bloque = 0
  private tour = 0
  private reelle = 0
  private melangeur: THREE.AnimationMixer
  private marche: THREE.AnimationAction
  private debout: THREE.AnimationAction | null
  private foulee: number
  private pres: THREE.Mesh[] = []
  private loin: THREE.Mesh[] = []
  /** Vitesse de l'animation, et vitesse que ce passant préfère. */
  private pleine: number
  private libre: number

  constructor(corps: THREE.Object3D, marche: THREE.AnimationClip, debout: THREE.AnimationClip | undefined, private rails: Rail[], private fait: number, allure: number, private numero: number) {
    const u = corps.userData as { foulee: number; duree: number }
    this.foulee = u.foulee
    this.pleine = u.foulee / u.duree
    this.libre = this.pleine * allure
    this.groupe.add(corps, tache(0.5, 0.36, 0.3, 0.55))
    corps.traverse((o) => {
      o.frustumCulled = false
      if ((o as THREE.SkinnedMesh).isSkinnedMesh) (/_lod1/.test(o.name + o.parent!.name) ? this.loin : this.pres).push(o as THREE.SkinnedMesh)
    })
    // Un seul squelette pour les deux mailles : l'allégée prend la suite avec la bonne vitesse.
    const { skeleton, bindMatrix } = (this.pres[0] ?? {}) as THREE.SkinnedMesh
    for (const m of this.loin as THREE.SkinnedMesh[]) m.bind(skeleton, bindMatrix)
    this.melangeur = new THREE.AnimationMixer(corps)
    this.marche = this.melangeur.clipAction(marche).play()
    this.debout = debout ? this.melangeur.clipAction(debout).play() : null
    this.debut()
  }

  debut() {
    this.tour = 0
    this.absence = 0
    this.entre(this.fait)
  }

  prochain = () => this.rails[this.tour % this.rails.length]

  private entre(s: number) {
    this.rail = this.prochain()
    this.s = s
    this.v = this.but = this.reelle = this.libre
    this.o = this.cote = this.borne(-0.3, s)
    this.derive = this.bloque = 0
    this.phase = this.numero * 0.37
    this.cap = this.rail.cap(s, 1.1)
    this.ici = true
    this.place(this.s, this.o)
    this.x = V.x
    this.z = V.z
    this.y = V.y
    this.prevoit()
  }

  private borne = (o: number, s: number) => borne(o, -this.rail.lit(s, 4), this.rail.lit(s, 3))

  /** Point du sol à `o` mètres à gauche de l'axe, dans V. */
  private place(s: number, o: number) {
    const c = this.rail.cap(s, 2.4)
    this.rail.en(s, V)
    V.x -= Math.sin(c) * o
    V.z -= Math.cos(c) * o
  }

  prevoit() {
    for (let i = 0; i < VUE; i++) {
      const s = this.s + this.v * DT * i
      this.place(s, this.borne(this.o + borne(this.cote - this.o, -0.4 * DT * i, 0.4 * DT * i), s))
      this.futur[2 * i] = V.x
      this.futur[2 * i + 1] = V.z
    }
  }

  /** Choisit un côté et une vitesse : le moindre détour qui garde ses distances. */
  choisit(autres: Gene[]) {
    if (!this.ici) return
    const g = this.rail.lit(this.s + 1, 3), d = -this.rail.lit(this.s + 1, 4)
    let mieux = Infinity
    const bloque = this.bloque > 5 ? 0.24 : 0
    for (const v of [this.libre, this.libre * 0.72, this.libre * 0.4, 0])
      for (let j = 0; j < 9; j++) {
        const o = d + ((g - d) * j) / 8
        let c = 1.5 * (1 - v / this.libre) + 0.35 * Math.abs(o - borne(-0.3, d, g)) + 0.5 * Math.abs(o - this.cote)
        let ax = this.x, az = this.z
        for (let i = 1; i < VUE && c < mieux; i++) {
          const t = i * DT, s = this.s + v * t
          this.place(s, this.borne(this.o + borne(o - this.o, -0.4 * t, 0.4 * t) * (v ? 1 : 0), s))
          for (const a of autres) {
            if (a === (this as Gene) || !a.ici) continue
            // Au plus près entre cet instant et le précédent : à deux mètres et demi par seconde l'un vers l'autre, on se croise entre deux regards.
            const x = a.futur[2 * i] - V.x, z = a.futur[2 * i + 1] - V.z, dx = a.futur[2 * i - 2] - ax - x, dz = a.futur[2 * i - 1] - az - z
            const f = borne(-(x * dx + z * dz) / (dx * dx + dz * dz + 1e-6), 0, 1), u = Math.hypot(x + f * dx, z + f * dz), m = a.garde - bloque - u
            // Celui qu'on a déjà dans le dos n'arrête personne.
            if (m > 0) c += m * (14 - i) * (Math.hypot(a.futur[0] - this.x, a.futur[1] - this.z) < u + 0.01 ? 0.3 : 1)
          }
          ax = V.x
          az = V.z
        }
        if (c < mieux) (mieux = c), (this.cote = v ? o : this.o), (this.but = v)
      }
  }

  /** Le visiteur surgit juste devant : on s'arrête sans réfléchir. */
  surpris(x: number, z: number) {
    const dx = x - this.x, dz = z - this.z, l = Math.hypot(dx, dz)
    if (l < 0.95 && dx * Math.cos(this.cap) - dz * Math.sin(this.cap) > 0.35 * l) (this.but = 0), (this.v = Math.min(this.v, Math.max(0, 1.6 * (l - 0.45))))
  }

  /** `bout` : distance libre devant, avant une traversée fermée. */
  pas(dt: number, bout: number, libre: boolean) {
    if (!this.ici) {
      if ((this.absence -= dt) < 0 && libre) this.entre(0)
      return
    }
    const but = Math.min(this.but, bout < 0.2 ? 0 : Math.sqrt(1.6 * (bout - 0.15)))
    this.v = Math.max(0, this.v + borne((but - this.v) * (but ? 3 : 6), -2.6, 1.1) * dt)
    if (this.v < 0.03 && !but) this.v = 0
    this.bloque = this.but < this.libre * 0.3 ? this.bloque + dt : Math.max(0, this.bloque - 2 * dt)
    // Un pas de côté se prend en marchant.
    const m = 0.42 * Math.min(1, this.v / 0.8)
    this.derive += (borne((this.cote - this.o) * 1.4, -m, m) - this.derive) * (1 - Math.exp(-dt / 0.25))
    // À l'extérieur d'un virage le chemin est plus long, à l'intérieur plus court : c'est le corps qui va à `v`.
    this.place(this.s + 0.2, this.o)
    const ax = V.x, az = V.z
    this.place(this.s, this.o)
    this.s += Math.min(bout, (this.v * dt) / borne(Math.hypot(ax - V.x, az - V.z) / 0.2, 0.6, 5))
    this.o = this.borne(this.o + this.derive * dt, this.s)
    if (this.s > this.rail.longueur) {
      this.tour++
      this.ici = false
      this.absence = 3 + ((this.tour * 7 + this.numero * 5) % 11)
      return
    }
    this.place(this.s, this.o)
    const x = V.x - this.x, z = V.z - this.z, l = Math.hypot(x, z)
    this.x = V.x
    this.z = V.z
    this.y = V.y
    if (!dt) return
    this.reelle += (l / dt - this.reelle) * (1 - Math.exp(-dt / 0.12))
    // Le corps se tourne vers là où il va ; il anticipe un peu les virages.
    const vise = this.rail.cap(this.s + 0.15, 1.1) + Math.atan2(this.derive, Math.max(this.v, 0.5))
    this.cap += borne(ecart(vise, this.cap) * (1 - Math.exp(-dt / 0.16)), -2.6 * dt, 2.6 * dt) * Math.min(1, this.v / 0.3)
    // Plus lent : des pas plus courts et moins pressés, moitié l'un, moitié l'autre. Le pied posé recule toujours à la vitesse du corps.
    const w = this.poids()
    this.phase += l / this.foulee / Math.max(w, 0.05)
    this.repos += dt
  }

  private poids = () => (this.debout ? Math.sqrt(Math.min(1, this.reelle / this.pleine)) : 1)

  montre(oeil: THREE.Vector3) {
    this.groupe.visible = this.ici
    if (!this.ici) return
    this.groupe.position.set(this.x, this.y, this.z)
    const d = this.groupe.position.distanceTo(oeil) - LOIN, loin = d > 0 && this.loin.length > 0
    montre(this.pres, !loin, d < 2)
    montre(this.loin, loin, d > -2)
    // Le corps regarde +z.
    this.groupe.rotation.y = this.cap + Math.PI / 2
    const w = this.poids()
    this.marche.time = (this.phase % 1) * this.marche.getClip().duration
    this.marche.weight = w
    if (this.debout) {
      const d = this.debout.getClip().duration, u = (this.repos + this.numero * 1.7) % (2 * d)
      this.debout.time = u < d ? u : 2 * d - u
      this.debout.weight = 1 - w
    }
    this.melangeur.update(0)
  }
}
