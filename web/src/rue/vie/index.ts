// Ce qui se déplace dans la rue. Coupé par ?vie=0 et par le réglage « moins d'animations » du système.
import * as THREE from 'three/webgpu'
import { Passant, VUE, type Gene } from './passants'
import { Rail } from './rail'
import { Voiture } from './voitures'

export const VIVANTE = new URLSearchParams(location.search).get('vie') !== '0' && !matchMedia('(prefers-reduced-motion: reduce)').matches

interface Trajets {
  pas: number
  vehicules: Record<string, number[]>
  passants: Record<string, number[]>
  /** Une voiture à la fois, tirée au sort d'après `poids`, `pause` secondes entre deux ; la première à `depart`. */
  flotte: { nom: string; rail: string; vmax: number; poids: number }[]
  pause: number
  depart: number
  monde: { nom: string; allure: number; suite: string[]; fait: number }[]
}

/** Là où le trajet d'un passant coupe celui d'une voiture : sur le trottoir avant `a`, hors du passage après `b` ; `de` et `jusque`, places sur le rail de la voiture. */
interface Coupe {
  a: number
  b: number
  de: number
  jusque: number
}

/** Pas de calcul le plus long, et au-delà de quel retard on ne rejoue plus. */
const PAS = 1 / 30, RETARD = 150
/** Le tirage des voitures change à chaque visite ; ?graine=N le fixe. */
const GRAINE = +(new URLSearchParams(location.search).get('graine') ?? 0) || 1 + Math.floor(Math.random() * 2147483645)

export class Vie {
  readonly groupe = new THREE.Group()
  readonly voitures: Voiture[] = []
  readonly passants: Passant[] = []
  private coupes = new Map<Rail, Map<Rail, Coupe[]>>()
  private pause = 0
  private depart = 0
  private temps = 0
  private tour = 0
  private sort = GRAINE
  private poids: number[] = []
  private derniere = -1
  private teintes: number[] = []
  private attente = 0
  private pense = 0
  /** Le visiteur, tant qu'il est au sol ; sa vitesse aide les passants à l'éviter. */
  private moi: Gene & { x: number; z: number; vx: number; vz: number } = { futur: new Float32Array(VUE * 2), garde: 0.95, ici: false, x: 0, z: 0, vx: 0, vz: 0 }
  private genes: Gene[] = []

  constructor(racine: THREE.Object3D, clips: THREE.AnimationClip[]) {
    const noms = new Map<string, THREE.Object3D>()
    racine.traverse((o) => noms.set(o.name, o))
    const T = noms.get('trajets')?.userData as Trajets | undefined
    this.groupe.userData.mobile = true
    if (!T?.flotte) return
    const route: Record<string, Rail> = {}, trottoir: Record<string, Rail> = {}
    for (const n in T.vehicules) route[n] = new Rail(T.vehicules[n], T.pas)
    for (const n in T.passants) trottoir[n] = new Rail(T.passants[n], T.pas, 6)
    this.pause = T.pause
    this.depart = this.attente = T.depart
    for (const f of T.flotte) if (noms.has(`${f.nom}_caisse_lod0`)) this.voitures.push(new Voiture(f.nom, (n) => noms.get(n), route[f.rail], f.vmax)), this.poids.push(f.poids)
    T.monde.forEach((m, i) => {
      const corps = noms.get(`squelette_${m.nom}`), clip = clips.find((c) => c.name === `marche_${m.nom}`)
      if (corps && clip) this.passants.push(new Passant(corps, clip, clips.find((c) => c.name === `attente_${m.nom}`), m.suite.map((n) => trottoir[n]), m.fait, m.allure, i))
    })
    for (const p of Object.values(trottoir)) this.coupes.set(p, new Map(Object.values(route).map((r) => [r, coupes(p, r)])))
    this.genes = [...this.passants, this.moi]
    for (const x of [...this.voitures, ...this.passants]) this.groupe.add(x.groupe)
  }

  avance(t: number, oeil: THREE.Vector3) {
    if (t < this.temps - 1e-4) this.debut()
    if (t - this.temps > RETARD) this.temps = t - RETARD
    const dt = t - this.temps
    this.visiteur(oeil, dt)
    while (t - this.temps > 1e-6) {
      const d = Math.min(PAS, t - this.temps)
      this.temps += d
      this.pas(d)
    }
    for (const v of this.voitures) v.montre(oeil)
    for (const p of this.passants) p.montre(oeil)
  }

  private debut() {
    this.temps = this.tour = this.pense = 0
    this.attente = this.depart
    this.sort = GRAINE
    this.derniere = -1
    this.teintes = []
    for (const v of this.voitures) v.roule = false
    for (const p of this.passants) p.debut()
  }

  private visiteur(o: THREE.Vector3, dt: number) {
    const m = this.moi, ici = this.passants.some((p) => Math.hypot(p.x - o.x, p.z - o.z) < 60) && o.y < 7.5
    const f = dt > 0 && dt < 0.5 && ici && m.ici ? 1 - Math.exp(-dt / 0.3) : 0
    m.vx = f ? m.vx + ((o.x - m.x) / dt - m.vx) * f : dt ? 0 : m.vx
    m.vz = f ? m.vz + ((o.z - m.z) / dt - m.vz) * f : dt ? 0 : m.vz
    m.ici = ici
    m.x = o.x
    m.z = o.z
    // On ne lui prête sa vitesse qu'une seconde : il s'arrête quand il veut.
    for (let i = 0; i < VUE; i++) {
      const u = Math.min(1, i * 0.4)
      m.futur[2 * i] = o.x + m.vx * u
      m.futur[2 * i + 1] = o.z + m.vz * u
    }
  }

  private pas(dt: number) {
    const v = this.voitures.find((x) => x.roule)
    if ((this.pense -= dt) <= 0) {
      this.pense = 0.1
      for (const p of this.passants) p.prevoit()
      for (const p of this.passants) p.choisit(this.genes), p.prevoit()
    }
    for (const p of this.passants) {
      let bout = Infinity
      if (v && p.ici)
        for (const c of this.coupes.get(p.rail)!.get(v.rail)!) if (p.s < c.a + 1e-3 && this.ferme(v, c)) bout = Math.min(bout, Math.max(0, c.a - p.s))
      if (this.moi.ici && p.ici) p.surpris(this.moi.x, this.moi.z)
      p.pas(dt, bout, p.ici || this.degage(p))
    }
    if (v) {
      v.pas(dt, this.bout(v))
      if (!v.roule) this.attente = this.pause
    } else if (this.voitures.length && (this.attente -= dt) <= 0) this.tire()
  }

  private hasard = () => (this.sort = (this.sort * 16807) % 2147483647) / 2147483647

  /** Ni le modèle qui vient de passer, ni la dernière teinte de celui qui part. */
  private tire() {
    const n = this.voitures.length, P = this.poids.map((p, i) => (i === this.derniere && n > 1 ? 0 : p))
    let x = this.hasard() * P.reduce((a, b) => a + b, 0), i = 0
    while (i < n - 1 && (x -= P[i]) >= 0) i++
    const m = this.voitures[i].teintes.length, avant = this.teintes[i]
    const k = avant === undefined || m < 2 ? Math.floor(this.hasard() * m) : (avant + 1 + Math.floor(this.hasard() * (m - 1))) % m
    this.derniere = i
    this.teintes[i] = k
    this.tour++
    this.voitures[i].part(k)
  }

  /** Personne n'entre par la porte qu'un autre franchit. */
  private degage(p: Passant) {
    const r = p.prochain()
    r.en(0, P)
    return this.genes.every((g) => g === p || !g.ici || Math.hypot(g.futur[0] - P.x, g.futur[1] - P.z) > 3.5)
  }

  /** La voiture passe devant : trop tard pour elle de s'arrêter, ou déjà sur le passage. */
  private ferme(v: Voiture, c: Coupe) {
    const avant = v.s + v.long / 2
    return v.s - v.long / 2 < c.jusque + 0.6 && avant > c.de - 3 - (v.v * v.v) / 2.6 && !(v.v < 0.05 && avant < c.de - 0.9)
  }

  /** Jusqu'où la voiture peut aller : 2 m avant un passant engagé, ou avant qui se tient sur son chemin. */
  private bout(v: Voiture) {
    const avant = v.s + v.long / 2, r = v.rail
    let bout = Infinity
    const devant = (x: number, z: number, large: number) => {
      const s = r.pres(x, z, v.s - v.long / 2 - 1, avant + 26)
      if (r.loin < v.large / 2 + large && s > v.s - v.long / 2 - 0.2) bout = Math.min(bout, s < avant + 0.3 ? v.s : Math.max(avant, s - 2))
    }
    for (const p of this.passants) {
      if (!p.ici) continue
      devant(p.x, p.z, 0.2)
      for (const c of this.coupes.get(p.rail)!.get(r)!) if (p.s >= c.a + 1e-3 && p.s < c.b && avant < c.de) bout = Math.min(bout, Math.max(avant, c.de - 1.2))
    }
    if (this.moi.ici) devant(this.moi.x, this.moi.z, 0.5)
    return bout
  }
}
const P = new THREE.Vector3()

function coupes(p: Rail, r: Rail): Coupe[] {
  const R: Coupe[] = []
  let c: Coupe | null = null, dedans = false
  for (let s = 0; s <= p.longueur; s += p.pas) {
    const route = p.lit(s, 5) > 0.5
    if (route && !dedans) c = { a: s - 0.6, b: 0, de: Infinity, jusque: 0 }
    dedans = route
    if (!route || !c) continue
    p.en(s, P)
    // Sur toute la largeur où il peut marcher : de biais, un pas de côté avance la rencontre.
    for (const o of [p.lit(s, 3), 0, -p.lit(s, 4)]) {
      const q = r.pres(P.x - Math.sin(p.cap(s, 2.4)) * o, P.z - Math.cos(p.cap(s, 2.4)) * o)
      if (r.loin > 1.8) continue
      if (c.de === Infinity) R.push(c)
      c.b = s + 0.3
      c.de = Math.min(c.de, q)
      c.jusque = Math.max(c.jusque, q)
    }
  }
  return R
}
