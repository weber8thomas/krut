// Moteur de la rue : WebGPU, repli WebGL2 du même moteur avec des effets allégés.
// Adresse : &webgl force le repli, &definition=0.75 fige la définition, &densite=1 fige les pixels par point,
// &sonde=256 et &ombre=1024 allègent les essais sans carte graphique, &faible imite un poste modeste.
import * as THREE from 'three/webgpu'
import { journal } from '../journal'
import type { Lumiere, Moteur as Contrat } from '../types'
import { Decor, type Partage } from './decor'
import { Reserve } from './reflets'
import { tsl, type N } from './tsl'

const { uniform } = tsl

/** Pixels de sortie au plus : au-delà, un écran très fin n'y gagne plus rien. */
const PIXELS = 5.2e6
const PALIERS = [0.5, 0.58, 0.67, 0.77, 0.88, 1]
/** Images calculées après le dernier mouvement avant de figer la comparaison. */
const REPOS = 40

const q = new URLSearchParams(location.search)
if (q.has('piste')) (THREE.Node as unknown as { captureStackTrace: boolean }).captureStackTrace = true

export class Moteur implements Contrat, Partage {
  readonly camera = new THREE.PerspectiveCamera(62, 1, 0.08, 40000)
  readonly renderer: THREE.WebGPURenderer
  api: 'webgpu' | 'webgl2' = 'webgpu'
  complet = true
  /** Poste modeste : une seule époque en mémoire. */
  faible = false
  riche = false
  readonly voile: N = uniform(1)
  readonly temps: N = uniform(0)
  reserve!: Reserve
  dessins = 0
  cible: Lumiere = 'soleil'
  part = Number(q.get('definition')) || 1
  private decors: Decor[] = []
  private actif: Decor | null = null
  private paire: [Decor, Decor] | null = null
  private coupe = 0.5
  private calme = 0
  private w = 1
  private h = 1
  private palier = PALIERS.length - 1
  private durees: number[] = []
  private repos = 0
  private essai = 4
  private ms = 0

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: false, forceWebGL: q.has('webgl'), powerPreference: 'high-performance' } as never)
    this.renderer.toneMapping = THREE.NoToneMapping
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap
    if (q.has('sonde')) Object.assign(window, { essai: { moteur: this } })
  }

  async init() {
    const r = this.renderer
    await r.init()
    const b = r.backend as { isWebGPUBackend?: boolean; device?: unknown }
    this.api = b.isWebGPUBackend ? 'webgpu' : 'webgl2'
    this.complet = this.api === 'webgpu'
    this.riche = this.complet && !q.has('pauvre')
    this.faible = q.has('faible') || !this.complet || ((navigator as { deviceMemory?: number }).deviceMemory ?? 8) <= 4 || matchMedia('(pointer: coarse)').matches
    if (this.complet) journal.suis(b.device)
    r.info.autoReset = false
    this.reserve = new Reserve(r, Number(q.get('sonde')) || (this.complet ? 1024 : 512))
    this.taille(this.w, this.h)
  }

  async decor(base: string) {
    const d = new Decor(this, base)
    await d.init()
    this.decors.push(d)
    return d
  }

  oublie(d: Decor) {
    this.decors = this.decors.filter((x) => x !== d)
    if (this.actif === d) this.actif = null
    if (this.paire && (this.paire[0] === d || this.paire[1] === d)) this.paire = null
  }

  /** Décor montré seul, pour les essais. */
  get img() {
    return this.actif!.img
  }

  private montres(): Decor[] {
    return this.paire ?? (this.actif ? [this.actif] : [])
  }

  montre(d: Decor) {
    this.actif = d
    this.accorde()
  }

  compare(paire: [Decor, Decor] | null, part = 0.5) {
    if (part !== this.coupe || paire !== this.paire) this.calme = 0
    this.paire = paire
    this.coupe = part
    this.accorde()
  }

  private accorde() {
    const l = this.montres()
    for (const d of this.decors) {
      const a = l.includes(d)
      if (a !== d.affiche) (d.affiche = a), d.detaille(true)
    }
    this.calme = 0
  }

  lumiere(l: Lumiere, immediat = false) {
    this.cible = l
    this.calme = 0
    if (immediat) for (const d of this.decors) if (d.ecl.courante !== l) d.pose(l)
  }

  taille(w: number, h: number) {
    this.w = w
    this.h = h
    this.calme = 0
    const fixe = Number(q.get('densite'))
    const d = fixe > 0 ? fixe : Math.min(devicePixelRatio, 2, Math.sqrt(PIXELS / Math.max(1, w * h)))
    this.renderer.setPixelRatio(Math.max(0.5, d))
    this.renderer.setSize(w, h, false)
  }

  /** Suit le temps réel entre deux images : baisse vite, ne remonte qu'à l'arrêt (chaque palier refait les images de travail). */
  private adapte(dt: number, bouge: boolean) {
    if (q.has('definition') || dt <= 0 || dt > 0.25 || this.decors.some((d) => d.occupe)) return
    this.durees.push(dt * 1000)
    this.repos += dt
    if (this.durees.length < 40) return
    const m = this.durees.sort((a, b) => a - b)[20]
    this.durees = []
    if (m > 18.5 && this.palier > 0) {
      this.palier -= m > 26 ? Math.min(2, this.palier) : 1
      this.essai = Math.min(60, this.essai * 2)
      this.repos = 0
    } else if (m < 17.4 && this.palier < PALIERS.length - 1 && this.repos > this.essai && !bouge) {
      this.palier++
      this.repos = 0
    } else return
    this.part = PALIERS[this.palier]
    journal.etape('changement de définition', () => {
      for (const d of this.decors) d.img.definition(this.part)
    })
  }

  image(dt: number, bouge: boolean) {
    const t = performance.now(), vus = this.montres(), r = this.renderer
    this.dessins++
    this.temps.value += dt
    // Passage d'une ambiance à l'autre : l'image s'éteint, tout change, elle revient.
    const v = this.voile, change = vus.some((d) => d.ecl.courante !== this.cible)
    if (change) {
      v.value = Math.max(0, v.value - dt / 0.22)
      if (v.value === 0) journal.etape('changement de lumière', () => vus.forEach((d) => d.pose(this.cible)))
    } else if (v.value < 1 && !vus.some((d) => d.trouble)) v.value = Math.min(1, v.value + dt / 0.35)

    // Un seul décor travaille à la fois, une étape par image : celui qu'on voit d'abord.
    let fait = vus.some((d) => d.travaille())
    if (v.value === 0) for (let i = 0; i < 2; i++) vus.some((d) => d.travaille())
    if (!fait && !change) fait = this.decors.some((d) => !d.affiche && d.travaille())
    this.adapte(dt, bouge)
    r.info.reset()

    // À l'arrêt, la comparaison garde la dernière image.
    if (bouge || fait || change || v.value < 1) this.calme = 0
    else this.calme++
    if (this.paire && this.calme > REPOS) {
      this.ms = performance.now() - t
      return
    }
    if (this.paire) this.coupee(this.paire)
    else if (this.actif) journal.etape('dessin', () => this.actif!.dessine())
    this.ms = performance.now() - t
    journal.calcule(this.ms)
  }

  private coupee([a, b]: [Decor, Decor]) {
    const r = this.renderer, d = r.getPixelRatio(), { w, h } = this, x = Math.round(w * this.coupe), bord = 48
    r.setScissorTest(true)
    if (x > 0) {
      a.img.bande(0, Math.min(w, x + bord) * d, h * d)
      r.setScissor(0, 0, x, h)
      a.dessine()
    }
    if (x < w) {
      const g = Math.max(0, x - bord)
      b.img.bande(g * d, (w - g) * d, h * d)
      r.setScissor(x, 0, w - x, h)
      r.autoClear = x <= 0
      b.dessine()
      r.autoClear = true
    }
    r.setScissorTest(false)
    a.img.bande(0, 0, 0)
    b.img.bande(0, 0, 0)
  }

  mesures() {
    const i = this.renderer.info.render
    return { appels: i.drawCalls, triangles: i.triangles, ms: this.ms }
  }
}
