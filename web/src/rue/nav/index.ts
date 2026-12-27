// Déplacements : marche dans la rue, vue du ciel, passage de l'un à l'autre par une seule touche.
import * as THREE from 'three'
import type { Nav, Pose, SceneFile } from '../types'
import { MARCHE, Monde, OEIL, ecart, type Pied } from './monde'
import { Rebours, trajet } from './vol'

const RAD = Math.PI / 180
/** Champ vertical le plus grand, gardé en portrait et en carré. */
const CHAMP = 62
/** Largeur de vue en marchant : celle des découpes comparées aux photos. Au-delà, les bords s'étirent et le fond de rue rapetisse. */
const LARGEUR = 75
const auRepos = (aspect: number) => Math.min(CHAMP, (2 * Math.atan(Math.tan((LARGEUR * RAD) / 2) / aspect)) / RAD)
const CHAMP_CIEL = 45
const MARCHE_VITE = 1.9
const COURSE = 4.4
const DUREE = 1.2
const borne = THREE.MathUtils.clamp
const doux = (t: number) => t * t * t * (t * (6 * t - 15) + 10)

interface Ciel {
  x: number
  z: number
  dist: number
  az: number
  /** Degrés sous l'horizon. */
  pente: number
}

interface Vol {
  courbe: THREE.Curve<THREE.Vector3>
  t: number
  duree: number
  de: { az: number; el: number; champ: number }
  a: { az: number; el: number; champ: number }
  /** 1 : le regard se redresse en fin de descente ; -1 : il plonge dès le début de la montée. */
  sens: 1 | -1 | 0
  fin: () => void
}

const regard = (az: number, el: number, v = new THREE.Vector3()) =>
  v.set(Math.sin(az * RAD) * Math.cos(el * RAD), Math.sin(el * RAD), -Math.cos(az * RAD) * Math.cos(el * RAD))

const lis = (c: string) => {
  try {
    return localStorage.getItem('rue.' + c)
  } catch {
    return null
  }
}
const ecris = (c: string, v: boolean) => {
  try {
    localStorage.setItem('rue.' + c, v ? '1' : '0')
  } catch {
    /* stockage refusé : le réglage vaut pour cette visite */
  }
}

/** Champ où l'on tape du texte ; une case à cocher n'en est pas un. */
const ecrit = (c: HTMLElement) =>
  c.isContentEditable || /^(TEXTAREA|SELECT)$/.test(c.tagName ?? '') || (c instanceof HTMLInputElement && !/^(checkbox|radio|button|submit|reset)$/.test(c.type))

export class Navigation implements Nav {
  mode: 'rue' | 'ciel' = 'rue'
  monde_: Monde | null = null
  readonly calme = matchMedia('(prefers-reduced-motion: reduce)').matches
  private balance = !this.calme && lis('balancement') !== '0'
  private aller = lis('clic') === '1'

  /** Où un clic mène : point au sol et direction du regard. Null : rien à montrer. */
  repere: (Pied & { az: number }) | null = null
  /** Manette du robot : avant et droite, dans [-1, 1]. */
  manette = { x: 0, y: 0 }

  surMode: () => void = () => {}
  surGeste: () => void = () => {}
  surCapture: (oui: boolean) => void = () => {}
  /** Coupe discrète, quand le trajet est impossible ou le mouvement réduit : change la vue une fois l'écran noir. */
  fondu: (f: () => void) => void = (f) => f()

  // Rue
  private pied: Pied = { x: 0, y: 0, z: 0 }
  private oeil = OEIL
  private voeil = 0
  private az = 0
  private el = 0
  private champ = CHAMP
  private champVise = CHAMP
  /** Champ sans zoom, selon la forme de l'écran. */
  repos = CHAMP
  private vx = 0
  private vz = 0
  private tourne = 0
  private phase = 0
  private balancier = 0
  private but: { x: number; z: number; reste: number } | null = null
  private libres: Pied[] = []
  private bloque = 0
  /** Vue imposée au millimètre : on n'y touche pas avant le premier pas. */
  private fige: Pose | null = null

  // Ciel
  private ciel: Ciel = { x: 0, z: 0, dist: 46, az: 0, pente: 52 }
  private vise: Ciel = { ...this.ciel }
  private retour: { pied: Pied; az: number; el: number } | null = null
  private vol: Vol | null = null

  private touches = new Set<string>()
  /** Touche physique tenue, et ce qu'elle commandait au moment de l'appui. */
  private tenues = new Map<string, string>()
  /** Répit avant que le champ ne revienne à la normale, après un tour de molette. */
  private repit = 0
  private souris: { x: number; y: number } | null = null
  private glisse = false
  private derniere = ''
  private attente = false

  constructor(
    private vue: HTMLElement,
    private camera: THREE.PerspectiveCamera,
  ) {
    this.ecoute()
  }

  // --- Réglages ---

  get balancement() {
    return this.balance
  }
  set balancement(v: boolean) {
    this.balance = v
    ecris('balancement', v)
  }
  get clicPourAller() {
    return this.aller
  }
  set clicPourAller(v: boolean) {
    this.aller = v
    ecris('clic', v)
    this.rends()
  }
  get enVol() {
    return !!this.vol || this.attente
  }
  get capture() {
    return document.pointerLockElement === this.vue
  }
  get pose(): Pose & { fov: number } {
    const p = this.camera.position
    return { x: p.x, y: p.y, z: p.z, az: ((this.azVu % 360) + 360) % 360, el: this.elVu, fov: this.camera.fov }
  }
  get pieds(): Readonly<Pied> {
    return this.pied
  }
  private azVu = 0
  private elVu = 0

  // --- Contrat ---

  /** Prépare les collisions d'une époque. */
  static fabrique(collision: THREE.Object3D, scene: SceneFile) {
    const d = scene.depart
    return new Monde(collision, scene.marche, { x: d.x, y: d.y - OEIL, z: d.z })
  }

  /** Entre dans la rue, au point de départ de la scène. */
  monde(m: Monde, scene: SceneFile) {
    const d = scene.depart
    this.monde_ = m
    if (!this.fige) this.debout(this.monde_.cases[0] ?? { x: d.x, y: d.y - OEIL, z: d.z }, d.az, d.el)
  }

  /** Change d'époque sans changer de place ni de regard. Dans un mur : au point libre le plus proche. */
  echange(m: Monde) {
    this.monde_ = m
    this.but = null
    this.repere = null
    this.bloque = 0
    const pose = (p: Pied): Pied => {
      const y = m.sol(p.x, p.y + 1, p.z, 4)
      if (y !== null && m.bord(p.x, p.z).d >= 0 && m.libre(p.x, y, p.z)) return { x: p.x, y, z: p.z }
      const c = m.proche(p.x, p.z)
      return c ? { x: c.x, y: c.y, z: c.z } : p
    }
    if (this.retour) this.retour.pied = pose(this.retour.pied)
    // Vue imposée ou trajet en cours : l'image ne bouge pas, le premier pas remettra les pieds au sol.
    if (this.mode === 'ciel' || this.vol || this.fige) return
    const p = pose(this.pied)
    this.oeil += p.y - this.pied.y
    this.pied = p
    this.libres = [{ ...p }]
  }

  /** Va à une pose exacte. Sans durée : tout de suite. */
  va(p: Pose & { fov?: number }, duree = 0) {
    const champ = p.fov ?? this.repos
    const pose = () => {
      this.vol = null
      this.but = null
      this.vx = this.vz = 0
      this.fige = { x: p.x, y: p.y, z: p.z, az: p.az, el: p.el }
      this.az = p.az
      this.el = p.el
      this.champ = this.champVise = champ
      this.pied = { x: p.x, y: p.y - OEIL, z: p.z }
      this.oeil = p.y
      this.voeil = 0
      this.change('rue')
    }
    if (!duree || this.calme) return pose()
    this.lance(new THREE.LineCurve3(this.camera.position.clone(), new THREE.Vector3(p.x, p.y, p.z)), { az: p.az, el: p.el, champ }, duree, 0, pose)
  }

  pas(dt: number): boolean {
    dt = Math.min(dt, 0.25)
    this.monde_?.prepare(3)
    const r = auRepos(this.camera.aspect)
    if (r !== this.repos) {
      if (this.champVise === this.repos) this.champ = this.champVise = r
      this.repos = r
    }
    if (this.vol) this.avanceVol(dt)
    else if (this.mode === 'ciel') this.pasCiel(dt)
    else this.pasRue(dt)
    this.vise_()
    const c = this.camera, p = c.position
    const s = `${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)},${this.azVu.toFixed(3)},${this.elVu.toFixed(3)},${c.fov.toFixed(3)},${c.aspect.toFixed(4)}`
    const bouge = s !== this.derniere
    this.derniere = s
    return bouge
  }

  private place(x: number, y: number, z: number, az: number, el: number, champ: number) {
    const c = this.camera
    this.azVu = az
    this.elVu = el
    c.position.set(x, y, z)
    c.quaternion.setFromEuler(new THREE.Euler(el * RAD, -az * RAD, 0, 'YXZ'))
    c.fov = champ
    c.near = y - this.pied.y > 8 ? 0.5 : 0.08
    c.updateProjectionMatrix()
    c.updateMatrixWorld(true)
  }

  // --- Rue ---

  private debout(p: Pied, az: number, el: number) {
    this.vol = null
    this.fige = null
    this.but = null
    this.pied = { x: p.x, y: p.y, z: p.z }
    this.oeil = p.y + OEIL
    this.az = az
    this.el = el
    this.champ = this.champVise = this.repos
    this.voeil = this.vx = this.vz = this.tourne = this.bloque = this.balancier = 0
    this.libres = [{ ...this.pied }]
    this.change('rue')
  }

  /** Quitte une vue imposée : pieds au sol si l'on y tient, sinon au point libre le plus proche. */
  private reprend() {
    const f = this.fige!, m = this.monde_!
    this.fige = null
    const y = m.sol(f.x, f.y, f.z, 4)
    if (y !== null && m.bord(f.x, f.z).d >= 0 && m.libre(f.x, y, f.z)) {
      this.pied = { x: f.x, y, z: f.z }
      this.champVise = this.repos
      this.libres = [{ ...this.pied }]
      return
    }
    const c = m.proche(f.x, f.z)
    if (c) this.descend(c, this.az, this.el)
  }

  private pasRue(dt: number) {
    const m = this.monde_, on = (...c: string[]) => c.some((x) => this.touches.has(x))
    // Flèches de côté : tourner sans la souris, faire un pas de côté avec elle.
    const pris = this.capture
    let ax = this.manette.x + +on('KeyD') - +on('KeyA'), ay = this.manette.y + +on('KeyW', 'ArrowUp') - +on('KeyS', 'ArrowDown')
    let t = 0
    if (pris) ax += +on('ArrowRight') - +on('ArrowLeft')
    else t = +on('ArrowRight') - +on('ArrowLeft')
    const k = 1 - Math.exp(-dt / 0.055) // 93 % de la vitesse en 0,15 s
    this.tourne += (t * 80 - this.tourne) * k
    if (Math.abs(this.tourne) < 0.05) this.tourne = 0
    this.az += this.tourne * dt
    this.el = borne(this.el + (+on('PageUp') - +on('PageDown')) * 45 * dt, -85, 85)
    if (this.tourne && this.fige) this.fige.az = this.az
    if (this.fige) this.fige.el = this.el
    const l = Math.hypot(ax, ay)
    if (this.fige && m && l > 0.05) this.reprend()
    if (this.vol) return
    if (this.fige) {
      const f = this.fige
      this.champ += (this.champVise - this.champ) * (1 - Math.exp(-dt * 12))
      return this.place(f.x, f.y, f.z, f.az, f.el, this.champ)
    }

    let wx = 0, wz = 0
    if (l > 0.05) {
      this.but = null
      const v = ((on('ShiftLeft', 'ShiftRight') ? COURSE : MARCHE_VITE) * Math.min(1, l)) / l, a = this.az * RAD
      wx = (Math.sin(a) * ay + Math.cos(a) * ax) * v
      wz = (-Math.cos(a) * ay + Math.sin(a) * ax) * v
    } else if (this.but) {
      const dx = this.but.x - this.pied.x, dz = this.but.z - this.pied.z, d = Math.hypot(dx, dz)
      this.but.reste -= dt
      if (d < 0.08 || this.but.reste < 0) this.but = null
      else {
        const v = Math.min(3.2, d * 3) / d
        wx = dx * v
        wz = dz * v
      }
    }
    this.vx += (wx - this.vx) * k
    this.vz += (wz - this.vz) * k
    if (!wx && !wz && Math.hypot(this.vx, this.vz) < 0.01) this.vx = this.vz = 0
    let fait = 0
    if (m && (this.vx || this.vz)) {
      const x = this.pied.x, z = this.pied.z, voulu = Math.hypot(this.vx, this.vz) * dt
      fait = m.avance(this.pied, this.vx * dt, this.vz * dt)
      if (fait < voulu * 0.25 && l > 0.05) fait += this.contourne(wx, wz, dt)
      // La vitesse suit le mouvement réel : rien ne s'accumule contre un mur.
      if (fait < voulu * 0.9) {
        this.vx = (this.pied.x - x) / dt
        this.vz = (this.pied.z - z) / dt
      }
      this.surveille(voulu, fait, dt)
    }

    // L'œil suit le sol en douceur, sans bond sur les bordures.
    const w = 15, h0 = this.oeil - (this.pied.y + OEIL), j = (this.voeil + w * h0) * dt, f = Math.exp(-w * dt)
    this.oeil = this.pied.y + OEIL + (h0 + j) * f
    this.voeil = (this.voeil - w * j) * f
    if (Math.abs(this.oeil - this.pied.y - OEIL) < 3e-4 && Math.abs(this.voeil) < 1e-3) (this.oeil = this.pied.y + OEIL), (this.voeil = 0)
    // Un zoom sert à regarder : il s'efface doucement quand on se remet en marche.
    this.repit = Math.max(0, this.repit - dt)
    if (fait > 0 && (wx || wz) && !this.repit) {
      this.champVise += (this.repos - this.champVise) * (1 - Math.exp(-dt / 0.7))
      if (Math.abs(this.champVise - this.repos) < 0.05) this.champVise = this.repos
    }
    this.champ += (this.champVise - this.champ) * (1 - Math.exp(-dt * 12))
    if (Math.abs(this.champ - this.champVise) < 0.01) this.champ = this.champVise
    const vitesse = dt > 0 ? fait / dt : 0
    this.balancier += ((this.balance ? borne(vitesse / MARCHE_VITE, 0, 1.3) : 0) - this.balancier) * (1 - Math.exp(-dt * 7))
    if (this.balancier < 1e-3) this.balancier = 0
    this.phase += (fait / 0.75) * Math.PI // un pas tous les 75 cm
    const h = Math.sin(this.phase * 2) * 0.011 * this.balancier, c = Math.sin(this.phase) * 0.008 * this.balancier
    this.place(this.pied.x + Math.cos(this.az * RAD) * c, this.oeil + h, this.pied.z + Math.sin(this.az * RAD) * c, this.az, this.el, this.champ)
  }

  /** Face à un obstacle étroit (potelet, tronc), on le contourne ; face à un mur, non. */
  private contourne(wx: number, wz: number, dt: number): number {
    const v = Math.hypot(wx, wz), m = this.monde_!, p = this.pied
    if (!v) return 0
    const ux = wx / v, uz = wz / v
    for (const s of [1, -1]) {
      const x = p.x - uz * s * 0.45 + ux * 0.75, z = p.z + ux * s * 0.45 + uz * 0.75
      const y = m.sol(x, p.y + MARCHE, z, MARCHE * 2)
      if (y === null || !m.libre(x, y, z) || m.bord(x, z).d < 0.1) continue
      const d = m.avance(p, (ux * 0.3 - uz * s) * v * 0.7 * dt, (uz * 0.3 + ux * s) * v * 0.7 * dt)
      if (d > 1e-3) return d
    }
    return 0
  }

  /** Garde en mémoire les derniers points libres et y revient si le corps est prisonnier depuis 0,7 s. */
  private surveille(voulu: number, fait: number, dt: number) {
    const p = this.pied, d = this.libres.at(-1)
    if (fait > voulu * 0.5) {
      this.bloque = 0
      if ((!d || Math.hypot(p.x - d.x, p.z - d.z) > 0.6) && this.monde_!.libre(p.x, p.y, p.z)) {
        this.libres.push({ ...p })
        if (this.libres.length > 24) this.libres.shift()
      }
      return
    }
    this.bloque += dt
    if (this.bloque < 0.7) return
    this.bloque = 0
    if (!this.monde_!.coince(p)) return
    while (this.libres.length > 1 && Math.hypot(this.libres.at(-1)!.x - p.x, this.libres.at(-1)!.z - p.z) < 0.3) this.libres.pop()
    let r: Pied | null = this.libres.pop() ?? null
    if (!r || this.monde_!.coince(r)) r = this.monde_!.proche(p.x, p.z)
    if (r) Object.assign(this.pied, { x: r.x, y: r.y, z: r.z })
    this.vx = this.vz = 0
  }

  // --- Ciel et rue ---

  /** La touche unique : monte, ou redescend là où l'on était. */
  bascule() {
    if (!this.monde_ || this.attente) return
    if (this.mode === 'rue') return this.monte()
    const r = this.retour ?? { pied: this.monde_.proche(this.ciel.x, this.ciel.z)!, az: this.az, el: 0 }
    if (r.pied) this.descend(r.pied, r.az, r.el)
  }

  private monte() {
    const m = this.monde_!, p = this.camera.position
    this.rends()
    this.but = null
    // Redécollage en cours de descente : on garde le point d'arrivée prévu.
    if (!this.vol) {
      const c = this.fige ? m.proche(p.x, p.z) : this.pied
      if (c) this.retour = { pied: { x: c.x, y: c.y, z: c.z }, az: this.az, el: this.el }
    }
    const s = this.borneCiel({ x: p.x, z: p.z, dist: 46, az: this.azVu, pente: 52 })
    this.vise = s
    const arrivee = this.oeilCiel(s)
    const fin = () => {
      this.vol = null
      this.ciel = { ...s }
    }
    this.fige = null
    this.vx = this.vz = this.tourne = 0
    this.change('ciel')
    const c = trajet(m, arrivee, p.clone())
    if (!c || this.calme) return this.coupe(fin)
    this.lance(c, { az: s.az, el: -s.pente, champ: CHAMP_CIEL }, DUREE, -1, fin, true)
  }

  /** Descend à un point au sol. */
  descend(p: Pied, az: number, el = 0) {
    const m = this.monde_!
    const fin = () => this.debout(p, az, el)
    this.repere = null
    this.retour = { pied: { x: p.x, y: p.y, z: p.z }, az, el }
    this.change('rue')
    const c = this.calme ? null : trajet(m, this.camera.position.clone(), new THREE.Vector3(p.x, p.y + OEIL, p.z))
    if (!c) return this.coupe(fin)
    this.lance(c, { az, el, champ: this.repos }, DUREE, 1, fin)
  }

  private coupe(f: () => void) {
    this.vol = null
    this.attente = true
    this.fondu(() => {
      this.attente = false
      f()
    })
  }

  private lance(c: THREE.Curve<THREE.Vector3>, a: Vol['a'], duree: number, sens: Vol['sens'], fin: () => void, inverse = false) {
const courbe = inverse ? new Rebours(c) : c
    this.vol = { courbe, t: 0, duree, de: { az: this.azVu, el: this.elVu, champ: this.camera.fov }, a, sens, fin }
  }

  private avanceVol(dt: number) {
    const v = this.vol!
    v.t = Math.min(1, v.t + dt / v.duree)
    const u = doux(v.t), p = v.courbe.getPoint(u)
    const e = v.sens === 1 ? doux(borne(v.t * 1.3 - 0.3, 0, 1)) : v.sens === -1 ? doux(borne(v.t * 1.3, 0, 1)) : u
    this.az = v.de.az + ecart(v.de.az, v.a.az) * u
    this.place(p.x, p.y, p.z, this.az, v.de.el + (v.a.el - v.de.el) * e, v.de.champ + (v.a.champ - v.de.champ) * u)
    if (v.t < 1) return
    v.fin()
    if (this.mode === 'rue') this.pasRue(0)
    else this.pasCiel(0)
  }

  private change(m: 'rue' | 'ciel') {
    if (this.mode === m) return
    this.mode = m
    this.surMode()
  }

  private get altSol() {
    return this.retour?.pied.y ?? this.pied.y
  }

  private oeilCiel(s: Ciel) {
    return regard(s.az, -s.pente).multiplyScalar(-s.dist).add(new THREE.Vector3(s.x, this.altSol, s.z))
  }

  /** Reste au-dessus des toits et près du tronçon. */
  private borneCiel(s: Ciel): Ciel {
    const b = this.monde_!.boite, bas = borne(b.max.y - this.altSol + 4, 14, 34)
    s.dist = borne(s.dist, bas * 1.02, 130)
    s.pente = borne(s.pente, Math.max(18, Math.asin(Math.min(1, bas / s.dist)) / RAD), 89)
    s.x = borne(s.x, b.min.x - 15, b.max.x + 15)
    s.z = borne(s.z, b.min.z - 15, b.max.z + 15)
    return s
  }

  private pasCiel(dt: number) {
    if (this.attente || !this.monde_) return
    const on = (...c: string[]) => +c.some((x) => this.touches.has(x)), g = this.vise, c = this.ciel
    const fx = on('KeyD') - on('KeyA'), fy = on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown')
    if (fx || fy) {
      const s = g.dist * 0.6 * dt, a = g.az * RAD
      g.x += (Math.sin(a) * fy + Math.cos(a) * fx) * s
      g.z += (-Math.cos(a) * fy + Math.sin(a) * fx) * s
      this.souris = null // au clavier, le repère se tient au centre
    }
    g.az += (on('ArrowRight') - on('ArrowLeft')) * 70 * dt
    g.pente += (on('PageUp') - on('PageDown')) * 40 * dt
    g.dist *= Math.exp((on('NumpadSubtract') - on('NumpadAdd')) * 1.3 * dt)
    this.borneCiel(g)
    const k = this.calme ? 1 : 1 - Math.exp(-dt * 13)
    c.x += (g.x - c.x) * k
    c.z += (g.z - c.z) * k
    c.az += (g.az - c.az) * k
    c.pente += (g.pente - c.pente) * k
    c.dist += (g.dist - c.dist) * k
    if (Math.abs(g.x - c.x) + Math.abs(g.z - c.z) + Math.abs(g.az - c.az) + Math.abs(g.pente - c.pente) + Math.abs(g.dist - c.dist) < 2e-3) Object.assign(c, g)
    const p = this.oeilCiel(c)
    this.az = c.az
    this.place(p.x, p.y, p.z, c.az, -c.pente, CHAMP_CIEL)
  }

  // --- Repère au sol ---

  private rayonVue(px?: number, py?: number) {
    const r = this.vue.getBoundingClientRect()
    const v = new THREE.Vector3(px === undefined ? 0 : ((px - r.left) / r.width) * 2 - 1, py === undefined ? 0 : 1 - ((py - r.top) / r.height) * 2, 0.5)
    const o = this.camera.position.clone()
    return { o, d: v.unproject(this.camera).sub(o).normalize() }
  }

  private vise_() {
    const m = this.monde_, ciel = this.mode === 'ciel'
    this.repere = null
    if (!m || this.vol || this.attente || this.glisse || this.capture || (!ciel && (!this.aller || !this.souris))) return
    const { o, d } = this.rayonVue(this.souris?.x, this.souris?.y)
    const h = m.rayon(o, o.clone().addScaledVector(d, 400))
    const t = (this.altSol - o.y) / d.y
    const p = h ?? (d.y < -0.05 ? o.clone().addScaledVector(d, t) : null)
    if (!p) return
    // En rue, on ne va qu'à un point du sol réellement visé.
    const c = m.proche(p.x, p.z)
    if (!c || (!ciel && (Math.hypot(c.x - p.x, c.z - p.z) > 0.6 || Math.abs(c.y - p.y) > 0.5))) return
    this.repere = { x: c.x, y: c.y, z: c.z, az: ciel ? m.axe(c.x, c.z, this.azVu) : this.az }
  }

  /** Clic ou Entrée : descendre au repère, ou y marcher. */
  valide() {
    const r = this.repere
    if (!r) return
    if (this.mode === 'ciel') this.descend(r, r.az, 0)
    else {
      const d = Math.hypot(r.x - this.pied.x, r.z - this.pied.z)
      if (this.fige) this.reprend()
      if (this.vol) return
      this.but = { x: r.x, z: r.z, reste: d / 2 + 2 }
    }
  }

  // --- Entrées ---

  rends() {
    if (this.capture) document.exitPointerLock()
  }

  private prends() {
    if (this.capture) return
    try {
      // Refus possible juste après Échap : sans gravité, glisser marche toujours.
      void Promise.resolve(this.vue.requestPointerLock?.()).catch(() => {})
    } catch {
      /* idem */
    }
  }

  private ecoute() {
    const v = this.vue
    let id = -1, x = 0, y = 0, t0 = 0, trajetSouris = 0, deplace = false, bouton = 0
    v.addEventListener('contextmenu', (e) => e.preventDefault())
    v.addEventListener('pointerdown', (e) => {
      v.focus({ preventScroll: true })
      if (this.capture || id !== -1) return
      id = e.pointerId
      try {
        v.setPointerCapture(id)
      } catch {
        /* second clic pendant la capture de la souris : rien à suivre */
      }
      x = e.clientX
      y = e.clientY
      t0 = e.timeStamp
      trajetSouris = 0
      bouton = e.button
      deplace = e.button !== 0 || e.shiftKey || e.ctrlKey
    })
    v.addEventListener('pointermove', (e) => {
      if (this.capture) {
        // Sauts aberrants de certains navigateurs à la capture.
        if (Math.abs(e.movementX) > 400 || Math.abs(e.movementY) > 400) return
        const s = 0.11 * (this.champ / this.repos)
        return this.tourneVue(e.movementX * s, -e.movementY * s)
      }
      this.souris = { x: e.clientX, y: e.clientY }
      if (e.pointerId !== id) return
      const dx = e.clientX - x, dy = e.clientY - y
      trajetSouris += Math.hypot(dx, dy)
      if (trajetSouris < 5) return
      const ox = x, oy = y
      x = e.clientX
      y = e.clientY
      if (!this.glisse) {
        this.glisse = true
        v.dataset.glisse = '1'
        this.surGeste()
      }
      if (this.mode === 'rue') {
        const s = (this.champ / v.clientHeight) * 1.25
        this.tourneVue(-dx * s, dy * s)
      } else if (!this.vol) {
        if (deplace) this.traine(ox, oy, x, y)
        else {
          this.vise.az += dx * 0.28
          this.vise.pente += dy * 0.2
          this.borneCiel(this.vise)
        }
      }
    })
    const leve = (e: PointerEvent) => {
      if (e.pointerId !== id) return
      id = -1
      this.glisse = false
      delete v.dataset.glisse
      if (e.type !== 'pointerup' || trajetSouris >= 5 || bouton !== 0 || deplace || e.timeStamp - t0 > 600 || this.enVol) return
      this.surGeste()
      this.souris = { x: e.clientX, y: e.clientY }
      this.vise_()
      if (this.mode === 'ciel' || this.aller || e.pointerType === 'touch') return this.valide()
      this.prends()
    }
    v.addEventListener('pointerup', leve)
    v.addEventListener('pointercancel', leve)
    v.addEventListener('pointerleave', () => id === -1 && (this.souris = null))
    document.addEventListener('pointerlockchange', () => {
      // Capture accordée trop tard, la vue du ciel déjà demandée : elle rendrait la souris muette.
      if (this.capture && this.mode === 'ciel') return this.rends()
      this.glisse = false
      id = -1
      delete v.dataset.glisse
      this.surCapture(this.capture)
    })
    v.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault()
        this.surGeste()
        // Pincement du pavé tactile : le navigateur envoie de petits pas avec ctrlKey.
        const d = borne(e.deltaY * (e.deltaMode === 1 ? 24 : 1) * (e.ctrlKey ? 5 : 1), -160, 160)
        if (this.mode === 'rue') (this.champVise = borne(this.champVise * Math.exp(d * 0.0011), 18, 75)), (this.repit = 0.6)
        else if (!this.vol) this.zoome(Math.exp(d * 0.0017), e.clientX, e.clientY)
      },
      { passive: false },
    )

    const code = (e: KeyboardEvent) => (e.key === '+' || e.key === '=' ? 'NumpadAdd' : e.key === '-' ? 'NumpadSubtract' : e.code)
    addEventListener('keydown', (e) => {
      const c = e.target as HTMLElement
      if (e.metaKey || e.ctrlKey || e.altKey || ecrit(c)) return
      const surVue = c === v || c === document.body || c === document.documentElement
      const k = code(e)
      if (/^(Arrow|Page)/.test(k) && c.closest?.('[data-defile]')) return
      if ((k === 'Space' || k === 'Enter') && !surVue) return
      if (k === 'KeyC' || k === 'Space') {
        e.preventDefault()
        if (!e.repeat) (this.surGeste(), this.bascule())
        return
      }
      if (k === 'Enter') return this.valide()
      if (!/^(Key[WASD]|Arrow|Page|Shift|Numpad(Add|Subtract))/.test(k)) return
      if (/^(Arrow|Page)/.test(k)) e.preventDefault()
      if (!e.repeat && !k.startsWith('Shift')) this.surGeste()
      if (this.tenues.has(e.code)) return
      this.tenues.set(e.code, k)
      this.touches.add(k)
    })
    // Sur Mac, une touche relâchée pendant Cmd ne le dit pas : on relâche tout.
    const lache = () => (this.touches.clear(), this.tenues.clear())
    addEventListener('keyup', (e) => {
      if (e.key === 'Meta') return lache()
      // « - » peut être relâché en « 6 » si Maj est venu entre-temps : on suit la touche, pas le caractère.
      const k = this.tenues.get(e.code)
      this.tenues.delete(e.code)
      if (k && ![...this.tenues.values()].includes(k)) this.touches.delete(k)
    })
    addEventListener('blur', lache)
    document.addEventListener('visibilitychange', lache)
  }

  private tourneVue(daz: number, del: number) {
    if (this.vol || this.mode !== 'rue') return
    this.az += daz
    this.el = borne(this.el + del, -85, 85)
    if (this.fige) (this.fige.az = this.az), (this.fige.el = this.el)
    this.surGeste()
  }

  /** Point du plan de la rue sous un pixel, pour la vue visée. */
  private auSol(px: number, py: number): THREE.Vector3 | null {
    const r = this.vue.getBoundingClientRect(), g = this.vise, t = Math.tan((CHAMP_CIEL * RAD) / 2)
    const d = new THREE.Vector3((((px - r.left) / r.width) * 2 - 1) * t * (r.width / r.height), (1 - ((py - r.top) / r.height) * 2) * t, -1)
      .applyEuler(new THREE.Euler(-g.pente * RAD, -g.az * RAD, 0, 'YXZ'))
      .normalize()
    if (d.y > -0.05) return null
    const o = this.oeilCiel(g)
    return o.addScaledVector(d, (this.altSol - o.y) / d.y)
  }

  private traine(ax: number, ay: number, bx: number, by: number) {
    const a = this.auSol(ax, ay), b = this.auSol(bx, by)
    if (!a || !b) return
    this.vise.x += borne(a.x - b.x, -30, 30)
    this.vise.z += borne(a.z - b.z, -30, 30)
    this.borneCiel(this.vise)
  }

  /** Le point sous le curseur reste sous le curseur. */
  private zoome(f: number, px: number, py: number) {
    const a = this.auSol(px, py)
    this.vise.dist *= f
    this.borneCiel(this.vise)
    const b = a && this.auSol(px, py)
    if (!a || !b) return
    this.vise.x += borne(a.x - b.x, -30, 30)
    this.vise.z += borne(a.z - b.z, -30, 30)
    this.borneCiel(this.vise)
  }
}
