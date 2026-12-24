// Chef d'orchestre : époques, caméra, lecture, adresse partageable. L'interface est dans ui/.
import * as THREE from 'three'
import { Data } from './data'
import { type AirState, EYE, Rig } from './engine/camera/rig'
import { Backend, type View } from './engine/gl/backend'
import { Loader, Solid } from './engine/loader'
import { EPOCHS, type EpochCode, type ModelIndex, type Tier } from './engine/types'
import { type Hit, World } from './engine/world'
import { EPOCH } from './epochs'
import { getLang, type Lang, setLang, t } from './i18n'
import { Markers } from './markers'
import { Sound } from './sound'
import { Ui } from './ui/ui'
import { decodeView, encodeAir, encodeWalk, readUrl, writeUrl } from './url'

const isEpoch = (s: string | null | undefined): s is EpochCode => !!s && (EPOCHS as readonly string[]).includes(s)

export class App {
  readonly ui: Ui
  rig!: Rig
  backend!: Backend
  data!: Data
  sound = new Sound()
  markers!: Markers
  private loader!: Loader
  private index: ModelIndex = { epochs: {}, blocks: {} }
  private worlds = new Map<EpochCode, World>()
  epoch: EpochCode = '2026'
  /** Époque demandée, en cours de chargement. */
  pending: EpochCode | null = null
  private pendingSince = 0
  compare: { epoch: EpochCode; split: number } | null = null
  historian = false
  /** Liste des photos situées, ouverte ou non. */
  gallery = false
  /** Page des sources et licences, ouverte ou non. */
  credits = false
  /** Plan ouvert à côté de la vue. */
  plan = false
  selected: string | null = null
  photo: string | null = null
  /** Comparaison photo et 3D : superposées avec une opacité, ou séparées par un rideau. */
  photoMode: 'over' | 'cut' = 'over'
  photoMix = { over: 0.7, cut: 0.5 }
  private overlay = 0
  private focusAmount = 0
  private dissolving = false
  private last = 0
  private dragging = false
  private started = false
  private clock = 0
  private idleTime = 0
  private rest = 0
  private seen = -1
  frames = 0

  constructor(root: HTMLElement) {
    this.ui = new Ui(root, this)
  }

  /** Époques pour lesquelles des îlots sont livrés. */
  get available(): EpochCode[] {
    return EPOCHS.filter((e) => this.index.blocks[e]?.length)
  }

  get world(): World | null {
    return this.worlds.get(this.epoch) ?? null
  }

  async start() {
    const url = readUrl()
    const lang: Lang = url.l === 'de' || url.l === 'fr' ? url.l : navigator.language.startsWith('de') ? 'de' : 'fr'
    setLang(lang)
    const test = url.get('models') === 'test'
    const base = new URL(test ? 'models-test/' : 'models/', document.baseURI).href
    this.data = new Data(test ? base + 'data/' : new URL('data/', document.baseURI).href)
    this.data.test = test
    this.ui.build()

    const tier = pickTier(url.get('q'))
    try {
      this.backend = new Backend(this.ui.canvas, tier)
    } catch {
      this.ui.fatal('noWebgl')
      return
    }
    const [idx] = await Promise.all([
      fetch(base + 'index.json').then((r) => (r.ok ? (r.json() as Promise<ModelIndex>) : this.index), () => this.index),
      this.data.load(),
      this.backend.library.init(new URL('textures/materials.json', document.baseURI).href),
    ])
    this.index = idx
    this.loader = new Loader(this.backend, base)
    this.backend.library.onLoad = (cutout) => {
      if (cutout) this.backend.redrawShadows()
      this.worlds.forEach((w) => w.stage.version++)
    }
    this.rig = new Rig(this.ui.canvas)
    this.markers = new Markers(this)

    const have = this.available
    this.epoch = isEpoch(url.e) && have.includes(url.e) ? url.e : (have.at(-1) ?? '2026')
    this.historian = url.h === '1'
    this.plan = url.m === '1'
    if (isEpoch(url.c) && have.includes(url.c) && url.c !== this.epoch) this.compare = { epoch: url.c, split: 0.5 }
    const w = this.ensure(this.epoch)
    if (this.compare) this.ensure(this.compare.epoch)

    this.rig.onTap = (x, y) => this.tap(x, y)
    this.rig.onGesture = () => this.ui.gesture()
    this.rig.onMode = () => this.ui.render()
    const b = w ? w.bounds : new THREE.Box3()
    this.rig.bounds.copy(b)
    this.rig.ground = this.streetLevel(w)
    this.rig.world = w
    this.openView(url.v, b)
    // La vue suit la place que lui donne la feuille de style, pas la fenêtre.
    // Appliqué juste avant l'image suivante : jamais d'image vide.
    new ResizeObserver(() => (this.resized = true)).observe(this.ui.canvas)
    addEventListener('keydown', (e) => e.key === 'Escape' && this.escape())
    this.resize()
    this.ui.render()
    if (url.b) this.select(url.b)
    if (url.p) void this.goPhoto(url.p)
    this.last = performance.now()
    requestAnimationFrame(this.loop)
  }

  private streetLevel(w: World | null) {
    // Médiane des pieds d'îlots : l'altitude des rues, à peu de chose près.
    const z = w?.blocks.map((b) => b.box.min.y).sort((a, c) => a - c) ?? []
    return z.length ? z[z.length >> 1] : 4
  }

  private openView(v: string | undefined, b: THREE.Box3) {
    const view = decodeView(v)
    const r = this.rig
    if (view && 'walk' in view) {
      const p = view.walk
      r.setWalk(new THREE.Vector3(p.x, p.y, p.z), p.az, p.pitch)
    } else if (view) r.setAir(view.air)
    else {
      const c = b.isEmpty() ? new THREE.Vector3() : b.getCenter(new THREE.Vector3())
      const detail = this.world?.blocks.filter((k) => k.has(0)) ?? []
      if (detail.length) {
        const d = new THREE.Box3()
        for (const k of detail) d.union(k.box)
        d.getCenter(c)
      }
      const size = b.isEmpty() ? 400 : Math.max(b.max.x - b.min.x, b.max.z - b.min.z)
      // Soleil dans le dos, un peu de côté : façades éclairées et relief lisible. Le nord reste en haut si possible.
      const s = this.world?.stage.sunDir ?? new THREE.Vector3(0, 1, 1)
      const back = (Math.atan2(-s.x, s.z) * 180) / Math.PI
      const wrap = (a: number) => ((a + 540) % 360) - 180
      const az = [wrap(back - 38), wrap(back + 38)].sort((p, q) => Math.abs(p) - Math.abs(q))[0]
      const near: AirState = { x: c.x, z: c.z, dist: Math.min(420, Math.max(120, size * 0.55)), az, pitch: 33 }
      const far: AirState = { x: c.x - 40, z: c.z + 60, dist: near.dist * 2.6, az: az - 28, pitch: 47 }
      this.introPlan = { from: far, to: near }
      r.setAir(far)
    }
  }
  private introPlan: { from: AirState; to: AirState } | null = null

  private resized = false
  private clear = 0
  private resize() {
    this.resized = false
    const r = this.ui.canvas.getBoundingClientRect()
    this.backend.resize(r.width, r.height)
    this.seen = -1
  }

  private ensure(code: EpochCode): World | null {
    const metas = this.index.blocks[code]
    if (!metas?.length) return null
    let w = this.worlds.get(code)
    if (!w) {
      w = new World(code, this.index.epochs[code] ?? {}, metas, EPOCH[code].light, this.backend, this.loader)
      this.worlds.set(code, w)
      if (this.selected) w.select(this.selected)
    }
    return w
  }

  // --- Commandes ---

  setEpoch(code: EpochCode) {
    if (code === this.epoch || !this.available.includes(code)) return
    if (this.compare?.epoch === code) {
      // On échange les deux côtés du rideau.
      this.compare.epoch = this.epoch
      this.epoch = code
      this.afterEpoch()
      return
    }
    this.pending = code
    this.pendingSince = performance.now()
    this.ensure(code)
    this.ui.render()
  }

  private swap(code: EpochCode) {
    this.backend.beginDissolve()
    this.dissolving = true
    this.backend.setDissolve(0)
    const before = this.world
    this.epoch = code
    this.pending = null
    this.afterEpoch(before)
  }

  private afterEpoch(before: World | null = null) {
    const w = this.world!
    this.rig.world = w
    this.rig.bounds.copy(w.bounds)
    this.seen = -1
    if (this.rig.mode === 'walk' && before) this.stayOutside(before, w)
    this.sound.play(this.epoch)
    this.markers.refresh()
    this.ui.render()
  }

  /** Le promeneur ne doit pas se retrouver dans un mur qui n'existait pas à l'autre époque. */
  private stayOutside(before: World, after: World) {
    const p = this.rig.pose
    const open = (w: World, x: number, z: number) => {
      const h = w.drop(x, z, 200)
      return h && h.kind !== Solid.Water && Math.abs(h.point.y - (p.y - EYE)) < 1.6 ? h : null
    }
    if (open(after, p.x, p.z) || !open(before, p.x, p.z)) return
    for (let r = 1; r < 45; r += 1)
      for (let k = 0; k < 8 + r; k++) {
        const a = (k / (8 + r)) * Math.PI * 2, x = p.x + Math.cos(a) * r, z = p.z + Math.sin(a) * r
        const h = open(after, x, z)
        if (!h || !open(after, x + 0.5, z) || !open(after, x - 0.5, z) || !open(after, x, z + 0.5) || !open(after, x, z - 0.5)) continue
        this.rig.setWalk(h.point, p.az, p.pitch)
        this.ui.toast(t('moved', EPOCH[after.code].when[getLang()], r))
        return
      }
  }

  toggleCompare(code?: EpochCode) {
    if (this.compare && !code) this.compare = null
    else {
      const others = this.available.filter((e) => e !== this.epoch)
      const c = code ?? (others.includes('1895') ? '1895' : others[0])
      if (!c) return
      this.compare = { epoch: c, split: this.compare?.split ?? 0.5 }
      this.ensure(c)
    }
    this.seen = -1
    this.ui.render()
    this.frameSelected()
  }

  setSplit(x: number, dragging: boolean) {
    if (!this.compare) return
    this.compare.split = Math.min(0.97, Math.max(0.03, x))
    this.dragging = dragging
    this.ui.placeCurtain()
  }

  setLang(l: Lang) {
    setLang(l)
    this.ui.render()
    this.markers.refresh()
  }

  /** La colonne de droite ne montre qu'une chose à la fois. */
  toggle(k: 'historian' | 'gallery' | 'credits' | 'plan') {
    this[k] = !this[k]
    if (k === 'gallery' || k === 'credits') {
      if (k === 'gallery') this.credits = false
      else this.gallery = false
      if (this[k] && this.selected) return this.select(null, true)
    } else if (k === 'historian' && this.historian) this.gallery = this.credits = false
    this.seen = -1
    this.markers.refresh()
    this.ui.render()
  }

  /** Croix de la colonne, ou Échap. */
  closePanel() {
    if (this.selected) this.select(null)
    else if (this.gallery) this.toggle('gallery')
    else if (this.credits) this.toggle('credits')
    else if (this.historian) this.toggle('historian')
    else if (this.plan) this.toggle('plan')
    else return false
    return true
  }

  toggleSound() {
    this.sound.toggle(this.epoch)
    this.ui.render()
  }

  select(id: string | null, keep = false) {
    if (id === this.selected) return
    if (!keep) this.gallery = this.credits = false
    this.selected = id
    this.worlds.forEach((w) => w.select(id))
    this.seen = -1
    this.ui.render()
  }

  /** Amène un bâtiment dans la partie de l'image que la fiche ne couvre pas. */
  private frameSelected() {
    const { rig, world } = this
    if (!this.selected || !world || rig.mode !== 'air' || rig.flying) return
    const c = world.centre(this.selected)
    if (!c) return
    const s = c.clone().project(rig.camera)
    const free = this.ui.freeArea()
    const r = this.ui.canvas.getBoundingClientRect()
    const x = r.left + (s.x * 0.5 + 0.5) * r.width, y = r.top + (0.5 - s.y * 0.5) * r.height
    const mx = free.width * 0.15, my = free.height * 0.2
    if (s.z < 1 && x > free.left + mx && x < free.right - mx && y > free.top + my && y < free.bottom - my) return
    const { origin, dir } = rig.rayAt(free.left + free.width / 2, free.top + free.height / 2)
    if (dir.y > -0.05) return
    const k = (c.y - origin.y) / dir.y
    rig.pan(c.x - origin.x - dir.x * k, c.z - origin.z - dir.z * k)
  }

  private escape() {
    if (this.ui.closeMenu()) return
    if (this.photo) this.leavePhoto()
    else if (this.closePanel()) return
    else if (this.rig.mode === 'walk' && !this.rig.flying) this.rig.ascend()
  }

  /** Bouton principal : descendre, remonter ou quitter la photo. */
  go() {
    if (this.photo) return this.leavePhoto()
    if (this.rig.mode === 'walk') return this.rig.ascend()
    const w = this.world
    if (!w) return
    const r = this.ui.canvas.getBoundingClientRect()
    const { origin, dir } = this.rig.rayAt(r.left + r.width / 2, r.top + r.height * 0.55)
    const h = w.cast(origin, dir)
    if (!h) return this.ui.toast(t('noStreet'))
    this.land(h.point)
  }

  private isStreet(h: Hit | null): h is Hit {
    return !!h && h.kind === Solid.Ground && h.normal.y > 0.8 && Math.abs(h.point.y - this.rig.ground) < 5
  }

  /** Cherche la rue dégagée la plus proche, puis la direction la plus ouverte. */
  private land(p: THREE.Vector3) {
    const best = this.spot(p)
    if (!best) return this.ui.toast(t('noStreet'))
    this.world!.warm(best.at, 60)
    this.rig.descend(best.at, best.az)
  }

  /** Va dans la rue la plus proche d'un point du plan : en vol depuis les airs, en fondu depuis la rue. */
  visit(x: number, y: number) {
    if (!this.world || this.rig.flying) return
    if (this.photo) this.leavePhoto()
    this.introPlan = null
    const best = this.spot(new THREE.Vector3(x, 0, -y))
    if (!best) return this.ui.toast(t('noStreet'))
    // Au téléphone le plan couvre la vue : il s'efface pour montrer où l'on arrive.
    if (this.plan && matchMedia('(max-width: 899px)').matches) this.toggle('plan')
    if (this.rig.mode === 'air') return this.land(best.at)
    this.world.warm(best.at, 60)
    this.backend.beginDissolve()
    this.dissolving = true
    this.clock = 0
    this.backend.setDissolve(0)
    this.rig.setWalk(best.at, best.az, 0)
    this.seen = -1
  }

  private spot(p: THREE.Vector3) {
    const w = this.world!
    const eye = new THREE.Vector3()
    let best: { at: THREE.Vector3; az: number; score: number } | null = null
    for (let r = 0; r < 70 && !(best && best.score > 26); r += 2.5) {
      const n = r ? Math.ceil(r * 1.2) + 5 : 1
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2
        const h = w.drop(p.x + Math.cos(a) * r, p.z + Math.sin(a) * r, 200)
        if (!this.isStreet(h)) continue
        eye.copy(h.point).setY(h.point.y + EYE)
        let clear = Infinity, far = 0, az = this.rig.pose.az
        for (let i = 0; i < 16; i++) {
          const q = i * 22.5
          const d = new THREE.Vector3(Math.sin((q * Math.PI) / 180), 0, -Math.cos((q * Math.PI) / 180))
          const l = w.cast(eye, d, 90)?.distance ?? 90
          clear = Math.min(clear, l)
          const off = Math.abs(((q - this.rig.pose.az + 540) % 360) - 180)
          // On garde à peu près le cap, en préférant une vue longue le long de la rue.
          const s = Math.min(l, 60) - off * 0.22
          if (s > far) (far = s), (az = q)
        }
        if (clear < 0.9) continue
        const score = far + Math.min(clear, 4) * 2 - r * 0.5
        if (!best || score > best.score) best = { at: h.point.clone(), az, score }
      }
    }
    return best
  }

  private tap(x: number, y: number) {
    const w = this.compare && this.sideOf(x) ? this.worlds.get(this.compare.epoch) : this.world
    if (!w || this.rig.flying || this.photo) return
    const { origin, dir } = this.rig.rayAt(x, y)
    const h = w.cast(origin, dir)
    const info = h && w.info(h)
    if (info) this.select(info.id)
    else if (this.isStreet(h)) {
      if (this.selected) this.select(null)
      else if (this.rig.mode === 'air') this.land(h.point)
      else this.rig.glideTo(h.point)
    } else if (this.selected) this.select(null)
  }

  private sideOf(x: number) {
    const r = this.ui.canvas.getBoundingClientRect()
    return !!this.compare && (x - r.left) / r.width > this.compare.split
  }

  /** Bâtiment sous le pointeur, pour l'étiquette. */
  peek(x: number, y: number) {
    const w = this.compare && this.sideOf(x) ? this.worlds.get(this.compare.epoch) : this.world
    if (!w || !this.rig || this.rig.flying || this.photo) return null
    const { origin, dir } = this.rig.rayAt(x, y)
    const h = w.cast(origin, dir)
    return h ? { info: w.info(h), street: this.isStreet(h) } : null
  }

  /** Rue où l'on se trouve, ou que l'on survole de près, avec son nom. */
  street() {
    if (!this.rig || !this.data) return null
    const air = this.rig.mode === 'air', s = this.rig.airState, p = air ? s : this.rig.camera.position
    if (air && s.dist > 260) return null
    // Aux carrefours, la rue que l'on regarde : cinq mètres devant soi.
    const a = (this.rig.pose.az * Math.PI) / 180, d = air ? 0 : 5
    return this.data.streetAt(p.x + Math.sin(a) * d, -p.z + Math.cos(a) * d, Number(this.epoch), air ? 45 : 35)
  }

  // --- Photos d'archives ---

  /** Photos dont la prise de vue est située, pour une époque. */
  located(e: EpochCode) {
    return Object.entries(this.data.images).filter(([id, p]) => p.camera && this.photoEpoch(id) === e)
  }

  photoEpoch(id: string): EpochCode {
    const p = this.data.images[id]
    if (p?.camera?.epoch) return p.camera.epoch
    const y = p?.year ?? 2026
    return this.available.reduce((a, e) => (Math.abs(Number(e) - y) < Math.abs(Number(a) - y) ? e : a), this.available[0] ?? '2026')
  }

  async goPhoto(id: string) {
    const p = this.data.picture(id)
    if (!p?.camera) return
    const e = this.photoEpoch(id)
    if (e !== this.epoch) this.setEpoch(e)
    this.compare = null
    this.gallery = this.credits = false
    if (this.selected) this.select(null)
    const c = p.camera, v = this.photoView(id)
    this.introPlan = null
    this.rig.toPhoto({ x: c.x, y: c.z, z: -c.y, az: c.az, pitch: c.pitch ?? 0, fov: v.fov, roll: c.roll, sx: v.sx, sy: v.sy }, () => {
      this.photo = id
      this.ui.render()
    })
    this.ui.render()
  }

  /**
   * Place de la photo dans la vue : la plus grande possible entre le titre et la légende.
   * Le champ et le décentrement de la caméra suivent, la superposition reste exacte où qu'on la pose.
   */
  photoView(id: string) {
    const p = this.data.images[id], c = p.camera!, r = this.ui.canvas.getBoundingClientRect()
    // Marges : gauche, haut, droite, bas. Écran bas : la légende passe à droite (même seuil dans look.css).
    const [l, t, e, b] = r.height < 500 ? [14, 14, 306, 14] : r.width < 900 ? [12, 76, 12, 338] : [44, 88, 44, 158]
    const w = r.width - l - e, h = r.height - t - b
    const height = Math.max(100, Math.min(h, (w * (p.height ?? 3)) / (p.width ?? 4)))
    const dx = (l - e) / 2, dy = (t - b) / 2, focal = height / 2 / Math.tan((c.fov * Math.PI) / 360)
    return { height, dx, dy, fov: (Math.atan(r.height / 2 / focal) * 360) / Math.PI, sx: (c.sx ?? 0) + dx / focal, sy: (c.sy ?? 0) + dy / focal }
  }

  leavePhoto() {
    this.photo = null
    this.rig.leavePhoto()
    this.ui.render()
  }

  // --- Boucle ---

  private loop = (now: number) => {
    requestAnimationFrame(this.loop)
    const ms = now - this.last
    this.last = now
    const dt = Math.min(ms / 1000, 0.1)
    this.step(dt, ms)
  }

  private step(dt: number, ms: number) {
    const { rig, backend } = this
    if (this.resized) this.resize()
    const c = this.ui.canvas
    const aspect = c.clientWidth / Math.max(1, c.clientHeight)
    if (this.pending && performance.now() - this.pendingSince > 200) this.ui.progress(this.worlds.get(this.pending)?.progress ?? 0)
    // Photo ouverte : la caméra et la photo lisent la même place, à chaque image.
    if (this.photo) {
      const { fov, sx, sy } = this.photoView(this.photo)
      Object.assign(rig.pose, { fov, sx, sy })
    }
    rig.update(dt, aspect)
    const eye = rig.camera.position
    const zoom = Math.max(1, Math.tan((38 * Math.PI) / 360) / Math.tan((rig.camera.fov * Math.PI) / 360))

    const main = this.world
    const active = new Set<World>()
    if (main) active.add(main)
    const side = this.compare ? this.worlds.get(this.compare.epoch) : null
    if (side) active.add(side)
    const next = this.pending ? this.worlds.get(this.pending) : null
    if (next) active.add(next)
    for (const w of active) w.update(eye, zoom, dt)

    if (!this.started && main) {
      this.ui.progress(main.progress)
      if (main.ready(eye)) {
        this.started = true
        this.ui.ready()
        this.markers.refresh()
        if (this.selected && !this.introPlan) this.frameSelected()
        else if (this.introPlan) rig.playIntro(this.introPlan.from, this.introPlan.to, 16)
      }
    } else if (!main && !this.started) {
      this.started = true
      this.ui.ready()
      this.ui.toast(t('noModels'), true)
    }
    if (next && this.pending && (next.ready(eye) || performance.now() - this.pendingSince > 15000)) this.swap(this.pending)

    // Époques voisines, une fois l'essentiel chargé.
    if (this.started && !this.pending && main?.ready(eye)) {
      this.idleTime += dt
      if (this.idleTime > 1.5) {
        const have = this.available, i = have.indexOf(this.epoch)
        for (const e of [have[i + 1], have[i - 1]]) {
          if (!e || active.has(this.worlds.get(e)!)) continue
          const w = this.ensure(e)!
          w.update(eye, zoom, dt, true)
          active.add(w)
          if (w.progress < 1) break
        }
        for (const [k, w] of this.worlds)
          if (!active.has(w)) {
            w.dispose()
            this.worlds.delete(k)
          }
      }
    } else this.idleTime = 0

    if (rig.mode === 'walk' || rig.flying) main?.warm(eye, 45)

    // Transitions de lecture.
    const go = (v: number, to: number, s: number) => (Math.abs(to - v) < 0.004 ? to : v + (to - v) * (1 - Math.exp(-dt * s)))
    const o = go(this.overlay, this.historian ? 0.7 : 0, 9), f = go(this.focusAmount, this.selected && !this.historian ? 0.75 : 0, 9)
    const clear = this.photo ? 14 : 0
    const fading = o !== this.overlay || f !== this.focusAmount || clear !== this.clear
    this.clear = clear
    this.overlay = o
    this.focusAmount = f
    backend.reading({ overlay: o, focus: f, clear })
    if (this.dissolving) {
      this.clock += dt / (rig.reduced ? 0.15 : 0.95)
      if (this.clock >= 1) (this.dissolving = false), (this.clock = 0), backend.setDissolve(1)
      else backend.setDissolve(this.clock)
    }

    if (rig.moving || this.dragging) this.rest = 0
    else this.rest += dt
    if (!this.dissolving) backend.sharpen(this.rest > 0.2)

    const tick = [...active].reduce((a, w) => a + w.stage.version, 0) + (this.dissolving ? performance.now() : 0)
    const busy = rig.moving || fading || this.dragging || tick !== this.seen
    this.seen = tick
    if (main && (busy || !backend.settled)) {
      const views: [View] | [View, View] = side
        ? [{ stage: main.stage }, { stage: side.stage }]
        : [{ stage: main.stage }]
      const { point, reach } = rig.focus()
      backend.render({ camera: rig.camera, views, split: this.compare?.split ?? 1, moving: rig.moving || fading || this.dragging, walking: rig.mode !== 'air' && !rig.flying, focus: point, reach, time: performance.now() / 1000 })
      this.frames++
      if (this.started && rig.moving) backend.adapt(ms)
    }
    this.markers.update(dt)
    this.ui.frame()
    this.dragging = false
    if (this.started) this.share()
  }

  private share() {
    const r = this.rig
    if (r.flying) return
    writeUrl({
      e: this.epoch, c: this.compare?.epoch, b: this.selected ?? undefined, l: getLang(), h: this.historian ? '1' : undefined, m: this.plan ? '1' : undefined, p: this.photo ?? undefined,
      v: this.photo ? undefined : r.mode === 'air' ? encodeAir(r.airState) : encodeWalk(r.pose, EYE),
    })
  }

  /** Repère utilisé par les vérifications automatiques. */
  status() {
    const w = this.world
    return { started: this.started, epoch: this.epoch, pending: this.pending, mode: this.rig?.mode, flying: this.rig?.flying, settled: this.backend?.settled, ready: w?.ready(this.rig.camera.position), frames: this.frames, ...this.backend?.stats() }
  }
}

function pickTier(q: string | null): Tier {
  if (q === 'low' || q === 'mid' || q === 'high') return q
  // Téléphone : version allégée. Tablette : réglage intermédiaire, car le navigateur y limite la mémoire d'une page.
  if (matchMedia('(pointer: coarse)').matches) return Math.min(screen.width, screen.height) < 820 ? 'low' : 'mid'
  const mem = (navigator as { deviceMemory?: number }).deviceMemory ?? 8
  return mem < 4 || navigator.hardwareConcurrency < 4 ? 'mid' : 'high'
}
