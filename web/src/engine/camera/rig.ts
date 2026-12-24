// Caméra : vue aérienne, marche dans la rue, vols entre les deux, prise de vue d'archive.
import * as THREE from 'three'
import type { World } from '../world'
import { Solid } from '../loader'

export type Mode = 'air' | 'walk' | 'photo'

/** az : degrés depuis le nord, sens horaire. pitch : degrés, négatif vers le bas. */
export interface Pose {
  x: number
  y: number
  z: number
  az: number
  pitch: number
  fov: number
  /** Photo d'archive : roulis en degrés, et décentrement du point principal rapporté à la focale (droite et bas positifs). */
  roll?: number
  sx?: number
  sy?: number
}

export interface AirState {
  x: number
  z: number
  dist: number
  az: number
  pitch: number
}

interface Flight {
  from: Pose
  to: Pose
  t: number
  duration: number
  shape: 'down' | 'up' | 'direct'
  done: () => void
}

export const EYE = 1.65
const RAD = Math.PI / 180
const RADIUS = 0.3
const STEP = 0.5
const AIR_FOV = 38
const WALK_FOV = 62

const clamp = THREE.MathUtils.clamp
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)
const turn = (a: number, b: number) => ((((b - a) % 360) + 540) % 360) - 180

export function direction(az: number, pitch: number, out = new THREE.Vector3()) {
  const a = az * RAD, p = pitch * RAD
  return out.set(Math.sin(a) * Math.cos(p), Math.sin(p), -Math.cos(a) * Math.cos(p))
}

export class Rig {
  readonly camera = new THREE.PerspectiveCamera(AIR_FOV, 1, 1, 6000)
  mode: Mode = 'air'
  /** Vue aérienne : état affiché et état visé. */
  private air: AirState = { x: 0, z: 0, dist: 900, az: 20, pitch: 40 }
  private goal: AirState = { ...this.air }
  pose: Pose = { x: 0, y: 500, z: 0, az: 0, pitch: -40, fov: AIR_FOV }
  private flight: Flight | null = null
  private intro: { from: AirState; to: AirState; t: number; duration: number } | null = null
  private drift = false
  private driftTime = 0
  /** Altitude moyenne des rues, plan de saisie de la vue aérienne. */
  ground = 4
  bounds = new THREE.Box3()
  /** Demande de marche : avant, droite, dans [-1, 1]. */
  stick = { x: 0, y: 0 }
  private keys = new Set<string>()
  private glide: THREE.Vector3 | null = null
  private eyeY = 0
  private feet = 0
  private wheelFov = WALK_FOV
  private last = ''
  moving = true
  reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
  world: World | null = null
  /** Appui bref sur la vue, en coordonnées d'image. */
  onTap: (x: number, y: number) => void = () => {}
  /** Premier geste de l'utilisateur sur la vue. */
  onGesture: () => void = () => {}
  onMode: () => void = () => {}

  constructor(private canvas: HTMLCanvasElement) {
    this.camera.layers.enable(1)
    this.listen()
  }

  get flying() {
    return !!this.flight || !!this.intro
  }

  // --- Vue aérienne ---

  setAir(s: AirState) {
    this.stop()
    this.air = { ...s }
    this.goal = { ...s }
    this.setMode('air')
    this.applyAir()
  }

  /** Déplace la vue aérienne, en douceur. */
  pan(dx: number, dz: number) {
    this.intro = null
    this.drift = false
    this.goal.x += dx
    this.goal.z += dz
  }

  get airState(): AirState {
    return { ...this.goal }
  }

  /** Approche lente au-dessus du quartier ; le moindre geste l'interrompt. */
  playIntro(from: AirState, to: AirState, seconds: number) {
    if (this.reduced) return this.setAir(to)
    this.setAir(from)
    this.intro = { from, to, t: 0, duration: seconds }
  }

  private applyAir() {
    const a = this.air
    const d = direction(a.az, -a.pitch)
    this.pose = { x: a.x - d.x * a.dist, y: this.ground - d.y * a.dist, z: a.z - d.z * a.dist, az: a.az, pitch: -a.pitch, fov: AIR_FOV }
  }

  private clampGoal() {
    const g = this.goal, b = this.bounds
    g.dist = clamp(g.dist, 42, 1900)
    g.pitch = clamp(g.pitch, 9, 88)
    if (!b.isEmpty()) {
      g.x = clamp(g.x, b.min.x - 60, b.max.x + 60)
      g.z = clamp(g.z, b.min.z - 60, b.max.z + 60)
    }
  }

  /** Point du sol sous un pixel, en vue aérienne visée. */
  private groundAt(px: number, py: number, s: AirState): THREE.Vector3 | null {
    const r = this.canvas.getBoundingClientRect()
    const t = Math.tan((AIR_FOV * RAD) / 2)
    const nx = (((px - r.left) / r.width) * 2 - 1) * t * (r.width / r.height), ny = (1 - ((py - r.top) / r.height) * 2) * t
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(-s.pitch * RAD, -s.az * RAD, 0, 'YXZ'))
    const v = new THREE.Vector3(nx, ny, -1).applyQuaternion(q).normalize()
    if (v.y > -0.02) return null
    const d = direction(s.az, -s.pitch)
    const o = new THREE.Vector3(s.x - d.x * s.dist, -d.y * s.dist, s.z - d.z * s.dist)
    return o.addScaledVector(v, -o.y / v.y)
  }

  // --- Vols ---

  private stop() {
    this.flight = null
    this.intro = null
    this.drift = false
    this.glide = null
  }

  fly(to: Pose, shape: Flight['shape'], done: () => void) {
    this.stop()
    const d = Math.hypot(to.x - this.pose.x, to.y - this.pose.y, to.z - this.pose.z)
    if (this.reduced || d < 0.01) {
      this.pose = { ...to }
      done()
      return
    }
    this.flight = { from: { ...this.pose }, to, t: 0, duration: clamp(1.1 + Math.sqrt(d) * 0.13, 1.2, 4.2), shape, done }
  }

  /** Descend à un point de la rue. */
  descend(at: THREE.Vector3, az: number, done: () => void = () => {}) {
    this.fly({ x: at.x, y: at.y + EYE, z: at.z, az, pitch: 0, fov: WALK_FOV }, 'down', () => {
      this.setWalk(at, az, 0)
      done()
    })
  }

  ascend() {
    const p = this.pose
    const s: AirState = { x: p.x + Math.sin(p.az * RAD) * 40, z: p.z - Math.cos(p.az * RAD) * 40, dist: 230, az: p.az, pitch: 38 }
    const d = direction(s.az, -s.pitch)
    this.fly({ x: s.x - d.x * s.dist, y: this.ground - d.y * s.dist, z: s.z - d.z * s.dist, az: s.az, pitch: -s.pitch, fov: AIR_FOV }, 'up', () => this.setAir(s))
  }

  private setMode(m: Mode) {
    if (this.mode === m) return
    this.mode = m
    this.onMode()
  }

  // --- Rue ---

  setWalk(feet: THREE.Vector3, az: number, pitch: number) {
    this.stop()
    this.feet = feet.y
    this.eyeY = feet.y + EYE
    this.wheelFov = WALK_FOV
    this.pose = { x: feet.x, y: this.eyeY, z: feet.z, az, pitch, fov: WALK_FOV }
    this.setMode('walk')
  }

  /** Se place exactement à une prise de vue d'archive. */
  toPhoto(p: Pose, done: () => void) {
    const up = this.mode === 'air'
    this.fly(p, up ? 'down' : 'direct', () => {
      this.pose = { ...p }
      this.setMode('photo')
      done()
    })
  }

  leavePhoto() {
    const p = this.pose
    const g = this.world?.cast(new THREE.Vector3(p.x, p.y + 0.3, p.z), new THREE.Vector3(0, -1, 0), 12)
    this.setWalk(new THREE.Vector3(p.x, g ? g.point.y : p.y - EYE, p.z), p.az, clamp(p.pitch, -30, 30))
  }

  glideTo(p: THREE.Vector3) {
    if (this.mode === 'walk') this.glide = p.clone()
  }

  private walk(dt: number) {
    const p = this.pose, w = this.world
    const k = this.keys
    let fx = this.stick.x, fy = this.stick.y
    const on = (...c: string[]) => c.some((x) => k.has(x))
    if (on('KeyW', 'ArrowUp')) fy += 1
    if (on('KeyS', 'ArrowDown')) fy -= 1
    if (on('KeyD')) fx += 1
    if (on('KeyA')) fx -= 1
    if (on('ArrowLeft')) p.az -= 75 * dt
    if (on('ArrowRight')) p.az += 75 * dt
    if (on('PageUp')) p.pitch = clamp(p.pitch + 45 * dt, -80, 80)
    if (on('PageDown')) p.pitch = clamp(p.pitch - 45 * dt, -80, 80)
    const run = on('ShiftLeft', 'ShiftRight') ? 2.6 : 1
    let vx = 0, vz = 0
    const len = Math.hypot(fx, fy)
    if (len > 0.05) {
      this.glide = null
      const s = (1.9 * run * Math.min(1, len)) / len, a = p.az * RAD
      vx = (Math.sin(a) * fy + Math.cos(a) * fx) * s
      vz = (-Math.cos(a) * fy + Math.sin(a) * fx) * s
    } else if (this.glide) {
      const dx = this.glide.x - p.x, dz = this.glide.z - p.z, d = Math.hypot(dx, dz)
      if (d < 0.15) this.glide = null
      else {
        const s = Math.min(6, d * 3 + 0.6) / d
        vx = dx * s
        vz = dz * s
      }
    }
    if ((vx || vz) && w && w.walkable(new THREE.Vector3(p.x, p.y, p.z))) {
      const steps = Math.max(1, Math.ceil((Math.hypot(vx, vz) * dt) / 0.12))
      const bx = p.x, bz = p.z
      for (let i = 0; i < steps; i++) if (!this.advance((vx * dt) / steps, (vz * dt) / steps)) break
      if (this.glide && Math.hypot(p.x - bx, p.z - bz) < Math.hypot(vx, vz) * dt * 0.15) this.glide = null
    }
    // L'œil suit le sol en douceur : ni bond sur les bordures, ni saccade dans les escaliers.
    this.eyeY += (this.feet + EYE - this.eyeY) * (1 - Math.exp(-dt * 11))
    if (Math.abs(this.feet + EYE - this.eyeY) < 5e-4) this.eyeY = this.feet + EYE
    p.y = this.eyeY
    p.fov += (this.wheelFov - p.fov) * (1 - Math.exp(-dt * 12))
    if (Math.abs(p.fov - this.wheelFov) < 0.01) p.fov = this.wheelFov
  }

  /** Avance d'un petit pas : murs repoussés, marches franchies, vides et eau refusés. */
  private advance(dx: number, dz: number): boolean {
    const p = this.pose, w = this.world!
    const body = new THREE.Vector3(p.x + dx, 0, p.z + dz)
    for (let k = 0; k < 3; k++) {
      let hit = false
      for (const h of [STEP + RADIUS, 1.35]) {
        body.y = this.feet + h
        hit = w.push(body, RADIUS, this.feet + STEP * 0.9) || hit
      }
      if (!hit) break
    }
    const g = w.cast(new THREE.Vector3(body.x, this.feet + 1.2, body.z), new THREE.Vector3(0, -1, 0), 4)
    if (!g || g.kind === Solid.Water || g.point.y < this.feet - 0.9 || g.point.y > this.feet + STEP) return false
    p.x = body.x
    p.z = body.z
    this.feet = g.point.y
    return true
  }

  // --- Boucle ---

  update(dt: number, aspect: number) {
    if (this.intro) {
      const i = this.intro
      i.t = Math.min(1, i.t + dt / i.duration)
      // Départ déjà lancé, arrivée très douce.
      const e = 1 - (1 - i.t) ** 3
      for (const k of ['x', 'z', 'az', 'pitch'] as const) this.air[k] = i.from[k] + (i.to[k] - i.from[k]) * e
      this.air.dist = i.from.dist * (i.to.dist / i.from.dist) ** e
      this.goal = { ...this.air }
      this.applyAir()
      if (i.t >= 1) {
        this.intro = null
        this.drift = true
        this.driftTime = 0
      }
    } else if (this.flight) {
      const f = this.flight
      f.t = Math.min(1, f.t + dt / f.duration)
      const e = ease(f.t)
      // On passe au-dessus des toits : l'horizontale d'abord en descendant, la verticale d'abord en montant.
      const h = f.shape === 'down' ? ease(Math.min(1, f.t * 1.3)) : f.shape === 'up' ? ease(Math.max(0, f.t * 1.3 - 0.3)) : e
      const v = f.shape === 'up' ? ease(Math.min(1, f.t * 1.2)) : e
      const { from: a, to: b } = f
      this.pose = {
        x: a.x + (b.x - a.x) * h,
        z: a.z + (b.z - a.z) * h,
        y: a.y + (b.y - a.y) * v,
        az: a.az + turn(a.az, b.az) * e,
        pitch: a.pitch + (b.pitch - a.pitch) * ease(clamp(f.t * 1.15 - 0.15, 0, 1)),
        fov: a.fov + (b.fov - a.fov) * e,
        roll: (a.roll ?? 0) + ((b.roll ?? 0) - (a.roll ?? 0)) * e,
        sx: (a.sx ?? 0) + ((b.sx ?? 0) - (a.sx ?? 0)) * e,
        sy: (a.sy ?? 0) + ((b.sy ?? 0) - (a.sy ?? 0)) * e,
      }
      if (f.t >= 1) {
        this.flight = null
        f.done()
      }
    } else if (this.mode === 'air') {
      this.airKeys(dt)
      // Lente dérive après l'approche, qui s'éteint d'elle-même.
      if (this.drift) {
        this.driftTime += dt
        this.goal.az += dt * 0.55 * clamp((30 - this.driftTime) / 6, 0, 1)
        if (this.driftTime > 30) this.drift = false
      }
      this.clampGoal()
      const k = this.reduced ? 1 : 1 - Math.exp(-dt * 9)
      const g = this.goal, a = this.air
      a.x += (g.x - a.x) * k
      a.z += (g.z - a.z) * k
      a.az += (g.az - a.az) * k
      a.pitch += (g.pitch - a.pitch) * k
      a.dist *= (g.dist / a.dist) ** k
      if (Math.abs(g.x - a.x) + Math.abs(g.z - a.z) < 2e-3 && Math.abs(g.az - a.az) < 1e-3 && Math.abs(g.pitch - a.pitch) < 1e-3 && Math.abs(g.dist / a.dist - 1) < 1e-4) Object.assign(a, g)
      this.applyAir()
    } else if (this.mode === 'walk') this.walk(dt)
    this.apply(aspect)
  }

  private apply(aspect: number) {
    const p = this.pose, c = this.camera
    c.position.set(p.x, p.y, p.z)
    c.quaternion.setFromEuler(new THREE.Euler(p.pitch * RAD, -p.az * RAD, (p.roll ?? 0) * RAD, 'YXZ'))
    // Écran en hauteur : on garde un champ horizontal suffisant.
    c.fov = aspect < 1 && this.mode !== 'photo' ? (2 * Math.atan(Math.tan((p.fov * RAD) / 2) * Math.min(1.45, 1 / Math.sqrt(aspect)))) / RAD : p.fov
    c.aspect = aspect
    const alt = Math.max(0, p.y - this.ground)
    c.near = clamp((alt - 30) * 0.12, 0.08, 40)
    c.far = 6000
    c.updateProjectionMatrix()
    if (p.sx || p.sy) {
      const m = c.projectionMatrix
      m.elements[8] = -(p.sx ?? 0) * m.elements[0]
      m.elements[9] = (p.sy ?? 0) * m.elements[5]
      c.projectionMatrixInverse.copy(m).invert()
    }
    c.updateMatrixWorld(true)
    const s = `${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)},${p.az.toFixed(3)},${p.pitch.toFixed(3)},${p.fov.toFixed(2)},${p.roll ?? 0},${p.sx ?? 0},${p.sy ?? 0}`
    this.moving = s !== this.last
    this.last = s
  }

  /** Rayon d'un pixel, dans la vue affichée. */
  rayAt(px: number, py: number) {
    const r = this.canvas.getBoundingClientRect()
    const v = new THREE.Vector3(((px - r.left) / r.width) * 2 - 1, 1 - ((py - r.top) / r.height) * 2, 0.5).unproject(this.camera)
    const o = this.camera.position.clone()
    return { origin: o, dir: v.sub(o).normalize() }
  }

  /** Point qui commande la place des ombres, et portée utile. */
  focus(out = new THREE.Vector3()): { point: THREE.Vector3; reach: number } {
    const p = this.pose
    const d = direction(p.az, p.pitch)
    const alt = p.y - this.ground
    if (alt < 12) return { point: out.set(p.x, this.ground, p.z).addScaledVector(d, 5.5), reach: 8 }
    const dist = Math.min(alt / Math.max(-d.y, 0.12), 900)
    return { point: out.set(p.x + d.x * dist, this.ground, p.z + d.z * dist), reach: clamp(dist * 0.42, 32, 600) }
  }

  // --- Entrées ---

  private airKeys(dt: number) {
    const k = this.keys, g = this.goal
    const on = (...c: string[]) => c.some((x) => k.has(x))
    let fx = 0, fy = 0
    if (on('KeyW', 'ArrowUp')) fy++
    if (on('KeyS', 'ArrowDown')) fy--
    if (on('KeyD', 'ArrowRight')) fx++
    if (on('KeyA', 'ArrowLeft')) fx--
    if (fx || fy) {
      const s = g.dist * 0.55 * dt, a = g.az * RAD
      g.x += (Math.sin(a) * fy + Math.cos(a) * fx) * s
      g.z += (-Math.cos(a) * fy + Math.sin(a) * fx) * s
    }
    if (on('KeyQ')) g.az -= 50 * dt
    if (on('KeyE')) g.az += 50 * dt
    if (on('PageUp')) g.pitch -= 32 * dt
    if (on('PageDown')) g.pitch += 32 * dt
    if (on('NumpadAdd')) g.dist *= Math.exp(-1.3 * dt)
    if (on('NumpadSubtract')) g.dist *= Math.exp(1.3 * dt)
  }

  private touchView() {
    if (this.intro || this.drift) {
      this.intro = null
      this.drift = false
      this.goal = { ...this.air }
    }
    this.onGesture()
  }

  private listen() {
    const c = this.canvas
    const pts = new Map<number, { x: number; y: number }>()
    let start = { x: 0, y: 0, t: 0 }, travel = 0, button = 0, orbit = false
    const pinch = () => {
      const [a, b] = [...pts.values()]
      return { d: Math.hypot(a.x - b.x, a.y - b.y), a: Math.atan2(b.y - a.y, b.x - a.x), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
    }
    let two = { d: 1, a: 0, x: 0, y: 0 }
    c.addEventListener('contextmenu', (e) => e.preventDefault())
    c.addEventListener('pointerdown', (e) => {
      c.setPointerCapture(e.pointerId)
      c.focus({ preventScroll: true })
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (pts.size === 1) {
        start = { x: e.clientX, y: e.clientY, t: e.timeStamp }
        travel = 0
        button = e.button
        orbit = e.button === 2 || e.button === 1 || e.ctrlKey || e.shiftKey || e.metaKey
      } else {
        travel = 99
        two = pinch()
      }
      this.touchView()
    })
    c.addEventListener('pointermove', (e) => {
      const p = pts.get(e.pointerId)
      const locked = document.pointerLockElement === c
      if (!p && !locked) return
      const dx = locked ? e.movementX : e.clientX - p!.x, dy = locked ? e.movementY : e.clientY - p!.y
      const old = p ? { ...p } : { x: 0, y: 0 }
      if (p) (p.x = e.clientX), (p.y = e.clientY)
      if (this.flight || this.mode === 'photo') return
      if (this.mode === 'walk') {
        const s = (this.pose.fov / 900) * (e.pointerType === 'touch' ? 1.6 : locked ? 1 : 1.35)
        const sign = locked ? -1 : 1
        this.pose.az -= dx * s * sign
        this.pose.pitch = clamp(this.pose.pitch + dy * s * sign, -80, 80)
        travel += Math.hypot(dx, dy)
        return
      }
      travel += Math.hypot(dx, dy)
      if (pts.size === 2) {
        const n = pinch()
        this.zoomAt(two.d / Math.max(n.d, 1), n.x, n.y)
        this.goal.az -= ((((n.a - two.a) / RAD + 540) % 360) - 180) * 1
        this.goal.pitch += (n.y - two.y) * 0.18
        two = n
        return
      }
      if (travel < 4) return
      if (orbit) {
        this.goal.az += dx * 0.22
        this.goal.pitch += dy * 0.17
      } else {
        const a = this.groundAt(old.x, old.y, this.goal), b = this.groundAt(e.clientX, e.clientY, this.goal)
        if (a && b) {
          const lim = this.goal.dist * 0.5
          this.goal.x += clamp(a.x - b.x, -lim, lim)
          this.goal.z += clamp(a.z - b.z, -lim, lim)
        }
      }
    })
    const up = (e: PointerEvent) => {
      if (!pts.delete(e.pointerId)) return
      if (pts.size === 1) travel = 99
      if (e.type === 'pointerup' && pts.size === 0 && travel < 6 && button === 0 && e.timeStamp - start.t < 450) this.onTap(e.clientX, e.clientY)
    }
    c.addEventListener('pointerup', up)
    c.addEventListener('pointercancel', up)
    c.addEventListener('dblclick', () => {
      if (this.mode === 'walk' && matchMedia('(pointer: fine)').matches) void Promise.resolve(c.requestPointerLock?.()).catch(() => {})
    })
    c.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault()
        this.touchView()
        const d = e.deltaY * (e.deltaMode === 1 ? 24 : 1)
        if (this.mode === 'walk') this.wheelFov = clamp(this.wheelFov * Math.exp(d * 0.0008), 18, 75)
        else if (this.mode === 'air' && !this.flight) this.zoomAt(Math.exp(clamp(d, -160, 160) * 0.0016), e.clientX, e.clientY)
      },
      { passive: false },
    )
    const typing = (t: EventTarget | null) => t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)
    // Lettres : position physique, donc WASD et ZQSD à la fois. Plus et moins : caractère tapé.
    const codeOf = (e: KeyboardEvent) => (e.key === '+' || e.key === '=' ? 'NumpadAdd' : e.key === '-' ? 'NumpadSubtract' : e.code)
    addEventListener('keydown', (e) => {
      if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return
      const arrows = /^(Arrow|Page)/.test(e.code)
      if (arrows && document.activeElement !== c && document.activeElement !== document.body) return
      const code = codeOf(e)
      if (!/^(Key[WASDQE]|Arrow|Page|Shift|Numpad(Add|Subtract))/.test(code)) return
      if (arrows) e.preventDefault()
      if (!e.repeat && !e.code.startsWith('Shift')) this.touchView()
      this.keys.add(code)
    })
    addEventListener('keyup', (e) => (this.keys.delete(e.code), this.keys.delete(codeOf(e))))
    addEventListener('blur', () => this.keys.clear())
  }

  private zoomAt(f: number, px: number, py: number) {
    const g = this.goal
    const before = this.groundAt(px, py, g)
    const d = clamp(g.dist * f, 42, 1900)
    const k = 1 - d / g.dist
    g.dist = d
    if (before) {
      const lim = g.dist * 1.5
      g.x += clamp((before.x - g.x) * k, -lim, lim)
      g.z += clamp((before.z - g.z) * k, -lim, lim)
    }
  }
}
