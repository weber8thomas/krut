// Une époque du quartier : îlots chargés selon la distance, choix du niveau de détail, lancer de rayons.
import * as THREE from 'three'
import type { Backend, Stage } from './gl/backend'
import { plain } from './gl/tripod'
import { type Level, levelFile, type Loader, Solid } from './loader'
import type { BatiInfo, BlockMeta, EpochCode, EpochInfo, Light, Tier } from './types'

export interface Hit {
  point: THREE.Vector3
  normal: THREE.Vector3
  distance: number
  block: Block
  /** Indice du bâtiment dans l'îlot, 0 si aucun. */
  bati: number
  kind: Solid
}

type State = Level | 'loading' | 'failed' | null

export class Block {
  readonly box: THREE.Box3
  readonly bati: THREE.DataTexture
  levels: State[] = [null, null, null]
  shown: Level | null = null
  leaving: { level: Level; t: number } | null = null
  enter = 1
  wanted = 2
  distance = Infinity
  aborts: (AbortController | null)[] = [null, null, null]

  constructor(readonly meta: BlockMeta) {
    const [x0, y0, z0, x1, y1, z1] = meta.bbox
    this.box = new THREE.Box3(new THREE.Vector3(x0, z0, -y1), new THREE.Vector3(x1, z1, -y0))
    const n = Math.max(1, meta.buildings?.length ?? 1)
    const d = new Uint8Array(n * 4)
    // Certitude : 5 et 4 attesté, 3 déduit, 2 et 1 supposé. Une façade relevée l'emporte sur le volume.
    meta.buildings?.forEach((b, i) => {
      const c = b ? b.facades || b.certainty || 0 : 0
      d[i * 4] = c >= 4 ? 1 : c === 3 ? 2 : c >= 1 ? 3 : 0
      d[i * 4 + 3] = 255
    })
    this.bati = new THREE.DataTexture(d, n, 1)
    this.bati.needsUpdate = true
  }

  /** Niveaux fournis par l'exportateur. */
  has(l: number) {
    return levelFile(this.meta.lod, l) !== null
  }
  level(i: number): Level | null {
    const s = this.levels[i]
    return s && typeof s === 'object' ? s : null
  }
  /** Meilleur niveau chargé pour un niveau voulu : le plus proche, le plus fin d'abord. */
  best(want: number): Level | null {
    for (const i of [want, want + 1, want + 2, want - 1, want - 2]) {
      const l = i >= 0 && i < 3 ? this.level(i) : null
      if (l) return l
    }
    return null
  }
}

const DIST: Record<Tier, [number, number]> = { high: [70, 320], mid: [48, 200], low: [26, 110] }
const PARALLEL: Record<Tier, number> = { high: 4, mid: 3, low: 2 }

export class World {
  readonly blocks: Block[]
  readonly stage: Stage
  private loading = 0
  private ray = new THREE.Raycaster()
  private fade: boolean

  constructor(
    readonly code: EpochCode,
    info: EpochInfo,
    metas: BlockMeta[],
    fallback: Light,
    private backend: Backend,
    private loader: Loader,
  ) {
    const s = info.sun
    const light: Light = { ...fallback, sunAz: s?.az ?? fallback.sunAz, sunEl: s?.el ?? fallback.sunEl, sunStrength: s?.strength ?? fallback.sunStrength, sunColor: s?.color ?? fallback.sunColor }
    const sky = info.sky ? info.sky.strength * (0.2126 * info.sky.color[0] + 0.7152 * info.sky.color[1] + 0.0722 * info.sky.color[2]) : 0.57
    this.stage = backend.createStage(code, light, s?.angle ?? fallback.sunAngle, sky)
    this.blocks = metas.map((m) => new Block(m))
    this.fade = backend.tier !== 'low'
    const b = this.bounds, c = b.getCenter(new THREE.Vector3())
    if (metas.length) this.stage.scene.add(plain(this.stage, c.x, b.min.y - 0.6, c.z))
  }

  get bounds() {
    const b = new THREE.Box3()
    for (const k of this.blocks) b.union(k.box)
    return b
  }

  /** Part des îlots visibles dont une version est affichée. */
  get progress() {
    const n = this.blocks.length
    return n ? this.blocks.filter((b) => b.shown || b.levels.every((l, i) => l === 'failed' || !b.has(i))).length / n : 1
  }

  /** Prêt à être montré : tout a une version, et les îlots proches ont le bon niveau. */
  ready(eye: THREE.Vector3) {
    if (this.progress < 1) return false
    const near = DIST[this.backend.tier][0] * 0.6
    return this.blocks.every((b) => b.box.distanceToPoint(eye) > near || !b.has(b.wanted) || b.levels[b.wanted] === 'failed' || !!b.level(b.wanted))
  }

  /** idle : époque voisine préchargée, on se contente des niveaux grossiers et d'une file réduite. */
  update(eye: THREE.Vector3, zoom: number, dt: number, idle = false) {
    const [d0, d1] = DIST[this.backend.tier]
    for (const b of this.blocks) {
      b.distance = b.box.distanceToPoint(eye) / zoom
      // Seuils élargis dans le sens du retour : pas d'aller-retour entre deux niveaux.
      const k0 = b.wanted === 0 ? 1.18 : 1, k1 = b.wanted <= 1 ? 1.12 : 1
      let w = b.distance < d0 * k0 ? 0 : b.distance < d1 * k1 ? 1 : 2
      if (idle) w = Math.max(w, b.distance < d0 * 0.4 ? 1 : 2)
      while (w < 2 && !b.has(w)) w++
      while (w > 0 && !b.has(w)) w--
      b.wanted = w
    }
    this.request(idle)
    let changed = false
    for (const b of this.blocks) changed = this.show(b, dt) || changed
    if (changed) this.stage.version++
    this.evict()
    return changed
  }

  private request(idle: boolean) {
    const max = idle ? 1 : PARALLEL[this.backend.tier]
    if (this.loading >= max) return
    const todo: { b: Block; l: number; p: number }[] = []
    for (const b of this.blocks) {
      const l = !b.shown && b.has(2) && b.wanted < 2 && b.levels[2] === null ? 2 : b.wanted
      if (b.levels[l] === null) todo.push({ b, l, p: (b.shown ? 1000 : 0) + b.distance })
    }
    todo.sort((x, y) => x.p - y.p)
    for (const { b, l } of todo.slice(0, max - this.loading)) this.fetch(b, l)
  }

  private fetch(b: Block, l: number) {
    b.levels[l] = 'loading'
    this.loading++
    const ac = (b.aborts[l] = new AbortController())
    this.loader
      .load(b.meta, l, this.stage, b.bati, ac.signal)
      .then(async (level) => {
        for (const c of level.group.children) if (c.layers.mask === 2) this.addWater(level)
        await this.backend.compile(level.group, this.stage, compileCam)
        b.levels[l] = level
      })
      .catch((e) => {
        b.levels[l] = ac.signal.aborted ? null : 'failed'
        if (!ac.signal.aborted) console.warn(b.meta.id, l, e)
      })
      .finally(() => {
        this.loading--
        b.aborts[l] = null
      })
  }

  private addWater(l: Level) {
    if (!l.water) return
    this.stage.waterLevel = l.water.max.y
    this.stage.waterBox.union(l.water)
  }

  private show(b: Block, dt: number): boolean {
    let changed = false
    const best = b.best(b.wanted)
    if (best && best !== b.shown) {
      if (b.leaving) this.hide(b.leaving.level)
      const old = b.shown
      b.leaving = old && this.fade ? { level: old, t: 0 } : null
      if (old && !this.fade) this.hide(old)
      if (old) for (const c of old.casters) this.stage.casters.remove(c)
      b.shown = best
      best.uniforms.uFade.value = b.leaving ? 0 : 1
      this.stage.scene.add(best.group)
      this.stage.casters.add(...best.casters)
      this.stage.dirty.push(b.box)
      changed = true
    }
    if (b.leaving) {
      const t = (b.leaving.t = Math.min(1, b.leaving.t + dt / 0.35))
      b.shown!.uniforms.uFade.value = t
      b.leaving.level.uniforms.uFade.value = t - 1.0001 // valeurs négatives : trame complémentaire
      changed = true
      if (t >= 1) {
        this.hide(b.leaving.level)
        b.leaving = null
      }
    }
    return changed
  }

  private hide(l: Level) {
    this.stage.scene.remove(l.group)
    for (const c of l.casters) this.stage.casters.remove(c)
    l.uniforms.uFade.value = 1
  }

  private evict() {
    // Libère les niveaux fins devenus lointains ; le niveau grossier reste.
    const [d0, d1] = DIST[this.backend.tier]
    for (const b of this.blocks)
      for (const [i, limit] of [[0, d0 * 2.2], [1, d1 * 1.8]] as const) {
        const l = b.level(i)
        if (l && b.distance > limit && b.shown !== l && b.leaving?.level !== l) {
          l.dispose()
          b.levels[i] = null
        } else if (b.levels[i] === 'loading' && b.distance > limit * 1.2 && b.wanted !== i) b.aborts[i]?.abort()
      }
  }

  dispose() {
    for (const b of this.blocks) {
      for (const a of b.aborts) a?.abort()
      for (const i of [0, 1, 2]) b.level(i)?.dispose()
      b.bati.dispose()
    }
    this.backend.disposeStage(this.stage)
  }

  // --- Rayons ---

  /** Construit les arbres de recherche des îlots proches. */
  warm(eye: THREE.Vector3, radius: number) {
    for (const b of this.blocks) if (b.shown && b.box.distanceToPoint(eye) < radius) void this.loader.buildBVH(b.shown)
  }

  /** Marche possible ici : les îlots proches ont leur arbre. */
  walkable(p: THREE.Vector3, radius = 4) {
    return this.blocks.every((b) => b.box.distanceToPoint(p) > radius || !b.shown || !!b.shown.bvh)
  }

  cast(origin: THREE.Vector3, dir: THREE.Vector3, far = 5000): Hit | null {
    this.ray.set(origin, dir)
    this.ray.far = far
    const target = new THREE.Vector3()
    const order: { b: Block; d: number }[] = []
    for (const b of this.blocks) {
      if (!b.shown) continue
      const box = b.shown.solid.boundingBox!
      if (box.containsPoint(origin)) order.push({ b, d: 0 })
      else if (this.ray.ray.intersectBox(box, target)) order.push({ b, d: target.distanceTo(origin) })
    }
    order.sort((x, y) => x.d - y.d)
    let best: Hit | null = null
    for (const { b, d } of order) {
      if (d > (best?.distance ?? far)) break
      const l = b.shown!
      let hit: THREE.Intersection | null
      if (l.bvh) hit = l.bvh.raycastFirst(this.ray.ray, THREE.DoubleSide, 0, best?.distance ?? far)
      else {
        void this.loader.buildBVH(l)
        const m = new THREE.Mesh(l.solid, doubleSided)
        hit = this.ray.intersectObject(m, false)[0] ?? null
      }
      if (!hit || hit.distance >= (best?.distance ?? far)) continue
      const i = hit.face!.a
      const normal = hit.face!.normal.clone()
      if (normal.dot(dir) > 0) normal.negate()
      best = { point: hit.point.clone(), normal, distance: hit.distance, block: b, bati: l.solid.attributes.bati.getX(i), kind: l.solid.attributes.kind.getX(i) }
    }
    return best
  }

  /** Premier point rencontré depuis le ciel : dit si l'on est dehors. */
  drop(x: number, z: number, from = 200) {
    return this.cast(new THREE.Vector3(x, from, z), DOWN, from + 50)
  }

  /** Repousse horizontalement une sphère hors des murs. */
  push(p: THREE.Vector3, radius: number, minY: number): boolean {
    const box = new THREE.Box3().setFromCenterAndSize(p, new THREE.Vector3(radius * 2, radius * 2, radius * 2))
    const q = new THREE.Vector3(), n = new THREE.Vector3()
    let moved = false
    for (const b of this.blocks) {
      const l = b.shown
      if (!l?.bvh || !box.intersectsBox(b.box.clone().expandByScalar(2))) continue
      l.bvh.shapecast({
        intersectsBounds: (bb) => bb.intersectsBox(box),
        intersectsTriangle: (t) => {
          t.closestPointToPoint(p, q)
          t.getNormal(n)
          if (q.y < minY || Math.abs(n.y) > 0.75) return false
          const dx = p.x - q.x, dz = p.z - q.z, dy = p.y - q.y
          const d2 = dx * dx + dy * dy + dz * dz
          if (d2 >= radius * radius) return false
          const h = Math.hypot(dx, dz), need = Math.sqrt(radius * radius - dy * dy)
          if (h > 1e-4) {
            p.x += (dx / h) * (need - h)
            p.z += (dz / h) * (need - h)
          } else {
            p.x += n.x * need
            p.z += n.z * need
          }
          box.setFromCenterAndSize(p, box.getSize(q))
          moved = true
          return false
        },
      })
    }
    return moved
  }

  info(h: Hit): BatiInfo | null {
    return h.bati ? (h.block.meta.buildings?.[h.bati] ?? null) : null
  }

  find(id: string): { block: Block; index: number } | null {
    for (const block of this.blocks) {
      const index = block.meta.buildings?.findIndex((b) => b?.id === id) ?? -1
      if (index > 0) return { block, index }
    }
    return null
  }

  /** Centre d'un bâtiment, d'après la géométrie affichée. */
  centre(id: string): THREE.Vector3 | null {
    const f = this.find(id), solid = f?.block.shown?.solid
    if (!f || !solid) return null
    const p = solid.attributes.position, b = solid.attributes.bati, box = new THREE.Box3(), v = new THREE.Vector3()
    for (let i = 0; i < p.count; i++) if (b.getX(i) === f.index) box.expandByPoint(v.fromBufferAttribute(p, i))
    return box.isEmpty() ? null : box.getCenter(v)
  }

  /** Met un bâtiment en avant. */
  select(id: string | null) {
    for (const b of this.blocks) {
      const d = b.bati.image.data as Uint8Array
      let touched = false
      b.meta.buildings?.forEach((x, i) => {
        const v = x && x.id === id ? 255 : 0
        if (d[i * 4 + 1] !== v) (d[i * 4 + 1] = v), (touched = true)
      })
      if (touched) b.bati.needsUpdate = true
    }
    this.stage.version++
  }
}

const DOWN = new THREE.Vector3(0, -1, 0)
const doubleSided = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })
const compileCam = new THREE.PerspectiveCamera()
