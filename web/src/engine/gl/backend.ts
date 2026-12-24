// Moteur WebGL 2. Tout ce qui dépend du choix de l'API graphique est dans ce dossier : le reste du
// site ne connaît que la classe Backend et ses méthodes publiques.
import * as THREE from 'three'
import { type EpochCode, type Light, type Tier } from '../types'
import { Contact } from './contact'
import { Library } from './library'
import { AIR, Meter, STREET } from './meter'
import { Probe, WaterMirror } from './mirror'
import { Post } from './post'
import { casterMaterials, leafCaster, SunShadows } from './shadows'
import { loadSky, skyEnvironment, skyMesh, skyUniforms } from './sky'
import { type BlockUniforms, makeSurface, OVERLAY, type WorldUniforms } from './surface'

/** Ce que le moteur garde pour chaque époque. */
export class Stage {
  readonly scene = new THREE.Scene()
  readonly casters = new THREE.Scene()
  readonly uniforms: WorldUniforms
  readonly sunDir = new THREE.Vector3()
  /** Altitude de l'eau, si l'époque en a chargé. */
  waterLevel: number | null = null
  waterBox = new THREE.Box3()
  skyEnv: THREE.Texture | null = null
  /** Change dès qu'un îlot ou une matière change. */
  version = 0
  dirty: THREE.Box3[] = []

  constructor(
    readonly code: EpochCode,
    readonly light: Light,
    sunAngle: number,
    skyStrength: number,
    shared: WorldUniforms,
  ) {
    const az = THREE.MathUtils.degToRad(light.sunAz), el = THREE.MathUtils.degToRad(light.sunEl)
    this.sunDir.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el))
    const color = new THREE.Vector3(...light.sunColor).multiplyScalar(light.sunStrength)
    this.uniforms = {
      ...shared,
      ...skyUniforms(),
      uExposure: { value: light.exposure },
      uSunDir: { value: this.sunDir },
      uSunView: { value: new THREE.Vector3() },
      uSunColor: { value: color },
      uFill: { value: light.fill },
      uSunNorm: { value: 1 / light.sunStrength },
      uHaze: { value: new THREE.Vector2(light.haze, 90) },
      uMirror: { value: 0 },
    }
    ;(this.uniforms.uSky.value as THREE.Vector4).z = skyStrength
    this.sunAngle = sunAngle
    this.scene.matrixAutoUpdate = false
    this.casters.matrixAutoUpdate = false
    this.scene.add(skyMesh(this.uniforms))
  }
  readonly sunAngle: number
}

export interface View {
  stage: Stage
}

export interface Frame {
  camera: THREE.PerspectiveCamera
  /** Une vue, ou deux de part et d'autre du rideau. */
  views: [View] | [View, View]
  split: number
  moving: boolean
  walking: boolean
  /** Point regardé et portée utile, pour placer les ombres. */
  focus: THREE.Vector3
  reach: number
  time: number
}

export class Backend {
  readonly name = 'webgl2'
  readonly renderer: THREE.WebGLRenderer
  readonly library: Library
  private post: Post
  private pmrem: THREE.PMREMGenerator
  private shadows = new Map<Stage, SunShadows>()
  private contact: Contact | null
  private meter: Meter
  private probe: Probe | null
  /** Passes coupées, pour les mesures : contact, taa, ombres, reflets. */
  readonly off = new Set<string>()
  private mirror: WaterMirror | null
  private seen = new WeakMap<Stage, number>()
  private solid = casterMaterials().solid
  private width = 1
  private height = 1
  private scale = 1
  private maxRatio: number
  private slow = 0
  private lastSplit = -2
  private lastViews = ''
  private shared: WorldUniforms

  constructor(
    readonly canvas: HTMLCanvasElement,
    readonly tier: Tier,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'high-performance' })
    this.renderer.autoClear = false
    this.renderer.info.autoReset = false
    this.renderer.setClearColor(0x000000, 1)
    this.renderer.toneMapping = THREE.NoToneMapping
    this.library = new Library(this.renderer, tier)
    this.pmrem = new THREE.PMREMGenerator(this.renderer)
    this.post = new Post(this.renderer, tier !== 'low', Math.min(4, this.renderer.capabilities.maxSamples))
    this.contact = this.post.main.depthTexture ? new Contact(this.renderer, this.post.main.depthTexture) : null
    this.meter = new Meter(this.renderer, this.post.main.texture)
    this.probe = tier === 'high' ? new Probe() : null
    this.mirror = tier === 'low' ? null : new WaterMirror()
    this.maxRatio = tier === 'high' ? 2 : tier === 'mid' && matchMedia('(pointer: fine)').matches ? 1.25 : 1.5
    this.shared = {
      uRaw: { value: 0 },
      uEv: { value: 1 },
      ...(this.contact?.uniforms ?? { tAo: { value: null }, uAoMat: { value: new THREE.Matrix4() }, uAoOn: { value: 0 } }),
      uFrame: { value: 0 },
      uView: { value: new THREE.Vector4(1, 1, 0, 0) },
      uWater: { value: new THREE.Vector4(0, 0.05, 0, 0) },
      uReading: { value: new THREE.Vector4(0, 0, 0, 0.02) },
      uOv: { value: OVERLAY.map((c) => new THREE.Color(c)) },
      tNoise: { value: this.library.noise },
      tMirror: { value: this.mirror?.target.texture ?? null },
      uMirrorMat: { value: this.mirror?.matrix ?? new THREE.Matrix4() },
      uMirrorY: { value: 0 },
    }
  }

  // --- Époques ---

  createStage(code: EpochCode, light: Light, sunAngle: number, skyStrength: number): Stage {
    const s = new Stage(code, light, sunAngle, skyStrength, this.shared)
    const sh = this.shadowsOf(s)
    Object.assign(s.uniforms, sh.uniforms)
    const env = () => {
      const sun = s.uniforms.uSunColor.value as THREE.Vector3
      const k = 0.16 * (skyStrength + (light.sunStrength / Math.PI) * s.sunDir.y)
      s.skyEnv = skyEnvironment(this.pmrem, s.uniforms, new THREE.Color(k * (0.9 + 0.1 * sun.x), k, k * 0.92)).texture
      s.scene.environment = s.skyEnv
      s.version++
    }
    loadSky(code, light.sunAz, skyStrength, s.uniforms, this.library, this.tier).then(env, env)
    return s
  }

  redrawShadows() {
    for (const s of this.shadows.values()) s.invalidate()
  }

  private shadowsOf(s: Stage) {
    let sh = this.shadows.get(s)
    if (!sh) {
      this.shadows.set(s, (sh = new SunShadows(this.tier)))
      sh.setSun(s.sunDir, Math.tan(THREE.MathUtils.degToRad(s.sunAngle / 2)))
    }
    return sh
  }

  disposeStage(s: Stage) {
    this.shadows.get(s)?.dispose()
    this.shadows.delete(s)
  }

  // --- Matières ---

  surface(name: string, stage: Stage, block: BlockUniforms, lightmapped: boolean) {
    return makeSurface(this.library.get(name), this.library, stage.uniforms, block, lightmapped)
  }

  caster(name?: string): THREE.Material {
    if (!name) return this.solid
    const def = this.library.get(name)
    return leafCaster(this.library.maps(def).albedo, new THREE.Vector4(1 / def.size[0], 1 / def.size[1], 0, 0))
  }

  /** Compile les programmes sans bloquer l'affichage. */
  async compile(scene: THREE.Object3D, stage: Stage, camera: THREE.Camera) {
    this.renderer.setRenderTarget(this.post.main)
    try {
      await this.renderer.compileAsync(scene, camera, stage.scene)
    } finally {
      this.renderer.setRenderTarget(null)
    }
  }

  // --- Lecture ---

  /** clear : distance en mètres où les arbres s'effacent, pour ne pas cacher une photo d'archive. */
  reading(o: { overlay?: number; focus?: number; clear?: number }) {
    const v = this.shared.uReading.value as THREE.Vector4
    if (o.overlay !== undefined) v.x = o.overlay
    if (o.focus !== undefined) v.y = o.focus
    if (o.clear !== undefined) v.z = o.clear
  }

  // --- Image ---

  resize(w: number, h: number) {
    this.width = w
    this.height = h
    this.applySize()
  }

  /** Image fixe : pleine définition, quel que soit l'appareil. En mouvement : définition adaptée. */
  sharpen(on: boolean) {
    if (on === this.sharp) return
    this.sharp = on
    if (this.scale < 1) this.applySize()
  }
  private sharp = false

  private applySize() {
    const r = Math.min(window.devicePixelRatio || 1, this.maxRatio) * (this.sharp ? 1 : this.scale)
    this.renderer.setPixelRatio(1)
    this.renderer.setSize(Math.max(1, Math.round(this.width * r)), Math.max(1, Math.round(this.height * r)), false)
    const c = this.renderer.domElement
    if (this.post.resize(c.width, c.height)) this.contact?.resize(c.width, c.height)
  }

  /** Adapte la définition au temps d'image mesuré. */
  adapt(ms: number) {
    this.slow = this.slow * 0.92 + (ms > 24 ? 1 : ms < 13 ? -1 : 0) * 0.08
    if (this.slow > 0.75 && this.scale > 0.55) this.scale = Math.max(0.55, this.scale * 0.85)
    else if (this.slow < -0.9 && this.scale < 1) this.scale = Math.min(1, this.scale * 1.12)
    else return
    this.slow = 0
    this.applySize()
  }

  /** Vrai quand l'image fixe a fini de s'affiner. */
  get settled() {
    return this.post.settled > (this.tier === 'low' ? 2 : 40) && this.post.dissolve >= 1 && this.meter.stable
  }

  /** Fige l'image affichée avant un changement d'époque. */
  beginDissolve() {
    this.post.snapshot()
  }
  setDissolve(t: number) {
    this.post.dissolve = t
  }

  render(f: Frame) {
    const { renderer, post } = this
    renderer.info.reset()
    const cam = f.camera
    const two = f.views.length === 2
    const w = post.main.width, h = post.main.height
    const g = this.shared
    ;(g.uView.value as THREE.Vector4).set(w, h, 0, 0)
    const reading = g.uReading.value as THREE.Vector4
    reading.w = (Math.tan(THREE.MathUtils.degToRad(cam.fov / 2)) * 2 * 14) / h
    g.uFrame.value = this.tier === 'low' ? 0 : post.frame % 64
    ;(g.uWater.value as THREE.Vector4).z = f.time

    this.meter.aim = f.walking ? STREET : AIR
    let changed = this.meter.step(f.moving)
    g.uEv.value = 2 ** this.meter.ev
    const views = f.views.map((v) => v.stage.code).join()
    // Autre époque : la profondeur gardée n'est plus la bonne.
    if (this.contact && (views !== this.lastViews || this.off.has('contact'))) this.contact.uniforms.uAoOn.value = 0
    for (const v of f.views) {
      const s = v.stage
      ;(s.uniforms.uSunView.value as THREE.Vector3).copy(s.sunDir).transformDirection(cam.matrixWorldInverse)
      const sh = this.shadowsOf(s)
      for (const b of s.dirty) sh.invalidate(b)
      s.dirty.length = 0
      if (sh.update(renderer, s.casters, f.focus, f.reach, f.moving ? 1 : 4)) changed = true
      if (this.off.has('ombres')) sh.uniforms.uShCfg.value.x = 0
      if (this.seen.get(s) !== s.version) {
        this.seen.set(s, s.version)
        changed = true
      }
    }

    // Reflets, filmés en valeurs linéaires.
    g.uRaw.value = 1
    const probe = this.off.has('reflets') ? null : this.probe
    if (probe && f.walking && !two) {
      const s = f.views[0].stage
      const env = probe.step(renderer, this.pmrem, s.scene, cam.position)
      if (env) {
        s.scene.environment = env
        changed = true
      }
    } else if (!f.walking) {
      for (const v of f.views) if (v.stage.skyEnv) v.stage.scene.environment = v.stage.skyEnv
      this.probe?.reset()
    }
    const frustum = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse))
    const wet = this.mirror ? f.views.map((v) => v.stage.waterLevel !== null && cam.position.y > v.stage.waterLevel + 0.05 && frustum.intersectsBox(v.stage.waterBox)) : []

    const [jx, jy] = this.off.has('taa') ? [0, 0] : post.jitter()
    const viewProj = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)
    const clean = cam.projectionMatrix.clone(), used = clean.clone()

    f.views.forEach((v, i) => {
      const s = v.stage
      s.uniforms.uMirror.value = 0
      if (wet[i] && this.mirror && s.waterLevel !== null) {
        g.uRaw.value = 1
        g.uMirrorY.value = s.waterLevel
        this.mirror.render(renderer, s.scene, cam, s.waterLevel, Math.ceil(w / 2), Math.ceil(h / 2))
        s.uniforms.uMirror.value = 1
      }
      g.uRaw.value = 0
      cam.projectionMatrix.elements[8] += (jx * 2) / w
      cam.projectionMatrix.elements[9] += (jy * 2) / h
      used.copy(cam.projectionMatrix)
      cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert()
      const rt = post.main
      rt.viewport.set(0, 0, w, h)
      const x0 = i === 0 ? 0 : Math.round(f.split * w), x1 = two && i === 0 ? Math.round(f.split * w) : w
      rt.scissorTest = two
      rt.scissor.set(x0, 0, Math.max(0, x1 - x0), h)
      renderer.setRenderTarget(rt)
      if (x1 > x0) {
        renderer.clear()
        renderer.render(s.scene, cam)
      }
      cam.projectionMatrix.copy(clean)
      cam.projectionMatrixInverse.copy(clean).invert()
    })
    post.main.scissorTest = false

    const split = two ? f.split : -1
    if (split !== this.lastSplit || views !== this.lastViews) changed = true
    this.lastSplit = split
    this.lastViews = views
    if (this.contact && !this.off.has('contact')) this.contact.update(used, used.clone().multiply(cam.matrixWorldInverse), post.frame)
    if (this.off.has('taa')) post.skip()
    else post.resolve(viewProj, f.moving, changed)
    this.meter.measure()
    post.output()
    renderer.setRenderTarget(null)
  }

  stats() {
    const i = this.renderer.info
    let casc = 0
    for (const s of this.shadows.values()) casc += s.drawn
    return { calls: i.render.calls, triangles: i.render.triangles, programs: i.programs?.length ?? 0, textures: i.memory.textures, geometries: i.memory.geometries, cascades: casc, ev: +this.meter.ev.toFixed(2), scale: this.sharp ? 1 : this.scale }
  }
}
