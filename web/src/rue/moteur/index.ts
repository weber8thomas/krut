// Moteur du tronçon témoin : WebGPU, repli WebGL2 du même moteur avec des effets allégés.
// Adresse : &webgl force le repli, &definition=0.75 fige la définition, &densite=1 fige les pixels par point,
// &sonde=256 et &ombre=1024 allègent les essais sans carte graphique.
import * as THREE from 'three/webgpu'
import type { Lumiere, Moteur as Contrat } from '../types'
import { ombree, ombres } from './feuilles'
import { Image, type Rendu } from './image'
import { eclaire, Eclairage, LumiereCuite } from './lumiere'
import { Matieres, type Cartes } from './matieres'
import { tsl, type N } from './tsl'
import { assembleVitres, matiereVitre, matiereVitreAuto } from './vitres'

const { positionWorld, normalWorld, cameraPosition, uniform } = tsl

const RENDU: Record<Lumiere, Rendu> = {
  couvert: { exposition: 3.6, contraste: 1.6, saturation: 1, balance: [0.95, 1, 1.07] },
  soir: { exposition: 0.8, contraste: 1.5, saturation: 1.02, balance: [1.02, 1, 0.97] },
}
/** Pixels de sortie au plus : au-delà, un écran très fin n'y gagne plus rien. */
const PIXELS = 5.2e6
/** Copies d'un maillage affichées entre deux distances de la caméra. */
interface Niveau {
  maille: THREE.InstancedMesh
  M: THREE.Matrix4[]
  min: number
  max: number
  /** Ombre de chaque copie, à ranger comme elles. */
  part?: Float32Array
}
const PALIERS = [0.5, 0.58, 0.67, 0.77, 0.88, 1]

/** Distances d'affichage d'un maillage : portées par son nœud ou par un nœud parent. */
function distances(o: THREE.Object3D | null): { min?: number; max?: number } | undefined {
  for (let n = 0; o && n < 4; o = o.parent, n++) if (typeof o.userData.max === 'number') return o.userData
  return undefined
}

const attend = () => new Promise<void>((ok) => (document.hidden ? setTimeout(ok, 0) : requestAnimationFrame(() => ok())))

if (new URLSearchParams(location.search).has('piste')) (THREE.Node as unknown as { captureStackTrace: boolean }).captureStackTrace = true

export class Moteur implements Contrat {
  readonly camera = new THREE.PerspectiveCamera(62, 1, 0.08, 600)
  readonly renderer: THREE.WebGPURenderer
  api: 'webgpu' | 'webgl2' = 'webgpu'
  private scene = new THREE.Scene()
  private ecl = new Eclairage()
  private mat = new Matieres(this.ecl)
  private soir: N = uniform(0)
  private img!: Image
  private soleil = new THREE.DirectionalLight(0xffffff, 0)
  private dome!: THREE.Mesh
  private vitre: THREE.Material | null = null
  private vitreAuto: THREE.Material | null = null
  private base: string
  private q = new URLSearchParams(location.search)
  private w = 1
  private h = 1
  private cible: Lumiere = 'couvert'
  private horloge = 0
  private palier = PALIERS.length - 1
  private durees: number[] = []
  private repos = 0
  private essai = 4
  private regard = new THREE.Quaternion()
  private champ = 0
  private toutes = true
  private ms = 0
  private ajouts = 0
  private reflets: Reflets | null = null
  private sale = true
  private dernier = 0
  private niveaux: Niveau[] = []
  private vuDe = new THREE.Vector3(1e9, 0, 0)

  constructor(canvas: HTMLCanvasElement) {
    this.base = this.q.has('essai') ? './rue-essai/' : './rue/'
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: false, forceWebGL: this.q.has('webgl'), powerPreference: 'high-performance' } as never)
    this.renderer.toneMapping = THREE.NoToneMapping
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap
    if (this.q.has('sonde')) Object.assign(window, { essai: { moteur: this } })
  }

  async init() {
    const r = this.renderer
    await Promise.all([r.init(), this.ecl.charge(this.base).catch((e) => console.warn('Lumière cuite illisible', e))])
    this.api = (r.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'webgpu' : 'webgl2'
    const complet = this.api === 'webgpu'
    r.info.autoReset = false
    void this.mat.charge(this.base, 8)

    const g = new THREE.SphereGeometry(450, 32, 16), m = new THREE.MeshBasicNodeMaterial()
    // Comme sur les photos, le ciel couvert brûle : il est vu plus clair qu'il n'éclaire.
    m.colorNode = this.ecl.ciel(positionWorld.sub(cameraPosition).normalize()).mul(this.soir.oneMinus().mul(0.6).add(1))
    m.side = THREE.BackSide
    m.depthWrite = false
    m.fog = false
    this.dome = new THREE.Mesh(g, m)
    this.dome.renderOrder = 10
    this.dome.frustumCulled = false
    this.scene.add(this.dome)

    this.vitre = matiereVitre(this.ecl, this.soir, true)
    this.vitreAuto = matiereVitreAuto(this.ecl)
    this.installeSoleil(complet)
    this.reflets = new Reflets(r, this.scene, this.ecl, Number(this.q.get('sonde')) || (complet ? 1024 : 512))
    this.img = new Image(r, this.scene, this.camera, complet, this.ecl.voile)
    const d = Number(this.q.get('definition'))
    if (d > 0) this.img.definition(d)
    this.pose(this.cible)
    this.taille(this.w, this.h)
  }

  /** Une seule carte d'ombre, cadrée sur la rue et calculée une fois : rien ne bouge. */
  private installeSoleil(complet: boolean) {
    const s = this.soleil, f = this.ecl.fiche.soleil
    s.color.setRGB(...f.couleur)
    s.castShadow = true
    const o = s.shadow, cote = Number(this.q.get('ombre')) || (complet ? 4096 : 2048)
    o.mapSize.set(cote, cote)
    o.radius = 1.6
    o.bias = -0.0002
    o.normalBias = 0.03
    o.autoUpdate = false
    const c = o.camera
    s.target.position.set(60, 8, -121)
    s.position.copy(s.target.position).addScaledVector(this.ecl.dirSoleil, 90)
    c.up.set(0, 1, 0)
    c.near = 1
    c.far = 220
    // Cadre : la zone de marche et ses façades, vues du soleil.
    const vue = new THREE.Matrix4().lookAt(s.position, s.target.position, c.up).setPosition(s.position).invert(), v = new THREE.Vector3()
    const b = new THREE.Box3()
    for (const x of [42, 80]) for (const y of [2, 20]) for (const z of [-155, -90]) b.expandByPoint(v.set(x, y, z).applyMatrix4(vue))
    c.left = b.min.x
    c.right = b.max.x
    c.bottom = b.min.y
    c.top = b.max.y
    c.layers.enable(1)
    this.scene.add(s, s.target)
    void fetch(this.base + 'masses.bin')
      .then((x) => (x.ok && !/html/.test(x.headers.get('content-type') ?? '') ? x.arrayBuffer() : null))
      .then((x) => {
        if (!x) return
        const q = new Int16Array(x), p = new Float32Array(q.length)
        for (let i = 0; i < q.length; i += 3) (p[i] = q[i] / 100 + 60), (p[i + 1] = q[i + 1] / 100), (p[i + 2] = q[i + 2] / 100 - 120)
        const g = new THREE.BufferGeometry()
        g.setAttribute('position', new THREE.BufferAttribute(p, 3))
        g.computeVertexNormals()
        const m = new THREE.Mesh(g, new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }))
        m.castShadow = true
        m.layers.set(1) // vu du soleil seulement
        this.scene.add(m)
        // Vus de la rue : noyaux sombres derrière les baies ouvertes, volumes nus des bâtiments lointains.
        const n = (this.ecl.fiche.noyaux ?? 0) * 3
        const vus = (debut: number, compte: number, clair: number) => {
          if (compte <= 0) return
          const h = g.clone(), a = new THREE.MeshStandardNodeMaterial({ roughness: 1 })
          h.setDrawRange(debut, compte)
          a.color.setRGB(0.4 * clair, 0.37 * clair, 0.33 * clair)
          eclaire(a, new LumiereCuite(this.ecl, this.ecl.sondes(positionWorld, normalWorld)))
          this.scene.add(new THREE.Mesh(h, a))
        }
        vus(0, n, 0.05)
        vus(n, p.length / 3 - n, 1)
        o.needsUpdate = true
      })
      .catch(() => {})
  }

  async ajoute(racine: THREE.Object3D, cartes?: Cartes, echelle = 1) {
    this.ajouts++
    try {
      racine.updateMatrixWorld(true)
      for (const t of Object.values(cartes ?? {})) {
        t.colorSpace = THREE.NoColorSpace
        t.flipY = false
        t.generateMipmaps = false
        t.minFilter = t.magFilter = THREE.LinearFilter
        t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping
        t.needsUpdate = true
      }
      const groupe = this.convertit(racine, cartes, echelle)
      // Textures envoyées une par image, puis programmes préparés sans bloquer.
      const T = new Set<THREE.Texture>()
      groupe.traverse((o) => {
        const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined
        if (m) for (const t of [m.map, m.normalMap, m.roughnessMap, m.metalnessMap, m.aoMap]) if (t) T.add(t)
      })
      const carte = cartes?.[this.cible] ?? cartes?.couvert
      if (carte) T.add(carte)
      for (const t of T) {
        this.renderer.initTexture(t)
        await attend()
      }
      await this.img.compile(groupe, this.scene, this.camera)
      this.scene.add(groupe)
      this.detaille(true)
      this.soleil.shadow.needsUpdate = true
      this.sale = true
      this.dernier = performance.now()
    } finally {
      this.ajouts--
    }
  }

  private convertit(racine: THREE.Object3D, cartes: Cartes | undefined, echelle: number) {
    const sortie = new THREE.Group(), vitres: THREE.Mesh[] = []
    const lots = new Map<string, { g: THREE.BufferGeometry; m: THREE.Material; M: THREE.Matrix4[]; min: number; max: number }>()
    const faites = new Map<string, THREE.Material>()
    racine.traverse((o) => {
      const x = o as THREE.Mesh
      if (!x.isMesh) return
      const src = x.material as THREE.MeshStandardMaterial, nom = src.name ?? ''
      if (nom.startsWith('verre_') && !nom.startsWith('verre_voiture')) return void vitres.push(x)
      const g = x.geometry, uv1 = !!g.attributes.uv1
      let m: THREE.Material
      if (nom.startsWith('verre_voiture')) m = this.vitreAuto!
      else {
        const cle = `${src.uuid} ${uv1}`
        g.computeBoundingSphere()
        m = faites.get(cle) ?? this.mat.fait(src, { cartes, echelle, uv1, couleurs: !!g.attributes.color, taille: g.boundingSphere!.radius })
        faites.set(cle, m)
      }
      const ix = x as THREE.InstancedMesh, extra = distances(x)
      const min = extra?.max === undefined ? 0 : (extra.min ?? 0), max = extra?.max ?? Infinity, k = `${g.uuid} ${m.uuid} ${min} ${max}`
      let l = lots.get(k)
      if (!l) lots.set(k, (l = { g, m, M: [], min, max }))
      if (ix.isInstancedMesh)
        for (let i = 0; i < ix.count; i++) {
          const M = new THREE.Matrix4()
          ix.getMatrixAt(i, M)
          l.M.push(M.premultiply(x.matrixWorld))
        }
      else l.M.push(x.matrixWorld.clone())
    })
    const feuilles = [...lots.values()].filter((l) => l.m.name.startsWith('feuillage'))
    const parts = ombres(feuilles.map((l) => ({ g: l.g, M: l.M, fin: l.min === 0 })))
    for (const l of lots.values()) {
      const { m, M, min, max } = l, f = feuilles.indexOf(l), copies = M.length >= 3 || max < Infinity
      const part = f >= 0 && copies ? parts[f] : undefined, g = f >= 0 ? ombree(l.g, part) : l.g
      if (copies) {
        const i = new THREE.InstancedMesh(g, m, M.length)
        M.forEach((q, j) => i.setMatrixAt(j, q))
        i.computeBoundingSphere()
        if (max < Infinity) this.niveaux.push({ maille: i, M, min, max, part: part?.slice() })
        sortie.add(i)
      } else
        for (const q of M) {
          const y = new THREE.Mesh(g, m)
          y.applyMatrix4(q)
          sortie.add(y)
        }
    }
    if (vitres.length) sortie.add(new THREE.Mesh(assembleVitres(vitres), this.vitre!))
    sortie.traverse((o) => {
      const x = o as THREE.Mesh
      if (!x.isMesh) return
      x.castShadow = x.receiveShadow = true
      if (x.material === this.vitre || (x.material as THREE.Material).transparent) x.castShadow = false
      x.matrixAutoUpdate = false
      x.updateMatrix()
    })
    sortie.updateMatrixWorld(true)
    return sortie
  }

  /** Répartit les copies entre leurs niveaux de détail, quand la caméra a bougé d'un demi-mètre. */
  private detaille(force = false) {
    const c = this.camera.position, cam = this.camera
    // Reflets et ombre du soleil ont besoin de toutes les copies ; l'image seule, de celles du champ.
    const tout = !!this.reflets?.occupe || this.sale || this.ajouts > 0 || this.soleil.shadow.needsUpdate
    const a = this.regard.angleTo(cam.quaternion)
    if (!this.niveaux.length || (!force && tout === this.toutes && c.distanceToSquared(this.vuDe) < 0.25 && (tout || (a < 0.07 && cam.fov === this.champ)))) return
    this.vuDe.copy(c)
    this.regard.copy(cam.quaternion)
    this.champ = cam.fov
    this.toutes = tout
    // Cône élargi : la vue peut tourner de 4 degrés avant le prochain tri.
    const axe = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion), t = Math.tan((cam.fov * Math.PI) / 360)
    const demi = Math.min(1.5, Math.atan(t * Math.hypot(1, cam.aspect)) + 0.09), cs = Math.cos(demi), sn = Math.sin(demi), v = new THREE.Vector3()
    for (const { maille, M, min, max, part } of this.niveaux) {
      const ombre = part && (maille.geometry.attributes.ombre as THREE.InstancedBufferAttribute)
      let n = 0
      for (let i = 0; i < M.length; i++) {
        const q = M[i], e = q.elements, d = Math.hypot(e[12] - c.x, e[13] - c.y, e[14] - c.z)
        if (d < min || d >= max) continue
        if (!tout) {
          const s = maille.geometry.boundingSphere!, r = s.radius * Math.hypot(e[0], e[1], e[2]) + 0.6
          v.copy(s.center).applyMatrix4(q).sub(c)
          const z = v.dot(axe)
          if (Math.sqrt(Math.max(0, v.lengthSq() - z * z)) * cs - z * sn > r) continue
        }
        if (ombre) ombre.array[n] = part[i]
        maille.setMatrixAt(n++, q)
      }
      maille.count = n
      maille.visible = n > 0
      maille.instanceMatrix.needsUpdate = true
      if (ombre) ombre.needsUpdate = true
    }
  }

  lumiere(l: Lumiere, immediat = false) {
    this.cible = l
    if (immediat && this.img) this.pose(l)
  }

  private pose(l: Lumiere) {
    this.ecl.passe(l)
    this.soir.value = l === 'soir' ? 1 : 0
    this.soleil.intensity = l === 'soir' ? this.ecl.fiche.soleil.force * Math.PI : 0
    this.soleil.shadow.needsUpdate = true
    this.img.regle(RENDU[l])
    this.sale = true
    this.dernier = 0
  }

  taille(w: number, h: number) {
    this.w = w
    this.h = h
    const fixe = Number(this.q.get('densite'))
    const d = fixe > 0 ? fixe : Math.min(devicePixelRatio, 2, Math.sqrt(PIXELS / Math.max(1, w * h)))
    this.renderer.setPixelRatio(Math.max(0.5, d))
    this.renderer.setSize(w, h, false)
  }

  /** Suit le temps réel entre deux images : baisse vite, remonte prudemment. */
  private adapte(dt: number) {
    if (this.q.has('definition') || this.ajouts || this.reflets?.occupe || dt <= 0 || dt > 0.25) return
    this.durees.push(dt * 1000)
    this.repos += dt
    if (this.durees.length < 40) return
    const m = this.durees.sort((a, b) => a - b)[20]
    this.durees = []
    if (m > 18.5 && this.palier > 0) {
      this.palier -= m > 26 ? Math.min(2, this.palier) : 1
      this.essai = Math.min(60, this.essai * 2)
      this.repos = 0
    } else if (m < 17.4 && this.palier < PALIERS.length - 1 && this.repos > this.essai) {
      this.palier++
      this.repos = 0
    } else return
    this.img.definition(PALIERS[this.palier])
  }

  image(dt: number, _bouge: boolean) {
    const t = performance.now()
    this.horloge += dt
    this.mat.temps.value = this.horloge
    // Passage d'une ambiance à l'autre : l'image s'éteint, tout change, elle revient.
    const v = this.ecl.voile, change = this.cible !== this.ecl.courante
    if (change) {
      v.value = Math.max(0, v.value - dt / 0.22)
      if (v.value === 0) this.pose(this.cible)
    } else if (v.value < 1 && !this.reflets?.occupe) v.value = Math.min(1, v.value + dt / 0.35)

    this.renderer.info.reset()
    this.detaille()
    this.dome.position.copy(this.camera.position)
    this.dome.updateMatrixWorld()
    if (this.reflets && !this.ajouts) {
      if (this.sale && t - this.dernier > 400) {
        this.sale = false
        this.reflets.demande(this.dernier === 0 || !this.reflets.vues)
      }
      this.reflets.pas()
    }
    this.adapte(dt)
    this.img.dessine()
    this.ms = performance.now() - t
  }

  mesures() {
    const i = this.renderer.info.render
    return { appels: i.drawCalls, triangles: i.triangles, ms: this.ms }
  }
}

/** Deux vues tout autour de la rue, refaites quand la scène ou la lumière change, une face par image. */
class Reflets {
  vues = 0
  private cubes: THREE.CubeRenderTarget[]
  private libre: number
  private place = [0, 1]
  private pmrem: THREE.PMREMGenerator
  private camera: THREE.CubeCamera
  private file: number[] = []
  private doux: (THREE.RenderTarget | null)[] = [null, null]

  constructor(
    private r: THREE.WebGPURenderer,
    private scene: THREE.Scene,
    private ecl: Eclairage,
    cote: number,
  ) {
    this.cubes = [0, 1, 2].map(() => new THREE.CubeRenderTarget(cote, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }))
    this.libre = 2
    this.pmrem = new THREE.PMREMGenerator(r as never)
    this.camera = new THREE.CubeCamera(0.3, 600, this.cubes[2])
    this.scene.add(this.camera)
    ecl.flou.value = Math.max(1, Math.log2(cote / 220))
  }

  get occupe() {
    return this.file.length > 0
  }

  /** immediat : toutes les faces dans la même image (derrière l'écran de chargement ou le fondu au noir). */
  demande(immediat: boolean) {
    this.file = Array.from({ length: 12 }, (_, i) => i)
    if (immediat) while (this.file.length) this.pas()
  }

  pas() {
    const k = this.file.shift()
    if (k === undefined) return
    const i = Math.floor(k / 6), f = k % 6, r = this.r, c = this.camera, but = this.cubes[this.libre]
    const centre = this.ecl.centres[i]
    c.position.copy(centre)
    if (c.coordinateSystem !== r.coordinateSystem) {
      c.coordinateSystem = r.coordinateSystem
      c.updateCoordinateSystem()
    }
    c.updateMatrixWorld(true)
    const avant = r.getRenderTarget(), m = r.getMRT()
    r.setMRT(null)
    but.texture.mipmapsAutoUpdate = f === 5
    r.setRenderTarget(but, f)
    const dome = this.scene.children.find((o) => o.renderOrder === 10)
    const p = dome?.position.clone()
    dome?.position.copy(centre)
    dome?.updateMatrixWorld()
    // L'érable rouge, tout près d'une sonde, teindrait les vitres de toute la rue.
    const caches: THREE.Object3D[] = []
    this.scene.traverse((o) => {
      if (o.visible && ((o as THREE.Mesh).material as THREE.Material)?.name === 'feuillage_rouge') caches.push(o), (o.visible = false)
    })
    r.render(this.scene, c.children[f] as THREE.PerspectiveCamera)
    for (const o of caches) o.visible = true
    if (dome && p) dome.position.copy(p), dome.updateMatrixWorld()
    if (f === 5) {
      this.doux[i] = this.pmrem.fromCubemap(but.texture, this.doux[i] as never) as THREE.RenderTarget
      this.ecl.pose(i, but.texture, this.doux[i]!.texture)
      ;[this.libre, this.place[i]] = [this.place[i], this.libre]
      if (i === 1) {
        this.vues++
        this.ecl.reflets(true)
      }
    }
    r.setRenderTarget(avant)
    r.setMRT(m)
  }
}
