// Une époque de la rue. Tout ce qui pourrait bloquer une image (programmes, textures, ombre, reflets)
// est fait d'avance, une étape par image.
import * as THREE from 'three/webgpu'
import { journal } from '../journal'
import type { Decor as Contrat, Lumiere } from '../types'
import { ombree, ombres } from './feuilles'
import { Image, type Rendu } from './image'
import { eclaire, Eclairage, LumiereCuite } from './lumiere'
import { Matieres, type Cartes } from './matieres'
import { Reflets, type Reserve } from './reflets'
import { FEUILLES, FIXE, MOBILE, Soleil } from './soleil'
import { Vie, VIVANTE } from '../vie'
import { tsl, type N } from './tsl'
import { assembleVitres, matiereVitre, matiereVitreAuto } from './vitres'

const { positionWorld, normalWorld, cameraPosition } = tsl

const RENDU: Record<Lumiere, Rendu> = {
  couvert: { exposition: 3.6, contraste: 1.6, saturation: 1, balance: [0.95, 1, 1.07] },
  soleil: { exposition: 0.49, contraste: 1.5, saturation: 1, balance: [1, 1, 1] },
}
/** En 1932, sans arbres ni hauts immeubles, sol et murs clairs sont en plein soleil : à 0,49 ils brûlent. */
const SOLEIL_1932 = 0.26
/** Lointains de 1932 au soleil : murs à l'ombre ramenés à la clarté de ceux de la rue cuite. */
const LOIN_1932 = 3

/** Copies d'un maillage affichées entre deux distances de la caméra. */
interface Niveau {
  maille: THREE.InstancedMesh
  M: THREE.Matrix4[]
  /** Centre de chaque copie (x, y, z à la suite) : la distance se prend de là. */
  C: Float32Array
  min: number
  max: number
  /** Ombre de chaque copie, à ranger comme elles. */
  part?: Float32Array
}
/** Ce que le moteur prête à ses décors. */
export interface Partage {
  readonly renderer: THREE.WebGPURenderer
  readonly camera: THREE.PerspectiveCamera
  readonly complet: boolean
  readonly faible: boolean
  /** Ombres à part pour le feuillage et pour ce qui se déplace. */
  readonly riche: boolean
  readonly voile: N
  readonly reserve: Reserve
  readonly temps: N
  /** Nombre d'images affichées, et lumière demandée. */
  readonly dessins: number
  readonly cible: Lumiere
  /** Part de la définition calculée. */
  readonly part: number
  oublie(d: Decor): void
}

const REGLAGES = new URLSearchParams(location.search)
/** Maillages ajoutés à la carte d'ombre par image. */
const PAR_OMBRE = 6
/** Hauteur de caméra au-dessus de laquelle on n'est plus à pied dans la rue. */
const HAUT = 7

/**
 * Centre des copies. L'emballage décale l'origine des maillages (3 m pour une voiture, 21 m pour un rameau) : elle ne dit pas où est l'objet.
 * Pièces et niveaux d'un même objet ont la même matrice ; ils partagent le centre du niveau le plus fin, pour basculer ensemble.
 */
function centres(lots: { g: THREE.BufferGeometry; M: THREE.Matrix4[]; min: number }[]) {
  const cle = (q: THREE.Matrix4) => [0, 2, 5, 8, 12, 13, 14].map((k) => Math.round(q.elements[k] * 1e4)).join()
  const objets = new Map<string, { min: number; b: THREE.Box3 }>(), b = new THREE.Box3(), p = new THREE.Vector3()
  for (const { g, M, min } of [...lots].sort((u, v) => u.min - v.min)) {
    g.computeBoundingBox()
    for (const q of M) {
      const k = cle(q), o = objets.get(k)
      if (o && o.min < min) continue
      b.copy(g.boundingBox!).applyMatrix4(q)
      if (o) o.b.union(b)
      else objets.set(k, { min, b: b.clone() })
    }
  }
  return (M: THREE.Matrix4[]) => {
    const C = new Float32Array(M.length * 3)
    M.forEach((q, i) => objets.get(cle(q))!.b.getCenter(p).toArray(C, i * 3))
    return C
  }
}

/** Distances d'affichage d'un maillage : portées par son nœud ou par un nœud parent. */
function distances(o: THREE.Object3D | null): { min?: number; max?: number } | undefined {
  for (let n = 0; o && n < 4; o = o.parent, n++) if (typeof o.userData.max === 'number') return o.userData
  return undefined
}

export const attend = () => new Promise<void>((ok) => (document.hidden ? setTimeout(ok, 0) : requestAnimationFrame(() => ok())))

export class Decor implements Contrat {
  affiche = false
  /** Copie de la caméra : le lissage dans le temps de chaque décor suit la sienne. */
  readonly camera = new THREE.PerspectiveCamera()
  readonly scene = new THREE.Scene()
  readonly ecl = new Eclairage()
  readonly mat = new Matieres(this.ecl)
  img!: Image
  private soleil!: Soleil
  private dome!: THREE.Mesh
  private vitre!: THREE.Material
  private vitreAuto!: THREE.Material
  private reflets!: Reflets
  private niveaux: Niveau[] = []
  private ombres: THREE.Mesh[] = []
  /** Toits et cours, montrés dès que la caméra quitte la rue. */
  private hauts: THREE.Mesh[] = []
  private ajouts = 0
  private sale = true
  private dernier = 0
  private chauffe = 0
  private toutes = true
  private regard = new THREE.Quaternion()
  private champ = 0
  private vuDe = new THREE.Vector3(1e9, 0, 0)
  private mort = false
  private vie: Vie | null = null
  private instant = 0
  private readonly ancien: boolean

  constructor(
    private m: Partage,
    private base: string,
  ) {
    this.ancien = base.includes('1932')
  }

  async init() {
    await Promise.all([this.ecl.charge(this.base).catch((e) => console.warn('Lumière cuite illisible', e)), this.mat.charge(this.base, 8)])
    const m = new THREE.MeshBasicNodeMaterial()
    m.colorNode = this.ecl.vue(positionWorld.sub(cameraPosition).normalize())
    m.side = THREE.BackSide
    m.depthWrite = false
    m.fog = false
    ;(this.scene as N).fogNode = this.ecl.voile
    this.dome = new THREE.Mesh(new THREE.SphereGeometry(30000, 32, 16), m)
    this.dome.renderOrder = 10
    this.dome.frustumCulled = false
    this.vitre = matiereVitre(this.ecl, true, this.ancien)
    this.vitreAuto = matiereVitreAuto(this.ecl)
    this.installeSoleil()
    this.reflets = new Reflets(this.m.renderer, this.scene, this.ecl, this.m.reserve)
    this.suis()
    this.img = new Image(this.m.renderer, this.scene, this.camera, this.m.complet, this.m.voile)
    this.img.definition(this.m.part)
    this.pose(this.m.cible)
    for (const l of this.lumieres) for (const t of this.ecl.textures(l)) await this.envoie(t)
    await this.installe(this.dome)
    await this.masses().catch((e) => console.warn('Volumes lointains illisibles', e))
  }

  private get lumieres(): Lumiere[] {
    return this.m.faible ? [this.m.cible] : ['couvert', 'soleil']
  }

  private async envoie(t: THREE.Texture) {
    journal.etape('textures', () => this.m.renderer.initTexture(t))
    await attend()
  }

  /** Programmes préparés pour l'image et pour les reflets, sans bloquer, puis pose dans la scène. */
  private async installe(o: THREE.Object3D) {
    const etat: [THREE.Object3D, boolean, boolean][] = []
    // Compilé même hors du champ ou masqué : sinon three le fait au moment de l'afficher.
    const tout = () => o.traverse((x) => (etat.push([x, x.frustumCulled, x.visible]), (x.frustumCulled = false), (x.visible = true)))
    const rends = () => {
      for (const [x, f, v] of etat.splice(0)) (x.frustumCulled = f), (x.visible = v)
    }
    for (const f of [() => this.img.compile(o, this.scene, this.camera), () => this.reflets.compile(o)]) {
      if (this.mort) return
      tout()
      let p: Promise<void>
      try {
        p = journal.etape('préparation des programmes', f)
      } finally {
        rends()
      }
      await p
      await attend()
    }
    this.scene.add(o)
  }

  /** Cartes d'ombre du décor calculées une fois ; seule celle de ce qui se déplace est refaite à chaque image. */
  private installeSoleil() {
    const f = this.ecl.fiche.soleil, cote = Number(REGLAGES.get('ombre')) || (this.m.complet ? 4096 : 2048)
    this.soleil = new Soleil(this.ecl, f.couleur, cote, this.m.complet, this.m.riche)
    if (!VIVANTE) this.ecl.vent.force.value = this.ecl.nuages.force.value = 0
    this.scene.add(this.soleil.lampe, this.soleil.lampe.target)
  }

  /** Volumes simples : ombres des bâtiments alentour, noyaux sombres derrière les baies. */
  private async masses() {
    const x = await fetch(this.base + 'masses.bin')
    if (!x.ok || /html/.test(x.headers.get('content-type') ?? '')) return
    const q = new Int16Array(await x.arrayBuffer()), p = new Float32Array(q.length), groupe = new THREE.Group()
    for (let i = 0; i < q.length; i += 3) (p[i] = q[i] / 100 + 60), (p[i + 1] = q[i + 1] / 100), (p[i + 2] = q[i + 2] / 100 - 120)
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(p, 3))
    g.computeVertexNormals()
    const m = new THREE.Mesh(g, new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }))
    m.castShadow = true
    m.layers.set(1) // vu du soleil seulement
    m.receiveShadow = false
    groupe.add(m)
    // Vus de la rue : noyaux sombres derrière les baies ouvertes, volumes nus des bâtiments lointains.
    const n = (this.ecl.fiche.noyaux ?? 0) * 3
    const vus = (debut: number, compte: number, clair: number) => {
      if (compte <= 0) return
      const h = g.clone(), a = new THREE.MeshStandardNodeMaterial({ roughness: 1 })
      h.setDrawRange(debut, compte)
      a.color.setRGB(0.4 * clair, 0.37 * clair, 0.33 * clair)
      eclaire(a, new LumiereCuite(this.ecl, this.ecl.sondes(positionWorld, normalWorld)))
      groupe.add(new THREE.Mesh(h, a))
    }
    vus(0, n, 0.05)
    vus(n, p.length / 3 - n, 1)
    await this.installe(groupe)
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
      const attente = this.ombres
      this.ombres = []
      const groupe = journal.etape('mise en place du décor', () => this.convertit(racine, cartes, echelle))
      const nouvelles = this.ombres
      this.ombres = attente
      const T = new Set<THREE.Texture>()
      groupe.traverse((o) => {
        const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined
        if (m) for (const t of [m.map, m.normalMap, m.roughnessMap, m.metalnessMap, m.aoMap]) if (t) T.add(t)
      })
      for (const l of this.lumieres) {
        const t = cartes?.[l] ?? cartes?.couvert
        if (t) T.add(t)
      }
      for (const t of T) {
        if (this.mort) return
        await this.envoie(t)
      }
      await this.installe(groupe)
      this.ombres.push(...nouvelles)
      this.detaille(true)
      this.sale = true
      this.dernier = performance.now()
    } finally {
      this.ajouts--
    }
  }

  /** Voitures et passants, une fois la rue complète. */
  async anime(racine: THREE.Object3D, clips: THREE.AnimationClip[]) {
    if (!VIVANTE || this.mort) return
    this.ajouts++
    try {
      const faites = new Map<string, THREE.Material>(), T = new Set<THREE.Texture>()
      racine.traverse((o) => {
        const x = o as THREE.Mesh
        if (!x.isMesh) return
        const src = x.material as THREE.MeshStandardMaterial
        let m = faites.get(src.uuid)
        if (!m) faites.set(src.uuid, (m = src.name.startsWith('verre_voiture') ? this.vitreAuto : this.mat.fait(src, { echelle: 1, uv1: false, couleurs: !!x.geometry.attributes.color, taille: 0 })))
        for (const t of [src.map, src.normalMap, src.roughnessMap, src.metalnessMap, src.aoMap]) if (t) T.add(t)
        x.material = m
        x.receiveShadow = true
        if (m !== this.vitreAuto) (x.castShadow = this.soleil.riche), x.layers.enable(MOBILE)
      })
      for (const t of T) {
        if (this.mort) return
        await this.envoie(t)
      }
      const vie = new Vie(racine, clips)
      vie.avance(this.m.temps.value, this.camera.position)
      vie.groupe.updateMatrixWorld(true)
      await this.installe(vie.groupe)
      this.vie = vie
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
      if (nom.startsWith('verre_voiture')) m = this.vitreAuto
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
    const reperes = centres([...lots.values()].filter((l) => l.max < Infinity))
    for (const l of lots.values()) {
      const { m, M, min, max } = l, f = feuilles.indexOf(l), copies = M.length >= 3 || max < Infinity
      const part = f >= 0 && copies ? parts[f] : undefined, g = f >= 0 ? ombree(l.g, part) : l.g
      if (copies) {
        const i = new THREE.InstancedMesh(g, m, M.length)
        M.forEach((q, j) => i.setMatrixAt(j, q))
        i.computeBoundingSphere()
        if (max < Infinity) this.niveaux.push({ maille: i, M, C: reperes(M), min, max, part: part?.slice() })
        sortie.add(i)
      } else
        for (const q of M) {
          const y = new THREE.Mesh(g, m)
          y.applyMatrix4(q)
          sortie.add(y)
        }
    }
    if (vitres.length) sortie.add(new THREE.Mesh(assembleVitres(vitres), this.vitre))
    sortie.traverse((o) => {
      const x = o as THREE.Mesh
      if (!x.isMesh) return
      x.receiveShadow = true
      if ((x.material as THREE.Material).name.startsWith('ciel_')) this.hauts.push(x), (x.visible = this.camera.position.y > HAUT)
      else if (x.material !== this.vitre && !(x.material as THREE.Material).transparent) this.ombres.push(x), x.layers.enable((x.material as THREE.Material).name.startsWith('feuillage') ? FEUILLES : FIXE)
      x.matrixAutoUpdate = false
      x.updateMatrix()
    })
    sortie.updateMatrixWorld(true)
    return sortie
  }

  /** Recopie la caméra du visiteur. */
  suis() {
    const a = this.m.camera, c = this.camera
    c.position.copy(a.position)
    c.quaternion.copy(a.quaternion)
    if (c.fov !== a.fov || c.aspect !== a.aspect || c.near !== a.near || c.far !== a.far) {
      Object.assign(c, { fov: a.fov, aspect: a.aspect, near: a.near, far: a.far })
      c.updateProjectionMatrix()
    }
    c.updateMatrixWorld()
    this.dome.position.copy(c.position)
    for (const x of this.hauts) x.visible = c.position.y > HAUT
    // Vu du ciel, tout est loin : le voile laverait la rue.
    this.ecl.air.value = 1 - 0.7 * THREE.MathUtils.smoothstep(c.position.y, 10, 34)
    this.dome.updateMatrixWorld()
  }

  /** Répartit les copies entre leurs niveaux de détail, quand la caméra a bougé d'un demi-mètre. */
  detaille(force = false) {
    const c = this.camera.position, cam = this.camera
    // Reflets et ombre du soleil ont besoin de toutes les copies ; l'image seule, de celles du champ.
    const tout = !this.affiche || this.occupe || this.soleil.sale
    const a = this.regard.angleTo(cam.quaternion)
    if (!this.niveaux.length || (!force && tout === this.toutes && c.distanceToSquared(this.vuDe) < 0.25 && (tout || (a < 0.07 && cam.fov === this.champ)))) return
    this.vuDe.copy(c)
    this.regard.copy(cam.quaternion)
    this.champ = cam.fov
    this.toutes = tout
    // Cône élargi : la vue peut tourner de 4 degrés avant le prochain tri.
    const axe = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion), t = Math.tan((cam.fov * Math.PI) / 360)
    const demi = Math.min(1.5, Math.atan(t * Math.hypot(1, cam.aspect)) + 0.09), cs = Math.cos(demi), sn = Math.sin(demi), v = new THREE.Vector3()
    for (const { maille, M, C, min, max, part } of this.niveaux) {
      const ombre = part && (maille.geometry.attributes.ombre as THREE.InstancedBufferAttribute)
      let n = 0
      for (let i = 0; i < M.length; i++) {
        const q = M[i], e = q.elements, d = Math.hypot(C[3 * i] - c.x, C[3 * i + 1] - c.y, C[3 * i + 2] - c.z)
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

  /** Travail en attente (hors ajouts en cours). */
  get occupe() {
    return this.ajouts > 0 || this.sale || this.ombres.length > 0 || this.reflets.occupe || this.chauffe > 0 || this.ecl.courante !== this.m.cible
  }

  /** Reflets faux ou en cours de calcul : l'image attend pour revenir après un changement de lumière. */
  get trouble() {
    return this.reflets.occupe || (this.sale && !this.ajouts)
  }

  /** Une étape de travail ; faux s'il n'y a rien à faire dans cette image. */
  travaille(vite = false): boolean {
    if (this.mort) return false
    if (!this.affiche && this.ecl.courante !== this.m.cible) return this.pose(this.m.cible), true
    if (!this.reflets.libre) return false
    if (this.ombres.length) {
      journal.etape('carte d’ombre', () => {
        for (const x of this.ombres.splice(0, PAR_OMBRE)) x.castShadow = true
        this.soleil.refais()
        if (!this.affiche || vite) {
          this.detaille(true)
          this.reflets.face()
        }
      })
      return true
    }
    if (this.ajouts) return false
    if (this.sale && (vite || performance.now() - this.dernier > 400)) {
      this.sale = false
      this.detaille(true)
      this.reflets.demande()
    }
    if (this.reflets.occupe) {
      journal.etape('reflets', () => this.reflets.pas())
      // Pendant les faces, l'ombre du feuillage reste incomplète : l'image d'avance la refait en entier.
      if (!this.reflets.occupe && !this.affiche) (this.chauffe = 3), this.soleil.refais()
      return true
    }
    if (this.chauffe > 0) {
      this.chauffe--
      if (!this.affiche || vite) journal.etape('image d’avance', () => this.dessine())
      return true
    }
    return false
  }

  async prepare() {
    while (!this.mort && (this.occupe || this.ajouts)) {
      const n = this.m.dessins
      await attend()
      // Boucle d'images arrêtée ou pas encore lancée : on avance seul.
      if (this.m.dessins === n) this.travaille(true)
    }
  }

  pose(l: Lumiere) {
    this.ecl.passe(l)
    const beau = this.ecl.ensoleille
    this.soleil.lampe.intensity = beau ? this.ecl.fiche.soleil.force * Math.PI : 0
    this.ecl.loin.value = beau && this.ancien ? LOIN_1932 : 1
    this.img.regle(beau && this.ancien ? { ...RENDU.soleil, exposition: SOLEIL_1932 } : RENDU[beau ? 'soleil' : 'couvert'])
    this.sale = true
    this.dernier = 0
  }

  dessine() {
    const t = this.m.temps.value as number, dt = t - this.instant
    this.instant = t
    this.ecl.vent.avance(t)
    this.ecl.nuages.avance(t)
    this.suis()
    this.vie?.avance(t, this.camera.position)
    this.detaille()
    this.soleil.phase.value = (this.soleil.phase.value + 1) % 61
    this.img.dessine(dt)
  }

  libere() {
    if (this.mort) return
    this.mort = true
    this.m.oublie(this)
    const vus = new Set<{ dispose(): void }>()
    this.scene.traverse((o) => {
      const x = o as THREE.Mesh
      if ((x as unknown as THREE.InstancedMesh).isInstancedMesh) vus.add(x as unknown as THREE.InstancedMesh)
      if (!x.isMesh) return
      vus.add(x.geometry)
      const m = x.material as THREE.MeshStandardMaterial
      vus.add(m)
      for (const t of [m.map, m.normalMap, m.roughnessMap, m.metalnessMap, m.aoMap]) if (t) vus.add(t)
    })
    for (const x of vus) x.dispose()
    this.soleil?.libere()
    this.ecl.libere()
    this.mat.libere()
    this.reflets?.libere()
    this.img?.libere()
    this.scene.clear()
  }
}
