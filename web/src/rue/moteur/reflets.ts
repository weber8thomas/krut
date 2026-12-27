// Reflets : la rue vue tout autour de deux points, pour les vitres et les carrosseries.
import * as THREE from 'three/webgpu'
import type { Eclairage } from './lumiere'

/** Commun à tous les décors : le cube en cours de dessin et le calcul du flou. */
export class Reserve {
  libre: THREE.CubeRenderTarget
  /** Décor qui s'en sert en ce moment. */
  prise: unknown = null
  readonly pmrem: THREE.PMREMGenerator

  constructor(
    r: THREE.WebGPURenderer,
    readonly cote: number,
  ) {
    this.libre = this.neuf()
    this.pmrem = new THREE.PMREMGenerator(r as never)
  }

  neuf() {
    return new THREE.CubeRenderTarget(this.cote, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter })
  }
}

/** Deux vues tout autour de la rue, refaites quand la scène ou la lumière change, une étape par image. */
export class Reflets {
  vues = 0
  private cubes: THREE.CubeRenderTarget[]
  private camera: THREE.CubeCamera
  private file: number[] = []
  private doux: (THREE.RenderTarget | null)[] = [null, null]

  constructor(
    private r: THREE.WebGPURenderer,
    private scene: THREE.Scene,
    private ecl: Eclairage,
    private commun: Reserve,
  ) {
    this.cubes = [commun.neuf(), commun.neuf()]
    this.camera = new THREE.CubeCamera(0.3, 40000, commun.libre)
    this.scene.add(this.camera)
    ecl.flou.value = Math.max(1, Math.log2(commun.cote / 220))
  }

  get occupe() {
    return this.file.length > 0
  }

  /** Le cube commun sert à un seul décor à la fois. */
  get libre() {
    return !this.commun.prise || this.commun.prise === this
  }

  /** Par sonde : six faces, puis le flou. */
  demande() {
    this.commun.prise = this
    this.file = Array.from({ length: 14 }, (_, i) => i)
  }

  private oriente() {
    const r = this.r, c = this.camera
    if (c.coordinateSystem === r.coordinateSystem) return
    c.coordinateSystem = r.coordinateSystem
    c.updateCoordinateSystem()
  }

  /** Prépare les programmes d'un objet vu par les reflets. */
  compile(objet: THREE.Object3D) {
    this.oriente()
    const r = this.r, avant = r.getRenderTarget(), m = r.getMRT()
    r.setMRT(null)
    r.setRenderTarget(this.commun.libre, 0)
    const p = r.compileAsync(objet, this.camera.children[0] as THREE.PerspectiveCamera, this.scene)
    r.setRenderTarget(avant)
    r.setMRT(m)
    return p
  }

  libere() {
    if (this.commun.prise === this) this.commun.prise = null
    for (const c of this.cubes) c.dispose()
    for (const d of this.doux) d?.dispose()
  }

  /** Une face jetée : fait calculer la carte d'ombre d'un décor qui n'est pas à l'écran. */
  face(f = 0, i = 0) {
    const r = this.r, c = this.camera, but = this.commun.libre, centre = this.ecl.centres[i]
    this.oriente()
    c.position.copy(centre)
    c.updateMatrixWorld(true)
    const avant = r.getRenderTarget(), m = r.getMRT()
    r.setMRT(null)
    but.texture.mipmapsAutoUpdate = f === 5
    r.setRenderTarget(but, f)
    const dome = this.scene.children.find((o) => o.renderOrder === 10)
    const p = dome?.position.clone()
    this.ecl.miroir.value = 1
    dome?.position.copy(centre)
    dome?.updateMatrixWorld()
    // Ni toits ni cours : la rue ne les voit pas. L'érable rouge, tout près d'une sonde, teindrait les vitres de toute la rue.
    const caches: THREE.Object3D[] = []
    this.scene.traverse((o) => {
      // Ce qui se déplace resterait figé dans les vitres.
      if (o.visible && o.userData.mobile) return void (caches.push(o), (o.visible = false))
      if (o.visible && /^(feuillage_rouge$|ciel_)/.test(((o as THREE.Mesh).material as THREE.Material)?.name ?? '')) caches.push(o), (o.visible = false)
    })
    r.render(this.scene, c.children[f] as THREE.PerspectiveCamera)
    for (const o of caches) o.visible = true
    this.ecl.miroir.value = 0
    if (dome && p) dome.position.copy(p), dome.updateMatrixWorld()
    r.setRenderTarget(avant)
    r.setMRT(m)
  }

  pas() {
    const k = this.file.shift()
    if (k === undefined) return
    const i = Math.floor(k / 7), f = k % 7
    if (f < 6) return this.face(f, i)
    const but = this.commun.libre
    this.doux[i] = this.commun.pmrem.fromCubemap(but.texture, this.doux[i] as never) as THREE.RenderTarget
    this.ecl.pose(i, but.texture, this.doux[i]!.texture)
    ;[this.commun.libre, this.cubes[i]] = [this.cubes[i], but]
    if (i === 1) {
      this.commun.prise = null
      this.vues++
      this.ecl.reflets(true)
    }
  }
}
