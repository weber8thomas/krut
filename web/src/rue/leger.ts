// Moteur de remplacement, pour les essais et le robot (?essai, ?leger) : aucune prétention d'image.
import * as THREE from 'three'
import type { Decor as ContratDecor, Lumiere, Moteur as Contrat } from './types'

class Decor implements ContratDecor {
  readonly scene = new THREE.Scene()
  private ciel = new THREE.HemisphereLight(0xffffff, 0x8a8178, 2.4)
  private soleil = new THREE.DirectionalLight(0xffffff, 1)

  constructor(private m: Moteur) {
    this.soleil.position.set(-3, 8, 2)
    this.scene.add(this.ciel, this.soleil)
  }
  async ajoute(racine: THREE.Object3D) {
    racine.traverse((o) => {
      const m = o as THREE.Mesh
      if (!m.isMesh) return
      const s = m.material as THREE.MeshStandardMaterial
      m.material = new THREE.MeshLambertMaterial({ map: s.map, color: s.color, side: THREE.DoubleSide, alphaTest: s.alphaTest })
    })
    await this.m.renderer.compileAsync(racine, this.m.camera, this.scene)
    this.scene.add(racine)
  }
  async prepare() {}
  lumiere(l: Lumiere) {
    const beau = l === 'soleil'
    this.scene.background = new THREE.Color(beau ? 0x9fc0e2 : 0xc9ced2)
    this.ciel.intensity = beau ? 1.6 : 2.4
    this.soleil.color.set(beau ? 0xffe2b8 : 0xffffff)
  }
  libere() {
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh
      if (!m.isMesh) return
      m.geometry.dispose()
      ;(m.material as THREE.MeshLambertMaterial).map?.dispose()
      ;(m.material as THREE.Material).dispose()
    })
    this.scene.clear()
  }
}

export class Moteur implements Contrat {
  readonly camera = new THREE.PerspectiveCamera(62, 1, 0.08, 600)
  readonly api = 'webgl2'
  readonly faible = new URLSearchParams(location.search).has('faible')
  readonly renderer: THREE.WebGLRenderer
  private actif: Decor | null = null
  private paire: [Decor, Decor] | null = null
  private part = 0.5
  private l: Lumiere = 'soleil'
  private ms = 0

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5))
  }
  async init() {}
  async decor(_base: string) {
    return new Decor(this)
  }
  montre(d: ContratDecor) {
    this.actif = d as Decor
  }
  compare(paire: [ContratDecor, ContratDecor] | null, part = 0.5) {
    this.paire = paire as [Decor, Decor] | null
    this.part = part
  }
  lumiere(l: Lumiere) {
    this.l = l
  }
  taille(w: number, h: number) {
    this.renderer.setSize(w, h, false)
  }
  image(_dt: number, _bouge: boolean) {
    const t = performance.now(), r = this.renderer, { x: w, y: h } = r.getSize(new THREE.Vector2()), x = Math.round(w * this.part)
    const dessine = (d: Decor) => (d.lumiere(this.l), r.render(d.scene, this.camera))
    if (this.paire) {
      r.setScissorTest(true)
      r.setScissor(0, 0, x, h)
      if (x > 0) dessine(this.paire[0])
      r.setScissor(x, 0, w - x, h)
      if (x < w) dessine(this.paire[1])
      r.setScissorTest(false)
    } else if (this.actif) dessine(this.actif)
    this.ms = performance.now() - t
  }
  mesures() {
    const r = this.renderer.info.render
    return { appels: r.calls, triangles: r.triangles, ms: this.ms }
  }
}
