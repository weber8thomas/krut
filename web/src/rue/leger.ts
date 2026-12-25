// Moteur de remplacement, pour les essais et le robot (?essai, ?leger) : aucune prétention d'image.
import * as THREE from 'three'
import type { Lumiere, Moteur as Contrat } from './types'

export class Moteur implements Contrat {
  readonly camera = new THREE.PerspectiveCamera(62, 1, 0.08, 600)
  readonly api = 'webgl2'
  readonly renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private ciel = new THREE.HemisphereLight(0xffffff, 0x8a8178, 2.4)
  private soleil = new THREE.DirectionalLight(0xffffff, 1)
  private ms = 0

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5))
    this.soleil.position.set(-3, 8, 2)
    this.scene.add(this.ciel, this.soleil)
    this.lumiere('couvert')
  }
  async init() {}
  async ajoute(racine: THREE.Object3D) {
    racine.traverse((o) => {
      const m = o as THREE.Mesh
      if (!m.isMesh) return
      const s = m.material as THREE.MeshStandardMaterial
      m.material = new THREE.MeshLambertMaterial({ map: s.map, color: s.color, side: THREE.DoubleSide, alphaTest: s.alphaTest })
    })
    await this.renderer.compileAsync(racine, this.camera, this.scene)
    this.scene.add(racine)
  }
  lumiere(l: Lumiere) {
    const soir = l === 'soir'
    this.scene.background = new THREE.Color(soir ? 0x3b4660 : 0xc9ced2)
    this.ciel.intensity = soir ? 0.9 : 2.4
    this.soleil.color.set(soir ? 0xffb066 : 0xffffff)
  }
  taille(w: number, h: number) {
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / h
  }
  image(_dt: number, bouge: boolean) {
    void bouge
    const t = performance.now()
    this.renderer.render(this.scene, this.camera)
    this.ms = performance.now() - t
  }
  mesures() {
    const r = this.renderer.info.render
    return { appels: r.calls, triangles: r.triangles, ms: this.ms }
  }
}
