// Reflets : miroir plan pour l'eau, et sonde qui suit le promeneur pour les vitres et les métaux.
import * as THREE from 'three'

export class WaterMirror {
  readonly target = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, generateMipmaps: false })
  /** Projection de la caméra miroir : position du monde -> image du reflet. */
  readonly matrix = new THREE.Matrix4()
  private cam = new THREE.PerspectiveCamera()

  render(renderer: THREE.WebGLRenderer, scene: THREE.Scene, main: THREE.PerspectiveCamera, level: number, w: number, h: number) {
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h)
    const c = this.cam
    const n = new THREE.Vector3(0, 1, 0)
    const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(main.quaternion).reflect(n)
    c.position.copy(main.position)
    c.position.y = 2 * level - main.position.y
    c.up.set(0, 1, 0).applyQuaternion(main.quaternion).reflect(n)
    c.lookAt(dir.add(c.position))
    c.updateMatrixWorld(true)
    c.projectionMatrix.copy(main.projectionMatrix)
    this.matrix.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse)
    // Plan proche oblique (Lengyel) : rien de ce qui est sous l'eau ne se reflète.
    const plane = new THREE.Plane(n, -level + 0.02).applyMatrix4(c.matrixWorldInverse)
    const clip = new THREE.Vector4(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant)
    const p = c.projectionMatrix.elements
    const q = new THREE.Vector4((Math.sign(clip.x) + p[8]) / p[0], (Math.sign(clip.y) + p[9]) / p[5], -1, (1 + p[10]) / p[14])
    clip.multiplyScalar(2 / clip.dot(q))
    p[2] = clip.x
    p[6] = clip.y
    p[10] = clip.z + 1
    p[14] = clip.w
    c.projectionMatrixInverse.copy(c.projectionMatrix).invert()
    renderer.setRenderTarget(this.target)
    renderer.clear()
    renderer.render(scene, c)
    renderer.setRenderTarget(null)
  }
}

/** Sonde de reflets : six vues autour du promeneur, une par image, puis préfiltrage. */
export class Probe {
  private cube = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType, generateMipmaps: false })
  private cams: THREE.PerspectiveCamera[] = []
  private at = new THREE.Vector3(1e9, 0, 0)
  private next = new THREE.Vector3()
  private face = -1
  private env: THREE.WebGLRenderTarget | null = null

  constructor() {
    const cc = new THREE.CubeCamera(0.15, 900, this.cube)
    cc.coordinateSystem = THREE.WebGLCoordinateSystem
    cc.updateCoordinateSystem()
    this.cams = cc.children as THREE.PerspectiveCamera[]
  }

  reset() {
    this.at.set(1e9, 0, 0)
    this.face = -1
  }

  /** Une étape par image. Renvoie la nouvelle carte de reflets quand elle est prête. */
  step(renderer: THREE.WebGLRenderer, pmrem: THREE.PMREMGenerator, scene: THREE.Scene, eye: THREE.Vector3): THREE.Texture | null {
    if (this.face < 0) {
      if (eye.distanceTo(this.at) < 7) return null
      this.next.copy(eye)
      this.face = 0
    }
    const c = this.cams[this.face]
    c.position.copy(this.next)
    c.updateMatrixWorld(true)
    renderer.setRenderTarget(this.cube, this.face)
    renderer.clear()
    renderer.render(scene, c)
    renderer.setRenderTarget(null)
    if (++this.face < 6) return null
    this.face = -1
    this.at.copy(this.next)
    const old = this.env
    this.env = pmrem.fromCubemap(this.cube.texture)
    old?.dispose()
    return this.env.texture
  }
}
