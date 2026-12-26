// Soleil direct : deux cartes d'ombre fixes, l'une fine sur la zone de marche, l'autre large sur le fond de rue.
import * as THREE from 'three/webgpu'
import { tsl, type N } from './tsl'

const { Fn, float, vec2, ivec2, step, mix, smoothstep, texture, uniform, shadow, positionWorld, screenCoordinate, interleavedGradientNoise, vogelDiskSample } = tsl

/** Demi-largeur du soleil vu du sol : la pénombre s'élargit d'autant par mètre entre l'obstacle et l'ombre. */
const PENOMBRE = 0.0048
/** Pénombre la plus large, en mètres. */
const LARGE = 0.13

/** Ombre nette au pied, plus douce quand l'obstacle est loin. Le WebGL2 ne lit pas la profondeur brute : pénombre moyenne. */
function filtre(c: THREE.OrthographicCamera, fin: boolean, lit: boolean, phase: N): N {
  const m = vec2(1 / (c.right - c.left), 1 / (c.top - c.bottom)), course = c.far - c.near
  return Fn(({ depthTexture, shadowCoord, shadow: s }: N) => {
    const cote = s.mapSize.width, uv = shadowCoord.xy, z = shadowCoord.z
    const phi = interleavedGradientNoise(screenCoordinate.xy.add(phase.mul(5.588238))).mul(6.2831853).toVar()
    let r: N = float(fin ? 0.025 : 0.06)
    if (fin && lit) {
      let n: N = float(0), d: N = float(0)
      for (let i = 0; i < 8; i++) {
        const p = uv.add(vogelDiskSample(i, 8, phi).mul(m).mul(LARGE))
        const e = texture(depthTexture).load(ivec2(p.clamp(0, 0.9999).mul(cote))).r.toVar(), o = step(e, z.sub(0.0006))
        n = n.add(o)
        d = d.add(o.mul(z.sub(e)))
      }
      r = d.div(n.max(1)).mul(course * PENOMBRE).min(LARGE)
    }
    const rayon = m.mul(r).max(vec2((fin ? 0.9 : 1.2) / cote)).toVar(), taps = fin && lit ? 9 : 5
    let v: N = float(0)
    for (let i = 0; i < taps; i++) v = v.add(texture(depthTexture, uv.add(vogelDiskSample(i, taps, phi).mul(rayon))).compare(z))
    return v.div(taps)
  })
}

export class Soleil {
  readonly lampe = new THREE.DirectionalLight(0xffffff, 0)
  private large = new THREE.DirectionalLight(0xffffff, 0)
  /** Change le tirage des lectures d'une image à l'autre, le lissage dans le temps les moyenne. */
  readonly phase: N = uniform(0)

  constructor(dir: THREE.Vector3, couleur: [number, number, number], cote: number, lit: boolean) {
    this.lampe.color.setRGB(...couleur)
    this.cadre(this.lampe, dir, cote, [42, 80], [2, 20], [-155, -90], 90, true, lit)
    // Le fond de rue et les façades autour : lointain, donc moins fin.
    this.cadre(this.large, dir, cote / 2, [0, 150], [2, 26], [-230, 25], 200, false, lit)
    const s = this.lampe.shadow, c = s.camera, pres: N = shadow(this.lampe, s), loin: N = shadow(this.large, this.large.shadow)
    c.updateMatrixWorld()
    const vue: N = uniform(new THREE.Matrix4().copy(this.lampe.matrixWorld).invert())
    ;(s as N).shadowNode = Fn(() => {
      const q = vue.mul(positionWorld).xy, bord = (a: N, x: number, y: number) => smoothstep(x, x + 1.5, a).mul(smoothstep(y, y - 1.5, a))
      return mix(loin, pres, bord(q.x, c.left, c.right).mul(bord(q.y, c.bottom, c.top)))
    })()
  }

  private cadre(s: THREE.DirectionalLight, dir: THREE.Vector3, cote: number, X: number[], Y: number[], Z: number[], recul: number, fin: boolean, lit: boolean) {
    s.castShadow = true
    const o = s.shadow, c = o.camera
    o.mapSize.set(cote, cote)
    o.bias = fin ? -0.0002 : -0.0004
    o.normalBias = fin ? 0.03 : 0.12
    o.autoUpdate = false
    s.target.position.set((X[0] + X[1]) / 2, 8, (Z[0] + Z[1]) / 2)
    s.position.copy(s.target.position).addScaledVector(dir, recul)
    // Même orientation que la caméra d'ombre de three.
    const M = new THREE.Matrix4().lookAt(s.position, s.target.position, c.up.set(0, 1, 0)).setPosition(s.position), vue = M.clone().invert()
    const b = new THREE.Box3(), v = new THREE.Vector3()
    for (const x of X) for (const y of Y) for (const z of Z) b.expandByPoint(v.set(x, y, z).applyMatrix4(vue))
    ;[c.left, c.right, c.bottom, c.top] = [b.min.x, b.max.x, b.min.y, b.max.y]
    c.near = 1
    c.far = recul * 2.3
    c.layers.enable(1)
    s.quaternion.setFromRotationMatrix(M)
    s.updateMatrixWorld(true)
    s.target.updateMatrixWorld(true)
    ;(o as N).filterNode = filtre(c, fin, lit, this.phase)
  }

  /** Ombres à recalculer. */
  refais() {
    this.lampe.shadow.needsUpdate = this.large.shadow.needsUpdate = true
  }
  get sale() {
    return this.lampe.shadow.needsUpdate
  }

  libere() {
    for (const s of [this.lampe, this.large]) s.shadow.dispose(), s.dispose()
  }
}
