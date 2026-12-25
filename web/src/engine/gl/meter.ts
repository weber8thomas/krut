// Exposition : comme l'œil, elle s'ouvre dans une rue à l'ombre et se ferme sur une place au soleil.
// Mesure de l'image affichée, ciel exclu, relue sans bloquer.
import * as THREE from 'three'

const W = 40, H = 24
/** Clarté moyenne visée (0..1, valeurs d'affichage), à pied et vue d'en haut, et effet d'un diaphragme sur cette clarté.
 *  D'en haut, presque tout est au soleil : viser le gris moyen éteindrait la ville. */
export const STREET = 0.47, AIR = 0.56
const SLOPE = 0.12

export class Meter {
  /** Écart d'exposition, en diaphragmes. */
  ev = 0
  aim = STREET
  private goal = 0
  private busy = false
  private fresh = false
  private last = 0
  private rt = new THREE.WebGLRenderTarget(W, H, { depthBuffer: false })
  private px = new Uint8Array(W * H * 4)
  private scene = new THREE.Scene()
  private cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
  private mat: THREE.ShaderMaterial

  constructor(private renderer: THREE.WebGLRenderer, image: THREE.Texture) {
    this.mat = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      uniforms: { t: { value: image } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      // Le ciel a un alpha nul.
      fragmentShader: `uniform sampler2D t; varying vec2 vUv;
void main() {
  float s = 0.0, w = 0.0;
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
    vec4 c = texture2D(t, vUv + (vec2(x, y) - 1.5) / vec2(${W * 4}.0, ${H * 4}.0));
    s += dot(c.rgb, vec3(0.2126, 0.7152, 0.0722)) * c.a; w += c.a;
  }
  gl_FragColor = vec4(w > 0.0 ? s / w : 0.0, w / 16.0, 0.0, 1.0);
}`,
    })
    const q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat)
    q.frustumCulled = false
    this.scene.add(q)
  }

  /** L'image ne changera plus d'elle-même. */
  get stable() {
    return this.fresh && Math.abs(this.goal - this.ev) < 0.01
  }

  /** Avance vers l'exposition voulue ; vrai si elle a changé. */
  step(moving: boolean): boolean {
    const now = performance.now(), dt = Math.min((now - this.last) / 1000, 0.1)
    this.last = now
    if (moving) this.fresh = false
    const d = this.goal - this.ev
    if (Math.abs(d) < 0.01) return false
    this.ev += d * (1 - Math.exp(-dt * (moving ? 1.6 : 7)))
    if (Math.abs(this.goal - this.ev) < 0.01) this.ev = this.goal
    return true
  }

  measure() {
    if (this.busy) return
    this.busy = true
    const at = this.ev
    this.renderer.setRenderTarget(this.rt)
    this.renderer.render(this.scene, this.cam)
    this.renderer
      .readRenderTargetPixelsAsync(this.rt, 0, 0, W, H, this.px)
      .then(() => {
        let s = 0, w = 0
        for (let j = 0; j < H; j++)
          for (let i = 0; i < W; i++) {
            const k = (j * W + i) * 4, x = (i + 0.5) / W - 0.5, y = (j + 0.5) / H - 0.5
            const g = this.px[k + 1] * (1.2 - 1.6 * (x * x + y * y))
            s += this.px[k] * g
            w += g
          }
        this.fresh = true
        if (w < W * H * 5) return
        const base = s / w / 255 - at * SLOPE
        const goal = Math.min(1.5, Math.max(-0.5, (0.8 * (this.aim - base)) / SLOPE))
        // Petit écart : on garde, l'image fixe ne doit pas respirer.
        if (Math.abs(goal - this.goal) > 0.06) this.goal = goal
      })
      .catch(() => (this.fresh = true))
      .finally(() => (this.busy = false))
  }
}
