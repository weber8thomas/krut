// Image finale : accumulation temporelle, dominante d'époque, rideau et fondu.
import * as THREE from 'three'
import { type Grade, NEUTRAL } from '../types'

const VERT = 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }'

const RESOLVE = /* glsl */ `
precision highp float;
uniform sampler2D tCur, tHist;
uniform highp sampler2D tDepth;
uniform mat4 uInv, uPrev;
uniform vec4 uCfg; // poids de l'image courante, bornage, historique valable, -
uniform vec2 uPx;
varying vec2 vUv;
vec3 ycc(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25))); }
vec3 rgb(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
vec3 hist(vec2 uv) {
  // Catmull-Rom en cinq lectures : l'historique ne devient pas flou en se déplaçant.
  vec2 p = uv / uPx, c = floor(p - 0.5) + 0.5, f = p - c;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2, a = (c - 1.0) * uPx, b = (c + w2 / w12) * uPx, d = (c + 2.0) * uPx;
  vec4 s = vec4(texture2D(tHist, vec2(b.x, a.y)).rgb, 1.0) * w12.x * w0.y + vec4(texture2D(tHist, vec2(a.x, b.y)).rgb, 1.0) * w0.x * w12.y
         + vec4(texture2D(tHist, b).rgb, 1.0) * w12.x * w12.y + vec4(texture2D(tHist, vec2(d.x, b.y)).rgb, 1.0) * w3.x * w12.y
         + vec4(texture2D(tHist, vec2(b.x, d.y)).rgb, 1.0) * w12.x * w3.y;
  return max(s.rgb / s.a, 0.0);
}
void main() {
  vec3 cur = texture2D(tCur, vUv).rgb;
  if (uCfg.z < 0.5) { gl_FragColor = vec4(cur, 1.0); return; }
  if (uCfg.y < 0.5) { gl_FragColor = vec4(mix(texture2D(tHist, vUv).rgb, cur, uCfg.x), 1.0); return; }
  // Le décor est fixe : la profondeur suffit à retrouver le point dans l'image précédente.
  float z = 1.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) z = min(z, texture2D(tDepth, vUv + vec2(x, y) * uPx).r);
  vec4 w = uInv * vec4(vec3(vUv, z) * 2.0 - 1.0, 1.0);
  vec4 q = uPrev * vec4(w.xyz / w.w, 1.0);
  vec2 uv = q.xy / q.w * 0.5 + 0.5;
  if (q.w <= 0.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) { gl_FragColor = vec4(cur, 1.0); return; }
  vec3 m1 = vec3(0.0), m2 = vec3(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec3 c = ycc(texture2D(tCur, vUv + vec2(x, y) * uPx).rgb); m1 += c; m2 += c * c; }
  m1 /= 9.0;
  vec3 sd = sqrt(max(m2 / 9.0 - m1 * m1, 0.0)) * 1.25;
  vec3 h = ycc(hist(uv));
  vec3 u = (h - m1) / max(sd, 1e-4);
  float mu = max(abs(u.x), max(abs(u.y), abs(u.z)));
  if (mu > 1.0) h = m1 + (h - m1) / mu;
  gl_FragColor = vec4(mix(rgb(h), cur, uCfg.x), 1.0);
}`

const OUTPUT = /* glsl */ `
precision highp float;
uniform sampler2D tImg, tSnap;
uniform vec2 uPx;
uniform vec4 uCfg; // rideau x (0..1, <0 sans), fondu (0..1), netteté, temps
struct Grade { vec4 a; vec3 lo; vec3 hi; };
uniform vec4 uA[2]; uniform vec3 uLo[2]; uniform vec3 uHi[2];
varying vec2 vUv;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 grade(vec3 c, int i) {
  vec4 a = uA[i];
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = mix(vec3(l), c, a.y);
  c = (c - 0.5) * a.x + 0.5;
  c = c * uHi[i] + uLo[i] * (1.0 - c);
  vec2 q = vUv - 0.5;
  c *= 1.0 - a.w * smoothstep(0.35, 0.95, length(q) * 1.25);
  c += (hash(gl_FragCoord.xy) - 0.5) * a.z * (1.0 - l * 0.6);
  return c;
}
void main() {
  vec3 c = texture2D(tImg, vUv).rgb;
  if (uCfg.z > 0.0) {
    vec3 n = texture2D(tImg, vUv + vec2(0.0, uPx.y)).rgb, s = texture2D(tImg, vUv - vec2(0.0, uPx.y)).rgb;
    vec3 e = texture2D(tImg, vUv + vec2(uPx.x, 0.0)).rgb, w = texture2D(tImg, vUv - vec2(uPx.x, 0.0)).rgb;
    vec3 lo = min(c, min(min(n, s), min(e, w))), hi = max(c, max(max(n, s), max(e, w)));
    c = clamp(c + (c - (n + s + e + w) * 0.25) * uCfg.z, lo, hi);
  }
  int side = uCfg.x >= 0.0 && vUv.x > uCfg.x ? 1 : 0;
  c = grade(c, side);
  if (uCfg.y < 1.0) {
    // La nouvelle époque se révèle comme une épreuve : les ombres d'abord.
    float d = dot(c, vec3(0.3, 0.6, 0.1)) * 0.7 + hash(floor(gl_FragCoord.xy / 1.5)) * 0.18;
    c = mix(texture2D(tSnap, vUv).rgb, c, smoothstep(d - 0.12, d + 0.12, uCfg.y * 1.24 - 0.12));
  }
  gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}`

const mat4 = () => new THREE.Matrix4()

export class Post {
  private scene = new THREE.Scene()
  private cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
  private quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2))
  readonly main: THREE.WebGLRenderTarget
  private hist: THREE.WebGLRenderTarget[] = []
  private snap: THREE.WebGLRenderTarget
  private cur = 0
  private still = 0
  private valid = false
  private prev = mat4()
  private resolveMat: THREE.ShaderMaterial
  private outMat: THREE.ShaderMaterial
  /** Avancement du fondu d'époque ; 1 : terminé. */
  dissolve = 1

  constructor(
    private renderer: THREE.WebGLRenderer,
    private taa: boolean,
    samples: number,
  ) {
    const o = { depthBuffer: false, stencilBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }
    this.main = new THREE.WebGLRenderTarget(4, 4, { ...o, depthBuffer: true, samples })
    if (taa) {
      this.main.depthTexture = new THREE.DepthTexture(4, 4, THREE.UnsignedIntType)
      for (let i = 0; i < 2; i++) this.hist.push(new THREE.WebGLRenderTarget(4, 4, { ...o, type: THREE.HalfFloatType }))
    }
    this.snap = new THREE.WebGLRenderTarget(4, 4, o)
    const raw = { vertexShader: VERT, depthTest: false, depthWrite: false }
    this.resolveMat = new THREE.ShaderMaterial({
      ...raw,
      fragmentShader: RESOLVE,
      uniforms: {
        tCur: { value: this.main.texture }, tHist: { value: null }, tDepth: { value: this.main.depthTexture },
        uInv: { value: mat4() }, uPrev: { value: mat4() }, uCfg: { value: new THREE.Vector4() }, uPx: { value: new THREE.Vector2() },
      },
    })
    this.outMat = new THREE.ShaderMaterial({
      ...raw,
      fragmentShader: OUTPUT,
      uniforms: {
        tImg: { value: null }, tSnap: { value: this.snap.texture }, uPx: { value: new THREE.Vector2() }, uCfg: { value: new THREE.Vector4(-1, 1, 0, 0) },
        uA: { value: [new THREE.Vector4(), new THREE.Vector4()] }, uLo: { value: [new THREE.Vector3(), new THREE.Vector3()] }, uHi: { value: [new THREE.Vector3(), new THREE.Vector3()] },
      },
    })
    this.scene.add(this.quad)
    this.quad.frustumCulled = false
  }

  resize(w: number, h: number) {
    if (this.main.width === w && this.main.height === h) return
    this.main.setSize(w, h)
    for (const t of this.hist) t.setSize(w, h)
    this.resolveMat.uniforms.uPx.value.set(1 / w, 1 / h)
    this.outMat.uniforms.uPx.value.set(1 / w, 1 / h)
    this.valid = false
    this.still = 0
  }

  /** Images accumulées depuis le dernier mouvement. */
  get settled() {
    return this.still
  }

  /** Décalage de sous-pixel de la prochaine image (suite de Halton). */
  jitter(): [number, number] {
    if (!this.taa) return [0, 0]
    const h = (i: number, b: number) => {
      let f = 1, r = 0
      while (i > 0) (f /= b), (r += f * (i % b)), (i = Math.floor(i / b))
      return r
    }
    const i = (this.frame % 32) + 1
    return [h(i, 2) - 0.5, h(i, 3) - 0.5]
  }
  /** Compteur continu : décale le bruit d'une image à l'autre. */
  frame = 0

  private pass(mat: THREE.ShaderMaterial, target: THREE.WebGLRenderTarget | null) {
    this.quad.material = mat
    this.renderer.setRenderTarget(target)
    this.renderer.render(this.scene, this.cam)
  }

  /** viewProj : sans décalage de sous-pixel. moving : la caméra ou le rideau bouge. */
  resolve(viewProj: THREE.Matrix4, moving: boolean, changed: boolean) {
    this.frame++
    if (!this.taa) {
      this.still = moving || changed ? 0 : this.still + 1
      this.outMat.uniforms.tImg.value = this.main.texture
      return
    }
    // Une matière ou un îlot arrive : on borne l'historique quelques images, sans repartir de zéro.
    if (moving || changed) this.still = 0
    else this.still++
    const u = this.resolveMat.uniforms
    const clampHist = this.still < 3
    u.uCfg.value.set(clampHist ? (moving ? 0.14 : 0.3) : Math.max(1 / (this.still - 1), 1 / 48), clampHist ? 1 : 0, this.valid ? 1 : 0, 0)
    u.uInv.value.copy(viewProj).invert()
    u.uPrev.value.copy(this.prev)
    u.tHist.value = this.hist[this.cur].texture
    this.cur ^= 1
    this.pass(this.resolveMat, this.hist[this.cur])
    this.prev.copy(viewProj)
    this.valid = true
    this.outMat.uniforms.tImg.value = this.hist[this.cur].texture
  }

  output(split: number | null, grades: [Grade, Grade], target: THREE.WebGLRenderTarget | null = null) {
    const u = this.outMat.uniforms
    u.uCfg.value.set(split ?? -1, target ? 1 : this.dissolve, this.taa ? 0.22 : 0.1, 0)
    grades.forEach((g, i) => {
      u.uA.value[i].set(g.contrast, g.saturation, g.grain, g.vignette)
      u.uLo.value[i].set(...g.shadows)
      u.uHi.value[i].set(...g.highlights)
    })
    this.pass(this.outMat, target)
  }

  /** Garde l'image affichée, point de départ du fondu. */
  snapshot(split: number | null, grades: [Grade, Grade]) {
    if (!this.outMat.uniforms.tImg.value) return
    // Gardée à sa taille : si la vue change de cadre avec l'époque, le fondu l'étire sans la perdre.
    this.snap.setSize(this.main.width, this.main.height)
    // La cible ne doit pas être lue par le même programme.
    this.outMat.uniforms.tSnap.value = null
    this.output(split, grades, this.snap)
    this.outMat.uniforms.tSnap.value = this.snap.texture
    this.dissolve = 0
  }

  get neutral() {
    return NEUTRAL
  }
}
