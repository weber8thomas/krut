// Occlusion de contact : creux sous les corniches, les balcons et les appuis, plus fins que la lumière précalculée.
// Calculée sur la profondeur de l'image précédente, puis relue par les matières : elle n'assombrit que la lumière
// du ciel, jamais le soleil, et ne coûte aucun passage de géométrie en plus.
import * as THREE from 'three'
import { AO_GLSL_DEPTH } from './glsl'

const VERT = 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }'

const GATHER = /* glsl */ `
precision highp float;
uniform highp sampler2D tDepth;
uniform mat4 uInv;
uniform vec4 uCfg; // demi-hauteur du champ (tangente), numéro d'image, rayon mini en part de l'image, rayon en mètres
uniform vec2 uPx;
varying vec2 vUv;
${AO_GLSL_DEPTH}
void main() {
  vec3 p = at(vUv);
  if (p.z < -900.0) { gl_FragColor = vec4(1.0, 1e4, 0.0, 1.0); return; }
  // Normale : le côté le plus proche en profondeur, pour ne pas déborder sur un autre objet.
  vec3 l = p - at(vUv - vec2(uPx.x, 0.0)), r = at(vUv + vec2(uPx.x, 0.0)) - p, d = p - at(vUv - vec2(0.0, uPx.y)), u = at(vUv + vec2(0.0, uPx.y)) - p;
  vec3 n = normalize(cross(abs(l.z) < abs(r.z) ? l : r, abs(d.z) < abs(u.z) ? d : u));
  vec3 v = normalize(-p);
  // De près, un rayon réel ; de loin, assez de pixels pour rester visible.
  float rad = max(uCfg.w, -p.z * uCfg.x * uCfg.z);
  float px = rad / (-p.z * uCfg.x * 2.0);
  float rot = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * uCfg.y, vec2(0.06711056, 0.00583715))));
  float asp = uPx.y / uPx.x, occ = 0.0;
  for (int i = 0; i < 3; i++) {
    float a = (float(i) + rot) * 1.0471975;
    vec2 dir = vec2(cos(a) / asp, sin(a)) * px;
    for (int s = -1; s <= 1; s += 2) {
      float h = 0.0;
      for (int k = 0; k < 3; k++) {
        float t = (float(k) + fract(rot * 7.31 + float(i) * 0.37)) / 3.0;
        vec2 q = vUv + dir * float(s) * (t * t + 0.02);
        if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) continue;
        vec3 e = at(q) - p;
        float m = dot(e, e), len = sqrt(m);
        // Les objets bien en avant ne cachent pas : ils flottent devant, sans toucher.
        h = max(h, (dot(e, n) / max(len, 1e-4) - 0.06) * saturate(1.0 - m / (rad * rad)));
      }
      occ += h;
    }
  }
  gl_FragColor = vec4(saturate(1.0 - occ / 6.0 * 1.55), -p.z, 0.0, 1.0);
}`

const BLUR = /* glsl */ `
precision highp float;
uniform sampler2D tAo;
uniform vec2 uPx;
varying vec2 vUv;
void main() {
  vec2 c = texture2D(tAo, vUv).rg;
  float s = 0.0, w = 0.0;
  for (int y = -1; y <= 2; y++) for (int x = -1; x <= 2; x++) {
    vec2 q = texture2D(tAo, vUv + (vec2(x, y) - 0.5) * uPx).rg;
    float k = max(0.0, 1.0 - abs(q.g - c.g) / (0.02 * c.g + 0.05));
    s += q.r * k; w += k;
  }
  gl_FragColor = vec4(w > 0.0 ? s / w : c.r, c.g, 0.0, 1.0);
}`

export class Contact {
  readonly uniforms = { tAo: { value: null as THREE.Texture | null }, uAoMat: { value: new THREE.Matrix4() }, uAoOn: { value: 0 } }
  private a: THREE.WebGLRenderTarget
  private b: THREE.WebGLRenderTarget
  private scene = new THREE.Scene()
  private cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
  private quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2))
  private gather: THREE.ShaderMaterial
  private blur: THREE.ShaderMaterial

  constructor(private renderer: THREE.WebGLRenderer, depth: THREE.Texture) {
    const o = { type: THREE.HalfFloatType, format: THREE.RGFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter } as const
    this.a = new THREE.WebGLRenderTarget(4, 4, o)
    this.b = new THREE.WebGLRenderTarget(4, 4, o)
    const raw = { vertexShader: VERT, depthTest: false, depthWrite: false }
    const uPx = { value: new THREE.Vector2() }
    this.gather = new THREE.ShaderMaterial({ ...raw, fragmentShader: GATHER, uniforms: { tDepth: { value: depth }, uInv: { value: new THREE.Matrix4() }, uCfg: { value: new THREE.Vector4() }, uPx } })
    this.blur = new THREE.ShaderMaterial({ ...raw, fragmentShader: BLUR, uniforms: { tAo: { value: this.a.texture }, uPx } })
    this.uniforms.tAo.value = this.b.texture
    this.quad.frustumCulled = false
    this.scene.add(this.quad)
  }

  resize(w: number, h: number) {
    const x = Math.ceil(w / 2), y = Math.ceil(h / 2)
    this.a.setSize(x, y)
    this.b.setSize(x, y)
    this.gather.uniforms.uPx.value.set(1 / x, 1 / y)
    this.uniforms.uAoOn.value = 0
  }

  /** proj, viewProj : exactement ceux de l'image dont on lit la profondeur. */
  update(proj: THREE.Matrix4, viewProj: THREE.Matrix4, frame: number) {
    const u = this.gather.uniforms
    u.uInv.value.copy(proj).invert()
    u.uCfg.value.set(1 / proj.elements[5], frame % 64, 0.018, 0.7)
    for (const [m, t] of [[this.gather, this.a], [this.blur, this.b]] as const) {
      this.quad.material = m
      this.renderer.setRenderTarget(t)
      this.renderer.render(this.scene, this.cam)
    }
    this.uniforms.uAoMat.value.copy(viewProj)
    this.uniforms.uAoOn.value = 1
  }
}
