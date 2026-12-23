// Ombres du soleil : quatre cascades mises en cache. Le décor est fixe, on ne redessine une cascade
// que si la caméra s'éloigne de son centre ou si un îlot change.
import * as THREE from 'three'
import type { Tier } from '../types'

export const CASCADES = 4

export const SHADOW = /* glsl */ `
uniform highp sampler2D tShadow;
uniform mat4 uShMat[${CASCADES}];
uniform vec4 uShInfo[${CASCADES}]; // texel en mètres, profondeur en mètres, coin de la case dans l'atlas
uniform vec4 uShCfg; // actif, taille d'une case en texels, demi-angle du soleil, nombre de lectures

float kShTap(vec2 uv, float z) { return step(z, textureLod(tShadow, uv, 0.0).r); }

float kShadow(vec3 w, vec3 n) {
  if (uShCfg.x < 0.5) return 1.0;
  float rot = kIgn(gl_FragCoord.xy);
  for (int i = 0; i < ${CASCADES}; i++) {
    vec4 inf = uShInfo[i];
    if (inf.x <= 0.0) continue;
    vec3 c = (uShMat[i] * vec4(w + n * inf.x * 1.6, 1.0)).xyz;
    float edge = max(abs(c.x - 0.5), abs(c.y - 0.5));
    // Passage d'une cascade à la suivante en pointillé, moyenné par l'accumulation.
    if (edge > 0.485 - 0.045 * rot * (i < ${CASCADES - 1} ? 1.0 : 0.0)) continue;
    if (c.z >= 1.0) return 1.0;
    float cell = uShCfg.y;
    vec2 lo = inf.zw + 1.5 / cell * 0.5, hi = inf.zw + 0.5 - 1.5 / cell * 0.5;
    vec2 base = inf.zw + c.xy * 0.5;
    float px = 0.5 / cell; // un texel dans l'atlas
    float z = c.z - (0.4 * inf.x + 0.004) / inf.y;
    int taps = int(uShCfg.w);
    if (taps < 6) {
      // Quatre voisins et interpolation : net et sans bruit.
      vec2 t = base / px - 0.5, f = fract(t);
      t = (floor(t) + 0.5) * px;
      float a = kShTap(t, z), b = kShTap(t + vec2(px, 0.0), z), d = kShTap(t + vec2(0.0, px), z), e = kShTap(t + vec2(px), z);
      return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
    }
    // Pénombre réelle : sa largeur suit la distance entre le point et ce qui le cache.
    float phi = rot * 6.2831853, sum = 0.0, cnt = 0.0;
    float search = clamp(uShCfg.z * 30.0 / inf.x, 1.5, 14.0);
    for (int k = 0; k < 6; k++) {
      float r = sqrt((float(k) + 0.5) / 6.0) * search, th = float(k) * 2.3999632 + phi;
      float d = textureLod(tShadow, clamp(base + vec2(cos(th), sin(th)) * r * px, lo, hi), 0.0).r;
      if (d < z) { sum += d; cnt += 1.0; }
    }
    if (cnt < 0.5) return 1.0;
    float gap = max((z - sum / cnt) * inf.y, 0.0);
    float rad = clamp(uShCfg.z * gap / inf.x, 1.5, 14.0);
    float lit = 0.0;
    for (int k = 0; k < taps; k++) {
      float r = sqrt((float(k) + 0.5) / float(taps)) * rad, th = float(k) * 2.3999632 + phi + 1.0;
      lit += kShTap(clamp(base + vec2(cos(th), sin(th)) * r * px, lo, hi), z);
    }
    return lit / float(taps);
  }
  return 1.0;
}
`

interface Cascade {
  center: THREE.Vector3
  radius: number
  dirty: boolean
  valid: boolean
}

const UP = new THREE.Vector3(0, 1, 0)

export class SunShadows {
  readonly uniforms
  private target: THREE.WebGLRenderTarget
  private cam = new THREE.OrthographicCamera()
  private cascades: Cascade[] = []
  private size: number
  private sun = new THREE.Vector3(0, 1, 0)
  private basis = new THREE.Matrix4()
  /** Nombre de cascades redessinées, pour les mesures. */
  drawn = 0

  constructor(tier: Tier) {
    this.size = tier === 'high' ? 2048 : tier === 'mid' ? 1536 : 1024
    this.target = new THREE.WebGLRenderTarget(this.size * 2, this.size * 2, { format: THREE.RedFormat, depthBuffer: true, stencilBuffer: false, generateMipmaps: false })
    const d = new THREE.DepthTexture(this.size * 2, this.size * 2, THREE.UnsignedIntType)
    d.minFilter = d.magFilter = THREE.NearestFilter
    this.target.depthTexture = d
    for (let i = 0; i < CASCADES; i++) this.cascades.push({ center: new THREE.Vector3(1e9, 0, 0), radius: 0, dirty: true, valid: false })
    this.uniforms = {
      tShadow: { value: d },
      uShMat: { value: Array.from({ length: CASCADES }, () => new THREE.Matrix4()) },
      uShInfo: { value: Array.from({ length: CASCADES }, () => new THREE.Vector4()) },
      uShCfg: { value: new THREE.Vector4(0, this.size, 0.0055, tier === 'high' ? 10 : tier === 'mid' ? 8 : 4) },
    }
  }

  setSun(dir: THREE.Vector3, angle: number) {
    this.sun.copy(dir)
    this.basis.lookAt(this.sun, new THREE.Vector3(), UP)
    this.uniforms.uShCfg.value.z = angle
    this.invalidate()
  }

  invalidate(box?: THREE.Box3) {
    const c = new THREE.Vector3()
    for (const k of this.cascades) {
      if (!k.valid || !box) k.dirty = true
      else {
        // L'ombre portée d'un îlot dépasse sa boîte : marge large du côté opposé au soleil.
        box.getCenter(c)
        const r = box.getSize(new THREE.Vector3()).length() / 2 + 40 / Math.max(this.sun.y, 0.25)
        if (c.distanceTo(k.center) < k.radius * 1.5 + r) k.dirty = true
      }
    }
  }

  /** Renvoie vrai si une ombre a changé. */
  update(renderer: THREE.WebGLRenderer, casters: THREE.Scene, focus: THREE.Vector3, reach: number, budget: number): boolean {
    const base = 2 ** Math.round(Math.log2(Math.max(reach, 8))) // rayon par paliers : pas de redessin pendant un zoom lent
    let changed = false
    let left = budget
    for (let i = 0; i < CASCADES; i++) {
      const k = this.cascades[i]
      const radius = Math.min(base * 3.6 ** i, 1400)
      if (i > 0 && this.cascades[i - 1].radius >= 1400) {
        this.uniforms.uShInfo.value[i].x = 0
        k.valid = false
        continue
      }
      const moved = k.center.distanceTo(focus) > radius * 0.22 || Math.abs(k.radius - radius) > 1e-3
      if (!(moved || k.dirty || !k.valid) || left <= 0) continue
      left--
      this.draw(renderer, casters, i, focus, radius)
      changed = true
    }
    this.uniforms.uShCfg.value.x = 1
    return changed
  }

  private draw(renderer: THREE.WebGLRenderer, casters: THREE.Scene, i: number, focus: THREE.Vector3, radius: number) {
    const k = this.cascades[i]
    const n = this.size
    const texel = (2 * radius) / n
    // Centre calé sur la grille des texels : les bords d'ombre ne tremblent pas.
    const inv = this.basis.clone().invert()
    const c = focus.clone().applyMatrix4(inv)
    c.x = Math.round(c.x / texel) * texel
    c.y = Math.round(c.y / texel) * texel
    c.applyMatrix4(this.basis)
    const toSun = 420 + radius
    const depth = toSun + radius + 60
    const cam = this.cam
    cam.left = cam.bottom = -radius
    cam.right = cam.top = radius
    cam.near = 0
    cam.far = depth
    cam.position.copy(c).addScaledVector(this.sun, toSun)
    cam.quaternion.setFromRotationMatrix(this.basis)
    cam.updateMatrixWorld(true)
    cam.updateProjectionMatrix()
    const cx = i % 2, cy = i >> 1
    this.target.viewport.set(cx * n, cy * n, n, n)
    this.target.scissor.set(cx * n, cy * n, n, n)
    this.target.scissorTest = true
    renderer.setRenderTarget(this.target)
    renderer.clear(true, true, false)
    renderer.render(casters, cam)
    renderer.setRenderTarget(null)
    this.uniforms.uShMat.value[i]
      .set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1)
      .multiply(cam.projectionMatrix)
      .multiply(cam.matrixWorldInverse)
    this.uniforms.uShInfo.value[i].set(texel, depth, cx * 0.5, cy * 0.5)
    k.center.copy(focus)
    k.radius = radius
    k.dirty = false
    k.valid = true
    this.drawn++
  }

  dispose() {
    this.target.depthTexture?.dispose()
    this.target.dispose()
  }
}

/** Matières des objets qui portent ombre : seule la profondeur compte. */
export function casterMaterials() {
  const solid = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2 })
  return { solid }
}

/** Ombre d'un feuillage : découpée par la transparence de la texture. */
export function leafCaster(albedo: { value: THREE.Texture }, invSize: THREE.Vector4) {
  return new THREE.ShaderMaterial({
    uniforms: { tAlbedo: albedo, uMat: { value: invSize } },
    vertexShader: 'uniform vec4 uMat; varying vec2 vU; void main() { vU = vec2(uv.x, -uv.y) * uMat.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D tAlbedo; varying vec2 vU; void main() { if (texture2D(tAlbedo, vU).a < 0.45) discard; gl_FragColor = vec4(1.0); }',
    side: THREE.DoubleSide,
    colorWrite: false,
  })
}
