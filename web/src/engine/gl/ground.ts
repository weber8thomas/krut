// Sol nu autour des îlots modélisés. Il se perd dans la brume à mesure qu'on s'en éloigne : pas de plan gris,
// pas de bord, et l'horizon rejoint le ciel. Dès qu'un îlot de fond arrive, la brume recule d'autant.
import * as THREE from 'three'
import type { Stage } from './backend'
import { COMMON, FOG, SKY } from './glsl'
import { SHADOW } from './shadows'

const N = 128, REACH = 700

const FRAG = /* glsl */ `${COMMON}${SKY}${FOG}${SHADOW}
uniform vec3 uSunDir, uSunColor;
uniform float uFill;
uniform sampler2D tNoise, tNear;
uniform vec4 uNear; // coin x, coin z, 1 / largeur, 1 / profondeur
varying vec3 vW;
void main() {
  float d = texture2D(tNear, clamp((vW.xz - uNear.xy) * uNear.zw, 0.002, 0.998)).r * ${REACH.toFixed(1)};
  vec3 n1 = texture2D(tNoise, vW.xz * 0.0031).rgb, n2 = texture2D(tNoise, vW.zx * 0.019).rgb;
  // Teinte moyenne du pavé, sans aucune forme inventée.
  vec3 c = vec3(0.235, 0.228, 0.215) * (0.9 + 0.12 * n1.r + 0.08 * n2.g);
  float s = d < 140.0 ? kShadow(vW, vec3(0.0, 1.0, 0.0)) : 1.0;
  c *= vec3(uSky.z * uFill * 0.95) + uSunColor / PI * uSunDir.y * s;
  // À l'horizon, la couleur du ciel ; vue d'en haut, une brume éclairée par le soleil.
  float down = clamp(normalize(cameraPosition - vW).y * 1.6, 0.0, 1.0);
  vec3 haze = mix(uHorizon, vec3(dot(uHorizon, vec3(0.333))), 0.6 * down) * uSky.z * (1.0 + 0.9 * down);
  c = kFog(c, cameraPosition, vW);
  float k = smoothstep(4.0, 150.0, d + (n1.b - 0.5) * 24.0) * step(uRaw, 0.5);
  c = mix(c, haze, k);
  // Alpha nul : comme le ciel, le sol nu ne compte pas dans la mesure de lumière.
  gl_FragColor = kOutput(c, uRaw > 0.5 ? 1.0 : 0.0);
}`
const VERT = 'varying vec3 vW; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }'

/** boxes : emprise des îlots, connue dès l'index, avant même leur chargement. */
export function ground(stage: Stage, boxes: THREE.Box3[]) {
  const all = new THREE.Box3()
  for (const b of boxes) all.union(b)
  const c = all.getCenter(new THREE.Vector3()), s = all.getSize(new THREE.Vector3())
  const w = s.x + REACH * 2, h = s.z + REACH * 2, x0 = c.x - w / 2, z0 = c.z - h / 2
  // Distance au plus proche îlot, en petite image : lue en un point, quel que soit le nombre d'îlots.
  const d = new Uint8Array(N * N)
  for (let j = 0; j < N; j++)
    for (let i = 0; i < N; i++) {
      const x = x0 + ((i + 0.5) / N) * w, z = z0 + ((j + 0.5) / N) * h
      let m = REACH
      for (const b of boxes) m = Math.min(m, Math.hypot(Math.max(b.min.x - x, 0, x - b.max.x), Math.max(b.min.z - z, 0, z - b.max.z)))
      d[j * N + i] = Math.round((m / REACH) * 255)
    }
  const t = new THREE.DataTexture(d, N, N, THREE.RedFormat)
  t.minFilter = t.magFilter = THREE.LinearFilter
  t.needsUpdate = true
  const mat = new THREE.ShaderMaterial({
    uniforms: { ...(stage.uniforms as Record<string, THREE.IUniform>), tNear: { value: t }, uNear: { value: new THREE.Vector4(x0, z0, 1 / w, 1 / h) } },
    vertexShader: VERT,
    fragmentShader: FRAG,
  })
  const m = new THREE.Mesh(new THREE.CircleGeometry(6000, 64).rotateX(-Math.PI / 2), mat)
  m.position.set(c.x, all.min.y - 0.6, c.z)
  return m
}
