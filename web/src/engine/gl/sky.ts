// Ciel photographié (Poly Haven, CC0) tourné pour que son soleil tombe sur celui de l'époque.
import * as THREE from 'three'
import type { EpochCode, Tier } from '../types'
import { COMMON, SKY } from './glsl'
import type { Library } from './library'
import type { WorldUniforms } from './surface'

interface SkyMeta {
  file: string
  small: string
  sunU: number
  sunEl: number
  horizon: [number, number, number]
}

let metas: Promise<Record<string, SkyMeta>> | null = null
export const skyBase = new URL('sky/', document.baseURI).href
const loadMetas = () => (metas ??= fetch(skyBase + 'sky.json').then((r) => r.json()))

export function skyUniforms(): WorldUniforms {
  const t = new THREE.DataTexture(new Uint8Array([120, 130, 150, 255]), 1, 1)
  t.needsUpdate = true
  return {
    tSky: { value: t },
    uSky: { value: new THREE.Vector4(0, 0, 1, 0) },
    uHorizon: { value: new THREE.Color(0.8, 0.86, 0.95) },
  }
}

export function skyMesh(world: WorldUniforms) {
  const m = new THREE.Mesh(
    new THREE.BoxGeometry(2, 2, 2),
    new THREE.ShaderMaterial({
      uniforms: world as Record<string, THREE.IUniform>,
      vertexShader: `varying vec3 vD; void main() { vD = position; vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0); gl_Position = p.xyww; }`,
      fragmentShader: `${COMMON}${SKY} varying vec3 vD;
void main() {
  vec3 d = normalize(vD), c = kSky(d);
  // Dans une rue à l'ombre, l'exposition s'ouvre et effacerait les nuages : comme avec un filtre dégradé, le ciel
  // garde sa clarté de plein jour, et rejoint celle de la scène à l'horizon.
  // L'image du ciel est mesurée ; à l'affichage elle virait au bleu nuit. Clarté et pâleur calées sur les photos de rue de 2026.
  if (uRaw < 0.5) {
    float k = smoothstep(0.0, 0.22, d.y);
    c *= mix(1.0, 1.7 * min(1.0, 0.7 / uEv), k);
    c = mix(c, vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), 0.22 * k);
  }
  gl_FragColor = kOutput(c, 0.0);
}`,
      side: THREE.BackSide,
      depthWrite: false,
    }),
  )
  // Alpha nul : la mesure d'exposition ignore le ciel.
  m.frustumCulled = false
  m.renderOrder = 1000
  return m
}

/** Charge l'image du ciel et règle les uniformes. */
export async function loadSky(code: EpochCode, sunAz: number, strength: number, world: WorldUniforms, lib: Library, tier: Tier) {
  // Un seul ciel pour l'instant ; une époque peut recevoir le sien dans sky.json.
  const all = await loadMetas(), meta = all[code] ?? all['2026']
  if (!meta) return
  const t = await lib.image(skyBase + (tier === 'low' ? meta.small : meta.file), false, false)
  t.wrapS = THREE.RepeatWrapping
  ;(world.tSky as { value: THREE.Texture }).value = t
  ;(world.uSky.value as THREE.Vector4).set(sunAz / 360, meta.sunU, strength, 1)
  ;(world.uHorizon.value as THREE.Color).fromArray(meta.horizon)
}

/** Reflets du ciel seul, avec un sol moyen sous l'horizon. */
export function skyEnvironment(pmrem: THREE.PMREMGenerator, world: WorldUniforms, ground: THREE.Color) {
  const s = new THREE.Scene()
  const raw = { ...world, uRaw: { value: 1 } }
  s.add(skyMesh(raw))
  const g = new THREE.Mesh(new THREE.CircleGeometry(60, 24).rotateX(-Math.PI / 2).translate(0, -4, 0), new THREE.MeshBasicMaterial({ color: ground }))
  s.add(g)
  const rt = pmrem.fromScene(s, 0, 0.1, 100)
  g.geometry.dispose()
  ;(g.material as THREE.Material).dispose()
  return rt
}
