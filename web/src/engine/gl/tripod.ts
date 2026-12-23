// Chambre photographique sur trépied, posée là où une photo d'archive a été prise.
import * as THREE from 'three'
import type { Backend, Stage } from './backend'
import { COMMON, FOG, SKY } from './glsl'
import { SHADOW } from './shadows'

let shape: THREE.BufferGeometry | null = null

/** Objectif à l'origine, tourné vers -z, sol à y = -h. */
function geometry() {
  if (shape) return shape
  const pos: number[] = [], nor: number[] = [], col: number[] = []
  const add = (g: THREE.BufferGeometry, m: THREE.Matrix4, c: string) => {
    const q = g.toNonIndexed().applyMatrix4(m), k = new THREE.Color(c)
    pos.push(...q.attributes.position.array)
    nor.push(...q.attributes.normal.array)
    for (let i = 0; i < q.attributes.position.count; i++) col.push(k.r, k.g, k.b)
  }
  const T = (x: number, y: number, z: number) => new THREE.Matrix4().makeTranslation(x, y, z)
  const wood = '#7a4a26', dark = '#241f1c', brass = '#a8803a'
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + Math.PI, top = new THREE.Vector3(Math.sin(a) * 0.07, -0.16, 0.12 + Math.cos(a) * 0.07), foot = new THREE.Vector3(Math.sin(a) * 0.42, -1.62, 0.12 + Math.cos(a) * 0.42)
    const d = foot.clone().sub(top), l = d.length()
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), d.normalize())
    add(new THREE.BoxGeometry(0.045, l, 0.03), new THREE.Matrix4().compose(top.clone().add(foot).multiplyScalar(0.5), q, new THREE.Vector3(1, 1, 1)), wood)
  }
  add(new THREE.BoxGeometry(0.16, 0.03, 0.4), T(0, -0.145, 0.14), wood)
  add(new THREE.BoxGeometry(0.2, 0.2, 0.03), T(0, 0, 0.03), wood)
  for (let i = 0; i < 6; i++) add(new THREE.BoxGeometry(0.17 + i * 0.016, 0.17 + i * 0.016, 0.028), T(0, 0, 0.065 + i * 0.036), dark)
  add(new THREE.BoxGeometry(0.3, 0.3, 0.05), T(0, 0, 0.3), wood)
  add(new THREE.CylinderGeometry(0.045, 0.045, 0.07, 16), new THREE.Matrix4().makeRotationX(Math.PI / 2).setPosition(0, 0, -0.01), brass)
  add(new THREE.CylinderGeometry(0.034, 0.034, 0.004, 16), new THREE.Matrix4().makeRotationX(Math.PI / 2).setPosition(0, 0, -0.046), dark)
  shape = new THREE.BufferGeometry()
  shape.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  shape.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3))
  shape.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
  return shape
}

const LIT = `${COMMON}${SKY}${FOG}${SHADOW}
uniform vec3 uSunDir, uSunColor; varying vec3 vN, vC, vW;
void main() {
  vec3 n = normalize(vN);
  float nl = max(dot(n, uSunDir), 0.0);
  vec3 l = uHorizon * uSky.z * (0.45 + 0.3 * n.y) + uSunColor / PI * nl * (nl > 0.0 ? kShadow(vW, n) : 0.0);
  gl_FragColor = kOutput(kFog(vC * l, cameraPosition, vW), 1.0);
}`
const VERT = 'varying vec3 vN, vC, vW; void main() { vN = mat3(modelMatrix) * normal; vC = color; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }'

const lit = (stage: Stage) => new THREE.ShaderMaterial({ uniforms: stage.uniforms as Record<string, THREE.IUniform>, vertexColors: true, vertexShader: VERT, fragmentShader: LIT })

/** Sol nu autour du quartier : évite le vide au-delà des derniers îlots. */
export function plain(stage: Stage, x: number, y: number, z: number) {
  const g = new THREE.CircleGeometry(4500, 64).rotateX(-Math.PI / 2)
  const n = g.attributes.position.count, c = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) c.set([0.19, 0.185, 0.165], i * 3)
  g.setAttribute('color', new THREE.BufferAttribute(c, 3))
  const m = new THREE.Mesh(g, lit(stage))
  m.position.set(x, y, z)
  return m
}

export function tripod(stage: Stage, backend: Backend) {
  const mat = lit(stage)
  const mesh = new THREE.Mesh(geometry(), mat)
  const shade = new THREE.Mesh(geometry(), backend.caster())
  return { mesh, shade }
}
