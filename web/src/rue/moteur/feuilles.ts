// Ombre propre du feuillage, calculée au chargement : profondeur dans le houppier par rameau, dans le rameau par sommet.
import * as THREE from 'three/webgpu'

const PAS = 0.5
/** Vers le ciel : tout droit et quatre obliques. */
const RAYONS = [[0, 1, 0], [0.7, 0.7, 0], [-0.7, 0.7, 0], [0, 0.7, 0.7], [0, 0.7, -0.7]]

export interface Touffe {
  g: THREE.BufferGeometry
  M: THREE.Matrix4[]
  /** Compte dans la densité : niveau le plus fin seulement. */
  fin: boolean
}

/** Part de ciel vue par chaque rameau à travers les autres. */
export function ombres(touffes: Touffe[]): Float32Array[] {
  const D = new Map<number, number>(), c = new THREE.Vector3(), e = new THREE.Vector3()
  const cle = (x: number, y: number, z: number) => (Math.floor(x / PAS) + 512) * 1048576 + (Math.floor(y / PAS) + 512) * 1024 + (Math.floor(z / PAS) + 512)
  const lieux = touffes.map(({ g, M, fin }) => {
    g.computeBoundingSphere()
    const s = g.boundingSphere!
    return M.map((m) => {
      c.copy(s.center).applyMatrix4(m)
      const r = s.radius * e.setFromMatrixScale(m).x
      if (fin) {
        // Surface de feuilles répartie sur les cellules que le rameau occupe.
        const n = Math.min(12, Math.max(1, Math.round(r / PAS))), // une seule grande maille lointaine ne doit pas remplir la mémoire
          part = (1.1 * r * r) / ((2 * n - 1) ** 3 * PAS ** 3)
        for (let i = 1 - n; i < n; i++) for (let j = 1 - n; j < n; j++) for (let k = 1 - n; k < n; k++) {
          const q = cle(c.x + i * PAS, c.y + j * PAS, c.z + k * PAS)
          D.set(q, (D.get(q) ?? 0) + part)
        }
      }
      return [c.x, c.y, c.z]
    })
  })
  return lieux.map((L) =>
    Float32Array.from(L, ([x, y, z]) => {
      let v = 0
      for (const [a, b, d] of RAYONS) {
        let t = 0
        for (let i = 1; i < 9; i++) t += D.get(cle(x + a * i * PAS, y + b * i * PAS, z + d * i * PAS)) ?? 0
        v += Math.exp(-0.5 * PAS * t)
      }
      return 0.42 + 0.58 * (v / RAYONS.length) ** 0.8
    }),
  )
}

/** Géométrie du feuillage avec ses deux ombres ; `part` : une valeur par copie, ou rien pour un maillage seul. */
export function ombree(g: THREE.BufferGeometry, part?: Float32Array) {
  const r = new THREE.BufferGeometry(), p = g.attributes.position
  for (const [k, a] of Object.entries(g.attributes)) r.setAttribute(k, a)
  r.setIndex(g.index)
  let creux = g.userData.creux as THREE.BufferAttribute | undefined
  if (!creux) {
    g.computeBoundingSphere()
    const { center, radius } = g.boundingSphere!, v = new THREE.Vector3(), a = new Float32Array(p.count)
    for (let i = 0; i < p.count; i++) {
      const d = v.fromBufferAttribute(p, i).distanceTo(center) / Math.max(radius, 1e-6)
      a[i] = 0.55 + 0.45 * Math.min(1, d * 1.25)
    }
    g.userData.creux = creux = new THREE.BufferAttribute(a, 1)
  }
  r.setAttribute('creux', creux)
  r.setAttribute('ombre', part ? new THREE.InstancedBufferAttribute(part, 1) : new THREE.BufferAttribute(new Float32Array(p.count).fill(0.85), 1))
  r.boundingSphere = g.boundingSphere
  return r
}
