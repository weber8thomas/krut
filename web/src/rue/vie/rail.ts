// Trajets : lignes au sol calculées par pipeline/rue/trajets.py, et vitesse tenue le long du chemin.
import * as THREE from 'three/webgpu'

export class Rail {
  private P: Float32Array
  private n: number
  readonly longueur: number

  /** Points x, y, z et la suite (`k` nombres par point), tous les `pas` mètres. */
  constructor(p: number[], readonly pas: number, private k = 3) {
    this.P = Float32Array.from(p)
    this.n = p.length / k
    this.longueur = (this.n - 1) * pas
  }

  /** Point à `s` mètres du départ ; la ligne continue tout droit au-delà des bouts. */
  en(s: number, v: THREE.Vector3): THREE.Vector3 {
    const x = s / this.pas, k = this.k, i = Math.min(this.n - 2, Math.max(0, Math.floor(x))) * k, f = x - i / k, P = this.P
    return v.set(P[i] + (P[i + k] - P[i]) * f, P[i + 1] + (P[i + k + 1] - P[i + 1]) * f, P[i + 2] + (P[i + k + 2] - P[i + 2]) * f)
  }

  /** Nombre no `c` du point : 3 et 4, place libre à gauche et à droite ; 5, sur la chaussée. */
  lit(s: number, c: number): number {
    const x = Math.min(this.n - 1.001, Math.max(0, s / this.pas)), i = Math.floor(x), a = this.P[i * this.k + c]
    return a + (this.P[(i + 1) * this.k + c] - a) * (x - i)
  }

  /** Cap dans le plan (radians, depuis +x vers -z), lissé sur `l` mètres. */
  cap(s: number, l: number): number {
    const a = this.en(s - l / 2, A), b = this.en(s + l / 2, B)
    return Math.atan2(-(b.z - a.z), b.x - a.x)
  }

  /** Place le long de la ligne du point le plus proche entre `a` et `b`, et sa distance dans `loin`. */
  pres(x: number, z: number, a = 0, b = this.longueur): number {
    let d = Infinity, m = 0
    for (let i = Math.max(0, Math.floor(a / this.pas)), f = Math.min(this.n - 1, Math.ceil(b / this.pas)); i <= f; i++) {
      const u = this.P[i * this.k] - x, v = this.P[i * this.k + 2] - z, q = u * u + v * v
      if (q < d) (d = q), (m = i)
    }
    this.loin = Math.sqrt(d)
    return m * this.pas
  }
  loin = 0
}
const A = new THREE.Vector3(), B = new THREE.Vector3()

/** Vitesse permise tous les 25 cm : virages pris à 1,9 m/s² au plus, freinage doux avant. */
export function allure(rail: Rail, max: number, lateral = 1.9, freine = 1.5): Float32Array {
  const n = Math.floor(rail.longueur / rail.pas) + 1, v = new Float32Array(n), d = rail.pas
  for (let i = 0; i < n; i++) {
    const s = i * d, k = Math.abs(ecart(rail.cap(s + 1, 2), rail.cap(s - 1, 2))) / 2
    v[i] = Math.min(max, Math.sqrt(lateral / Math.max(k, 1e-4)))
  }
  for (let i = n - 2; i >= 0; i--) v[i] = Math.min(v[i], Math.sqrt(v[i + 1] ** 2 + 2 * freine * d))
  return v
}

/** Écart entre deux angles, de -pi à pi. */
export const ecart = (a: number, b: number) => Math.atan2(Math.sin(a - b), Math.cos(a - b))
export const borne = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))
