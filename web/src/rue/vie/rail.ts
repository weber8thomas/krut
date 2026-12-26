// Trajets : lignes au sol calculées par pipeline/rue/trajets.py, et vitesse tenue le long du chemin.
import * as THREE from 'three/webgpu'

export class Rail {
  private P: Float32Array
  private n: number
  readonly longueur: number

  /** Points x, y, z à la suite, tous les `pas` mètres. */
  constructor(p: number[], readonly pas: number) {
    this.P = Float32Array.from(p)
    this.n = p.length / 3
    this.longueur = (this.n - 1) * pas
  }

  /** Point à `s` mètres du départ ; la ligne continue tout droit au-delà des bouts. */
  en(s: number, v: THREE.Vector3): THREE.Vector3 {
    const x = s / this.pas, i = Math.min(this.n - 2, Math.max(0, Math.floor(x))) * 3, f = x - i / 3, P = this.P
    return v.set(P[i] + (P[i + 3] - P[i]) * f, P[i + 1] + (P[i + 4] - P[i + 1]) * f, P[i + 2] + (P[i + 5] - P[i + 2]) * f)
  }

  /** Cap dans le plan (radians, depuis +x vers -z), lissé sur `l` mètres. */
  cap(s: number, l: number): number {
    const a = this.en(s - l / 2, A), b = this.en(s + l / 2, B)
    return Math.atan2(-(b.z - a.z), b.x - a.x)
  }
}
const A = new THREE.Vector3(), B = new THREE.Vector3()

/** Heure de passage tous les 25 cm : virages pris à 1,9 m/s² au plus, freinage et reprise doux. */
export class Allure {
  private T: Float32Array
  readonly duree: number

  constructor(private rail: Rail, max: number, lateral = 1.9, freine = 1.5, reprend = 1.1) {
    const n = Math.floor(rail.longueur / rail.pas) + 1, v = new Float32Array(n), d = rail.pas
    for (let i = 0; i < n; i++) {
      const s = i * d, k = Math.abs(ecart(rail.cap(s + 1, 2), rail.cap(s - 1, 2))) / 2
      v[i] = Math.min(max, Math.sqrt(lateral / Math.max(k, 1e-4)))
    }
    for (let i = 1; i < n; i++) v[i] = Math.min(v[i], Math.sqrt(v[i - 1] ** 2 + 2 * reprend * d))
    for (let i = n - 2; i >= 0; i--) v[i] = Math.min(v[i], Math.sqrt(v[i + 1] ** 2 + 2 * freine * d))
    this.T = new Float32Array(n)
    for (let i = 1; i < n; i++) this.T[i] = this.T[i - 1] + (2 * d) / (v[i] + v[i - 1])
    this.duree = this.T[n - 1]
  }

  /** Distance parcourue à l'instant t. */
  place(t: number): number {
    const T = this.T
    let a = 0, b = T.length - 1
    if (t <= 0) return 0
    if (t >= T[b]) return this.rail.longueur
    while (b - a > 1) {
      const m = (a + b) >> 1
      if (T[m] <= t) a = m
      else b = m
    }
    return (a + (t - T[a]) / (T[b] - T[a])) * this.rail.pas
  }
}

/** Écart entre deux angles, de -pi à pi. */
export const ecart = (a: number, b: number) => Math.atan2(Math.sin(a - b), Math.cos(a - b))
