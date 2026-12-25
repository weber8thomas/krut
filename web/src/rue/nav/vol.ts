// Trajet entre le ciel et la rue : on passe au-dessus des toits, puis on descend à la verticale d'un endroit dégagé.
import * as THREE from 'three'
import type { Monde } from './monde'

const N = 36

/** La même courbe, parcourue à l'envers. */
export class Rebours extends THREE.Curve<THREE.Vector3> {
  constructor(private c: THREE.Curve<THREE.Vector3>) {
    super()
  }
  override getPoint(t: number, v?: THREE.Vector3) {
    return this.c.getPoint(1 - t, v)
  }
}

export function trajet(monde: Monde, haut: THREE.Vector3, sol: THREE.Vector3): THREE.Curve<THREE.Vector3> | null {
  const lieux = [
    { x: sol.x, z: sol.z },
    ...monde.cases
      .map((c) => ({ x: c.x, z: c.z, d: Math.hypot(c.x - sol.x, c.z - sol.z) - c.aise * 0.5 }))
      .filter((c) => c.d < 9)
      .sort((a, b) => a.d - b.d)
      .filter((_, i) => i % 5 === 0)
      .slice(0, 24),
  ]
  const toit = Math.max(haut.y, monde.boite.max.y + 2)
  for (const l of lieux) {
    // Ciel ouvert au-dessus de ce point ?
    if (!monde.capsuleLibre(new THREE.Vector3(l.x, sol.y, l.z), new THREE.Vector3(l.x, toit, l.z), 0.25)) continue
    for (const h of [toit, toit + 14]) {
      const c = new THREE.CubicBezierCurve3(haut.clone(), new THREE.Vector3(l.x, h, l.z), new THREE.Vector3(l.x, sol.y + (l === lieux[0] ? 6 : 0.4), l.z), sol.clone())
      if (degage(monde, c)) return c
    }
  }
  return null
}

export function degage(monde: Monde, c: THREE.Curve<THREE.Vector3>, r = 0.2): boolean {
  let a = c.getPoint(0)
  for (let i = 1; i <= N; i++) {
    const b = c.getPoint(i / N)
    if (!monde.capsuleLibre(a, b, r)) return false
    a = b
  }
  return true
}
