// Ombre de contact : le sol cuit ne sait pas qu'une voiture ou un passant est là. Le ciel caché s'assombrit dessous.
import * as THREE from 'three/webgpu'
import { tsl, type N } from '../moteur/tsl'
import { vitesse } from './vent'

const { max, min, mrt, select, uv, vec2, vec3, velocity } = tsl

/** Tache posée au sol sous un objet de `l` sur `w` mètres : pleine dessous, encore à moitié au bord, nulle à `bord` mètres. */
export function tache(l: number, w: number, bord: number, force: number): THREE.Mesh {
  const L = l + 2 * bord, W = w + 2 * bord, dedans = Math.min(bord / 2, w / 3)
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false })
  // Distance au bord de l'objet, d'après la place dans le carreau.
  const p: N = uv().sub(0.5).mul(vec2(L, W)).abs(), qx = p.x.sub(l / 2 - dedans), qy = p.y.sub(w / 2 - dedans)
  const d = vec2(max(qx, 0), max(qy, 0)).length().sub(dedans).add(min(max(qx, qy), 0))
  const a: N = d.negate().add(bord).div(bord + dedans).clamp(0, 1)
  m.colorNode = vec3(0)
  m.opacityNode = a.mul(a).mul(a.mul(-2).add(3)).mul(force)
  m.polygonOffset = true
  m.polygonOffsetFactor = m.polygonOffsetUnits = -3
  // L'ombre avance avec l'objet : le lissage dans le temps la suit, sauf sur les bords presque clairs, où le sol garde sa netteté.
  m.mrtNode = mrt({ velocity: select(a.greaterThan(0.3), velocity, vitesse()) })
  m.fog = false
  m.name = 'contact'
  const x = new THREE.Mesh(new THREE.PlaneGeometry(L, W).rotateX(-Math.PI / 2), m)
  x.position.y = 0.02
  x.renderOrder = 1
  return x
}
