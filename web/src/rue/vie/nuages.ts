// Ombres de nuages : elles glissent sur la rue et baissent le soleil direct, beaucoup, et les rebonds cuits, un peu.
import * as THREE from 'three/webgpu'
import { tsl, type N } from '../moteur/tsl'

const { mix, sin, smoothstep, uniform, vec2 } = tsl

/** Vitesse au sol, en m/s, dans le plan (x, z). */
const VITESSE = new THREE.Vector2(6.4, -4.8)

export class Nuages {
  private place: N = uniform(new THREE.Vector2())
  /** 0 : aucun nuage. */
  readonly force: N = uniform(1)

  constructor(private soleil: N) {}

  avance(t: number) {
    // Les longueurs d'onde ci-dessous n'ont pas de période commune : pas de retour visible avant des heures.
    this.place.value.copy(VITESSE).multiplyScalar(t)
  }

  /** Épaisseur du nuage entre le soleil et `p`, de -1 à 1, sans détail fin : le bord d'une vraie ombre de nuage est large de dix mètres. */
  private champ(p: N): N {
    const q = p.xz.sub(this.soleil.xz.div(this.soleil.y).mul(p.y)).sub(this.place)
    const u = q.add(vec2(sin(q.y.mul(0.031)), sin(q.x.mul(0.027).add(1.3))).mul(13))
    return sin(u.x.mul(0.0297).add(sin(u.y.mul(0.0171)).mul(1.1))).mul(0.55).add(sin(u.y.mul(0.0383).add(u.x.mul(0.0129)).add(0.8)).mul(0.33)).add(sin(u.x.mul(0.071).sub(u.y.mul(0.053))).mul(0.12))
  }

  /** Part du soleil direct qui arrive en `p`. */
  direct(p: N): N {
    return smoothstep(0.12, 0.5, this.champ(p)).mul(0.9).mul(this.force).oneMinus()
  }

  /** Part de la lumière cuite : le ciel reste, les murs d'en face renvoient moins. */
  rebond(p: N): N {
    return mix(1, 0.7, smoothstep(-0.05, 0.65, this.champ(p)).mul(this.force))
  }
}
