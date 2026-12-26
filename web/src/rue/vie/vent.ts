// Vent : un seul champ pour le bois, les feuilles et leurs ombres. Les rafales traversent la rue, le pied des arbres ne bouge pas.
import * as THREE from 'three/webgpu'
import { tsl, type N } from '../moteur/tsl'

const { Fn, cameraViewMatrix, mrt, modelWorldMatrix, modelWorldMatrixInverse, positionGeometry, positionLocal, positionWorld, sin, smoothstep, uniform, varyingProperty, vec3, vec4, velocity } = tsl

/** Sens du vent dans le plan (x, z) : du sud-ouest, le plus fréquent à Strasbourg. */
const SENS = new THREE.Vector2(0.8, -0.6)
/** Déplacement entre l'image d'avant et celle-ci, calculé par sommet : sans lui le lissage dans le temps laisse des traînées. */
const ecart: N = varyingProperty('vec3', 'vEcartVent')

/** Vitesse à l'écran d'un point du monde qui vient d'avancer de `d`. */
export function vitesse(d: N = vec3(0)): N {
  const v = velocity, q = vec4(positionWorld, 1), r = vec4(positionWorld.sub(d), 1)
  const A = v.currentProjectionMatrix.mul(cameraViewMatrix).mul(q), B = v.previousProjectionMatrix.mul(v.previousCameraViewMatrix).mul(r)
  // `velocity` cité à zéro : three ne met à jour les matrices d'avant que s'il sert.
  return velocity.mul(0).add(A.xy.div(A.w).sub(B.xy.div(B.w)))
}

export class Vent {
  readonly t: N = uniform(0)
  private avant: N = uniform(0)
  /** 0 : air immobile. */
  readonly force: N = uniform(1)

  avance(t: number) {
    // Après une pause, pas de saut d'une image à l'autre.
    this.avant.value = Math.abs(t - this.t.value) < 0.2 ? this.t.value : t
    this.t.value = t
  }

  /** Force de la rafale en un lieu, de 0,2 à 1 : des fronts larges de 20 à 45 m avancent à 5 m/s. */
  private rafale(s: N, c: N, t: N): N {
    const a = sin(s.mul(0.23).sub(t.mul(1.15)).add(sin(c.mul(0.11).add(t.mul(0.17))).mul(1.4)))
    const b = sin(s.mul(0.137).sub(t.mul(0.69)).add(sin(c.mul(0.071).sub(t.mul(0.11))).mul(1.9)).add(2.1))
    return smoothstep(-0.75, 1.15, a.mul(0.6).add(b.mul(0.65))).mul(0.8).add(0.2)
  }

  /** Mouvement des branches en un point du monde. */
  private champ(p: N, t: N): N {
    const s = p.x.mul(SENS.x).add(p.z.mul(SENS.y)), c = p.z.mul(SENS.x).sub(p.x.mul(SENS.y))
    const h = p.y.sub(4).div(11).clamp(0, 1.7), amp = h.mul(h).mul(0.2), r = this.rafale(s, c, t)
    const long = r.mul(sin(t.mul(1.7).add(s.mul(0.31)).add(c.mul(0.23))).mul(0.42).add(0.5)).mul(amp)
    const travers = r.mul(sin(t.mul(2.23).add(c.mul(0.43)).add(s.mul(0.19)))).mul(amp).mul(0.36)
    return vec3(long.mul(SENS.x).sub(travers.mul(SENS.y)), sin(t.mul(2.6).add(s.mul(0.7)).add(c.mul(0.5))).mul(r).mul(amp).mul(0.22), long.mul(SENS.y).add(travers.mul(SENS.x)))
  }

  /** Rameau qui plie, feuille qui tremble : s'ajoute au mouvement des branches. `g` : hauteur dans le rameau (m). */
  private fremit(p: N, g: N, t: N): N {
    const s = p.x.mul(SENS.x).add(p.z.mul(SENS.y)), c = p.z.mul(SENS.x).sub(p.x.mul(SENS.y)), r = this.rafale(s, c, t)
    const b = g.clamp(0, 1).mul(g.clamp(0, 1)).mul(r), a = t.mul(4.1).add(p.x.mul(1.9)).add(p.y.mul(1.3)), e = t.mul(3.3).add(p.z.mul(2.1)).sub(p.y.mul(1.7))
    const plie = vec3(sin(a).mul(0.05).add(0.03), sin(e.add(a)).mul(0.03), sin(e).mul(0.045).sub(0.02)).mul(b)
    const f = r.mul(0.005).add(0.001)
    return plie.add(vec3(sin(t.mul(9.7).add(p.x.mul(19)).add(p.y.mul(13))), sin(t.mul(11.3).add(p.z.mul(23)).add(p.x.mul(11))), sin(t.mul(8.9).add(p.y.mul(17)).add(p.z.mul(15)))).mul(f))
  }

  /** Déplacement pour les ombres du feuillage tombées en `p` : celui des feuilles, plus haut vers le soleil. */
  ombre(p: N, soleil: N): N {
    const q = p.add(soleil.mul(9)), t = this.t
    return this.champ(q, t).add(vec3(sin(t.mul(4.1).add(p.x.mul(2.3)).add(p.z.mul(1.1))), 0, sin(t.mul(3.4).add(p.z.mul(2.7)).sub(p.x.mul(1.3)))).mul(0.018)).mul(this.force)
  }

  /** Branche une matière. L'ombre reste au repos : elle est calculée une fois, puis lue décalée. */
  anime(m: THREE.NodeMaterial, feuille: boolean) {
    const d = (p: N, t: N) => (feuille ? this.champ(p, t).add(this.fremit(p, positionGeometry.y, t)) : this.champ(p, t)).mul(this.force)
    m.positionNode = Fn(() => {
      const p = modelWorldMatrix.mul(vec4(positionLocal, 1)).xyz.toVar(), a = d(p, this.t).toVar()
      ecart.assign(a.sub(d(p, this.avant)))
      return positionLocal.add(modelWorldMatrixInverse.mul(vec4(a, 0)).xyz)
    })()
    ;(m as N).castShadowPositionNode = positionLocal
    m.mrtNode = mrt({ velocity: vitesse(ecart) })
  }
}
