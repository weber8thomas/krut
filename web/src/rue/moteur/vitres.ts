// Vitres : pièce en trompe-l'œil derrière chaque fenêtre, rideaux, stores, verre à peine ondulé.
import * as THREE from 'three/webgpu'
import { eclaire, LumiereCuite, type Eclairage } from './lumiere'
import { tsl, type N } from './tsl'

const { Fn, attribute, cross, dot, float, fract, max, min, mix, normalWorld, positionWorld, cameraPosition, cameraViewMatrix, select, sin, smoothstep, step,
  vec2, vec3, vec4, floor, normalView, positionViewDirection, abs, normalGeometry, modelWorldMatrix } = tsl

interface Pan {
  tri: number[]
  P: THREE.Vector3[]
  n: THREE.Vector3
  u0: number
  u1: number
  y0: number
  y1: number
  d: number
  extra: Record<string, number>
}

const HAUT = new THREE.Vector3(0, 1, 0)
const alea = (x: number) => {
  const s = Math.sin(x * 127.1 + 11.7) * 43758.5453
  return s - Math.floor(s)
}

/** Rassemble les vitres d'un lot en un seul maillage, avec la fenêtre et la pièce de chaque vantail. */
export function assembleVitres(mailles: THREE.Mesh[]): THREE.BufferGeometry {
  const pans: Pan[] = []
  for (const m of mailles) {
    m.updateWorldMatrix(true, false)
    const g = m.geometry, p = g.attributes.position, idx = g.index
    const n = idx ? idx.count : p.count
    const V: THREE.Vector3[] = []
    for (let i = 0; i < p.count; i++) V.push(new THREE.Vector3().fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld))
    // Morceaux reliés par des sommets communs : un par vantail.
    const cle = new Map<string, number>(), rep: number[] = []
    const id = V.map((v) => {
      const k = `${Math.round(v.x * 500)},${Math.round(v.y * 500)},${Math.round(v.z * 500)}`
      let r = cle.get(k)
      if (r === undefined) cle.set(k, (r = rep.length)), rep.push(r)
      return r
    })
    const racine = (i: number): number => (rep[i] === i ? i : (rep[i] = racine(rep[i])))
    const at = (i: number) => (idx ? idx.getX(i) : i)
    for (let i = 0; i < n; i += 3) {
      const a = racine(id[at(i)])
      rep[racine(id[at(i + 1)])] = a
      rep[racine(id[at(i + 2)])] = a
    }
    const flip = m.matrixWorld.determinant() < 0
    const par = new Map<number, Pan>()
    for (let i = 0; i < n; i += 3) {
      const r = racine(id[at(i)])
      let q = par.get(r)
      if (!q) {
        q = { tri: [], P: V, n: new THREE.Vector3(), u0: 1e9, u1: -1e9, y0: 1e9, y1: -1e9, d: 0, extra: { ...m.userData, ...m.parent?.userData } as Record<string, number> }
        par.set(r, q)
      }
      const t = flip ? [at(i), at(i + 2), at(i + 1)] : [at(i), at(i + 1), at(i + 2)]
      q.tri.push(...t)
      q.n.add(V[t[1]].clone().sub(V[t[0]]).cross(V[t[2]].clone().sub(V[t[0]])))
    }
    for (const q of par.values()) {
      q.n.normalize()
      const T = new THREE.Vector3().crossVectors(HAUT, q.n)
      if (T.lengthSq() < 0.01) T.set(1, 0, 0)
      T.normalize()
      for (const i of q.tri) {
        const u = V[i].dot(T), y = V[i].y
        q.u0 = Math.min(q.u0, u)
        q.u1 = Math.max(q.u1, u)
        q.y0 = Math.min(q.y0, y)
        q.y1 = Math.max(q.y1, y)
      }
      q.d = V[q.tri[0]].dot(q.n)
      pans.push(q)
    }
  }
  // Vantaux d'une même fenêtre : même plan, écart d'un montant au plus.
  const f = pans.map((_, i) => i)
  const chef = (i: number): number => (f[i] === i ? i : (f[i] = chef(f[i])))
  const chev = (a0: number, a1: number, b0: number, b1: number) => Math.min(a1, b1) - Math.max(a0, b0)
  for (let i = 0; i < pans.length; i++)
    for (let j = i + 1; j < pans.length; j++) {
      const a = pans[i], b = pans[j]
      if (a.n.dot(b.n) < 0.99 || Math.abs(a.d - b.d) > 0.12) continue
      const u = chev(a.u0, a.u1, b.u0, b.u1), y = chev(a.y0, a.y1, b.y0, b.y1)
      if ((u > -0.24 && y > 0.1) || (y > -0.2 && u > 0.1)) f[chef(j)] = chef(i)
    }
  const cadre = new Map<number, { u0: number; u1: number; y0: number; y1: number; e: Record<string, number> }>()
  pans.forEach((q, i) => {
    const c = chef(i), o = cadre.get(c)
    if (!o) cadre.set(c, { u0: q.u0, u1: q.u1, y0: q.y0, y1: q.y1, e: { ...q.extra } })
    else {
      o.u0 = Math.min(o.u0, q.u0)
      o.u1 = Math.max(o.u1, q.u1)
      o.y0 = Math.min(o.y0, q.y0)
      o.y1 = Math.max(o.y1, q.y1)
    }
  })
  const P: number[] = [], Nn: number[] = [], F: number[] = [], R: number[] = []
  pans.forEach((q, i) => {
    const c = cadre.get(chef(i))!, T = new THREE.Vector3().crossVectors(HAUT, q.n)
    if (T.lengthSq() < 0.01) T.set(1, 0, 0)
    T.normalize()
    const s = c.e.piece ?? alea(c.u0 * 3.7 + c.y0 * 9.1 + q.n.x)
    const a = alea(s * 91.7 + c.u0), b = alea(s * 37.3 + c.y0)
    const rideau = c.e.rideau ?? (a < 0.42 ? 0.55 + 0.45 * alea(s + 3) : a < 0.7 ? 0.15 + 0.3 * alea(s + 5) : 0)
    const store = c.e.store ?? (b < 0.16 ? 0.25 + 0.6 * alea(s + 7) : 0)
    for (const k of q.tri) {
      const v = q.P[k]
      P.push(v.x, v.y, v.z)
      Nn.push(q.n.x, q.n.y, q.n.z)
      F.push(v.dot(T) - c.u0, v.y - c.y0, c.u1 - c.u0, c.y1 - c.y0)
      R.push(Math.round(s * 2048) / 2048, rideau, store, Math.round(alea(i * 1.37 + s) * 2048) / 2048)
    }
  })
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3))
  g.setAttribute('normal', new THREE.Float32BufferAttribute(Nn, 3))
  g.setAttribute('fenetre', new THREE.Float32BufferAttribute(F, 4))
  g.setAttribute('piece', new THREE.Float32BufferAttribute(R, 4))
  return g
}

// Graine arrondie : interpolée, elle varie au dernier bit d'un pixel à l'autre, et le sinus l'amplifierait.
const h1 = (x: N) => fract(sin(floor(x.mul(2048).add(0.5)).div(2048).mul(127.1).add(11.7)).mul(43758.5453))

/** Ondulation du vitrage : pentes en radians le long du mur et de la hauteur. */
const pentes: N = Fn(([p, s]: N[]) => {
  const q = p.add(s.mul(17.3))
  const x = sin(q.x.mul(3.1).add(sin(q.y.mul(2.3)).mul(1.4))).mul(0.0034).add(sin(q.y.mul(6.7).add(q.x.mul(4.9))).mul(0.0014))
  const y = sin(q.y.mul(2.7).add(sin(q.x.mul(3.7)).mul(1.2))).mul(0.003).add(sin(q.x.mul(7.9).sub(q.y.mul(3.3))).mul(0.0012))
  // Chaque vantail a son propre aplomb.
  return vec2(x.add(h1(s).sub(0.5).mul(0.03)), y.add(h1(s.add(4.1)).sub(0.5).mul(0.014)))
})

/** Pièce derrière la vitre. E : lumière du dehors à la fenêtre ; L : lampes allumées (0 à 1). */
const piece: N = Fn(([p, V, F, R, E, L]: N[]) => {
  const w = F.z, h = F.w, s = R.x
  const d = vec3(V.x, V.y, max(V.z, 0.02)).toVar()
  const porte = step(1.95, h)
  const lo = vec3(h1(s.add(1)).mul(1.6).add(0.35).negate(), mix(-0.95, -0.05, porte), 0).toVar()
  const hi = vec3(w.add(h1(s.add(2)).mul(1.6)).add(0.35), h.add(0.32), h1(s.add(3)).mul(2.2).add(3)).toVar()
  const o = vec3(p, 0)
  const pas = select(d.x.greaterThan(0), hi.x, lo.x).sub(p.x).div(select(abs(d.x).lessThan(1e-4), 1e-4, d.x))
  const tx = max(pas, 0), ty = max(select(d.y.greaterThan(0), hi.y, lo.y).sub(p.y).div(select(abs(d.y).lessThan(1e-4), 1e-4, d.y)), 0), tz = hi.z.div(d.z)
  const t = min(tx, ty, tz).toVar(), q = o.add(d.mul(t)).toVar()
  const fond = step(tz, min(tx, ty).add(1e-4)), couche = step(ty, min(tx, tz).add(1e-4)), haut = step(0, d.y)
  // Teintes : mur, sol, plafond.
  const ton = h1(s.add(5)), mur = mix(mix(vec3(0.62, 0.58, 0.5), vec3(0.42, 0.48, 0.5), step(0.6, ton)), vec3(0.55, 0.4, 0.32), step(0.86, ton))
  const sol = mix(vec3(0.24, 0.15, 0.09), vec3(0.2, 0.19, 0.18), step(0.6, h1(s.add(6))))
  const c = mix(mur, mix(sol, vec3(0.72, 0.71, 0.68), haut), couche).toVar()
  // Mur du fond : porte entrouverte ou meuble, cadre.
  const bx = q.x.sub(lo.x).div(hi.x.sub(lo.x)), by = q.y.sub(lo.y)
  const rect = (x: N, y: N, x0: N, x1: N, y0: N, y1: N, e = 0.015) =>
    smoothstep(x0, x0.add(e), x).mul(smoothstep(x1, x1.sub(e), x)).mul(smoothstep(y0, y0.add(e), y)).mul(smoothstep(y1, y1.sub(e), y))
  const px = h1(s.add(8)).mul(0.5).add(0.08)
  const f = (x: number) => float(x)
  c.assign(mix(c, vec3(0.05, 0.045, 0.04), fond.mul(rect(bx, by, px, px.add(0.2), f(0), f(2.04)))))
  const cx = fract(px.add(0.42)).mul(0.7).add(0.05)
  c.assign(mix(c, mix(vec3(0.12, 0.16, 0.22), vec3(0.5, 0.42, 0.3), h1(s.add(9))), fond.mul(rect(bx, by, cx, cx.add(0.16), f(1.35), f(1.95)))))
  // Lumière du jour qui entre : forte près de la baie, vite éteinte.
  const coin = (a: N, lo_: N, hi_: N) => smoothstep(-0.05, 0.7, a.sub(lo_)).mul(smoothstep(-0.05, 0.7, hi_.sub(a))).mul(0.55).add(0.45)
  const jour = w.mul(h).clamp(0.4, 4).mul(0.085).div(q.z.mul(q.z).mul(0.34).add(0.7)).mul(mix(1, 0.7, couche.mul(haut)))
  const amb = coin(q.y, lo.y, hi.y).mul(coin(q.x, lo.x, hi.x))
  const lampe = vec3(1, 0.62, 0.3).mul(L).mul(float(0.55).div(q.sub(vec3(w.mul(0.5), h, hi.z.mul(0.55))).length().add(0.8)))
  const r = c.mul(E.mul(jour).add(lampe)).mul(amb).toVar()
  // Meuble ou plante en silhouette, à mi-pièce.
  const zm = h1(s.add(12)).mul(1.1).add(0.55), qm = o.add(d.mul(zm.div(d.z)))
  const mx = h1(s.add(13)).mul(w), larg = h1(s.add(14)).mul(0.5).add(0.25), hm = h1(s.add(15)).mul(0.75).add(0.1)
  const m = rect(qm.x, qm.y, mx.sub(larg), mx.add(larg), f(-3), hm.mul(select(porte.greaterThan(0.5), 1.2, 1)), 0.05).mul(step(zm, q.z))
  r.assign(mix(r, vec3(0.13, 0.11, 0.095).mul(E).mul(0.16).mul(mix(0.5, 1.3, h1(s.add(16)))), m.mul(0.92)))
  // Rideaux à 14 cm : voilage sur toute la baie si la valeur passe 0,5, sinon deux pans tirés sur les côtés.
  const qr = o.add(d.mul(float(0.14).div(d.z))), ux = qr.x.div(w), voile = step(0.5, R.y)
  const pli = qr.x.mul(mix(34, 21, h1(s.add(20)))).add(sin(qr.x.mul(9).add(s.mul(40))).mul(1.8)).add(sin(qr.y.mul(1.3).add(s.mul(9))).mul(0.5))
  const ombre = sin(pli).mul(0.17).add(sin(pli.mul(2.3).add(1)).mul(0.07)).add(0.8)
  const bord = R.y.mul(0.62).add(sin(qr.y.mul(2.1).add(s.mul(20))).mul(0.015))
  const cote = max(smoothstep(bord.add(0.012), bord, ux), smoothstep(bord.oneMinus().sub(0.012), bord.oneMinus(), ux)).mul(step(0.02, R.y))
  const demi = step(0.72, h1(s.add(21))) // brise-bise : moitié basse seulement
  const plein = mix(1, smoothstep(h.mul(0.56), h.mul(0.545), qr.y), demi)
  const tissu = mix(vec3(0.72, 0.71, 0.68), mix(vec3(0.6, 0.55, 0.46), vec3(0.42, 0.46, 0.5), step(0.6, h1(s.add(22)))), voile.oneMinus())
  const eclat = E.mul(0.5).mul(smoothstep(-0.3, 1.2, qr.y).mul(0.35).add(0.72))
  r.assign(mix(r, tissu.mul(ombre).mul(eclat).add(lampe.mul(0.25)), mix(cote, plein.mul(mix(0.66, 0.93, smoothstep(0.55, 1, R.y))), voile)))
  // Store à lames, tiré du haut.
  const qs = o.add(d.mul(float(0.05).div(d.z))), lame = fract(qs.y.mul(24)), tire = step(0.02, R.z).mul(smoothstep(h.mul(R.z.oneMinus()), h.mul(R.z.oneMinus()).add(0.012), qs.y))
  const store = mix(vec3(0.7, 0.69, 0.66), vec3(0.5, 0.47, 0.42), h1(s.add(30))).mul(smoothstep(0, 0.35, lame).mul(0.55).add(0.4)).mul(E).mul(0.5)
  return mix(r, store, tire)
})

/** Matière des fenêtres : `soir` (0 à 1) allume quelques lampes. */
export function matiereVitre(ecl: Eclairage, soir: N, net: boolean) {
  const m = new THREE.MeshPhysicalNodeMaterial()
  m.color.set(0x000000)
  m.roughness = 0.02
  m.metalness = 0
  m.ior = 3.3 // calé sur les photos : le double vitrage y renvoie près d'un tiers du ciel
  const F: N = attribute('fenetre', 'vec4'), R: N = attribute('piece', 'vec4')
  const Ng = modelWorldMatrix.mul(vec4(normalGeometry, 0)).xyz.normalize()
  const T = cross(vec3(0, 1, 0), Ng).normalize(), B = cross(Ng, T)
  const irr: N = ecl.sondes(positionWorld, normalWorld)
  const pente = pentes(vec2(F.x, F.y), R.w)
  m.normalNode = cameraViewMatrix.mul(vec4(Ng.add(T.mul(pente.x)).add(B.mul(pente.y)).normalize(), 0)).xyz.normalize()
  const V = positionWorld.sub(cameraPosition).normalize()
  const lampes = soir.mul(step(0.84, h1(R.x.add(40)))).mul(0.55)
  const dedans = piece(F.xy, vec3(dot(V, T), dot(V, B), dot(V, Ng).negate()), F, R, irr, lampes)
  // Fresnel du double vitrage : ce qui se reflète ne traverse pas.
  const c = normalView.dot(positionViewDirection).clamp(), fr = c.oneMinus().pow(5).mul(0.71).add(0.29)
  m.emissiveNode = dedans.mul(fr.oneMinus()).mul(vec3(0.9, 0.95, 0.92))
  eclaire(m, new LumiereCuite(ecl, irr, net))
  return m
}

/** Vitres de voiture : teintées, habitacle sombre deviné. */
export function matiereVitreAuto(ecl: Eclairage) {
  const m = new THREE.MeshPhysicalNodeMaterial()
  m.color.set(0x000000)
  m.roughness = 0.02
  m.ior = 1.62
  const irr: N = ecl.sondes(positionWorld, normalWorld)
  const c = normalView.dot(positionViewDirection).clamp()
  // Clarté qui traverse l'habitacle, plus forte vers le haut du vitrage.
  m.emissiveNode = irr.mul(vec3(0.03, 0.034, 0.034)).mul(c)
  eclaire(m, new LumiereCuite(ecl, irr, true))
  return m
}
