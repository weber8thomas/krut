// Collisions de la rue : capsule contre les triangles, sol suivi par rayon, grille des points où l'on peut se tenir.
import * as THREE from 'three'
import { MeshBVH } from 'three-mesh-bvh'

export const OEIL = 1.65
export const RAYON = 0.3
/** Hauteur franchie sans s'arrêter : trottoirs, marches. */
export const MARCHE = 0.32
const HAUT = 1.72
/** Plus haut rebord que l'on descend. Sans aucun sol dessous (trou du maillage), on garde sa hauteur. */
const VIDE = 0.75
const PAS_MAX = 0.1
const MAILLE = 0.4

export interface Pied {
  x: number
  y: number
  z: number
}

export interface Case extends Pied {
  /** Distance au premier obstacle, en mètres. */
  aise: number
  voisins: Case[]
}

export class Monde {
  readonly bvh: MeshBVH
  readonly boite = new THREE.Box3()
  /** Points libres reliés au départ, remplis peu à peu par `prepare`. */
  readonly cases: Case[] = []
  private index = new Map<string, Case>()
  private file: Case[] = []
  grilleFinie = false
  /** Le dernier sol lu par `sol` penche de plus de 44 degrés. */
  private raide = false

  constructor(
    racine: THREE.Object3D,
    readonly contour: [number, number][],
    depart: Pied,
  ) {
    this.bvh = new MeshBVH(fusion(racine))
    this.bvh.geometry.computeBoundingBox()
    this.boite.copy(this.bvh.geometry.boundingBox!)
    this.amorce(depart)
  }

  // --- Mesures ---

  /** Premier triangle touché entre deux points, ou null. */
  rayon(a: THREE.Vector3, b: THREE.Vector3): THREE.Vector3 | null {
    const d = b.clone().sub(a), l = d.length()
    return this.bvh.raycastFirst(new THREE.Ray(a, d.normalize()), THREE.DoubleSide, 0, l)?.point ?? null
  }

  /** Hauteur du sol sous un point, à partir de `haut` ; les faces verticales sont ignorées. */
  sol(x: number, haut: number, z: number, fond = 4): number | null {
    let y = haut
    for (let i = 0; i < 6; i++) {
      const reste = fond - (haut - y)
      if (reste <= 0) return null
      const h = this.bvh.raycastFirst(rayonBas.set(_o.set(x, y, z), BAS), THREE.DoubleSide, 0, reste)
      if (!h) return null
      const ny = Math.abs(h.face!.normal.y)
      if (ny > 0.5) {
        this.raide = ny < 0.72
        return h.point.y
      }
      y = h.point.y - 0.01
    }
    return null
  }

  /** Aucun triangle à moins de r du segment ab. */
  capsuleLibre(a: THREE.Vector3, b: THREE.Vector3, r: number): boolean {
    seg.start.copy(a)
    seg.end.copy(b)
    boiteSeg.setFromPoints([a, b]).expandByScalar(r)
    return !this.bvh.shapecast({
      intersectsBounds: (box) => box.intersectsBox(boiteSeg),
      intersectsTriangle: (t) => t.closestPointToSegment(seg, p1, p2) < r,
    })
  }

  /** Le corps tient-il debout ici, les pieds à y ? */
  libre(x: number, y: number, z: number, r = RAYON - 0.01): boolean {
    return this.capsuleLibre(_a.set(x, y + MARCHE + r, z), _b.set(x, y + HAUT - r, z), r)
  }

  /** Distance signée au bord de la zone de marche (positive dedans) et point le plus proche. */
  bord(x: number, z: number): { d: number; x: number; z: number } {
    const c = this.contour
    if (c.length < 3) return { d: 1e3, x, z }
    let best = Infinity, bx = x, bz = z, dedans = false
    for (let i = 0, j = c.length - 1; i < c.length; j = i++) {
      const [ax, az] = c[j], [cx, cz] = c[i]
      if (az > z !== cz > z && x < ((cx - ax) * (z - az)) / (cz - az) + ax) dedans = !dedans
      const ex = cx - ax, ez = cz - az
      const t = Math.min(1, Math.max(0, ((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez || 1)))
      const px = ax + ex * t, pz = az + ez * t, d = Math.hypot(x - px, z - pz)
      if (d < best) (best = d), (bx = px), (bz = pz)
    }
    return { d: dedans ? best : -best, x: bx, z: bz }
  }

  // --- Marche ---

  /** Déplace les pieds : glisse le long des murs, monte les marches, reste dans la zone. Rend la distance parcourue. */
  avance(p: Pied, dx: number, dz: number): number {
    const l = Math.hypot(dx, dz)
    if (l < 1e-6) return 0
    const n = Math.ceil(l / PAS_MAX), x0 = p.x, z0 = p.z
    for (let i = 0; i < n; i++) {
      const ux = dx / n, uz = dz / n
      if (this.unPas(p, ux, uz)) continue
      // Coin serré : on essaie de s'échapper de biais.
      let ok = false
      for (const a of [0.7, -0.7, 1.3, -1.3]) {
        const c = Math.cos(a), s = Math.sin(a)
        if ((ok = this.unPas(p, (ux * c - uz * s) * c, (ux * s + uz * c) * c))) break
      }
      if (!ok) break
    }
    return Math.hypot(p.x - x0, p.z - z0)
  }

  private unPas(p: Pied, dx: number, dz: number): boolean {
    // Bord de zone : la vitesse vers l'extérieur s'éteint sur les 40 derniers centimètres.
    const b = this.bord(p.x, p.z)
    if (b.d < 0.4 && b.d > 1e-4) {
      const nx = (b.x - p.x) / b.d, nz = (b.z - p.z) / b.d, v = dx * nx + dz * nz
      if (v > 0) {
        const k = v * (1 - b.d / 0.4)
        dx -= nx * k
        dz -= nz * k
      }
    }
    const q = { x: p.x + dx, y: p.y, z: p.z + dz }
    const e = this.bord(q.x, q.z)
    if (e.d < Math.min(0, b.d) - 1e-4) {
      if (b.d < -0.05) return false // déjà dehors (vue imposée) : on ne s'éloigne pas davantage
      q.x = e.x
      q.z = e.z
    }
    // Pousser peut changer le sol sous les pieds, et le sol la poussée : quelques allers-retours suffisent.
    for (let k = 0; ; k++) {
      if (!this.repousse(q)) return false
      const s = this.sol(q.x, p.y + MARCHE, q.z, MARCHE + 4)
      if (s === null || Math.abs(s - q.y) < 1e-4) break
      if (k > 3) return false
      // Talus : on ne le gravit que s'il mène aussitôt à un replat, comme une bordure ; jamais de proche en proche.
      if (s > p.y + 0.01 && this.raide) {
        const l = Math.hypot(dx, dz) || 1, h = this.sol(q.x + (dx / l) * 0.25, p.y + MARCHE, q.z + (dz / l) * 0.25, MARCHE)
        if (h === null || this.raide || h < p.y + 0.01) return false
      }
      if (s < p.y) {
        // Trop haut pour descendre à pied : on s'arrête au bord (sauf si l'on y est déjà).
        if (p.y - s > VIDE && p.y - (this.sol(p.x, p.y + MARCHE, p.z, MARCHE + 4) ?? s) <= VIDE) return false
        // Le corps déborde encore de la marche : le pied tient sur le rebord.
        if (!this.libre(q.x, s, q.z)) {
          if (q.y === p.y) break
          return false
        }
      }
      q.y = s
    }
    // Un obstacle à cheval sur le bord peut pousser dehors, petit à petit : jamais plus loin qu'on n'est.
    if (this.bord(q.x, q.z).d < Math.min(-0.02, b.d)) return false
    p.x = q.x
    p.y = q.y
    p.z = q.z
    return true
  }

  /** Écarte le corps des obstacles, à l'horizontale, le plus enfoncé d'abord. Faux s'il reste pris. */
  private repousse(q: Pied): boolean {
    for (let k = 0; k < 8; k++) {
      seg.start.set(q.x, q.y + MARCHE + RAYON, q.z)
      seg.end.set(q.x, q.y + HAUT - RAYON, q.z)
      boiteSeg.setFromPoints([seg.start, seg.end]).expandByScalar(RAYON)
      let pire = 1e-3, px = 0, pz = 0
      this.bvh.shapecast({
        intersectsBounds: (box) => box.intersectsBox(boiteSeg),
        intersectsTriangle: (t) => {
          const d = t.closestPointToSegment(seg, p1, p2)
          if (d >= RAYON) return false
          const hx = p2.x - p1.x, hz = p2.z - p1.z, h = Math.hypot(hx, hz), dy = p2.y - p1.y
          const manque = Math.sqrt(Math.max(0, RAYON * RAYON - dy * dy)) - h
          if (manque <= pire) return false
          if (h > 1e-5) (px = hx / h), (pz = hz / h)
          else {
            t.getNormal(p1)
            const m = Math.hypot(p1.x, p1.z)
            if (m < 1e-3) return false
            px = p1.x / m
            pz = p1.z / m
          }
          pire = manque
          return false
        },
      })
      if (pire <= 1e-3) return true
      q.x += px * (pire + 5e-4)
      q.z += pz * (pire + 5e-4)
    }
    return this.libre(q.x, q.y, q.z)
  }

  /** Vrai si le corps est prisonnier : aucune des huit directions ne laisse avancer. */
  coince(p: Pied): boolean {
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4
      if (this.avance({ ...p }, Math.cos(a) * 0.3, Math.sin(a) * 0.3) > 0.12) return false
    }
    return true
  }

  // --- Grille ---

  private amorce(d: Pied) {
    // Le départ d'abord, puis en s'éloignant, jusqu'à un endroit où l'on tient debout.
    for (let r = 0; r < 12; r += MAILLE)
      for (let i = 0, n = Math.max(1, Math.round((r * 6.3) / MAILLE)); i < n; i++) {
        const a = (i / n) * 2 * Math.PI, x = d.x + Math.cos(a) * r, z = d.z + Math.sin(a) * r
        const y = this.sol(x, d.y + 1, z, 5)
        if (y === null || this.bord(x, z).d < 0 || !this.libre(x, y, z, RAYON + 0.03)) continue
        this.file.push(this.pose(0, 0, { x, y, z }))
        return
      }
    this.grilleFinie = true
  }

  private pose(i: number, j: number, p: Pied): Case {
    const c: Case = { ...p, aise: 0, voisins: [] }
    this.index.set(i + ',' + j, c)
    this.cases.push(c)
    return c
  }

  /** Étend la grille de proche en proche pendant `ms` au plus. */
  prepare(ms: number) {
    if (this.grilleFinie) return
    const fin = performance.now() + ms, o = this.cases[0]
    while (this.file.length) {
      if (performance.now() > fin) return
      const c = this.file.shift()!
      const i = Math.round((c.x - o.x) / MAILLE), j = Math.round((c.z - o.z) / MAILLE)
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const cle = i + di + ',' + (j + dj), deja = this.index.get(cle)
        if (deja) {
          if (Math.abs(deja.y - c.y) <= MARCHE) c.voisins.push(deja)
          continue
        }
        const x = o.x + (i + di) * MAILLE, z = o.z + (j + dj) * MAILLE
        if (this.bord(x, z).d < 0.05) continue
        const y = this.sol(x, c.y + MARCHE, z, MARCHE * 2)
        if (y === null || !this.libre(x, y, z, RAYON + 0.03)) continue
        const n = this.pose(i + di, j + dj, { x, y, z })
        c.voisins.push(n)
        this.file.push(n)
      }
    }
    // Aisance : éloignement du premier obstacle, de proche en proche.
    let front = this.cases.filter((c) => c.voisins.length < 4)
    for (const c of front) c.aise = MAILLE
    while (front.length) {
      const suite: Case[] = []
      for (const c of front) for (const v of c.voisins) if (!v.aise) (v.aise = c.aise + MAILLE), suite.push(v)
      front = suite
    }
    this.grilleFinie = true
  }

  /** Point libre le plus proche. */
  proche(x: number, z: number): Case | null {
    this.prepare(1e4)
    let b: Case | null = null, bd = Infinity
    for (const c of this.cases) {
      const d = (c.x - x) ** 2 + (c.z - z) ** 2
      if (d < bd) (bd = d), (b = c)
    }
    return b
  }

  /** Axe de la rue autour d'un point, en degrés, dans le sens le plus proche de `az`. */
  axe(x: number, z: number, az: number): number {
    const p = this.cases.filter((c) => Math.hypot(c.x - x, c.z - z) < 11)
    if (p.length < 6) return az
    let mx = 0, mz = 0, xx = 0, zz = 0, xz = 0
    for (const c of p) (mx += c.x / p.length), (mz += c.z / p.length)
    for (const c of p) (xx += (c.x - mx) ** 2), (zz += (c.z - mz) ** 2), (xz += (c.x - mx) * (c.z - mz))
    const a = Math.atan2(2 * xz, xx - zz) / 2
    let r = (Math.atan2(Math.cos(a), -Math.sin(a)) * 180) / Math.PI
    if (Math.abs(ecart(az, r)) > 90) r += 180
    const vue = (deg: number) => {
      const o = new THREE.Vector3(x, (this.proche(x, z)?.y ?? 0) + OEIL, z), t = (deg * Math.PI) / 180
      return this.rayon(o, new THREE.Vector3(o.x + Math.sin(t) * 6, o.y, o.z - Math.cos(t) * 6)) === null
    }
    if (!vue(r) && vue(r + 180)) r += 180
    return ((r % 360) + 360) % 360
  }

  /** Chemin dégagé d'une case à une autre, à l'écart des murs. */
  chemin(a: Case, b: Case): Case[] {
    const cout = new Map<Case, number>([[a, 0]]), avant = new Map<Case, Case>(), faits = new Set<Case>(), ouverts = new Set([a])
    while (ouverts.size) {
      let c!: Case, m = Infinity
      for (const o of ouverts) if (cout.get(o)! < m) (m = cout.get(o)!), (c = o)
      if (c === b) break
      ouverts.delete(c)
      faits.add(c)
      for (const v of c.voisins) {
        if (faits.has(v)) continue
        const n = m + 1 + 3 / v.aise
        if (n < (cout.get(v) ?? Infinity)) cout.set(v, n), avant.set(v, c), ouverts.add(v)
      }
    }
    const r = [b]
    while (avant.has(r[0])) r.unshift(avant.get(r[0])!)
    return r
  }
}

/** Écart d'angle de a vers b, dans [-180, 180[. */
export const ecart = (a: number, b: number) => ((((b - a) % 360) + 540) % 360) - 180

const BAS = new THREE.Vector3(0, -1, 0)
const _o = new THREE.Vector3(), _a = new THREE.Vector3(), _b = new THREE.Vector3(), p1 = new THREE.Vector3(), p2 = new THREE.Vector3()
const seg = new THREE.Line3(), boiteSeg = new THREE.Box3(), rayonBas = new THREE.Ray()

/** Un seul maillage, positions seules, repère du site. */
function fusion(racine: THREE.Object3D): THREE.BufferGeometry {
  racine.updateMatrixWorld(true)
  const pos: Float32Array[] = [], idx: Uint32Array[] = []
  let nv = 0, ni = 0
  const v = new THREE.Vector3()
  racine.traverse((o) => {
    const m = o as THREE.Mesh
    if (!m.isMesh) return
    const p = m.geometry.attributes.position, a = new Float32Array(p.count * 3)
    for (let i = 0; i < p.count; i++) v.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld).toArray(a, i * 3)
    const g = m.geometry.index, n = g ? g.count : p.count, x = new Uint32Array(n)
    for (let i = 0; i < n; i++) x[i] = (g ? g.getX(i) : i) + nv
    pos.push(a)
    idx.push(x)
    nv += p.count
    ni += n
  })
  if (!ni) throw new Error('Collision vide')
  const P = new Float32Array(nv * 3), I = new Uint32Array(ni)
  let k = 0
  for (const a of pos) P.set(a, k), (k += a.length)
  k = 0
  for (const a of idx) I.set(a, k), (k += a.length)
  return new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(P, 3)).setIndex(new THREE.BufferAttribute(I, 1))
}
