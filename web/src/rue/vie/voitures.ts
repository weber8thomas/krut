// Voiture qui suit un rail : roues à la bonne vitesse, roues avant braquées, caisse posée sur la pente et penchée en virage.
// Elle s'arrête devant ce qui se trouve sur son passage et repart en douceur.
import * as THREE from 'three/webgpu'
import { tache } from './contact'
import { allure, borne, ecart, type Rail } from './rail'

/** Distances d'affichage des trois niveaux de détail. */
const NIVEAUX = [17, 44, Infinity]
/** À cette distance d'un changement de niveau, le voisin est tenu prêt sans être dessiné : sa vitesse est juste dès la première image. */
const MARGE = 3
const X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), M = new THREE.Matrix4(), AR = new THREE.Vector3(), AV = new THREE.Vector3()

export class Voiture {
  readonly groupe = new THREE.Group()
  readonly long: number
  readonly large: number
  readonly teintes: [number, number, number][]
  roule = false
  /** Milieu de la caisse, en mètres le long du rail. */
  s = 0
  v = 0
  private a = 0
  private patience = 0
  private caisse = new THREE.Group()
  /** Ceux des roues avant. */
  private pivots: THREE.Group[] = []
  private axes: THREE.Group[] = []
  private niveaux: THREE.Mesh[][] = [[], [], []]
  private peinture = new Set<THREE.MeshStandardMaterial>()
  private permise: Float32Array
  private e: [number, number]
  private rayon: number
  private braquage: number

  constructor(nom: string, prends: (nom: string) => THREE.Object3D | undefined, readonly rail: Rail, vmax: number) {
    this.permise = allure(rail, vmax)
    const u = prends(`${nom}_caisse_lod0`)!.userData as { essieu: [number, number]; voie: [number, number]; rayon: number; braquage?: number; assis: [number, number, number]; taille: [number, number]; conducteur?: string; teintes?: [number, number, number][] }
    this.e = u.essieu
    this.rayon = u.rayon
    this.braquage = THREE.MathUtils.degToRad(u.braquage ?? 25)
    ;[this.long, this.large] = u.taille
    this.teintes = u.teintes ?? []
    const range = (o: THREE.Object3D, k: number) =>
      o.traverse((x) => {
        const m = x as THREE.Mesh
        if (!m.isMesh) return
        m.frustumCulled = false
        this.niveaux[k].push(m)
        for (const y of [m.material].flat()) if (y.name === `peinture_auto_${nom}`) this.peinture.add(y as THREE.MeshStandardMaterial)
      })
    this.groupe.add(this.caisse, tache(this.long - 0.16, this.large - 0.08, 0.55, 0.88))
    for (let k = 0; k < 3; k++) {
      const c = prends(`${nom}_caisse_lod${k}`)
      if (c) this.caisse.add(c), range(c, k)
    }
    const conducteur = u.conducteur && prends(u.conducteur)?.clone()
    if (conducteur) this.caisse.add(conducteur), conducteur.position.add(X.set(...u.assis)), conducteur.traverse((o) => (o.frustumCulled = false))
    u.essieu.forEach((x, i) => {
      for (const cote of u.voie[i] ? [-1, 1] : [-1]) {
        const pivot = new THREE.Group(), axe = new THREE.Group(), sens = new THREE.Group()
        // Gauche : -z. Le dehors de la jante regarde -z ; la roue droite est retournée.
        pivot.position.set(x, u.rayon, cote * u.voie[i])
        sens.rotation.y = cote > 0 ? Math.PI : 0
        for (let k = 0; k < 3; k++) {
          const r = ((i && prends(`${nom}_roue_ar_lod${k}`)) || prends(`${nom}_roue_lod${k}`))?.clone()
          if (r) sens.add(r), range(r, k)
        }
        this.groupe.add(pivot.add(axe.add(sens)))
        if (!i) this.pivots.push(pivot)
        this.axes.push(axe)
      }
    })
  }

  /** Au départ, hors de vue : seule la couleur de la peinture change, le programme reste le même. */
  part(teinte: number) {
    const c = this.teintes[teinte]
    if (c) for (const m of this.peinture) m.color.setRGB(...c)
    this.roule = true
    this.s = this.a = this.patience = 0
    this.v = this.permise[0]
  }

  /** `bout` : place, le long du rail, que l'avant ne doit pas dépasser. */
  pas(dt: number, bout: number) {
    const d = bout - this.s - this.long / 2, i = Math.min(this.permise.length - 1, Math.floor(this.s / this.rail.pas))
    let but = this.permise[i]
    // Freinage régulier, puis les derniers décimètres au pas : la voiture ne pique pas du nez.
    if (d < 40) but = Math.min(but, d < 0.08 ? 0 : Math.min(Math.sqrt(2 * 1.5 * d), 1.1 * d))
    if (this.v < 0.05 && but < 0.3) this.patience = 0.9
    else if (this.patience > 0) (this.patience -= dt), (but = 0)
    const a = borne((but - this.v) / Math.max(dt, 1 / 60), d < (this.v * this.v) / 3.4 ? -6 : -1.8, 1.1)
    this.a += (a - this.a) * (1 - Math.exp(-dt / (a < this.a ? 0.08 : 0.3)))
    this.v = Math.max(0, Math.min(this.v + this.a * dt, but > this.v ? but : Infinity))
    if (but === 0 && this.v < 0.04) this.v = 0
    if (!this.v) this.a = Math.max(0, this.a)
    this.s += this.v * dt
    if (this.s >= this.rail.longueur) this.roule = false
  }

  montre(oeil: THREE.Vector3) {
    const r = this.rail, s = this.s
    this.groupe.visible = this.roule
    if (!this.roule) return
    r.en(s + this.e[1], AR)
    r.en(s + this.e[0], AV)
    X.subVectors(AV, AR).normalize()
    Z.crossVectors(X, Y.set(0, 1, 0)).normalize()
    Y.crossVectors(Z, X)
    this.groupe.position.lerpVectors(AR, AV, 0.5)
    this.groupe.quaternion.setFromRotationMatrix(M.makeBasis(X, Y, Z))
    // Un pneu qui avance vers +x tourne de +y vers +x.
    const angle = -s / this.rayon, cap = Math.atan2(-X.z, X.x), braque = borne(ecart(r.cap(s + this.e[0], 0.8), cap), -this.braquage, this.braquage)
    this.axes.forEach((a) => (a.rotation.z = angle))
    for (const p of this.pivots) p.rotation.y = braque
    // Prise de roulis et de tangage : quelques millièmes de radian, mais une caisse raide sonne faux.
    const courbe = ecart(r.cap(s + 1.5, 2), r.cap(s - 1.5, 2)) / 3
    this.caisse.rotation.set(this.v * this.v * courbe * 0.011, 0, this.a * 0.007 + 0.0015 * Math.sin(s * 1.9) * Math.min(1, this.v / 5))
    const dist = this.groupe.position.distanceTo(oeil), k = NIVEAUX.findIndex((m) => dist < m)
    this.niveaux.forEach((l, i) => montre(l, i === k, Math.min(Math.abs(dist - NIVEAUX[i]), Math.abs(dist - (NIVEAUX[i - 1] ?? -9))) < MARGE))
  }
}

/** Montre un niveau de détail, ou le tient prêt sans rien dessiner. */
export function montre(l: THREE.Mesh[], oui: boolean, pret: boolean) {
  for (const x of l) (x.visible = oui || pret), (x.count = oui ? 1 : 0)
}
