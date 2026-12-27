// Lumière cuite : cartes sur UV1, sondes en volume, reflets de la rue, ciel. Unité : 1 = sol dégagé sous le ciel seul.
import * as THREE from 'three/webgpu'
import type { Lumiere } from '../types'
import { Nuages } from '../vie/nuages'
import { Vent } from '../vie/vent'
import { tsl, type N } from './tsl'

const { Fn, If, attribute, texture, texture3D, uniform, vec2, vec3, float, select, normalWorld, positionWorld, cameraPosition, pmremTexture, cubeTexture, mix,
  roughness, clearcoatRoughness, positionViewDirection, normalView, clearcoatNormalView, cameraWorldMatrix, luminance, atan, acos, fract, max, min, smoothstep, PI, fog, positionView } = tsl

export const LUMIERES: Lumiere[] = ['couvert', 'soleil']

interface BoiteReflet {
  pos: [number, number, number]
  /** Direction de la rue dans le plan (x, z). */
  axe: [number, number]
  avant: number
  arriere: number
  gauche: number
  droite: number
  bas: number
  haut: number
}

/** lumiere.json de chaque époque, écrit par pipeline/rue/lumiere.py. */
export interface FicheLumiere {
  ciel: { echelle: number; nues?: Record<Lumiere, { echelle: number; voile: [number, number, number][] }> }
  sondes: { echelle: number; min: [number, number, number]; pas: number; n: [number, number, number]; colonnes: number }
  soleil: { az: number; el: number; couleur: [number, number, number]; force: number }
  reflets?: BoiteReflet[]
  /** Triangles de masses.bin placés derrière les façades modelées ; les suivants sont les bâtiments alentour. */
  noyaux?: number
}

const DEFAUT: FicheLumiere = {
  ciel: { echelle: 6 },
  sondes: { echelle: 1, min: [40, 2, -88], pas: 20, n: [2, 2, 2], colonnes: 48 },
  soleil: { az: 255, el: 38, couleur: [1, 0.837, 0.624], force: 12.09 },
}
const REFLETS: BoiteReflet[] = [
  { pos: [50, 6.2, -137.5], axe: [0.296, 0.955], avant: 42, arriere: 60, gauche: 9.4, droite: 19, bas: 2.6, haut: 20 },
  { pos: [61, 6.2, -114.5], axe: [0.296, 0.955], avant: 22, arriere: 60, gauche: 6.6, droite: 36, bas: 2.6, haut: 20 },
]

function donnee(t: THREE.Texture, lineaire = true) {
  t.colorSpace = THREE.NoColorSpace
  t.flipY = false
  t.generateMipmaps = false
  t.minFilter = t.magFilter = lineaire ? THREE.LinearFilter : THREE.NearestFilter
  t.needsUpdate = true
  return t
}

async function bitmap(url: string) {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url} : ${r.status}`)
  return createImageBitmap(await r.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
}

/** Carte neutre (gris moyen), tant qu'un lot n'a pas la sienne. */
function grise() {
  const t = new THREE.DataTexture(new Uint8Array([160, 160, 160, 255]), 1, 1)
  return donnee(t)
}

function cubeNoir() {
  const c = new THREE.CubeRenderTarget(1, { type: THREE.HalfFloatType })
  return c
}

export class Eclairage {
  fiche: FicheLumiere = DEFAUT
  courante: Lumiere = 'couvert'
  readonly dirSoleil = new THREE.Vector3(0, 1, 0)
  readonly versSoleil: N = uniform(this.dirSoleil)
  readonly vent = new Vent()
  readonly nuages = new Nuages(this.versSoleil)
  private ciels: Partial<Record<Lumiere, THREE.Texture>> = {}
  private volumes: Partial<Record<Lumiere, THREE.Data3DTexture>> = {}
  private lots: { noeud: N; cartes: Partial<Record<Lumiere, THREE.Texture>> }[] = []
  private nCiel: N = texture(grise())
  private nVol: N
  private uVol = { e: uniform(0.4), min: uniform(new THREE.Vector3()), n: uniform(new THREE.Vector3(2, 2, 2)), inv: uniform(1) }
  private uCiel = uniform(6)
  /** Ciels montrés, plus sombres et plus nuageux que ceux qui éclairent. */
  private nues: Partial<Record<Lumiere, THREE.Texture>> = {}
  private nNues: N = texture(grise())
  private uNues = { e: uniform(1), la: uniform(0), c: uniform(new THREE.Vector3()), x: uniform(new THREE.Vector3()), z: uniform(new THREE.Vector3()) }
  /** 1 pendant le calcul des reflets : ciel d'origine et pas de voile. */
  readonly miroir: N = uniform(0)
  /** Force du voile des lointains. */
  readonly air: N = uniform(1)
  private boites = REFLETS.map(() => ({
    c: uniform(new THREE.Vector3()), axe: uniform(new THREE.Vector2(0, 1)), lo: uniform(new THREE.Vector3()), hi: uniform(new THREE.Vector3()),
  }))
  private nBrut: N[] = []
  private nDoux: N[] = []
  private pretes = uniform(0)
  /** Niveau lu dans les vues directes : efface le crénelage des feuilles, prises sans lissage. */
  readonly flou: N = uniform(1)

  /** Ombres éclaircies par beau temps, un peu bleues. */
  readonly debouche: N = uniform(new THREE.Vector3(0.96, 1, 1.07).multiplyScalar(3.3))

  /** 1 par beau temps. */
  readonly beau: N = uniform(0)
  /** Clarté des lointains hors de la boîte des sondes : au soleil de 1932, l'image plus sombre les rendait noirs. */
  readonly loin: N = uniform(1)

  constructor() {
    const v = new THREE.Data3DTexture(new Uint8Array(2 * 2 * 12 * 4).fill(150), 2, 2, 12)
    this.nVol = texture3D(this.regle3(v))
    const vide = cubeNoir()
    for (let i = 0; i < 2; i++) {
      this.nBrut.push(cubeTexture(vide.texture))
      this.nDoux.push(vide.texture)
    }
    this.applique()
  }

  private regle3(t: THREE.Data3DTexture) {
    t.format = THREE.RGBAFormat
    t.type = THREE.UnsignedByteType
    t.minFilter = t.magFilter = THREE.LinearFilter
    t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping
    t.unpackAlignment = 1
    t.needsUpdate = true
    return t
  }

  /** Télécharge fiche, ciels et sondes. Sans eux la rue reste éclairée d'un gris uni. */
  async charge(base: string) {
    const r = await fetch(base + 'lumiere.json').catch(() => null)
    if (!r?.ok || !/json/.test(r.headers.get('content-type') ?? '')) {
      console.warn('Lumière cuite absente : éclairage uni')
      return
    }
    this.fiche = (await r.json()) as FicheLumiere
    await Promise.all(
      LUMIERES.map((l) => Promise.all([
        bitmap(`${base}ciel_${l}.webp`).then((b) => {
          const t = donnee(new THREE.Texture(b as unknown as HTMLImageElement))
          t.wrapS = THREE.RepeatWrapping
          this.ciels[l] = t
        }),
        this.fiche.ciel.nues &&
          bitmap(`${base}nues_${l}.webp`).then((b) => {
            const t = donnee(new THREE.Texture(b as unknown as HTMLImageElement))
            t.wrapS = THREE.RepeatWrapping
            this.nues[l] = t
          }),
        bitmap(`${base}sondes_${l}.webp`).then((b) => {
          this.volumes[l] = this.volume(b)
        }),
        // Cuisson d'avant le soleil : on reste en temps couvert.
      ]).catch((e) => console.warn(`Lumière « ${l} » absente`, e))),
    )
    this.applique()
    this.passe(this.courante)
  }

  private applique() {
    const f = this.fiche, s = f.sondes
    this.uVol.e.value = s.echelle
    this.uVol.min.value.fromArray(s.min)
    this.uVol.n.value.fromArray(s.n)
    this.uVol.inv.value = 1 / s.pas
    this.uCiel.value = f.ciel.echelle
    const a = (f.soleil.az * Math.PI) / 180, e = (f.soleil.el * Math.PI) / 180
    this.dirSoleil.set(Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e))
    ;(f.reflets ?? REFLETS).slice(0, 2).forEach((b, i) => {
      const u = this.boites[i]
      u.c.value.fromArray(b.pos)
      u.axe.value.set(b.axe[0], b.axe[1])
      // Repère de boîte : z vers l'avant de la rue, x vers la droite.
      u.lo.value.set(-b.gauche, b.bas - b.pos[1], -b.arriere)
      u.hi.value.set(b.droite, b.haut - b.pos[1], b.avant)
    })
  }

  /** Image de bandes (direction, hauteur) -> texture 3D ; axes de la texture : x est, y nord, z haut. */
  private volume(b: ImageBitmap) {
    const [nx, ny, nz] = this.fiche.sondes.n, cols = this.fiche.sondes.colonnes
    const c = new OffscreenCanvas(b.width, b.height), g = c.getContext('2d', { willReadFrequently: true })!
    g.drawImage(b, 0, 0)
    const src = g.getImageData(0, 0, b.width, b.height).data, dst = new Uint8Array(nx * ny * nz * 24)
    for (let k = 0, o = 0; k < nz * 6; k++) {
      const x0 = (k % cols) * nx, y0 = Math.floor(k / cols) * ny
      for (let y = 0; y < ny; y++, o += nx * 4) {
        const p = ((y0 + y) * b.width + x0) * 4
        dst.set(src.subarray(p, p + nx * 4), o)
      }
    }
    b.close()
    return this.regle3(new THREE.Data3DTexture(dst, nx, ny, nz * 6))
  }

  /** Le soleil est demandé et sa cuisson est là. */
  get ensoleille() {
    return this.courante === 'soleil' && !!this.volumes.soleil && !!this.ciels.soleil
  }

  get complete() {
    return !!this.ciels.couvert
  }

  /** Change d'ambiance : cartes, sondes et ciel d'un coup. */
  passe(l: Lumiere) {
    this.courante = l
    this.beau.value = this.ensoleille ? 1 : 0
    if (!this.volumes[l] || !this.ciels[l]) l = 'couvert'
    if (this.ciels[l]) this.nCiel.value = this.ciels[l]
    const n = this.nues[l], f = this.fiche.ciel.nues?.[l], u = this.uNues
    u.la.value = n && f ? 1 : 0
    if (n && f) {
      this.nNues.value = n
      u.e.value = f.echelle
      ;[u.c, u.x, u.z].forEach((v, i) => v.value.fromArray(f.voile[i]))
    }
    if (this.volumes[l]) this.nVol.value = this.volumes[l]
    for (const { noeud, cartes } of this.lots) {
      const t = cartes[l] ?? cartes.couvert ?? cartes.soleil
      if (t) noeud.value = t
    }
  }

  textures(l: Lumiere) {
    return [this.ciels[l], this.nues[l], this.volumes[l]].filter((t) => !!t) as THREE.Texture[]
  }

  /** Irradiance / pi dans l'air, d'après les six faces de chaque sonde. */
  readonly sondes: N = Fn(([p, n]: N[]) => {
    const u = this.uVol
    const q = p.add(n.mul(0.22)).sub(u.min).mul(u.inv).toVar()
    const l = vec3(q.x, q.z.negate(), q.y), m = vec3(n.x, n.z.negate(), n.y).toVar()
    const xy = l.xy.add(0.5).div(u.n.xy), z = l.z.clamp(0, u.n.z.sub(1)).add(0.5)
    const face = (axe: N, k: number) => {
      const c = this.nVol.sample(vec3(xy, z.add(select(axe.greaterThan(0), float(k), float(k + 1)).mul(u.n.z)).div(u.n.z.mul(6)))).level(0).rgb
      return c.mul(c).mul(axe.mul(axe))
    }
    // Hors de leur boîte les sondes ne savent rien : leur bord, en plein soleil, éclairait les façades du fond de la rue.
    const v = vec2(xy).sub(0.5).abs().sub(0.5).mul(u.n.xy), loin = smoothstep(0, 5, max(v.x, v.y).div(u.inv))
    return mix(face(m.x, 0).add(face(m.y, 2)).add(face(m.z, 4)).mul(u.e), this.plein(p, n).mul(this.loin), loin)
  })

  /** Irradiance / pi d'une matière : sa carte sur UV1, ou les sondes. */
  irradiance(cartes: Partial<Record<Lumiere, THREE.Texture>> | undefined, echelle: number, uv1: boolean, n: N = normalWorld): N {
    if (!cartes || !uv1 || !(cartes.couvert || cartes.soleil)) return this.sondes(positionWorld, n)
    const t: N = texture(cartes[this.courante] ?? cartes.couvert ?? cartes.soleil)
    this.lots.push({ noeud: t, cartes })
    return Fn(() => {
      const uv = attribute('uv1', 'vec2'), r = vec3(0).toVar()
      If(uv.x.lessThan(0), () => {
        r.assign(this.sondes(positionWorld, n))
      }).Else(() => {
        const c = t.sample(uv).level(0).rgb
        r.assign(c.mul(c).mul(echelle))
      })
      return r
    })()
  }

  /** Couleur du ciel dans une direction. */
  readonly ciel: N = Fn(([d]: N[]) => {
    const u = fract(atan(d.x, d.z.negate()).div(PI.mul(2))), v = acos(d.y.clamp(-1, 1)).div(PI)
    const c = this.nCiel.sample(vec2(u, v)).level(0).rgb
    return c.mul(c).mul(this.uCiel)
  })

  /** Ciel tel qu'on le voit : nuages, fondus à l'horizon dans la couleur du voile. */
  readonly vue: N = Fn(([d]: N[]) => {
    const u = fract(atan(d.x, d.z.negate()).div(PI.mul(2))), v = acos(d.y.clamp(0, 1)).div(PI.mul(0.5))
    const c = this.nNues.sample(vec2(u, v)).level(0).rgb
    // Dans les reflets, le ciel couvert reste plus clair qu'il n'éclaire, comme sur les photos.
    return mix(this.ciel(d).mul(this.beau.oneMinus().mul(0.6).add(1)), c.mul(c).mul(this.uNues.e), this.uNues.la.mul(this.miroir.oneMinus()))
  })

  /** Voile des lointains : rien avant 40 m, 1,5 % à 100 m, 4 % à 200 m : assez pour séparer les plans, sans blanchir les ombres du fond de la rue. */
  readonly voile: N = fog(
    Fn(() => {
      const u = this.uNues, d = positionWorld.sub(cameraPosition), h = d.xz.div(max(d.xz.length(), 1e-3))
      return u.c.add(u.x.mul(h.x)).add(u.z.mul(h.y)).max(0)
    })(),
    positionView.length().sub(40).max(0).div(-4000).exp().oneMinus().mul(mix(this.air, 1, smoothstep(700, 6000, positionView.length()))).mul(this.uNues.la).mul(this.miroir.oneMinus()),
  )

  /** Lumière du dehors sans cuisson, pour les toits et les cours : plus faible vers le bas et sur les murs. */
  private plein(p: N, n: N): N {
    return vec3(0.475, 0.5, 0.535).mul(n.y.mul(0.4).add(0.55)).mul(smoothstep(0, 13, p.y).mul(0.55).add(0.45))
  }
  readonly dehors: N = Fn(() => this.plein(positionWorld, normalWorld))()

  /** Direction à lire dans la sonde i pour un rayon parti de p : le rayon s'arrête aux murs de sa boîte. */
  private corrige(i: number, p: N, d: N): N {
    const b = this.boites[i], a = b.axe
    const tourne = (v: N) => vec3(v.z.mul(a.x).sub(v.x.mul(a.y)), v.y, v.x.mul(a.x).add(v.z.mul(a.y)))
    const rel = p.sub(b.c), P = tourne(rel).toVar(), D = tourne(d).toVar()
    const s = select(D.abs().lessThan(1e-4), vec3(1e-4), D)
    const t = max(b.lo.sub(P).div(s), b.hi.sub(P).div(s))
    return rel.add(d.mul(max(min(t.x, t.y, t.z), 0.4)))
  }

  /** Lumière réfléchie venant de la direction d au point p. net : image directe de la sonde, sinon préfiltrée selon la rugosité. */
  reflet(p: N, d: N, rug: N, net = false): N {
    const A = this.boites[0].c, B = this.boites[1].c
    const ax = B.sub(A).toVar(), w = smoothstep(0.25, 0.75, p.sub(A).dot(ax).div(max(ax.dot(ax), 1e-3)))
    const lit = (i: number) => {
      const q = this.corrige(i, p, d)
      // Vitre : image nette fondue dans sa version floue, sinon les feuillages reflétés font des taches.
      return net ? mix(this.nBrut[i].sample(q).level(this.flou).rgb, this.nBrut[i].sample(q).level(this.flou.add(2.5)).rgb, 0.55) : this.doux(i, q.normalize(), rug)
    }
    return mix(this.ciel(d), mix(lit(0), lit(1), w), this.pretes).max(0)
  }

  private pmrem: N[][] = [[], []]
  private doux(i: number, d: N, rug: N): N {
    const n = pmremTexture(this.nDoux[i], d, rug)
    this.pmrem[i].push(n)
    return n
  }

  /** Installe la sonde i : cube brut et version préfiltrée. */
  pose(i: number, brut: THREE.Texture, doux: THREE.Texture) {
    this.nBrut[i].value = brut
    this.nDoux[i] = doux
    for (const n of this.pmrem[i]) n.value = doux
  }

  libere() {
    for (const t of [...Object.values(this.ciels), ...Object.values(this.nues), ...Object.values(this.volumes)]) t.dispose()
    for (const { cartes } of this.lots) for (const t of Object.values(cartes)) t.dispose()
    this.lots = []
  }

  reflets(oui: boolean) {
    this.pretes.value = oui ? 1 : 0
  }

  get centres() {
    return this.boites.map((b) => b.c.value)
  }
}

/** Pose un éclairage sur une matière : three l'emballerait sinon dans son propre nœud d'environnement. */
export function eclaire(m: THREE.NodeMaterial, l: LumiereCuite) {
  m.envNode = l as N
  ;(m as N).setupEnvironment = () => l
}

/** Apporte à une matière la lumière cuite et les reflets de la rue. */
export class LumiereCuite extends THREE.LightingNode {
  static get type() {
    return 'LumiereCuite'
  }
  constructor(private ecl: Eclairage, private irr: N, private net = false) {
    super()
  }

  override setup(builder: N) {
    const { ecl } = this, c = builder.context
    // Un nuage passe : les murs d'en face renvoient moins de soleil.
    const E = vec3(this.irr).mul(mix(1, ecl.nuages.rebond(positionWorld), ecl.beau)).toVar()
    // Un appareil photo débouche les ombres : sans cela elles tombent 3,3 diaphragmes sous le soleil, contre 0,7 à 1,8 sur les photos.
    c.irradiance.addAssign(E.mul(mix(vec3(1), ecl.debouche, ecl.beau)).mul(PI))
    const monde = (v: N) => v.transformDirection(cameraWorldMatrix)
    const dir = (n: N, r: N) => monde(mix(positionViewDirection.negate().reflect(n), n, r.mul(r).mul(r).mul(r)).normalize())
    // Occultation des reflets : lumière reçue ici, comparée à ce que la sonde voit dans la même direction.
    const Ln = luminance(ecl.reflet(positionWorld, normalWorld, float(1))), k = luminance(E).div(max(Ln, 0.03)).clamp(0, 1.4)
    const occ = (r: N) => mix(k.min(1).mul(0.6).add(0.4), k, smoothstep(0.05, 0.45, r))
    c.radiance.addAssign(ecl.reflet(positionWorld, dir(normalView, roughness), roughness, this.net).mul(occ(roughness)))
    const cc = c.lightingModel.clearcoatRadiance
    if (cc) cc.addAssign(ecl.reflet(positionWorld, dir(clearcoatNormalView, clearcoatRoughness), clearcoatRoughness, true).mul(occ(float(0))))
    return null
  }
}

export const regard: N = positionWorld.sub(cameraPosition).normalize()
