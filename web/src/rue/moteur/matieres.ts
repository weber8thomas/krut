// Matières : reprend celles des GLB, y ajoute lumière cuite, reflets et grain de près ; remplace les matières réservées.
import * as THREE from 'three/webgpu'
import type { Lumiere } from '../types'
import { eclaire, LumiereCuite, type Eclairage } from './lumiere'
import { vitesse } from '../vie/vent'
import { tsl, type N } from './tsl'

const { cameraViewMatrix, cross, float, materialColor, materialNormal, mix, attribute, mrt, normalWorldGeometry, positionLocal, positionView, positionWorld, smoothstep, step,
  texture, uniform, vec2, vec3, vec4, abs, select, normalView, positionViewDirection, materialRoughness, frontFacing, uv, log2, max, vertexColor } = tsl

export type Cartes = Partial<Record<Lumiere, THREE.Texture>>
type Grain = 'enduit' | 'sol' | 'pierre'
/** Matières déjà nettes de tout près. */
const NETTE = /^sol_(enrobe|pierre|pave_(vannerie|chevron|droit|long))$|decalque|feuilles/i

const FAMILLE: [RegExp, Grain][] = [
  [/^sol_(pave|pierre)/i, 'pierre'],
  [/enrob|asphalt|bitume|trottoir|chauss|route|sol|gravier|terre|marquage|bord/i, 'sol'],
  [/brique|gres|pierre|beton|granit|pav|soubass|corniche|appui/i, 'pierre'],
  [/mur|enduit|facade|crepi|ortho|peint/i, 'enduit'],
]
const LISSE = /verre|metal|zinc|alu|fer|acier|inox|plastique|pvc|menuis|chrome|volet|ardoise|tuile|toile|ecorce|velo|peinture_|pneu|jante|feu|bois|sphere/i

/** Force du grain : clarté, relief. */
const FORCE: Record<Grain, [number, number]> = { enduit: [0.34, 0.5], sol: [0.6, 0.8], pierre: [0.4, 0.55] }

export class Matieres {
  /** Feuillage : lumière gardée au cœur, soleil qui traverse, lumière du ciel. */
  readonly feuille: Record<'creux' | 'perce' | 'ciel' | 'fond', N> = { creux: uniform(0.5), perce: uniform(1.8), ciel: uniform(1.1), fond: uniform(0.1) }
  private grains: Record<Grain, N>
  private parLot = new Map<Cartes, LumiereCuite>()
  private sonde: LumiereCuite | undefined
  private dehors: LumiereCuite | undefined
  private tronc: LumiereCuite | undefined

  constructor(private ecl: Eclairage) {
    const neutre = () => {
      const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1)
      t.needsUpdate = true
      return texture(t)
    }
    this.grains = { enduit: neutre(), sol: neutre(), pierre: neutre() }
  }

  async charge(base: string, aniso: number) {
    const l = new THREE.ImageBitmapLoader().setOptions({ premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
    await Promise.allSettled(
      (Object.keys(this.grains) as Grain[]).map(async (g) => {
        const t = new THREE.Texture(await l.loadAsync(`${base}detail_${g}.webp`))
        t.wrapS = t.wrapT = THREE.RepeatWrapping
        t.anisotropy = aniso
        t.needsUpdate = true
        this.grains[g].value = t
      }),
    )
  }

  libere() {
    for (const g of Object.values(this.grains)) g.value.dispose()
  }

  private memo = new Map<unknown, N>()
  /** Mêmes nœuds pour des matières semblables : three réemploie alors leurs programmes. */
  private une(cle: string, fait: () => N): N {
    let n = this.memo.get(cle)
    if (!n) this.memo.set(cle, (n = fait()))
    return n
  }

  /** Grain à moins de 4 m : clarté et relief d'une texture d'un mètre, posée d'après la place dans la rue. */
  private grain(m: THREE.MeshStandardNodeMaterial, g: Grain) {
    const teinte = m.vertexColors
    m.vertexColors = false
    m.colorNode = this.une(`c ${g} ${teinte}`, () => {
      const { s, f } = this.pose(g)
      return (teinte ? materialColor.mul(vertexColor()) : materialColor).mul(s.r.sub(0.5).mul(2 * FORCE[g][0]).mul(f).add(1))
    })
    m.normalNode = this.une(`n ${g}`, () => {
      const { s, f, cote, haut } = this.pose(g)
      const pousse = cote.mul(s.g.sub(0.5)).add(haut.mul(s.b.sub(0.5))).mul(2 * FORCE[g][1]).mul(f)
      return materialNormal.add(cameraViewMatrix.mul(vec4(pousse, 0)).xyz).normalize()
    })
  }

  private pose(g: Grain) {
    const n = normalWorldGeometry, f = smoothstep(4.5, 1.2, positionView.length())
    const T = cross(vec3(0, 1, 0), n).add(vec3(1e-4, 0, 0)).normalize(), plat = abs(n.y).greaterThan(0.7)
    const s = this.grains[g].sample(select(plat, positionWorld.xz, vec2(positionWorld.dot(T), positionWorld.y)))
    return { s, f, cote: select(plat, vec3(1, 0, 0), T), haut: select(plat, vec3(0, 0, -1), vec3(0, 1, 0)) }
  }

  /** Nouvelle matière pour une matière de GLB ordinaire, `peinture_auto`, `feuillage_*` ou `emissif_*`. */
  fait(src: THREE.MeshStandardMaterial, o: { cartes?: Cartes; echelle: number; uv1: boolean; couleurs: boolean; taille: number }): THREE.Material {
    const nom = src.name.toLowerCase()
    if (nom.startsWith('feuillage')) return this.feuillage(src)
    const auto = nom.startsWith('peinture_auto')
    // Vitrage qui laisse voir ce qu'il y a derrière (hall de F3) : transparent, il réfléchit davantage de biais.
    const claire = src.transparent && !src.map && src.opacity < 0.95
    const m = auto || claire ? new THREE.MeshPhysicalNodeMaterial() : new THREE.MeshStandardNodeMaterial()
    m.name = src.name
    m.color.copy(src.color)
    for (const t of [src.map, src.normalMap, src.roughnessMap]) if (t) t.anisotropy = 16 // sol et murs vus de biais
    m.map = src.map
    m.normalMap = src.normalMap
    m.normalScale.copy(src.normalScale)
    m.roughness = src.roughness
    m.metalness = src.metalness
    m.roughnessMap = src.roughnessMap
    m.metalnessMap = src.metalnessMap
    m.aoMap = src.aoMap
    m.aoMapIntensity = src.aoMapIntensity
    m.side = src.side
    m.vertexColors = o.couleurs
    m.transparent = src.transparent
    m.opacity = src.opacity
    m.alphaTest = src.alphaTest
    m.depthWrite = src.transparent ? false : src.depthWrite
    if (claire) {
      const p = m as THREE.MeshPhysicalNodeMaterial, o = src.opacity
      p.ior = 2.25
      p.roughness = 0.03
      p.metalness = 0
      p.opacityNode = this.une(`clair ${o}`, () => normalView.dot(positionViewDirection).abs().clamp().oneMinus().pow(4).mul(1 - o).add(o))
    } else if (src.transparent || src.alphaTest > 0) {
      // Marquages et feuilles mortes posés à même le sol.
      m.polygonOffset = true
      m.polygonOffsetFactor = m.polygonOffsetUnits = -2
    }
    if (auto) {
      const p = m as THREE.MeshPhysicalNodeMaterial
      p.clearcoat = 1
      p.clearcoatRoughness = 0.02
      p.roughness = 0.42
      p.metalness = Math.min(src.metalness, 0.35)
      // Poussière et pluie séchée : le vernis n'est jamais tout à fait net vers le bas.
      const h = smoothstep(1.1, 0.1, positionLocal.y)
      p.clearcoatRoughnessNode = this.une('vernis', () => h.mul(0.22).add(0.02))
    } else if (!nom.startsWith('emissif')) {
      const g = LISSE.test(nom) || NETTE.test(nom) ? undefined : (FAMILLE.find(([r]) => r.test(nom))?.[1] ?? (o.taille > 2.5 ? 'enduit' : undefined))
      if (g) this.grain(m, g)
      // Rugosité jamais nulle sur les matières photographiées : évite les scintillements.
      if (src.roughnessMap || src.roughness < 0.05) m.roughnessNode = this.une('rugosite', () => materialRoughness.max(0.05))
    }
    const uv1 = o.uv1 && !!o.cartes
    let l = nom.startsWith('ciel_') ? (this.dehors ??= new LumiereCuite(this.ecl, this.ecl.dehors)) : nom.startsWith('ecorce') && !uv1 ? (this.tronc ??= new LumiereCuite(this.ecl, this.fond(this.ecl.irradiance(undefined, 1, false)))) : claire ? new LumiereCuite(this.ecl, this.ecl.irradiance(undefined, 1, false), true) : uv1 ? this.parLot.get(o.cartes!) : this.sonde
    if (!l) {
      l = new LumiereCuite(this.ecl, this.ecl.irradiance(o.cartes, o.echelle, uv1))
      if (uv1) this.parLot.set(o.cartes!, l)
      else this.sonde = l
    }
    eclaire(m, l)
    if (nom.startsWith('ecorce')) this.ecl.vent.anime(m, false)
    return m
  }

  /** Sous les arbres la cuisson tombe à presque rien : feuilles et troncs y gardent un reste de ciel, sans toucher à ce qui est déjà clair. */
  private fond(e: N): N {
    return vec3(e).pow(2).add(vec3(0.94, 1, 1).mul(this.feuille.fond).mul(this.ecl.beau.mul(0.55).add(0.45)).pow(2)).sqrt()
  }

  private feuillage(src: THREE.MeshStandardMaterial) {
    const m = new THREE.MeshSSSNodeMaterial()
    m.name = src.name
    m.side = THREE.DoubleSide
    m.map = src.map
    m.color.copy(src.color)
    m.roughness = Math.max(src.roughness, 0.55)
    m.metalness = 0
    m.alphaTest = 0.5
    if (src.map) {
      // Niveau réduit choisi ici, et alpha corrigé pour qu'il garde la même part de feuille qu'en pleine définition.
      const im = src.map!.image as { width: number }, c = uv().mul(im.width || 1024), dx = c.dFdx(), dy = c.dFdy()
      const niv = log2(max(dx.dot(dx), dy.dot(dy), 1)).mul(0.5).sub(0.5).max(0)
      const S = (src.userData.couverture as number[] | undefined) ?? [1, 1.1, 1.25, 1.4, 1.6, 1.8, 2]
      let k: N = float(S[0])
      for (let i = 1; i < S.length; i++) k = mix(k, S[i], niv.sub(i - 1).clamp())
      // Une carte de brin vue par la tranche s'étire en stries : elle s'efface. Les feuilles détachées (dernier quart de l'image) restent.
      const face = positionView.dFdx().cross(positionView.dFdy()).normalize().dot(positionView.normalize()).abs()
      const tranche: N = src.name.includes('mortes') ? 1 : max(smoothstep(0.14, 0.44, face), step(0.5, uv().x.min(uv().y)))
      m.opacityNode = texture(src.map!, uv()).level(niv).a.mul(k).mul(niv.mul(0.05).add(1)).mul(tranche) // au loin, un peu plus plein : les brindilles y sont perdues
    }
    // Normale adoucie vers le ciel, la même sur les deux faces.
    const n = normalWorldGeometry.mul(select(frontFacing, 1, -1)).add(vec3(0, 0.35, 0)).normalize()
    m.normalNode = cameraViewMatrix.mul(vec4(n, 0)).xyz.normalize()
    // Les feuilles tombées restent au sol.
    if (src.name.includes('mortes')) m.mrtNode = mrt({ velocity: vitesse() })
    else this.ecl.vent.anime(m, true)
    // Lumière du ciel des deux côtés : la feuille en laisse passer un tiers, plus jaune.
    // Rehaussée : les sondes voient déjà l'ombre du feuillage, plus dense une fois cuit que sur les photos.
    const S = this.ecl.sondes, dessus = S(positionWorld, n), dessous = S(positionWorld, n.negate())
    // Les images de feuilles tirent vers l'olive ; sur les photos de juin et de juillet le vert dépasse nettement le rouge.
    const vert = /tilleul/.test(src.name) ? vec3(0.7, 0.98, 0.84) : /argente|arbuste|bas|haie/.test(src.name) ? vec3(0.9, 1.0, 0.84) : /buisson/.test(src.name) ? vec3(0.4, 0.46, 0.38) : null // buissons du fond : mêmes feuilles, moitié moins claires, sinon ils sortent de l'image
    const couleur: N = vert ? materialColor.mul(vert) : materialColor, r = this.feuille
    // Ombre propre : cœur du houppier et cœur du rameau, calculés au chargement. Elle ne touche pas le soleil, déjà arrêté par sa carte d'ombre.
    const ombre = mix(r.creux, 1, attribute('ombre', 'float').mul(attribute('creux', 'float')))
    m.colorNode = couleur
    m.thicknessColorNode = couleur.mul(vec3(1.25, 1.3, 0.55)).mul(r.perce).mul(/erable|dore/.test(src.name) ? 0.6 : 1) // feuillage doré : déjà clair, il brûlait à contre-jour
    m.thicknessDistortionNode = float(0.25)
    m.thicknessAmbientNode = float(0.06)
    m.thicknessAttenuationNode = float(0.55)
    m.thicknessPowerNode = float(3)
    m.thicknessScaleNode = float(1.1)
    // Entre les feuilles la lumière rebondit de vert en vert (ou de rouge en rouge) : plus chaude et plus jaune au cœur.
    const coeur = mix(/rouge|pourpre/.test(src.name) ? vec3(1.3, 0.9, 0.72) : vec3(1.06, 1.12, 0.72), vec3(1), ombre)
    eclaire(m, new LumiereCuite(this.ecl, this.fond(dessus.mul(0.88).add(dessous.mul(vec3(0.4, 0.44, 0.18)))).mul(ombre).mul(coeur).mul(r.ciel)))
    m.specularIntensity = 0.5
    return m
  }
}
