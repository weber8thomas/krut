// Chaîne d'image : occlusion fine, lissage dans le temps avec mise à l'échelle, halo, courbe d'appareil photo.
import * as THREE from 'three/webgpu'
import { ao as gtao } from 'three/examples/jsm/tsl/display/GTAONode.js'
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js'
import { taau } from 'three/examples/jsm/tsl/display/TAAUNode.js'
import { tsl, type N } from './tsl'

const { Fn, context, uv, agxToneMapping, float, luminance, max, min, mix, mrt, normalView, output, pass, rtt, sample, screenCoordinate, screenUV, screenSize, smoothstep, uniform, vec3, vec4, velocity, fract, sin, dot, vec2, sRGBTransferOETF } = tsl

/** Réglage par ambiance, calé contre les photos de contrôle. */
export interface Rendu {
  exposition: number
  contraste: number
  saturation: number
  balance: [number, number, number]
}

/** Communs à tous les décors : three réemploie alors les mêmes programmes. */
const nettete: N = uniform(0.6)
const SORTIES: N = mrt({ output, normal: normalView.mul(0.5).add(0.5), velocity })
// Lissage dans le temps : textures lues un cran plus net que la définition calculée.
const LECTURE: N = context({
  getTextureGradient: (t: N) => {
    const u = uv(t.value.channel)
    return [u.dFdx().mul(nettete), u.dFdy().mul(nettete)]
  },
})

/**
 * Image d'avant relue par une courbe de Catmull-Rom (cinq lectures) au lieu d'une moyenne de quatre points :
 * sinon tout ce qui bouge d'une fraction de point, un feuillage au vent par exemple, se brouille un peu plus à chaque image.
 */
function nette(h: N) {
  const lis = h.sample.bind(h)
  h.sample = Fn(([u]: N[]) => {
    const t = vec2(h.size()), p = u.mul(t).toVar(), c = p.sub(0.5).floor().add(0.5).toVar(), f = p.sub(c).toVar()
    const w0 = f.mul(f.mul(f.mul(-0.5).add(1)).sub(0.5)).toVar(), w1 = f.mul(f).mul(f.mul(1.5).sub(2.5)).add(1)
    const w2 = f.mul(f.mul(f.mul(-1.5).add(2)).add(0.5)), w3 = f.mul(f).mul(f.mul(0.5).sub(0.5)).toVar(), m = w1.add(w2).toVar()
    const a = c.sub(1).div(t).toVar(), b = c.add(w2.div(m)).div(t).toVar(), d = c.add(2).div(t).toVar()
    const l = (x: N, y: N) => lis(vec2(x, y)).level(0)
    const k = [w0.y.mul(m.x), w0.x.mul(m.y), m.x.mul(m.y), w3.x.mul(m.y), w3.y.mul(m.x)]
    const s = l(b.x, a.y).mul(k[0]).add(l(a.x, b.y).mul(k[1])).add(l(b.x, b.y).mul(k[2])).add(l(d.x, b.y).mul(k[3])).add(l(b.x, d.y).mul(k[4]))
    return s.div(k[0].add(k[1]).add(k[2]).add(k[3]).add(k[4])).max(0)
  })
}

export class Image {
  readonly passe: N
  readonly exposition: N = uniform(1)
  readonly contraste: N = uniform(1)
  readonly saturation: N = uniform(1)
  readonly balance: N = uniform(new THREE.Vector3(1, 1, 1))
  /** Rend le grain fin que la moyenne dans le temps retire. */
  readonly piquant: N = uniform(0.7)
  /** Part de l'image neuve dans le lissage, selon le temps entre deux images : l'ombre d'une voiture suit en deux dixièmes de seconde. */
  readonly neuf: N = uniform(0.08)
  private loin: N = uniform(40000)
  private phase: N = uniform(0)
  private pipeline: THREE.RenderPipeline
  private ao: N = null
  private compose: N = null
  private lisse: N = null
  private halo: N = null
  echelle = 1

  constructor(
    private r: THREE.WebGPURenderer,
    scene: THREE.Scene,
    private camera: THREE.PerspectiveCamera,
    complet: boolean,
    voile: N,
  ) {
    this.pipeline = new THREE.RenderPipeline(r)
    this.pipeline.outputColorTransform = false
    const p = (this.passe = pass(scene, camera, complet ? { samples: 0 } : { samples: 4 }))
    let image: N
    if (complet) {
      p.setMRT(SORTIES)
      p.contextNode = LECTURE
      p.getTexture('normal').type = THREE.UnsignedByteType
      const coul = p.getTextureNode('output'), prof = p.getTextureNode('depth'), nor = p.getTextureNode('normal'), vit = p.getTextureNode('velocity')
      const ao: N = (this.ao = gtao(prof, sample((c: N) => nor.sample(c).rgb.mul(2).sub(1).normalize()) as N, camera))
      ao.useTemporalFiltering = true
      ao.radius.value = 0.7
      ao.thickness.value = 0.6
      ao.samples.value = 12
      ao.scale.value = 0.9
      const o = ao.getTextureNode()
      const c = Fn(() => {
        const a = coul.sample(screenUV).toVar()
        // Un point isolé bien plus clair que ses quatre voisins est un éclat parasite : ramené à eux, sinon le lissage le garde derrière un passant.
        const e = vec2(1).div(vec2(coul.size())), v = (x: number, y: number) => luminance(coul.sample(screenUV.add(e.mul(vec2(x, y)))).rgb)
        const borne = max(max(v(1, 0), v(-1, 0)), max(v(0, 1), v(0, -1))).mul(1.6).add(0.02), l = luminance(a.rgb)
        a.rgb.mulAssign(min(borne.div(l.max(1e-4)), 1))
        // Quatre lectures croisées : le bruit restant part avec le lissage dans le temps.
        const t = vec2(1.0).div(vec2(o.size()))
        const k = o.sample(screenUV.add(t.mul(vec2(0.5, 0.5)))).r.add(o.sample(screenUV.add(t.mul(vec2(-0.5, 0.5)))).r).add(o.sample(screenUV.add(t.mul(vec2(0.5, -0.5)))).r).add(o.sample(screenUV.sub(t.mul(0.5))).r).mul(0.25)
        // Le soleil direct n'est pas occulté : l'effet s'efface sur les tons les plus clairs.
        const f = mix(0.7, 0.3, smoothstep(0.8, 2.2, luminance(a.rgb)))
        // Lumière comprimée avant la moyenne dans le temps : sinon un ciel vif efface les feuilles et les fils.
        const x = a.rgb.min(40).mul(mix(1, k, f)).mul(this.exposition).max(0)
        return vec4(x.div(luminance(x).add(1)), 1)
      })
      this.compose = rtt(c(), null, null, { type: THREE.HalfFloatType, depthBuffer: false })
      this.lisse = (taau as N)(this.compose, prof, vit, camera)
      nette(this.lisse._historyTextureNode)
      this.lisse.currentFrameWeight = this.neuf
      // Seuil « ce point était caché à l'image d'avant ». Celui de three est une part de la profondeur totale : 20 m avec un horizon à 40 km,
      // et tout passant laissait des points sombres sur le mur derrière lui. Ici en mètres, plus large au loin où le sol fuit vite d'un point à l'autre.
      const d: N = p.getLinearDepthNode().mul(this.loin), seuil = d.mul(d).mul(0.004).max(0.2).div(this.loin)
      this.lisse.depthThreshold = this.lisse.edgeDepthDiff = seuil
      image = this.lisse.getTextureNode()
    } else image = p.getTextureNode('output')
    const halo: N = this.halo = complet ? bloom(image, 0.05, 0.55, 0.0) : null
    this.pipeline.outputNode = Fn(() => {
      const c = image.sample(screenUV).rgb.toVar()
      if (complet) {
        const t = vec2(1).div(screenSize), v = (x: number, y: number) => image.sample(screenUV.add(t.mul(vec2(x, y)))).rgb
        const moy = v(1, 0).add(v(-1, 0)).add(v(0, 1)).add(v(0, -1)).mul(0.25)
        // Borné : le grain revient, les arêtes fortes ne prennent pas de liseré.
        c.addAssign(c.sub(moy).mul(this.piquant).clamp(-0.035, 0.035))
        c.assign(c.max(0))
      }
      if (halo) c.assign(mix(c, halo.rgb, float(0.16)).max(c.mul(0.97)))
      if (complet) c.divAssign(luminance(c).min(0.985).oneMinus().mul(this.exposition))
      const q = screenUV.sub(0.5), coin = dot(q, q).mul(4)
      c.mulAssign(this.balance.mul(coin.mul(0.09).oneMinus()).mul(voile))
      const d = sRGBTransferOETF(agxToneMapping(c, this.exposition).clamp(0, 1)).toVar()
      // Courbe des photos : noirs à peine relevés, gris moyen en place, blancs poussés jusqu'à brûler doucement.
      const e = d.sub(0.5), haut = e.max(0).mul(this.contraste)
      const x = d.min(0.5).mul(0.97).add(0.015).add(haut.div(haut.mul(2).pow(4).add(1).pow(0.25)))
      const g = luminance(x)
      d.assign(mix(vec3(g), x, this.saturation))
      const b = fract(sin(dot(screenCoordinate.xy.add(this.phase.mul(vec2(37.1, 17.3))), vec2(12.9898, 78.233))).mul(43758.5453)).sub(0.5)
      d.addAssign(b.mul(0.016).mul(g.oneMinus().mul(0.7).add(0.3)))
      return vec4(d.clamp(0, 1), 1)
    })()
  }

  regle(x: Rendu) {
    this.exposition.value = x.exposition
    this.contraste.value = x.contraste
    this.saturation.value = x.saturation
    this.balance.value.fromArray(x.balance)
  }

  /** Part de la définition de sortie calculée à chaque image. */
  definition(s: number) {
    this.echelle = s
    nettete.value = 0.6 * s
    this.passe.setResolutionScale(s)
    this.compose?.setResolutionScale(s)
    if (this.ao) this.ao.resolutionScale = s * 0.5
  }

  /** Prépare les programmes d'un objet pour la passe principale. */
  compile(objet: THREE.Object3D, scene: THREE.Scene, camera: THREE.Camera) {
    const r = this.r as N, avant = r.getRenderTarget(), m = r.getMRT(), ctx = r.contextNode
    this.passe._setupRenderTarget?.(r)
    r.setRenderTarget(this.passe.renderTarget)
    r.setMRT(this.passe.getMRT())
    if (this.passe.contextNode) r.contextNode = this.passe._getContextNode(r)
    // La passe est dessinée à l'intérieur d'une autre : three range ses préparations selon cette profondeur.
    r._callDepth++
    const p = r.compileAsync(objet, camera, scene) as Promise<void>
    r._callDepth--
    r.setRenderTarget(avant)
    r.setMRT(m)
    r.contextNode = ctx
    return p
  }

  /** Ne calcule qu'une bande de l'image, en points de la définition de sortie. */
  bande(x: number, l: number, h: number) {
    if (l > 0) this.passe.setScissor(x, 0, l, h)
    else this.passe.setScissor(null)
  }

  dessine(dt = 1 / 60) {
    this.neuf.value = 1 - Math.exp(-Math.min(0.1, Math.max(0.004, dt)) / 0.2)
    this.loin.value = this.camera.far
    this.phase.value = (this.phase.value + 1) % 61
    this.pipeline.render()
  }

  libere() {
    this.pipeline.dispose()
    for (const n of [this.passe, this.ao, this.compose, this.lisse, this.halo]) n?.dispose?.()
  }
}
