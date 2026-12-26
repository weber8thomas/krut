// Chaîne d'image : occlusion fine, lissage dans le temps avec mise à l'échelle, halo, courbe d'appareil photo.
import * as THREE from 'three/webgpu'
import { ao as gtao } from 'three/examples/jsm/tsl/display/GTAONode.js'
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js'
import { taau } from 'three/examples/jsm/tsl/display/TAAUNode.js'
import { tsl, type N } from './tsl'

const { Fn, context, uv, agxToneMapping, float, luminance, mix, mrt, normalView, output, pass, rtt, sample, screenCoordinate, screenUV, smoothstep, uniform, vec3, vec4, velocity, fract, sin, dot, vec2, sRGBTransferOETF } = tsl

/** Réglage par ambiance, calé contre les photos de contrôle. */
export interface Rendu {
  exposition: number
  contraste: number
  saturation: number
  balance: [number, number, number]
}

export class Image {
  readonly passe: N
  readonly exposition: N = uniform(1)
  readonly contraste: N = uniform(1)
  readonly saturation: N = uniform(1)
  readonly balance: N = uniform(new THREE.Vector3(1, 1, 1))
  private nettete: N = uniform(0.6)
  private phase: N = uniform(0)
  private pipeline: THREE.RenderPipeline
  private ao: N = null
  private compose: N = null
  echelle = 1

  constructor(
    private r: THREE.WebGPURenderer,
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    complet: boolean,
    voile: N,
  ) {
    this.pipeline = new THREE.RenderPipeline(r)
    this.pipeline.outputColorTransform = false
    const p = (this.passe = pass(scene, camera, complet ? { samples: 0 } : { samples: 4 }))
    let image: N
    if (complet) {
      p.setMRT(mrt({ output, normal: normalView.mul(0.5).add(0.5), velocity }))
      // Lissage dans le temps : textures lues un cran plus net que la définition calculée.
      p.contextNode = context({
        getTextureGradient: (t: N) => {
          const u = uv(t.value.channel)
          return [u.dFdx().mul(this.nettete), u.dFdy().mul(this.nettete)]
        },
      })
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
        const a = coul.sample(screenUV)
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
      image = (taau as N)(this.compose, prof, vit, camera).getTextureNode()
    } else image = p.getTextureNode('output')
    const halo: N = complet ? bloom(image, 0.05, 0.55, 0.0) : null
    this.pipeline.outputNode = Fn(() => {
      const c = image.sample(screenUV).rgb.toVar()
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
    this.nettete.value = 0.6 * s
    this.passe.setResolutionScale(s)
    this.compose?.setResolutionScale(s)
    if (this.ao) this.ao.resolutionScale = s * 0.5
  }

  /** Prépare les programmes d'un objet pour la passe principale. */
  compile(objet: THREE.Object3D, scene: THREE.Scene, camera: THREE.Camera) {
    const r = this.r, avant = r.getRenderTarget(), m = r.getMRT()
    this.passe._setupRenderTarget?.(r)
    r.setRenderTarget(this.passe.renderTarget)
    r.setMRT(this.passe.getMRT())
    const ctx = r.contextNode
    if (this.passe.contextNode) r.contextNode = this.passe._getContextNode(r)
    const p = r.compileAsync(objet, camera, scene)
    r.setRenderTarget(avant)
    r.setMRT(m)
    r.contextNode = ctx
    return p
  }

  dessine() {
    this.phase.value = (this.phase.value + 1) % 61
    this.pipeline.render()
  }
}
