// Chargement : téléchargements en parallèle, décodage hors du fil principal, ajout un GLB à la fois.
import * as THREE from 'three'
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { Decor, Lumiere, SceneFile } from './types'

type Element = SceneFile['glb'][number]
interface Brut {
  glb: ArrayBuffer
  cartes?: Partial<Record<Lumiere, THREE.Texture>>
}

/** Laisse passer n images à l'écran. */
export const images = (n: number) =>
  new Promise<void>((ok) => {
    const f = () => (n-- > 0 && !document.hidden ? requestAnimationFrame(f) : ok())
    f()
  })

async function insiste<T>(f: () => Promise<T>): Promise<T> {
  for (let i = 0; ; i++)
    try {
      return await f()
    } catch (e) {
      if (i >= 2) throw e
      await new Promise((r) => setTimeout(r, 400 * 3 ** i))
    }
}

export class Chargement {
  private gltf = new GLTFLoader()
  private ktx: Promise<THREE.Loader<THREE.Texture>> | null = null
  private recus = new Map<string, number>()
  scene!: SceneFile
  progres: (premiere: number, tout: number) => void = () => {}

  constructor(
    readonly base: string,
    private decor: () => Decor,
    private rendu: () => unknown,
  ) {
    MeshoptDecoder.useWorkers?.(2)
    this.gltf.setMeshoptDecoder(MeshoptDecoder)
  }

  async liste(): Promise<SceneFile> {
    const r = await insiste(() => fetch(this.base + 'scene.json', { cache: 'no-cache' }))
    // Vite rend une page à la place d'un fichier absent.
    if (!r.ok || /html/.test(r.headers.get('content-type') ?? '')) throw new Error(`scene.json : ${r.ok ? 'absent' : r.status}`)
    const s = (await r.json()) as SceneFile
    if (s.version !== 1) throw new Error(`scene.json : version ${s.version} inconnue`)
    return (this.scene = s)
  }

  private avance(e: Element, n: number) {
    this.recus.set(e.fichier, n)
    let p = 0, pt = 0, t = 0, tt = 0
    for (const g of this.scene.glb) {
      const r = Math.min(g.octets, this.recus.get(g.fichier) ?? 0)
      t += r
      tt += g.octets
      if (g.premiere) (p += r), (pt += g.octets)
    }
    this.progres(pt ? p / pt : 1, tt ? t / tt : 1)
  }

  private async octets(e: Element): Promise<ArrayBuffer> {
    return insiste(async () => {
      const r = await fetch(this.base + e.fichier)
      if (!r.ok || !r.body) throw new Error(`${e.fichier} : ${r.status}`)
      const bouts: Uint8Array[] = []
      let n = 0
      for (const l = r.body.getReader(); ; ) {
        const { done, value } = await l.read()
        if (done) break
        bouts.push(value)
        this.avance(e, (n += value.length))
      }
      this.avance(e, e.octets)
      const a = new Uint8Array(n)
      let k = 0
      for (const b of bouts) a.set(b, k), (k += b.length)
      return a.buffer
    })
  }

  /** Carte de lumière cuite : décodée hors du fil principal, posée sur UV1. */
  private async carte(f: string): Promise<THREE.Texture> {
    let t: THREE.Texture
    if (/\.ktx2$/i.test(f)) t = await (await this.compresse()).loadAsync(this.base + f)
    else {
      const l = new THREE.ImageBitmapLoader()
      l.setOptions({ premultiplyAlpha: 'none', colorSpaceConversion: 'none', imageOrientation: 'none' })
      t = new THREE.Texture(await insiste(() => l.loadAsync(this.base + f)))
      t.needsUpdate = true
    }
    t.flipY = false
    t.channel = 1
    return t
  }

  private compresse() {
    return (this.ktx ??= import('three/examples/jsm/loaders/KTX2Loader.js').then(({ KTX2Loader }) => {
      return new KTX2Loader().detectSupport(this.rendu() as THREE.WebGLRenderer)
    }))
  }

  private async prends(e: Element): Promise<Brut> {
    const noms = Object.entries(e.cartes ?? {}) as [Lumiere, string][]
    const [glb, ...cartes] = await Promise.all([this.octets(e), ...noms.map(([, f]) => this.carte(f))])
    return { glb, cartes: noms.length ? Object.fromEntries(noms.map(([l], i) => [l, cartes[i]])) : undefined }
  }

  private async ajoute(e: Element, b: Brut) {
    if (!this.gltf.ktx2Loader && contientKtx(b.glb)) this.gltf.setKTX2Loader((await this.compresse()) as never)
    const { scene } = await this.gltf.parseAsync(b.glb, this.base)
    await images(1)
    await this.decor().ajoute(scene, b.cartes, e.echelle)
    await images(2)
  }

  async collision(): Promise<THREE.Object3D> {
    const b = await insiste(async () => {
      const r = await fetch(this.base + this.scene.collision)
      if (!r.ok) throw new Error(`${this.scene.collision} : ${r.status}`)
      return r.arrayBuffer()
    })
    return (await this.gltf.parseAsync(b, this.base)).scene
  }

  /** Les GLB de la première image d'abord ; les autres se téléchargent dès que le réseau est libre. */
  charge(pret: Promise<unknown>): { premiere: Promise<void>; tout: Promise<string[]> } {
    const un = this.scene.glb.filter((g) => g.premiere), deux = this.scene.glb.filter((g) => !g.premiere && !g.dernier)
    const bruts = un.map((e) => this.prends(e))
    for (const b of bruts) b.catch(() => {})
    const premiere = (async () => {
      await pret
      for (let i = 0; i < un.length; i++) await this.ajoute(un[i], await bruts[i])
    })()
    const tout = (async () => {
      await Promise.allSettled(bruts)
      // Deux téléchargements d'avance au plus : la mémoire reste mesurée.
      const file: Promise<Brut>[] = []
      const lance = (i: number) => {
        if (i < deux.length && !file[i]) (file[i] = this.prends(deux[i])).catch(() => {})
      }
      lance(0)
      lance(1)
      await premiere
      const rates: string[] = []
      // Un lot manquant ne ferme pas la rue.
      const rate = (f: string) => (e: unknown) => (console.error(e), void rates.push(f))
      for (let i = 0; i < deux.length; i++) {
        lance(i + 1)
        lance(i + 2)
        await file[i].then((b) => this.ajoute(deux[i], b)).catch(rate(deux[i].fichier))
        delete file[i]
      }
      const v = this.scene.vie, d = this.decor()
      if (v && d.anime)
        try {
          const g = await this.gltf.parseAsync(await this.octets({ ...v, premiere: false }), this.base)
          await d.anime(g.scene, g.animations)
        } catch (e) {
          rate(v.fichier)(e)
        }
      for (const g of this.scene.glb) if (g.dernier) await this.prends(g).then((b) => this.ajoute(g, b)).catch(rate(g.fichier))
      return rates
    })()
    tout.catch(() => {})
    return { premiere, tout }
  }
}

function contientKtx(b: ArrayBuffer) {
  const n = new DataView(b).getUint32(12, true)
  return new TextDecoder().decode(new Uint8Array(b, 20, n)).includes('KHR_texture_basisu')
}
