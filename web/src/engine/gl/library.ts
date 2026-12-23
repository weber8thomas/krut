// Bibliothèque de matières : lit public/textures/materials.json (nom -> fichiers, taille en mètres, drapeaux).
import * as THREE from 'three'
import type { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js'
import type { Tier } from '../types'

export interface MatDef {
  name: string
  /** Taille réelle d'une répétition, en mètres. */
  size: [number, number]
  /** Facteur qui ramène la moyenne de l'albédo à 1 : 2 pour une moyenne neutre de 0,5. */
  gain: number
  metalness: number
  roughness: number
  normal: number
  /** Variation à grande échelle : clarté, chaleur, rugosité, taille en mètres. */
  variation: [number, number, number, number]
  /** Mélange deux échantillons décalés pour casser la répétition. */
  mix: boolean
  alpha: boolean
  doubleSided: boolean
  kind: 'surface' | 'glass' | 'water' | 'leaf'
  files: { albedo?: string; normal?: string; orm?: string }
}

type Raw = Record<string, unknown>

const LOOSE = /^(enduit|pave_beton|asphalte|terre|herbe|gravier|bitume|vegetal|beton|ecorce)/
const METAL: Record<string, number> = { metal: 1, zinc: 1, cuivre: 1, bac_acier: 0.6, fer_forge: 0.4 }
const ROUGH: Record<string, number> = {
  verre: 0.03, eau: 0.05, metal: 0.4, zinc: 0.5, cuivre: 0.6, metal_peint: 0.45, bois_peint: 0.55, carrelage: 0.3, fer_forge: 0.55, enseigne: 0.4,
}

const num = (v: unknown, d: number) => (typeof v === 'number' ? v : d)

function parse(name: string, raw: Raw): MatDef {
  const f = (raw.files ?? {}) as Raw
  const pick = (k: string) => (typeof f[k] === 'string' ? (f[k] as string) : undefined)
  const s = raw.size ?? 2
  const size: [number, number] = Array.isArray(s) ? [Number(s[0]), Number(s[1] ?? s[0])] : [Number(s), Number(s)]
  const flags = (raw.flags ?? {}) as Raw
  const has = (k: string) => raw[k] === true || flags[k] === true || (Array.isArray(flags) && flags.includes(k))
  const v = (raw.variation ?? {}) as Raw
  const kind = name === 'verre' ? 'glass' : name === 'eau' ? 'water' : name === 'feuillage' ? 'leaf' : 'surface'
  const orm = pick('orm')
  return {
    name,
    size,
    gain: num(raw.gain, 2),
    // La carte ORM porte les valeurs absolues ; sans elle, la moyenne suffit.
    metalness: orm ? 1 : num(raw.metallic, METAL[name] ?? 0),
    roughness: orm ? 1 : num(raw.roughness, ROUGH[name] ?? 0.88),
    normal: num(raw.normal, 1),
    variation: [num(v.value, kind === 'surface' ? 0.08 : 0), num(v.hue, 0.01), num(v.rough, 0), num(v.scale, 5)],
    mix: typeof v.hex === 'boolean' ? v.hex : LOOSE.test(name),
    alpha: has('alpha') || kind === 'leaf',
    doubleSided: has('double_sided') || kind === 'leaf' || name === 'tissu',
    kind,
    files: { albedo: pick('albedo'), normal: pick('normal'), orm },
  }
}

function pixel(r: number, g: number, b: number, srgb = false, a = 255) {
  const t = new THREE.DataTexture(new Uint8Array([r, g, b, a]), 1, 1)
  if (srgb) t.colorSpace = THREE.SRGBColorSpace
  t.needsUpdate = true
  return t
}

/** Bruit périodique basse fréquence, quatre canaux. */
function noiseTexture(n = 256) {
  let seed = 7
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296)
  const data = new Float32Array(n * n * 4)
  for (let c = 0; c < 4; c++) {
    let amp = 0.5
    for (const cells of [4, 8, 16, 32, 64]) {
      const g = Array.from({ length: cells * cells }, rnd)
      for (let y = 0; y < n; y++)
        for (let x = 0; x < n; x++) {
          const fx = (x / n) * cells, fy = (y / n) * cells
          const ix = Math.floor(fx), iy = Math.floor(fy)
          const s = (t: number) => t * t * (3 - 2 * t)
          const u = s(fx - ix), v = s(fy - iy)
          const at = (i: number, j: number) => g[(j % cells) * cells + (i % cells)]
          data[(y * n + x) * 4 + c] += amp * ((at(ix, iy) * (1 - u) + at(ix + 1, iy) * u) * (1 - v) + (at(ix, iy + 1) * (1 - u) + at(ix + 1, iy + 1) * u) * v)
        }
      amp *= 0.55
    }
  }
  const out = new Uint8Array(n * n * 4)
  for (let c = 0; c < 4; c++) {
    let lo = Infinity, hi = -Infinity
    for (let i = c; i < data.length; i += 4) (lo = Math.min(lo, data[i])), (hi = Math.max(hi, data[i]))
    for (let i = c; i < data.length; i += 4) out[i] = ((data[i] - lo) / (hi - lo)) * 255
  }
  const t = new THREE.DataTexture(out, n, n)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.minFilter = THREE.LinearMipmapLinearFilter
  t.magFilter = THREE.LinearFilter
  t.generateMipmaps = true
  t.needsUpdate = true
  return t
}

export class Library {
  readonly noise = noiseTexture()
  private white = pixel(188, 188, 188, true) // 0,5 en linéaire
  /** Matière découpée dont l'image n'est pas encore là : rien, plutôt que des cartes pleines. */
  private clear = pixel(188, 188, 188, true, 0)
  private flat = pixel(128, 128, 255)
  private full = pixel(255, 255, 255)
  private defs = new Map<string, MatDef>()
  private cache = new Map<string, { value: THREE.Texture }>()
  private base = ''
  private ktx: Promise<KTX2Loader> | null = null
  private bitmaps = new THREE.ImageBitmapLoader()
  /** cutout : la texture découpe la matière, donc aussi son ombre. */
  onLoad: (cutout: boolean) => void = () => {}

  constructor(
    private renderer: THREE.WebGLRenderer,
    private tier: Tier,
  ) {
    // Lightmaps : v vers le bas comme dans le glTF, donc pas de retournement.
    this.bitmaps.setOptions({ imageOrientation: 'none', premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
  }

  async init(url: string) {
    this.base = url.replace(/[^/]*$/, '')
    try {
      const r = await fetch(url)
      if (!r.ok || !r.headers.get('content-type')?.includes('json')) return void console.warn('materials.json introuvable : matières unies')
      const j = (await r.json()) as Raw
      const m = (j.materials as Raw) ?? j
      // Deux jeux de textures : complet, ou allégé pour les petits appareils.
      const sets = j.sets as Record<string, string> | undefined
      this.base += sets?.[this.tier === 'low' ? 'lite' : 'full'] ?? ''
      for (const [k, v] of Object.entries(m)) if (v && typeof v === 'object' && !Array.isArray(v)) this.defs.set(k, parse(k, v as Raw))
    } catch (e) {
      // Sans bibliothèque, les matières restent unies : la teinte suffit.
      console.warn('materials.json illisible', e)
    }
  }

  get(name: string): MatDef {
    let d = this.defs.get(name)
    if (!d) {
      // Une matière inconnue s'affiche unie : sans ce message, la panne passe inaperçue.
      console.warn(`matière « ${name} » absente de materials.json`)
      this.defs.set(name, (d = parse(name, {})))
    }
    return d
  }

  /** Références partagées : la texture remplace la valeur neutre dès qu'elle est chargée. */
  maps(def: MatDef) {
    return {
      albedo: this.load(def.files.albedo, def.alpha && def.files.albedo ? this.clear : this.white, true, def.alpha),
      normal: this.load(def.files.normal, this.flat, false),
      orm: this.load(def.files.orm, this.full, false),
    }
  }

  private load(file: string | undefined, fallback: THREE.Texture, srgb: boolean, cutout = false) {
    if (!file) return { value: fallback }
    let ref = this.cache.get(file)
    if (ref) return ref
    this.cache.set(file, (ref = { value: fallback }))
    const target = ref
    this.fetchTexture(this.base + file, srgb)
      .then((t) => {
        t.wrapS = t.wrapT = THREE.RepeatWrapping
        t.anisotropy = Math.min(this.tier === 'high' ? 12 : 4, this.renderer.capabilities.getMaxAnisotropy())
        this.renderer.initTexture(t)
        target.value = t
        this.onLoad(cutout)
      })
      .catch((e) => console.warn('texture', file, e))
    return ref
  }

  private async fetchTexture(url: string, srgb: boolean): Promise<THREE.Texture> {
    if (url.endsWith('.ktx2')) {
      this.ktx ??= import('three/examples/jsm/loaders/KTX2Loader.js').then(({ KTX2Loader }) => new KTX2Loader().detectSupport(this.renderer))
      const t = await (await this.ktx).loadAsync(url)
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace
      t.needsUpdate = true
      return t
    }
    return this.image(url, srgb, true)
  }

  /** Image ordinaire, décodée hors du fil principal. */
  async image(url: string, srgb: boolean, mipmaps: boolean): Promise<THREE.Texture> {
    const t = new THREE.Texture(await this.bitmaps.loadAsync(url))
    t.flipY = false
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace
    t.generateMipmaps = mipmaps
    t.minFilter = mipmaps ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter
    t.needsUpdate = true
    return t
  }
}
