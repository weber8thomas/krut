// Fiches, images et sources, dérivées de data/ par scripts/data.mjs. Tout est facultatif.
import type { Bilingual } from './i18n'
import type { EpochCode } from './engine/types'

export interface State {
  from: number | null
  to: number | null
  certainty: number
  facades?: number
  sources: string[]
  note?: Bilingual
  ruin?: boolean
}
/** Fait daté, relevé dans les archives. Rédigé en français seulement. */
export interface Fact {
  year: number | string | null
  text: string
  certainty: number
  sources: string[]
}
export interface Building {
  id: string
  address?: string[]
  name?: Bilingual
  summary?: Bilingual
  images?: string[]
  states: State[]
  facts?: Fact[]
}
export interface Picture {
  /** Fichier du site, ou rien si l'image n'est pas hébergée. */
  file?: string
  title?: Bilingual
  date?: string
  year?: number
  credit?: string
  licence?: string
  url?: string
  width?: number
  height?: number
  /** Prise de vue retrouvée : repère local (x est, y nord, z haut), degrés. fov : angle vertical. */
  camera?: { x: number; y: number; z: number; az: number; pitch?: number; roll?: number; fov: number; certainty?: number; epoch?: EpochCode }
}
export interface Source {
  title: string
  author?: string
  date?: string
  url?: string
  licence?: string
}

export class Data {
  buildings: Record<string, Building> = {}
  images: Record<string, Picture> = {}
  sources: Record<string, Source> = {}
  /** Vrai pour le bloc d'essai : les fiches affichent alors la mention. */
  test = false

  constructor(private base: string) {}

  async load() {
    const get = async <T>(f: string, d: T): Promise<T> => {
      try {
        const r = await fetch(this.base + f)
        return r.ok && r.headers.get('content-type')?.includes('json') ? await r.json() : d
      } catch {
        return d
      }
    }
    const [b, i, s] = await Promise.all([get('buildings.json', {}), get('images.json', {}), get('sources.json', {})])
    this.buildings = b
    this.images = i
    this.sources = s
  }

  picture(id: string) {
    const p = this.images[id]
    return p ? { ...p, src: p.file ? new URL(p.file, this.base).href : undefined } : null
  }

  stateAt(b: Building, epoch: EpochCode): State | undefined {
    const y = Number(epoch)
    return b.states.find((s) => (s.from ?? -Infinity) <= y && y < (s.to ?? Infinity))
  }

  /** Clé de data/sources.json, sans la précision qui suit les deux-points. */
  source(ref: string): { key: string; detail: string; source: Source | null } {
    const [key, ...rest] = ref.split(':')
    return { key, detail: rest.join(':'), source: this.sources[key] ?? null }
  }
}
