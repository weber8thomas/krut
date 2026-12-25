// Fiches, images et sources, dérivées de data/ par scripts/data.mjs. Tout est facultatif.
import type { Bilingual } from './i18n'
import type { EpochCode } from './engine/types'

export interface State {
  from: number | null
  to: number | null
  certainty: number
  /** Une entrée par façade relevée ou reconstituée. */
  facades: { certainty: number }[]
  sources: string[]
  /** Images d'archives citées par les sources de cet état. */
  basis: string[]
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
  camera?: {
    x: number; y: number; z: number; az: number; pitch?: number; roll?: number; fov: number
    /** Décentrement du point principal, rapporté à la focale : droite et bas positifs. */
    sx?: number; sy?: number
    /** Écart moyen du calage, en pixels de la photo. */
    gap?: number
    certainty?: number; epoch?: EpochCode
  }
}
export interface Source {
  title: string
  /** Titre allemand, pour les enregistrements sonores. */
  title_de?: string
  author?: string
  date?: string
  url?: string
  licence?: string
}

/** Axe d'une rue : suites de coordonnées x, y du repère local. */
export interface Street {
  fr: string
  /** Nom porté jusqu'à une date. */
  old?: { to: number; fr: string }
  lines: number[][]
}

export class Data {
  streets: Street[] = []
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
    const [b, i, s, r] = await Promise.all([get('buildings.json', {}), get('images.json', {}), get('sources.json', {}), get<Street[]>('streets.json', [])])
    this.streets = r
    this.buildings = b
    this.images = i
    this.sources = s
  }

  /** Plan des six époques, chargé à la première ouverture. */
  async plan<T>(): Promise<T | null> {
    try {
      const r = await fetch(this.base + 'plan.json')
      return r.ok && r.headers.get('content-type')?.includes('json') ? await r.json() : null
    } catch {
      return null
    }
  }

  /** Rue la plus proche d'un point, à moins de `reach` mètres, avec le nom qu'elle portait. */
  streetAt(x: number, y: number, year: number, reach: number): string | null {
    let best: Street | null = null, d = reach * reach
    for (const s of this.streets)
      for (const l of s.lines)
        for (let i = 0; i + 3 < l.length; i += 2) {
          const ax = l[i], ay = l[i + 1], ux = l[i + 2] - ax, uy = l[i + 3] - ay
          const k = Math.min(1, Math.max(0, ((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy || 1)))
          const e = (x - ax - ux * k) ** 2 + (y - ay - uy * k) ** 2
          if (e < d) (d = e), (best = s)
        }
    if (!best) return null
    return best.old && year < best.old.to ? best.old.fr : best.fr
  }

  picture(id: string) {
    const p = this.images[id]
    return p ? { ...p, src: p.file ? new URL(p.file, this.base).href : undefined } : null
  }

  stateAt(b: Building, epoch: EpochCode): State | undefined {
    const y = Number(epoch)
    return b.states.find((s) => (s.from ?? -Infinity) <= y && y < (s.to ?? Infinity))
  }

  /**
   * Images d'un bâtiment pour une époque. `lead` : celle qui montre cet état, la plus proche en date,
   * de préférence citée par la reconstitution (`cited`). Une image d'avant ou d'après l'état ne passe jamais en tête.
   */
  imagesOf(b: Building, epoch: EpochCode): { lead: string | null; cited: boolean; others: string[] } {
    const st = this.stateAt(b, epoch), y = Number(epoch)
    const all = [...new Set([...(st?.basis ?? []), ...(b.images ?? [])])].filter((i) => this.images[i])
    const gap = (i: string) => Math.abs((this.images[i].year ?? 1e4) - y)
    const fit = all.filter((i) => {
      const v = this.images[i].year
      return st && v !== undefined && !/^plan/.test(i) && v >= (st.from ?? -Infinity) && v <= (st.to ?? Infinity)
    })
    const cited = fit.filter((i) => st!.basis.includes(i)), pool = cited.length ? cited : fit
    const lead = pool.sort((p, q) => Number(!this.images[p].file) - Number(!this.images[q].file) || gap(p) - gap(q))[0] ?? null
    return { lead, cited: cited.length > 0, others: all.filter((i) => i !== lead).sort((p, q) => (this.images[p].year ?? 0) - (this.images[q].year ?? 0)) }
  }

  /** Clé de data/sources.json, sans la précision qui suit les deux-points. */
  source(ref: string): { key: string; detail: string; source: Source | null } {
    const [key, ...rest] = ref.split(':')
    return { key, detail: rest.join(':'), source: this.sources[key] ?? null }
  }
}
