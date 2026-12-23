// Formats échangés avec la chaîne de production : voir docs/CONTRAT.md.

export const EPOCHS = ['1895', '1913', '1932', '1945', '1978', '2026'] as const
export type EpochCode = (typeof EPOCHS)[number]

export interface EpochInfo {
  label?: { fr: string; de: string }
  /** az : degrés depuis le nord, sens horaire ; strength : éclairement perpendiculaire, unité de Cycles. */
  sun?: { az: number; el: number; strength?: number; color?: [number, number, number]; angle?: number }
  sky?: { color: [number, number, number]; strength: number }
}

export interface BatiInfo {
  id: string
  certainty?: number
  facades?: number
}

/** Fichiers par niveau de détail : tableau, ou objet { "0": ..., "2": ... }. */
export type ByLevel = (string | null)[] | Record<string, string>

export interface BlockMeta {
  id: string
  /** Repère local : x est, y nord, z haut. */
  bbox: [number, number, number, number, number, number]
  lod: ByLevel
  lightmap?: ByLevel | string
  /** Soleil précalculé, pour les petits appareils. */
  sunmap?: ByLevel | string
  lightmapScale?: number
  detail?: boolean
  buildings?: (BatiInfo | null)[]
}

export interface ModelIndex {
  epochs: Partial<Record<EpochCode, EpochInfo>>
  blocks: Partial<Record<EpochCode, BlockMeta[]>>
}

export type Tier = 'high' | 'mid' | 'low'

/** Dominante légère d'une époque, appliquée après le rendu. Neutre : voir NEUTRAL. */
export interface Grade {
  contrast: number
  saturation: number
  shadows: [number, number, number]
  highlights: [number, number, number]
  grain: number
  vignette: number
}

export const NEUTRAL: Grade = { contrast: 1, saturation: 1, shadows: [0, 0, 0], highlights: [1, 1, 1], grain: 0, vignette: 0 }

/** Lumière d'une époque quand index.json ne la précise pas. */
export interface Light {
  sunStrength: number
  sunColor: [number, number, number]
  /** Élévation d'où vient le soleil si index.json ne dit rien. */
  sunAz: number
  sunEl: number
  exposure: number
  /** Diamètre apparent du soleil, en degrés : grand sous un ciel couvert. */
  sunAngle: number
  /** Densité de brume, par mètre. */
  haze: number
}
