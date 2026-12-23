// Habillage de chaque époque : lumière de repli, dominante légère, textes propres.
import type { EpochCode, Grade, Light } from '../engine/types'
import './neutral.css'
import e1895 from './1895'
import e1913 from './1913'
import e1932 from './1932'
import e1945 from './1945'
import e1978 from './1978'
import e2026 from './2026'

export interface EpochSkin {
  code: EpochCode
  /** Feuilles de style actives (data-skin). « neutral » seul : habillage provisoire. */
  look: string
  label: { fr: string; de: string }
  /** Millésime court, pour les timbres et plaques. */
  short: string
  light: Light
  grade: Grade
  /** Titre propre à l'époque ; sinon « Krutenau ». */
  heading?: { main: string; sub?: string; lang?: string }
  /** Ambiance sonore : fichier de public/sound, à venir. */
  sound: string | null
}

export const SKINS: Record<EpochCode, EpochSkin> = { '1895': e1895, '1913': e1913, '1932': e1932, '1945': e1945, '1978': e1978, '2026': e2026 }
