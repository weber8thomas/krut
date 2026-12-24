// Les six époques : même interface et même rendu partout, seuls le décor et l'année changent.
import type { EpochCode, Light } from './engine/types'

export interface Epoch {
  label: { fr: string; de: string }
  /** Affiché en grand et dans la liste : les chiffres dominent, les mots restent petits. */
  mark: { fr: string; de: string }
  /** Lumière de repli : celle d'index.json l'emporte, car les ombres précalculées en dépendent. */
  light: Light
  /** Ambiance sonore : fichier de public/sound, à venir. */
  sound: string | null
}

// Midi clair, commun à toutes : le rideau compare des bâtiments, pas des ambiances.
const NOON: Light = { sunStrength: 3.6, sunColor: [1, 0.94, 0.86], sunAz: 196, sunEl: 47, sunAngle: 0.53, exposure: 1.5, fill: 0.55, haze: 0.00045 }

const epoch = (fr: string, de = fr, mark = { fr, de }, light: Partial<Light> = {}): Epoch => ({ label: { fr, de }, mark, light: { ...NOON, ...light }, sound: null })

export const EPOCH: Record<EpochCode, Epoch> = {
  '1895': epoch('1895'),
  '1913': epoch('1913'),
  '1932': epoch('Années 1930', '1930er Jahre'),
  '1945': epoch('1944-47'),
  '1978': epoch('1978'),
  '2026': epoch('Aujourd’hui', 'Heute', { fr: '2026', de: '2026' }),
}
