import type { EpochSkin } from '..'
import './skin.css'

// Plaques de rue émaillées, bilingues.
const skin: EpochSkin = {
  code: '2026',
  look: 'neutral 2026',
  label: { fr: 'Aujourd’hui', de: 'Heute' },
  short: '2026',
  light: { sunStrength: 3.6, sunColor: [1, 0.94, 0.86], sunAz: 196, sunEl: 47, sunAngle: 0.53, exposure: 1.35, haze: 0.00045 },
  grade: { contrast: 1.03, saturation: 1.03, shadows: [0, 0, 0.004], highlights: [1, 1, 1], grain: 0, vignette: 0 },
  sound: null,
}
export default skin
