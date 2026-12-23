import type { EpochSkin } from '..'
import './skin.css'

// Carte postale « Gruß aus Straßburg », chromolithographie.
const skin: EpochSkin = {
  code: '1895',
  look: 'neutral 1895',
  label: { fr: '1895', de: '1895' },
  short: '1895',
  light: { sunStrength: 3.4, sunColor: [1, 0.9, 0.74], sunAz: 112, sunEl: 33, sunAngle: 0.7, exposure: 1.5, haze: 0.00075 },
  // Encre un peu passée, papier crème dans les blancs.
  grade: { contrast: 1.02, saturation: 0.94, shadows: [0.022, 0.014, 0.006], highlights: [1.0, 0.978, 0.93], grain: 0.022, vignette: 0.05 },
  heading: { main: 'Gruß aus Straßburg', sub: 'Krutenau', lang: 'de' },
  sound: null,
}
export default skin
