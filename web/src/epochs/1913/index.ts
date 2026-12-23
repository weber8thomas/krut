import type { EpochSkin } from '..'

// Habillage neutre, en attendant celui de l'époque.
const skin: EpochSkin = {
  code: '1913',
  look: 'neutral',
  label: { fr: '1913', de: '1913' },
  short: '1913',
  light: { sunStrength: 3.4, sunColor: [1, 0.86, 0.66], sunAz: 252, sunEl: 27, sunAngle: 0.8, exposure: 1.45, haze: 0.0007 },
  grade: { contrast: 1.02, saturation: 0.95, shadows: [0.014, 0.01, 0.006], highlights: [1, 0.985, 0.955], grain: 0.016, vignette: 0.04 },
  sound: null,
}
export default skin
