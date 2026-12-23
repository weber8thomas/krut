import type { EpochSkin } from '..'

// Habillage neutre, en attendant celui de l'époque.
const skin: EpochSkin = {
  code: '1978',
  look: 'neutral',
  label: { fr: '1978', de: '1978' },
  short: '1978',
  light: { sunStrength: 3.5, sunColor: [1, 0.89, 0.72], sunAz: 222, sunEl: 29, sunAngle: 0.6, exposure: 1.4, haze: 0.0006 },
  grade: { contrast: 1.01, saturation: 1.02, shadows: [0.02, 0.012, 0.016], highlights: [1, 0.985, 0.95], grain: 0.014, vignette: 0.03 },
  sound: null,
}
export default skin
