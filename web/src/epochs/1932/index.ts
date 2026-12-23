import type { EpochSkin } from '..'

// Habillage neutre, en attendant celui de l'époque.
const skin: EpochSkin = {
  code: '1932',
  look: 'neutral',
  label: { fr: 'Années 1930', de: '1930er Jahre' },
  short: '1932',
  light: { sunStrength: 3.8, sunColor: [1, 0.95, 0.85], sunAz: 205, sunEl: 55, sunAngle: 0.5, exposure: 1.35, haze: 0.0006 },
  grade: { contrast: 1.04, saturation: 0.88, shadows: [0.01, 0.01, 0.01], highlights: [1, 0.99, 0.965], grain: 0.018, vignette: 0.05 },
  sound: null,
}
export default skin
