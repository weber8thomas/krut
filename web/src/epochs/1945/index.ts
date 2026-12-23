import type { EpochSkin } from '..'

// Habillage neutre, en attendant celui de l'époque.
const skin: EpochSkin = {
  code: '1945',
  look: 'neutral',
  label: { fr: '1944-47', de: '1944-47' },
  short: '1945',
  light: { sunStrength: 0.5, sunColor: [1, 0.98, 0.95], sunAz: 170, sunEl: 30, sunAngle: 12, exposure: 1.35, haze: 0.0011 },
  grade: { contrast: 1, saturation: 0.72, shadows: [0.01, 0.012, 0.014], highlights: [0.985, 0.985, 0.98], grain: 0.02, vignette: 0.05 },
  sound: null,
}
export default skin
