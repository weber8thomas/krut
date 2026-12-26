// Comparaison : une ligne verticale à tirer, 2026 à gauche et 1932 à droite.
export class Rideau {
  readonly boite = document.createElement('div')
  /** Place de la ligne, de 0 à 1 ; null hors comparaison. */
  part: number | null = null
  place = 0.5
  private poignee = document.createElement('div')

  constructor(private change: (part: number) => void) {
    const p = this.poignee
    this.boite.id = 'rideau'
    this.boite.hidden = true
    p.tabIndex = 0
    for (const [k, v] of Object.entries({ role: 'slider', 'aria-label': 'Limite entre 2026 et 1932', 'aria-valuemin': '0', 'aria-valuemax': '100' })) p.setAttribute(k, v)
    const nom = (t: string) => {
      const s = document.createElement('span')
      s.textContent = t
      return s
    }
    p.append(nom('2026'), nom('1932'))
    this.boite.append(p)
    p.addEventListener('pointerdown', (e) => {
      p.setPointerCapture(e.pointerId)
      e.preventDefault()
      p.focus({ preventScroll: true })
    })
    p.addEventListener('pointermove', (e) => {
      if (p.hasPointerCapture(e.pointerId)) this.vers(e.clientX / this.boite.clientWidth)
    })
    p.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: -0.02, ArrowRight: 0.02, Home: -1, End: 1 }[e.key]
      if (!d) return
      e.preventDefault()
      e.stopPropagation()
      this.vers(this.place + d)
    })
  }

  private vers(x: number) {
    this.change(Math.min(0.98, Math.max(0.02, x)))
  }

  montre(part: number | null) {
    this.part = part
    this.boite.hidden = part === null
    if (part === null) return
    this.place = part
    this.boite.style.setProperty('--x', `${(part * 100).toFixed(2)}%`)
    this.poignee.setAttribute('aria-valuenow', String(Math.round(part * 100)))
  }
}
