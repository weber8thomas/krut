// Journal des images longues : ce que l'image faisait, et la cause probable de son retard.
/** Au-delà, l'image compte comme une saccade. */
export const LONGUE = 50

export interface Longue {
  ms: number
  cause: string
  /** Pendant le chargement, ou une fois tout en place. */
  charge: boolean
}

type Appareil = Record<string, (...a: unknown[]) => unknown> & { queue: Record<string, (...a: unknown[]) => unknown> }
const TRAVAUX = { programmes: 0, prepares: 0, textures: 0, octets: 0, tampons: 0 }

class Journal {
  /** Suivi détaillé, réservé à la mesure (?bench, ?debug). */
  actif = false
  charge = true
  images = 0
  longues: Longue[] = []
  /** Compte depuis la fin du chargement. */
  total = { ...TRAVAUX }
  private n = { ...TRAVAUX }
  private etapes = new Map<string, number>()
  private calcul = 0
  private memoire = 0

  /** Compte ce que three crée sur la carte graphique. */
  suis(appareil: unknown) {
    const d = appareil as Appareil | undefined
    if (!this.actif || !d?.queue) return
    const note = (o: Record<string, (...a: unknown[]) => unknown>, nom: string, f: (a: unknown[]) => void) => {
      const vrai = o[nom]?.bind(o)
      if (vrai) o[nom] = (...a) => (f(a), vrai(...a))
    }
    note(d, 'createRenderPipeline', () => this.n.programmes++)
    note(d, 'createComputePipeline', () => this.n.programmes++)
    note(d, 'createRenderPipelineAsync', () => this.n.prepares++)
    note(d, 'createTexture', () => this.n.textures++)
    note(d, 'createBuffer', () => this.n.tampons++)
    note(d.queue, 'writeTexture', (a) => (this.n.octets += (a[1] as ArrayBufferView).byteLength))
    note(d.queue, 'copyExternalImageToTexture', (a) => {
      const t = a[2] as { width?: number; height?: number } & number[]
      this.n.octets += (t.width ?? t[0]) * (t.height ?? t[1] ?? 1) * 4
    })
  }

  /** Mesure une étape de l'image en cours. */
  etape<T>(nom: string, f: () => T): T {
    if (!this.actif) return f()
    const t = performance.now()
    try {
      return f()
    } finally {
      this.etapes.set(nom, (this.etapes.get(nom) ?? 0) + performance.now() - t)
    }
  }

  /** Fin du calcul de l'image. */
  calcule(ms: number) {
    this.calcul = ms
  }

  /** Une image vient de finir, en `ms` : la classe si elle est longue, puis repart de zéro. */
  image(ms: number) {
    const m = (performance as { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? 0
    if (!document.hidden) {
      this.images++
      if (ms > LONGUE) this.longues.push({ ms, cause: this.cause(ms, this.memoire - m), charge: this.charge })
    }
    if (!this.charge) for (const k in this.n) this.total[k as keyof typeof TRAVAUX] += this.n[k as keyof typeof TRAVAUX]
    this.memoire = m
    this.calcul = 0
    this.etapes.clear()
    Object.assign(this.n, TRAVAUX)
  }

  private cause(ms: number, rendue: number): string {
    const n = this.n, longue = [...this.etapes].sort((a, b) => b[1] - a[1])[0]
    const pendant = longue && longue[1] > ms * 0.3 ? ` (${longue[0]})` : ''
    if (n.programmes) return `programmes graphiques créés sur le moment${pendant}`
    if (n.octets > 8e6) return `textures envoyées${pendant}`
    if (longue && longue[1] > ms * 0.3) return longue[0]
    if (this.calcul > ms * 0.5) return 'calcul de l’image'
    if (rendue > 8e6) return 'ramasse-miettes'
    if (n.prepares) return 'préparation des programmes'
    return this.actif && this.charge ? 'décodage du décor' : 'hors du moteur (navigateur, carte graphique ou autre programme)'
  }

  /** Causes des images longues, regroupées. */
  bilan(charge: boolean): { nombre: number; pire: number; causes: string } {
    const l = this.longues.filter((x) => x.charge === charge), m = new Map<string, number>()
    for (const x of l) m.set(x.cause, (m.get(x.cause) ?? 0) + 1)
    const causes = [...m].sort((a, b) => b[1] - a[1]).map(([c, k]) => `${k} × ${c}`).join(' ; ')
    return { nombre: l.length, pire: l.reduce((a, x) => Math.max(a, x.ms), 0), causes }
  }
}

export const journal = new Journal()
