// ?bench : 20 s de marche automatique, puis un tableau à copier.
import * as THREE from 'three'
import type { Navigation } from '../nav'
import { OEIL } from '../nav/monde'
import { journal, LONGUE } from '../journal'
import type { Moteur } from '../types'
import { bouton, el } from './index'

const DUREE = 20

export interface Temps {
  premiere: number
  complete: number
  /** L'autre époque aussi. */
  tout: number
}

export class Banc {
  private courbe: THREE.CatmullRomCurve3
  private debut = -1
  private avant = 0
  private temps: number[] = []
  private caches = 0
  fini = false

  constructor(
    private nav: Navigation,
    private moteur: Moteur,
    private vue: HTMLCanvasElement,
  ) {
    const m = nav.monde_!
    m.prepare(1e4)
    // Du départ au point le plus éloigné, à l'écart des murs, puis retour partiel si la rue est courte.
    const a = m.cases[0], b = m.cases.reduce((x, c) => (c.aise >= 0.8 && Math.hypot(c.x - a.x, c.z - a.z) > Math.hypot(x.x - a.x, x.z - a.z) ? c : x), a)
    const ch = m.chemin(a, b), pts = ch.filter((_, i) => i % 6 === 0 || i === ch.length - 1).map((c) => new THREE.Vector3(c.x, c.y + OEIL, c.z))
    if (pts.length < 2) pts.push(pts[0].clone().add(new THREE.Vector3(0.1, 0, 0)))
    this.courbe = new THREE.CatmullRomCurve3(pts, false, 'centripetal')
  }

  /** À appeler avant nav.pas, avec l'heure de l'image. */
  pas(t: number) {
    if (this.fini) return
    if (this.debut < 0) this.debut = t + 1000 // une seconde de mise en route, non comptée
    const s = (t - this.debut) / 1000
    if (s >= 0) {
      if (this.avant) this.temps.push(t - this.avant)
      this.avant = t
      if (document.hidden) this.caches++
    }
    const u = THREE.MathUtils.clamp(s / DUREE, 0, 1), p = this.courbe.getPointAt(u), d = this.courbe.getTangentAt(Math.min(1, u))
    const az = (Math.atan2(d.x, -d.z) * 180) / Math.PI
    // Le regard balaie les façades, comme un passant.
    this.nav.va({ x: p.x, y: p.y, z: p.z, az: az + 38 * Math.sin(u * Math.PI * 6), el: 6 + 8 * Math.sin(u * Math.PI * 4) })
    if (s >= DUREE) this.fini = true
  }

  async tableau(racine: HTMLElement, t: Temps, refaire: () => void) {
    const tri = [...this.temps].sort((a, b) => b - a), moy = tri.reduce((a, b) => a + b, 0) / tri.length
    const lentes = tri.slice(0, Math.max(1, Math.round(tri.length / 100))), pire = lentes.reduce((a, b) => a + b, 0) / lentes.length
    const res = performance.getEntriesByType('resource') as PerformanceResourceTiming[]
    const poids = res.reduce((a, r) => a + r.encodedBodySize, 0), reseau = res.reduce((a, r) => a + r.transferSize, 0)
    const n = (v: number, d = 1) => v.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d })
    const m = this.moteur.mesures(), ch = journal.bilan(true), re = journal.bilan(false), nes = journal.total
    const longues = (x: typeof ch) => (x.nombre ? `${x.nombre}, la pire ${n(x.pire, 0)} ms (${x.causes})` : 'aucune')
    const lignes: [string, string][] = [
      ['Première image', `${n(t.premiere / 1000)} s`],
      ['Scène complète', `${n(t.complete / 1000)} s`],
      ...(t.tout - t.complete > 500 ? [['Les deux époques', `${n(t.tout / 1000)} s`] as [string, string]] : []),
      ['Poids téléchargé', `${n(poids / 1e6)} Mo${reseau < poids * 0.5 ? ' (en partie déjà en cache)' : ''}`],
      [`Chargement : images de plus de ${LONGUE} ms`, longues(ch)],
      [`Marche : images de plus de ${LONGUE} ms`, longues(re)],
      ['Créés pendant la marche', `${nes.programmes + nes.prepares} programmes, ${nes.textures} textures, ${n(nes.octets / 1e6)} Mo envoyés`],
      ['Images par seconde, moyenne', n(1000 / moy)],
      ['Images par seconde, 1 % les plus lentes', n(1000 / pire)],
      ['Image la plus longue', `${n(tri[0], 0)} ms`],
      ['Définition calculée', `${this.vue.width} × ${this.vue.height} (fenêtre ${innerWidth} × ${innerHeight}, écran × ${n(devicePixelRatio, 1)})`],
      ['API graphique', this.moteur.api === 'webgpu' ? 'WebGPU' : 'WebGL 2'],
      ['Carte graphique', carte()],
      ['Dernière image', `${m.appels} appels, ${n(m.triangles, 0)} triangles, ${n(m.ms)} ms de calcul`],
      ['Navigateur', navigateur()],
    ]
    if (this.caches) lignes.push(['Attention', 'onglet caché pendant la mesure : à refaire'])
    const texte = lignes.map(([a, b]) => `${a} : ${b}`).join('\n')
    const copie = bouton(['Copier'], () => {
      navigator.clipboard.writeText(texte).then(
        () => (copie.textContent = 'Copié'),
        () => {
          // Copie refusée : on sélectionne le tableau.
          getSelection()!.selectAllChildren(boite.querySelector('table')!)
          copie.textContent = 'Sélectionné : copiez avec Cmd C'
        },
      )
    }, { class: 'lien' })
    const boite = el('section', { id: 'banc', 'aria-label': 'Résultat de la mesure' }, el('div', {},
      el('h2', {}, 'Mesure de fluidité'),
      el('table', {}, ...lignes.map(([a, b]) => el('tr', {}, el('th', { scope: 'row' }, a), el('td', {}, b)))),
      copie,
      bouton(['Refaire'], refaire, { class: 'lien' }),
      bouton(['Entrer dans la rue'], () => {
        boite.remove()
        delete racine.dataset.banc
        const c = this.nav.monde_!.cases[0]
        this.nav.descend(c, this.nav.monde_!.axe(c.x, c.z, 160))
        this.vue.focus()
      }, { class: 'lien' }),
    ))
    racine.append(boite)
    copie.focus()
    return texte
  }
}

function carte(): string {
  const g = document.createElement('canvas').getContext('webgl2')
  const e = g?.getExtension('WEBGL_debug_renderer_info')
  const r = g ? String(g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER)) : 'inconnue'
  g?.getExtension('WEBGL_lose_context')?.loseContext()
  return r
}

function navigateur(): string {
  const u = navigator.userAgent
  const m = /(Edg|Firefox|Chrome|Version)\/(\d+)/g
  const v = Object.fromEntries([...u.matchAll(m)].map((x) => [x[1], x[2]]))
  return v.Edg ? `Edge ${v.Edg}` : v.Firefox ? `Firefox ${v.Firefox}` : v.Chrome ? `Chrome ${v.Chrome}` : v.Version ? `Safari ${v.Version}` : u
}
