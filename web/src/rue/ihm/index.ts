// Interface de la rue : les deux époques, un bouton ciel/rue, la lumière, l'aide, les sources.
import * as THREE from 'three'
import type { Navigation } from '../nav'
import type { Epoque, Lumiere, SceneFile } from '../types'
import { credits, type Source } from './credits'
import { mac, marche, surClavier, touche } from './clavier'
import { Rideau } from './rideau'
import './style.css'

type Enfant = Node | string
export function el<K extends keyof HTMLElementTagNameMap>(nom: K, a: Record<string, string> = {}, ...e: Enfant[]): HTMLElementTagNameMap[K] {
  const n = document.createElement(nom)
  for (const [k, v] of Object.entries(a)) n.setAttribute(k, v)
  n.append(...e)
  return n
}
export function bouton(texte: Enfant[], f: () => void, a: Record<string, string> = {}) {
  const b = el('button', { type: 'button', ...a }, ...texte)
  // Après un clic de souris, le clavier revient à la vue.
  b.addEventListener('click', (e) => {
    f()
    if (e.detail) b.blur()
  })
  return b
}

const LUMIERES: Record<Lumiere, string> = { soleil: 'Après-midi ensoleillé', couvert: 'Temps couvert' }
const SVG = 'http://www.w3.org/2000/svg'
const TOUR = 28

export class Interface {
  readonly vue = el('canvas', { id: 'vue', tabindex: '0', role: 'application', 'aria-label': 'Rue du Jeu-de-Paume en 3D.' })
  lumiere: Lumiere = 'soleil'
  surLumiere: (l: Lumiere) => void = () => {}
  surEpoque: (e: Epoque) => void = () => {}
  /** Part de 2026 à l'écran ; null : fin de la comparaison. */
  surCompare: (part: number | null) => void = () => {}
  readonly rideau = new Rideau((p) => this.surCompare(p))
  private montree: Epoque = '2026'
  private annees: Record<Epoque, HTMLButtonElement>
  private etats: Record<Epoque, string> = { '2026': '', '1932': '' }
  private attendue: Epoque | null = null
  private bCompare: HTMLButtonElement
  private figee = el('canvas', { id: 'figee', 'aria-hidden': 'true' })
  private nav!: Navigation
  private voile = el('div', { id: 'voile' })
  private progres = el('div', { id: 'progres', role: 'progressbar', 'aria-label': 'Chargement', 'aria-valuemin': '0', 'aria-valuemax': '100' })
  private aide = el('p', { id: 'aide', role: 'status' })
  private message = el('div', { id: 'message', role: 'alert', hidden: '' })
  private panneau = el('section', { id: 'panneau', hidden: '' })
  private svg = document.createElementNS(SVG, 'svg')
  private trace = document.createElementNS(SVG, 'path')
  private note = document.createElementNS(SVG, 'text')
  private bCiel: HTMLButtonElement
  private bLumiere: HTMLButtonElement
  private bAide: HTMLButtonElement
  private bSources: HTMLButtonElement
  private ouvert: HTMLButtonElement | null = null
  private pose = el('pre')
  private vus = new Set<string>()
  private minuterie = 0

  constructor(private racine: HTMLElement) {
    this.svg.id = 'repere'
    this.svg.setAttribute('aria-hidden', 'true')
    this.note.textContent = 'Descendre ici'
    this.svg.append(this.trace, this.note)
    this.bCiel = bouton([], () => this.nav?.bascule(), { class: 'ciel', 'aria-keyshortcuts': 'C Space' })
    this.bLumiere = bouton([], () => this.changeLumiere(), { 'aria-keyshortcuts': 'L' })
    this.bAide = bouton(['Aide'], () => this.montre(this.bAide), { 'aria-expanded': 'false', 'aria-controls': 'panneau' })
    this.bSources = bouton(['Sources'], () => this.montre(this.bSources), { 'aria-expanded': 'false', 'aria-controls': 'panneau' })
    this.bCompare = bouton(['Comparer', el('kbd', {}, 'R')], () => this.changeCompare(), { 'aria-keyshortcuts': 'R', 'aria-pressed': 'false', hidden: '' })
    const annee = (e: Epoque) => bouton([e], () => this.surEpoque(e), { 'aria-keyshortcuts': 'E', disabled: '' })
    this.annees = { '2026': annee('2026'), '1932': annee('1932') }
    const barre = el('nav', { 'aria-label': 'Commandes' }, this.bSources, this.bAide, this.bCompare, this.bLumiere, this.bCiel)
    for (const b of barre.querySelectorAll('button')) b.disabled = true
    racine.dataset.mode = 'rue'
    racine.append(this.vue, this.figee, this.svg, this.voile, this.rideau.boite, el('header', {},
      el('div', { id: 'epoques', role: 'group', 'aria-label': 'Époque' }, this.annees['2026'], this.annees['1932']),
      el('h1', {}, 'Rue du Jeu-de-Paume, Strasbourg'),
      el('p', { id: 'mention' }, 'Restitution : couleurs et parties non photographiées supposées'),
    ), this.panneau, barre, this.aide, this.progres, this.message)
    this.libelles()
    surClavier(() => this.libelles())
    addEventListener('pointerdown', () => delete racine.dataset.clavier, true)
    addEventListener('keydown', (e) => {
      if (e.key === 'Tab') racine.dataset.clavier = '1'
      if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return
      if (e.key === 'Escape' && this.ouvert) this.montre(null)
      else if (!this.nav) return
      else if (e.key.toLowerCase() === 'e' && !this.annees['1932'].hidden) this.surEpoque(this.montree === '2026' ? '1932' : '2026')
      else if (e.key.toLowerCase() === 'r') this.changeCompare()
      else if ((e.code === 'KeyL' || e.key.toLowerCase() === 'l')) this.changeLumiere()
    })
  }

  /** La navigation est prête : les boutons répondent. */
  branche(nav: Navigation) {
    this.nav = nav
    for (const b of this.racine.querySelectorAll<HTMLButtonElement>('nav button')) b.disabled = b === this.bCompare
    nav.surMode = () => {
      this.racine.dataset.mode = nav.mode
      this.libelles()
      this.conseil(nav.mode)
    }
    nav.surGeste = () => this.cache()
    nav.surCapture = (oui) => (oui ? this.dit('Échap pour rendre la souris', 2500) : this.cache())
    nav.fondu = (f) => {
      this.voile.dataset.noir = '1'
      setTimeout(() => {
        f()
        delete this.voile.dataset.noir
      }, 140)
    }
  }

  libelles() {
    const ciel = this.racine.dataset.mode === 'ciel'
    this.bCiel.replaceChildren(ciel ? 'Redescendre dans la rue' : 'Vue du ciel', el('kbd', {}, touche('KeyC')))
    this.bLumiere.replaceChildren(LUMIERES[this.lumiere], el('kbd', {}, 'L'))
    this.bLumiere.setAttribute('aria-label', `Lumière : ${LUMIERES[this.lumiere]}. Changer.`)
    this.vue.setAttribute('aria-label', `Rue du Jeu-de-Paume en 3D. Flèches ou ${marche()} pour marcher, ${touche('KeyC')} pour monter et redescendre.`)
    for (const n of this.racine.querySelectorAll('[data-marche]')) n.textContent = marche()
    for (const n of this.racine.querySelectorAll('[data-ciel]')) n.textContent = touche('KeyC')
  }

  // --- Époques ---

  get epoque() {
    return this.montree
  }
  set epoque(e: Epoque) {
    this.montree = e
    this.racine.dataset.epoque = e
    this.ecrisAnnees()
    if (this.ouvert === this.bSources) this.remplis()
  }
  /** Les deux époques sont en ligne. */
  propose() {
    this.racine.dataset.choix = '1'
    this.annees['1932'].hidden = this.annees['2026'].hidden = false
    this.ecrisAnnees()
  }
  retire(e: Epoque) {
    this.annees[e].hidden = true
    this.bCompare.hidden = true
    this.attendue = null
    this.ecrisAnnees()
  }
  /** Avancement du chargement d'une époque, de 0 à 1. */
  charge(e: Epoque, p: number) {
    const t = p < 1 ? `${Math.floor(p * 100)} %` : ''
    if (t !== this.etats[e]) (this.etats[e] = t), this.ecrisAnnees()
  }
  /** Époque demandée, montrée dès qu'elle sera prête. */
  attend(e: Epoque | null) {
    this.attendue = e
    this.ecrisAnnees()
  }
  private ecrisAnnees() {
    const choix = !!this.racine.dataset.choix
    for (const e of ['2026', '1932'] as const) {
      const b = this.annees[e], actif = e === this.montree
      if (!choix && !actif) b.hidden = true
      if (!choix && actif) b.hidden = false
      b.disabled = !choix || !this.nav
      b.setAttribute('aria-pressed', String(actif))
      const etat = actif ? '' : this.etats[e] ? (this.attendue === e || this.etats[e] !== '0 %' ? this.etats[e] : '') : ''
      b.toggleAttribute('data-attend', this.attendue === e && !actif)
      b.replaceChildren(e, ...(actif || !choix ? [] : [etat ? el('small', {}, etat) : el('kbd', {}, 'E')]))
    }
  }
  comparable() {
    this.bCompare.hidden = false
    this.bCompare.disabled = false
  }
  private changeCompare() {
    if (this.bCompare.hidden || this.bCompare.disabled) return
    this.surCompare(this.rideau.part === null ? this.rideau.place : null)
    this.bCompare.setAttribute('aria-pressed', String(this.rideau.part !== null))
    if (this.rideau.part !== null) this.dit('Tirez la ligne : 2026 à gauche, 1932 à droite.', 5000)
  }
  /** Garde l'image présente par-dessus la suivante, et l'efface en fondu. */
  fige() {
    const c = this.figee, v = this.vue
    c.width = v.width
    c.height = v.height
    c.getContext('2d')!.drawImage(v, 0, 0)
    c.dataset.vu = '1'
    requestAnimationFrame(() => requestAnimationFrame(() => !this.tenue && delete c.dataset.vu))
  }
  private tenue = false
  /** Laisse l'image figée en place le temps d'un chargement. */
  tiens(oui: boolean) {
    this.tenue = oui
    if (!oui) delete this.figee.dataset.vu
  }

  private changeLumiere() {
    this.lumiere = this.lumiere === 'couvert' ? 'soleil' : 'couvert'
    this.libelles()
    this.surLumiere(this.lumiere)
  }

  // --- Conseils ---

  private dit(t: string | Enfant[], ms = 0) {
    clearTimeout(this.minuterie)
    this.aide.replaceChildren(...t)
    this.aide.dataset.vu = '1'
    if (ms) this.minuterie = window.setTimeout(() => this.cache(), ms)
  }
  private cache() {
    if (this.minuterie) clearTimeout(this.minuterie)
    delete this.aide.dataset.vu
  }
  /** Lettres de marche, tenues à jour si la disposition du clavier se précise. */
  private lettres = () => el('span', { 'data-marche': '' }, marche())
  /** Une fois par lieu et par visite ; disparaît au premier geste. */
  conseil(m: 'rue' | 'ciel') {
    this.cache()
    if (this.vus.has(m)) return
    this.vus.add(m)
    this.dit(
      m === 'rue'
        ? this.nav.clicPourAller
          ? 'Cliquez au sol pour y marcher. Glissez pour regarder.'
          : ['Glissez pour regarder, ou cliquez pour capturer la souris. ', this.lettres(), ' ou flèches pour marcher.']
        : 'Glissez pour tourner, clic droit pour déplacer, molette pour zoomer. Cliquez au sol pour y descendre.',
    )
  }

  // --- Chargement ---

  avance(p: number) {
    this.progres.style.setProperty('--p', p.toFixed(3))
    this.progres.setAttribute('aria-valuenow', String(Math.round(p * 100)))
  }
  premiereImage() {
    this.racine.dataset.pret = '1'
    this.conseil(this.nav.mode)
  }
  fini(rates: string[]) {
    this.avance(1)
    this.progres.dataset.fini = '1'
    if (rates.length) this.erreur(`Une partie du décor n’a pas pu être chargée (${rates.join(', ')}).`)
  }
  erreur(t: string) {
    this.message.hidden = false
    this.message.replaceChildren(el('p', {}, t), bouton(['Recharger la page'], () => location.reload(), { class: 'lien' }))
  }

  // --- Colonne ---

  private montre(b: HTMLButtonElement | null) {
    const avant = this.ouvert
    this.ouvert = b === avant ? null : b
    for (const x of [this.bAide, this.bSources]) x.setAttribute('aria-expanded', String(x === this.ouvert))
    this.panneau.hidden = !this.ouvert
    // À la touche Tab, on revient au bouton ; sinon le clavier commande de nouveau la marche.
    if (!this.ouvert) return (avant && this.racine.dataset.clavier ? avant : this.vue).focus({ preventScroll: true })
    this.nav.rends()
    this.cache()
    this.remplis()
    this.panneau.querySelector<HTMLElement>('[data-defile]')!.focus({ preventScroll: true })
  }

  private remplis() {
    const corps = el('div', { 'data-defile': '', tabindex: '0' }, ...(this.ouvert === this.bAide ? this.pageAide() : this.pageSources()))
    this.panneau.setAttribute('aria-label', this.ouvert === this.bAide ? 'Aide' : 'Sources')
    this.panneau.replaceChildren(bouton([], () => this.montre(null), { class: 'ferme', 'aria-label': 'Fermer' }), corps)
  }

  private pageAide(): Enfant[] {
    const table = (l: [string, Enfant | Enfant[]][]) => el('dl', {}, ...l.flatMap(([a, b]) => [el('dt', {}, a), el('dd', {}, ...(Array.isArray(b) ? b : [b]))]))
    const coche = (t: string, v: boolean, f: (v: boolean) => void) => {
      const i = el('input', { type: 'checkbox' })
      i.checked = v
      i.addEventListener('change', () => f(i.checked))
      return el('label', {}, i, t)
    }
    return [
      el('h2', {}, 'Aide'),
      el('h3', {}, 'Dans la rue'),
      table([
        ['Regarder', 'glisser, ou cliquer pour capturer la souris (Échap la rend)'],
        ['Marcher', [this.lettres(), ' ou flèches']],
        ['Tourner', 'flèches gauche et droite (pas de côté si la souris est capturée)'],
        ['Lever la tête', mac ? 'fn et flèches haut, bas' : 'Page haut et Page bas'],
        ['Courir', 'Maj'],
        ['Zoom', 'molette'],
      ]),
      ...(this.racine.dataset.choix
        ? [
            el('h3', {}, 'Époques'),
            table([
              ['Passer de 2026 à 1932', 'E, ou un clic sur l’année'],
              ...(this.bCompare.hidden ? [] : [['Comparer', 'R, puis tirer la ligne (ou flèches quand elle est choisie)'] as [string, string]]),
            ]),
          ]
        : []),
      el('h3', {}, 'Vue du ciel'),
      table([
        ['Monter, redescendre', [el('span', { 'data-ciel': '' }, touche('KeyC')), ' ou Espace']],
        ['Tourner', 'glisser, ou flèches gauche et droite'],
        ['Déplacer', ['clic droit ou Maj et glisser, ', this.lettres()]],
        ['Zoom', 'molette, + et −'],
        ['Descendre au repère', 'clic ou Entrée'],
      ]),
      el('h3', {}, 'Réglages'),
      coche('Balancement de la marche', this.nav.balancement, (v) => (this.nav.balancement = v)),
      coche('Cliquer au sol pour y marcher', this.nav.clicPourAller, (v) => (this.nav.clicPourAller = v)),
    ]
  }

  private pageSources(): Enfant[] {
    const lien = (u: string | undefined, t: string) => {
      const v = u?.split(/\s*;\s*/)[0]
      return v && /^https?:/.test(v) ? el('a', { href: v, target: '_blank', rel: 'noopener' }, t) : t
    }
    const ouverte = () => lien('https://www.etalab.gouv.fr/licence-ouverte-open-licence/', 'Licence Ouverte 2.0')
    const by = (l = '') => lien(`https://creativecommons.org/licenses/${/BY[A-Z-]*/i.exec(l)?.[0].toLowerCase()}/${/\d\.\d/.exec(l)?.[0] ?? '4.0'}/`, l)
    const fiches = (l: Source[]) => el('ul', {}, ...l.map((s) => el('li', {}, lien(s.url, s.nom), el('span', {}, [s.auteur, s.licence].filter(Boolean).join(', ')), ...(s.mention ? [el('details', {}, el('summary', {}, 'Texte de la licence'), el('p', {}, s.mention))] : []))))
    const { attributions, donnees, autres } = credits[this.montree], hier = this.montree === '1932'
    return [
      el('h2', {}, this.racine.dataset.choix ? `Sources, ${this.montree}` : 'Sources'),
      ...(attributions.length
        ? [
            el('h3', {}, 'Modèles 3D'),
            el(
              'ul',
              { 'data-by': '' },
              ...attributions.map((s) => el('li', {}, lien(s.url, s.nom), ', par ', el('b', {}, s.auteur ?? 'auteur inconnu'), ', ', by(s.licence), el('span', {}, `Modifié : ${s.modifications || 'adapté à la scène'}.`))),
            ),
          ]
        : []),
      ...(hier
        ? [
            el('h3', {}, 'Photos d’archives'),
            el('p', {}, 'Archives de la ville et de l’Eurométropole de Strasbourg, via ', lien('https://www.archi-wiki.org', 'Archi-Wiki'), '. Restitution : couleurs et parties non photographiées supposées.'),
          ]
        : []),
      el('h3', {}, hier ? 'Photos actuelles de la rue' : 'Photos de la rue'),
      el('p', {}, 'Ville et Eurométropole de Strasbourg, ', lien('https://panoramax.fr', 'Panoramax'), ', 2024 à 2026, ', ouverte(), '. Redressées et assemblées ; visages et plaques effacés.'),
      ...(donnees.length ? [el('h3', {}, 'Relevés et plans'), fiches(donnees)] : []),
      ...(autres.length ? [el('h3', {}, hier ? 'Textures, ciels et lettres' : 'Passants, textures, ciels et lettres'), fiches(autres)] : []),
    ]
  }

  // --- Contrôle ---

  debug(vues: SceneFile['vues'], va: (nom: string) => void) {
    this.racine.append(el('div', { id: 'debug' }, this.pose, ...Object.keys(vues).map((n) => bouton([n], () => va(n)))))
  }
  mesure(t: string) {
    if (this.pose.textContent !== t) this.pose.textContent = t
  }

  // --- Repère au sol ---

  private dernier = ''
  repere(camera: THREE.PerspectiveCamera, r: { x: number; y: number; z: number; az: number } | null) {
    let d = ''
    if (r) {
      const w = this.vue.clientWidth, h = this.vue.clientHeight, v = new THREE.Vector3()
      const loin = camera.position.distanceTo(v.set(r.x, r.y, r.z)), R = Math.max(0.35, loin * 0.018)
      const pt = (deg: number, k: number) => {
        const a = ((r.az + deg) * Math.PI) / 180
        v.set(r.x + Math.sin(a) * R * k, r.y + 0.03, r.z - Math.cos(a) * R * k).project(camera)
        return `${(((v.x + 1) / 2) * w).toFixed(1)} ${(((1 - v.y) / 2) * h).toFixed(1)}`
      }
      // Cercle au sol et pointe dans le sens du regard à l'arrivée.
      const p: string[] = []
      for (let i = 0; i <= TOUR; i++) p.push(pt(22 + (i / TOUR) * 316, 1))
      d = `M${p.join('L')}L${pt(0, 1.75)}Z`
      if (this.nav.mode === 'ciel') {
        const [x, y] = pt(180, 0).split(' ')
        this.note.setAttribute('x', x)
        this.note.setAttribute('y', String(+y + 44))
        this.note.style.display = ''
      } else this.note.style.display = 'none'
    } else this.note.style.display = 'none'
    if (d !== this.dernier) this.trace.setAttribute('d', (this.dernier = d))
  }
}
