// Interface : une seule pour les six époques. base.css tient la mécanique, look.css le dessin.
import '@fontsource/barlow-semi-condensed/latin-300.css'
import '@fontsource/barlow-semi-condensed/latin-400.css'
import '@fontsource/barlow-semi-condensed/latin-500.css'
import './base.css'
import './look.css'
import type { App } from '../app'
import type { Building, Picture, State } from '../data'
import { EPOCHS, type EpochCode } from '../engine/types'
import { EPOCH } from '../epochs'
import { getLang, isFallback, pick, t } from '../i18n'
import type { Strings } from '../i18n/fr'
import { h } from './dom'
import { Plan } from './plan'

/** Auteur ou fonds, puis licence, sans la répéter quand le crédit la porte déjà. */
const origin = (p: Picture) => [p.credit, p.credit?.includes(p.licence ?? '\0') ? '' : p.licence].filter(Boolean).join(', ')

/** « Années 1930 » : chiffres en grand, mots en petit. */
const bigYear = (text: string) => h('span', { class: text.length > 4 ? 'year long' : 'year' }, ...text.split(/(\d[\d-]*)/).filter((w) => w.trim()).map((w) => (/\d/.test(w) ? w : h('small', {}, w.trim()))))
const yearMark = (e: EpochCode) => bigYear(EPOCH[e].mark[getLang()])

/** Contenu de la colonne de droite. */
export type Panel = 'card' | 'gallery' | 'credits' | 'legend'

export class Ui {
  readonly canvas = h('canvas', { id: 'view', tabindex: 0 })
  readonly markers = h('div', { id: 'markers' })
  /** Fenêtre 3D : sa place et sa taille viennent de la feuille de style. */
  readonly stage = h('main', { id: 'stage' })
  private el: Record<string, HTMLElement> = {}
  private hintSeen = { air: false, walk: false }
  private toastTimer = 0
  private tip = h('div', { id: 'tip', hidden: true })
  private hover = { x: 0, y: 0, t: 0, done: true }
  private menu = false
  private coarse = matchMedia('(pointer: coarse)').matches
  private panel: Panel | null = null
  /** Élément à retrouver au clavier quand la colonne se ferme. */
  private opener: HTMLElement | null = null
  private yearShown: string | null = null
  private streetTick = 0
  private plan: Plan

  constructor(
    private root: HTMLElement,
    private app: App,
  ) {
    this.plan = new Plan(app)
  }

  build() {
    const { app, el } = this
    const btn = (id: string, on: () => void, ...kids: (Node | string)[]) => (el[id] = h('button', { id, type: 'button', onclick: on }, ...kids))
    el.title = h('h1', { id: 'title' })
    el.tools = h('nav', { id: 'tools' })
    el.tools.append(
      btn('b-plan', () => app.toggle('plan')),
      btn('b-photos', () => app.toggle('gallery')),
      btn('b-credits', () => app.toggle('credits')),
      btn('b-compare', () => app.toggleCompare()),
      btn('b-historian', () => app.toggle('historian')),
      btn('b-sound', () => app.toggleSound()),
      btn('b-lang', () => app.setLang(getLang() === 'fr' ? 'de' : 'fr')),
    )
    // Au téléphone, choisir un lien referme la liste.
    el.tools.addEventListener('click', () => this.setMenu(false))
    btn('b-menu', () => this.setMenu(!this.menu))
    el.year = h('p', { id: 'year', role: 'img' })
    el.street = h('span', { id: 'street' })
    el.place = h('div', { id: 'place' }, el.street, btn('go', () => app.go()))
    el.epochs = h('div', { id: 'epochs', role: 'radiogroup' })
    for (const e of EPOCHS) el.epochs.append(h('button', { type: 'button', role: 'radio', 'data-code': e, onclick: () => this.pickEpoch(e) }))
    el.epochs.addEventListener('keydown', (ev) => this.radioKeys(ev))
    el.curtain = h('div', { id: 'curtain', role: 'slider', tabindex: 0, 'aria-orientation': 'horizontal', 'aria-valuemin': 0, 'aria-valuemax': 100 }, h('div', { class: 'line' }))
    el.left = h('div', { class: 'side left' })
    el.right = h('div', { class: 'side right' })
    this.curtainInput(el.curtain)
    el.panel = h('aside', { id: 'panel', hidden: true })
    el.photo = h('div', { id: 'photo' })
    el.caption = h('div', { id: 'caption', hidden: true })
    el.hint = h('p', { id: 'hint', role: 'status' })
    el.toast = h('p', { id: 'toast', role: 'status' })
    el.joy = h('div', { id: 'joy' }, h('div', { class: 'stick' }))
    this.joystick(el.joy)
    el.loading = h('div', { id: 'loading' }, h('div', { class: 'bar' }, h('i')), h('p', { class: 'what' }))
    this.stage.append(this.canvas, el.photo, this.markers, el.curtain, el.left, el.right, this.tip)
    this.root.append(this.stage, this.plan.root, el.title, el['b-menu'], el.tools, el.loading, el.year, el.place, el.epochs, el.panel, el.caption, el.joy, el.hint, el.toast)
    // Le contour de la vue entière ne sert qu'au clavier : un clic ne doit pas encadrer l'image.
    addEventListener('keydown', (e) => e.key === 'Tab' && (this.root.dataset.keys = '1'), true)
    addEventListener('pointerdown', () => delete this.root.dataset.keys, true)
    this.canvas.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse') return
      Object.assign(this.hover, { x: e.clientX, y: e.clientY, t: performance.now(), done: e.buttons > 0 })
      this.tip.hidden = true
    })
    this.canvas.addEventListener('pointerleave', () => ((this.hover.done = true), (this.tip.hidden = true)))
    this.root.dataset.loading = '1'
    this.render()
  }

  private text(id: string, s: string) {
    if (this.el[id].textContent !== s) this.el[id].textContent = s
  }

  /** Remet tout à jour après un changement d'état. */
  render() {
    const { app, el, root } = this
    const L = getLang()
    const mode = app.photo ? 'photo' : (app.rig?.mode ?? 'air')
    root.dataset.epoch = app.epoch
    root.dataset.mode = mode
    root.dataset.menu = this.menu ? '1' : ''
    root.dataset.compare = app.compare ? '1' : ''
    root.dataset.historian = app.historian ? '1' : ''
    root.dataset.lang = L
    root.dataset.plan = app.plan ? '1' : ''
    document.title = t('pageTitle')
    this.canvas.setAttribute('aria-label', t('view'))
    this.text('title', t('title'))

    const have = app.available
    el.epochs.setAttribute('aria-label', t(app.compare ? 'compareWith' : 'epochs'))
    // Avec le rideau, la liste choisit l'époque de droite ; celle de gauche reste repérée.
    const current = app.compare?.epoch ?? app.epoch
    for (const b of el.epochs.children as HTMLCollectionOf<HTMLElement>) {
      const c = b.dataset.code as EpochCode, on = c === current, main = !!app.compare && c === app.epoch
      b.setAttribute('aria-checked', String(on))
      b.tabIndex = on ? 0 : -1
      b.toggleAttribute('disabled', !have.includes(c) || main)
      b.classList.toggle('pending', app.pending === c)
      b.classList.toggle('main', main)
      b.textContent = EPOCH[c].mark[L]
      // Sans modèle, ce n'est pas un bouton : ni trait, ni curseur, et on dit pourquoi.
      const none = !have.includes(c)
      b.classList.toggle('none', none)
      b.title = none ? t('notYet') : ''
      b.setAttribute('aria-label', none ? `${EPOCH[c].label[L]}, ${t('notYet')}` : EPOCH[c].label[L])
      if (on && this.yearShown !== `${app.epoch}/${L}`) b.scrollIntoView({ block: 'nearest', inline: 'center' })
    }
    this.renderYear()
    const tool = (id: string, k: keyof Strings, on?: boolean, show = true) => {
      this.text(id, t(k))
      if (on !== undefined) el[id].setAttribute('aria-pressed', String(on))
      el[id].hidden = !show
    }
    tool('b-plan', 'plan', app.plan)
    tool('b-photos', 'photos', app.gallery, Object.values(app.data?.images ?? {}).some((p) => p.camera))
    tool('b-credits', 'credits', app.credits)
    tool('b-compare', 'compare', !!app.compare, have.length > 1)
    tool('b-historian', 'historian', app.historian)
    tool('b-sound', 'sound', app.sound.on, app.sound.available(app.epoch))
    tool('b-lang', 'otherLang')
    el['b-lang'].lang = L === 'fr' ? 'de' : 'fr'
    this.text('b-menu', t(this.menu ? 'close' : 'menu'))
    el['b-menu'].setAttribute('aria-expanded', String(this.menu))
    this.text('go', t(mode === 'photo' ? 'photoLeave' : mode === 'walk' ? 'ascend' : 'descend'))

    this.renderCompare()
    this.plan.render()
    this.renderPanel()
    this.renderPhoto()
    this.renderHint()
    this.streetTick = 0
  }

  private setMenu(on: boolean) {
    if (this.menu === on) return
    this.menu = on
    this.render()
  }

  private pickEpoch(e: EpochCode) {
    if (this.app.compare) this.app.toggleCompare(e)
    else this.app.setEpoch(e)
  }

  /** L'ancienne année s'efface pendant que la nouvelle paraît, au rythme du décor. */
  private renderYear() {
    const { app, el } = this
    el.year.setAttribute('aria-label', EPOCH[app.epoch].label[getLang()])
    const key = `${app.epoch}/${getLang()}`
    if (this.yearShown === key) return
    const old = el.year.querySelector('.year:not(.out)')
    el.year.querySelector('.out')?.remove()
    if (old && this.yearShown?.split('/')[0] !== app.epoch && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      old.classList.add('out')
      window.setTimeout(() => old.remove(), 950)
    } else old?.remove()
    this.yearShown = key
    el.year.append(yearMark(app.epoch))
  }

  private radioKeys(ev: KeyboardEvent) {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key]
    if (!d) return
    ev.preventDefault()
    ev.stopPropagation()
    const { app } = this, list = app.available.filter((e) => !app.compare || e !== app.epoch), i = list.indexOf(app.compare?.epoch ?? app.pending ?? app.epoch)
    const c = list[(i + d + list.length) % list.length]
    this.pickEpoch(c)
    this.el.epochs.querySelector<HTMLElement>(`[data-code="${c}"]`)?.focus()
  }

  // --- Rideau ---

  private renderCompare() {
    const { app, el } = this
    const c = app.compare
    for (const k of ['curtain', 'left', 'right']) el[k].hidden = !c
    if (!c) return
    el.curtain.setAttribute('aria-label', t('curtain'))
    el.left.replaceChildren(yearMark(app.epoch))
    el.right.replaceChildren(yearMark(c.epoch))
    this.placeCurtain()
  }

  placeCurtain() {
    const c = this.app.compare
    if (!c) return
    this.stage.style.setProperty('--split', `${(c.split * 100).toFixed(2)}%`)
    this.el.curtain.setAttribute('aria-valuenow', String(Math.round(c.split * 100)))
  }

  private curtainInput(el: HTMLElement) {
    const move = (e: PointerEvent) => {
      const r = this.canvas.getBoundingClientRect()
      this.app.setSplit((e.clientX - r.left) / r.width, true)
    }
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId)
      el.addEventListener('pointermove', move)
    })
    for (const k of ['pointerup', 'pointercancel'] as const) el.addEventListener(k, () => el.removeEventListener('pointermove', move))
    el.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: -0.02, ArrowRight: 0.02, Home: -1, End: 1 }[e.key]
      if (!d) return
      e.preventDefault()
      e.stopPropagation()
      this.app.setSplit((this.app.compare?.split ?? 0.5) + d, false)
    })
  }

  // --- Colonne de droite ---

  private renderPanel() {
    const { app, el, root } = this
    const kind: Panel | null = app.selected ? 'card' : app.gallery ? 'gallery' : app.credits ? 'credits' : app.historian ? 'legend' : null
    const was = this.panel
    this.panel = kind
    root.dataset.panel = kind ?? ''
    if (!kind) delete root.dataset.panel
    el.panel.hidden = !kind
    if (!kind) {
      if (was && el.panel.contains(document.activeElement)) (this.opener?.isConnected ? this.opener : this.canvas).focus({ preventScroll: true })
      el.panel.replaceChildren()
      return
    }
    const kids = { card: () => this.card(), gallery: () => this.gallery(), credits: () => this.credits(), legend: () => [h('h2', {}, t('legend')), this.legend()] }[kind]()
    const old = el.panel.querySelector('.body'), top = was === kind ? (old?.scrollTop ?? 0) : 0
    const inside = el.panel.contains(document.activeElement)
    const body = h('div', { class: 'body', tabindex: 0 }, ...kids.filter((k): k is Node => !!k))
    const close = h('button', { type: 'button', class: 'close', 'aria-label': t('close'), onclick: () => app.closePanel() })
    el.panel.replaceChildren(close, body)
    el.panel.setAttribute('aria-label', body.querySelector('h2')?.textContent ?? '')
    body.scrollTop = top
    // Ouverte par un lien du haut : le clavier suit. Ouverte par un clic dans la vue : il y reste.
    const from = document.activeElement
    if (kind !== was && (kind === 'gallery' || kind === 'credits') && from instanceof HTMLElement && el.tools.contains(from)) {
      this.opener = from
      close.focus({ preventScroll: true })
    } else if (inside) close.focus({ preventScroll: true })
  }

  // --- Fiche d'un bâtiment ---

  private certainty(n: number | undefined) {
    return t(`c${Math.max(0, Math.min(5, n ?? 0))}` as keyof Strings)
  }

  /** « Jeu-de-Paume » ne se coupe pas en fin de ligne. */
  private words(s: string) {
    return s.split(/(\s+)/).map((w) => (w.includes('-') ? h('span', { class: 'nb' }, w) : w))
  }

  private span(s: State) {
    if (s.from === null && s.to === null) return t('undated')
    if (s.from === null) return t('until', s.to!)
    return s.to === null ? t('from', s.from) : t('between', s.from, s.to)
  }

  private card(): (Node | null)[] {
    const { app } = this
    const id = app.selected!
    const b: Building | undefined = app.data.buildings[id]
    const here = app.world?.find(id)
    const info = here ? here.block.meta.buildings?.[here.index] : null
    const st = b ? app.data.stateAt(b, app.epoch) : undefined
    const name = b ? pick(b.name) : '', address = b?.address ?? []
    const kids: (Node | null)[] = [
      h('h2', {}, ...this.words(address[0] ? address[0][0].toUpperCase() + address[0].slice(1) : name || t('unknown'))),
      address.length > 1 ? h('p', { class: 'also' }, address.slice(1).join(', ')) : null,
      address[0] && name ? h('p', { class: 'name' }, name) : null,
      app.data.test ? h('p', { class: 'test' }, t('placeholder')) : null,
    ]
    // L'archive d'abord : c'est elle que l'on compare à la reconstitution.
    const im = b ? app.data.imagesOf(b, app.epoch) : null
    if (im) kids.push(im.lead ? this.figure(im.lead, t(im.cited ? 'leadCited' : 'lead')) : h('p', { class: 'none' }, t('noLead'), ' ', this.madeFrom(st)))
    kids.push(this.known(st, info))
    const summary = pick(b?.summary)
    if (summary) kids.push(h('p', { class: 'summary', lang: isFallback(b?.summary) ? 'fr' : undefined }, summary))
    if (b?.states.length && (b.states.length > 1 || b.states[0].from !== null || b.states[0].to !== null || app.historian)) {
      const ol = h('ol', { class: 'states' })
      for (const s of b.states) {
        const li = h('li', { class: app.historian ? this.fact(s.certainty) : '', 'aria-current': s === st ? 'true' : undefined }, h('b', {}, this.span(s)), s.ruin ? ` (${t('ruin')})` : '', s.note ? h('span', {}, ' ' + pick(s.note)) : null)
        if (app.historian) li.append(h('span', { class: 'why' }, this.certainty(s.certainty)), this.sources(s.sources))
        ol.append(li)
      }
      kids.push(h('h3', {}, t('states')), ol)
    }
    if (app.historian && b?.facts?.length) {
      const ol = h('ol', { class: 'states' })
      for (const f of b.facts) ol.append(h('li', { class: this.fact(f.certainty) }, h('b', {}, String(f.year ?? t('undated'))), h('span', { lang: 'fr' }, ' ' + f.text), this.sources(f.sources)))
      kids.push(h('h3', {}, t('facts')), t('frenchOnly') ? h('p', { class: 'why' }, t('frenchOnly')) : null, ol)
    }
    if (im?.others.length) kids.push(h('h3', {}, t('otherImages')), ...im.others.map((i) => this.figure(i)))
    if (app.historian) kids.push(h('h3', {}, t('legend')), this.legend())
    return kids
  }

  /** Sans image d'archive : ce qui a servi, en clair. */
  private madeFrom(st?: State) {
    const names = [...new Set((st?.sources ?? []).map((x) => this.app.data.source(x).source?.title).filter(Boolean))]
    return names.length ? t('madeFrom', names.slice(0, 4).join(', ')) : ''
  }

  /** Une image d'archive : sa date, sa source, et le passage à la comparaison si sa prise de vue est située. */
  private figure(id: string, label = '') {
    const { app } = this, p = app.data.picture(id)!
    const go = () => void app.goPhoto(id)
    const img = p.src ? h('img', { src: p.src, alt: pick(p.title), loading: 'lazy', width: p.width, height: p.height }) : null
    const from = origin(p)
    return h('figure', {},
      label ? h('p', { class: 'label' }, label) : null,
      img && p.camera ? h('button', { type: 'button', class: 'shot', tabindex: -1, 'aria-hidden': 'true', onclick: go }, img) : img,
      h('figcaption', {}, pick(p.title), h('span', {}, ...(p.url ? [h('a', { href: p.url, target: '_blank', rel: 'noopener' }, from || t('photoSource'))] : [from]))),
      p.camera ? h('button', { type: 'button', class: 'link', onclick: go }, t('photoGo')) : null)
  }

  /** Ce qui est attesté, déduit ou supposé : une ligne par degré, avec les parties du bâtiment concernées. */
  private known(st: State | undefined, info?: { certainty?: number } | null) {
    const f = st?.facades ?? [], solid = st?.certainty ?? info?.certainty
    const ul = h('ul', { class: 'legend' }), level = (n = 0) => (n >= 4 ? 1 : n === 3 ? 2 : n ? 3 : 0)
    for (const k of [1, 2, 3, 0] as const) {
      const g = f.filter((x) => level(x.certainty) === k)
      const parts = [level(solid) === k ? t('volume') : '', g.length > 1 ? t('facadeMany', g.length) : g.length ? t('facadeOne') : '', k === 0 && !f.length ? t('facadeNone') : ''].filter(Boolean)
      if (!parts.length) continue
      const [name, help] = ([['c0', ''], ['attested', 'attestedHelp'], ['deduced', 'deducedHelp'], ['supposed', 'supposedHelp']] as const)[k]
      ul.append(h('li', { class: `fact c${k}` }, h('b', {}, t('colon', t(name), parts.join(', '))), help ? h('span', {}, t(help)) : null))
    }
    return ul
  }

  /** Attesté, déduit ou supposé : la couleur et le tracé de la ligne. */
  private fact(certainty: number | undefined) {
    return `fact c${(certainty ?? 0) >= 4 ? 1 : certainty === 3 ? 2 : 3}`
  }

  private sources(refs: string[]) {
    if (!refs.length) return h('p', { class: 'none' }, t('noSources'))
    const ul = h('ul', { class: 'refs' })
    for (const r of refs) {
      const { key, detail, source } = this.app.data.source(r)
      const label = source ? [source.author, source.title, source.date].filter(Boolean).join(', ') : key
      ul.append(h('li', {}, source?.url ? h('a', { href: source.url, target: '_blank', rel: 'noopener' }, label) : label, detail ? ` : ${detail}` : ''))
    }
    return ul
  }

  private legend() {
    const row = (k: number, a: keyof Strings, b: keyof Strings) => h('li', { class: `fact c${k}` }, t(a), h('span', {}, t(b)))
    return h('ul', { class: 'legend' }, row(1, 'attested', 'attestedHelp'), row(2, 'deduced', 'deducedHelp'), row(3, 'supposed', 'supposedHelp'))
  }

  private gallery(): Node[] {
    const { app } = this
    const list = (e: EpochCode) => {
      const photos = app.located(e).sort((a, b) => (a[1].year ?? 0) - (b[1].year ?? 0))
      return photos.length ? h('ul', { class: 'list' }, ...photos.map(([id, p]) => h('li', {}, h('button', { type: 'button', onclick: () => void app.goPhoto(id) }, p.file ? h('img', { src: app.data.picture(id)!.src!, alt: '', loading: 'lazy' }) : h('i', {}), h('span', {}, h('b', {}, String(p.year ?? p.date ?? '')), pick(p.title)))))) : null
    }
    // L'époque affichée d'abord ; les autres suivent sous leur nom, et un clic y emmène.
    const others = app.available.filter((e) => e !== app.epoch).flatMap((e) => { const l = list(e); return l ? [h('h3', {}, EPOCH[e].label[getLang()]), l] : [] })
    return [h('h2', {}, t('photosTitle')), list(app.epoch) ?? h('p', { class: 'summary' }, t('photoNone')), ...others]
  }

  private credits(): Node[] {
    const { data } = this.app
    const link = (url: string | undefined, name: string, rest: (string | undefined)[]) => {
      const tail = rest.filter(Boolean).join(', ')
      return h('li', {}, url ? h('a', { href: url, target: '_blank', rel: 'noopener' }, name) : name, tail ? h('span', {}, tail) : null)
    }
    const src = h('ul', { class: 'refs' }), imgs = h('ul', { class: 'refs' }), sounds = h('ul', { class: 'refs' })
    for (const [k, s] of Object.entries(data.sources)) {
      const name = getLang() === 'de' ? s.title_de ?? s.title : s.title
      ;(k.startsWith('son-') ? sounds : src).append(link(s.url, name, [s.author, s.date, s.licence === 'Domaine public' ? t('publicDomain') : s.licence]))
    }
    if (data.streets.length) src.append(link(undefined, t('creditsStreets'), ['BD TOPO', 'IGN', 'Licence Ouverte 2.0']))
    for (const p of Object.values(data.images)) imgs.append(link(p.url, pick(p.title), [origin(p)]))
    return [
      h('h2', {}, t('creditsTitle')),
      h('h3', {}, t('creditsData')), src,
      ...(imgs.children.length ? [h('h3', {}, t('creditsImages')), imgs] : []),
      ...(sounds.children.length ? [h('h3', {}, t('creditsSound')), h('p', { class: 'summary' }, t('creditsSoundNote')), sounds] : []),
      h('h3', {}, t('creditsSky')), h('ul', { class: 'refs' }, link('https://polyhaven.com/license', 'Poly Haven', ['CC0 1.0'])),
      h('h3', {}, t('creditsFonts')), h('ul', { class: 'refs' }, link(undefined, 'Barlow Semi Condensed', ['The Barlow Project Authors', 'SIL Open Font License 1.1'])),
      h('h3', {}, t('helpTitle')),
      h('p', { class: 'summary' }, `${t('helpAir')}. ${t(this.coarse ? 'hintAirTouch' : 'hintAir')} ${t('helpKeysAir')}`),
      h('p', { class: 'summary' }, `${t('helpWalk')}. ${t(this.coarse ? 'hintWalkTouch' : 'hintWalk')} ${t('helpKeysWalk')}`),
    ]
  }

  // --- Photo d'archive superposée ---

  private photoShown = ''
  private renderPhoto() {
    const { app, el } = this
    const id = app.photo
    const key = id ? `${id}/${getLang()}/${app.epoch}` : ''
    el.photo.hidden = el.caption.hidden = !id
    if (key === this.photoShown) return
    const opened = this.photoShown.split('/')[0] !== (id ?? '')
    this.photoShown = key
    if (!id) return el.photo.replaceChildren(), el.caption.replaceChildren()
    const p = app.data.picture(id)!, year = p.year ?? 0, gap = Math.abs(Number(app.epoch) - year)
    const img = h('img', { src: p.src ?? '', alt: pick(p.title) })
    const line = h('div', { class: 'cut' }, bigYear(String(p.date ?? year)), yearMark(app.epoch))
    const range = h('input', { type: 'range', min: 0, max: 100, step: 1, 'aria-label': t('photoOpacity') })
    const label = h('span', {})
    const modes = (['over', 'cut'] as const).map((m) => h('button', { type: 'button', 'data-m': m, onclick: () => ((app.photoMode = m), show()) }, t(m === 'over' ? 'photoOver' : 'photoCut')))
    const show = () => {
      const m = app.photoMode, v = app.photoMix[m]
      this.root.dataset.photo = m
      for (const b of modes) b.setAttribute('aria-pressed', String(b.dataset.m === m))
      label.textContent = t(m === 'over' ? 'photoOpacity' : 'photoCutPos')
      range.setAttribute('aria-label', label.textContent)
      range.value = String(Math.round(v * 100))
      img.style.opacity = m === 'over' ? String(v) : ''
      img.style.clipPath = m === 'cut' ? `inset(0 ${(1 - v) * 100}% 0 0)` : ''
      line.style.left = `${v * 100}%`
    }
    range.addEventListener('input', () => ((app.photoMix[app.photoMode] = Number(range.value) / 100), show()))
    // Le trait se tire aussi directement sur l'image.
    const drag = (e: PointerEvent) => {
      const r = el.photo.firstElementChild!.getBoundingClientRect()
      app.photoMix.cut = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))
      show()
    }
    line.addEventListener('pointerdown', (e) => (line.setPointerCapture(e.pointerId), line.addEventListener('pointermove', drag)))
    for (const k of ['pointerup', 'pointercancel'] as const) line.addEventListener(k, () => line.removeEventListener('pointermove', drag))
    el.photo.replaceChildren(h('div', { class: 'frame' }, img, line))
    const from = origin(p)
    el.caption.replaceChildren(
      h('p', {}, h('b', {}, pick(p.title))),
      h('p', { class: 'soft' }, t('photoOn', p.date ?? year, getLang() === 'fr' ? EPOCH[app.epoch].label.fr.toLowerCase() : EPOCH[app.epoch].label.de) + '. ' + (p.camera?.gap ? t('photoFit', p.camera.gap.toLocaleString(getLang())) + ' ' : t('photoRough') + ' '), gap > 12 ? t('photoGap', gap) + ' ' : '', p.url ? h('a', { href: p.url, target: '_blank', rel: 'noopener' }, from || t('photoSource')) : from),
      h('div', { class: 'row' }, ...modes, h('label', {}, label, range)))
    show()
    this.placePhoto()
    if (opened) range.focus({ preventScroll: true })
  }

  private placePhoto() {
    const { app, el } = this
    const img = el.photo.querySelector<HTMLElement>('.frame')
    const c = app.photo && app.data.images[app.photo]?.camera
    if (!img || !c) return
    const p = app.data.images[app.photo!], v = app.photoView(app.photo!)
    img.style.height = `${v.height}px`
    img.style.width = `${(v.height * (p.width ?? 4)) / (p.height ?? 3)}px`
    img.style.left = `calc(50% + ${v.dx}px)`
    img.style.top = `calc(50% + ${v.dy}px)`
  }

  // --- Messages ---

  private renderHint() {
    const { app, el } = this
    const mode = app.rig?.mode === 'walk' ? 'walk' : 'air'
    const show = !this.root.dataset.loading && !this.hintSeen[mode] && !app.photo
    if (show) {
      this.text('hint', t(mode === 'walk' ? (this.coarse ? 'hintWalkTouch' : 'hintWalk') : this.coarse ? 'hintAirTouch' : 'hintAir'))
      el.hint.hidden = false
    }
    el.hint.classList.toggle('gone', !show)
    if (!show) window.setTimeout(() => el.hint.classList.contains('gone') && (el.hint.hidden = true), 650)
  }

  /** Premier geste : la phrase d'aide s'efface. */
  gesture() {
    const mode = this.app.rig.mode === 'walk' ? 'walk' : 'air'
    if (this.hintSeen[mode] || this.root.dataset.loading) return
    this.hintSeen[mode] = true
    window.setTimeout(() => this.renderHint(), 700)
  }

  toast(s: string, keep = false) {
    const e = this.el.toast
    e.textContent = s
    e.classList.add('on')
    clearTimeout(this.toastTimer)
    if (!keep) this.toastTimer = window.setTimeout(() => e.classList.remove('on'), 6000)
  }

  progress(p: number) {
    const { app, el } = this
    const what = app.pending ? t('loadingEpoch', EPOCH[app.pending].label[getLang()]) : t('loading')
    const w = el.loading.querySelector('.what')!
    if (w.textContent !== what) w.textContent = what
    el.loading.style.setProperty('--p', String(p))
    el.epochs.style.setProperty('--p', String(p))
  }

  ready() {
    delete this.root.dataset.loading
    this.render()
  }

  fatal(k: keyof Strings = 'noWebgl') {
    this.root.dataset.loading = 'fatal'
    this.el.loading.replaceChildren(h('p', { class: 'what' }, t(k)))
  }

  /** Partie de la vue 3D que la fiche ne couvre pas, où que la feuille de style les place. */
  freeArea() {
    const v = this.stage.getBoundingClientRect(), c = this.el.panel.getBoundingClientRect()
    if (this.el.panel.hidden || !c.width || c.left >= v.right || c.right <= v.left || c.top >= v.bottom || c.bottom <= v.top) return v
    return [
      new DOMRect(v.left, v.top, c.left - v.left, v.height),
      new DOMRect(c.right, v.top, v.right - c.right, v.height),
      new DOMRect(v.left, v.top, v.width, c.top - v.top),
      new DOMRect(v.left, c.bottom, v.width, v.bottom - c.bottom),
    ].reduce((x, y) => (Math.max(0, y.width) * Math.max(0, y.height) > Math.max(0, x.width) * Math.max(0, x.height) ? y : x))
  }

  /** Referme la liste de liens du téléphone, si elle est ouverte. */
  closeMenu() {
    const was = this.menu
    this.setMenu(false)
    return was
  }

  // --- À chaque image ---

  frame() {
    const o = this.hover
    if (!o.done && performance.now() - o.t > 160) {
      o.done = true
      const hit = this.app.peek(o.x, o.y)
      this.canvas.style.cursor = hit?.info ? 'pointer' : hit?.street ? 'crosshair' : ''
      const b = hit?.info ? this.app.data.buildings[hit.info.id] : undefined
      const label = b ? pick(b.name) || (b.address?.[0] ?? '') : ''
      if (label && hit?.info?.id !== this.app.selected) {
        this.tip.textContent = label
        const s = this.stage.getBoundingClientRect()
        this.tip.style.transform = `translate(${o.x - s.left}px, ${o.y - s.top}px) translate(14px, 18px)`
        this.tip.hidden = false
      }
    }
    this.plan.frame()
    if (this.app.photo) this.placePhoto()
    if (performance.now() > this.streetTick) {
      this.streetTick = performance.now() + 300
      const s = this.app.street()
      this.text('street', s ?? '')
    }
  }

  private joystick(el: HTMLElement) {
    const stick = el.firstElementChild as HTMLElement
    let id = -1
    const set = (x: number, y: number) => {
      const l = Math.hypot(x, y), k = l > 1 ? 1 / l : 1
      this.app.rig.stick = { x: x * k, y: -y * k }
      stick.style.transform = `translate(${x * k * 34}px, ${y * k * 34}px)`
    }
    const at = (e: PointerEvent) => {
      const r = el.getBoundingClientRect()
      set((e.clientX - r.left - r.width / 2) / (r.width / 2), (e.clientY - r.top - r.height / 2) / (r.height / 2))
    }
    el.addEventListener('pointerdown', (e) => {
      id = e.pointerId
      el.setPointerCapture(id)
      at(e)
      this.gesture()
    })
    el.addEventListener('pointermove', (e) => e.pointerId === id && at(e))
    for (const k of ['pointerup', 'pointercancel'] as const) el.addEventListener(k, () => ((id = -1), set(0, 0)))
  }
}
