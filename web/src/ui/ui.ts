// Interface : une seule structure, habillée par la feuille de style de chaque époque.
import '@fontsource/gidole/latin-400.css'
import '@fontsource/old-standard-tt/latin-400.css'
import '@fontsource/old-standard-tt/latin-400-italic.css'
import '@fontsource/old-standard-tt/latin-700.css'
import '@fontsource/unifrakturmaguntia/latin-400.css'
import './base.css'
import type { App } from '../app'
import type { Building, State } from '../data'
import { EPOCHS, type EpochCode } from '../engine/types'
import { OVERLAY } from '../engine/gl/surface'
import { SKINS } from '../epochs'
import { getLang, isFallback, pick, t } from '../i18n'
import type { Strings } from '../i18n/fr'
import { h } from './dom'

/** Signe laissé à l'habillage : flèche, croix, ou rien. */
const sign = () => h('i', { class: 'sign', 'aria-hidden': 'true' })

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

  constructor(
    private root: HTMLElement,
    private app: App,
  ) {}

  build() {
    const { app, el } = this
    const btn = (id: string, on: () => void, ...kids: (Node | string)[]) => (el[id] = h('button', { id, type: 'button', onclick: on }, ...kids))
    el.title = h('header', { id: 'title' })
    el.epochs = h('div', { id: 'epochs', role: 'radiogroup' })
    for (const e of EPOCHS) el.epochs.append(h('button', { type: 'button', role: 'radio', 'data-code': e, onclick: () => app.setEpoch(e) }, h('span', { class: 'y' }, SKINS[e].short)))
    el.epochs.addEventListener('keydown', (ev) => this.radioKeys(ev))
    el.tools = h('div', { id: 'tools', class: 'sheet' })
    const tools = h('div', { class: 'row', role: 'group' })
    tools.append(
      btn('b-compare', () => app.toggleCompare()),
      btn('b-historian', () => app.toggle('historian')),
      btn('b-photos', () => app.toggle('gallery')),
      btn('b-real', () => app.toggle('realistic')),
      btn('b-sound', () => app.toggleSound()),
      btn('b-lang', () => app.setLang(getLang() === 'fr' ? 'de' : 'fr')),
      btn('b-help', () => this.dialog('help')),
      btn('b-credits', () => this.dialog('credits')),
    )
    el.tools.append(tools)
    btn('b-menu', () => ((this.menu = !this.menu), this.render()))
    btn('go', () => app.go())
    el.curtain = h('div', { id: 'curtain', role: 'slider', tabindex: 0, 'aria-orientation': 'horizontal', 'aria-valuemin': 0, 'aria-valuemax': 100 }, h('div', { class: 'line' }), h('div', { class: 'grip' }))
    el.left = h('div', { class: 'side left' })
    el.right = h('div', { class: 'side right' })
    this.curtainInput(el.curtain)
    el.card = h('aside', { id: 'card', class: 'sheet', 'aria-live': 'polite' })
    el.legend = h('aside', { id: 'legend', class: 'sheet' })
    el.gallery = h('aside', { id: 'gallery', class: 'sheet' })
    el.photo = h('div', { id: 'photo' })
    el.caption = h('div', { id: 'caption', hidden: true })
    el.hint = h('p', { id: 'hint', role: 'status' })
    el.toast = h('p', { id: 'toast', role: 'status' })
    el.joy = h('div', { id: 'joy' }, h('div', { class: 'stick' }))
    this.joystick(el.joy)
    el.help = h('dialog', { id: 'help', class: 'sheet' })
    el.credits = h('dialog', { id: 'credits', class: 'sheet' })
    for (const d of [el.help, el.credits]) d.addEventListener('click', (e) => e.target === d && (d as HTMLDialogElement).close())
    el.loading = h('div', { id: 'loading' }, h('p', { class: 'what' }), h('div', { class: 'bar' }, h('i')))
    this.stage.append(this.canvas, this.markers, el.photo, el.curtain, el.left, el.right, this.tip)
    this.root.append(this.stage, el.title, el.epochs, el.go, el['b-menu'], el.tools, el.legend, el.gallery, el.card, el.caption, el.joy, el.hint, el.toast, el.help, el.credits, el.loading)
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
    const skin = SKINS[app.epoch]
    const L = getLang()
    const mode = app.photo ? 'photo' : (app.rig?.mode ?? 'air')
    root.dataset.epoch = app.epoch
    root.dataset.skin = skin.look
    root.dataset.mode = mode
    root.dataset.menu = this.menu ? '1' : ''
    root.dataset.card = app.selected ? '1' : ''
    root.dataset.compare = app.compare ? '1' : ''
    root.dataset.historian = app.historian ? '1' : ''
    root.dataset.lang = L
    document.title = t('pageTitle')
    this.canvas.setAttribute('aria-label', t('view'))

    const head = skin.heading
    el.title.replaceChildren(
      h('h1', head ? { lang: head.lang } : {}, head?.main ?? t('title')),
      h('p', {}, head ? (head.sub ?? '') : t('city')),
    )
    el.epochs.setAttribute('aria-label', t('epochs'))
    const have = app.available
    for (const b of el.epochs.children as HTMLCollectionOf<HTMLElement>) {
      const c = b.dataset.code as EpochCode, on = c === app.epoch
      b.setAttribute('aria-checked', String(on))
      b.tabIndex = on ? 0 : -1
      b.toggleAttribute('disabled', !have.includes(c))
      b.classList.toggle('pending', app.pending === c)
      b.classList.toggle('other', app.compare?.epoch === c)
      b.setAttribute('aria-label', SKINS[c].label[L])
      b.title = SKINS[c].label[L]
    }
    const tool = (id: string, k: keyof Strings, on?: boolean, show = true) => {
      this.text(id, t(k))
      if (on !== undefined) el[id].setAttribute('aria-pressed', String(on))
      el[id].hidden = !show
    }
    tool('b-compare', 'compare', !!app.compare, have.length > 1)
    tool('b-historian', 'historian', app.historian)
    tool('b-photos', 'photos', app.gallery, Object.values(app.data?.images ?? {}).some((p) => p.camera))
    tool('b-real', 'realistic', app.realistic)
    el['b-real'].title = t('realisticHelp')
    tool('b-sound', 'sound', app.sound.on, app.sound.available(app.epoch))
    tool('b-lang', 'otherLang')
    el['b-lang'].lang = L === 'fr' ? 'de' : 'fr'
    tool('b-help', 'help')
    tool('b-credits', 'credits')
    this.text('b-menu', t(this.menu ? 'close' : 'menu'))
    el['b-menu'].setAttribute('aria-expanded', String(this.menu))

    const up = mode === 'walk'
    el.go.replaceChildren(h('span', {}, t(mode === 'photo' ? 'photoLeave' : up ? 'ascend' : 'descend')), sign())
    el.go.dataset.dir = mode === 'photo' ? 'back' : up ? 'up' : 'down'
    // Le même ordre dans l'autre langue, pour un habillage bilingue.
    el.go.dataset.other = L === 'fr' ? (up ? 'Nach oben' : 'Auf die Straße') : up ? 'Remonter' : 'Descendre dans la rue'

    this.renderCompare()
    this.renderCard()
    this.renderLegend()
    this.renderGallery()
    this.renderPhoto()
    this.renderHint()
  }

  private radioKeys(ev: KeyboardEvent) {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key]
    if (!d) return
    ev.preventDefault()
    ev.stopPropagation()
    const list = this.app.available, i = list.indexOf(this.app.pending ?? this.app.epoch)
    const c = list[(i + d + list.length) % list.length]
    this.app.setEpoch(c)
    this.el.epochs.querySelector<HTMLElement>(`[data-code="${c}"]`)?.focus()
  }

  // --- Rideau ---

  private renderCompare() {
    const { app, el } = this
    const c = app.compare, L = getLang()
    for (const k of ['curtain', 'left', 'right']) el[k].hidden = !c
    if (!c) return
    el.curtain.setAttribute('aria-label', t('curtain'))
    el.left.replaceChildren(h('span', {}, SKINS[app.epoch].label[L]))
    const sel = h('select', { 'aria-label': t('compareWith'), onchange: (e: Event) => app.toggleCompare((e.target as HTMLSelectElement).value as EpochCode) })
    for (const e of app.available) if (e !== app.epoch) sel.append(h('option', { value: e, selected: e === c.epoch }, SKINS[e].label[L]))
    el.right.replaceChildren(sel)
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

  // --- Fiche d'un bâtiment ---

  private certainty(n: number | undefined) {
    return t(`c${Math.max(0, Math.min(5, n ?? 0))}` as keyof Strings)
  }

  private span(s: State) {
    if (s.from === null && s.to === null) return t('undated')
    if (s.from === null) return t('until', s.to!)
    return s.to === null ? t('from', s.from) : t('between', s.from, s.to)
  }

  private closeButton(on: () => void) {
    const b = h('button', { type: 'button', class: 'close', 'aria-label': t('close'), onclick: on })
    b.append(sign())
    return b
  }

  private renderCard() {
    const { app, el } = this
    const id = app.selected
    el.card.hidden = !id
    if (!id) return
    const b: Building | undefined = app.data.buildings[id]
    const here = app.world?.find(id)
    const info = here ? here.block.meta.buildings?.[here.index] : null
    const st = b ? app.data.stateAt(b, app.epoch) : undefined
    const name = b ? pick(b.name) : '', address = b?.address?.join(', ') ?? ''
    const kids: (Node | null)[] = [
      this.closeButton(() => app.select(null)),
      app.data.test ? h('p', { class: 'test' }, t('placeholder')) : null,
      h('h2', {}, name || address || t('unknown')),
      name && address ? h('p', { class: 'address' }, address) : null,
    ]
    const summary = pick(b?.summary)
    if (summary) kids.push(h('p', { class: 'summary', lang: isFallback(b?.summary) ? 'fr' : undefined }, summary))
    kids.push(
      h('dl', { class: 'sure' },
        h('dt', {}, t('shape')), h('dd', {}, this.certainty(st?.certainty ?? info?.certainty)),
        h('dt', {}, t('front')), h('dd', {}, this.certainty(st?.facades ?? info?.facades))),
    )
    if (b?.states.length && (b.states.length > 1 || b.states[0].from !== null || b.states[0].to !== null || app.historian)) {
      const ol = h('ol', { class: 'states' })
      for (const s of b.states) {
        const li = h('li', { class: s === st ? 'now' : '' }, h('b', {}, this.span(s)), s.ruin ? ` (${t('ruin')})` : '', s.note ? h('span', {}, ' ' + pick(s.note)) : null)
        if (app.historian) li.append(h('span', { class: 'why' }, this.certainty(s.certainty)), this.sources(s.sources))
        ol.append(li)
      }
      kids.push(h('h3', {}, t('states')), ol)
    }
    if (app.historian && b?.facts?.length) {
      const ol = h('ol', { class: 'states' })
      for (const f of b.facts) ol.append(h('li', {}, h('b', {}, String(f.year ?? t('undated'))), h('span', { lang: 'fr' }, ' ' + f.text), this.sources(f.sources)))
      kids.push(h('h3', {}, t('facts')), t('frenchOnly') ? h('p', { class: 'why' }, t('frenchOnly')) : null, ol)
    }
    const pics = (b?.images ?? []).map((i) => ({ i, p: app.data.picture(i) })).filter((x) => x.p)
    if (pics.length) {
      const box = h('div', { class: 'pics' })
      for (const { i, p } of pics) {
        const fig = h('figure', {})
        if (p!.src) fig.append(h('img', { src: p!.src, alt: pick(p!.title), loading: 'lazy', width: p!.width, height: p!.height }))
        fig.append(h('figcaption', {}, [pick(p!.title), p!.date, p!.credit, p!.licence].filter(Boolean).join(', ')))
        if (p!.camera) fig.append(h('button', { type: 'button', class: 'link', onclick: () => void app.goPhoto(i) }, t('photoGo')))
        else if (p!.url) fig.append(h('a', { href: p!.url, target: '_blank', rel: 'noopener' }, new URL(p!.url).hostname))
        box.append(fig)
      }
      kids.push(h('h3', {}, t('images')), box)
    }
    const top = el.card.scrollTop
    el.card.replaceChildren(...kids.filter((k): k is Node => !!k))
    el.card.scrollTop = top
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

  private renderLegend() {
    const { app, el } = this
    el.legend.hidden = !app.historian
    if (!app.historian) return
    const row = (k: 1 | 2 | 3, a: keyof Strings, b: keyof Strings) => h('li', {}, h('i', { class: `sw sw${k}`, style: `--c:${OVERLAY[k]}` }), h('b', {}, t(a)), h('span', {}, t(b)))
    el.legend.replaceChildren(h('h2', {}, t('legend')), h('ul', {}, row(1, 'attested', 'attestedHelp'), row(2, 'deduced', 'deducedHelp'), row(3, 'supposed', 'supposedHelp')))
  }

  private renderGallery() {
    const { app, el } = this
    el.gallery.hidden = !app.gallery
    if (!app.gallery) return
    const ul = h('ul', {})
    for (const [id, p] of app.located(app.epoch)) ul.append(h('li', {}, h('button', { type: 'button', onclick: () => void app.goPhoto(id) }, h('b', {}, String(p.year ?? p.date ?? '')), h('span', {}, pick(p.title)))))
    el.gallery.replaceChildren(this.closeButton(() => app.toggle('gallery')), h('h2', {}, t('photos')), ul.children.length ? ul : h('p', {}, t('photoNone')))
  }

  // --- Photo d'archive superposée ---

  private photoShown = ''
  private renderPhoto() {
    const { app, el } = this
    const id = app.photo
    const key = id ? `${id}/${getLang()}` : ''
    el.photo.hidden = el.caption.hidden = !id
    if (key === this.photoShown) return
    this.photoShown = key
    if (!id) return el.photo.replaceChildren(), el.caption.replaceChildren()
    const p = app.data.picture(id)!
    const img = h('img', { src: p.src ?? '', alt: pick(p.title) })
    const range = h('input', { type: 'range', min: 0, max: 100, value: 70, 'aria-label': t('photoOpacity') })
    const set = () => (img.style.opacity = String(Number(range.value) / 100))
    range.addEventListener('input', set)
    set()
    el.photo.replaceChildren(img)
    el.caption.replaceChildren(
      h('p', {}, h('b', {}, pick(p.title)), ' ' + [p.date, p.credit, p.licence, (p.camera?.certainty ?? 3) < 3 ? t('photoRough') : ''].filter(Boolean).join(', ')),
      h('label', {}, h('span', {}, t('photoOpacity')), range))
    this.placePhoto()
    range.focus({ preventScroll: true })
  }

  private placePhoto() {
    const { app, el } = this
    const img = el.photo.querySelector('img')
    const c = app.photo && app.data.images[app.photo]?.camera
    if (!img || !c) return
    const p = app.data.images[app.photo!]
    const H = this.canvas.clientHeight
    const hh = (H * Math.tan((c.fov * Math.PI) / 360)) / Math.tan((app.photoFov(app.photo!) * Math.PI) / 360)
    img.style.height = `${hh}px`
    img.style.width = `${(hh * (p.width ?? 4)) / (p.height ?? 3)}px`
    img.style.rotate = c.roll ? `${c.roll}deg` : ''
  }

  // --- Messages ---

  private renderHint() {
    const { app, el } = this
    const mode = app.rig?.mode === 'walk' ? 'walk' : 'air'
    const show = !this.root.dataset.loading && !this.hintSeen[mode] && !app.photo
    el.hint.hidden = !show
    if (show) this.text('hint', t(mode === 'walk' ? (this.coarse ? 'hintWalkTouch' : 'hintWalk') : this.coarse ? 'hintAirTouch' : 'hintAir'))
  }

  gesture() {
    const mode = this.app.rig.mode === 'walk' ? 'walk' : 'air'
    if (this.hintSeen[mode]) return
    window.setTimeout(() => {
      this.hintSeen[mode] = true
      this.renderHint()
    }, 2500)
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
    const what = app.pending ? t('loadingEpoch', SKINS[app.pending].label[getLang()]) : t('loading')
    el.loading.querySelector('.what')!.textContent = what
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

  // --- Dialogues ---

  private dialog(id: 'help' | 'credits') {
    const d = this.el[id] as HTMLDialogElement
    this.menu = false
    this.render()
    const close = this.closeButton(() => d.close())
    if (id === 'help')
      d.replaceChildren(close, h('h2', {}, t('helpTitle')), h('h3', {}, t('helpAir')), h('p', {}, t(this.coarse ? 'hintAirTouch' : 'hintAir')), h('p', {}, t('helpKeysAir')), h('h3', {}, t('helpWalk')), h('p', {}, t(this.coarse ? 'hintWalkTouch' : 'hintWalk')), h('p', {}, t('helpKeysWalk')))
    else {
      const src = h('ul', { class: 'refs' })
      for (const s of Object.values(this.app.data.sources)) {
        const label = [s.title, s.author, s.date, s.licence].filter(Boolean).join(', ')
        src.append(h('li', {}, s.url ? h('a', { href: s.url, target: '_blank', rel: 'noopener' }, label) : label))
      }
      const imgs = h('ul', { class: 'refs' })
      for (const p of Object.values(this.app.data.images)) imgs.append(h('li', {}, [pick(p.title), p.date, p.credit, p.licence].filter(Boolean).join(', ')))
      d.replaceChildren(close, h('h2', {}, t('credits')), h('h3', {}, t('creditsData')), src,
        ...(imgs.children.length ? [h('h3', {}, t('creditsImages')), imgs] : []),
        h('h3', {}, t('creditsSky')), h('p', {}, h('a', { href: 'https://polyhaven.com/license', target: '_blank', rel: 'noopener' }, 'Poly Haven, CC0 1.0')),
        h('h3', {}, t('creditsFonts')), h('p', {}, 'Gidole (Gidole Project Authors), Old Standard (A. Kryukov), UnifrakturMaguntia (J. Mach Wust, P. Wiegel), SIL Open Font License 1.1'))
    }
    d.showModal()
  }

  /** Partie de la vue 3D que la fiche ne couvre pas, où que l'habillage les place. */
  freeArea() {
    const v = this.stage.getBoundingClientRect(), c = this.el.card.getBoundingClientRect()
    if (this.el.card.hidden || !c.width || c.left >= v.right || c.right <= v.left || c.top >= v.bottom || c.bottom <= v.top) return v
    return [
      new DOMRect(v.left, v.top, c.left - v.left, v.height),
      new DOMRect(c.right, v.top, v.right - c.right, v.height),
      new DOMRect(v.left, v.top, v.width, c.top - v.top),
      new DOMRect(v.left, c.bottom, v.width, v.bottom - c.bottom),
    ].reduce((x, y) => (Math.max(0, y.width) * Math.max(0, y.height) > Math.max(0, x.width) * Math.max(0, x.height) ? y : x))
  }

  closeDialogs() {
    if (this.app.gallery) {
      this.app.toggle('gallery')
      return true
    }
    if (this.menu) {
      this.menu = false
      this.render()
      return true
    }
    return false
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
    if (this.app.photo) this.placePhoto()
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
