// Plan du quartier : où l'on est, ce qui a disparu, ce qui a été construit, et le passage d'une date à l'autre sur place.
// Ouvert, il partage l'écran avec la vue 3D ; dans la rue, il reste en petit dans un coin.
import type { App } from '../app'
import { EPOCHS, type EpochCode } from '../engine/types'
import { EPOCH } from '../epochs'
import { getLang, pick, t } from '../i18n'
import { h } from './dom'

type Ring = number[]
interface Item { id: string; e: number; s?: number; p: Ring[][] }
interface PlanFile { epochs: EpochCode[]; buildings: Item[]; water: Ring[][]; photos: [string, number, number, string][] }
interface Shape { item: Item; key: string; path: Path2D; box: [number, number, number, number] }
interface Label { x: number; y: number; angle: number; length: number; street: App['data']['streets'][number] }

const NOW: EpochCode = '2026'
/** Convention des plans d'architecte : jaune pour ce qui a été démoli, rouge pour ce qui a été construit. */
const INK = { street: '#1a1c1e', kept: '#74777b', only: '#a9acb0', gone: '#f4c430', built: '#e2553d', water: '#28485c' }
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v))

export class Plan {
  readonly root = h('section', { id: 'plan', hidden: true })
  private map = h('canvas', { class: 'map', tabindex: 0 })
  private tip = h('p', { class: 'tip', hidden: true })
  private head = h('div', { class: 'head' })
  private foot = h('div', { class: 'foot' })
  private file: PlanFile | null = null
  private asked = false
  private shapes: Shape[] = []
  private water = new Path2D()
  private labels: Label[] = []
  private hatch: CanvasPattern | null = null
  /** Date comparée à aujourd'hui, et ce que le plan montre. */
  private past: EpochCode = '1932'
  private show: 'past' | 'both' | 'now' = 'both'
  private seenEpoch: EpochCode | null = null
  /** Centre (repère local) et échelle, en pixels par mètre. */
  private at = { x: 0, y: 0, k: 2 }
  /** Vrai quand on a déplacé le plan à la main : il ne suit plus la position. */
  private free = false
  private drawn = ''
  private hover: Shape | null = null
  private fingers = new Map<number, { x: number; y: number }>()
  private moved = 0
  private tick = 0

  constructor(private app: App) {
    this.root.append(this.map, this.head, this.foot, this.tip)
    this.input()
  }

  get open() {
    return this.app.plan
  }

  /** En petit : dans la rue seulement, sans photo ouverte, et si la feuille de style lui laisse une place. */
  private get small() {
    return !this.open && this.app.rig?.mode === 'walk' && !this.app.photo
  }

  private async load() {
    if (this.asked) return
    this.asked = true
    const f = await this.app.data.plan<PlanFile>()
    if (!f) return
    this.file = f
    const add = (path: Path2D, rings: Ring[][]) => {
      const b: Shape['box'] = [Infinity, Infinity, -Infinity, -Infinity]
      for (const r of rings.flat()) {
        for (let i = 0; i < r.length; i += 2) {
          path[i ? 'lineTo' : 'moveTo'](r[i], r[i + 1])
          b[0] = Math.min(b[0], r[i]), b[1] = Math.min(b[1], r[i + 1]), b[2] = Math.max(b[2], r[i]), b[3] = Math.max(b[3], r[i + 1])
        }
        path.closePath()
      }
      return b
    }
    add(this.water, f.water)
    this.shapes = f.buildings.map((item) => {
      const path = new Path2D()
      return { item, key: `${item.id}/${item.s ?? 0}`, box: add(path, item.p), path }
    })
    this.labels = this.app.data.streets.map(longest).filter((l): l is Label => !!l).sort((a, b) => b.length - a.length)
    this.drawn = ''
    this.render()
  }

  // --- Contenu ---

  render() {
    const { app, root } = this
    if (app.epoch !== this.seenEpoch) {
      this.seenEpoch = app.epoch
      if (app.epoch !== NOW) this.past = app.epoch
    }
    root.hidden = !(this.open || this.small)
    root.dataset.size = this.open ? 'open' : 'small'
    root.setAttribute('aria-label', t('planTitle'))
    this.map.setAttribute('aria-label', t(this.open ? 'planHelp' : 'planOpen'))
    this.map.setAttribute('role', this.open ? 'application' : 'button')
    this.head.hidden = this.foot.hidden = !this.open
    this.drawn = ''
    if (root.hidden) return
    void this.load()
    if (!this.open) return
    const L = getLang(), mark = (e: EpochCode) => EPOCH[e].mark[L]
    const dates = h('div', { class: 'dates', role: 'group', 'aria-label': t('planDate') })
    for (const e of EPOCHS) if (e !== NOW) dates.append(h('button', { type: 'button', 'aria-pressed': String(e === this.past), onclick: () => ((this.past = e), this.render()) }, mark(e)))
    const modes = h('div', { class: 'modes', role: 'group', 'aria-label': t('planShow') })
    for (const [m, label] of [['past', mark(this.past)], ['both', t('planBoth')], ['now', mark(NOW)]] as const)
      modes.append(h('button', { type: 'button', 'aria-pressed': String(m === this.show), onclick: () => ((this.show = m), this.render()) }, label))
    this.head.replaceChildren(h('h2', {}, t('planTitle')), h('button', { type: 'button', class: 'close', 'aria-label': t('close'), onclick: () => app.toggle('plan') }), dates, modes)
    const key = this.show === 'both' ? h('ul', { class: 'key' }, h('li', { class: 'gone' }, t('planGone', this.past)), h('li', { class: 'built' }, t('planBuilt', this.past)), h('li', { class: 'kept' }, t('planKept'))) : null
    this.foot.replaceChildren(...[key, h('p', { class: 'here' }), h('div', { class: 'acts' })].filter((x) => x !== null))
    this.here()
  }

  /** Rue où l'on se trouve, son nom d'alors, et les passages d'une date à l'autre sans bouger. */
  private here() {
    const { app } = this, p = this.eye(), line = this.foot.querySelector('.here'), acts = this.foot.querySelector('.acts')
    if (!line || !acts) return
    const then = app.data.streetAt(p.x, p.y, Number(this.past), 45), now = app.data.streetAt(p.x, p.y, Number(NOW), 45)
    line.replaceChildren(...(now ? [h('b', {}, app.epoch === NOW ? now : (then ?? now)), then && then !== now ? h('span', {}, ' ' + (app.epoch === NOW ? t('planThen', then, EPOCH[this.past].when[getLang()]) : t('planToday', now))) : ''] : []))
    const other = app.epoch === NOW ? this.past : NOW, ok = app.available.includes(other)
    const name = EPOCH[other].when[getLang()], photo = this.photoNear(p.x, p.y)
    const want = [other, ok, photo?.[0], this.free, app.compare?.epoch, getLang()].join()
    if ((acts as HTMLElement).dataset.k === want) return
    ;(acts as HTMLElement).dataset.k = want
    acts.replaceChildren(
      ...[
        ok && h('button', { type: 'button', class: 'link', onclick: () => app.setEpoch(other) }, t('planSee', name)),
        ok && h('button', { type: 'button', class: 'link', onclick: () => app.toggleCompare(app.compare?.epoch === other ? undefined : other) }, t(app.compare?.epoch === other ? 'compareStop' : 'planCompare')),
        !ok && h('span', { class: 'soft' }, t('planSoon', name)),
        photo && h('a', { href: `https://api.panoramax.xyz/?focus=pic&pic=${photo[0]}`, target: '_blank', rel: 'noopener' }, t('planPhoto', photo[3].slice(0, 4))),
        this.free && h('button', { type: 'button', class: 'link', onclick: () => this.follow() }, t('planBack')),
      ].filter((x): x is HTMLElement => !!x),
    )
  }

  private photoNear(x: number, y: number) {
    let best: PlanFile['photos'][number] | null = null, d = 25 * 25
    for (const q of this.file?.photos ?? []) {
      const e = (q[1] - x) ** 2 + (q[2] - y) ** 2
      if (e < d) (d = e), (best = q)
    }
    return best
  }

  private follow() {
    this.free = false
    this.drawn = ''
    this.here()
    this.map.focus({ preventScroll: true })
  }

  /** Position et cap : le promeneur, ou le point que survole la vue aérienne. */
  private eye() {
    const { rig } = this.app
    if (rig.mode === 'air' && !rig.flying) {
      const a = rig.airState
      return { x: a.x, y: -a.z, az: a.az, fov: 40, air: true }
    }
    const c = rig.pose, r = this.app.ui.canvas
    return { x: c.x, y: -c.z, az: c.az, fov: (Math.atan(Math.tan((c.fov * Math.PI) / 360) * (r.clientWidth / Math.max(1, r.clientHeight))) * 360) / Math.PI, air: false }
  }

  // --- Dessin ---

  frame() {
    const { app, root } = this
    if (!app.rig) return
    if (root.hidden === (this.open || this.small)) this.render()
    if (root.hidden || !this.file) return
    const p = this.eye(), w = this.map.clientWidth, hgt = this.map.clientHeight
    if (!w || !hgt) return
    if (!this.open || !this.free) (this.at.x = p.x), (this.at.y = p.y)
    const k = this.open ? this.at.k : 1.3
    const key = [this.at.x.toFixed(1), this.at.y.toFixed(1), k.toFixed(3), p.x.toFixed(1), p.y.toFixed(1), p.az.toFixed(1), p.fov.toFixed(0), w, hgt, devicePixelRatio, this.hover?.key, this.past, this.show, root.dataset.size, getLang()].join()
    if (key !== this.drawn) {
      this.drawn = key
      this.draw(p, w, hgt, k)
    }
    if (this.open && performance.now() > this.tick) {
      this.tick = performance.now() + 300
      this.here()
    }
  }

  /** En petit, une seule date : la position doit se lire d'un coup d'œil. */
  private get layer() {
    return this.open ? this.show : this.app.epoch === NOW ? 'now' : 'past'
  }

  private bit(e: EpochCode) {
    return 1 << this.file!.epochs.indexOf(e)
  }

  /** Disparu, construit ou resté, entre la date du plan et aujourd'hui. */
  private sort() {
    const a = this.bit(this.past), b = this.bit(NOW), then = new Set<string>(), now = new Set<string>()
    for (const s of this.shapes) {
      if (s.item.e & a) then.add(s.key)
      if (s.item.e & b) now.add(s.key)
    }
    return (s: Shape): 'gone' | 'built' | 'kept' | null => {
      const e = s.item.e
      if (this.layer !== 'both') return e & (this.layer === 'past' ? a : b) ? 'kept' : null
      if (e & b) return then.has(s.key) ? 'kept' : 'built'
      return e & a && !now.has(s.key) ? 'gone' : null // même bâtiment agrandi : seule son emprise actuelle est tracée
    }
  }

  private draw(p: ReturnType<Plan['eye']>, w: number, hgt: number, k: number) {
    const r = Math.min(devicePixelRatio, 2), c = this.map
    if (c.width !== Math.round(w * r) || c.height !== Math.round(hgt * r)) (c.width = Math.round(w * r)), (c.height = Math.round(hgt * r))
    const g = c.getContext('2d')!, { x, y } = this.at
    g.setTransform(r, 0, 0, r, 0, 0)
    g.fillStyle = INK.street
    g.fillRect(0, 0, w, hgt)
    // Repère du plan : le nord en haut, donc y inversé.
    const world = () => g.setTransform(k * r, 0, 0, -k * r, (w / 2 - x * k) * r, (hgt / 2 + y * k) * r)
    world()
    g.fillStyle = INK.water
    g.fill(this.water, 'evenodd')
    const kind = this.sort(), half = [w / 2 / k, hgt / 2 / k]
    const near = this.shapes.filter((s) => s.box[2] > x - half[0] && s.box[0] < x + half[0] && s.box[3] > y - half[1] && s.box[1] < y + half[1])
    const lists = { kept: [] as Shape[], built: [] as Shape[], gone: [] as Shape[] }
    for (const s of near) { const v = kind(s); if (v) lists[v].push(s) }
    g.lineJoin = 'round'
    g.lineWidth = Math.min(0.5, 0.8 / k)
    g.strokeStyle = INK.street
    for (const v of ['kept', 'built'] as const) {
      g.fillStyle = v === 'built' ? INK.built : this.layer === 'both' ? INK.kept : INK.only
      for (const s of lists[v]) g.fill(s.path, 'evenodd'), g.stroke(s.path)
    }
    // Un bâtiment neuf occupe souvent la place d'un ancien : l'ancien se lit par-dessus, en hachures.
    this.hatch ??= stripes(g, INK.gone)
    this.hatch?.setTransform(new DOMMatrix([1 / k / r, 0, 0, -1 / k / r, 0, 0]))
    g.fillStyle = this.hatch ?? INK.gone
    g.strokeStyle = INK.gone
    g.lineWidth = 1.6 / k
    for (const s of lists.gone) g.fill(s.path, 'evenodd'), g.stroke(s.path)
    if (this.hover && this.open) {
      g.strokeStyle = '#fff'
      g.lineWidth = 2.2 / k
      g.stroke(this.hover.path)
    }
    g.setTransform(r, 0, 0, r, 0, 0)
    if (this.open && k > 0.9) this.names(g, w, hgt, k)
    this.marker(g, w / 2 + (p.x - x) * k, hgt / 2 - (p.y - y) * k, p)
  }

  private names(g: CanvasRenderingContext2D, w: number, hgt: number, k: number) {
    const size = clamp(11 + k * 1.6, 13, 17), used: [number, number, number][] = []
    g.font = `500 ${size}px 'Barlow Semi Condensed', sans-serif`
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.lineJoin = 'round'
    g.lineWidth = 4
    g.strokeStyle = 'rgb(0 0 0 / 0.82)'
    g.fillStyle = '#fff'
    const year = Number(this.layer === 'now' ? NOW : this.past)
    for (const l of this.labels) {
      const px = w / 2 + (l.x - this.at.x) * k, py = hgt / 2 - (l.y - this.at.y) * k
      if (px < 40 || py < 40 || px > w - 40 || py > hgt - 40) continue
      const s = l.street, text = s.old && year < s.old.to ? s.old.fr : s.fr, half = g.measureText(text).width / 2
      if (half * 2 > l.length * k * 1.15) continue
      const spots = [-0.8, -0.4, 0, 0.4, 0.8].map((q): [number, number, number] => [px + Math.cos(l.angle) * half * q, py - Math.sin(l.angle) * half * q, size * 0.9])
      if (spots.some((a) => used.some((b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < a[2] + b[2]))) continue
      used.push(...spots)
      g.save()
      g.translate(px, py)
      g.rotate(-l.angle)
      g.strokeText(text, 0, 0)
      g.fillText(text, 0, 0)
      g.restore()
    }
  }

  /** Le regard : un point et le champ que l'on voit. */
  private marker(g: CanvasRenderingContext2D, x: number, y: number, p: ReturnType<Plan['eye']>) {
    const a = ((p.az - 90) * Math.PI) / 180, f = (Math.min(p.fov, 110) * Math.PI) / 360, len = this.open ? 74 : 46
    const grad = g.createRadialGradient(x, y, 0, x, y, len)
    grad.addColorStop(0, 'rgb(255 255 255 / 0.75)')
    grad.addColorStop(1, 'rgb(255 255 255 / 0)')
    g.beginPath()
    g.moveTo(x, y)
    g.arc(x, y, len, a - f, a + f)
    g.fillStyle = grad
    g.fill()
    g.beginPath()
    g.arc(x, y, this.open ? 7 : 5, 0, Math.PI * 2)
    g.fillStyle = '#fff'
    g.strokeStyle = '#000'
    g.lineWidth = 2
    g.fill()
    g.stroke()
  }

  // --- Gestes ---

  private local(e: { clientX: number; clientY: number }) {
    const r = this.map.getBoundingClientRect(), k = this.at.k
    return { x: this.at.x + (e.clientX - r.left - r.width / 2) / k, y: this.at.y - (e.clientY - r.top - r.height / 2) / k }
  }

  private under(e: { clientX: number; clientY: number }) {
    const p = this.local(e), g = this.map.getContext('2d')!, kind = this.sort()
    g.save()
    g.setTransform(1, 0, 0, 1, 0, 0)
    const hits = this.shapes.filter((s) => p.x >= s.box[0] && p.x <= s.box[2] && p.y >= s.box[1] && p.y <= s.box[3] && kind(s) && g.isPointInPath(s.path, p.x, p.y, 'evenodd'))
    g.restore()
    return hits.find((s) => kind(s) === 'gone') ?? hits[0] ?? null
  }

  /** « 3 rue du Renard-Prêchant. Disparu entre 1945 et 1978. » */
  private describe(s: Shape) {
    const f = this.file!, b = this.app.data.buildings[s.item.id], mark = (i: number) => f.epochs[i]
    const all = this.shapes.filter((q) => q.key === s.key).reduce((a, q) => a | q.item.e, 0)
    const on = f.epochs.map((_, i) => !!(all >> i & 1)), first = on.indexOf(true), last = on.lastIndexOf(true)
    const when = last < f.epochs.length - 1 ? t('planLost', mark(last), mark(last + 1)) : first > 0 ? t('planMade', mark(first - 1), mark(first)) : t('planOld', mark(0))
    const name = (b && (b.address?.[0] || pick(b.name))) || t('unknown')
    return [name[0].toUpperCase() + name.slice(1), when] as const
  }

  private zoom(f: number, e?: { clientX: number; clientY: number }) {
    const before = e && this.free ? this.local(e) : null
    this.at.k = clamp(this.at.k * f, 0.35, 9)
    if (before && e) {
      const now = this.local(e)
      this.at.x += before.x - now.x
      this.at.y += before.y - now.y
    }
  }

  private input() {
    const c = this.map
    c.addEventListener('pointerdown', (e) => {
      if (!this.open) return
      c.setPointerCapture(e.pointerId)
      this.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (this.fingers.size === 1) this.moved = 0
    })
    c.addEventListener('pointermove', (e) => {
      const f = this.fingers.get(e.pointerId)
      if (!f) return this.point(e)
      const dx = e.clientX - f.x, dy = e.clientY - f.y
      this.moved += Math.hypot(dx, dy)
      if (this.fingers.size === 2) {
        const o = [...this.fingers.entries()].find(([k]) => k !== e.pointerId)![1]
        this.zoom(Math.hypot(e.clientX - o.x, e.clientY - o.y) / Math.max(1, Math.hypot(f.x - o.x, f.y - o.y)))
      }
      Object.assign(f, { x: e.clientX, y: e.clientY })
      if (this.moved < 6) return
      this.free = true
      this.tip.hidden = true
      const n = this.fingers.size
      this.at.x -= dx / this.at.k / n
      this.at.y += dy / this.at.k / n
    })
    const up = (e: PointerEvent) => this.fingers.delete(e.pointerId)
    c.addEventListener('pointerup', up)
    c.addEventListener('pointercancel', up)
    c.addEventListener('pointerleave', () => ((this.hover = null), (this.tip.hidden = true)))
    c.addEventListener('click', (e) => {
      if (!this.open) return this.app.toggle('plan')
      if (this.moved >= 6 || !this.file) return
      const p = this.local(e)
      this.free = false
      this.app.visit(p.x, p.y)
    })
    c.addEventListener('wheel', (e) => {
      if (!this.open) return
      e.preventDefault()
      this.zoom(Math.exp(-clamp(e.deltaY, -120, 120) * 0.0022), e)
    }, { passive: false })
    c.addEventListener('keydown', (e) => {
      if (!this.open) {
        if (e.key === 'Enter' || e.key === ' ') e.preventDefault(), this.app.toggle('plan')
        return
      }
      const step = 60 / this.at.k, go = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key]
      if (go) (this.free = true), (this.at.x += go[0]), (this.at.y += go[1])
      else if (e.key === '+' || e.key === '=') this.zoom(1.25)
      else if (e.key === '-') this.zoom(0.8)
      else if (e.key === 'Enter') { const { x, y } = this.at; this.free = false; this.app.visit(x, y) }
      else return
      e.preventDefault()
      e.stopPropagation()
    })
  }

  private point(e: PointerEvent) {
    if (!this.open || !this.file || e.pointerType !== 'mouse') return
    this.hover = this.under(e)
    this.map.style.cursor = this.hover ? 'pointer' : 'crosshair'
    this.tip.hidden = !this.hover
    if (!this.hover) return
    const [name, when] = this.describe(this.hover), r = this.root.getBoundingClientRect()
    this.tip.replaceChildren(h('b', {}, name), h('span', {}, when))
    const x = clamp(e.clientX - r.left + 16, 0, r.width - 260), y = e.clientY - r.top + 18
    this.tip.style.transform = `translate(${x}px, ${y}px)`
  }
}

/** Place du nom : le milieu du plus long tronçon à peu près droit. */
function longest(street: App['data']['streets'][number]): Label | null {
  // Les tronçons bout à bout d'abord : la BD TOPO coupe les rues à chaque carrefour.
  const chains = street.lines.map((l) => { const c: [number, number][] = []; for (let i = 0; i < l.length; i += 2) c.push([l[i], l[i + 1]]); return c })
  const same = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.3
  for (let again = true; again; ) {
    again = false
    outer: for (let i = 0; i < chains.length; i++)
      for (let j = i + 1; j < chains.length; j++) {
        const a = chains[i], b = chains[j]
        const joined = same(a.at(-1)!, b[0]) ? [...a, ...b.slice(1)] : same(a.at(-1)!, b.at(-1)!) ? [...a, ...b.reverse().slice(1)] : same(a[0], b.at(-1)!) ? [...b, ...a.slice(1)] : same(a[0], b[0]) ? [...a.reverse(), ...b.slice(1)] : null
        if (!joined) continue
        chains[i] = joined
        chains.splice(j, 1)
        again = true
        break outer
      }
  }
  let best: Label | null = null
  for (const c of chains)
    for (let i = 0; i < c.length - 1; i++)
      for (let j = i + 1; j < c.length; j++) {
        const [ax, ay] = c[i], [bx, by] = c[j], length = Math.hypot(bx - ax, by - ay)
        if (length < (best?.length ?? 8)) continue
        const bend = Math.max(0, ...c.slice(i + 1, j).map(([x, y]) => Math.abs((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / length))
        if (bend > 3) continue
        let angle = Math.atan2(by - ay, bx - ax)
        if (Math.cos(angle) < 0) angle += Math.PI
        best = { x: (ax + bx) / 2, y: (ay + by) / 2, angle, length, street }
      }
  return best
}

function stripes(g: CanvasRenderingContext2D, color: string) {
  const c = document.createElement('canvas'), n = 9
  c.width = c.height = n
  const q = c.getContext('2d')!
  q.strokeStyle = color
  q.lineWidth = 3
  for (const d of [-n, 0, n]) q.moveTo(d - 1, n + 1), q.lineTo(d + n + 1, -1)
  q.stroke()
  return g.createPattern(c, 'repeat')
}
