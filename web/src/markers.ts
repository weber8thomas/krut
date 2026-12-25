// Repères des photos d'archives : une chambre sur trépied dans la rue, une étiquette avec l'année.
import * as THREE from 'three'
import type { App } from './app'
import { tripod } from './engine/gl/tripod'
import { pick, t } from './i18n'

interface Mark {
  id: string
  pos: THREE.Vector3
  el: HTMLButtonElement
  mesh: THREE.Mesh
  remove(): void
  hidden: boolean
  /** Affiché à l'image précédente : il garde sa place, l'étiquette ne clignote pas. */
  shown: boolean
}

type Box = [x0: number, y0: number, x1: number, y1: number]
const hits = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
/** Éléments de l'interface qu'une étiquette ne doit jamais couvrir. */
const CHROME = ['title', 'b-menu', 'tools', 'year', 'place', 'epochs', 'hint', 'panel', 'caption']

export class Markers {
  private list: Mark[] = []
  private key = ''
  private tick = 0
  private turn = 0
  private chrome: Box[] = []
  private chromeAge = 1

  constructor(private app: App) {}

  get count() {
    return this.list.length
  }

  refresh() {
    const { app } = this
    const w = app.world
    const key = `${w ? app.epoch : ''}/${document.documentElement.lang}`
    if (key === this.key) return
    this.key = key
    for (const m of this.list) m.remove()
    this.list = []
    if (!w) return
    for (const [id, p] of app.located(app.epoch)) {
      const c = p.camera!
      const pos = new THREE.Vector3(c.x, c.z, -c.y)
      const { mesh, shade } = tripod(w.stage, app.backend)
      for (const o of [mesh, shade]) {
        o.position.copy(pos)
        o.rotation.y = (-c.az * Math.PI) / 180
        o.updateMatrixWorld(true)
      }
      w.stage.scene.add(mesh)
      w.stage.casters.add(shade)
      w.stage.dirty.push(new THREE.Box3().setFromCenterAndSize(pos, new THREE.Vector3(2, 4, 2)))
      w.stage.version++
      const el = document.createElement('button')
      el.className = 'mark'
      el.type = 'button'
      el.textContent = String(p.year ?? p.date ?? '')
      el.setAttribute('aria-label', `${t('photoGo')} : ${pick(p.title)}, ${p.date ?? p.year ?? ''}`)
      el.addEventListener('click', () => void app.goPhoto(id))
      app.ui.markers.append(el)
      this.list.push({
        id, pos, el, mesh, hidden: false, shown: false,
        remove() {
          el.remove()
          w.stage.scene.remove(mesh)
          w.stage.casters.remove(shade)
          ;(mesh.material as THREE.Material).dispose()
        },
      })
    }
  }

  /** Places prises par l'interface, relues quatre fois par seconde : elles changent peu. */
  private taken(dt: number): Box[] {
    this.chromeAge += dt
    if (this.chromeAge < 0.25) return this.chrome
    this.chromeAge = 0
    this.chrome = []
    const o = this.app.ui.canvas.getBoundingClientRect()
    for (const id of CHROME) {
      const e = document.getElementById(id)
      if (!e || e.hidden || e.classList.contains('gone')) continue
      const b = e.getBoundingClientRect()
      if (b.width && b.height) this.chrome.push([b.left - o.left - 6, b.top - o.top - 6, b.right - o.left + 6, b.bottom - o.top + 6])
    }
    return this.chrome
  }

  update(dt: number) {
    const { app } = this
    const cam = app.rig.camera, r = app.ui.canvas
    const v = new THREE.Vector3()
    this.tick += dt
    if (this.tick > 0.12 && this.list.length && app.rig.mode === 'walk') {
      // Un repère vérifié à la fois : caché par un mur, il s'efface.
      this.tick = 0
      const m = this.list[this.turn++ % this.list.length]
      const d = m.pos.clone().sub(cam.position), l = d.length()
      m.hidden = !!app.world?.cast(cam.position, d.normalize(), l - 0.5)
    }
    const seen: { m: Mark; x: number; y: number; far: number }[] = []
    const walk = app.rig.mode === 'walk'
    for (const m of this.list) {
      const gone = app.photo !== null || (app.rig.flying && !walk)
      // À la place du photographe, sa chambre s'efface : elle boucherait la vue.
      m.mesh.visible = app.photo !== m.id && !(walk && Math.hypot(m.pos.x - cam.position.x, m.pos.z - cam.position.z) < 1.3)
      v.copy(m.pos)
      v.y += walk ? 0.42 : 0.4
      const far = v.distanceTo(cam.position)
      v.project(cam)
      if (!gone && v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05 && (!walk || (far < 130 && far > 1.2 && !m.hidden)))
        seen.push({ m, x: ((v.x + 1) / 2) * r.clientWidth, y: ((1 - v.y) / 2) * r.clientHeight, far })
    }
    // Deux étiquettes ne se recouvrent pas : la plus proche passe, l'autre revient quand on approche. Le trépied, lui, reste.
    seen.sort((a, b) => Number(b.m.shown) - Number(a.m.shown) || a.far - b.far)
    const full = seen.length ? [...this.taken(dt)] : []
    const on = new Set<Mark>()
    for (const { m, x, y } of seen) {
      const box: Box = [x - 25, y - 36, x + 25, y]
      if (document.activeElement !== m.el && full.some((b) => hits(box, b))) continue
      full.push(box)
      on.add(m)
      m.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`
    }
    for (const m of this.list) m.el.hidden = !(m.shown = on.has(m))
  }
}
