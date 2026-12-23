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
}

export class Markers {
  private list: Mark[] = []
  private key = ''
  private tick = 0
  private turn = 0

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
        id, pos, el, mesh, hidden: false,
        remove() {
          el.remove()
          w.stage.scene.remove(mesh)
          w.stage.casters.remove(shade)
          ;(mesh.material as THREE.Material).dispose()
        },
      })
    }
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
    for (const m of this.list) {
      const gone = app.photo !== null || (app.rig.flying && app.rig.mode === 'air')
      m.mesh.visible = app.photo !== m.id
      v.copy(m.pos)
      v.y += app.rig.mode === 'air' ? 0.4 : 0.42
      const far = v.distanceTo(cam.position)
      v.project(cam)
      const walk = app.rig.mode === 'walk'
      const show = !gone && v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05 && (!walk || (far < 130 && far > 1.2 && !m.hidden))
      m.el.hidden = !show
      if (show) m.el.style.transform = `translate(${(((v.x + 1) / 2) * r.clientWidth).toFixed(1)}px, ${(((1 - v.y) / 2) * r.clientHeight).toFixed(1)}px) translate(-50%, -100%)`
    }
  }
}
