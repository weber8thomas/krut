// Ambiance sonore par époque : muette tant que l'utilisateur ne l'a pas demandée, et absente tant que
// les fichiers n'existent pas (champ « sound » de src/epochs/<code>/index.ts).
import type { EpochCode } from './engine/types'
import { SKINS } from './epochs'

export class Sound {
  on = false
  private el: HTMLAudioElement | null = null
  private code: EpochCode | null = null

  available(code: EpochCode) {
    return SKINS[code].sound !== null
  }

  toggle(code: EpochCode) {
    this.on = !this.on
    this.play(code)
  }

  /** Fondu d'une ambiance à l'autre. */
  play(code: EpochCode) {
    if (this.code === code && this.on === !!this.el) return
    const old = this.el
    if (old) {
      const t = setInterval(() => {
        old.volume = Math.max(0, old.volume - 0.06)
        if (old.volume <= 0) (clearInterval(t), old.pause())
      }, 40)
    }
    this.el = null
    this.code = code
    const file = SKINS[code].sound
    if (!this.on || !file) return
    const el = (this.el = new Audio(new URL('sound/' + file, document.baseURI).href))
    el.loop = true
    el.volume = 0
    void el.play().then(() => {
      const t = setInterval(() => {
        el.volume = Math.min(0.5, el.volume + 0.03)
        if (el.volume >= 0.5 || el !== this.el) clearInterval(t)
      }, 40)
    }, () => (this.on = false))
  }
}
