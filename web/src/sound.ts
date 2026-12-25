// Ambiance sonore par époque : muette tant que l'utilisateur ne l'a pas demandée. Rien n'est chargé avant.
// Les fichiers sont recomposés par pipeline/sound.py ; ce ne sont pas des archives (voir la page Sources).
import type { EpochCode } from './engine/types'
import { EPOCH } from './epochs'

/** Tour de boucle et marge à chaque bout du fichier, en secondes : L et MARGE de pipeline/sound.py. */
const LOOP = 75
const PAD = 0.5
const VOLUME = 0.7
const FADE = 1.4

export class Sound {
  on = false
  private ctx: AudioContext | null = null
  private now: { node: AudioBufferSourceNode; gain: GainNode } | null = null
  private code: EpochCode | null = null

  available(code: EpochCode) {
    return EPOCH[code].sound !== null
  }

  /** Appelé par un clic : c'est lui qui autorise le navigateur à jouer. */
  toggle(code: EpochCode) {
    this.on = !this.on
    if (this.on) {
      this.ctx ??= new AudioContext({ sampleRate: 32000 }) // au-delà de 16 kHz les fichiers sont vides : un tiers de mémoire en moins
      void this.ctx.resume()
    }
    this.play(code)
  }

  /** Fondu d'une ambiance à l'autre. */
  play(code: EpochCode) {
    if (this.on && this.code === code) return
    this.fadeOut()
    this.code = this.on ? code : null
    const file = EPOCH[code].sound
    if (this.on && file) this.start(code, new URL('sound/' + file, document.baseURI).href).catch(() => {
      if (this.code === code) this.code = null // un nouvel essai reste possible
    })
  }

  private async start(code: EpochCode, url: string) {
    const ctx = this.ctx!
    const res = await fetch(url)
    if (!res.ok) throw new Error(url)
    const buffer = await ctx.decodeAudioData(await res.arrayBuffer())
    if (this.code !== code || this.now) return // l'époque a changé pendant le chargement
    const node = ctx.createBufferSource(), gain = ctx.createGain()
    node.buffer = buffer
    // Boucle prise entre les deux marges : ni blanc ni couture, quel que soit le décalage du codage.
    Object.assign(node, { loop: true, loopStart: PAD, loopEnd: PAD + LOOP })
    gain.gain.setValueAtTime(0, ctx.currentTime)
    gain.gain.linearRampToValueAtTime(VOLUME, ctx.currentTime + FADE)
    node.connect(gain).connect(ctx.destination)
    node.start(0, PAD)
    this.now = { node, gain }
  }

  private fadeOut() {
    if (!this.now) return
    const { node, gain } = this.now, t = this.ctx!.currentTime
    gain.gain.cancelScheduledValues(t)
    gain.gain.setValueAtTime(gain.gain.value, t)
    gain.gain.linearRampToValueAtTime(0, t + FADE)
    node.stop(t + FADE)
    this.now = null
  }
}
