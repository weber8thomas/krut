// Page de la rue. Adresse :
//   ?essai  scène d'essai et moteur léger (?essai&vrai : avec le vrai moteur)   ?leger  vraie scène, moteur léger
//   ?v=x,y,z,az,el,fov  vue exacte   &nu  sans interface   &lumiere=soir   ?debug  points de vue   ?bench  mesure
import { Chargement, images } from './charge'
import { Banc, type Temps } from './ihm/banc'
import { Interface } from './ihm'
import { Navigation } from './nav'
import type { Lumiere, Moteur, Pose } from './types'

type Fabrique = { Moteur: new (vue: HTMLCanvasElement) => Moteur }

const q = new URLSearchParams(location.search)
const racine = document.getElementById('rue')!
if (q.has('nu')) racine.dataset.nu = '1'
const ihm = new Interface(racine)
const vrai = import.meta.glob<Fabrique>('./moteur/index.ts')['./moteur/index.ts']
const leger = q.has('leger') || (q.has('essai') && !q.has('vrai')) || !vrai

let moteur: Moteur | null = null
let nav: Navigation | null = null
let banc: Banc | null = null
let premiere = false, complete = false, dessinees = 0
const temps: Temps = { premiere: 0, complete: 0, saccades: 0, pire: 0 }

const vueImposee = (): (Pose & { fov?: number }) | null => {
  const n = q.get('v')?.split(',').map(Number)
  if (!n || n.length < 5 || n.some((x) => !Number.isFinite(x))) return null
  const [x, y, z, az, el, fov] = n
  return { x, y, z, az, el, fov }
}

const rue = {
  /** Le robot met la boucle en pause pour avancer lui-même. */
  pause: false,
  get nav() {
    return nav
  },
  etat: () => ({
    pret: complete && dessinees > 3,
    premiere,
    api: moteur?.api ?? null,
    moteur: leger ? 'leger' : 'vrai',
    mesures: moteur?.mesures() ?? null,
    pose: nav?.pose ?? null,
    mode: nav?.mode ?? 'rue',
    enVol: nav?.enVol ?? false,
    capture: nav?.capture ?? false,
    lumiere: ihm.lumiere,
    temps: { ...temps },
    banc: '',
  }),
}
declare global {
  interface Window {
    rue: typeof rue
  }
}
window.rue = rue

function boucle(m: Moteur, n: Navigation) {
  let avant = performance.now(), tPose = 0
  const pas = (t: number) => {
    requestAnimationFrame(pas)
    const dt = Math.max(0, (t - avant) / 1000)
    if (!complete && t - avant > 50 && !document.hidden) {
      temps.saccades++
      temps.pire = Math.max(temps.pire, t - avant)
    }
    avant = t
    if (rue.pause) return
    banc?.pas(t)
    const bouge = n.pas(dt)
    m.image(Math.min(dt, 0.1), bouge)
    ihm.repere(m.camera, n.repere)
    if (complete) dessinees++
    if (q.has('debug') && t - tPose > 200) {
      tPose = t
      const p = n.pose, x = m.mesures()
      ihm.mesure(`${[p.x, p.y, p.z].map((v) => v.toFixed(2)).join(', ')}, ${p.az.toFixed(1)}, ${p.el.toFixed(1)}, ${p.fov.toFixed(1)}\n${m.api}, ${x.appels} appels, ${(x.triangles / 1000).toFixed(0)} k triangles, ${x.ms.toFixed(1)} ms`)
    }
  }
  requestAnimationFrame(pas)
}

async function demarre() {
  const ch = new Chargement(q.has('essai') ? './rue-essai/' : './rue/', () => moteur!)
  ch.progres = (p, tout) => ihm.avance(premiere ? tout : Math.max(0.02, p))
  const [mod, scene] = await Promise.all([leger ? (import('./leger') as Promise<Fabrique>) : vrai(), ch.liste()])
  const m = (moteur = new mod.Moteur(ihm.vue))
  const pret = m.init()
  const suite = ch.charge(pret)
  const [collision] = await Promise.all([ch.collision(), pret])

  const n = (nav = new Navigation(ihm.vue, m.camera))
  ihm.branche(n)
  n.monde(collision, scene)
  const v = vueImposee()
  if (v) n.va(v)
  ihm.surLumiere = (l: Lumiere) => m.lumiere(l)
  const taille = () => {
    const w = Math.max(1, ihm.vue.clientWidth), h = Math.max(1, ihm.vue.clientHeight)
    m.taille(w, h)
    m.camera.aspect = w / h
    m.camera.updateProjectionMatrix()
  }
  new ResizeObserver(taille).observe(ihm.vue)
  taille()
  n.pas(0)
  if (q.get('lumiere') === 'soir') ihm.lumiere = 'soir'
  ihm.libelles()
  m.lumiere(ihm.lumiere, true)

  await suite.premiere
  m.image(0, true)
  premiere = true
  boucle(m, n)
  await images(1)
  temps.premiere = performance.now()
  ihm.premiereImage()
  if (q.has('debug')) ihm.debug(scene.vues, (nom) => n.va(scene.vues[nom]))
  if (document.activeElement === document.body) ihm.vue.focus({ preventScroll: true })

  const rates = await suite.tout
  complete = true
  await images(2)
  temps.complete = performance.now()
  ihm.fini(rates)
  if (q.has('bench')) mesure(m, n)
}

async function mesure(m: Moteur, n: Navigation) {
  racine.dataset.banc = '1'
  const b = (banc = new Banc(n, m, ihm.vue))
  while (!b.fini) await images(5).then(() => new Promise((r) => setTimeout(r, 50)))
  banc = null
  const texte = await b.tableau(racine, temps, () => {
    document.getElementById('banc')?.remove()
    void mesure(m, n)
  })
  const e = rue.etat
  rue.etat = () => ({ ...e(), banc: texte })
}

ihm.vue.addEventListener('webglcontextlost', () => ihm.erreur('L’affichage 3D s’est arrêté.'))
demarre().catch((e) => {
  console.error(e)
  ihm.erreur('La rue n’a pas pu être chargée.')
})
