// Page de la rue. Adresse :
//   ?epoque=1932  époque montrée d'abord
//   ?essai  scène d'essai et moteur léger (?essai&vrai : avec le vrai moteur)   ?leger  vraie scène, moteur léger
//   ?v=x,y,z,az,el,fov  vue exacte   &nu  sans interface   &lumiere=couvert   ?debug  points de vue   ?bench  mesure
//   &seule  ne charge que l'époque montrée   &faible  imite un poste modeste
import { Chargement, images } from './charge'
import { Banc, type Temps } from './ihm/banc'
import { Interface } from './ihm'
import { journal } from './journal'
import { Navigation } from './nav'
import type { Monde } from './nav/monde'
import type { Decor, Epoque, Lumiere, Moteur, Pose, SceneFile } from './types'

type Fabrique = { Moteur: new (vue: HTMLCanvasElement) => Moteur }

/** Une époque de la rue, et où en est son chargement. */
interface Rue {
  nom: Epoque
  ch: Chargement
  scene: SceneFile
  decor: Decor | null
  monde: Monde | null
  /** Assez chargée pour être montrée. */
  prete: boolean
  complete: boolean
  progres: number
}

const q = new URLSearchParams(location.search)
const racine = document.getElementById('rue')!
if (q.has('nu')) racine.dataset.nu = '1'
const ihm = new Interface(racine)
const vrai = import.meta.glob<Fabrique>('./moteur/index.ts')['./moteur/index.ts']
const leger = q.has('leger') || (q.has('essai') && !q.has('vrai')) || !vrai
journal.actif = q.has('bench') || q.has('debug') || q.has('sonde')

let moteur: Moteur | null = null
let nav: Navigation | null = null
let banc: Banc | null = null
let premiere = false, complete = false, toutPret = false, dessinees = 0
const temps: Temps = { premiere: 0, complete: 0, tout: 0 }

const rues: Partial<Record<Epoque, Rue>> = {}
let active: Epoque = '2026'
/** Époque demandée avant la fin de son chargement. */
let voulue: Epoque | null = null
let occupe = false
/** Part de 2026 à l'écran, ou null hors comparaison. */
let rideau: number | null = null
/** À faire juste après la prochaine image, tant que le canevas est lisible. */
let apres: (() => void) | null = null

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
  journal,
  etat: () => ({
    pret: complete && dessinees > 3,
    toutPret,
    premiere,
    epoque: active,
    epoques: Object.values(rues).filter((r) => r.complete).map((r) => r.nom),
    comparaison: rideau,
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
    journal.image(t - avant)
    avant = t
    if (rue.pause) return
    banc?.pas(t)
    const bouge = journal.etape('marche et collisions', () => n.pas(dt))
    m.image(Math.min(dt, 0.1), bouge)
    apres?.()
    apres = null
    ihm.repere(m.camera, n.repere)
    if (complete) dessinees++
    // Collisions de l'autre époque : préparées par petits bouts.
    for (const r of Object.values(rues)) if (r.nom !== active) journal.etape('marche et collisions', () => r.monde?.prepare(2))
    if (q.has('debug') && t - tPose > 200) {
      tPose = t
      const p = n.pose, x = m.mesures()
      ihm.mesure(`${[p.x, p.y, p.z].map((v) => v.toFixed(2)).join(', ')}, ${p.az.toFixed(1)}, ${p.el.toFixed(1)}, ${p.fov.toFixed(1)}\n${m.api}, ${x.appels} appels, ${(x.triangles / 1000).toFixed(0)} k triangles, ${x.ms.toFixed(1)} ms`)
    }
  }
  requestAnimationFrame(pas)
}

/** Prépare le chargement d'une époque ; null si elle n'est pas en ligne. */
async function ouvre(nom: Epoque, base: string): Promise<Rue | null> {
  const r: Rue = { nom, ch: null!, scene: null!, decor: null, monde: null, prete: false, complete: false, progres: 0 }
  r.ch = new Chargement(base, () => r.decor!, () => (moteur as unknown as { renderer: unknown }).renderer)
  try {
    r.scene = await r.ch.liste()
  } catch (e) {
    if (nom === '2026') throw e
    return null
  }
  return (rues[nom] = r)
}

/** Charge une époque. `montrable` se résout quand elle peut s'afficher, `tout` quand rien ne manque. */
function charge(r: Rue, pret: Promise<unknown>) {
  const m = moteur!
  const decor = pret.then(async () => (r.decor = await m.decor(r.ch.base)))
  const suite = r.ch.charge(decor), collision = r.ch.collision().then((c) => journal.etape('collisions', () => (r.monde = Navigation.fabrique(c, r.scene))))
  const montrable = (async () => {
    await Promise.all([suite.premiere, collision])
    await r.decor!.prepare()
    r.prete = true
  })()
  const tout = (async () => {
    await montrable
    const rates = await suite.tout
    await r.decor!.prepare()
    r.complete = true
    return rates
  })()
  montrable.catch(() => {})
  tout.catch(() => {})
  return { montrable, tout }
}


function nomme(e: Epoque) {
  active = e
  document.title = `Rue du Jeu-de-Paume, Strasbourg, ${e}`
  ihm.epoque = e
  if (q.has('epoque') || e !== '2026') q.set('epoque', e)
  history.replaceState(null, '', '?' + q.toString().replace(/=(?=&|$)/g, '').replace(/%2C/g, ','))
}

/** Fond l'image présente dans la suivante, le temps de changer d'époque. */
const fond = (f: () => void) =>
  new Promise<void>((ok) => {
    apres = () => {
      ihm.fige()
      f()
      ok()
    }
  })

async function va(e: Epoque) {
  const m = moteur, n = nav, r = rues[e]
  if (!m || !n || !r || !premiere) return
  if (rideau !== null) compare(null)
  if (e === active) return void ((voulue = null), ihm.attend(null))
  voulue = e
  ihm.attend(e)
  if (occupe) return
  occupe = true
  try {
    if (!r.prete && m.faible) await remplace(m, n, r)
    else if (r.prete) {
      // Reflets de la bonne lumière avant de montrer.
      await r.decor!.prepare()
      if (voulue === e) await fond(() => (m.montre(r.decor!), n.echange(r.monde!), nomme(e)))
    } else return // montrée dès que chargée
    voulue = null
    ihm.attend(null)
  } finally {
    occupe = false
  }
}

/** Poste modeste : l'image reste figée, l'ancienne époque libère sa place, puis la nouvelle arrive. */
async function remplace(m: Moteur, n: Navigation, r: Rue) {
  const vieille = rues[active]!
  if (!vieille.complete) return
  await fond(() => {})
  ihm.tiens(true)
  vieille.decor?.libere()
  Object.assign(vieille, { decor: null, monde: null, prete: false, complete: false })
  try {
    const { montrable, tout } = charge(r, Promise.resolve())
    await montrable
    m.montre(r.decor!)
    n.echange(r.monde!)
    nomme(r.nom)
    await images(2)
    ihm.tiens(false)
    await tout
  } catch (e) {
    console.error(e)
    ihm.erreur('Cette époque n’a pas pu être chargée.')
  }
}

function compare(part: number | null) {
  const a = rues['2026'], b = rues['1932']
  if (!moteur || (part !== null && (moteur.faible || !a?.prete || !b?.prete))) return
  rideau = part
  moteur.compare(part === null ? null : (paire ??= [a!.decor!, b!.decor!]), part ?? 0.5)
  ihm.rideau.montre(part)
}
let paire: [Decor, Decor] | null = null

async function demarre() {
  const essai = q.has('essai')
  const [mod, une, deux] = await Promise.all([leger ? (import('./leger') as Promise<Fabrique>) : vrai(), ouvre('2026', essai ? './rue-essai/' : './rue/'), essai ? null : ouvre('1932', './rue-1932/')])
  const r = (q.get('epoque') === '1932' && deux) || une!, autre = r === une ? deux : une
  const m = (moteur = new mod.Moteur(ihm.vue))
  const montreProgres = () => {
    if (!complete) ihm.avance(r.progres)
    for (const x of [une, deux]) if (x) ihm.charge(x.nom, x.prete ? 1 : x.progres)
  }
  for (const x of [une, deux])
    if (x)
      x.ch.progres = (p, tout) => {
        x.progres = x !== r || premiere ? tout : Math.max(0.02, p)
        montreProgres()
      }
  if (deux) ihm.propose()
  nomme(r.nom)
  const n = (nav = new Navigation(ihm.vue, m.camera))
  const taille = () => {
    const w = Math.max(1, ihm.vue.clientWidth), h = Math.max(1, ihm.vue.clientHeight)
    m.camera.aspect = w / h
    m.camera.updateProjectionMatrix()
    m.taille(w, h)
  }
  const pret = m.init().then(() => {
    new ResizeObserver(taille).observe(ihm.vue)
    taille()
  })
  if (q.get('lumiere') === 'couvert') ihm.lumiere = 'couvert'
  ihm.libelles()
  m.lumiere(ihm.lumiere, true)
  ihm.surLumiere = (l: Lumiere) => m.lumiere(l)

  const suite = charge(r, pret)
  // La place du visiteur, avant de calculer la première image.
  const place = async () => {
    while (!r.monde) await Promise.race([suite.montrable, images(1)])
    ihm.branche(n)
    n.monde(r.monde, r.scene)
    const v = vueImposee()
    if (v) n.va(v)
    n.pas(0)
  }
  await Promise.all([place(), suite.montrable])
  m.montre(r.decor!)
  m.image(0, true)
  premiere = true
  boucle(m, n)
  await images(1)
  temps.premiere = performance.now()
  ihm.premiereImage()
  ihm.surEpoque = (e) => void va(e)
  ihm.surCompare = (p) => compare(p)
  if (q.has('debug')) ihm.debug(r.scene.vues, (nom) => n.va(r.scene.vues[nom]))
  if (document.activeElement === document.body) ihm.vue.focus({ preventScroll: true })

  const rates = await suite.tout
  complete = true
  await images(2)
  temps.complete = performance.now()
  ihm.fini(rates)

  if (autre && !q.has('seule') && !m.faible) {
    try {
      const s = charge(autre, Promise.resolve())
      await s.montrable
      montreProgres()
      ihm.comparable()
      if (voulue === autre.nom) void va(autre.nom)
      await s.tout
    } catch (e) {
      console.error(e)
      voulue = null
      ihm.retire(autre.nom)
    }
  }
  temps.tout = performance.now()
  toutPret = true
  await images(5)
  journal.charge = false
  if (q.has('bench')) mesure(m, n)
}

async function mesure(m: Moteur, n: Navigation) {
  racine.dataset.banc = '1'
  journal.longues = journal.longues.filter((x) => x.charge)
  journal.images = 0
  for (const k in journal.total) journal.total[k as keyof typeof journal.total] = 0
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
