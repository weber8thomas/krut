// Sources regroupées au moment du build : data/rue/sources-1932-*.json pour 1932, les autres sources-*.json pour 2026.
// Rien d'interne au projet n'en sort.
import type { Epoque } from '../types'

export interface Source {
  nom: string
  auteur?: string
  url?: string
  licence?: string
  usage?: string
  modifications?: string
  /** Texte de licence à reproduire tel quel (MIT). */
  mention?: string
}

const brut = import.meta.glob<unknown>('../../../../data/rue/sources-*.json', { eager: true, import: 'default' })

/** Toutes les fiches, quelle que soit la forme du fichier : liste, `sources: […]`, `modeles: { c3: {…} }`. */
const liste = (v: unknown): Source[] =>
  !v || typeof v !== 'object' ? [] : typeof (v as Source).nom === 'string' ? [v as Source] : Object.values(v).flatMap(liste)

const INTERNE = /\b(dépôt|assets|pipeline|script)\b|data\/|\.(npy|py|json)\b|fiches|\b2B8\d+/i
/** Retire d'un texte les morceaux qui ne parlent qu'à l'équipe. */
const propre = (t = '') => t.split(/,\s+|\s*;\s+/).filter((x) => !INTERNE.test(x)).join(', ').replace(/ du projet\b/g, '').replace(/\.$/, '')
const licence = (l = '') => l.replace(/^CC0.*/, 'CC0 1.0').replace(/^(etalab-2\.0|Licence Ouverte 2\.0).*/i, 'Licence Ouverte 2.0')

const nomCourt = (s: Source) => s.nom.toLowerCase().replace(/[^a-z0-9]/g, '')
const trie = (l: Source[]) => l.sort((a, b) => a.nom.localeCompare(b.nom, 'fr', { sensitivity: 'base' }))
function unique(l: Source[], cle: (s: Source) => string): Source[] {
  const m = new Map<string, Source>()
  for (const s of l) {
    const d = m.get(cle(s))
    // Même source citée par deux lots : on garde l'auteur le plus précis.
    if (!d || (s.auteur?.length ?? 0) > (d.auteur?.length ?? 0)) m.set(cle(s), s)
  }
  return trie([...m.values()])
}

const estBY = (s: Source) => /\bCC[ -]?BY/i.test(s.licence ?? '')

export interface Credits {
  /** Attribution exigée : titre, auteur, lien, licence, modifications. Aucune fiche n'est écartée. */
  attributions: Source[]
  /** Données de la collectivité, hors photos déjà créditées en toutes lettres. */
  donnees: Source[]
  autres: Source[]
}

function range(e: Epoque): Credits {
  const fiches = Object.entries(brut)
    .filter(([f]) => /sources-1932-/.test(f) === (e === '1932'))
    .flatMap(([, v]) => liste(v))
    .map((s) => ({ ...s, auteur: s.auteur?.replace(/^projet ; /i, ''), licence: licence(s.licence), usage: propre(s.usage), modifications: propre(s.modifications) }))
  const publiques = fiches.filter((s) => s.licence && !/^(projet|sans objet)|dépôt|fiches/i.test(s.licence) && !/archi-?wiki|archives de la ville/i.test(s.nom + s.auteur + s.url))
  const ouverte = (s: Source) => s.licence === 'Licence Ouverte 2.0'
  return {
    attributions: unique(fiches.filter(estBY), (s) => `${nomCourt(s)}|${s.auteur}|${s.url}`),
    donnees: unique(publiques.filter((s) => ouverte(s) && !/panoramax/i.test(s.nom + s.url)), nomCourt),
    autres: unique(publiques.filter((s) => !estBY(s) && !ouverte(s)), nomCourt).map((s) => ({ ...s, nom: s.nom.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()) })),
  }
}

export const credits: Record<Epoque, Credits> = { '2026': range('2026'), '1932': range('1932') }
