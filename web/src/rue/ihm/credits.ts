// Sources regroupées au moment du build : data/rue/sources-*.json.
export interface Source {
  nom: string
  auteur?: string
  url?: string
  licence?: string
  usage?: string
  modifications?: string
}

const brut = import.meta.glob<unknown>('../../../../data/rue/sources-*.json', { eager: true, import: 'default' })

/** Accepte une liste, ou un objet qui en contient une. */
const liste = (v: unknown): Source[] =>
  Array.isArray(v) ? v.flatMap((x) => (x && typeof x === 'object' && 'nom' in x ? [x as Source] : [])) : v && typeof v === 'object' ? Object.values(v).flatMap(liste) : []

export const sources: Source[] = [...new Map(Object.values(brut).flatMap(liste).map((s) => [`${s.nom}|${s.url ?? ''}`, s])).values()].sort((a, b) => a.nom.localeCompare(b.nom, 'fr'))
