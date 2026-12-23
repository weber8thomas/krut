import { de } from './de'
import { fr, type Strings } from './fr'

export type Lang = 'fr' | 'de'
export type Bilingual = { fr: string; de?: string } | string | undefined

const tables: Record<Lang, Strings> = { fr, de }
let lang: Lang = 'fr'

export const getLang = () => lang
export function setLang(l: Lang) {
  lang = l
  document.documentElement.lang = l
}
export function t(k: keyof Strings, ...args: (string | number)[]): string {
  return tables[lang][k].replace(/\{(\d)\}/g, (_, i) => String(args[i]))
}
/** Texte bilingue d'une fiche ; le français sert de repli. */
export function pick(b: Bilingual): string {
  if (!b) return ''
  return typeof b === 'string' ? b : ((lang === 'de' && b.de) || b.fr)
}
/** Vrai si le texte affiché n'est pas dans la langue du site. */
export const isFallback = (b: Bilingual) => lang === 'de' && !!b && typeof b !== 'string' && !b.de
