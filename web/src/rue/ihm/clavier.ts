// Noms des touches telles qu'elles sont gravées : les commandes suivent la position, l'aide doit suivre le clavier.
interface Disposition {
  get(code: string): string | undefined
}

const FRANCAIS: Record<string, string> = { KeyW: 'Z', KeyA: 'Q', KeyS: 'S', KeyD: 'D' }
const noms: Record<string, string> = { KeyW: 'W', KeyA: 'A', KeyS: 'S', KeyD: 'D', KeyC: 'C' }
// Avant toute preuve : clavier français pour un navigateur en français de France ou de Belgique.
if (/^fr(-FR|-BE|-LU)?$/i.test(navigator.language)) Object.assign(noms, FRANCAIS)

export const mac = /mac/i.test(navigator.platform)
export const touche = (code: string) => noms[code]
export const marche = () => noms.KeyW + noms.KeyA + noms.KeyS + noms.KeyD

let change = () => {}
export const surClavier = (f: () => void) => (change = f)

function apprend(l: Record<string, string>) {
  const avant = JSON.stringify(noms)
  Object.assign(noms, l)
  if (JSON.stringify(noms) !== avant) change()
}

// Chrome et Edge donnent la disposition ; ailleurs, on l'apprend des premières touches frappées.
let sure = false
;(navigator as { keyboard?: { getLayoutMap?: () => Promise<Disposition> } }).keyboard?.getLayoutMap?.().then(
  (d) => {
    const l: Record<string, string> = {}
    for (const c of Object.keys(noms)) {
      const t = d.get(c)
      if (t) l[c] = t.toUpperCase()
    }
    sure = Object.keys(l).length === Object.keys(noms).length
    apprend(l)
  },
  () => {},
)
addEventListener(
  'keydown',
  (e) => {
    if (sure || !/^Key/.test(e.code) || !/^\p{L}$/u.test(e.key)) return
    const t = e.key.toUpperCase(), c = e.code
    if ((c === 'KeyW' && t === 'Z') || (c === 'KeyA' && t === 'Q') || (c === 'KeyQ' && t === 'A') || (c === 'KeyZ' && t === 'W')) apprend(FRANCAIS)
    else if ((c === 'KeyW' && t === 'W') || (c === 'KeyA' && t === 'A') || (c === 'KeyQ' && t === 'Q')) apprend({ KeyW: 'W', KeyA: 'A', KeyS: 'S', KeyD: 'D' })
    if (c in noms) apprend({ [c]: t })
  },
  true,
)
