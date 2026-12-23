// Dérive public/data/*.json de data/ : fiches allégées, images et sources. Tolère tout ce qui manque.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = fileURLToPath(new URL('../../', import.meta.url))
const DATA = join(ROOT, 'data'), OUT = fileURLToPath(new URL('../public/data/', import.meta.url))
const YEARS = [1895, 1913, 1932, 1945, 1978, 2026]

const read = (f, d) => {
  try {
    return JSON.parse(readFileSync(f, 'utf8'))
  } catch (e) {
    if (existsSync(f)) console.warn('data :', f, e.message)
    return d
  }
}
/** Accepte { clé: objet }, { images: {...} } ou une liste d'objets avec id. */
const table = (x) => {
  const v = x?.images ?? x?.sources ?? x ?? {}
  return Array.isArray(v) ? Object.fromEntries(v.filter((i) => i?.id).map((i) => [i.id, i])) : v
}

// On repart de zéro : une image retirée de la liste ne doit pas rester dans le site.
rmSync(OUT, { recursive: true, force: true })
mkdirSync(join(OUT, 'images'), { recursive: true })

/** Références uniques, sans celles qui citent une image écartée. */
const refs = (list) => [...new Set(list ?? [])].filter((r) => !withheld.has(r) && !withheld.has(r.split(':')[0]))

const sources = table(read(join(DATA, 'sources.json'), {}))
const raw = table(read(join(DATA, 'images.json'), {}))
const images = {}
/** Images écartées : ni fichier, ni fiche, ni clé dans ce qui part au navigateur. */
const withheld = new Set()
for (const [id, i] of Object.entries(raw)) {
  // Pas de licence claire : l'image ne part pas en ligne.
  const licence = i.licence ?? i.license
  if (!licence || /non pr[ée]cis|unknown|inconnu/i.test(licence) || i.publish === false) {
    withheld.add(id)
    continue
  }
  const y = String(i.year ?? i.date ?? '').match(/1[89]\d\d|20\d\d/)
  const out = {
    title: i.title ?? i.caption, date: i.date ? String(i.date) : undefined, year: y ? Number(y[0]) : undefined, licence, url: i.url,
    credit: [i.credit?.includes(i.author) ? null : i.author, i.credit].filter((s) => s && !/inconnu/i.test(s)).join(', ') || undefined,
    width: i.size?.[0], height: i.size?.[1],
  }
  const local = i.file ?? i.path ?? i.local
  if (local) {
    const from = [join(ROOT, local), join(DATA, local), join(DATA, 'images', basename(local))].find(existsSync)
    if (from) {
      const name = id.replace(/[^\w-]/g, '_') + extname(from)
      copyFileSync(from, join(OUT, 'images', name))
      out.file = 'images/' + name
    }
  }
  // Prise de vue : data/images.json donne un cap et un champ horizontal, le site attend un champ vertical.
  const c = i.camera
  if (c && out.width && out.height && ['x', 'y', 'z', 'heading', 'fov'].every((k) => typeof c[k] === 'number')) {
    const v = (Math.atan((Math.tan((c.fov * Math.PI) / 360) * out.height) / out.width) * 360) / Math.PI
    out.camera = { x: c.x, y: c.y, z: c.z, az: c.heading, pitch: c.pitch ?? 0, fov: Math.round(v * 100) / 100, certainty: c.confidence }
  } else if (c) console.warn('data : prise de vue incomplète :', id)
  images[id] = out
}

// Une source reste citée quand son image est écartée, mais sans lien vers cette image.
const hidden = new Set([...withheld].map((id) => raw[id].url).filter(Boolean))
for (const [k, s] of Object.entries(sources)) if (hidden.has(s.url)) sources[k] = { ...s, url: undefined }

// Faits datés par bâtiment, relevés dans les archives (en français).
const facts = {}
const hist = join(DATA, 'history')
for (const f of existsSync(hist) ? readdirSync(hist).filter((f) => f.endsWith('.json')) : [])
  for (const [id, b] of Object.entries(read(join(hist, f), {}).buildings ?? {}))
    facts[id] = (b.facts ?? []).filter((x) => x.text).map((x) => ({ year: x.year, text: x.text, certainty: x.certainty, sources: refs(x.sources) }))

const buildings = {}
const dir = join(DATA, 'buildings')
for (const f of existsSync(dir) ? readdirSync(dir).filter((f) => f.endsWith('.json')).sort() : []) {
  const b = read(join(dir, f), null)
  if (!b?.id) continue
  buildings[b.id] = {
    id: b.id, address: b.address, name: b.name, summary: b.summary, images: b.images?.filter((i) => images[i]),
    states: (b.states ?? []).map((s) => {
      const c = (s.facades ?? []).map((x) => x.certainty)
      const all = refs([...(s.sources ?? []), ...(s.facades ?? []).flatMap((x) => x.sources ?? [])])
      return { from: s.from ?? null, to: s.to ?? null, certainty: s.certainty, facades: c.length ? Math.max(...c) : undefined, sources: all, note: s.note, ruin: s.ruin || undefined }
    }),
    facts: facts[b.id]?.length ? facts[b.id] : undefined,
  }
}
const used = new Set(Object.values(buildings).flatMap((b) => [...b.states, ...(b.facts ?? [])].flatMap((s) => s.sources.map((r) => r.split(':')[0]))))
const missing = [...used].filter((k) => !sources[k])
if (missing.length) console.warn('data : sources absentes de sources.json :', missing.join(', '))

for (const [n, v] of Object.entries({ buildings, images, sources })) {
  const text = JSON.stringify(v)
  // Garde-fou : la construction s'arrête si une image écartée apparaît quelque part.
  for (const id of withheld) if (text.includes(JSON.stringify(id).slice(1, -1)) || (raw[id].url && text.includes(raw[id].url))) throw new Error(`data : l'image écartée ${id} apparaît dans ${n}.json`)
  writeFileSync(join(OUT, n + '.json'), text)
}
const dated = YEARS.map((y) => `${y} : ${Object.values(buildings).filter((b) => b.states.some((s) => (s.from ?? -1e9) <= y && y < (s.to ?? 1e9))).length}`).join(', ')
console.log(`data : ${Object.keys(buildings).length} fiches (${dated}), ${Object.keys(images).length} images${withheld.size ? `, ${withheld.size} écartées (droits)` : ''}, ${Object.keys(sources).length} sources`)
