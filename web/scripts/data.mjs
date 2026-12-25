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
  // La prise de vue calée sur des repères (data/poses, calculée par pipeline/pose.py) l'emporte sur celle du relevé.
  const pose = read(join(DATA, 'poses', id + '.json'), null)
  const c = pose?.camera ? { ...i.camera, ...pose.camera } : i.camera
  if (c && out.width && out.height && ['x', 'y', 'z', 'heading', 'fov'].every((k) => typeof c[k] === 'number')) {
    const v = (Math.atan((Math.tan((c.fov * Math.PI) / 360) * out.height) / out.width) * 360) / Math.PI
    // Décentrement rapporté à la focale : il ne dépend plus de la taille de l'image.
    const focal = out.width / 2 / Math.tan((c.fov * Math.PI) / 360), r = (n) => Math.round(n * 1e5) / 1e5
    out.camera = { x: c.x, y: c.y, z: c.z, az: c.heading, pitch: c.pitch ?? 0, fov: r(v), certainty: c.confidence }
    if (c.roll) out.camera.roll = c.roll
    if (c.cx || c.cy) Object.assign(out.camera, { sx: r((c.cx ?? 0) / focal), sy: r((c.cy ?? 0) / focal) })
    if (pose?.camera && pose.ecart_px) out.camera.gap = pose.ecart_px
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

// Lien entre un état et ses images : le numéro de fichier Archi-Wiki, cité dans les sources et présent dans l'adresse de l'image.
// Cinq chiffres au moins : plus court, ce serait une année.
const byNumber = {}
for (const [id, i] of Object.entries(images)) {
  const n = /(\d{5,6})\.\w+$/.exec(i.url ?? '')
  if (n) byNumber[n[1]] = id
}
const basis = (list) => [...new Set((list ?? []).flatMap((r) => (images[r.split(':')[0]] ? [r.split(':')[0]] : r.startsWith('archi-wiki') ? (r.match(/\b\d{5,6}\b/g) ?? []).map((n) => byNumber[n]).filter(Boolean) : [])))]
/** Images où un bâtiment figure d'après data/images.json. */
const shown = {}
for (const id of Object.keys(images)) for (const b of raw[id].buildings ?? []) (shown[b] ??= []).push(id)

/** Une remarque qui cite un code interne ou reste « à vérifier » est une note de travail : on la retient et on le dit. */
const held = []
const publicNote = (id, n) => {
  const text = typeof n === 'string' ? n : Object.values(n ?? {}).join(' ')
  if (!/\b(2B|H0)\w+_\d\d\b|à vérifier|(pas de|sans|après la|les) planches?\b/i.test(text)) return n
  held.push(id)
}

const buildings = {}
const dir = join(DATA, 'buildings')
for (const f of existsSync(dir) ? readdirSync(dir).filter((f) => f.endsWith('.json')).sort() : []) {
  const b = read(join(dir, f), null)
  if (!b?.id) continue
  buildings[b.id] = {
    id: b.id, address: b.address, name: b.name, summary: b.summary, images: [...new Set([...(b.images ?? []), ...(shown[b.id] ?? [])])].filter((i) => images[i]),
    states: (b.states ?? []).map((s) => {
      const own = [...(s.sources ?? []), ...(s.facades ?? []).flatMap((x) => x.sources ?? [])]
      const all = refs(own)
      // Façades : le degré seul, leurs remarques sont des notes de travail.
      return { from: s.from ?? null, to: s.to ?? null, certainty: s.certainty, facades: (s.facades ?? []).map((x) => ({ certainty: x.certainty })), sources: all, basis: basis(own), note: publicNote(b.id, s.note), ruin: s.ruin || undefined }
    }),
    facts: facts[b.id]?.length ? facts[b.id] : undefined,
  }
}
const used = new Set(Object.values(buildings).flatMap((b) => [...b.states, ...(b.facts ?? [])].flatMap((s) => s.sources.map((r) => r.split(':')[0]))))
// Une image citée comme source se présente comme une source.
for (const k of used) if (!sources[k] && images[k]) sources[k] = { title: images[k].title?.fr ?? images[k].title, author: images[k].credit, date: images[k].date, url: images[k].url, licence: images[k].licence }
const missing = [...used].filter((k) => !sources[k])
if (missing.length) console.warn('data : sources absentes de sources.json :', missing.join(', '))

// Rues : la graphie des adresses du projet l'emporte sur celle de la BD TOPO (« Jeu-de-Paume », « Zurich »).
const plain = (s) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[\s’'-]+/g, ' ').trim()
const spelling = {}
for (const b of Object.values(buildings))
  for (const a of b.address ?? []) {
    const m = /^[\d\s,a-z]*?(?:et \d+\s*)?((?:rue|quai|place|impasse|cour|ruelle|boulevard) [^(;]+)/i.exec(a)
    if (m) spelling[plain(m[1])] = m[1].trim()
  }
const streets = read(join(import.meta.dirname, 'rues.json'), []).map((s) => {
  const v = spelling[plain(s.fr)]
  return { fr: v ? v[0].toUpperCase() + v.slice(1) : s.fr, old: s.old && { to: s.old.to, fr: s.old.fr }, lines: s.lines }
})

// Plan des six époques : pipeline/plan.py.
const plan = read(join(import.meta.dirname, 'plan.json'), null)
if (!plan) console.warn('data : plan.json absent, lancer pipeline/plan.py')

for (const [n, v] of Object.entries({ buildings, images, sources, streets, ...(plan ? { plan } : {}) })) {
  const text = JSON.stringify(v)
  // Garde-fou : la construction s'arrête si une image écartée apparaît quelque part.
  for (const id of withheld) if (text.includes(JSON.stringify(id).slice(1, -1)) || (raw[id].url && text.includes(raw[id].url))) throw new Error(`data : l'image écartée ${id} apparaît dans ${n}.json`)
  writeFileSync(join(OUT, n + '.json'), text)
}
if (held.length) console.warn(`data : ${held.length} remarques de travail retenues, à réécrire pour le public : ${[...new Set(held)].join(', ')}`)
const dated = YEARS.map((y) => `${y} : ${Object.values(buildings).filter((b) => b.states.some((s) => (s.from ?? -1e9) <= y && y < (s.to ?? 1e9))).length}`).join(', ')
console.log(`data : ${Object.keys(buildings).length} fiches (${dated}), ${Object.keys(images).length} images${withheld.size ? `, ${withheld.size} écartées (droits)` : ''}, ${Object.keys(sources).length} sources`)
