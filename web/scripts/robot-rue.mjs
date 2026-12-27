// Robot de la rue : parcourt toute la zone de marche et liste chaque blocage, chute ou traversée. Une minute environ.
//   node scripts/robot-rue.mjs            vraie scène, moteur léger
//   node scripts/robot-rue.mjs --essai    scène d'essai (à écrire avant par scripts/rue-essai.mjs)
//   --budget 300 : secondes données au parcours de la zone (38 par défaut ; s'arrête avant si tout est vu)
//   --remplace dossier : sert les fichiers de ce dossier à la place de ceux de public/rue (scene.json, collision.glb…)
//   --epoque 1932 : parcourt cette époque (2026 par défaut) ; --remplace la concerne alors
//   --vrai : avec le vrai moteur   --images dossier : captures   BASE=http://… : serveur déjà lancé
// Code de sortie : 0 sans défaut, 1 avec défauts, 2 si la page ne démarre pas.
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
let pw
try {
  pw = require('playwright')
} catch {
  pw = require(execSync('npm root -g').toString().trim() + '/playwright')
}
const args = process.argv.slice(2), a = (n) => args.includes('--' + n)
const valeur = (n, d) => (a(n) ? args[args.indexOf('--' + n) + 1] : d)
const dossier = valeur('images', null), remplace = valeur('remplace', null), budget = Number(valeur('budget', 38))
if (!(budget > 0)) throw new Error('--budget attend un nombre de secondes')
if (dossier) mkdirSync(dossier, { recursive: true })
const epoque = valeur('epoque', '2026'), rep_ = a('essai') ? 'rue-essai' : epoque === '1932' ? 'rue-1932' : 'rue'
const requete = [epoque === '1932' ? 'epoque=1932' : '', 'seule', a('essai') ? 'essai' : '', a('vrai') ? 'vrai' : 'leger'].filter(Boolean).join('&')

const defauts = [], notes = [], debut = Date.now()
const defaut = (type, detail) => defauts.push(`${type} : ${detail}`)
const verifie = (ok, type, detail) => (ok ? notes.push(type) : defaut(type, detail))

let serveur = null, base = process.env.BASE
if (!base) {
  const { createServer } = await import('vite')
  // Sans rechargement automatique : d'autres fichiers peuvent changer pendant le parcours.
  serveur = await createServer({ root: fileURLToPath(new URL('..', import.meta.url)), logLevel: 'error', server: { port: 5191, hmr: false, watch: null } })
  await serveur.listen()
  base = serveur.resolvedUrls.local[0]
}
const nav = await pw.chromium.launch()
const page = await nav.newPage({ viewport: { width: 900, height: 560 } }) // plus petit, les boutons passent sous la souris
page.setDefaultTimeout(120000)
page.on('pageerror', (e) => defaut('erreur de page', e.message))
page.on('console', (m) => m.type() === 'error' && defaut('erreur de console', m.text().slice(0, 300)))
const quitte = async (code) => {
  await nav.close()
  await serveur?.close()
  process.exit(code)
}
const sert = async (p) => {
  if (remplace)
    await p.route(`**/${rep_}/*.{json,glb,webp}`, (r) => {
      const f = `${remplace}/${new URL(r.request().url()).pathname.split('/').pop()}`
      return existsSync(f) ? r.fulfill({ body: readFileSync(f), contentType: f.endsWith('.json') ? 'application/json' : 'application/octet-stream' }) : r.continue()
    })
}
await sert(page)
const etat = () => page.evaluate(() => window.rue.etat())
const photo = async (n) => dossier && page.screenshot({ path: `${dossier}/${n}.png` })
const attends = (f, ms = a('vrai') ? 120000 : 60000) => page.waitForFunction(f, null, { timeout: ms }).then(() => true, () => false)
/** Attend `ms` et assez d'images : chacune avance le temps d'un dixième de seconde au plus, et sans carte graphique elles sont lentes. */
const souffle = async (ms) => {
  await page.waitForTimeout(ms)
  await page.evaluate((n) => new Promise((ok) => { const f = () => (n-- > 0 ? requestAnimationFrame(f) : ok()); f() }), Math.ceil(ms / 100) + 2)
}
/** Endroit dégagé, face au plus long axe libre. */
const recentre = () =>
  page.evaluate(() => {
    const n = window.rue.nav, m = n.monde_
    m.prepare(1e4)
    n.balancement = false
    const c = m.cases.reduce((a, b) => (b.aise > a.aise ? b : a))
    n.va({ x: c.x, y: c.y + 1.65, z: c.z, az: m.axe(c.x, c.z, 160), el: 0 })
  })

try {
  await page.goto(`${base}rue.html?${requete}`)
  await page.waitForFunction(() => window.rue?.etat().pret, null, { timeout: a('vrai') ? 900000 : 90000 })
} catch (e) {
  console.error('La page ne démarre pas :', e.message.split('\n')[0], '\n' + defauts.join('\n'))
  await quitte(2)
}
await photo('arrivee')
// La page doit s'ouvrir là où la scène le dit, pas à côté d'un obstacle.
const ecartDepart = await page.evaluate(async (d) => {
  const s = await (await fetch(d)).json(), p = window.rue.etat().pose
  return Math.hypot(p.x - s.depart.x, p.z - s.depart.z)
}, `./${rep_}/scene.json`)
verifie(ecartDepart < 0.05, 'départ prévu', `à ${ecartDepart.toFixed(2)} m du départ de scene.json`)

// 1. Toute la zone, en temps simulé : chaque point de la grille, dans toutes les directions.
const r = await page.evaluate((budget) => {
  const n = window.rue.nav, m = n.monde_, V = n.camera.position.constructor, out = [], fin = performance.now() + budget * 1000
  window.rue.pause = true
  n.balancement = false
  m.prepare(1e5)
  const ou = (p) => `(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)})`
  const note = (t, d) => out.length < 200 && out.push([t, d])
  let pas = 0, marches = 0, longueur = 0, montees = 0
  const dt = 1 / 60
  const marche = (c, az, duree, course) => {
    n.va({ x: c.x, y: c.y + 1.65, z: c.z, az, el: 0 })
    n.pas(0)
    n.manette = { x: 0, y: 1 }
    n.touches.clear()
    if (course) n.touches.add('ShiftLeft')
    let a = { ...c }, oeil = c.y + 1.65, xz = 0
    for (let i = 0; i < duree * 60; i++) {
      n.pas(dt)
      pas++
      const p = n.pieds, e = n.pose
      const d = Math.hypot(p.x - a.x, p.z - a.z)
      longueur += d
      xz += d
      if (d > 0.12) note('saut', `${d.toFixed(2)} m en une image, de ${ou(a)} à ${ou(p)}`)
      // Contrôle indépendant de la poussée : un rayon à hauteur de poitrine entre deux positions.
      if (d > 1e-4 && m.rayon(new V(a.x, a.y + 1.1, a.z), new V(p.x, a.y + 1.1, p.z))) note('traversée', `de ${ou(a)} à ${ou(p)}`)
      if (!m.libre(p.x, p.y, p.z, 0.27)) note('dans un mur', ou(p))
      if (m.bord(p.x, p.z).d < -0.05) note('hors zone', ou(p))
      if (p.y < a.y - 0.76) note('chute', `de ${ou(a)} à ${ou(p)}`)
      const s = m.sol(p.x, p.y + 0.4, p.z, 1)
      if (s !== null && p.y < s - 0.02) note('sous le sol', ou(p))
      if (Math.abs(e.y - oeil) > (course ? 0.075 : 0.06)) note('à-coup du regard', `${(e.y - oeil).toFixed(3)} m en une image à ${ou(p)}`)
      if (Math.abs(p.y - a.y) > 0.05) montees++
      oeil = e.y
      a = { ...p }
    }
    marches++
    // Peut-on toujours repartir ?
    if (m.coince(n.pieds)) note('coincé', `à ${ou(n.pieds)}, parti de ${ou(c)} vers ${az}°`)
    return xz
  }
  // Les coins de la zone d'abord, puis un ordre mêlé : si le temps manque, tout le reste est quand même sondé.
  const coin = (c) => m.contour.some(([x, z]) => Math.hypot(c.x - x, c.z - z) < 1)
  const cs = m.cases.map((c, i) => [coin(c) ? -1 : (i * 2654435761) % 4294967296, c]).sort((a, b) => a[0] - b[0]).map((x) => x[1])
  const grille = Math.min(cs.length, 100000)
  let vus = 0
  for (const c of cs) {
    if (performance.now() > fin) break
    vus++
    const bord = c.voisins.length < 4, az0 = (vus * 37) % 90
    // Près d'un obstacle : huit directions, dont des frôlements ; ailleurs, deux.
    for (let k = 0; k < (bord ? 8 : 2); k++) marche(c, az0 + k * (bord ? 45 : 180), bord ? 1.2 : 2.5, k % 3 === 2)
    // Longue poussée vers le bord : une dérive lente ne se voit pas en une seconde.
    const b = m.bord(c.x, c.z)
    if (b.d < 1) for (const da of [-60, 0, 60]) marche(c, (Math.atan2(b.x - c.x, c.z - b.z) * 180) / Math.PI + da, 3, false)
  }
  // Bouts de rue reliés ?
  const a = m.cases[0], b = m.cases.reduce((x, c) => (Math.hypot(c.x - a.x, c.z - a.z) > Math.hypot(x.x - a.x, x.z - a.z) ? c : x))
  const ch = m.chemin(a, b)
  n.manette = { x: 0, y: 0 }
  n.touches.clear()
  const boite = m.boite
  return { out, pas, marches, longueur, montees, grille, vus, axe: Math.hypot(b.x - a.x, b.z - a.z), chemin: ch.length * 0.4, sous: boite.min.y, zone: m.contour }
}, budget)
for (const [t, d] of r.out) defaut(t, d)
verifie(r.vus >= r.grille * 0.5, 'couverture', `${r.vus} points sur ${r.grille} : augmenter --budget`)
verifie(r.axe > 20, 'rue praticable d’un bout à l’autre', `le point le plus éloigné du départ n’est qu’à ${r.axe.toFixed(1)} m`)

// 2. Secours : un corps enfermé revient au dernier point libre.
const s = await page.evaluate(() => {
  const n = window.rue.nav, m = n.monde_, c = m.cases.find((c) => c.aise >= 1.2) ?? m.cases[0], vrai = m.avance
  n.va({ x: c.x, y: c.y + 1.65, z: c.z, az: 160, el: 0 })
  n.manette = { x: 0, y: 1 }
  for (let i = 0; i < 90; i++) n.pas(1 / 60)
  const p = { ...n.pieds }
  m.avance = () => 0 // enfermé de tous côtés
  let t = 0
  while (t < 3 && Math.hypot(n.pieds.x - p.x, n.pieds.z - p.z) < 0.2) n.pas(1 / 60), (t += 1 / 60)
  m.avance = vrai
  n.manette = { x: 0, y: 0 }
  return { t, libre: m.libre(n.pieds.x, n.pieds.y, n.pieds.z) }
})
verifie(s.t < 1 && s.libre, 'retour au dernier point libre', `après ${s.t.toFixed(2)} s, libre : ${s.libre}`)

// 3. Descentes depuis le ciel, partout : pas de mur traversé, durée, arrivée debout dans l'axe.
const v = await page.evaluate(() => {
  const n = window.rue.nav, m = n.monde_, out = [], V = n.camera.position.constructor
  let vols = 0, coupes = 0, duree = 0
  const f0 = n.fondu
  n.fondu = (f) => (coupes++, f())
  const pasVol = (quoi) => {
    let a = n.camera.position.clone(), t = 0
    const c0 = coupes
    while (n.enVol && t < 4) {
      n.pas(1 / 60)
      t += 1 / 60
      const b = n.camera.position.clone()
      if (b.distanceTo(a) > 1e-4 && m.rayon(a, b)) out.push(['traversée en vol', `${quoi}, près de ${b.toArray().map((x) => x.toFixed(1))}`])
      a = b
    }
    n.pas(0) // après un fondu, la caméra se place à l'image suivante
    vols++
    if (coupes === c0) duree = Math.max(duree, t)
    if (t >= 4) out.push(['vol sans fin', quoi])
  }
  const cs = m.cases.filter((_, i) => i % Math.max(1, Math.round(m.cases.length / 60)) === 0)
  for (const c of cs) {
    if (n.mode === 'rue') n.bascule(), pasVol('montée')
    n.vise.az += 83
    for (let i = 0; i < 60; i++) n.pas(1 / 60)
    n.descend(c, m.axe(c.x, c.z, n.pose.az))
    pasVol(`descente en ${c.x.toFixed(1)}, ${c.z.toFixed(1)}`)
    if (!m.libre(n.pieds.x, n.pieds.y, n.pieds.z) || Math.abs(n.pose.y - c.y - 1.65) > 0.01) out.push(['arrivée hors du sol', `${c.x.toFixed(1)}, ${c.z.toFixed(1)}`])
    const o = n.camera.position, t = (n.pose.az * Math.PI) / 180
    if (c.aise > 1 && m.rayon(o.clone(), new V(o.x + Math.sin(t) * 2, o.y, o.z - Math.cos(t) * 2))) out.push(['regard contre un mur', `${c.x.toFixed(1)}, ${c.z.toFixed(1)}`])
  }
  n.fondu = f0
  window.rue.pause = false
  return { out, vols, coupes, duree }
})
for (const [t, d] of v.out) defaut(t, d)
verifie(v.duree < 1.5, 'durée des vols', `${v.duree.toFixed(2)} s`)

// 4. Vraies entrées, en temps réel : clavier, glisser, molette, capture, touche ciel, clic de descente.
const dist = (p, q) => Math.hypot(p.x - q.x, p.z - q.z)
await page.locator('#vue').focus()
for (const [t, nom] of [['KeyW', 'Z ou W'], ['KeyS', 'S'], ['KeyA', 'Q ou A'], ['KeyD', 'D'], ['ArrowUp', 'flèche haut'], ['ArrowDown', 'flèche bas']]) {
  await recentre()
  const p = (await etat()).pose
  await page.keyboard.down(t)
  await souffle(700)
  await page.keyboard.up(t)
  await souffle(250)
  const q = (await etat()).pose
  await souffle(250)
  const f = (await etat()).pose
  verifie(dist(p, q) > 0.4, `touche ${nom}`, `${dist(p, q).toFixed(2)} m parcourus`)
  verifie(dist(q, f) < 0.03, `arrêt après ${nom}`, `glisse encore de ${dist(q, f).toFixed(2)} m`)
}
await recentre()
let p = (await etat()).pose
await page.keyboard.press('ArrowRight', { delay: 400 })
let e = await etat()
verifie(Math.abs(e.pose.az - p.az) > 8, 'flèche droite', 'le regard ne tourne pas')
p = e.pose
await page.mouse.move(240, 150)
await page.mouse.down()
await page.mouse.move(340, 130, { steps: 6 })
await page.mouse.up()
await souffle(200)
e = await etat()
verifie(Math.abs(e.pose.az - p.az) > 8 && !e.capture, 'glisser sans capture', `${(e.pose.az - p.az).toFixed(1)}°, capture ${e.capture}`)
p = e.pose
await page.mouse.wheel(0, -300)
await souffle(700)
verifie((await etat()).pose.fov < p.fov - 5, 'molette', 'le champ ne change pas')
// Marcher ramène doucement le champ normal.
await recentre()
await page.mouse.wheel(0, -500)
await souffle(800)
const serre = (await etat()).pose.fov, repos = await page.evaluate(() => window.rue.nav.repos)
await page.keyboard.down('KeyW')
await attends(() => window.rue.etat().pose.fov > window.rue.nav.repos - 0.5)
await page.keyboard.up('KeyW')
const final = (await etat()).pose.fov
// En temps simulé : le retour est progressif, sans à-coup.
const saut = await page.evaluate(() => {
  const n = window.rue.nav, c = n.monde_.cases.reduce((a, b) => (b.aise > a.aise ? b : a))
  window.rue.pause = true
  n.va({ x: c.x, y: c.y + 1.65, z: c.z, az: n.monde_.axe(c.x, c.z, 160), el: 0 })
  n.manette = { x: 0, y: 1 }
  for (let i = 0; i < 40; i++) n.pas(1 / 60)
  n.champVise = n.champ = 30
  let a = 30, pire = 0
  for (let i = 0; i < 120; i++) n.pas(1 / 60), (pire = Math.max(pire, Math.abs(n.pose.fov - a))), (a = n.pose.fov)
  n.manette = { x: 0, y: 0 }
  window.rue.pause = false
  return pire
})
verifie(serre < repos - 7 && final > repos - 0.5 && saut < 1, 'le zoom s’efface en marchant', `${serre.toFixed(0)}° puis ${final.toFixed(1)}°, au plus ${saut.toFixed(1)}° par image`)
await page.mouse.click(240, 150)
const pris = await attends(() => window.rue.etat().capture)
verifie(pris, 'clic : capture de la souris', 'pas de capture')
if (pris) {
  p = (await etat()).pose
  await page.mouse.move(300, 150, { steps: 5 })
  await souffle(150)
  verifie(Math.abs((await etat()).pose.az - p.az) > 2, 'souris capturée', 'le regard ne tourne pas')
  // Échap est traité par le navigateur, hors de portée de Playwright : on rend la souris par le même appel.
  await page.evaluate(() => document.exitPointerLock())
  await attends(() => !window.rue.etat().capture)
}
await page.keyboard.press('KeyC')
verifie(await attends(() => window.rue.etat().mode === 'ciel' && !window.rue.etat().enVol), 'touche C : monter', 'pas de vue du ciel')
await photo('ciel')
p = (await etat()).pose
await page.mouse.move(240, 150)
await page.mouse.down()
await page.mouse.move(320, 150, { steps: 5 })
await page.mouse.up()
await souffle(600)
let g = (await etat()).pose
verifie(Math.abs(g.az - p.az) > 8, 'ciel : tourner', 'rien ne tourne')
await page.mouse.move(240, 150)
await page.mouse.down({ button: 'right' })
await page.mouse.move(270, 160, { steps: 5 })
await page.mouse.up({ button: 'right' })
await souffle(600)
p = (await etat()).pose
verifie(Math.abs(p.az - g.az) < 0.5 && dist(p, g) > 0.5, 'ciel : déplacer', `${dist(p, g).toFixed(2)} m`)
await page.mouse.wheel(0, -200)
await souffle(600)
verifie((await etat()).pose.y < p.y - 0.5, 'ciel : zoom', 'l’altitude ne change pas')
await page.mouse.move(250, 160)
await attends(() => window.rue.nav.repere)
await photo('repere')
const but = await page.evaluate(() => window.rue.nav.repere)
verifie(!!but, 'repère au sol', 'absent')
await page.mouse.click(250, 160)
await attends(() => window.rue.etat().mode === 'rue' && !window.rue.etat().enVol)
e = await etat()
verifie(e.mode === 'rue' && but && dist(e.pose, but) < 0.3, 'clic : descendre au repère', JSON.stringify(e.pose))
await photo('descente')
await page.keyboard.press('Space')
await page.waitForTimeout(350)
await page.keyboard.press('Space') // demi-tour en plein vol
verifie(await attends(() => window.rue.etat().mode === 'rue' && !window.rue.etat().enVol), 'Espace deux fois de suite', 'ne revient pas dans la rue')
verifie(but && dist((await etat()).pose, but) < 0.3, 'retour au même endroit', 'position différente')

// 5. Clavier et colonne de texte.
const tenues = () => page.evaluate(() => [...window.rue.nav.touches])
await page.evaluate(() => {
  const t = (type, code, key) => dispatchEvent(new KeyboardEvent(type, { code, key }))
  t('keydown', 'Digit6', '-'), t('keydown', 'ShiftLeft', 'Shift'), t('keyup', 'Digit6', '6'), t('keyup', 'ShiftLeft', 'Shift')
})
verifie(!(await tenues()).length, '« - » relâché après Maj', `reste enfoncé : ${await tenues()}`)
await page.evaluate(() => document.exitPointerLock())
await page.setViewportSize({ width: 1100, height: 640 })
await page.getByRole('button', { name: 'Aide' }).click()
const lettres = await page.evaluate(async () => {
  const d = await navigator.keyboard?.getLayoutMap?.().catch(() => null)
  return [d ? ['KeyW', 'KeyA', 'KeyS', 'KeyD'].map((c) => d.get(c) ?? '').join('').toUpperCase() : '', document.querySelector('#panneau [data-marche]').textContent]
})
verifie(lettres[0].length < 4 || lettres[0] === lettres[1], 'aide : touches réelles', `clavier ${lettres[0]}, aide ${lettres[1]}`)
await page.getByLabel('Balancement').click()
await recentre()
p = (await etat()).pose
await page.keyboard.press('KeyW', { delay: 700 })
verifie(dist((await etat()).pose, p) > 0.4, 'marcher après une case cochée', 'le clavier reste muet')
await photo('aide')
await page.getByRole('button', { name: 'Fermer' }).click()
await page.keyboard.press('Space')
verifie((await page.locator('#panneau').isHidden()) && (await attends(() => window.rue.etat().mode === 'ciel')), 'Espace après l’Aide', 'l’Aide se rouvre, ou la vue du ciel ne vient pas')
await attends(() => !window.rue.etat().enVol)
await page.mouse.dblclick(500, 300)
await page.waitForTimeout(1800)
await page.mouse.dblclick(500, 300) // les erreurs de page sont relevées
await page.waitForTimeout(500)
await page.evaluate(() => document.exitPointerLock())

// 6. Sources : chaque auteur CC BY des fiches est crédité, avec titre, lien, licence et modifications ; rien d'interne.
await page.getByRole('button', { name: 'Sources' }).click()
const fiches = (x) => (!x || typeof x !== 'object' ? [] : typeof x.nom === 'string' ? [x] : Object.values(x).flatMap(fiches))
const rep = fileURLToPath(new URL('../../data/rue/', import.meta.url))
const by = readdirSync(rep).filter((f) => /^sources-.*\.json$/.test(f) && f.startsWith('sources-1932-') === (epoque === '1932')).flatMap((f) => fiches(JSON.parse(readFileSync(rep + f, 'utf8')))).filter((s) => /CC[ -]?BY/i.test(s.licence ?? ''))
const credits = await page.evaluate(() => ({
  texte: document.querySelector('#panneau').innerText,
  fiches: [...document.querySelectorAll('#panneau li')].map((l) => ({ t: l.innerText, u: [...l.querySelectorAll('a')].map((a) => a.getAttribute('href')) })),
}))
for (const s of by) {
  const l = credits.fiches.find((f) => f.t.includes(s.nom) && f.t.includes(s.auteur) && f.t.includes(s.licence) && /modifié/i.test(f.t) && f.u.includes(s.url))
  verifie(l, `crédit ${s.auteur}`, `« ${s.nom} », ${s.auteur}, ${s.licence} : absent ou incomplet dans Sources`)
}
verifie(by.length > 0, 'fiches CC BY', 'aucune lue dans data/rue')
verifie(/Eurométropole de Strasbourg/.test(credits.texte) && /Panoramax/.test(credits.texte) && /Licence Ouverte 2\.0/.test(credits.texte), 'crédit Panoramax', 'absent de Sources')
const interne = credits.texte.match(/.*(\bprojet(?! DejaVu)|dépôt|fiches? de calage|assets\/|data\/|pipeline\/|\.npy|\b2B8\d+).*/i)
verifie(!interne, 'Sources sans texte interne', interne?.[0])
await photo('sources')

// Crédits propres à 1932.
if (epoque === '1932') verifie(/Archives de la ville et de l.Eurométropole de Strasbourg, via Archi-Wiki/.test(credits.texte), 'crédit des archives', 'absent de Sources')

// 7. Boutons cliqués pendant le chargement : sans effet, sans erreur.
const tot = await nav.newPage({ viewport: { width: 1100, height: 640 } })
tot.on('pageerror', (e) => defaut('erreur de page pendant le chargement', e.message))
let lache
await tot.route('**/scene.json', async (r) => (await new Promise((ok) => (lache = ok)), r.abort()))
await tot.goto(`${base}rue.html?${requete}`)
await tot.waitForSelector('nav button')
for (const b of await tot.locator('nav button:not([hidden])').all()) await b.click({ force: true })
await tot.keyboard.press('KeyL')
await tot.keyboard.press('KeyC')
verifie((await tot.locator('#panneau').isHidden()) && (await tot.locator('nav button:not(:disabled)').count()) === 0, 'boutons inactifs avant la première image', 'un bouton répond trop tôt')
lache?.()
await tot.close()

// 8. Deux époques : bascule sur place, glissement hors d'un mur, comparaison, et rien de proposé si l'une manque.
if (!a('essai') && !a('vrai')) {
  const seule = await nav.newPage({ viewport: { width: 1100, height: 640 } })
  await sert(seule)
  await seule.route('**/rue-1932/*', (r) => r.fulfill({ status: 404, body: '' }))
  await seule.goto(`${base}rue.html?leger`)
  await seule.waitForFunction(() => window.rue?.etat().toutPret, null, { timeout: 90000 }).catch(() => {})
  await seule.keyboard.press('KeyE')
  const un = await seule.evaluate(() => [window.rue.etat().epoque, getComputedStyle(document.querySelector('#epoques')).display, [...document.querySelectorAll('#epoques button')].filter((b) => !b.hidden && b.offsetParent).length])
  verifie(un[0] === '2026' && un[2] <= 1, 'une seule époque : rien de proposé', JSON.stringify(un))
  await seule.close()

  const duo = await nav.newPage({ viewport: { width: 1100, height: 640 } }), pub = fileURLToPath(new URL('../public/', import.meta.url))
  duo.on('pageerror', (e) => defaut('erreur de page, deux époques', e.message))
  await sert(duo)
  // Tant que 1932 n'est pas assemblée, 2026 en tient lieu.
  if (!existsSync(pub + 'rue-1932/scene.json') && rep_ !== 'rue-1932')
    await duo.route('**/rue-1932/*', (r) => {
      const f = pub + 'rue/' + new URL(r.request().url()).pathname.split('/').pop()
      return existsSync(f) ? r.fulfill({ body: readFileSync(f), contentType: f.endsWith('.json') ? 'application/json' : 'application/octet-stream' }) : r.fulfill({ status: 404, body: '' })
    })
  await duo.goto(`${base}rue.html?leger`)
  const la = await duo.waitForFunction(() => window.rue?.etat().toutPret && window.rue.etat().epoques.length === 2, null, { timeout: 600000 }).then(() => true, () => false)
  verifie(la, 'deux époques chargées', 'la seconde ne vient pas')
  if (la) {
    const passe = async (e) => (await duo.keyboard.press('KeyE'), duo.waitForFunction((e) => window.rue.etat().epoque === e, e, { timeout: 90000 }).then(() => true, () => false))
    // Un endroit libre dans les deux époques : le regard ne doit pas bouger.
    await duo.evaluate(() => {
      const n = window.rue.nav, c = n.monde_.cases.reduce((a, b) => (b.aise > a.aise ? b : a))
      n.balancement = false
      n.va({ x: c.x, y: c.y + 1.65, z: c.z, az: 123, el: 7, fov: 48 })
    })
    await duo.waitForTimeout(500)
    const p0 = await duo.evaluate(() => window.rue.etat().pose), ok = await passe('1932')
    await duo.waitForTimeout(300)
    const p1 = await duo.evaluate(() => window.rue.etat().pose)
    verifie(ok && dist(p0, p1) < 0.05 && ['az', 'el', 'fov'].every((k) => Math.abs(p0[k] - p1[k]) < 0.1), 'touche E : même place, même regard', JSON.stringify([p0, p1]))
    verifie(/1932/.test(await duo.title()) && /epoque=1932/.test(duo.url()), 'titre et adresse de 1932', duo.url())
    const mention = await duo.evaluate(() => document.body.innerText.includes('Restitution'))
    verifie(mention, 'mention de restitution', 'absente')
    if (dossier) await duo.screenshot({ path: `${dossier}/1932.png` })
    await duo.keyboard.press('KeyR')
    verifie(await duo.waitForFunction(() => window.rue.etat().comparaison !== null, null, { timeout: 5000 }).then(() => true, () => false), 'touche R : comparer', 'pas de rideau')
    verifie(await passe('2026'), 'retour en 2026', 'E sans effet')
    verifie(await duo.evaluate(() => window.rue.etat().comparaison === null), 'E ferme la comparaison', 'rideau encore là')
    // Arrivée dans un mur : place libre la plus proche.
    const mur = await duo.evaluate(() => {
      const n = window.rue.nav, m = n.monde_, out = []
      window.rue.pause = true
      for (const c of m.cases.filter((c) => c.voisins.length < 4).slice(0, 200))
        for (let k = 0; k < 8; k++) {
          const x = c.x + Math.cos(k * 0.785) * 0.6, z = c.z + Math.sin(k * 0.785) * 0.6
          if (m.libre(x, c.y, z)) continue
          n.va({ x: c.x, y: c.y + 1.65, z: c.z, az: 40, el: 0 })
          n.fige = null
          n.pied = { x, y: c.y, z }
          n.echange(m)
          n.pas(0)
          out.push([m.libre(n.pieds.x, n.pieds.y, n.pieds.z), Math.hypot(n.pieds.x - x, n.pieds.z - z), Math.abs(n.pose.az - 40)])
          break
        }
      window.rue.pause = false
      return { n: out.length, rates: out.filter((o) => !o[0]).length, loin: Math.max(0, ...out.map((o) => o[1])), tourne: Math.max(0, ...out.map((o) => o[2])) }
    })
    verifie(mur.n > 5 && !mur.rates && mur.loin < 2.5 && mur.tourne < 0.01, 'sortie d’un mur au changement d’époque', JSON.stringify(mur))
  }
  await duo.close()
}

console.log(`${r.vus} points sur ${r.grille}, ${r.marches} marches simulées, ${(r.longueur / 1000).toFixed(1)} km, ${r.montees} marches franchies, ${v.vols} vols dont ${v.coupes} en fondu, ${notes.length} contrôles réussis, ${Math.round((Date.now() - debut) / 1000)} s`)
if (defauts.length) {
  const par = {}
  for (const d of defauts) (par[d.split(' : ')[0]] ??= []).push(d)
  console.log(`\n${defauts.length} défauts`)
  for (const [t, l] of Object.entries(par)) console.log(`\n${t} (${l.length})\n` + l.slice(0, 12).map((x) => '  ' + x).join('\n'))
} else console.log('Aucun défaut.')
await quitte(defauts.length ? 1 : 0)
