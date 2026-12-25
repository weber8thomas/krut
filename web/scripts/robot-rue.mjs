// Robot de la rue : parcourt toute la zone de marche et liste chaque blocage, chute ou traversée. Une minute environ.
//   node scripts/robot-rue.mjs            vraie scène, moteur léger
//   node scripts/robot-rue.mjs --essai    scène d'essai (à écrire avant par scripts/rue-essai.mjs)
//   --vrai : avec le vrai moteur   --images dossier : captures   BASE=http://… : serveur déjà lancé
// Code de sortie : 0 sans défaut, 1 avec défauts, 2 si la page ne démarre pas.
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
let pw
try {
  pw = require('playwright')
} catch {
  pw = require(execSync('npm root -g').toString().trim() + '/playwright')
}
const args = process.argv.slice(2), a = (n) => args.includes('--' + n)
const dossier = a('images') ? args[args.indexOf('--images') + 1] : null
if (dossier) mkdirSync(dossier, { recursive: true })
const requete = [a('essai') ? 'essai' : '', a('vrai') ? 'vrai' : 'leger'].filter(Boolean).join('&')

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
const page = await nav.newPage({ viewport: { width: 480, height: 300 } })
page.on('pageerror', (e) => defaut('erreur de page', e.message))
page.on('console', (m) => m.type() === 'error' && defaut('erreur de console', m.text().slice(0, 300)))
const quitte = async (code) => {
  await nav.close()
  await serveur?.close()
  process.exit(code)
}
const etat = () => page.evaluate(() => window.rue.etat())
const photo = async (n) => dossier && page.screenshot({ path: `${dossier}/${n}.png` })
const attends = (f, ms = 8000) => page.waitForFunction(f, null, { timeout: ms }).then(() => true, () => false)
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
  await page.waitForFunction(() => window.rue?.etat().pret, null, { timeout: 90000 })
} catch (e) {
  console.error('La page ne démarre pas :', e.message.split('\n')[0], '\n' + defauts.join('\n'))
  await quitte(2)
}
await photo('arrivee')

// 1. Toute la zone, en temps simulé : chaque point de la grille, dans toutes les directions.
const r = await page.evaluate(() => {
  const n = window.rue.nav, m = n.monde_, V = n.camera.position.constructor, out = [], fin = performance.now() + 38000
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
  // Ordre mêlé : si le temps manque, toute la zone est quand même couverte.
  const cs = m.cases.map((c, i) => [(i * 2654435761) % 4294967296, c]).sort((a, b) => a[0] - b[0]).map((x) => x[1])
  const grille = Math.min(cs.length, 100000)
  let vus = 0
  for (const c of cs) {
    if (performance.now() > fin) break
    vus++
    const bord = c.voisins.length < 4, az0 = (vus * 37) % 90
    // Près d'un obstacle : huit directions, dont des frôlements ; ailleurs, deux.
    for (let k = 0; k < (bord ? 8 : 2); k++) marche(c, az0 + k * (bord ? 45 : 180), bord ? 1.2 : 2.5, k % 3 === 2)
  }
  // Bouts de rue reliés ?
  const a = m.cases[0], b = m.cases.reduce((x, c) => (Math.hypot(c.x - a.x, c.z - a.z) > Math.hypot(x.x - a.x, x.z - a.z) ? c : x))
  const ch = m.chemin(a, b)
  n.manette = { x: 0, y: 0 }
  n.touches.clear()
  const boite = m.boite
  return { out, pas, marches, longueur, montees, grille, vus, axe: Math.hypot(b.x - a.x, b.z - a.z), chemin: ch.length * 0.4, sous: boite.min.y, zone: m.contour }
})
for (const [t, d] of r.out) defaut(t, d)
verifie(r.vus >= r.grille * 0.5, 'couverture', `${r.vus} points sur ${r.grille}`)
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
  await page.waitForTimeout(700)
  await page.keyboard.up(t)
  await page.waitForTimeout(250)
  const q = (await etat()).pose
  await page.waitForTimeout(250)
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
await page.waitForTimeout(200)
e = await etat()
verifie(Math.abs(e.pose.az - p.az) > 8 && !e.capture, 'glisser sans capture', `${(e.pose.az - p.az).toFixed(1)}°, capture ${e.capture}`)
p = e.pose
await page.mouse.wheel(0, -300)
await page.waitForTimeout(700)
verifie((await etat()).pose.fov < p.fov - 5, 'molette', 'le champ ne change pas')
await page.mouse.click(240, 150)
const pris = await attends(() => window.rue.etat().capture, 3000)
verifie(pris, 'clic : capture de la souris', 'pas de capture')
if (pris) {
  p = (await etat()).pose
  await page.mouse.move(300, 150, { steps: 5 })
  await page.waitForTimeout(150)
  verifie(Math.abs((await etat()).pose.az - p.az) > 2, 'souris capturée', 'le regard ne tourne pas')
  // Échap est traité par le navigateur, hors de portée de Playwright : on rend la souris par le même appel.
  await page.evaluate(() => document.exitPointerLock())
}
await page.keyboard.press('KeyC')
verifie(await attends(() => window.rue.etat().mode === 'ciel' && !window.rue.etat().enVol), 'touche C : monter', 'pas de vue du ciel')
await photo('ciel')
p = (await etat()).pose
await page.mouse.move(240, 150)
await page.mouse.down()
await page.mouse.move(320, 150, { steps: 5 })
await page.mouse.up()
await page.waitForTimeout(600)
let g = (await etat()).pose
verifie(Math.abs(g.az - p.az) > 8, 'ciel : tourner', 'rien ne tourne')
await page.mouse.move(240, 150)
await page.mouse.down({ button: 'right' })
await page.mouse.move(270, 160, { steps: 5 })
await page.mouse.up({ button: 'right' })
await page.waitForTimeout(600)
p = (await etat()).pose
verifie(Math.abs(p.az - g.az) < 0.5 && dist(p, g) > 0.5, 'ciel : déplacer', `${dist(p, g).toFixed(2)} m`)
await page.mouse.wheel(0, -200)
await page.waitForTimeout(600)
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

console.log(`${r.vus} points sur ${r.grille}, ${r.marches} marches simulées, ${(r.longueur / 1000).toFixed(1)} km, ${r.montees} marches franchies, ${v.vols} vols dont ${v.coupes} en fondu, ${notes.length} contrôles réussis, ${Math.round((Date.now() - debut) / 1000)} s`)
if (defauts.length) {
  const par = {}
  for (const d of defauts) (par[d.split(' : ')[0]] ??= []).push(d)
  console.log(`\n${defauts.length} défauts`)
  for (const [t, l] of Object.entries(par)) console.log(`\n${t} (${l.length})\n` + l.slice(0, 12).map((x) => '  ' + x).join('\n'))
} else console.log('Aucun défaut.')
await quitte(defauts.length ? 1 : 0)
