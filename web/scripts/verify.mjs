// Parcours complet dans Chromium : sans erreur de console, avec captures.
//   KRUT_TEST=1 npm run build && npm run verify [-- dossier]
// Variables : BASE (adresse d'un serveur déjà lancé), Q (qualité), ONLY (matieres, contraste, epoques-pc, epoques-tel, bureau, telephone, clavier, cadre ou reel ; plusieurs séparés par une virgule).
import { createRequire } from 'node:module'
import { execSync, spawn } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { letterContrast } from './contrast.mjs'

const require = createRequire(import.meta.url)
let pw
try {
  pw = require('playwright')
} catch {
  pw = require(execSync('npm root -g').toString().trim() + '/playwright')
}
const out = process.argv[2] ?? '/home/user/krut-work/web/captures'
mkdirSync(out, { recursive: true })
const Q = process.env.Q ?? 'mid'
let server
let base = process.env.BASE
if (!base) {
  server = spawn('npx', ['vite', 'preview', '--port', '5198', '--strictPort'], { cwd: new URL('..', import.meta.url).pathname, stdio: 'ignore', detached: true })
  base = 'http://localhost:5198/'
  for (let i = 0; i < 40; i++) {
    await new Promise((r) => setTimeout(r, 250))
    if (await fetch(base).then((r) => r.ok, () => false)) break
  }
}

const errors = [], results = []
const browser = await pw.chromium.launch()
const LONG = { timeout: 400000 }

async function open(name, query, options, before) {
  const ctx = await browser.newContext(options)
  const page = await ctx.newPage()
  await before?.(page)
  page.setDefaultTimeout(400000)
  page.on('console', (m) => {
    // Avertissements propres au rendu logiciel, sans rapport avec le site.
    if (['error', 'warning'].includes(m.type()) && !/GL Driver Message|parallel_shader_compile/.test(m.text())) errors.push(`${name} : ${m.text().slice(0, 300)}`)
  })
  page.on('pageerror', (e) => errors.push(`${name} : ${e.message}`))
  page.on('requestfailed', (r) => !/ERR_ABORTED/.test(r.failure()?.errorText ?? '') && errors.push(`${name} : ${r.url()} ${r.failure()?.errorText}`))
  // Textures réellement demandées et reçues : sans ce contrôle, un îlot sans matières passe pour bon.
  const textures = { ok: 0, bad: [] }
  page.on('response', (r) => {
    if (!/\/textures\/.*\.(ktx2|webp|png|jpg)/.test(r.url())) return
    if (r.ok()) textures.ok++
    else textures.bad.push(r.url())
  })
  await page.goto(`${base}?${query.includes('models=') ? '' : 'models=test&'}debug&${query}`)
  const st = () => page.evaluate(() => ({ ...window.krut.status(), pose: { ...window.krut.rig.pose }, url: location.search }))
  const calm = async () => {
    await page.waitForTimeout(150)
    await page.waitForFunction(() => { const s = window.krut?.status(); return s?.started && !s.flying && !s.pending && s.ready && s.settled }, null, LONG)
  }
  // À chaque capture : l'interface est à sa place (rien n'a glissé) et ses textes sont dans la fenêtre.
  let placed = true
  const place = async (n) => {
    const bad = await page.evaluate(() => {
      const slid = [...document.querySelectorAll('html, body, #app, #stage')].filter((e) => e.scrollLeft || e.scrollTop).map((e) => `${e.id || e.tagName} glissé`)
      const out = [...document.querySelectorAll('#title, #tools button, #b-menu, #go, #year, #panel h2, #panel .close, #caption')].filter((e) => e.checkVisibility({ visibilityProperty: true })).filter((e) => { const r = e.getBoundingClientRect(); return r.width && (r.left < -1 || r.right > innerWidth + 1) }).map((e) => `${e.id || e.className || e.tagName} hors champ`)
      return [...slid, ...out]
    })
    if (bad.length) (placed = false), check(`interface en place (${n})`, false, bad.join(', '))
  }
  const shot = async (n) => {
    await place(n)
    await page.screenshot({ path: `${out}/${n}.png`, timeout: 120000 })
  }
  const check = (label, ok, info = '') => {
    results.push([ok, `${name} : ${label}`, info])
    console.log(ok ? 'ok   ' : 'ÉCHEC', name, label, info)
  }
  /** Matières affichées par les îlots chargés : toutes connues, et leurs textures reçues. */
  const materials = async () => {
    const r = await page.evaluate(async () => {
      const lib = await fetch('textures/materials.json').then((x) => x.json())
      const used = new Set(window.krut.world.blocks.flatMap((b) => b.shown?.group.children.map((c) => c.name) ?? []))
      const expected = [...used].filter((n) => lib.materials[n]?.files).length
      return { used: used.size, expected, unknown: [...used].filter((n) => !lib.materials[n]) }
    })
    check('matières connues', r.used > 0 && !r.unknown.length, r.unknown.length ? `inconnues : ${r.unknown.map((n) => n || '(sans nom)').join(', ')}` : `${r.used} matières`)
    check('textures reçues', textures.ok >= Math.max(1, r.expected) && !textures.bad.length, `${textures.ok} fichiers${textures.bad.length ? `, refusés : ${textures.bad.join(', ')}` : ''}`)
  }
  const close = async () => {
    if (await page.evaluate(() => !!window.krut?.world).catch(() => false)) await materials()
    await place('fin')
    if (placed) check('interface en place', true)
    await ctx.close()
  }
  return { page, st, calm, shot, check, close, materials }
}
const near = (a, b, e) => Math.abs(a - b) < e

async function desktop() {
  const t = await open('bureau', `q=${Q}&e=2026&l=fr`, { viewport: { width: 1600, height: 900 } })
  const { page, st, calm, shot, check } = t
  await page.waitForFunction(() => window.krut?.status().started, null, LONG)
  let s = await st()
  check('approche aérienne lancée', s.flying && s.mode === 'air')
  await page.waitForFunction(() => !window.krut.status().flying, null, LONG)
  await page.mouse.move(800, 450), await page.mouse.down(), await page.mouse.move(760, 470, { steps: 4 }), await page.mouse.up()
  await calm()
  await shot('01-vue-aerienne')

  await page.click('#go')
  await page.waitForFunction(() => window.krut.status().mode === 'walk', null, LONG)
  await calm()
  s = await st()
  check('descente dans la rue, œil à 1,65 m', near(s.pose.y, 3.2 + 1.65, 0.3), s.pose.y.toFixed(2))
  await shot('02-rue-2026')

  const a = s.pose
  await page.locator('#view').focus()
  await page.keyboard.down('KeyW'), await page.waitForTimeout(3500), await page.keyboard.up('KeyW')
  await page.keyboard.down('ArrowRight'), await page.waitForTimeout(700), await page.keyboard.up('ArrowRight')
  await calm()
  s = await st()
  check('marche au clavier', Math.hypot(s.pose.x - a.x, s.pose.z - a.z) > 0.5 && !near(s.pose.az, a.az, 1), `${Math.hypot(s.pose.x - a.x, s.pose.z - a.z).toFixed(1)} m`)
  // Contre un mur : on ne le traverse pas.
  const wall = await page.evaluate(() => {
    const r = window.krut.rig
    r.setWalk({ x: 15, y: 3.32, z: -98.6 }, 0, 0) // dos à la rue, face à une façade sud (y = 100)
    return new Promise((ok) => {
      r.stick = { x: 0, y: 1 }
      setTimeout(() => ((r.stick = { x: 0, y: 0 }), ok(-r.pose.z)), 4000)
    })
  })
  check('collision avec une façade', wall < 100, `y = ${wall.toFixed(2)}`)

  await page.evaluate(() => window.krut.rig.setWalk({ x: 8, y: 3.2, z: -96 }, 74, 5))
  await calm()
  const before = (await st()).pose
  await page.click('#epochs [data-code="1895"]')
  await page.waitForFunction(() => window.krut.epoch === '1895', null, LONG)
  await calm()
  s = await st()
  check('époque changée sans bouger la caméra', near(s.pose.x, before.x, 0.02) && near(s.pose.z, before.z, 0.02) && near(s.pose.az, before.az, 0.01))
  await shot('03-rue-1895')

  await page.click('#b-compare')
  await calm()
  await page.waitForFunction(() => window.krut.compare)
  const box = await page.locator('#curtain').boundingBox()
  await page.mouse.move(box.x + box.width / 2, 300), await page.mouse.down(), await page.mouse.move(900, 300, { steps: 5 }), await page.mouse.up()
  await calm()
  const split = await page.evaluate(() => window.krut.compare.split)
  check('rideau déplacé', near(split, 900 / 1600, 0.02), split.toFixed(3))
  await shot('04-rideau')
  await page.click('#b-compare')

  await page.evaluate(() => window.krut.rig.setAir({ x: 34, z: -100, dist: 150, az: 24, pitch: 31 }))
  await calm()
  const at = await page.evaluate(() => {
    // Pixel d'une façade dont la fiche est complète.
    const a = window.krut
    for (let y = 200; y < 700; y += 12) for (let x = 300; x < 1150; x += 12) if (a.peek(x, y)?.info?.id === 'T0203') return [x, y]
    return null
  })
  await page.mouse.click(...at)
  await page.waitForSelector('[data-panel="card"] #panel')
  await calm()
  check('fiche ouverte par un clic', /Maison d’essai/.test(await page.textContent('#panel .body')))
  await page.waitForFunction(() => [...document.querySelectorAll('#panel img')].every((i) => i.complete && i.naturalWidth), null, LONG)
  await shot('05-fiche-1895')

  await page.click('#b-historian')
  await calm()
  check('mode historien', (await page.locator('#panel .legend').last().locator('li').count()) === 3 && (await page.locator('#panel .refs li').count()) > 0)
  await shot('06-historien-1895')
  await page.click('#epochs [data-code="2026"]')
  await page.waitForFunction(() => window.krut.epoch === '2026', null, LONG)
  await calm()
  await shot('07-historien-2026')
  await page.click('#b-historian')
  await page.click('#panel .close')

  await page.click('#b-photos')
  await page.click('#panel .list button')
  await page.waitForFunction(() => window.krut.photo, null, LONG)
  await calm()
  await page.locator('#caption input').fill('45')
  s = await st()
  check('photo d’archive superposée', await page.locator('#photo img').isVisible())
  await shot('08-photo-2026')
  await page.click('#go')
  await page.click('#epochs [data-code="1895"]')
  await page.waitForFunction(() => window.krut.epoch === '1895', null, LONG)
  await calm()
  await page.click('#b-photos')
  await page.click('#panel .list button')
  await page.waitForFunction(() => window.krut.photo, null, LONG)
  await page.locator('#caption input').fill('55')
  await calm()
  await shot('09-photo-1895')
  await page.keyboard.press('Escape')

  await page.click('#b-lang')
  check('langue allemande', (await page.textContent('#go')) === 'Nach oben' && (await page.getAttribute('html', 'lang')) === 'de')
  await calm()
  await shot('10-deutsch-1895')
  await page.waitForTimeout(700)
  const url = (await st()).url
  check('adresse partageable', /e=1895/.test(url) && /l=de/.test(url) && /v=r_/.test(url), url)
  await page.click('#b-credits')
  await shot('11-credits')
  await page.keyboard.press('Escape')
  await t.close()

  // L'adresse redonne la même vue.
  const u = await open('adresse', url.slice(1).replace('models=test&debug&', '').replace(/^.*?(e=)/, 'q=' + Q + '&$1'), { viewport: { width: 1280, height: 720 } })
  await u.calm()
  const p = await u.st()
  u.check('vue retrouvée depuis l’adresse', p.epoch === '1895' && p.mode === 'walk' && near(p.pose.x, s.pose.x, 60))
  await u.close()
}

async function phone() {
  const t = await open('telephone', 'q=low&e=2026&l=fr', { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 })
  const { page, st, calm, shot, check } = t
  await page.waitForFunction(() => window.krut?.status().started, null, LONG)
  await page.waitForFunction(() => !window.krut.status().flying, null, LONG)
  // Un doigt posé arrête l'approche ; s'il tombe sur un bâtiment, sa fiche s'ouvre : on la referme.
  await page.touchscreen.tap(8, 400)
  if (await page.locator('[data-panel="card"] #panel').isVisible()) await page.tap('#panel .close')
  await calm()
  await shot('20-tel-aerien')
  await page.tap('#b-menu')
  await shot('21-tel-menu')
  await page.tap('#b-menu')
  await page.tap('#go')
  await page.waitForFunction(() => window.krut.status().mode === 'walk', null, LONG)
  await calm()
  check('manette visible', await page.locator('#joy').isVisible())
  const a = (await st()).pose
  await page.evaluate(() => new Promise((ok) => { window.krut.rig.stick = { x: 0, y: 1 }; setTimeout(() => { window.krut.rig.stick = { x: 0, y: 0 }; ok(1) }, 2500) }))
  const b = (await st()).pose
  check('marche à la manette', Math.hypot(a.x - b.x, a.z - b.z) > 0.3)
  await calm()
  await shot('22-tel-rue')
  await page.tap('#epochs [data-code="1895"]')
  await page.waitForFunction(() => window.krut.epoch === '1895', null, LONG)
  await calm()
  await shot('23-tel-rue-1895')
  await page.evaluate(() => (window.krut.rig.ascend(), window.krut.select('T0103')))
  await page.waitForFunction(() => window.krut.status().mode === 'air' && !window.krut.status().flying, null, LONG)
  await calm()
  check('fiche en plein écran', await page.locator('[data-panel="card"] #panel').isVisible())
  await shot('24-tel-fiche-1895')
  const wide = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth && [...document.querySelectorAll('html, body, #app, #stage')].every((e) => !e.scrollLeft && !e.scrollTop))
  check('rien ne dépasse en largeur', wide)
  await t.close()
}

/** Tout au clavier, animations réduites. */
async function keyboard() {
  const t = await open('clavier', 'q=low&e=2026&l=fr', { viewport: { width: 1100, height: 640 }, reducedMotion: 'reduce' })
  const { page, st, calm, shot, check } = t
  await page.waitForFunction(() => window.krut?.status().started, null, LONG)
  check('pas d’approche animée', !(await st()).flying)
  const tab = async (sel) => {
    for (let i = 0; i < 40; i++) {
      await page.keyboard.press('Tab')
      if (await page.evaluate((s) => document.activeElement?.matches(s), sel)) return true
    }
    return false
  }
  check('bouton principal atteint', await tab('#go'))
  await page.keyboard.press('Enter')
  await page.waitForFunction(() => window.krut.status().mode === 'walk', null, LONG)
  check('vue 3D atteinte', await tab('#view'))
  const a = (await st()).pose
  // On attend le déplacement, pas une durée : sur une machine chargée, une seconde peut ne donner qu'une image.
  await page.keyboard.down('ArrowUp')
  await page.waitForFunction(([x, z]) => Math.hypot(window.krut.rig.pose.x - x, window.krut.rig.pose.z - z) > 0.3, [a.x, a.z], { timeout: 60000 }).catch(() => {})
  await page.keyboard.up('ArrowUp')
  const b = (await st()).pose
  check('marche aux flèches', Math.hypot(a.x - b.x, a.z - b.z) > 0.3)
  check('époques atteintes', await tab('#epochs button'))
  await shot('30-clavier-focus')
  await page.keyboard.press('ArrowLeft')
  if ((await st()).epoch === '2026') await page.keyboard.press('Enter')
  await page.waitForFunction(() => window.krut.epoch === '1895', null, LONG)
  check('époque changée au clavier', true)
  await page.keyboard.press('Escape')
  await page.waitForFunction(() => window.krut.status().mode === 'air', null, LONG)
  check('Échap remonte', true)
  await calm()
  await t.close()
}

/** La vue 3D n'occupe qu'une partie de la fenêtre, placée par la feuille de style seule. */
async function inset() {
  const t = await open('cadre', 'q=low&e=2026&l=fr&v=a_34_100_150_24_31', { viewport: { width: 1200, height: 760 } })
  const { page, st, calm, shot, check } = t
  await calm()
  // Position à l'écran d'un même bâtiment, d'après la caméra et d'après le clic : elles doivent coïncider.
  const probe = () => page.evaluate(() => {
    const k = window.krut, r = k.ui.canvas.getBoundingClientRect(), c = k.world.centre('T0203').project(k.rig.camera)
    const x = r.left + ((c.x + 1) / 2) * r.width, y = r.top + ((1 - c.y) / 2) * r.height
    return { x, y, hit: k.peek(x, y)?.info?.id, rect: [r.left, r.top, r.width, r.height], buffer: [k.ui.canvas.width, k.ui.canvas.height] }
  })
  const full = await probe()
  await page.addStyleTag({ content: '#app #stage { inset: 60px 50px 170px 330px !important; } #app { background: #ddd !important; }' })
  await page.waitForTimeout(400)
  await calm()
  const p = await probe()
  check('vue réduite par la CSS', p.rect.join() === '330,60,820,530' && Math.abs(p.buffer[0] / p.buffer[1] - 820 / 530) < 0.01, `${p.rect.join(' ')}, image ${p.buffer.join(' x ')}`)
  check('visée juste avant et après', !!full.hit && !!p.hit && p.hit === 'T0203', `${full.hit} ${p.hit}`)
  await page.mouse.click(p.x, p.y)
  await page.waitForSelector('[data-panel="card"] #panel')
  check('clic juste dans la vue réduite', (await page.evaluate(() => window.krut.selected)) === 'T0203')
  await page.click('#panel .close')
  await page.click('#b-compare')
  await page.waitForFunction(() => window.krut.compare)
  await calm()
  const c = await page.locator('#curtain').boundingBox()
  await page.mouse.move(c.x + c.width / 2, 200), await page.mouse.down(), await page.mouse.move(330 + 820 * 0.3, 200, { steps: 4 }), await page.mouse.up()
  await calm()
  const c2 = await page.locator('#curtain').boundingBox()
  check('rideau juste dans la vue réduite', near(await page.evaluate(() => window.krut.compare.split), 0.3, 0.01) && near(c2.x + c2.width / 2, 330 + 820 * 0.3, 2))
  const marks = await page.evaluate(() => { const r = window.krut.ui.canvas.getBoundingClientRect(); return [...document.querySelectorAll('.mark:not([hidden])')].map((m) => m.getBoundingClientRect()).every((m) => m.left > r.left - 60 && m.right < r.right + 60 && m.top > r.top - 60 && m.bottom < r.bottom + 60) })
  check('repères de photos dans la vue', marks)
  await page.mouse.move(700, 300), await page.mouse.down(), await page.mouse.move(640, 330, { steps: 4 }), await page.mouse.up()
  const a = (await st()).pose
  check('déplacement à la souris', Math.hypot(a.x - 0, a.z) > 0 && (await page.evaluate(() => { const g = window.krut.rig; return Math.hypot(g.airState.x - 34, g.airState.z - -100) > 2 })))
  await calm()
  await shot('35-cadre-reduit')
  await t.close()
}

/** Vrais modèles et vraies données : premier îlot, fiche, photo d'archive. */
async function real() {
  const t = await open('réel', `models=models&q=${Q}&e=2026&l=fr`, { viewport: { width: 1280, height: 720 } })
  const { page, st, calm, shot, check } = t
  await page.waitForFunction(() => window.krut?.status().started, null, LONG)
  await page.evaluate(() => { const k = window.krut; k.rig.setAir({ ...k.introPlan.to, dist: 105 }) })
  await calm()
  const s = await st()
  check('îlot réel affiché', s.triangles > 1000, `${s.triangles} triangles, ${s.calls} appels`)
  const list = await page.evaluate(() => [...document.querySelectorAll('#epochs button')].map((b) => ({ code: b.dataset.code, text: b.textContent, off: b.disabled, none: b.classList.contains('none'), cursor: getComputedStyle(b).cursor })))
  const have = await page.evaluate(() => window.krut.available)
  check('époques sans modèle inertes', list.every((b) => b.none === !have.includes(b.code) && (!b.none || (b.off && b.cursor !== 'pointer'))), `avec modèle : ${have.join(', ')}`)
  check('noms des époques', list.find((b) => b.code === '1932').text === 'Années 1930' && list.find((b) => b.code === '1945').text === '1944-47', list.map((b) => b.text).join(', '))
  await shot('40-reel-aerien')
  await t.materials()
  const at = await page.evaluate(() => {
    for (let y = 200; y < 560; y += 10) for (let x = 300; x < 900; x += 10) { const i = window.krut.peek(x, y)?.info; if (i && window.krut.data.buildings[i.id]?.facts && document.elementFromPoint(x, y)?.id === 'view') return [x, y, i.id] } // pas sous un repère de photo
    return null
  })
  check('bâtiment réel sous le pointeur', !!at, at?.[2])
  if (at) {
    await page.mouse.click(at[0], at[1])
    await page.waitForSelector('[data-panel="card"] #panel')
    await page.click('#b-historian')
    await calm()
    check('faits datés dans la fiche', (await page.locator('#panel ol.states li').count()) > 1)
    await shot('41-reel-historien')
    await page.click('#b-historian')
    await page.click('#panel .close')
  }
  await page.click('#b-photos')
  check('photos situées', (await page.locator('#panel .list li').count()) === (await page.evaluate(() => Object.values(window.krut.data.images).filter((i) => i.camera).length)))
  await shot('42-reel-photos')
  await page.evaluate(() => window.krut.goPhoto('jdp4-1942-place'))
  await page.waitForFunction(() => window.krut.photo, null, LONG)
  await page.locator('#caption input').fill('50')
  await calm()
  await shot('43-reel-photo-1942')
  await page.click('#caption [data-m="cut"]')
  const f = await page.locator('#photo .frame').boundingBox()
  await page.mouse.move(f.x + f.width / 2, f.y + f.height / 2), await page.mouse.down(), await page.mouse.move(f.x + f.width * 0.4, f.y + f.height / 2, { steps: 4 }), await page.mouse.up()
  check('rideau tiré sur la photo', near(await page.evaluate(() => window.krut.photoMix.cut), 0.4, 0.02))
  await shot('44-reel-photo-rideau')
  await t.close()
}

/** Contrôle court des matières de l'îlot réel, à lancer après chaque export. */
async function materialsOnly() {
  const t = await open('matières', 'models=models&q=low&e=2026&l=fr', { viewport: { width: 800, height: 500 } })
  await t.page.waitForFunction(() => window.krut?.status().started, null, LONG)
  await t.page.evaluate(() => { const k = window.krut; k.rig.setAir({ ...k.introPlan.to, dist: 105 }) })
  await t.calm()
  await t.close()
}

const SIX = ['1895', '1913', '1932', '1945', '1978', '2026']
/** Prête le décor de 2026 aux six époques, pour juger l'interface tant que les autres îlots ne sont pas livrés. */
const lendSet = (page) => page.route('**/models/index.json', async (r) => {
  const d = await (await r.fetch()).json()
  await r.fulfill({ json: { epochs: {}, blocks: Object.fromEntries(SIX.map((e) => [e, d.blocks['2026']])) } })
})

/** Les six époques, puis la fiche, le mode historien, le rideau et les sources : ordinateur et téléphone. */
async function sixEpochs(kind) {
  const phone = kind === 'tel'
  const t = await open(`époques ${kind}`, `models=models&q=low&e=2026&l=fr&v=r_75_169_2.95_190_5`, phone ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 } : { viewport: { width: 1440, height: 900 } }, lendSet)
  const { page, calm, shot, check } = t
  await calm()
  const id = await page.evaluate(() => { const k = window.krut, b = k.data.buildings; const l = k.world.blocks[0].meta.buildings.filter((x) => x && b[x.id]).map((x) => x.id); return l.find((i) => k.data.imagesOf(b[i], '2026').lead) ?? l.find((i) => b[i].images?.length) ?? l[0] })
  console.log('fiche', id)
  for (const e of [...SIX].reverse()) {
    if (e !== '2026') await page.evaluate((c) => window.krut.setEpoch(c), e)
    await page.waitForFunction((c) => window.krut.epoch === c, e, LONG)
    await page.waitForTimeout(1100)
    await calm()
    await shot(`50-${kind}-${e}`)
  }
  await page.evaluate((i) => window.krut.select(i), id)
  await calm()
  await page.waitForFunction(() => [...document.querySelectorAll('#panel img')].slice(0, 1).every((i) => i.complete && i.naturalWidth), null, LONG)
  await shot(`51-${kind}-fiche`)
  await page.evaluate(() => window.krut.toggle('historian'))
  await calm()
  await shot(`52-${kind}-historien`)
  await page.evaluate(() => (window.krut.toggle('historian'), window.krut.select(null)))
  await page.waitForTimeout(400)
  const street = await page.textContent('#street')
  check('nom de la rue', !!street, street)
  await page.evaluate(() => window.krut.toggleCompare('1932'))
  await calm()
  await shot(`53-${kind}-rideau`)
  await page.evaluate(() => (window.krut.toggleCompare(), window.krut.toggle('credits')))
  await page.waitForTimeout(400)
  await shot(`54-${kind}-sources`)
  await t.close()
}

/** Contraste au bord des lettres sur le pire fond : la vue remplacée par du blanc pur. */
async function contrast() {
  for (const [kind, o] of [['ordinateur', { viewport: { width: 1440, height: 900 } }], ['téléphone', { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }]]) {
    const t = await open(`contraste ${kind}`, 'models=models&q=low&e=2026&l=fr&v=r_75_169_2.95_190_5', { ...o, reducedMotion: 'reduce' }, lendSet)
    const { page, calm, check } = t
    await calm()
    const id = await page.evaluate(() => window.krut.world.blocks[0].meta.buildings.find((x) => x && window.krut.data.buildings[x.id]?.facts)?.id)
    await page.addStyleTag({ content: '#view { visibility: hidden } #stage { background: #fff }' })
    for (const e of ['2026']) {
      for (const mode of ['vue', 'fiche', 'sources', 'photo', 'liens']) {
        if (mode === 'liens' && kind === 'ordinateur') continue
        await page.evaluate(([m, i]) => { const k = window.krut; k.select(m === 'fiche' ? i : null); if ((m === 'fiche') !== k.historian) k.toggle('historian'); if ((m === 'sources') !== k.credits) k.toggle('credits'); if (m === 'liens') document.querySelector('#b-menu').click(); document.querySelector('#hint').hidden = false }, [mode, id])
        if (mode === 'photo') {
          await page.evaluate(() => window.krut.goPhoto('jdp4-1942-place'))
          await page.waitForFunction(() => window.krut.photo, null, LONG)
          // Pire cas : une photo blanche.
          await page.addStyleTag({ content: '#photo img { filter: brightness(100) contrast(100) }' })
        } else await page.evaluate(() => window.krut.photo && window.krut.leavePhoto())
        await page.waitForTimeout(350)
        const l = await letterContrast(page), bad = l.filter((x) => x.mean < x.need)
        check(`contraste, ${mode}`, l.length > 5 && !bad.length, `${l.length} textes, plus faible ${(bad.length ? bad : l.slice(0, 2)).map((x) => `${x.mean.toFixed(1)} (bord clair ${x.low.toFixed(1)}, sans ombre ${x.bare.toFixed(1)}, minimum ${x.need}) « ${x.s} »`).join(', ')}`)
      }
      if (kind === 'téléphone') {
        await page.evaluate(() => window.krut.ui.closeMenu())
        const small = await page.evaluate(() => [...document.querySelectorAll('button, input')].filter((b) => b.checkVisibility({ visibilityProperty: true })).map((b) => [b.id || b.className || b.textContent, b.getBoundingClientRect()]).filter(([, r]) => r.width < 43.5 || r.height < 43.5).map(([n, r]) => `${n} ${r.width.toFixed(0)}x${r.height.toFixed(0)}`))
        check('cibles tactiles de 44 px', !small.length, small.join(', '))
      }
    }
    await t.close()
  }
}

const parts = { contraste: contrast, 'epoques-pc': () => sixEpochs('pc'), 'epoques-tel': () => sixEpochs('tel'), matieres: materialsOnly, bureau: desktop, telephone: phone, clavier: keyboard, cadre: inset, reel: real }
try {
  for (const k of (process.env.ONLY ?? Object.keys(parts).join()).split(',')) await parts[k]()
} catch (e) {
  results.push([false, 'parcours interrompu', e.message.slice(0, 400)])
  console.error(e)
}
await browser.close()
if (server) process.kill(-server.pid)
console.log(errors.length ? `${errors.length} messages d'erreur :\n` + [...new Set(errors)].join('\n') : 'Aucune erreur de console.')
const bad = results.filter((r) => !r[0])
console.log(`${results.length - bad.length}/${results.length} contrôles réussis`)
process.exit(bad.length || errors.length ? 1 : 0)
