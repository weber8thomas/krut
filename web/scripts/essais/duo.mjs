// node duo.mjs <LxH> <requête> <dossier 2026> <dossier 1932|-> <préfixe> : bascule, comparaison, captures avec l'interface
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { mkdirSync, symlinkSync, rmSync } from 'node:fs'
const RACINE_WEB = new URL('../..', import.meta.url).pathname.replace(/\/$/, ''), TMP = process.env.TMP_ESSAI ?? '/tmp/essais-rue'
const require = createRequire(RACINE_WEB + '/package.json')
let pw; try { pw = require('playwright') } catch { pw = require(execSync('npm root -g').toString().trim() + '/playwright') }
const [taille, q, a, b, pre] = process.argv.slice(2), [w, h] = taille.split('x').map(Number)
const S = TMP, www = `${S}/www${process.pid}`
mkdirSync(www, { recursive: true }); symlinkSync(a, www + '/rue'); if (b !== '-') symlinkSync(b, www + '/rue-1932')
const { createServer } = await import(RACINE_WEB + '/node_modules/vite/dist/node/index.js')
const s = await createServer({ root: RACINE_WEB, publicDir: www, logLevel: 'error', cacheDir: S + '/vite', server: { port: 0, hmr: false, watch: null, fs: { strict: false } } })
await s.listen()
const nav = await pw.chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-vulkan=swiftshader', '--disable-vulkan-surface', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] })
const page = await nav.newPage({ viewport: { width: w, height: h } })
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(m.type(), m.text().slice(0, 400)))
page.on('pageerror', (e) => console.log('PAGE', e.stack.slice(0, 700)))
const cap = (n) => page.screenshot({ path: `${S}/${pre}_${n}.png`, timeout: 600000 })
const etat = async (t) => { const e = await page.evaluate(() => { const e = rue.etat(); return { ep: e.epoque, eps: e.epoques, c: e.comparaison, p: e.pose, t: e.temps, tot: rue.journal.total, titre: document.title, url: location.search } }); console.log(t, JSON.stringify(e)) }
const img = (n) => page.evaluate((k) => new Promise((ok) => { let i = 0; const f = () => (++i > k ? ok() : requestAnimationFrame(f)); f() }), n)
await page.goto(`${s.resolvedUrls.local[0]}rue.html?debug&densite=1&${q}`)
await page.waitForFunction(() => window.rue?.etat().pret, null, { timeout: 1500000 }); await etat('prêt'); await cap('pret')
if (b !== '-') {
  await page.waitForFunction(() => window.rue.etat().toutPret, null, { timeout: 1500000 }); await img(8); await etat('tout')
  await page.keyboard.press('e'); await page.waitForFunction(() => window.rue.etat().epoque === '1932'); await img(8); await etat('1932'); await cap('1932')
  await page.keyboard.press('r'); await img(60); await etat('rideau'); await cap('rideau')
  const n = await page.evaluate(() => rue.etat().mesures); console.log('appels', JSON.stringify(n))
  await page.locator('#rideau > div').focus(); for (let i = 0; i < 8; i++) await page.keyboard.press('ArrowLeft'); await img(4); await etat('fleches'); await cap('rideau2')
  await page.keyboard.press('l'); await img(30); await page.waitForTimeout(3000); await img(20); await cap('rideau_soir')
  await page.keyboard.press('e'); await img(12); await etat('retour'); await page.keyboard.press('h'); await img(4); await cap('aide')
  console.log('bilan', JSON.stringify(await page.evaluate(() => [rue.journal.bilan(true), rue.journal.bilan(false), rue.journal.images])))
}
await nav.close(); await s.close(); rmSync(www, { recursive: true }); process.exit(0)
