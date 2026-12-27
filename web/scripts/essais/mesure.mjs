// node mesure.mjs <LxH> <requête> <images> [rue=dossier] [rue-1932=dossier] : compte ce que le processeur graphique crée après le chargement.
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { mkdirSync, symlinkSync, rmSync } from 'node:fs'
const RACINE_WEB = new URL('../..', import.meta.url).pathname.replace(/\/$/, ''), TMP = process.env.TMP_ESSAI ?? '/tmp/essais-rue'
const require = createRequire(RACINE_WEB + '/package.json')
let pw; try { pw = require('playwright') } catch { pw = require(execSync('npm root -g').toString().trim() + '/playwright') }
const [taille, q, nb, ...dos] = process.argv.slice(2), [w, h] = taille.split('x').map(Number)
const S = TMP, www = `${S}/www${process.pid}`
mkdirSync(www, { recursive: true }); for (const d of dos) { const [n, p] = d.split('='); symlinkSync(p, `${www}/${n}`) }
const { createServer } = await import(RACINE_WEB + '/node_modules/vite/dist/node/index.js')
const s = await createServer({ root: process.env.RACINE ?? RACINE_WEB, publicDir: www, logLevel: 'error', cacheDir: S + '/vite' + (process.env.CACHE ?? ''), server: { port: 0, hmr: false, watch: null, fs: { strict: false } } })
await s.listen()
const nav = await pw.chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-vulkan=swiftshader', '--disable-vulkan-surface', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] })
const page = await nav.newPage({ viewport: { width: w, height: h } })
await page.addInitScript(() => {
  const J = (window.J = { e: [], c: [], im: [] }), now = () => performance.now()
  const P = window.GPUDevice?.prototype, Q = window.GPUQueue?.prototype
  const wrap = (o, k, f) => { if (!o) return; const a = o[k]; o[k] = function (...x) { const t = now(), r = a.apply(this, x); J.e.push([t, k, now() - t, f?.(x) ?? '']); return r } }
  wrap(P, 'createRenderPipeline', (x) => x[0].label); wrap(P, 'createRenderPipelineAsync', (x) => x[0].label); wrap(P, 'createShaderModule', () => ''); wrap(P, 'createComputePipeline', (x) => x[0].label)
  wrap(P, 'createTexture', (x) => [].concat(x[0].size.width ?? x[0].size).join('x') + ' ' + x[0].format); wrap(P, 'createBindGroup'); wrap(P, 'createBuffer', (x) => x[0].size)
  wrap(Q, 'copyExternalImageToTexture', (x) => x[2].width ?? x[2][0]); wrap(Q, 'writeTexture', (x) => x[1].byteLength); wrap(Q, 'writeBuffer', (x) => x[4] ?? x[2].byteLength)
  const raf = window.requestAnimationFrame.bind(window)
  window.requestAnimationFrame = (f) => raf((t) => { const a = now(); f(t); J.im.push([a, now() - a]) })
})
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning' || process.env.LOG) && console.log(m.type(), m.text().slice(0, 700)))
page.on('pageerror', (e) => console.log('PAGE', e.message.slice(0, 900)))
const t0 = Date.now()
await page.goto(`${s.resolvedUrls.local[0]}rue.html?nu&definition=1&densite=1&${q}`)
const fin = process.env.FIN ?? 'complete'
try { await page.waitForFunction((fin) => window.rue?.etat().pret && (fin !== 'complete' || window.rue.etat().temps.complete), fin, { timeout: 1500000 }) } catch (e) { console.log('RATÉ', e.message.slice(0, 200)) }
console.log('chargé', (Date.now() - t0) / 1000 | 0, 's', JSON.stringify(await page.evaluate(() => window.rue.etat().temps)))
const bilan = (T0) => page.evaluate((T0) => {
  const e = J.e.filter((x) => x[0] > T0), n = {}, det = {}
  for (const [, k, d, l] of e) { const o = (n[k] ??= { n: 0, ms: 0, max: 0, octets: 0 }); o.n++; o.ms += d; o.max = Math.max(o.max, d); if (typeof l === 'number') o.octets += l; else if (/Pipeline|Texture$/.test(k)) det[k + ' ' + l.replace(/_\d+$/, '')] = (det[k + ' ' + l.replace(/_\d+$/, '')] ?? 0) + 1 }
  for (const o of Object.values(n)) o.ms |= 0, o.max |= 0
  const im = J.im.filter((x) => x[0] > T0).sort((a, b) => b[1] - a[1])
  const longues = im.slice(0, 14).map(([a, d]) => { const c = {}; for (const x of J.e) if (x[0] >= a && x[0] <= a + d) c[x[1]] = (c[x[1]] ?? 0) + 1; return `${(a - T0) | 0}ms: ${d | 0}ms p${c.createRenderPipeline ?? 0} m${c.createShaderModule ?? 0} t${c.createTexture ?? 0} g${c.createBindGroup ?? 0} b${c.writeBuffer ?? 0}` })
  return { n, det, images: im.length, mediane: im[im.length >> 1]?.[1] | 0, longues }
}, T0)
const attend = (n) => page.evaluate((k) => new Promise((ok) => { let i = 0; const f = () => (++i > k ? ok() : requestAnimationFrame(f)); f() }), n)
if (process.env.CHARGE) console.log('CHARGEMENT', JSON.stringify(await bilan(0), null, 1))
const T0 = await page.evaluate(() => performance.now())
await attend(Number(nb)); console.log('REGIME', JSON.stringify(await bilan(T0), null, 1))
for (const a of (process.env.ACTIONS ?? '').split('§').filter(Boolean)) {
  const T = await page.evaluate(() => performance.now()); await page.evaluate(a); await attend(Number(process.env.NA ?? nb)); console.log('ACTION', a, JSON.stringify(await bilan(T), null, 1)); if (process.env.CAP) await page.screenshot({ path: `${process.env.CAP}_${a.replace(/\W+/g, '_').slice(0, 40)}.png`, timeout: 600000 })
}
if (process.env.CAP) await page.screenshot({ path: process.env.CAP + '.png', timeout: 600000 })
await nav.close(); await s.close(); rmSync(www, { recursive: true }); process.exit(0)
