// node vue.mjs <dossier public> <sortie.png> <largeur>x<hauteur> "<requête>" [images] ; variable LOG=1
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { mkdirSync, symlinkSync, rmSync } from 'node:fs'
const RACINE_WEB = new URL('../..', import.meta.url).pathname.replace(/\/$/, ''), TMP = process.env.TMP_ESSAI ?? '/tmp/essais-rue'
const require = createRequire(RACINE_WEB + '/package.json')
let pw; try { pw = require('playwright') } catch { pw = require(execSync('npm root -g').toString().trim() + '/playwright') }
const [pub, taille, ...vues] = process.argv.slice(2) // vues : sortie=requête
const [w, h] = taille.split('x').map(Number)
const www = `${TMP}/www${process.pid}`
mkdirSync(www, { recursive: true }); symlinkSync(pub, www + '/rue')
const { createServer } = await import(RACINE_WEB + '/node_modules/vite/dist/node/index.js')
const s = await createServer({ root: RACINE_WEB, publicDir: www, logLevel: 'error', cacheDir: TMP + '/vite', server: { port: 0, hmr: false, watch: null } })
await s.listen()
const nav = await pw.chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-vulkan=swiftshader', '--disable-vulkan-surface', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] })
for (const v of vues) {
  const i = v.indexOf('='), out = v.slice(0, i), q = v.slice(i + 1), t0 = Date.now()
  const page = await nav.newPage({ viewport: { width: w, height: h } })
  let n = 0
  if (process.env.PISTE) await page.addInitScript(() => {
    const L = (window.L = []), D = GPUDevice.prototype
    const de = D.destroy; D.destroy = function () { console.log('PERDU destroy() ' + new Error().stack); return de.call(this) }
    const rq = GPUAdapter.prototype.requestDevice; GPUAdapter.prototype.requestDevice = async function (d) { const r = await rq.call(this, d); r.addEventListener('uncapturederror', (e) => console.log('PERDU erreur', e.error.message.slice(0, 1500))); return r }
    for (const k of ['createRenderPipeline', 'createRenderPipelineAsync']) { const f = D[k]; D[k] = function (d) { const r = f.call(this, d); const e = { l: d.label, ok: !r.then, k, t: performance.now() | 0 }; L.push(e); if (L.length % 25 === 0) console.log('PERDU n', L.length, performance.now() | 0, k, d.label, 'en attente', L.filter((x) => x.ok === false).length);  r.then?.(() => (e.ok = true), (x) => (e.ok = String(x).slice(0, 300))); if(!this.__s){this.__s=1;this.lost.then((i)=>{window.LOST=i.reason+' '+i.message+' '+L.length; console.log('PERDU', performance.now()|0,window.LOST, JSON.stringify(L.filter(x=>x.ok!==true)).slice(0,3000))})} return r } }
  })
  page.on('console', (m) => (m.text().startsWith('PERDU') || m.type() !== 'debug' && (m.type() === 'error' || m.type() === 'warning' || process.env.LOG)) && n++ < 14 && console.log(m.type(), m.text().slice(0, 1800)))
  page.on('pageerror', (e) => n++ < 14 && console.log('PAGE', e.name, e.message.slice(0,1500)))
  try {
    await page.goto(`${s.resolvedUrls.local[0]}rue.html?nu&definition=1&densite=1&${q}`)
    await page.waitForFunction(() => window.rue?.etat().pret, null, { timeout: 1500000 })
    await page.evaluate((k) => new Promise((ok) => { let i = 0; const f = () => (++i > k ? ok() : requestAnimationFrame(f)); f() }), Number(process.env.N ?? 24))
    console.log(out, ((Date.now() - t0) / 1000).toFixed(0) + ' s', JSON.stringify(await page.evaluate(() => { const e = window.rue.etat(); return { m: e.moteur, api: e.api, ...e.mesures, t: e.temps } })))
  } catch (e) { console.log('RATÉ', e.message.slice(0, 200)) }
  const poses = (process.env.POSES ?? '').split(' ').filter(Boolean)
  if (!poses.length) await page.screenshot({ path: out, timeout: 600000 }).catch((e) => console.log(e.message))
  for (const p of poses) { // nom:x,y,z,az,el,fov : même page, caméra déplacée
    const [nom, c] = p.split(':')
    await page.evaluate(([c, k]) => new Promise((ok) => { const [x, y, z, az, el, f] = c.split(',').map(Number), m = window.essai.moteur; window.rue.pause = true
      const a = az * Math.PI / 180, e = el * Math.PI / 180, cam = m.camera; cam.position.set(x, y, z); cam.rotation.order = 'YXZ'; cam.rotation.set(e, -a, 0); cam.fov = f; cam.updateProjectionMatrix(); cam.updateMatrixWorld()
      let i = 0; const g = () => (m.image(0.016, false), ++i > k ? ok() : requestAnimationFrame(g)); requestAnimationFrame(g) }), [c, Number(process.env.N ?? 14)])
    const f = out.replace('.png', `_${nom}.png`); await page.screenshot({ path: f, timeout: 600000 }).catch((e) => console.log(e.message)); console.log('COMPTE', JSON.stringify(await page.evaluate(() => { const m = window.essai.moteur, R = {}; let t = 0; m.scene.traverseVisible((o) => { if (!o.isMesh) return; const g = o.geometry, n = (g.index ? g.index.count : g.attributes.position.count) / 3 * (o.isInstancedMesh ? o.count : 1); t += n; const k = o.material.name || o.material.type; R[k] = (R[k] || 0) + n }); return { N: m.niveaux.filter((n) => /pneu|ecorce_erable|argente/.test(n.maille.material.name)).map((n) => [n.maille.material.name, n.min, n.max, n.M.length, n.maille.count, n.maille.geometry.index?.count / 3, n.maille.parent ? 1 : 0].join(' ')).slice(0, 40), hors: (() => { const L = new Set(m.niveaux.map((n) => n.maille)), o2 = []; m.scene.traverseVisible((o) => { if (o.isMesh && !L.has(o) && /pneu|ecorce_erable|argente/.test(o.material.name)) o2.push([o.material.name, o.count ?? 1, o.geometry.index?.count / 3, JSON.stringify(o.userData)].join(' ')) }); return o2.slice(0, 20) })() } }))); console.log(f, JSON.stringify(await page.evaluate(() => window.essai.moteur.mesures())))
  }
  await page.close()
}
await nav.close(); await s.close(); rmSync(www, { recursive: true }); process.exit(0)
