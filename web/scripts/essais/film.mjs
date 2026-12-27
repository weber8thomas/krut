// Film image par image, à pas de temps fixe : montre l'aspect du mouvement, jamais la fluidité.
// PUB=<dossier public> node film.mjs <largeur>x<hauteur> "<requête>" <sortie> <plans.json>
// TENIR=1 : la page reste ouverte et joue chaque nouveau <sortie>/suite.json ; {"fin":1} l'arrête.
// Plan : { nom, t0, duree, ips, cam: [x, y, z, az, el, fov], vers?: [...], lum?: 'couvert', avant?: code (m), taille?: [l, h] } ; duree 0 : une seule image.
import { createRequire } from 'node:module'
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, symlinkSync, rmSync } from 'node:fs'
const WEB = new URL('../..', import.meta.url).pathname.replace(/\/$/, ''), TMP = process.env.TMP_ESSAI ?? '/tmp/essais-rue'
const require = createRequire(WEB + '/package.json')
let pw; try { pw = require('playwright') } catch { pw = require(execSync('npm root -g').toString().trim() + '/playwright') }
const [taille, requete, sortie, plans] = process.argv.slice(2), [w, h] = taille.split('x').map(Number)
const www = `${TMP}/film${process.pid}`
mkdirSync(www, { recursive: true }); mkdirSync(sortie, { recursive: true })
const PUB = process.env.PUB ?? WEB + '/public', epoque = requete.includes('epoque=1932') ? 'rue-1932' : 'rue'
if (!existsSync(`${PUB}/${epoque}/scene.json`)) { console.log(`RATÉ ${PUB}/${epoque}/scene.json absent`); process.exit(1) }
for (const d of ['rue', 'rue-1932']) try { symlinkSync(`${PUB}/${d}`, `${www}/${d}`) } catch {}
const { createServer } = await import(WEB + '/node_modules/vite/dist/node/index.js')
const s = await createServer({ root: WEB, publicDir: www, logLevel: 'error', cacheDir: TMP + '/vite', server: { port: 0, hmr: false, watch: null } })
await s.listen()
const nav = await pw.chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-vulkan=swiftshader', '--disable-vulkan-surface', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] })
const page = await nav.newPage({ viewport: { width: w, height: h } }), t0 = Date.now(), dit = (...a) => console.log(((Date.now() - t0) / 1000).toFixed(0) + ' s', ...a)
let n = 0
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning' || process.env.LOG) && n++ < 12 && dit(m.type(), m.text().slice(0, Number(process.env.C ?? 700))))
page.on('pageerror', (e) => n++ < 12 && dit('PAGE', e.name, e.message.slice(0, 1500), e.stack?.split('\n').slice(1, 4).join(' ')))
const suivi = process.env.LOG && setInterval(() => page.evaluate(() => { const e = window.rue?.etat(); return e && JSON.stringify({ premiere: e.premiere, pret: e.pret, t: e.temps, m: e.mesures }) }).then((x) => dit('etat', x), () => {}), 15000)
let code = 0
try {
  await page.goto(`${s.resolvedUrls.local[0]}rue.html?nu&seule&definition=1&densite=1&${requete}`)
  await page.waitForFunction(() => window.rue?.etat().pret, null, { timeout: Number(process.env.ATTENTE ?? 900) * 1000, polling: 500 })
  await page.evaluate(() => { window.rue.pause = true })
  dit('prête', JSON.stringify(await page.evaluate(() => ({ riche: window.essai.moteur.riche, ...window.rue.etat().mesures }))))
  const joue = async (l) => { for (const p of l) {
    if (p.taille) await page.setViewportSize({ width: p.taille[0], height: p.taille[1] }), await page.waitForTimeout(400)
    const ips = p.ips ?? 24, total = Math.max(1, Math.round((p.duree ?? 0) * ips)), chauffe = p.chauffe ?? 14
    const d0 = Date.now()
    for (let i = -chauffe; i < total; i++) {
      const f = Math.max(0, i) / Math.max(1, total - 1), k = f * f * (3 - 2 * f), c = (p.cam ?? [0, 0, 0, 0, 0, 50]).map((v, j) => v + (((p.vers ?? p.cam ?? [])[j] ?? v) - v) * k)
      const r = await page.evaluate(([c, t, dt, code, suit]) => {
        const m = window.essai.moteur, cam = m.camera
        if (code) window.sortieCode = new Function('m', code)(m)
        m.temps.value = t - dt
        let [x, y, z, az, el, fov] = c
        if (suit) { // [numéro, angle depuis l'avant, distance, hauteur de l'œil, hauteur visée, champ]
          const [k, a, d, h, v, f] = suit, V = m.actif.vie, g = V.groupe.children[k]
          V.avance(t, cam.position)
          const r = g.rotation.y + (k ? 0 : Math.PI / 2) + (a * Math.PI) / 180, P = g.position
          ;[x, y, z, fov] = [P.x + Math.sin(r) * d, P.y + h, P.z + Math.cos(r) * d, f]
          az = (Math.atan2(P.x - x, z - P.z) * 180) / Math.PI
          el = (Math.atan2(v - h, d) * 180) / Math.PI
        }
        cam.position.set(x, y, z); cam.rotation.order = 'YXZ'; cam.rotation.set((el * Math.PI) / 180, (-az * Math.PI) / 180, 0); cam.fov = fov; cam.updateProjectionMatrix(); cam.updateMatrixWorld()
        m.image(dt, false)
        return new Promise((ok) => requestAnimationFrame(() => ok(code ? String(window.sortieCode) : '')))
      }, [c, p.t0 + i / ips, 1 / ips, i === -chauffe ? p.avant ?? '' : '', p.suit])
      if (r && r !== 'undefined') dit(p.nom, r)
      if (i >= 0) await page.screenshot({ path: p.duree ? `${sortie}/${p.nom}_${String(i).padStart(4, '0')}.jpg` : `${sortie}/${p.nom}.jpg`, type: 'jpeg', quality: 93, timeout: 600000 })
    }
    dit(p.nom, total, 'images,', ((Date.now() - d0) / (total + chauffe) / 1000).toFixed(2), 's par image', JSON.stringify(await page.evaluate(() => window.essai.moteur.mesures())))
  } }
  await joue(JSON.parse(readFileSync(plans)))
  for (const f = `${sortie}/suite.json`; process.env.TENIR; await new Promise((r) => setTimeout(r, 500)))
    if (existsSync(f)) {
      const l = JSON.parse(readFileSync(f))
      rmSync(f)
      if (l.fin) break
      await joue(l)
      dit('suite faite')
    }
} catch (e) { dit('RATÉ', e.message.slice(0, 400)); code = 1 }
clearInterval(suivi); await nav.close(); await s.close(); rmSync(www, { recursive: true }); process.exit(code)
