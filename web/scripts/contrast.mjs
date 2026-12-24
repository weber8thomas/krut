// Contraste des textes posés sur l'image, tel que l'œil le voit : la lettre contre les pixels qui la touchent, ombre comprise.
// Renvoie, pour chaque texte visible : mean (contraste moyen au bord), low (bord le plus clair, 90e centile), bare (sans l'ombre), need (3 pour un très grand texte, 4,5 sinon).
const CSS = `
.c-blank * { color: transparent !important; text-decoration-color: transparent !important; transition: none !important }
.c-blank :is(#epochs button, #epochs button::after) { border-color: transparent !important }
.c-bare * { text-shadow: none !important; -webkit-text-stroke: 0 !important }
.c-mask :is(#stage, #stage *, #app *)::before, .c-mask :is(#stage, #stage *, #app *)::after { visibility: hidden !important }
.c-mask #stage, .c-mask #stage :is(*, .year) { background: #000 !important } .c-mask :is(img, input, #joy, #markers, #curtain .line) { visibility: hidden !important }
.c-mask #app, .c-mask #app * { background: transparent !important; border-color: transparent !important; text-decoration: none !important }
.c-mask #app { background: #000 !important }`

export async function letterContrast(page) {
  await page.evaluate((css) => { if (!document.querySelector('#c-css')) document.head.append(Object.assign(document.createElement('style'), { id: 'c-css', textContent: css })) }, CSS)
  const list = await page.evaluate(() => {
    const out = [], w = document.createTreeWalker(document.querySelector('#app'), NodeFilter.SHOW_TEXT)
    for (let n; (n = w.nextNode()); ) {
      const p = n.parentElement
      if (!n.data.trim() || p.closest('#loading, .mark, #tip, .none, .out') || !p.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue
      const g = document.createRange(); g.selectNodeContents(n)
      const body = p.closest('.body')?.getBoundingClientRect(), cs = getComputedStyle(p)
      for (const b of g.getClientRects()) {
        if (b.width < 2 || b.left < 0 || b.right > innerWidth || b.top < (body ? body.top + 10 : 0) || b.bottom > (body ? body.bottom - 34 : innerHeight)) continue
        const top = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2)
        if (top && !p.contains(top) && !top.contains(p)) continue
        out.push({ s: n.data.trim().slice(0, 24), x: b.left, y: b.top, w: b.width, h: b.height, c: cs.color, need: parseFloat(cs.fontSize) >= 24 ? 3 : 4.5 })
      }
    }
    return out
  })
  const shot = async (...cls) => {
    await page.evaluate((c) => document.documentElement.classList.add(...c), cls)
    const png = (await page.screenshot()).toString('base64')
    await page.evaluate((c) => document.documentElement.classList.remove(...c), cls)
    return png
  }
  const pngs = [await shot('c-mask', 'c-bare'), await shot('c-blank'), await shot('c-blank', 'c-bare')]
  return page.evaluate(async ([pngs, list]) => {
    const [mask, seen, bare] = await Promise.all(pngs.map(async (b) => {
      const i = new Image(); i.src = 'data:image/png;base64,' + b; await i.decode()
      const g = new OffscreenCanvas(i.width, i.height).getContext('2d', { willReadFrequently: true }); g.drawImage(i, 0, 0); return g
    }))
    const k = mask.canvas.width / innerWidth, R = Math.max(1, Math.round(1.5 * k))
    const lin = (v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4), L = (r) => 0.2126 * lin(r[0]) + 0.7152 * lin(r[1]) + 0.0722 * lin(r[2])
    const out = []
    for (const e of list) {
      const x = Math.max(0, Math.round(e.x * k) - R), y = Math.max(0, Math.round(e.y * k) - R), W = Math.min(mask.canvas.width - x, Math.round(e.w * k) + 2 * R), H = Math.min(mask.canvas.height - y, Math.round(e.h * k) + 2 * R)
      const m = mask.getImageData(x, y, W, H).data, a = seen.getImageData(x, y, W, H).data, n = bare.getImageData(x, y, W, H).data
      let peak = 0; for (let i = 0; i < m.length; i += 4) peak = Math.max(peak, m[i + 1])
      if (peak < 60) continue
      const ink = (px, py) => px >= 0 && py >= 0 && px < W && py < H && m[(py * W + px) * 4 + 1] > peak * 0.5
      const col = e.c.match(/[\d.]+/g).map(Number), al = col[3] ?? 1
      const ratio = (d, i) => { const b = [d[i], d[i + 1], d[i + 2]], f = [0, 1, 2].map((j) => col[j] * al + b[j] * (1 - al)), p = L(f), q = L(b); return (Math.max(p, q) + 0.05) / (Math.min(p, q) + 0.05) }
      const r = [], q = []
      for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
        const i = (py * W + px) * 4
        if (m[i + 1] > peak * 0.15) continue
        let near = false
        for (let dy = -R; dy <= R && !near; dy++) for (let dx = -R; dx <= R && !near; dx++) near = ink(px + dx, py + dy)
        if (near) r.push(ratio(a, i)), q.push(ratio(n, i))
      }
      if (r.length < 20) continue
      r.sort((p, s) => p - s)
      const avg = (v) => v.reduce((p, s) => p + s, 0) / v.length
      out.push({ s: e.s, need: e.need, mean: avg(r), low: r[Math.floor(r.length * 0.1)], bare: avg(q) })
    }
    return out.sort((p, q) => p.mean / p.need - q.mean / q.need)
  }, [pngs, list])
}
