// Bloc d'essai conforme au contrat : deux époques, trois niveaux de détail, lumière tracée par rayons.
//   npm run fake        -> web/public/models-test, à voir avec ?models=test
// Rien ici n'est historique : maisons, noms et photos sont inventés pour éprouver le site.
import { spawnSync } from 'node:child_process'
import { copyFileSync, mkdirSync, rmSync, unlinkSync, writeFileSync } from 'node:fs'
import { deflateSync } from 'node:zlib'
import * as THREE from 'three'
import { MeshBVH } from 'three-mesh-bvh'
import { pack, writeGlb } from './pack.mjs'

const OUT = new URL('../public/models-test/', import.meta.url).pathname
const EPOCHS = {
  1895: { label: { fr: '1895', de: '1895' }, sun: { az: 112, el: 33, strength: 3.4, color: [1, 0.9, 0.74] }, sky: { color: [0.5, 0.62, 0.88], strength: 0.95 } },
  2026: { label: { fr: "Aujourd'hui", de: 'Heute' }, sun: { az: 196, el: 47, strength: 3.6, color: [1, 0.94, 0.86] }, sky: { color: [0.42, 0.58, 0.95], strength: 1 } },
}
const lin = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
const sub = (a, b) => add(a, b, -1)
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const len = (a) => Math.hypot(...a)
const unit = (a) => a.map((x) => x / (len(a) || 1))
let seed = 1
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296)

/** Repère local, Z haut. Triangles : { mat, lm, p, uv, n, c, b, chart, st } */
class Mesh {
  tris = []
  charts = []
  b = 0
  tri(mat, p, uv, c, chart = null, st = null) {
    const n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])))
    this.tris.push({ mat, p, uv, n, c: typeof c === 'string' ? lin(c) : c, b: this.b, chart, st })
  }
  /** Plan éclairé par lightmap : origine o, axes u et v unitaires, taille w x h, trous [u0, v0, u1, v1]. */
  plane(mat, o, u, v, w, h, c, holes = [], uv0 = [0, 0]) {
    const chart = { o, u, v, w, h, n: unit(cross(u, v)), holes }
    this.charts.push(chart)
    const us = [...new Set([0, w, ...holes.flatMap((r) => [r[0], r[2]])])].filter((x) => x >= 0 && x <= w).sort((a, b) => a - b)
    const vs = [...new Set([0, h, ...holes.flatMap((r) => [r[1], r[3]])])].filter((x) => x >= 0 && x <= h).sort((a, b) => a - b)
    const at = (x, y) => add(add(o, u, x), v, y)
    for (let j = 0; j + 1 < vs.length; j++) {
      const free = (i) => !holes.some((r) => us[i] >= r[0] - 1e-6 && us[i + 1] <= r[2] + 1e-6 && vs[j] >= r[1] - 1e-6 && vs[j + 1] <= r[3] + 1e-6)
      for (let i = 0; i + 1 < us.length; i++) {
        if (!free(i)) continue
        let k = i
        while (k + 2 < us.length && free(k + 1)) k++
        const q = [[us[i], vs[j]], [us[k + 1], vs[j]], [us[k + 1], vs[j + 1]], [us[i], vs[j + 1]]]
        for (const t of [[0, 1, 2], [0, 2, 3]]) this.tri(mat, t.map((s) => at(...q[s])), t.map((s) => [q[s][0] + uv0[0], q[s][1] + uv0[1]]), c, chart, t.map((s) => q[s]))
        i = k
      }
    }
  }
  quad(mat, a, b, c, d, col) {
    const w = len(sub(b, a)), h = len(sub(d, a))
    this.tri(mat, [a, b, c], [[0, 0], [w, 0], [w, h]], col)
    this.tri(mat, [a, c, d], [[0, 0], [w, h], [0, h]], col)
  }
  box(mat, o, x, y, z, c) {
    const p = (i, j, k) => add(add(add(o, x, i), y, j), z, k)
    this.quad(mat, p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1), c)
    this.quad(mat, p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1), c)
    this.quad(mat, p(1, 1, 0), p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), c)
    this.quad(mat, p(0, 1, 0), p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), c)
    this.quad(mat, p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1), c)
    this.quad(mat, p(0, 1, 0), p(1, 1, 0), p(1, 0, 0), p(0, 0, 0), c)
  }
}

const Z = [0, 0, 1]
const GRES = '#c08f78'

/** Façade de a vers b, lue de gauche à droite depuis la rue. */
function facade(m, a, b, z0, z1, h, lod) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / L, (b[1] - a[1]) / L, 0], n = [t[1], -t[0], 0]
  const P = (u, z, d = 0) => add(add([a[0], a[1], z], t, u), n, d)
  const ops = []
  if (lod < 2) {
    const bays = Math.max(2, Math.round((L - 1) / 2.6)), pas = L / bays, floors = h.floors
    const fh = (z1 - z0 - 0.5) / floors
    for (let f = 0; f < floors; f++)
      for (let i = 0; i < bays; i++) {
        const u = (i + 0.5) * pas
        if (f === 0 && i === h.door) ops.push({ t: 'porte', u, z: z0 + 0.02, w: 1.15, h: 2.45 })
        else if (f === 0 && h.shop) ops.push({ t: 'vitrine', u, z: z0 + 0.55, w: pas - 0.7, h: 2.05 })
        else ops.push({ t: 'fenetre', u, z: z0 + f * fh + 1.0, w: h.modern ? 1.5 : 1.05, h: Math.min(1.75, fh - 1.3) })
      }
  }
  m.plane(h.wall, P(0, z0), t, Z, L, z1 - z0, h.color, ops.map((o) => [o.u - o.w / 2, o.z - z0, o.u + o.w / 2, o.z - z0 + o.h]))
  const E = (u, z, d, w, hh, dd, mat, c) => m.box(mat, P(u, z, d + dd), t.map((x) => x * w), n.map((x) => -x * dd), [0, 0, hh], c)
  const r = lod === 0 ? 0.17 : 0.1
  for (const o of ops) {
    const u0 = o.u - o.w / 2, u1 = o.u + o.w / 2, z = o.z, zt = o.z + o.h
    // Tableaux.
    m.quad(h.wall, P(u0, z), P(u0, z, -r), P(u0, zt, -r), P(u0, zt), h.color)
    m.quad(h.wall, P(u1, z, -r), P(u1, z), P(u1, zt), P(u1, zt, -r), h.color)
    m.quad(h.wall, P(u0, zt, -r), P(u1, zt, -r), P(u1, zt), P(u0, zt), h.color)
    m.quad('gres_taille', P(u0, z), P(u1, z), P(u1, z, -r), P(u0, z, -r), GRES)
    if (o.t === 'porte') {
      m.quad('bois_peint', P(u0, z, -r), P(u1, z, -r), P(u1, zt, -r), P(u0, zt, -r), h.wood)
      if (lod === 0) for (const k of [0, 1]) for (const [y, hh] of [[0.2, 0.7], [1.05, 1.15]]) E(u0 + 0.1 + k * (o.w / 2 - 0.02), z + y, -r, o.w / 2 - 0.2, hh, 0.025, 'bois_peint', h.wood)
      E(u0 - 0.1, z0, 0, o.w + 0.2, 0.14, 0.3, 'gres_taille', GRES)
    } else {
      m.quad('verre', P(u0, z, -r), P(u1, z, -r), P(u1, zt, -r), P(u0, zt, -r), '#2c3338')
      if (lod === 0) {
        const c = h.sash, f = 0.055
        E(u0, z, -r, o.w, f, 0.05, 'bois_peint', c), E(u0, zt - f, -r, o.w, f, 0.05, 'bois_peint', c)
        E(u0, z + f, -r, f, o.h - 2 * f, 0.05, 'bois_peint', c), E(u1 - f, z + f, -r, f, o.h - 2 * f, 0.05, 'bois_peint', c)
        if (!h.modern) {
          E(o.u - 0.035, z + f, -r, 0.07, o.h - 2 * f, 0.055, 'bois_peint', c)
          if (o.t === 'fenetre') E(u0 + f, zt - 0.48, -r, o.w - 2 * f, 0.05, 0.04, 'bois_peint', c)
        }
      }
    }
    if (lod === 0 && !h.modern) {
      const s = 0.15
      E(u0 - s, z, 0, s, o.h + s, 0.035, 'gres_taille', GRES), E(u1, z, 0, s, o.h + s, 0.035, 'gres_taille', GRES), E(u0, zt, 0, o.w, s, 0.035, 'gres_taille', GRES)
      if (o.t === 'fenetre') E(u0 - s, z - 0.1, 0, o.w + 2 * s, 0.1, 0.09, 'gres_taille', GRES)
      if (o.t === 'fenetre' && h.shutters && o.z > z0 + 2) for (const k of [0, 1]) {
        const x = k ? u1 + s + 0.01 : u0 - s - 0.01 - o.w / 2
        E(x, z, 0.02, o.w / 2, o.h, 0.035, 'bois_peint', h.shutters)
        for (let q = 0; q < 14; q++) E(x + 0.05, z + 0.08 + (q * (o.h - 0.16)) / 14, 0.055, o.w / 2 - 0.1, 0.05, 0.012, 'bois_peint', h.shutters)
      }
    }
  }
  if (lod < 2) {
    E(0, z1 - 0.28, 0, L, 0.28, 0.16, h.modern ? 'metal' : 'gres_taille', h.modern ? '#6d7074' : GRES)
    if (h.timber && lod === 0) {
      const w = 0.17, d = 0.018, f0 = z0 + (z1 - z0 - 0.5) / h.floors, c = '#4a3527'
      const xs = [0, ...ops.filter((o) => o.z > f0 && o.z < f0 + 3).flatMap((o) => [o.u - o.w / 2 - 0.34, o.u + o.w / 2 + 0.17]), L - w]
      for (const x of xs) E(x, f0, 0, w, z1 - 0.28 - f0, d, 'bois_colombage', c)
      for (let f = 1; f <= h.floors; f++) {
        const z = Math.min(z0 + f * ((z1 - z0 - 0.5) / h.floors), z1 - 0.5)
        E(0, z, 0, L, 0.2, d + 0.012, 'bois_colombage', c)
        if (f < h.floors) for (const o of ops.filter((q) => Math.abs(q.z - z - 1) < 0.3)) {
          const a0 = P(o.u - o.w / 2, z + 0.2, d), a1 = P(o.u + o.w / 2, z + 0.86, d), dir = unit(sub(a1, a0)), up = unit(cross(n, dir))
          for (const s of [1, -1]) {
            const q0 = s > 0 ? a0 : P(o.u - o.w / 2, z + 0.86, d + 0.003), q1 = s > 0 ? a1 : P(o.u + o.w / 2, z + 0.2, d + 0.003), dd = unit(sub(q1, q0)), uu = unit(cross(n, dd))
            m.quad('bois_colombage', add(q0, uu, -0.07), add(q1, uu, -0.07), add(q1, uu, 0.07), add(q0, uu, 0.07), c)
          }
          void up
        }
      }
    }
    if (h.shop && lod === 0) {
      E(0.4, z0 + 2.78, 0, L - 0.8, 0.5, 0.07, 'enseigne', h.shop)
      if (h.awning) m.quad('tissu', P(0.6, z0 + 2.45, 1.15), P(L - 2.6, z0 + 2.45, 1.15), P(L - 2.6, z0 + 2.95, 0.08), P(0.6, z0 + 2.95, 0.08), h.awning)
    }
    m.box('zinc', P(0, z1 + 0.02, 0.32), t.map((x) => x * L), n.map((x) => -x * 0.14), [0, 0, 0.1], '#8b9196')
  }
}

function house(m, x0, x1, y0, y1, z0, h, lod, streetSouth) {
  const z1 = z0 + h.floors * h.fh + 0.5
  const S = [[x0, y0], [x1, y0]], N = [[x1, y1], [x0, y1]]
  const blind = { ...h, shop: null, awning: null, timber: false, door: -1 }
  facade(m, ...S, z0, z1, streetSouth ? h : blind, lod)
  facade(m, ...N, z0, z1, streetSouth ? blind : h, lod)
  const side = (a, b) => {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1])
    m.plane(h.wall, [a[0], a[1], z0], [(b[0] - a[0]) / L, (b[1] - a[1]) / L, 0], Z, L, z1 - z0, h.color)
  }
  side([x1, y0], [x1, y1]), side([x0, y1], [x0, y0])
  if (h.modern) {
    m.plane('gravier', [x0, y0, z1], [1, 0, 0], [0, 1, 0], x1 - x0, y1 - y0, '#a8a49c')
    return
  }
  const ym = (y0 + y1) / 2, rise = ((y1 - y0) / 2) * h.pitch, zr = z1 + rise, o = 0.3, dz = o * h.pitch
  const sl = Math.hypot((y1 - y0) / 2 + o, rise + dz)
  m.plane(h.roof ?? 'tuile_plate', [x0, y0 - o, z1 - dz], [1, 0, 0], unit([0, (y1 - y0) / 2 + o, rise + dz]), x1 - x0, sl, h.tiles)
  m.plane(h.roof ?? 'tuile_plate', [x1, y1 + o, z1 - dz], [-1, 0, 0], unit([0, -(y1 - y0) / 2 - o, rise + dz]), x1 - x0, sl, h.tiles)
  const w = m.b
  for (const [x, s] of [[x0, -1], [x1, 1]]) {
    const q = [[x, y0, z1], [x, y1, z1], [x, ym, zr]]
    const p = s > 0 ? q : [q[1], q[0], q[2]]
    m.tri(h.wall, p, p.map((k) => [k[1], k[2]]), h.color)
  }
  m.b = w
  if (lod < 2) m.box('brique', [x0 + 1.2, ym - 0.9, zr - 1], [0.55, 0, 0], [0, 0.9, 0], [0, 0, 2.1], '#9c5a45')
}

function tree(m, x, y, z, lod) {
  const R = 0.16, k = lod === 0 ? 8 : 5
  for (let i = 0; i < k; i++) {
    const a = (i / k) * 6.2832, b = ((i + 1) / k) * 6.2832
    m.quad('ecorce', [x + R * Math.cos(a), y + R * Math.sin(a), z], [x + R * Math.cos(b), y + R * Math.sin(b), z], [x + R * 0.6 * Math.cos(b), y + R * 0.6 * Math.sin(b), z + 4.2], [x + R * 0.6 * Math.cos(a), y + R * 0.6 * Math.sin(a), z + 4.2], '#6b5a49')
  }
  const n = lod === 0 ? 420 : lod === 1 ? 160 : 60, s = lod === 0 ? 0.42 : lod === 1 ? 0.75 : 1.3
  for (let i = 0; i < n; i++) {
    const a = rnd() * 6.283, c = rnd() * 2 - 1, r = 2.3 * Math.cbrt(rnd() * 0.75 + 0.25), q = Math.sqrt(1 - c * c)
    const p = [x + r * q * Math.cos(a), y + r * q * Math.sin(a), z + 6 + r * 1.15 * c]
    const e = unit([rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]), f = unit(cross(e, [rnd() - 0.5, rnd() - 0.5, rnd() + 0.2]))
    m.quad('feuillage', add(add(p, e, -s / 2), f, -s / 2), add(add(p, e, s / 2), f, -s / 2), add(add(p, e, s / 2), f, s / 2), add(add(p, e, -s / 2), f, s / 2), rnd() > 0.5 ? '#6f8f45' : '#5c7d3a')
  }
}

const Z0 = 3.2
const HOUSES = {
  T01: [
    [0, 11, { floors: 3, fh: 2.9, color: '#e2cfa4', door: 0, shutters: '#5d6f55', timber: true }],
    [11, 20.5, { floors: 3, fh: 3.1, color: '#c9a07a', door: 1, shop: '#27463b', shutters: '#7a3b2e' }],
    [20.5, 34, { floors: 4, fh: 3.2, color: '#d9d2c2', door: 2, wall: 'gres_taille' }],
    [34, 43, { floors: 2, fh: 2.8, color: '#e8dcc0', door: 0, timber: true, shutters: '#3f5470' }],
    [43, 58, { floors: 3, fh: 3.2, color: '#b98a6a', door: 3, shop: '#6b2220', awning: '#a63d2f' }],
  ],
  T02: [
    [0, 13, { floors: 3, fh: 3.1, color: '#dcc69a', door: 1, shutters: '#6d7f6a' }],
    [13, 23, { floors: 3, fh: 2.8, color: '#ead9b8', door: 0, timber: true }],
    [23, 38, { floors: 3, fh: 3.1, color: '#cdb491', door: 2, shutters: '#4a5a48', replaced: true }],
    [38, 48, { floors: 4, fh: 3.1, color: '#c7b7a0', door: 1, shop: '#1f3554' }],
    [48, 58, { floors: 3, fh: 3, color: '#dba987', door: 0, shutters: '#5a4334' }],
  ],
  T03: [
    [68, 80, { floors: 3, fh: 3.1, color: '#d6c3a0', door: 2, shutters: '#65765e' }],
    [80, 91, { floors: 3, fh: 2.8, color: '#e6d5b2', door: 1, timber: true }],
    [91, 108, { floors: 4, fh: 3.2, color: '#c98f74', door: 3, wall: 'brique' }],
  ],
  T04: [
    [68, 82, { floors: 4, fh: 3.1, color: '#e0d3ba', door: 2, shop: '#40302a' }],
    [82, 94, { floors: 3, fh: 3, color: '#cfa982', door: 1, shutters: '#4f6a72' }],
    [94, 108, { floors: 3, fh: 3.1, color: '#dcc9a6', door: 0 }],
  ],
}
const COURTYARD = { T01: [100, 111, true], T02: [79, 90, false], T03: [100, 111, true], T04: [79, 90, false] }

function build(epoch, id, lod) {
  seed = 11 + Number(id.slice(1)) * 7
  const old = epoch === '1895', m = new Mesh(), table = [null]
  const ground = (mat, x0, y0, x1, y1, z, c) => m.plane(mat, [x0, y0, z], [1, 0, 0], [0, 1, 0], x1 - x0, y1 - y0, c, [], [x0, y0])
  const kerb = (x0, x1, y, s) => lod < 2 && m.box('bordure_granit', [x0, s > 0 ? y : y - 0.16, Z0 - 0.02], [x1 - x0, 0, 0], [0, 0.16, 0], [0, 0, 0.14], '#a19b92')
  if (HOUSES[id]) {
    const [y0, y1, south] = COURTYARD[id]
    HOUSES[id].forEach(([x0, x1, h], i) => {
      const now = !old && h.replaced ? { floors: 5, fh: 2.9, color: '#d8d9d6', modern: true, door: 1, sash: '#3a3d40', wood: '#3a3d40', wall: 'enduit_lisse' } : {}
      const q = { wall: old || h.timber ? 'enduit_ancien' : 'enduit_lisse', wood: old ? '#5b4636' : '#3d4f45', sash: old ? '#d9d0bd' : '#eeece6', pitch: h.timber ? 1.15 : 0.95, tiles: old ? '#8f5442' : '#a35a43', ...h, ...now }
      if (old) q.color = shade(q.color, 0.9)
      m.b = table.length
      table.push({ id: `${id}${String(i + 1).padStart(2, '0')}`, certainty: [5, 4, 3, 2, 1][i % 5], facades: old ? 0 : 5 - (i % 3) })
      house(m, x0, x1, y0, y1, Z0 + 0.12, q, lod, south)
    })
    m.b = 0
    const xa = HOUSES[id][0][0], xb = HOUSES[id].at(-1)[1], pav = old ? 'dalle_granit' : 'pave_beton', pc = old ? '#9b948a' : '#b1aca3'
    const road = old ? 'pave_gres' : 'asphalte', rc = old ? '#8d8479' : '#6f7073'
    if (south) {
      ground(pav, xa, 98.16, xb, 100, Z0 + 0.12, pc), kerb(xa, xb, 98.16, -1), ground(road, xa - 5, 95, xb + 5, 98, Z0, rc)
      ground(old ? 'terre' : 'gravier', xa - 5, 111, xb + 5, 116, Z0 + 0.1, old ? '#8b7a62' : '#b5ac9b')
      ground(road, xa - 5, 116, xb + 5, 122, Z0, rc)
    } else {
      ground(pav, xa, 90, xb, 91.84, Z0 + 0.12, pc), kerb(xa, xb, 91.84, 1), ground(road, xa - 5, 92, xb + 5, 95, Z0, rc)
      ground(old ? 'terre' : 'herbe', xa - 5, 70, xb + 5, 79, Z0 + 0.1, old ? '#8b7a62' : '#7f9355')
      if (!old) for (const x of [xa + 8, xa + 24, xb - 8]) tree(m, x, 74, Z0 + 0.1, lod)
    }
    if (id === 'T01' || id === 'T02') {
      const [a, b] = south ? [98, 111] : [79, 92]
      ground(road, 58, a, 63, b, Z0, rc)
    } else {
      const [a, b] = south ? [98, 111] : [79, 92]
      ground(road, 63, a, 68, b, Z0, rc)
    }
  } else if (id === 'T05') {
    const pave = old ? 'pave_gres' : 'dalle_granit'
    ground(pave, -5, 122, 113, 130, Z0 + 0.02, old ? '#90877b' : '#a8a196')
    m.plane('gres_moellon', [113, 130, 0], [-1, 0, 0], Z, 118, Z0 + 0.02, '#a8826e')
    if (lod < 2) m.box('bordure_granit', [-5, 129.6, Z0 + 0.02], [118, 0, 0], [0, 0.42, 0], [0, 0, 0.32], '#a89c90')
    m.plane('eau', [-120, 130, 0.9], [1, 0, 0], [0, 1, 0], 350, 26, '#3b4a3c')
    for (let i = 0; i < 8; i++) tree(m, 4 + i * 14, 126.5, Z0 + 0.02, lod)
    if (lod === 0) for (let i = 0; i < 5; i++) {
      const x = 11 + i * 21
      m.box('fer_forge', [x - 0.05, 128.7, Z0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 3.4], '#22282a')
      m.box('verre', [x - 0.16, 128.59, Z0 + 3.4], [0.32, 0, 0], [0, 0.32, 0], [0, 0, 0.45], '#c9c2a6')
      m.box('fer_forge', [x - 0.2, 128.55, Z0 + 3.85], [0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.08], '#22282a')
    }
  } else {
    // Ville autour, en volumes simples.
    const [cx, cy] = RING[Number(id.slice(1)) - 10]
    ground(old ? 'pave_gres' : 'asphalte', cx - 29, cy - 22, cx + 29, cy + 22, Z0 - 0.02, old ? '#8a8177' : '#737477')
    for (const s of [0, 1])
      for (let x = -24, i = 0; x < 20; i++) {
        const w = 8 + rnd() * 7, f = 2 + Math.floor(rnd() * 3)
        m.b = table.length
        table.push({ id: `${id}${s}${i}`, certainty: old ? 2 : 4, facades: 0 })
        house(m, cx + x, cx + Math.min(24, x + w), cy + (s ? 6 : -17), cy + (s ? 17 : -6), Z0, { floors: f, fh: 3.1, color: ['#d9c8a6', '#cbb08c', '#dfd6c6', '#c69a7c'][Math.floor(rnd() * 4)], wall: 'enduit_lisse', pitch: 0.95, tiles: old ? '#8a4f3e' : '#9c5742', door: -1 }, 2, !s)
        x += w
      }
    m.b = 0
  }
  return { m, table }
}
const shade = (h, k) => '#' + [1, 3, 5].map((i) => Math.round(parseInt(h.slice(i, i + 2), 16) * k).toString(16).padStart(2, '0')).join('')
const RING = []
for (let x = -2; x <= 3; x++) for (let y = -2; y <= 3; y++) {
  const cx = 24 + x * 62, cy = 40 + y * 52 - (y > 1 ? -36 : 0)
  if ((y === 1 && x >= 0 && x <= 1) || y === 2 && false) continue
  if (cy > 60 && cy < 160 && cx > -30 && cx < 140) continue
  if (cy > 108 && cy < 180) continue
  RING.push([cx, cy])
}

// --- Lumière ---

const site = (p) => [p[0], p[2], -p[1]]
function scene(meshes) {
  const T = meshes.flatMap((m) => m.tris.filter((t) => t.mat !== 'eau'))
  const pos = new Float32Array(T.length * 9)
  T.forEach((t, i) => t.p.forEach((p, k) => pos.set(p, i * 9 + k * 3)))
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  g.setIndex(new THREE.BufferAttribute(Uint32Array.from({ length: T.length * 3 }, (_, i) => i), 1))
  const bvh = new MeshBVH(g, { indirect: true })
  return { bvh, T }
}
const ray = new THREE.Ray()
function light(sc, E, p, n, rays, sun) {
  const S = sun
  const u = unit(Math.abs(n[2]) > 0.9 ? cross(n, [1, 0, 0]) : cross(n, Z)), v = cross(n, u)
  const o = add(p, n, 0.02), out = [0, 0, 0]
  const j0 = rnd(), j1 = rnd()
  for (let i = 0; i < rays; i++) {
    const r = Math.sqrt((i + j0) / rays), a = i * 2.39996 + j1 * 6.283, c = Math.sqrt(1 - r * r)
    const d = add(add(n.map((x) => x * c), u, r * Math.cos(a)), v, r * Math.sin(a))
    ray.origin.set(...o), ray.direction.set(...d)
    const h = sc.bvh.raycastFirst(ray, THREE.DoubleSide)
    if (!h) {
      if (d[2] > -0.02) for (let k = 0; k < 3; k++) out[k] += E.sky.color[k] * E.sky.strength
      continue
    }
    const t = sc.T[h.faceIndex], q = Math.max(0, -(t.n[0] * d[0] + t.n[1] * d[1] + t.n[2] * d[2]) > 0 ? t.n[0] * S[0] + t.n[1] * S[1] + t.n[2] * S[2] : 0)
    let lit = 0
    if (q > 0 && i % 2 === 0) {
      ray.origin.set(h.point.x + t.n[0] * 0.02, h.point.y + t.n[1] * 0.02, h.point.z + t.n[2] * 0.02), ray.direction.set(...S)
      lit = sc.bvh.raycastFirst(ray, THREE.DoubleSide) ? 0 : 2
    }
    for (let k = 0; k < 3; k++) out[k] += t.c[k] * (0.3 * E.sky.color[k] * E.sky.strength + (lit * q * E.sun.strength * E.sun.color[k]) / Math.PI)
  }
  const nl = n[0] * S[0] + n[1] * S[1] + n[2] * S[2]
  let s = 0
  if (nl > 0) {
    ray.origin.set(...o), ray.direction.set(...S)
    s = sc.bvh.raycastFirst(ray, THREE.DoubleSide) ? 0 : (nl * E.sun.strength) / Math.PI
  }
  return [out[0] / rays, out[1] / rays, out[2] / rays, s]
}

/** Range les plans sur des étagères et calcule leurs texels. */
function lightmap(sc, E, m, size, density, rays, sun) {
  const cs = m.charts.filter((c) => c.w > 0 && c.h > 0)
  let k = density, ok = false
  while (!ok) {
    let x = 1, y = 1, row = 0
    ok = true
    for (const c of [...cs].sort((a, b) => b.h - a.h)) {
      c.pw = Math.max(2, Math.ceil(c.w * k)), c.ph = Math.max(2, Math.ceil(c.h * k))
      if (c.pw + 3 > size || c.ph + 3 > size) (c.pw = Math.min(c.pw, size - 4)), (c.ph = Math.min(c.ph, size - 4))
      if (x + c.pw + 2 > size) (x = 1), (y += row + 2), (row = 0)
      if (y + c.ph + 2 > size) { ok = false; break }
      c.px = x, c.py = y
      x += c.pw + 2
      row = Math.max(row, c.ph)
    }
    if (!ok) k *= 0.92
  }
  const L = new Float32Array(size * size * 4), set = new Uint8Array(size * size)
  for (const c of cs)
    for (let j = 0; j < c.ph; j++)
      for (let i = 0; i < c.pw; i++) {
        const s = ((i + 0.5) / c.pw) * c.w, t = ((j + 0.5) / c.ph) * c.h
        if (c.holes.some((r) => s > r[0] && s < r[2] && t > r[1] && t < r[3])) continue
        const q = (c.py + j) * size + c.px + i
        L.set(light(sc, E, add(add(c.o, c.u, s), c.v, t), c.n, rays, sun), q * 4)
        set[q] = 1
      }
  for (let pass = 0; pass < 4; pass++) {
    const done = set.slice()
    for (let q = size + 1; q < size * size - size - 1; q++) {
      if (done[q]) continue
      let n = 0
      const s = [0, 0, 0, 0]
      for (const d of [-1, 1, -size, size, -size - 1, size + 1]) if (done[q + d]) { n++; for (let i = 0; i < 4; i++) s[i] += L[(q + d) * 4 + i] }
      if (n) { for (let i = 0; i < 4; i++) L[q * 4 + i] = s[i] / n; set[q] = 1 }
    }
  }
  return { L, size }
}

const srgb = (x) => (x <= 0.0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - 0.055)
function png(file, size, get) {
  const raw = Buffer.alloc((size * 3 + 1) * size)
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const c = get((y * size + x) * 4)
    for (let i = 0; i < 3; i++) raw[y * (size * 3 + 1) + 1 + x * 3 + i] = Math.round(srgb(Math.min(1, Math.max(0, c[i] / 4))) * 255)
  }
  const crcT = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0 })
  const chunk = (t, d) => {
    const b = Buffer.concat([Buffer.from(t), d]), o = Buffer.alloc(b.length + 8)
    let c = 0xffffffff
    for (const v of b) c = crcT[(c ^ v) & 255] ^ (c >>> 8)
    o.writeUInt32BE(d.length), b.copy(o, 4), o.writeUInt32BE((c ^ 0xffffffff) >>> 0, b.length + 4)
    return o
  }
  const h = Buffer.alloc(13)
  h.writeUInt32BE(size), h.writeUInt32BE(size, 4), (h[8] = 8), (h[9] = 2)
  writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', h), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]))
}
const PY = process.env.PYTHON ?? '/home/user/krut-work/venv/bin/python'
/** WebP si Pillow est là, sinon le PNG reste. */
function webp(file) {
  const out = file.replace(/png$/, 'webp')
  const r = spawnSync(PY, ['-I', '-c', 'import sys;from PIL import Image;Image.open(sys.argv[1]).save(sys.argv[2],quality=90,method=6)', file, out])
  if (r.status !== 0) return file.split('/').at(-1)
  unlinkSync(file)
  return out.split('/').at(-1)
}

// --- Export ---

async function glb(file, epoch, id, lod, m, sc, E, lm, sun) {
  const groups = new Map()
  for (const t of m.tris) {
    const big = lod < 2 && t.chart && t.mat !== 'eau'
    const k = t.mat + (big ? '' : '__v')
    if (!groups.has(k)) groups.set(k, [])
    groups.get(k).push(t)
  }
  const views = [], acc = [], nodes = [], meshes = [], mats = [], chunks = []
  let off = 0
  const put = (a, comps, ct, norm, minmax) => {
    const b = Buffer.from(a.buffer, a.byteOffset, a.byteLength), stride = Math.ceil((comps * a.BYTES_PER_ELEMENT) / 4) * 4
    views.push({ buffer: 0, byteOffset: off, byteLength: b.length, ...(comps > 0 && ct !== 'i' ? { byteStride: stride, target: 34962 } : { target: 34963 }) })
    chunks.push(b), (off += b.length)
    const pad = (4 - (off % 4)) % 4
    chunks.push(Buffer.alloc(pad)), (off += pad)
    return views.length - 1
  }
  const cache = new Map()
  for (const [name, T] of groups) {
    const n = T.length * 3, P = new Float32Array(n * 3), N = new Int8Array(n * 4), UV = new Float32Array(n * 2), C = new Uint8Array(n * 4)
    const big = !name.endsWith('__v'), LUV = new Uint16Array(n * 2), VL = new Uint8Array(n * 4)
    T.forEach((t, i) => t.p.forEach((p, j) => {
      const k = i * 3 + j
      P.set(site(p), k * 3), N.set(site(t.n).map((x) => Math.round(x * 127)), k * 4), UV.set([t.uv[j][0], -t.uv[j][1]], k * 2)
      C.set([...t.c.map((x) => Math.round(Math.sqrt(x) * 255)), t.b], k * 4) // teinte = c², alpha = indice du bâtiment
      if (big) LUV.set([(t.chart.px + (t.st[j][0] / t.chart.w) * t.chart.pw) / lm.size, (t.chart.py + (t.st[j][1] / t.chart.h) * t.chart.ph) / lm.size].map((x) => Math.round(x * 65535)), k * 2)
      else {
        const key = [...p, ...t.n].map((x) => x.toFixed(2)).join()
        if (!cache.has(key)) cache.set(key, light(sc, E, add(p, t.n, 0.01), t.n, t.mat === 'feuillage' ? 6 : lod === 0 ? 14 : 8, sun))
        VL.set(cache.get(key).map((x) => Math.round(Math.sqrt(Math.min(1, x / 4)) * 255)), k * 4)
      }
    }))
    const A = (a, comps, type, norm, mm) => {
      const v = put(a, comps, 'v')
      acc.push({ bufferView: v, componentType: type, count: n, type: ['', 'SCALAR', 'VEC2', 'VEC3', 'VEC4'][comps], ...(norm ? { normalized: true } : {}), ...(mm ?? {}) })
      return acc.length - 1
    }
    const lo = [0, 1, 2].map((i) => P.reduce((a, x, k) => (k % 3 === i ? Math.min(a, x) : a), Infinity)), hi = [0, 1, 2].map((i) => P.reduce((a, x, k) => (k % 3 === i ? Math.max(a, x) : a), -Infinity))
    const at = { POSITION: A(P, 3, 5126, false, { min: lo, max: hi }), NORMAL: A(N, 3, 5120, true), TEXCOORD_0: A(UV, 2, 5126), COLOR_0: A(C, 4, 5121, true) }
    if (big) at.TEXCOORD_1 = A(LUV, 2, 5123, true)
    else at.COLOR_1 = A(VL, 4, 5121, true)
    views[acc[at.NORMAL].bufferView].byteStride = 4
    const mat = name.replace('__v', '')
    if (!mats.includes(mat)) mats.push(mat)
    meshes.push({ name, primitives: [{ attributes: at, material: mats.indexOf(mat) }] })
    nodes.push({ name, mesh: meshes.length - 1 })
  }
  const raw = writeGlb({ asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: nodes.map((_, i) => i) }], nodes, meshes, accessors: acc, bufferViews: views, buffers: [{ byteLength: off }], materials: mats.map((name) => ({ name })), extensionsUsed: ['KHR_mesh_quantization'], extensionsRequired: ['KHR_mesh_quantization'], extras: { block: id, epoch, lod } }, Buffer.concat(chunks))
  writeFileSync(file, await pack(raw))
}

rmSync(OUT, { recursive: true, force: true })
const index = { epochs: EPOCHS, blocks: {} }
const ids = ['T01', 'T02', 'T03', 'T04', 'T05', ...RING.map((_, i) => `T${10 + i}`)]
for (const [epoch, E] of Object.entries(EPOCHS)) {
  mkdirSync(OUT + epoch, { recursive: true })
  const t0 = Date.now()
  const az = (E.sun.az * Math.PI) / 180, el = (E.sun.el * Math.PI) / 180
  const sun = [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)]
  const full = Object.fromEntries(ids.map((id) => [id, build(epoch, id, Number(id.slice(1)) < 10 ? 0 : 2)]))
  const sc = scene(Object.values(full).map((x) => x.m))
  index.blocks[epoch] = []
  let tris = 0
  for (const id of ids) {
    const near = Number(id.slice(1)) < 10, lod = {}, lms = {}, suns = {}
    for (const l of near ? [0, 1, 2] : [2]) {
      const { m } = l === 0 ? full[id] : build(epoch, id, l)
      const lm = l < 2 ? lightmap(sc, E, m, l === 0 ? 1024 : 512, l === 0 ? 6 : 2.4, l === 0 ? 28 : 16, sun) : null
      await glb(`${OUT}${epoch}/${id}_lod${l}.glb`, epoch, id, l, m, sc, E, lm, sun)
      lod[l] = `${epoch}/${id}_lod${l}.glb`
      if (lm) {
        const f = `${OUT}${epoch}/${id}_lod${l}`
        png(f + '_lm.png', lm.size, (q) => [lm.L[q], lm.L[q + 1], lm.L[q + 2]])
        png(f + '_sun.png', lm.size, (q) => [lm.L[q + 3], lm.L[q + 3], lm.L[q + 3]])
        lms[l] = `${epoch}/${webp(f + '_lm.png')}`, (suns[l] = `${epoch}/${webp(f + '_sun.png')}`)
      }
      if (l === 0) tris += m.tris.length
    }
    const P = full[id].m.tris.flatMap((t) => t.p)
    const b = (f, i) => P.reduce((a, p) => f(a, p[i]), f === Math.min ? Infinity : -Infinity)
    index.blocks[epoch].push({ id, detail: near, bbox: [b(Math.min, 0), b(Math.min, 1), b(Math.min, 2), b(Math.max, 0), b(Math.max, 1), b(Math.max, 2)].map((x) => +x.toFixed(2)), lod, ...(near ? { lightmap: lms, sunmap: suns } : {}), lightmapScale: 4, buildings: full[id].table })
  }
  console.log(epoch, ids.length, 'îlots', tris, 'triangles au niveau 0', Math.round((Date.now() - t0) / 1000), 's')
}
writeFileSync(OUT + 'index.json', JSON.stringify(index))

// --- Fiches d'essai ---
mkdirSync(OUT + 'data', { recursive: true })
const buildings = {}
const TXT = { fr: 'Texte d’essai. Il occupera la place d’un résumé de deux ou trois phrases sur l’histoire du bâtiment.', de: 'Testtext. Er steht an der Stelle einer Zusammenfassung von zwei oder drei Sätzen zur Geschichte des Gebäudes.' }
for (const id of ['T01', 'T02', 'T03', 'T04']) HOUSES[id].forEach(([, , h], i) => {
  const key = `${id}${String(i + 1).padStart(2, '0')}`
  buildings[key] = {
    id: key, address: [`${i * 2 + 1}, rue d’essai`], ...(i === 2 ? { name: { fr: 'Maison d’essai', de: 'Testhaus' } } : {}), summary: TXT, images: i === 2 ? ['essai-1'] : [],
    states: h.replaced
      ? [{ from: null, to: 1961, certainty: 3, facades: [], sources: ['essai:planche 4'], basis: [] }, { from: 1961, to: null, certainty: 5, facades: [], sources: ['essai', 'essai-photo'], basis: [], note: { fr: 'État d’essai.', de: 'Testzustand.' } }]
      : [{ from: null, to: null, certainty: [5, 4, 3, 2, 1][i % 5], facades: [{ certainty: [5, 4, 3, 2, 1][i % 5] }], sources: i % 5 === 4 ? [] : ['essai:planche ' + (i + 1)], basis: [] }],
  }
})
writeFileSync(OUT + 'data/streets.json', '[]')
writeFileSync(OUT + 'data/buildings.json', JSON.stringify(buildings))
writeFileSync(OUT + 'data/sources.json', JSON.stringify({ essai: { title: 'Source d’essai', author: 'Aucun auteur', date: '0000', licence: 'essai' }, 'essai-photo': { title: 'Photographie d’essai', author: 'Aucun auteur', date: '0000', licence: 'essai' } }))
const cam = (x, y, az, pitch, fov, epoch) => ({ x, y, z: Z0 + 1.62, az, pitch, fov, epoch })
writeFileSync(OUT + 'data/images.json', JSON.stringify({
  'essai-1': { file: 'essai-1.webp', title: { fr: 'Photo d’essai', de: 'Testfoto' }, date: 'sans date', year: 1895, credit: 'Image d’essai', licence: 'essai', width: 1200, height: 900, camera: cam(3, 96.2, 78, 6, 46, '1895') },
  'essai-2': { file: 'essai-1.webp', title: { fr: 'Photo d’essai', de: 'Testfoto' }, date: 'sans date', year: 2026, credit: 'Image d’essai', licence: 'essai', width: 1200, height: 900, camera: cam(62, 88, 335, 8, 50, '2026') },
}))
copyFileSync(new URL('essai.webp', import.meta.url), OUT + 'data/essai-1.webp') // image marquée « essai »
console.log('Écrit dans', OUT)
