// Écrit public/rue-essai/ : volumes simples à l'emprise réelle et pièges de collision (marches, potelets, passage étroit,
// coin aigu, balcon, trou dans le sol). Sert au robot et aux essais sans les vrais GLB.
import { mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const OUT = fileURLToPath(new URL('../public/rue-essai/', import.meta.url))

/** GLB minimal : un nœud et une matière par maillage. Points en repère local (X, Y, Z haut). */
class Glb {
  noeuds = []
  maille(nom, couleur) {
    const m = { nom, couleur, p: [], n: [] }
    this.noeuds.push(m)
    return {
      quad: (a, b, c, d) => {
        const u = b.map((v, i) => v - a[i]), w = d.map((v, i) => v - a[i])
        const k = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...k) || 1
        for (const q of [a, b, c, a, c, d]) m.p.push(q[0], q[2], -q[1]), m.n.push(k[0] / l, k[2] / l, -k[1] / l)
      },
      /** Prisme vertical sur un contour [x, y][] dans le sens direct. */
      prisme(c, z0, z1) {
        c.forEach((a, i) => {
          const b = c[(i + 1) % c.length]
          this.quad([...a, z0], [...b, z0], [...b, z1], [...a, z1])
        })
        for (let i = 1; i + 1 < c.length; i++) this.quad([...c[0], z1], [...c[i], z1], [...c[i + 1], z1], [...c[i + 1], z1])
      },
    }
  }
  octets() {
    const vues = [], acc = [], bin = []
    let o = 0
    const pousse = (a) => {
      const f = new Float32Array(a), min = [1e9, 1e9, 1e9], max = [-1e9, -1e9, -1e9]
      f.forEach((v, i) => ((min[i % 3] = Math.min(min[i % 3], v)), (max[i % 3] = Math.max(max[i % 3], v))))
      vues.push({ buffer: 0, byteOffset: o, byteLength: f.byteLength })
      acc.push({ bufferView: vues.length - 1, componentType: 5126, count: f.length / 3, type: 'VEC3', min, max })
      bin.push(Buffer.from(f.buffer))
      o += f.byteLength
      return acc.length - 1
    }
    const meshes = this.noeuds.map((m, i) => ({ name: m.nom, primitives: [{ attributes: { POSITION: pousse(m.p), NORMAL: pousse(m.n) }, material: i }] }))
    const j = {
      asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: meshes.map((_, i) => i) }], nodes: meshes.map((m, i) => ({ name: m.name, mesh: i })), meshes,
      materials: this.noeuds.map((m) => ({ name: m.nom, pbrMetallicRoughness: { baseColorFactor: [...m.couleur, 1], metallicFactor: 0, roughnessFactor: 0.9 } })),
      accessors: acc, bufferViews: vues, buffers: [{ byteLength: o }],
    }
    let t = Buffer.from(JSON.stringify(j))
    t = Buffer.concat([t, Buffer.alloc((4 - (t.length % 4)) % 4, 32)])
    const tete = Buffer.alloc(20), bloc = Buffer.alloc(8)
    tete.writeUInt32LE(0x46546c67, 0), tete.writeUInt32LE(2, 4), tete.writeUInt32LE(28 + t.length + o, 8), tete.writeUInt32LE(t.length, 12), tete.writeUInt32LE(0x4e4f534a, 16)
    bloc.writeUInt32LE(o, 0), bloc.writeUInt32LE(0x004e4942, 4)
    return Buffer.concat([tete, t, bloc, ...bin])
  }
}

// Axe de la rue, est (façades F1 à F3) et ouest.
const est = [[71.242, 152.651], [56.855, 151.423], [55.65, 149.724], [59.296, 139.515], [62.693, 129.441], [62.942, 129.289], [69.459, 110.73], [77, 90]]
const ouest = [[38, 152], [47.5, 141], [51, 130], [57.5, 111], [64.5, 90]]
const Z = 0.6 // altitude de la chaussée, volontairement non nulle
const premier = new Glb(), second = new Glb(), col = new Glb()
/** Même forme dans l'image et dans la collision. */
const double = (g, nom, couleur, solide = 'mur_' + nom) => {
  const a = g.maille(nom, couleur), b = solide && col.maille(solide, couleur)
  return { quad: (...q) => (a.quad(...q), b?.quad(...q)), prisme: (...q) => (a.prisme(...q), b?.prisme(...q)) }
}
const decale = (l, d) => l.map((p, i) => {
  const a = l[Math.max(0, i - 1)], b = l[Math.min(l.length - 1, i + 1)], x = b[0] - a[0], y = b[1] - a[1], n = Math.hypot(x, y)
  return [p[0] + (y / n) * d, p[1] - (x / n) * d]
})
const mur = (g, l, h, d) => l.slice(1).forEach((b, i) => {
  const a = l[i]
  g.quad([...(d > 0 ? b : a), Z - 1], [...(d > 0 ? a : b), Z - 1], [...(d > 0 ? a : b), Z + h], [...(d > 0 ? b : a), Z + h])
})

// Sol : chaussée avec un trou de 30 cm de large, puis trottoirs de 14 cm.
const sol = double(premier, 'enrobe', [0.11, 0.11, 0.115], 'sol_enrobe')
sol.quad([30, 80, Z], [90, 80, Z], [90, 124, Z], [30, 124, Z])
sol.quad([30, 124.3, Z], [90, 124.3, Z], [90, 165, Z], [30, 165, Z])
const tro = double(premier, 'trottoir', [0.36, 0.34, 0.32], 'sol_trottoir')
const bande = (l, d) => {
  const e = decale(l, d)
  l.slice(1).forEach((b, i) => {
    const a = l[i], c = e[i + 1], f = e[i], q = d > 0 ? [a, f, c, b] : [b, c, f, a]
    tro.quad(...q.map((p) => [...p, Z + 0.14]))
    const [s, t] = d > 0 ? [f, c] : [c, f]
    tro.quad([...s, Z], [...t, Z], [...t, Z + 0.14], [...s, Z + 0.14])
  })
}
bande(est, 1.7)
bande(ouest, -1.5)

// Façades de l'est en brique et enduit, avec bandeaux et baies peintes pour donner l'échelle.
mur(double(premier, 'brique', [0.42, 0.2, 0.14]), est.slice(0, 5), 14, 1)
mur(double(premier, 'enduit', [0.7, 0.68, 0.64]), est.slice(4), 13, 1)
mur(double(second, 'enduit_ouest', [0.6, 0.55, 0.45]), ouest, 12, -1)
const baies = second.maille('baies', [0.05, 0.06, 0.07])
for (const [l, s] of [[est, 1], [ouest, -1]]) for (const [a, b] of l.slice(1).map((b, i) => [l[i], b])) {
  const n = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / n, uy = (b[1] - a[1]) / n, nx = uy * s * 0.03, ny = -ux * s * 0.03
  for (let u = 1.2; u + 1 < n; u += 2.4) for (let e = 0; e < 4; e++) {
    const z = Z + 1 + e * 3.1, p = [a[0] + ux * u + nx, a[1] + uy * u + ny], r = [p[0] + ux * 1.1, p[1] + uy * 1.1]
    const [g, d] = s > 0 ? [r, p] : [p, r]
    baies.quad([...g, z], [...d, z], [...d, z + 1.8], [...g, z + 1.8])
  }
}
// Toits, pour la vue du ciel.
const toit = double(second, 'toits', [0.3, 0.13, 0.09])
toit.prisme([[55.65, 149.724], [59.296, 139.515], [62.693, 129.441], [76, 134], [71.242, 152.651], [56.855, 151.423]], Z + 13.9, Z + 14)
toit.prisme([[62.942, 129.289], [69.459, 110.73], [77, 90], [95, 95], [80, 136]], Z + 12.9, Z + 13)
toit.prisme([...ouest.slice().reverse(), [30, 90]].reverse(), Z + 11.9, Z + 12)
// Balcon, à 3,2 m : pas de descente à la verticale en dessous.
double(second, 'balcon', [0.6, 0.58, 0.55]).prisme([[60, 134], [62.3, 134.8], [63.2, 132], [60.9, 131.2]].reverse(), Z + 3.3, Z + 3.5)
// Perron de trois marches contre la façade ouest.
const perron = double(premier, 'perron', [0.55, 0.42, 0.36], 'sol_perron')
for (let i = 0; i < 3; i++) perron.prisme([[51 - i * 0.35 + 1.4, 130], [51 - i * 0.35 + 1.9, 128.4], [50.8, 128], [50.4, 129.7]].reverse(), Z, Z + 0.14 + 0.17 * (i + 1))
// Potelets, voiture, muret, passage de 70 cm, coin aigu.
const potelet = double(second, 'potelets', [0.08, 0.1, 0.09])
for (let i = 0; i < 9; i++) {
  const x = 57.6 + i * 0.95, y = 139 - i * 2.8, r = 0.05
  potelet.prisme([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], Z, Z + 1.1)
}
const boite = (g, x, y, l, w, a, z0, z1) => {
  const c = Math.cos(a), s = Math.sin(a)
  g.prisme([[-l, -w], [l, -w], [l, w], [-l, w]].map(([u, v]) => [x + (u * c - v * s) / 2, y + (u * s + v * c) / 2]), z0, z1)
}
const auto = double(second, 'voiture', [0.12, 0.16, 0.22])
boite(auto, 55.3, 125.5, 4.3, 1.75, -1.25, Z + 0.25, Z + 0.8)
boite(auto, 55.3, 125.5, 2.3, 1.6, -1.25, Z + 0.8, Z + 1.45)
const muret = double(second, 'muret', [0.45, 0.4, 0.36])
boite(muret, 62.4, 118, 2.6, 0.2, -1.25, Z, Z + 0.9)
boite(muret, 63.27, 118.29, 2.6, 0.2, -1.25, Z, Z + 0.9)
boite(muret, 51.5, 140, 3, 0.15, 0.2, Z, Z + 2)
boite(muret, 51.6, 140.4, 3, 0.15, 0.55, Z, Z + 2)

mkdirSync(OUT, { recursive: true })
const a = premier.octets(), b = second.octets()
writeFileSync(OUT + 'un.glb', a)
writeFileSync(OUT + 'deux.glb', b)
writeFileSync(OUT + 'collision.glb', col.octets())
const vers = (x, y, z, az, el, fov) => ({ x, y: z, z: -y, az, el, fov })
const marche = [[45.5, 144.5], [47.7, 141.2], [51.2, 130], [57.7, 111], [64.2, 92], [75.8, 92], [69.2, 110.6], [62.6, 129.2], [59, 139.4], [55.4, 149.7], [54, 153], [44, 153]]
writeFileSync(OUT + 'scene.json', JSON.stringify({
  version: 1,
  glb: [{ fichier: 'un.glb', octets: a.length, premiere: true }, { fichier: 'deux.glb', octets: b.length, premiere: false }],
  collision: 'collision.glb',
  depart: { x: 53.5, y: Z + 1.65, z: -143, az: 160, el: 2 },
  vues: { place: vers(50, 148, Z + 1.65, 155, 5, 62), milieu: vers(60, 122, Z + 1.65, 340, 8, 62), facade: vers(57, 121, Z + 1.65, 65, 20, 70) },
  marche: marche.map(([x, y]) => [x, -y]),
}, null, 1))
console.log('public/rue-essai :', a.length + b.length, 'octets')
