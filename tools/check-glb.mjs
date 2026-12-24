// Compare un modèle compressé à sa source : étendue des coordonnées de texture par nœud.
//   node tools/check-glb.mjs source.glb compresse.glb
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
const { MeshoptDecoder } = createRequire(new URL('../web/package.json', import.meta.url))('meshoptimizer')
await MeshoptDecoder.ready
const SIZE = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }, N = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }
const ARR = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }
function open(path) {
  const b = readFileSync(path), n = b.readUInt32LE(12), g = JSON.parse(b.subarray(20, 20 + n)), bin = new Uint8Array(b).subarray(28 + n)
  const views = g.bufferViews.map((v) => {
    const x = v.extensions?.EXT_meshopt_compression ?? v.extensions?.KHR_meshopt_compression
    if (!x) return { data: bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), stride: v.byteStride }
    const out = new Uint8Array(x.count * x.byteStride)
    MeshoptDecoder.decodeGltfBuffer(out, x.count, x.byteStride, bin.subarray(x.byteOffset ?? 0, (x.byteOffset ?? 0) + x.byteLength), x.mode, x.filter)
    return { data: out, stride: x.byteStride }
  })
  const range = (i) => {
    const a = g.accessors[i], v = views[a.bufferView], k = N[a.type], s = v.stride ?? k * SIZE[a.componentType]
    const lo = Array(k).fill(Infinity), hi = Array(k).fill(-Infinity), div = a.normalized ? 2 ** (8 * SIZE[a.componentType]) - 1 : 1
    for (let j = 0; j < a.count; j++) {
      const o = (a.byteOffset ?? 0) + j * s, e = new ARR[a.componentType](v.data.slice(o, o + k * SIZE[a.componentType]).buffer)
      for (let c = 0; c < k; c++) { lo[c] = Math.min(lo[c], e[c] / div); hi[c] = Math.max(hi[c], e[c] / div) }
    }
    return [...lo, ...hi]
  }
  const up = {} // gltfpack ajoute un nœud enfant sans nom qui porte l'échelle des positions
  g.nodes.forEach((nd, i) => nd.children?.forEach((c) => (up[c] = i)))
  const name = (i) => g.nodes[i].name ?? (up[i] !== undefined ? name(up[i]) : '?')
  const r = {}
  for (const [i, nd] of g.nodes.entries()) for (const p of g.meshes[nd.mesh]?.primitives ?? []) for (const t of ['TEXCOORD_0', 'TEXCOORD_1']) {
    if (p.attributes[t] === undefined) continue
    const q = range(p.attributes[t]), key = `${name(i)} ${t}`, h = r[key]
    r[key] = h ? h.map((x, i) => (i < 2 ? Math.min(x, q[i]) : Math.max(x, q[i]))) : q
  }
  return r
}
const [a, b] = process.argv.slice(2).map(open)
let bad = 0
for (const k in a) {
  // Écart relatif au-delà de 250 m : le sol garde ses coordonnées de quartier, un centimètre n'y change rien.
  const e = b[k] ? Math.max(...a[k].map((x, i) => Math.abs(x - b[k][i]) / Math.max(1, Math.abs(x) / 250))) : Infinity
  if (e > (k.endsWith("_1") ? 2e-4 : 5e-3)) { bad++; if (bad < 6) console.log('écart', k, a[k].map((x) => x.toFixed(2)), b[k]?.map((x) => x.toFixed(2))) }
}
console.log(bad ? `${bad} nœuds faux sur ${Object.keys(a).length}` : `${Object.keys(a).length} jeux de coordonnées exacts`)
process.exit(bad ? 1 : 0)
