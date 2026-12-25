// Contrôle les modèles livrés contre docs/CONTRAT.md.   node scripts/check-models.mjs [dossier, public/models par défaut]
import { existsSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { MeshoptDecoder } from 'meshoptimizer'

const dir = resolve(process.argv[2] ?? new URL('../public/models', import.meta.url).pathname)
const T = { 5120: ['getInt8', 1, 127], 5121: ['getUint8', 1, 255], 5122: ['getInt16', 2, 32767], 5123: ['getUint16', 2, 65535], 5125: ['getUint32', 4, 1], 5126: ['getFloat32', 4, 1] }
const N = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }
await MeshoptDecoder.ready
let bad = 0
const fail = (...a) => (bad++, console.log('  ERREUR', ...a))

function open(file) {
  const buf = readFileSync(file), n = buf.readUInt32LE(12)
  const json = JSON.parse(buf.subarray(20, 20 + n).toString()), bin = buf.subarray(28 + n)
  const views = new Map()
  const view = (i) => {
    if (!views.has(i)) {
      const v = json.bufferViews[i], x = v.extensions?.EXT_meshopt_compression ?? v.extensions?.KHR_meshopt_compression
      if (!x) views.set(i, [bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), v.byteStride])
      else {
        const out = new Uint8Array(x.count * x.byteStride)
        MeshoptDecoder.decodeGltfBuffer(out, x.count, x.byteStride, bin.subarray(x.byteOffset ?? 0, (x.byteOffset ?? 0) + x.byteLength), x.mode, x.filter)
        views.set(i, [out, x.byteStride])
      }
    }
    return views.get(i)
  }
  const read = (i) => {
    const a = json.accessors[i], [get, size, one] = T[a.componentType], c = N[a.type], [bytes, st] = view(a.bufferView), stride = st ?? size * c
    const dv = new DataView(bytes.buffer, bytes.byteOffset + (a.byteOffset ?? 0)), out = new Float64Array(a.count * c)
    for (let k = 0; k < a.count; k++) for (let j = 0; j < c; j++) out[k * c + j] = dv[get](k * stride + j * size, true) / (a.normalized ? one : 1)
    return { v: out, c, count: a.count, type: a.componentType, normalized: !!a.normalized }
  }
  return { json, read, size: buf.length }
}

const index = JSON.parse(readFileSync(join(dir, 'index.json'), 'utf8'))
for (const [epoch, blocks] of Object.entries(index.blocks))
  for (const b of blocks) {
    if (b.buildings?.[0] !== null) fail(epoch, b.id, ': buildings[0] doit être null')
    for (const [lod, f] of Object.entries(b.lod)) {
      if (!f) continue
      const file = join(dir, f)
      if (!existsSync(file)) { fail(f, 'absent'); continue }
      const g = open(file)
      if (g.size > 25e6) fail(f, 'dépasse 25 Mo, limite de Cloudflare Pages')
      let tris = 0, mixed = 0
      const seen = new Set(), names = new Set(), odd = new Set()
      // gltfpack range la géométrie dans un nœud sans nom, enfant du nœud nommé.
      const up = new Map(g.json.nodes.flatMap((nd, i) => (nd.children ?? []).map((c) => [c, i])))
      for (const [i, nd] of g.json.nodes.entries()) {
        if (nd.mesh === undefined) continue
        let at0 = i
        while (at0 !== undefined && !g.json.nodes[at0].name) at0 = up.get(at0)
        const name = g.json.nodes[at0]?.name ?? g.json.meshes[nd.mesh].name ?? '', lit = /__v(_\d+)?$/.test(name)
        if (!name) odd.add('nœud sans nom')
        names.add(name)
        for (const p of g.json.meshes[nd.mesh].primitives) {
          const at = p.attributes
          for (const k of ['POSITION', 'NORMAL', 'TEXCOORD_0']) if (at[k] === undefined) odd.add(`${name} sans ${k}`)
          const uv = g.json.accessors[at.TEXCOORD_0 ?? 0]
          if (at.TEXCOORD_0 !== undefined && uv.componentType !== 5126) odd.add('TEXCOORD_0 ramené entre 0 et 1 : échelle en mètres perdue (gltfpack sans -vtf)')
          if (at._BATI !== undefined) odd.add('ancien format : _BATI')
          if (lit && at.COLOR_1 === undefined) odd.add(`${name} sans COLOR_1`)
          if (!lit && b.lightmap?.[lod] && at.TEXCOORD_1 === undefined) odd.add(`${name} sans TEXCOORD_1`)
          const idx = p.indices !== undefined ? g.read(p.indices).v : null, count = idx ? idx.length : g.json.accessors[at.POSITION].count
          tris += count / 3
          if (at.COLOR_0 === undefined) { odd.add(`${name} sans COLOR_0`); continue }
          const c = g.read(at.COLOR_0)
          if (c.c !== 4) { odd.add(`${name} : COLOR_0 sans alpha`); continue }
          const id = (k) => Math.round(c.v[(idx ? idx[k] : k) * 4 + 3] * 255)
          for (let k = 0; k < count; k += 3) {
            const q = id(k)
            seen.add(q)
            if (q !== id(k + 1) || q !== id(k + 2)) mixed++
          }
        }
      }
      const out = [...seen].filter((q) => q >= (b.buildings?.length ?? 1))
      if (mixed) fail(f, mixed, 'triangles à cheval sur deux bâtiments')
      if (out.length) fail(f, 'indices hors de la table :', out.join(', '))
      for (const o of odd) fail(f, o)
      for (const m of [b.lightmap?.[lod], b.sunmap?.[lod]]) if (m && !existsSync(join(dir, m))) fail(m, 'absent')
      console.log(epoch, f, `${(g.size / 1e6).toFixed(1)} Mo, ${Math.round(tris)} triangles, ${names.size} nœuds, bâtiments ${[...seen].filter(Boolean).length}/${(b.buildings?.length ?? 1) - 1}`)
    }
  }
console.log(bad ? `${bad} erreurs` : 'Conforme au contrat.')
process.exit(bad ? 1 : 0)
