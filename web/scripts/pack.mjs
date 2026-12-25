// Compresse en meshopt les GLB du bloc d'essai, sans perte sur COLOR_0 et COLOR_1, UV en mètres.
// Les vrais modèles passent par gltfpack (pipeline/glb.py).
import { MeshoptEncoder } from 'meshoptimizer'

const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }
const TYPED = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }

export function readGlb(buf) {
  const v = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const n = v.getUint32(12, true)
  const json = JSON.parse(new TextDecoder().decode(buf.subarray(20, 20 + n)))
  const bin = buf.subarray(20 + n + 8, 20 + n + 8 + v.getUint32(20 + n, true))
  return { json, bin }
}

function values(json, bin, i) {
  const a = json.accessors[i], bv = json.bufferViews[a.bufferView], T = TYPED[a.componentType], c = SIZE[a.type]
  const stride = bv.byteStride ?? T.BYTES_PER_ELEMENT * c
  const out = new T(a.count * c)
  const start = bin.byteOffset + (bv.byteOffset ?? 0) + (a.byteOffset ?? 0)
  const view = new DataView(bin.buffer)
  const get = { 5120: 'getInt8', 5121: 'getUint8', 5122: 'getInt16', 5123: 'getUint16', 5125: 'getUint32', 5126: 'getFloat32' }[a.componentType]
  for (let k = 0; k < a.count; k++) for (let j = 0; j < c; j++) out[k * c + j] = view[get](start + k * stride + j * T.BYTES_PER_ELEMENT, true)
  return { data: out, comps: c, accessor: a }
}

/** meshes : [{ name, attributes: { POSITION: {data, comps, type, normalized, ...} }, index }] -> GLB compressé. */
export async function pack(input) {
  await MeshoptEncoder.ready
  const { json, bin } = readGlb(input)
  const chunks = [], views = [], accessors = [], nodes = [], meshes = []
  let offset = 0
  const push = (bytes, raw) => {
    const pad = (4 - (offset % 4)) % 4
    if (pad) chunks.push(new Uint8Array(pad)), (offset += pad)
    views.push({ buffer: 1, byteOffset: raw.fallback, byteLength: raw.count * raw.byteStride, ...(raw.mode === 'ATTRIBUTES' ? { byteStride: raw.byteStride, target: 34962 } : { target: 34963 }),
      extensions: { EXT_meshopt_compression: { buffer: 0, byteOffset: offset, byteLength: bytes.length, byteStride: raw.byteStride, count: raw.count, mode: raw.mode, ...(raw.filter ? { filter: raw.filter } : {}) } } })
    chunks.push(bytes)
    offset += bytes.length
    return views.length - 1
  }
  let fallback = 0
  const attribute = (typed, comps, count, stride, type, normalized, extra = {}, filter) => {
    const src = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength)
    const enc = MeshoptEncoder.encodeGltfBuffer(src, count, stride, 'ATTRIBUTES')
    const view = push(enc, { fallback, count, byteStride: stride, mode: 'ATTRIBUTES', filter })
    fallback += count * stride
    accessors.push({ bufferView: view, componentType: type, count, type: ['', 'SCALAR', 'VEC2', 'VEC3', 'VEC4'][comps], ...(normalized ? { normalized: true } : {}), ...extra })
    return accessors.length - 1
  }
  for (const node of json.nodes) {
    if (node.mesh === undefined) continue
    for (const prim of json.meshes[node.mesh].primitives) {
      const at = Object.fromEntries(Object.entries(prim.attributes).map(([k, i]) => [k, values(json, bin, i)]))
      const n = at.POSITION.accessor.count
      let idx = prim.indices !== undefined ? new Uint32Array(values(json, bin, prim.indices).data) : Uint32Array.from({ length: n }, (_, i) => i)
      const [remap, unique] = MeshoptEncoder.reorderMesh(idx, true, true)
      const order = (d, c, pad = c) => {
        const o = new d.constructor(unique * pad)
        for (let i = 0; i < n; i++) if (remap[i] !== 0xffffffff) for (let j = 0; j < c; j++) o[remap[i] * pad + j] = d[i * c + j]
        return o
      }
      // Positions sur 16 bits dans la boîte du nœud.
      const P = order(at.POSITION.data, 3)
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
      for (let i = 0; i < P.length; i++) (lo[i % 3] = Math.min(lo[i % 3], P[i])), (hi[i % 3] = Math.max(hi[i % 3], P[i]))
      const scale = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6) / 65535
      const q = new Uint16Array(unique * 4)
      const mx = [0, 0, 0]
      for (let i = 0; i < unique; i++) for (let j = 0; j < 3; j++) (q[i * 4 + j] = Math.round((P[i * 3 + j] - lo[j]) / scale)), (mx[j] = Math.max(mx[j], q[i * 4 + j]))
      const out = { POSITION: attribute(q, 3, unique, 8, 5123, false, { min: [0, 0, 0], max: mx }) }
      for (const [k, v] of Object.entries(at)) {
        if (k === 'POSITION') continue
        const { data, comps, accessor } = v
        if (k === 'TEXCOORD_0' && data instanceof Float32Array) {
          // Mètres : 19 bits gardent le demi-millimètre jusqu'à 128 m de l'origine.
          const f = MeshoptEncoder.encodeFilterExp(order(data, 2), unique, 8, 19)
          out[k] = attribute(f, 2, unique, 8, 5126, false, {}, 'EXPONENTIAL')
          continue
        }
        const bytes = data.BYTES_PER_ELEMENT
        const pad = Math.ceil((comps * bytes) / 4) * (4 / bytes)
        out[k] = attribute(order(data, comps, pad), comps, unique, pad * bytes, accessor.componentType, accessor.normalized)
      }
      const enc = MeshoptEncoder.encodeGltfBuffer(new Uint8Array(idx.buffer), idx.length, 4, 'TRIANGLES')
      const iv = push(enc, { fallback, count: idx.length, byteStride: 4, mode: 'TRIANGLES' })
      fallback += idx.length * 4
      accessors.push({ bufferView: iv, componentType: 5125, count: idx.length, type: 'SCALAR' })
      meshes.push({ name: node.name, primitives: [{ attributes: out, indices: accessors.length - 1, ...(prim.material !== undefined ? { material: prim.material } : {}) }] })
      nodes.push({ name: node.name, mesh: meshes.length - 1, translation: lo, scale: [scale, scale, scale] })
    }
  }
  const g = {
    asset: { version: '2.0', generator: 'krutenau-3d pack' }, scene: 0, scenes: [{ nodes: nodes.map((_, i) => i) }], nodes, meshes, accessors, bufferViews: views,
    buffers: [{ byteLength: offset }, { byteLength: fallback, extensions: { EXT_meshopt_compression: { fallback: true } } }],
    extensionsUsed: ['KHR_mesh_quantization', 'EXT_meshopt_compression'], extensionsRequired: ['KHR_mesh_quantization', 'EXT_meshopt_compression'],
    ...(json.materials ? { materials: json.materials } : {}), ...(json.extras ? { extras: json.extras } : {}),
  }
  return writeGlb(g, Buffer.concat(chunks))
}

export function writeGlb(json, bin) {
  let j = Buffer.from(JSON.stringify(json))
  j = Buffer.concat([j, Buffer.alloc((4 - (j.length % 4)) % 4, 32)])
  const b = Buffer.concat([bin, Buffer.alloc((4 - (bin.length % 4)) % 4)])
  const h = Buffer.alloc(20), h2 = Buffer.alloc(8)
  h.writeUInt32LE(0x46546c67, 0), h.writeUInt32LE(2, 4), h.writeUInt32LE(28 + j.length + b.length, 8), h.writeUInt32LE(j.length, 12), h.writeUInt32LE(0x4e4f534a, 16)
  h2.writeUInt32LE(b.length, 0), h2.writeUInt32LE(0x004e4942, 4)
  return Buffer.concat([h, j, h2, b])
}
