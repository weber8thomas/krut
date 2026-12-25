// Chargement d'un niveau de détail : GLB, lightmaps, géométrie fusionnée pour les ombres et les collisions.
import * as THREE from 'three'
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { MeshBVH } from 'three-mesh-bvh'
import { GenerateMeshBVHWorker } from 'three-mesh-bvh/worker'
import type { Backend, Stage } from './gl/backend'
import type { BlockUniforms } from './gl/surface'
import type { BlockMeta, ByLevel } from './types'

/** Nature d'une surface pour la marche. */
export const enum Solid {
  Other = 0,
  Ground = 1,
  Water = 2,
}

export interface Level {
  lod: number
  group: THREE.Group
  casters: THREE.Object3D[]
  /** Triangles pleins fusionnés, repère du site. Attributs : position, bati, kind. */
  solid: THREE.BufferGeometry
  bvh: MeshBVH | null
  bvhPending: Promise<void> | null
  uniforms: BlockUniforms
  water: THREE.Box3 | null
  triangles: number
  dispose(): void
}

const GROUND = /^(pave_|dalle_|bordure_|asphalte|terre|herbe|gravier)/
const SKIP_SOLID = /^(feuillage|tissu)$/

export const levelFile = (v: ByLevel | string | undefined, i: number): string | null =>
  v === undefined ? null : typeof v === 'string' ? v : ((v as Record<string, string | null>)[i] ?? null)

export class Loader {
  private gltf = new GLTFLoader()
  private worker: GenerateMeshBVHWorker | null = null
  private queue: Promise<void> = Promise.resolve()

  constructor(
    private backend: Backend,
    readonly base: string,
  ) {
    this.gltf.setMeshoptDecoder(MeshoptDecoder)
  }

  async load(meta: BlockMeta, lod: number, stage: Stage, bati: THREE.Texture, signal: AbortSignal): Promise<Level> {
    const file = levelFile(meta.lod, lod)
    if (!file) throw new Error(`${meta.id} : pas de niveau ${lod}`)
    const low = this.backend.tier === 'low'
    const lm = levelFile(meta.lightmap, lod)
    const sun = low ? levelFile(meta.sunmap, lod) : null
    const [buf, light, sunTex] = await Promise.all([
      fetch(this.base + file, { signal }).then((r) => {
        if (!r.ok) throw new Error(`${file} : ${r.status}`)
        return r.arrayBuffer()
      }),
      lm ? this.backend.library.image(this.base + lm, true, false) : null,
      sun ? this.backend.library.image(this.base + sun, true, false) : null,
    ])
    signal.throwIfAborted()
    const gltf = await this.gltf.parseAsync(buf, '')
    const uniforms: BlockUniforms = {
      tLight: { value: light },
      tSun: { value: sunTex },
      uLightScale: { value: meta.lightmapScale ?? 4 },
      uHasSun: { value: 0 },
      tBati: { value: bati },
      uFade: { value: 1 },
    }
    return this.assemble(gltf.scene, lod, stage, uniforms, low)
  }

  private assemble(root: THREE.Object3D, lod: number, stage: Stage, uniforms: BlockUniforms, low: boolean): Level {
    root.updateMatrixWorld(true)
    const group = new THREE.Group()
    group.matrixAutoUpdate = false
    const casters: THREE.Object3D[] = []
    const parts: { g: THREE.BufferGeometry; m: THREE.Matrix4; kind: Solid }[] = []
    const mats: THREE.Material[] = []
    let water: THREE.Box3 | null = null
    let triangles = 0
    const meshes: THREE.Mesh[] = []
    root.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh))
    for (const mesh of meshes) {
      // Le nom est porté par le nœud, ou par son parent si l'optimiseur a ajouté un étage.
      let node: THREE.Object3D | null = mesh
      while (node && (!node.name || /^mesh_\d+$/.test(node.name))) node = node.parent // « mesh_0 » : nom inventé par GLTFLoader
      const src = (node?.userData.name as string) ?? node?.name ?? ''
      const [, name, v] = /^(.*?)(__v)?(?:_\d+)?$/.exec(src) ?? [, src, undefined]
      const g = mesh.geometry
      const n = g.attributes.position.count
      // L'alpha de COLOR_0 porte l'indice du bâtiment, jamais une opacité : la matière ne lit pas la couleur de three.js.
      // Absent (l'optimiseur retire un blanc uni) ou sans alpha : indice 0, aucun bâtiment.
      if (g.attributes.color?.itemSize !== 4) g.setAttribute('color', padColor(g.attributes.color, n))
      const lightmapped = !v && !!g.attributes.uv1 && !!uniforms.tLight.value
      // Sans lumière précalculée : ambiance moyenne, sans soleil.
      if (!lightmapped && !g.attributes.color_1) g.setAttribute('color_1', new THREE.BufferAttribute(new Uint8Array(n * 4).fill(98), 4, true))
      const def = this.backend.library.get(name!)
      // Soleil précalculé : par lightmap, ou dans la quatrième composante de la lumière par sommet.
      const baked = low && (lightmapped ? !!uniforms.tSun.value : g.attributes.color_1.itemSize === 4 && !!g.attributes.color_1.normalized)
      const mat = this.backend.surface(name!, stage, baked ? { ...uniforms, uHasSun: { value: 1 } } : uniforms, lightmapped)
      mats.push(mat)
      mesh.material = mat
      const m = mesh.matrixWorld.clone()
      const out = new THREE.Mesh(g, mat)
      out.matrixAutoUpdate = false
      out.matrix.copy(m)
      out.name = name!
      g.computeBoundingBox()
      g.computeBoundingSphere()
      if (def.kind === 'water') {
        out.layers.set(1) // hors du miroir et de la sonde : l'eau ne se reflète pas elle-même
        const b = g.boundingBox!.clone().applyMatrix4(m)
        water = water ? water.union(b) : b
      }
      group.add(out)
      triangles += (g.index?.count ?? n) / 3
      if (!SKIP_SOLID.test(name!)) parts.push({ g, m, kind: def.kind === 'water' ? Solid.Water : GROUND.test(name!) ? Solid.Ground : Solid.Other })
      else {
        const c = new THREE.Mesh(g, this.backend.caster(name!))
        c.matrixAutoUpdate = false
        c.matrix.copy(m)
        casters.push(c)
        mats.push(c.material as THREE.Material)
      }
    }
    const solid = merge(parts)
    const sc = new THREE.Mesh(solid, this.backend.caster())
    sc.matrixAutoUpdate = false
    casters.push(sc)
    group.updateMatrixWorld(true)
    for (const c of casters) c.updateMatrixWorld(true)
    return {
      lod, group, casters, solid, bvh: null, bvhPending: null, uniforms, water, triangles,
      dispose() {
        for (const o of group.children) (o as THREE.Mesh).geometry.dispose()
        for (const m of mats) m.dispose()
        solid.dispose()
        uniforms.tLight.value?.dispose()
        uniforms.tSun.value?.dispose()
      },
    }
  }

  /** Arbre de recherche, construit hors du fil principal. */
  buildBVH(l: Level): Promise<void> {
    if (l.bvh) return Promise.resolve()
    return (l.bvhPending ??= this.queue = this.queue.then(async () => {
      if (l.bvh) return
      try {
        this.worker ??= new GenerateMeshBVHWorker()
        l.bvh = await this.worker.generate(l.solid)
      } catch {
        l.bvh = new MeshBVH(l.solid)
      }
    }))
  }
}

function padColor(src: THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined, n: number) {
  const d = new Uint8Array(n * 4)
  for (let i = 0; i < n; i++) {
    d[i * 4] = src ? src.getX(i) * 255 : 255
    d[i * 4 + 1] = src ? src.getY(i) * 255 : 255
    d[i * 4 + 2] = src ? src.getZ(i) * 255 : 255
  }
  return new THREE.BufferAttribute(d, 4, true)
}

function merge(parts: { g: THREE.BufferGeometry; m: THREE.Matrix4; kind: Solid }[]): THREE.BufferGeometry {
  let nv = 0, ni = 0
  for (const p of parts) {
    nv += p.g.attributes.position.count
    ni += p.g.index ? p.g.index.count : p.g.attributes.position.count
  }
  const pos = new Float32Array(nv * 3), bati = new Uint16Array(nv), kind = new Uint8Array(nv), idx = new Uint32Array(ni)
  const v = new THREE.Vector3()
  let o = 0, k = 0
  for (const { g, m, kind: kd } of parts) {
    const p = g.attributes.position, b = g.attributes.color, n = p.count
    for (let i = 0; i < n; i++) {
      v.fromBufferAttribute(p, i).applyMatrix4(m)
      pos[(o + i) * 3] = v.x
      pos[(o + i) * 3 + 1] = v.y
      pos[(o + i) * 3 + 2] = v.z
      bati[o + i] = Math.round(b.getW(i) * 255)
      kind[o + i] = kd
    }
    if (g.index) for (let i = 0; i < g.index.count; i++) idx[k++] = o + g.index.getX(i)
    else for (let i = 0; i < n; i++) idx[k++] = o + i
    o += n
  }
  const out = new THREE.BufferGeometry()
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  out.setAttribute('bati', new THREE.BufferAttribute(bati, 1))
  out.setAttribute('kind', new THREE.BufferAttribute(kind, 1))
  out.setIndex(new THREE.BufferAttribute(idx, 1))
  out.computeBoundingBox()
  out.computeBoundingSphere()
  return out
}
