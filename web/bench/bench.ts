// Banc d'essai : la même scène avec WebGLRenderer, WebGPURenderer (WebGPU) et WebGPURenderer forcé en WebGL 2.
// Sans carte graphique, seuls comptent le temps processeur de render(), l'initialisation et la robustesse.
//   bench/?r=webgl | webgpu | webgpu-gl & n=600 (objets) & m=37 (matières)
import * as THREE from 'three'

const q = new URLSearchParams(location.search)
const kind = q.get('r') ?? 'webgl', N = Number(q.get('n') ?? 600), M = Number(q.get('m') ?? 37)
const W = 480, H = 270
const out: Record<string, unknown> = { kind, N, M }
;(window as unknown as { bench: unknown }).bench = out

try {
  const t0 = performance.now()
  const gpu = kind !== 'webgl' ? await import('three/webgpu') : null
  out.importMs = performance.now() - t0
  const t1 = performance.now()
  const renderer = gpu ? new gpu.WebGPURenderer({ antialias: true, forceWebGL: kind === 'webgpu-gl' }) : new THREE.WebGLRenderer({ antialias: true })
  if (gpu) await (renderer as InstanceType<typeof gpu.WebGPURenderer>).init()
  renderer.setSize(W, H)
  document.body.append(renderer.domElement)
  out.initMs = performance.now() - t1
  out.backend = gpu ? ((renderer as unknown as { backend: { isWebGPUBackend?: boolean } }).backend.isWebGPUBackend ? 'WebGPU' : 'WebGL 2') : 'WebGL 2'

  const T = (gpu ?? THREE) as unknown as typeof THREE
  const scene = new T.Scene()
  const camera = new T.PerspectiveCamera(60, W / H, 0.1, 500)
  camera.position.set(0, 60, 110)
  camera.lookAt(0, 0, 0)
  const sun = new T.DirectionalLight(0xffffff, 3)
  sun.position.set(40, 80, 30)
  scene.add(sun, new T.HemisphereLight(0xaabbff, 0x554433, 1))
  // Textures et géométries distinctes, comme les îlots réels.
  const tex = Array.from({ length: M }, (_, i) => {
    const d = new Uint8Array(64 * 64 * 4)
    for (let k = 0; k < d.length; k++) d[k] = k % 4 === 3 ? 255 : 90 + ((k * (i + 3)) % 130)
    const t = new T.DataTexture(d, 64, 64)
    t.needsUpdate = true
    return t
  })
  const mats = tex.map((map, i) => new T.MeshStandardMaterial({ map, roughness: 0.3 + (i % 7) / 10, metalness: i % 5 === 0 ? 1 : 0 }))
  const side = Math.ceil(Math.sqrt(N))
  for (let i = 0; i < N; i++) {
    const m = new T.Mesh(new T.BoxGeometry(2, 2 + (i % 5), 2, 4, 4, 4), mats[i % M])
    m.position.set(((i % side) - side / 2) * 4, 0, (Math.floor(i / side) - side / 2) * 4)
    scene.add(m)
  }
  const t2 = performance.now()
  if (gpu) await (renderer as InstanceType<typeof gpu.WebGPURenderer>).compileAsync(scene as never, camera as never)
  else await (renderer as THREE.WebGLRenderer).compileAsync(scene, camera)
  renderer.render(scene as never, camera as never)
  out.firstMs = performance.now() - t2

  const frames: number[] = []
  for (let f = 0; f < 40; f++) {
    camera.position.x = Math.sin(f / 10) * 20
    camera.updateMatrixWorld()
    const a = performance.now()
    renderer.render(scene as never, camera as never)
    frames.push(performance.now() - a)
    await new Promise(requestAnimationFrame)
  }
  frames.sort((a, b) => a - b)
  out.cpuMedian = frames[20]
  out.cpuP90 = frames[36]
  out.ok = true
} catch (e) {
  out.error = String(e).slice(0, 400)
}
out.done = true
