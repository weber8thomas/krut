// État partageable dans l'adresse : époque, caméra, bâtiment, langue, lecture.
import type { Pose, AirState } from './engine/camera/rig'

export interface UrlState {
  e?: string
  c?: string
  v?: string
  b?: string
  l?: string
  h?: string
  p?: string
  m?: string
}

export function readUrl(): UrlState & { get(k: string): string | null } {
  const q = new URLSearchParams(location.search)
  const o: Record<string, unknown> = { get: (k: string) => q.get(k) }
  for (const [k, v] of q) if (k !== 'get') o[k] = v
  return o as unknown as UrlState & { get(k: string): string | null }
}

const n = (v: number, d = 1) => Number(v.toFixed(d)).toString()
const mod = (a: number) => ((a % 360) + 360) % 360

export const encodeAir = (s: AirState) => ['a', n(s.x, 0), n(-s.z, 0), n(s.dist, 0), n(mod(s.az), 0), n(s.pitch, 0)].join('_')
export const encodeWalk = (p: Pose, eye: number) => ['r', n(p.x), n(-p.z), n(p.y - eye), n(mod(p.az)), n(p.pitch)].join('_')

/** Vue lue dans l'adresse : aérienne ou dans la rue. */
export function decodeView(v: string | undefined): { air: AirState } | { walk: { x: number; y: number; z: number; az: number; pitch: number } } | null {
  if (!v) return null
  const [k, ...rest] = v.split('_')
  const a = rest.map(Number)
  if (a.length !== 5 || a.some((x) => !Number.isFinite(x))) return null
  if (k === 'a') return { air: { x: a[0], z: -a[1], dist: a[2], az: a[3], pitch: a[4] } }
  if (k === 'r') return { walk: { x: a[0], z: -a[1], y: a[2], az: a[3], pitch: a[4] } }
  return null
}

let wanted = ''
let timer = 0
/** Appelée à chaque image : n'écrit qu'au changement, et pas plus d'une fois par demi-seconde. */
export function writeUrl(state: UrlState) {
  const q = new URLSearchParams(location.search)
  for (const k of ['e', 'c', 'v', 'b', 'l', 'h', 'p', 'm'] as const) {
    const v = state[k]
    if (v) q.set(k, v)
    else q.delete(k)
  }
  const s = '?' + q.toString()
  if (s === wanted) return
  wanted = s
  timer ||= window.setTimeout(() => {
    timer = 0
    if (location.search !== wanted) history.replaceState(null, '', wanted + location.hash)
  }, 500)
}
