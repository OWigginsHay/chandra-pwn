// Image processing for Chandra count cubes: rates, smoothing, scaling, colour maps.

import { estimateFlow, flowArrows, steadyFlow, tween, type Flow } from './motion'

export type Band = 'all' | 'soft' | 'medium' | 'hard' | 'rgb'
export type Stretch = 'linear' | 'sqrt' | 'log' | 'asinh'
export type Mode = 'frame' | 'diffMean' | 'diffPrev'
export type CmapName = 'inferno' | 'viridis' | 'gold' | 'ice' | 'gray'
/** How to draw times between two observations: hold the earlier one, cross-fade, or follow the motion. */
export type Tween = 'cut' | 'fade' | 'motion'
export type { Flow } from './motion'

export interface FrameMeta {
  obsid: number
  date: string
  mjd: number
  year: number
  livetime: number
  frametime: number
  counts: number[]
  shift_arcsec: number[]
  file: string
  exposure_file?: string
  align_shift_px?: [number, number]
  align_correlation?: number
  align_reliable?: boolean
}

export interface Frame extends FrameMeta {
  data: Uint16Array // band, row, col; row 0 = south
  exp?: Uint16Array // exposure fraction x 65535, row 0 = south (geometric exposure map)
}

export interface Dataset {
  id: string
  title: string
  target: string
  ra_hms?: string
  dec_dms?: string
  size_arcmin?: number
  align?: string
  ra?: number
  dec?: number
  distance_pc?: number
  registered?: { when: string; median_shift_arcsec: number; max_shift_arcsec: number; poor_match?: number }
  size: number
  pixel_arcsec: number
  bands: string[]
  frames: Frame[]
}

export interface Settings {
  band: Band
  mode: Mode
  stretch: Stretch
  cmap: CmapName
  smooth: number // gaussian sigma, pixels
  window: number // neighbouring frames blended on each side
  black: number // percentile of the all-epoch mean image
  white: number // percentile of the all-epoch mean image
  diffGain: number
  expCorr: boolean // divide by the exposure map (when the set has one)
  aligned: boolean // apply measured frame-to-frame offsets (when the set has them)
  strength: number // how hard the asinh / log stretch lifts faint pixels (1 = default)
}

export const DEFAULT_SETTINGS: Settings = {
  band: 'all',
  mode: 'frame',
  stretch: 'asinh',
  cmap: 'gold',
  smooth: 1.5,
  window: 0,
  black: 20,
  white: 99.8,
  diffGain: 1,
  expCorr: true,
  aligned: true,
  strength: 1,
}

/** Positive modulo: wrap(-1, 23) = 22, so a frame index is always valid. */
export function wrap(x: number, n: number): number {
  return ((x % n) + n) % n
}

/**
 * dst += k * src shifted by (sx, sy) pixels (content moves +sx columns, +sy rows), bilinear.
 * Pixels shifted in from outside the image get 0.
 */
function addShifted(dst: Float32Array | Float64Array, src: Uint16Array, off: number, n: number, sx: number, sy: number, k: number) {
  const ix = Math.floor(sx), iy = Math.floor(sy)
  const fx = sx - ix, fy = sy - iy
  const w00 = (1 - fx) * (1 - fy) * k, w10 = fx * (1 - fy) * k, w01 = (1 - fx) * fy * k, w11 = fx * fy * k
  // output (r, c) samples source (r - sy, c - sx): rows r-iy and r-iy-1, cols c-ix and c-ix-1
  for (let r = 0; r < n; r++) {
    const r0 = r - iy, r1 = r0 - 1
    const ok0 = r0 >= 0 && r0 < n, ok1 = r1 >= 0 && r1 < n
    if (!ok0 && !ok1) continue
    const o = r * n
    const b0 = off + r0 * n, b1 = off + r1 * n
    for (let c = 0; c < n; c++) {
      const c0 = c - ix, c1 = c0 - 1
      const okc0 = c0 >= 0 && c0 < n, okc1 = c1 >= 0 && c1 < n
      let v = 0
      if (ok0) { if (okc0) v += w00 * src[b0 + c0]; if (okc1) v += w10 * src[b0 + c1] }
      if (ok1) { if (okc0) v += w01 * src[b1 + c0]; if (okc1) v += w11 * src[b1 + c1] }
      dst[o + c] += v
    }
  }
}

// ---------- frame transforms (box alignment) ----------

/** Frame -> stack mapping about the grid centre C = n/2: q - C = M (p - C) + t, with M = [a b; c d].
 *  p, q are continuous grid coordinates, rows from the south edge. A pure shift (sx, sy) is M = I, t = (sx, sy). */
export interface Affine { a: number; b: number; c: number; d: number; tx: number; ty: number }
export type BoxModel = 'shift' | 'similarity' | 'affine'
export interface BoxFit { m: Affine | null; model: BoxModel | 'none'; used: number; rms: number }
export interface BoxAlign { model: BoxModel; when: string; fits: BoxFit[]; refs: { id: string; x: number; y: number }[] }

/** How much each frame blurs the stack, measured in the reference boxes. */
export interface FrameScore {
  blur: number // spread of the boxes' photons relative to each box's sharpest frames (1 = as sharp as the best quarter)
  mis: number // rms distance of the box centres from their stack positions, px
  photons: number // net photons in the boxes
  harm: number // (spread^2 + misalignment^2) relative to the photon-weighted average: > 1 widens the stack
  boxes: number // boxes measured
}
export interface FrameQuality {
  frames: FrameScore[]
  N: number[][] // [frame][box] net photons (0 if not measured)
  V: number[][] // [frame][box] spread^2 + misalignment^2, px^2
}

/** Predicted rms radius of point sources in the stack (px, averaged over boxes) for the frames kept. */
export function predictWidth(q: FrameQuality, keep: boolean[]): number {
  const B = q.N[0]?.length ?? 0
  let sum = 0, nb = 0
  for (let i = 0; i < B; i++) {
    let sn = 0, sv = 0
    q.N.forEach((row, f) => { if (keep[f] && row[i] > 0) { sn += row[i]; sv += row[i] * q.V[f][i] } })
    if (sn > 0) { sum += Math.sqrt(sv / sn); nb++ }
  }
  return nb ? sum / nb : NaN
}

export function applyAffine(m: Affine, x: number, y: number, C: number): [number, number] {
  const X = x - C, Y = y - C
  return [C + m.a * X + m.b * Y + m.tx, C + m.c * X + m.d * Y + m.ty]
}

export function invertAffine(m: Affine, x: number, y: number, C: number): [number, number] {
  const det = m.a * m.d - m.b * m.c
  const X = x - C - m.tx, Y = y - C - m.ty
  return [C + (m.d * X - m.b * Y) / det, C + (-m.c * X + m.a * Y) / det]
}

/** Rotation (degrees), mean scale, and stretch (ratio of the two axis scales) of a transform. */
export function affineParts(m: Affine) {
  const rot = (Math.atan2(m.c - m.b, m.a + m.d) * 180) / Math.PI
  const scale = Math.sqrt(Math.abs(m.a * m.d - m.b * m.c))
  // singular values of M
  const p = m.a * m.a + m.b * m.b + m.c * m.c + m.d * m.d, q = m.a * m.d - m.b * m.c
  const r = Math.sqrt(Math.max(0, p * p / 4 - q * q))
  const s1 = Math.sqrt(p / 2 + r), s2 = Math.sqrt(Math.max(0, p / 2 - r))
  return { rot, scale, stretch: s2 > 0 ? s1 / s2 : Infinity, s1, s2 }
}

/**
 * dst += k * src mapped through m (output pixel q samples source pixel M^-1 (q - C - t) + C), bilinear.
 * offs: band offsets summed together. conserve: divide by |det M| so total counts are kept.
 */
function addAffine(dst: Float64Array, src: Uint16Array, offs: number[], n: number, m: Affine, k: number, conserve: boolean) {
  const C = n / 2
  const det = m.a * m.d - m.b * m.c
  const ia = m.d / det, ib = -m.b / det, ic = -m.c / det, id = m.a / det
  const kk = conserve ? k / Math.abs(det) : k
  for (let r = 0; r < n; r++) {
    const Y = r + 0.5 - C - m.ty
    for (let c = 0; c < n; c++) {
      const X = c + 0.5 - C - m.tx
      // source position in index units (pixel i spans [i, i+1], centre i + 0.5)
      const px = ia * X + ib * Y + C - 0.5, py = ic * X + id * Y + C - 0.5
      const x0 = Math.floor(px), y0 = Math.floor(py)
      if (x0 < -1 || y0 < -1 || x0 >= n || y0 >= n) continue
      const fx = px - x0, fy = py - y0
      let v = 0
      for (let j = 0; j < 2; j++) {
        const yy = y0 + j
        if (yy < 0 || yy >= n) continue
        const wy = j ? fy : 1 - fy
        for (let i = 0; i < 2; i++) {
          const xx = x0 + i
          if (xx < 0 || xx >= n) continue
          const w = wy * (i ? fx : 1 - fx)
          if (w === 0) continue
          const q = yy * n + xx
          for (const o of offs) v += w * src[o + q]
        }
      }
      dst[r * n + c] += v * kk
    }
  }
}

interface Centroid { x: number; y: number; sig: number; net: number; r2: number /* mean squared radius, px^2 */ }

/**
 * Background-subtracted centroid of all photons in a box, re-centring the box until it settles.
 * Returns null if the box is off the edge, less than 90% exposed, has under 10 net photons,
 * or wanders more than a box width from the starting guess.
 */
function boxCentroid(fr: Frame, n: number, gx: number, gy: number, w: number, h: number): Centroid | null {
  const nn = n * n
  const tot = (p: number) => fr.data[p] + fr.data[nn + p] + fr.data[2 * nn + p]
  const ef = (p: number) => (fr.exp ? fr.exp[p] / 65535 : 1)
  let x = gx, y = gy
  let res: Centroid | null = null
  for (let it = 0; it < 12; it++) {
    const c0 = Math.round(x - w / 2), c1 = Math.round(x + w / 2) - 1
    const r0 = Math.round(y - h / 2), r1 = Math.round(y + h / 2) - 1
    if (c0 < 2 || r0 < 2 || c1 > n - 3 || r1 > n - 3) return null
    // Background: mean counts per well-exposed pixel in a 2-pixel ring round the box.
    let bs = 0, bn = 0
    for (let r = r0 - 2; r <= r1 + 2; r++) {
      for (let c = c0 - 2; c <= c1 + 2; c++) {
        if (r >= r0 && r <= r1 && c >= c0 && c <= c1) continue
        const p = r * n + c
        if (ef(p) > 0.5) { bs += tot(p) / ef(p); bn++ }
      }
    }
    const bkg = bn ? bs / bn : 0
    let S = 0, Sx = 0, Sy = 0, Sxx = 0, Syy = 0, cov = 0, np = 0
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const p = r * n + c
        const e = ef(p)
        cov += e; np++
        const wgt = Math.max(0, tot(p) - bkg * e)
        const cx = c + 0.5, cy = r + 0.5
        S += wgt; Sx += wgt * cx; Sy += wgt * cy; Sxx += wgt * cx * cx; Syy += wgt * cy * cy
      }
    }
    if (cov / np < 0.9 || S < 10) return null
    const nx = Sx / S, ny = Sy / S
    const v = Math.max(0.05, (Sxx / S - nx * nx + Syy / S - ny * ny) / 2) // per-axis variance of the photon spread
    // Spread about the centroid with signed (unclamped) net weights, so background noise doesn't inflate it.
    let U = 0, Ur = 0
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const p = r * n + c
        const u = tot(p) - bkg * ef(p)
        const dx = c + 0.5 - nx, dy = r + 0.5 - ny
        U += u; Ur += u * (dx * dx + dy * dy)
      }
    }
    const r2 = U > 0 ? Math.max(0.02, Ur / U) : 2 * v
    res = { x: nx, y: ny, sig: Math.max(0.005, Math.sqrt(v / S)), net: S, r2 }
    if (Math.hypot(nx - x, ny - y) < 0.002) break
    x = nx; y = ny
    if (Math.hypot(x - gx, y - gy) > Math.max(w, h)) return null
  }
  return res
}

const SYS_PX = 0.05 // floor on each centroid's error (PSF shape, pile-up), so one bright source can't dominate
const MAX_ROT_DEG = 1 // larger fitted rotations or scale changes are treated as noise, not real
const MAX_SCALE = 0.03
const NPAR: Record<BoxModel, number> = { shift: 2, similarity: 4, affine: 6 }
const MODELS: BoxModel[] = ['shift', 'similarity', 'affine']
// Points needed in a frame: rotation/scale and stretch need one more than the bare minimum, so noise isn't fitted exactly.
const MINPTS: Record<BoxModel, number> = { shift: 1, similarity: 3, affine: 4 }

/** Solve the k x k system N x = b by Gaussian elimination with partial pivoting. */
function solve(N: number[][], b: number[]): number[] | null {
  const k = b.length
  const A = N.map((row, i) => [...row, b[i]])
  const scale = Math.max(...N.map((r, i) => Math.abs(r[i]))) || 1
  for (let col = 0; col < k; col++) {
    let piv = col
    for (let r = col + 1; r < k; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r
    if (Math.abs(A[piv][col]) < 1e-12 * scale) return null
    ;[A[col], A[piv]] = [A[piv], A[col]]
    for (let r = 0; r < k; r++) {
      if (r === col) continue
      const f = A[r][col] / A[col][col]
      for (let c = col; c <= k; c++) A[r][c] -= f * A[col][c]
    }
  }
  return A.map((row, i) => row[k] / row[i])
}

/** Weighted least-squares fit of q = M p + t (p, q already relative to the grid centre). */
function fitModel(P: number[][], Q: number[][], W: number[], model: BoxModel): Affine | null {
  const k = NPAR[model]
  const N = Array.from({ length: k }, () => new Array(k).fill(0)), b = new Array(k).fill(0)
  const add = (row: number[], y: number, w: number) => {
    for (let i = 0; i < k; i++) { b[i] += w * row[i] * y; for (let j = 0; j < k; j++) N[i][j] += w * row[i] * row[j] }
  }
  P.forEach(([px, py], i) => {
    const [qx, qy] = Q[i], w = W[i]
    if (model === 'shift') { add([1, 0], qx - px, w); add([0, 1], qy - py, w) }
    else if (model === 'similarity') { add([px, -py, 1, 0], qx, w); add([py, px, 0, 1], qy, w) }
    else { add([px, py, 1, 0, 0, 0], qx, w); add([0, 0, 0, px, py, 1], qy, w) }
  })
  const x = solve(N, b)
  if (!x || x.some((v) => !Number.isFinite(v))) return null
  if (model === 'shift') return { a: 1, b: 0, c: 0, d: 1, tx: x[0], ty: x[1] }
  if (model === 'similarity') return { a: x[0], b: -x[1], c: x[1], d: x[0], tx: x[2], ty: x[3] }
  return { a: x[0], b: x[1], c: x[3], d: x[4], tx: x[2], ty: x[5] }
}

function plausible(m: Affine): boolean {
  const { rot, s1, s2 } = affineParts(m)
  return Math.abs(rot) <= MAX_ROT_DEG && Math.abs(s1 - 1) <= MAX_SCALE && Math.abs(s2 - 1) <= MAX_SCALE
}

function residuals(m: Affine, P: number[][], Q: number[][]): number[] {
  return P.map(([px, py], i) => Math.hypot(Q[i][0] - (m.a * px + m.b * py + m.tx), Q[i][1] - (m.c * px + m.d * py + m.ty)))
}

/**
 * Fit one frame. Drops the worst box while it is more than 5 sigma off (a source that moved or flared
 * into a different shape), then picks the most detailed model the data supports: a model with more
 * parameters must lower chi-squared by more than 2 per extra parameter (Akaike's rule).
 */
function fitFrame(P0: number[][], Q0: number[][], W0: number[], want: BoxModel): BoxFit {
  let P = P0, Q = Q0, W = W0
  const allowed = MODELS.slice(0, MODELS.indexOf(want) + 1)
  for (;;) {
    const rej = [...allowed].reverse().find((m) => P.length > MINPTS[m]) // needs a spare point to judge
    if (!rej) break
    const m = fitModel(P, Q, W, rej)
    if (!m) break
    const z = residuals(m, P, Q).map((d, i) => d * Math.sqrt(W[i]))
    const worst = z.indexOf(Math.max(...z))
    if (z[worst] <= 5) break
    P = P.filter((_, i) => i !== worst); Q = Q.filter((_, i) => i !== worst); W = W.filter((_, i) => i !== worst)
  }
  let best: { m: Affine; model: BoxModel; chi: number } | null = null
  for (const model of allowed) {
    if (P.length < MINPTS[model]) break
    const m = fitModel(P, Q, W, model)
    if (!m || !plausible(m)) continue
    const chi = residuals(m, P, Q).reduce((acc, d, i) => acc + d * d * W[i], 0)
    if (!best || best.chi - chi > 2 * (NPAR[model] - NPAR[best.model])) best = { m, model, chi }
  }
  if (!best) return { m: null, model: 'none', used: 0, rms: NaN }
  const res = residuals(best.m, P, Q)
  return { m: best.m, model: best.model, used: P.length, rms: Math.sqrt(res.reduce((a, d) => a + d * d, 0) / res.length) }
}

// ---------- colour maps ----------

type RGB = [number, number, number]

const STOPS: Record<CmapName | 'diverging', RGB[]> = {
  inferno: [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
  viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
  gold: [[0, 0, 0], [45, 12, 50], [120, 35, 45], [200, 95, 30], [250, 175, 70], [255, 235, 180], [255, 255, 255]],
  ice: [[0, 0, 0], [8, 24, 70], [25, 80, 150], [80, 160, 215], [190, 230, 255], [255, 255, 255]],
  gray: [[0, 0, 0], [255, 255, 255]],
  diverging: [[120, 200, 255], [40, 110, 220], [10, 25, 60], [0, 0, 0], [70, 25, 5], [235, 120, 30], [255, 220, 140]],
}

function buildLut(stops: RGB[]): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 3)
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1)
    const k = Math.min(Math.floor(t), stops.length - 2)
    const f = t - k
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f
  }
  return lut
}

const LUTS = Object.fromEntries(
  Object.entries(STOPS).map(([k, v]) => [k, buildLut(v)]),
) as Record<CmapName | 'diverging', Uint8ClampedArray>

export function cmapGradient(name: CmapName | 'diverging'): string {
  const s = STOPS[name]
  return `linear-gradient(90deg, ${s.map((c, i) => `rgb(${c.join(',')}) ${(i / (s.length - 1)) * 100}%`).join(', ')})`
}

// ---------- maths helpers ----------

function stretchFn(kind: Stretch, strength = 1): (t: number) => number {
  switch (kind) {
    case 'linear': return (t) => t
    case 'sqrt': return (t) => Math.sqrt(t)
    case 'log': { const k = 999 * strength, d = Math.log10(1 + k); return (t) => Math.log10(1 + k * t) / d }
    case 'asinh': { const k = 12 * strength, d = Math.asinh(k); return (t) => Math.asinh(k * t) / d }
  }
}

export function blur(src: Float32Array, n: number, sigma: number): Float32Array {
  if (sigma < 0.1) return src
  const r = Math.ceil(sigma * 3)
  const k = new Float32Array(2 * r + 1)
  let sum = 0
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + r] = v; sum += v }
  for (let i = 0; i < k.length; i++) k[i] /= sum
  const tmp = new Float32Array(n * n)
  const out = new Float32Array(n * n)
  for (let y = 0; y < n; y++) {
    const row = y * n
    for (let x = 0; x < n; x++) {
      let acc = 0
      for (let j = -r; j <= r; j++) {
        const xx = x + j < 0 ? 0 : x + j >= n ? n - 1 : x + j
        acc += src[row + xx] * k[j + r]
      }
      tmp[row + x] = acc
    }
  }
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      let acc = 0
      for (let j = -r; j <= r; j++) {
        const yy = y + j < 0 ? 0 : y + j >= n ? n - 1 : y + j
        acc += tmp[yy * n + x] * k[j + r]
      }
      out[y * n + x] = acc
    }
  }
  return out
}

/** Value at percentile p (0-100) of an ascending-sorted array, interpolated between neighbours. */
function quantile(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0
  const x = Math.min(1, Math.max(0, p / 100)) * (sorted.length - 1)
  const i = Math.floor(x)
  const j = Math.min(sorted.length - 1, i + 1)
  return sorted[i] + (sorted[j] - sorted[i]) * (x - i)
}

/** White point slider position <-> percentile. Log scale on the share of pixels left above white,
 *  from 50% (slider 0) down to 0.001% (slider 1), so 99, 99.9, 99.99 are evenly spaced. */
export const WHITE_MIN = 50
export const WHITE_MAX = 99.999
const LOG_LO = Math.log10(100 - WHITE_MIN), LOG_HI = Math.log10(100 - WHITE_MAX)
export const whiteToSlider = (pct: number) => (Math.log10(Math.max(100 - pct, 100 - WHITE_MAX)) - LOG_LO) / (LOG_HI - LOG_LO)
export const sliderToWhite = (t: number) => 100 - Math.pow(10, LOG_LO + t * (LOG_HI - LOG_LO))
export function fmtPct(p: number): string {
  const above = (100 - p) * 1.001 // tolerance, so 98.99999 reads as 99 rather than 99.00
  const digits = above >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(above)) + 1)
  return p.toFixed(digits)
}

// ---------- renderer ----------

/** Pairs longer than this (years) are not pooled for steady motion: features rarely survive that long. */
const STEADY_MAX_GAP = 1
/** Pairs this far apart in time (years, Gaussian sigma) still share a velocity. */
const STEADY_TAU = 0.15

const GROUPS: Record<Band, number[][]> = {
  all: [[0, 1, 2]], soft: [[0]], medium: [[1]], hard: [[2]], rgb: [[0], [1], [2]],
}

// ---------- regions (boxes the user marks) ----------

/** A box on the image. x, y: centre in grid pixels, continuous, y measured from the south edge.
 *  w, h: size in grid pixels. Coordinates are in the aligned (displayed) frame. */
export interface Region {
  id: string
  name: string
  x: number
  y: number
  w: number
  h: number
  ref: boolean // a steady source used to measure frame-to-frame brightness errors
  color: string
  ra?: number
  dec?: number
}

export const REGION_COLORS = ['#4fd1ff', '#ff7ab6', '#9be15d', '#ffb347', '#b39dff', '#ff6b6b', '#5eead4', '#fde047']

/** Brightness of one box in one frame. */
export interface CurvePoint { rate: number; err: number; counts: number; coverage: number }
/** One entry per frame. null where the box is less than half covered. */
export type Curve = (CurvePoint | null)[]

/** Inclusive pixel range a box covers. */
export function boxPixels(r: Region, n: number) {
  const c0 = Math.max(0, Math.round(r.x - r.w / 2)), c1 = Math.min(n - 1, Math.round(r.x + r.w / 2) - 1)
  const r0 = Math.max(0, Math.round(r.y - r.h / 2)), r1 = Math.min(n - 1, Math.round(r.y + r.h / 2) - 1)
  return { c0, c1, r0, r1 }
}

/** Grid position (south-origin) <-> sky, using the set's tangent-plane centre. */
export function gridToSky(ds: Dataset, x: number, y: number): { ra: number; dec: number } | null {
  const { ra: ra0, dec: dec0 } = ds
  if (ra0 === undefined || dec0 === undefined) return null
  const dra = -(x - ds.size / 2) * ds.pixel_arcsec, ddec = (y - ds.size / 2) * ds.pixel_arcsec
  return { ra: ra0 + dra / 3600 / Math.cos((dec0 * Math.PI) / 180), dec: dec0 + ddec / 3600 }
}

export function skyToGrid(ds: Dataset, ra: number, dec: number): { x: number; y: number } | null {
  const { ra: ra0, dec: dec0 } = ds
  if (ra0 === undefined || dec0 === undefined) return null
  let d = ra - ra0
  if (d > 180) d -= 360
  if (d < -180) d += 360
  const dra = d * 3600 * Math.cos((dec0 * Math.PI) / 180), ddec = (dec - dec0) * 3600
  return { x: ds.size / 2 - dra / ds.pixel_arcsec, y: ds.size / 2 + ddec / ds.pixel_arcsec }
}

function median(a: number[]): number {
  if (!a.length) return NaN
  const b = [...a].sort((p, q) => p - q)
  const m = b.length >> 1
  return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2
}

/** Pearson correlation over indices where both are finite. NaN if fewer than 5 pairs. */
export function correlate(a: number[], b: number[]): number {
  const xs: number[] = [], ys: number[] = []
  for (let i = 0; i < a.length; i++) if (Number.isFinite(a[i]) && Number.isFinite(b[i])) { xs.push(a[i]); ys.push(b[i]) }
  if (xs.length < 5) return NaN
  const mx = xs.reduce((p, q) => p + q, 0) / xs.length, my = ys.reduce((p, q) => p + q, 0) / ys.length
  let sxy = 0, sxx = 0, syy = 0
  for (let i = 0; i < xs.length; i++) { const dx = xs[i] - mx, dy = ys[i] - my; sxy += dx * dy; sxx += dx * dx; syy += dy * dy }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN
}

/** A curve divided by its own median, so a steady source sits at 1. NaN where uncovered. */
export function normalise(c: Curve): { v: number[]; e: number[] } {
  const m = median(c.filter((p): p is CurvePoint => !!p && p.counts > 0).map((p) => p.rate))
  return {
    v: c.map((p) => (p && m > 0 ? p.rate / m : NaN)),
    e: c.map((p) => (p && m > 0 ? p.err / m : NaN)),
  }
}

/**
 * Shared brightness trend of the reference boxes: per frame, the error-weighted mean of their
 * normalised rates. If every steady source reads 8% high in a frame, that frame's factor is 1.08.
 * Frames with no covered reference get factor 1.
 */
export function referenceTrend(curves: Curve[]): { factor: number[]; err: number[]; covered: boolean[] } {
  const F = curves[0]?.length ?? 0
  const norms = curves.map(normalise)
  const factor = new Array(F).fill(1), err = new Array(F).fill(NaN), covered = new Array(F).fill(false)
  for (let f = 0; f < F; f++) {
    let sw = 0, swv = 0
    for (const { v, e } of norms) {
      if (!Number.isFinite(v[f]) || !(e[f] > 0)) continue
      const w = 1 / (e[f] * e[f])
      sw += w; swv += w * v[f]
    }
    if (sw > 0) {
      factor[f] = Math.min(5, Math.max(0.2, swv / sw))
      err[f] = 1 / Math.sqrt(sw)
      covered[f] = true
    }
  }
  return { factor, err, covered }
}

export class Renderer {
  private chanCache = new Map<string, Float32Array>()
  private limitCache = new Map<string, [number, number]>()
  private validCache = new Map<string, Uint8Array>() // pixels with enough exposure, per channel key
  private sortedCache = new Map<string, Float32Array>() // sorted valid values of the mean image
  private canvasCache = new Map<string, HTMLCanvasElement>()
  private canvasKey = ''
  readonly ds: Dataset
  readonly n: number
  private scale: number[] | null = null // per-frame brightness factor; counts are divided by it
  private scaleSig = ''
  private xform: (Affine | null)[] | null = null // per-frame box alignment; replaces align_shift_px where set
  private xformSig = ''
  private geo = 0 // bumped whenever scale or transforms change
  private scaleKey = 'g0'

  private bump() {
    this.geo++
    this.scaleKey = `g${this.geo}`
    this.chanCache.clear(); this.validCache.clear(); this.sortedCache.clear(); this.limitCache.clear()
    this.canvasCache.clear(); this.canvasKey = ''
    this.flowCache.clear(); this.steadyCache.clear()
  }

  /** Divide each frame's counts by factor[i] (from the reference boxes). null turns it off. */
  setFrameScale(factor: number[] | null) {
    const sig = factor ? factor.map((v) => v.toFixed(4)).join(',') : ''
    if (sig === this.scaleSig) return
    this.scale = factor
    this.scaleSig = sig
    this.bump()
  }

  /** Per-frame frame->stack transforms from box alignment. A null entry falls back to the image alignment. */
  setFrameTransforms(t: (Affine | null)[] | null) {
    const sig = t ? t.map((m) => (m ? [m.a, m.b, m.c, m.d, m.tx, m.ty].map((v) => v.toFixed(6)).join(':') : '-')).join(',') : ''
    if (sig === this.xformSig) return
    this.xform = t
    this.xformSig = sig
    this.bump()
  }

  private keep: boolean[] | null = null // frames used in the stack (and the all-frame average); null = all
  private keepSig = ''

  /** Frames to use in the full stack. null uses every frame. */
  setStackKeep(keep: boolean[] | null) {
    const sig = keep && keep.some((k) => !k) ? keep.map((k) => (k ? '1' : '0')).join('') : ''
    if (sig === this.keepSig) return
    this.keep = sig ? keep : null
    this.keepSig = sig
    this.bump()
  }

  /**
   * Score every frame by how much it blurs point sources in the stack, using the given boxes.
   * A stack's spread (mean squared radius) is the photon-weighted mean of each frame's own spread plus
   * its misalignment squared, so a frame's share of that sum tells how much it widens the stack.
   */
  frameQuality(regions: Region[], aligned: boolean): FrameQuality {
    const n = this.n, C = n / 2, frames = this.ds.frames, B = regions.length
    const T = frames.map((fr, f): Affine => {
      const xf = this.xform?.[f]
      if (xf) return xf
      const sh = aligned && fr.align_shift_px ? fr.align_shift_px : [0, 0]
      return { a: 1, b: 0, c: 0, d: 1, tx: sh[0], ty: sh[1] }
    })
    const meas = frames.map((fr, f) => regions.map((r) => {
      const [gx, gy] = invertAffine(T[f], r.x, r.y, C)
      const m = boxCentroid(fr, n, gx, gy, r.w, r.h)
      return m && m.net >= 20 ? m : null
    }))
    const N = frames.map(() => new Array(B).fill(0)), V = frames.map(() => new Array(B).fill(0))
    const R2 = frames.map(() => new Array(B).fill(NaN)), A2 = frames.map(() => new Array(B).fill(NaN))
    for (let i = 0; i < B; i++) {
      let sw = 0, sx = 0, sy = 0
      const mapped: ([number, number] | null)[] = frames.map((_, f) => {
        const m = meas[f][i]
        if (!m) return null
        const q = applyAffine(T[f], m.x, m.y, C)
        const w = 1 / (m.sig * m.sig + SYS_PX * SYS_PX)
        sw += w; sx += w * q[0]; sy += w * q[1]
        return q
      })
      if (!sw) continue
      const qx = sx / sw, qy = sy / sw
      frames.forEach((_, f) => {
        const m = meas[f][i], q = mapped[f]
        if (!m || !q) return
        const a2 = (q[0] - qx) ** 2 + (q[1] - qy) ** 2
        N[f][i] = m.net; R2[f][i] = m.r2; A2[f][i] = a2; V[f][i] = m.r2 + a2
      })
    }
    // Per box: the spread of its sharpest quarter of frames, and the photon-weighted mean of spread^2 + offset^2.
    const r0 = regions.map((_, i) => {
      const v = frames.map((_, f) => Math.sqrt(R2[f][i])).filter(Number.isFinite).sort((a, b) => a - b)
      return v.length ? v[Math.floor((v.length - 1) * 0.25)] : NaN
    })
    const meanV = regions.map((_, i) => {
      let sn = 0, sv = 0
      frames.forEach((_, f) => { if (N[f][i] > 0) { sn += N[f][i]; sv += N[f][i] * V[f][i] } })
      return sn ? sv / sn : NaN
    })
    const scores = frames.map((_, f): FrameScore => {
      let sn = 0, sb = 0, sa = 0, sh = 0, k = 0
      for (let i = 0; i < B; i++) {
        const w = N[f][i]
        if (!(w > 0) || !(r0[i] > 0) || !(meanV[i] > 0)) continue
        sn += w; sb += (w * Math.sqrt(R2[f][i])) / r0[i]; sa += w * A2[f][i]; sh += (w * V[f][i]) / meanV[i]; k++
      }
      return sn ? { blur: sb / sn, mis: Math.sqrt(sa / sn), photons: sn, harm: sh / sn, boxes: k }
        : { blur: NaN, mis: NaN, photons: 0, harm: NaN, boxes: 0 }
    })
    return { frames: scores, N, V }
  }

  /** Changes whenever drawn pixels change for reasons outside Settings. */
  get frameScaleKey(): string { return this.scaleKey }

  /**
   * Align frames on the given boxes. For each box and frame: a sub-pixel centroid. The box's stack
   * position is the error-weighted mean of its centroids mapped into the stack. Each frame's transform
   * is then fitted to its boxes. Three rounds; then the median shift is removed so the set stays put.
   */
  boxAlign(regions: Region[], model: BoxModel, aligned: boolean): BoxAlign {
    const n = this.n, C = n / 2, frames = this.ds.frames
    let T: Affine[] = frames.map((fr) => {
      const sh = aligned && fr.align_shift_px ? fr.align_shift_px : [0, 0]
      return { a: 1, b: 0, c: 0, d: 1, tx: sh[0], ty: sh[1] }
    })
    let Q: number[][] = regions.map((r) => [r.x, r.y])
    let fits: BoxFit[] = frames.map(() => ({ m: null, model: 'none', used: 0, rms: NaN }))
    for (let round = 0; round < 3; round++) {
      const meas = frames.map((fr, f) => regions.map((r, i) => {
        const [gx, gy] = invertAffine(T[f], Q[i][0], Q[i][1], C)
        return boxCentroid(fr, n, gx, gy, r.w, r.h)
      }))
      Q = regions.map((_, i) => {
        let sw = 0, sx = 0, sy = 0
        frames.forEach((_, f) => {
          const m = meas[f][i]
          if (!m) return
          const [qx, qy] = applyAffine(T[f], m.x, m.y, C)
          const w = 1 / (m.sig * m.sig + SYS_PX * SYS_PX)
          sw += w; sx += w * qx; sy += w * qy
        })
        return sw ? [sx / sw, sy / sw] : Q[i]
      })
      fits = frames.map((_, f) => {
        const P: number[][] = [], QQ: number[][] = [], W: number[] = []
        meas[f].forEach((m, i) => {
          if (!m) return
          P.push([m.x - C, m.y - C]); QQ.push([Q[i][0] - C, Q[i][1] - C]); W.push(1 / (m.sig * m.sig + SYS_PX * SYS_PX))
        })
        return fitFrame(P, QQ, W, model)
      })
      T = fits.map((ft, f) => ft.m ?? T[f])
    }
    // Keep the stack where Chandra put it: remove the median shift of the fitted frames.
    const ok = fits.filter((f) => f.m)
    if (ok.length >= 2) {
      const med = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1] }
      const mx = med(ok.map((f) => f.m!.tx)), my = med(ok.map((f) => f.m!.ty))
      for (const f of ok) { f.m!.tx -= mx; f.m!.ty -= my }
      Q = Q.map(([x, y]) => [x - mx, y - my])
    }
    const now = new Date()
    return {
      model, fits,
      when: `${now.toLocaleDateString()} ${now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`,
      refs: regions.map((r, i) => ({ id: r.id, x: Q[i][0], y: Q[i][1] })),
    }
  }

  /** The current transform of a frame as a shift, for display; null if it uses the image alignment. */
  boxFitOf(f: number): Affine | null { return this.xform?.[f] ?? null }

  /** Counts, exposure and covered fraction of a box in every frame (raw: ignores the frame scale). */
  lightCurve(r: Region, group: number[], aligned: boolean, expCorr: boolean): Curve {
    const n = this.n, nn = n * n
    const { c0, c1, r0, r1 } = boxPixels(r, n)
    const npix = Math.max(0, c1 - c0 + 1) * Math.max(0, r1 - r0 + 1)
    return this.ds.frames.map((fr, f) => {
      if (npix === 0) return null
      const xf = this.xform?.[f]
      const sh = aligned ? fr.align_shift_px : undefined
      // The displayed pixel (col, row) shows source pixel (col - ox, row - oy).
      let ox = sh ? Math.round(sh[0]) : 0, oy = sh ? Math.round(sh[1]) : 0
      if (xf) {
        const [px, py] = invertAffine(xf, r.x, r.y, n / 2)
        ox = Math.round(r.x - px); oy = Math.round(r.y - py)
      }
      let counts = 0, expSum = 0
      for (let row = r0; row <= r1; row++) {
        const sr = row - oy
        if (sr < 0 || sr >= n) continue
        for (let col = c0; col <= c1; col++) {
          const sc = col - ox
          if (sc < 0 || sc >= n) continue
          const p = sr * n + sc
          expSum += expCorr && fr.exp ? fr.exp[p] / 65535 : 1
          for (const b of group) counts += fr.data[b * nn + p]
        }
      }
      const coverage = expSum / npix
      if (coverage < 0.5) return null
      const expo = coverage * fr.livetime // seconds, averaged over the box
      return { rate: (counts / expo) * 1000, err: (Math.sqrt(Math.max(counts, 1)) / expo) * 1000, counts, coverage }
    })
  }

  constructor(ds: Dataset) {
    this.ds = ds
    this.n = ds.size
  }

  /** Summed counts and exposure (seconds per pixel) over a window of frames. */
  private sums(lo: number, hi: number, group: number[], expCorr: boolean, aligned: boolean, useKeep = false): { c: Float64Array; e: Float64Array; live: number } {
    const nn = this.n * this.n
    // 64-bit accumulators: deep stacks add hundreds of frames with fractional (resampled) weights.
    const c = new Float64Array(nn)
    const e = new Float64Array(nn)
    let live = 0
    for (let f = lo; f <= hi; f++) {
      if (useKeep && this.keep && !this.keep[f]) continue
      const fr = this.ds.frames[f]
      live += fr.livetime
      const k = this.scale ? 1 / this.scale[f] : 1
      const xf = this.xform?.[f]
      if (xf) {
        const ones = this.ones ?? (this.ones = new Uint16Array(nn).fill(65535))
        addAffine(c, fr.data, group.map((b) => b * nn), this.n, xf, k, true)
        addAffine(e, expCorr && fr.exp ? fr.exp : ones, [0], this.n, xf, fr.livetime / 65535, false)
        continue
      }
      const sh = aligned ? fr.align_shift_px : undefined
      if (sh && (sh[0] !== 0 || sh[1] !== 0)) {
        // Shift counts and exposure together, so masked edges move with the image.
        for (const b of group) addShifted(c, fr.data, b * nn, this.n, sh[0], sh[1], k)
        if (expCorr && fr.exp) addShifted(e, fr.exp, 0, this.n, sh[0], sh[1], fr.livetime / 65535)
        else {
          const ones = this.ones ?? (this.ones = new Uint16Array(nn).fill(65535))
          addShifted(e, ones, 0, this.n, sh[0], sh[1], fr.livetime / 65535)
        }
        continue
      }
      for (const b of group) {
        const off = b * nn
        if (k === 1) for (let p = 0; p < nn; p++) c[p] += fr.data[off + p]
        else for (let p = 0; p < nn; p++) c[p] += fr.data[off + p] * k
      }
      if (expCorr && fr.exp) {
        const ke = fr.livetime / 65535
        for (let p = 0; p < nn; p++) e[p] += fr.exp[p] * ke
      } else {
        for (let p = 0; p < nn; p++) e[p] += fr.livetime
      }
    }
    return { c, e, live }
  }

  private ones: Uint16Array | null = null

  get hasAlignment(): boolean {
    return this.ds.frames.some((f) => f.align_shift_px)
  }

  get hasExposure(): boolean {
    return this.ds.frames.some((f) => f.exp)
  }

  /** Bands summed for light curves: the shown band, or all three in RGB mode. */
  curveGroup(s: Settings): number[] {
    return s.band === 'rgb' ? [0, 1, 2] : GROUPS[s.band][0]
  }

  private groups(s: Settings): number[][] {
    return s.band === 'rgb' && s.mode !== 'frame' ? GROUPS.all : GROUPS[s.band]
  }

  /** Smoothed rate image for one frame (or the all-epoch mean when idx = -1). */
  private chanKey(s: Settings, idx: number, group: number[]): string {
    return `${this.scaleKey}|${group.join('')}|${s.smooth}|${s.expCorr}|${s.aligned}|${idx < 0 ? 'mean' : `${idx}|${s.window}`}`
  }

  channel(s: Settings, idx: number, group: number[]): Float32Array {
    const key = this.chanKey(s, idx, group)
    let v = this.chanCache.get(key)
    if (!v) {
      const F = this.ds.frames.length
      const [lo, hi] = idx < 0 ? [0, F - 1] : [Math.max(0, idx - s.window), Math.min(F - 1, idx + s.window)]
      // Smooth counts and exposure separately, then divide: avoids noise blow-up at chip edges.
      const { c, e, live } = this.sums(lo, hi, group, s.expCorr, s.aligned, idx < 0)
      const cb = blur(Float32Array.from(c), this.n, s.smooth)
      const eb = blur(Float32Array.from(e), this.n, s.smooth)
      const floor = 0.1 * live // hide pixels covered less than 10% of the time
      v = new Float32Array(cb.length)
      const valid = new Uint8Array(cb.length)
      for (let p = 0; p < v.length; p++) {
        if (eb[p] > floor) { v[p] = (cb[p] / eb[p]) * 1000; valid[p] = 1 }
      }
      this.chanCache.set(key, v)
      this.validCache.set(key, valid)
    }
    return v
  }

  private limits(s: Settings, group: number[]): [number, number] {
    const key = `${this.scaleKey}|${group.join('')}|${s.smooth}|${s.expCorr}|${s.aligned}|${s.black}|${s.white}`
    let l = this.limitCache.get(key)
    if (!l) {
      // Percentiles of the all-epoch mean, over covered pixels only (off-detector pixels are
      // not real zeros). Every pixel is used, so 99.999 still lands inside a small bright source.
      const mkey = `${this.scaleKey}|${group.join('')}|${s.smooth}|${s.expCorr}|${s.aligned}|mean`
      let sorted = this.sortedCache.get(mkey)
      if (!sorted) {
        const m = this.channel(s, -1, group)
        const valid = this.validCache.get(mkey)!
        let k = 0
        for (let p = 0; p < valid.length; p++) k += valid[p]
        sorted = new Float32Array(k)
        for (let p = 0, j = 0; p < m.length; p++) if (valid[p]) sorted[j++] = m[p]
        sorted.sort()
        this.sortedCache.set(mkey, sorted)
      }
      const lo = quantile(sorted, Math.min(s.black, s.white - 0.001))
      const hi = Math.max(quantile(sorted, s.white), lo + 1e-6)
      l = [lo, hi]
      this.limitCache.set(key, l)
    }
    return l
  }

  /** Value under the cursor in counts/ks/pixel. row is 0 at the south edge. */
  valueAt(s: Settings, idx: number, col: number, row: number): number[] {
    if (col < 0 || row < 0 || col >= this.n || row >= this.n) return []
    return this.groups(s).map((g) => this.channel(s, idx, g)[row * this.n + col])
  }

  frameCanvas(s: Settings, idx: number): HTMLCanvasElement {
    const key = JSON.stringify(s) + this.scaleKey
    if (key !== this.canvasKey) { this.canvasCache.clear(); this.canvasKey = key }
    let c = this.canvasCache.get(String(idx))
    if (!c) { c = this.draw(s, idx); this.canvasCache.set(String(idx), c) }
    return c
  }

  /** The full stack: total photons / total exposure over every frame, with each frame's alignment applied. */
  stackCanvas(s: Settings): HTMLCanvasElement {
    const key = JSON.stringify(s) + this.scaleKey
    if (key !== this.canvasKey) { this.canvasCache.clear(); this.canvasKey = key }
    let c = this.canvasCache.get('stack')
    if (!c) { c = this.draw({ ...s, mode: 'frame' }, -1); this.canvasCache.set('stack', c) }
    return c
  }

  private draw(s: Settings, idx: number): HTMLCanvasElement {
    const canvas = document.createElement('canvas')
    canvas.width = this.n
    canvas.height = this.n
    const groups = this.groups(s)
    const chans = s.mode === 'frame' ? groups.map((g) => this.channel(s, idx, g)) : [this.channel(s, idx, groups[0])]
    const ref = s.mode === 'diffMean' ? this.channel(s, -1, groups[0]) : s.mode === 'diffPrev' ? this.channel(s, Math.max(0, idx - 1), groups[0]) : null
    this.paint(s, chans, ref, canvas)
    return canvas
  }

  /** Colour-map rate images onto a canvas: one channel (colour map), three (RGB), or one minus a reference (difference). */
  private paint(s: Settings, chans: Float32Array[], ref: Float32Array | null, canvas: HTMLCanvasElement) {
    const n = this.n
    const ctx = canvas.getContext('2d')!
    const img = ctx.createImageData(n, n)
    const px = img.data
    const groups = this.groups(s)
    const st = stretchFn(s.stretch, s.strength ?? 1)

    if (!ref) {
      const lims = groups.map((g) => this.limits(s, g))
      const lut = LUTS[s.cmap]
      for (let row = 0; row < n; row++) {
        const outRow = n - 1 - row // north up
        for (let col = 0; col < n; col++) {
          const p = row * n + col
          const o = (outRow * n + col) * 4
          if (chans.length === 1) {
            const [lo, hi] = lims[0]
            const t = Math.min(1, Math.max(0, (chans[0][p] - lo) / (hi - lo)))
            const li = Math.round(st(t) * 255) * 3
            px[o] = lut[li]; px[o + 1] = lut[li + 1]; px[o + 2] = lut[li + 2]
          } else {
            for (let c = 0; c < 3; c++) {
              const [lo, hi] = lims[c]
              const t = Math.min(1, Math.max(0, (chans[c][p] - lo) / (hi - lo)))
              px[o + c] = st(t) * 255
            }
          }
          px[o + 3] = 255
        }
      }
    } else {
      const cur = chans[0]
      const [lo, hi] = this.limits(s, groups[0])
      const range = ((hi - lo) * 0.25) / s.diffGain
      const lut = LUTS.diverging
      for (let row = 0; row < n; row++) {
        const outRow = n - 1 - row
        for (let col = 0; col < n; col++) {
          const p = row * n + col
          const o = (outRow * n + col) * 4
          const d = Math.max(-1, Math.min(1, (cur[p] - ref[p]) / range))
          const t = Math.sign(d) * Math.sqrt(Math.abs(d))
          const li = Math.round(((t + 1) / 2) * 255) * 3
          px[o] = lut[li]; px[o + 1] = lut[li + 1]; px[o + 2] = lut[li + 2]; px[o + 3] = 255
        }
      }
    }
    ctx.putImageData(img, 0, 0)
  }

  // ---------- in-between frames ----------

  private flowCache = new Map<string, Flow>()
  private steadyCache = new Map<string, Flow>()
  private scratch: HTMLCanvasElement | null = null
  private tweenBufs: Float32Array[] = []

  private flowKey(s: Settings, i: number): string {
    return `${this.scaleKey}|${s.smooth}|${s.expCorr}|${s.aligned}|${s.window}|${i}`
  }

  /** Has the motion from frame i to i + 1 been worked out yet (for these settings)? */
  hasFlow(s: Settings, i: number): boolean { return this.flowCache.has(this.flowKey(s, i)) }

  /** Motion from frame i to frame i + 1, measured on all energies together. About 0.2 s the first time. */
  flow(s: Settings, i: number): Flow | null {
    const F = this.ds.frames.length
    if (i < 0 || i >= F - 1) return null
    const key = this.flowKey(s, i)
    let f = this.flowCache.get(key)
    if (f) { this.flowCache.delete(key); this.flowCache.set(key, f); return f } // most recently used goes last
    const g = [0, 1, 2]
    const a = this.channel(s, i, g), b = this.channel(s, i + 1, g)
    const va = this.validCache.get(this.chanKey(s, i, g))!, vb = this.validCache.get(this.chanKey(s, i + 1, g))!
    f = estimateFlow(a, b, va, vb, this.n, this.brightScale(s))
    this.flowCache.set(key, f)
    while (this.flowCache.size > 80) this.flowCache.delete(this.flowCache.keys().next().value!)
    return f
  }

  /** A typical bright rate (99.5th percentile of the all-frame image, all energies). Sets the brightness transform for motion. */
  private brightScale(s: Settings): number {
    return Math.max(1e-6, this.limits({ ...s, black: 0, white: 99.5 }, [0, 1, 2])[1])
  }

  /** Pairs whose motion is pooled with pair i: within a few months of it, and themselves under a year long. */
  private steadyPairs(i: number): { k: number; weight: number }[] {
    const ys = this.ds.frames.map((f) => f.year)
    const dt = ys[i + 1] - ys[i]
    if (dt > STEADY_MAX_GAP) return [{ k: i, weight: 1 }]
    const mid = (ys[i] + ys[i + 1]) / 2
    const out: { k: number; weight: number }[] = []
    for (let k = 0; k < ys.length - 1; k++) {
      const d = ys[k + 1] - ys[k]
      if (d > STEADY_MAX_GAP || d <= 0) continue
      const w = Math.exp(-0.5 * (((ys[k] + ys[k + 1]) / 2 - mid) / STEADY_TAU) ** 2)
      if (w > 0.05) out.push({ k, weight: w })
    }
    return out
  }

  /** Are all the pairs needed for pair i's steady motion worked out? */
  hasSteady(s: Settings, i: number): boolean {
    const F = this.ds.frames.length
    return i >= 0 && i < F - 1 && this.steadyPairs(i).every(({ k }) => this.hasFlow(s, k))
  }

  /** The next pair whose raw motion is still needed for pair i, if any. */
  missingFor(s: Settings, i: number): number | undefined {
    return this.steadyPairs(i).map(({ k }) => k).find((k) => !this.hasFlow(s, k))
  }

  /**
   * Motion from frame i to i + 1 assuming steady velocities: fitted to all pairs within a few months
   * (moving material keeps its course), then scaled to this pair's time gap.
   */
  steady(s: Settings, i: number): Flow | null {
    const F = this.ds.frames.length
    if (i < 0 || i >= F - 1) return null
    const key = this.flowKey(s, i)
    let f = this.steadyCache.get(key)
    if (f) return f
    const base = this.flow(s, i)!
    const ys = this.ds.frames.map((x) => x.year)
    const pairs = this.steadyPairs(i).map(({ k, weight }) => ({ f: this.flow(s, k)!, dt: ys[k + 1] - ys[k], weight }))
    f = pairs.length > 1 ? steadyFlow(base, pairs, ys[i + 1] - ys[i], this.n) : base
    this.steadyCache.set(key, f)
    while (this.steadyCache.size > 80) this.steadyCache.delete(this.steadyCache.keys().next().value!)
    return f
  }

  /** Arrows showing the steady motion of pair i over `years` (full-grid pixels, rows from the south edge). */
  motionArrows(s: Settings, i: number, step: number, years: number) {
    const f = this.steady(s, i)
    if (!f) return []
    const ys = this.ds.frames.map((x) => x.year)
    const k = years / Math.max(1e-6, ys[i + 1] - ys[i])
    return flowArrows(f, this.n, step, k)
  }

  /**
   * The image at fractional frame position pos (frame floor(pos), a fraction of the way to the next).
   * 'cut' holds the earlier frame, 'fade' cross-fades, 'motion' moves material along the measured flow.
   * Returns a shared canvas that is redrawn on the next call.
   */
  tweenCanvas(s: Settings, pos: number, how: Tween): HTMLCanvasElement {
    const F = this.ds.frames.length
    const i = Math.floor(pos), t = pos - i
    if (how === 'cut' || t < 0.002 || i >= F - 1 || s.mode === 'diffPrev') return this.frameCanvas(s, Math.min(F - 1, Math.max(0, i)))
    if (t > 0.998) return this.frameCanvas(s, i + 1)
    const flow = how === 'motion' ? this.steady(s, i) : null
    const groups = this.groups(s)
    const use = s.mode === 'frame' ? groups : [groups[0]]
    const chans = use.map((g, k) => (this.tweenBufs[k] = tween(this.channel(s, i, g), this.channel(s, i + 1, g), this.n, t, flow, this.tweenBufs[k])))
    const ref = s.mode === 'diffMean' ? this.channel(s, -1, groups[0]) : null
    if (!this.scratch) { this.scratch = document.createElement('canvas'); this.scratch.width = this.n; this.scratch.height = this.n }
    this.paint(s, chans, ref, this.scratch)
    return this.scratch
  }
}

export async function loadDataset(base: string, onProgress: (done: number, total: number) => void): Promise<Dataset> {
  const info = await (await fetch(`${base}/frames.json`)).json()
  const metas: FrameMeta[] = info.frames
  let done = 0
  onProgress(0, metas.length)
  const frames = await Promise.all(
    metas.map(async (m) => {
      const [buf, ebuf] = await Promise.all([
        fetch(`${base}/${m.file}`).then((r) => r.arrayBuffer()),
        m.exposure_file ? fetch(`${base}/${m.exposure_file}`).then((r) => (r.ok ? r.arrayBuffer() : null)) : Promise.resolve(null),
      ])
      done++
      onProgress(done, metas.length)
      return { ...m, data: new Uint16Array(buf), exp: ebuf ? new Uint16Array(ebuf) : undefined }
    }),
  )
  return { ...info, frames }
}
