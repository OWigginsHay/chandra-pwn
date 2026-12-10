// Motion between two frames (optical flow), used to draw in-between frames.
//
// For two images A (earlier) and B (later) we look for a displacement field w(x) with
// A(x) ≈ B(x + w(x)): material at x in A has moved to x + w in B. The field is found by the
// Horn–Schunck method (the change between frames must be explained by motion, and the motion
// must vary smoothly), solved coarse-to-fine so large moves are found, with the later image
// re-warped at each level. Whatever motion cannot explain (brightening, fading, noise) is left
// to a plain cross-fade.

export interface Flow {
  m: number // flow grid size (the image is n x n, the flow is m x m, m ≈ n/2)
  u: Float32Array // displacement in flow-grid pixels, +column
  v: Float32Array // displacement in flow-grid pixels, +row (north)
  explained: number // share of the real (above photon noise) change in the bright tenth of the field that motion accounts for (0-1)
  change: number // squared change in the bright tenth relative to photon noise alone: about 1 means no real change
  speed: number // typical displacement of bright material, full-resolution pixels (brightness-weighted 80th percentile)
  bright: Float32Array // brightness of A + B on the flow grid (square-root units)
  brightCut: number // the brightest 10% of the field is above this: motion is only trusted (and drawn) there
}

/** Bilinear sample with edge clamping. x, y in pixel-index units (pixel i centred on i). */
function sample(img: Float32Array, m: number, x: number, y: number): number {
  if (x < 0) x = 0; else if (x > m - 1) x = m - 1
  if (y < 0) y = 0; else if (y > m - 1) y = m - 1
  const x0 = Math.floor(x), y0 = Math.floor(y)
  const x1 = x0 + 1 < m ? x0 + 1 : x0, y1 = y0 + 1 < m ? y0 + 1 : y0
  const fx = x - x0, fy = y - y0
  const a = img[y0 * m + x0], b = img[y0 * m + x1], c = img[y1 * m + x0], d = img[y1 * m + x1]
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy
}

/** Halve an image (2 x 2 mean). */
function down2(src: Float32Array, n: number): { img: Float32Array; m: number } {
  const m = n >> 1
  const out = new Float32Array(m * m)
  for (let r = 0; r < m; r++) {
    for (let c = 0; c < m; c++) {
      const p = 2 * r * n + 2 * c
      out[r * m + c] = 0.25 * (src[p] + src[p + 1] + src[p + n] + src[p + n + 1])
    }
  }
  return { img: out, m }
}

function boxBlur3(src: Float32Array, m: number): Float32Array {
  const tmp = new Float32Array(m * m), out = new Float32Array(m * m)
  for (let r = 0; r < m; r++) {
    for (let c = 0; c < m; c++) {
      const l = c > 0 ? c - 1 : c, rr = c < m - 1 ? c + 1 : c
      tmp[r * m + c] = (src[r * m + l] + src[r * m + c] + src[r * m + rr]) / 3
    }
  }
  for (let r = 0; r < m; r++) {
    const u = r > 0 ? r - 1 : r, d = r < m - 1 ? r + 1 : r
    for (let c = 0; c < m; c++) out[r * m + c] = (tmp[u * m + c] + tmp[r * m + c] + tmp[d * m + c]) / 3
  }
  return out
}

/** Resample a flow field from size a to size b (values scaled with the grid). */
function resizeFlow(u: Float32Array, a: number, b: number): Float32Array {
  const out = new Float32Array(b * b)
  const k = a / b
  for (let r = 0; r < b; r++) {
    for (let c = 0; c < b; c++) out[r * b + c] = sample(u, a, (c + 0.5) * k - 0.5, (r + 0.5) * k - 0.5) / k
  }
  return out
}

/** B sampled at x + w(x). */
function warp(B: Float32Array, m: number, u: Float32Array, v: Float32Array): Float32Array {
  const out = new Float32Array(m * m)
  for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) { const p = r * m + c; out[p] = sample(B, m, c + u[p], r + v[p]) }
  return out
}

/**
 * Refine (u, v) at one pyramid level. mask: 1 where both frames have data. Linearised around
 * the current field, re-warping the later frame `warps` times.
 */
function refine(A: Float32Array, B: Float32Array, mask: Uint8Array, m: number, u: Float32Array, v: Float32Array, alpha2: number, beta: number, warps: number, iters: number) {
  // Minimises (data mismatch)^2 + alpha2 |grad w|^2 + beta |w|^2: smooth motion, and none unless the data insist.
  const shrink = alpha2 / (alpha2 + beta), a = alpha2 + beta
  const nn = m * m
  const Ix = new Float32Array(nn), Iy = new Float32Array(nn), It = new Float32Array(nn)
  for (let w = 0; w < warps; w++) {
    const Bw = warp(B, m, u, v)
    for (let r = 0; r < m; r++) {
      for (let c = 0; c < m; c++) {
        const p = r * m + c
        if (!mask[p]) { Ix[p] = 0; Iy[p] = 0; It[p] = 0; continue }
        const cl = c > 0 ? p - 1 : p, cr = c < m - 1 ? p + 1 : p
        const ru = r > 0 ? p - m : p, rd = r < m - 1 ? p + m : p
        const sx = cr - cl === 2 ? 0.5 : 1, sy = rd - ru === 2 * m ? 0.5 : 1
        Ix[p] = 0.5 * ((A[cr] - A[cl]) * sx + (Bw[cr] - Bw[cl]) * sx)
        Iy[p] = 0.5 * ((A[rd] - A[ru]) * sy + (Bw[rd] - Bw[ru]) * sy)
        It[p] = Bw[p] - A[p]
      }
    }
    const u0 = u.slice(), v0 = v.slice()
    // Gauss–Seidel sweeps of the Horn–Schunck update around (u0, v0).
    for (let k = 0; k < iters; k++) {
      for (let r = 0; r < m; r++) {
        for (let c = 0; c < m; c++) {
          const p = r * m + c
          let su = 0, sv = 0, nb = 0
          if (c > 0) { su += u[p - 1]; sv += v[p - 1]; nb++ }
          if (c < m - 1) { su += u[p + 1]; sv += v[p + 1]; nb++ }
          if (r > 0) { su += u[p - m]; sv += v[p - m]; nb++ }
          if (r < m - 1) { su += u[p + m]; sv += v[p + m]; nb++ }
          const ub = (shrink * su) / nb, vb = (shrink * sv) / nb
          const ix = Ix[p], iy = Iy[p]
          const t = (ix * (ub - u0[p]) + iy * (vb - v0[p]) + It[p]) / (a + ix * ix + iy * iy)
          u[p] = ub - ix * t
          v[p] = vb - iy * t
        }
      }
    }
    // The linear model only holds for small steps: cap each warp's change at half a pixel.
    for (let p = 0; p < nn; p++) {
      const du = u[p] - u0[p], dv = v[p] - v0[p], d = Math.hypot(du, dv)
      if (d > 0.5) { u[p] = u0[p] + (du * 0.5) / d; v[p] = v0[p] + (dv * 0.5) / d }
    }
  }
}

/**
 * Motion field from A to B. a and b are rate images (n x n, any units, same for both);
 * validA/validB mark pixels with data; scale is a typical bright value (sets the brightness transform).
 */
export interface FlowOptions {
  smooth: number // smoothness weight, in units of the pair's photon-noise variance
  still: number // pull towards no motion, in the same units
}
// Calibrated on Poisson re-draws of the Vela stack at one observation's exposure: with no motion the field
// stays under 0.15 px, and a known 2.2 px move of a 35 px region is found as about 1.9 px.
export const FLOW_DEFAULTS: FlowOptions = { smooth: 200, still: 3 }

export function estimateFlow(a: Float32Array, b: Float32Array, validA: Uint8Array, validB: Uint8Array, n: number, scale: number, opt: FlowOptions = FLOW_DEFAULTS): Flow {
  // Square root evens out photon noise between faint and bright areas; then halve the resolution.
  const prep = (x: Float32Array) => {
    const s = new Float32Array(n * n)
    for (let p = 0; p < s.length; p++) s[p] = Math.sqrt(Math.min(4, Math.max(0, x[p]) / scale))
    return s
  }
  const maskN = new Float32Array(n * n)
  for (let p = 0; p < maskN.length; p++) maskN[p] = validA[p] && validB[p] ? 1 : 0
  // Match overall brightness first (calibration drift, a whole nebula brightening): otherwise a brighter
  // frame's edges look like material moving outwards.
  let sa = 0, sb = 0
  for (let p = 0; p < maskN.length; p++) if (maskN[p]) { sa += Math.max(0, a[p]); sb += Math.max(0, b[p]) }
  if (sa > 0 && sb > 0) {
    const g = sa / sb
    const bb = new Float32Array(b.length)
    for (let p = 0; p < b.length; p++) bb[p] = b[p] * g
    b = bb
  }
  let A = boxBlur3(down2(prep(a), n).img, n >> 1)
  let B = boxBlur3(down2(prep(b), n).img, n >> 1)
  let Mk = down2(maskN, n).img
  const m = n >> 1

  // Pyramid down to about 30 pixels, lightly smoothed at each level.
  const levels: { A: Float32Array; B: Float32Array; M: Float32Array; m: number }[] = [{ A, B, M: Mk, m }]
  while (levels[levels.length - 1].m >= 60) {
    const L = levels[levels.length - 1]
    const mm = L.m >> 1
    A = boxBlur3(down2(L.A, L.m).img, mm); B = boxBlur3(down2(L.B, L.m).img, mm); Mk = down2(L.M, L.m).img
    levels.push({ A, B, M: Mk, m: mm })
  }

  let u: Float32Array = new Float32Array(0), v: Float32Array = new Float32Array(0), um = 0, noise0 = 0
  for (let li = levels.length - 1; li >= 0; li--) {
    const L = levels[li]
    if (um === 0) { u = new Float32Array(L.m * L.m); v = new Float32Array(L.m * L.m) }
    else { u = resizeFlow(u, um, L.m); v = resizeFlow(v, um, L.m) }
    um = L.m
    const mask = new Uint8Array(L.m * L.m)
    for (let p = 0; p < mask.length; p++) mask[p] = L.M[p] > 0.99 ? 1 : 0
    // Photon noise of the difference at this level (robust: median of squares / 0.455), which sets both weights.
    const d2: number[] = []
    for (let p = 0; p < mask.length; p++) if (mask[p]) d2.push((L.B[p] - L.A[p]) ** 2)
    d2.sort((x, y) => x - y)
    const noise = Math.max(1e-10, (d2.length ? d2[d2.length >> 1] : 1e-6) / 0.455)
    if (li === 0) noise0 = noise
    refine(L.A, L.B, mask, L.m, u, v, opt.smooth * noise, opt.still * noise, 3, li === 0 ? 40 : 60)
  }
  // Moves longer than an eighth of the field are not believable here.
  const lim = m / 8
  for (let p = 0; p < u.length; p++) {
    const d = Math.hypot(u[p], v[p])
    if (d > lim) { u[p] *= lim / d; v[p] *= lim / d }
  }

  // How much of the change does the motion explain, and how far does bright material move?
  const top = levels[0]
  const Bw = warp(top.B, m, u, v)
  const bright = new Float32Array(m * m)
  const vals: number[] = []
  for (let p = 0; p < m * m; p++) {
    bright[p] = top.A[p] + top.B[p]
    if (top.M[p] >= 0.99) vals.push(bright[p])
  }
  vals.sort((x, y) => x - y)
  const brightCut = vals.length ? vals[Math.floor(0.9 * (vals.length - 1))] : Infinity
  // Judged on the bright tenth only: faint areas are mostly photon noise, which no motion explains.
  let e0 = 0, e1 = 0
  const sp: [number, number][] = []
  for (let p = 0; p < m * m; p++) {
    if (top.M[p] < 0.99 || bright[p] < brightCut) continue
    e0 += (top.B[p] - top.A[p]) ** 2
    e1 += (Bw[p] - top.A[p]) ** 2
    sp.push([Math.hypot(u[p], v[p]), bright[p]])
  }
  sp.sort((x, y) => x[0] - y[0])
  const tot = sp.reduce((s, x) => s + x[1], 0)
  let acc = 0, speed = 0
  for (const [d, w] of sp) { acc += w; if (acc >= 0.8 * tot) { speed = d; break } }
  // Noise is part of e0 and no motion can remove it: judge motion against the change beyond noise.
  const N = sp.length, real = e0 - N * noise0
  return {
    m, u, v, bright, brightCut,
    explained: real > 0 ? Math.min(1, Math.max(0, (e0 - e1) / real)) : 0,
    change: N ? e0 / (N * noise0) : 0,
    speed: speed * (n / m),
  }
}

/**
 * Steady motion: the velocity at each point is a weighted least-squares fit to the displacements of
 * nearby pairs, w_k ≈ v dt_k, so short and noisy pairs count little and features keep moving the same way.
 * Returns the displacement that velocity gives over dt, with base's brightness info.
 */
export function steadyFlow(base: Flow, pairs: { f: Flow; dt: number; weight: number }[], dt: number, n: number): Flow {
  const { m } = base
  const u = new Float32Array(m * m), v = new Float32Array(m * m)
  let den = 0
  for (const { dt: d, weight } of pairs) den += weight * d * d
  if (den <= 0) return base
  for (const { f, dt: d, weight } of pairs) {
    const k = (weight * d) / den * dt
    for (let p = 0; p < u.length; p++) { u[p] += k * f.u[p]; v[p] += k * f.v[p] }
  }
  const sp: [number, number][] = []
  for (let p = 0; p < u.length; p++) if (base.bright[p] >= base.brightCut) sp.push([Math.hypot(u[p], v[p]), base.bright[p]])
  sp.sort((x, y) => x[0] - y[0])
  const tot = sp.reduce((a, x) => a + x[1], 0)
  let acc = 0, speed = 0
  for (const [d, w] of sp) { acc += w; if (acc >= 0.8 * tot) { speed = d; break } }
  return { ...base, u, v, speed: speed * (n / m) }
}

/**
 * In-between image at fraction t (0 = A, 1 = B): A carried forward by t of the motion and B carried
 * back by the rest, cross-faded. out may be reused between calls.
 */
export function tween(A: Float32Array, B: Float32Array, n: number, t: number, flow: Flow | null, out?: Float32Array): Float32Array {
  const o = out && out.length === n * n ? out : new Float32Array(n * n)
  if (!flow) {
    for (let p = 0; p < o.length; p++) o[p] = (1 - t) * A[p] + t * B[p]
    return o
  }
  const { m, u, v } = flow
  const k = m / n, K = n / m
  for (let r = 0; r < n; r++) {
    const fy = (r + 0.5) * k - 0.5
    for (let c = 0; c < n; c++) {
      const fx = (c + 0.5) * k - 0.5
      const du = sample(u, m, fx, fy) * K, dv = sample(v, m, fx, fy) * K
      const a = sample(A, n, c - t * du, r - t * dv)
      const b = sample(B, n, c + (1 - t) * du, r + (1 - t) * dv)
      o[r * n + c] = (1 - t) * a + t * b
    }
  }
  return o
}

/** Arrows for drawing the motion: start (x, y) and displacement, in full-grid pixels, rows from the south edge. */
export function flowArrows(flow: Flow, n: number, step: number, k = 1): { x: number; y: number; dx: number; dy: number }[] {
  const out: { x: number; y: number; dx: number; dy: number }[] = []
  const { m, u, v } = flow
  const K = n / m
  for (let r = step / 2; r < n; r += step) {
    for (let c = step / 2; c < n; c += step) {
      const fx = (c + 0.5) / K - 0.5, fy = (r + 0.5) / K - 0.5
      if (sample(flow.bright, m, fx, fy) < flow.brightCut) continue // faint areas: motion there is mostly noise
      const dx = sample(u, m, fx, fy) * K * k, dy = sample(v, m, fx, fy) * K * k
      if (Math.hypot(dx, dy) < 0.4) continue
      out.push({ x: c + 0.5, y: r + 0.5, dx, dy })
    }
  }
  return out
}
