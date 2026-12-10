import { useEffect, useRef, useState } from 'react'
import type { Dataset } from './imaging'

export interface Series {
  id: string
  name: string
  color: string
  v: number[] // normalised brightness per frame (1 = the box's median), NaN where uncovered
  e: number[] // 1-sigma error, same units
  bold?: boolean
}

/** Brightness of each box over the frames, evenly spaced like the timeline. Click to jump to a frame. */
export default function LightCurveChart({ ds, series, trend, idx, onPick, real }: {
  ds: Dataset
  real?: boolean // place frames at their real dates (like the timeline) instead of evenly
  series: Series[]
  trend: number[] | null // shared trend of the reference boxes
  idx: number
  onPick: (i: number) => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(600)
  const [hoverI, setHoverI] = useState<number | null>(null)
  useEffect(() => {
    const el = ref.current!
    const ro = new ResizeObserver(() => setW(Math.max(200, el.clientWidth)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const H = 150, padL = 36, padR = 8, padT = 8, padB = 18
  const F = ds.frames.length
  const ys = ds.frames.map((f) => f.year)
  const y0 = Math.floor(ys[0]), y1 = Math.max(y0 + 1, Math.ceil(ys[F - 1] + 1e-9))
  const x = (i: number) => padL + (real ? (ys[i] - y0) / (y1 - y0) : (i + 0.5) / F) * (w - padL - padR)

  // y range from the plotted values, robust to a few wild points, always including 1.
  const all = series.flatMap((s) => s.v).concat(trend ?? []).filter(Number.isFinite).sort((a, b) => a - b)
  const q = (p: number) => (all.length ? all[Math.min(all.length - 1, Math.floor(p * (all.length - 1)))] : 1)
  let lo = Math.min(0.8, q(0.01)), hi = Math.max(1.2, q(0.99))
  lo = Math.max(0, lo - 0.05 * (hi - lo)); hi = hi + 0.05 * (hi - lo)
  const y = (v: number) => padT + (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * (H - padT - padB)
  const ticks = [lo, 1, hi].filter((t, k, a) => k === 0 || Math.abs(t - a[k - 1]) > 0.08 * (hi - lo))

  const path = (v: number[]) => {
    let d = '', pen = false
    v.forEach((val, i) => {
      if (!Number.isFinite(val)) { pen = false; return }
      d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(val).toFixed(1)}`
      pen = true
    })
    return d
  }

  let lastLabel = -1e9
  const years: { key: string; yr: string; px: number }[] = real
    ? (() => {
      const step = Math.max(1, Math.ceil((y1 - y0) / Math.max(1, (w - padL - padR) / 40)))
      const out = []
      for (let yr = y0; yr <= y1; yr += step) out.push({ key: String(yr), yr: String(yr), px: padL + ((yr - y0) / (y1 - y0)) * (w - padL - padR) })
      return out
    })()
    : ds.frames
      .map((f, i) => ({ i, yr: f.date.slice(0, 4) }))
      .filter((v, k, a) => k === 0 || v.yr !== a[k - 1].yr)
      .filter(({ i }) => { const ok = x(i) - lastLabel > 34; if (ok) lastLabel = x(i); return ok })
      .map(({ i, yr }) => ({ key: yr, yr, px: x(i) }))

  const pick = (e: React.MouseEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect()
    const mx = e.clientX - r.left
    if (mx < padL - 4) return null
    let best = 0
    for (let i = 1; i < F; i++) if (Math.abs(x(i) - mx) < Math.abs(x(best) - mx)) best = i
    return best
  }
  const hi_ = hoverI ?? idx
  const errBars = F <= 300

  return (
    <div className="lc" ref={ref}>
      <svg
        width={w} height={H}
        onMouseMove={(e) => setHoverI(pick(e))}
        onMouseLeave={() => setHoverI(null)}
        onClick={(e) => { const i = pick(e); if (i !== null) onPick(i) }}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} x2={w - padR} y1={y(t)} y2={y(t)} className={t === 1 ? 'lc-one' : 'lc-grid'} />
            <text x={padL - 4} y={y(t) + 3} textAnchor="end">{t.toFixed(2)}</text>
          </g>
        ))}
        {years.map(({ key, yr, px }) => <text key={key} x={px} y={H - 4} textAnchor="middle">{yr}</text>)}
        <line x1={x(idx)} x2={x(idx)} y1={padT} y2={H - padB} className="lc-now" />
        {trend && <path d={path(trend)} className="lc-trend" />}
        {series.map((s) => (
          <g key={s.id} stroke={s.color} fill={s.color} opacity={s.bold === false ? 0.45 : 1}>
            {errBars && s.v.map((v, i) => Number.isFinite(v) && Number.isFinite(s.e[i])
              ? <line key={i} x1={x(i)} x2={x(i)} y1={y(v - s.e[i])} y2={y(v + s.e[i])} strokeWidth={1} opacity={0.5} />
              : null)}
            <path d={path(s.v)} fill="none" strokeWidth={s.bold ? 2 : 1.25} />
            {s.v.map((v, i) => Number.isFinite(v) ? <circle key={i} cx={x(i)} cy={y(v)} r={F > 150 ? 1.5 : 2.2} stroke="none" /> : null)}
          </g>
        ))}
      </svg>
      <div className="lc-readout">
        {ds.frames[hi_].date.slice(0, 10)} · frame {hi_ + 1}
        {series.map((s) => (
          <span key={s.id} style={{ color: s.color }}>
            {' '}· {s.name} {Number.isFinite(s.v[hi_]) ? `${s.v[hi_].toFixed(2)} ± ${s.e[hi_].toFixed(2)}` : 'not covered'}
          </span>
        ))}
        {trend && <span className="lc-trend-label"> · reference trend {trend[hi_].toFixed(2)}</span>}
      </div>
    </div>
  )
}
