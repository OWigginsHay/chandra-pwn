import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Viewer, { type Overlays } from './Viewer'
import LightCurveChart, { type Series } from './LightCurveChart'
import {
  DEFAULT_SETTINGS, Renderer, cmapGradient, loadDataset, wrap, whiteToSlider, sliderToWhite, fmtPct,
  REGION_COLORS, correlate, gridToSky, normalise, predictWidth, referenceTrend, skyToGrid,
  type Band, type BoxAlign, type CmapName, type Curve, type Dataset, type Region, type Settings, type Stretch, type Tween,
} from './imaging'
import { api, type Job } from './api'

function Seg<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div className="seg">
      {options.map(([v, label]) => (
        <button key={v} className={v === value ? 'on' : ''} onClick={() => onChange(v)}>{label}</button>
      ))}
    </div>
  )
}

function Slider({ label, value, min, max, step, onChange, fmt }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; fmt?: (v: number) => string
}) {
  return (
    <label className="slider">
      <span>{label}<b>{fmt ? fmt(value) : value}</b></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}

// ---------- time helpers: fractional frame position <-> decimal year ----------

function posToYear(ys: number[], pos: number): number {
  const F = ys.length
  const i = Math.max(0, Math.min(F - 1, Math.floor(pos)))
  if (i >= F - 1) return ys[F - 1]
  return ys[i] + (pos - i) * (ys[i + 1] - ys[i])
}

function yearToPos(ys: number[], y: number): number {
  const F = ys.length
  if (y <= ys[0]) return 0
  if (y >= ys[F - 1]) return F - 1
  let lo = 0, hi = F - 1 // last i with ys[i] <= y
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ys[mid] <= y) lo = mid; else hi = mid }
  const dt = ys[lo + 1] - ys[lo]
  return lo + (dt > 0 ? (y - ys[lo]) / dt : 0)
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
function fmtYear(y: number, withDay = true): string {
  const yr = Math.floor(y)
  const start = Date.UTC(yr, 0, 1), end = Date.UTC(yr + 1, 0, 1)
  const d = new Date(start + (y - yr) * (end - start))
  return withDay ? `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${yr}` : `${MONTHS[d.getUTCMonth()]} ${yr}`
}
function fmtSpan(years: number): string {
  if (years >= 1) return `${years.toFixed(1)} years`
  const days = years * 365.25
  return days >= 45 ? `${(days / 30.44).toFixed(1)} months` : `${Math.round(days)} days`
}
function fmtRate(yps: number): string {
  if (yps >= 1) return `${yps.toFixed(yps >= 3 ? 0 : 1)} yr/s`
  if (yps * 12 >= 1) return `${(yps * 12).toFixed(1)} months/s`
  return `${(yps * 52.18).toFixed(1)} weeks/s`
}

/**
 * Timeline. Real dates: frames sit where they were taken, with year ticks. Even steps: frames
 * evenly spaced. Click or drag to move; in real-date mode a click near a frame snaps to it.
 */
function Timeline({ ds, pos, real, onSeek, excluded }: {
  ds: Dataset; pos: number; real: boolean; onSeek: (pos: number) => void; excluded: Set<number>
}) {
  const F = ds.frames.length
  const ys = ds.frames.map((f) => f.year)
  const y0 = Math.floor(ys[0]), y1 = Math.max(y0 + 1, Math.ceil(ys[F - 1] + 1e-9))
  const x = (i: number) => (real ? ((ys[i] - y0) / (y1 - y0)) * 100 : ((i + 0.5) / F) * 100)
  const cur = real ? ((posToYear(ys, pos) - y0) / (y1 - y0)) * 100 : ((pos + 0.5) / F) * 100
  const axis = useRef<HTMLDivElement>(null)

  let ticks: { key: string; label: string; at: number }[]
  if (real) {
    const step = Math.max(1, Math.ceil((y1 - y0) / 16))
    ticks = []
    for (let y = y0; y <= y1; y += step) ticks.push({ key: String(y), label: String(y), at: ((y - y0) / (y1 - y0)) * 100 })
  } else {
    let last = -1e9
    ticks = ds.frames
      .map((f, i) => ({ i, y: f.date.slice(0, 4) }))
      .filter((v, k, a) => k === 0 || v.y !== a[k - 1].y)
      .filter(({ i }) => { const ok = x(i) - last > 4; if (ok) last = x(i); return ok })
      .map(({ i, y }) => ({ key: y, label: y, at: x(i) }))
  }

  const seek = (clientX: number) => {
    const r = axis.current!.getBoundingClientRect()
    const fr = Math.min(1, Math.max(0, (clientX - r.left) / r.width))
    if (!real) { onSeek(Math.min(F - 1, Math.floor(fr * F))); return }
    let best = 0
    for (let i = 1; i < F; i++) if (Math.abs(x(i) - fr * 100) < Math.abs(x(best) - fr * 100)) best = i
    if (Math.abs(x(best) - fr * 100) * r.width / 100 < 6) onSeek(best)
    else onSeek(yearToPos(ys, y0 + fr * (y1 - y0)))
  }
  const w = real ? '4px' : `calc(${100 / F}% - ${F > 60 ? 1 : 4}px)`
  return (
    <div className="timeline">
      <div
        className="axis" ref={axis}
        onMouseDown={(e) => seek(e.clientX)}
        onMouseMove={(e) => { if (e.buttons === 1) seek(e.clientX) }}
      >
        {ticks.map((t) => <span key={t.key} className="tick" style={{ left: `${t.at}%` }}>{t.label}</span>)}
        {ds.frames.map((f, i) => (
          <div
            key={f.obsid}
            className={`mark ${Math.round(pos) === i && Math.abs(pos - i) < 0.002 ? 'on' : ''} ${excluded.has(f.obsid) ? 'excluded' : ''}`}
            style={{ left: `${x(i)}%`, width: w }}
            title={`${f.date.slice(0, 10)} · ObsID ${f.obsid}${excluded.has(f.obsid) ? ' · left out of the stack' : ''}`}
          />
        ))}
        <div className="playhead" style={{ left: `${cur}%` }} />
      </div>
    </div>
  )
}

/** Box centre snapped so its edges fall on pixel edges (same rule as the viewer). */
const snap = (v: number, size: number) => (Math.round(size) % 2 ? Math.floor(v) + 0.5 : Math.round(v))

/** Frames whose reference trend is less certain than this keep their brightness (correction would add noise). */
const MAX_TREND_ERR = 0.05
/** Gaps longer than this (years) are flagged as guesses. */
const STEADY_GAP = 1

type View = 'lapse' | 'stack' | 'changes'

export default function TimelapseView({ setId, onBack }: { setId: string; onBack: () => void }) {
  const [ds, setDs] = useState<Dataset | null>(null)
  const [progress, setProgress] = useState<[number, number]>([0, 0])
  const [error, setError] = useState<string | null>(null)
  const [s, setS] = useState<Settings>(DEFAULT_SETTINGS)
  const [pos, setPos] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [realTime, setRealTime] = useState(true)
  const [fps, setFps] = useState(3)
  const [yps, setYps] = useState(1) // years per second in real-date mode
  const [hold, setHold] = useState(0.3) // seconds to pause on each real observation
  const [how, setHow] = useState<Tween>('motion')
  const [showArrows, setShowArrows] = useState(false)
  const [view, setView] = useState<View>('lapse')
  const [overlays, setOverlays] = useState<Overlays>({ compass: true, scale: true, marker: false, pixels: false, regions: true })
  const [hover, setHover] = useState<{ col: number; row: number } | null>(null)
  const [alignJob, setAlignJob] = useState<Job | null>(null)
  const [reloadKey, setReloadKey] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [regions, setRegions] = useState<Region[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [regionErr, setRegionErr] = useState<string | null>(null)
  const regionsFor = useRef<string | null>(null) // set id whose boxes are loaded; saving waits for this
  const [boxAlign, setBoxAlign] = useState<BoxAlign | null>(null)
  const [boxBusy, setBoxBusy] = useState(false)
  const [excluded, setExcluded] = useState<Set<number>>(new Set()) // ObsIDs left out of the stack
  const [harmCut, setHarmCut] = useState(1.5)
  const [pendingCut, setPendingCut] = useState(false) // leave out blurred frames once quality is measured
  const [pendingBoxFix, setPendingBoxFix] = useState(false) // run the box fix after a server alignment reload
  const [flowDone, setFlowDone] = useState(0)
  const [recording, setRecording] = useState(false)
  const recRef = useRef<MediaRecorder | null>(null)

  useEffect(() => {
    loadDataset(`/sets/${setId}`, (d, t) => setProgress([d, t])).then(setDs).catch((e) => setError(String(e)))
  }, [setId, reloadKey])

  const renderer = useMemo(() => (ds ? new Renderer(ds) : null), [ds])
  const count = ds?.frames.length ?? 1
  const ys = useMemo(() => ds?.frames.map((f) => f.year) ?? [0], [ds])
  // Start real-date playback at about 20 seconds for the whole span.
  useEffect(() => {
    if (!ds) return
    const span = ys[ys.length - 1] - ys[0]
    if (span > 0) setYps(Math.pow(10, Math.round(Math.log10(span / 20) * 10) / 10))
  }, [ds]) // eslint-disable-line react-hooks/exhaustive-deps

  const fixOn = s.aligned // one switch for every fix: image alignment, box alignment, brightness
  const boxOn = fixOn && !!boxAlign
  renderer?.setFrameTransforms(boxOn ? boxAlign!.fits.map((f) => f.m) : null) // idempotent; before curves and drawing
  const showStack = view === 'stack'
  const fi = Math.floor(pos), ft = pos - fi
  // The frame the side panel and boxes refer to: the one shown, or the nearer one when in between.
  const idx = wrap(how === 'cut' || ft < 0.5 ? fi : fi + 1, count)
  const between = !showStack && how !== 'cut' && ft > 0.002 && ft < 0.998 && fi < count - 1

  // ----- boxes: load, save, light curves, reference trend -----
  useEffect(() => {
    if (!ds) return
    regionsFor.current = null
    setBoxAlign(null)
    setExcluded(new Set())
    api.regions(ds.id).then(({ regions: rs, box_align, stack_exclude }) => {
      if (box_align && box_align.fits?.length === ds.frames.length) setBoxAlign(box_align)
      setExcluded(new Set(stack_exclude ?? []))
      // Sky position wins, so boxes stay on their source if the grid is ever rebuilt.
      setRegions(rs.map((r) => {
        const g = r.ra !== undefined && r.dec !== undefined ? skyToGrid(ds, r.ra, r.dec) : null
        return g ? { ...r, x: snap(g.x, r.w), y: snap(g.y, r.h) } : r
      }))
      regionsFor.current = ds.id
    }).catch(() => { setRegions([]); regionsFor.current = ds.id })
  }, [ds])

  useEffect(() => {
    if (!ds || regionsFor.current !== ds.id) return
    const t = setTimeout(() => {
      api.saveRegions(ds.id, regions.map((r) => ({ ...r, ...(gridToSky(ds, r.x, r.y) ?? {}) })), boxAlign, [...excluded])
        .then(() => setRegionErr(null))
        .catch((e) => setRegionErr(String((e as Error).message ?? e)))
    }, 500)
    return () => clearTimeout(t)
  }, [regions, ds, boxAlign, excluded])

  const curves = useMemo(() => {
    const out: Record<string, Curve> = {}
    if (!renderer) return out
    const g = renderer.curveGroup(s)
    for (const r of regions) out[r.id] = renderer.lightCurve(r, g, s.aligned, s.expCorr)
    return out
  }, [renderer, regions, s.band, s.aligned, s.expCorr, boxOn, boxAlign]) // eslint-disable-line react-hooks/exhaustive-deps

  const refs = regions.filter((r) => r.ref && curves[r.id])
  const trend = useMemo(() => (refs.length ? referenceTrend(refs.map((r) => curves[r.id])) : null),
    [curves, refs.map((r) => r.id).join(',')]) // eslint-disable-line react-hooks/exhaustive-deps

  /** r between each box and the trend of the *other* reference boxes. */
  const corr = useMemo(() => {
    const out: Record<string, number> = {}
    for (const r of regions) {
      const others = refs.filter((q) => q.id !== r.id)
      if (!others.length || !curves[r.id]) { out[r.id] = NaN; continue }
      const t = referenceTrend(others.map((q) => curves[q.id]))
      out[r.id] = correlate(normalise(curves[r.id]).v, t.factor.map((v, i) => (t.covered[i] ? v : NaN)))
    }
    return out
  }, [curves, regions]) // eslint-disable-line react-hooks/exhaustive-deps

  const quality = useMemo(
    () => (renderer && refs.length ? renderer.frameQuality(refs, s.aligned) : null),
    [renderer, refs.map((r) => `${r.id}:${r.x}:${r.y}:${r.w}`).join(','), s.aligned, boxOn, boxAlign], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const keep = useMemo(() => (ds ? ds.frames.map((f) => !excluded.has(f.obsid)) : []), [ds, excluded])
  renderer?.setStackKeep(keep.some((k) => k) ? keep : null) // never an empty stack
  const toggleFrame = (obsid: number) => setExcluded((x) => { const y = new Set(x); if (y.has(obsid)) y.delete(obsid); else y.add(obsid); return y })

  // Brightness fix: part of the box fix, with 2 or more reference boxes, only in frames where the trend is well measured.
  const scaleOn = boxOn && refs.length >= 2 && !!trend
  const factor = useMemo(() => (scaleOn ? trend!.factor.map((v, i) => (trend!.covered[i] && trend!.err[i] < MAX_TREND_ERR ? v : 1)) : null), [scaleOn, trend])
  renderer?.setFrameScale(factor) // idempotent; must run before drawing
  const version = JSON.stringify(s) + (renderer?.frameScaleKey ?? '') + (showStack ? '|stack' : '') + how
  const getImage = useCallback(
    (p: number) => (showStack ? renderer!.stackCanvas(s) : renderer!.tweenCanvas(s, p, how)),
    [renderer, s, version, how, showStack], // eslint-disable-line react-hooks/exhaustive-deps
  )

  // When a quality measurement arrives after a box fix, leave out the frames that blur the stack.
  useEffect(() => {
    if (!pendingCut || !quality || !ds) return
    setPendingCut(false)
    setExcluded(new Set(ds.frames.filter((_, i) => quality.frames[i].harm > harmCut).map((f) => f.obsid)))
  }, [pendingCut, quality]) // eslint-disable-line react-hooks/exhaustive-deps

  const runBoxFix = () => {
    if (!renderer) return
    const use = regions.filter((r) => r.ref)
    if (!use.length) return
    setBoxBusy(true)
    setTimeout(() => { // let the button show "Fixing…" first
      try {
        renderer.setFrameTransforms(null) // measure from the raw frames
        setBoxAlign(renderer.boxAlign(use, 'affine', true)) // the fit only uses rotation or stretch where the data clearly need it
        setS((p) => ({ ...p, aligned: true }))
        setPendingCut(true)
      } finally { setBoxBusy(false) }
    }, 20)
  }

  // After a server alignment reloads the set, finish the job with the boxes.
  useEffect(() => {
    if (!pendingBoxFix || !renderer || !ds || regionsFor.current !== ds.id) return
    setPendingBoxFix(false)
    if (regions.some((r) => r.ref)) runBoxFix()
  }, [pendingBoxFix, renderer, regions]) // eslint-disable-line react-hooks/exhaustive-deps

  // Work out the motion between frames in the background, nearest first.
  useEffect(() => {
    if (!renderer || how !== 'motion' || showStack) return
    let stop = false
    const F = count
    const order = Array.from({ length: F - 1 }, (_, i) => i)
      .sort((a, b) => Math.abs(a - Math.floor(pos)) - Math.abs(b - Math.floor(pos)))
      .slice(0, F <= 41 ? F : 12)
    const step = () => {
      if (stop) return
      const pending = order.find((i) => !renderer.hasSteady(s, i))
      setFlowDone(order.filter((i) => renderer.hasSteady(s, i)).length)
      if (pending === undefined) return
      renderer.flow(s, renderer.missingFor(s, pending)!) // one pair per step keeps the page responsive
      setTimeout(step, 15)
    }
    const t = setTimeout(step, 50)
    return () => { stop = true; clearTimeout(t) }
  }, [renderer, how, showStack, version, Math.floor(pos / 10)]) // eslint-disable-line react-hooks/exhaustive-deps

  const pair = Math.min(Math.max(0, fi), count - 2)
  const flowInfo = useMemo(
    () => (renderer && how === 'motion' && count > 1 && renderer.hasSteady(s, pair) ? { raw: renderer.flow(s, pair)!, steady: renderer.steady(s, pair)! } : null),
    [renderer, how, pair, version, flowDone], // eslint-disable-line react-hooks/exhaustive-deps
  )
  // Arrows show where material goes over a span chosen so the faster bright features move about 10 pixels.
  const arrowYears = useMemo(() => {
    if (!flowInfo || !ds) return 0
    const perYear = flowInfo.steady.speed / Math.max(1e-6, ds.frames[pair + 1].year - ds.frames[pair].year)
    const nice = [1 / 52, 1 / 12, 0.25, 0.5, 1, 2, 5, 10, 20, 50]
    return nice.find((y) => perYear * y >= 6) ?? 50
  }, [flowInfo, ds, pair])
  const arrows = useMemo(
    () => (renderer && showArrows && how === 'motion' && !showStack && count > 1 && flowInfo ? renderer.motionArrows(s, pair, Math.max(6, Math.round(ds!.size / 40)), arrowYears) : undefined),
    [renderer, showArrows, how, showStack, pair, flowInfo, version, arrowYears], // eslint-disable-line react-hooks/exhaustive-deps
  )

  const addRegion = (x: number, y: number) => {
    if (!ds) return
    let size = Math.max(3, Math.round(6 / ds.pixel_arcsec))
    if (size % 2 === 0) size++
    const used = new Set(regions.map((r) => r.name))
    let k = regions.length + 1
    while (used.has(`Box ${k}`)) k++
    const id = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
    const color = REGION_COLORS[(k - 1) % REGION_COLORS.length]
    setRegions((rs) => [...rs, { id, name: `Box ${k}`, x: snap(x, size), y: snap(y, size), w: size, h: size, ref: false, color }])
    setSelected(id)
  }
  const updateRegion = (id: string, patch: Partial<Region>) => setRegions((rs) => rs.map((r) => (r.id === id ? { ...r, ...patch } : r)))
  const removeRegion = (id: string) => { setRegions((rs) => rs.filter((r) => r.id !== id)); setSelected((x) => (x === id ? null : x)) }
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setS((p) => ({ ...p, [k]: v }))
  const seek = (p: number) => { setPlaying(false); setPos(p) }

  // ----- playback -----
  const holdLeft = useRef(0)
  const posRef = useRef(pos)
  posRef.current = pos
  useEffect(() => {
    if (!playing) return
    let raf = 0
    // Take the start time from the first animation frame. performance.now() can be
    // later than that frame's timestamp, which made the first step negative (frame -1).
    let last: number | null = null
    const finish = () => {
      if (recRef.current) { recRef.current.stop(); recRef.current = null; setPlaying(false); return true }
      return false
    }
    const advance = (p: number, dt: number): number => {
      if (!realTime) {
        const q = p + dt * fps
        if (q >= count) return finish() ? count - 1 : 0
        return q
      }
      if (holdLeft.current > 0) { holdLeft.current -= dt; return p }
      if (p >= count - 1) { if (finish()) return p; holdLeft.current = 0.8; return 0 } // pause on the last frame, then loop
      const yn = posToYear(ys, p) + dt * yps
      // Stop briefly on each real observation passed, so none flashes by unseen.
      const k = Math.floor(p) + 1
      if (hold > 0 && k < count && ys[k] <= yn) { holdLeft.current = hold; return k }
      return yearToPos(ys, yn)
    }
    const tick = (now: number) => {
      const dt = last === null ? 0 : Math.min(0.25, Math.max(0, (now - last) / 1000))
      last = now
      const p = advance(posRef.current, dt)
      if (p !== posRef.current) { posRef.current = p; setPos(p) }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, fps, yps, hold, realTime, count, ys])

  // keyboard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      if (e.code === 'Space') { e.preventDefault(); setPlaying((p) => !p) }
      if (e.code === 'ArrowRight') seek((Math.floor(pos + 1e-6) + 1) % count)
      if (e.code === 'ArrowLeft') seek((Math.ceil(pos - 1e-6) - 1 + count) % count)
      if (e.code === 'Delete' && selected) removeRegion(selected)
      if (e.code === 'Escape') setSelected(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [count, selected, pos]) // eslint-disable-line react-hooks/exhaustive-deps

  if (error) return <div className="loading">Could not load data: {error}<button onClick={onBack}>← Back to search</button></div>
  if (!ds || !renderer) {
    return (
      <div className="loading">
        <div>Loading Chandra observations… {progress[0]} / {progress[1]}</div>
        <div className="bar"><div style={{ width: `${progress[1] ? (progress[0] / progress[1]) * 100 : 0}%` }} /></div>
      </div>
    )
  }

  const f = ds.frames[idx]
  const values = hover ? renderer.valueAt(s, idx, hover.col, hover.row) : []
  const offX = hover ? -(hover.col + 0.5 - ds.size / 2) * ds.pixel_arcsec : 0
  const offY = hover ? (hover.row + 0.5 - ds.size / 2) * ds.pixel_arcsec : 0
  const isDiff = s.mode !== 'frame'
  const yearNow = posToYear(ys, how === 'cut' ? Math.floor(pos) : pos)
  const gap = count > 1 ? ys[pair + 1] - ys[pair] : 0

  const runAlign = async () => {
    try {
      let j = await api.align(ds.id)
      setAlignJob(j)
      while (j.status === 'running') {
        await new Promise((r) => setTimeout(r, 1500))
        try { j = await api.job(j.id) } catch { j = { ...j, status: 'failed', message: 'The server restarted; click Fix again.' } }
        setAlignJob(j)
      }
      if (j.status === 'done') setReloadKey((k) => k + 1) // load the re-binned frames
      else setPendingBoxFix(false)
    } catch (e) {
      setPendingBoxFix(false)
      setAlignJob({ id: '', status: 'failed', done: 0, total: 0, current: null, message: String((e as Error).message ?? e), log: [], set_id: null })
    }
  }
  const fixAll = () => {
    if (!ds.registered && ds.id !== 'vela-pulsar-curated') { setPendingBoxFix(true); runAlign(); return }
    runBoxFix()
  }

  const savePng = () => {
    const a = document.createElement('a')
    a.download = `${ds.id}_${showStack ? 'stack' : yearNow.toFixed(3)}.png`
    a.href = canvasRef.current!.toDataURL('image/png')
    a.click()
  }

  const recordVideo = () => {
    const c = canvasRef.current
    if (!c || recording) return
    const types = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t)) ?? ''
    const rec = new MediaRecorder(c.captureStream(30), { mimeType, videoBitsPerSecond: 8e6 })
    const chunks: Blob[] = []
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data) }
    rec.onstop = () => {
      setRecording(false)
      const a = document.createElement('a')
      a.download = `${ds.id}_timelapse.webm`
      a.href = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' }))
      a.click()
    }
    if (view === 'stack') setView('lapse')
    holdLeft.current = 0.5
    setPos(0)
    recRef.current = rec
    rec.start(500)
    setRecording(true)
    setPlaying(true)
  }
  const stopRecording = () => { recRef.current?.stop(); recRef.current = null; setPlaying(false) }

  // Label drawn on the image (and into videos).
  const label = showStack ? 'Full stack' : fmtYear(yearNow)
  const sublabel = showStack
    ? `${count - excluded.size} observations, ${fmtYear(ys[0], false)} – ${fmtYear(ys[count - 1], false)}`
    : between
      ? `${how === 'motion' ? 'motion' : 'fade'} between observations${gap > 1 ? ` · ${fmtSpan(gap)} gap, a guess` : ''}`
      : `ObsID ${f.obsid}`

  const harmCount = quality ? ds.frames.filter((_, i) => quality.frames[i].harm > harmCut).length : 0
  const trendFixed = factor ? factor.filter((v) => v !== 1).length : 0
  const muScale = ds.pixel_arcsec

  return (
    <div className="app">
      <header>
        <button onClick={onBack}>← Search</button>
        <div>
          <h1>{ds.title}</h1>
          <p>
            {count} Chandra observations, {ds.frames[0].date.slice(0, 4)}–{ds.frames[count - 1].date.slice(0, 4)}.
            {' '}RA {ds.ra_hms} Dec {ds.dec_dms}, {(ds.size * ds.pixel_arcsec / 60).toFixed(1)}′ field, north up.
          </p>
        </div>
      </header>

      <main>
        <section className="stage">
          <Viewer
            n={ds.size} pixelArcsec={ds.pixel_arcsec} distancePc={ds.distance_pc} pos={pos}
            getImage={getImage} version={version} label={label} sublabel={sublabel} arrows={arrows}
            overlays={overlays} onHover={setHover} canvasRef={canvasRef}
            regions={regions} selectedRegion={selected} onAddRegion={addRegion} onRemoveRegion={removeRegion}
            onMoveRegion={(id, x, y) => updateRegion(id, { x, y })} onSelectRegion={setSelected}
          />
          <div className="readout">
            {hover
              ? <>Δ RA {offX >= 0 ? '+' : ''}{offX.toFixed(1)}″ · Δ Dec {offY >= 0 ? '+' : ''}{offY.toFixed(1)}″ · {values.map((v) => v.toFixed(2)).join(' / ')} counts/ks/pixel</>
              : <>Scroll to zoom, drag to pan, right-click to mark a box. Space plays, arrow keys step between observations.</>}
          </div>
          {regions.length > 0 && !showStack && (
            <LightCurveChart
              ds={ds} idx={idx} real={realTime} onPick={seek}
              trend={trend ? trend.factor.map((v, i) => (trend.covered[i] ? v : NaN)) : null}
              series={regions.filter((r) => curves[r.id]).map((r): Series => {
                const nm = normalise(curves[r.id])
                const k = (i: number) => factor?.[i] ?? 1
                return {
                  id: r.id, name: r.name, color: r.color,
                  v: nm.v.map((v, i) => v / k(i)), e: nm.e.map((v, i) => v / k(i)),
                  bold: selected ? r.id === selected : undefined,
                }
              })}
            />
          )}
        </section>

        <aside className="panel">
          {/* ---------- what is on screen ---------- */}
          {showStack ? (
            <div className="card frame-info">
              <div className="date">Full stack</div>
              <dl>
                <dt>Observations</dt><dd>{count - excluded.size} of {count}{excluded.size ? ` (${excluded.size} left out)` : ''}</dd>
                <dt>Exposure</dt><dd>{(ds.frames.reduce((a, x, i) => a + (keep[i] ? x.livetime : 0), 0) / 1000).toFixed(1)} ks</dd>
                <dt>Photons</dt><dd>{ds.frames.reduce((a, x, i) => a + (keep[i] ? x.counts.reduce((p, q) => p + q, 0) : 0), 0).toLocaleString()}</dd>
                {quality && <><dt>Point sources</dt><dd title="Predicted rms radius of the ref boxes' sources in this stack">{(predictWidth(quality, keep) * ds.pixel_arcsec).toFixed(2)}″ rms</dd></>}
              </dl>
            </div>
          ) : (
            <div className="card frame-info">
              <div className="date">{fmtYear(yearNow)}</div>
              {between ? (
                <dl>
                  <dt>Between</dt><dd>{fmtYear(ys[pair])} and {fmtYear(ys[pair + 1])}</dd>
                  <dt>Gap</dt><dd className={gap > 1 ? 'warn' : ''}>{fmtSpan(gap)}{gap > 1 ? ', so this is a guess' : ''}</dd>
                  <dt>Drawn by</dt><dd>{how === 'motion' ? 'moving material along the measured motion' : 'cross-fading'}</dd>
                </dl>
              ) : (
                <dl>
                  <dt>ObsID</dt><dd>{f.obsid}</dd>
                  <dt>Exposure</dt><dd>{(f.livetime / 1000).toFixed(1)} ks, {f.counts.reduce((a, b) => a + b, 0).toLocaleString()} photons</dd>
                  <dt>Frame</dt><dd>{idx + 1} of {count}</dd>
                  {quality && quality.frames[idx].boxes > 0 && (
                    <><dt>Sharpness</dt><dd className={quality.frames[idx].harm > harmCut ? 'warn' : ''}>
                      {quality.frames[idx].harm > harmCut ? 'blurred, ' : ''}harm {quality.frames[idx].harm.toFixed(2)}×</dd></>
                  )}
                  {excluded.has(f.obsid) && <><dt>Stack</dt><dd className="warn">left out</dd></>}
                  {f.align_reliable === false && !boxOn && <><dt>Alignment</dt><dd className="warn">poor match, not shifted</dd></>}
                </dl>
              )}
            </div>
          )}

          {/* ---------- view ---------- */}
          <div className="card">
            <h3>View</h3>
            <Seg<View>
              value={view}
              onChange={(v) => { setView(v); setPlaying(false); set('mode', v === 'changes' ? (s.mode === 'frame' ? 'diffMean' : s.mode) : 'frame') }}
              options={[['lapse', 'Time-lapse'], ['stack', 'Full stack'], ['changes', 'Changes']]}
            />
            {view === 'changes' && (
              <>
                <Seg value={s.mode as 'diffMean' | 'diffPrev'} onChange={(v) => set('mode', v)} options={[['diffMean', 'vs average'], ['diffPrev', 'vs previous']]} />
                <p className="hint">Orange is brighter than {s.mode === 'diffMean' ? 'the average of all dates' : 'the observation before'}, blue is fainter.</p>
                <div className="cbar" style={{ background: cmapGradient('diverging') }} />
                <Slider label="Contrast" value={s.diffGain} min={0.25} max={6} step={0.25} onChange={(v) => set('diffGain', v)} fmt={(v) => `${v}×`} />
              </>
            )}
            <Seg<Band> value={s.band} onChange={(v) => set('band', v)} options={[['all', 'All'], ['soft', 'Soft'], ['medium', 'Medium'], ['hard', 'Hard'], ['rgb', 'Colour']]} />
            {!isDiff && s.band !== 'rgb' && (
              <div className="cmaps">
                {(['gold', 'inferno', 'viridis', 'ice', 'gray'] as CmapName[]).map((c) => (
                  <button key={c} title={c} className={c === s.cmap ? 'on' : ''} style={{ background: cmapGradient(c) }} onClick={() => set('cmap', c)} />
                ))}
              </div>
            )}
            {!isDiff && (
              <>
                <Slider
                  label="Faint detail" value={Math.log10(s.strength ?? 1)} min={-1.5} max={1.5} step={0.05}
                  onChange={(v) => set('strength', Math.pow(10, v))} fmt={() => `${(s.strength ?? 1) >= 1 ? (s.strength ?? 1).toFixed(1) : (s.strength ?? 1).toFixed(2)}×`}
                />
                <Slider label="Brightest shown" value={whiteToSlider(s.white)} min={0} max={1} step={0.002} onChange={(t) => set('white', sliderToWhite(t))} fmt={() => `${fmtPct(s.white)}th pct`} />
              </>
            )}
            <Slider label="Smoothing" value={s.smooth} min={0} max={5} step={0.25} onChange={(v) => set('smooth', v)} fmt={(v) => (v === 0 ? 'off' : `${(v * ds.pixel_arcsec).toFixed(1)}″`)} />
            <details className="more">
              <summary>More image settings</summary>
              <div className="more-body">
                {!isDiff && <Seg<Stretch> value={s.stretch} onChange={(v) => set('stretch', v)} options={[['asinh', 'Asinh'], ['log', 'Log'], ['sqrt', 'Sqrt'], ['linear', 'Linear']]} />}
                {!isDiff && <Slider label="Black point" value={s.black} min={0} max={95} step={1} onChange={(v) => set('black', v)} fmt={(v) => `${v}th pct`} />}
                <Slider label="Blend neighbouring observations" value={s.window} min={0} max={3} step={1} onChange={(v) => set('window', v)} fmt={(v) => (v === 0 ? 'off' : `±${v}`)} />
                <label className="check" title={renderer.hasExposure ? 'Divides by how long each pixel was on a working detector, so chip edges and gaps stop showing as dark stripes' : 'This set was built without exposure maps'}>
                  <input type="checkbox" disabled={!renderer.hasExposure} checked={s.expCorr && renderer.hasExposure} onChange={(e) => set('expCorr', e.target.checked)} />
                  Correct for chip edges and gaps
                </label>
                {(['compass', 'scale', 'marker', 'pixels', 'regions'] as (keyof Overlays)[]).map((k) => (
                  <label key={k} className="check">
                    <input type="checkbox" checked={overlays[k]} onChange={(e) => setOverlays((o) => ({ ...o, [k]: e.target.checked }))} />
                    {{ compass: 'Compass', scale: 'Scale bar', marker: 'Centre marker', pixels: 'Show raw pixels', regions: 'Boxes' }[k]}
                  </label>
                ))}
                <button className="link" onClick={() => setS((p) => ({ ...DEFAULT_SETTINGS, aligned: p.aligned }))}>Reset image settings</button>
              </div>
            </details>
          </div>

          {/* ---------- motion between observations ---------- */}
          {how === 'motion' && !showStack && count > 1 && (
            <div className="card">
              <h3>Motion</h3>
              {flowInfo ? (() => {
                const sp = flowInfo.steady.speed * muScale // arcsec over this pair, steady velocity
                const perYr = gap > 0 ? sp / gap : 0
                return (
                  <p className="hint">
                    {fmtYear(ys[pair], false)} → {fmtYear(ys[pair + 1], false)}:{' '}
                    {flowInfo.raw.change < 1.3
                      ? 'no change beyond photon noise, so nothing is moved.'
                      : <>motion accounts for <b>{Math.round(flowInfo.raw.explained * 100)}%</b> of the change beyond photon noise. The rest is brightening or fading.</>}
                    {flowInfo.raw.change >= 1.3 && perYr > 0 && <> Fast bright features move about {perYr >= 1 ? `${perYr.toFixed(1)}″` : `${(perYr * 1000).toFixed(0)} mas`} per year{ds.distance_pc ? ` (about ${Math.round(4.74 * perYr * ds.distance_pc).toLocaleString()} km/s)` : ''}.</>}
                  </p>
                )
              })() : <p className="hint">Measuring motion… {flowDone} of {Math.min(count - 1, count <= 41 ? count - 1 : 12)} pairs.</p>}
              <label className="check">
                <input type="checkbox" checked={showArrows} onChange={(e) => setShowArrows(e.target.checked)} /> Show motion arrows
              </label>
              {showArrows && arrowYears > 0 && <p className="hint">Arrows show where material goes in {fmtSpan(arrowYears)} at its current speed.</p>}
              <p className="hint">
                Most of the field is assumed still. Material only moves where the photons clearly show it, and it keeps a steady speed over observations a few months apart.
                Anything else is cross-faded.
                {gap > STEADY_GAP && <span className="warn"> This gap is {fmtSpan(gap)} long. Features can change completely over that, so in-between frames here are a guess.</span>}
              </p>
            </div>
          )}

          {/* ---------- fixes ---------- */}
          <div className="card">
            <h3>Fix frames</h3>
            <ul className="status">
              <li className={ds.registered || ds.id === 'vela-pulsar-curated' ? 'ok' : ''}>
                {ds.registered
                  ? `Aligned to each other (typical shift ${ds.registered.median_shift_arcsec.toFixed(2)}″)`
                  : ds.id === 'vela-pulsar-curated' ? 'Aligned when the set was built' : 'Not aligned yet: uses Chandra’s pointing (0.5–1″ jitter)'}
              </li>
              <li className={boxAlign ? 'ok' : ''}>
                {boxAlign
                  ? `Fine-aligned on ${boxAlign.refs.length} ref box${boxAlign.refs.length > 1 ? 'es' : ''} (${boxAlign.fits.filter((x) => x.m).length} of ${count} frames)`
                  : refs.length ? `Not fine-aligned on boxes yet (${refs.length} ref box${refs.length > 1 ? 'es' : ''} ready)` : 'Fine alignment needs ref boxes'}
              </li>
              {boxAlign && (
                <li className={scaleOn ? 'ok' : ''}>
                  {scaleOn ? `Brightness evened out in ${trendFixed} of ${count} frames` : 'Brightness not evened out (needs 2 or more ref boxes)'}
                </li>
              )}
              {quality && (
                <li className={excluded.size ? 'ok' : ''}>
                  {excluded.size ? `${excluded.size} blurred frame${excluded.size > 1 ? 's' : ''} left out of the stack` : 'All frames used in the stack'}
                </li>
              )}
            </ul>
            <button className="primary" disabled={boxBusy || alignJob?.status === 'running' || (!!ds.registered && !refs.length)} onClick={fixAll}>
              {boxBusy || alignJob?.status === 'running' ? 'Fixing…' : boxAlign ? 'Fix again' : 'Fix frames'}
            </button>
            {alignJob?.status === 'running' && <div className="bar"><div style={{ width: `${(alignJob.done / Math.max(1, alignJob.total)) * 100}%` }} /></div>}
            {alignJob && alignJob.status !== 'done' && <div className="hint">{alignJob.message}</div>}
            <p className="hint">
              {refs.length
                ? 'Lines up every frame on your ref boxes to a fraction of a pixel, evens out frame brightness, and leaves blurred frames out of the stack.'
                : 'Right-click 3 or more steady point sources (stars) and tick ref on them. Fix frames then lines frames up on them, evens out brightness, and drops blurred frames from the stack.'}
            </p>
            <label className="check">
              <input type="checkbox" checked={s.aligned} onChange={(e) => set('aligned', e.target.checked)} />
              Apply fixes (untick to compare)
            </label>
            {quality && (
              <details className="more">
                <summary>Frames in the stack ({count - excluded.size} of {count})</summary>
                <div className="more-body">
                  <p className="hint">
                    <b>Blur</b>: how spread out the ref boxes' photons are, against their sharpest frames. <b>Off</b>: distance from the stack position.
                    <b> Harm</b>: how much the frame widens point sources in the stack (above 1 is worse than average).
                    Stack sharpness {(predictWidth(quality, keep) * ds.pixel_arcsec).toFixed(2)}″ rms now, {(predictWidth(quality, ds.frames.map(() => true)) * ds.pixel_arcsec).toFixed(2)}″ with every frame.
                  </p>
                  <Slider label="Leave out frames with harm above" value={harmCut} min={1} max={5} step={0.1} onChange={setHarmCut} fmt={(v) => `${v.toFixed(1)}×`} />
                  <div className="row">
                    <button onClick={() => setExcluded(new Set(ds.frames.filter((_, i) => quality.frames[i].harm > harmCut).map((x) => x.obsid)))}>Leave out {harmCount}</button>
                    <button disabled={!excluded.size} onClick={() => setExcluded(new Set())}>Use all</button>
                  </div>
                  <div className="qlist">
                    <div className="qrow qhead"><span /><span>Date</span><span>ObsID</span><span>Blur×</span><span>Off″</span><span>Harm×</span></div>
                    {ds.frames.map((fr, i) => ({ fr, i, q: quality.frames[i] }))
                      .sort((a, b) => (Number.isFinite(b.q.harm) ? b.q.harm : -1) - (Number.isFinite(a.q.harm) ? a.q.harm : -1))
                      .map(({ fr, i, q }) => (
                        <div key={fr.obsid} className={`qrow ${i === idx ? 'on' : ''} ${excluded.has(fr.obsid) ? 'out' : ''}`}
                          onClick={() => seek(i)} title={`${q.boxes} boxes, ${Math.round(q.photons)} photons`}>
                          <input type="checkbox" checked={!excluded.has(fr.obsid)} title="Use in the stack"
                            onClick={(e) => e.stopPropagation()} onChange={() => toggleFrame(fr.obsid)} />
                          <span title={fr.date.slice(0, 10)}>{fr.date.slice(2, 10)}</span>
                          <span>{fr.obsid}</span>
                          {q.boxes ? <>
                            <span>{q.blur.toFixed(2)}</span>
                            <span>{(q.mis * ds.pixel_arcsec).toFixed(2)}</span>
                            <span className={q.harm > harmCut ? 'warn' : ''}>{q.harm.toFixed(2)}</span>
                          </> : <span className="qnone">no ref box measurable</span>}
                        </div>
                      ))}
                  </div>
                  {ds.registered && <button className="link" disabled={alignJob?.status === 'running'} onClick={runAlign}>Redo image alignment</button>}
                  {boxAlign && <button className="link" onClick={() => { setBoxAlign(null); setExcluded(new Set()) }}>Remove box fixes</button>}
                </div>
              </details>
            )}
          </div>

          {/* ---------- boxes ---------- */}
          <div className="card">
            <h3>Boxes</h3>
            {regions.length === 0 && (
              <p className="hint">Right-click the image to put a box on a star, pulsar or bright knot. Its brightness over time appears under the image.</p>
            )}
            {regions.map((r) => (
              <div key={r.id} className={`region-row ${r.id === selected ? 'on' : ''}`} onClick={() => setSelected(r.id)}>
                <span className="swatch" style={{ background: r.color }} />
                <input className="region-name" value={r.name} onChange={(e) => updateRegion(r.id, { name: e.target.value })} />
                <label className="check" title="A steady source, used to fix the frames">
                  <input type="checkbox" checked={r.ref} onChange={(e) => updateRegion(r.id, { ref: e.target.checked })} /> ref
                </label>
                <input
                  className="region-size" type="number" min={1} max={120} step={0.5} title="Box size in arcseconds"
                  value={+(r.w * ds.pixel_arcsec).toFixed(1)}
                  onChange={(e) => {
                    const w = Math.max(1, Math.round(Number(e.target.value) / ds.pixel_arcsec))
                    if (w > 0) updateRegion(r.id, { w, h: w, x: snap(r.x, w), y: snap(r.y, w) })
                  }}
                />″
                <span className="region-r" title="How closely this box's brightness follows the other ref boxes (1 = exactly)">
                  {Number.isFinite(corr[r.id]) ? `r ${corr[r.id].toFixed(2)}` : ''}
                </span>
                <button className="link" title="Remove" onClick={(e) => { e.stopPropagation(); removeRegion(r.id) }}>×</button>
              </div>
            ))}
            {regions.length > 0 && (
              <p className="hint">
                The chart shows each box's brightness divided by its usual value. Tick <b>ref</b> on steady point sources.
                Drag a box to move it. Right-click it, or select it and press Delete, to remove it.
              </p>
            )}
            {regionErr && <p className="hint warn">{regionErr}</p>}
          </div>

          {/* ---------- save ---------- */}
          <div className="card">
            <h3>Save</h3>
            <div className="row">
              <button onClick={savePng}>Image (PNG)</button>
              {recording
                ? <button className="primary" onClick={stopRecording}>■ Stop recording</button>
                : <button disabled={showStack && count < 2} onClick={recordVideo} title="Plays once from the start with the current settings and saves a WebM video">Video of one loop</button>}
            </div>
          </div>

          <details className="about">
            <summary>How these frames were made</summary>
            <p>
              Each frame is one Chandra observation. Photons were binned onto one shared grid centred on RA {ds.ra_hms}, Dec {ds.dec_dms}
              {ds.align === 'peak' ? ', then shifted so the brightest source near the centre sits in the middle.' : ', using Chandra’s own pointing.'}
              {' '}Brightness is photons per second of exposure, divided by the exposure map where the set has one.
              Very bright point sources suffer pile-up (two photons counted as one).
            </p>
            <p>ObsIDs: {ds.frames.map((x) => x.obsid).join(', ')}.</p>
          </details>
        </aside>
      </main>

      <footer>
        <div className="transport">
          <button className="primary play" onClick={() => setPlaying((p) => !p)} disabled={recording}>{playing ? '❚❚ Pause' : '▶ Play'}</button>
          <button title="Previous observation" onClick={() => seek((Math.ceil(pos - 1e-6) - 1 + count) % count)}>◀</button>
          <button title="Next observation" onClick={() => seek((Math.floor(pos + 1e-6) + 1) % count)}>▶</button>
          <div className="tgroup">
            <span>Time</span>
            <Seg value={realTime ? 'real' : 'even'} onChange={(v) => setRealTime(v === 'real')} options={[['real', 'Real dates'], ['even', 'Even steps']]} />
          </div>
          <div className="tgroup">
            <span>In between</span>
            <Seg<Tween> value={how} onChange={setHow} options={[['motion', 'Motion'], ['fade', 'Fade'], ['cut', 'Hold']]} />
          </div>
          {realTime ? (
            <>
              <label className="tslider">
                <span>Speed <b>{fmtRate(yps)}</b></span>
                <input type="range" min={-2} max={1} step={0.05} value={Math.log10(yps)} onChange={(e) => setYps(Math.pow(10, Number(e.target.value)))} />
              </label>
              <label className="tslider">
                <span>Pause on each observation <b>{hold ? `${hold.toFixed(1)} s` : 'off'}</b></span>
                <input type="range" min={0} max={1.5} step={0.1} value={hold} onChange={(e) => setHold(Number(e.target.value))} />
              </label>
            </>
          ) : (
            <label className="tslider">
              <span>Speed <b>{fps} observations/s</b></span>
              <input type="range" min={0.5} max={12} step={0.5} value={fps} onChange={(e) => setFps(Number(e.target.value))} />
            </label>
          )}
          {recording && <span className="rec">● Recording</span>}
        </div>
        <Timeline ds={ds} pos={pos} real={realTime} onSeek={seek} excluded={excluded} />
      </footer>
    </div>
  )
}
