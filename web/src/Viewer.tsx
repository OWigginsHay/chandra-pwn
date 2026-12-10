import { useEffect, useRef, useState } from 'react'
import type { Region } from './imaging'

export interface Overlays {
  compass: boolean
  scale: boolean
  marker: boolean
  pixels: boolean
  regions: boolean
}

/** Box centre snapped so its edges fall on pixel edges. */
const snap = (v: number, size: number) => (Math.round(size) % 2 ? Math.floor(v) + 0.5 : Math.round(v))

interface Props {
  n: number
  pixelArcsec: number
  distancePc?: number // when known, the scale bar also shows AU (1 arcsec = distance in pc, in AU)
  pos: number
  getImage: (pos: number) => HTMLCanvasElement
  version: string
  label?: string // drawn top left (date), recorded in videos
  sublabel?: string
  arrows?: { x: number; y: number; dx: number; dy: number }[] // grid pixels, rows from the south edge
  overlays: Overlays
  onHover: (p: { col: number; row: number } | null) => void
  canvasRef?: React.RefObject<HTMLCanvasElement | null>
  regions?: Region[]
  selectedRegion?: string | null
  onAddRegion?: (x: number, y: number) => void
  onMoveRegion?: (id: string, x: number, y: number) => void
  onRemoveRegion?: (id: string) => void
  onSelectRegion?: (id: string | null) => void
}

interface View { zoom: number; cx: number; cy: number }

export default function Viewer({
  n, pixelArcsec, distancePc, pos, getImage, version, label, sublabel, arrows, overlays, onHover, canvasRef,
  regions = [], selectedRegion, onAddRegion, onMoveRegion, onRemoveRegion, onSelectRegion,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const ownCanvas = useRef<HTMLCanvasElement>(null)
  const cref = canvasRef ?? ownCanvas
  const [size, setSize] = useState(600)
  const [view, setView] = useState<View>({ zoom: 1, cx: n / 2, cy: n / 2 })
  const drag = useRef<{ x: number; y: number; cx: number; cy: number } | null>(null)
  const boxDrag = useRef<{ id: string; dx: number; dy: number; moved: boolean } | null>(null)
  const [overBox, setOverBox] = useState(false)

  useEffect(() => {
    const el = wrapRef.current!
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect()
      setSize(Math.max(200, Math.floor(Math.min(r.width, r.height))))
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const scale = (size / n) * view.zoom
  const toImg = (sx: number, sy: number) => ({ x: (sx - size / 2) / scale + view.cx, y: (sy - size / 2) / scale + view.cy })
  const local = (e: React.MouseEvent) => {
    const r = (e.target as HTMLElement).getBoundingClientRect()
    return { sx: e.clientX - r.left, sy: e.clientY - r.top }
  }
  /** Topmost box under a screen point, with a few screen pixels of slack for small boxes. */
  const boxAt = (sx: number, sy: number): Region | null => {
    if (!overlays.regions) return null
    const p = toImg(sx, sy)
    const gx = p.x, gy = n - p.y
    const slack = 4 / scale
    for (let i = regions.length - 1; i >= 0; i--) {
      const r = regions[i]
      if (Math.abs(gx - r.x) <= r.w / 2 + slack && Math.abs(gy - r.y) <= r.h / 2 + slack) return r
    }
    return null
  }

  useEffect(() => {
    const canvas = cref.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    canvas.width = size * dpr
    canvas.height = size * dpr
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, size, size)
    ctx.imageSmoothingEnabled = !overlays.pixels
    ctx.imageSmoothingQuality = 'high'

    const x0 = size / 2 - view.cx * scale
    const y0 = size / 2 - view.cy * scale
    ctx.drawImage(getImage(pos), x0, y0, n * scale, n * scale)

    ctx.strokeStyle = 'rgba(255,255,255,0.85)'
    ctx.fillStyle = 'rgba(255,255,255,0.9)'
    ctx.lineWidth = 1.5
    ctx.font = '12px system-ui, sans-serif'

    if (arrows?.length) {
      ctx.strokeStyle = 'rgba(120, 230, 255, 0.9)'
      ctx.lineWidth = 1.25
      ctx.beginPath()
      for (const a of arrows) {
        const sx = x0 + a.x * scale, sy = y0 + (n - a.y) * scale
        const ex = sx + a.dx * scale, ey = sy - a.dy * scale
        const L = Math.hypot(ex - sx, ey - sy)
        if (L < 1.5) continue
        ctx.moveTo(sx, sy); ctx.lineTo(ex, ey)
        const h = Math.min(5, L * 0.4), ang = Math.atan2(ey - sy, ex - sx)
        ctx.moveTo(ex, ey); ctx.lineTo(ex - h * Math.cos(ang - 0.45), ey - h * Math.sin(ang - 0.45))
        ctx.moveTo(ex, ey); ctx.lineTo(ex - h * Math.cos(ang + 0.45), ey - h * Math.sin(ang + 0.45))
      }
      ctx.stroke()
      ctx.strokeStyle = 'rgba(255,255,255,0.85)'
      ctx.lineWidth = 1.5
    }

    if (label) {
      ctx.textAlign = 'left'
      ctx.font = '600 15px system-ui, sans-serif'
      ctx.fillStyle = 'rgba(0,0,0,0.55)'
      ctx.fillRect(8, 8, Math.max(ctx.measureText(label).width, sublabel ? ctx.measureText(sublabel).width * 0.8 : 0) + 16, sublabel ? 42 : 26)
      ctx.fillStyle = '#f5a742'
      ctx.fillText(label, 16, 26)
      if (sublabel) {
        ctx.font = '12px system-ui, sans-serif'
        ctx.fillStyle = 'rgba(255,255,255,0.8)'
        ctx.fillText(sublabel, 16, 43)
      }
      ctx.fillStyle = 'rgba(255,255,255,0.9)'
      ctx.font = '12px system-ui, sans-serif'
    }

    if (overlays.marker) {
      const px = x0 + (n / 2) * scale
      const py = y0 + (n / 2) * scale
      const r1 = Math.max(10, 3 * scale), r2 = r1 + 10
      ctx.beginPath()
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        ctx.moveTo(px + dx * r1, py + dy * r1)
        ctx.lineTo(px + dx * r2, py + dy * r2)
      }
      ctx.stroke()
    }

    if (overlays.compass) {
      const bx = 34, by = size - 34, L = 26
      ctx.beginPath()
      ctx.moveTo(bx, by); ctx.lineTo(bx, by - L)
      ctx.moveTo(bx, by); ctx.lineTo(bx - L + 8, by)
      ctx.stroke()
      ctx.textAlign = 'center'
      ctx.fillText('N', bx, by - L - 5)
      ctx.textAlign = 'right'
      ctx.fillText('E', bx - L + 4, by + 4)
    }

    if (overlays.scale) {
      const choices = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600]
      const pxPerArcsec = scale / pixelArcsec
      const arc = choices.find((a) => a * pxPerArcsec >= 70) ?? 600
      const len = arc * pxPerArcsec
      const bx = size - 24 - len, by = size - 28
      ctx.beginPath()
      ctx.moveTo(bx, by); ctx.lineTo(bx + len, by)
      ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by + 4)
      ctx.moveTo(bx + len, by - 4); ctx.lineTo(bx + len, by + 4)
      ctx.stroke()
      ctx.textAlign = 'center'
      const label = distancePc ? `${arc}″  ≈ ${(arc * distancePc).toLocaleString()} AU` : arc >= 60 ? `${arc / 60}′` : `${arc}″`
      ctx.fillText(label, bx + len / 2, by - 8)
    }

    if (overlays.regions) {
      ctx.textAlign = 'left'
      ctx.font = '11px system-ui, sans-serif'
      for (const r of regions) {
        const sel = r.id === selectedRegion
        const bx = x0 + (r.x - r.w / 2) * scale, by = y0 + (n - r.y - r.h / 2) * scale
        const bw = r.w * scale, bh = r.h * scale
        ctx.lineWidth = sel ? 2.5 : 1.5
        ctx.strokeStyle = r.color
        ctx.setLineDash(r.ref ? [] : [4, 3])
        ctx.strokeRect(bx, by, bw, bh)
        ctx.setLineDash([])
        ctx.fillStyle = r.color
        ctx.fillText(r.ref ? `${r.name} (ref)` : r.name, bx, by - 4)
      }
      ctx.lineWidth = 1.5
    }
  }, [pos, version, size, view, overlays, n, pixelArcsec, distancePc, getImage, label, sublabel, arrows, scale, cref, regions, selectedRegion])

  const onWheel = (e: React.WheelEvent) => {
    const r = (e.target as HTMLElement).getBoundingClientRect()
    const p = toImg(e.clientX - r.left, e.clientY - r.top)
    const z = Math.min(16, Math.max(1, view.zoom * Math.exp(-e.deltaY * 0.0015)))
    const k = view.zoom / z
    setView({ zoom: z, cx: p.x - (p.x - view.cx) * k, cy: p.y - (p.y - view.cy) * k })
  }

  const onMove = (e: React.MouseEvent) => {
    const { sx, sy } = local(e)
    if (boxDrag.current) {
      const b = boxDrag.current
      const reg = regions.find((q) => q.id === b.id)
      const p = toImg(sx, sy)
      if (reg) {
        const nx = snap(p.x + b.dx, reg.w), ny = snap(n - p.y + b.dy, reg.h)
        if (nx !== reg.x || ny !== reg.y) { b.moved = true; onMoveRegion?.(b.id, nx, ny) }
      }
    } else if (!drag.current) setOverBox(!!boxAt(sx, sy))
    if (drag.current) {
      const d = drag.current
      setView((v) => ({ ...v, cx: d.cx - (sx - d.x) / scale, cy: d.cy - (sy - d.y) / scale }))
    }
    const p = toImg(sx, sy)
    const col = Math.floor(p.x)
    const row = n - 1 - Math.floor(p.y)
    onHover(col >= 0 && col < n && row >= 0 && row < n ? { col, row } : null)
  }

  return (
    <div className="viewer" ref={wrapRef}>
      <canvas
        ref={cref}
        style={{ width: size, height: size, cursor: boxDrag.current ? 'move' : drag.current ? 'grabbing' : overBox ? 'move' : 'crosshair' }}
        onWheel={onWheel}
        onMouseDown={(e) => {
          if (e.button !== 0) return
          const { sx, sy } = local(e)
          const hit = boxAt(sx, sy)
          if (hit) {
            const p = toImg(sx, sy)
            boxDrag.current = { id: hit.id, dx: hit.x - p.x, dy: hit.y - (n - p.y), moved: false }
            onSelectRegion?.(hit.id)
            return
          }
          drag.current = { x: sx, y: sy, cx: view.cx, cy: view.cy }
        }}
        onMouseUp={() => { drag.current = null; boxDrag.current = null }}
        onMouseLeave={() => { drag.current = null; boxDrag.current = null; onHover(null) }}
        onContextMenu={(e) => {
          if (!onAddRegion) return
          e.preventDefault()
          const { sx, sy } = local(e)
          const hit = boxAt(sx, sy)
          if (hit) { onRemoveRegion?.(hit.id); return }
          const p = toImg(sx, sy)
          if (p.x < 0 || p.y < 0 || p.x > n || p.y > n) return
          onAddRegion(p.x, n - p.y)
        }}
        onMouseMove={onMove}
        onDoubleClick={() => setView({ zoom: 1, cx: n / 2, cy: n / 2 })}
      />
      {view.zoom > 1.01 && <div className="zoom-badge">{view.zoom.toFixed(1)}× · double-click to reset</div>}
    </div>
  )
}
