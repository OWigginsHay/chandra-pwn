import { useEffect, useMemo, useState } from 'react'
import { api, type FovResult, type Job, type Obs, type Preview, type SearchResult, type SetSummary } from './api'

const EXAMPLES = ['Vela pulsar', 'Cas A', 'Crab pulsar', 'Sgr A*', 'M87', 'Eta Carinae', '08:35:20.6 -45:10:35']

const ARCHIVE_PAGE = 'https://cda.cfa.harvard.edu/chaser/startViewer.do?menuItem=details&obsid='

function fmtDate(d: string | null) { return d ? d.slice(0, 10) : '—' }

function ChipBadge({ f }: { f?: FovResult | 'pending' }) {
  if (!f) return <span className="badge muted">—</span>
  if (f === 'pending') return <span className="badge muted">checking…</span>
  if (f.on_chip === true) return <span className="badge ok" title={`CCD ${f.ccd}`}>on chip {f.ccd}</span>
  if (f.on_chip === false) return <span className="badge bad">off chips</span>
  return <span className="badge muted" title={f.error}>unknown</span>
}

function PreviewPanel({ obs, res, sizeArcmin, onClose }: { obs: Obs; res: SearchResult; sizeArcmin: number; onClose: () => void }) {
  const [p, setP] = useState<Preview | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    setP(null); setErr(null)
    api.preview(obs.obsid, res.ra, res.dec).then(setP).catch((e) => setErr(String(e.message ?? e)))
  }, [obs.obsid, res.ra, res.dec])

  const box = p ? (sizeArcmin * 60) / p.bin_arcsec : 0
  return (
    <div className="card preview">
      <div className="preview-head">
        <h3>ObsID {obs.obsid} · full field</h3>
        <button className="link" onClick={onClose}>close</button>
      </div>
      {!p && !err && <div className="hint">Downloading and binning the whole event file. Large files take a minute the first time…</div>}
      {err && <div className="error">{err}</div>}
      {p && (
        <>
          <svg viewBox={`0 0 ${p.width} ${p.height}`} className="ff">
            <image href={p.png} width={p.width} height={p.height} />
            {p.chips.map((c, i) => (
              <polygon key={i} points={c.points.map((q) => q.join(',')).join(' ')} className="chip" />
            ))}
            <rect x={p.target[0] - box / 2} y={p.target[1] - box / 2} width={box} height={box} className="cut" />
            <circle cx={p.target[0]} cy={p.target[1]} r={Math.max(4, p.width / 80)} className="tgt" />
          </svg>
          <p className="hint">
            {obs.name} · {obs.detector} · {fmtDate(p.date)} · {(p.livetime / 1000).toFixed(1)} ks · {p.photons.toLocaleString()} photons (0.5–8 keV).
            Blue outlines are the active chips. The green square is the cutout that goes into the time-lapse. North up.
          </p>
          <a className="hint" href={`${ARCHIVE_PAGE}${obs.obsid}`} target="_blank" rel="noreferrer">Open in the Chandra archive ↗</a>
        </>
      )}
    </div>
  )
}

function SkyMap({ res, rows, selected, focus, onPick }: { res: SearchResult; rows: Obs[]; selected: Set<number>; focus: number | null; onPick: (o: Obs) => void }) {
  const R = res.radius
  const cosd = Math.cos((res.dec * Math.PI) / 180)
  return (
    <div className="card">
      <h3>Pointings around the target</h3>
      <svg viewBox="-110 -110 220 220" className="skymap">
        <circle r={100} className="ring" />
        <circle r={50} className="ring dim" />
        <line x1={-100} x2={100} y1={0} y2={0} className="ring dim" />
        <line y1={-100} y2={100} x1={0} x2={0} className="ring dim" />
        {rows.map((o) => {
          let dra = o.ra - res.ra
          if (dra > 180) dra -= 360
          if (dra < -180) dra += 360
          const x = -((dra * cosd * 60) / R) * 100 // east to the left
          const y = -(((o.dec - res.dec) * 60) / R) * 100
          return (
            <circle
              key={o.obsid} cx={x} cy={y} r={o.obsid === focus ? 5 : 3}
              className={`pt ${o.detector.startsWith('HRC') ? 'hrc' : o.detector === 'ACIS-I' ? 'acisi' : 'aciss'} ${selected.has(o.obsid) ? 'sel' : ''}`}
              onClick={() => onPick(o)}
            ><title>{o.obsid} · {o.detector} · {fmtDate(o.date)}</title></circle>
          )
        })}
        <path d="M-6 0H6M0 -6V6" className="tgt-cross" />
        <text x={0} y={-103} className="lbl">N</text>
        <text x={-104} y={3} className="lbl">E</text>
        <text x={72} y={106} className="lbl">{R}′ radius</text>
      </svg>
      <div className="legend"><span className="dot aciss" />ACIS-S <span className="dot acisi" />ACIS-I <span className="dot hrc" />HRC</div>
    </div>
  )
}

export default function Search({ onOpen }: { onOpen: (setId: string) => void }) {
  const [q, setQ] = useState('Vela pulsar')
  const [radius, setRadius] = useState(20)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [res, setRes] = useState<SearchResult | null>(null)
  const [onlyUsable, setOnlyUsable] = useState(true)
  const [onlyOnChip, setOnlyOnChip] = useState(true)
  const [fov, setFov] = useState<Record<number, FovResult | 'pending'>>({})
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [focus, setFocus] = useState<Obs | null>(null)
  const [sizeArcmin, setSizeArcmin] = useState(4)
  const [align, setAlign] = useState<'none' | 'peak'>('none')
  const [title, setTitle] = useState('')
  const [job, setJob] = useState<Job | null>(null)
  const [sets, setSets] = useState<SetSummary[]>([])

  useEffect(() => { api.sets().then(setSets).catch(() => {}) }, [job?.status])

  const run = async (query = q) => {
    setBusy(true); setErr(null); setRes(null); setFov({}); setSelected(new Set()); setFocus(null)
    try {
      const r = await api.search(query, radius)
      setRes(r)
      setTitle(query)
      // Check chip coverage for the usable observations, a few at a time.
      const ids = r.results.filter((o) => o.supported).map((o) => o.obsid)
      setFov(Object.fromEntries(ids.map((i) => [i, 'pending' as const])))
      for (let k = 0; k < ids.length; k += 8) {
        const chunk = await api.fov(r.ra, r.dec, ids.slice(k, k + 8))
        setFov((f) => ({ ...f, ...Object.fromEntries(chunk.map((c) => [c.obsid, c])) }))
        setSelected((s) => { const n = new Set(s); chunk.forEach((c) => c.on_chip && n.add(c.obsid)); return n })
      }
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally {
      setBusy(false)
    }
  }

  const rows = useMemo(() => {
    if (!res) return []
    return res.results.filter((o) => {
      if (onlyUsable && !o.supported) return false
      if (onlyOnChip && o.supported) { const f = fov[o.obsid]; if (f && f !== 'pending' && f.on_chip === false) return false }
      return true
    })
  }, [res, onlyUsable, onlyOnChip, fov])

  const counts = useMemo(() => {
    if (!res) return null
    const all = res.results
    return {
      total: all.length,
      archived: all.filter((o) => o.status === 'archived').length,
      upcoming: all.filter((o) => o.status !== 'archived').length,
      usable: all.filter((o) => o.supported).length,
      onChip: Object.values(fov).filter((f) => f !== 'pending' && f.on_chip).length,
    }
  }, [res, fov])

  // Saved time-lapses centred within 1 arcminute of this search.
  const existing = useMemo(() => {
    if (!res) return []
    const cosd = Math.cos((res.dec * Math.PI) / 180)
    return sets.filter((t) => t.ra != null && t.dec != null &&
      Math.hypot((t.ra - res.ra) * cosd, t.dec - res.dec) * 60 < 1)
  }, [res, sets])

  const selRows = res ? res.results.filter((o) => selected.has(o.obsid)) : []
  const selExposure = selRows.reduce((a, o) => a + o.exposure, 0)

  const toggle = (id: number) => setSelected((s) => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n })

  const build = async () => {
    if (!res) return
    const ids = selRows.filter((o) => o.supported).map((o) => o.obsid)
    try {
      let j = await api.build({ ra: res.ra, dec: res.dec, obsids: ids, size_arcmin: sizeArcmin, align, title: title || res.query })
      setJob(j)
      while (j.status === 'running') {
        await new Promise((r) => setTimeout(r, 1000))
        try {
          j = await api.job(j.id)
        } catch {
          // The API server restarted and forgot the job. Downloads already made are cached
          // (and partial ones resume), so building again is cheap.
          j = { ...j, status: 'failed', message: 'The server restarted, so this build stopped. Click Build again: finished downloads are reused and partial ones resume.' }
        }
        setJob(j)
      }
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    }
  }

  return (
    <div className="app search-app">
      <header>
        <div>
          <h1>Chandra archive explorer</h1>
          <p>Search every Chandra observation near a sky position, check the target landed on a detector chip, and build a time-lapse.</p>
        </div>
      </header>

      <main className="search-main">
        <aside className="panel left">
          <div className="card">
            <h3>Target</h3>
            <form onSubmit={(e) => { e.preventDefault(); run() }} className="qform">
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Name, or RA Dec" />
              <button className="primary" disabled={busy}>{busy ? 'Searching…' : 'Search'}</button>
            </form>
            <div className="examples">
              {EXAMPLES.map((x) => <button key={x} onClick={() => { setQ(x); run(x) }}>{x}</button>)}
            </div>
            <label className="slider">
              <span>Search radius<b>{radius}′</b></span>
              <input type="range" min={2} max={40} step={1} value={radius} onChange={(e) => setRadius(Number(e.target.value))} />
            </label>
            <p className="hint">
              Finds observations <i>pointed</i> within this radius. ACIS-S strips reach about 25′ from their aim point, so 20′ catches most
              observations that could include your target. The chip check then confirms which ones really do.
            </p>
          </div>

          {res && <SkyMap res={res} rows={rows} selected={selected} focus={focus?.obsid ?? null} onPick={setFocus} />}

          <div className="card">
            <h3>Saved time-lapses</h3>
            {sets.length === 0 && <p className="hint">None yet.</p>}
            {sets.map((s) => (
              <button key={s.id} className="set" onClick={() => onOpen(s.id)}>
                <b>{s.title}</b>
                <span>{s.frames} frames · {s.years?.join('–')} · {s.size_arcmin}′</span>
              </button>
            ))}
          </div>
        </aside>

        <section className="results">
          {err && <div className="error">{err}</div>}
          {!res && !busy && !err && <div className="empty">Search for an object name like “Cas A”, or coordinates like “350.866 58.811”.</div>}
          {busy && !res && <div className="empty">Querying the archive…</div>}
          {res && counts && (
            <>
              {existing.length > 0 && (
                <div className="existing">
                  <b>You already have {existing.length === 1 ? 'a time-lapse' : `${existing.length} time-lapses`} of this target.</b>
                  {existing.map((t) => (
                    <button key={t.id} className="primary" onClick={() => onOpen(t.id)}>
                      Open {t.title} ({t.frames} frames, {t.size_arcmin}′{t.registered ? ', aligned' : ''})
                    </button>
                  ))}
                  <span className="hint">Building again with the same size and alignment reuses those frames, so it only adds new observations.</span>
                </div>
              )}
              <div className="res-head">
                <div>
                  <b>{counts.total}</b> observations pointed within {res.radius}′ of RA {res.ra_hms}, Dec {res.dec_dms}.{' '}
                  {counts.archived} public, {counts.upcoming} not yet public or planned. <b>{counts.usable}</b> are ACIS imaging, of which{' '}
                  <b>{counts.onChip}</b> have the target on a chip so far.
                </div>
                <div className="filters">
                  <label className="check"><input type="checkbox" checked={onlyUsable} onChange={(e) => setOnlyUsable(e.target.checked)} /> Usable only (public ACIS imaging)</label>
                  <label className="check"><input type="checkbox" checked={onlyOnChip} onChange={(e) => setOnlyOnChip(e.target.checked)} /> Hide off-chip</label>
                  <button onClick={() => setSelected(new Set(rows.filter((o) => o.supported).map((o) => o.obsid)))}>Select shown</button>
                  <button onClick={() => setSelected(new Set())}>Clear</button>
                </div>
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th></th><th>ObsID</th><th>Date</th><th>Instrument</th><th>Grating</th><th>Mode</th>
                      <th className="num">Exp (ks)</th><th className="num">Offset</th><th>Status</th><th>Target on chip?</th><th>Target name</th><th>PI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((o) => (
                      <tr key={o.obsid} className={`${focus?.obsid === o.obsid ? 'focus' : ''} ${o.supported ? '' : 'unsup'}`} onClick={() => o.status === 'archived' && setFocus(o)}>
                        <td onClick={(e) => e.stopPropagation()}>
                          <input type="checkbox" disabled={!o.supported} checked={selected.has(o.obsid)} onChange={() => toggle(o.obsid)} />
                        </td>
                        <td>{o.obsid}</td>
                        <td>{fmtDate(o.date)}</td>
                        <td>{o.detector}</td>
                        <td>{o.grating === 'NONE' ? '' : o.grating}</td>
                        <td className="mode">{o.data_mode.startsWith('CC') ? 'CC (1-D)' : o.data_mode.startsWith('TE') ? 'TE' : o.data_mode}</td>
                        <td className="num">{(o.exposure / 1000).toFixed(1)}</td>
                        <td className="num">{o.offset_arcmin.toFixed(1)}′</td>
                        <td>{o.status === 'archived' ? 'public' : o.status === 'observed' ? `private until ${o.public_date ?? '?'}` : o.status}</td>
                        <td>{o.supported ? <ChipBadge f={fov[o.obsid]} /> : <span className="badge muted">n/a</span>}</td>
                        <td className="name">{o.name}</td>
                        <td>{o.pi}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="hint">Click a row to see the whole observation. Grating, continuous-clocking (CC) and HRC observations are listed but can’t be built into frames yet.</p>
            </>
          )}
        </section>

        <aside className="panel right">
          {focus && res ? (
            <PreviewPanel obs={focus} res={res} sizeArcmin={sizeArcmin} onClose={() => setFocus(null)} />
          ) : (
            <div className="card"><p className="hint">Select an observation to preview its full field of view, with the chips and your cutout marked.</p></div>
          )}

          {res && (
            <div className="card">
              <h3>Build time-lapse</h3>
              <label className="field"><span>Title</span><input value={title} onChange={(e) => setTitle(e.target.value)} /></label>
              <label className="slider">
                <span>Cutout size<b>{sizeArcmin}′ × {sizeArcmin}′</b></span>
                <input type="range" min={1} max={16} step={0.5} value={sizeArcmin} onChange={(e) => setSizeArcmin(Number(e.target.value))} />
              </label>
              <div className="seg">
                <button className={align === 'none' ? 'on' : ''} onClick={() => setAlign('none')}>Trust pointing</button>
                <button className={align === 'peak' ? 'on' : ''} onClick={() => setAlign('peak')}>Lock on central source</button>
              </div>
              <p className="hint">
                “Lock on central source” re-centres every frame on the brightest source within 10″ of your coordinate. Use it for pulsars and stars,
                not for extended objects like supernova remnants.
              </p>
              <button className="primary" disabled={!selRows.length || job?.status === 'running'} onClick={build}>
                Build from {selRows.length} observations ({(selExposure / 1000).toFixed(0)} ks)
              </button>
              <p className="hint">Event files are 10–300 MB each and are cached in data/cache, so each one downloads only once.</p>
              {job && (
                <div className="job">
                  <div className="bar"><div style={{ width: `${(job.done / job.total) * 100}%` }} /></div>
                  <div className="hint">{job.done} of {job.total} processed · {job.message}</div>
                  {job.log.map((l, i) => <div key={i} className="hint warn">{l}</div>)}
                  {job.status === 'running' && (
                    <button onClick={() => api.cancel(job.id).then(setJob).catch((e) => setErr(String(e.message ?? e)))}>
                      Stop build (keeps the frames built so far)
                    </button>
                  )}
                  {(job.status === 'running' || job.status === 'cancelled') && (job.built ?? 0) > 1 && job.set_id && (
                    <button onClick={() => onOpen(job.set_id!)}>Open the {job.built} frames built {job.status === 'cancelled' ? '' : 'so far'}</button>
                  )}
                  {job.status === 'done' && job.set_id && <button className="primary" onClick={() => onOpen(job.set_id!)}>Open time-lapse →</button>}
                </div>
              )}
            </div>
          )}
        </aside>
      </main>
    </div>
  )
}
