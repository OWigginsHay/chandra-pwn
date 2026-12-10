// Client for the local Python API (pipeline/server.py).
import type { BoxAlign, Region } from './imaging'

export interface Obs {
  obsid: number
  name: string
  detector: string
  grating: string
  data_mode: string
  status: string
  mjd: number | null
  date: string | null
  public_date: string | null
  exposure: number
  pi: string
  ra: number
  dec: number
  offset_arcmin: number
  imaging: boolean
  supported: boolean
}

export interface SearchResult {
  query: string
  ra: number
  dec: number
  radius: number
  ra_hms: string
  dec_dms: string
  results: Obs[]
}

export interface FovResult { obsid: number; on_chip: boolean | null; ccd?: number; error?: string }

export interface Preview {
  obsid: number
  date: string
  livetime: number
  object: string
  width: number
  height: number
  bin_arcsec: number
  target: [number, number]
  chips: { ccd: number; points: [number, number][] }[]
  photons: number
  png: string
}

export interface Job {
  id: string
  status: 'running' | 'done' | 'failed' | 'cancelled'
  done: number
  total: number
  current: number | null
  message: string
  log: string[]
  set_id: string | null
  built?: number
}

export interface SetSummary {
  id: string
  title: string
  ra_hms: string
  dec_dms: string
  frames: number
  created: string
  size_arcmin: number
  years: [string, string] | null
  ra?: number
  dec?: number
  align?: string
  registered?: boolean
}

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try { msg = (await r.json()).detail ?? msg } catch { /* not json */ }
    throw new Error(msg)
  }
  return r.json()
}

export const api = {
  search: (q: string, radius: number) => get<SearchResult>(`/api/search?q=${encodeURIComponent(q)}&radius=${radius}`),
  fov: (ra: number, dec: number, obsids: number[]) => get<FovResult[]>(`/api/fov?ra=${ra}&dec=${dec}&obsids=${obsids.join(',')}`),
  preview: (obsid: number, ra: number, dec: number) => get<Preview>(`/api/preview/${obsid}?ra=${ra}&dec=${dec}`),
  sets: () => get<SetSummary[]>('/api/sets'),
  cancel: async (jobId: string) => {
    const r = await fetch(`/api/jobs/${jobId}/cancel`, { method: 'POST' })
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText)
    return (await r.json()) as Job
  },
  align: async (setId: string) => {
    const r = await fetch(`/api/sets/${encodeURIComponent(setId)}/align`, { method: 'POST' })
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText)
    return (await r.json()) as Job
  },
  job: (id: string) => get<Job>(`/api/jobs/${id}`),
  regions: (setId: string) => get<{ regions: Region[]; box_align?: BoxAlign | null; stack_exclude?: number[] | null }>(`/api/sets/${encodeURIComponent(setId)}/regions`),
  saveRegions: async (setId: string, regions: Region[], boxAlign: BoxAlign | null, stackExclude: number[]) => {
    const r = await fetch(`/api/sets/${encodeURIComponent(setId)}/regions`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ regions, box_align: boxAlign, stack_exclude: stackExclude }),
    })
    if (!r.ok) throw new Error(`Saving boxes failed (${r.status})`)
  },
  build: async (body: { ra: number; dec: number; obsids: number[]; size_arcmin: number; align: string; title: string }) => {
    const r = await fetch('/api/build', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText)
    return (await r.json()) as Job
  },
}
