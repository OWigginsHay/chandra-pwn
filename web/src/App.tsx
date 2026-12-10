import { useEffect, useState } from 'react'
import Search from './Search'
import TimelapseView from './TimelapseView'

// Two screens: the archive search, and the time-lapse viewer for a saved set.
// The open set is kept in the URL hash (#set=<id>) so it survives a reload.
function readHash(): string | null {
  const m = location.hash.match(/set=([^&]+)/)
  return m ? decodeURIComponent(m[1]) : null
}

export default function App() {
  const [setId, setSetId] = useState<string | null>(readHash)
  useEffect(() => {
    const on = () => setSetId(readHash())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  const open = (id: string | null) => { location.hash = id ? `set=${encodeURIComponent(id)}` : '' }

  return (
    <>
      <div style={{ display: setId ? 'none' : 'contents' }}>
        <Search onOpen={(id) => open(id)} />
      </div>
      {setId && <TimelapseView key={setId} setId={setId} onBack={() => open(null)} />}
    </>
  )
}
