import { lazy, Suspense } from 'react'
import { Navigate, useLocation, useSearchParams } from 'react-router-dom'

const Investigation = lazy(() => import('./investigation/Investigation'))

export default function App() {
  const { pathname } = useLocation()
  const [params] = useSearchParams()
  const bank = pathname.replace(/\/$/, '') === '/bank'
  const archive = ['archive', 'validation'].includes(params.get('tab'))
  const archivedRun = ['cohort', 'future', 'run'].some(key => params.has(key))

  if (bank || archive || archivedRun) {
    const next = new URLSearchParams(params)
    for (const key of ['cohort', 'future', 'run']) next.delete(key)
    if (bank || archive) next.delete('tab')
    return <Navigate to={{ pathname: '/forecasts', search: next.toString() }} replace />
  }

  return <Suspense fallback={<main role="status" className="p-6 text-sm text-neutral-300">Loading Prescience…</main>}>
    <Investigation />
  </Suspense>
}
