import { lazy, Suspense } from 'react'
import { ArrowUpRight, BarChart3, CircleHelp, GitFork, Landmark, Radio, Workflow } from 'lucide-react'
import { Link, Navigate, useLocation, useSearchParams } from 'react-router-dom'
import Forecast from './Forecast'
import Fork from './Fork'
import Validation from './Validation'
import { contracts, june } from './data'

const Bank = lazy(() => import('./Bank'))
const Showcase = lazy(() => import('./showcase/Showcase'))
const items = [
  { id: 'replay', name: 'Forecast replay', short: 'Replay', href: '/forecasts', icon: Radio },
  { id: 'fork', name: 'Timeline experiments', short: 'Timelines', href: '/forecasts?tab=fork', icon: GitFork },
  { id: 'validation', name: 'Validation', short: 'Validation', href: '/forecasts?tab=validation', icon: BarChart3 },
  { id: 'bank', name: 'Bank example', short: 'Bank', href: '/bank', icon: Landmark },
]
function Brand() {
  return <Link to="/" className="brand-lockup" aria-label="Prescience home">
    <span className="brand-mark">
      <svg viewBox="0 0 38 38" aria-hidden="true">
        <path d="M9 28h6l6-9h8M15 28l6-1h8M9 11h6l6 8M21 19l5-8h3" fill="none" stroke="currentColor"
          strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        {[11, 19, 27].map(y => <circle key={y} cx="29" cy={y} r="1.6" fill="currentColor" />)}
      </svg>
    </span><span>Prescience</span>
  </Link>
}
function Sidebar({ active }) {
  return <aside className="studio-sidebar">
    <Brand />
    <nav aria-label="Prescience demo" className="studio-nav">
      {items.map(item => <Link to={item.href} key={item.id} aria-label={item.name} aria-current={active === item.id ? 'page' : undefined}>
        <item.icon size={18} /><span className="nav-full">{item.name}</span><span className="nav-short">{item.short}</span>
      </Link>)}
    </nav>
    <div className="sidebar-foot">
      <div><span className="status-orbit" /><span>OASIS engine</span></div>
      <a href="/mirofish"><Workflow size={17} /> MiroFish workspace <ArrowUpRight size={13} /></a>
    </div>
  </aside>
}
export default function App() {
  const location = useLocation()
  const [params] = useSearchParams()
  const bank = location.pathname.replace(/\/$/, '') === '/bank'
  const tab = params.get('tab')
  const validEventLink = contracts.some(event => event !== june && event.event_id === params.get('event'))
  const active = bank ? 'bank' : ['fork', 'validation'].includes(tab) ? tab : !tab && validEventLink ? 'validation' : 'replay'
  if (location.pathname === '/' && (params.has('future') || params.has('cohort'))) {
    return <Navigate to={'/bank' + location.search + location.hash} replace />
  }
  if (location.pathname === '/' && !params.has('run') && (!params.has('event') || tab === 'validation')) {
    return <Suspense fallback={<main className="studio-main" aria-busy="true">Loading Prescience…</main>}><Showcase /></Suspense>
  }
  const name = items.find(item => item.id === active).name
  const context = { replay: 'Retrospective replay', fork: 'Historical checkpoint',
    validation: 'Historical validation', bank: 'Synthetic scenario' }[active]
  return <div className="studio">
    <a href="#studio-main" className="skip-link">Skip to simulation</a>
    <Sidebar active={active} />
    <div className="studio-body">
      <header className="studio-top"><div><span>Simulation studio</span><span className="top-divider" /><strong>{name}</strong></div>
        <span className="studio-top-label">{context}</span>
      </header>
      <main id="studio-main" tabIndex={-1} className="studio-main">
        {bank ? <Suspense fallback={<p role="status">Loading bank archive…</p>}><Bank /></Suspense> : <>
          <Forecast active={active === 'replay'} />
          <Fork active={active === 'fork'} />
          {active === 'validation' && <Validation />}
        </>}
        <footer className="studio-footer"><span><CircleHelp size={14} /> Prescience controls forecasts and verifies forks. OASIS executes social actions.</span>
          <a href="/mirofish">MiroFish workspace <ArrowUpRight size={13} /></a>
        </footer>
      </main>
    </div>
  </div>
}
