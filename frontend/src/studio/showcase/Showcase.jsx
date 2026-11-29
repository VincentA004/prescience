import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowDownRight, ArrowRight, ArrowUpRight, BarChart3, ChartNoAxesCombined, ChevronRight,
  CircleCheck, GitFork, Maximize, Minimize, Network, ScanFace, Workflow,
} from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { ActorInspector } from '../Network'
import { Receipt } from '../Controls'
import { ContractInspection } from '../Validation'
import { actorName, archive, bea, bySource, explainSource, june, market, pct, results, settlement, validationMethods } from '../data'
import { usePlayback } from '../usePlayback'
import { EvidenceLog, FuturePicker, Segments, Signals, SimulationBoard, Trace, Transport, useInspector, useSimulationKeys } from './StageParts'
import { finalProbability, followers, futures, matchedClosingForecasts, sharingCheckpoint, sharingPairs, sharingPolicies,
  sharingRuns, signedPoints, stageLabels, universeNumber } from './case'
import Rewrite from './Rewrite'
import TransferMap from './TransferMap'
import './showcase.css'

const views = [
  { id: 'replay', label: 'Simulation', href: '/', icon: Network },
  { id: 'rewrite', label: 'Timeline rewrite', href: '/?tab=rewrite', icon: GitFork },
  { id: 'validation', label: 'Validation', href: '/?tab=validation', icon: BarChart3 },
]
const forecastScopes = [{ id: 'future', label: 'Future' }, { id: 'ensemble', label: 'Ensemble' }]
const replayInspectorOptions = [
  { id: 'forecast', label: 'Forecast', icon: ChartNoAxesCombined },
  { id: 'activity', label: 'Activity', icon: Activity },
  { id: 'actor', label: 'Actor', icon: ScanFace },
]

function WorkspaceRail({ view, number, choose, policy }) {
  return <aside className="workspace-rail">
    <Link className="workspace-brand" to="/" aria-label="Prescience home">
      <span className="workspace-mark"><Workflow size={17} aria-hidden="true" /></span>
      <span>Prescience</span>
    </Link>
    <div className="workspace-rail-main">
      <div className="workspace-rail-label"><h2>Workspace</h2></div>
      <nav aria-label="Workspace">
        {views.map(({ id, href, label, icon: Icon }) => <Link key={id} to={href} aria-current={view === id ? 'page' : undefined}>
          <Icon size={17} aria-hidden="true" /><span>{label}</span>
        </Link>)}
      </nav>
      {view !== 'validation' && <FuturePicker selected={number} onSelect={choose} runs={view === 'replay' ? sharingRuns[policy].futures : futures} />}
    </div>
    <div className="workspace-rail-footer"><span aria-hidden="true" /> OASIS simulation</div>
  </aside>
}

function WorkspaceHeader({ view, fullscreen, toggleFullscreen }) {
  return <header className="workspace-top">
    <div className="workspace-breadcrumb"><span>Macro forecasts</span><ChevronRight size={14} aria-hidden="true" />
      <strong>{views.find(item => item.id === view).label}</strong></div>
    <div className="workspace-top-actions">
      {view !== 'validation' && <a href={market} target="_blank" rel="noreferrer" className="workspace-quiet">Kalshi market <ArrowUpRight size={14} aria-hidden="true" /></a>}
      {document.fullscreenEnabled && <button type="button" className="workspace-icon workspace-fullscreen"
        aria-label={fullscreen ? 'Exit fullscreen' : 'Enter fullscreen'} title={fullscreen ? 'Exit fullscreen (F)' : 'Enter fullscreen (F)'} onClick={toggleFullscreen}>
        {fullscreen ? <Minimize size={16} /> : <Maximize size={16} />}
      </button>}
    </div>
  </header>
}

function MarketHeading({ view }) {
  const validation = view === 'validation'
  return <header className="workspace-heading">
    <div className="workspace-heading-meta"><span>{validation ? 'RETROSPECTIVE BENCHMARK' : june.event_id}</span>
      <span className="workspace-heading-divider" aria-hidden="true" />
      <span>{validation ? 'INFLATION & LABOR' : 'JUNE 2026'}</span></div>
    <div className="workspace-heading-row">
      <h1>{validation ? 'Forecast validation' : 'Will June core PCE exceed 0.2%?'}</h1>
      <span className="workspace-verification"><CircleCheck size={14} aria-hidden="true" />
        {validation ? results.macro_information_gain_validation.events + ' settled contracts' : futures.length + ' verified futures'}</span>
    </div>
  </header>
}

function EnsembleSummary({ run }) {
  const [minimum, maximum] = run.range
  const counts = new Map()
  for (const future of run.futures) {
    const actor = future.frames.at(-1).events.find(event => event.sender)?.sender ?? 'none'
    counts.set(actor, (counts.get(actor) ?? 0) + 1)
  }
  const firstRelayCounts = [...counts]
  return <section className="workspace-ensemble" aria-label="Ensemble outcomes">
    <div className="workspace-inspector-heading"><h2>Repost order</h2><span>{run.futures.length} runs</span></div>
    <div className="workspace-ensemble-bar" aria-hidden="true">
      {firstRelayCounts.map(([id, count]) => <i key={id} data-actor={id} style={{ flex: count }} />)}
    </div>
    <ul>{firstRelayCounts.map(([id, count]) => <li data-actor={id} key={id}><span><i />{id === 'none' ? 'No repost' : actorName(id) + ' first'}</span><strong>{count}</strong></li>)}</ul>
    <p>{minimum === maximum ? `All runs closed at ${pct(minimum)} Yes.`
      : `Final forecasts ranged from ${pct(minimum)} to ${pct(maximum)}.`}</p>
  </section>
}

function SharingComparison({ policy, tick, scope, number }) {
  const atClose = tick === stageLabels.length - 1
  return <section className="workspace-sharing-comparison" aria-label="Matched policy comparison">
    <div className="workspace-inspector-heading"><h2>Policy comparison</h2><span>{sharingPairs} matched seeds</span></div>
    <table>
      <thead><tr><th scope="col">Sharing</th><th scope="col">T{tick} Yes</th>{atClose && <th scope="col">Close Brier</th>}</tr></thead>
      <tbody>{sharingPolicies.map(({ id, label }) => {
        const run = sharingRuns[id]
        const value = scope === 'ensemble' ? run.means[tick] : run.futures[number - 1].frames[tick].probability
        const brier = scope === 'ensemble' ? run.brier : run.futures[number - 1].brier
        return <tr key={id} data-selected={policy === id || undefined}>
          <th scope="row">{label}</th><td>{pct(value)}</td>{atClose && <td>{brier.toFixed(6)}</td>}
        </tr>
      })}</tbody>
    </table>
    {atClose && <p>Same closing forecast in {matchedClosingForecasts} of {sharingPairs} pairs.</p>}
  </section>
}

function Replay({ number, choose, active, scope, setScope, policy, setPolicy }) {
  const { actor, pane, setPane, inspectActor, inspectorRef } = useInspector('forecast')
  const playback = usePlayback(3, active, 2050)
  const { tick, seek, toggle } = playback
  useSimulationKeys({ active, tick, seek, toggle })

  const run = sharingRuns[policy]
  const future = run.futures[number - 1]
  const frame = future.frames[tick]
  const ensemble = scope === 'ensemble'
  const values = ensemble ? run.means : future.frames.map(row => row.probability)
  const value = values[tick]
  const change = tick ? signedPoints(values[tick - 1], value) : null
  const relayers = frame.events.filter(event => event.sender).map(event => event.sender)
  const otherOrder = relayers.length > 0 ? run.futures.find(row => row.frames.at(-1).events.find(event => event.sender)?.sender !== relayers[0]) : null
  const usedReport = frame.actors.reporter.attention.find(row => row.reason === 'attended')
  const forecastSource = usedReport?.source_id
  function changeScope(next) {
    setScope(next)
    if (next === 'ensemble' && scope !== next) seek(3)
  }

  return <SimulationBoard inspectorRef={inspectorRef}
    canvas={<TransferMap followers={followers} frame={frame} selected={pane === 'actor' ? actor : null}
      onSelect={inspectActor} pulse={`${policy}:${number}:${tick}`}
      attention={forecastSource} active={active}
      context={`Future ${universeNumber(number)}`}
      controls={<Segments options={sharingPolicies} value={policy} onChange={setPolicy} label="Sharing policy" />} />}
    timeline={<Transport {...playback} />}
    inspector={<>
      <div className="workspace-inspector-tabs"><Segments options={replayInspectorOptions} value={pane} onChange={setPane} label="Inspector view" /></div>
      {pane === 'forecast' ? <>
        <div className="workspace-inspector-body">
          <div className="workspace-scope"><Segments options={forecastScopes} value={scope} onChange={changeScope} label="Forecast scope" /></div>
          <div className="workspace-metric" aria-live="polite">
            <span>{ensemble ? 'Ensemble forecast' : `Future ${universeNumber(number)} forecast`}</span>
            <div><strong>{pct(value)}</strong><small>chance of Yes</small></div>
          </div>
          <div className="workspace-delta">
            {change == null ? 'Historical prior' : change === '0' ? 'No change this tick' :
              <><ArrowDownRight size={13} data-up={change.startsWith('+') || undefined} /> {change} pp this tick</>}
          </div>
          <Trace tick={tick} series={[{ name: scope, values }]} label={`Tick ${tick}. ${ensemble ? 'Ensemble' : 'Selected future'} forecast ${pct(value)} Yes.`} />
          <SharingComparison policy={policy} tick={tick} scope={scope} number={number} />
          {ensemble && tick === 3 ? <EnsembleSummary run={run} /> : <Signals frame={frame} />}
          {relayers.length > 0 && !ensemble && <div className="workspace-repost">
            <span>Repost order</span><strong>{relayers.map(actorName).join(' → ')}</strong>
            {otherOrder && <button type="button" className="workspace-text-action"
              aria-label={`Compare with Future ${universeNumber(otherOrder.number)}`} onClick={() => choose(otherOrder.number)}>
              Compare the other order <ArrowRight size={13} />
            </button>}
          </div>}
          {usedReport?.information_gain_bits != null && !ensemble && <p className="workspace-gain">
            {explainSource(usedReport.source_id).title} ranked first at {usedReport.information_gain_bits.toFixed(5)} expected bits.
          </p>}
        </div>
        <div className="workspace-inspector-foot"><Receipt rows={[
          ['Shared T0 checkpoint SHA-256', sharingCheckpoint], [`Future ${universeNumber(number)} seed`, future.seed],
          ['Selected journal SHA-256', future.journal_sha256],
        ]} /></div>
      </> : <div className="workspace-inspector-body">
        {pane === 'activity' ? <EvidenceLog frames={future.frames} tick={tick} seek={seek} />
          : actor ? <ActorInspector actor={actor} frame={frame} previousFrame={future.frames[tick - 1]} actors={archive.actors} sources={bySource}
            forecastActor="reporter" pickedSource={actor === 'reporter' ? forecastSource : null} />
            : <p className="workspace-empty">Select an actor in the network to inspect its belief and evidence.</p>}
      </div>}
    </>} />
}

function ValidationView() {
  const validation = results.macro_information_gain_validation
  const reading = settlement.published_value
  return <div className="workspace-validation">
    <section className="workspace-validation-scores" aria-labelledby="workspace-brier">
      <header><h2 id="workspace-brier">Mean Brier score</h2>
        <p>Same {validation.events} contracts. Lower is better.</p></header>
      <ul>{validationMethods.map(({ id, name, score }) => <li key={id} data-primary={id === 'information_gain' || undefined}>
        <strong>{name}</strong><span className="workspace-score-bar" aria-hidden="true"><i style={{ width: score / .32 * 100 + '%' }} /></span>
        <b>{score.toFixed(3)}</b></li>)}</ul>
    </section>
    <section className="workspace-settlement" aria-label="June market settlement">
      <header><h2>June contract settlement</h2><a href={bea} target="_blank" rel="noreferrer" className="workspace-quiet">BEA release <ArrowUpRight size={14} /></a></header>
      <div className="workspace-reading"><strong>{reading.toFixed(1)}%</strong><div><span>Core PCE reading</span>
        <small>{settlement.outcome ? 'Settled Yes' : 'Settled No'}</small></div></div>
      <dl><div><dt>Prescience chance of Yes</dt><dd>{pct(finalProbability)}</dd></div>
        <div><dt>Prescience Brier score</dt><dd>{((finalProbability - settlement.outcome) ** 2).toFixed(5)}</dd></div></dl>
    </section>
    <ContractInspection />
  </div>
}

export default function Showcase() {
  const [params] = useSearchParams()
  const [fullscreen, setFullscreen] = useState(Boolean(document.fullscreenElement))
  const [number, setNumber] = useState(1)
  const [scope, setScope] = useState('future')
  const [policy, setPolicy] = useState('actor_gain')
  const main = useRef(null)
  const tab = params.get('tab')
  const view = tab === 'fork' || tab === 'rewrite' ? 'rewrite' : tab === 'validation' ? 'validation' : 'replay'

  function choose(next) {
    setNumber(next)
    if (view === 'replay') setScope('future')
  }

  const toggleFullscreen = useCallback(async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await main.current?.requestFullscreen()
    } catch {
      // Some embedded browsers disallow fullscreen.
    }
  }, [])

  useEffect(() => { window.scrollTo(0, 0) }, [view])
  useEffect(() => {
    function change() { setFullscreen(Boolean(document.fullscreenElement)) }
    function key(event) {
      if (document.fullscreenEnabled && event.key.toLowerCase() === 'f' && !event.repeat && !event.shiftKey &&
        !event.altKey && !event.ctrlKey && !event.metaKey && !event.target.closest?.('input, select, textarea, [contenteditable]')) toggleFullscreen()
    }
    document.addEventListener('fullscreenchange', change)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('fullscreenchange', change)
      document.removeEventListener('keydown', key)
    }
  }, [toggleFullscreen])

  return <div className="studio simulation-workspace" ref={main}>
    <a className="skip-link" href="#workspace-content">Skip to workspace</a>
    <WorkspaceRail view={view} number={number} choose={choose} policy={policy} />
    <div className="workspace-body">
      <WorkspaceHeader view={view} fullscreen={fullscreen} toggleFullscreen={toggleFullscreen} />
      <main id="workspace-content" className="workspace-main" tabIndex={-1}>
        <MarketHeading view={view} />
        <div hidden={view !== 'replay'}><Replay number={number} choose={choose} scope={scope} setScope={setScope} active={view === 'replay'}
          policy={policy} setPolicy={setPolicy} /></div>
        <div hidden={view !== 'rewrite'}><Rewrite number={number} active={view === 'rewrite'} /></div>
        {view === 'validation' && <ValidationView />}
      </main>
    </div>
  </div>
}
