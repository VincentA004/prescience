import { useState } from 'react'
import { ArrowRight, ArrowUpRight, CalendarDays, ChartNoAxesCombined, GitFork, ShieldCheck } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import ActorNetwork, { ActorInspector, DeliveryLog } from './Network'
import { ForecastChart, Playback, Receipt, UniverseIndex } from './Controls'
import { archive, average, bea, bySource, forecastStages, june, market, pct, settlement } from './data'
import { usePlayback } from './usePlayback'

const futures = archive.futures.map(row => ({ ...row, frames: row.frames.map(id => archive.frames[id]) }))
const forecast = forecastStages.map((_, tick) => average(futures.map(future => future.frames[tick].probability)))
const updates = [
  'Six starting ballots set the opening forecast. The CPI release is still pending.',
  'Core CPI was unchanged. The reporter reads the first release and the event forecast drops.',
  'The reporter forwards the release to more actors. The event forecast holds.',
  'The relay closes. All 16 futures converge on the same event probability.',
]

export function CaseHeading({ name, description, children }) {
  return <header className="case-heading">
    <div><h1>{name}</h1><p>{description}</p></div>
    {children && <div className="case-actions">{children}</div>}
  </header>
}

export function MarketLink() {
  return <a className="outline-button" href={market} target="_blank" rel="noopener noreferrer">Kalshi contract <ArrowUpRight size={15} /></a>
}

export default function Forecast({ active }) {
  const [params, setParams] = useSearchParams()
  const [actor, setActor] = useState('reporter')
  const [revealed, setRevealed] = useState(false)
  const playback = usePlayback(forecastStages.length - 1, active)
  const selected = active ? futures.find(future => String(future.number) === params.get('run')) ?? futures[0] : futures[0]
  const frame = selected.frames[playback.tick]
  const final = playback.tick === forecastStages.length - 1
  function select(number) {
    const next = new URLSearchParams(params)
    if (number === 1) next.delete('run')
    else next.set('run', number)
    setParams(next, { replace: true })
  }

  return <div hidden={!active}>
    <CaseHeading name="Will core inflation exceed 0.2%?" description="June 2026 core PCE · A resolved Kalshi contract">
      <MarketLink />
    </CaseHeading>

    <div className="simulation-grid">
      <div className="simulation-canvas">
        <ActorNetwork actors={archive.actors} followers={archive.followers} frame={frame} selected={actor} onSelect={setActor}
          sources={bySource} pulse={selected.number + ':' + playback.tick} signal={pct(forecast[playback.tick]) + ' Yes'} />
        <Playback playback={playback} stages={forecastStages} />
      </div>
      <div className="simulation-side">
        <section className="readout-panel">
          <div className="readout-title"><ChartNoAxesCombined size={17} /><h2>Ensemble forecast</h2>
            <span title={archive.ensemble_sha256}><ShieldCheck size={13} /> Replay verified</span>
          </div>
          <div className="readout-value"><strong>{pct(forecast[playback.tick])}</strong><span>chance of Yes</span></div>
          <ForecastChart series={[{ id: 'ensemble', points: forecast }]} tick={playback.tick} max={.3}
            label={`Mean forecast at tick ${playback.tick}: ${pct(forecast[playback.tick])} Yes`} />
          <p aria-live="polite">{updates[playback.tick]}</p>
        </section>
        <ActorInspector actor={actor} frame={frame} actors={archive.actors} sources={bySource} />
      </div>
    </div>

    <UniverseIndex futures={futures} chosen={selected.number} select={select} />
    <div className="replay-details">
      <DeliveryLog frame={frame} sources={bySource} />
      <section className="settlement-panel">
        <header className="section-heading"><span className="soft-icon"><CalendarDays size={18} /></span><div>
          <h2>Market settlement</h2><p>{revealed ? 'Published July 30, 2026' : 'Compare the recorded forecast with the first release.'}</p>
        </div></header>
        {revealed ? <div className="settlement-result">
          <strong>{settlement.published_value}%</strong><span>Core PCE · Settled {settlement.outcome ? 'Yes' : 'No'}</span>
          <a href={bea} target="_blank" rel="noopener noreferrer">BEA release <ArrowUpRight size={14} /></a>
        </div> : <button type="button" className="outline-button mt-4" onClick={() => setRevealed(true)}>Reveal outcome <ArrowRight size={15} /></button>}
      </section>
    </div>

    <Receipt rows={[
      ['Kalshi contract', june.event_id], ['Checkpoint SHA-256', archive.checkpoint_sha256],
      ['Selected seed', selected.seed], ['Journal SHA-256', selected.journal_sha256],
    ]} />
    {final && <Link className="next-action" to="/forecasts?tab=fork"><GitFork size={17} /> Compare two policies from a checkpoint <ArrowRight size={16} /></Link>}
  </div>
}
