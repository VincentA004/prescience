import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, Landmark } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import ActorNetwork, { ActorInspector } from './Network'
import { ForecastChart, Playback, Segmented } from './Controls'
import { CaseHeading } from './Forecast'
import { bankStages, pct, actorName } from './data'
import { usePlayback } from './usePlayback'
import archive from '../replays/liquidity-replay.json'

const options = [{ id: 'baseline', title: 'Without disclosure' }, { id: 'intervention', title: 'With disclosure' }]
const colors = { baseline: '#644bdf', intervention: '#008f7e' }
const byPair = new Map()
const missed = Object.fromEntries(options.map(option => [option.id, 0]))
for (const future of archive.futures) {
  if (!byPair.has(future.pair)) byPair.set(future.pair, {})
  byPair.get(future.pair)[future.arm] = future
  missed[future.arm] += future.outcome
}
const sources = Object.fromEntries(Object.entries(archive.sources).map(([key, source]) =>
  [key, { title: source.name, origin: source.origin, text: source.text }]))
const filters = [
  { id: '', title: 'All pairs' },
  { id: 'baseline:failed', title: 'Missed without disclosure' },
  { id: 'intervention:survived', title: 'Paid with disclosure' },
  { id: 'intervention:failed', title: 'Missed with disclosure' },
]

export default function Bank() {
  const [params, setParams] = useSearchParams()
  const [actor, setActor] = useState('clerk')
  const [pairInput, setPairInput] = useState('')
  const playback = usePlayback(bankStages.length - 1)
  const match = /^(B|D)-(\d{4})$/.exec(params.get('future') ?? '')
  const filter = params.get('cohort') ?? ''
  const [arm, outcome] = filter.split(':')
  const matching = [...byPair].filter(([, pair]) => !outcome || !pair[arm] ||
    pair[arm].outcome === Number(outcome === 'failed')).map(([id]) => id)
  const pair = match && byPair.has(Number(match[2])) ? Number(match[2]) : matching[0] ?? 1
  const branch = match?.[1] === 'B' ? 'baseline' : 'intervention'
  const otherBranch = branch === 'baseline' ? 'intervention' : 'baseline'
  const index = matching.indexOf(pair)
  const currentPair = byPair.get(pair)
  const series = options.map(option => ({ id: option.id, color: colors[option.id],
    points: currentPair[option.id].frames.map(id => archive.frames[id].reserve) }))
  const frame = archive.frames[currentPair[branch].frames[playback.tick]]
  const other = archive.frames[currentPair[otherBranch].frames[playback.tick]]
  useEffect(() => { setPairInput(String(pair)) }, [pair])

  function open(next, arm = branch) {
    if (!byPair.has(next)) return
    if (next !== pair) playback.seek(0)
    const id = (arm === 'baseline' ? 'B-' : 'D-') + String(next).padStart(4, '0')
    setParams({ future: id, ...(matching.includes(next) && filter ? { cohort: filter } : {}) }, { replace: true })
  }

  return <>
    <CaseHeading name="Will the bank miss a withdrawal?" description="A fictional stress test of early disclosure across 1,024 matched pairs." />
    <div className="simulation-grid">
      <div className="simulation-canvas">
        <ActorNetwork actors={archive.actors} followers={archive.followers} frame={frame} selected={actor} onSelect={setActor}
          sources={sources} branch={branch} pulse={pair + ':' + branch + ':' + playback.tick} />
        <div className="bank-branches"><Segmented options={options} selected={branch} label="Bank policy" onSelect={arm => open(pair, arm)} />
          <span>Pair {pair.toLocaleString('en-US')} / {archive.pairs.toLocaleString('en-US')}</span></div>
        <Playback playback={playback} stages={bankStages} />
      </div>
      <div className="simulation-side">
        <section className="readout-panel">
          <div className="readout-title"><Landmark size={17} /><h2>Cash remaining</h2></div>
          <div className="readout-value"><strong>{frame.reserve}</strong><span>units · T{frame.tick}</span></div>
          <ForecastChart series={series} tick={playback.tick} max={40} unit="units" ticks={[0, 1, 2, 3, 4]}
            label={`Without disclosure: ${series[0].points[playback.tick]} units. With disclosure: ${series[1].points[playback.tick]} units.`} />
          <div className="branch-results">{options.map(option => <div key={option.id}>
            <span><i style={{ backgroundColor: colors[option.id] }} />{option.title}</span>
            <strong>{pct(missed[option.id] / archive.pairs)}</strong><small>{missed[option.id].toLocaleString('en-US')} of 1,024 missed a payment</small>
          </div>)}</div>
        </section>
        <ActorInspector actor={actor} frame={frame} otherFrame={other} actors={archive.actors} sources={sources} />
      </div>
    </div>
    <div className="replay-details">
      <section className="settlement-panel">
        <h2 className="small-heading">Withdrawal ledger</h2>
        {frame.withdrawals.length ? frame.withdrawals.map(row => <div key={row.actor_id}
          className="attention-source"><strong>{actorName(row.actor_id)}</strong><span>{row.paid} of {row.requested} units paid</span></div>)
          : <p className="muted mt-3 text-sm">{frame.tick === 4 ? (currentPair[branch].outcome ? 'Missed a payment.' : 'All requests were paid.') : 'No withdrawals cleared this tick.'}</p>}
      </section>
      <section className="settlement-panel bank-picker">
        <h2 className="small-heading">Inspect a matched pair</h2>
        <form onSubmit={event => { event.preventDefault(); open(Number(pairInput)) }}>
          <label className="field-label">Pair <input type="number" required min={1} max={archive.pairs}
            value={pairInput} onChange={event => setPairInput(event.target.value)} /></label>
          <button className="outline-button" type="submit">Open pair</button>
        </form>
        <label className="field-label"><span className="sr-only">Filter pairs</span><select value={filter}
          onChange={event => { playback.seek(0); setParams(event.target.value ? { cohort: event.target.value } : {}) }}>
          {filter && !filters.some(item => item.id === filter) && <option value={filter}>{filter}</option>}
          {filters.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
        </select></label>
        <div className="pair-controls">
          <button type="button" className="icon-button" aria-label="Previous matched pair" disabled={index <= 0}
            onClick={() => open(matching[index - 1])}><ChevronLeft size={17} /></button>
          <span>{index >= 0 ? `${index + 1} of ${matching.length}` : 'Outside filter'}</span>
          <button type="button" className="icon-button" aria-label="Next matched pair" disabled={index < 0 || index >= matching.length - 1}
            onClick={() => open(matching[index + 1])}><ChevronRight size={17} /></button>
        </div>
      </section>
    </div>
  </>
}
