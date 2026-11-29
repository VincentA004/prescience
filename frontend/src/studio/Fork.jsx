import { useState } from 'react'
import { Archive, GitFork, LoaderCircle, Radio, Sparkles } from 'lucide-react'
import { CaseHeading, MarketLink } from './Forecast'
import { useExperiment } from './useExperiment'
import ActorNetwork, { ActorInspector, DeliveryLog } from './Network'
import { ForecastChart, Receipt, Segmented } from './Controls'
import { actorName, archive, bySource, explainSource, forecastStages, pct } from './data'
import savedFork from '../replays/june-attention-reference.json'
import briefing from '../../../backend/fixtures/world_simulation/june-core-pce-briefing.json'

const modes = [{ id: 'attention', title: 'Attention policy', icon: Sparkles }, { id: 'delivery', title: 'Evidence delivery', icon: Radio }]
const attentionArms = [{ id: 'baseline', title: 'Engagement' }, { id: 'intervention', title: 'Information gain' }]
const deliveryArms = [{ id: 'baseline', title: 'Recorded delivery' }, { id: 'intervention', title: 'Edited delivery' }]
const colors = { baseline: '#644bdf', intervention: '#008f7e' }
const delta = (a, b) => new Intl.NumberFormat('en-US', {
  maximumFractionDigits: 2, signDisplay: 'exceptZero',
}).format((b - a) * 100).replace('-', '−')
const draft = { audience: 'reporter', release_tick: 1, reposts: true, bundle: false }
const deliverySources = { ...bySource, ...Object.fromEntries(briefing.map(source =>
  [source.source_id, { title: source.title, origin: source.publisher, text: source.post }])) }

function ForkButton({ busy, again }) {
  return <button className="primary-button justify-center" type="submit" disabled={busy}>
    {busy ? <LoaderCircle size={16} className="animate-spin" /> : <GitFork size={16} />}
    {busy ? 'Verifying futures…' : again ? 'Run fork again' : 'Create fork'}
  </button>
}

function StepControl({ ticks, tick, onTick, titleFor }) {
  return <div className="fork-steps" aria-label="Fork timeline">
    {ticks.map(step => <button key={step} type="button" aria-current={step === tick ? 'step' : undefined} onClick={() => onTick(step)}>
      <span>T{step}</span>{titleFor(step)}
    </button>)}
  </div>
}

function AttentionFork() {
  const session = useExperiment()
  const [archived, setArchived] = useState(false)
  const [count, setCount] = useState(16)
  const [pair, setPair] = useState(0)
  const [branch, setBranch] = useState('intervention')
  const [tick, setTick] = useState(2)
  const [actor, setActor] = useState('reporter')

  const result = session.result ?? (archived ? savedFork : null)
  const shared = result ?? savedFork
  const primary = result?.arms[branch].futures[pair]
  const other = result?.arms[branch === 'baseline' ? 'intervention' : 'baseline'].futures[pair]
  const frame = tick === 3 && primary ? primary.frame : shared.prefix[Math.min(tick, 2)]
  const prior = shared.prefix.at(-1).probability
  const p = attentionArms.map(arm => result?.arms[arm.id].probability ?? prior)
  const candidateScores = savedFork.arms.intervention.futures[0].frame.actors.reporter.attention

  async function run(event) {
    event.preventDefault()
    if (await session.run('fork', { pairs: count })) {
      setArchived(false)
      setPair(0)
      setTick(3)
    }
  }

  return <>
    <div className="simulation-grid">
      <div className="simulation-canvas">
        <ActorNetwork actors={archive.actors} followers={shared.followers ?? savedFork.followers} frame={frame} selected={actor} onSelect={setActor}
          sources={bySource} branch={tick === 3 ? branch : undefined} pulse={`${tick}:${branch}:${pair}`}
          attention={tick === 3 ? primary?.chosen_source : null} signal={pct(frame.probability) + ' Yes'} forecastActor="reporter" />
        <div className="fork-transport">
          <form className="fork-form" onSubmit={run}>
            <ForkButton busy={session.busy} again={!!session.result} />
            <label className="field-label">Pairs
              <select value={count} disabled={session.busy} onChange={event => setCount(Number(event.target.value))}>
                {[4, 8, 16].map(value => <option key={value}>{value}</option>)}
              </select>
            </label>
            {!result && <button type="button" className="text-button" disabled={session.busy} onClick={() => { setArchived(true); setTick(3) }}>
              <Archive size={15} /> View archived comparison
            </button>}
            {result && <p className="run-status" aria-live="polite">{archived ? 'Archived run' : 'Live run'} · {result.verified_futures} verified futures
              {archived && ' · One inspectable pair'}</p>}
          </form>
          {session.error && <p className="error-text" role="alert">{session.error} Start the demo engine or open the archive.</p>}
          <div className="branch-controls"><Segmented options={attentionArms} selected={branch} label="Inspect branch"
            disabled={!result} onSelect={selected => { setBranch(selected); setTick(3) }} />
            {result && <label className="field-label">Matched pair
              <select value={pair} onChange={event => setPair(Number(event.target.value))}>
                {result.arms.baseline.futures.map((row, index) => <option key={row.pair} value={index}>{row.pair}</option>)}
              </select></label>}
          </div>
          <StepControl ticks={result ? [0, 1, 2, 3] : [0, 1, 2]} tick={tick} onTick={setTick}
            titleFor={step => ['Starting state', 'CPI release', 'Shared checkpoint', 'Branch decision'][step]} />
        </div>
      </div>
      <div className="simulation-side">
        <section className="readout-panel">
          <div className="readout-title"><GitFork size={17} /><h2>Matched forecast</h2></div>
          <div className="readout-value"><strong>{result ? delta(...p) + ' pp' : pct(prior)}</strong>
            <span>{result ? 'change with information gain' : 'Yes at checkpoint'}</span></div>
          <ForecastChart ticks={[2, 3]} tick={result ? 1 : 0} max={.02}
            series={attentionArms.map((arm, index) => ({ id: arm.id, points: [prior, p[index]], color: colors[arm.id], linear: true }))}
            label={result ? `Engagement ${pct(p[0])}; information gain ${pct(p[1])}` : `Checkpoint: ${pct(prior)} Yes`} />
          {result ? <div className="branch-results">
            {attentionArms.map((arm, index) => <div key={arm.id}>
              <span><i style={{ backgroundColor: colors[arm.id] }} />{arm.title}</span>
              <strong>{pct(p[index])}</strong>
              <small>{explainSource(result.arms[arm.id].futures[pair].chosen_source).title}</small>
            </div>)}
          </div> : <p>The reporter receives both reports and can read one. Create a fork to compare the two policies.</p>}
          {result && <p>The joint release model updates the forecast from the report the reporter reads.</p>}
        </section>
        <ActorInspector actor={actor} frame={frame} previousFrame={shared.prefix[tick - 1]} otherFrame={tick === 3 ? other?.frame : null} actors={archive.actors}
          forecastActor="reporter"
          sources={bySource} pickedSource={tick === 3 && actor === 'reporter' ? primary?.chosen_source : null} />
      </div>
    </div>

    <div className="replay-details">
      <DeliveryLog frame={frame} sources={bySource} />
      <section className="settlement-panel attention-ledger">
        <header className="section-heading"><span className="soft-icon"><Sparkles size={17} /></span><div>
          <h2>One reading slot, two reports</h2><p>Expected reduction in uncertainty about settlement.</p>
        </div></header>
        {candidateScores.map(row => <div className="attention-source" key={row.source_id}>
          <strong>{explainSource(row.source_id).title}</strong><span>{row.information_gain_bits.toFixed(5)} bits</span>
        </div>)}
      </section>
    </div>
    <Receipt label="Fork receipt" rows={[
      ['Shared checkpoint SHA-256', shared.checkpoint_sha256],
      ...(primary ? [['Matched seed', primary.seed], ['Current branch journal SHA-256', primary.journal_sha256],
        ['Other branch journal SHA-256', other.journal_sha256]] : []),
    ]} />
  </>
}

function DeliveryFork() {
  const [settings, setSettings] = useState(draft)
  const [actor, setActor] = useState('reporter')
  const [branch, setBranch] = useState('intervention')
  const [tick, setTick] = useState(0)
  const [pair, setPair] = useState(0)
  const session = useExperiment()
  const result = session.result
  const original = archive.futures[pair].frames.map(id => archive.frames[id])
  const edited = result?.futures[pair].frames
  const frame = branch === 'intervention' && edited ? edited[tick] : original[tick]
  const other = edited && (branch === 'intervention' ? original[tick] : edited[tick])
  const originalMean = original.map((_, index) => archive.futures.reduce((sum, future) =>
    sum + archive.frames[future.frames[index]].probability, 0) / archive.futures.length)
  const set = (key, value) => setSettings(previous => ({ ...previous, [key]: value }))
  const stale = result && Object.keys(settings).some(key => settings[key] !== result.settings[key])
  async function run(event) {
    event.preventDefault()
    if (await session.run('forecast', settings)) {
      setBranch('intervention')
      setTick(3)
    }
  }

  return <>
    <div className="simulation-grid">
      <div className="simulation-canvas">
        <ActorNetwork actors={archive.actors} followers={archive.followers} frame={frame} selected={actor} onSelect={setActor}
          sources={deliverySources} branch={result ? branch : undefined} pulse={`${branch}:${pair}:${tick}`} />
        <div className="fork-transport">
          <div className="branch-controls"><Segmented options={deliveryArms} selected={result ? branch : 'baseline'} label="Inspect branch" disabled={!result} onSelect={setBranch} />
            <label className="field-label">Matched pair<select value={pair} onChange={event => setPair(Number(event.target.value))}>
              {archive.futures.map((future, index) => <option key={future.number} value={index}>{future.number}</option>)}
            </select></label></div>
          <StepControl ticks={[0, 1, 2, 3]} tick={tick} onTick={setTick}
            titleFor={step => step === result?.settings.release_tick && branch === 'intervention' ? 'Edited release' :
              result && branch === 'intervention' ? ['Starting state', 'Round 1', 'Round 2', 'Forecast closes'][step] : forecastStages[step]} />
        </div>
      </div>
      <section className="readout-panel delivery-settings">
        <div className="readout-title"><Radio size={17} /><h2>Edit evidence delivery</h2></div>
        <p>Choose who gets the first CPI report and when. Compare both runs using the original 16 seeds.</p>
        <form onSubmit={run}>
          <label className="field-label">Initial recipient
            <select value={settings.audience} onChange={event => set('audience', event.target.value)}>
              <option value="all">Everyone</option>
              {Object.keys(archive.actors).map(id => <option key={id} value={id}>{actorName(id)}</option>)}
            </select>
          </label>
          <label className="field-label">Release tick
            <select value={settings.release_tick} onChange={event => set('release_tick', Number(event.target.value))}>
              {[1, 2, 3, 4].map(step => <option key={step} value={step}>{step === 4 ? 'T4 · After close' : 'T' + step}</option>)}
            </select>
          </label>
          <label className="check-field"><input type="checkbox" checked={settings.reposts} onChange={event => set('reposts', event.target.checked)} /> Allow reposts</label>
          <label className="check-field"><input type="checkbox" checked={settings.bundle} onChange={event => set('bundle', event.target.checked)} /> Give actors opening briefings</label>
          <ForkButton busy={session.busy} again={!!result} />
        </form>
        {session.error && <p className="error-text" role="alert">{session.error}</p>}
        {stale && <p className="run-status">Run again to apply the edited settings.</p>}
        {result && <div className="branch-results">
          <div><span>Recorded forecast</span><strong>{pct(originalMean[tick])}</strong></div>
          <div><span>Edited forecast</span><strong>{pct(result.probabilities[tick])}</strong></div>
          <div><span>Mean CPI reach at close</span><strong>{result.reach.toFixed(1)} of 6</strong></div>
        </div>}
      </section>
    </div>
    <div className="replay-details">
      <DeliveryLog frame={frame} sources={deliverySources} />
      <ActorInspector actor={actor} frame={frame} otherFrame={other} actors={archive.actors} sources={deliverySources} />
    </div>
    {edited && <Receipt label="Edited run receipt" rows={[
      ['Matched seed', result.futures[pair].seed], ['Edited journal SHA-256', result.futures[pair].journal_sha256],
    ]} />}
  </>
}

export default function Fork({ active }) {
  const [mode, setMode] = useState('attention')
  return <div hidden={!active}>
    <CaseHeading name="Fork the June inflation forecast"
      description="Continue from a shared checkpoint. See how a different rule changes the same world.">
      <MarketLink />
    </CaseHeading>
    <div className="fork-mode"><Segmented options={modes} selected={mode} onSelect={setMode} label="Fork experiment" /></div>
    {mode === 'attention' ? <AttentionFork /> : <DeliveryFork />}
  </div>
}
