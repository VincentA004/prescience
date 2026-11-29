import { useState } from 'react'
import { Activity, ArrowRight, ArrowUpRight, GitFork, LoaderCircle, ScanFace, SlidersHorizontal } from 'lucide-react'
import { Link } from 'react-router-dom'
import { ActorInspector } from '../Network'
import { Receipt } from '../Controls'
import { useExperiment } from '../useExperiment'
import { archive, bySource, pct } from '../data'
import { checkpoint, followers, futures, means, reports, signedPoints, universeNumber } from './case'
import { EvidenceLog, Segments, Signals, SimulationBoard, Trace, Transport, useInspector, useSimulationKeys } from './StageParts'
import TransferMap from './TransferMap'

const choices = ['First release', 'Second release', 'Forecast close', 'After close']
const labels = ['Historical prior', 'First round', 'Second round', 'Forecast closes']
const draft = { source_id: reports[0].id, release_tick: 4 }
const branchOptions = [{ id: 'recorded', label: 'Recorded' }, { id: 'edited', label: 'Alternative' }]
const inspectorOptions = [
  { id: 'setup', label: 'Rewrite', icon: SlidersHorizontal },
  { id: 'activity', label: 'Activity', icon: Activity },
  { id: 'actor', label: 'Actor', icon: ScanFace },
]

export default function Rewrite({ number, active }) {
  const [settings, setSettings] = useState(draft)
  const { result, busy, error, run: runExperiment } = useExperiment()
  const [tick, setTick] = useState(1)
  const [branch, setBranch] = useState('recorded')
  const { actor, pane, setPane, inspectActor, inspectorRef } = useInspector('setup')
  useSimulationKeys({ active, tick, seek: setTick })

  const pair = number - 1
  const original = futures[pair]
  const edited = result?.futures[pair]
  const current = branch === 'edited' && edited ? edited : original
  const frame = current.frames[tick]
  const forecastSource = frame.actors.reporter.attention.find(row => row.reason === 'attended')?.source_id
  const scheduled = result?.settings ?? settings
  const report = reports.find(row => row.id === scheduled.source_id)
  const stale = result && Object.keys(draft).some(key => settings[key] !== result.settings[key])
  const finalDelta = result ? signedPoints(means.at(-1), result.probabilities.at(-1)) : null
  const update = (name, value) => setSettings(previous => ({ ...previous, [name]: value }))

  async function run(event) {
    event.preventDefault()
    if (await runExperiment('rewrite-source', settings)) {
      setBranch('edited')
      setTick(3)
    }
  }

  return <SimulationBoard inspectorRef={inspectorRef}
    canvas={<TransferMap followers={result?.followers ?? followers} frame={frame}
      selected={pane === 'actor' ? actor : null} onSelect={inspectActor}
      active={active} pulse={`${pair}:${branch}:${tick}`}
      context={result ? `Pair ${universeNumber(number)}` : `Future ${universeNumber(number)}`}
      controls={result && <Segments options={branchOptions} value={branch} onChange={setBranch} label="Timeline branch" />}
      attention={forecastSource} />}
    timeline={<Transport tick={tick} seek={setTick} labels={labels} />}
    inspector={<>
      <div className="workspace-inspector-tabs"><Segments options={inspectorOptions} value={pane} onChange={setPane} label="Inspector view" /></div>
      {pane === 'setup' ? <>
        <div className="workspace-inspector-body">
          <form onSubmit={run} className="workspace-editor">
            <div className="workspace-inspector-heading"><h2>Reschedule a report</h2><span>{futures.length} matched seeds</span></div>
            <label><span>Report</span><select aria-label="Report" value={settings.source_id} onChange={event => update('source_id', event.target.value)}>
              {reports.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
            </select></label>
            <label><span>Release tick</span><select aria-label="Release tick" value={settings.release_tick} onChange={event => update('release_tick', Number(event.target.value))}>
              {choices.map((name, index) => <option value={index + 1} key={name}>T{index + 1} · {name}</option>)}
            </select></label>
            <button type="submit" className="workspace-primary" disabled={busy}>{busy ? <LoaderCircle size={15} className="animate-spin" /> : <GitFork size={15} />}
              {busy ? 'Running 16 futures…' : result ? 'Run again' : 'Run alternative'}</button>
            {error && <p className="workspace-error" role="alert">{error}</p>}
          </form>
          {result ? <section className="workspace-branch-result" aria-live="polite">
            <div className="workspace-inspector-heading"><h2>Ensemble comparison</h2>
              <span>{report.code} · T{report.release} → T{scheduled.release_tick}</span></div>
            <div className="workspace-pair-metrics">
              <div><span><i />Recorded</span><strong>{pct(means[tick])}</strong></div>
              <div><span><i />Alternative</span><strong>{pct(result.probabilities[tick])}</strong></div>
            </div>
            <Trace tick={tick} reveal series={[{ name: 'Recorded', values: means }, { name: 'Alternative', values: result.probabilities, tone: 'alternative' }]}
              label={`Tick ${tick}. Recorded mean ${pct(means[tick])} Yes. Alternative mean ${pct(result.probabilities[tick])} Yes.`} />
            <p><strong>{finalDelta} percentage points at close.</strong>
              {scheduled.release_tick === 4 && ' The edited release missed the forecast window.'}
              {stale && ' Run again to apply the new settings.'}</p>
          </section> : <div className="workspace-release-plan">
            <div><strong>{report.name}</strong><span>T{report.release} <ArrowRight size={12} /> T{scheduled.release_tick}</span></div>
            <p>All other releases and seeds stay fixed.</p>
          </div>}
          <Signals frame={frame} />
        </div>
        <div className="workspace-inspector-foot">
          {edited && <Receipt label="Matched pair receipts" rows={[
            ['Matched seed', edited.seed], ['Recorded journal SHA-256', original.journal_sha256],
            ['Alternative journal SHA-256', edited.journal_sha256], ['Recorded T2 checkpoint SHA-256', checkpoint],
            ['Alternative starting checkpoint SHA-256', result.checkpoint_sha256],
          ]} />}
          <Link className="workspace-advanced" to="/forecasts?tab=fork">Attention policy experiment <ArrowUpRight size={13} /></Link>
        </div>
      </> : <div className="workspace-inspector-body">
        {pane === 'activity' ? <EvidenceLog frames={current.frames} tick={tick} seek={setTick} />
          : actor ? <ActorInspector actor={actor} frame={frame} previousFrame={current.frames[tick - 1]} actors={archive.actors} sources={bySource}
            forecastActor="reporter" pickedSource={actor === 'reporter' ? forecastSource : null}
            otherFrame={edited ? (branch === 'edited' ? original.frames[tick] : edited.frames[tick]) : null} />
            : <p className="workspace-empty">Select an actor in the network to inspect its belief and evidence.</p>}
      </div>}
    </>} />
}
