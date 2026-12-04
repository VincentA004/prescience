import { useEffect, useRef, useState } from 'react'
import { GitFork, Globe2, RotateCcw, Workflow } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import Globe, { defaultRotation } from './Globe'
import Timeline from './Timeline'
import { Activity, DraftEditor, ForecastMove, Personas, Sources } from './Inspector'
import { actorEdits, allAgents, atTick, close, editTypes, families, firstDifference, investigation, monthName, percent, policy, signed } from './data'
import './investigation.css'

function useRequest(path, enabled = true) {
  const [attempt, retry] = useState(0)
  const [result, setResult] = useState(null)
  const key = path + ':' + attempt
  useEffect(() => {
    if (!enabled) return undefined
    const control = new AbortController()
    investigation(path, { signal: control.signal })
      .then(data => { if (!control.signal.aborted) setResult({ key, data }) })
      .catch(error => { if (!control.signal.aborted) setResult({ key, error: error.message }) })
    return () => control.abort()
  }, [enabled, key, path])
  return { ...(result?.key === key ? result : {}), retry: () => retry(value => value + 1) }
}

function ContractPicker({ catalog, selected, onSelect }) {
  return <label className="in-select-label">Contract
    <select aria-label="Contract" value={selected} disabled={!catalog} onChange={event => onSelect(event.target.value)}>
      {catalog && Object.entries(families).map(([key, family]) => <optgroup label={family} key={key}>
        {catalog.contracts.filter(event => event.family === key).map(event =>
          <option value={event.id} key={event.id}>{monthName(event.month, 'short')} · {family}</option>)}
      </optgroup>)}
    </select>
  </label>
}

function Workspace({ data, comparison, rail, onMode }) {
  const [futureIndex, setFuture] = useState(Math.min(9, data.futures.length - 1))
  const [tick, setTick] = useState(3), [playing, setPlaying] = useState(false)
  const [rotation, setRotation] = useState(defaultRotation)
  const [tab, setTab] = useState('activity'), [actor, setActor] = useState(null), [source, setSource] = useState(null)
  const [side, setSide] = useState('original')
  const [reopen, setReopen] = useState(false), [edits, setEdits] = useState([])
  const [run, setRun] = useState(null), [saved, setSaved] = useState(null)
  const [submitting, setSubmitting] = useState(false), [reconnecting, setReconnecting] = useState(false)
  const initial = data.futures[0]
  const defaultReport = initial.rounds[0].known.find(id => id in initial.schedule) ?? Object.keys(initial.schedule)[0]
  const [draftTarget, setTarget] = useState(['report', defaultReport])
  const [error, setError] = useState('')
  const inspector = useRef(null), pending = useRef(null), activeFuture = useRef(futureIndex)
  activeFuture.current = futureIndex
  const forkPath = '/' + encodeURIComponent(data.contract.id) + '/fork'
  const runId = run?.run_id
  const restoring = comparison && run === null
  const running = run?.state === 'queued' || run?.state === 'running'
  const busy = restoring || running || submitting
  const progress = reconnecting && busy ? 'Reconnecting to the saved fork…' :
    restoring ? 'Checking for a saved fork…' : submitting ? 'Saving fork…' :
    running ? `${run.completed} / ${run.total} futures verified` : ''
  const editing = comparison && (reopen || !saved || busy)
  const baseline = data.futures[futureIndex]
  const fork = comparison && !editing ? saved?.futures[futureIndex] : null
  const before = atTick(baseline, tick, data.prior), after = fork ? atTick(fork, tick, data.prior) : null
  const inspected = after && side === 'fork' ? after : before
  const previous = atTick(after && side === 'fork' ? fork : baseline, Math.max(0, tick - 1), data.prior)
  const report = editing && draftTarget[0] === 'report' ? draftTarget[1] : null

  useEffect(() => () => pending.current?.abort(), [])
  useEffect(() => {
    if (!restoring && !running) return undefined
    const control = new AbortController()
    let timer
    const pollPath = runId ? forkPath + '/' + encodeURIComponent(runId) : forkPath

    async function poll() {
      try {
        const result = await investigation(pollPath, { signal: control.signal, cache: 'no-store' })
        if (control.signal.aborted) return
        setReconnecting(false)
        setRun(result)
        if (!runId && result.edits) setEdits(result.edits)
        if (runId && (result.state === 'queued' || result.state === 'running')) timer = setTimeout(poll, 400)
      } catch (failure) {
        if (control.signal.aborted) return
        if (failure.status === 404) {
          setRun({ state: 'empty' })
          setReconnecting(false)
          setError(failure.message)
          return
        }
        setReconnecting(true)
        timer = setTimeout(poll, 1200)
      }
    }

    poll()
    return () => { control.abort(); clearTimeout(timer) }
  }, [forkPath, restoring, running, runId])

  useEffect(() => {
    if (run?.state === 'failed') {
      setError(run.error)
      return
    }
    if (run?.state !== 'done' || run.run_id === saved?.run_id) return
    if (run.contract !== data.contract.id || run.policy !== policy || run.futures.length !== data.futures.length ||
        run.futures.some((future, index) => future.seed !== data.futures[index].seed)) {
      setError('The saved fork did not match the original run and seeds.')
      return
    }
    setSaved(run); setReopen(false); setTab('activity')
    if (comparison) {
      setSide('fork')
      setTick(firstDifference(data.futures[activeFuture.current], run.futures[activeFuture.current]))
    }
  }, [comparison, data, run, saved])

  useEffect(() => {
    if (!playing) return undefined
    const timer = setTimeout(() => {
      if (tick === 2) setPlaying(false)
      setTick(tick + 1)
    }, 1100)
    return () => clearTimeout(timer)
  }, [playing, tick])

  function seek(newTick) { setPlaying(false); setTick(newTick) }

  function chooseMode(compare) {
    setPlaying(false)
    setSide('original')
    if (!compare) setReopen(false)
    onMode(compare)
  }

  function selectActor(id, world = 'original') {
    if (editing) setTarget(['agent', id])
    else { setActor(id); setSource(null); setSide(world); setTab('agents') }
    if (id && innerWidth <= 760) inspector.current?.scrollIntoView({ block: 'start' })
  }

  function selectSource(id) { setSource(id); setTab('sources') }

  function editValue(kind, target) {
    return edits.find(edit => edit.kind === kind && edit.target === target)?.value ??
      (kind === 'push_tick' ? baseline.schedule[target] : inheritedValue(kind, target))
  }

  function inheritedValue(kind, target) {
    const groupValue = target === allAgents ? undefined : edits.find(edit => edit.kind === kind && edit.target === allAgents)?.value
    return groupValue ?? (kind === 'reading_slots' ? 1 : undefined)
  }

  function undo(kind, target) {
    setError('')
    setEdits(previous => previous.filter(edit => edit.kind !== kind || edit.target !== target))
  }

  function change(kind, target, value) {
    const { min, max, unit } = editTypes[kind]
    if (busy || !Number.isFinite(value) || (!unit && !Number.isInteger(value)) || value < min || value > max) return
    if (kind === 'reading_slots' && value === inheritedValue(kind, target) || kind === 'push_tick' && value === baseline.schedule[target]) {
      undo(kind, target)
      return
    }
    setError('')
    setEdits(previous => [...previous.filter(edit => edit.kind !== kind || edit.target !== target), { kind, target, value }])
  }

  function maximizeRoster() {
    if (busy) return
    setError('')
    setEdits(previous => [
      ...previous.filter(edit => edit.kind === 'push_tick'),
      ...actorEdits.map(kind => ({ kind, target: allAgents, value: editTypes[kind].max })),
    ])
  }

  async function runFork() {
    if (!edits.length || busy || pending.current) return
    const control = new AbortController()
    pending.current = control
    setSubmitting(true); setError(''); setPlaying(false)
    try {
      const result = await investigation(forkPath, {
        method: 'POST', signal: control.signal,
        headers: { 'Content-Type': 'application/json', Prefer: 'respond-async' },
        body: JSON.stringify({ edits }),
      })
      if (control.signal.aborted) return
      setRun(result)
    } catch (failure) {
      if (!control.signal.aborted) setError(failure.message)
    } finally {
      if (pending.current === control) pending.current = null
      if (!control.signal.aborted) setSubmitting(false)
    }
  }

  const endDeltas = fork ? data.futures.map((world, index) => close(saved.futures[index]) - close(world)) : []
  const variation = endDeltas.filter(delta => Math.abs(delta) > 1e-12).length
  const aggregate = endDeltas.length ? endDeltas.reduce((total, delta) => total + delta, 0) / endDeltas.length : null
  const values = world => [data.prior, ...world.rounds.map(round => round.probability)]
  const marker = editing ? draftTarget[0] === 'agent' ? draftTarget[1] : null : actor || 'reporter'

  return <>
    <div className="in-mode" aria-label="Investigation view">
      <button type="button" aria-pressed={!comparison} onClick={() => chooseMode(false)}>Replay</button>
      <button type="button" aria-pressed={comparison} onClick={() => chooseMode(true)}>Compare</button>
    </div>
    <div className={'in-grid' + (editing ? ' in-editing' : '')}>
      <aside className="in-rail" aria-label="Run settings">
        {rail}
        <label className="in-select-label">Future<select aria-label="Future" value={futureIndex} onChange={event => {
          setPlaying(false); setFuture(Number(event.target.value)); setSource(null)
        }}>
          {data.futures.map((future, i) => <option key={future.seed} value={i}>Future {String(i + 1).padStart(2, '0')}</option>)}
        </select></label>
        <dl><div><dt>Master seed</dt><dd>{data.master}</dd></div>
          <div><dt>Future seed</dt><dd title={baseline.seed}>{baseline.seed.slice(0, 6)}…{baseline.seed.slice(-3)}</dd></div></dl>
        {comparison && !editing && <button type="button" className="in-edit-button" onClick={() => {
          setPlaying(false); setReopen(true); setEdits(saved.edits)
        }}><GitFork size={14} /> Edit fork</button>}
        <div className="in-rail-foot"><span />Coordinated search</div>
      </aside>
      <main className="in-workspace" id="investigation-main">
        <div className="in-heading"><h1>{data.contract.question}</h1>
          <button type="button" className="in-icon in-reset" aria-label="Reset globe" onClick={() => setRotation(defaultRotation)}><RotateCcw size={15} /></button></div>
        <div className="in-maps">
          <Globe title={comparison ? 'Original' : null} value={comparison ? percent(before.probability) : null} actors={data.actors}
            followers={baseline.followers} frame={before} rotation={rotation} onRotate={setRotation} selected={marker}
            onSelect={id => selectActor(id)} compact={comparison} clock={baseline.seed + ':' + tick} />
          {comparison && <Globe title={editing ? 'Draft fork' : 'Custom fork'} value={after ? percent(after.probability) : null} actors={data.actors}
            followers={baseline.followers} frame={after ?? before} rotation={rotation} onRotate={setRotation} selected={marker}
            onSelect={id => selectActor(id, 'fork')} draft={editing} compact clock={(fork?.journal ?? baseline.seed) + ':' + tick} />}
        </div>
        <div className="in-legend"><span><i />Read</span><span><i />Archive delivery</span><span><i />Repost</span></div>
      </main>
      <Timeline tick={tick} seek={seek} playing={playing} onPlay={() => {
        if (tick === 3) setTick(0)
        setPlaying(!playing)
      }} before={values(baseline)} after={fork ? values(fork) : null} draft={editing} report={report}
      oldTick={report ? baseline.schedule[report] : null} newTick={report ? editValue('push_tick', report) : null}
      onMove={value => change('push_tick', report, value)} />
      <aside ref={inspector} className="in-inspector" aria-label={editing ? 'Draft fork editor' : 'Replay inspector'}>
        {editing ? <DraftEditor actors={data.actors} schedule={baseline.schedule} defaultReport={defaultReport} target={draftTarget}
          originalTraits={(before.actors[draftTarget[1]] ?? baseline.rounds[0].actors[draftTarget[1]])?.traits}
          onTarget={setTarget} editValue={editValue} onChange={change} onMax={maximizeRoster} edits={edits} onUndo={undo} onRun={runFork}
          busy={busy} progress={progress} error={error}
          onClose={() => { if (saved && !busy) setReopen(false); else chooseMode(false) }} /> : <>
          <section className="in-forecast"><h2>Chance of Yes</h2>
            <div className="in-forecast-value in-mono">{percent(inspected.probability)}</div>
            {after && <div className="in-result"><div><span>Original</span><b>{percent(before.probability)}</b></div>
              <div><span>Custom fork</span><b>{percent(after.probability)}</b></div>
              <div><span>Close · 16 futures</span><b>{signed(aggregate)}</b></div>
              <div><span>Forecasts changed</span><b>{variation} / 16</b></div></div>}
          </section>
          <ForecastMove frame={inspected} previous={previous} forecaster={data.actors.reporter.name.split(' ')[0]}
            onSource={selectSource} />
          {after && <div className="in-tabs in-world-pick" aria-label="Inspect world">
            <button type="button" aria-pressed={side === 'original'} onClick={() => setSide('original')}>Original</button>
            <button type="button" aria-pressed={side === 'fork'} onClick={() => setSide('fork')}>Custom fork</button>
          </div>}
          <div className="in-tabs" aria-label="Inspector view">{[['activity', 'Activity'], ['agents', 'Agents'], ['sources', 'Sources']].map(([key, label]) =>
            <button type="button" key={key} aria-pressed={tab === key} onClick={() => { setTab(key); setActor(null); setSource(null) }}>{label}</button>)}</div>
          <div className="in-inspector-scroll">
            {tab === 'activity' && <Activity frame={inspected} actors={data.actors} followers={baseline.followers} onSource={selectSource} />}
            {tab === 'agents' && <Personas actors={data.actors} frame={inspected} sources={baseline.sources}
              firstFrame={(after && side === 'fork' ? fork : baseline).rounds[0]} selected={actor}
              compareFrames={after ? tick ? [before, after] : [baseline.rounds[0], fork.rounds[0]] : null}
              onSelect={id => selectActor(id, side)} onSource={selectSource} />}
            {tab === 'sources' && <Sources sources={baseline.sources} selected={source} frame={inspected} actors={data.actors}
              frames={after && side === 'fork' ? fork.rounds : baseline.rounds} onSelect={selectSource} />}
          </div>
        </>}
      </aside>
    </div>
  </>
}

export default function Investigation() {
  const [params, setParams] = useSearchParams()
  const catalog = useRequest('')
  const contracts = catalog.data?.contracts
  const requested = params.get('event')
  const id = contracts?.some(event => event.id === requested) ? requested : catalog.data?.default ?? ''
  const result = useRequest('/' + encodeURIComponent(id), !!id)
  const compare = ['fork', 'rewrite', 'compare'].includes(params.get('tab'))
  function update(key, value) {
    const next = new URLSearchParams(params)
    if (value) next.set(key, value)
    else next.delete(key)
    setParams(next)
  }
  const picker = <ContractPicker catalog={catalog.data} selected={id} onSelect={event => update('event', event)} />
  const failure = catalog.error || result.error
  return <div className="in-console">
    <a className="in-skip" href="#investigation-main">Skip to investigation</a>
    <header className="in-top"><Link to="/" className="in-brand"><Workflow size={23} />Prescience</Link></header>
    {result.data ? <Workspace key={id} data={result.data} comparison={compare} rail={picker}
      onMode={enabled => update('tab', enabled ? 'compare' : null)} /> : <div className="in-loading">
      <aside className="in-rail">{picker}</aside><main id="investigation-main">
        {failure ? <><p role="alert">{failure}</p><button type="button" onClick={catalog.error ? catalog.retry : result.retry}>Retry</button></> :
          <p role="status">Loading original run…</p>}
      </main>
    </div>}
  </div>
}
