import { Archive, ArrowLeft, ArrowUpRight, BookOpen, ChevronRight, Search } from 'lucide-react'
import { actorEdits, allAgents, editTypes, percent, signed, sourceName } from './data'

const titleCase = word => word ? word[0].toUpperCase() + word.slice(1) : 'Neutral'

function valueLabel(kind, value) {
  if (value == null) return 'Seeded'
  if (kind === 'push_tick') return 'T' + value
  if (editTypes[kind].unit === '%') return Math.round(value * 100) + '%'
  if (editTypes[kind].unit === '×') return value.toFixed(2) + '×'
  return value + (kind === 'reading_slots' ? value === 1 ? ' slot' : ' slots' : value === 1 ? ' tick' : ' ticks')
}

const meterSegments = Array.from({ length: 12 }, (_, index) => index)

function TraitSegments({ fraction }) {
  return <div className="in-trait-meter" aria-hidden="true">
    {meterSegments.map(index => <i key={index} data-filled={index < Math.round(fraction * meterSegments.length)} />)}
  </div>
}

function TraitSlider({ kind, value, original, busy, onChange }) {
  const { label, min, max, unit } = editTypes[kind]
  const scale = unit === '%' ? 100 : 1
  const shown = value ?? original ?? (min + max) / 2
  const sliderValue = unit === '×' ? Number(shown.toFixed(2)) : Math.round(shown * scale)
  const fraction = (sliderValue / scale - min) / (max - min)
  const display = value == null && original == null ? 'Seeded' : valueLabel(kind, sliderValue / scale)
  return <label className="in-trait-slider">
    <div className="in-trait-label"><span>{label}</span><strong>{display}</strong></div>
    <div className="in-slider-track" style={{ '--position': (fraction * 100) + '%' }}>
      <TraitSegments fraction={fraction} />
      <span className="in-slider-thumb" aria-hidden="true" />
      <input type="range" aria-label={label} aria-valuetext={display} step={unit === '×' ? '.01' : '1'}
        min={min * scale} max={max * scale} value={sliderValue} disabled={busy}
        onChange={event => onChange(event.currentTarget.valueAsNumber / scale)} />
    </div>
  </label>
}

export function DraftEditor({ actors, schedule, defaultReport, target, onTarget, originalTraits, editValue, onChange, onMax, edits, onUndo, onRun, busy, error, onClose }) {
  const [group, selected] = target
  const entries = group === 'agent'
    ? [[allAgents, 'All agents'], ...Object.entries(actors).map(([key, actor]) => [key, actor.name])]
    : Object.keys(schedule).map(key => [key, sourceName(key)])
  const actor = actors[selected], together = selected === allAgents, when = editValue('push_tick', selected)
  return <div className="in-draft">
    <div className="in-inspector-heading"><h2>Draft fork</h2><button type="button" onClick={onClose}>Close</button></div>
    <div className="in-tabs in-draft-tabs" aria-label="Edit targets">
      <button type="button" aria-pressed={group === 'agent'} onClick={() => onTarget(['agent', 'reporter'])}>Agents</button>
      <button type="button" aria-pressed={group === 'report'} onClick={() => onTarget(['report', defaultReport])}>Reports</button>
    </div>
    <label className="in-find"><Search size={13} /><select aria-label={group === 'agent' ? 'Find an agent' : 'Find a report'}
      value={selected} onChange={event => onTarget([group, event.target.value])}>
      {entries.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
    </select></label>
    <section className="in-object" aria-label="Selected target">
      <div className="in-object-heading">
        <h3>{group === 'agent' ? together ? 'All agents' : actor.name : sourceName(selected)}</h3>
        {together && <button type="button" className="in-max-traits" disabled={busy} onClick={onMax}>Max all traits</button>}
      </div>
      {group === 'agent' ? <>
        {together ? <p>Individual edits take priority.</p> : <p>{actor.role} · {actor.city}</p>}
        <div className="in-agent-edits" aria-label="Intrinsic traits">
          {actorEdits.map(kind => <TraitSlider key={selected + kind} kind={kind} value={editValue(kind, selected)} busy={busy}
            original={kind === 'reading_slots' ? 1 : originalTraits?.[kind === 'repost_delay' ? 'delay' : kind]}
            onChange={next => onChange(kind, selected, next)} />)}
        </div>
      </> : <>
        <div className="in-choice-ticks" aria-label="Delivery tick">
          {[1, 2, 3, 4].map(tick => <button type="button" key={tick} aria-pressed={when === tick} disabled={busy}
            onClick={() => onChange('push_tick', selected, tick)}>T{tick}</button>)}
        </div>
        {when > 3 && <p>After forecast close. Archive access remains available.</p>}
      </>}
    </section>
    <section className="in-pending"><h3>Pending changes <span>{edits.length}</span></h3>
      {edits.length === 0 && <p>Select an agent or move a report.</p>}
      {edits.map(({ kind, target, value }) => <div key={kind + target} className="in-pending-row">
        <button type="button" onClick={() => onTarget([kind === 'push_tick' ? 'report' : 'agent', target])}>
          <b>{kind === 'push_tick' ? sourceName(target) : target === allAgents ? 'All agents' : actors[target].name}</b><small>{editTypes[kind].label}</small>
        </button>
        <span className="in-mono">{valueLabel(kind, kind === 'push_tick' ? schedule[target] : kind === 'reading_slots' ? 1 : null)}
          {' → '}{valueLabel(kind, value)}</span>
        <button type="button" disabled={busy} onClick={() => onUndo(kind, target)}>Undo</button>
      </div>)}
    </section>
    <footer className="in-run-footer">
      <div role="status">{error || (busy ? 'Running matched futures…' : '')}</div>
      <button type="button" className="in-run" disabled={busy || !edits.length} onClick={onRun}>
        {busy ? 'Running…' : 'Run 16 matched futures'}</button>
    </footer>
  </div>
}

const reportList = new Intl.ListFormat('en', { style: 'short', type: 'conjunction' })

export function ForecastMove({ frame, previous, forecaster, onSource }) {
  const added = frame.known.filter(id => !previous.known.includes(id))
  const before = percent(previous.probability), after = percent(frame.probability)
  const movement = frame.tick === 0 ? 'Starting forecast' : before === after ? 'Forecast unchanged' : before + ' → ' + after
  const content = <span className="in-move-copy">
    <strong>{movement}</strong>
    {added.length > 0 && <small>{forecaster} read {reportList.format(added.map(sourceName))}</small>}
  </span>
  return added.length
    ? <button type="button" className="in-forecast-move" onClick={() => onSource(added.length === 1 ? added[0] : null)}>
      {content}<ChevronRight size={13} />
    </button>
    : <div className="in-forecast-move">{content}</div>
}

export function Activity({ frame, actors, followers, onSource }) {
  const reposts = frame.events.filter(event => event.kind === 'share')
  const rows = [
    ...frame.events.filter(event => event.kind === 'archive_delivery').map(event => ({
      source: event.source, detail: actors[event.to[0]].name + ' received it', label: 'Archive', icon: Archive,
    })),
    ...reposts.map(event => ({
      source: event.source, detail: actors[event.from].name + ' → ' + (event.to.length || followers[event.from].length) + ' agents',
      label: 'Repost', icon: ArrowUpRight,
    })),
    ...frame.requests.map(row => ({ source: row.source_id,
      detail: actors[row.actor_id].name + ' · delivery T' + row.delivery_tick, label: 'Request', icon: Archive })),
    ...frame.events.filter(event => event.kind === 'release').map(event => ({ source: event.source,
      detail: event.to.length + ' recipients', label: 'Release', icon: BookOpen })),
  ]
  return <>
    <div className="in-engagement" aria-label="Engagement this tick">
      <div><b>{Object.values(frame.actors).filter(row => row.read.length).length}</b><span>Read</span></div>
      <div><b>{frame.requests.length}</b><span>Requests</span></div>
      <div><b>{reposts.length}</b><span>Reposts</span></div>
    </div>
    {rows.length ? rows.map(({ source, detail, label, icon: Icon }, i) => <button type="button" className="in-row"
      key={i + source} onClick={() => onSource(source)}><Icon size={13} /><span><b>{sourceName(source)}</b><small>{detail}</small></span>
      <em>{label}</em></button>) : <p className="in-empty">No evidence moved at this tick.</p>}
  </>
}

function TraitMeters({ traits, slots, comparison }) {
  if (!traits) return null
  const rows = [
    ['Sharing propensity', 'sharing_probability', percent, traits.sharing_probability],
    ['Exploration', 'exploration', percent, traits.exploration],
    ['Reaction intensity', 'reaction_intensity', value => value.toFixed(2) + '×', (traits.reaction_intensity - .7) / .6],
    ['Repost delay', 'delay', value => valueLabel('repost_delay', value), traits.delay / 6],
  ]
  if (slots != null) rows.push(['Reading slots', 'attention_slots', String, slots / 9])
  return <section className="in-traits" aria-labelledby="in-traits-title">
    <h3 id="in-traits-title">Intrinsic traits</h3>
    {rows.map(([label, key, format, fraction]) => {
      const [original, fork] = comparison?.map(row => format(row[key])) ?? []
      return <div className="in-trait" key={key}>
        <div className="in-trait-label"><span>{label}</span>
          {comparison && original !== fork
            ? <strong title="Original → Custom fork" aria-label={'Original ' + original + ', custom fork ' + fork}>{original} → {fork}</strong>
            : <strong>{format(traits[key])}</strong>}
        </div>
        <TraitSegments fraction={fraction} />
      </div>
    })}
  </section>
}

const stances = { for: 'Leans Yes', against: 'Leans No', mixed: 'Mixed' }
const followUps = { prices: 'Prices', jobs: 'Jobs', production: 'Production', regional: 'Regional reports' }

function AgentTick({ actor, selected, frame, sources, onSource }) {
  const trace = frame.actors[selected]
  const state = trace?.mental_state
  const change = trace ? trace.probability - trace.previous_probability : 0
  const sentiment = trace?.sentiment !== trace?.previous_sentiment
    ? titleCase(trace.previous_sentiment) + ' → ' + titleCase(trace.sentiment)
    : titleCase(trace?.sentiment)
  const actions = [
    ...frame.requests.filter(row => row.actor_id === selected).map(row => ({ ...row, label: 'Requested', Icon: Archive })),
    ...(frame.reposts ?? []).filter(row => row.actor_id === selected).map(row => ({ ...row, label: 'Reposted', Icon: ArrowUpRight })),
  ]

  return <section className="in-agent-tick" aria-label="This tick">
    <div className="in-tick-heading"><h3>This tick</h3><span className="in-mono">T{frame.tick}</span></div>
    <dl>
      <div><dt>{trace ? 'Belief' : 'Starting belief'}</dt><dd>{trace
        ? <>{percent(trace.previous_probability)} → {percent(trace.probability)}
          {Math.abs(change) >= .00005 && <small>{signed(change)}</small>}</>
        : percent(actor.prior)}</dd></div>
      {trace && <div><dt>Sentiment</dt><dd>{sentiment}</dd></div>}
      {state && <div><dt>Outlook</dt><dd>{stances[state.direction > 0 ? 'for' : state.direction < 0 ? 'against' : 'mixed']}</dd></div>}
      {followUps[state?.follow_up] && <div><dt>Follow-up topic</dt><dd>{followUps[state.follow_up]}</dd></div>}
    </dl>
    {trace?.read.length ? <div className="in-tick-reads">
      <h4>Read</h4>
      {trace.read.map(id => {
        const interpretation = state?.new_readings[id]
        return <details className="in-tick-report" key={id}>
          <summary className="in-row"><BookOpen size={13} /><span>{sourceName(id)}</span>
            {interpretation && <em>{stances[interpretation.stance]}</em>}<ChevronRight size={12} className="in-tick-chevron" /></summary>
          <div className="in-tick-note">
            {sources[id] && <><b>Report</b><p>{sources[id].text}</p></>}
            {interpretation && <><b>LLM note</b><p>{interpretation.reason}</p></>}
          </div>
        </details>
      })}
    </div> : <p className="in-tick-empty">{trace ? 'No new evidence' : 'Before the first release'}</p>}
    {actions.length > 0 && <div className="in-tick-actions">
      <h4>Actions</h4>
      {actions.map(({ source_id, delivery_tick, label, Icon }) =>
        <button type="button" className="in-row" key={label + source_id} onClick={() => onSource(source_id)}>
          <Icon size={13} /><span><b>{sourceName(source_id)}</b>
            <small>{label} · arrives T{delivery_tick}</small></span><ChevronRight size={12} />
        </button>)}
    </div>}
  </section>
}

export function Personas({ actors, frame, firstFrame, compareFrames, selected, onSelect, onSource, sources }) {
  const actor = actors[selected], trace = frame.actors[selected]
  const comparison = compareFrames?.map(row => row.actors[selected]?.traits)
  if (actor) return <div className="in-detail">
    <button type="button" className="in-back" onClick={() => onSelect(null)}><ArrowLeft size={13} /> All agents</button>
    <h2>{actor.name}</h2><p>{actor.role} · {actor.city}</p>
    <AgentTick key={selected + ':' + frame.tick} actor={actor} selected={selected} frame={frame}
      sources={sources} onSource={onSource} />
    <TraitMeters traits={trace?.traits ?? firstFrame?.actors[selected]?.traits} slots={trace?.traits?.attention_slots}
      comparison={comparison?.every(Boolean) ? comparison : null} />
    <p>{actor.background}</p>
    {actor.judgment?.watch_for && <><h3>Watching for</h3><p>{actor.judgment.watch_for}</p></>}
  </div>
  return Object.entries(actors).map(([key, person]) => <button type="button" className="in-row" key={key}
    onClick={() => onSelect(key)}><span><b>{person.name}</b><small>{person.city}</small></span>
    <em>{titleCase(frame.actors[key]?.sentiment)}</em><ChevronRight size={12} /></button>)
}

export function Sources({ sources, selected, frame, actors, frames, onSelect }) {
  const source = sources[selected]
  if (source) {
    const path = frames.slice(0, frame.tick).flatMap(row => [
      ...row.requests.filter(req => req.source_id === selected).map(req => [row.tick, req.actor_id, 'requested it']),
      ...row.events.filter(e => e.source === selected && e.kind === 'archive_delivery').map(e => [row.tick, e.to[0], 'received it']),
    ]).sort((a, b) => Number(b[1] === 'reporter') - Number(a[1] === 'reporter') || a[0] - b[0])
    return <div className="in-detail"><button type="button" className="in-back" onClick={() => onSelect(null)}><ArrowLeft size={13} /> All sources</button>
      <h2>{sourceName(selected)}</h2><p>{source.text}</p>
      <p className="in-source-status">{frame.known.includes(selected) ? 'Used in forecast' : 'Outside forecast at this tick'}</p>
      {path.length > 0 && <><h3>Archive path</h3>
        {path.map(([tick, actor, action], i) => <p key={i}><b className="in-mono">T{tick}</b> · {actors[actor].name} {action}</p>)}</>}
    </div>
  }
  return Object.keys(sources).map(id => <button type="button" className="in-row" key={id}
    onClick={() => onSelect(id)}><BookOpen size={13} /><span>{sourceName(id)}</span>
    {frame.known.includes(id) && <em>In forecast</em>}<ChevronRight size={12} /></button>)
}
