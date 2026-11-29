import { ArrowRight, ChevronLeft, ChevronRight, FileText, GitFork, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { actorName, bySource, explainSource, pct } from '../data'
import { futures, reportColors, reports, stageLabels, universeNumber } from './case'

export function useSimulationKeys({ active, tick, seek, toggle }) {
  useEffect(() => {
    if (!active) return
    function key(event) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.repeat ||
        event.target.closest?.('input, select, textarea, [contenteditable]')) return
      if (toggle && event.code === 'Space' && !event.target.closest?.('button, a, summary')) {
        event.preventDefault()
        toggle()
      }
      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault()
        seek(Math.min(stageLabels.length - 1, Math.max(0, tick + (event.key === 'ArrowRight' ? 1 : -1))))
      }
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [active, tick, seek, toggle])
}

export function FuturePicker({ selected, onSelect, runs = futures }) {
  return <section className="workspace-futures" aria-label="Choose a simulated future">
    <div className="workspace-rail-label"><h2>Futures</h2><span>{runs.length}</span></div>
    <div className="workspace-future-grid">
      {runs.map(future => {
        const order = future.frames.at(-1).events.filter(row => row.sender)
        return <button key={future.number} type="button" aria-label={'Future ' + universeNumber(future.number)}
          title={'Final repost order: ' + order.map(({ sender }) => actorName(sender)).join(' → ')}
          aria-pressed={selected === future.number} onClick={() => onSelect(future.number)}>
          <span>{universeNumber(future.number)}</span>
          <svg viewBox="0 0 22 12" aria-hidden="true">
            <path d="M3 6H19" stroke="currentColor" opacity=".55" />
            {order.map(({ source, sender }, index) => <circle key={source + sender}
              cx={order.length === 1 ? 11 : 5 + index * 12 / (order.length - 1)} cy="6" r="2.35" fill={reportColors[source]} />)}
          </svg>
        </button>
      })}
    </div>
  </section>
}

export function Segments({ options, value, onChange, label }) {
  return <div className="workspace-segments" role="group" aria-label={label}>
    {options.map(({ id, label: text, disabled, icon: Icon }) => <button key={id} type="button"
      aria-pressed={value === id} disabled={disabled} onClick={() => onChange(id)}>
      {Icon && <Icon size={14} aria-hidden="true" />}{text}
    </button>)}
  </div>
}

export function useInspector(initialPane) {
  const inspectorRef = useRef(null)
  const [actor, setActor] = useState(null)
  const [pane, setPane] = useState(initialPane)

  function inspectActor(id) {
    setActor(id)
    setPane('actor')
    if (matchMedia('(max-width: 820px)').matches) {
      inspectorRef.current?.focus({ preventScroll: true })
      inspectorRef.current?.scrollIntoView({ block: 'start' })
    }
  }

  return { actor, pane, setPane, inspectActor, inspectorRef }
}

export function SimulationBoard({ canvas, timeline, inspector, inspectorRef }) {
  return <div className="workspace-board">
    <section className="workspace-stage" aria-label="Simulation canvas">{canvas}{timeline}</section>
    <aside className="workspace-inspector" aria-label="Simulation inspector" ref={inspectorRef} tabIndex={-1}>{inspector}</aside>
  </div>
}

export function Transport({ tick, seek, playing, toggle, labels = stageLabels }) {
  const last = labels.length - 1
  const transportLabel = playing ? 'Pause replay' : tick === last ? 'Replay from start' : 'Play replay'
  return <section className="workspace-transport" aria-label="Simulation timeline">
    <div className="workspace-transport-head">
      <div className="workspace-playback">
        {toggle && <button type="button" className="workspace-play" onClick={toggle} aria-label={transportLabel}
          title={transportLabel + ' (Space)'}>
          {playing ? <Pause size={15} /> : tick === last ? <RotateCcw size={15} /> : <Play size={15} />}
        </button>}
        <button type="button" className="workspace-icon" aria-label="Previous tick" disabled={tick === 0} onClick={() => seek(tick - 1)}><ChevronLeft size={17} /></button>
        <button type="button" className="workspace-icon" aria-label="Next tick" disabled={tick === last} onClick={() => seek(tick + 1)}><ChevronRight size={17} /></button>
      </div>
      <h2>Timeline</h2>
      <span className="workspace-tick-count">T{tick} <i>/</i> T{last}</span>
    </div>
    <div className="workspace-timeline" role="group" aria-label="Jump to a tick" style={{ '--timeline-position': tick / last }}>
      {labels.map((label, index) => <button key={label} type="button" onClick={() => seek(index)}
        data-past={index < tick || undefined} aria-current={tick === index ? 'step' : undefined}>
        <i aria-hidden="true" />
        <span><small>T{index}</small>{label}</span>
      </button>)}
    </div>
  </section>
}

export function Trace({ series, tick, label, reveal = false }) {
  const left = 32, right = 300, top = 12, bottom = 108
  const largest = Math.max(.4, ...series.flatMap(row => row.values))
  const max = Math.ceil((largest - Number.EPSILON) * 10) / 10
  const x = index => left + index * (right - left) / 3
  const y = value => bottom - (bottom - top) * value / max
  return <svg className="workspace-trace" viewBox="0 0 310 132" role="img" aria-label={label}>
    {[max, max / 2, 0].map(value => <g key={value}>
      <text x={left - 7} y={y(value) + 3} textAnchor="end">{pct(value)}</text>
      <line x1={left} x2={right} y1={y(value)} y2={y(value)} className="trace-grid" />
    </g>)}
    {[0, 1, 2, 3].map(step => <text key={step} x={x(step)} y={125} textAnchor="middle" className={step === tick ? 'trace-current' : ''}>T{step}</text>)}
    <line x1={x(tick)} x2={x(tick)} y1={top} y2={bottom} className="trace-cursor" />
    {series.map(({ name, values, tone = 'recorded' }, position) => {
      const shown = values.slice(0, tick + 1)
      const path = shown.map((value, index) => index ? `H ${x(index)} V ${y(value)}` : `M ${x(0)} ${y(value)}`).join(' ')
      return <g key={name} className={`trace-series ${tone}`}>
        {series.length === 1 && shown.length > 1 && <path className="trace-fill" d={`${path} V ${bottom} H ${left} Z`} />}
        <path className={reveal && position > 0 ? 'trace-line trace-reveal' : 'trace-line'} d={path} pathLength="1" />
        {shown.map((value, index) => <circle key={index} cx={x(index)} cy={y(value)} r={index === tick ? 4.4 : 2.4} />)}
      </g>
    })}
  </svg>
}

export function EvidenceLog({ frames, tick, seek }) {
  const history = frames.slice(0, tick + 1).flatMap(frame =>
    frame.events.filter(event => event.source && event.recipients.length).map(event => ({ ...event, tick: frame.tick })))
  return <section className="workspace-activity" aria-label="Evidence activity">
    <h2>Evidence transfers</h2>
    {history.length ? <ol>{history.map((event, index) => {
      const report = explainSource(event.source, bySource)
      const Icon = event.sender ? GitFork : FileText
      return <li key={index}><button type="button" onClick={() => seek(event.tick)} aria-current={tick === event.tick ? 'step' : undefined}>
        <Icon size={14} style={{ color: reportColors[event.source] }} aria-hidden="true" />
        <span><strong>{report.title}</strong><small>{event.sender ? actorName(event.sender) : 'Release'} <ArrowRight size={10} />
          {event.recipients.map(actorName).join(', ')}</small></span><span className="workspace-event-tick">T{event.tick}</span>
      </button></li>
    })}</ol> : <p>No reports released at this tick.</p>}
  </section>
}

export function Signals({ frame }) {
  const reporter = frame.actors.reporter.memory
  return <section className="workspace-signals" aria-label="Report status for the forecast">
    <h2>Evidence</h2>
    <ul>{reports.map(report => {
      const memory = reporter.find(record => record.source === report.id)
      const seen = Object.values(frame.actors).some(actor => actor.memory.some(record => record.source === report.id))
      const used = memory?.attended != null
      return <li key={report.id} data-used={used || undefined} style={{ '--report-ink': report.color }}>
        <span><i aria-hidden="true" />{report.name}</span>
        <small>{used ? 'Used' : memory ? 'Deferred' : seen ? 'In network' : 'Pending'}</small>
      </li>
    })}</ul>
  </section>
}
