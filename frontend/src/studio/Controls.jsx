import { ArrowLeft, ArrowRight, ChevronRight, CircleCheck, Clock3, Layers3, Pause, Play, RotateCcw, ShieldCheck } from 'lucide-react'
import { pct } from './data'

export function Playback({ playback, stages }) {
  const { tick, playing, toggle, seek } = playback
  return <section className="timeline-panel" aria-label="Simulation timeline">
    <div className="timeline-top">
      <button type="button" className="primary-button" onClick={toggle}>
        {playing ? <Pause size={16} /> : tick === stages.length - 1 ? <RotateCcw size={16} /> : <Play size={16} />}
        {playing ? 'Pause replay' : tick === stages.length - 1 ? 'Replay again' : 'Play replay'}
      </button>
      <div className="flex items-center gap-1">
        <button type="button" className="icon-button" disabled={!tick} aria-label="Previous tick" onClick={() => seek(tick - 1)}><ArrowLeft size={16} /></button>
        <button type="button" className="icon-button" disabled={tick === stages.length - 1} aria-label="Next tick" onClick={() => seek(tick + 1)}><ArrowRight size={16} /></button>
      </div>
      <label className="scrub-label"><span className="sr-only">Simulation tick</span>
        <input type="range" value={tick} min={0} max={stages.length - 1}
          aria-valuetext={`Tick ${tick}, ${stages[tick]}`} onChange={event => seek(Number(event.target.value))} />
      </label>
      <span className="timeline-now"><Clock3 size={15} /><span>T{tick} / T{stages.length - 1}</span></span>
    </div>
    <div className="timeline-stages" style={{ gridTemplateColumns: `repeat(${stages.length}, minmax(0, 1fr))` }}>
      {stages.map((name, index) => <button type="button" key={name} aria-current={tick === index ? 'step' : undefined}
        onClick={() => seek(index)}><span>{tick > index ? <CircleCheck size={15} /> : <i /> } T{index}</span>{name}</button>)}
    </div>
  </section>
}

export function ForecastChart({ series, tick, max, ticks = [0, 1, 2, 3], unit = '%', label }) {
  const left = 31, right = 275, top = 11, bottom = 89
  const x = index => left + (right - left) * index / Math.max(ticks.length - 1, 1)
  const y = value => bottom - (bottom - top) * value / max
  const values = [0, max / 2, max]
  return <svg viewBox="0 0 295 114" className="forecast-chart" role="img" aria-label={label}>
    {values.map(value => <g key={value}>
      <line x1={left} x2={right} y1={y(value)} y2={y(value)} stroke="#e7e5f0" strokeDasharray={value === 0 ? undefined : '3 3'} />
      <text x={left - 6} y={y(value) + 4} textAnchor="end">{unit === '%' ? pct(value) : value}</text>
    </g>)}
    {ticks.map((stage, index) => <text key={stage} x={x(index)} y="107" textAnchor="middle" className={index === tick ? 'active-text' : ''}>T{stage}</text>)}
    {series.map(({ id, points, color = '#644bdf', linear = false }) => {
      const visible = points.slice(0, tick + 1)
      const path = visible.map((value, index) => index
        ? linear ? `L${x(index)} ${y(value)}` : `H${x(index)} V${y(value)}`
        : `M${x(index)} ${y(value)}`).join(' ')
      if (!visible.length) return null
      return <g key={id}>
        {series.length === 1 && visible.length > 1 && <path fill="#ede9fe" d={path + ` V${bottom} H${left} Z`} />}
        <path d={path} stroke={color} strokeWidth="2.5" fill="none" strokeLinejoin="round" />
        {visible.map((value, index) => <circle key={index} cx={x(index)} cy={y(value)} r={index === tick ? 4 : 2.6}
          stroke={color} strokeWidth="1.4" fill={index === tick ? color : 'white'} />)}
      </g>
    })}
  </svg>
}

const colors = { reporter: '#755fe0', analyst: '#249a90', observer: '#bb6f3a', reader: '#618ad6',
  editor: '#b0579d', researcher: '#7f8c3b' }
export function UniverseIndex({ futures, chosen, select }) {
  return <section className="universe-section">
    <header className="section-heading">
      <span className="soft-icon"><Layers3 size={18} /></span><div>
        <h2>Simulated futures</h2><p>Dots show the order of the final reposts. Select a future to trace its network.</p>
      </div>
    </header>
    <div className="universe-grid">
      {futures.map(future => {
        const senders = future.frames.at(-1).events.map(event => event.sender).filter(Boolean)
        return <button type="button" className="universe-button" key={future.number}
          aria-label={'Universe ' + future.number} aria-pressed={chosen === future.number} onClick={() => select(future.number)}>
          <span>{String(future.number).padStart(2, '0')}</span>
          <svg viewBox="0 0 39 12" aria-hidden="true">
            <path d="M4 6H35" stroke="var(--stroke)" strokeWidth="1.2" />
            {senders.map((actor, index) => <circle key={actor} cx={6 + index * 13} cy="6" r="2.4" fill={colors[actor]} />)}
          </svg>
        </button>
      })}
    </div>
  </section>
}

export function Receipt({ label = 'Replay receipt', rows }) {
  return <details className="receipt-details">
    <summary><ShieldCheck size={16} />{label}<ChevronRight size={15} className="disclosure-chevron" /></summary>
    <dl>{rows.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
  </details>
}

export function Segmented({ options, selected, onSelect, label, disabled = false }) {
  return <div className="segmented" role="group" aria-label={label}>
    {options.map(option => <button type="button" key={option.id}
      aria-pressed={selected === option.id} disabled={disabled} onClick={() => onSelect(option.id)}>
      {option.icon && <option.icon size={15} />}{option.title}
    </button>)}
  </div>
}
