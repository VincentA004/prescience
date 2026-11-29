import { useEffect, useRef, useState } from 'react'
import {
  AudioLines, BookOpen, FileText, FlaskConical, MessagesSquare, Network, Radio, RotateCcw, ScanEye,
} from 'lucide-react'
import { actorName, pct } from '../data'
import { reportColors, reports } from './case'
import './transfer-map.css'

const actorIcons = {
  researcher: FlaskConical, analyst: AudioLines, reporter: Radio,
  observer: ScanEye, editor: MessagesSquare, reader: BookOpen,
}
const desktop = {
  researcher: [.393, .25], analyst: [.393, .75], reporter: [.628, .50],
  observer: [.866, .22], editor: [.866, .50], reader: [.866, .78],
}
const mobile = {
  researcher: [1 / 6, .39], analyst: [5 / 6, .39], reporter: [.5, .58],
  observer: [1 / 6, .83], editor: [.5, .83], reader: [5 / 6, .83],
}
const duration = 620
const eventInterval = 285
const wireKey = (from, to) => from + '→' + to

function layout(width, height) {
  const compact = width < 535
  const nodeWidth = Math.min(144, Math.floor(width * (compact ? .284 : .177)))
  const nodeHeight = compact ? 46 : 56
  const nodes = Object.fromEntries(Object.entries(compact ? mobile : desktop)
    .map(([id, [x, y]]) => [id, { x: width * x, y: height * y }]))
  reports.forEach(({ id }, index) => {
    nodes[id] = compact ? { x: width * (2 * index + 1) / 6, y: height * .168 }
      : { x: width * .131, y: height * (.235 + index * .24) }
  })
  return { nodes, nodeWidth, nodeHeight }
}

function wire(from, to, width, height, reciprocalOffset = 0) {
  const dx = to.x - from.x, dy = to.y - from.y
  if (Math.abs(dx) > width * .46 && Math.abs(dx) > Math.abs(dy) * 1.25) {
    const direction = Math.sign(dx)
    const channel = reciprocalOffset * direction
    const x = from.x + direction * width / 2, endX = to.x - direction * width / 2
    const y = from.y + channel, endY = to.y + channel
    const middle = (x + endX) / 2
    return { x: endX, y: endY, d: `M ${x} ${y} C ${middle} ${y}, ${middle} ${endY}, ${endX} ${endY}` }
  }
  const direction = Math.sign(dy) || 1
  const channel = reciprocalOffset * direction
  const x = from.x + channel, endX = to.x + channel
  const y = from.y + direction * height / 2, endY = to.y - direction * height / 2
  const lead = Math.min(37, Math.max(11, Math.abs(dy) * .23))
  return { x: endX, y: endY, d: `M ${x} ${y} C ${x} ${y + lead * direction}, ${endX} ${endY - lead * direction}, ${endX} ${endY}` }
}

function ReportNode({ report, point, frame }) {
  const memory = frame.actors.reporter.memory.find(record => record.source === report.id)
  const delivered = Object.values(frame.actors).some(actor => actor.memory.some(record => record.source === report.id))
  const status = memory?.attended != null ? 'Used in forecast' : memory ? 'Deferred' : delivered ? 'Released' : 'Pending'
  return <div className="transfer-node transfer-source" data-state={status} title={report.name}
    style={{ left: point.x, top: point.y, '--node-ink': reportColors[report.id] }}>
    <span className="transfer-node-icon"><FileText size={15} aria-hidden="true" /></span>
    <div><strong>{report.code}</strong><small>{status === 'Used in forecast' ? 'Used' : status}</small></div>
  </div>
}

function ActorNode({ id, point, frame, selected, onSelect, inbound }) {
  const Icon = actorIcons[id]
  const reportCount = frame.actors[id].memory.length
  const reportsSeen = reportCount + (reportCount === 1 ? ' report' : ' reports')
  const reporter = id === 'reporter'
  const localForecast = frame.actors[id].local_forecast?.probability_after
  const forecast = reporter ? frame.probability : localForecast
  return <button type="button" className="transfer-node transfer-actor" aria-pressed={selected === id}
    aria-label={'Inspect ' + actorName(id)}
    title={forecast == null ? `${actorName(id)} · ${reportsSeen} received` : `${actorName(id)} · ${pct(forecast)} ${reporter ? 'joint' : 'local'} forecast`}
    data-receiving={inbound || undefined} data-forecaster={reporter || undefined}
    style={{ left: point.x, top: point.y }} onClick={() => onSelect(id)}>
    <span className="transfer-node-icon"><Icon size={15} aria-hidden="true" /></span>
    <div><strong>{actorName(id)}</strong><small>{forecast == null ? reportsSeen : pct(forecast) + ' Yes'}</small></div>
    {inbound && <span className="transfer-led" aria-hidden="true" />}
  </button>
}

export default function TransferMap({ frame, followers, selected, onSelect, pulse, attention, active, context, controls }) {
  const ref = useRef(null)
  const animation = useRef(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [repeat, setRepeat] = useState(0)
  const [showLinks, setShowLinks] = useState(false)
  const { width, height } = size

  useEffect(() => {
    const element = ref.current
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize(previous => previous.width === width && previous.height === height ? previous : { width, height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!active || matchMedia('(prefers-reduced-motion: reduce)').matches) return
    for (const packet of animation.current?.querySelectorAll('animateMotion') ?? []) {
      packet.beginElementAt?.(Number(packet.dataset.delay) / 1000)
    }
  }, [active, pulse, repeat, width, height])

  const { nodes, nodeWidth, nodeHeight } = layout(width, height)
  const actors = Object.keys(actorIcons)
  const deliveries = frame.events.flatMap((event, index) =>
    !event.source ? [] : event.recipients.map((to, recipient) => ({
      from: event.sender || event.source, to, direct: !event.sender, index, recipient,
      used: to === 'reporter' && event.source === attention, ink: reportColors[event.source],
    }))).filter(({ from, to }) => nodes[from] && nodes[to] && from !== to)
  const routes = new Set(deliveries.map(({ from, to }) => wireKey(from, to)))
  const connections = actors.flatMap(from => (followers[from] ?? []).filter(to => nodes[to] && to !== from)
    .map(to => ({ from, to })))
  const bothDirections = new Set(connections.map(({ from, to }) => wireKey(from, to)))
  const inbound = new Set(deliveries.map(({ to }) => to))
  const links = connections.filter(({ from, to }) => !routes.has(wireKey(from, to)))
  const animationKey = `${pulse}:${repeat}:${width}:${height}`

  return <section className="transfer-map" aria-label="Actor network">
    <header className="transfer-header">
      <div className="transfer-heading"><Network size={16} aria-hidden="true" /><h2>Actor network</h2>
        {context && <span>{context}</span>}</div>
      <div className="transfer-tools">
        {controls}
        <span className="transfer-mobile-signal">{pct(frame.probability)} Yes</span>
        <button type="button" className="transfer-tool" aria-label="Follower links" aria-pressed={showLinks} title="Toggle follower links"
          onClick={() => setShowLinks(value => !value)}><Network size={14} aria-hidden="true" /></button>
        <button type="button" className="transfer-tool" aria-label="Replay transfers" title="Replay transfers" disabled={!deliveries.length}
          onClick={() => setRepeat(value => value + 1)}><RotateCcw size={14} aria-hidden="true" /></button>
      </div>
    </header>
    <div className="transfer-canvas" ref={ref} data-compact={width < 535 || undefined}
      style={{ '--transfer-node-width': nodeWidth + 'px', '--transfer-node-height': nodeHeight + 'px' }}
      aria-label={`Tick ${frame.tick} with ${deliveries.length} evidence deliveries`}>
      {width > 0 && height > 0 && <>
        <div className="transfer-axis" aria-hidden="true"><span>Reports</span><span>Actors</span></div>
        <svg className="transfer-wires" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
          <g className={`transfer-inactive ${showLinks ? 'all-links' : ''}`}>
            {links.filter(({ from, to }) => showLinks || !deliveries.length || from === selected || to === selected)
              .map(({ from, to }) => <path key={wireKey(from, to)}
                d={wire(nodes[from], nodes[to], nodeWidth, nodeHeight, bothDirections.has(wireKey(to, from)) ? 7 : 0).d} />)}
          </g>
          <g key={animationKey} ref={animation}>
            {deliveries.map((row, index) => {
              const offset = bothDirections.has(wireKey(row.to, row.from)) ? 8 : 0
              const { d, x, y } = wire(nodes[row.from], nodes[row.to], nodeWidth, nodeHeight, offset)
              const delay = row.index * eventInterval + row.recipient * 24
              const style = { '--path-ink': row.ink, '--packet-delay': delay + 'ms', '--packet-duration': duration + 'ms',
                '--arrival-delay': delay + duration + 'ms' }
              return <g key={index} className="transfer-delivery" data-kind={row.direct ? 'release' : 'repost'}
                data-used={row.used || undefined} style={style}>
                <path className="transfer-route" d={d} />
                <circle className="transfer-port" cx={x} cy={y} r={row.used ? 4 : 2.6} />
                {active && <>
                  <path className="transfer-trail" d={d} pathLength="1" />
                  <circle className="transfer-packet" r="4.2">
                    <animateMotion begin="indefinite" dur={`${duration}ms`} path={d} data-delay={delay} />
                  </circle>
                  <circle className="transfer-arrival" cx={x} cy={y} r="9" />
                </>}
              </g>
            })}
          </g>
        </svg>
        {reports.map(report => <ReportNode key={report.id} report={report} point={nodes[report.id]} frame={frame} />)}
        {actors.map(id => <ActorNode key={id} id={id} point={nodes[id]} frame={frame} selected={selected}
          onSelect={onSelect} inbound={inbound.has(id)} />)}
      </>}
    </div>
    <footer className="transfer-footer">
      <div><span><i className="transfer-legend-release" /> Release</span>
        <span><i /> Repost</span>
        <span><i className="transfer-legend-used" /> Used in forecast</span></div>
      <span className="transfer-count">{deliveries.length} {deliveries.length === 1 ? 'delivery' : 'deliveries'}</span>
    </footer>
  </section>
}
