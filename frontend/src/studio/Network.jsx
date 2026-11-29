import { useId } from 'react'
import { AudioLines, BookOpen, BookOpenText, CircleDollarSign, FileText, FlaskConical, GitFork, MessagesSquare, Network, Radio, ScanEye, UserRound } from 'lucide-react'
import { actorName, explainSource, pct } from './data'

const points = [[399, 151], [580, 67], [620, 229], [430, 267], [229, 237], [212, 71]]
const mapWidth = 800
const mapHeight = 340
const themes = {
  reporter: ['iris', Radio], analyst: ['aqua', AudioLines], observer: ['coral', ScanEye],
  reader: ['blue', BookOpen], editor: ['rose', MessagesSquare], researcher: ['lime', FlaskConical],
  clerk: ['iris', FileText], broker: ['aqua', CircleDollarSign], household: ['coral', UserRound],
  shopkeeper: ['blue', CircleDollarSign], caretaker: ['rose', UserRound], technician: ['lime', FlaskConical],
}
const preferred = ['reporter', 'analyst', 'observer', 'reader', 'editor', 'researcher',
  'clerk', 'broker', 'household', 'shopkeeper', 'caretaker', 'technician']
const edgeKey = (from, to) => from + ':' + to
const translated = ([x, y]) => ({ left: (x / mapWidth * 100) + '%', top: (y / mapHeight * 100) + '%' })

function edge(from, to, bend = 11) {
  const [ax, ay] = from
  const [bx, by] = to
  const distance = Math.hypot(bx - ax, by - ay)
  const dx = (bx - ax) / distance
  const dy = (by - ay) / distance
  return `M ${ax + 23 * dx} ${ay + 23 * dy} Q ${(ax + bx) / 2 - dy * bend} ${(ay + by) / 2 + dx * bend} ${bx - 27 * dx} ${by - 27 * dy}`
}

function Legend({ direct, attention }) {
  return <div className="graph-legend">
    <span><i className="link-line" /> Follower link</span>
    <span><i className="relay-line" /> Repost delivered</span>
    {direct && <span><i className="release-line" /> Direct release</span>}
    {attention && <span><i className="attention-line" /> Used in forecast</span>}
  </div>
}

export default function ActorNetwork({ actors, followers, frame, selected, onSelect, sources, branch, pulse, attention, signal, forecastActor }) {
  const id = useId().replaceAll(':', '')
  const ids = [...preferred.filter(actor => Object.hasOwn(actors, actor)),
    ...Object.keys(actors).filter(actor => !preferred.includes(actor))]
  const locations = Object.fromEntries(ids.map((actor, index) => [actor, points[index]]))
  const deliveries = new Map()
  const external = new Map()
  for (const [index, event] of frame.events.entries()) {
    for (const recipient of event.recipients) {
      if (event.sender) {
        const key = edgeKey(event.sender, recipient)
        const used = event.source === attention && recipient === 'reporter'
        if (!deliveries.get(key)?.used) deliveries.set(key, { from: event.sender, to: recipient, index, used })
      }
      else if (event.source) {
        if (!external.has(event.source)) external.set(event.source, new Set())
        external.get(event.source).add(recipient)
      }
    }
  }
  const topology = new Map(Object.entries(followers).flatMap(([from, peers]) =>
    peers.map(to => [edgeKey(from, to), { from, to }])))
  const edges = new Map([...topology, ...deliveries])
  const releases = [...external.entries()].map(([source, recipients], index) => ({
    source, recipients: [...recipients],
    point: [93, external.size < 2 ? 164 : external.size === 2 ? 114 + index * 94 : 25 + index * 276 / (external.size - 1)],
  }))
  const reached = new Set(releases.flatMap(release => release.recipients))
  const current = frame.events.reduce((sum, event) => sum + event.recipients.length, 0)

  return <section className="network-panel min-w-0" data-branch={branch}>
    <header className="network-toolbar">
      <div className="flex min-w-0 items-center gap-3">
        <span className="graph-icon"><Network size={18} /></span>
        <div><h2>Actor network</h2><p>{ids.length} actors <span>·</span> {current} {current === 1 ? 'delivery' : 'deliveries'} this tick</p></div>
      </div>
      <div className="flex shrink-0 items-center gap-2">
        {signal && <span className="mobile-signal">{signal}</span>}
        <span className="graph-tick"><i /> T{frame.tick}</span>
      </div>
    </header>
    <div className="network-map" aria-label={`Simulation network at tick ${frame.tick}`}>
      <svg className="network-wires" aria-hidden="true" viewBox={`0 0 ${mapWidth} ${mapHeight}`} preserveAspectRatio="none">
        <defs>
          <marker id={id + 'relay'} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0L8 4L0 8Z" fill="var(--relay)" />
          </marker>
          <marker id={id + 'direct'} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0L8 4L0 8Z" fill="var(--release)" />
          </marker>
        </defs>
        {[...edges].filter(([, row]) => locations[row.from] && locations[row.to] && row.from !== row.to).map(([key, row]) => {
          const active = deliveries.has(key)
          const near = row.from === selected || row.to === selected
          const path = edge(locations[row.from], locations[row.to], edges.has(edgeKey(row.to, row.from)) ? 20 : 7)
          return <g key={key}>
            <path d={path} className={`graph-wire ${row.used ? 'graph-accepted' : active ? 'graph-relay' : near ? 'graph-near' : ''}`}
              markerEnd={active ? `url(#${id}relay)` : undefined} />
            {active && <path key={pulse} d={path} pathLength="1" className="graph-pulse"
              style={{ animationDelay: Math.min(row.index, 4) * 140 + 'ms' }} />}
          </g>
        })}
        {releases.flatMap(({ source, recipients, point }) => recipients.filter(recipient => locations[recipient]).map(recipient => {
          const path = edge(point, locations[recipient], 13)
          return <g key={source + recipient}>
            <path d={path} className="graph-wire graph-direct" markerEnd={`url(#${id}direct)`} />
            <path key={pulse} d={path} pathLength="1" className="graph-pulse direct-pulse" />
          </g>
        }))}
      </svg>
      {releases.map(({ source, point }) => <div key={source} className={'network-release' + (releases.length > 3 ? ' compact' : '')}
        title={explainSource(source, sources).title} style={translated(point)}>
        <span><BookOpenText size={17} /></span><small>{explainSource(source, sources).title}</small>
      </div>)}
      {ids.map(actor => {
        const [theme, Icon] = themes[actor] ?? ['iris', UserRound]
        const state = frame.actors[actor]
        const reportsSeen = state?.memory.length ?? 0
        const isForecaster = actor === forecastActor
        const shownProbability = isForecaster ? frame.probability : state?.after
        return <button type="button" key={actor} style={translated(locations[actor])}
          className={`actor-button ${theme} ${reached.has(actor) ? 'received-now' : ''}`}
          aria-label={`Inspect ${actorName(actor)}`} aria-pressed={selected === actor} onClick={() => onSelect(actor)}>
          <span className="actor-orb"><Icon size={20} />{reportsSeen > 0 && <i />}</span>
          <span className="actor-tag"><strong>{actorName(actor)}</strong><small title={isForecaster ? 'Event forecast' : forecastActor ? 'Reports received' : 'Actor belief'}>
            {forecastActor && !isForecaster ? reportsSeen + (reportsSeen === 1 ? ' report' : ' reports')
              : shownProbability == null ? '–' : pct(shownProbability)}
          </small></span>
        </button>
      })}
    </div>
    <footer className="network-footer"><Legend direct={releases.length > 0} attention={attention} />
      <span className="graph-select-hint">Select an actor to inspect its state</span>
    </footer>
  </section>
}

export function ActorInspector({ actor, frame, otherFrame, previousFrame, actors, sources, pickedSource, forecastActor }) {
  const state = frame.actors[actor]
  const alternate = otherFrame?.actors[actor]
  const [theme, Icon] = themes[actor] ?? ['iris', UserRound]
  const scores = new Map((state.attention ?? []).map(row => [row.source_id, row]))
  const effects = new Map((state.effects ?? []).map(row => [row.source_id, row]))
  const receipts = [...state.memory].reverse()
  const receivedThisTick = receipts.filter(record => record.observed === frame.tick).length
  const readThisTick = receipts.filter(record => record.attended === frame.tick).length
  const deferredThisTick = state.attention?.filter(row => row.reason === 'attention_limit').length
  const reposts = frame.events.filter(event => event.kind === 'share' && event.sender === actor && event.source)
  const isForecaster = actor === forecastActor
  const local = state.local_forecast
  const probabilityBefore = isForecaster ? previousFrame?.probability : local?.probability_before
  const probabilityAfter = isForecaster ? frame.probability : local?.probability_after
  const otherProbability = isForecaster ? otherFrame?.probability : alternate?.local_forecast?.probability_after
  const sharing = state.sharing?.expected_information_gain_bits != null ? state.sharing : null
  return <section className="inspection-panel min-w-0" aria-label="Actor inspector">
    <div className="inspector-actor">
      <span className={`actor-mini ${theme}`}><Icon size={17} /></span>
      <div><h2>{actorName(actor)}</h2><p>Actor state · T{frame.tick}</p></div>
    </div>
    {actors[actor].role.length > 20 && <p className="actor-role">{actors[actor].role}</p>}
    {!forecastActor && <div className="inspector-belief">
      <div><span>Previous belief</span><strong>{pct(state.before)}</strong></div>
      <div><span>Private belief</span><strong>{pct(state.after)}</strong></div>
      {alternate && <div><span>Other branch belief</span><strong>{pct(alternate.after)}</strong></div>}
    </div>}
    {probabilityAfter != null && <section className="inspector-forecast">
      <h3>{isForecaster ? 'Joint event forecast' : 'Local event forecast'}</h3>
      <dl>
        {frame.tick > 0 && probabilityBefore != null && <div><dt>Before this tick</dt><dd>{pct(probabilityBefore)} Yes</dd></div>}
        <div><dt>Current forecast</dt><dd>{pct(probabilityAfter)} Yes</dd></div>
        {otherProbability != null && <div><dt>Other branch forecast</dt><dd>{pct(otherProbability)} Yes</dd></div>}
      </dl>
    </section>}
    <dl className="inspector-activity-summary">
      {!forecastActor && <div><dt>Initial belief</dt><dd>{pct(actors[actor].prior)}</dd></div>}
      <div><dt>New reports this tick</dt><dd>{receivedThisTick}</dd></div>
      <div><dt>Reports read this tick</dt><dd>{readThisTick}</dd></div>
      {deferredThisTick != null && <div><dt>Deferred by attention limit</dt><dd>{deferredThisTick}</dd></div>}
      <div><dt>Reposts remaining</dt><dd>{state.remaining_shares}</dd></div>
      {reposts.map((post, index) => <div key={index}><dt>Reposted this tick</dt><dd>{explainSource(post.source, sources).title}</dd></div>)}
      {sharing && <>
        <div><dt>{sharing.action === 'share' ? 'Scheduled repost' : 'Offered report'}</dt><dd>{explainSource(sharing.offered_source, sources).title}</dd></div>
        <div><dt>Mean expected audience gain</dt><dd>{sharing.expected_information_gain_bits.toFixed(5)} bits</dd></div>
      </>}
    </dl>
    {state.action && <p className="actor-decision">Decision <strong>{titleAction(state.action)}</strong></p>}
    <div className="inspector-evidence">
      <h3>Evidence memory <span>{receipts.length}</span></h3>
      {!receipts.length && <p>No evidence received by this actor yet.</p>}
      {!!receipts.length && <ul>
        {receipts.map(record => {
          const source = explainSource(record.source, sources)
          const score = scores.get(record.source)
          const effect = effects.get(record.source)
          const read = record.attended != null
          const used = record.source === pickedSource
          const status = used ? 'Added to forecast' : read ? 'Read' : score?.reason === 'attention_limit' ? 'Deferred' : 'Unread'
          return <li key={record.source}>
            <FileText size={15} aria-hidden="true" />
            <div className="inspector-source">
              <div className="inspector-source-heading"><strong>{source.title}</strong><span data-used={used || undefined}>{status}</span></div>
              <small>Received T{record.observed}{record.via && ' via ' + actorName(record.via)}{read && ' · Read T' + record.attended}</small>
              {score?.information_gain_bits != null && <small>Expected information gain {score.information_gain_bits.toFixed(5)} bits</small>}
              {effect && <small>Delivery trust {pct(effect.trust)}
                {(!forecastActor || effect.reason !== 'no_probability_signal') && ' · Belief update weight ' + pct(effect.weight)}</small>}
            </div>
          </li>
        })}
      </ul>}
    </div>
  </section>
}
function titleAction(value) {
  return { wait: 'Waited', withdraw: 'Withdrew', verify: 'Requested verification' }[value] ?? actorName(value)
}

export function DeliveryLog({ frame, sources }) {
  return <section className="delivery-log"><h2>Evidence deliveries</h2>
    {!frame.events.length && <p>No deliveries at this tick.</p>}
    {frame.events.filter(event => event.source).map((event, index) =>
      <div key={event.source + index} className="delivery-row"><span className="delivery-icon">{event.sender ? <GitFork size={17} /> : <FileText size={17} />}</span>
        <div><strong>{explainSource(event.source, sources).title}</strong>
          <p>{event.sender ? actorName(event.sender) + ' reposted to ' : 'Released to '}
            {event.recipients.length ? event.recipients.map(actorName).join(', ') : 'no actors'}</p></div>
      </div>)}
  </section>
}
