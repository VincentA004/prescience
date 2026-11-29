import { ArrowUpRight, BarChart3 } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import { CaseHeading } from './Forecast'
import { contracts, june, pct, results, settlements, validationMethods } from './data'

const base = results.matched_kalshi
const validation = results.macro_information_gain_validation

export default function Validation() {
  return <>
    <CaseHeading name="Forecast validation" description={`Retrospective results on ${validation.events} Kalshi contracts for inflation and unemployment.`} />
    <section className="settlement-panel validation-panel">
      <header className="section-heading"><span className="soft-icon"><BarChart3 size={18} /></span><div>
        <h2>Mean Brier score</h2><p>Same {validation.events} contracts · Lower is better</p>
      </div></header>
      <ul>{validationMethods.map(({ id, name, score }) => <li key={id}>
        <div><span>{name}</span><strong>{score.toFixed(3)}</strong></div>
        <div className="validation-bar" data-primary={id === 'information_gain' || undefined} aria-hidden="true">
          <i style={{ width: score / .32 * 100 + '%' }} /></div>
      </li>)}</ul>
    </section>
    <ContractInspection />
  </>
}

export function ContractInspection() {
  const [params, setParams] = useSearchParams()
  const selected = contracts.find(row => row.event_id === params.get('event')) ?? june
  const forecast = base.events.find(row => row.event_id === selected.event_id)
  const settlement = settlements.find(row => row.event_id === selected.event_id)
  const probabilities = { ...forecast.probability_yes, information_gain: validation.probability_yes_by_event[selected.event_id] }

  return <section className="settlement-panel validation-case">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <h2 className="small-heading">Inspect a contract</h2>
        <label className="field-label">Contract<select aria-label="Contract" value={selected.event_id} onChange={event =>
          setParams({ tab: 'validation', event: event.target.value }, { replace: true })}>
          {contracts.map(row => <option key={row.event_id} value={row.event_id}>{row.question}</option>)}
        </select></label>
      </div>
      <h3>{selected.question}</h3>
      <p>{selected.settlement_rule}</p>
      <dl><div><dt>Settlement</dt><dd>{settlement.outcome ? 'Yes' : 'No'} · {settlement.published_value}%</dd></div></dl>
      <table className="validation-event-scores" aria-label="Contract forecasts">
        <thead><tr><th scope="col">Method</th><th scope="col">Chance of Yes</th><th scope="col">Brier score</th></tr></thead>
        <tbody>{validationMethods.map(({ id, name }) => <tr key={id}>
          <th scope="row">{name}</th><td>{pct(probabilities[id])}</td>
          <td>{((probabilities[id] - forecast.outcome) ** 2).toFixed(5)}</td>
        </tr>)}</tbody>
      </table>
      <a className="text-button" href={settlement.market_api} target="_blank" rel="noopener noreferrer">Kalshi record <ArrowUpRight size={14} /></a>
  </section>
}
