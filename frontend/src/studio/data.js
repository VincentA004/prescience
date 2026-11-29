import archive from '../replays/june-core-pce.json'
import { events as contracts } from '../../../backend/fixtures/macro_ensemble_validation/events.json'
import { events as settlements } from '../../../backend/fixtures/macro_ensemble_validation/comparisons.json'
import results from '../../../docs/results.json'

export { archive, contracts, settlements, results }
const baselineScores = results.matched_kalshi.metrics.all.mean_brier
export const validationMethods = [
  { id: 'information_gain', name: 'Prescience (information gain)', score: results.macro_information_gain_validation.mean_brier.all.information_gain },
  { id: 'stock', name: 'Stock MiroFish', score: baselineScores.stock },
  { id: 'beta-zero', name: 'β = 0 control', score: baselineScores['beta-zero'] },
]
export const june = contracts.find(event => event.event_id === archive.event_id)
export const settlement = settlements.find(event => event.event_id === archive.event_id)
export const market = 'https://kalshi.com/markets/kxpcecore/us-core-pce-inflation/kxpcecore-26jun'
export const bea = 'https://www.bea.gov/news/2026/personal-income-and-outlays-june-2026'
export const bySource = {
  [june.sources[0].source_id]: { title: 'June core CPI', origin: 'Bureau of Labor Statistics', text: june.sources[0].post },
  'bls-ppi-2026-06': { title: 'June producer prices', origin: 'Bureau of Labor Statistics' },
  'bea-core-pce-2026-05': { title: 'May core PCE inflation', origin: 'Bureau of Economic Analysis' },
}
export const pct = value => value.toLocaleString('en-US', { style: 'percent', maximumFractionDigits: 2 })
export const title = value => value ? value[0].toUpperCase() + value.slice(1) : ''
export const actorName = id => title(id)
export function explainSource(id, sources = bySource) {
  return sources[id] ?? { title: id?.replaceAll('-', ' ') ?? 'Settlement', origin: '' }
}
export const forecastStages = ['Starting ballots', 'CPI released', 'First repost', 'Forecast closes']
export const bankStages = ['Rumor spreads', 'Disclose reserves', 'Withdrawals', 'Bank closes', 'Settlement']
export const average = values => values.reduce((sum, value) => sum + value, 0) / values.length

export async function runExperiment(endpoint, settings, signal) {
  let response
  try {
    response = await fetch('/api/demo/' + endpoint, { method: 'POST', signal,
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings) })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('The local engine is unavailable.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) throw new Error(data?.error || 'The local engine is unavailable.')
  return data
}
