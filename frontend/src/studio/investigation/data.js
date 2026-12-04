export const policy = 'coordinated_gain'
export const allAgents = 'all_agents'
export const families = { core_pce: 'Core PCE', headline_cpi: 'Headline CPI', unemployment: 'Unemployment' }
export const editTypes = {
  push_tick: { label: 'Scheduled delivery', min: 1, max: 4 },
  repost_delay: { label: 'Repost delay', min: 1, max: 6 },
  reading_slots: { label: 'Reading capacity', min: 0, max: 8 },
  sharing_probability: { label: 'Sharing propensity', min: 0, max: 1, unit: '%' },
  exploration: { label: 'Exploration', min: 0, max: 1, unit: '%' },
  reaction_intensity: { label: 'Reaction intensity', min: .7, max: 1.3, unit: '×' },
}
export const actorEdits = ['sharing_probability', 'exploration', 'reaction_intensity', 'repost_delay', 'reading_slots']
export const percent = value => (value * 100).toFixed(2) + '%'
export const signed = value => (value > 0 ? '+' : '') + (value * 100).toFixed(2) + ' pp'
export const monthName = (month, format = 'long') =>
  new Intl.DateTimeFormat('en-US', { month: format, timeZone: 'UTC' }).format(new Date(month + 'T00:00:00Z'))

export function sourceName(id) {
  if (!id) return 'Evidence'
  if (id.startsWith('fed-beige')) return 'Federal Reserve Beige Book'
  if (id.startsWith('fed-g17')) return 'Industrial production · ' + id.slice(-10)
  const labels = { 'bls-core_cpi': 'Core CPI', 'bls-headline_cpi': 'Headline CPI', 'bls-unemployment': 'Unemployment',
    'bea-core-pce': 'Core PCE', 'bls-ppi': 'Producer prices' }
  const label = labels[id.slice(0, -8)]
  return label ? monthName(id.slice(-7) + '-01') + ' ' + label : id
}

export const initialFrame = p => ({ tick: 0, probability: p, known: [], actors: {}, events: [], requests: [], reposts: [] })
export const atTick = (future, tick, prior) => future?.rounds[tick - 1] ?? initialFrame(prior)
export const close = future => future.rounds.at(-1).probability

export function firstDifference(original, fork) {
  const material = frame => JSON.stringify([frame.probability, frame.known, frame.events, frame.requests, frame.reposts,
    Object.entries(frame.actors).map(([id, actor]) => [id, actor.read, actor.mental_state])])
  const changedTraits = (row, i) => Object.entries(row.actors).some(([id, actor]) =>
    JSON.stringify(actor.traits) !== JSON.stringify(fork.rounds[i].actors[id].traits))
  return original.rounds.find((row, i) => material(row) !== material(fork.rounds[i]))?.tick ??
    original.rounds.find(changedTraits)?.tick ?? 3
}

export async function investigation(path = '', options = {}) {
  const response = await fetch('/api/demo/investigation' + path, options)
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) {
    const error = new Error(data?.error ?? 'The investigation engine is unavailable.')
    error.status = response.status
    throw error
  }
  return data
}
