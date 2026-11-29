import { average } from '../data'
import reference from '../../replays/june-attention-reference.json'
import sharing from '../../replays/june-sharing-comparison.json'

export const checkpoint = reference.checkpoint_sha256
export const followers = reference.followers
export const stageLabels = ['Historical prior', 'CPI read', 'Two reports released', 'Reporter decides']
export const reports = [
  { id: 'bls-core_cpi-2026-06', name: 'June core CPI', short: 'Core CPI', code: 'Core CPI', color: '#a2a9ff', release: 1 },
  { id: 'bls-ppi-2026-06', name: 'June producer prices', short: 'Producer prices', code: 'June PPI', color: '#78dbbb', release: 2 },
  { id: 'bea-core-pce-2026-05', name: 'May core PCE', short: 'May core PCE', code: 'May PCE', color: '#e7b782', release: 2 },
]
export const reportColors = Object.fromEntries(reports.map(({ id, color }) => [id, color]))
export const futures = reference.arms.intervention.futures.map(row => ({
  ...row,
  number: row.pair,
  frames: [...reference.prefix, row.frame],
}))
export const means = stageLabels.map((_, tick) => average(futures.map(future => future.frames[tick].probability)))
export const finalProbability = means.at(-1)
export const sharingPolicies = [{ id: 'current', label: 'Current engine' }, { id: 'actor_gain', label: 'Actor gain' }]
export const sharingCheckpoint = sharing.checkpoint_sha256
export const sharingPairs = sharing.pairs
export const sharingRuns = Object.fromEntries(Object.entries(sharing.arms).map(([id, arm]) => {
  const runs = arm.futures.map(run => {
    const frames = run.frames.map(index => sharing.frames[index])
    return { ...run, frames, brier: (frames.at(-1).probability - sharing.outcome) ** 2 }
  })
  return [id, { ...arm, futures: runs, means: stageLabels.map((_, tick) => average(runs.map(run => run.frames[tick].probability))) }]
}))
export const matchedClosingForecasts = sharingRuns.current.futures.filter((run, index) =>
  run.frames.at(-1).probability === sharingRuns.actor_gain.futures[index].frames.at(-1).probability).length
export const universeNumber = number => String(number).padStart(2, '0')
export const signedPoints = (baseline, edited) => new Intl.NumberFormat('en-US', {
  style: 'decimal', maximumFractionDigits: 2, signDisplay: 'exceptZero',
}).format((edited - baseline) * 100).replace('-', '−')
