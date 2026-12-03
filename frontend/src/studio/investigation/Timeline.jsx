import { useEffect, useRef } from 'react'
import { Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import { sourceName } from './data'

function Trace({ before, after, tick }) {
  const canvas = useRef(null)
  useEffect(() => {
    const node = canvas.current
    const draw = () => {
      const { width, height } = node.getBoundingClientRect()
      if (!width || !height) return
      const ratio = Math.min(devicePixelRatio || 1, 2)
      node.width = Math.round(width * ratio)
      node.height = Math.round(height * ratio)
      const ctx = node.getContext('2d')
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      const series = [before, after].filter(Boolean), points = series.flat()
      const min = Math.min(...points), span = Math.max(...points) - min || 1
      const x = i => width * (i + .5) / 4, y = value => height - 5 - (height - 9) * (value - min) / span
      for (let i = 0; i < 4; i++) {
        ctx.beginPath(); ctx.moveTo(x(i), 0); ctx.lineTo(x(i), height)
        ctx.strokeStyle = i === tick ? '#687a71' : '#2a2a2a'; ctx.stroke()
      }
      for (const [i, line] of series.entries()) {
        ctx.beginPath(); ctx.moveTo(x(0), y(line[0]))
        for (let j = 1; j < line.length; j++) {
          ctx.lineTo(x(j), y(line[j - 1])); ctx.lineTo(x(j), y(line[j]))
        }
        ctx.strokeStyle = i || !after ? '#b6e4cd' : '#a9aaa5'; ctx.setLineDash(i ? [] : [4, 3]); ctx.stroke()
        ctx.setLineDash([]); ctx.fillStyle = ctx.strokeStyle
        ctx.beginPath(); ctx.arc(x(tick), y(line[tick]), 2.7, 0, Math.PI * 2); ctx.fill()
      }
    }
    const observer = new ResizeObserver(draw)
    observer.observe(node)
    draw()
    return () => observer.disconnect()
  }, [after, before, tick])
  return <canvas className="in-trace" ref={canvas} aria-hidden="true" />
}

export default function Timeline({ tick, seek, playing, onPlay, before, after, draft, report, oldTick, newTick, onMove }) {
  const labels = ['Checkpoint', 'First delivery', 'Evidence', 'Forecast close']
  return <section className="in-timeline" aria-label="Replay timeline">
    <div className="in-transport">
      <button type="button" className="in-play" aria-label={playing ? 'Pause replay' : 'Play replay'} onClick={onPlay}>
        {playing ? <Pause size={15} /> : <Play size={15} />}</button>
      <button type="button" className="in-icon" aria-label="Previous tick" disabled={tick === 0} onClick={() => seek(tick - 1)}><SkipBack size={15} /></button>
      <button type="button" className="in-icon" aria-label="Next tick" disabled={tick === 3} onClick={() => seek(tick + 1)}><SkipForward size={15} /></button>
      <span className="in-mono">T{tick}</span><strong>{labels[tick]}</strong>
    </div>
    <Trace before={before} after={after} tick={tick} />
    <div className="in-ticks">
      {labels.map((name, i) => <button type="button" key={name} aria-current={tick === i ? 'step' : undefined}
        onClick={() => seek(i)}><b>T{i}</b>{name}</button>)}
    </div>
    {draft && <div className="in-schedule" aria-label="Draft delivery">
      <strong>Delivery</strong>
      {[1, 2, 3, 4].map(i => <div className="in-lane" data-lane={i} key={i} data-late={i === 4}
        onDragOver={event => { if (report) { event.preventDefault(); event.currentTarget.classList.add('in-over') } }}
        onDragLeave={event => event.currentTarget.classList.remove('in-over')}
        onDrop={event => {
          event.preventDefault()
          event.currentTarget.classList.remove('in-over')
          if (event.dataTransfer.getData('text/plain') === report) onMove(i)
        }}>
        <button type="button" aria-label={'Schedule at T' + i + (i === 4 ? ', after close' : '')}
          disabled={!report} onClick={() => onMove(i)}>T{i}{i === 4 && ' · After close'}</button>
        {report && newTick === i ? <span className="in-report-chip" draggable
          onDragStart={event => { event.dataTransfer.effectAllowed = 'move'; event.dataTransfer.setData('text/plain', report) }}>
          {sourceName(report)}</span> : oldTick === i ? <span className="in-lane-origin">Original</span> : null}
      </div>)}
    </div>}
  </section>
}
