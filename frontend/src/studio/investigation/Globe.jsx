import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { geoDistance, geoGraticule, geoInterpolate, geoOrthographic, geoPath } from 'd3'
import coast from './coastline.json'
import land from './land-outline.json'

const sphere = { type: 'Sphere' }
const grid = geoGraticule().step([15, 15])()
export const defaultRotation = [-48, 24]

function canvasContext(canvas, w, h) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2)
  const width = Math.round(w * ratio), height = Math.round(h * ratio)
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  const ctx = canvas.getContext('2d')
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  return ctx
}

export default function Globe({ title, value, actors, followers, frame, rotation, onRotate, selected, onSelect, draft, compact, clock }) {
  const holder = useRef(null), base = useRef(null), overlay = useRef(null), drag = useRef(null)
  const [size, setSize] = useState([0, 0])
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setSize([entry.contentRect.width, entry.contentRect.height])
    })
    observer.observe(holder.current)
    return () => observer.disconnect()
  }, [])
  const [w, h] = size
  const radius = Math.min(w * (compact ? .91 : .82), h * .95) / 2
  const projection = useMemo(() => geoOrthographic().rotate(rotation.map(n => -n)).translate([w / 2, h / 2])
    .scale(Math.max(0.01, radius)).clipAngle(90).precision(.35), [rotation, w, h, radius])
  const markers = useMemo(() => Object.entries(actors).filter(([, actor]) => geoDistance(rotation, actor.point) < Math.PI * .493)
    .map(([key, actor]) => [key, actor, projection(actor.point)]), [actors, rotation, projection])


  useEffect(() => {
    if (!radius) return
    const ctx = canvasContext(base.current, w, h), path = geoPath(projection, ctx)
    ctx.clearRect(0, 0, w, h)
    ctx.beginPath(); path(sphere); ctx.fillStyle = '#080808'; ctx.fill()
    ctx.save(); ctx.clip()
    ctx.beginPath(); path(land); ctx.fillStyle = '#191919'; ctx.fill()
    ctx.beginPath(); path(grid); ctx.strokeStyle = '#60606067'; ctx.lineWidth = .54; ctx.stroke()
    ctx.beginPath(); path(coast); ctx.lineWidth = 1.4; ctx.strokeStyle = '#b5b5b56b'; ctx.stroke()
    ctx.lineWidth = .68; ctx.strokeStyle = '#e8e8e5'; ctx.stroke()
    const shadow = ctx.createRadialGradient(w / 2 - radius * .16, h / 2 - radius * .19, radius * .22, w / 2, h / 2, radius * 1.07)
    shadow.addColorStop(0, 'transparent'); shadow.addColorStop(.72, '#00000015'); shadow.addColorStop(1, '#000000a3')
    ctx.fillStyle = shadow; ctx.fillRect(0, 0, w, h); ctx.restore()
    ctx.beginPath(); path(sphere); ctx.lineWidth = .75; ctx.strokeStyle = '#626262'; ctx.stroke()
  }, [projection, radius, w, h])

  const animationOrigin = useRef({ clock: null, time: 0 })
  useEffect(() => {
    if (!radius) return
    const ctx = canvasContext(overlay.current, w, h), path = geoPath(projection, ctx)
    ctx.clearRect(0, 0, w, h)
    if (draft) return
    const relay = frame.events.filter(event => event.kind === 'share').flatMap(event =>
      (event.to.length ? event.to : followers[event.from]).map(id => ({
        line: geoInterpolate(actors[event.from].point, actors[id].point),
        active: selected === id || selected === event.from,
      })))
    const arrivals = new Set(frame.events.filter(event => event.kind === 'archive_delivery').flatMap(event => event.to))
    const quiet = matchMedia('(prefers-reduced-motion: reduce)').matches
    if (animationOrigin.current.clock !== clock) animationOrigin.current = { clock, time: performance.now() }
    const start = animationOrigin.current.time
    let request
    function draw(now) {
      const progress = quiet ? 1 : Math.min(1, Math.max(0, (now - start) / 720))
      const portion = Math.max(.005, 1 - (1 - progress) ** 2)
      ctx.clearRect(0, 0, w, h)
      for (const { line, active } of relay) {
        const coordinates = Array.from({ length: 25 }, (_, i) => line(portion * i / 24))
        ctx.beginPath(); path({ type: 'LineString', coordinates })
        ctx.strokeStyle = active ? '#d5f4e9c8' : '#a8aaa760'; ctx.lineWidth = active ? 1.1 : .75; ctx.stroke()
      }
      for (const [id, , [x, y]] of markers) {
        if (!arrivals.has(id)) continue
        const s = 4 + 8 * (1 - progress)
        ctx.beginPath(); ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s)
        ctx.lineTo(x - s, y); ctx.closePath(); ctx.strokeStyle = '#b6e4cd'; ctx.lineWidth = .85; ctx.stroke()
      }
      if (progress < 1) request = requestAnimationFrame(draw)
    }
    draw(performance.now())
    return () => cancelAnimationFrame(request)
  }, [actors, clock, draft, followers, frame, h, markers, projection, radius, selected, w])

  return <section className={'in-globe' + (draft ? ' in-globe-draft' : '')} aria-label={title} ref={holder}>
    <canvas ref={base} aria-hidden="true"
      onPointerDown={event => {
        if (event.button !== 0) return
        drag.current = [event.clientX, event.clientY, ...rotation]
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={event => {
        if (!drag.current) return
        const [x, y, lon, lat] = drag.current
        onRotate([lon - (event.clientX - x) * .43, Math.max(-78, Math.min(78, lat + (event.clientY - y) * .38))])
      }}
      onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}
      onLostPointerCapture={() => { drag.current = null }} />
    <canvas ref={overlay} className="in-overlay" aria-hidden="true" />
    {title && <div className="in-globe-tag"><i />{title}{value && <strong>{value}</strong>}</div>}
    <div className="in-markers">
      {markers.map(([id, actor, [x, y]]) => <button type="button" key={id} className="in-marker"
        style={{ left: x, top: y }} data-active={!draft && !!frame.actors[id]?.read.length}
        aria-label={actor.name + ' · ' + actor.city} aria-pressed={selected === id}
        title={actor.name} onClick={() => onSelect(id)}>
        {selected === id && <span>{actor.name}</span>}
      </button>)}
    </div>
  </section>
}
