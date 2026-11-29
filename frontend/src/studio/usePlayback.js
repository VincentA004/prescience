import { useEffect, useState } from 'react'

export function usePlayback(last, active = true, delay = 1450) {
  const [tick, setTick] = useState(0)
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    if (!active) setPlaying(false)
  }, [active])

  useEffect(() => {
    if (!playing || !active) return
    const timer = setTimeout(() => {
      setTick(tick + 1)
      if (tick + 1 === last) setPlaying(false)
    }, delay)
    return () => clearTimeout(timer)
  }, [active, delay, last, playing, tick])

  function seek(next) {
    setPlaying(false)
    setTick(next)
  }
  function toggle() {
    if (!playing && tick === last) setTick(0)
    setPlaying(!playing)
  }
  return { tick, playing: active && playing, seek, toggle }
}
