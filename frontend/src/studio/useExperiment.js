import { useEffect, useRef, useState } from 'react'
import { runExperiment } from './data'

export function useExperiment() {
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const current = useRef(null)
  useEffect(() => () => current.current?.abort(), [])
  async function run(endpoint, settings) {
    if (current.current) return false
    const controller = new AbortController()
    current.current = controller
    setBusy(true)
    setError('')
    try {
      setResult(await runExperiment(endpoint, settings, controller.signal))
      return true
    } catch (error) {
      if (error.name !== 'AbortError') setError(error.message)
      return false
    } finally {
      current.current = null
      setBusy(false)
    }
  }
  return { result, busy, error, run }
}
