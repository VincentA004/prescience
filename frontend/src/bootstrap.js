const path = location.pathname.replace(/\/$/, '')
if (['', '/forecasts', '/bank'].includes(path)) {
  import('./studio/main.jsx')
} else {
  const fonts = document.createElement('link')
  fonts.rel = 'stylesheet'
  fonts.href = 'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@100..800&family=Noto+Sans+SC:wght@300;400;500;700;900&family=Space+Grotesk:wght@300..700&display=swap'
  document.head.append(fonts)
  import('./main.js')
}
