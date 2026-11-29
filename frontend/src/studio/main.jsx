import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import '@fontsource-variable/manrope/wght.css'
import '@fontsource-variable/inter/wght.css'
import './studio.css'
import App from './App.jsx'
createRoot(document.getElementById('app')).render(<BrowserRouter><App /></BrowserRouter>)
