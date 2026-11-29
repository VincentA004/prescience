import { createApp } from 'vue'
import App from './App.vue'
import router from './router'
import i18n from './i18n'

router.afterEach(() => {
  document.title = 'MiroFish'
  document.documentElement.lang = i18n.global.locale.value
})

const app = createApp(App)

app.use(router)
app.use(i18n)

app.mount('#app')
