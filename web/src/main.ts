import { App } from './app'

const app = new App(document.getElementById('app')!)
app.start().catch((e) => {
  console.error(e)
  app.ui.fatal()
})

// Accès pour les vérifications automatiques et la mise au point.
if (new URLSearchParams(location.search).has('debug')) (window as unknown as { krut: App }).krut = app
